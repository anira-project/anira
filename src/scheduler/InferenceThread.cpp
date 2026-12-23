#include "InferenceThread.h"

#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <tanh/core/threading/Thread.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <ratio>
#include <thread>
#include <utility>

#include "../engines/Adapter.h"
#include "../utils/Backoff.h"
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "ChunkMark.h"
#include "Core.h"
#include "HardStream.h"
#include "InstanceWaitList.h"
#include "SessionElement.h"
#include "ThreadGroup.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

#include <string>

#include "../platform/emscripten/em_hooks.h"
#include "../platform/emscripten/em_worker.h"
#endif

#if defined(_WIN32)
#include "../utils/HighResolutionTimer.h"
#endif

namespace anira {

namespace {
// Process-wide count of threads inside run_loop() right now, maintained by the loop itself
// on every platform. Static storage duration; on WebAssembly that is shared memory, so
// every WASM instance sees the same value. Deliberately not an inline static class member
// — see InferenceThread.h. Natively this is also the active count.
std::atomic<unsigned int> s_num_loop_active{0};
// Process-wide count of inferences in flight: a thread holds one from the dequeue of a job
// to its end (process_dequeued_inference), idle threads none, and a job on a wait list one from
// its push until a thread takes it (until it is run or given up). The unload hook waits on it.
std::atomic<unsigned int> s_num_in_flight{0};
// Process-wide count of the objects alive that take the queue's work, started or not
// (InferenceThread::num_queue_takers): read by a prepare for its Warning that no thread serves
// its work, a count and never a protocol, so relaxed.
std::atomic<unsigned int> s_num_queue_takers{0};
// Process-wide counts of the waits of idle threads for work, by strategy (test seams that count
// only in a build with tests, ANIRA_TEST_SEAMS; InferenceThread::num_blocking_waits /
// num_spin_waits): one per wait, a spin-then-block one or a backoff, whose first look found no
// job.
std::atomic<uint64_t> s_num_blocking_waits{0};
std::atomic<uint64_t> s_num_spin_waits{0};
/// Counts a wait for work on `counter` once (`counted` says whether it was): the test seam above,
/// in a build with tests alone.
void count_wait([[maybe_unused]] std::atomic<uint64_t>& counter,
                [[maybe_unused]] bool& counted) noexcept {
#ifdef ANIRA_TEST_SEAMS
    if (counted) { return; }
    counter.fetch_add(1, std::memory_order::relaxed);
    counted = true;
#endif
}
// Process-wide counts of the hybrid offers served and dropped (test seams that count only in a
// build with tests, ANIRA_TEST_SEAMS; InferenceThread::num_offers_served / num_offers_dropped).
std::atomic<uint64_t> s_num_offers_served{0};
std::atomic<uint64_t> s_num_offers_dropped{0};
// The seam InferenceThread::set_offer_claimed_seam sets, and its context (called in a build with
// tests alone, ANIRA_TEST_SEAMS).
std::atomic<void (*)(void*)> s_offer_claimed_seam{nullptr};
std::atomic<void*> s_offer_claimed_context{nullptr};
// One wake of a thread asleep on a semaphore, from the release to its return: 0.1 ms, above every
// p99 pickup anira_backoff_probe measured on CI's seven legs for a thread that blocked 0.1 or 1 ms
// on the job queue's semaphore (ANIRA_WAIT_BLOCKING, build_benchmark run 50841701910 at 1addebf5:
// at most 84 us, on the macOS virtual machine; the table in docs/sphinx/usage/context.rst). After
// 10 ms to 1 s idle four legs took longer (up to 162 us): the value is optimistic, since a margin
// too large only adds latency. What InferenceThread::worst_pickup gives under BLOCKING, on every
// platform.
constexpr std::chrono::microseconds k_semaphore_wake{100};
#if defined(_WIN32)
// What Windows adds to the pickup under ANIRA_WAIT_SPIN_BACKOFF: a sleep on the thread's
// high-resolution waitable timer (#282) ends about half a millisecond after its time, so a job
// that arrives during a sleep of the last phase waits that much past the backoff's cap.
// anira_backoff_probe's p99 pickup of the library's schedule on CI's Windows images was 474 to
// 539 us after 0.1 ms to 1 s idle (run 50841701910 at 1addebf5). The margin there is 500 us, the
// maintainer's choice, a little under x86_64's p99: 400 us beside the cap's 100 us. What
// InferenceThread::worst_pickup adds under SPIN_BACKOFF on Windows.
constexpr std::chrono::microseconds k_timer_lateness{400};
#endif
#ifdef __EMSCRIPTEN__
// The active count on WebAssembly: threads between start() and stop(), maintained on the
// main instance, since the Worker enters run_loop() asynchronously (see
// get_num_active_threads()).
std::atomic<unsigned int> s_num_active_threads{0};
#endif
#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
#define ANIRA_INFERENCE_WAKE_WORD 1
// The wake word (notify_work()): bumped after every enqueue and at every stop, parked on by
// run_loop()'s last backoff phase. In shared memory, so every instance bumps and waits on the
// same word; the wasm wait and notify take its address as a 32-bit int.
std::atomic<uint32_t> s_wake{0};
static_assert(sizeof(std::atomic<uint32_t>) == sizeof(int32_t) &&
                  std::atomic<uint32_t>::is_always_lock_free,
              "the wake word is a plain 32-bit word in linear memory");
// The bound of a park: a notify the thread misses costs it this, never a hang (the native
// blocking loop's exit-check interval).
constexpr int64_t k_park_timeout_ns = 5'000'000;
#endif
#ifndef __EMSCRIPTEN__
// The Mach time-constraint policy of a pool thread on Apple platforms
// (thl::core::RealtimeConstraint; Windows and Linux ignore it). One pool serves every session,
// whatever its hop and budget, so a thread cannot ask for the cadence of any one of them:
// - no period: a pool thread has no single cadence;
// - constraint 15 ms: the budget of a 10 ms hop with half a hop to spare, and later than the
//   deadline of a host's I/O thread at buffers up to 720 samples at 48 kHz, so a job never
//   claims more urgency than the audio thread it feeds;
// - computation 7.5 ms: half the constraint, the least the kernel grants for it (it raises a
//   smaller request to that), and about one whole job of the two-model chain it was measured
//   with (2 to 3 ms and 5 to 7 ms per model), so most jobs end inside one real-time quantum.
// A real-time thread must block regularly or the kernel demotes it (about 1 s without blocking):
// both wait strategies block between jobs after a few microseconds of spinning (the backoff
// schedule's 16 immediate and 128 paused looks; utils/Backoff.h), BLOCKING asleep on the job
// queue's semaphore (detail::spin_then_block, scheduler/JobQueue.h), SPIN_BACKOFF in the sleeps of
// its last phase (10, 20, 40 and 80 µs, then 100 µs each). A pool whose queue never runs dry,
// under sustained overload, blocks in neither.
constexpr double k_realtime_constraint_ms = 15.0;
constexpr double k_realtime_computation_ms = 7.5;
#endif
#ifdef __EMSCRIPTEN__
// How long stop() waits for a worker inside an engine call to leave the loop before it
// terminates the worker regardless.
constexpr double k_worker_stop_timeout_ms = 5000.0;
#endif
}  // namespace

namespace scheduler {

const char* thread_name(ThreadGroup group) noexcept {
    return group == ThreadGroup::Realtime ? "anira-realtime" : "anira-normal";
}

InferenceThread::InferenceThread(InferenceQueue& next_inference,
                                 anira_wait_strategy wait_strategy,
                                 ThreadGroup group,
                                 uint32_t work_classes,
                                 const detail::BackoffSchedule& backoff)
    : m_next_inference(next_inference)
    , m_wait_strategy(wait_strategy)
    , m_group(group)
    , m_work_classes(work_classes)
    , m_backoff(backoff) {
    if (takes_queue_work()) { s_num_queue_takers.fetch_add(1, std::memory_order::relaxed); }
}

InferenceThread::~InferenceThread() {
    stop();
    if (takes_queue_work()) { s_num_queue_takers.fetch_sub(1, std::memory_order::relaxed); }
}

unsigned int InferenceThread::num_queue_takers() noexcept {
    return s_num_queue_takers.load(std::memory_order::relaxed);
}

#ifndef __EMSCRIPTEN__
thl::core::RealtimeConstraint InferenceThread::realtime_constraint() noexcept {
    return {.m_enabled = true,
            .m_period_ms = 0.0,
            .m_computation_ms = k_realtime_computation_ms,
            .m_constraint_ms = k_realtime_constraint_ms};
}

bool InferenceThread::start() {
    // The group's name and OS class: a realtime thread at RealTime (on Apple platforms under the
    // time-constraint policy), a normal thread at Normal.
    thl::core::ThreadOptions options;
    options.m_name = thread_name(m_group);
    if (m_group == ThreadGroup::Realtime) {
        options.m_priority = thl::core::ThreadPriority::RealTime;
        options.m_realtime = realtime_constraint();
    } else {
        options.m_priority = thl::core::ThreadPriority::Normal;
    }
    // False when already running or when the OS refused the thread; the caller decides.
    if (!m_thread.start(options, [this](const thl::core::Thread&) { run_loop(); })) {
        return false;
    }
    // is_running() is set by the start itself, before the thread's body runs. Wait until the
    // thread is inside run_loop() (or already left it): a session prepared after this returns
    // finds a thread able to take its jobs, the warm-up pass's (Core::warm_up_plan) and the
    // waits for a chunk (Core::wait_for_chunk) included.
    while (!is_in_loop() && is_running()) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

void InferenceThread::request_stop() {
    m_thread.request_stop();
}

void InferenceThread::stop() {
    m_thread.request_stop();
    m_thread.join();
}

bool InferenceThread::should_exit() const {
    return m_thread.should_stop();
}

bool InferenceThread::is_running() const {
    return m_thread.is_running();
}
#else
bool InferenceThread::start() {
    // A repeated start() is reported, like the native one; the counter moves with the
    // false→true transition alone.
    if (m_is_running.exchange(true, std::memory_order::acq_rel)) { return false; }
    m_should_exit.store(false, std::memory_order::release);
    em::Worker worker;
    try {
        worker = em::start_worker(m_worker_module, &enter_worker, this);
    } catch (...) {
        m_is_running.store(false, std::memory_order::release);
        throw;  // out of memory for the Worker: the caller's status
    }
    if (worker.m_id == 0) {
        m_is_running.store(false, std::memory_order::release);
        return false;
    }
    m_worker_id = worker.m_id;
    m_worker_region = worker.m_region;
    m_worker_boot = worker.m_boot;
    // Counted as a thread that will run the queue's work only when it takes it (run_loop()).
    if (takes_queue_work()) { s_num_active_threads.fetch_add(1, std::memory_order::relaxed); }
    return true;
}

void InferenceThread::enter_worker(void* self) {
    // Called only when the worker's boot was not cancelled (em::cancel_boot), and the cancel and
    // this entry race on the bootstrap's record, which outlives this object.
    static_cast<InferenceThread*>(self)->run_loop();
}

void InferenceThread::set_worker_module(std::string url) {
    m_worker_module = std::move(url);
}

void InferenceThread::request_stop() {
    m_should_exit.store(true, std::memory_order::release);
    notify_work();  // a parked Worker sees the flag now, not at the end of its park
}

void InferenceThread::stop() {
    m_should_exit.store(true, std::memory_order::release);
    notify_work();
    em::Worker worker{m_worker_id, m_worker_region, m_worker_boot};
    m_worker_id = 0;
    m_worker_region = nullptr;
    m_worker_boot = nullptr;
    // A worker still importing its module or initialising its engines is never terminated
    // there: the cancel hands it to the reaper (em_worker.cpp), which frees its memory once it
    // finished its boot without entering the loop.
    if (worker.m_id != 0 && !em::cancel_boot(worker)) {
        // Inside the loop: the flag and the notify bring it out once its current job is done,
        // and its JavaScript says when it ran its last C code.
        const double start = emscripten_get_now();
        while (!em::has_left(worker)) {
            if (emscripten_get_now() - start > k_worker_stop_timeout_ms) {
                ANIRA_LOG_ERROR(log_group::k_scheduler,
                                "inference thread: the Wasm Worker did not leave its loop "
                                "within %.0f ms of the stop (an engine call that does not "
                                "return); it is terminated where it runs",
                                k_worker_stop_timeout_ms);
                break;
            }
        }
        em::terminate_worker(worker, em::has_left(worker));
    }
    if (m_is_running.exchange(false, std::memory_order::acq_rel) && takes_queue_work()) {
        s_num_active_threads.fetch_sub(1, std::memory_order::relaxed);
    }
}

bool InferenceThread::should_exit() const {
    return m_should_exit.load(std::memory_order::acquire);
}

bool InferenceThread::is_running() const {
    return m_is_running.load(std::memory_order::acquire);
}
#endif

unsigned int InferenceThread::get_num_active_threads() {
#ifdef __EMSCRIPTEN__
    return s_num_active_threads.load(std::memory_order::relaxed);
#else
    return s_num_loop_active.load(std::memory_order::acquire);
#endif
}

unsigned int InferenceThread::get_num_in_flight() noexcept {
    return s_num_in_flight.load(std::memory_order::acquire);
}

unsigned int InferenceThread::get_num_loop_active() {
    return s_num_loop_active.load(std::memory_order::acquire);
}

uint64_t InferenceThread::num_blocking_waits() noexcept {
    return s_num_blocking_waits.load(std::memory_order::relaxed);
}

uint64_t InferenceThread::num_spin_waits() noexcept {
    return s_num_spin_waits.load(std::memory_order::relaxed);
}

uint64_t InferenceThread::num_offers_served() noexcept {
    return s_num_offers_served.load(std::memory_order::relaxed);
}

uint64_t InferenceThread::num_offers_dropped() noexcept {
    return s_num_offers_dropped.load(std::memory_order::relaxed);
}

void InferenceThread::set_offer_claimed_seam(void (*seam)(void* context), void* context) noexcept {
    s_offer_claimed_context.store(context, std::memory_order::release);
    s_offer_claimed_seam.store(seam, std::memory_order::release);
}

std::chrono::nanoseconds InferenceThread::worst_pickup(anira_wait_strategy wait) noexcept {
    if (wait == ANIRA_WAIT_BLOCKING) { return k_semaphore_wake; }
#if defined(_WIN32)
    return detail::k_backoff_schedule.m_cap + k_timer_lateness;
#else
    return detail::k_backoff_schedule.m_cap;
#endif
}

double InferenceThread::worst_pickup_ms(anira_wait_strategy wait) noexcept {
    return std::chrono::duration<double, std::milli>(worst_pickup(wait)).count();
}

bool InferenceThread::any_loop_active() noexcept {
    // A relaxed read: the waits re-check between poll iterations, so a thread leaving the
    // loop is seen at the next check.
#ifdef __EMSCRIPTEN__
    // A Wasm Worker of start() enters its loop once its module is imported: it will run.
    if (s_num_active_threads.load(std::memory_order::relaxed) > 0) { return true; }
#endif
    return s_num_loop_active.load(std::memory_order::relaxed) > 0;
}

void InferenceThread::notify_work() noexcept {
#ifdef ANIRA_INFERENCE_WAKE_WORD
    // After the enqueue (or the stop flag): a parker that read the word before this increment
    // and found the queue empty sees the word changed and does not sleep.
    s_wake.fetch_add(1, std::memory_order::acq_rel);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the builtin takes an int*
    __builtin_wasm_memory_atomic_notify(reinterpret_cast<int*>(&s_wake), UINT32_MAX);
#endif
}

bool InferenceThread::has_exited() const {
    return m_has_exited.load(std::memory_order::acquire);
}

bool InferenceThread::is_in_loop() const {
    return m_in_loop.load(std::memory_order::acquire);
}

void InferenceThread::run_loop() {
#if defined(_WIN32)
    // Windows: the object's timer is this thread's for the loop's life (a host thread lent to
    // the pool included), so its backoffs, the idle wait's and the engine room's claim loop's,
    // end close to their time instead of on the system's 15.6 ms tick
    // (src/utils/HighResolutionTimer.h). The object made it; nothing here makes one.
    const detail::HighResolutionTimer::ThreadScope timer_scope(m_timer);
#endif
    // Whatever the platform allocates for this thread's chunk marks it allocates here, before the
    // first job: every job runs inside one (process_job), and none may allocate.
    ChunkMark::prime_this_thread();
    // Count this thread as inside its loop, and mark the exit on the object, on every
    // platform: natively the active count, everywhere what release_core_if_idle() and
    // (on WebAssembly) the destroy of a user-driven thread consult. A thread that takes none of
    // the queue's work is marked on the object alone: no wait and no warm-up pass may count on it.
    struct LoopGuard {
        LoopGuard(std::atomic<bool>& has_exited, std::atomic<bool>& in_loop, bool counted)
            : m_has_exited(has_exited), m_in_loop(in_loop), m_counted(counted) {
            m_has_exited.store(false, std::memory_order::release);
            m_in_loop.store(true, std::memory_order::release);
            if (m_counted) { s_num_loop_active.fetch_add(1, std::memory_order::acq_rel); }
        }
        ~LoopGuard() {
            if (m_counted) { s_num_loop_active.fetch_sub(1, std::memory_order::acq_rel); }
            m_in_loop.store(false, std::memory_order::release);
            m_has_exited.store(true, std::memory_order::release);
        }
        LoopGuard(const LoopGuard&) = delete;
        LoopGuard& operator=(const LoopGuard&) = delete;
        std::atomic<bool>& m_has_exited;
        std::atomic<bool>& m_in_loop;
        bool m_counted;
    } const loop_guard(m_has_exited, m_in_loop, takes_queue_work());
    if (!takes_queue_work()) {
        wait_for_stop();
        return;
    }
#ifndef __EMSCRIPTEN__
    if (m_wait_strategy == ANIRA_WAIT_BLOCKING) {
        run_loop_blocking();
        return;
    }
#endif
    while (!should_exit()) {
        // The wait for one job by the thread's backoff schedule (m_backoff, the library's
        // detail::k_backoff_schedule for every thread anira makes), which starts over after
        // every job.
        //
        // Last resort: nothing below may throw (a failed inference is handled inside
        // process_dequeued_inference), but an exception that still reaches the loop must not
        // end the thread through tanh-lib's thread-body handler. Logged once per prepare.
        try {
            exponential_backoff();
        } catch (const std::exception& e) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw: %s; the loop continues",
                                    e.what());
        } catch (...) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw a non-std exception; the loop "
                                    "continues");
        }
    }
#ifdef __EMSCRIPTEN__
    // This thread runs no further engine call: what its JavaScript engines built for the
    // models still loaded goes here, on its own thread, while the object still counts as
    // inside its loop (stop() waits for the Worker to leave and terminates it behind this).
    em::release_all_js_models();
#endif
}

#ifndef __EMSCRIPTEN__
void InferenceThread::run_loop_blocking() {
    while (!should_exit()) {
        // The same last resort as run_loop()'s polling loop.
        try {
            if (wait_for_job()) { process_dequeued_inference(); }
        } catch (const std::exception& e) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw: %s; the loop continues",
                                    e.what());
        } catch (...) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw a non-std exception; the loop "
                                    "continues");
        }
    }
}

bool InferenceThread::wait_for_job() {
    // How late a stop is seen by a thread asleep on the queue: the semaphore counts jobs and
    // nothing else, so the sleep ends in slices this long (a loose deadline, one sleep in the
    // kernel's own timeout each, JobQueue.h) to look at should_exit(). A job wakes the thread at
    // once; the slice is never on the pickup's path.
    static constexpr std::chrono::milliseconds k_exit_check_interval{5};
    bool counted = false;
    return detail::spin_then_block(
               [this, &counted] {
                   if (m_next_inference.try_dequeue(m_inference_data)) { return true; }
                   count_wait(s_num_blocking_waits, counted);
                   return false;
               },
               [this](std::chrono::steady_clock::time_point until) {
                   return m_next_inference.wait_dequeue_until(m_inference_data, until);
               },
               [this] { return should_exit(); },
               std::chrono::steady_clock::time_point::max(),
               k_exit_check_interval,
               m_backoff) == detail::WaitEnd::Done;
}
#endif

void InferenceThread::exponential_backoff() {
    // The thread's schedule (src/utils/Backoff.h; the library's is the one the engine room's
    // claim loop waits with too): immediate retries, paused ones, then a sleep per retry.
    detail::Backoff backoff(m_backoff);
    bool counted = false;
    while (!should_exit()) {
#ifdef ANIRA_INFERENCE_WAKE_WORD
        // Read before the dequeue: an enqueue after it bumps the word, so the park below
        // returns at once instead of missing the job.
        const uint32_t seen = s_wake.load(std::memory_order::acquire);
#endif
        if (run_next_job()) { return; }
        count_wait(s_num_spin_waits, counted);
#ifdef ANIRA_INFERENCE_WAKE_WORD
        // WebAssembly: the last phase parks on the wake word, bounded, instead of the Backoff's
        // own last phase (a wait nobody ends before its sleep): an enqueue or a stop ends this
        // one at once. Only a Worker runs run_loop(): the worklet and the main thread, which
        // may not wait, never get here.
        if (backoff.in_last_phase()) {
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the builtin's int*
            __builtin_wasm_memory_atomic_wait32(reinterpret_cast<int*>(&s_wake),
                                                static_cast<int>(seen),
                                                k_park_timeout_ns);
            continue;
        }
#endif
        backoff.pause();
    }
}

bool InferenceThread::execute() {
#if defined(_WIN32)
    // Windows: the object's timer is the calling thread's for the call (see run_loop()).
    const detail::HighResolutionTimer::ThreadScope timer_scope(m_timer);
#endif
    // A host thread that pumps this call may never have run the loop: its first access to the
    // chunk marks is made here, ahead of the job's mark (run_loop()).
    ChunkMark::prime_this_thread();
    // A thread that takes none of the queue's work runs nothing (wait_for_stop()).
    if (!takes_queue_work()) { return false; }
    return run_next_job();
}

void InferenceThread::wait_for_stop() {
    while (!should_exit()) {
#ifdef ANIRA_INFERENCE_WAKE_WORD
        // Parked on the wake word, which stop() bumps; bounded, so a missed bump costs a park.
        const uint32_t seen = s_wake.load(std::memory_order::acquire);
        if (should_exit()) { return; }
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the builtin's int*
        __builtin_wasm_memory_atomic_wait32(reinterpret_cast<int*>(&s_wake),
                                            static_cast<int>(seen),
                                            k_park_timeout_ns);
#else
        // The blocking wait's exit-check interval (wait_for_job()): a stop is seen within it.
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
#endif
    }
}

bool InferenceThread::run_next_job() {
#ifdef __EMSCRIPTEN__
    // WebAssembly: a JavaScript engine's object of a loaded model lives in the realm of the
    // thread that runs its calls, so the model's unload cannot release it from the control
    // thread. This thread releases its own here, between two jobs: one atomic load while no
    // model was unloaded since its last look (the unload bumps the wake word, so a parked
    // Worker gets here at once).
    em::release_unloaded_js_models();
#endif
    // Non-tokenized dequeue: scans all producer sub-queues, so a task enqueued
    // via any producer token is reliably found even by a single consumer, and
    // it never allocates (see issue #77).
    if (m_next_inference.try_dequeue(m_inference_data)) {
        process_dequeued_inference();
        return true;
    }
    return false;
}

void InferenceThread::process_dequeued_inference() {
    // In flight from the dequeue until this thread is done with the job and with every waiting
    // job it takes after it (declared first: it ends last, after the jobs' references were
    // dropped). A job this thread puts on a wait list counts on its own while it waits (counted
    // before the push, given back by the thread that takes it, which is in flight itself), so
    // the unload hook's wait covers it until it is run or given up.
    s_num_in_flight.fetch_add(1, std::memory_order::acq_rel);
    struct InFlight {
        InFlight() = default;
        ~InFlight() { s_num_in_flight.fetch_sub(1, std::memory_order::acq_rel); }
        InFlight(const InFlight&) = delete;
        InFlight& operator=(const InFlight&) = delete;
        InFlight(InFlight&&) = delete;
        InFlight& operator=(InFlight&&) = delete;
    } const in_flight;
    InferenceData job = std::move(m_inference_data);

    // A hybrid session's ticket (Core::run_batch): served at once on a free shared slot, or
    // dropped for the driver thread to run its chunk; never put on a wait list. A slot it held
    // serves the model's waiting jobs before it goes back.
    if (job.m_kind == InferenceData::Kind::Ticket) {
        InstanceHold hold{};
        if (!serve_ticket(job, hold)) { return; }
        InferenceData waiting = std::move(hold.m_next);
        hold.m_taken = false;
        run_held(waiting, hold, /*from_wait_list=*/true);
        return;
    }

    // A placeholder of a session's reservation (a job without a chunk,
    // Core::reserve_inference_capacity): nothing to run. Its count goes back once the job's
    // references are dropped, as process_job's guard does it, so the session never dies here;
    // the dequeue flagged its slot empty before it returned.
    if (job.m_kind == InferenceData::Kind::Placeholder) {
        const std::shared_ptr<std::atomic<int>> active = job.m_session->m_active_inferences;
        job = InferenceData{};
        active->fetch_sub(1, std::memory_order::release);
        return;
    }

    // Instance-aware dispatch: a job whose plan runs on a claimed shared instance is run only
    // with one claimed. When every instance of the model is busy the job goes on the model's
    // wait list and this thread returns to the queue: it never waits with a job in hand, so
    // the jobs of other models queued behind this one are served meanwhile. The thread that
    // holds an instance takes the waiting jobs of the model, oldest first, before it gives the
    // instance back (take_waiting); nobody polls for a released instance under either wait
    // strategy, since the releaser itself runs what waits. Every other job (a gated
    // session's, whose dispatch gate is its claim and which runs on the session's own
    // executor; a stale or uninitialised one, which runs no engine) runs at once.
    engine::Loaded* loaded = nullptr;
    InstanceWaitList* const waiting = wait_list_of(job, loaded);
    if (waiting == nullptr) {
        // This thread names the executor: a stateful worker session's own (its chunks run one at a
        // time: a Hard stream's gate makes this thread its one caller, a session without one has
        // one chunk), any other job's the claim loop on the shared slots, never an own executor
        // beside them, which is the driver thread's.
        process_job(
            job,
            job.m_session->inference_threads_run_own_executor() ? Core::k_own : Core::k_unclaimed,
            nullptr);
        return;
    }
    InstanceHold hold{.m_waiting = waiting, .m_loaded = loaded};
    // Whether the job in hand was taken from the wait list: a thread told to stop gives such a
    // job up instead of running it, so a stop never waits for more than the inferences already
    // inside an engine.
    bool from_wait_list = false;
    const bool claimed = loaded->try_claim(hold.m_instance);
    if (!claimed || waiting->has_waiting()) {
        // The job goes on the list: no instance is free, or older jobs of the model wait (the
        // oldest runs first and this one queues behind it, so the model's jobs run in the
        // order they were dequeued). Counted on the list first, claimed again after: a holder
        // that released its instance between the failed claim above and the push either is
        // seen by this claim, or sees the push in its own look after the release (both
        // sequentially consistent), so the job never waits while an instance is free. From the
        // push on another thread may take the job, finish it and let its session's release
        // proceed, which frees the plan slots that hold the model and its list: the session's
        // count is held once more until this thread is done with them (the release waits for
        // it; a job taken here holds its own session), and so is the count of the job's plan
        // slot, which says on its own that an inference thread still needs the slot's model
        // and list (a job taken here counts on its own slot, over the same model and list).
        const std::shared_ptr<std::atomic<int>> active = job.m_session->m_active_inferences;
        SessionElement::PlanSlot* const slot = job.m_thread_safe_struct->m_slot;
        active->fetch_add(1, std::memory_order::seq_cst);
        slot->retain_chunk();
        s_num_in_flight.fetch_add(1, std::memory_order::acq_rel);
        waiting->push(std::move(job));
        const bool taken = (claimed || loaded->try_claim(hold.m_instance)) &&
                           take_waiting(*waiting, *loaded, hold.m_instance, job);
        slot->release_chunk();
        active->fetch_sub(1, std::memory_order::release);
        if (!taken) { return; }
        from_wait_list = true;
    }
    run_held(job, hold, from_wait_list);
}

void InferenceThread::run_held(InferenceData& job, InstanceHold& hold, bool from_wait_list) {
    while (true) {
        // process_job takes the next waiting job into the hold (or gives the instance back)
        // before its job stops counting, on every path out of it, a throw included.
        try {
            process_job(job,
                        from_wait_list && should_exit() ? Core::k_given_up : hold.m_instance,
                        &hold);
        } catch (const std::exception& e) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw: %s; the loop continues",
                                    e.what());
        } catch (...) {
            ANIRA_LOG_RT_ERROR_ONCE(RtSite::InferenceThreadBodyThrew,
                                    log_group::k_scheduler,
                                    "inference thread body threw a non-std exception; the loop "
                                    "continues");
        }
        if (!hold.m_taken) { return; }
        job = std::move(hold.m_next);
        hold.m_taken = false;
        from_wait_list = true;
    }
}

bool InferenceThread::serve_ticket(InferenceData& ticket, InstanceHold& hold) {
    // The ticket's counts (on its plan slot, on its session) go back on every path, last, as a
    // job's do: the slot, its model and its wait list stay alive until then, and a release's
    // drain waits for it (Core::release_ticket).
    struct TicketGuard {
        explicit TicketGuard(InferenceData& data) noexcept : m_data(data) {}
        ~TicketGuard() { Core::release_ticket(m_data); }
        TicketGuard(const TicketGuard&) = delete;
        TicketGuard& operator=(const TicketGuard&) = delete;
        TicketGuard(TicketGuard&&) = delete;
        TicketGuard& operator=(TicketGuard&&) = delete;
        InferenceData& m_data;
    } const guard(ticket);
    const std::shared_ptr<SessionElement>& session = ticket.m_session;
    const InferenceData::Ticket named = ticket.m_ticket;
    const auto drop = [] {
#ifdef ANIRA_TEST_SEAMS
        s_num_offers_dropped.fetch_add(1, std::memory_order::relaxed);
#endif
        return false;
    };
    // A look at the struct's word alone before anything is claimed: a session that does not run
    // any more, a chunk the driver thread claimed already (it runs every chunk of its call no
    // inference thread took), or a struct that holds another formation now (the ticket outlived
    // its chunk) has nothing for this thread. Nothing of the chunk is read before the claim
    // below: it may be the driver thread's.
    SessionElement::ThreadSafeStruct* const named_chunk =
        session->ticket_chunk(named.m_entry, named.m_sequence);
    if (named_chunk == nullptr) { return drop(); }
    SessionElement::ThreadSafeStruct& chunk = *named_chunk;
    // The plan's pooled model, through the ticket's slot (which its count keeps): a hybrid
    // plan's handle claims a shared slot of it, as a worker job does.
    SessionElement::PlanSlot& slot = *named.m_slot;
    if (slot.m_waiting == nullptr || slot.m_prepared == nullptr ||
        !slot.m_prepared->claims_instance()) {
        return drop();
    }
    engine::Loaded& loaded = slot.m_prepared->loaded();
    uint32_t instance = 0;
    // Only at once: no free slot, and the ticket is dropped, never put on the wait list.
    if (!loaded.try_claim(instance)) { return drop(); }
    hold.m_waiting = slot.m_waiting.get();
    hold.m_loaded = &loaded;
    hold.m_instance = instance;
    // The slot this thread holds now goes back as a holder's does, the waiting jobs taken first
    // (#197's release-then-look), so a job pushed while it was held is never stranded.
    const auto give_back = [this, &hold] {
        hold.m_taken = take_waiting(*hold.m_waiting, *hold.m_loaded, hold.m_instance, hold.m_next);
        return hold.m_taken;
    };
#ifdef ANIRA_TEST_SEAMS
    if (void (*const seam)(void*) = s_offer_claimed_seam.load(std::memory_order::acquire);
        seam != nullptr) {
        seam(s_offer_claimed_context.load(std::memory_order::acquire));
    }
#endif
    // Jobs of the model that wait for a slot go first (no precedence for a ticket), and a chunk
    // the driver thread claimed meanwhile is its own.
    if (slot.m_waiting->has_waiting() || !chunk.m_completion.claim_for_pool(named.m_sequence)) {
        static_cast<void>(drop());
        return give_back();
    }
    // The chunk is this thread's from the claim. A struct whose sequence wrapped onto a later
    // formation of another plan (serve_ticket's doc) is not run on the slot of the ticket's
    // model: it is a dropped hop, as a job the queue refused is (ANIRA_ERROR_CAPACITY in the
    // handler's rt_error), and completes as zeros, which gives its count on its own plan slot
    // back; the driver thread collects its silence at its stream position.
    if (chunk.m_slot != named.m_slot) {
        static_cast<void>(drop());
        static_cast<void>(session->m_rt->record_drop());
        session->complete_with_zeros(session->m_struct_pool[named.m_entry]);
        return give_back();
    }
#ifdef ANIRA_TEST_SEAMS
    s_num_offers_served.fetch_add(1, std::memory_order::relaxed);
#endif
    // With the chunk its plan slot is this thread's (the chunk counts on it from its
    // formation): the inference on the claimed slot, unless a reset made the chunk
    // stale meanwhile (its result would be discarded), then DONE, which releases the
    // semaphore for a driver thread asleep on it. Behind it the chunk is the driver thread's
    // again, to collect and form anew: nothing of it is touched any more.
    SessionElement::PlanSlot* const chunk_slot = chunk.take_slot();
    const bool stale =
        chunk.m_dispatch_generation != session->m_generation.load(std::memory_order::seq_cst);
    if (!stale) {
        const engine::StopSignal stop{
            .m_stopping =
                [](const void* thread) noexcept {
                    return static_cast<const InferenceThread*>(thread)->should_exit();
                },
            .m_context = this};
        // The chunk's inference runs inside this thread's mark of the session, as a job's does
        // (process_job); the ticket's guard holds the session beyond it.
        const ChunkMark mark(*session);
        Core::run_inference(session, chunk, chunk_slot, instance, stop);
    }
    chunk.m_completion.complete();
    // As a worker job's holder ends: the model's next waiting job taken before the slot goes
    // back, then the chunk's count on its plan slot, then (the guard) the ticket's counts.
    const bool taken = give_back();
    if (chunk_slot != nullptr) { chunk_slot->release_chunk(); }
    return taken;
}

InstanceWaitList* InferenceThread::wait_list_of(const InferenceData& job, engine::Loaded*& loaded) {
    const std::shared_ptr<SessionElement>& session = job.m_session;
    const SessionElement::ThreadSafeStruct& chunk = *job.m_thread_safe_struct;
    // A stale or uninitialised job runs no engine (process_job skips it): no instance needed.
    if (chunk.m_dispatch_generation != session->m_generation.load(std::memory_order::seq_cst) ||
        !session->m_initialized.load(std::memory_order::seq_cst)) {
        return nullptr;
    }
    // The slot the chunk was stamped with, which the chunk counts on until its job ends: never
    // the session's table.
    if (chunk.m_slot == nullptr) { return nullptr; }
    const SessionElement::PlanSlot& slot = *chunk.m_slot;
    if (slot.m_waiting == nullptr || slot.m_prepared == nullptr ||
        !slot.m_prepared->claims_instance()) {
        return nullptr;
    }
    loaded = &slot.m_prepared->loaded();
    return slot.m_waiting.get();
}

bool InferenceThread::take_waiting(InstanceWaitList& waiting,
                                   engine::Loaded& loaded,
                                   uint32_t& instance,
                                   InferenceData& job) noexcept {
    while (true) {
        if (waiting.pop(job)) {
            // The job's own count while it waited: this thread, in flight itself, carries it on.
            s_num_in_flight.fetch_sub(1, std::memory_order::acq_rel);
            return true;
        }
        // Nothing waits: give the instance back, then look once more. A job pushed after the
        // pop above whose own claim failed because this thread still held the instance is seen
        // here (the release and the look are sequentially consistent, as are the push and the
        // claim of the job's thread); then claim again and take it, unless another thread
        // claimed first and will.
        loaded.release(instance);
        if (!waiting.has_waiting() || !loaded.try_claim(instance)) { return false; }
    }
}

void InferenceThread::process_job(InferenceData& job, uint32_t instance, InstanceHold* hold) {
    // The job's references (the session, the struct) are dropped at every exit below, a throw
    // included, BEFORE the session's in-flight count is decremented, on the counter this
    // thread holds beside the session, so that the zero Core::drain_inference_queue waits for
    // means no inference thread holds the session any more: the session dies on the control
    // thread that released it, never here. The count was taken at the enqueue and travels with
    // a job that waited on a wait list, so a laggard (a thread that dequeued the job before the
    // drain looked and was preempted, or a job still waiting for an instance) is waited for
    // like any other worker; and the job's session and struct never linger in `job` past it.
    // A thread that holds an instance of the job's model takes the model's next waiting job,
    // or gives the instance back, first (take_waiting): while the job counts, its session
    // cannot be released, so the plan slot's model and wait list are alive for that step.
    // The chunk's plan slot is the job's from here: taken off the chunk while the chunk is this
    // thread's (ahead of its done signal, after which the driver thread may stamp it anew), used
    // for the engine call, and its count given back at every exit, behind that same step and
    // ahead of the session's count, which keeps the slot's owner alive.
    const std::shared_ptr<std::atomic<int>> active = job.m_session->m_active_inferences;
    struct JobGuard {
        JobGuard(InferenceData& data, std::atomic<int>& counter, InstanceHold* hold) noexcept
            : m_data(data)
            , m_counter(counter)
            , m_hold(hold)
            , m_slot(data.m_thread_safe_struct->take_slot()) {}
        ~JobGuard() {
            if (m_hold != nullptr) {
                m_hold->m_taken = take_waiting(*m_hold->m_waiting,
                                               *m_hold->m_loaded,
                                               m_hold->m_instance,
                                               m_hold->m_next);
            }
            m_data = InferenceData{};
            if (m_slot != nullptr) { m_slot->release_chunk(); }
            m_counter.fetch_sub(1, std::memory_order::release);
        }
        JobGuard(const JobGuard&) = delete;
        JobGuard& operator=(const JobGuard&) = delete;
        InferenceData& m_data;
        std::atomic<int>& m_counter;
        InstanceHold* m_hold;
        SessionElement::PlanSlot* m_slot;
    } const guard(job, *active, hold);
    const std::shared_ptr<SessionElement>& session = job.m_session;
    const std::shared_ptr<SessionElement::ThreadSafeStruct>& thread_safe_struct =
        job.m_thread_safe_struct;
    // This thread runs a chunk of the session from here: a control entry of the session's handler
    // called inside it (from a processor's inference hook, an engine's call) is refused instead of
    // waiting for the chunk (ChunkMark). Declared behind the guard, so it ends before the guard
    // drops the job's hold on the session.
    const ChunkMark mark(*session);

    // Whether the struct's done signal was published: a struct is signalled exactly once,
    // whatever path it takes (a second signal would let a later try_acquire succeed for a
    // struct nobody dispatched).
    bool signalled = false;
    // The token of the dispatch gate this job holds (a gated session's chunk; unused
    // otherwise), read ahead of the done signal: behind it the struct is the driver thread's
    // again, to collect and to form the next chunk in, and every release below hands the token
    // back without reading the struct once more.
    const uint64_t gate_token = thread_safe_struct->m_dispatch_epoch;
    // What the engine call's claim loop and the record of a given-up job ask: whether this
    // thread was told to stop.
    const engine::StopSignal stop{
        .m_stopping =
            [](const void* thread) noexcept {
                return static_cast<const InferenceThread*>(thread)->should_exit();
            },
        .m_context = this};
    try {
        // A wait-free reset (Core::reset_session) bumps the session generation. A
        // dispatch whose stamp is now stale would have its output discarded anyway, so
        // skip the model — but still publish the completion signal a run would have set,
        // so the driver thread's Core::reclaim_stale_structs() can return this struct to
        // the free pool. For a gated task the skipped dispatch still ends its
        // turn on the chain (release + dispatch-next), exactly like a completed one — a
        // skip path that missed the continuation would leave the gate wedged forever.
        const bool stale = thread_safe_struct->m_dispatch_generation !=
                           session->m_generation.load(std::memory_order::seq_cst);

        if (stale || session->m_initialized.load(std::memory_order::seq_cst)) {
            // A live chunk's inference runs here, through the body every inference runs
            // through, on the instance claimed for the job (or none): it never throws for a
            // failed hook or engine, the chunk delivers zeros then.
            if (!stale) {
                Core::run_inference(session, *thread_safe_struct, guard.m_slot, instance, stop);
            }
            // The done signal: DONE in the chunk's completion word, and the semaphore's release
            // only when the driver thread registered as its waiter.
            thread_safe_struct->m_completion.complete();
            signalled = true;
            // A gated session: this task is fully done (its state write has
            // completed, or it was skipped), so release the dispatch slot and hand the next
            // pending task to the pool. Only one task per session is ever in flight, keeping
            // execution in order and mutually exclusive with no spinning.
            if (session->has_dispatch_gate()) {
                session->hard_stream().release_dispatch(gate_token);
                dispatch_next_pending(session);
            }
        } else {
            // Session momentarily uninitialized (prepare/release drain in progress).
            // Complete as silence so the struct is not stranded without a completion
            // signal, and end the gated task's turn on the chain without a successor:
            // the chain stops here. That is what the flag is for in this branch, and all it
            // is for: a successor would only travel through the inference queue to be
            // completed as zeros by the drain or by a job like this one, and the drain would
            // wait for each, while the drainer takes what stays parked in one step
            // (force_reset_dispatch_chain in prepare, the loop of release_session).
            //
            // The flag is NOT what makes a drain safe, and a dispatch needs no test of it for
            // that. The count is: every dispatch counts its chunk on m_active_inferences
            // before the enqueue (dispatch_next_pending, Core::enqueue_inference_or_drop),
            // and the job that dispatches still holds its own count, which the guard above
            // gives back behind this body. So Core::drain_inference_queue, which returns at a
            // count of zero, never reads zero between the end of a job and the count of its
            // successor. The end of a job and the stale skip above dispatch on that ground
            // alone, into a drain's window too, and no test is missing there.
            // Once the flag is false it stays false for the job's life: it is set again
            // behind the drain, which waits for the job.
            session->complete_with_zeros(thread_safe_struct);
            signalled = true;
            if (session->has_dispatch_gate()) {
                session->hard_stream().release_dispatch(gate_token);
            }
        }
    } catch (...) {
        // Last resort (Core::run_inference catches what the model throws): a struct is never
        // stranded without its done signal, and never signalled twice. The gated task's
        // turn on the chain ends here as at the end of a job: the gate is freed and the next
        // parked chunk dispatched, so the chunks behind this one do not wait for the driver
        // thread's next call. The test of the flag is the one of the branch above, for its
        // reason alone: the chain stops at a session that is uninitialised by now, whose
        // parked chunks its drainer takes. The dispatch would be safe without the test: this
        // job still counts on the session (see there).
        if (!signalled) {
            session->complete_with_zeros(thread_safe_struct);
            if (session->has_dispatch_gate()) {
                session->hard_stream().release_dispatch(gate_token);
                if (session->m_initialized.load(std::memory_order::seq_cst)) {
                    dispatch_next_pending(session);
                }
            }
            if (session->m_rt->record(ANIRA_ERROR_ENGINE)) {
                ANIRA_LOG_RT_ERROR(log_group::k_scheduler,
                                   "inference failed in session %d: an exception escaped the "
                                   "dispatch; delivering zeros",
                                   session->m_session_id);
            }
        }
    }
}
void InferenceThread::dispatch_next_pending(const std::shared_ptr<SessionElement>& session) {
    // Until a chunk is in the inference queue (the gate stays busy with it) or nothing is
    // parked: a chunk the queue refuses is dropped, the gate freed, and the pending queue looked
    // at again, which is what every release of the gate owes while the session runs
    // (HardStream::try_acquire_next_dispatch). To leave behind the freed gate would keep
    // the chunks behind the dropped one parked until the driver thread's next call. One turn
    // per parked chunk. Their number is not fixed at the entry here, as it is when the driver
    // thread runs this loop (Core::try_dispatch_stateful): that thread can park more while
    // this one loops. Never more than the struct pool holds at once, though: it forms a chunk
    // only in a free struct, and gets a dropped chunk's struct back only by collecting it.
    while (auto next = session->hard_stream().try_acquire_next_dispatch()) {
        // The gate's token, ahead of the chunk's done signal on the drop path below.
        const uint64_t gate_token = next->m_dispatch_epoch;
        // Safe to use the session's producer token here: the dispatch gate
        // guarantees only one thread at a time enqueues for this session,
        // and its acquire/release ordering publishes the token's state. Counted
        // before it is in the queue (the drain's rule); a drop gives the count back.
        session->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
        if (m_next_inference.try_enqueue(session->m_producer_token,
                                         InferenceData{.m_session = session,
                                                       .m_thread_safe_struct = next,
                                                       .m_kind = InferenceData::Kind::Job})) {
            notify_work();
            return;
        }
        // The task completes as zeros at its stream position, keeping
        // the output time-aligned instead of stalling the session: a dropped hop,
        // ANIRA_ERROR_CAPACITY in the handler's rt_error.
        session->m_active_inferences->fetch_sub(1, std::memory_order::release);
        static_cast<void>(session->m_rt->record_drop());
        ANIRA_LOG_RT_ERROR_ONCE(RtSite::NextDispatchDropped,
                                log_group::k_scheduler,
                                "Could not enqueue next inference! "
                                "Dropping the inference and zero-filling its output.");
        session->complete_with_zeros(next);
        session->hard_stream().release_dispatch(gate_token);
    }
}

}  // namespace scheduler

}  // namespace anira
