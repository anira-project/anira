#include "InferenceThread.h"

#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/thread.h>
#include <tanh/core/threading/Thread.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <ratio>
#include <thread>

#include "../capi/thread_policy.h"
#include "../engines/Adapter.h"
#include "../utils/Backoff.h"
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "ChunkMark.h"
#include "Core.h"
#include "JobTable.h"
#include "RunList.h"
#include "RunLists.h"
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
// Process-wide count of every thread inside run_loop() right now, whatever work it takes: each
// reads the core's run lists, so the core is not freed while one runs (Core::release_core_if_idle).
std::atomic<unsigned int> s_num_loops{0};
// Process-wide count of threads inside run_loop() right now that take NORMAL work alone (on the
// NORMAL list's semaphore): what a NORMAL Async handler's warm-up pass counts on while NORMAL
// units go to that semaphore (RunLists::route).
std::atomic<unsigned int> s_num_normal_only_loops{0};

/// The counts of a thread that leaves its loop: the loops, the REALTIME takers' (`realtime`), the
/// threads that take NORMAL work alone (`normal_only`). Once per entry: the loop guard's
/// destructor, or the termination of a Worker that did not leave (InferenceThread::stop).
void leave_loop_counts(bool realtime, bool normal_only) noexcept {
    if (normal_only) { s_num_normal_only_loops.fetch_sub(1, std::memory_order::acq_rel); }
    if (realtime) { s_num_loop_active.fetch_sub(1, std::memory_order::acq_rel); }
    s_num_loops.fetch_sub(1, std::memory_order::acq_rel);
}

// Process-wide count of inferences in flight: a thread holds one from its pick of a chunk to
// the chunk's end (InferenceThread::run_taken), idle threads none. The unload hook waits on it.
std::atomic<unsigned int> s_num_in_flight{0};
// Process-wide counts of the waits of idle threads for work, by strategy (test seams that count
// only in a build with tests, ANIRA_TEST_SEAMS; InferenceThread::num_blocking_waits /
// num_spin_waits): one per wait, a spin-then-block one or a backoff, whose first look found no
// work.
std::atomic<uint64_t> s_num_blocking_waits{0};
std::atomic<uint64_t> s_num_spin_waits{0};
#ifdef ANIRA_TEST_SEAMS
/// The pass-over seam (InferenceThread::set_pass_over_seam) and its context.
std::atomic<void (*)(void*)> s_pass_over_seam{nullptr};
std::atomic<void*> s_pass_over_context{nullptr};
/// The loop-entry seam (InferenceThread::set_loop_entry_seam) and its context.
std::atomic<void (*)(void*) noexcept> s_loop_entry_seam{nullptr};
std::atomic<void*> s_loop_entry_context{nullptr};
#endif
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
// One wake of a thread asleep on a semaphore, from the release to its return: 0.1 ms, above every
// p99 pickup anira_backoff_probe measured on CI's seven legs for a thread that blocked 0.1 or 1 ms
// on the job queue's semaphore before the run list (ANIRA_WAIT_BLOCKING, build_benchmark run
// 50841701910 at 1addebf5:
// at most 84 us, on the macOS virtual machine; the table in docs/sphinx/usage/context.rst). After
// 10 ms to 1 s idle four legs took longer (up to 162 us): the value is optimistic, since a margin
// too large only adds latency. What InferenceThread::worst_pickup gives under BLOCKING, on every
// platform.
constexpr std::chrono::microseconds k_semaphore_wake{100};
#if defined(_WIN32)
// What Windows adds to the pickup under ANIRA_WAIT_SPIN_BACKOFF: a sleep on the thread's
// high-resolution waitable timer (#282) ends about half a millisecond after its time, so a
// chunk that arrives during a sleep of the last phase waits that much past the backoff's cap.
// anira_backoff_probe's p99 pickup of the library's schedule on CI's Windows images was 474 to
// 539 us after 0.1 ms to 1 s idle (run 50841701910 at 1addebf5). The margin there is 500 us, the
// maintainer's choice, a little under x86_64's p99: 400 us beside the cap's 100 us. What
// InferenceThread::worst_pickup adds under SPIN_BACKOFF on Windows.
constexpr std::chrono::microseconds k_timer_lateness{400};
#endif
// How long a loop whose reader slot another user holds (a host's execute() that passed its check
// before the loop began) sleeps before its next look: a pick or more. Emscripten spins a sleep
// this short (emscripten_thread_sleep spins what is left below 0.1 ms); the other user runs on
// another thread there, so the spin only bounds the loop's rounds.
constexpr std::chrono::microseconds k_busy_slot_pause{100};
#ifdef __EMSCRIPTEN__
// The active count on WebAssembly: threads between start() and stop(), maintained on the
// main instance, since the Worker enters run_loop() asynchronously (see
// get_num_active_threads()).
std::atomic<unsigned int> s_num_active_threads{0};
#endif
#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
#define ANIRA_INFERENCE_WAKE_WORD 1
// The wake word (notify_work()): bumped after every post and at every stop, parked on by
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

InferenceThread::InferenceThread(RunLists& lists,
                                 anira_wait_strategy wait_strategy,
                                 ThreadGroup group,
                                 uint32_t work_classes,
                                 const std::optional<anira_thread_policy>& policy,
                                 const detail::BackoffSchedule& backoff)
    : m_lists(lists)
    , m_object(lists)
    , m_realtime_reader(lists.m_realtime)
    , m_normal_reader(lists.m_normal)
    , m_wait_strategy(wait_strategy)
    , m_group(group)
    , m_policy(policy.value_or(capi::resolved_policy(ANIRA_THREAD_POLICY_INIT, group)))
    , m_work_classes(work_classes)
    , m_backoff(backoff) {}

InferenceThread::~InferenceThread() {
    stop();
    if (m_counted) { post(m_lists.count_thread(m_work_classes, /*joins=*/false)); }
    // Behind the join, the members: the reader slots go back (their next users start after this
    // one ended), and last the object's count among the lists' users (m_object, declared ahead
    // of them).
}

void InferenceThread::enter_lists() noexcept {
    if (m_counted) { return; }
    m_counted = true;
    post(m_lists.count_thread(m_work_classes, /*joins=*/true));
}

void InferenceThread::post(const RunLists::Posts& posts) noexcept {
    if (posts.m_realtime == 0 && posts.m_normal == 0) { return; }
    m_lists.m_realtime.post(posts.m_realtime);
    m_lists.m_normal.post(posts.m_normal);
    notify_work();
}

#ifndef __EMSCRIPTEN__
bool InferenceThread::start() {
    // The group's name and the policy (a refused level is tanh-lib's Warning, group thl.thread,
    // from the thread itself); the thread reads back what it got before its loop.
    const thl::core::ThreadOptions options{.m_policy = capi::to_thread_policy(m_policy),
                                           .m_name = thread_name(m_group)};
    // False when already running or when the OS refused the thread; the caller decides.
    if (!m_thread.start(options, [this](const thl::core::Thread&) {
            m_granted = thl::core::Thread::current_state();
            run_loop();
        })) {
        return false;
    }
    // is_running() is set by the start itself, before the thread's body runs. Wait until the
    // thread is inside run_loop() (or already left it): a session prepared after this returns
    // finds a thread able to take its chunks, the warm-up pass's (Core::warm_up_plan) and the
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
    // Counted as a thread that will run REALTIME work only when it takes it (run_loop()).
    if (takes_realtime_work()) { s_num_active_threads.fetch_add(1, std::memory_order::relaxed); }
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
        // Inside the loop: the flag and the notify bring it out once its current chunk is done,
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
        const bool left = em::has_left(worker);
        em::terminate_worker(worker, left);
        // Terminated inside its loop, the Worker never runs its loop guard's destructor: its
        // counts drop here, once (the guard's destructor and this exchange the one in-loop mark),
        // so that no wait and no warm-up counts on a thread that is gone, and it counts as exited
        // (anira_inference_thread_has_exited, which a destroy waits for).
        if (!left) {
            if (m_in_loop.exchange(false, std::memory_order::acq_rel)) {
                leave_loop_counts(takes_realtime_work(), takes_normal_work_alone());
            }
            m_has_exited.store(true, std::memory_order::release);
        }
    }
    if (m_is_running.exchange(false, std::memory_order::acq_rel) && takes_realtime_work()) {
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

unsigned int InferenceThread::get_num_loops() {
    return s_num_loops.load(std::memory_order::acquire);
}

unsigned int InferenceThread::get_num_normal_only_loops() {
    return s_num_normal_only_loops.load(std::memory_order::acquire);
}

uint64_t InferenceThread::num_blocking_waits() noexcept {
    return s_num_blocking_waits.load(std::memory_order::relaxed);
}

uint64_t InferenceThread::num_spin_waits() noexcept {
    return s_num_spin_waits.load(std::memory_order::relaxed);
}

void InferenceThread::set_pass_over_seam(void (*seam)(void* context), void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    // The seam off first, then the context, then the seam: a thread that loads a seam loads the
    // context stored with it, or no seam.
    s_pass_over_seam.store(nullptr, std::memory_order::release);
    s_pass_over_context.store(context, std::memory_order::release);
    s_pass_over_seam.store(seam, std::memory_order::release);
#else
    static_cast<void>(seam);
    static_cast<void>(context);
#endif
}

void InferenceThread::set_loop_entry_seam(void (*seam)(void* context) noexcept,
                                          void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_loop_entry_seam.store(nullptr, std::memory_order::release);
    s_loop_entry_context.store(context, std::memory_order::release);
    s_loop_entry_seam.store(seam, std::memory_order::release);
#else
    static_cast<void>(seam);
    static_cast<void>(context);
#endif
}

InferenceThread::PassOverSeam InferenceThread::pass_over_seam() noexcept {
#ifdef ANIRA_TEST_SEAMS
    return {.m_seam = s_pass_over_seam.load(std::memory_order::acquire),
            .m_context = s_pass_over_context.load(std::memory_order::acquire)};
#else
    return {};
#endif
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
    // loop is seen at the next check. A thread that start() started is counted by the time
    // start() returns: it counts itself before the in-loop mark start() acquires (run_loop()),
    // so a _wait twin that checks once, right after the prepare that started it, sees it.
#ifdef __EMSCRIPTEN__
    // A Wasm Worker of start() enters its loop once its module is imported: it will run.
    if (s_num_active_threads.load(std::memory_order::relaxed) > 0) { return true; }
#endif
    return s_num_loop_active.load(std::memory_order::relaxed) > 0;
}

void InferenceThread::notify_work() noexcept {
#ifdef ANIRA_INFERENCE_WAKE_WORD
    // After the post (or the stop flag): a parker that read the word before this increment and
    // found nothing to start sees the word changed and does not sleep.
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
    // first chunk: every chunk runs inside one (run_taken), and none may allocate. Its reader
    // slot of the run list the object holds already (made on the control thread).
    ChunkMark::prime_this_thread();
    // Count this thread as inside its loop, and mark the exit on the object, on every
    // platform: natively the active count, everywhere what release_core_if_idle() and
    // (on WebAssembly) the destroy of a user-driven thread consult. A thread that takes no
    // REALTIME work counts among the loops alone (get_num_loops()): no wait and no Hard warm-up
    // pass may count on it; one that takes NORMAL work alone counts for a NORMAL Async handler's
    // warm-up too, while NORMAL units go to its semaphore (get_num_normal_only_loops()).
    // The count first, the in-loop mark behind it (a release): start() returns once it reads the
    // mark (an acquire), so a _wait twin or a warm-up called right after the prepare that started
    // the thread finds it counted. Marked first, a thread taken off its CPU between the two left
    // start() returned and the count at 0, and every _wait twin refused INVALID_STATE meanwhile.
    struct LoopGuard {
        LoopGuard(std::atomic<bool>& has_exited,
                  std::atomic<bool>& in_loop,
                  bool counted,
                  bool normal_only)
            : m_has_exited(has_exited)
            , m_in_loop(in_loop)
            , m_counted(counted)
            , m_normal_only(normal_only) {
            s_num_loops.fetch_add(1, std::memory_order::acq_rel);
            if (m_counted) { s_num_loop_active.fetch_add(1, std::memory_order::acq_rel); }
            if (m_normal_only) { s_num_normal_only_loops.fetch_add(1, std::memory_order::acq_rel); }
#ifdef ANIRA_TEST_SEAMS
            if (void (*const seam)(void*) noexcept =
                    s_loop_entry_seam.load(std::memory_order::acquire);
                seam != nullptr) {
                seam(s_loop_entry_context.load(std::memory_order::acquire));
            }
#endif
            m_has_exited.store(false, std::memory_order::release);
            m_in_loop.store(true, std::memory_order::release);
        }
        ~LoopGuard() {
            // The counts drop once: here, or (WebAssembly) at the termination of a Worker that
            // did not leave its loop, whichever clears the in-loop mark first (stop()).
            if (m_in_loop.exchange(false, std::memory_order::acq_rel)) {
                leave_loop_counts(m_counted, m_normal_only);
            }
            m_has_exited.store(true, std::memory_order::release);
        }
        LoopGuard(const LoopGuard&) = delete;
        LoopGuard& operator=(const LoopGuard&) = delete;
        std::atomic<bool>& m_has_exited;
        std::atomic<bool>& m_in_loop;
        bool m_counted;
        bool m_normal_only;
    } const loop_guard(m_has_exited, m_in_loop, takes_realtime_work(), takes_normal_work_alone());
#ifndef __EMSCRIPTEN__
    if (m_wait_strategy == ANIRA_WAIT_BLOCKING) {
        run_loop_blocking();
        wake_behind_the_loop();
        return;
    }
#endif
    while (!should_exit()) {
        // The wait for one chunk by the thread's backoff schedule (m_backoff, the library's
        // detail::k_backoff_schedule for every thread anira makes), which starts over after
        // every chunk.
        //
        // Last resort: nothing below may throw (a failed inference is handled inside
        // run_taken), but an exception that still reaches the loop must not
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
    wake_behind_the_loop();
#ifdef __EMSCRIPTEN__
    // This thread runs no further engine call: what its JavaScript engines built for the
    // models still loaded goes here, on its own thread, while the object still counts as
    // inside its loop (stop() waits for the Worker to leave and terminates it behind this).
    em::release_all_js_models();
#endif
}

void InferenceThread::wake_behind_the_loop() noexcept {
    // A unit this thread added for itself without a wake (its own post behind a chunk, a pick's
    // give-back), which a stop left it no turn to take: one thread asleep on its semaphore takes
    // it now rather than at the end of its slice. No system call while none sleeps there.
    sleep_list().wake(1);
}

#ifndef __EMSCRIPTEN__
void InferenceThread::run_loop_blocking() {
    while (!should_exit()) {
        // The same last resort as run_loop()'s polling loop.
        try {
            if (wait_for_unit()) { static_cast<void>(pick_and_run(/*looping=*/true)); }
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

bool InferenceThread::wait_for_unit() {
    // How late a stop is seen by a thread asleep on the run list's semaphore: the semaphore
    // counts chunks and nothing else, so the sleep ends in slices this long (a loose deadline,
    // one sleep in the kernel's own timeout each) to look at should_exit(). A post wakes the
    // thread at once; the slice is never on the pickup's path.
    static constexpr std::chrono::milliseconds k_exit_check_interval{5};
    bool counted = false;
    return detail::spin_then_block(
               [this, &counted] {
                   if (sleep_list().try_take_unit()) { return true; }
                   count_wait(s_num_blocking_waits, counted);
                   return false;
               },
               [this](std::chrono::steady_clock::time_point until) {
                   return sleep_list().take_unit_until(until);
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
        // Read before the look: a post after it bumps the word, so the park below returns at
        // once instead of missing the chunk.
        const uint32_t seen = s_wake.load(std::memory_order::acquire);
#endif
        if (run_next_chunk(/*looping=*/true)) { return; }
        count_wait(s_num_spin_waits, counted);
#ifdef ANIRA_INFERENCE_WAKE_WORD
        // WebAssembly: the last phase parks on the wake word, bounded, instead of the Backoff's
        // own last phase (a wait nobody ends before its sleep): a post or a stop ends this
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
    // chunk marks is made here, ahead of the chunk's mark (run_loop()). The object's reader
    // slots of the run lists it reads through were made with the object.
    ChunkMark::prime_this_thread();
    // An object whose own loop runs runs nothing here: its loop is the object's one user of its
    // reader slots.
    if (is_in_loop()) { return false; }
    return run_next_chunk(/*looping=*/false);
}

bool InferenceThread::run_next_chunk(bool looping) {
#ifdef __EMSCRIPTEN__
    // WebAssembly: a JavaScript engine's object of a loaded model lives in the realm of the
    // thread that runs its calls, so the model's unload cannot release it from the control
    // thread. This thread releases its own here, between two chunks: one atomic load while no
    // model was unloaded since its last look (the unload bumps the wake word, so a parked
    // Worker gets here at once). No unit to take: the list is looked at on every wake.
    em::release_unloaded_js_models();
    return pick_and_run(looping);
#else
    // Holding a unit, the thread finds a chunk to start, or the unit was a spurious one
    // (RunList.h).
    if (!sleep_list().try_take_unit()) { return false; }
    return pick_and_run(looping);
#endif
}

bool InferenceThread::pick_and_run(bool looping) {
    Taken taken;
    if (!pick(taken, looping)) { return false; }
    run_taken(taken, looping);
    return true;
}

bool InferenceThread::pick(Taken& taken, bool looping) {
    bool took = false;
    // What each pick owes the units' count (Owed) and whether it may stand for the other
    // class's work (Taken::m_owed_across), settled once both picks are done: a unit the REALTIME
    // pick owes is never left for this thread's next look while it runs a NORMAL chunk.
    Owed realtime_owed = Owed::Nothing;
    Owed normal_owed = Owed::Nothing;
    bool realtime_across = false;
    bool normal_across = false;
    if (takes_realtime_work()) {
        // REALTIME work first, Async chunks within the Hard reserve; then NORMAL work while its
        // units come to this semaphore (RunLists::normal_on_realtime), within the reserve too.
        // Not after a pick refused for its busy reader slot (UnitToASleeper): the slot's other
        // user picks the NORMAL list next as well, and this loop sleeps through that pick, which
        // it must not do with a chunk in hand.
        took = m_lists.m_realtime.take(m_realtime_reader.get(), taken, &m_lists.m_reserve);
        realtime_owed = taken.m_owed;
        realtime_across = taken.m_owed_across;
        // A take while the REALTIME list showed nothing else that may start: the unit this pick
        // came with may have stood for NORMAL work that rides on this semaphore, which the
        // REALTIME scan does not read, and is owed while such work may start.
        if (took && realtime_owed == Owed::Nothing && m_lists.normal_on_realtime() &&
            m_lists.m_normal.any_startable(m_normal_reader.get(), &m_lists.m_reserve)) {
            realtime_owed = Owed::Unit;
        }
        if (!took && realtime_owed != Owed::UnitToASleeper && m_lists.normal_on_realtime()) {
            took = m_lists.m_normal.take(m_normal_reader.get(), taken, &m_lists.m_reserve);
            normal_owed = taken.m_owed;
            normal_across = taken.m_owed_across;
        }
    } else {
        // A thread that takes NORMAL work alone: NORMAL units come to its semaphore while it is
        // counted, and no reserve holds its chunks.
        took = m_lists.m_normal.take(m_normal_reader.get(), taken, nullptr);
        normal_owed = taken.m_owed;
        normal_across = taken.m_owed_across;
    }
    // Each owed unit goes to the route of its list's class: the REALTIME semaphore for the
    // REALTIME pick; for the NORMAL pick the route of NORMAL units as it is now (the semaphore
    // the pick ran under while NORMAL work rides there, the NORMAL one once the route moved).
    // One that may stand for the other class's work too goes to that class's route as well: an
    // instance of an Async load given back after a lost race, a place of the reserve. Spurious
    // at worst. The thread's own next look comes at once only when it took nothing inside its
    // loop: it takes one unit of its own semaphore itself (owe_unit), and every other one wakes
    // a sleeper.
    RunList& realtime_route = m_lists.m_realtime;
    RunList& normal_route = *m_lists.route(ANIRA_THREAD_NORMAL).m_list;
    bool next_look_now = !took && looping;
    bool pause = false;
    const auto settle = [this,
                         &next_look_now,
                         &pause](Owed owed, bool across, RunList& route, RunList& other) noexcept {
        if (owed == Owed::Nothing) { return; }
        // The slot's other user (a host's execute() that passed its check before this loop
        // began) is inside one pick: this loop's next look would be refused as well, and would
        // take the unit it just posted. It sleeps through that pick instead (a sleep also lets a
        // host of a lower priority run where a yield would not).
        pause = pause || owed == Owed::UnitToASleeper;
        const bool own_look = next_look_now && owed == Owed::Unit && &route == &sleep_list();
        owe_unit(route, own_look);
        if (own_look) { next_look_now = false; }
        if (across && &other != &route) { owe_unit(other, false); }
    };
    settle(realtime_owed, realtime_across, realtime_route, normal_route);
    settle(normal_owed, normal_across, normal_route, realtime_route);
    if (pause && looping) { std::this_thread::sleep_for(k_busy_slot_pause); }
    return took;
}

void InferenceThread::owe_unit(RunList& route, bool next_look_now) noexcept {
    // Never above the threads that take units there (one at least): every thread that looks
    // finds one then, and each looks again behind every chunk it takes and owes for what it saw
    // beside it, so a further unit would only cost an empty pick (a surplus that a backlog would
    // grow, one per chunk). A thread whose own next look comes at once takes a unit of its own
    // semaphore itself: it adds it and wakes nobody (no system call). Any other (one that runs a
    // chunk now, a host's execute(), one told to stop, a unit of another semaphore) wakes a
    // thread asleep there, the post refused or not: units a driver added and wakes for only
    // behind its call (Core::wake_for) may fill the count meanwhile.
    static_cast<void>(route.add_unit_below(m_lists.takers_on(route)));
    if (!(next_look_now && &route == &sleep_list() && !should_exit())) { route.wake(1); }
    notify_work();
}

uint32_t InferenceThread::look_and_post(bool looping,
                                        bool after_job,
                                        uint32_t posted_before) noexcept {
    const bool normal_on_realtime = m_lists.normal_on_realtime();
    bool realtime_posts = false;
    bool normal_posts = false;
    if (takes_realtime_work() || after_job) {
        realtime_posts =
            m_lists.m_realtime.any_startable(m_realtime_reader.get(), &m_lists.m_reserve);
    }
    if (normal_on_realtime) {
        // NORMAL units ride on the REALTIME list's semaphore, within the reserve.
        if (takes_realtime_work() || after_job) {
            realtime_posts = realtime_posts || m_lists.m_normal.any_startable(m_normal_reader.get(),
                                                                              &m_lists.m_reserve);
        }
    } else if (!takes_realtime_work() || after_job) {
        normal_posts = m_lists.m_normal.any_startable(m_normal_reader.get(), nullptr);
    }
    // A second post on a route this thread posted on behind the same job wakes a sleeper: the
    // first is the one the thread may take itself.
    if (realtime_posts) {
        owe_unit(m_lists.m_realtime, looping && (posted_before & k_posted_realtime) == 0);
    }
    if (normal_posts) {
        owe_unit(m_lists.m_normal, looping && (posted_before & k_posted_normal) == 0);
    }
    return (realtime_posts ? k_posted_realtime : 0U) | (normal_posts ? k_posted_normal : 0U);
}

namespace {

/// An inference in flight on this thread (InferenceThread::get_num_in_flight): from the pick of its
/// chunk to the thread's last touch of it. Declared first in a taker, so it ends last.
class InFlight {
public:
    InFlight() noexcept { s_num_in_flight.fetch_add(1, std::memory_order::acq_rel); }
    ~InFlight() { s_num_in_flight.fetch_sub(1, std::memory_order::acq_rel); }
    InFlight(const InFlight&) = delete;
    InFlight& operator=(const InFlight&) = delete;
    InFlight(InFlight&&) = delete;
    InFlight& operator=(InFlight&&) = delete;
};

/// What an engine call's claim loop asks: whether `thread` was told to stop.
engine::StopSignal stop_signal_of(const InferenceThread* thread) noexcept {
    return engine::StopSignal{
        .m_stopping =
            [](const void* context) noexcept {
                return static_cast<const InferenceThread*>(context)->should_exit();
            },
        .m_context = thread};
}

/// The executor the pick chose for a taken chunk: the instance it claimed, the session's own
/// (its chunks run one at a time, or a session without a Hard stream's one chunk), or the engine
/// room's claim loop on the shared slots.
uint32_t executor_of(const Taken& taken, const SessionElement& session) noexcept {
    if (taken.m_model != nullptr) { return taken.m_instance; }
    return session.inference_threads_run_own_executor() ? Core::k_own : Core::k_unclaimed;
}

}  // namespace

void InferenceThread::run_job(const Taken& taken, bool looping) noexcept {
    const InFlight in_flight;
    // The session lives while its in-flight count holds this job (the pick took it); the count
    // goes back last (finish_job).
    SessionElement& session = *taken.m_session;
    SessionElement::ThreadSafeStruct& chunk = *session.m_struct_pool[taken.m_entry];
    const engine::StopSignal stop = stop_signal_of(this);
    const uint32_t executor = executor_of(taken, session);
    SessionElement::PlanSlot* counted = nullptr;
    // A NORMAL session's share of the threads is its run time (the fair share, RunList::Order);
    // its prepare's warm-up (JobTable::k_warm_up_slot) is no job of its share.
    const bool fair_share = session.m_work_class == ANIRA_THREAD_NORMAL &&
                            taken.m_ticket_slot != JobTable::k_warm_up_slot;
    const auto started =
        fair_share ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    {
        // This thread runs a chunk of the session from here: a control entry of the session's
        // handler called inside it (a processor's hook, an engine's process) is refused instead
        // of waiting for the job (ChunkMark).
        const ChunkMark mark(session);
        counted = session.jobs().run(session,
                                     taken.m_ticket_slot,
                                     taken.m_job_generation,
                                     taken.m_window_claim.m_first,
                                     taken.m_window_claim.m_count,
                                     chunk,
                                     executor,
                                     stop);
    }
    // The run time to the session's virtual time first, ahead of the looks: the next pick of
    // the NORMAL list weighs it.
    if (fair_share) {
        session.m_actor.charge(
            static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                      std::chrono::steady_clock::now() - started)
                                      .count()));
    }
    finish_job(taken, looping, counted);
}

void InferenceThread::finish_job(const Taken& taken,
                                 bool looping,
                                 SessionElement::PlanSlot* counted) noexcept {
    SessionElement& session = *taken.m_session;
    std::atomic<int>& active = *session.m_active_inferences;
    // Behind the job's end, what the pick took goes back, and the thread looks at the lists
    // behind every job it took, as behind a chunk (run_taken, RunList.h: the posts; #337): the
    // unit its pick consumed may stand for a chunk a push left to this look (the pick that took
    // another beside it owed for it at once; this look is the backstop). The chunk of the pool, the
    // place of the Hard reserve and the hold first (the next holder of a session whose jobs run one
    // at a time finds a chunk free), then a look; the instance may let another handler's chunk
    // start (Async handlers of one model share a load), so its release has a look and a unit of its
    // own.
    session.release_job_chunk(taken.m_entry);
    if (taken.m_reserved) { m_lists.m_reserve.release(); }
    if (taken.m_held) { session.m_actor.let_go(); }
    const uint32_t posted = look_and_post(looping, /*after_job=*/true, 0);
    if (taken.m_model != nullptr) {
        taken.m_model->release(taken.m_instance);
        // A second unit on a route already posted on wakes a sleeper (a spurious unit at worst).
        static_cast<void>(look_and_post(looping, /*after_job=*/true, posted));
    }
    // The count on the plan slot last, behind the instance (the slot keeps the model loaded).
    if (counted != nullptr) { counted->release_chunk(); }
    // Last: behind it the session may be released and freed.
    active.fetch_sub(1, std::memory_order::release);
}

void InferenceThread::run_taken(const Taken& taken, bool looping) noexcept {
    if (taken.m_job) {
        run_job(taken, looping);
        return;
    }
    // In flight from the pick until this thread is done with the chunk (declared first: it ends
    // last).
    const InFlight in_flight;
    // The session lives while its in-flight count holds this chunk (the pick took it): the count
    // goes back last (finish_chunk), and nothing of the session is touched behind it (its release
    // waits for the count and frees it on the control thread).
    SessionElement& session = *taken.m_session;
    const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk_ptr =
        session.m_struct_pool[taken.m_entry];
    SessionElement::ThreadSafeStruct& chunk = *chunk_ptr;
    // What the engine call's claim loop asks: whether this thread was told to stop.
    const engine::StopSignal stop = stop_signal_of(this);
    // Whether the struct's done signal was published: exactly once, on every path.
    bool signalled = false;
    // Whether an offer's chunk ran here (RunList::num_offers_served); every other offer taken
    // counts as dropped.
    bool served = false;
    // The chunk's plan slot, taken off the chunk while it is this thread's (ahead of its done
    // signal, behind which the driver thread may stamp it anew), its count given back below.
    SessionElement::PlanSlot* slot = nullptr;
    try {
        // This thread runs a chunk of the session from here: a control entry of the session's
        // handler called inside it is refused instead of waiting for the chunk (ChunkMark).
        const ChunkMark mark(session);
        // An offer taken here was claimed for its model by the pick (SessionElement::
        // claim_offer, which completes one that wrapped onto another plan inside the pick).
        slot = chunk.take_slot();
        // A wait-free reset (Core::reset_session) bumped the generation: the chunk's result
        // would be discarded, so no model runs, but the done signal is published as a run
        // would publish it, so the driver thread's reclaim frees the struct.
        const bool stale =
            chunk.m_dispatch_generation != session.m_generation.load(std::memory_order::seq_cst);
        // A chunk no call can deliver any more (ThreadSafeStruct::m_undeliverable: a call
        // missed its block, and the catch-up discards its samples) is passed over, not run: its
        // inference is time no other chunk then waits behind. Zeros at its stream position, which
        // the catch-up discards as it would the late result. The host saw the miss already, as
        // ANIRA_MISSED and the miss policy's fill; the handler's rt_error stays as a missed block
        // leaves it, and the site logs one Warning per prepare and counts the rest. Only a
        // stateless worker session's chunk is ever marked, never an offer
        // (InferenceManager::mark_undeliverable).
        if (!stale && chunk.m_undeliverable.load(std::memory_order::acquire)) {
            ANIRA_LOG_RT_WARNING_ONCE(RtSite::ChunkPassedOver,
                                      log_group::k_scheduler,
                                      "An inference of session %d was passed over: its block "
                                      "was missed, so no call can deliver its output",
                                      session.m_session_id);
#ifdef ANIRA_TEST_SEAMS
            if (void (*const seam)(void*) = s_pass_over_seam.load(std::memory_order::acquire);
                seam != nullptr) {
                seam(s_pass_over_context.load(std::memory_order::acquire));
            }
#endif
            session.complete_with_zeros(chunk_ptr);
        } else if (stale || session.m_initialized.load(std::memory_order::seq_cst)) {
            if (!stale) {
                // The executor the pick chose (executor_of).
                Core::run_inference(session, chunk, slot, executor_of(taken, session), stop);
                served = taken.m_offer;
            }
            // The done signal: DONE in the chunk's completion word, and the semaphore's
            // release only when the driver thread registered as its waiter.
            chunk.m_completion.complete();
        } else {
            // The session is momentarily uninitialised (its prepare or its release empties
            // its ring): silence, so the struct is not stranded without its done signal.
            session.complete_with_zeros(chunk_ptr);
        }
        signalled = true;
    } catch (...) {
        // Last resort (Core::run_inference catches what the model throws): never a struct
        // stranded without its done signal, never one signalled twice.
        if (!signalled) {
            session.complete_with_zeros(chunk_ptr);
            if (session.m_rt->record(ANIRA_ERROR_ENGINE)) {
                ANIRA_LOG_RT_ERROR(log_group::k_scheduler,
                                   "inference failed in session %d: an exception escaped the "
                                   "chunk's run; delivering zeros",
                                   session.m_session_id);
            }
        }
    }
    finish_chunk(taken, looping, slot, served);
}

void InferenceThread::finish_chunk(const Taken& taken,
                                   bool looping,
                                   SessionElement::PlanSlot* slot,
                                   bool served) noexcept {
    SessionElement& session = *taken.m_session;
    std::atomic<int>& active = *session.m_active_inferences;
    // Behind the done signal, what the pick took goes back (the instance, the hold), and then the
    // thread looks at the whole list (RunList.h: the posts): a chunk that may start now gets a
    // unit. Not only the one its release or let-go made startable: the unit this pick consumed
    // may have been posted for another chunk, one that a push put on its ring while a pick took
    // the chunk the unit was posted for (the push found its session held by that pick and posted
    // nothing), or one that a pick whose scan read its ring ahead of the push missed (that pick
    // dropped its unit). The pick that took another chunk beside such a one owed a unit for it
    // at once (RunList::take); this look is the backstop, behind every chunk the thread took, one
    // that claimed neither an instance nor a hold too (#337).
    if (taken.m_model != nullptr) { taken.m_model->release(taken.m_instance); }
    if (taken.m_held) { session.m_actor.let_go(); }
    // One unit at most per route: a thread in its loop looks again at once and takes it itself.
    static_cast<void>(look_and_post(looping, /*after_job=*/false, 0));
    if (slot != nullptr) { slot->release_chunk(); }
    if (taken.m_offer) {
        if (served) {
            RunList::note_offer_served();
        } else {
            RunList::note_offer_dropped();
        }
    }
    // Last: behind it the session may be released and freed.
    active.fetch_sub(1, std::memory_order::release);
}

}  // namespace scheduler

}  // namespace anira
