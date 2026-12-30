#ifndef ANIRA_INFERENCETHREAD_H
#define ANIRA_INFERENCETHREAD_H

#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/thread.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <tanh/core/threading/Thread.h>
#endif

#include "../utils/Backoff.h"
#include "RunList.h"
#include "SessionElement.h"
#include "ThreadGroup.h"
#if defined(_WIN32)
#include "../utils/HighResolutionTimer.h"
#endif
#ifdef __x86_64__
#include <immintrin.h>
#endif

/// The 2.x scheduler's own classes. The public thread class of the 3.x C++ face is
/// anira::InferenceThread of <anira/anira.hpp>; this one is the library's, in its own
/// namespace so that no class of namespace anira is defined both in libanira and in the
/// header-only anira.hpp.
namespace anira::scheduler {

/// The OS thread name of a group's threads: "anira-realtime", "anira-normal".
const char* thread_name(ThreadGroup group) noexcept;

/**
 * @brief Thread class for executing neural network inference operations.
 *
 * The InferenceThread class provides a dedicated thread
 * for executing neural network inference operations in real-time audio processing contexts.
 * It takes the chunks of the sessions on its run list (RunList), one at a time, and runs them.
 *
 * On native builds start() runs the loop on a thl::core::Thread named for the thread's group
 * ("anira-realtime", "anira-normal") under the thread policy it was made with (policy(): the
 * group's anira_thread_policy, resolved; by default REALTIME for a realtime thread, SCHED_FIFO 4
 * on Linux and Apple's time-constraint policy at 7.5 ms within 15 ms, and NORMAL for a normal
 * one), and the thread reads back what it got (granted()). On
 * WebAssembly start() runs it on a Wasm Worker on the
 * module's shared memory (src/platform/emscripten/em_worker.h), with a stack and thread-local
 * block of its own, which first imports the worker module (set_worker_module(): the
 * JavaScript engines and processors it defines) and then enters run_loop(); stop() waits for the
 * worker to leave the loop and terminates it, or cancels the boot of a worker that has not
 * entered it yet (em::cancel_boot: the worker finishes its boot, never enters, and the reaper
 * frees its region). A host may instead drive the loop on a thread of
 * its own by calling run_loop() without start(), on every platform.
 *
 * A thread takes a chunk only once it may start it (RunList::take): the instance of the chunk's
 * model it runs on is claimed before the chunk is taken, so no thread ever waits with a chunk in
 * hand, and the chunks of other models are not held up behind a busy one. The thread that gives
 * an instance back, or lets a session whose chunks run one at a time go, posts a unit for what may
 * start behind it (RunList's posts). execute() and run_loop() allocate nothing (but for a thread's
 * first access to the library's thread-local storage, ChunkMark::prime_this_thread()): the
 * object's reader slot of the run list is made with the object (RunList::acquire_reader()).
 */
class InferenceThread {
public:
    /**
     * @brief An inference thread over a run list
     *
     * The thread is not started automatically and must be explicitly started using the start()
     * method.
     *
     * @param run_list The run list whose chunks the thread takes (the core's REALTIME list): it
     *                 outlives the thread
     * @param wait_strategy How run_loop() waits for new work when no chunk may start (an
     *                      anira_wait_strategy: spin with backoff, or spin and then block on the
     *                      list's semaphore): the idle wait of the thread's group as
     *                      the core reconciled it (ANIRA_WAIT_BLOCKING natively unless set).
     *                      Ignored on WebAssembly builds, where an idle Wasm Worker parks on the
     *                      wake word.
     * @param group The thread's group: its name and OS class at start()
     * @param work_classes The work the thread takes (ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL,
     *                     ORed): the run list carries REALTIME work, every Hard handler's, so a
     *                     thread without ANIRA_THREAD_REALTIME takes nothing from it (execute()
     *                     returns false, run_loop() waits for its stop) until NORMAL work exists
     * @param policy The OS policy start() applies, resolved (capi::resolved_policy): the policy
     *               of the group that runs the thread's work (Core::make_inference_thread); none
     *               for the AUTO policy of the thread's own group. Without effect on WebAssembly.
     * @param backoff The schedule the spin-with-backoff wait follows (exponential_backoff()),
     *                and whose spin (its immediate and paused looks) the blocking wait spins
     *                before it sleeps (wait_for_unit()): the library's own for every thread anira
     *                makes; the backoff probe (test/scheduler/backoff_probe.cpp) passes the one
     *                it measures.
     */
    InferenceThread(RunList& run_list,
                    anira_wait_strategy wait_strategy,
                    ThreadGroup group = ThreadGroup::Realtime,
                    uint32_t work_classes = ANIRA_THREAD_REALTIME,
                    const std::optional<anira_thread_policy>& policy = std::nullopt,
                    const detail::BackoffSchedule& backoff = detail::k_backoff_schedule);

    /// The thread's group (its name and OS class).
    ThreadGroup group() const noexcept { return m_group; }

    /// The work the thread takes: ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL, ORed.
    uint32_t work_classes() const noexcept { return m_work_classes; }

    /// How run_loop() waits while no chunk may start: the idle wait of the group whose work the
    /// thread runs (Core::make_inference_thread).
    anira_wait_strategy wait_strategy() const noexcept { return m_wait_strategy; }

    /// The OS policy start() applies, resolved (no AUTO field left).
    const anira_thread_policy& policy() const noexcept { return m_policy; }

    /// Whether the thread takes REALTIME work, the realtime run list's (every Hard handler's).
    bool takes_realtime_work() const noexcept {
        return (m_work_classes & ANIRA_THREAD_REALTIME) != 0;
    }

    /// The objects alive in the process that take REALTIME work (takes_realtime_work()), started
    /// or not: with a group of 0 threads, the host's threads that serve REALTIME work (a prepare
    /// warns when there is none).
    static unsigned int num_realtime_takers() noexcept;

    ~InferenceThread();

    InferenceThread(const InferenceThread&) = delete;
    InferenceThread& operator=(const InferenceThread&) = delete;

    /**
     * @brief Executes a single iteration of inference processing
     *
     * Takes and runs one chunk of the run list, if one may start now (RunList::take: natively
     * behind a unit of the list's semaphore). This method is designed to be called repeatedly in
     * a loop.
     *
     * On WebAssembly the call first releases what the calling thread's JavaScript engines
     * built for models unloaded since its last call (em::release_unloaded_js_models): such an
     * object lives in the realm of the thread that runs the engine's calls, so the thread
     * releases it itself, between two requests; one atomic load when nothing was unloaded.
     *
     * On Windows the calling thread (a host thread lent to the pool, which calls this through
     * anira_inference_thread_execute) sleeps on this object's high-resolution timer for the
     * call's duration, as run_loop() does for its life: a backoff inside a chunk (the engine
     * room's claim loop) ends close to its time.
     *
     * @return True if an inference operation was executed, false if no work was available
     *
     * @note This method is real-time safe once a thread's first call has made its first access to
     *       the library's thread-local storage (ChunkMark::prime_this_thread(); on glibc a call
     *       may make such an access once more after the process loaded or unloaded another
     *       library with thread-local storage), and designed for repeated calls in a
     *       high-frequency processing loop.
     */
    bool execute();

    /**
     * @brief Run the main processing loop.
     *
     * Natively, this is invoked by the inherited HighPriorityThread via the
     * run() override, and waits for work according to the configured
     * wait strategy: either the exponential-backoff polling loop or the backoff's spin and then
     * a sleep on the run list's semaphore (wait_for_unit()). Under Emscripten, JS Workers call this
     * directly and the loop always polls (blocking is not possible there).
     * Returns when should_exit() becomes true; on WebAssembly it first releases whatever the
     * thread's JavaScript engines built for the models still loaded
     * (em::release_all_js_models): the thread runs no further engine call.
     *
     * Nothing the loop body calls may throw; as a last resort an exception that reaches
     * the loop is logged once per prepare (anira::RtSite::InferenceThreadBodyThrew) and the
     * loop continues, so no exception ever ends a pool thread.
     */
    void run_loop();

    /**
     * @brief Starts the thread: a real-time priority OS thread running run_loop() (native), a
     * Wasm Worker that imports the worker module and then runs run_loop() (WebAssembly).
     *
     * Natively it returns once the thread is inside run_loop() (or already left it), so a session
     * prepared afterwards finds a thread that takes its chunks (a prepare's warm-up pass needs
     * one); on WebAssembly the Worker enters its loop asynchronously, after start() returned.
     *
     * @return False when the thread is already running, or when the operating system (native)
     *         or the browser (WebAssembly) refused to create it; is_running() stays false in
     *         the latter case.
     * @throws std::exception (WebAssembly) when there is no memory for the Worker's region (its
     *         stack and thread-locals): the C entries return it as ANIRA_ERROR_OUT_OF_MEMORY, and
     *         is_running() stays false.
     */
    bool start();

#ifndef __EMSCRIPTEN__
    /**
     * @brief What the thread of start() got: thl::core::Thread::current_state(), read on the
     * thread once it applied policy(), before it entered run_loop().
     *
     * Read it on the thread that called start(), after start() returned true: the write
     * happens before the loop's entry (m_in_loop, release), which start() waits for, or before the
     * thread's end, which it also observes. A default state before.
     */
    const thl::core::ThreadState& granted() const noexcept { return m_granted; }
#endif

    /**
     * @brief Asks run_loop() to return, without waiting for it: should_exit() is true from
     * here on.
     *
     * A group asks every thread first and joins them after (stop()). No thread waits for a free
     * instance of a loaded model (a chunk is taken only with one claimed), so a join waits for
     * the inferences already inside an engine and nothing more.
     */
    void request_stop();

    /**
     * @brief Stops the thread: asks run_loop() to return and joins it. WebAssembly: waits for
     * the Wasm Worker to leave the loop and terminates it; a worker still booting is cancelled
     * instead (it never enters the loop, and is terminated and freed by the reaper once its
     * boot is over, never in the middle of it); a loop a host drives itself is asked to return
     * only.
     */
    void stop();

#ifdef __EMSCRIPTEN__
    /**
     * @brief WebAssembly: the URL of the ES module the Wasm Worker of start() imports before it
     * enters the loop (anira_em_context_config_set_worker_module); empty for none. Read at
     * start().
     */
    void set_worker_module(std::string url);
#endif

    /// True once request_stop() or stop() was called; run_loop() polls this.
    bool should_exit() const;

    /// True from start() until run_loop() has returned (native) / until stop() (WebAssembly).
    bool is_running() const;

    /**
     * @brief True once a run of run_loop() has returned; false before the loop ran and
     * while it runs. A shared-memory atomic on WebAssembly, so the main instance can see
     * that a Worker left the loop before it destroys the object.
     */
    bool has_exited() const;

    /// True while a thread is inside run_loop() on this object (any platform).
    bool is_in_loop() const;

    /**
     * @brief Number of inference threads currently active in the process.
     *
     * Native: threads inside run_loop() right now that take REALTIME work — the thread
     * groups' once started plus any user-created threads; the same number as
     * get_num_loop_active().
     * WebAssembly: threads between start() and stop(); counted there (start() creates the
     * Wasm Worker synchronously) rather than at run_loop() entry, so the count is already
     * visible when start() returns, before the Worker imports its module and enters its
     * loop. The counters have static storage duration, in the module's shared memory, so
     * every thread sees the same value.
     */
    static unsigned int get_num_active_threads();

    /**
     * @brief Number of threads inside run_loop() right now that take REALTIME work
     * (takes_realtime_work()), on every platform.
     *
     * Counts run_loop() entries and exits wherever they happen, so on WebAssembly a
     * Worker that is still inside its loop after the main instance called stop() is
     * counted until it leaves (there get_num_active_threads() already says 0).
     * Core::release_core_if_idle() consults it. A thread that takes no REALTIME work is left
     * out (it waits for its stop in wait_for_stop(), which touches neither the run list nor the
     * core's state, so the core may be freed while it waits): a wait or a warm-up pass
     * that asks whether a thread will run its job never counts on it.
     */
    static unsigned int get_num_loop_active();

    /**
     * @brief How often an idle thread of the process waited for work, by strategy (test seams)
     *
     * num_blocking_waits() counts the spin-then-block waits whose first look found no unit
     * (ANIRA_WAIT_BLOCKING, natively: wait_for_unit()), num_spin_waits() the backoffs whose
     * first look found no chunk (ANIRA_WAIT_SPIN_BACKOFF, and every wait on WebAssembly). So a test
     * sees which strategy the context's pool runs. Counted in a build with tests (ANIRA_TEST_SEAMS,
     * which the library gets with ANIRA_WITH_TESTS or ANIRA_WITH_ABI_TESTS), 0 in a build without
     * tests: one relaxed increment per wait.
     */
    static uint64_t num_blocking_waits() noexcept;
    static uint64_t num_spin_waits() noexcept;

    /**
     * @brief A test seam of the pass-over: `seam(context)` is called on the inference thread that
     * passes a chunk over (its block missed, ThreadSafeStruct::m_undeliverable), ahead of the
     * chunk's completion as zeros; nullptr removes it
     *
     * A test whose engine holds every inference at a gate (the copy oracle's) holds a
     * passed-over chunk at the same gate, so that the chunk completes no sooner than one that
     * runs. Only a build with tests (ANIRA_TEST_SEAMS) calls it; any other build stores nothing.
     * Set and removed while no thread passes a chunk over.
     */
    static void set_pass_over_seam(void (*seam)(void* context), void* context) noexcept;

    /// The pass-over seam set now and its context (both null in a build without tests), for a
    /// test that sets its own to give the previous one back.
    struct PassOverSeam {
        void (*m_seam)(void* context) = nullptr;
        void* m_context = nullptr;
    };
    static PassOverSeam pass_over_seam() noexcept;

    /**
     * @brief A test seam of a thread's entry into its loop: `seam(context)` is called on the
     * thread between its count in the loop count (any_loop_active()) and its in-loop mark, which
     * start() waits for; nullptr removes it
     *
     * A test that holds a thread there sees what a thread taken off its CPU at that point leaves:
     * start() still waiting, the count already taken. Only a build with tests (ANIRA_TEST_SEAMS)
     * calls it; any other build stores nothing. Set and removed while no thread starts.
     */
    static void set_loop_entry_seam(void (*seam)(void* context) noexcept, void* context) noexcept;

    /**
     * @brief The longest an idle inference thread takes to pick up a chunk posted for it, by the
     * wait strategy it runs: the pickup margin of every session on the inference threads
     *
     * ANIRA_WAIT_SPIN_BACKOFF: the backoff schedule's longest sleep (detail::k_backoff_schedule's
     * cap, 100 us natively and on WebAssembly), the most a chunk that arrives during a sleep of the
     * last phase waits for the thread's next look; on Windows 400 us more (k_timer_lateness in
     * InferenceThread.cpp), since a sleep on the thread's high-resolution timer ends about 0.5 ms
     * late (#282): 500 us. ANIRA_WAIT_BLOCKING: one wake of a thread asleep on the run list's
     * semaphore, 0.1 ms on every platform (k_semaphore_wake in InferenceThread.cpp). Each is
     * optimistic against anira_backoff_probe's p99 pickups on CI's images (run 50841701910; the
     * table in docs/sphinx/usage/context.rst), since a margin too large only adds latency:
     * BLOCKING's covers every image after 0.1 and 1 ms idle (at most 84 us), not every longer gap
     * (up to 162 us); Linux's spin lies 4 to 13 us below its p99 after 1 ms idle, since tanh-lib
     * v0.8.0 gives an inference thread a timer slack of 1 ns; Windows' 500 us, the maintainer's
     * choice, lies a little under the Windows images' p99 (474 to 539 us after 0.1 ms to 1 s idle).
     * Neither covers the rest of what a platform adds to a sleep: macOS's (under the
     * time-constraint policy the CI's virtual machine picked a job up after up to 197 us, p99, so
     * 100 us stays optimistic there until Apple hardware is measured, #255), Linux's timer slack
     * where a thread keeps the kernel's default (about 50 us) or Windows' timer tick (15.6 ms)
     * where Windows gives no high-resolution timer. The sizing of a worker or hybrid session counts
     * it once per call, as a delay of a chunk's start beside the inference time
     * (HardStream::m_pickup_margin_ms).
     *
     * @param wait The idle wait of the group that runs the thread's work (the core's)
     * @return The margin
     */
    static std::chrono::nanoseconds worst_pickup(anira_wait_strategy wait) noexcept;

    /**
     * @brief worst_pickup() in milliseconds: the pickup margin a session on the inference
     * threads is sized for (HardStream::m_pickup_margin_ms, set by Core::create_session).
     *
     * @param wait The idle wait of the group that runs the thread's work (the core's)
     * @return The margin in milliseconds
     */
    static double worst_pickup_ms(anira_wait_strategy wait) noexcept;

    /**
     * @brief Number of inferences in flight in the process right now.
     *
     * A thread holds one from the moment it took a chunk (RunList::take) until it is done with
     * it: the hooks and the engine calls, or the skips of stale or uninitialised chunks; idle
     * threads waiting for work count nothing. Every thread that runs chunks keeps it (the
     * groups' and user-created threads, and a host driving execute() itself): two atomic
     * updates per chunk, none on the audio thread. The library-unload
     * hook waits on it (Core::shutdown()'s backstop at dlclose); the counter has static storage
     * duration like the thread counters. Wait-free.
     */
    static unsigned int get_num_in_flight() noexcept;

    /**
     * @brief True while at least one thread that takes REALTIME work is inside run_loop(),
     * on every platform.
     *
     * The relaxed read of the same count get_num_loop_active() reports (the thread groups'
     * threads plus every user-created thread that runs the loop and takes REALTIME work),
     * for the waits for a chunk
     * (Core::wait_for_chunk): a wait whose completion no thread could ever signal ends
     * with Core::WaitOutcome::NoThread instead of running to its deadline. A host that
     * drives execute() itself without run_loop() is not counted. WebAssembly: a thread of
     * start() counts from the start on, while its Wasm Worker still imports its module (as
     * natively the pool is inside its loops by the time a prepare returns). Wait-free.
     */
    static bool any_loop_active() noexcept;

    /**
     * @brief The wake word: says that a chunk of the run list may start, or that a thread was
     * told to stop.
     *
     * Called after every post to the run list (a submitting call, a thread's post behind a
     * let-go or a release), by request_stop() and stop(), and
     * on WebAssembly by the unload of a JavaScript engine's model, whose objects each thread
     * releases at its next execute() (src/platform/emscripten/em_hooks.cpp).
     * On WebAssembly it increments a process-wide word and wakes every Worker parked on it
     * (memory.atomic.notify): run_loop()'s last backoff phase parks on the word for at most
     * 5 ms (memory.atomic.wait32) instead of yielding and sleeping, which in that libc spins
     * on the clock and keeps a core busy. A notify that misses a parked thread costs that
     * thread at most the 5 ms bound. Natively it does nothing: the polling loop sleeps and the
     * blocking one wakes on the run list's semaphore. Wait-free and real-time safe (the audio
     * thread calls it on every submission).
     */
    static void notify_work() noexcept;

private:
    /**
     * @brief The spin-with-backoff wait for work: runs one chunk, or returns at a stop.
     *
     * Retries the pick (run_next_chunk()) with a detail::Backoff of the thread's schedule
     * (m_backoff) between two empty looks, until a chunk ran or the thread is told to stop. On
     * WebAssembly the last phase parks on the wake word instead (notify_work()).
     */
    void exponential_backoff();

    /// execute()'s body, without its scope of the timer on Windows: natively takes a unit of
    /// the run list's semaphore if one is posted and then picks (run_taken()); on WebAssembly
    /// picks at once. Whether a chunk ran. `looping`: called from the object's own loop, whose
    /// next look comes at once (pick_and_run(), run_taken()).
    bool run_next_chunk(bool looping);

    /**
     * @brief The loop of a thread that takes no REALTIME work (takes_realtime_work() false: a
     * host thread of ANIRA_THREAD_NORMAL alone while the realtime group has threads of its own):
     * waits for should_exit() in slices, natively of 5 ms (the blocking wait's exit-check
     * interval), on WebAssembly parked on the wake word, which a stop bumps.
     */
    void wait_for_stop();

#ifndef __EMSCRIPTEN__
    /**
     * @brief Processing loop for ANIRA_WAIT_BLOCKING
     *
     * Picks behind every unit wait_for_unit() takes, until should_exit(). The same last resort
     * as run_loop(): an exception that reaches the loop body is logged once per prepare
     * (anira::RtSite::InferenceThreadBodyThrew) and the loop continues.
     */
    void run_loop_blocking();

    /**
     * @brief The ANIRA_WAIT_BLOCKING wait for one unit of the run list's semaphore
     *
     * detail::spin_then_block: the spin of the thread's schedule (m_backoff's immediate and
     * paused looks, a try for a unit each), then asleep on the semaphore
     * (RunList::take_unit_until) until a unit is posted, which wakes the thread at once, in slices
     * of 5 ms (a loose deadline) after each of which it asks should_exit(): a stop is seen within
     * a slice, as late as the kernel's own timeout allows.
     *
     * @return True with a unit taken; false at a stop
     */
    bool wait_for_unit();
#endif

    /// The wake owed when the loop ends: a unit this thread added for itself without a wake (it
    /// takes such a unit at its next look, which a stop may take away) goes to a sleeper.
    void wake_behind_the_loop() noexcept;

    /**
     * @brief Picks a chunk (RunList::take) and runs it: whether one was taken
     *
     * The thread holds a unit natively (or none: a pick that finds nothing drops it, a spurious
     * wake). A unit the pick owes (Taken::m_owed) goes back to the count: added alone when the
     * thread took nothing and its loop looks again at once (`looping`), and with a wake of a
     * sleeper otherwise. A unit owed to a sleeper (its reader slot busy) is posted with a wake
     * always, and a loop refused so sleeps k_busy_slot_pause before its next look.
     */
    bool pick_and_run(bool looping);

    /**
     * @brief Runs a chunk a pick took, and posts what may start behind it
     *
     * Skips the chunk if it is stale (its session's generation was bumped by a wait-free reset)
     * or its session is momentarily uninitialized (a prepare or a release is emptying its ring),
     * otherwise runs its inference (Core::run_inference) on the executor the pick chose: the
     * instance it claimed, the session's own (a session whose chunks run one at a time), or the
     * engine room's claim loop. Then publishes the struct's done signal, and behind it gives back
     * what the pick took and posts for what may start then: the instance (release-then-look,
     * RunList::any_startable), the session's hold (a unit when its ring is not empty), the
     * chunk's count on its plan slot, and last the session's in-flight count. A hybrid call's
     * offer whose chunk turned out formed under another plan (its 24-bit claim sequence wrapped)
     * never gets here: the pick completed it (SessionElement::claim_offer). The post behind a
     * release or a let-go is added alone in the thread's own loop (`looping`), which takes it
     * at its next look, and posted with a wake otherwise. A last-resort handler completes a
     * struct that was not signalled yet with zeros (never signalling one twice) and records
     * ANIRA_ERROR_ENGINE on the session's latch.
     */
    void run_taken(const Taken& taken, bool looping) noexcept;

    /**
     * @brief Runs an Async job the pick took (Taken::m_job), then gives back what it took
     *
     * Inside the session's chunk mark (ChunkMark), the job runs on the chunk the pick claimed for
     * it (scheduler::JobTable::run: the job's tensors bound or staged, the inference, the outputs,
     * the job's end), on the instance the pick claimed, the session's own executor (its jobs run
     * one at a time) or the claim loop. Behind the job's end, each release is followed by its look
     * (release-then-look, RunList::any_startable): the chunk back to the session's pool, a look,
     * and the session's hold (both concern this session's next job: one unit between them, also
     * when its ring is not empty); then the instance back to its model and a look (another
     * handler's job may start on it: a unit of its own, posted with a wake when it is the second).
     * Then the job's count on its plan slot (behind the instance, which the slot keeps loaded),
     * and last the session's in-flight count. No struct's done signal: nobody collects a job's
     * chunk.
     */
    void run_job(const Taken& taken, bool looping) noexcept;

    /// A unit the thread owes the run list (a pick's Taken::m_owed, the post behind a
    /// release or a let-go): added alone when the thread's own next look comes at once
    /// (`next_look_now`, and not told to stop), posted with a wake of a sleeper otherwise.
    void owe_unit(bool next_look_now) noexcept;

private:
    RunList& m_run_list;                  ///< The run list whose chunks the thread takes
    RunList::Reader m_reader;             ///< Its reader slot of the list, for this object's life
    anira_wait_strategy m_wait_strategy;  ///< How run_loop() waits for work while no chunk may
                                          ///< start
    ThreadGroup m_group;                  ///< The thread's name
    anira_thread_policy m_policy;         ///< The OS policy start() applies, resolved
    uint32_t m_work_classes;              ///< The work it takes (ANIRA_THREAD_* bits)
    detail::BackoffSchedule m_backoff;    ///< The schedule of exponential_backoff()
#if defined(_WIN32)
    /// The timer the thread's backoffs sleep on (src/utils/HighResolutionTimer.h): made with the
    /// object, on the thread that makes it, so no wait makes one; run_loop() and execute() make
    /// it the calling thread's while they run.
    detail::HighResolutionTimer m_timer;
#endif

    // The thread counters (see get_num_active_threads()) are defined in
    // InferenceThread.cpp rather than as inline static members: an exported inline
    // variable would be bound STB_GNU_UNIQUE by GCC, which makes glibc refuse to ever
    // unload the library (see Core).

    std::atomic<bool> m_has_exited{false};  ///< Set by run_loop() on return, cleared on entry
    std::atomic<bool> m_in_loop{false};     ///< Set on run_loop() entry, cleared on return
#ifdef __EMSCRIPTEN__
    /// The Wasm Worker's entry: the loop (the bootstrap skips it when stop() cancelled the
    /// worker during its boot).
    static void enter_worker(void* self);

    std::atomic<bool> m_should_exit{false};
    std::atomic<bool> m_is_running{false};
    std::string m_worker_module;      ///< What the Wasm Worker of start() imports first
    int m_worker_id = 0;              ///< The Wasm Worker of start(); 0: none
    void* m_worker_region = nullptr;  ///< Its stack and thread-local block
    void* m_worker_boot = nullptr;    ///< Its bootstrap's record: the cancel, the left word
#else
    thl::core::Thread m_thread;  ///< The OS thread; its stop flag is should_exit()
    /// What the thread got (granted()): written by the thread before run_loop()'s entry, which
    /// publishes it (m_in_loop, release).
    thl::core::ThreadState m_granted{};
#endif
};

}  // namespace anira::scheduler

#endif  // ANIRA_INFERENCETHREAD_H
