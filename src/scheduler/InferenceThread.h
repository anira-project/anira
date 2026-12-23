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
#include "SessionElement.h"
#include "ThreadGroup.h"
#if defined(_WIN32)
#include "../utils/HighResolutionTimer.h"
#endif
#ifdef __x86_64__
#include <immintrin.h>
#endif

namespace anira {

namespace engine {
class Loaded;  // src/engines/Adapter.h: the loaded model whose shared instances a job claims
}  // namespace engine
class InstanceWaitList;  // src/scheduler/InstanceWaitList.h: the jobs waiting for an instance

/// The 2.x scheduler's own classes. The public thread class of the 3.x C++ face is
/// anira::InferenceThread of <anira/anira.hpp>; this one is the library's, in its own
/// namespace so that no class of namespace anira is defined both in libanira and in the
/// header-only anira.hpp.
namespace scheduler {

/// The OS thread name of a group's threads: "anira-realtime", "anira-normal".
const char* thread_name(ThreadGroup group) noexcept;

/**
 * @brief Thread class for executing neural network inference operations.
 *
 * The InferenceThread class provides a dedicated thread
 * for executing neural network inference operations in real-time audio processing contexts.
 * It manages a concurrent queue of inference requests and processes them with minimal
 * latency while maintaining thread safety and real-time performance guarantees.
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
 * Dequeueing is deliberately done without a moodycamel::ConsumerToken: the
 * non-tokenized try_dequeue scans all producer sub-queues, so any enqueued
 * task is reliably picked up even by a single consumer, and it never
 * allocates — execute() and run_loop() stay allocation-free (but for a thread's first access to
 * the library's thread-local storage, ChunkMark::prime_this_thread()). A
 * ConsumerToken's sticky sub-queue rotation is a many-consumer throughput
 * optimization that can intermittently miss items enqueued via producer
 * tokens (lost inference tasks, see issue #77).
 *
 * Dispatch is instance-aware: a job whose plan runs on a shared instance of a loaded model is
 * run only once an instance is claimed for it. A thread that dequeues such a job while every
 * instance of the model is busy puts the job on the model's wait list (InstanceWaitList) and
 * goes back to the queue, so no thread ever waits with a job in hand and the jobs of other
 * models are not held up behind a busy one; the thread that holds an instance runs the model's
 * waiting jobs, oldest first, before it gives the instance back.
 */
class InferenceThread {
public:
    /**
     * @brief Constructor that initializes the inference thread with a task queue
     *
     * Creates an inference thread that will process inference requests from the
     * provided concurrent queue. The thread is not started automatically and
     * must be explicitly started using the start() method.
     *
     * @param next_inference Reference to a thread-safe concurrent queue containing
     *                      inference data structures to process
     * @param wait_strategy How run_loop() waits for new work when the queue is
     *                      empty (anira_wait_strategy: spin with backoff, or spin and then
     *                      block on the queue's semaphore): the idle wait of the thread's group as
     *                      the core reconciled it (ANIRA_WAIT_BLOCKING natively unless set).
     *                      Ignored on WebAssembly builds, where an idle Wasm Worker parks on the
     *                      wake word.
     * @param group The thread's group: its name and OS class at start()
     * @param work_classes The work the thread takes (ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL,
     *                     ORed): the queue carries REALTIME work, every Hard handler's, so a
     *                     thread without ANIRA_THREAD_REALTIME takes nothing from it (execute()
     *                     returns false, run_loop() waits for its stop) until NORMAL work exists
     * @param policy The OS policy start() applies, resolved (capi::resolved_policy): the policy
     *               of the group that runs the thread's work (Core::make_inference_thread); none
     *               for the AUTO policy of the thread's own group. Without effect on WebAssembly.
     * @param backoff The schedule the spin-with-backoff wait follows (exponential_backoff()),
     *                and whose spin (its immediate and paused looks) the blocking wait spins
     *                before it sleeps (wait_for_job()): the library's own for every thread anira
     *                makes; the backoff probe (test/scheduler/backoff_probe.cpp) passes the one
     *                it measures.
     */
    InferenceThread(InferenceQueue& next_inference,
                    anira_wait_strategy wait_strategy,
                    ThreadGroup group = ThreadGroup::Realtime,
                    uint32_t work_classes = ANIRA_THREAD_REALTIME,
                    const std::optional<anira_thread_policy>& policy = std::nullopt,
                    const detail::BackoffSchedule& backoff = detail::k_backoff_schedule);

    /// The thread's group (its name and OS class).
    ThreadGroup group() const noexcept { return m_group; }

    /// The work the thread takes: ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL, ORed.
    uint32_t work_classes() const noexcept { return m_work_classes; }

    /// How run_loop() waits while the queue is empty: the idle wait of the group whose work the
    /// thread runs (Core::make_inference_thread).
    anira_wait_strategy wait_strategy() const noexcept { return m_wait_strategy; }

    /// The OS policy start() applies, resolved (no AUTO field but linux_nice).
    const anira_thread_policy& policy() const noexcept { return m_policy; }

    /// Whether the thread takes the queue's work, REALTIME work (every Hard handler's).
    bool takes_queue_work() const noexcept { return (m_work_classes & ANIRA_THREAD_REALTIME) != 0; }

    /// The objects alive in the process that take the queue's work (takes_queue_work()), started
    /// or not: with a group of 0 threads, the host's threads that serve REALTIME work (a prepare
    /// warns when there is none).
    static unsigned int num_queue_takers() noexcept;

    ~InferenceThread();

    InferenceThread(const InferenceThread&) = delete;
    InferenceThread& operator=(const InferenceThread&) = delete;

    /**
     * @brief Executes a single iteration of inference processing
     *
     * Attempts to dequeue and process one inference request from the queue.
     * This method is designed to be called repeatedly in a loop and provides
     * efficient processing with automatic backoff when no work is available.
     * A request whose model has no free instance is put on the model's wait list and the call
     * returns at once; a call that ran a request on an instance also runs the requests waiting
     * for that model before it returns, so one call may process several.
     *
     * On WebAssembly the call first releases what the calling thread's JavaScript engines
     * built for models unloaded since its last call (em::release_unloaded_js_models): such an
     * object lives in the realm of the thread that runs the engine's calls, so the thread
     * releases it itself, between two requests; one atomic load when nothing was unloaded.
     *
     * On Windows the calling thread (a host thread lent to the pool, which calls this through
     * anira_inference_thread_execute) sleeps on this object's high-resolution timer for the
     * call's duration, as run_loop() does for its life: a backoff inside a request (the engine
     * room's wait for a free instance) ends close to its time.
     *
     * The method handles:
     * - Dequeuing inference data from the concurrent queue
     * - Processing the inference request through the appropriate session
     * - Managing CPU usage through exponential backoff strategies
     * - Thread-safe access to shared data structures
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
     * a sleep on the queue's semaphore (wait_for_job()). Under Emscripten, JS Workers call this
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
     * prepared afterwards finds a thread that takes its jobs (a prepare's warm-up pass needs one);
     * on WebAssembly the Worker enters its loop asynchronously, after start() returned.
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
     * A pool asks every thread first and joins them after (stop()). No thread waits for a free
     * instance of a loaded model (a job whose model is busy waits on the model's wait list),
     * and a thread that holds an instance gives every waiting job it takes from there on up
     * instead of running it (zeros, and ANIRA_ERROR_ENGINE on the session's latch), so a join
     * waits for the inferences already inside an engine and nothing more.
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

    /// True once request_stop() or stop() was called; run_loop() polls this, and a thread that
    /// holds an instance of a loaded model reads it before every waiting job it takes.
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
     * Native: threads inside run_loop() right now that take the queue's work — the thread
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
     * @brief Number of threads inside run_loop() right now that take the queue's work
     * (takes_queue_work()), on every platform.
     *
     * Counts run_loop() entries and exits wherever they happen, so on WebAssembly a
     * Worker that is still inside its loop after the main instance called stop() is
     * counted until it leaves (there get_num_active_threads() already says 0).
     * Core::release_core_if_idle() consults it. A thread that takes none of the queue's work
     * is left out (it waits for its stop in wait_for_stop(), which touches neither the queue
     * nor the core's state, so the core may be freed while it waits): a wait or a warm-up pass
     * that asks whether a thread will run its job never counts on it.
     */
    static unsigned int get_num_loop_active();

    /**
     * @brief How often an idle thread of the process waited for work, by strategy (test seams)
     *
     * num_blocking_waits() counts the spin-then-block waits whose first look found no job
     * (ANIRA_WAIT_BLOCKING, natively: wait_for_job()), num_spin_waits() the backoffs whose
     * first look found no job (ANIRA_WAIT_SPIN_BACKOFF, and every wait on WebAssembly). So a test
     * sees which strategy the context's pool runs. Counted in a build with tests (ANIRA_TEST_SEAMS,
     * which the library gets with ANIRA_WITH_TESTS or ANIRA_WITH_ABI_TESTS), 0 in a build without
     * tests: one relaxed increment per wait, none per job that was waiting.
     */
    static uint64_t num_blocking_waits() noexcept;
    static uint64_t num_spin_waits() noexcept;

    /**
     * @brief The hybrid offers the process's inference threads served and dropped (test seams)
     *
     * num_offers_served() counts the offers whose offered chunk an inference thread claimed and
     * ran; num_offers_dropped() those it dropped (the chunk claimed already or of another
     * formation by then, its session not initialised, no shared slot free at once, or jobs of
     * the model waiting for one). A dropped offer's chunk is the driver thread's to run.
     * An offer never goes on a wait list; a drain's offer counts in neither. Counted in a build
     * with tests (ANIRA_TEST_SEAMS), 0 in a build without tests: one relaxed increment per offer.
     */
    static uint64_t num_offers_served() noexcept;
    static uint64_t num_offers_dropped() noexcept;

    /**
     * @brief A test seam of serve_ticket(): `seam(context)` is called on the serving thread once
     * it claimed a shared slot for an offer, before it looks at the model's wait list and claims
     * the offered chunk; nullptr removes it
     *
     * The white-box tests of an offer's #197 paths make a job wait for the model there, or let
     * the driver thread claim the chunk first. Only a build with tests (ANIRA_TEST_SEAMS) calls
     * it; any other build stores it and never looks. Set and removed while no thread serves an
     * offer.
     */
    static void set_offer_claimed_seam(void (*seam)(void* context), void* context) noexcept;

    /**
     * @brief The longest an idle inference thread takes to pick up a job enqueued for it, by the
     * wait strategy it runs: the pickup margin of every session on the inference threads
     *
     * ANIRA_WAIT_SPIN_BACKOFF: the backoff schedule's longest sleep (detail::k_backoff_schedule's
     * cap, 100 us natively and on WebAssembly), the most a job that arrives during a sleep of the
     * last phase waits for the thread's next look; on Windows 400 us more (k_timer_lateness in
     * InferenceThread.cpp), since a sleep on the thread's high-resolution timer ends about 0.5 ms
     * late (#282): 500 us. ANIRA_WAIT_BLOCKING: one wake of a thread asleep on the job queue's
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
     * it once per call, as a delay of a job's start beside the inference time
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
     * A thread holds one from the moment it dequeued a job until it is done with it and with
     * every job waiting for the same model's instance it ran after it: the hooks and the
     * engine calls, or the skips of stale or uninitialised jobs. A job on a wait list (its
     * model's instances were busy) counts as well, from its push until a thread takes it to
     * run it or, at a stop, to give it up; idle threads waiting for work count nothing. Every
     * thread that runs jobs keeps it (the pool and user-created threads, and a host driving
     * execute() itself): two atomic updates per job, none on the audio thread. The library-unload
     * hook waits on it (Core::shutdown()'s backstop at dlclose); the counter has static storage
     * duration like the thread counters. Wait-free.
     */
    static unsigned int get_num_in_flight() noexcept;

    /**
     * @brief True while at least one thread that takes the queue's work is inside run_loop(),
     * on every platform.
     *
     * The relaxed read of the same count get_num_loop_active() reports (the thread groups'
     * threads plus every user-created thread that runs the loop and takes the queue's work),
     * for the waits for a chunk
     * (Core::wait_for_chunk): a wait whose completion no thread could ever signal ends
     * with Core::WaitOutcome::NoThread instead of running to its deadline. A host that
     * drives execute() itself without run_loop() is not counted. WebAssembly: a thread of
     * start() counts from the start on, while its Wasm Worker still imports its module (as
     * natively the pool is inside its loops by the time a prepare returns). Wait-free.
     */
    static bool any_loop_active() noexcept;

    /**
     * @brief The wake word: says that the inference queue may have work, or that a thread was
     * told to stop.
     *
     * Called after every enqueue into the inference queue (Core::enqueue_inference_or_drop, a
     * stateful session's next dispatch, the drain's requeue), by request_stop() and stop(), and
     * on WebAssembly by the unload of a JavaScript engine's model, whose objects each thread
     * releases at its next execute() (src/platform/emscripten/em_hooks.cpp).
     * On WebAssembly it increments a process-wide word and wakes every Worker parked on it
     * (memory.atomic.notify): run_loop()'s last backoff phase parks on the word for at most
     * 5 ms (memory.atomic.wait32) instead of yielding and sleeping, which in that libc spins
     * on the clock and keeps a core busy. A notify that misses a parked thread costs that
     * thread at most the 5 ms bound. Natively it does nothing: the polling loop sleeps and the
     * blocking one wakes on the queue's semaphore. Wait-free and real-time safe (the audio
     * thread calls it on every submission).
     */
    static void notify_work() noexcept;

private:
    /**
     * @brief The spin-with-backoff wait for work: runs one job, or returns at a stop.
     *
     * Retries the dequeue (run_next_job()) with a detail::Backoff of the thread's schedule
     * (m_backoff) between two empty looks, until a job ran or the thread is told to stop. On
     * WebAssembly the last phase parks on the wake word instead (notify_work()).
     */
    void exponential_backoff();

    /// execute()'s body, without its scope of the timer on Windows: run_loop() calls it under
    /// the scope it holds for its whole life.
    bool run_next_job();

    /**
     * @brief The loop of a thread that takes none of the queue's work (takes_queue_work()
     * false: a host thread of ANIRA_THREAD_NORMAL alone while the realtime group has threads of
     * its own): waits for should_exit() in slices, natively of 5 ms (the blocking wait's
     * exit-check interval), on WebAssembly parked on the wake word, which a stop bumps.
     */
    void wait_for_stop();

#ifndef __EMSCRIPTEN__
    /**
     * @brief Processing loop for ANIRA_WAIT_BLOCKING
     *
     * Runs every job wait_for_job() takes, until should_exit(). The same last resort as
     * run_loop(): an exception that reaches the loop body is logged once per prepare
     * (anira::RtSite::InferenceThreadBodyThrew) and the loop continues.
     */
    void run_loop_blocking();

    /**
     * @brief The ANIRA_WAIT_BLOCKING wait for one job, into m_inference_data
     *
     * detail::spin_then_block: the spin of the thread's schedule (m_backoff's immediate and
     * paused looks, a dequeue each), then asleep on the job queue's semaphore
     * (detail::JobQueue::wait_dequeue_until) until a job comes, which wakes the thread at once,
     * in slices of 5 ms (a loose deadline) after each of which it asks should_exit(): a stop is
     * seen within a slice, as late as the kernel's own timeout allows.
     *
     * @return True with a job dequeued; false at a stop
     */
    bool wait_for_job();
#endif

    /**
     * @brief Dispatches the inference request currently held in m_inference_data
     *
     * Shared by both wait strategies after a successful dequeue. A request whose plan runs on
     * a shared instance of a loaded model (wait_list_of()) is run only with an instance
     * claimed (engine::Loaded::try_claim): when every instance is busy the request goes on the
     * model's wait list and this returns; when older requests of the model wait, the oldest
     * runs first and this one queues behind it. Holding an instance, the thread runs the
     * request, then the model's waiting requests one after the other (take_waiting()), and
     * gives the instance back when none waits; a waiting request taken after should_exit()
     * turned true is given up (its chunk fails as zeros) instead of run. Every other request
     * runs at once (process_job()), on the executor this thread names: a gated session's own
     * (Core::k_own), any other's through the claim loop on the shared slots
     * (Core::k_unclaimed), never an own executor beside them.
     */
    void process_dequeued_inference();

    /**
     * @brief The wait list of the model a request runs on, if its plan claims a shared instance
     *
     * The InstanceWaitList of the plan slot the request's chunk carries
     * (ThreadSafeStruct::m_slot), with the loaded model in @p loaded, for a live request (not
     * stale, its session initialized) whose plan's prepared handle claims an instance
     * (engine::Prepared::claims_instance); nullptr for every other request, which needs no
     * instance.
     */
    InstanceWaitList* wait_list_of(const InferenceData& job, engine::Loaded*& loaded);

    /**
     * @brief The next waiting request of a model, for the thread that holds @p instance of it
     *
     * Pops the oldest waiting request into @p job and keeps the instance. When none waits, gives
     * the instance back and looks again: a request pushed meanwhile whose own claim failed
     * against this thread's instance is seen, the instance claimed again (into @p instance) and
     * the request taken, unless another thread claimed the instance first (it takes it then).
     *
     * @return True with a request in @p job and @p instance claimed; false with nothing claimed
     */
    static bool take_waiting(InstanceWaitList& waiting,
                             engine::Loaded& loaded,
                             uint32_t& instance,
                             InferenceData& job) noexcept;

    /**
     * @brief A shared instance of a loaded model this thread holds while it serves the model's
     * waiting requests, and the next of them
     *
     * process_job() fills it (take_waiting()) right before its request stops counting for its
     * session's drain, so the model and its wait list, which that session's plan slot holds,
     * are alive for the step whatever the release of the session does after it; the request
     * taken holds its own session.
     */
    struct InstanceHold {
        InstanceWaitList* m_waiting = nullptr;
        engine::Loaded* m_loaded = nullptr;
        uint32_t m_instance = 0;  ///< the instance held
        InferenceData m_next;     ///< the next waiting request, when m_taken
        bool m_taken = false;     ///< whether m_next holds a request and m_instance is still held
    };

    /**
     * @brief Runs a request this thread holds an instance for, then the model's waiting
     * requests one after the other, until none waits and the instance is given back
     *
     * The loop behind a claimed instance (process_dequeued_inference(), serve_ticket()): each
     * request through process_job() on the held instance, which takes the next waiting request
     * into @p hold before its request stops counting; a request taken from the wait list after
     * should_exit() turned true is given up (Core::k_given_up) instead of run.
     *
     * @param job The request; empty on return
     * @param hold The instance held for it
     * @param from_wait_list Whether @p job was taken from the model's wait list
     */
    void run_held(InferenceData& job, InstanceHold& hold, bool from_wait_list);

    /**
     * @brief Serves a hybrid session's ticket, or drops it: the inference thread's side of a
     * call the driver thread shares (Core::run_batch)
     *
     * Serves it only if it can start at once (D20): the session is initialised, the chunk the
     * ticket names still holds the ticket's formation and is UNCLAIMED
     * (SessionElement::ticket_chunk), and the plan's pooled model has a shared slot free
     * (engine::Loaded::try_claim) with no job waiting for one (InstanceWaitList::has_waiting).
     * Then it claims the chunk (CompletionWord::claim_for_pool: UNCLAIMED to POOL, one
     * compare-and-swap; the driver thread may have claimed it first), runs its inference on the
     * claimed slot (Core::run_inference; not for a chunk a reset made stale meanwhile), completes
     * its word (DONE, the semaphore released for a registered driver-thread waiter), and ends as
     * a worker job's holder ends: it takes the model's next waiting job into @p hold before it
     * gives the slot back (take_waiting(), #197's release-then-look). A slot it claimed for a
     * ticket it then drops (jobs waiting, or the chunk claimed by the driver thread) goes back
     * the same way. Otherwise the ticket is dropped and its chunk is the driver thread's. A
     * ticket never goes on a wait list. The ticket's counts go back on every path
     * (Core::release_ticket), behind the chunk's own.
     *
     * The claim names a formation by its 24-bit claim sequence alone, which wraps: a ticket
     * that waited in the queue across 2^24 formations of its session may claim a later
     * formation of its struct whose sequence matches. A chunk claimed that way that runs another
     * plan than the ticket's (a variant switch between the two) is not run on the slot of the
     * ticket's model: it is a dropped hop, as a job the queue refused is (RtLatch::record_drop,
     * ANIRA_ERROR_CAPACITY in the handler's rt_error), which completes as zeros
     * (SessionElement::complete_with_zeros) and delivers silence at its stream position; the
     * ticket counts as dropped. One of the ticket's own plan runs as its ticket would have run
     * it.
     *
     * @param ticket The ticket (InferenceData::Kind::Ticket); empty on return
     * @param hold Receives the held instance and the waiting job taken (InstanceHold::m_taken)
     * @return Whether a waiting job was taken into @p hold, for run_held()
     */
    bool serve_ticket(InferenceData& ticket, InstanceHold& hold);

    /**
     * @brief Processes one request
     *
     * Skips the request if it is stale (its session's generation was bumped by a wait-free
     * reset) or its session is momentarily uninitialized (a prepare/release drain is in
     * progress), otherwise runs the chunk's inference on @p instance (Core::run_inference, the
     * body every inference runs through), then publishes the struct's done signal and, for a
     * gated task, ends the task's turn on the dispatch chain (the gate freed, the
     * next pending task dispatched). The stale skip does the same without the inference; the
     * uninitialized one completes the chunk as zeros and ends the task's turn without a
     * successor. The chunk's plan slot is taken off the chunk at the start and used from there
     * (ThreadSafeStruct::take_slot). The chunk's count on that slot and the session's
     * active-inference count are released and @p job emptied on every
     * exit path, and a last-resort handler completes a struct that was not signalled yet with
     * zeros (never signalling one twice), ends its turn on the chain as the end of a job does
     * (the gate freed and, unless the session is uninitialized by then, the next pending task
     * dispatched) and records ANIRA_ERROR_ENGINE on the session's latch.
     *
     * @param job The request; empty on return
     * @param instance What Core::run_inference() runs the chunk on (see there)
     * @param hold The instance this thread holds for the request, or nullptr: on every exit
     * path, before the request stops counting, the next waiting request of the model is taken
     * into it (InstanceHold::m_taken) or the instance given back
     */
    void process_job(InferenceData& job, uint32_t instance, InstanceHold* hold);

    /**
     * @brief Hands the session's next pending stateful task to the pool.
     *
     * Claims the next pending dispatch (stale entries are filtered to the free
     * pool by try_acquire_next_dispatch) and enqueues it into the global
     * inference queue. On a full queue the task completes as zeros at its stream
     * position, the gate is released and the next pending dispatch claimed in its
     * turn, until one is in the queue or none is pending: no task is left waiting
     * behind a free gate. Shared continuation of every gated task
     * boundary except the uninitialized skip, where the chain stops and the
     * pending tasks are left to the session's drainer. That exception shortens a
     * drain; it is not what makes one safe. Every dispatch counts its task on the
     * session before the enqueue, while the job that dispatches still counts
     * itself, so a drain never sees the session's count at zero in between: the
     * end of a job and the stale skip dispatch into a drain's window on that
     * ground, without a test of the session's initialized flag (process_job).
     *
     * @param session Session whose dispatch chain to continue
     */
    void dispatch_next_pending(const std::shared_ptr<SessionElement>& session);

private:
    InferenceQueue& m_next_inference;     ///< Reference to the thread-safe
                                          ///< queue containing inference
                                          ///< requests
    InferenceData m_inference_data;       ///< Current inference data being processed by this thread
    anira_wait_strategy m_wait_strategy;  ///< How run_loop() waits for new work when the queue
                                          ///< is empty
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

}  // namespace scheduler

}  // namespace anira

#endif  // ANIRA_INFERENCETHREAD_H
