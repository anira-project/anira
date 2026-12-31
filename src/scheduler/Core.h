#ifndef ANIRA_CORE_H
#define ANIRA_CORE_H

#include <anira/abi/enums.h>
#include <anira/abi/status.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "../utils/Backoff.h"
#include "../utils/RealtimeSanitizer.h"
#include "HardStream.h"
#include "InferenceThread.h"
#include "SessionElement.h"
#include "Warmup.h"

/// The context config the core reads (anira_context_config_* of anira/abi/config.h); its body
/// lives in src/capi/handles.h. Declarations that take it by const& or return it by value are
/// legal on the incomplete type; only Core.cpp needs the body.
struct anira_context_config;

namespace anira::engine {
/// One plan a session asks for (src/engines/Adapters.h): where its loaded model comes from
/// and the record of it. A parameter type here, complete in Core.cpp and at every caller.
struct PlanRequest;
/// The loaded model of a plan (src/engines/Adapter.h); a return type here, complete in Core.cpp.
class Loaded;
/// The engine object of a built-in engine (src/engines/Adapter.h); a return type here,
/// complete in Core.cpp and at every caller.
class BuiltinEngine;
/// Whether the thread that runs an engine call was told to stop (src/engines/Adapter.h); a
/// parameter type here, complete in Core.cpp and at every caller.
struct StopSignal;
}  // namespace anira::engine

namespace anira {

/// The core-owned real-time log drain thread (src/scheduler/LogDrainLoop.h); anira's own, not
/// tanh-lib's.
class LogDrainLoop;
/// What a model's figure is a figure of (src/scheduler/FigureKey.h): a parameter type here,
/// complete in Core.cpp and at every caller.
struct FigureKey;

namespace detail {
struct UnloadHook;
}  // namespace detail

/// The real-time latch a session records its failures into (include/anira/utils/RtLatch.h).
struct RtLatch;

/// What one inference of a chunk came to (Core::run_inference): ANIRA_OK, or the status of what
/// failed and the phase it failed in (ANIRA_PHASE_BEFORE_INFERENCE or ANIRA_PHASE_AFTER_INFERENCE
/// for a processor's hook, ANIRA_PHASE_INFERENCE for the engine or a throw).
struct InferenceOutcome {
    anira_status m_status = ANIRA_OK;
    anira_phase m_phase = ANIRA_PHASE_INFERENCE;
};

/**
 * @brief Process-wide inference core: session registry, the two thread groups, the pool of
 * loaded models and the run lists
 *
 * The core coordinates every inference session in a process (or, for a plugin, in the
 * binary that embeds anira): it owns the shared thread groups (the realtime and the normal
 * inference threads), pools the prepared models (the adapters of src/engines) between sessions
 * whose plans describe the same model, and holds the run lists (scheduler::RunLists: the
 * REALTIME and the NORMAL list) whose chunks the inference threads take.
 *
 * @par Lifetime
 * The core is immortal: its state lives in one heap-allocated State that is created on
 * first use and is never destroyed while the library is loaded. Nothing of it runs during
 * static teardown, so calling into the core is valid at any time, from any thread —
 * including from destructors of static or host-owned objects that happen to run late. The
 * core is reclaimed only when the library is unloaded and nothing is left (see
 * release_core_if_idle()); a plugin that is merely scanned (loaded and unloaded without
 * ever creating a session) allocates nothing.
 *
 * @par Thread group lifetime
 * Natively, the inference threads exist exactly while sessions exist. This is a rule enforced
 * by the session registry, not a side effect of reference counting: create_session() starts
 * the group that runs a session's work (from the configuration in effect) when it registers
 * the session, and release_session() stops and joins every inference thread — before it returns,
 * inside the same critical section — when it unregisters the last one. A plugin host may therefore
 * unload the plugin's shared library as soon as the last handler has been destroyed: no thread of
 * anira's is alive at that point.
 *
 * A plugin destroys its handlers before its host unloads it, from its instance teardown or
 * its module-exit entry point, and never from its own static destructors, which run inside the
 * unload under the loader lock. On ELF and Mach-O platforms a library-unload hook additionally
 * calls shutdown() as a backstop for hosts that unload a plugin while an instance is still
 * alive: an idle pool is joined; with an inference in flight (InferenceThread::
 * get_num_in_flight()) the hook tells the pool's threads to stop and waits a bounded time
 * (two seconds) for the inferences, and when one is still running — it can never finish while
 * the unload holds the loader lock (a runtime that takes it mid-inference, LibTorch's first
 * inference on a thread among them) — writes a message to stderr and aborts instead of hanging.
 * At process exit the hook waits without a bound, as no loader lock is held there. Windows
 * offers no safe equivalent (nothing that runs at DLL detach may wait for a thread), so a
 * plugin that wants that protection there calls shutdown() from its module-exit entry point
 * (CLAP `deinit`, VST3 `ExitDll`) — see the troubleshooting guide.
 *
 * @par Configuration
 * The core reads the context config, the C struct behind anira_context_config_* (its body is
 * src/capi/handles.h): a 3.x context passes its own through register_context(), and a
 * handler's session passes its context's through create_session(). Of the struct only the
 * scalars matter here — the two thread groups' counts and idle waits, log level, drain, drain
 * interval and queue capacity; the sink, the flags, the device blocks and the extensions are the
 * context's business. The first user's config (sanitized: see sanitize_config()) is the one in
 * effect; every later one is reconciled against it (log level: the most verbose requested level
 * wins; which thread group is SHARED, the groups' idle waits, drain mode, queue capacity and
 * interval: the first wins, with a warning; a group's count: a prepare grows the group to the
 * largest among the live contexts and its own, and no running group shrinks, #211). Decision and
 * mutation happen in one critical section, so no session can observe a configuration other than
 * the one its group was built with.
 *
 * @note One core per binary. A shared libanira is shared by everything that links it;
 *       a plugin that embeds anira statically has its own. (On GCC/Linux, two such plugins
 *       used to share one core by accident through unique-symbol binding; they no
 *       longer do.)
 *
 * @see SessionElement, InferenceThread
 */
class Core {
public:
    // Never instantiated: every member is static over the one State of this copy of anira.
    Core() = delete;
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;
    Core(Core&&) = delete;
    Core& operator=(Core&&) = delete;
    ~Core() = delete;

    /**
     * @brief Creates and registers a new inference session
     *
     * Applies or reconciles the given context config (see the class description), resolves
     * the session's instance count (1 for a stateful session, else the max_instances the
     * handler's variants declare, VariantBounds::m_max_instances: ANIRA_INSTANCES_AUTO becomes
     * the pool's size, at least 1, and a count above the pool's size is clamped to it, with a
     * warning; every request's instance count, its own variant's, takes the same rule, and
     * the variants of a shared handler declare one value), builds the
     * session over the handler's processor runner and configuration, builds its plan table
     * from the requests (one plan per request, in order: a built-in or a registered engine's
     * loaded model is taken from the pool when an equal one exists there and loaded once
     * else, whether the session is stateful or not, with this session's prepared handle over
     * it), and registers it. The thread group that runs the session's work is
     * built or grown from the configuration in effect (its threads are started by
     * prepare_session()). With a Hard half the session gets its Hard stream, sized for the pool's
     * worst pickup when its inferences run on the inference threads; without one it is the
     * contract-neutral part alone, whose chunks the inference threads run
     * (SessionElement::execution_under).
     *
     * Registration is the last step: if anything before it throws (typically an engine
     * that cannot load its model), the registry, the thread groups and the configuration are
     * left exactly as they were and every loaded model this session acquired is released
     * again. Nothing leaks.
     *
     * @param handler The C handler the session is made for (SessionElement::m_handler: what a
     * control entry of the handler called inside a chunk of the session is refused by,
     * ChunkMark); nullptr for a session of no handler (a test's)
     * @param processor The handler's processor runner: the phases of every chunk, and the port
     * vectors that hold the Hard stream's rings
     * @param bounds What sizes the session over the handler's variants: the largest internal
     * latency per output and the instances they declare (VariantBounds), copied
     * @param derived The form of the stream: what the validator derived for the handler's
     * variants under the contract, read by the session
     * @param hard The Hard half of the contract of the prepare, read by the session's Hard
     * stream; nullptr builds a session without a Hard stream (the form and the Hard half outlive
     * the session: the C handler holds them)
     * @param requests One plan per entry, in dense-index order: what the session's plan
     * table holds (the C handler asks for exactly its plans); never empty
     * @param context_config Configuration of the core as requested by this session: the
     * handler's context's config, passed through unchanged
     * @param rt_latch The real-time latch the session records its failures into: a 3.x
     * handler's own (so anira_handler_rt_error reads one word); nullptr gives the session
     * its own. Reaches the SessionElement constructor and is published by the same
     * lifecycle lock that registers the session
     * @param selection The atomic that holds the session's selected plan: a 3.x handler's own
     * (so anira_handler_get_plan reads one word of the handler); nullptr gives the session its
     * own. Reaches the SessionElement constructor, which sets it to 0
     * @param work_class The session's class of work (SessionElement::m_work_class):
     * ANIRA_THREAD_REALTIME (every Hard session, an Async REALTIME handler's) or
     * ANIRA_THREAD_NORMAL (an Async NORMAL handler's): the group whose threads run it grows, and
     * the session joins that class's run list at its prepare
     * @return Shared pointer to the newly created session
     * @throws std::invalid_argument for an empty request list
     *
     * @note Thread-safe: may be called from any non-realtime thread, including
     *       concurrently with other sessions' lifecycle calls.
     */
    static std::shared_ptr<SessionElement> create_session(
        const anira_handler* handler,
        capi::ProcessorRunner& processor,
        const VariantBounds& bounds,
        const capi::Derived& derived,
        const capi::HardContract* hard,
        std::vector<engine::PlanRequest> requests,
        const anira_context_config& context_config,
        RtLatch* rt_latch = nullptr,
        std::atomic<uint32_t>* selection = nullptr,
        uint32_t work_class = ANIRA_THREAD_REALTIME);

    /**
     * @brief Releases an inference session and its resources
     *
     * Drains the session's in-flight inferences, unregisters it and releases its prepared
     * models. When this was the last session, every inference thread is stopped and
     * joined before this function returns, in the same critical section as the
     * unregistration — after the last InferenceHandler is destroyed no anira thread exists.
     *
     * @param session Shared pointer to the session to release
     *
     * @note Thread-safe: may be called from any non-realtime thread, including
     *       concurrently with other sessions' lifecycle calls.
     */
    static void release_session(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Blocks until none of the session's chunks is on its ring or running.
     *
     * Quiescence barrier for the control-thread paths (prepare_session, release_session), behind
     * the session's removal from the run list (scheduler::RunList::remove: no pick sees the
     * session any more): pops the chunks left on the session's ring and completes them as
     * silence at their stream positions (a hybrid call's leftover offer is popped alone: its
     * chunk is the driver thread's), then sleeps until none of the session's chunks is counted
     * in flight (SessionElement::m_active_inferences: a pick counts the chunk it takes inside its
     * read section, which the removal waited for). Nothing of another session is touched.
     *
     * @param session The session, uninitialised and off the run list
     *
     * @warning Blocking (sleeps in 50us steps) — never reachable from a real-time path;
     *          annotated ANIRA_BLOCKING so RealtimeSanitizer reports any call from a
     *          [[clang::nonblocking]] core deterministically.
     * @note prepare_session and release_session call it; public so that the white-box tests
     *       drive it on its own.
     */
    static void quiesce_session(const std::shared_ptr<SessionElement>& session) ANIRA_BLOCKING;

    /**
     * @name A registered session's plan list, changed while its stream runs
     *
     * The control side of a plan that joins or leaves a session behind its create: the list
     * that owns the plan slots (SessionElement::m_plans) changes under the lifecycle lock,
     * because the release of another session walks the lists of all registered sessions under
     * it. None of the five publishes anything: the driver thread stamps from the table the
     * session's handler publishes (SessionElement::publish_plans, or stage_plans and
     * commit_plans around the change), and a slot that left the list is freed by its remover
     * once SessionElement::synchronize_plans() and wait_until_unused() returned. Control
     * threads only; the caller is the session's handler (its control lock serialises its own
     * calls).
     * @{
     */

    /**
     * @brief Makes room in the session's list for `count` more plan slots
     *
     * The one step of an append that can fail (std::bad_alloc; the list is as it was then):
     * the add_plan_slot() calls that follow, up to `count` of them, allocate nothing. For a
     * caller that must have everything that can fail behind it before it changes the list
     * (anira_handler_add_variant's commit). The room stays when it is not used.
     */
    static void reserve_plan_slots(const std::shared_ptr<SessionElement>& session, size_t count);

    /**
     * @brief Appends a plan slot to the session's list
     *
     * The slot arrives complete: its loaded model, this session's prepared handle over it, and
     * the id strings interned in THIS session (SessionElement::intern_id, or
     * SessionElement::StagedIds). Nothing stamps it before the next publication of the list
     * (SessionElement::publish_plans, commit_plans). It allocates when the list is full, and
     * not behind reserve_plan_slots().
     *
     * @return The plan's index, its position in the list
     */
    static uint32_t add_plan_slot(const std::shared_ptr<SessionElement>& session,
                                  std::shared_ptr<SessionElement::PlanSlot> slot);

    /**
     * @brief Takes a plan's slot out of the session's list; its entry stays, empty
     *
     * The published table still names the slot, and chunks may count on it: the caller holds
     * the slot it gets until it has published the list again, waited for the read leases
     * (SessionElement::synchronize_plans) and for the chunks (wait_until_unused). Then it gives
     * the prepared handle back, lets the pool forget the model (release_loaded_if_unheld) and
     * drops the slot, on its own thread. Allocates nothing.
     *
     * @return The slot, or null for an index the list does not have or an empty entry
     */
    static std::shared_ptr<SessionElement::PlanSlot> take_plan_slot(
        const std::shared_ptr<SessionElement>& session,
        uint32_t plan);

    /**
     * @brief Lets the pool's entry of a loaded model go when no registered session's plan list
     * holds the model any more
     *
     * What Core::release_session does for every plan of a session, for one model: the step
     * behind take_plan_slot() once the taken slot's prepared handle is given back. The model
     * itself unloads with its last holder (the slot the caller still has).
     */
    static void release_loaded_if_unheld(const std::shared_ptr<engine::Loaded>& loaded);

    /**
     * @brief Waits until no chunk counts on a plan slot any more
     *
     * The slot left the published table and SessionElement::synchronize_plans() returned, so
     * no chunk is stamped with it any more: its count (PlanSlot::active_chunks) only falls. It
     * reaches 0 without the driver thread: an inference thread ends every chunk on the
     * session's ring or running, so with every inference thread busy the wait lasts until they
     * take the ring's chunks. Then it waits for the run list's picks (RunList::synchronize): a
     * ring's entry names the slot's model, which a pick reads, so behind this call nothing reads
     * the slot and the caller may free it. Blocks for as long as an inference of the plan runs
     * (an engine call that never returns never lets it return).
     */
    static void wait_until_unused(const SessionElement::PlanSlot& slot) ANIRA_BLOCKING;
    /** @} */

    /**
     * @brief Stops and joins the inference threads, regardless of registered sessions
     *
     * Idempotent and cheap when there is nothing to do (in particular it never creates the
     * core: a binary that never created a session pays nothing). Registered sessions
     * stay registered; the pool is rebuilt by the next create_session() into an empty
     * registry.
     *
     * With the default lifecycle the pool is already gone once the last session was
     * released, so this is a backstop for hosts that unload a plugin's library while an
     * instance is still alive. On ELF/Mach-O it is called automatically from a
     * library-unload hook, which first gives the inferences in flight a bounded wait and
     * aborts with a message when one is still running (see the class description); on
     * Windows nothing that runs at DLL detach may wait for a thread, so call it from your
     * module-exit entry point (CLAP `deinit`, VST3 `ExitDll`) — those run before the host
     * unloads the library and outside the loader lock.
     *
     * @note Not real-time safe (joins threads). Logs an error if sessions are still
     *       registered — a host that unloads live instances is a host bug; the sessions'
     *       memory is leaked, no thread is.
     */
    static void shutdown();

    /**
     * @brief Forwards the records anira's real-time paths have logged to the log sinks
     *
     * The audio thread and the inference threads log into a lock-free queue owned by
     * the core (see anira_context_config_set_log_drain). Under ANIRA_LOG_DRAIN_MANUAL the
     * host calls this periodically (e.g. from a UI timer); under ANIRA_LOG_DRAIN_THREAD
     * the core's own thread does it and this call is just an extra flush. Returns the number of
     * records delivered. Not real-time safe: the sinks (platform log, file, the host's
     * callback) run on the calling thread. Runs the real-time latch summary
     * (report_rt_latches()) after the drain, so a host that pumps the queue itself
     * (ANIRA_LOG_DRAIN_MANUAL, WebAssembly) gets the summary from its pump.
     */
    static size_t drain_log();

    /**
     * @brief The summary of the real-time latches: reports every condition that kept
     * occurring since it was last reported
     *
     * The real-time sites of the scheduler (anira::RtSite) and the handlers' latches
     * (SessionElement::m_rt) log a failure once per re-arm and count the later occurrences.
     * This pass, run after every drain (the drain thread's post-pass, and drain_log()), logs
     * one synchronous Warning per site and per session whose suppressed count grew past
     * what the previous pass reported, with the delta — growth only, never a re-arm: a site
     * is re-armed by prepare_session(), a handler's latch by anira_handler_prepare /
     * anira_handler_reset, and a re-arm zeroes both counters. At most one pass per
     * anira::detail::rt_summary_interval_ms() (10 s by default; the tests lower it);
     * two callers never interleave (the second one leaves). The session half takes the
     * lifecycle lock with try_to_lock and is skipped while the lock is contended (this
     * also runs from the failure-path drain of a control entry). Not real-time safe: the
     * sinks run on the calling thread.
     */
    static void report_rt_latches();

    /**
     * @brief Frees the core if nothing uses it
     *
     * Deletes the core when no session, context or handler is registered, no pool thread
     * exists, no user-managed inference thread object exists (make_inference_thread(): from its
     * making to its destruction, started or not, RunLists::m_objects) and no thread is inside
     * its loop. The next call into the core creates a fresh core. Called from the library-unload
     * hook after shutdown(), so that a plugin's load/unload cycle leaves no memory behind.
     *
     * @warning Only safe when no other thread can call into anira concurrently (which is
     *          the case at library unload). Never blocks: if the lifecycle lock is held by
     *          someone, nothing is freed.
     *
     * @return True if the core was freed, false if it did not exist or is in use
     */
    static bool release_core_if_idle();

    /**
     * @brief Whether the core currently exists
     *
     * True from the first call that needs the core (typically create_session()) until
     * release_core_if_idle() frees it. Diagnostic; used by the tests.
     *
     * @return True if the core is allocated
     */
    static bool has_core();

    /**
     * @brief How many inference threads sleep on the realtime run list's semaphore now
     *
     * The threads of an ANIRA_WAIT_BLOCKING realtime group past their spin
     * (scheduler::RunList::sleepers): the ones a submit wakes, with a system call on the
     * submitting thread. 0 without a core, under ANIRA_WAIT_SPIN_BACKOFF and on WebAssembly.
     * Diagnostic; used by the tests.
     *
     * @return The sleepers, a relaxed snapshot
     */
    static uint32_t num_realtime_sleepers();

    /**
     * @brief How many wakes of the realtime run list's sleepers called into the kernel so far
     *
     * One per call of the driver thread that posted units while an inference thread slept on
     * the semaphore (scheduler::RunList::wake), one per other post that found a sleeper. Counted
     * in a build with tests (ANIRA_TEST_SEAMS); 0 in any other, without a core and on
     * WebAssembly. Diagnostic; used by the tests.
     *
     * @return The wakes, a relaxed snapshot, wrapping
     */
    static uint32_t num_realtime_wake_calls();

    /**
     * @brief How many units the realtime run list's semaphore counts now: posted, not taken yet
     *
     * A thread a post woke stays registered among the sleepers (num_realtime_sleepers) until it
     * runs and takes its unit: a test that waits for its threads to be idle waits for this to be
     * 0 too. 0 without a core and on WebAssembly. Diagnostic; used by the tests.
     *
     * @return The units, a snapshot
     */
    static uint32_t num_realtime_units();

    /**
     * @brief Waits until every pick of both run lists that began before the call has ended (their
     * grace period, scheduler::RunList::synchronize); nothing without a core
     *
     * A test seam's removal while threads pick (scheduler::RunList::set_pick_seam,
     * set_scan_seam): behind it no pick runs the removed seam any more, so what its context
     * names may die. Control thread, never inside a pick. Diagnostic; used by the tests.
     */
    static void synchronize_run_lists();

    /**
     * @brief The core's Hard reserve (scheduler::Reserve: its limit, its Async chunks running and
     * their high-water mark); nullptr without a core. Diagnostic; used by the tests.
     */
    static scheduler::Reserve* hard_reserve();

    /**
     * @brief The core's engine object of a built-in engine of this build, one per engine
     * while anything holds it
     *
     * Made at the first call (engine::make_builtin_engine) and remembered weakly: every
     * loaded model of the engine holds the one object (make_builtin_loaded), the context's
     * probe holds it while it asks, and the last holder frees it on its own thread. So what
     * the engine builds at its init (an ONNX Runtime or a LiteRT environment with the level
     * in effect on its logger, ExecuTorch's runtime initialisation, LibTorch's thread count)
     * is shared by every loaded model of the engine and dies with the last of them: a failed
     * load leaves nothing behind, and no runtime environment is torn down at process exit by
     * the unload hook, after the runtime's own statics (where macOS aborted). The next call
     * makes a new object whose init runs again. The first session that loads a model of the
     * engine initialises it (acquire_loaded_locked, under the lifecycle lock); the context's
     * probe asks the object for its providers before or after that. Takes the engine mutex
     * alone, never the lifecycle lock, so a callback that runs under that lock may probe a
     * context.
     *
     * @param engine A built-in engine
     * @return The object, or NULL for an engine this build does not carry
     */
    static std::shared_ptr<engine::BuiltinEngine> builtin_engine(anira_engine engine);

    /**
     * @brief Registers a 3.x context as a user of the core
     *
     * A live context counts like a session for the configuration in effect and for the
     * real-time log queue: the first user's configuration (context, handler or session) is
     * the one in effect, every later one is reconciled against it (log level most verbose
     * wins; which thread group is SHARED, the groups' idle waits, drain mode, queue capacity
     * and interval first win with a warning), the log queue and, under
     * ANIRA_LOG_DRAIN_THREAD, the drain thread exist while any user does. The context's two
     * thread counts join the ones a later prepare grows a group to while it lives
     * (group_target_locked). A thread group still starts at the first session that runs on it
     * and stops with the last one (on WebAssembly every group with threads of its own starts
     * here and lives while a context does).
     *
     * @param context_config The context's configuration, the C struct itself (its
     * extensions were already walked by anira_context_create; the core reads the scalars)
     * @return The context's two counts as the core holds them, what unregister_context() takes
     * back (a count resolved again later could differ: ANIRA_THREADS_AUTO follows the online CPU
     * count)
     * @throws std::runtime_error when the drain thread cannot be started
     */
    static scheduler::GroupSizes register_context(const anira_context_config& context_config);

    /**
     * @brief Unregisters a context; when it was the last user of the core the drain
     * thread is stopped and the queue flushed through the sinks on the calling thread.
     * Its thread counts leave the ones a later prepare grows a group to; no running group
     * shrinks.
     *
     * @param counts What register_context() returned for the context
     */
    static void unregister_context(const scheduler::GroupSizes& counts);

    /// Number of registered contexts (0 without a core).
    static unsigned int get_num_contexts();

    /// Number of the two thread groups' threads inside their loops now
    /// (InferenceThread::is_in_loop), the user-driven ones left out: on WebAssembly what
    /// Context.ready() waits for to reach the groups' sizes. Takes the lifecycle lock; 0 without
    /// a core.
    static unsigned int get_num_group_threads_in_loop();

    /**
     * @brief Registers a 3.x handler as a user of the core
     *
     * A handler counts as a user of the core from anira_handler_create to
     * anira_handler_destroy (has_users_locked()), like a context: the log drain lives while
     * one does, the configuration generation does not reset while an unprepared handler
     * outlives its context, and anira_shutdown / release_core_if_idle() refuse. Nothing
     * else happens here — no pool, no drain: a context exists whenever a handler is
     * created, and the handler's session brings the config when it is prepared.
     */
    static void register_handler();

    /**
     * @brief Unregisters a handler; when it was the last user of the core the drain
     * thread is stopped and the queue flushed through the sinks on the calling thread,
     * as unregister_context() does.
     */
    static void unregister_handler();

    /// Number of registered handlers (0 without a core).
    static unsigned int get_num_handlers();

    /**
     * @brief The threads of a thread group right now (0 without a core, before the first
     * prepared session that runs on it, and for a group whose threads are the host's or
     * SHARED); what anira_num_realtime_threads and anira_num_normal_threads report.
     */
    static size_t get_group_size(scheduler::ThreadGroup group);

    /**
     * @brief The sizes the two thread groups will have once a session under this context
     * configuration is registered
     *
     * What the init record of a registration names for a session that does not exist yet
     * (the processor's init runs before the session's models load): the group that runs the
     * session's class of work (REALTIME work on the realtime threads, or the normal threads under
     * a realtime SHARED; NORMAL work on the normal threads, or the realtime threads under a
     * normal SHARED) grown to the largest count among the live contexts and this one's, the
     * other as it is; 0 for a group whose threads are the host's or SHARED. Takes the lifecycle
     * lock.
     *
     * @param context_config The context's configuration, the C struct itself
     * @param work_class The session's class of work (ANIRA_THREAD_REALTIME, every Hard
     *        handler's, or ANIRA_THREAD_NORMAL): the group that runs it is the one that grows
     * @return The groups' prospective sizes
     */
    static scheduler::GroupSizes prospective_group_sizes(
        const anira_context_config& context_config,
        uint32_t work_class = ANIRA_THREAD_REALTIME);

    /**
     * @brief The threads of the group that will run a session's REALTIME work once a session
     * under this context configuration is registered: of prospective_group_sizes(), the realtime
     * threads, or the normal threads under a realtime SHARED; 0 when they are the host's. What
     * a prepare asks to know whether anira runs inference threads for the handler. Takes the
     * lifecycle lock.
     */
    static size_t prospective_realtime_work_threads(const anira_context_config& context_config);

    /**
     * @brief How the threads that run a class of work wait for it: the idle wait of the group
     * that serves the class (the one named after it, or the other under ANIRA_THREADS_SHARED),
     * under the core's groups' shape once a user exists, else under this configuration's. What a
     * prepare sizes a pickup margin by. Takes the lifecycle lock.
     *
     * @param context_config The context's configuration, the C struct itself
     * @param work_class ANIRA_THREAD_REALTIME or ANIRA_THREAD_NORMAL
     */
    static anira_wait_strategy idle_wait_of_class(const anira_context_config& context_config,
                                                  uint32_t work_class);

    /**
     * @brief The thread count ANIRA_THREADS_AUTO stands for: half the hardware threads, at
     * least one
     *
     * What sanitize_config() resolves a group's ANIRA_THREADS_AUTO to (the normal threads'
     * on WebAssembly is SHARED), and what an engine's query reads for a context that leaves the
     * count to anira.
     */
    static unsigned int default_num_threads() noexcept;

    /**
     * @brief A thread group's count as a context config sets it, ANIRA_THREADS_AUTO resolved: the
     * realtime threads default_num_threads(); the normal threads the same natively and
     * ANIRA_THREADS_SHARED on WebAssembly, where a Wasm Worker has no OS class to tell the groups
     * apart. A count, 0 or ANIRA_THREADS_SHARED: what sanitize_config() stores and the refusal of
     * both groups SHARED (capi::thread_groups_refusal) checks.
     */
    static uint32_t resolved_count(const anira_context_config& config,
                                   scheduler::ThreadGroup group) noexcept;

    /**
     * @brief The threads a context config's count of `group` starts: resolved_count(), 0 for
     * ANIRA_THREADS_SHARED (and for 0, the host's threads). What the live contexts' counts hold
     * and what an engine's query reads for the count the context asks for.
     */
    static uint32_t threads_started(const anira_context_config& config,
                                    scheduler::ThreadGroup group) noexcept;

    /**
     * @brief Prepares a session for the Hard contract it reads
     *
     * Configures the specified session for the host blocks, budget and driver ratio of its
     * contract, with optional custom latency values. This method handles buffer allocation, latency
     * calculation, and session state updates, and starts the thread group that runs its work if it
     * is not running yet; a session on the driver thread (inline execution) joins no run list and
     * starts no inference thread. Every prepare of every session also
     * re-arms the process-wide latches of the scheduler's real-time sites (anira::RtSite; the only
     * place they are re-armed), logging one Warning per site with the count it suppressed since the
     * last prepare.
     *
     * @param session Shared pointer to the session to prepare
     * @param custom_latencies A caller's latency per output tensor (see CustomLatencies;
     * empty keeps every computed latency)
     * @param ring_dtypes The element type of every send and receive ring, per slot (see
     * RingDtypes; float32 for every slot not named)
     *
     * @throws What SessionElement::prepare throws (StatusError ANIRA_ERROR_CONFIG for a chunk past
     * the address space, std::invalid_argument, std::bad_alloc): the session is then off the run
     * list, not initialised and only fit to be released (release_session), which every caller does
     *
     * @note Thread-safe with respect to other sessions' lifecycle calls. Not
     *       safe against concurrent processing calls on the *same* session —
     *       the host must not process a session it is currently preparing.
     */
    static void prepare_session(const std::shared_ptr<SessionElement>& session,
                                const CustomLatencies& custom_latencies = {},
                                const RingDtypes& ring_dtypes = {});

    /**
     * @brief One plan's warm-up pass: ordinary inferences of the plan through the session, on the
     * inference threads, or on the calling thread for a session on the driver thread
     *
     * A session on the driver thread (SessionElement::on_driver_thread, inline execution) runs
     * each inference of its pass on the calling thread, on its own executor, the processor's
     * hooks and the declared state included, as its driver thread runs a stream's chunk
     * (run_batch): no inference thread is needed, and the figure stands in for the driver
     * thread's. Every other session's pass runs as follows.
     *
     * The contract's warm-up (the Hard stream's HardContract: UNTIL_STABLE or FIXED n) decides how
     * many, WarmupEstimator when to stop. Each inference is one job: a free struct of the
     * session's pool stamped with @p plan and the session's generation, its inputs the pool's
     * zero-filled storage (no pre_process), submitted as pre_process() submits a chunk (on the
     * session's ring of the run list), waited for (natively blocking, on WebAssembly spinning:
     * the main thread may
     * not block), and given back to the free pool without post_process: the rings are never
     * touched. Its time is the job's on its inference thread
     * (SessionElement::ThreadSafeStruct::m_inference_ns: the declared state's feed and capture,
     * the processor's inference hooks, the engine call), and the processor's own call of each
     * inference hook is timed inside it (m_before_inference_ns, m_after_inference_ns), which the
     * figure carries beside the whole. What the pass leaves in the session
     * (the structs' outputs, the declared state, a stateful engine's state) is the caller's to
     * clear: prepare_session() again, which quiesces the session, bumps the generation and
     * rebuilds the pool.
     *
     * The window lengths (D34): every inference of a pass runs one window length, the chunk
     * shaped for its anchor hop (SessionElement::shape_chunk). The pass runs the largest window a
     * call runs (HardStream::m_call_hops) first, which primes an engine's memory for the largest
     * (D33). Where the calls vary in length a pass at the smallest legal window follows, then one
     * at the legal window nearest their middle (capi::CallAnchorHops::middle_hop; none where no
     * legal window lies between), each under the contract's warm-up rule of its own. The figure is
     * the largest window's pass's times, the inferences of every pass together and CAPPED where one
     * pass did not settle; its points (WarmupFigure::m_points) are each pass's figure at the
     * anchor's window, a session whose calls run one window that window as both ends.
     *
     * Control thread, after prepare_session() and before any chunk of the session exists; the
     * session's plans have their prepared handles.
     *
     * @param session The session, prepared
     * @param plan The plan's index into the session's table
     * @return What the passes measured
     * @throws StatusError ANIRA_ERROR_INVALID_STATE when no inference thread is inside its loop
     * (a context without a pool whose host threads do not run; on WebAssembly a pool whose Workers
     * have not started yet; never for a session on the driver thread), at once when every
     * inference thread left its loop while the pass
     * waits, or when an inference has not completed within k_warm_up_timeout;
     * ANIRA_ERROR_ENGINE when an inference failed (its hook or its engine; the inference thread
     * logged why)
     */
    static WarmupFigure warm_up_plan(const std::shared_ptr<SessionElement>& session, uint32_t plan);

    /**
     * @brief One plan's warm-up pass of an Async session (D17, #355, #356): inferences of the plan
     * on the thread group that runs the session's class, under UNTIL_STABLE
     *
     * The session's jobs have one set of extents (scheduler::JobForm::fixed_shape: the caller
     * measures no other). Each inference is one reference of one window naming
     * scheduler::JobTable::k_warm_up_slot, pushed on the session's ring as a submit pushes a job
     * (push_job, then post_job: its unit on the run list of the session's class, a thread asleep
     * there woken), so the run list takes it as a job of one window, and its taker runs it as the
     * table's warm-up (scheduler::JobTable::run_warm_up): the chunk at the form's one window over
     * zeros, the inference timed on its thread, no pre_process or post_process. The caller waits
     * for its end (detail::Backoff: natively it sleeps between two looks, on WebAssembly it spins),
     * without a time limit (an Async inference may take minutes, and the reference may queue behind
     * other handlers' jobs: the prepare never fails for slowness). The figure's points carry the
     * anchor's one window at both ends (none without an anchor).
     *
     * Control thread of the handler's prepare, after prepare_session() and the user code's prepare,
     * before the handler takes jobs, or of an add, on its build's own session after
     * prepare_session() and the engines' prepares, before the commit; the table's scratch is made
     * (scheduler::JobTable::make_warm_up_scratch). What the pass leaves (the declared state, a
     * stateful engine's) is the caller's to clear: a stateful plan's engine resets at the first
     * job's inference, whose stream stamp no warm-up has (scheduler::JobTable::k_warm_up_stream).
     *
     * @throws StatusError ANIRA_ERROR_INVALID_STATE when no inference thread inside its loop
     * would take the session's class of work by that class's route (RunLists::route), and at
     * once when, while the pass waits, no such thread is left (its threads left their loops,
     * or the route moved) and none took the reference (the reference left on the ring is the
     * quiesce's to pop);
     * ANIRA_ERROR_ENGINE when an inference failed (its hook or its engine; the inference logged
     * why); ANIRA_ERROR_INTERNAL for a plan the session does not have or a ring without room
     */
    static WarmupFigure warm_up_job_plan(const std::shared_ptr<SessionElement>& session,
                                         uint32_t plan);

    /// How long the warm-up pass waits for one inference before the prepare fails: a hang guard
    /// (a Worker that never runs, a dead engine), far above any inference a stream could run.
    static constexpr std::chrono::seconds k_warm_up_timeout{10};

    /// How long the warm-up pass sleeps at a time while it waits for its chunk
    /// (warm_up_inference()).
    static constexpr std::chrono::milliseconds k_warm_up_slice{1};

    /// The longest a wait for a chunk sleeps on its semaphore before it checks again that an
    /// inference thread runs its loop (wait_for_chunk()).
    static constexpr std::chrono::milliseconds k_wait_slice{10};

    /// The instance argument of run_inference() for a call that claimed no shared instance ahead
    /// of the engine call and is no own executor's: it runs through the claim loop on the shared
    /// slots (Prepared::run_shared), never on an own executor the prepared handle has beside
    /// them. An inference thread passes it for a chunk whose plan claims no instance, of a
    /// session without an own executor of its own on the inference threads.
    static constexpr uint32_t k_unclaimed = UINT32_MAX;
    /// The instance argument of run_inference() for a call on the session's own executor
    /// (Prepared::run_own), the plan's reset boundary first: the caller names the executor, and
    /// only the one it belongs to passes this. An inference thread passes it for a chunk of a
    /// session whose chunks run one at a time (the run list's hold makes it the executor's one
    /// caller); the driver thread
    /// of a session on the driver thread passes it for its own calls (run_batch), and prepare's
    /// thread for that session's warm-up pass. A session without an own executor refuses it
    /// (ANIRA_ERROR_INTERNAL, no engine call).
    static constexpr uint32_t k_own = UINT32_MAX - 2;

    /**
     * @brief One inference of a chunk, on the thread that calls it: the one body every
     * inference runs through, whichever thread runs it
     *
     * The processor's before_inference (the processor runner feeds the declared state inside it,
     * ahead of the processor's own hook); when that returned ANIRA_OK, the engine call; when that
     * returned ANIRA_OK, after_inference (the processor's hook, then the declared state's
     * capture). A failed engine call (any other status) zeroes the outputs, marks the chunk as
     * completed as zeros, records ANIRA_ERROR_ENGINE on the session's latch
     * (SessionElement::m_rt) with one log record naming the status on the first occurrence since
     * the latch's re-arm, and skips after_inference, the rule of a failed hook. A hook or an
     * engine that throws does not unwind the caller either: the chunk delivers zeros and the
     * failure is ENGINE on the latch. So the body never throws (noexcept), whether an inference
     * thread or the driver thread calls it.
     *
     * The engine call builds the anira_engine_ctx of the chunk on this stack (instance 0 until
     * the adapter claims one, the chunk's entry, the two descriptor arrays of the struct in slot
     * order, the chunk's ticket: an Async job's, ANIRA_TICKET_INVALID under the Hard contract, no
     * flags) and runs exactly one plan's
     * prepared handle on it, the one of @p slot, the slot the chunk was stamped with in
     * pre_process(); neither the session's selection nor its plan table is read. The caller
     * names where the call runs, never the prepared handle: a claimed shared instance through
     * Prepared::run_claimed; k_own on the session's own executor through Prepared::run_own;
     * k_unclaimed through the claim loop of Prepared::run_shared, never on an own executor the
     * handle has beside the shared slots. On a stateful session's k_own call
     * the chunk's dispatch stamp and state epoch are compared with the ones the plan's engine
     * last ran under: a difference is the plan's first inference of a new stream (after
     * prepare, after a reset, behind a switch to another variant under
     * ANIRA_VARIANT_STATE_FRESH), so the adapter resets its engine's own state right before this
     * call's process and the stamps are adopted, per plan.
     *
     * Only a timed chunk (ThreadSafeStruct::m_timed: a warm-up pass's) reads the clock: its time
     * from before_inference to the end of after_inference goes into m_inference_ns, and the
     * processor runner times the processor's own call of each inference hook inside it. A
     * stream's chunk reads no clock and leaves its three times as they were.
     *
     * The caller holds the chunk and publishes its done signal behind this call; nothing here
     * signals, frees or dispatches.
     *
     * @param session The session the chunk belongs to
     * @param chunk The chunk: its descriptors, its buffers, its stamps
     * @param slot The slot of the plan the chunk was stamped with, which the caller holds
     * (ThreadSafeStruct::take_slot); nullptr fails the chunk as anira's own bug
     * (ANIRA_ERROR_INTERNAL)
     * @param instance The shared instance claimed for the chunk; k_own for a call on the
     * session's own executor; k_unclaimed for a call through the claim loop on the shared slots
     * @param stop Whether the calling thread was told to stop: what the claim loop of a
     * k_unclaimed call gives up on, and what the record of a call given up that way says
     * @return ANIRA_OK, or the failure with the phase it failed in (a hook's status, the engine's;
     * ANIRA_ERROR_ENGINE for a throw): what an Async job's ticket reports (scheduler::JobTable)
     */
    static InferenceOutcome run_inference(SessionElement& session,
                                          SessionElement::ThreadSafeStruct& chunk,
                                          SessionElement::PlanSlot* slot,
                                          uint32_t instance,
                                          engine::StopSignal stop) noexcept;

    /**
     * @brief Puts an Async job on its session's ring of the run list
     *
     * A submit's step behind its publication (scheduler::JobTable::publish), on any thread, inside
     * its lease on the session's plan table (scheduler::JobTable::with_plans): a removal of a
     * variant that waited for the leases finds every job of its plans on the ring. The push alone
     * (scheduler::Actor::push_shared); its unit is post_job()'s, behind the lease. No
     * allocation, no lock.
     *
     * @return Whether the ring took the job: a refusal means a position a pop preempted between
     * its two steps holds back (the ring is twice the ticket table, so this is rare), and the
     * submit takes the job back and answers ANIRA_ERROR_CAPACITY (scheduler::JobTable::unpublish)
     */
    static bool push_job(SessionElement& session,
                         const scheduler::ChunkRef& ref) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief The unit of a job push_job() put on its session's ring
     *
     * One unit on the semaphore of the threads that take the session's class and the wake of one
     * thread asleep there, whether the job may start now or not (scheduler::RunLists::post_for_job:
     * one system call while one sleeps, outside RealtimeSanitizer's scope for that call alone),
     * and the wake of a parked Worker. Behind the push, on the submitting thread. No allocation,
     * no lock.
     */
    static void post_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Cuts the jobs on an Async session's ring stamped with one of `plans` and takes them
     * off it, the other jobs kept in submit order (a removal of a variant with jobs in flight,
     * #359); how many references it took off
     *
     * The removal's step behind its table without the plans and the wait for the submitters'
     * leases (SessionElement::synchronize_plans), behind which every job of the plans is on the
     * ring (push_job) or taken by a thread. The session set aside off its run list, every window
     * of a job of the plans that no pick claimed is cut, a queued job's every window and a
     * partly claimed job's rest (a job of several windows stays at the ring's head until a pick
     * claims its last one, #346): a job with no window in flight ends CANCELLED with
     * ANIRA_ERROR_NOT_FOUND, or FAILED where the job's own failure stands (below), its count on its
     * plan slot given back, without its on_end; one with
     * a window in flight ends behind the last of them, on its inference thread, its on_end there
     * (scheduler::JobTable::end_unclaimed, JobError::Removed). The session goes back with a unit
     * (scheduler::RunLists::withdraw_jobs). A window a thread took before keeps its job's count
     * until its run ends: the caller waits for the windows in flight (wait_until_unused), one
     * inference each. A job whose end an earlier cause decided keeps it: one the host cancelled
     * ends with the host's ANIRA_OK, one with a failure, its submit's or a window's, FAILED with
     * its own error. Control thread of the session's handler; blocks for one pick at most and for
     * a submit between its claim of a ring position and its publication (a few stores). No
     * allocation.
     */
    static uint32_t withdraw_jobs(
        SessionElement& session,
        std::span<const std::shared_ptr<SessionElement::PlanSlot>> plans) noexcept;

    /**
     * @brief The figure the index holds for a key, when it answers a warm-up
     *
     * A figure answers UNTIL_STABLE when UNTIL_STABLE measured it, and FIXED n when UNTIL_STABLE
     * or FIXED m >= n did; a weaker one is measured again. Does not wait for a prepare that is
     * measuring the key (claim_figure() does). Any control thread.
     *
     * @param key What the figure is a figure of
     * @param mode The contract's warm-up (UNTIL_STABLE or FIXED)
     * @param iterations FIXED's count
     * @return The figure, or nothing (none, or a weaker one)
     */
    static std::optional<ModelFigure> find_figure(const FigureKey& key,
                                                  anira_warmup_mode mode,
                                                  uint32_t iterations);

    /**
     * @brief The figure for a key, or the right to measure it
     *
     * Waits while another prepare measures the key, then answers as find_figure(). Without an
     * answer, the key is the caller's to measure: a later claim of it waits until the caller
     * publishes (publish_figure()) or abandons (abandon_figure()) it. A caller holds one claim at
     * a time and waits for none while it holds one, so two prepares never wait for each other.
     *
     * @return The figure, or nothing (the caller measures now)
     */
    static std::optional<ModelFigure> claim_figure(const FigureKey& key,
                                                   anira_warmup_mode mode,
                                                   uint32_t iterations);

    /// The figure the claimer measured, for every later prepare of the key; ends the claim.
    static void publish_figure(const FigureKey& key, const ModelFigure& figure);

    /// Ends a claim without a figure (the pass failed): the next claim of the key measures.
    static void abandon_figure(const FigureKey& key);

    /**
     * @brief Gets the number of registered inference sessions
     *
     * @return Number of currently registered sessions
     */
    static int get_num_sessions();

    /**
     * @brief Notifies the core that new data has been submitted for a session
     *
     * Signals to the inference system that new audio data is available for processing
     * by the specified session. This triggers the inference pipeline to begin
     * processing the submitted data: the call forms the largest legal windows its anchor elements
     * allow (D22, HardStream::next_anchor_hop()), one chunk each, until fewer than the smallest
     * legal anchor hop are left, which wait for the next call; the elements of an input-driven
     * session (any streamable input) are what every streamable input ring holds, those of a
     * generator session (no streamable input) the reference-output samples demanded
     * (HardStream::m_pending_pull_samples). Where only one anchor hop is legal that is one chunk
     * per full hop. Where no struct is free every hop of the smallest anchor hop the call made
     * ready is dropped and filled under the miss policy. A session on the driver thread (inline
     * or hybrid execution) runs the inferences of the chunks it formed behind the formation loop,
     * on this thread, before the call collects (run_batch). Every chunk the inference threads may
     * run carries its deadline after the call's start (HardStream::m_deadline_rule, D15): under
     * worker execution the rule at the reference stream's elements waiting as the chunk forms
     * (HardStream::waiting_anchor_elements) and the call's block, under hybrid execution the
     * call's own share; added to `call_start`, it is what the run list orders the chunk's
     * reference by (scheduler::ChunkRef::m_deadline_ns). The clock is read here at most once, at
     * the first chunk the call hands to the inference threads, and only while `call_start` is
     * unread (call_start_ns()).
     *
     * @param session Shared pointer to the session that has new data available
     * @param plans The published plan table every chunk of this call is stamped from: the
     * version of the read lease the caller holds (SessionElement::claim_plans)
     * @param share Whether the call shares its chunks with the inference threads, as its entry
     * decided once for the whole call (InferenceManager::shares_call): run_batch's offers
     * @param call_block The least the call may carry on the reference stream, its block
     * (InferenceManager::reference_block_of_call: its count or request less the grid's fraction,
     * a push on an output reference the least its inputs' counts allow; 0 or less where it
     * carries none)
     * @param call_start When the call started: the start of its wait, or the epoch while the
     * call has read no clock; set to the clock now at its first chunk for the inference threads
     */
    static void new_data_submitted(const std::shared_ptr<SessionElement>& session,
                                   const SessionElement::PlanTable& plans,
                                   bool share,
                                   double call_block,
                                   std::chrono::steady_clock::time_point& call_start);

    /**
     * @brief The call's start in nanoseconds of steady_clock: `call_start`, read from the clock
     * now and kept there when the call has not read it yet (the epoch)
     *
     * Driver thread: what a chunk's deadline on the run list counts from (D15). One read of
     * steady_clock per call at most.
     */
    static int64_t call_start_ns(std::chrono::steady_clock::time_point& call_start) noexcept
        ANIRA_NONBLOCKING;

    /// The wake a driver thread owes for `units` it added to the run list's count in one call
    /// (push_chunk, push_offers): one, for all of them, behind its loop; nothing for none.
    static void wake_for(uint32_t units) noexcept ANIRA_NONBLOCKING;

    /// A deadline of a wait for a chunk: a point of steady_clock, or one of the two below.
    using Deadline = std::chrono::steady_clock::time_point;
    /// The deadline of a step that does not wait: the chunk's completion word is read once, and
    /// no clock and no semaphore are.
    static constexpr Deadline k_no_wait = Deadline::min();
    /// The deadline of a wait without limit (ANIRA_WAIT_FOREVER, the non-real-time mode).
    static constexpr Deadline k_forever = Deadline::max();

    /**
     * @brief How a wait ended (wait_for_chunk(), and the loops over collect_next())
     */
    enum class WaitOutcome {
        Done,      ///< the chunk is done; for a loop, what it waits for was collected
        Deadline,  ///< the deadline passed with a chunk it needs not done
        NoThread   ///< no inference thread runs its loop, so no chunk could ever complete
    };

    /**
     * @brief Whose wait wait_for_chunk() runs (collect_next() and collect_while() pass it on)
     *
     * Two facts follow from it: whether the wait ends when no inference thread is inside its
     * loop, and whether it runs outside RealtimeSanitizer's scope.
     */
    enum class Waiter {
        /// A wait a host asks for by name (a _wait twin, the 2.x deadline pop), the warm-up pass,
        /// an add's measurement and the non-real-time mode: it ends with WaitOutcome::NoThread
        /// once no inference thread is inside its loop, and RealtimeSanitizer checks it as any
        /// call (the non-real-time mode inside an ANIRA_NONBLOCKING entry included: the host set
        /// that mode).
        Explicit,
        /// The wait of an ordinary Hard entry under a driver ratio above 0
        /// (InferenceManager::process(), pop_data()): bounded by its deadline, it waits on
        /// without an inference thread in a loop (a host thread that pumps
        /// anira_inference_thread_execute may complete the chunk), and the wait itself runs
        /// outside RealtimeSanitizer's scope (detail::RtsanExempt), inside the entry's
        /// ANIRA_NONBLOCKING call. Never with k_forever: the non-real-time mode, which turns
        /// every deadline into k_forever, makes it an Explicit wait (collect_next()).
        DriverRatio
    };

    /**
     * @brief Waits for one chunk until it is done or the deadline passes: every wait of the
     * driver thread and of prepare's thread for a chunk an inference thread runs
     *
     * Reads the chunk's completion word first: a chunk already done, and every chunk under
     * k_no_wait, costs one load and nothing else; so does a chunk only the driver thread
     * completes (CompletionWord::awaits_driver, a session on the driver thread whose call has
     * not run it), for which no wait starts (Deadline). Otherwise it waits by the handler's
     * driver_wait as the prepare resolved it (the session's contract): the one place the driver
     * thread's primitive is chosen. ANIRA_WAIT_BLOCKING spins on the word through the backoff
     * schedule's immediate and paused looks and then sleeps on the chunk's semaphore
     * (detail::spin_then_block, the inference threads' wait for work too;
     * CompletionWord::wait_until, which touches the semaphore only as the chunk's registered
     * waiter), in slices of at most k_wait_slice; ANIRA_WAIT_SPIN_BACKOFF polls the word with
     * the backoff, every sleep no longer than the time the deadline leaves
     * (detail::Backoff::pause(limit), which sleeps through detail::sleep_for; on Windows on the
     * session's high-resolution timer, HardStream::m_driver_timer). On WebAssembly
     * the resolved strategy is always SPIN_BACKOFF, and the wait polls the word in a busy loop
     * (detail::cpu_pause() is empty there) and never sleeps or blocks (the audio worklet and the
     * main thread may not). Between two
     * slices or polls an Explicit wait checks InferenceThread::any_loop_active(); a DriverRatio
     * wait waits on to its deadline. The context's strategy, the inference threads' wait for
     * work, plays no part.
     *
     * @param session The session the chunk belongs to; it has a Hard stream (the driver_wait and,
     * on Windows, the timer are its)
     * @param chunk The chunk, formed and in flight
     * @param deadline Until when: k_no_wait reads the word once, k_forever waits without limit,
     * any other point waits until it passes (one in the past reads the word once more)
     * @param waiter Whose wait (Waiter): what no inference thread in a loop means, and whether
     * the wait is outside RealtimeSanitizer's scope
     * @param schedule The backoff of a SPIN_BACKOFF wait, and whose spin a BLOCKING wait spins
     * before it sleeps: the library's (every caller in the library); another one is the seam of
     * anira_backoff_probe, which measures this wait
     * @return Done, Deadline (not done at the deadline), or NoThread (an Explicit wait only)
     *
     * @note Not real-time safe for as long as it waits. A DriverRatio wait runs outside
     * RealtimeSanitizer's scope (detail::RtsanExempt) from its first slice or poll to its end,
     * nothing before it: an ordinary Hard entry, ANIRA_NONBLOCKING, waits here under a driver
     * ratio above 0. Under k_no_wait one acquire load.
     */
    static WaitOutcome wait_for_chunk(
        const std::shared_ptr<SessionElement>& session,
        SessionElement::ThreadSafeStruct& chunk,
        Deadline deadline,
        Waiter waiter = Waiter::Explicit,
        const detail::BackoffSchedule& schedule = detail::k_backoff_schedule);

    /**
     * @brief How one collection step ended (collect_next())
     */
    enum class Collect {
        Collected,  ///< the oldest chunk in flight was done and is post-processed, its struct free
        Deadline,   ///< the oldest chunk in flight was not done by the deadline
        Empty,      ///< nothing is in flight, or the oldest time stamp is no struct's (stale)
        NoRoom,     ///< a receive ring has no room for the fills owed or for the next chunk
        NoThread    ///< no inference thread runs its loop (see wait_for_chunk())
    };

    /**
     * @brief One collection step: the fills owed, then the oldest chunk in flight, waited for
     * until the deadline, then its post_process
     *
     * Places the fills of dropped hops owed ahead of the next chunk (HardStream::
     * place_pending_fills), finds the struct of the oldest time stamp of the current
     * generation, checks that every receive ring has room for it, waits for it
     * (wait_for_chunk(), without limit in the non-real-time mode whatever the deadline), and
     * post-processes it, which frees its struct and clears its completion word. Samples come
     * out in order, so the oldest chunk in flight is always the one a block needs next. The
     * one step under every collection (collect_while()): the nonblocking one
     * (collect_completed()), the every-chunk rule (wait_for_every_chunk()) and the block rule
     * (InferenceManager::wait_for_block). The driver thread (or the thread inside a _wait
     * twin).
     *
     * @param session The session to collect for
     * @param deadline As in wait_for_chunk(): k_no_wait collects only a chunk already done
     * @param waiter Whose wait, as in wait_for_chunk(); in the non-real-time mode an Explicit
     * one, whatever the caller says
     * @return How the step ended
     *
     * @note Real-time safe under k_no_wait outside the non-real-time mode: no clock, no
     *       semaphore, no allocation.
     */
    static Collect collect_next(const std::shared_ptr<SessionElement>& session,
                                Deadline deadline,
                                Waiter waiter = Waiter::Explicit);

    /**
     * @brief collect_next() step after step while a step collects: the loop under every
     * collection
     *
     * @param session The session to collect for
     * @param deadline_of Called before every step, its deadline: a collection that waits for
     * some chunks and not for others decides it per step (the block rule)
     * @param waiter Whose wait, as in wait_for_chunk()
     * @return The step that collected nothing and ended the loop (never Collect::Collected)
     */
    template <typename DeadlineOf>
    static Collect collect_while(const std::shared_ptr<SessionElement>& session,
                                 DeadlineOf&& deadline_of,
                                 Waiter waiter = Waiter::Explicit) {
        while (true) {
            const Collect step = collect_next(session, deadline_of(), waiter);
            if (step != Collect::Collected) { return step; }
        }
    }

    /// What a wait ended with, read off the step that ended its loop (collect_while()):
    /// Deadline and NoThread as they are, every other step (nothing in flight, stale, no room)
    /// Done: nothing more can be collected now.
    static WaitOutcome outcome_of(Collect last_step) noexcept;

    /**
     * @brief Collects completed inferences on the push side, as far as they fit
     *
     * Post-processes finished inferences in submission order and frees their
     * structs, exactly like new_data_request(), with one extra
     * guard: a result is only placed while every streamable receive ring can take
     * it (HardStream::receive_rings_have_room()). Otherwise the result stays in
     * its struct and false is returned -- the host is producing streamed output it
     * never pops. Called from InferenceManager::push_data() so that push-only hosts
     * (an analyser reading its non-streamable outputs) never exhaust the struct
     * pool. collect_next() under k_no_wait until a step collects nothing: the completion
     * words alone are read, never a semaphore or the clock; in non-real-time mode it waits
     * for every in-flight inference like every other collection point.
     *
     * @param session Shared pointer to the session to collect for
     * @return False if a completed result could not be placed because a receive ring is
     *         full, true otherwise
     */
    static bool collect_completed(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Requests new data processing for a session
     *
     * Requests that the inference system process data for the specified session.
     * This is used for scheduling and managing inference operations. The request
     * is processed immediately. Completed results are placed only while the
     * streamable receive rings have room for them (see collect_completed()), so
     * unread output is never overwritten.
     *
     * @param session Shared pointer to the session requesting data processing
     *
     * @note If the session is in non-real-time mode (see
     *       InferenceManager::set_non_realtime()), this blocks until the pending
     *       inference completes instead of returning immediately.
     */
    static void new_data_request(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief The every-chunk rule: collects every chunk in flight, waiting for each without
     * limit
     *
     * collect_while() under k_forever: the session's pending results in submission order, each
     * waited for by wait_for_chunk(). The rule of the waits without a deadline
     * (ANIRA_WAIT_FOREVER, the 2.x deadline pop until time_point::max()), which promise every
     * inference collected, its own included; a wait with a deadline follows its block instead
     * (InferenceManager::wait_for_block). Completed results are placed only while the
     * streamable receive rings have room for them (see collect_completed()).
     *
     * @param session Shared pointer to the session to collect for
     * @return Done when nothing is left in flight (or nothing more fits), NoThread when no
     * inference thread runs its loop
     *
     * @note Not real-time safe: waits for as long as the inferences take.
     */
    static WaitOutcome wait_for_every_chunk(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Gets a snapshot of all registered sessions
     *
     * Returns a copy of the registry, taken under the lifecycle lock. Primarily used for
     * internal management and debugging.
     *
     * @return Vector of the registered sessions' shared pointers
     */
    static std::vector<std::shared_ptr<SessionElement>> get_sessions();

    /**
     * @brief How many loaded models the pool holds
     *
     * One per model a plan of a registered session runs (the pool's entries): two plans of one
     * model, in one handler or in two, are one. What a handler's release and the removal of a
     * variant bring down when they let a model's last plan go. Taken under the lifecycle lock;
     * for tests and diagnostics.
     *
     * @return The pool's entries; 0 without a core
     */
    static size_t get_num_loaded_models();

    /**
     * @brief Wait-free reset of a session, safe on the session's driver thread.
     *
     * NEVER blocks the caller on in-flight inferences: it bumps the session
     * generation (invalidating every already-dispatched inference) and then calls
     * SessionElement::clear(). Stale inferences complete on their worker threads,
     * have their results discarded (the generation guard of collect_next()), and
     * their structs reclaimed lazily by reclaim_stale_structs() from
     * new_data_submitted(). The observable output is identical to the former
     * blocking reset, which also discarded the in-flight result — it merely
     * waited first so it could safely wipe the struct memory.
     *
     * Supported for all session types. The chunks left on the session's ring of the run list
     * are stale now: the inference thread that takes one skips its model and completes it, as
     * one in flight. Nothing is pushed or posted from this call, so it performs no semaphore or
     * logging syscalls.
     *
     * Must be called from the session's single driver thread (the thread that
     * runs process()/push_data()/pop_data()), or with no such call concurrent.
     *
     * @param session Shared pointer to the session to reset
     */
    static void reset_session(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Factory for a user-owned InferenceThread bound to the core's run lists.
     *
     * Returns a new InferenceThread whose lifecycle is fully managed by the caller.
     * The thread is not started automatically — call start() on the returned object
     * to begin processing. The caller must also call stop() (or destroy the object through
     * destroy_inference_thread(), which counts it out of the lists under the lifecycle lock)
     * before program exit — and, for a plugin, before its library is unloaded:
     * the unload hook joins only the core's own pool (it waits for an inference in flight
     * on such a thread too, and aborts with a message when one is still running).
     *
     * This is purely additive: the thread groups sized via the configuration's counts
     * (anira_context_config_set_realtime_threads, anira_context_config_set_normal_threads)
     * continue to work unchanged. Users who want full control over threading typically
     * configure a group's count to 0 so that anira starts none of its threads (unless another
     * live context asks for some: a group grows to the largest count among them), then create
     * and manage threads themselves via this factory.
     *
     * The thread is of the group of its classes, whose name and OS class it takes at start():
     * the realtime group's ("anira-realtime", the real-time OS class) for one that serves
     * REALTIME work, alone or with NORMAL, the normal group's for NORMAL alone. It takes the
     * work of its classes, and of a SHARED group's class beside the other's (the core's groups
     * as they are now): a NORMAL thread under a realtime SHARED takes REALTIME work. It waits by
     * the idle wait of the group that runs its group's work: its own group's, or the other's
     * when its own is SHARED.
     *
     * The returned thread references the core's run lists, and counts among their users until
     * its destruction (RunLists::m_objects): the core is not released under it, even after
     * every session and context is gone.
     *
     * @param classes ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL or both, nothing else (the C
     *        entry checks)
     * @return Unique pointer to a new user-owned InferenceThread.
     */
    static std::unique_ptr<scheduler::InferenceThread> make_inference_thread(uint32_t classes);

    /**
     * @brief Destroys a host's inference thread (make_inference_thread()): stops it, then counts
     * it out of the run lists under the lifecycle lock, as every change of the lists' counts, and
     * re-reads the Hard reserve's Warning (a thread that served REALTIME work may leave the Hard
     * sessions covering every thread)
     *
     * @param thread The thread, reset here; nullptr does nothing. Natively stop() joins it, and a
     *        join that throws leaves it with the caller, whole (nothing behind the join throws);
     *        on WebAssembly the caller waited for its Worker to leave the loop.
     */
    static void destroy_inference_thread(std::unique_ptr<scheduler::InferenceThread>& thread);

    /**
     * @brief A re-prepare's hold on the Hard reserve's places of the handler's previous session
     *
     * A re-prepare releases the previous session before it builds the next (a model load, a
     * warm-up): released with it, the places would let Async jobs the reserve held back start
     * on the threads the next session needs, and hold them to their ends (no job is
     * interrupted). Made ahead of the release (anira_handler_prepare), the hold keeps the places
     * counted until the prepare of the next Hard session on the inference threads takes them
     * over (scheduler::HardShares::prepare(); an inline build does not, since under
     * ANIRA_EXECUTION_AUTO a worker build may follow it, and an Async build gives them back at
     * its own prepare), or gives them back at its destruction when none did (the prepare built
     * an inline session, or failed first). Only a handler with places makes an entry. A
     * reserve's Warning meanwhile names the handler among the Hard ones. Control thread.
     */
    class ReserveHold {
    public:
        explicit ReserveHold(const anira_handler* handler);
        ~ReserveHold();
        ReserveHold(const ReserveHold&) = delete;
        ReserveHold& operator=(const ReserveHold&) = delete;
        ReserveHold(ReserveHold&&) = delete;
        ReserveHold& operator=(ReserveHold&&) = delete;

    private:
        const anira_handler* m_handler;
    };

    /**
     * @brief Number of inference threads currently active in the process.
     *
     * Native: threads currently executing their processing loop — the
     * auto-managed pool once started plus any user-created threads.
     * WebAssembly: externally driven threads that have been started and not
     * yet stopped (i.e. the inference workers currently spun up; exposed to
     * JavaScript as AniraWeb.getNumInferenceThreads()). See
     * InferenceThread::get_num_active_threads() for the exact semantics.
     *
     * @return Number of active inference threads.
     */
    static unsigned int get_num_inference_threads();

    /**
     * @brief Whether any inference threads exist that could satisfy blocking
     * (non-real-time) waits.
     *
     * True when the auto-managed pool is non-empty (native; its threads are
     * started in prepare_session()) or at least one externally driven thread
     * is active (user-created on native, JS-driven on WebAssembly, where the
     * pool is always empty). Used to gate
     * InferenceManager::set_non_realtime(true), whose unbounded waits would
     * otherwise never complete.
     *
     * @return True if at least one inference thread is configured or active.
     */
    static bool has_inference_threads();

private:
    /**
     * @brief The core's state: registry, thread groups, run lists, processor pools
     *
     * Defined in Core.cpp. Allocated once on first use and never destroyed while the
     * library is loaded (see the class description); freed only by
     * release_core_if_idle().
     */
    struct State;

    /// The body of the library-unload hook (Core.cpp, ELF and Mach-O): it tells the pool's
    /// threads to stop and waits a bounded time for the inferences in flight before
    /// shutdown() joins them.
    friend struct detail::UnloadHook;

    /**
     * @brief Returns the core, creating it on first use
     *
     * Lock-free: an atomic load on the fast path, a compare-and-swap on first creation.
     *
     * @return Reference to the core
     */
    static State& get_state();

    /**
     * @brief Returns the already-existing core
     *
     * For the real-time paths, which are only ever reached through a registered session
     * and therefore never observe a missing core. Performs no allocation.
     *
     * @return Reference to the core
     */
    static State& existing_state();

    /**
     * @brief Coerces a requested configuration to what this platform can honor
     *
     * Resolves each thread group's ANIRA_THREADS_AUTO (default_num_threads(); the normal
     * group's is SHARED on WebAssembly) and fills an idle wait left unset with the platform's
     * default. WebAssembly: the run list has no semaphore and no drain thread exists, so an
     * ANIRA_WAIT_BLOCKING idle wait becomes ANIRA_WAIT_SPIN_BACKOFF (an idle Wasm Worker parks
     * on the wake word all the same) and ANIRA_LOG_DRAIN_THREAD becomes ANIRA_LOG_DRAIN_MANUAL,
     * each with a warning; the groups' threads are Wasm Workers. Native: only the resolutions.
     *
     * @param context_config Configuration as requested by a session or a context
     * @return Configuration to apply
     */
    static anira_context_config sanitize_config(anira_context_config context_config);

    /// Whether a session, a context or a handler uses the core (the configuration in
    /// effect is meaningful exactly then). Called with the lifecycle lock held.
    static bool has_users_locked(const State& state);

    /**
     * @brief Applies the log level a user requests, honoring "most verbose wins"
     *
     * Called with the lifecycle lock held, before anything on the creation path logs.
     * Without users the requested level takes effect; otherwise the lower (more verbose)
     * of the level in effect and the requested one does.
     *
     * @param state The core's state
     * @param context_config Sanitized configuration of the session or context
     */
    static void apply_log_level_locked(State& state, const anira_context_config& context_config);

    /**
     * @brief Makes sure the core owns the real-time log queue
     *
     * Called with the lifecycle lock held. The queue is created once per core (its
     * capacity is fixed by the first user that ever builds it, clamped to what the ring
     * supports) and published to the real-time log sites; a later request for a larger
     * queue is reported.
     *
     * @param state The core's state
     * @param queue_capacity The requested capacity in records
     */
    static void ensure_log_queue_locked(State& state, uint32_t queue_capacity);

    /**
     * @brief Starts the drain thread when the configuration in effect says
     * ANIRA_LOG_DRAIN_THREAD and none runs
     *
     * Called with the lifecycle lock held, after ensure_log_queue_locked(). The thread is
     * anira's own (a low-priority thl::core::Thread named "anira-log" running
     * Queue::drain() and then report_rt_latches() every drain interval) and lives exactly
     * while a session or a context does; the last user's release stops it and flushes the
     * queue.
     */
    static void start_log_drain_locked(State& state);

    /**
     * @brief Applies a configuration when the core has no user, or reconciles it otherwise
     *
     * Called with the lifecycle lock held. No user: the configuration becomes the one in
     * effect. Otherwise it is compared with the one in effect — log level (most verbose
     * wins), which thread group is SHARED and the groups' idle waits (first win), drain mode,
     * queue capacity and interval (first win) — and every mismatch is reported. Then the log
     * queue and the drain thread are made to exist, and for a session the thread group that
     * runs its class of work grows to group_target_locked() (threads are created but not
     * started; none is ever stopped here).
     *
     * @param state The core's state
     * @param context_config Sanitized configuration of the session or context
     * @param grows_class A session's class of work (ANIRA_THREAD_REALTIME or
     *        ANIRA_THREAD_NORMAL): the group that runs it grows (a group exists while sessions on
     *        it do); 0 for a context, which grows none
     */
    static void apply_or_compare_config_locked(State& state,
                                               const anira_context_config& context_config,
                                               uint32_t grows_class);

    /**
     * @brief Applies a change of the Hard sessions' places (scheduler::HardShares: a session's
     * prepare or release, a re-prepare's hold's end) to the Hard reserve (D15)
     *
     * RunLists::add_hard posts a unit on the REALTIME list's semaphore per place the reserve's
     * limit gained (an Async chunk the reserve held back may start). Called with the lifecycle
     * lock held.
     */
    static void apply_hard_change_locked(State& state, int32_t change) noexcept;

    /**
     * @brief Updates State::m_reserve_covers_threads to the counts as they are, and says
     * whether this update made it true: the reserve now covers every thread that serves REALTIME
     * work while Async work runs on them, and did not before. The change that made it so warns
     * (warn_reserve_covers_threads_locked): a prepare, a group's start, a host thread made or
     * destroyed. Called with the lifecycle lock held.
     */
    static bool update_reserve_covers_threads_locked(State& state) noexcept;

    /// Whether a registered session is an Async one, prepared
    /// (SessionElement::m_prepared_on_threads), whose work runs on the threads that serve REALTIME
    /// work: REALTIME work, or NORMAL work while it rides there
    /// (scheduler::RunLists::normal_on_realtime). Called with the lifecycle lock held.
    static bool async_on_realtime_threads_locked(const State& state,
                                                 const SessionElement& session) noexcept;

    /// The re-read of the reserve's Warning at a change of the counts:
    /// update_reserve_covers_threads_locked() and, when the change made the reserve cover every
    /// thread, its Warning. Called with the lifecycle lock held.
    static void reread_reserve_warning_locked(State& state) noexcept;

    /// The Warning of D15 for update_reserve_covers_threads_locked(): the Hard and Async handlers
    /// with their sessions (a handler whose re-prepare holds its places, ReserveHold, among the
    /// Hard ones), the threads, the remedy. It cannot fail: the names are written into fixed
    /// buffers, and tanh-lib's logger writes a record it cannot make to stderr instead. Called
    /// with the lifecycle lock held.
    static void warn_reserve_covers_threads_locked(const State& state) noexcept;

    /// The configuration whose groups' shape (which one is SHARED) and idle waits are in
    /// effect: the core's while it has a user, else `context_config`, the first user's to be.
    /// Called with the lifecycle lock held; the pointer is valid while the lock is held and
    /// `context_config` lives.
    static const anira_context_config* shape_locked(const State& state,
                                                    const anira_context_config* context_config);

    /// Whether something keeps the thread groups' threads: a session (natively), or a session
    /// or a context (WebAssembly, register_context). Called with the lifecycle lock held.
    static bool groups_in_use_locked(const State& state);

    /**
     * @brief The count a prepare grows a thread group to: the largest among the live contexts'
     * (State::m_context_counts) and the preparing session's own; 0 for a group the core's shape
     * sets SHARED. Called with the lifecycle lock held.
     *
     * @param context_config Sanitized configuration of the session being prepared
     */
    static uint32_t group_target_locked(const State& state,
                                        const anira_context_config& context_config,
                                        scheduler::ThreadGroup group);

    /**
     * @brief The sizes the two thread groups will have once the given configuration has been
     * applied
     *
     * Side-effect free; used by create_session() to clamp a session's instance count before the
     * group grows (at registration, the last step) and to fill an engine's init record: the
     * group that runs the session's work grown to group_target_locked(), the other as it is.
     * Called with the lifecycle lock held.
     *
     * @param context_config Sanitized configuration of the session being created
     * @param work_class The session's class of work (ANIRA_THREAD_REALTIME or
     *        ANIRA_THREAD_NORMAL): the group that runs it is the one that grows
     */
    static scheduler::GroupSizes prospective_group_sizes_locked(
        const State& state,
        const anira_context_config& context_config,
        uint32_t work_class);

    /**
     * @brief Grows a thread group to `count` threads, never shrinks it
     *
     * Called with the lifecycle lock held. Creates (unstarted) threads of the group, with its
     * idle wait and the work classes the core's shape gives it (prepare_session() starts them).
     */
    static void grow_group_locked(State& state, scheduler::ThreadGroup group, size_t count);

    /**
     * @brief Adds a fully constructed session to the registry
     *
     * Called with the lifecycle lock held, as the last step of create_session().
     *
     * @param state The core's state
     * @param session The session to register
     */
    static void register_session_locked(State& state,
                                        const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Removes a session from the registry and enforces the pool policy
     *
     * Called with the lifecycle lock held. When the registry becomes empty, every
     * inference thread of the pool is stopped and joined before this returns.
     *
     * @param state The core's state
     * @param session The session to unregister
     */
    static void unregister_session_locked(State& state,
                                          const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Takes the log drain thread out of the core so the caller can stop it
     *
     * Called with the lifecycle lock held. Stopping joins the thread and flushes the
     * queue through the log sinks — and a host's log callback may call back into the
     * core — so the returned object is destroyed after the lock is released.
     */
    static std::unique_ptr<LogDrainLoop> take_log_drain_locked(State& state);

    /**
     * @brief The shared body of unregister_context() and unregister_handler()
     *
     * Decrements the given user counter under the lifecycle lock and, when that made the
     * core user-less, stops the drain thread (or, in manual drain mode, flushes the queue)
     * outside the lock, on the calling thread. A counter already at zero is left alone.
     *
     * @param state The core's state
     * @param counter State::m_num_contexts or State::m_num_handlers
     */
    static void unregister_user(State& state, unsigned int& counter);

    /**
     * @brief Starts every thread of the two groups that is not running yet
     *
     * Called with the lifecycle lock held, from prepare_session(). Natively it returns only
     * once every such thread is inside its run_loop() (InferenceThread::is_in_loop()), so a
     * wait on the session's completion primitive finds a thread able to signal it from the
     * first call after prepare on; on WebAssembly the Worker enters its loop asynchronously.
     *
     * @param state The core's state
     */
    static void start_groups_locked(State& state);

    /**
     * @brief Performs preprocessing for a session
     *
     * Executes the preprocessing pipeline for the specified session, preparing
     * input data for inference execution.
     *
     * @param session Shared pointer to the session to preprocess
     * @param plans The published plan table the chunk is stamped from (new_data_submitted's)
     * @param anchor_hop The anchor hop the chunk runs (HardStream::next_anchor_hop()), which shapes
     * it (SessionElement::shape_chunk) ahead of its stamps and its pre_process
     * @param deadline_after_call The chunk's deadline after its call's start (ChunkDeadline),
     * stamped on it ahead of its dispatch (ThreadSafeStruct::m_deadline_after_call)
     * @param call_start The call's start (new_data_submitted's): a chunk pushed for the inference
     * threads carries its deadline at its call_start_ns() + deadline_after_call
     * @param units The units the call added for the chunks it pushed so far, one more when this
     * chunk may start now (push_chunk): the call wakes the threads asleep on the run list's
     * semaphore once, for all of them, after its formation loop
     * @return The chunk formed (completed as zeros already when its pre_process failed), or
     * nullptr when no struct of the pool is free
     */
    static SessionElement::ThreadSafeStruct* pre_process(
        const std::shared_ptr<SessionElement>& session,
        const SessionElement::PlanTable& plans,
        int64_t anchor_hop,
        std::chrono::nanoseconds deadline_after_call,
        std::chrono::steady_clock::time_point& call_start,
        uint32_t& units);

    /**
     * @brief The batch runner: the inferences of the chunks one call formed, on the driver
     * thread, inside the call
     *
     * What new_data_submitted() runs behind its formation loop for a session on the driver
     * thread (SessionElement::on_driver_thread, inline or hybrid execution), so that every
     * pre_process of a call runs before its inferences, as under worker execution. The chunks the
     * call formed are the first `formed` entries of HardStream::m_batch, in the order they
     * were formed.
     *
     * 1. A call that shares its chunks (`share`: hybrid execution with an inference thread
     *    inside its loop, InferenceManager::shares_call) and formed two or more: an offer for
     *    every chunk but the first, on the session's ring of the run list (push_offers()).
     * 2. The driver thread claims each chunk in order (CompletionWord::claim_for_driver: a chunk
     *    completed as zeros at its formation, or claimed by an inference thread through its
     *    offer, is not UNCLAIMED and is left alone) and runs it (run_on_own_executor()). A chunk
     *    a reset inside the call made stale (a processor's hook that calls anira_handler_reset)
     *    is not run: it completes as zeros at once, its plan slot's count given back, and the
     *    next call's reclaim frees its struct (reclaim_stale_structs()).
     * 3. The offers left on the ring, every one stale by now (its chunk claimed by one side or
     *    the other), are popped (scheduler::Actor::pop), so the next call's offers find room.
     *
     * No chunk the call formed is left UNCLAIMED. Inline (and a hybrid call no inference thread
     * helped): nothing is left in flight, nothing waits and nothing reads the clock (a stream
     * chunk is never timed), and the call's collection finds every chunk done. A chunk an
     * inference thread claimed is in flight until that thread completes it; the call's wait for
     * its block, if any, is the caller's (InferenceManager::process).
     *
     * Driver thread, inside the entry's lease on the plan table. No allocation, no lock: the
     * list is the session's, sized at prepare, and so is its ring of the run list.
     *
     * @param session The session, on the driver thread
     * @param formed How many chunks the call formed (pre_process() formed)
     * @param share Whether the call shares its chunks (new_data_submitted's)
     * @param call_share The call's own share, after its start: its offers' deadline (push_offers())
     * @param call_start The call's start (new_data_submitted's), read when it offers and unread
     */
    static void run_batch(const std::shared_ptr<SessionElement>& session,
                          size_t formed,
                          bool share,
                          std::chrono::nanoseconds call_share,
                          std::chrono::steady_clock::time_point& call_start) noexcept;

    /**
     * @brief A hybrid call's offers: the chunks of the call but the first, shared with the
     * inference threads on the run list
     *
     * For each of the call's chunks 1 to count - 1 that is UNCLAIMED and whose plan claims a
     * shared instance, an offer on the session's ring (scheduler::ChunkRef: its entry, its claim
     * sequence, its plan's model, the call's own deadline: `deadline_ns`); a unit for each that
     * may start now (an instance of its model free), and one wake and one notify_work behind
     * them. An offer the ring has no room for is not pushed, and its chunk and every later one
     * stay the driver thread's. An inference thread takes an offer only when it claimed an
     * instance of its model, and claims the chunk under its formation's sequence
     * (scheduler::RunList::take).
     *
     * Driver thread, before its claims (run_batch()). Wait-free: the pushes, and one wake for
     * all the offers (scheduler::RunList::wake), which enters the kernel once when an inference
     * thread sleeps on the run list's semaphore under the realtime group's ANIRA_WAIT_BLOCKING,
     * as a worker call's submit does, outside RealtimeSanitizer's scope.
     *
     * @param session The hybrid session, on the driver thread
     * @param count The chunks the call formed (HardStream::m_batch's first entries)
     * @param deadline_ns The call's own deadline (its start plus its share of the driver ratio),
     * nanoseconds of steady_clock
     */
    static void push_offers(const std::shared_ptr<SessionElement>& session,
                            size_t count,
                            int64_t deadline_ns) noexcept;

    /**
     * @brief One inference of a chunk on the calling thread, on the session's own executor
     *
     * The step a session on the driver thread takes for each chunk: the chunk's plan slot taken
     * off the chunk, the body run on the own executor (run_inference() with k_own), the slot's
     * count given back behind it, and the chunk's DONE stored by this thread (nobody waits for
     * such a chunk, so the semaphore is never touched). The batch runner's step on the driver
     * thread and the warm-up pass's on prepare's thread (warm_up_inference()). The caller holds
     * the chunk.
     *
     * @param session The session, on the driver thread
     * @param chunk The chunk, formed or stamped for a pass
     */
    static void run_on_own_executor(const std::shared_ptr<SessionElement>& session,
                                    SessionElement::ThreadSafeStruct& chunk) noexcept;

    /**
     * @brief One pass of warm_up_plan(): inferences of the plan at the one window length of the
     * anchor hop @p anchor_hop until the contract's warm-up stops (WarmupEstimator)
     *
     * @return What the pass measured; its points are the caller's to set
     * @throws StatusError as warm_up_plan()
     */
    static WarmupFigure warm_up_pass(const std::shared_ptr<SessionElement>& session,
                                     uint32_t plan,
                                     int64_t anchor_hop);

    /// One inference of warm_up_job_plan(): the table's seat armed, the reference pushed, its end
    /// waited for. @throws StatusError as warm_up_job_plan()
    static InferenceTimes warm_up_job(const std::shared_ptr<SessionElement>& session,
                                      uint32_t plan);

    /**
     * @brief One inference of warm_up_plan(): a free struct stamped with the plan and shaped for
     * the anchor hop @p anchor_hop, submitted as pre_process() submits one, waited for and given
     * back to the free pool; for a session on the driver thread run on the calling thread instead
     *
     * @param session The session, prepared, with no chunk in flight
     * @param plan The plan's index into the session's table
     * @param anchor_hop The legal anchor hop the chunk runs (SessionElement::shape_chunk)
     * @return The job's times on its inference thread, in ns: the whole job, and the
     * processor's own call of each inference hook inside it
     * @throws StatusError as warm_up_plan() (no free struct: ANIRA_ERROR_INTERNAL)
     */
    static InferenceTimes warm_up_inference(const std::shared_ptr<SessionElement>& session,
                                            uint32_t plan,
                                            int64_t anchor_hop);

    /**
     * @brief The engine call of run_inference(): the chunk's plan's prepared handle run on the
     * chunk where @p instance names (see there), the reset boundary first on the own executor
     *
     * @return What the adapter returned: ANIRA_OK, or the status that fails the chunk
     */
    static anira_status call_engine(const SessionElement& session,
                                    SessionElement::PlanSlot* plan_slot,
                                    SessionElement::ThreadSafeStruct& chunk,
                                    uint32_t instance,
                                    engine::StopSignal stop) noexcept;

    /**
     * @brief Returns structs left over from a wait-free reset to the free pool.
     *
     * A wait-free reset (reset_session) leaves in-flight structs of the previous
     * generation untouched. Once their worker publishes completion — after running
     * the model for a dispatch that raced the reset, or straight away for one it
     * skipped as stale — the driver thread
     * can safely reclaim them: this scans the session's structs and, for any that
     * is stale (dispatch generation != current) and already done, drops its
     * (discarded) result and marks it free. Called on the driver thread from
     * new_data_submitted(). No-op when no reset is pending.
     *
     * @param session Shared pointer to the session whose stale structs to reclaim
     */
    static void reclaim_stale_structs(const std::shared_ptr<SessionElement>& session);

    /**
     * @brief Puts a formed chunk on its session's ring of the run list, or drops it
     *
     * The chunk's reference (scheduler::ChunkRef: its entry, the model whose shared instance its
     * plan claims, `deadline_ns`) is pushed on the session's ring (scheduler::Actor::push: a few
     * stores, no allocation, no lock: the ring holds the struct pool), and a unit is added to the
     * run list's semaphore when the chunk may start now, as the look behind this push reads it:
     * its session not held (one at a time), an instance of its model free. Every push has its
     * own look: a look an earlier push of the call made says nothing of a thread that let go
     * or gave an instance back since, and that thread's look may have come before this push.
     * The push and the look behind it are sequentially consistent, as are a thread's let-go or
     * release and its look at the rings behind it (scheduler::RunList.h): either side posts. A
     * unit two looks posted for one chunk is a spurious one, which the pick drops. A ring without
     * room
     * (anira's own bug) drops the chunk: zeros at its stream position, a dropped hop
     * (ANIRA_ERROR_CAPACITY in the handler's rt_error).
     *
     * @param session The session that owns the chunk
     * @param chunk The formed chunk
     * @param deadline_ns When the driver thread will collect the chunk, nanoseconds of
     * steady_clock
     * @param units The units the call added so far: one more when the chunk may start now
     * @return True if the chunk is on the ring, false if it was dropped
     */
    static bool push_chunk(const std::shared_ptr<SessionElement>& session,
                           const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk,
                           int64_t deadline_ns,
                           uint32_t& units) noexcept;

    /**
     * @brief Performs postprocessing for a session
     *
     * Executes the postprocessing pipeline for the specified session, transforming
     * inference results into the final output format, and moves the chunk's owed fills to the
     * Hard stream (HardStream::m_pending_fills): the Hard stream's collection step.
     *
     * @param session Shared pointer to the session to postprocess; it has a Hard stream
     * @param next_buffer Shared pointer to thread-safe data structures for the session
     */
    static void post_process(const std::shared_ptr<SessionElement>& session,
                             const std::shared_ptr<SessionElement::ThreadSafeStruct>& next_buffer);

    /**
     * @brief The loaded model of one plan request, acquired for a session
     *
     * Called with the lifecycle lock held, from create_session(). A built-in or registered
     * engine's model is shared: the pool entry whose record equals the request's and whose
     * carrier is the request's is handed out, else a new loaded model is made, its engine
     * initialised (a registered engine's init slot, once per engine object, with the facts
     * of the core in effect and the request's context), loaded once and entered into the
     * pool. Statefulness is no part of the key: a
     * stateful model is loaded once for every session that runs it, with no shared slot (the record
     * says so).
     *
     * @param state The core's state
     * @param request The plan's request (its model's log level is the one in effect)
     * @param group_sizes The sizes the two thread groups will have once this session's
     * configuration is applied (0 for a group whose threads are the host's or SHARED), what the
     * init record of an engine names
     * @param slot The plan's slot: its m_loaded is set to the loaded model; nothing is set on a
     * throw
     * @throws anira::StatusError what the engine's init and load throw (MODEL_LOAD,
     * NO_SUCH_FILE, ENGINE, CONFIG), NOT_SUPPORTED for an engine this build has no adapter
     * for
     */
    static void acquire_loaded_locked(State& state,
                                      const engine::PlanRequest& request,
                                      const scheduler::GroupSizes& group_sizes,
                                      SessionElement::PlanSlot& slot);

    /**
     * @brief Releases the loaded models of a session's plan table
     *
     * Called with the lifecycle lock held, after the session left the registry (or never
     * entered it: the rollback of create_session()) and after the session's prepared handles
     * were given back. A pool entry stays while the plan table of any registered session
     * holds its loaded model (pointer identity, no record comparison), else it is erased; the
     * loaded model itself dies with its last holder, which frees what its load loaded.
     *
     * @param state The core's state
     * @param session The session whose plans are released
     */
    static void release_loaded_locked(State& state, const std::shared_ptr<SessionElement>& session);

    /**
     * @brief The core's engine object of a built-in engine, made at the first call
     *
     * Under the state's engine mutex alone, never the lifecycle lock, which the caller may
     * hold (the pool's acquisition does, the context's probe does not).
     *
     * @param state The core's state
     * @param engine A built-in engine
     * @return The object, or NULL for an engine this build does not carry
     */
    static std::shared_ptr<engine::BuiltinEngine> find_or_make_builtin_engine(State& state,
                                                                              anira_engine engine);

#if DOXYGEN
    // Since Doxygen does not find classes structures nested in std::shared_ptr
    SessionElement* __doxygen_force_0;  ///< Placeholder for Doxygen to find SessionElement class
                                        ///< documentation
    scheduler::InferenceThread* __doxygen_force_1;  ///< Placeholder for Doxygen to find
                                                    ///< InferenceThread class documentation
#endif
};

}  // namespace anira

#endif  // ANIRA_CORE_H
