#include "Core.h"

#include <anira/abi/config.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/thread.h>
#include <tanh/core/Logger.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../utils/Backoff.h"
#include "../utils/Logger.h"
#include "../utils/RealtimeSanitizer.h"
#include "../utils/RtLatch.h"
#include "../utils/ThreadIdentity.h"
#include "Actor.h"
#include "ChunkDeadline.h"
#include "CompletionWord.h"
#include "FigureKey.h"
#include "HardShares.h"
#include "InferenceThread.h"
#include "JobTable.h"
#include "RunList.h"
#include "RunLists.h"
#include "SessionElement.h"
#include "ThreadGroup.h"
#include "Warmup.h"

#if defined(_WIN32)
#include "../utils/HighResolutionTimer.h"
#endif

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>  // the policies a thread's read-back names (granted_as_asked)
#endif

#ifndef __EMSCRIPTEN__
#include <tanh/core/threading/Thread.h>  // what a group's threads got, logged at their start
#endif

#ifdef __EMSCRIPTEN__
#include "../platform/emscripten/em_worker.h"
#endif

#include "../capi/handles.h"  // IWYU pragma: keep - the body of anira_context_config
#include "../capi/handles.h"
#include "../capi/processor.h"
#include "../capi/thread_policy.h"
#include "../capi/validate.h"
#include "../capi/words.h"
#include "../engines/Adapter.h"
#include "../engines/Adapters.h"
#include "../utils/StatusError.h"
#include "LogDrainLoop.h"

namespace anira {

namespace detail {

/// The core's lifecycle lock: a mutex that knows which thread holds it. The exit paths (the
/// process-exit handler and the library-unload hook, UnloadHook below) run on the thread that
/// called exit(), and that thread may be inside a lifecycle call that holds the lock: an
/// engine's init or load that ends the process from inside anira_handler_prepare. Such a call
/// never resumes, so the state is that thread's alone, and a wait for the lock would never end;
/// lock_unless_held() is what the exit paths take instead. try_lock() answers false to the
/// holder (std::mutex's is undefined there). The holder is a ThreadIdentity, which tells a Wasm
/// Worker and the audio worklet from nobody (their std::thread::id is the id of no thread).
class LifecycleMutex {
public:
    void lock() {
        m_mutex.lock();
        m_owner.store(this_thread_identity(), std::memory_order_relaxed);
    }
    bool try_lock() {
        if (held_by_this_thread() || !m_mutex.try_lock()) { return false; }
        m_owner.store(this_thread_identity(), std::memory_order_relaxed);
        return true;
    }
    void unlock() {
        m_owner.store(ThreadIdentity{}, std::memory_order_relaxed);
        m_mutex.unlock();
    }

    /// Whether the calling thread holds the lock: exact for the caller, since only the holder
    /// writes its own id and clears it before it lets go.
    bool held_by_this_thread() const noexcept {
        return m_owner.load(std::memory_order_relaxed) == this_thread_identity();
    }

    /// The lock of an exit path: taken, or left alone (not owned) when the calling thread holds
    /// it already.
    std::unique_lock<LifecycleMutex> lock_unless_held() {
        std::unique_lock<LifecycleMutex> lock(*this, std::defer_lock);
        if (!held_by_this_thread()) { lock.lock(); }
        return lock;
    }

private:
    std::mutex m_mutex;
    std::atomic<ThreadIdentity> m_owner{};
};

}  // namespace detail

namespace {
/// One thread group's threads (Core::State::m_groups).
using GroupThreads = std::vector<std::unique_ptr<scheduler::InferenceThread>>;
/// Both groups' threads, indexed by scheduler::ThreadGroup.
using ThreadGroups = std::array<GroupThreads, 2>;
}  // namespace

// The core's entire state. Allocated once by Core::get_state() and never destroyed
// while the library is loaded: the only static is the trivially destructible pointer
// below, so no destructor of ours is registered for static teardown and every call
// into the core stays valid until the library's pages are unmapped. Freed only by
// Core::release_core_if_idle() (from the unload hook) once nothing uses it.
struct Core::State {
    /// Serializes mutation of the shared lifecycle state below (registry, thread pool, the
    /// pool of prepared models, configuration) across create_session / release_session /
    /// prepare_session / shutdown. Hosts may drive several sessions' lifecycles from different
    /// threads concurrently. Never taken on realtime paths; never taken by pool threads; not
    /// waited for by an exit path on the thread that holds it (detail::LifecycleMutex).
    detail::LifecycleMutex m_lifecycle_mutex;

    std::vector<std::shared_ptr<SessionElement>> m_sessions;  ///< Session registry

    /**
     * @brief The engine objects of the built-in engines, one entry per engine, made at the
     * first use (find_or_make_builtin_engine) and held weakly
     *
     * What a built-in engine builds at its init (an environment with the level in effect on
     * its logger, a runtime's initialisation, a process-wide thread count) lives on the
     * object, which every loaded model of the engine holds (the pool is declared after this,
     * so it is destroyed first) and the context's probe holds while it asks; the entry here
     * names the object without keeping it, so the last holder frees it on its own thread: a
     * failed load or the last unload of the engine's models frees the runtime's environment
     * right there, never at process exit, where the unload hook would tear it down after the
     * runtime's own C++ statics on macOS (dyld runs an image's static destructors before its
     * terminators, and ONNX Runtime's release takes a static mutex: the process aborted). The
     * next load makes a new object and runs its init again. Under m_engine_mutex, a lock of
     * its own, so that the probe never waits on the lifecycle lock: a custom engine's init
     * runs under that lock and is allowed to query a context.
     */
    struct EngineEntry {
        anira_engine m_engine;
        std::weak_ptr<engine::BuiltinEngine> m_object;
    };
    std::mutex m_engine_mutex;
    std::vector<EngineEntry> m_engines;

    std::unique_ptr<thl::Logger::rt::Queue> m_log_queue;  ///< Real-time log queue (created
                                                          ///< once per core, capacity from the
                                                          ///< first user's config)
    std::unique_ptr<LogDrainLoop> m_log_drain;  ///< Drains m_log_queue at low priority while
                                                ///< a session, a context or a handler exists
                                                ///< (ANIRA_LOG_DRAIN_THREAD)

    unsigned int m_num_contexts = 0;  ///< Registered 3.x contexts (register_context()): users
                                      ///< of the core beside the sessions
    unsigned int m_num_handlers = 0;  ///< Registered 3.x handlers (register_handler()): users
                                      ///< of the core from create to destroy, prepared or not

    /// The threads of the two thread groups anira runs, indexed by scheduler::ThreadGroup (the
    /// realtime threads, then the normal threads). A group starts at the first prepare of a
    /// session whose work it runs, grows at every later one to the largest count asked
    /// (group_target_locked), never shrinks while it runs, and stops with the last session
    /// (natively; on WebAssembly every group with threads of its own starts with the first
    /// context and lives while a context does too), or at shutdown().
    ThreadGroups m_groups;

    /// The two thread counts of every live context, as register_context() resolved them
    /// (threads_started(): a count, 0 for the host's threads or a SHARED group): what a group
    /// grows to beside the preparing session's own context. One entry per registered context,
    /// taken out at its unregistration with the very values it put in.
    std::vector<scheduler::GroupSizes> m_context_counts;

    anira_context_config m_core_config;  ///< Configuration in effect: the sanitized copy of
                                         ///< the first user's config of the current
                                         ///< generation, reconciled with the later ones.
                                         ///< Read: which thread group is SHARED and the
                                         ///< groups' idle waits (the first user's), the log
                                         ///< level, drain, interval and queue capacity; the
                                         ///< counts are each prepare's (group_target_locked).
                                         ///< The sink, flags, device and extension members
                                         ///< ride along unused. Meaningful while a user exists.

    std::atomic<int> m_next_id{-1};  ///< Counter for generating unique session IDs

    /**
     * @brief The run lists: every prepared session that uses the inference threads, on the list
     * of its class (SessionElement::m_work_class: every Hard session and the Async REALTIME ones
     * on the REALTIME list, the Async NORMAL ones on the NORMAL list), the Hard reserve and the
     * routes of NORMAL work's units (scheduler::RunLists)
     *
     * A session joins its list at its prepare (prepare_session) and leaves it at its release or
     * its next prepare; its chunks are on its own ring (SessionElement::m_actor), which its
     * producers push and the threads pop. See scheduler::RunList for the orders, the units of
     * the semaphores and the wait strategy per platform (anira_wait_strategy).
     */
    scheduler::RunLists m_lists;

    /// The Hard sessions' places in the Hard reserve, per session and across a re-prepare
    /// (Core::ReserveHold): its total is the reserve's count of Hard inferences. Under the
    /// lifecycle lock.
    scheduler::HardShares m_hard_shares;

    /// Whether the Hard reserve covers every thread that serves REALTIME work while Async work
    /// runs on them (update_reserve_covers_threads_locked): the change that makes it so (a prepare,
    /// a group's start, a host thread made or destroyed) warns. Under the lifecycle lock.
    bool m_reserve_covers_threads = false;

    /**
     * @brief One loaded model of the pool: the record it was loaded from, the carrier of a
     * registered engine (NULL for a built-in one) and the loaded model itself
     *
     * The key is the record and the carrier: two sessions whose plans describe the same
     * model for the same backend (engine and provider, and the provider options the engine
     * reads) with the same tensors, shared slots and entry share
     * the entry's loaded model (per-slot dims, dtype, the path or the bytes' identity are in
     * the record, so two handlers with different resolved windows never share), stateful
     * sessions included (their record says no shared slot, and each keeps an executor of
     * its own in its prepared handle); a 2.x custom backend and the roundtrip are never
     * entered. load runs once per entry; the bytes owner of the record keeps borrowed bytes
     * alive. An entry stays while the plan table of any registered session holds its loaded
     * model and is erased with the last of them (release_loaded_locked), after which the
     * loaded model dies with its last holder and frees what its load loaded.
     *
     * The teardown invariant: a loaded model is destroyed only when no registered session's
     * plan table holds it, every prepared handle over it was given back and no inference
     * thread can be inside its run (the session's release drained its in-flight work
     * first); a shared engine environment, when one arrives, must outlive every loaded model
     * of its engine.
     */
    struct PoolEntry {
        engine::Model m_model;
        const void* m_carrier = nullptr;
        /// The contract kind of the handlers the load serves (engine::PlanRequest::m_async, D26):
        /// part of the key, so an Async handler of a model a Hard handler loaded loads its own.
        bool m_async = false;
        std::shared_ptr<engine::Loaded> m_loaded;
    };
    std::vector<PoolEntry> m_loaded_models;  ///< The pool of loaded models

    /**
     * @brief The models' figures: what a warm-up pass measured, per key (FigureKey)
     *
     * Beside the pool, not on the loaded model: a handler's re-prepare releases its session
     * before it builds the next, and the pool erases an entry no other session holds, so a
     * single plugin's re-prepare loads its model anew; the figure outlives that, for the core's
     * life (until release_core_if_idle() frees the state). An entry is `measuring` while a
     * prepare holds its claim; m_figures_changed wakes the prepares that wait for it. Entries
     * whose carrier or registration died are dropped at the next claim. Under m_figures_mutex,
     * a leaf lock.
     */
    struct FigureEntry {
        FigureKey m_key;
        std::optional<ModelFigure> m_figure;
        bool m_measuring = false;
    };
    std::mutex m_figures_mutex;
    std::condition_variable m_figures_changed;
    std::vector<FigureEntry> m_figures;
};

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
namespace detail {

/// The bodies of the process-exit handler and the library-unload hook below; Core's friend,
/// since both tell the pool's threads to stop without joining them.
struct UnloadHook {
    /// The exit handler's: tells every pool thread to stop and waits a bounded time for the
    /// threads to leave their loops and the inferences in flight to finish, then stops the
    /// log drain thread.
    static void stop_at_exit();
    /// The unload hook's.
    static void run();

private:
    /// Tells every thread of both thread groups to stop (under the lifecycle lock, unless the
    /// calling thread holds it: exit() from inside a lifecycle call) and returns them; the groups
    /// keep the threads, which only shutdown() empties, so the pointers outlive a wait.
    static std::vector<const scheduler::InferenceThread*> stop_groups();
    /// Takes the log drain thread out of the core (under the lifecycle lock, unless the calling
    /// thread holds it), for the caller to stop once the lock is released; null without a core
    /// or a drain thread.
    static std::unique_ptr<LogDrainLoop> take_log_drain();
};

}  // namespace detail
#endif

namespace {
// The one static of the core: a pointer. Trivially destructible, so nothing is
// registered for static teardown. Null until the first call that needs the core; a
// binary that never creates a session never allocates it.
std::atomic<void*> s_state{nullptr};

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Whether the process is exiting: set by an exit handler, registered once when the core is
// first put to work (the pool starts, a user-managed thread is made). A handler registered
// after main started runs before the loader's own exit pass (_dl_fini on glibc), which runs
// the unload hook, so the hook tells an exit from a dlclose by it. At a dlclose the handler
// runs after the hook (the image's __cxa_finalize comes last in its fini pass), too late to
// matter. A core first put to work before main (a static constructor) registers the handler
// before the loader's and is not told: its hook takes every exit for an unload.
//
// The exit handler and the unload hook run on the thread that called exit(), which holds the
// core's lifecycle lock when it called it from inside a lifecycle call (an engine's init or
// load, under anira_handler_prepare): neither waits for that lock then
// (detail::LifecycleMutex::lock_unless_held), so such an exit ends with its own status.
//
// The exit handlers run in the reverse order of their registration, so this one runs before
// every one registered ahead of it, the destructors of the static state an engine's runtime
// built at its first load among them (ONNX Runtime's environment and type tables): the models
// load in the session's create, before the prepare starts the pool. The handler therefore
// stops the pool and waits for the inferences in flight (UnloadHook::stop_at_exit) before that
// state goes, instead of leaving the threads running into the loader's exit pass: an ONNX
// Runtime inference in flight over its torn-down type tables fails ("GetElementType is not
// implemented") and the process crashes. Then it stops the log drain thread, before tanh-lib's
// logger state goes, which the first context or session built ahead of it.
std::atomic<bool> s_process_exiting{false};
std::atomic<bool> s_exit_watched{false};

void mark_process_exiting() {
    s_process_exiting.store(true, std::memory_order_release);
    detail::UnloadHook::stop_at_exit();
}

void watch_process_exit() {
    if (s_exit_watched.exchange(true, std::memory_order_acq_rel)) { return; }
    // A failed registration leaves exits unrecognised: they are treated as unloads.
    static_cast<void>(std::atexit(mark_process_exiting));
}

// How long a hook waits for the inferences in flight before it gives up on them.
constexpr std::chrono::milliseconds k_wait_for_inferences{2000};

// What a hook's wait left running: the inferences in flight and the pool threads still in their
// loops.
struct StillRunning {
    unsigned int m_in_flight = 0;
    unsigned int m_threads = 0;
};

// The wait of both hooks: until every thread of the pool has left its loop and no inference is
// in flight (InferenceThread::get_num_in_flight(), an atomic the inference threads keep),
// polling every millisecond, which touches nothing the loader lock guards, at most
// k_wait_for_inferences. The loop exit is what makes the join of shutdown() safe: a pool thread
// checks its stop flag and then picks, two steps, so a thread that passed the check just before
// the hook told it to stop still takes one more chunk, which counts as in flight only from its
// pick, possibly after the hook first looked; it leaves its loop only once that chunk is done.
// Returns what is still running at the bound, nothing when the wait ended before it.
StillRunning wait_for_inferences(const std::vector<const scheduler::InferenceThread*>& pool) {
    const auto deadline = std::chrono::steady_clock::now() + k_wait_for_inferences;
    const auto threads_in_loop = [&pool]() {
        return static_cast<unsigned int>(std::ranges::count_if(
            pool,
            [](const scheduler::InferenceThread* thread) { return thread->is_in_loop(); }));
    };
    StillRunning still{.m_in_flight = scheduler::InferenceThread::get_num_in_flight(),
                       .m_threads = threads_in_loop()};
    while (still.m_in_flight > 0 || still.m_threads > 0) {
        if (std::chrono::steady_clock::now() >= deadline) { return still; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        still = {.m_in_flight = scheduler::InferenceThread::get_num_in_flight(),
                 .m_threads = threads_in_loop()};
    }
    return still;
}

// The unload hook's wait. When a thread or an inference is still running at the bound it never
// will be while the hook holds the unload: a thread waiting for the loader lock that the
// dlclose holds, or an engine that does not return. Joining it would hang the host for good,
// returning would unmap the code under it, so the hook writes the rule to stderr (not through
// anira's log queue or sinks, which may be gone or be what is stuck) and aborts.
void wait_for_inferences_or_abort(const std::vector<const scheduler::InferenceThread*>& pool) {
    const StillRunning still = wait_for_inferences(pool);
    if (still.m_in_flight > 0 || still.m_threads > 0) {
        {
            std::array<char, 384> message{};
            const int length = std::snprintf(
                message.data(),
                message.size(),
                "anira: the library is being unloaded while an inference is still running "
                "(%u in flight, %u inference threads not stopped); destroy every anira handler, "
                "or call anira_shutdown(), before unloading. Aborting instead of hanging.\n",
                still.m_in_flight,
                still.m_threads);
            if (length > 0) {
                const auto size = std::min(static_cast<size_t>(length), message.size() - 1);
                static_cast<void>(::write(STDERR_FILENO, message.data(), size));
            }
            std::abort();
        }
    }
}
#endif

}  // namespace

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
namespace detail {

std::vector<const scheduler::InferenceThread*> UnloadHook::stop_groups() {
    std::vector<const scheduler::InferenceThread*> stopping;
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return stopping; }
    Core::State& state = *static_cast<Core::State*>(existing);
    // Not waited for when this thread holds it: exit() from inside a lifecycle call.
    const std::unique_lock<LifecycleMutex> lifecycle_lock =
        state.m_lifecycle_mutex.lock_unless_held();
    for (const GroupThreads& group : state.m_groups) {
        for (const std::unique_ptr<scheduler::InferenceThread>& thread : group) {
            thread->request_stop();
            stopping.push_back(thread.get());
        }
    }
    return stopping;
}

std::unique_ptr<LogDrainLoop> UnloadHook::take_log_drain() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return nullptr; }
    Core::State& state = *static_cast<Core::State*>(existing);
    const std::unique_lock<LifecycleMutex> lifecycle_lock =
        state.m_lifecycle_mutex.lock_unless_held();
    return Core::take_log_drain_locked(state);
}

void UnloadHook::stop_at_exit() {
    // Every pool thread is told to stop, so no new inference starts (a chunk waiting for an
    // instance stays on its session's ring, not in flight); then the threads and the inferences
    // in flight get the bounded wait. At exit no loader lock is held:
    // what still runs at the bound is the unload hook's join's, which waits for it whatever it
    // takes, as it always did. A user-managed thread is the host's: its inference in flight is
    // waited for all the same, and the thread itself is left alone.
    static_cast<void>(wait_for_inferences(stop_groups()));
    // Then the log drain thread. Left running, it would drain until the unload hook's
    // shutdown(), through the exit handlers registered ahead of this one, and tanh-lib's
    // logger state is among them: the first context or session configures the logger
    // (ensure_log_queue_locked) before a prepare registers this handler. A pass that was
    // dispatching a record while that state's destructor ran wrote into it after the free
    // (glibc: "double free or corruption" in the file sink's early buffer). Stopping joins the
    // thread and flushes what the queue holds on this thread, into the live logger; a record
    // queued later waits for the unload hook's drain, which finds the logger shut down and
    // writes it to stderr. Stopped outside the lifecycle lock, as release_session() does.
    take_log_drain().reset();
}

void UnloadHook::run() {
    if (!s_process_exiting.load(std::memory_order_acquire)) {
        // An unload: the same stop and the bounded wait, which aborts on what still runs. At
        // exit the exit handler stopped the pool already, and the join below waits.
        wait_for_inferences_or_abort(stop_groups());
    }
    Core::shutdown();
    Core::release_core_if_idle();
}

}  // namespace detail
#endif

namespace {

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
// Library-unload hook (ELF and Mach-O). Runs from the DSO's fini pass on dlclose (and at
// process exit), before the C++ static destructors of this DSO — for a shared libanira as
// well as for a plugin embedding a static anira. It lives in this translation unit so a
// static library always links it in (Core.cpp is referenced by every user).
//
// shutdown() is a backstop: with the default lifecycle no pool thread exists once the last
// session was released, so it only ever joins something when a host unloads the library with
// a live handler (or the process exits with one). At a dlclose the unloading thread holds the
// loader lock (glibc's dl_load_lock) for the whole close, and the pool threads are not free of
// it: anira's own code was bound at load time, but a runtime may take it mid-inference
// (LibTorch's first inference on a thread registers its thread_local destructors through
// __cxa_thread_atexit, which takes dl_load_lock; a lazy dlopen does too), and so may a custom
// engine. Such a thread cannot finish while the hook runs, so the hook waits a bounded time for
// the inferences in flight and aborts with a message when one is still running
// (UnloadHook::run). An idle pool is joined as before. release_core_if_idle() then returns the
// core's memory unless something is left.
__attribute__((destructor)) void anira_library_unload_hook() {
    detail::UnloadHook::run();
}
#elif defined(_WIN32)
// Windows has no equivalent that may join threads: the CRT runs this destructor from
// DllMain(DLL_PROCESS_DETACH) under the loader lock, and a thread cannot exit (it needs
// the loader lock for its DLL_THREAD_DETACH notifications) while we wait for it there.
// So this only frees an idle core — it never blocks (try_lock) and never joins. Plugins
// that want the shutdown() backstop call it from their module-exit entry point (CLAP
// deinit, VST3 ExitDll), which the host invokes before FreeLibrary and outside the lock.
// The POSIX hook's check for inferences in flight is not done here either: the destructor
// also runs at process exit after ExitProcess has ended every other thread, mid-inference
// or not, so the in-flight count would be stale there, and a static destructor cannot tell
// the two (DllMain's lpReserved is not visible to it).
struct UnloadGuard {
    ~UnloadGuard() { anira::Core::release_core_if_idle(); }
};
[[maybe_unused]] UnloadGuard s_unload_guard;
#endif

// The words of the mismatch warnings: the JSON vocabulary (json.cpp's k_waits / k_levels /
// k_drains).
const char* wait_word(anira_wait_strategy wait) {
    return wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin_backoff";
}

const char* level_word(anira_log_level level) {
    switch (level) {
        case ANIRA_LOG_DEBUG: return "debug";
        case ANIRA_LOG_INFO: return "info";
        case ANIRA_LOG_WARNING: return "warning";
        case ANIRA_LOG_ERROR:
        default: return "error";
    }
}

const char* drain_word(anira_log_drain drain) {
    return drain == ANIRA_LOG_DRAIN_MANUAL ? "manual" : "thread";
}

const char* group_word(scheduler::ThreadGroup group) {
    return group == scheduler::ThreadGroup::Realtime ? "realtime" : "normal";
}

// Whether the plan list of any session of `sessions` holds `loaded` (an entry whose plan was
// taken out is empty and holds nothing). The caller holds the lifecycle lock, under which alone
// the lists of the registered sessions change (SessionElement::m_plans).
bool any_plan_holds(const std::vector<std::shared_ptr<SessionElement>>& sessions,
                    const std::shared_ptr<engine::Loaded>& loaded) {
    return std::ranges::any_of(sessions, [&loaded](const std::shared_ptr<SessionElement>& s) {
        return std::ranges::any_of(
            s->m_plans,
            [&loaded](const std::shared_ptr<SessionElement::PlanSlot>& slot) {
                return slot != nullptr && slot->m_loaded == loaded;
            });
    });
}

// Stops every thread of both thread groups and joins them. Every one is told first, then
// joined (the destructors join): no thread waits for a free instance of a loaded model (a chunk
// is taken only with one claimed, scheduler::RunList::take), so a join waits for the inferences
// inside an engine and nothing else. Only a full stop comes here: a running group never shrinks
// (#211).
// On WebAssembly the stop also forgets the boot failure the Workers recorded (em::boot_failure),
// so that the Workers of the next groups boot afresh.
void stop_and_join(ThreadGroups& groups) {
    for (const GroupThreads& group : groups) {
        for (const std::unique_ptr<scheduler::InferenceThread>& thread : group) {
            thread->request_stop();
        }
    }
    for (GroupThreads& group : groups) { group.clear(); }
#ifdef __EMSCRIPTEN__
    em::clear_boot_failure();
#endif
}

/// Whether either thread group has threads (anira's own, started or not).
bool any_group_threads(const ThreadGroups& groups) {
    return std::ranges::any_of(groups, [](const GroupThreads& group) { return !group.empty(); });
}

/// A thread group's index in State::m_groups.
constexpr size_t index_of(scheduler::ThreadGroup group) noexcept {
    return static_cast<size_t>(group);
}

/// The other thread group: the one whose threads run a SHARED group's work.
constexpr scheduler::ThreadGroup other(scheduler::ThreadGroup group) noexcept {
    return group == scheduler::ThreadGroup::Realtime ? scheduler::ThreadGroup::Normal
                                                     : scheduler::ThreadGroup::Realtime;
}

/// A group's count as a config sets it (anira_context_config_set_realtime_threads, ..._normal_).
uint32_t count_of(const anira_context_config& config, scheduler::ThreadGroup group) noexcept {
    return group == scheduler::ThreadGroup::Realtime ? config.m_realtime_threads
                                                     : config.m_normal_threads;
}

/// Whether a config sets a group to ANIRA_THREADS_SHARED.
bool is_shared(const anira_context_config& config, scheduler::ThreadGroup group) noexcept {
    return count_of(config, group) == ANIRA_THREADS_SHARED;
}

/// The group whose threads run `group`'s work and whose idle wait they wait by: `group`, or the
/// other group when `group` is ANIRA_THREADS_SHARED (which has no idle wait of its own).
scheduler::ThreadGroup serving_group(const anira_context_config& shape,
                                     scheduler::ThreadGroup group) noexcept {
    return is_shared(shape, group) ? other(group) : group;
}

/// The group whose threads run REALTIME work, every Hard handler's: the realtime threads, or the
/// normal threads under a realtime ANIRA_THREADS_SHARED.
scheduler::ThreadGroup realtime_work_group(const anira_context_config& shape) noexcept {
    return serving_group(shape, scheduler::ThreadGroup::Realtime);
}

/// A group's class of work, its ANIRA_THREAD_* bit.
constexpr uint32_t class_of(scheduler::ThreadGroup group) noexcept {
    return group == scheduler::ThreadGroup::Realtime ? ANIRA_THREAD_REALTIME : ANIRA_THREAD_NORMAL;
}

/// The group named after a class of work (ANIRA_THREAD_NORMAL: the normal threads; REALTIME:
/// the realtime threads).
constexpr scheduler::ThreadGroup group_of(uint32_t work_class) noexcept {
    return work_class == ANIRA_THREAD_NORMAL ? scheduler::ThreadGroup::Normal
                                             : scheduler::ThreadGroup::Realtime;
}

/// The group whose threads run a class of work under the groups' shape: the group named after
/// it, or the other one when that is ANIRA_THREADS_SHARED (realtime_work_group() for REALTIME).
scheduler::ThreadGroup work_group_of(const anira_context_config& shape,
                                     uint32_t work_class) noexcept {
    return serving_group(shape, group_of(work_class));
}

/// The work a thread that serves `classes` takes under the groups' shape: its classes, and a
/// SHARED group's class beside the other group's (the SHARED group's work runs on the other's
/// threads). A group's own threads serve its class (class_of); a host thread, what it declares.
uint32_t work_classes(const anira_context_config& shape, uint32_t classes) noexcept {
    uint32_t work = classes;
    for (const scheduler::ThreadGroup group :
         {scheduler::ThreadGroup::Realtime, scheduler::ThreadGroup::Normal}) {
        if ((classes & class_of(other(group))) != 0 && is_shared(shape, group)) {
            work |= class_of(group);
        }
    }
    return work;
}

/// How the threads of `group` wait for work: the config's idle wait, the platform's default
/// when it sets none.
anira_wait_strategy idle_wait_of(const anira_context_config& config,
                                 scheduler::ThreadGroup group) noexcept {
    const std::optional<anira_wait_strategy>& wait = group == scheduler::ThreadGroup::Realtime
                                                         ? config.m_realtime_idle_wait
                                                         : config.m_normal_idle_wait;
    return wait.value_or(capi::k_default_wait);
}

/// The OS policy a thread that runs `group`'s work applies, resolved: the policy of the group that
/// serves it (its own, or the other group's when its own is SHARED, as its idle wait).
anira_thread_policy thread_policy_of(const anira_context_config& shape,
                                     scheduler::ThreadGroup group) noexcept {
    const scheduler::ThreadGroup serving = serving_group(shape, group);
    const std::optional<anira_thread_policy>& set = serving == scheduler::ThreadGroup::Realtime
                                                        ? shape.m_realtime_thread_policy
                                                        : shape.m_normal_thread_policy;
    return capi::resolved_policy(set.value_or(ANIRA_THREAD_POLICY_INIT), serving);
}

#ifndef __EMSCRIPTEN__
/// Whether a thread got the policy it asked for: its level, and on Linux and Android its
/// SCHED_FIFO priority, or the nice of a SCHED_OTHER thread (tanh-lib keeps the inherited nice it
/// may not lower, whose band may be the level's own); SCHED_IDLE is BACKGROUND's, any other
/// policy (SCHED_BATCH, SCHED_DEADLINE) is not what anira asks for.
bool granted_as_asked(const thl::core::ThreadState& state,
                      const thl::core::ThreadPolicy& asked) noexcept {
    if (state.m_priority != asked.m_priority) { return false; }
#if defined(__linux__)
    const thl::core::LinuxThreadState& linux_state = state.m_linux;
    if (linux_state.m_policy == SCHED_FIFO || linux_state.m_policy == SCHED_RR) {
        const int fifo = asked.m_linux.m_fifo_priority != 0
                             ? asked.m_linux.m_fifo_priority
                             : thl::core::LinuxThreadPolicy::k_default_fifo_priority;
        return linux_state.m_fifo_priority == fifo;
    }
    if (linux_state.m_policy == SCHED_IDLE) { return true; }
    if (linux_state.m_policy != SCHED_OTHER) { return false; }  // SCHED_BATCH, SCHED_DEADLINE
    return !asked.m_linux.m_nice.has_value() || linux_state.m_nice == *asked.m_linux.m_nice;
#else
    return true;
#endif
}

/// The Info record of what a group's threads got once they applied their policy (one per group
/// and start, the prepare's): the policy they asked for, a time constraint the context set, and
/// whether the system did not grant the policy (granted_as_asked).
void log_threads_granted(scheduler::ThreadGroup group,
                         const std::vector<const scheduler::InferenceThread*>& started,
                         const std::optional<anira_thread_policy>& set) {
    if (started.empty()) { return; }
    // What each thread read back once it applied its policy (granted(), read after its start()
    // returned on this thread), the distinct states with their counts (the threads of a group
    // apply one policy, so normally one state).
    std::vector<std::pair<std::string, size_t>> states;
    bool refused = false;
    const thl::core::ThreadPolicy asked = capi::to_thread_policy(started.front()->policy());
    for (const scheduler::InferenceThread* thread : started) {
        const thl::core::ThreadState& state = thread->granted();
        refused = refused || !granted_as_asked(state, asked);
        const std::string text = thl::core::to_string(state);
        const auto known = std::ranges::find_if(
            states,
            [&text](const std::pair<std::string, size_t>& entry) { return entry.first == text; });
        if (known == states.end()) {
            states.emplace_back(text, 1);
        } else {
            ++known->second;
        }
    }
    std::string got;
    for (const auto& [text, count] : states) {
        got += got.empty() ? "" : ", ";
        got += states.size() == 1 ? text : std::to_string(count) + " at " + text;
    }
    // A time constraint the context set rather than anira's default (#255 derives it later).
    const bool apple_set =
        set.has_value() && (set->apple_computation_ms != 0.0 || set->apple_constraint_ms != 0.0 ||
                            set->apple_period_ms != 0.0);
    ANIRA_LOG_INFO(
        log_group::k_scheduler,
        "%s threads: %zu started at %s, under the policy %s%s%s",
        group_word(group),
        started.size(),
        got.c_str(),
        thl::core::to_string(asked).c_str(),
        apple_set ? "; Apple's time constraint is the context's, not anira's default" : "",
        refused ? "; the system did not grant the policy asked for (on Linux and "
                  "Android the user's rtprio and nice rights: the troubleshooting page)"
                : "");
}
#endif

#ifndef __EMSCRIPTEN__
/// The Warning of #334: the realtime threads not scheduled above the normal ones, by what the
/// system granted (D16's level rule checks what a context asks for; this, what it got: a nice
/// the user may not lower, an rtprio limit). Once per pair of groups: the start that first
/// leaves both with threads.
void warn_if_groups_out_of_order(const scheduler::InferenceThread& realtime,
                                 const scheduler::InferenceThread& normal) {
    const thl::core::ThreadState& high = realtime.granted();
    const thl::core::ThreadState& low = normal.granted();
    if (capi::scheduled_above(high, low)) { return; }
    ANIRA_LOG_WARNING(log_group::k_scheduler,
                      "the realtime threads (%s) are not scheduled above the normal threads (%s): "
                      "NORMAL work competes with REALTIME work for the cores, and a Hard latency "
                      "may miss under an Async flood. Give the realtime threads a higher OS "
                      "policy (the user's rtprio and nice rights: the troubleshooting page) or the "
                      "normal threads a lower one (anira_context_config_set_normal_thread_policy)",
                      thl::core::to_string(high).c_str(),
                      thl::core::to_string(low).c_str());
}
#endif

/// The threads a config's two counts start, resolved (State::m_context_counts).
scheduler::GroupSizes counts_of(const anira_context_config& config) noexcept {
    return {.m_realtime = Core::threads_started(config, scheduler::ThreadGroup::Realtime),
            .m_normal = Core::threads_started(config, scheduler::ThreadGroup::Normal)};
}

}  // namespace

Core::State& Core::get_state() {
    if (void* existing = s_state.load(std::memory_order_acquire)) {
        return *static_cast<State*>(existing);
    }
    auto* fresh = new State();
    void* expected = nullptr;
    if (!s_state.compare_exchange_strong(expected,
                                         fresh,
                                         std::memory_order_acq_rel,
                                         std::memory_order_acquire)) {
        // Lost the race against a concurrent first use: theirs is the core.
        delete fresh;
        return *static_cast<State*>(expected);
    }
    return *fresh;
}

Core::State& Core::existing_state() {
    void* existing = s_state.load(std::memory_order_acquire);
    assert(existing != nullptr && "real-time path reached without a registered session");
    return *static_cast<State*>(existing);
}

bool Core::has_core() {
    return s_state.load(std::memory_order_acquire) != nullptr;
}

uint32_t Core::num_realtime_sleepers() {
#ifdef __EMSCRIPTEN__
    return 0;
#else
    const void* existing = s_state.load(std::memory_order_acquire);
    return existing != nullptr ? static_cast<const State*>(existing)->m_lists.m_realtime.sleepers()
                               : 0;
#endif
}

uint32_t Core::num_realtime_units() {
#ifdef __EMSCRIPTEN__
    return 0;
#else
    const void* existing = s_state.load(std::memory_order_acquire);
    return existing != nullptr ? static_cast<const State*>(existing)->m_lists.m_realtime.units()
                               : 0;
#endif
}

void Core::synchronize_run_lists() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return; }
    State& state = *static_cast<State*>(existing);
    state.m_lists.m_realtime.synchronize();
    state.m_lists.m_normal.synchronize();
}

uint32_t Core::num_realtime_wake_calls() {
#ifdef __EMSCRIPTEN__
    return 0;
#else
    const void* existing = s_state.load(std::memory_order_acquire);
    return existing != nullptr
               ? static_cast<const State*>(existing)->m_lists.m_realtime.wake_calls()
               : 0;
#endif
}

scheduler::GroupSizes Core::register_context(const anira_context_config& context_config) {
    State& state = get_state();
    const anira_context_config config = sanitize_config(context_config);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    // Room for the context's counts first: a failing allocation after the first user's config
    // applied (its log drain thread started) would leave the drain without a user.
    state.m_context_counts.reserve(state.m_context_counts.size() + 1);
    // Apply the log level before anything (including this function) logs.
    apply_log_level_locked(state, config);
    apply_or_compare_config_locked(state, config, /*grows_class=*/0);
    // The context's counts, which every later prepare grows the groups to while it lives; the
    // context hands these very values back at its unregistration.
    const scheduler::GroupSizes counts = counts_of(config);
    state.m_context_counts.push_back(counts);
#ifdef __EMSCRIPTEN__
    // On the web every group with threads of its own starts with the context and lives while a
    // context does: a Wasm Worker enters its loop only once the main thread yields, so the
    // Workers boot while the page awaits its next promise, and whatever needs a running thread
    // of a class of work (a Hard warm-up, a wait for a chunk, a NORMAL job) finds the group's
    // Workers there once it awaited Context.ready(), which counts both groups. So a context grows
    // them here as a prepare does natively (a SHARED group's target is 0); natively a group
    // starts at a session's prepare, which waits for its threads.
    try {
        for (const scheduler::ThreadGroup group :
             {scheduler::ThreadGroup::Realtime, scheduler::ThreadGroup::Normal}) {
            grow_group_locked(state, group, group_target_locked(state, config, group));
        }
        start_groups_locked(state);
    } catch (...) {
        state.m_context_counts.pop_back();
        if (state.m_sessions.empty() && state.m_num_contexts == 0) {
            stop_and_join(state.m_groups);
        } else {
            // A later context's growth that failed part of the way: the threads it made but did
            // not start leave their groups, whose sizes the thread counts and Context.ready()
            // read.
            for (GroupThreads& threads : state.m_groups) {
                std::erase_if(threads,
                              [](const std::unique_ptr<scheduler::InferenceThread>& thread) {
                                  return !thread->is_running();
                              });
            }
        }
        throw;
    }
#endif
    ++state.m_num_contexts;
    return counts;
}

void Core::unregister_context(const scheduler::GroupSizes& counts) {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return; }
    State& state = *static_cast<State*>(existing);
    {
        // Its counts leave the largest a later prepare grows a group to; a running group keeps
        // its threads (no live shrink, #211).
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        const auto entry = std::ranges::find(state.m_context_counts, counts);
        if (entry != state.m_context_counts.end()) { state.m_context_counts.erase(entry); }
    }
    unregister_user(state, state.m_num_contexts);
}

unsigned int Core::get_num_contexts() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return state.m_num_contexts;
}

unsigned int Core::get_num_group_threads_in_loop() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    unsigned int count = 0;
    for (const GroupThreads& threads : state.m_groups) {
        for (const std::unique_ptr<scheduler::InferenceThread>& thread : threads) {
            if (thread->is_in_loop()) { ++count; }
        }
    }
    return count;
}

void Core::register_handler() {
    // Nothing but the count: no pool, no drain. A context exists whenever a handler is
    // created, so the queue and the drain already exist; the handler's session brings the
    // configuration when it is prepared.
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    ++state.m_num_handlers;
}

void Core::unregister_handler() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return; }
    State& state = *static_cast<State*>(existing);
    unregister_user(state, state.m_num_handlers);
}

unsigned int Core::get_num_handlers() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return state.m_num_handlers;
}

void Core::unregister_user(State& state, unsigned int& counter) {
    std::unique_ptr<LogDrainLoop> log_drain_to_stop;
    bool was_last_user = false;
    {
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        if (counter == 0) { return; }
        --counter;
#ifdef __EMSCRIPTEN__
        // The web's threads live while a context or a session does (register_context).
        if (state.m_num_contexts == 0 && state.m_sessions.empty()) {
            stop_and_join(state.m_groups);
        }
#endif
        was_last_user = !has_users_locked(state);
        if (was_last_user) { log_drain_to_stop = take_log_drain_locked(state); }
    }
    // Outside the lifecycle lock, for the reasons given in release_session(): the stop
    // joins the drain thread and flushes the queue through the sinks on this thread.
    if (log_drain_to_stop) {
        log_drain_to_stop.reset();
    } else if (was_last_user) {
        drain_log();
    }
}

size_t Core::get_group_size(scheduler::ThreadGroup group) {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return state.m_groups.at(index_of(group)).size();
}

scheduler::GroupSizes Core::prospective_group_sizes(const anira_context_config& context_config,
                                                    uint32_t work_class) {
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return prospective_group_sizes_locked(state, sanitize_config(context_config), work_class);
}

anira_wait_strategy Core::idle_wait_of_class(const anira_context_config& context_config,
                                             uint32_t work_class) {
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    const anira_context_config config = sanitize_config(context_config);
    const anira_context_config& shape = *shape_locked(state, &config);
    return idle_wait_of(shape, work_group_of(shape, work_class));
}

size_t Core::prospective_realtime_work_threads(const anira_context_config& context_config) {
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    const anira_context_config config = sanitize_config(context_config);
    return prospective_group_sizes_locked(state, config, ANIRA_THREAD_REALTIME)
        .of(realtime_work_group(*shape_locked(state, &config)));
}

unsigned int Core::default_num_threads() noexcept {
    // Read once per process, so that every resolution of ANIRA_THREADS_AUTO (a context's
    // registration, its prepares, an engine's query, the init record) agrees while CPUs come and
    // go.
    static const unsigned int k_count = [] {
        const unsigned int hardware = std::thread::hardware_concurrency();
        return hardware / 2 > 0 ? hardware / 2 : 1;
    }();
    return k_count;
}

uint32_t Core::resolved_count(const anira_context_config& config,
                              scheduler::ThreadGroup group) noexcept {
    const uint32_t count = count_of(config, group);
    if (count != ANIRA_THREADS_AUTO) { return count; }
#ifdef __EMSCRIPTEN__
    // A Wasm Worker has no OS class to tell the groups apart: the realtime threads run both.
    if (group == scheduler::ThreadGroup::Normal) { return ANIRA_THREADS_SHARED; }
#endif
    return default_num_threads();
}

uint32_t Core::threads_started(const anira_context_config& config,
                               scheduler::ThreadGroup group) noexcept {
    const uint32_t count = resolved_count(config, group);
    return count == ANIRA_THREADS_SHARED ? 0U : count;
}

anira_context_config Core::sanitize_config(anira_context_config context_config) {
#ifdef __EMSCRIPTEN__
    // The run list of WebAssembly has no semaphore to block on (scheduler::RunList): an idle
    // Wasm Worker parks on the wake word instead, which is what ANIRA_WAIT_BLOCKING buys
    // natively. Coerce before the config is stored or compared, so the strategy that takes
    // effect and the mismatch check stay meaningful. The groups' threads are Wasm Workers
    // (InferenceThread::start), so a count means what it means natively.
    for (std::optional<anira_wait_strategy>* wait :
         {&context_config.m_realtime_idle_wait, &context_config.m_normal_idle_wait}) {
        if (*wait == ANIRA_WAIT_BLOCKING) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "ANIRA_WAIT_BLOCKING is not supported on WebAssembly builds. Using "
                              "ANIRA_WAIT_SPIN_BACKOFF (an idle Wasm Worker parks all the same).");
            *wait = ANIRA_WAIT_SPIN_BACKOFF;
        }
    }
    if (context_config.m_log_drain != ANIRA_LOG_DRAIN_MANUAL) {
        ANIRA_LOG_WARNING(log_group::k_core,
                          "ANIRA_LOG_DRAIN_THREAD is not supported on WebAssembly builds: the "
                          "JavaScript log sink runs on the main thread. Using "
                          "ANIRA_LOG_DRAIN_MANUAL - pump anira_drain_log() from the host.");
        context_config.m_log_drain = ANIRA_LOG_DRAIN_MANUAL;
    }
#endif
    // ANIRA_THREADS_AUTO is the library default (resolved_count). Resolved here, once, so that
    // the stored config and every comparison against it hold a count, 0 or SHARED; and the idle
    // waits a config leaves unset are the platform's default from here on.
    const uint32_t realtime = resolved_count(context_config, scheduler::ThreadGroup::Realtime);
    const uint32_t normal = resolved_count(context_config, scheduler::ThreadGroup::Normal);
    context_config.m_realtime_threads = realtime;
    context_config.m_normal_threads = normal;
    context_config.m_realtime_idle_wait =
        idle_wait_of(context_config, scheduler::ThreadGroup::Realtime);
    context_config.m_normal_idle_wait =
        idle_wait_of(context_config, scheduler::ThreadGroup::Normal);
    return context_config;
}

void Core::apply_log_level_locked(State& state, const anira_context_config& context_config) {
    // The level is process-global, like the thread pool; while users exist, the
    // lowest (most verbose) of the level in effect and the requested one wins, so no
    // user can silence the diagnostics another one asked for. The engines' objects take
    // the level at their init, once per process (engine::BuiltinEngine).
    const anira_log_level level =
        has_users_locked(state)
            ? std::min<anira_log_level>(state.m_core_config.m_log_level, context_config.m_log_level)
            : context_config.m_log_level;
    set_log_level(level);
}

bool Core::has_users_locked(const State& state) {
    return !state.m_sessions.empty() || state.m_num_contexts > 0 || state.m_num_handlers > 0;
}

void Core::ensure_log_queue_locked(State& state, uint32_t queue_capacity) {
    if (!state.m_log_queue) {
        // Once per core, before its first record: anira's private logger files records
        // under anira's own name, so a device filter finds them (adb logcat -s anira,
        // log stream --predicate 'subsystem == "anira"'). Every other field keeps what
        // the host configured. See docs/sphinx/logging.rst, "Where the records go".
        {
            thl::Logger::LoggerConfig logger_config = thl::Logger::get_config();
            logger_config.m_platform_tag = "anira";
            logger_config.m_platform_subsystem = "anira";
            logger_config.m_platform_category = "anira";
            // set_config() also starts tanh-lib's own drain thread over its default
            // real-time queue when m_rt_enabled is set, and the default config has it
            // set. anira never uses that queue: the core owns its records (state.m_log_queue)
            // and drains them itself (state.m_log_drain, or the host under
            // ANIRA_LOG_DRAIN_MANUAL).
            // A thread the core does not own would outlive every session, and inside a
            // plugin it would still be alive when the host unloads the module (the
            // LibraryUnload tests on the Windows static legs: the module stays mapped).
            logger_config.m_rt_enabled = false;
            thl::Logger::set_config(logger_config);
        }
        // Once per core: the queue is what the real-time sites hold a pointer to, so it
        // is never replaced while the core lives (a later user that asks for another
        // capacity is told below).
        constexpr uint32_t k_min_capacity = 64;
        constexpr uint32_t k_max_capacity = 65536;
        const uint32_t capacity = std::clamp(queue_capacity, k_min_capacity, k_max_capacity);
        if (capacity != queue_capacity) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "log queue capacity %u is outside [%u, %u]; using %u.",
                              queue_capacity,
                              k_min_capacity,
                              k_max_capacity,
                              capacity);
        }
        state.m_log_queue = std::make_unique<thl::Logger::rt::Queue>(capacity);
        detail::rt_log_queue_slot().store(state.m_log_queue.get(), std::memory_order_release);
    } else if (state.m_log_queue->capacity() < queue_capacity) {
        ANIRA_LOG_WARNING(log_group::k_core,
                          "log queue capacity %u requested, but the core's log queue was "
                          "created with %u records by an earlier context or session and keeps "
                          "that size for the lifetime of the process.",
                          queue_capacity,
                          static_cast<unsigned int>(state.m_log_queue->capacity()));
    }
}

void Core::start_log_drain_locked(State& state) {
#ifndef __EMSCRIPTEN__
    if (state.m_core_config.m_log_drain == ANIRA_LOG_DRAIN_THREAD && !state.m_log_drain) {
        assert(state.m_log_queue && "drain thread before the queue");
        // The latch summary runs on the drain thread after every pass (the loop's catch
        // covers a throwing sink).
        state.m_log_drain = std::make_unique<LogDrainLoop>(*state.m_log_queue,
                                                           state.m_core_config.m_drain_interval_ms,
                                                           &Core::report_rt_latches);
    }
#else
    static_cast<void>(state);
#endif
}

std::unique_ptr<LogDrainLoop> Core::take_log_drain_locked(State& state) {
    return std::move(state.m_log_drain);
}

void Core::apply_or_compare_config_locked(State& state,
                                          const anira_context_config& context_config,
                                          uint32_t grows_class) {
    if (!has_users_locked(state)) {
        // First user of a generation (a session or a context): its configuration is the
        // one in effect. No user implies no thread of a group (release_session stops them in
        // the same critical section that empties the registry, and shutdown() clears them
        // outright).
        assert(!any_group_threads(state.m_groups) && "threads alive without registered sessions");
        state.m_core_config = context_config;
    } else {
        const anira_log_level log_level =
            std::min<anira_log_level>(state.m_core_config.m_log_level, context_config.m_log_level);
        if (state.m_core_config.m_log_level != context_config.m_log_level) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "log level mismatch: the core is at log level '%s' but a new "
                              "context or session requested '%s'. The log level is "
                              "process-global and the lowest (most verbose) requested level "
                              "wins, so '%s' is now in effect. Note that the engines' objects "
                              "were initialised with the first user's log level and keep it. "
                              "Align the log level of every context and session to silence "
                              "this warning.",
                              level_word(state.m_core_config.m_log_level),
                              level_word(context_config.m_log_level),
                              level_word(log_level));
        }
        // Keep the stored config in sync with the level actually in effect (the
        // lowest requested one, applied by apply_log_level_locked).
        state.m_core_config.m_log_level = log_level;
        if (state.m_core_config.m_log_drain != context_config.m_log_drain ||
            state.m_core_config.m_queue_capacity != context_config.m_queue_capacity ||
            state.m_core_config.m_drain_interval_ms != context_config.m_drain_interval_ms) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "log drain mismatch: the core runs drain '%s' with a %u-record "
                              "queue and a %u ms interval, but a new context or session "
                              "requested '%s', %u records, %u ms. The log queue and its drain "
                              "are process-global and keep the first user's settings; align the "
                              "log configuration of every context and session to silence this "
                              "warning.",
                              drain_word(state.m_core_config.m_log_drain),
                              state.m_core_config.m_queue_capacity,
                              state.m_core_config.m_drain_interval_ms,
                              drain_word(context_config.m_log_drain),
                              context_config.m_queue_capacity,
                              context_config.m_drain_interval_ms);
        }
#ifdef __EMSCRIPTEN__
        if (state.m_core_config.m_em_worker_module != context_config.m_em_worker_module) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "worker module mismatch: the core's inference Workers import '%s' "
                              "but a new context or session asked for '%s'. All sessions in "
                              "this process share the thread groups, so the first module stays "
                              "in effect.",
                              state.m_core_config.m_em_worker_module.c_str(),
                              context_config.m_em_worker_module.c_str());
        }
#endif
        // The groups' shape (which one is SHARED), their idle waits and their thread policies are
        // process-global: the first user's stay, as the drain's do. The counts are not compared: a
        // prepare grows a group to the largest among the live contexts (group_target_locked).
        for (const scheduler::ThreadGroup group :
             {scheduler::ThreadGroup::Realtime, scheduler::ThreadGroup::Normal}) {
            const bool core_shared = is_shared(state.m_core_config, group);
            if (core_shared != is_shared(context_config, group)) {
                ANIRA_LOG_WARNING(log_group::k_core,
                                  "thread group mismatch: the core's %s threads are %s, its first "
                                  "context's choice, but a new context or session asks for %s. "
                                  "Which group is ANIRA_THREADS_SHARED is process-global, so the "
                                  "first stays in effect. Align the thread groups of every "
                                  "context to silence this warning.",
                                  group_word(group),
                                  core_shared ? "ANIRA_THREADS_SHARED" : "a group of their own",
                                  core_shared ? "threads of their own" : "ANIRA_THREADS_SHARED");
                continue;
            }
            if (core_shared) { continue; }
            if (idle_wait_of(state.m_core_config, group) != idle_wait_of(context_config, group)) {
                ANIRA_LOG_WARNING(log_group::k_core,
                                  "idle wait mismatch: the core's %s threads wait for work by "
                                  "'%s' but a new context or session requested '%s'. The %s "
                                  "threads are process-global, so the first context's idle wait "
                                  "stays in effect. Align the idle waits of every context to "
                                  "silence this warning.",
                                  group_word(group),
                                  wait_word(idle_wait_of(state.m_core_config, group)),
                                  wait_word(idle_wait_of(context_config, group)),
                                  group_word(group));
            }
            // The policies compare resolved (capi::resolved_policy): an AUTO field and the value
            // it stands for, the level's nice included, are one.
            if (const std::string fields =
                    capi::differing_fields(thread_policy_of(state.m_core_config, group),
                                           thread_policy_of(context_config, group));
                !fields.empty()) {
                ANIRA_LOG_WARNING(log_group::k_core,
                                  "thread policy mismatch: the core's %s threads run under their "
                                  "first context's policy, but a new context or session asks for "
                                  "another (%s). The %s threads are process-global, so the first "
                                  "context's policy stays in effect. Align the thread policies of "
                                  "every context to silence this warning.",
                                  group_word(group),
                                  fields.c_str(),
                                  group_word(group));
            }
        }
    }
    // The queue and the drain thread exist while any user does; a thread group while a session
    // that runs on it does: a prepare grows the group that runs its class of work to the largest
    // count among the live contexts and its own (threads made, started by prepare_session; the
    // normal threads first at a NORMAL handler's), and no running group shrinks (#211: a shrink
    // stopped threads that held instances other sessions' jobs waited for).
    ensure_log_queue_locked(state, context_config.m_queue_capacity);
    try {
        start_log_drain_locked(state);
        if (grows_class != 0) {
            const scheduler::ThreadGroup group = work_group_of(state.m_core_config, grows_class);
            grow_group_locked(state, group, group_target_locked(state, context_config, group));
        }
    } catch (...) {
        if (!groups_in_use_locked(state)) { stop_and_join(state.m_groups); }
        if (!has_users_locked(state)) { state.m_log_drain.reset(); }
        throw;
    }
}

const anira_context_config* Core::shape_locked(const State& state,
                                               const anira_context_config* context_config) {
    return has_users_locked(state) ? &state.m_core_config : context_config;
}

bool Core::groups_in_use_locked(const State& state) {
#ifdef __EMSCRIPTEN__
    return !state.m_sessions.empty() || state.m_num_contexts > 0;
#else
    return !state.m_sessions.empty();
#endif
}

uint32_t Core::group_target_locked(const State& state,
                                   const anira_context_config& context_config,
                                   scheduler::ThreadGroup group) {
    // A group the core's shape sets SHARED has no threads of its own.
    if (is_shared(*shape_locked(state, &context_config), group)) { return 0; }
    uint32_t target = threads_started(context_config, group);
    for (const scheduler::GroupSizes& counts : state.m_context_counts) {
        target = std::max(target, counts.of(group));
    }
    return target;
}

scheduler::GroupSizes Core::prospective_group_sizes_locked(
    const State& state,
    const anira_context_config& context_config,
    uint32_t work_class) {
    // The groups as this session's prepare leaves them: the one that runs the session's class of
    // work grown to its target, the other as it is.
    scheduler::GroupSizes sizes{
        .m_realtime = static_cast<uint32_t>(
            state.m_groups.at(index_of(scheduler::ThreadGroup::Realtime)).size()),
        .m_normal = static_cast<uint32_t>(
            state.m_groups.at(index_of(scheduler::ThreadGroup::Normal)).size())};
    const scheduler::ThreadGroup group =
        work_group_of(*shape_locked(state, &context_config), work_class);
    uint32_t& grown = sizes.of(group);
    grown = std::max(grown, group_target_locked(state, context_config, group));
    return sizes;
}

void Core::grow_group_locked(State& state, scheduler::ThreadGroup group, size_t count) {
    GroupThreads& threads = state.m_groups.at(index_of(group));
    while (threads.size() < count) {
        threads.emplace_back(std::make_unique<scheduler::InferenceThread>(
            state.m_lists,
            idle_wait_of(state.m_core_config, group),
            group,
            work_classes(state.m_core_config, class_of(group)),
            thread_policy_of(state.m_core_config, group)));
#ifdef __EMSCRIPTEN__
        threads.back()->set_worker_module(state.m_core_config.m_em_worker_module);
#endif
    }
}

void Core::register_session_locked(State& state, const std::shared_ptr<SessionElement>& session) {
    state.m_sessions.emplace_back(session);
}

void Core::unregister_session_locked(State& state, const std::shared_ptr<SessionElement>& session) {
    for (size_t i = 0; i < state.m_sessions.size(); ++i) {
        if (state.m_sessions[i] == session) {
            state.m_sessions.erase(state.m_sessions.begin() + static_cast<ptrdiff_t>(i));
            break;
        }
    }

    // A pooled loaded model stays while another registered session shares it — which is
    // why the session was removed from the registry first.
    release_loaded_locked(state, session);

    // The groups' policy: natively, inference threads exist exactly while sessions exist.
    // Stopping and joining them here, inside the critical section that emptied the registry,
    // is what lets a plugin host unload the library right after the last handler is
    // destroyed. (Each InferenceThread's destructor stops and joins its OS thread.) On the web
    // they exist while a context or a session does (register_context), so a re-prepare, which
    // releases the session before it builds the next, keeps its booted Workers.
    if (!groups_in_use_locked(state)) { stop_and_join(state.m_groups); }
}

std::shared_ptr<SessionElement> Core::create_session(const anira_handler* handler,
                                                     capi::ProcessorRunner& processor,
                                                     const VariantBounds& bounds,
                                                     const capi::Derived& derived,
                                                     const capi::HardContract* hard,
                                                     std::vector<engine::PlanRequest> requests,
                                                     const anira_context_config& context_config,
                                                     RtLatch* rt_latch,
                                                     std::atomic<uint32_t>* selection,
                                                     uint32_t work_class) {
    if (requests.empty()) {
        throw std::invalid_argument("Core::create_session: an empty plan table");
    }
    State& state = get_state();
    // Whole function locked: applies or reconciles the configuration, hands out shared
    // loaded models from the pool, grows the thread group that runs the session's work and
    // registers the session — one decision, one critical section.
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    const anira_context_config config = sanitize_config(context_config);
    // Apply the log level before anything (including this function) logs.
    apply_log_level_locked(state, config);

    int const session_id = state.m_next_id.fetch_add(1) + 1;

    // The thread group that runs the session's class of work: REALTIME work (every Hard
    // session's, an Async REALTIME handler's) on the realtime threads, or the normal threads under
    // a realtime SHARED (D7); NORMAL work (an Async NORMAL handler's) on the normal threads, or
    // the realtime threads under a normal SHARED. It grows at registration (the last step), so
    // clamp against the size it will have. An empty group means
    // the caller brings its own threads: no clamp. The instance count of every requested model
    // takes the same clamp: no loaded model runs more calls at once than the group has threads.
    // ANIRA_INSTANCES_AUTO (a model config that names no count, the default) is resolved first,
    // silently, to the group's size, at least 1 (1 without threads of its own): before the session
    // is built and before the requests meet the
    // loaded-model pool's keys, so two handlers that leave the count to the group share one loaded
    // model. A group that grows later leaves the count pessimistic, never optimistic: no running
    // group shrinks.
    const scheduler::ThreadGroup work_group =
        work_group_of(*shape_locked(state, &config), work_class);
    const scheduler::GroupSizes group_sizes =
        prospective_group_sizes_locked(state, config, work_class);
    const size_t group_size = group_sizes.of(work_group);
    const auto resolved_auto = static_cast<uint32_t>(std::max<size_t>(group_size, 1));
    // A stateful session runs one inference at a time, and so does an inline session, which uses
    // no inference thread (it runs a call's inferences one after the other on the driver thread):
    // one instance, whatever the model configs say (its loaded models have no shared call slot
    // either, the requests' count of 0). A shared one, a worker or a hybrid session, is sized for
    // the instances its variants declare, one value for all of them (the form rule,
    // capi::check_same_form); each request brings its own variant's count, the same value, and is
    // resolved and clamped as the session is. A hybrid session is a shared one plus the driver
    // thread's executor (below). A session without a Hard half runs on the inference threads.
    const anira_execution execution = SessionElement::execution_under(hard);
    const bool on_inference_threads = capi::uses_inference_threads(execution);
    const bool one_at_a_time = derived.m_stateful || !on_inference_threads;
    uint32_t num_instances = one_at_a_time ? 1U : bounds.m_max_instances;
    if (num_instances == ANIRA_INSTANCES_AUTO) { num_instances = resolved_auto; }
    for (engine::PlanRequest& request : requests) {
        if (request.m_model.m_instances == ANIRA_INSTANCES_AUTO) {
            request.m_model.m_instances = resolved_auto;
        }
    }
    if (group_size > 0 && num_instances > group_size) {
        ANIRA_LOG_WARNING(log_group::k_core,
                          "Session %d requested more instances than threads are available in "
                          "the core. Using the number of threads as the number of instances.",
                          session_id);
        num_instances = static_cast<uint32_t>(group_size);
    }
    for (engine::PlanRequest& request : requests) {
        if (group_size > 0 && request.m_model.m_instances > group_size) {
            request.m_model.m_instances = static_cast<uint32_t>(group_size);
        }
    }
    // Hybrid execution: k = 1 + min(n, the pool's threads) parallel inferences, n the shared
    // slots of the plans' pooled model (resolved and clamped above): the inference threads run
    // a call's chunks on those slots beside the driver thread's own executor. k is what the
    // latency is sized for (LatencyCalculator's n) and what the plan rows report as rt_parallel.
    // A context without a pool resolved forced hybrid to inline at prepare. And every session
    // whose inferences the inference threads run (worker, a stateful one included, and hybrid)
    // is sized for an idle thread's worst pickup, once per call, as a delay of a job's start
    // (HardStream::m_pickup_margin_ms), by the idle wait the group's threads run: the core's,
    // or this context's for the core's first user. Threads the host lends the group (a count of
    // 0, anira_inference_thread_execute) get the same margin; the host's loop decides their real
    // pickup. A worker session has no executor added; an inline session neither, and no margin:
    // its call runs its inferences itself. The margin is the Hard stream's: a session without
    // one has no latency to size.
    switch (execution) {
        case ANIRA_EXECUTION_HYBRID:
            if (!derived.m_stateful) { num_instances += 1; }
            break;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
        case ANIRA_EXECUTION_INLINE: break;
    }
    const anira_wait_strategy pickup_wait = idle_wait_of(*shape_locked(state, &config), work_group);
    const double pickup_margin_ms =
        on_inference_threads ? scheduler::InferenceThread::worst_pickup_ms(pickup_wait) : 0.0;

    // The latch pointer is set here,
    // before register_session_locked() publishes the session under this lock.
    std::shared_ptr<SessionElement> const session =
        std::make_shared<SessionElement>(session_id,
                                         handler,
                                         processor,
                                         bounds.m_internal_latency,
                                         derived,
                                         hard,
                                         num_instances,
                                         rt_latch,
                                         selection);
    session->m_work_class = work_class;
    if (session->has_hard_stream()) {
        HardStream& stream = session->hard_stream();
        stream.m_pickup_wait = pickup_wait;
        stream.m_pickup_margin_ms = pickup_margin_ms;
    }

    // Everything that can fail — an engine that cannot load its model, a custom
    // backend's prepare(), the pool build — happens before the session is registered.
    // On failure, undo the only shared state touched so far (the loaded models the
    // half-built session acquired) and leave the registry, the pool and the configuration
    // exactly as they were: nothing leaks, and a later session starts from a clean slate.
    try {
        // The plan table: one plan per request, in order, each on its loaded model, with this
        // session's prepared handle over it. A registered engine's handle is the C handler's
        // to make, once the plan report exists (the engine's prepare reads it); a built-in
        // engine's is made here, with no record (it reads none). The C handler selects the
        // initial plan once the table exists.
        session->m_plans.reserve(requests.size());
        for (const engine::PlanRequest& request : requests) {
            // An object of its own, at one address for its life: the chunks stamped with the
            // plan carry a pointer to it.
            std::shared_ptr<SessionElement::PlanSlot> owned =
                std::make_shared<SessionElement::PlanSlot>();
            SessionElement::PlanSlot& slot = *owned;
            slot.m_registered = request.m_source == engine::Source::Registered;
            slot.m_variant = request.m_variant;
            slot.m_engine = request.m_model.m_engine;
            slot.m_provider = request.m_model.m_provider;
            // The session's copies of the two ids before the loaded model: between the moment
            // the slot holds its model (which the pool has then) and the moment it is in the
            // list nothing may fail, or the rollback below would not find the model and the
            // pool would keep it, loaded. An interned id allocates.
            slot.m_engine_id = session->intern_id(request.m_model.m_engine_id);
            slot.m_provider_id = session->intern_id(request.m_model.m_provider_id);
            acquire_loaded_locked(state, request, group_sizes, slot);
            slot.m_state_alias = (slot.m_loaded->flags() &
                                  static_cast<uint32_t>(ANIRA_ENGINE_FLAG_STATE_ALIAS)) != 0;
            slot.m_realtime_safe = (slot.m_loaded->flags() &
                                    static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) != 0;
            // Into the table before the prepare: a prepare that throws (a stateful session's
            // own executor, its warm-up) leaves the slot where the rollback below finds its
            // loaded model and lets the pool entry go. The list has the room (reserved above).
            session->m_plans.push_back(std::move(owned));
            SessionElement::PlanSlot& placed = *session->m_plans.back();
            if (!placed.m_registered) {
                placed.m_prepared = placed.m_loaded->prepare(
                    engine::PrepareRequest{.m_exclusive = session->stateful(),
                                           .m_own_executor = session->own_executor(),
                                           .m_info = nullptr});
            }
        }
        // The table the driver thread stamps from: the list as built, published before the
        // session can be reached by anybody.
        session->publish_plans();

        apply_or_compare_config_locked(state, config, work_class);
        register_session_locked(state, session);
    } catch (...) {
        // The session is not registered, so the "another session shares this loaded model"
        // check sees only the sessions that really exist. The prepared handles made so far
        // go back first (nothing ran on them), then the loaded models.
        for (const std::shared_ptr<SessionElement::PlanSlot>& slot : session->m_plans) {
            slot->m_prepared.reset();
        }
        release_loaded_locked(state, session);
        throw;
    }

    if (on_inference_threads) {
        // Which threads run the session's work, said where the host can still change it.
        if (work_class == ANIRA_THREAD_REALTIME && work_group == scheduler::ThreadGroup::Normal) {
            ANIRA_LOG_WARNING(log_group::k_core,
                              "Session %d runs its REALTIME work on the normal threads (the "
                              "realtime threads are ANIRA_THREADS_SHARED): the kernel schedules "
                              "them as any other thread, while its latency is sized with the "
                              "pickup margin of an idle thread that wakes at once, so blocks may "
                              "miss under load.",
                              session_id);
        }
        // The thread objects that take the class's work now (anira's and the host's).
        const scheduler::RunLists& lists = state.m_lists;
        const uint32_t takers =
            work_class == ANIRA_THREAD_NORMAL ? lists.normal_takers() : lists.m_reserve.threads();
        if (group_size == 0 && takers == 0) {
            const char* const word = work_class == ANIRA_THREAD_NORMAL ? "NORMAL" : "REALTIME";
            ANIRA_LOG_WARNING(log_group::k_core,
                              "Session %d: no thread serves %s work yet. The context starts "
                              "no %s threads of its own (a count of 0) and no host thread serves "
                              "the class: its inferences run once one does "
                              "(anira_inference_thread_create with ANIRA_THREAD_%s).",
                              session_id,
                              word,
                              group_word(work_group),
                              word);
        }
    }
    return session;
}

void Core::reserve_plan_slots(const std::shared_ptr<SessionElement>& session, size_t count) {
    State& state = get_state();
    // Under the lock like every change of the list: the growth moves its entries, which the
    // release of another session walks.
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    session->m_plans.reserve(session->m_plans.size() + count);
}

uint32_t Core::add_plan_slot(const std::shared_ptr<SessionElement>& session,
                             std::shared_ptr<SessionElement::PlanSlot> slot) {
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    session->m_plans.push_back(std::move(slot));
    return static_cast<uint32_t>(session->m_plans.size() - 1);
}

std::shared_ptr<SessionElement::PlanSlot> Core::take_plan_slot(
    const std::shared_ptr<SessionElement>& session,
    uint32_t plan) {
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    if (plan >= session->m_plans.size()) { return nullptr; }
    // The entry stays, empty: the index is the plan's for the session's life.
    return std::exchange(session->m_plans[plan], nullptr);
}

void Core::release_loaded_if_unheld(const std::shared_ptr<engine::Loaded>& loaded) {
    if (loaded == nullptr) { return; }
    State& state = get_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    if (any_plan_holds(state.m_sessions, loaded)) { return; }
    std::erase_if(state.m_loaded_models,
                  [&loaded](const State::PoolEntry& entry) { return entry.m_loaded == loaded; });
}

void Core::wait_until_unused(const SessionElement::PlanSlot& slot) {
    while (slot.active_chunks() != 0) {
        // Natively the caller sleeps between two looks. On WebAssembly it spins on the count:
        // a sleep of 50 us is a spin there by another name. Emscripten's sleep waits only for
        // slices of 0.1 ms and more and spins out what is shorter, on every thread
        // (emscripten_thread_sleep, system/lib/pthread/library_pthread.c, 4.0.23), running the
        // calling thread's queue of proxied calls each turn; and the browser's main thread,
        // which runs a page's control entries, may not block at all. No inference thread needs
        // that queue to finish a chunk: they are Wasm Workers, which proxy nothing.
#ifndef __EMSCRIPTEN__
        std::this_thread::sleep_for(std::chrono::microseconds(50));
#endif
    }
    // A ring's entry names the slot's model, which a pick reads before it pops the entry:
    // behind the picks that could have seen an entry of the slot, nothing reads it.
    State& state = get_state();
    state.m_lists.m_realtime.synchronize();
    state.m_lists.m_normal.synchronize();
}

std::shared_ptr<engine::BuiltinEngine> Core::builtin_engine(anira_engine engine) {
    return find_or_make_builtin_engine(get_state(), engine);
}

std::shared_ptr<engine::BuiltinEngine> Core::find_or_make_builtin_engine(State& state,
                                                                         anira_engine engine) {
    const std::scoped_lock<std::mutex> engine_lock(state.m_engine_mutex);
    for (State::EngineEntry& entry : state.m_engines) {
        if (entry.m_engine != engine) { continue; }
        if (std::shared_ptr<engine::BuiltinEngine> held = entry.m_object.lock()) { return held; }
        // The last holder let go: a new object, whose init runs before its first load.
        std::shared_ptr<engine::BuiltinEngine> fresh = engine::make_builtin_engine(engine);
        entry.m_object = fresh;
        return fresh;
    }
    std::shared_ptr<engine::BuiltinEngine> object = engine::make_builtin_engine(engine);
    if (object != nullptr) { state.m_engines.push_back({.m_engine = engine, .m_object = object}); }
    return object;
}

void Core::acquire_loaded_locked(State& state,
                                 const engine::PlanRequest& request,
                                 const scheduler::GroupSizes& group_sizes,
                                 SessionElement::PlanSlot& slot) {
    // Shared: the entry whose record equals the request's on the same carrier, for handlers of
    // the request's contract kind (D26: an offline job never holds an instance a Hard latency
    // was sized for).
    const void* const carrier = request.m_carrier.get();
    for (const State::PoolEntry& entry : state.m_loaded_models) {
        if (entry.m_carrier == carrier && entry.m_async == request.m_async &&
            entry.m_model == request.m_model) {
            slot.m_loaded = entry.m_loaded;
            return;
        }
    }
    std::shared_ptr<engine::Loaded> loaded;
    if (request.m_source == engine::Source::BuiltIn) {
        // Over the core's engine object of the engine, whose init runs below, once.
        loaded = engine::make_builtin_loaded(
            find_or_make_builtin_engine(state, request.m_model.m_engine));
        if (loaded == nullptr) {
            // A built-in engine this build does not carry. The C path refuses it at create.
            throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                              "Core::create_session: no adapter runs engine " +
                                  std::to_string(static_cast<int>(request.m_model.m_engine)) +
                                  " in this build");
        }
    } else {
        // A registered engine: the request brought its loaded model over the carrier's
        // descriptor.
        loaded = request.m_loaded;
        if (loaded == nullptr) {
            throw StatusError(ANIRA_ERROR_INTERNAL,
                              "Core::create_session: a Registered plan request for engine '" +
                                  request.m_model.m_engine_id + "' without a loaded model");
        }
    }
    // The engine's init, once per engine object (a built-in engine's, the core's own; a
    // registered engine's carrier), with the facts of the core in effect: the level applied
    // above, the thread groups as the session's prepare leaves them, the context of the handler
    // asking. Then load once per loaded model; a throw leaves the pool untouched.
    anira_init_info init = ANIRA_INIT_INFO_INIT;
    init.log_level = static_cast<uint32_t>(get_log_level());
    init.realtime_threads = static_cast<uint32_t>(group_sizes.m_realtime);
    init.normal_threads = static_cast<uint32_t>(group_sizes.m_normal);
    init.context = request.m_context;
    loaded->init(init);
    loaded->load(request.m_model);
    state.m_loaded_models.push_back(State::PoolEntry{.m_model = request.m_model,
                                                     .m_carrier = carrier,
                                                     .m_async = request.m_async,
                                                     .m_loaded = loaded});
    slot.m_loaded = std::move(loaded);
}

void Core::release_loaded_locked(State& state, const std::shared_ptr<SessionElement>& session) {
    for (const std::shared_ptr<SessionElement::PlanSlot>& slot : session->m_plans) {
        // An entry whose plan was taken out holds nothing (its remover let the model go).
        if (slot == nullptr || slot->m_loaded == nullptr) { continue; }
        // The pool entry stays while the plan table of another registered session holds
        // the loaded model (the releasing session left the registry already, or never
        // entered it); the check is by pointer identity, never by the record.
        if (any_plan_holds(state.m_sessions, slot->m_loaded)) { continue; }
        std::erase_if(state.m_loaded_models, [&slot](const State::PoolEntry& entry) {
            return entry.m_loaded == slot->m_loaded;
        });
    }
}

void Core::release_session(const std::shared_ptr<SessionElement>& session) {
    // seq_cst: a chunk an inference thread runs from here on completes as zeros
    // (InferenceThread::run_taken reads it, sequentially consistent).
    session->m_initialized.store(false, std::memory_order::seq_cst);

    // Off its run list, whose picks the removal waits for: no thread pops the session's ring
    // any more, and the chunks taken before count on the session, which the quiesce waits for.
    // A session never on the list (inline execution, a session never prepared) is not found.
    get_state().m_lists.list_of(session->m_work_class).remove(*session);
    quiesce_session(session);

    // The session's prepared handles go back now, on this thread, after its in-flight
    // inferences drained and before its loaded models are released (a registered engine's
    // unprepare runs here, ahead of any unload): nothing runs on them any more.
    for (const std::shared_ptr<SessionElement::PlanSlot>& slot : session->m_plans) {
        if (slot != nullptr) { slot->m_prepared.reset(); }
    }

    // Everything above only touches this session (the quiesce waits on its own
    // in-flight inferences; the run list's removal takes its own lock), so it runs unlocked. From
    // here on we mutate the shared registry, the processor pools, and possibly tear down the pool.
    State& state = get_state();
    std::unique_ptr<LogDrainLoop> log_drain_to_stop;
    // Whether this was the last user has to be read under the lock and carried out:
    // re-reading m_sessions below would race with a concurrent release_session()
    // erasing from the same vector (two handlers destructed in parallel). A registered
    // context keeps the queue and its drain alive past the last session.
    bool was_last_user = false;
    {
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        // Its places in the Hard reserve back (an Async chunk the reserve held may start).
        apply_hard_change_locked(state, state.m_hard_shares.release(session.get()));
        unregister_session_locked(state, session);
        reread_reserve_warning_locked(state);
        was_last_user = !has_users_locked(state);
        if (was_last_user) { log_drain_to_stop = take_log_drain_locked(state); }
    }
    // Outside the lifecycle lock: stopping joins the drain thread and flushes the queue
    // through the log sinks on this thread, and a host's log callback may call back
    // into the core (get_sessions(), get_num_inference_threads(), ...). In Manual
    // mode the same final flush makes sure the last session's records are not stuck.
    if (log_drain_to_stop) {
        log_drain_to_stop.reset();
    } else if (was_last_user) {
        drain_log();
    }
}

void Core::shutdown() {
    // Never construct the core here: a binary that never created a session (a plugin
    // being scanned) has nothing to shut down and should not start allocating on unload.
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return; }
    State& state = *static_cast<State*>(existing);
    std::unique_ptr<LogDrainLoop> log_drain_to_stop;
    {
        // The unload hook runs this at exit, on the thread that called exit(), which holds the
        // lock when it called it from inside a lifecycle call (an engine's load): not waited
        // for then, since that call never resumes (detail::LifecycleMutex).
        const std::unique_lock<detail::LifecycleMutex> lifecycle_lock =
            state.m_lifecycle_mutex.lock_unless_held();
        if (!state.m_sessions.empty()) {
            ANIRA_LOG_ERROR(log_group::k_core,
                            "Core::shutdown() called with %zu registered session(s): the "
                            "host is unloading anira while an inference handler is still alive. "
                            "The inference threads are stopped; the sessions' memory is leaked.",
                            state.m_sessions.size());
        }
        stop_and_join(state.m_groups);
        log_drain_to_stop = take_log_drain_locked(state);
    }
    // Outside the lifecycle lock, for the reasons given in release_session().
    log_drain_to_stop.reset();
    drain_log();
}

size_t Core::drain_log() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    // The queue lives as long as the core; no lock, so a host's log callback that calls
    // back into the core cannot deadlock here.
    const size_t delivered = state.m_log_queue ? state.m_log_queue->drain() : 0;
    // The summary after the drain, as the drain thread's pass does: a host pumping the
    // queue itself (ANIRA_LOG_DRAIN_MANUAL, WebAssembly) gets it from here.
    report_rt_latches();
    return delivered;
}

void Core::report_rt_latches() {
    // Two callers (the drain thread, a drain_log() caller) never interleave: the second
    // one leaves. Cleared on every exit, a throwing sink included.
    static std::atomic<bool> s_in_summary{false};
    if (s_in_summary.exchange(true, std::memory_order_acq_rel)) { return; }
    struct Clear {
        ~Clear() { s_in_summary.store(false, std::memory_order_release); }
    } const clear;

    // Serialized by s_in_summary. Constant-initialized, trivially destructible: nothing is
    // registered for static teardown (see the note on s_state).
    static std::chrono::steady_clock::time_point s_last{};
    const auto now = std::chrono::steady_clock::now();
    if (s_last != std::chrono::steady_clock::time_point{} &&
        now - s_last < std::chrono::milliseconds(detail::rt_summary_interval_ms())) {
        return;
    }
    s_last = now;

    // Growth only: a count that did not move since the last report is not reported, and a
    // re-arm (which zeroes both counters) is never performed here. A re-arm that raced the
    // previous report leaves m_reported above m_suppressed; the fresh occurrences since
    // that re-arm are growth from zero.
    const auto report = [](RtLatch& latch, uint32_t& delta) {
        const uint32_t suppressed = latch.m_suppressed.load(std::memory_order_relaxed);
        const uint32_t reported = latch.m_reported.load(std::memory_order_relaxed);
        const uint32_t base = reported > suppressed ? 0 : reported;
        if (suppressed <= base) { return false; }
        latch.m_reported.store(suppressed, std::memory_order_relaxed);
        delta = suppressed - base;
        return true;
    };

    for (size_t i = 0; i < static_cast<size_t>(RtSite::Count); ++i) {
        uint32_t delta = 0;
        if (report(detail::rt_site(static_cast<RtSite>(i)), delta)) {
            ANIRA_LOG_WARNING(log_group::k_scheduler,
                              "real-time condition '%s' is still failing: %u more occurrences "
                              "suppressed since the last report",
                              k_rt_site_names[i],
                              delta);
        }
    }

    // The sessions' latches (a 3.x handler's word, or the session's own). Never block: this
    // also runs from the failure-path drain of a control entry, possibly while another
    // thread holds the lifecycle lock; a contended lock skips this half.
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return; }
    State& state = *static_cast<State*>(existing);
    const std::unique_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex,
                                                                  std::try_to_lock);
    if (!lifecycle_lock.owns_lock()) { return; }
    for (const auto& session : state.m_sessions) {
        uint32_t delta = 0;
        RtLatch& latch = *session->m_rt;
        if (report(latch, delta)) {
            ANIRA_LOG_WARNING(log_group::k_scheduler,
                              "handler of session %d: real-time failures still occurring, %u "
                              "more suppressed since the last report (last status %s)",
                              session->m_session_id,
                              delta,
                              anira_status_string(latch.rt_error()));
        }
    }
}

bool Core::release_core_if_idle() {
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return false; }
    State& state = *static_cast<State*>(existing);
    // Never block: this runs at library unload, possibly under a loader lock. A held
    // lifecycle lock means someone is inside the core — then it is not idle.
    std::unique_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex,
                                                            std::try_to_lock);
    if (!lifecycle_lock.owns_lock()) { return false; }
    // User-managed threads (make_inference_thread) reference the run lists inside the core from
    // their making to their destruction (RunLists::m_objects), whatever work they take; a
    // registered context or handler is a user; on WebAssembly a Worker may still be inside its
    // loop after the main instance stopped it (not one stop() terminated there: its loop counts
    // dropped at the termination).
    if (!state.m_sessions.empty() || state.m_num_contexts > 0 || state.m_num_handlers > 0 ||
        any_group_threads(state.m_groups) ||
        state.m_lists.m_objects.load(std::memory_order::seq_cst) > 0 ||
        scheduler::InferenceThread::get_num_active_threads() > 0 ||
        scheduler::InferenceThread::get_num_loops() > 0) {
        return false;
    }
    void* expected = existing;
    if (!s_state.compare_exchange_strong(expected, nullptr, std::memory_order_acq_rel)) {
        return false;
    }
    // The real-time sites hold the queue through this slot; clear it before the queue
    // goes away with the core. No session exists, so no real-time path is running.
    detail::rt_log_queue_slot().store(nullptr, std::memory_order_release);
    lifecycle_lock.unlock();
    delete &state;
    return true;
}

void Core::prepare_session(const std::shared_ptr<SessionElement>& session,
                           const CustomLatencies& custom_latencies,
                           const RingDtypes& ring_dtypes) {
#ifdef __EMSCRIPTEN__
    // A Worker of a thread group whose boot failed (its worker module's import, a JavaScript
    // engine's init) runs its loop without what the module defines, and the session's first
    // inference there would fail on the missing engine (a warm-up's ANIRA_ERROR_ENGINE, which
    // names neither). Refused before anything changes, with what the Worker recorded.
    if (session->uses_inference_threads()) {
        if (const char* failure = em::boot_failure()) {
            throw StatusError(ANIRA_ERROR_INVALID_STATE, failure);
        }
    }
#endif
    // Every prepare re-arms the scheduler's site latches, and nothing else does: a
    // condition that persisted since the last prepare is logged once more on its next
    // occurrence, and a fresh prepare never inherits a latch an earlier session armed (one
    // test binary prepares many). Synchronous logging: control thread.
    for (size_t i = 0; i < static_cast<size_t>(RtSite::Count); ++i) {
        const uint32_t suppressed = detail::rt_site(static_cast<RtSite>(i)).rearm();
        if (suppressed > 0) {
            ANIRA_LOG_WARNING(log_group::k_scheduler,
                              "real-time condition '%s': %u occurrences suppressed since the "
                              "last prepare",
                              k_rt_site_names[i],
                              suppressed);
        }
    }

    // seq_cst: a chunk an inference thread runs from here on completes as zeros
    // (InferenceThread::run_taken reads it, sequentially consistent).
    session->m_initialized.store(false, std::memory_order::seq_cst);

    // Off its run list for the rebuild (the session's ring and struct pool are rebuilt below,
    // which no pick may read): the removal waits for every pick that could see it.
    State& state = get_state();
    scheduler::RunList& list = state.m_lists.list_of(session->m_work_class);
    list.remove(*session);

    // Bump the generation so a chunk an inference thread took before the removal and runs
    // behind this prepare takes the stale-skip path instead of running the model on an
    // orphaned pre-prepare struct (the quiesce below waits for it all the same).
    session->m_generation.fetch_add(1, std::memory_order::seq_cst);

    quiesce_session(session);

    session->prepare(custom_latencies, ring_dtypes);

    // An inline session never puts a chunk on a run list and needs no inference thread: it
    // joins no list and no inference thread is started for it, so a process whose handlers all
    // run inline starts none. A hybrid session puts its offers on the REALTIME list (a call's
    // chunks it shares with the inference threads) and runs on the realtime threads.
    if (session->uses_inference_threads()) {
        // The session's actor, now that its struct pool exists: a ring for every struct of the
        // pool (a worker chunk holds its struct until it is collected; a hybrid call offers at
        // most its chunks, and pops what is left of them before it returns), its priority (on
        // the NORMAL list its weight, the kernel's of its nice), and whether its chunks run one at
        // a time. Then on its list: its ring is empty, and nothing of it is pushed before the
        // session is initialised below.
        // An Async session's ring holds a job reference per open ticket, pushed by every thread
        // that submits (scheduler::Actor::push_shared): twice the table, since a multi-producer
        // ring's position is free again only once the pop that passed it stored its sequence,
        // and a popper preempted between the two holds a position back meanwhile (a push that
        // meets it all the same answers its submit ANIRA_ERROR_CAPACITY).
        session->m_actor.prepare(session->has_jobs()
                                     ? 2 * static_cast<size_t>(session->jobs().max_tickets())
                                     : session->m_struct_pool.size(),
                                 session->m_priority,
                                 session->one_chunk_at_a_time(),
                                 /*multi_producer=*/session->has_jobs());
        if (session->m_work_class == ANIRA_THREAD_NORMAL) {
            session->m_actor.set_weight(scheduler::Actor::weight_of_nice(session->m_nice));
        }
        list.add(*session);

        // Only the reserve's Warning and the groups' start touch the core's shared state under
        // its lock; the quiesce and the session's own prepare above are session-local and stay
        // unlocked. A Hard session holds its parallel inferences in the Hard reserve (D15): its
        // instances under worker execution, the shared slots under hybrid (the driver thread's
        // own executor is not an inference thread's), one for a session whose chunks run one at
        // a time.
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        // The share replaces the places a re-prepare of the handler's previous session holds
        // (ReserveHold) in one step, so no place opens between the two sessions; an Async session
        // takes none, and they go back before its start re-reads the Warning (HardShares).
        const bool driver_executor =
            session->execution() == ANIRA_EXECUTION_HYBRID && !session->stateful();
        const uint32_t share =
            std::max<uint32_t>(session->m_num_instances - (driver_executor ? 1U : 0U), 1U);
        apply_hard_change_locked(
            state,
            state.m_hard_shares.prepare(session.get(),
                                        session->m_handler,
                                        session->has_jobs()
                                            ? scheduler::HardShares::Build::AsyncOnThreads
                                            : scheduler::HardShares::Build::HardOnThreads,
                                        share));
        // From here on the reserve's facts read the session (async_on_realtime_threads_locked),
        // and the groups' start re-reads the Warning, the share included (a start that throws
        // leaves the re-read to the release that follows, which re-reads it as every change).
        session->m_prepared_on_threads = true;
        start_groups_locked(state);
    } else {
        // An inline session holds no place: a re-prepare's held places wait for the worker build
        // that may follow it (ANIRA_EXECUTION_AUTO), or go back at the hold's end (HardShares).
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        apply_hard_change_locked(state,
                                 state.m_hard_shares.prepare(session.get(),
                                                             session->m_handler,
                                                             scheduler::HardShares::Build::Inline,
                                                             0));
        reread_reserve_warning_locked(state);
    }

    session->m_initialized.store(true, std::memory_order::release);
}

void Core::new_data_submitted(const std::shared_ptr<SessionElement>& session,
                              const SessionElement::PlanTable& plans,
                              bool share,
                              double call_block,
                              std::chrono::steady_clock::time_point& call_start) {
    HardStream& stream = session->hard_stream();
    // Return any structs orphaned by a prior wait-free reset to the free pool before
    // trying to claim one below. Cheap (O(num_structs)) and a no-op when no reset is
    // pending; keeps the free pool from draining across repeated onset re-anchors.
    reclaim_stale_structs(session);
    // The chunks this call forms: a session on the driver thread runs them behind the loop.
    size_t formed = 0;
    // The units the loop posted for the chunks it pushed on the session's ring, each added at
    // once, so that a thread awake takes it at once, and woken for at once behind the loop: one
    // wake, one system call where an inference thread sleeps on the run list's semaphore, for
    // the whole call (scheduler::RunList::add_units, wake).
    uint32_t units = 0;
    // The smallest legal anchor hop: what a call leaves waiting is less, and a dropped hop is
    // one (drop_hop).
    const auto smallest = static_cast<size_t>(stream.m_call_hops.m_smallest);
    // The deadline of every chunk the inference threads may run (D15, ChunkDeadline): from the
    // call's block and, under worker execution, per chunk from the reference stream's elements
    // waiting as it forms; under hybrid execution the call's own share, which its offered chunks
    // carry, the same for every chunk of the call. An inline session's chunks are its call's to
    // run: nothing is read or stamped for them.
    const bool stamps_deadlines = session->uses_inference_threads();
    const bool offers = session->on_driver_thread();
    const ChunkDeadline& rule = stream.m_deadline_rule;
    const std::chrono::nanoseconds call_share = stamps_deadlines && offers
                                                    ? rule.call_share_of_elements(call_block)
                                                    : std::chrono::nanoseconds{0};
    while (true) {
        // The call's next window (D22): the largest legal one its anchor elements allow, an
        // input-driven session's in its send rings, a generator's in its demand; none once fewer
        // than the smallest legal anchor hop are left.
        const int64_t anchor_hop = stream.next_anchor_hop();
        if (anchor_hop == 0) { break; }
        // Read before the window is taken: its own first element is among those waiting.
        std::chrono::nanoseconds deadline_after_call = call_share;
        if (stamps_deadlines && !offers) {
            deadline_after_call =
                rule.after_call_of_elements(stream.waiting_anchor_elements(), call_block);
        }
        // A generator's chunk covers that much of the demand, taken before the attempt: the
        // chunk's pre_process may reset the stream (a processor that calls anira_handler_reset),
        // which empties the demand, and a decrement behind it would wrap. A chunk whose
        // pre_process failed covers it too: it completes as zeros at its stream position.
        if (!stream.m_input_driven) {
            stream.m_pending_pull_samples -= static_cast<size_t>(anchor_hop);
        }
        SessionElement::ThreadSafeStruct* const chunk =
            pre_process(session, plans, anchor_hop, deadline_after_call, call_start, units);

        if (chunk == nullptr) {
            // No chunk was formed, and no pre_process ran: a generator's window goes back to the
            // demand, whose hops are dropped below.
            if (!stream.m_input_driven) {
                stream.m_pending_pull_samples += static_cast<size_t>(anchor_hop);
            }
            // No slot is free: every slot holds a chunk not yet collected. This window and
            // everything else the call made ready get no inference. Every hop of the smallest
            // legal anchor hop it holds is dropped (drop_hop: one such hop of every Streamed
            // input, its fill kept under the miss policy) and owes one hop of that fill on every
            // Streamed output at its own stream position, behind the chunks claimed before it
            // (owe_fills): the stream stays aligned, the send ring never holds more than one
            // call's leftover (a full ring would overwrite its oldest samples), and every hop of
            // input yields exactly one hop of output, in order, so the output is back at its
            // latency once the late chunks are collected. A generator drops every such hop of
            // the demand. A non-streamable slot has no ring. The handler's rt_error records
            // ANIRA_ERROR_CAPACITY.
            size_t dropped = 0;
            while (true) {
                if (!stream.m_input_driven) { stream.m_pending_pull_samples -= smallest; }
                stream.drop_hop();
                ++dropped;
                if (stream.m_input_driven) {
                    if (!stream.inputs_ready()) { break; }
                } else if (stream.m_pending_pull_samples < smallest) {
                    break;
                }
            }
            stream.owe_fills(dropped);
            // A break ahead of the next chunk (D32): its engine and processor see the bit.
            stream.m_discontinuity = true;
            static_cast<void>(session->m_rt->record_drop());
            ANIRA_LOG_RT_WARNING_ONCE(RtSite::NoFreeSlot,
                                      log_group::k_core,
                                      "No free inference slot in session %d: %zu hops dropped, "
                                      "filled under the miss policy",
                                      session->m_session_id,
                                      dropped);
            break;
        }
        if (session->on_driver_thread()) {
            // The call's list for the batch runner. A call forms one chunk per free struct at
            // most, so the list (one entry per struct) has the room; a chunk that found none would
            // be anira's own bug, and it completes as zeros rather than staying unrun.
            if (formed < stream.m_batch.size()) {
                stream.m_batch[formed] = chunk;
            } else {
                stream.m_discontinuity = true;  // its zeros: a break ahead of the next (D32)
                session->complete_with_zeros(session->m_struct_pool[chunk->m_entry]);
            }
        }
        ++formed;
    }
    wake_for(units);
    // Inline execution: every pre_process of the call ran above, and now its inferences run, in
    // the order the chunks were formed, on this thread, before the call collects anything.
    if (session->on_driver_thread()) { run_batch(session, formed, share, call_share, call_start); }
}

void Core::wake_for(uint32_t units) noexcept ANIRA_NONBLOCKING {
    if (units == 0) { return; }
    existing_state().m_lists.m_realtime.wake(units);
    scheduler::InferenceThread::notify_work();
}

int64_t Core::call_start_ns(std::chrono::steady_clock::time_point& call_start) noexcept
    ANIRA_NONBLOCKING {
    if (call_start == std::chrono::steady_clock::time_point{}) {
        call_start = std::chrono::steady_clock::now();
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(call_start.time_since_epoch())
        .count();
}

void Core::run_batch(const std::shared_ptr<SessionElement>& session,
                     size_t formed,
                     bool share,
                     std::chrono::nanoseconds call_share,
                     std::chrono::steady_clock::time_point& call_start) noexcept {
    HardStream& stream = session->hard_stream();
    // The call's chunks, in the order they were formed: a stateful model carries its state from
    // one to the next.
    const size_t count = std::min(formed, stream.m_batch.size());
    // Hybrid execution: a call of two chunks or more shares them with the inference threads, one
    // offer per chunk but the first, which this thread runs at once. Only where the call's entry
    // decided to share (an inference thread inside its loop: an offer nobody takes is only
    // popped again), the one decision its wait read too (InferenceManager::shares_call).
    const bool offered = share && count >= 2;
    if (offered) { push_offers(session, count, call_start_ns(call_start) + call_share.count()); }
    for (size_t i = 0; i < count; ++i) {
        SessionElement::ThreadSafeStruct* const chunk = stream.m_batch[i];
        // A chunk whose pre_process failed completed as zeros at its formation: nothing to run.
        // Under hybrid execution an inference thread may have claimed it through its offer: it
        // completes it there, and the call collects it, or a later one does.
        if (!chunk->m_completion.claim_for_driver()) { continue; }
        // A reset inside this call (a hook that calls anira_handler_reset) made the chunk stale:
        // its result would be discarded, so it completes as zeros at once, unrun. That gives its
        // count on its plan slot back now, so a removal's wait for the slot (wait_until_unused)
        // never waits for a next call, and the next call's reclaim frees the struct.
        if (chunk->m_dispatch_generation !=
            session->m_generation.load(std::memory_order::relaxed)) {
            session->complete_with_zeros(session->m_struct_pool[chunk->m_entry]);
            continue;
        }
        run_on_own_executor(session, *chunk);
    }
    // Every chunk of the call is claimed now, by this thread or an inference thread: the offers
    // left on the ring are stale, and go, so that the next call's find room. An inference thread
    // that peeked one meanwhile loses its pop, or finds its chunk claimed.
    if (offered) {
        scheduler::Actor& actor = session->m_actor;
        uint64_t head = 0;
        scheduler::ChunkRef ref;
        while (actor.peek(head, ref)) {
            if (actor.pop(head)) { scheduler::RunList::note_offer_dropped(); }
        }
    }
}

void Core::push_offers(const std::shared_ptr<SessionElement>& session,
                       size_t count,
                       int64_t deadline_ns) noexcept {
    HardStream& stream = session->hard_stream();
    scheduler::Actor& actor = session->m_actor;
    scheduler::RunLists& lists = existing_state().m_lists;
    // A unit per offer that may start now (an instance of its model free, the look behind its
    // own push: scheduler::RunLists::post_for_chunk; a hybrid session's chunks never run one at a
    // time), each added at once, and one wake for all of them behind the loop. An
    // offer without one waits for a thread's release and its look; the driver thread runs whatever
    // nobody claimed in any case.
    uint32_t units = 0;
    for (size_t i = 1; i < count; ++i) {
        const SessionElement::ThreadSafeStruct& chunk = *stream.m_batch[i];
        // A chunk completed as zeros at its formation has nothing to share. This thread formed
        // the chunk and nobody else knows it yet: its plan slot and its sequence are read here,
        // before the offer that lets an inference thread claim it is on the ring. Only a plan
        // that claims a shared instance is offered: the inference threads run an offer on an
        // instance they claimed, never on the session's own executor.
        const SessionElement::PlanSlot* const slot = chunk.m_slot;
        engine::Loaded* const model = slot != nullptr ? slot->shared_model() : nullptr;
        if (!chunk.m_completion.unclaimed() || model == nullptr) { continue; }
        // A ring without room: this chunk and every later one of the call stay this thread's.
        if (!actor.push(scheduler::ChunkRef{
                .m_entry = chunk.m_entry,
                .m_offer = scheduler::ChunkRef::k_offer |
                           (chunk.m_completion.sequence() & scheduler::ChunkRef::k_sequence_mask),
                .m_model = model,
                .m_deadline_ns = deadline_ns})) {
            break;
        }
        if (lists.post_for_chunk(actor, model)) { ++units; }
    }
    wake_for(units);
}

void Core::run_on_own_executor(const std::shared_ptr<SessionElement>& session,
                               SessionElement::ThreadSafeStruct& chunk) noexcept {
    // The chunk's plan slot is this thread's from here, its count given back behind the body
    // (a removal's wait for the slot finds 0 once the call returns).
    SessionElement::PlanSlot* const slot = chunk.take_slot();
    run_inference(*session, chunk, slot, k_own, engine::StopSignal{});
    if (slot != nullptr) { slot->release_chunk(); }
    // DONE, stored by the thread that ran it: nobody waits for such a chunk
    // (CompletionWord::awaits_driver), so the semaphore is never touched.
    chunk.m_completion.complete();
}

// Full realtime safe path
void Core::new_data_request(const std::shared_ptr<SessionElement>& session) {
    // The non-waiting collection walk, shared with the push side: it places results only while
    // the receive rings have room.
    collect_completed(session);
}

// The non-waiting collection walk (also issue #99's push-side collection): post-processes
// finished inferences in submission order with one guard -- a completed result is only
// placed while every streamable receive ring can take it. Otherwise the result stays in
// its struct (the host is not popping the output stream) and false is returned so the
// push side can warn. One collection step after another under k_no_wait: the completion
// words alone are read, never a semaphore or the clock; in non-real-time mode each step waits
// for the oldest in-flight inference like every other collection point.
bool Core::collect_completed(const std::shared_ptr<SessionElement>& session) {
    // Every step but the one that ends the loop collected; that one found the oldest chunk not
    // done, nothing in flight, or a ring without room (false).
    return collect_while(session, [] { return k_no_wait; }) != Collect::NoRoom;
}

// The every-chunk rule, the rule of the waits without a deadline: every chunk in flight, in
// order, each waited for without limit.
Core::WaitOutcome Core::wait_for_every_chunk(const std::shared_ptr<SessionElement>& session) {
    return outcome_of(collect_while(session, [] { return k_forever; }));
}

Core::WaitOutcome Core::outcome_of(Collect last_step) noexcept {
    if (last_step == Collect::Deadline) { return WaitOutcome::Deadline; }
    if (last_step == Collect::NoThread) { return WaitOutcome::NoThread; }
    // Nothing left in flight (or stale), or nothing more fits: unread output is never
    // overwritten.
    return WaitOutcome::Done;
}

Core::Collect Core::collect_next(const std::shared_ptr<SessionElement>& session,
                                 Deadline deadline,
                                 Waiter waiter) {
    HardStream& stream = session->hard_stream();
    // The silence of dropped hops owed ahead of the next chunk goes first.
    if (!stream.place_pending_fills()) { return Collect::NoRoom; }
    if (stream.m_time_stamps.empty()) { return Collect::Empty; }
    // The driver thread is the one that bumps the generation (reset_session): a struct of an
    // earlier generation is stale, its result discarded and its struct reclaimed
    // (reclaim_stale_structs).
    const uint64_t generation = session->m_generation.load(std::memory_order::relaxed);
    for (const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk : session->m_struct_pool) {
        if (chunk->m_time_stamp != stream.m_time_stamps.back() ||
            chunk->m_dispatch_generation != generation) {
            continue;
        }
        // A result is only placed while the receive rings can take it, at its own window; unread
        // output is never overwritten.
        if (!stream.receive_rings_have_room(chunk->m_anchor_hop)) { return Collect::NoRoom; }
        // The non-real-time mode waits for every chunk without limit, as set_non_realtime()
        // promises, whatever the caller's deadline: an Explicit wait, which ends when no
        // inference thread is left and which RealtimeSanitizer checks (the host chose the mode).
        const bool non_real_time = stream.m_is_non_real_time.load(std::memory_order::acquire);
        switch (wait_for_chunk(session,
                               *chunk,
                               non_real_time ? k_forever : deadline,
                               non_real_time ? Waiter::Explicit : waiter)) {
            case WaitOutcome::Done: break;
            case WaitOutcome::Deadline: return Collect::Deadline;
            case WaitOutcome::NoThread: return Collect::NoThread;
        }
        stream.m_time_stamps.pop_back();
        post_process(session, chunk);
        return Collect::Collected;
    }
    // No struct carries the oldest time stamp: stale.
    return Collect::Empty;
}

Core::WaitOutcome Core::wait_for_chunk(const std::shared_ptr<SessionElement>& session,
                                       SessionElement::ThreadSafeStruct& chunk,
                                       Deadline deadline,
                                       Waiter waiter,
                                       const detail::BackoffSchedule& schedule) {
    CompletionWord& word = chunk.m_completion;
    // The word alone: a step that does not wait, and a chunk already done, end here.
    if (word.done()) { return WaitOutcome::Done; }
    if (deadline == k_no_wait) { return WaitOutcome::Deadline; }
    // A chunk only the driver thread completes (a session on the driver thread, its chunk not run
    // yet): no completion could end the wait, which would last to its deadline, or forever. The
    // call that forms such a chunk runs it before it collects (run_batch), so no wait meets one;
    // should one, it does not start.
    if (word.awaits_driver()) { return WaitOutcome::Deadline; }
    // An Explicit wait ends once no inference thread is inside its loop; a DriverRatio wait,
    // bounded by its deadline, waits on (a host thread pumping execute may run the chunk).
    const auto no_thread = [waiter] {
        return waiter == Waiter::Explicit && !scheduler::InferenceThread::any_loop_active();
    };
    // From here on the thread waits. A DriverRatio wait, inside its ordinary Hard entry's
    // ANIRA_NONBLOCKING call, runs outside RealtimeSanitizer's scope: the wait and nothing else.
    std::optional<detail::RtsanExempt> exempt;
    if (waiter == Waiter::DriverRatio) { exempt.emplace(); }
    const bool forever = deadline == k_forever;
#ifdef __EMSCRIPTEN__
    // WebAssembly: the driver thread is the audio worklet or the page's main thread, and
    // neither may block or sleep (detail::Backoff's file comment). The prepare resolved the
    // handler's driver_wait to SPIN_BACKOFF, and the wait polls the word without a sleep until
    // the chunk is done or the deadline passes. detail::cpu_pause() is empty on WebAssembly, so
    // this is a bare busy loop (a poll, the NoThread check, a clock read); the call stays, so
    // that a spin hint cpu_pause() gains there reaches it.
    static_cast<void>(schedule);
    while (!word.poll()) {
        if (no_thread()) { return WaitOutcome::NoThread; }
        if (!forever && std::chrono::steady_clock::now() >= deadline) {
            return WaitOutcome::Deadline;
        }
        detail::cpu_pause();
    }
    return WaitOutcome::Done;
#else
    // The one place the driver thread's primitive is chosen: the handler's driver_wait, resolved
    // into the session's contract by the prepare.
    if (session->hard_stream().m_contract.m_driver_wait == ANIRA_WAIT_BLOCKING) {
        // The one blocking wait (detail::spin_then_block, the inference threads' for work too):
        // the schedule's spin on the word (done(), not poll(): the polls seam counts SPIN_BACKOFF's
        // looks alone), then asleep on the chunk's semaphore, in slices of k_wait_slice, so that a
        // pool that stopped is noticed. The word decides at every wake
        // (CompletionWord::wait_until).
        switch (detail::spin_then_block([&word] { return word.done(); },
                                        [&word](Deadline until) { return word.wait_until(until); },
                                        no_thread,
                                        deadline,
                                        k_wait_slice,
                                        schedule)) {
            case detail::WaitEnd::Done: return WaitOutcome::Done;
            case detail::WaitEnd::Stopped: return WaitOutcome::NoThread;
            case detail::WaitEnd::Deadline: return WaitOutcome::Deadline;
        }
        return WaitOutcome::Deadline;
    }
    // SPIN_BACKOFF: polling the word with the backoff, nothing for a few retries, then the pause
    // hint, then a sleep per retry, every sleep no longer than the time the deadline leaves.
#if defined(_WIN32)
    // Windows: the sleeps (detail::sleep_for) end on the session's high-resolution timer, made
    // with the session, instead of on the system's 15.6 ms tick: it is this thread's for the
    // wait (two thread-local writes; the one before it comes back at the end).
    const detail::HighResolutionTimer::ThreadScope timer_scope(
        session->hard_stream().m_driver_timer);
#endif
    detail::Backoff backoff(schedule);
    while (!word.poll()) {
        if (no_thread()) { return WaitOutcome::NoThread; }
        if (forever) {
            backoff.pause();
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) { return WaitOutcome::Deadline; }
        backoff.pause(deadline - now);
    }
    return WaitOutcome::Done;
#endif
}

std::vector<std::shared_ptr<SessionElement>> Core::get_sessions() {
    // A query must not allocate the core: no core means no sessions.
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return {}; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return state.m_sessions;
}

size_t Core::get_num_loaded_models() {
    // A query must not allocate the core: no core means no pool.
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return state.m_loaded_models.size();
}

SessionElement::ThreadSafeStruct* Core::pre_process(
    const std::shared_ptr<SessionElement>& session,
    const SessionElement::PlanTable& plans,
    int64_t anchor_hop,
    std::chrono::nanoseconds deadline_after_call,
    std::chrono::steady_clock::time_point& call_start,
    uint32_t& units) {
    HardStream& stream = session->hard_stream();
    for (size_t i = 0; i < session->m_struct_pool.size(); ++i) {
        if (session->m_struct_pool[i]->m_free.exchange(false)) {
            // The window the chunk runs (D22): its anchor hop, and every Streamed slot's extent
            // there, which its pre_process fills and its engine call reads.
            session->shape_chunk(*session->m_struct_pool[i], anchor_hop);
            // The one load of the session's selection for this chunk, out of the table the
            // running entry holds its read lease on: the plan index is stamped on the struct
            // with the plan's slot and what it reports, and the hooks, the engine call and
            // post_process use what the struct carries, so a select_plan() that lands later
            // applies from the next chunk on and never inside this one, and a table published
            // later from the next call on.
            session->stamp_selected_plan(*session->m_struct_pool[i], plans);
            session->m_struct_pool[i]->m_completed_as_zeros = false;
            session->m_struct_pool[i]->m_undeliverable.store(false, std::memory_order::relaxed);
            session->m_struct_pool[i]->m_fills_after = 0;
            // A stream's chunk is never timed (a warm-up pass may have used the struct): its
            // inference reads no clock (run_inference).
            session->m_struct_pool[i]->m_timed = false;
            // Its deadline after the call's start, ahead of its dispatch (D15).
            session->m_struct_pool[i]->m_deadline_after_call = deadline_after_call;
            // Stamp the generation this dispatch belongs to, so a wait-free reset that
            // bumps the generation afterwards can identify and discard it (see
            // reset_session / collect_next generation guard). Stamped ahead of the
            // chunk's pre_process, on this thread: the processor runner reads it there to tell
            // the first chunk of a new stream, its reset boundary (capi/processor.h).
            session->m_struct_pool[i]->m_dispatch_generation =
                session->m_generation.load(std::memory_order::relaxed);
            // The state epoch beside it: a new one when this chunk runs another variant than
            // the chunk formed before it and the contract starts a variant fresh (its State
            // pairs and its engine start over ahead of this chunk's inference). No chunk
            // becomes stale by it: what is in flight is delivered. The variant is the stamped
            // plan's, from the chunk's copy.
            session->m_struct_pool[i]->m_state_epoch =
                session->stamp_state_epoch(session->m_struct_pool[i]->m_variant);
            // Its continuity (D32): its index in the stream and a break ahead of it.
            session->m_struct_pool[i]->m_sequence = stream.m_chunk_sequence++;
            session->m_struct_pool[i]->m_discontinuity =
                std::exchange(stream.m_discontinuity, false);
            const anira_status formed =
                session->m_processor.pre_process(*session->m_struct_pool[i]);
            // A reset inside the pre_process (a processor that calls anira_handler_reset, on this
            // thread) started the stream over and cleared its time stamps: the chunk is the
            // stream's before it, stale, and takes no position in the new one.
            const bool reset_inside = session->m_struct_pool[i]->m_dispatch_generation !=
                                      session->m_generation.load(std::memory_order::relaxed);
            if (!reset_inside) {
                stream.m_time_stamps.insert(stream.m_time_stamps.begin(), stream.m_next_time_stamp);
                session->m_struct_pool[i]->m_time_stamp = stream.m_next_time_stamp;
            }
            if (reset_inside || formed != ANIRA_OK) {
                // A stale chunk completes as zeros at once, unrun, and the next call's reclaim
                // frees its struct (reclaim_stale_structs), as a chunk a reset makes stale inside
                // its batch does. A processor's pre_process that failed (the chain recorded it and
                // kept the input rings aligned) left no model input for this chunk: it keeps its
                // struct and timestamp and completes as zeros at its stream position without
                // being pushed, the path a ring without room takes, so exactly one chunk was
                // consumed and exactly one (silent) chunk will be produced. Its zeros are a break
                // ahead of the next chunk (D32).
                if (formed != ANIRA_OK && !reset_inside) { stream.m_discontinuity = true; }
                session->complete_with_zeros(session->m_struct_pool[i]);
            } else if (session->on_driver_thread()) {
                // A session on the driver thread (inline or hybrid execution): the chunk stays
                // this thread's, which runs it behind the call's formation loop (run_batch), or
                // under hybrid execution shares it through an offer that names this formation
                // (its claim sequence). Ahead of the push below: such a session's chunks are never
                // on the run list as chunks to run, a stateful model's least of all, whose
                // inferences run one at a time, in order, on the session's own executor.
                session->m_struct_pool[i]->m_completion.form_unclaimed(stream.m_claim_sequence++);
            } else {
                // Worker execution: on the session's ring of the run list, in the order formed
                // (a stateful session's chunks run one at a time from there, in that order).
                push_chunk(session,
                           session->m_struct_pool[i],
                           call_start_ns(call_start) + deadline_after_call.count(),
                           units);
            }
            if (stream.m_next_time_stamp >= UINT16_MAX) {
                stream.m_next_time_stamp = 0;
            } else {
                stream.m_next_time_stamp++;
            }
            return session->m_struct_pool[i].get();
        }
    }
    return nullptr;
}

bool Core::push_chunk(const std::shared_ptr<SessionElement>& session,
                      const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk,
                      int64_t deadline_ns,
                      uint32_t& units) noexcept {
    // The model whose shared instance the chunk's plan claims, read on this thread, which stamped
    // the chunk (its slot is the chunk's): an inference thread claims one before it takes the
    // chunk. None for a session whose chunks run on its own executor.
    const SessionElement::PlanSlot* const slot = chunk->m_slot;
    engine::Loaded* const model = !session->inference_threads_run_own_executor() && slot != nullptr
                                      ? slot->shared_model()
                                      : nullptr;
    scheduler::Actor& actor = session->m_actor;
    if (!actor.push(scheduler::ChunkRef{.m_entry = chunk->m_entry,
                                        .m_model = model,
                                        .m_deadline_ns = deadline_ns})) {
        // The ring holds the struct pool, so a chunk finds room on it: a refusal is anira's own
        // bug. The chunk keeps its struct and timestamp and completes as zeros at its stream
        // position, so the output stays time-aligned: exactly one chunk was consumed and exactly
        // one (silent) chunk will be produced. A dropped hop: the handler's rt_error says
        // ANIRA_ERROR_CAPACITY, as for a hop with no free struct.
        static_cast<void>(session->m_rt->record_drop());
        ANIRA_LOG_RT_ERROR_ONCE(RtSite::RingFull,
                                log_group::k_core,
                                "A chunk found no room on its session's ring of the run list! "
                                "Dropping the inference and zero-filling its output.");
        // A break ahead of the next chunk (D32), as hops dropped under overload are (a stream's
        // chunk; a warm-up's runs on no stream).
        if (!chunk->m_timed && session->has_hard_stream()) {
            session->hard_stream().m_discontinuity = true;
        }
        session->complete_with_zeros(chunk);
        return false;
    }
    // Behind the push (sequentially consistent, Actor::push), this push's own look whether the
    // chunk may start now, and its unit (scheduler::RunLists::post_for_chunk): a thread that lets
    // the session go or gives an instance back after this look sees the chunk in its own look and
    // posts for it, and a pick that took the chunk ahead of the look owes for what else may start
    // (scheduler::RunList.h).
    if (existing_state().m_lists.post_for_chunk(actor, model)) { ++units; }
    return true;
}

bool Core::push_job(SessionElement& session,
                    const scheduler::ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    return session.m_actor.push_shared(ref);
}

void Core::post_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING {
    // Behind the push (sequentially consistent, Actor::push_shared), its unit, whether the job
    // may start now or not (RunLists::post_for_job).
    existing_state().m_lists.post_for_job(session);
    scheduler::InferenceThread::notify_work();
}

namespace {

/// What withdraw_jobs() asks of each job on the ring (Actor::withdraw): its table and the plans
/// whose jobs leave.
struct RemovedPlans {
    scheduler::JobTable* m_table = nullptr;
    std::span<const std::shared_ptr<SessionElement::PlanSlot>> m_plans;
};

/// Whether the job `ref` names counts on one of the removed plans: then every window of it that
/// no pick claimed is cut, and its reference leaves the ring (a job of several windows partly
/// claimed included: its reference stays at the head until a pick claims its last window, which
/// now none does). A job with no window in flight ends here (CANCELLED, the removal's error unless
/// a cause of its own came first, its count given back, no wake); one with a window in flight ends
/// behind the last of them, on its inference thread, its wake there (JobTable::end_unclaimed).
bool withdraw_removed(void* context, const scheduler::ChunkRef& ref) noexcept {
    const RemovedPlans& removed = *static_cast<const RemovedPlans*>(context);
    // A warm-up's reference names no ticket's slot (JobTable::k_warm_up_slot): it stays, and its
    // pass waits for it (a removal and a pass are never on one handler at once).
    if (!ref.job() || ref.m_entry == scheduler::JobTable::k_warm_up_slot) { return false; }
    const SessionElement::PlanSlot* const plan =
        removed.m_table->pending_plan(ref.m_entry, ref.generation());
    if (plan == nullptr ||
        std::ranges::none_of(removed.m_plans,
                             [plan](const std::shared_ptr<SessionElement::PlanSlot>& slot) {
                                 return slot.get() == plan;
                             })) {
        return false;
    }
    removed.m_table->end_unclaimed(ref.m_entry,
                                   ref.generation(),
                                   scheduler::JobError::Removed,
                                   ref.several_windows());
    return true;
}

}  // namespace

uint32_t Core::withdraw_jobs(
    SessionElement& session,
    std::span<const std::shared_ptr<SessionElement::PlanSlot>> plans) noexcept {
    RemovedPlans removed{.m_table = &session.jobs(), .m_plans = plans};
    const uint32_t taken =
        existing_state().m_lists.withdraw_jobs(session, &withdraw_removed, &removed);
    scheduler::InferenceThread::notify_work();
    return taken;
}

void Core::post_process(
    const std::shared_ptr<SessionElement>& session,
    const std::shared_ptr<SessionElement::ThreadSafeStruct>& thread_safe_struct) {
    // Every chunk reaches its post_process, whatever it returns: the processor runner records a
    // failure and keeps the output rings aligned. The silence of the hops dropped behind it is
    // owed next, ahead of every later chunk (HardStream::owe_fills).
    static_cast<void>(session->m_processor.post_process(*thread_safe_struct));
    session->hard_stream().m_pending_fills += thread_safe_struct->m_fills_after;
    thread_safe_struct->m_fills_after = 0;
    // The DONE is taken with the chunk: a free struct's word reads neither bit, the next chunk
    // formed in it starts from there, and a collection never mistakes a free struct for a done
    // one. Its completer is past its last access of the word.
    thread_safe_struct->m_completion.reset();
    thread_safe_struct->m_free.store(true, std::memory_order::release);
}

namespace {

/// A failed inference: the chunk delivers zeros at its stream position (Core::run_inference).
void fail_as_zeros(SessionElement::ThreadSafeStruct& chunk) noexcept {
    chunk.zero_outputs();
    chunk.m_completed_as_zeros = true;
}

/// An inference that threw (a hook or an engine): zeros, ENGINE on the session's latch, and the
/// log record of `what` on the latch's first occurrence since its re-arm.
void fail_on_throw(const SessionElement& session,
                   SessionElement::ThreadSafeStruct& chunk,
                   const char* what) noexcept {
    fail_as_zeros(chunk);
    if (session.m_rt->record(ANIRA_ERROR_ENGINE)) {
        ANIRA_LOG_RT_ERROR(log_group::k_scheduler,
                           "inference failed in session %d: %s; delivering zeros",
                           session.m_session_id,
                           what);
    }
}

}  // namespace

InferenceOutcome Core::run_inference(SessionElement& session,
                                     SessionElement::ThreadSafeStruct& chunk,
                                     SessionElement::PlanSlot* slot,
                                     uint32_t instance,
                                     engine::StopSignal stop) noexcept {
    // The plan the chunk was submitted under (the index stamped in pre_process, and the slot
    // stamped with it), never the session's atomic or its table: the hooks and the engine call
    // below agree with each other and with the chunk's pre_process and post_process, whatever
    // select_plan() does meanwhile.
    const uint32_t plan = chunk.m_plan;
    // A before or after hook, or an engine, that throws must not unwind the caller: the failed
    // inference delivers zeros, the caller publishes the done signal exactly as on success, and
    // the failure is ENGINE on the session's latch, logged on its first occurrence since the
    // latch's re-arm.
    // A timed chunk's time on this thread, from the first hook to the last (the declared state's
    // feed and capture, the processor's hooks, the engine call): what a prepare's warm-up pass
    // reads and the latency model calls the inference time. The wait for an instance lies before
    // it and is not in it. Only a warm-up pass's chunk is timed: nothing reads a stream chunk's
    // times, so a stream's inference reads no clock.
    const bool timed = chunk.m_timed;
    const std::chrono::steady_clock::time_point started =
        timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    InferenceOutcome outcome;
    try {
        // The processor runner feeds the declared state inside before_inference, ahead of the
        // processor's own hook, and captures it inside after_inference, behind the processor's
        // hook (capi/processor.h): the session knows nothing of it. A failed hook (it recorded
        // itself) skips the rest, and the chunk delivers zeros.
        anira_status status = session.m_processor.before_inference(chunk);
        outcome.m_phase = ANIRA_PHASE_BEFORE_INFERENCE;
        if (status == ANIRA_OK) {
            const anira_status engine = call_engine(session, slot, chunk, instance, stop);
            outcome.m_phase = ANIRA_PHASE_INFERENCE;
            if (engine == ANIRA_OK) {
                status = session.m_processor.after_inference(chunk);
                outcome.m_phase = ANIRA_PHASE_AFTER_INFERENCE;
            } else {
                // The engine failed the chunk: zeros at its stream position (below), no
                // after_inference (the rule of a failed hook), ENGINE on the latch with the
                // status the adapter returned. A claim loop an inference thread told to stop gave
                // up (k_unclaimed) fails the same way (ANIRA_ERROR_INVALID_STATE, no engine
                // call); the log says so, since no engine ran.
                status = engine;
                if (engine == ANIRA_ERROR_INVALID_STATE && stop.stopping()) {
                    if (session.m_rt->record(ANIRA_ERROR_ENGINE)) {
                        ANIRA_LOG_RT_ERROR(log_group::k_scheduler,
                                           "%s failed in session %d: the inference thread was "
                                           "stopped before an instance of plan %u was free; "
                                           "delivering zeros",
                                           capi::phase_word(ANIRA_PHASE_INFERENCE),
                                           session.m_session_id,
                                           plan);
                    }
                } else if (session.m_rt->record(ANIRA_ERROR_ENGINE)) {
                    ANIRA_LOG_RT_ERROR(log_group::k_scheduler,
                                       "%s failed in session %d: the engine of plan %u "
                                       "returned %d (%s); delivering zeros",
                                       capi::phase_word(ANIRA_PHASE_INFERENCE),
                                       session.m_session_id,
                                       plan,
                                       static_cast<int>(engine),
                                       anira_status_string(engine));
                }
            }
        }
        // A failed hook or engine call: the chunk delivers zeros.
        if (status != ANIRA_OK) { fail_as_zeros(chunk); }
        outcome.m_status = status;
    } catch (const std::exception& e) {
        fail_on_throw(session, chunk, e.what());
        outcome =
            InferenceOutcome{.m_status = ANIRA_ERROR_ENGINE, .m_phase = ANIRA_PHASE_INFERENCE};
    } catch (...) {
        fail_on_throw(session, chunk, "non-std exception");
        outcome =
            InferenceOutcome{.m_status = ANIRA_ERROR_ENGINE, .m_phase = ANIRA_PHASE_INFERENCE};
    }
    if (timed) {
        chunk.m_inference_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - started)
                                   .count();
    }
    if (outcome.m_status == ANIRA_OK) { outcome.m_phase = ANIRA_PHASE_INFERENCE; }
    return outcome;
}

anira_status Core::call_engine(const SessionElement& session,
                               SessionElement::PlanSlot* plan_slot,
                               SessionElement::ThreadSafeStruct& chunk,
                               uint32_t instance,
                               engine::StopSignal stop) noexcept {
    // One stamp, one plan: exactly one plan's prepared handle runs per call, the one of the
    // slot the chunk was stamped with. Neither the session's atomic nor its table is read here
    // (the atomic used to be re-read per engine block, so a switch landing between two reads
    // ran two engines for one chunk, or none). A stamp always has a slot; the check keeps a
    // defect (an index the table did not have) from running on no plan.
    if (plan_slot == nullptr) { return ANIRA_ERROR_INTERNAL; }
    SessionElement::PlanSlot& slot = *plan_slot;

    // The engine context of the chunk, on this stack for the duration of the call: the
    // struct's descriptor arrays in slot order (State tensors included), the chunk's entry,
    // its ticket (an Async job's; none under the Hard contract), its continuity (D32: its index
    // in its stream, a break ahead of it as the one call flag anira sets here); the prepared
    // handle writes the loaded pointer, the claimed slot and the own-executor bit into its own
    // copy.
    anira_engine_ctx ctx{};
    ctx.instance = 0;
    ctx.entry = chunk.m_entry;
    ctx.num_inputs = static_cast<uint32_t>(chunk.m_input_tensors.size());
    ctx.num_outputs = static_cast<uint32_t>(chunk.m_output_tensors.size());
    ctx.ticket = chunk.m_ticket;
    // The chunk's continuity (D32): its index in its stream, a break ahead of it.
    ctx.sequence = chunk.m_sequence;
    ctx.flags = chunk.m_discontinuity ? ANIRA_ENGINE_CALL_DISCONTINUITY : 0U;
    ctx.inputs = chunk.m_input_tensors.data();
    ctx.outputs = chunk.m_output_tensors.data();

    // A plan without a prepared handle (a registered engine's whose handler never prepared it)
    // is anira's own bug: the chunk fails.
    if (slot.m_prepared == nullptr) { return ANIRA_ERROR_INTERNAL; }
    // The caller names the executor, never the prepared handle. k_own: the session's own
    // executor, which belongs to the caller that passes k_own (the inference thread that holds a
    // session whose chunks run one at a time, the run list's hold making it the one; the driver
    // thread of a session that runs
    // its inferences there). A session without an own executor refuses it in run_own
    // (ANIRA_ERROR_INTERNAL, no engine call).
    if (instance == k_own) {
        // The plan's reset boundary, for a stateful session alone (its inferences run one at a
        // time and in order, so the stamp is this caller's): the chunk's dispatch stamp against
        // the one this plan's engine last ran under; a difference is the plan's first inference
        // of a new stream, and the stamp is adopted. Per plan: after a reset every plan is reset
        // at its own first inference, so a plan switched to later starts its stream clean too.
        // The chunk's stamp, never the session's atomic: a reset that lands between the stale
        // check and this read belongs to the next chunk. The chunk's state epoch is compared
        // beside it: a new one is the plan's first inference behind a switch to another variant
        // under ANIRA_VARIANT_STATE_FRESH, and its engine starts over as the declared state does
        // (capi::ProcessorRunner::bind_state). Only a call that goes to run_own adopts it, behind
        // the refusals above; run_own's own refusal of a session without an own executor comes
        // after it, a bug that fails every chunk of the session, and the body leaves that one
        // check to run_own.
        bool reset_first = false;
        if (session.stateful() && (chunk.m_dispatch_generation != slot.m_engine_generation ||
                                   chunk.m_state_epoch != slot.m_engine_state_epoch)) {
            slot.m_engine_generation = chunk.m_dispatch_generation;
            slot.m_engine_state_epoch = chunk.m_state_epoch;
            reset_first = true;
        }
        // An engine that does not promise real-time safety (a forced inline handler's, which its
        // prepare warns about) runs its reset and process outside RealtimeSanitizer's scope:
        // what it does there is its own, and everything of anira around the call stays checked.
        // On an inference thread nothing is in the scope to begin with.
        std::optional<detail::RtsanExempt> exempt;
        if (!slot.m_realtime_safe) { exempt.emplace(); }
        return slot.m_prepared->run_own(ctx, reset_first);
    }
    // k_unclaimed: the claim loop on the shared slots, never an own executor the handle has
    // beside them. The stop signal is for that loop: a thread told to stop gives up waiting for
    // a free instance instead of holding up the join of its pool.
    if (instance == k_unclaimed) { return slot.m_prepared->run_shared(ctx, stop); }
    // A shared call on the instance the inference thread claimed before it took the chunk
    // (scheduler::RunList::take).
    return slot.m_prepared->run_claimed(ctx, instance);
}

WarmupFigure Core::warm_up_plan(const std::shared_ptr<SessionElement>& session, uint32_t plan) {
    if (plan >= session->m_plans.size() || session->m_plans[plan] == nullptr) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "the warm-up was asked for plan " + std::to_string(plan) +
                              ", which the session does not have");
    }
    // The pass's jobs are ordinary jobs: some thread must be inside its loop to take them. A
    // group's threads are once prepare_session() started them (natively it waits for that); a
    // context without threads of its own has only its host's threads. A session on the driver
    // thread runs its pass on this thread (warm_up_inference) and needs none.
    if (!session->on_driver_thread() && scheduler::InferenceThread::get_num_loop_active() == 0) {
#ifdef __EMSCRIPTEN__
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          "a warm-up needs a running inference thread, and no Worker of the "
                          "context's thread groups has started yet: await context.ready() before a "
                          "prepare that warms up (or set the warmup to ANIRA_WARMUP_NONE with an "
                          "explicit budget)");
#else
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          "a warm-up needs a running inference thread, and none is inside its "
                          "loop: a context whose thread group that runs REALTIME work (the "
                          "realtime threads, or the normal threads under a realtime "
                          "ANIRA_THREADS_SHARED) has no threads of its own needs a host thread "
                          "that serves REALTIME work (ANIRA_THREAD_REALTIME, or "
                          "ANIRA_THREAD_NORMAL under a realtime ANIRA_THREADS_SHARED) in "
                          "anira_inference_thread_run_loop before a prepare that warms up (or set "
                          "the warmup to ANIRA_WARMUP_NONE with an "
                          "explicit budget)");
#endif
    }
    // The window lengths (D34): the largest a call runs first, which primes an engine's memory for
    // the largest (D33); where the calls vary in length the smallest legal one and the legal one
    // nearest their middle behind it. Each is the anchor's window at its anchor hop, the unit the
    // estimate and the plan row count in.
    const capi::CallAnchorHops& calls = session->hard_stream().m_call_hops;
    const capi::Derived& derived = session->m_derived;
    const auto point_at = [&derived](int64_t anchor_hop, const WarmupFigure& pass) {
        return MeasuredPoint{.m_window = capi::anchor_window_at(derived, anchor_hop),
                             .m_ms = pass.m_measured_ms};
    };
    WarmupFigure figure = warm_up_pass(session, plan, calls.m_largest);
    figure.m_points.m_high = point_at(calls.m_largest, figure);
    figure.m_points.m_low = figure.m_points.m_high;
    if (!calls.varies()) { return figure; }
    // Every further pass adds its inferences to the figure's, and a pass that did not settle makes
    // the figure's outcome CAPPED; the times stay the largest window's.
    const auto add_pass = [&figure](const WarmupFigure& pass) {
        figure.m_iterations += pass.m_iterations;
        if (pass.m_outcome == ANIRA_WARMUP_OUTCOME_CAPPED) {
            figure.m_outcome = ANIRA_WARMUP_OUTCOME_CAPPED;
        }
    };
    const WarmupFigure smallest = warm_up_pass(session, plan, calls.m_smallest);
    add_pass(smallest);
    figure.m_points.m_low = point_at(calls.m_smallest, smallest);
    if (const int64_t middle = calls.middle_hop(); middle != 0) {
        const WarmupFigure between = warm_up_pass(session, plan, middle);
        add_pass(between);
        figure.m_points.m_mid = point_at(middle, between);
    }
    return figure;
}

WarmupFigure Core::warm_up_pass(const std::shared_ptr<SessionElement>& session,
                                uint32_t plan,
                                int64_t anchor_hop) {
    const capi::HardContract& hard = session->hard_stream().m_contract;
    WarmupEstimator estimator(hard.m_warmup, hard.m_warmup_iterations, clock_step_ns());
    while (!estimator.done()) { estimator.add(warm_up_inference(session, plan, anchor_hop)); }
    return estimator.figure();
}

InferenceTimes Core::warm_up_inference(const std::shared_ptr<SessionElement>& session,
                                       uint32_t plan,
                                       int64_t anchor_hop) {
    std::shared_ptr<SessionElement::ThreadSafeStruct> chunk;
    for (const std::shared_ptr<SessionElement::ThreadSafeStruct>& candidate :
         session->m_struct_pool) {
        if (candidate->m_free.exchange(false)) {
            chunk = candidate;
            break;
        }
    }
    // The pass runs one job at a time on a session no stream drives: every struct is free.
    if (chunk == nullptr) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "the warm-up of plan " + std::to_string(plan) +
                              " found no free struct in the session's pool");
    }
    // The stamps pre_process() gives a chunk, without its pre_process and its time stamp: the
    // chunk is no position of the stream. Its window is the pass's length (warm_up_plan).
    session->shape_chunk(*chunk, anchor_hop);
    session->stamp_plan(*chunk, plan);
    chunk->m_completed_as_zeros = false;
    chunk->m_undeliverable.store(false, std::memory_order::relaxed);
    chunk->m_fills_after = 0;
    // No call collects it: due at once, as a chunk its own call needs.
    chunk->m_deadline_after_call = std::chrono::nanoseconds{0};
    // The pass's chunk is the one that is timed (run_inference). The three times the job writes
    // (a hook the processor does not fill writes none, and a job that fails ahead of its
    // after_inference leaves that one as it was).
    chunk->m_timed = true;
    // It runs on no stream: no index, no break (D32).
    chunk->m_sequence = 0;
    chunk->m_discontinuity = false;
    chunk->m_inference_ns = 0;
    chunk->m_before_inference_ns = 0;
    chunk->m_after_inference_ns = 0;
    chunk->m_dispatch_generation = session->m_generation.load(std::memory_order::relaxed);
    // The pass is no stream: its chunks carry the epoch as it stands and open none, whatever
    // variants its plans run (the prepare that runs it starts the state over behind it).
    chunk->m_state_epoch = session->m_state_epoch;
    if (session->on_driver_thread()) {
        // A session on the driver thread (inline execution): the pass runs its inference on this
        // thread, on the session's own executor, as the batch runner runs a stream's chunk
        // (run_batch: the hooks, the declared state's feed and capture, the engine call), timed
        // here. Its figure stands in for the driver thread's, which no pass can measure. No
        // inference thread takes part, and the chunk is done when the wait below looks at it.
        run_on_own_executor(session, *chunk);
    } else {
        // On the session's ring of the run list, due at once: this thread is the ring's one
        // producer while the session is prepared (its driver thread calls nothing meanwhile).
        uint32_t units = 0;
        const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count();
        push_chunk(session, chunk, now_ns, units);
        wake_for(units);
    }
    // Its done signal, which every path of the chunk publishes exactly once (a drop at the push
    // completes it as zeros on this thread; a driver-thread session's run above completes it
    // here too), waited for in slices of k_warm_up_slice.
    const auto deadline = std::chrono::steady_clock::now() + k_warm_up_timeout;
    while (true) {
        const WaitOutcome outcome = wait_for_chunk(
            session,
            *chunk,
            std::min<Deadline>(deadline, std::chrono::steady_clock::now() + k_warm_up_slice));
        if (outcome == WaitOutcome::Done) { break; }
        // The chunk stays the session's: its release quiesces it.
        if (outcome == WaitOutcome::NoThread) {
            throw StatusError(ANIRA_ERROR_INVALID_STATE,
                              "the warm-up inference of plan " + std::to_string(plan) +
                                  " lost its inference threads: none is inside its loop");
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw StatusError(ANIRA_ERROR_INVALID_STATE,
                              "the warm-up inference of plan " + std::to_string(plan) +
                                  " did not complete within " +
                                  std::to_string(k_warm_up_timeout.count()) + " s");
        }
    }
    const bool failed = chunk->m_completed_as_zeros;
    const InferenceTimes times{.m_inference_ns = chunk->m_inference_ns,
                               .m_before_inference_ns = chunk->m_before_inference_ns,
                               .m_after_inference_ns = chunk->m_after_inference_ns};
    chunk->m_completed_as_zeros = false;
    chunk->m_completion.reset();
    chunk->m_free.store(true, std::memory_order::release);
    if (failed) {
        throw StatusError(ANIRA_ERROR_ENGINE,
                          "the warm-up inference of plan " + std::to_string(plan) +
                              " failed; the log record of the inference says why");
    }
    return times;
}

namespace {

/// Whether a thread inside its loop will take work of `work_class` (ANIRA_THREAD_REALTIME or
/// ANIRA_THREAD_NORMAL), by the route its units take now (RunLists::route): REALTIME units, and
/// NORMAL ones while they ride there (normal_on_realtime()), on the REALTIME semaphore, whose
/// threads in their loops take them; NORMAL units otherwise on the NORMAL semaphore, whose
/// threads (those that take NORMAL work alone) in their loops take them. Loop counts alone: on
/// WebAssembly a Worker that started but has not entered its loop cannot enter it while this
/// thread, the page's main thread, waits.
bool loop_serves(scheduler::RunLists& lists, uint32_t work_class) noexcept {
    if (work_class == ANIRA_THREAD_REALTIME || lists.normal_on_realtime()) {
        return scheduler::InferenceThread::get_num_loop_active() > 0;
    }
    return scheduler::InferenceThread::get_num_normal_only_loops() > 0;
}

}  // namespace

WarmupFigure Core::warm_up_job_plan(const std::shared_ptr<SessionElement>& session, uint32_t plan) {
    if (plan >= session->m_plans.size() || session->m_plans[plan] == nullptr) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "the warm-up was asked for plan " + std::to_string(plan) +
                              ", which the session does not have");
    }
    // The pass's inferences are taken as jobs are: some thread that serves the session's class
    // must be inside its loop.
    if (!loop_serves(existing_state().m_lists, session->m_work_class)) {
        const char* const group = session->m_work_class == ANIRA_THREAD_REALTIME
                                      ? "REALTIME work (ANIRA_THREAD_REALTIME)"
                                      : "NORMAL work (ANIRA_THREAD_NORMAL)";
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          std::string("an Async contract with a deadline warms its plans up, which "
                                      "needs a running inference thread, and none is inside its "
                                      "loop: a context whose thread group that runs the handler's "
                                      "class has no threads of its own needs a host thread that "
                                      "serves ") +
                              group +
                              " in anira_inference_thread_run_loop before the prepare or the add");
    }
    // UNTIL_STABLE (D17: the Async contract has no warm-up setting), one window length.
    WarmupEstimator estimator(ANIRA_WARMUP_UNTIL_STABLE, 0, clock_step_ns());
    while (!estimator.done()) { estimator.add(warm_up_job(session, plan)); }
    WarmupFigure figure = estimator.figure();
    // The figure's points: the anchor's one window at both ends (none without an anchor).
    const scheduler::JobForm& form = session->jobs().form();
    if (form.m_anchor.has_value()) {
        figure.m_points.m_high = MeasuredPoint{.m_window = form.anchor_slot().m_window_max,
                                               .m_ms = figure.m_measured_ms};
        figure.m_points.m_low = figure.m_points.m_high;
    }
    return figure;
}

InferenceTimes Core::warm_up_job(const std::shared_ptr<SessionElement>& session, uint32_t plan) {
    scheduler::JobTable& jobs = session->jobs();
    SessionElement::PlanSlot* const slot = session->m_plans[plan].get();
    jobs.arm_warm_up(plan, slot);
    // Due at once, as a job submitted now: its deadline orders it under REALTIME alone.
    constexpr double k_ns_per_ms = 1.0e6;
    const int64_t order_ns = jobs.form().m_deadline_orders
                                 ? static_cast<int64_t>(anira_now_ms() * k_ns_per_ms)
                                 : INT64_MAX;
    const scheduler::ChunkRef ref{
        .m_entry = scheduler::JobTable::k_warm_up_slot,
        .m_offer = scheduler::ChunkRef::k_job,
        .m_model = session->inference_threads_run_own_executor() ? nullptr : slot->shared_model(),
        .m_deadline_ns = order_ns};
    // The ring holds twice the table and no job is on it during the prepare: room is anira's own.
    if (!push_job(*session, ref)) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "the warm-up of plan " + std::to_string(plan) +
                              " found no room on the session's ring of the run list");
    }
    // Its unit behind the push, as a submit posts its job's behind its lease.
    post_job(*session);
    // No time limit (Hard's k_warm_up_timeout is not this pass's): an Async inference may take
    // minutes, and the reference may queue behind other handlers' jobs; the prepare never fails
    // for slowness. Only threads lost while it waits end the wait.
    detail::Backoff backoff;
    while (!jobs.warm_up_ended()) {
        // A thread that took the reference holds the session's count of inferences in flight from
        // its pick (ahead of the ring's pop) to the end of its run, and nothing else of the session
        // runs during its prepare: a taken reference runs to its end there, whatever the route
        // does meanwhile. One that no thread took needs a thread inside its loop that would take
        // it; else it stays the session's, and its quiesce pops it unrun. The loop's look first,
        // the count behind it, the end last (a run that ended between gives its count back behind
        // its end).
        if (!loop_serves(existing_state().m_lists, session->m_work_class) &&
            session->m_active_inferences->load(std::memory_order::seq_cst) == 0 &&
            !jobs.warm_up_ended()) {
            throw StatusError(ANIRA_ERROR_INVALID_STATE,
                              "the warm-up inference of plan " + std::to_string(plan) +
                                  " lost its inference threads: none that serves the handler's "
                                  "class is inside its loop");
        }
        backoff.pause();
    }
    if (jobs.warm_up_failed()) {
        throw StatusError(ANIRA_ERROR_ENGINE,
                          "the warm-up inference of plan " + std::to_string(plan) +
                              " failed; the log record of the inference says why");
    }
    return jobs.warm_up_times();
}

namespace {

/// Whether two weak pointers name the same object (or both none), by owner: an expired one
/// still answers for the object it named.
bool same_owner(const std::weak_ptr<const void>& a, const std::weak_ptr<const void>& b) noexcept {
    return !a.owner_before(b) && !b.owner_before(a);
}

bool same_key(const FigureKey& a, const FigureKey& b) {
    return a.m_engine_id == b.m_engine_id && a.m_by_registration == b.m_by_registration &&
           a.m_bytes_hash == b.m_bytes_hash &&
           a.m_hooks_by_registration == b.m_hooks_by_registration && a.m_hook_id == b.m_hook_id &&
           same_owner(a.m_carrier, b.m_carrier) && same_owner(a.m_hook_owner, b.m_hook_owner) &&
           a.m_model == b.m_model;
}

/// Whether a key names an object that died (its figure can never be asked for again).
bool dead_key(const FigureKey& key) noexcept {
    return (key.m_by_registration && key.m_carrier.expired()) ||
           (key.m_hooks_by_registration && key.m_hook_owner.expired());
}

/// Whether a figure answers a warm-up: UNTIL_STABLE asks for one UNTIL_STABLE measured, FIXED n
/// for one of UNTIL_STABLE or of FIXED m >= n (each pass of the figure ran m, whatever their sum).
bool answers(const ModelFigure& figure, anira_warmup_mode mode, uint32_t iterations) {
    if (figure.m_mode == ANIRA_WARMUP_UNTIL_STABLE) { return true; }
    return mode == ANIRA_WARMUP_FIXED && figure.m_fixed_iterations >= iterations;
}

}  // namespace

std::optional<ModelFigure> Core::find_figure(const FigureKey& key,
                                             anira_warmup_mode mode,
                                             uint32_t iterations) {
    State& state = get_state();
    const std::scoped_lock<std::mutex> lock(state.m_figures_mutex);
    for (const State::FigureEntry& entry : state.m_figures) {
        if (!same_key(entry.m_key, key)) { continue; }
        if (entry.m_figure.has_value() && answers(*entry.m_figure, mode, iterations)) {
            return entry.m_figure;
        }
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<ModelFigure> Core::claim_figure(const FigureKey& key,
                                              anira_warmup_mode mode,
                                              uint32_t iterations) {
    State& state = get_state();
    std::unique_lock<std::mutex> lock(state.m_figures_mutex);
    std::erase_if(state.m_figures, [](const State::FigureEntry& entry) {
        return !entry.m_measuring && dead_key(entry.m_key);
    });
    const auto find = [&state, &key] {
        return std::ranges::find_if(state.m_figures, [&key](const State::FigureEntry& entry) {
            return same_key(entry.m_key, key);
        });
    };
    auto entry = find();
    while (entry != state.m_figures.end() && entry->m_measuring) {
        state.m_figures_changed.wait(lock);
        entry = find();
    }
    if (entry == state.m_figures.end()) {
        state.m_figures.push_back(
            State::FigureEntry{.m_key = key, .m_figure = {}, .m_measuring = true});
        return std::nullopt;
    }
    if (entry->m_figure.has_value() && answers(*entry->m_figure, mode, iterations)) {
        return entry->m_figure;
    }
    entry->m_measuring = true;
    return std::nullopt;
}

void Core::publish_figure(const FigureKey& key, const ModelFigure& figure) {
    State& state = get_state();
    {
        const std::scoped_lock<std::mutex> lock(state.m_figures_mutex);
        for (State::FigureEntry& entry : state.m_figures) {
            if (!same_key(entry.m_key, key)) { continue; }
            entry.m_figure = figure;
            entry.m_measuring = false;
            break;
        }
    }
    state.m_figures_changed.notify_all();
}

void Core::abandon_figure(const FigureKey& key) {
    State& state = get_state();
    {
        const std::scoped_lock<std::mutex> lock(state.m_figures_mutex);
        for (State::FigureEntry& entry : state.m_figures) {
            if (!same_key(entry.m_key, key)) { continue; }
            entry.m_measuring = false;
            break;
        }
        std::erase_if(state.m_figures, [](const State::FigureEntry& entry) {
            return !entry.m_measuring && !entry.m_figure.has_value();
        });
    }
    state.m_figures_changed.notify_all();
}

void Core::start_groups_locked(State& state) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
    // Before a thread can run an inference, so the unload hook can tell an exit (see there).
    if (any_group_threads(state.m_groups)) { watch_process_exit(); }
#endif
    // The threads this call starts, per group, for the Info record of what they got.
    std::array<std::vector<const scheduler::InferenceThread*>, 2> starting;
    for (const scheduler::ThreadGroup group :
         {scheduler::ThreadGroup::Realtime, scheduler::ThreadGroup::Normal}) {
        for (const std::unique_ptr<scheduler::InferenceThread>& thread :
             state.m_groups.at(index_of(group))) {
            if (!thread->is_running()) { starting.at(index_of(group)).push_back(thread.get()); }
        }
    }
    for (const GroupThreads& group : state.m_groups) {
        for (const std::unique_ptr<scheduler::InferenceThread>& thread : group) {
            // A start without the memory for its thread throws (WebAssembly: the Worker's
            // region, ANIRA_ERROR_OUT_OF_MEMORY).
            if (!thread->is_running() && !thread->start()) {
                // Waiting for is_running() below would never return: say it instead.
                throw std::runtime_error(
                    "anira: the operating system (or the browser) refused to create an "
                    "inference thread of a thread group");
            }
            // Natively start() returns once the thread is inside run_loop() (the _wait twins,
            // the waits for a chunk (wait_for_chunk) and a prepare's warm-up pass read the loop
            // count, and a session that prepare hands back must find its group able to signal a
            // completion from the first call on). On WebAssembly the Worker enters its loop
            // asynchronously, after the main instance returns.
            while (!thread->is_running()) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            // Counted in the lists once it runs (InferenceThread::enter_lists, once): the
            // reserve's limit and the route of NORMAL units count the threads that run, and what
            // the count owes reaches the thread's semaphore. A start that failed above leaves it
            // uncounted.
            thread->enter_lists();
        }
    }
    // The counts changed (a start counts its threads in, on WebAssembly a context's registration
    // too): the reserve's Warning re-read, as at every change of them.
    reread_reserve_warning_locked(state);
#ifndef __EMSCRIPTEN__
    for (const scheduler::ThreadGroup group :
         {scheduler::ThreadGroup::Realtime, scheduler::ThreadGroup::Normal}) {
        log_threads_granted(group,
                            starting.at(index_of(group)),
                            group == scheduler::ThreadGroup::Realtime
                                ? state.m_core_config.m_realtime_thread_policy
                                : state.m_core_config.m_normal_thread_policy);
    }
    // Once NORMAL work exists beside REALTIME work on threads of their own (both groups have
    // threads), what they got compared, once: at the start that first leaves both with threads.
    const GroupThreads& realtime = state.m_groups.at(index_of(scheduler::ThreadGroup::Realtime));
    const GroupThreads& normal = state.m_groups.at(index_of(scheduler::ThreadGroup::Normal));
    const bool first_of_a_group =
        starting.at(index_of(scheduler::ThreadGroup::Realtime)).size() == realtime.size() ||
        starting.at(index_of(scheduler::ThreadGroup::Normal)).size() == normal.size();
    if (!realtime.empty() && !normal.empty() && first_of_a_group) {
        warn_if_groups_out_of_order(*realtime.front(), *normal.front());
    }
#else
    static_cast<void>(starting);  // a Wasm Worker has no OS priority: nothing to report
#endif
}

Core::ReserveHold::ReserveHold(const anira_handler* handler) : m_handler(handler) {
    if (handler == nullptr || !has_core()) { return; }
    State& state = existing_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    state.m_hard_shares.hold(handler);  // the reserve's count of Hard inferences keeps them
}

Core::ReserveHold::~ReserveHold() {
    if (m_handler == nullptr || !has_core()) { return; }
    State& state = existing_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    // No session took the places over (the prepare built an inline session, or failed first):
    // they go back, a job the reserve held back may start, and the Warning is re-read, as at
    // every change of the counts. Nothing held (a session took them over, or there were none):
    // no change, no re-read.
    const int32_t change = state.m_hard_shares.end_hold(m_handler);
    if (change == 0) { return; }
    apply_hard_change_locked(state, change);
    reread_reserve_warning_locked(state);
}

void Core::apply_hard_change_locked(State& state, int32_t change) noexcept {
    // A place the reserve gained: an Async chunk it held back may start (RunLists::add_hard posts
    // its unit on the REALTIME semaphore), and a parked Worker looks.
    if (state.m_lists.add_hard(change) > 0) { scheduler::InferenceThread::notify_work(); }
}

namespace {

/// The handlers a reserve's Warning names, written into a buffer of its own, which no request to
/// the allocator can fail; a list too long for it ends in "...". 192 bytes a list keep the Warning,
/// both lists at their longest, within the 1024 bytes tanh-lib formats a record in, so that a long
/// list never cuts the remedy off.
class HandlerNames {
public:
    /// Adds a handler with one of its sessions.
    void add_session(const anira_handler* handler, int session) noexcept {
        Entry entry{};
        const int length = std::snprintf(entry.data(),
                                         entry.size(),
                                         "%s%p (session %d)",
                                         separator(),
                                         static_cast<const void*>(handler),
                                         session);
        append(entry, length);
    }

    /// Adds a handler whose re-prepare holds its places (Core::ReserveHold).
    void add_held(const anira_handler* handler) noexcept {
        Entry entry{};
        const int length = std::snprintf(entry.data(),
                                         entry.size(),
                                         "%s%p (re-preparing)",
                                         separator(),
                                         static_cast<const void*>(handler));
        append(entry, length);
    }

    /// The list, ", "-separated; empty for none.
    [[nodiscard]] const char* c_str() const noexcept { return m_text.data(); }

private:
    /// One entry, a handle with its session or with its re-preparing mark: at most 42 characters,
    /// the separator included.
    using Entry = std::array<char, 64>;

    const char* separator() const noexcept { return m_size == 0 ? "" : ", "; }

    void append(const Entry& entry, int length) noexcept {
        if (m_cut || length < 0) { return; }
        const size_t size = std::min(static_cast<size_t>(length), entry.size() - 1);
        // Room for the mark is always kept: an entry that would take it ends the list instead.
        if (m_size + size + k_cut.size() >= m_text.size()) {
            const std::string_view mark = m_size == 0 ? k_cut.substr(2) : k_cut;
            std::ranges::copy(mark, m_text.begin() + static_cast<ptrdiff_t>(m_size));
            m_size += mark.size();
            m_cut = true;
            return;
        }
        std::copy_n(entry.begin(), size, m_text.begin() + static_cast<ptrdiff_t>(m_size));
        m_size += size;
    }

    static constexpr std::string_view k_cut = ", ...";
    std::array<char, 192> m_text{};  ///< Zeros past m_size: the text ends there
    size_t m_size = 0;
    bool m_cut = false;
};

}  // namespace

bool Core::async_on_realtime_threads_locked(const State& state,
                                            const SessionElement& session) noexcept {
    // An Async session is one without a Hard stream, a fact of its construction, read under the
    // lock that published it (its job table comes later, unlocked: SessionElement::install_jobs).
    // It counts from its prepare on (SessionElement::m_prepared_on_threads), whose re-read of the
    // Warning then finds the reserve covering the threads it made so, and warns: the Warning is
    // that prepare's, not an earlier change's that found the session registered.
    return session.m_prepared_on_threads && !session.has_hard_stream() &&
           (session.m_work_class == ANIRA_THREAD_REALTIME || state.m_lists.normal_on_realtime());
}

bool Core::update_reserve_covers_threads_locked(State& state) noexcept {
    const scheduler::RunLists& lists = state.m_lists;
    const bool async_on_realtime_threads =
        std::ranges::any_of(state.m_sessions, [&state](const auto& session) {
            return async_on_realtime_threads_locked(state, *session);
        });
    const uint32_t threads = lists.m_reserve.threads();
    const bool covers =
        async_on_realtime_threads && threads > 0 && lists.m_reserve.hard() >= threads;
    // Made so now: the caller warns (once, until it is undone). Every change of the counts it
    // reads happens under the lifecycle lock (a session's prepare and release, a thread's count
    // in or out), and each re-reads it.
    const bool made_now = covers && !state.m_reserve_covers_threads;
    state.m_reserve_covers_threads = covers;
    return made_now;
}

void Core::reread_reserve_warning_locked(State& state) noexcept {
    if (update_reserve_covers_threads_locked(state)) { warn_reserve_covers_threads_locked(state); }
}

void Core::warn_reserve_covers_threads_locked(const State& state) noexcept {
    // The handlers (the C handles the host holds) with their sessions: the Hard ones that hold
    // the reserve, a handler whose re-prepare holds its places (ReserveHold) among them, and the
    // Async ones whose work takes the one thread anyway. The newest sessions first: a list cut
    // short keeps the session whose prepare raised the Warning, registered last unless another
    // handler's prepare registered one in between.
    HandlerNames hard;
    HandlerNames async;
    for (const std::shared_ptr<SessionElement>& session : std::views::reverse(state.m_sessions)) {
        const bool is_hard = state.m_hard_shares.share_of(session.get()) > 0;
        if (!is_hard && !async_on_realtime_threads_locked(state, *session)) { continue; }
        (is_hard ? hard : async).add_session(session->m_handler, session->m_session_id);
    }
    for (const scheduler::HardShares::Held& held : state.m_hard_shares.held()) {
        hard.add_held(static_cast<const anira_handler*>(held.first));
    }
    // The remedies: more threads that serve REALTIME work (the realtime count, the normal count
    // when the realtime threads are SHARED, or a host thread), which holds for every shape of the
    // groups; or the Async work on threads of its own (NORMAL on normal threads that serve it
    // alone: a REALTIME handler made NORMAL, or NORMAL work that rode here given its threads),
    // which no shape has under a realtime SHARED, where every thread that serves NORMAL work
    // serves REALTIME work too. The record cannot fail: the names took no memory, and tanh-lib's
    // logger writes a record it cannot make to stderr instead (thl::Logger::log_with_source).
    ANIRA_LOG_WARNING(log_group::k_scheduler,
                      "Hard sessions reserve all %u realtime threads (handlers %s, %u parallel "
                      "inferences); Async work takes one anyway (handlers %s) and a Hard latency "
                      "may miss while it runs: add threads that serve REALTIME work "
                      "(anira_context_config_set_realtime_threads, the normal count when the "
                      "realtime threads are ANIRA_THREADS_SHARED, or a host thread of "
                      "ANIRA_THREAD_REALTIME), or run the Async work as NORMAL on threads of its "
                      "own (anira_context_config_set_normal_threads, or a host thread of "
                      "ANIRA_THREAD_NORMAL; not under a realtime ANIRA_THREADS_SHARED, where every "
                      "thread that serves NORMAL work serves REALTIME work too)",
                      state.m_lists.m_reserve.threads(),
                      hard.c_str(),
                      state.m_lists.m_reserve.hard(),
                      async.c_str());
}

scheduler::Reserve* Core::hard_reserve() {
    void* existing = s_state.load(std::memory_order_acquire);
    return existing != nullptr ? &static_cast<State*>(existing)->m_lists.m_reserve : nullptr;
}

void Core::quiesce_session(const std::shared_ptr<SessionElement>& session) {
    // The chunks left on the session's ring: this thread's alone (no pick sees the session any
    // more, RunList::remove). A worker chunk completes as zeros at its stream position, which
    // gives its count on its plan slot back (complete_with_zeros); a hybrid call's offer names a
    // chunk that is the driver thread's, and is popped alone.
    scheduler::Actor& actor = session->m_actor;
    uint64_t head = 0;
    scheduler::ChunkRef ref;
    while (actor.peek(head, ref)) {
        if (!actor.pop(head)) { continue; }
        if (ref.job()) {
            // An Async job whose windows no pick claimed, every one or the rest of them: they end
            // skipped (the handler is prepared again or destroyed), and a job with no window in
            // flight (none taken, or every one taken ended) ends CANCELLED here, its plan slot's
            // count given back, without its wake; one with a window in flight ends behind it, on
            // its inference thread (JobTable::end_unclaimed). A warm-up's reference names no job
            // (its prepare or its add failed, and quiesces the session): popped unrun.
            if (ref.m_entry != scheduler::JobTable::k_warm_up_slot) {
                session->jobs().end_unclaimed(ref.m_entry,
                                              ref.generation(),
                                              scheduler::JobError::Quiesced,
                                              ref.several_windows());
            }
            continue;
        }
        if (ref.offer()) { scheduler::RunList::note_offer_dropped(); }
        if (!ref.offer() && ref.m_entry < session->m_struct_pool.size()) {
            session->complete_with_zeros(session->m_struct_pool[ref.m_entry]);
        }
    }
    // The chunks taken before the session left the list count on it until their thread is done
    // with them: the count goes back last (InferenceThread::run_taken).
    while (session->m_active_inferences->load(std::memory_order::seq_cst) != 0) {
        // Natively the caller sleeps between two looks; on WebAssembly it spins, as
        // wait_until_unused() does and for its reasons.
#ifndef __EMSCRIPTEN__
        std::this_thread::sleep_for(std::chrono::microseconds(50));
#endif
    }
}

int Core::get_num_sessions() {
    // A query must not allocate the core: no core means no sessions.
    void* existing = s_state.load(std::memory_order_acquire);
    if (existing == nullptr) { return 0; }
    State& state = *static_cast<State*>(existing);
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    return static_cast<int>(state.m_sessions.size());
}

void Core::reset_session(const std::shared_ptr<SessionElement>& session) {
    // Wait-free for ALL session types — the public entry point
    // InferenceHandler::reset() is [[clang::nonblocking]].
    //
    // seq_cst: pairs with the worker's seq_cst generation load in
    // InferenceThread::run_taken(), the same discipline as m_initialized.
    // After this bump, every inference dispatched under the previous generation is
    // stale: collect_next() ignores its result and reclaim_stale_structs() frees
    // its struct once the worker is done. We do NOT touch m_initialized — workers keep
    // running; staleness alone guards correctness — and we never wait.
    session->m_generation.fetch_add(1, std::memory_order::seq_cst);

    session->clear();

    // The chunks still on the session's ring are stale now. A session whose chunks run one at a
    // time and that no thread holds has none in flight: they go back to the free pool right here,
    // each its count on its plan slot with it, unrun (one compare-and-swap per chunk, under the
    // hold; nothing is posted or logged). Held, or any other session: the thread that takes one
    // skips its model and completes it (InferenceThread::run_taken), and the reclaim frees its
    // struct.
    scheduler::Actor& actor = session->m_actor;
    if (actor.one_at_a_time() && actor.try_hold()) {
        uint64_t head = 0;
        scheduler::ChunkRef ref;
        while (actor.peek(head, ref)) {
            if (!actor.pop(head) || ref.m_entry >= session->m_struct_pool.size()) { continue; }
            const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk =
                session->m_struct_pool[ref.m_entry];
            chunk->leave_slot();
            chunk->m_time_stamp = 0;
            chunk->m_free.store(true, std::memory_order::release);
        }
        actor.let_go();
    }
}

void Core::reclaim_stale_structs(const std::shared_ptr<SessionElement>& session) {
    const uint64_t generation = session->m_generation.load(std::memory_order::relaxed);
    for (const auto& s : session->m_struct_pool) {
        // Skip free structs (nothing to reclaim) and current-generation structs (live).
        if (s->m_free.load(std::memory_order::relaxed)) { continue; }
        if (s->m_dispatch_generation == generation) { continue; }

        // Stale struct. Reclaim only once the worker has published completion, which
        // guarantees it no longer touches the struct's tensors: InferenceThread::run_taken sets
        // the done signal as its last struct write, and a stale chunk that skipped inference
        // publishes the same signal. Until the signal arrives a struct is genuinely
        // in flight — leave it for a later call. The completion word alone is read: a count a
        // withdrawn waiter left on the semaphore stays there (CompletionWord). A chunk of a session
        // on the driver thread that is still UNCLAIMED here waits for no thread but this one: it
        // completes here as zeros, unrun, and is reclaimed with the rest. The batch runner leaves
        // none (it completes a chunk a reset inside its call made stale at once, run_batch); this
        // is the guard that no such chunk can hold its struct and its plan slot for good.
        if (s->m_completion.claim_for_driver()) { session->complete_with_zeros(s); }
        if (s->m_completion.done()) {
            s->m_time_stamp = 0;
            s->m_completion.reset();
            s->m_free.store(true, std::memory_order::release);
        }
    }
}

std::unique_ptr<scheduler::InferenceThread> Core::make_inference_thread(uint32_t classes) {
    State& state = get_state();
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
    watch_process_exit();  // as for the groups (start_groups_locked)
#endif
    // A host thread of the group of its classes: the realtime group's for one that serves
    // REALTIME work (alone or with NORMAL), the normal group's for NORMAL alone. It takes its
    // classes' work, and a SHARED group's work rides with the other group's class.
    const scheduler::ThreadGroup group = (classes & ANIRA_THREAD_REALTIME) != 0
                                             ? scheduler::ThreadGroup::Realtime
                                             : scheduler::ThreadGroup::Normal;
    anira_wait_strategy wait = capi::k_default_wait;
    uint32_t work = classes;
    anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
#ifdef __EMSCRIPTEN__
    std::string worker_module;
#endif
    {
        // The idle wait and the OS policy of the group that runs its group's work.
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        wait = idle_wait_of(state.m_core_config, serving_group(state.m_core_config, group));
        work = work_classes(state.m_core_config, classes);
        policy = thread_policy_of(state.m_core_config, group);
#ifdef __EMSCRIPTEN__
        worker_module = state.m_core_config.m_em_worker_module;
#endif
    }
    auto thread =
        std::make_unique<scheduler::InferenceThread>(state.m_lists, wait, group, work, policy);
    {
        // A host's thread serves from its making (it may pump execute() without a start). Under
        // the lock, as every count's change: the reserve's Warning reads the counts there.
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        thread->enter_lists();
        reread_reserve_warning_locked(state);
    }
#ifdef __EMSCRIPTEN__
    thread->set_worker_module(std::move(worker_module));
#endif
    return thread;
}

void Core::destroy_inference_thread(std::unique_ptr<scheduler::InferenceThread>& thread) {
    if (thread == nullptr) { return; }
    // The join outside the lock (natively; on WebAssembly the caller waited for the Worker to
    // leave its loop), while the caller still owns the object: a join that throws leaves it
    // there, whole. Then the object's count out of the lists under the lock, as every count's
    // change, and the reserve's Warning re-read: a thread that served REALTIME work may leave
    // the Hard sessions covering every thread. Nothing behind the join throws (the re-read is
    // noexcept: the Warning's names take no memory, and its record falls back to stderr): a
    // destroy that fails fails there. The core lives meanwhile: the object is among the lists'
    // users until its destructor's end.
    thread->stop();
    State& state = existing_state();
    const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
    thread.reset();
    reread_reserve_warning_locked(state);
}

unsigned int Core::get_num_inference_threads() {
    return scheduler::InferenceThread::get_num_active_threads();
}

bool Core::has_inference_threads() {
    // The groups cover the native auto-managed threads even before
    // prepare_session() starts them; the active count covers externally driven
    // threads (user-created on native, JS Workers on WebAssembly).
    bool groups_exist = false;
    if (void* existing = s_state.load(std::memory_order_acquire)) {
        State& state = *static_cast<State*>(existing);
        const std::scoped_lock<detail::LifecycleMutex> lifecycle_lock(state.m_lifecycle_mutex);
        groups_exist = any_group_threads(state.m_groups);
    }
    return groups_exist || scheduler::InferenceThread::get_num_active_threads() > 0;
}

}  // namespace anira
