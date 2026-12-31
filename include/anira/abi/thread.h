/*
 * anira/abi/thread.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_THREAD_H
#define ANIRA_ABI_THREAD_H

/**
 * @file thread.h
 * @brief User-driven inference threads, the WebAssembly Worker's primitive.
 *
 * A host that configured a thread group with a count of 0 (the realtime threads,
 * anira_context_config_set_realtime_threads, or the normal threads) drives that group's work
 * itself: it creates anira_inference_thread objects for the classes of work they serve
 * (ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL), bound to the core's run lists, and either lets
 * anira start a thread for each (anira_inference_thread_start: an OS thread natively, a Wasm
 * Worker on WebAssembly) or runs the loop on a thread of its own
 * (anira_inference_thread_run_loop). A host thread may also serve beside anira's own. The
 * objects outlive the context that created them and must be stopped before the library is
 * unloaded.
 */

#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief anira_inference_thread_create's class: the thread serves REALTIME work (every Hard
 * handler's), as the realtime threads do.
 */
#define ANIRA_THREAD_REALTIME 1u

/**
 * @brief anira_inference_thread_create's class: the thread serves NORMAL work (the Async
 * contract's background jobs), as the normal threads do. ORed with
 * ANIRA_THREAD_REALTIME, the thread serves both and takes REALTIME work first.
 */
#define ANIRA_THREAD_NORMAL 2u

/**
 * @brief Creates an inference thread bound to the core's run lists, a host thread of the group
 * of its classes, counted among the threads that serve them from its making (the Hard
 * reserve's threads, the route of NORMAL work; a count that leaves the Hard handlers
 * covering every such thread logs the reserve's Warning,
 * anira_contract_async_set_policy) and keeping the core until its destroy: the realtime
 * group's for a thread that serves REALTIME work (alone or with NORMAL), the normal
 * group's for a thread of ANIRA_THREAD_NORMAL alone. It waits for work by the idle wait
 * of the group whose threads run its work, as the core reconciled it (the first user's),
 * and anira_inference_thread_start gives it that group's OS class and its own group's
 * name. That group is its own, or under ANIRA_THREADS_SHARED the other one. The classes
 * are read against the core's groups as they are now. Nothing runs until
 * anira_inference_thread_start or anira_inference_thread_run_loop. Every Hard handler's
 * work is REALTIME; NORMAL work is the Async NORMAL handlers' jobs, which a thread that
 * serves NORMAL alone takes. A thread of both classes takes REALTIME work first, and
 * NORMAL work only while no thread serves NORMAL alone (anira's normal threads, a host's
 * NORMAL thread; under a realtime ANIRA_THREADS_SHARED none does, since such a thread
 * takes the REALTIME work too): then every thread that serves REALTIME work takes NORMAL
 * work behind it, within the Hard reserve (anira_contract_async_set_policy), so that a
 * thread woken for a job always finds one it may run.
 * @param context The context whose core the thread serves.
 * @param classes The work the thread serves: ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL, or
 *        both ORed (REALTIME work first); never implied. The class of a group set to
 *        ANIRA_THREADS_SHARED rides with the other: a NORMAL thread serves REALTIME
 *        work under a realtime SHARED, a REALTIME thread NORMAL work under a normal
 *        SHARED.
 * @param out Receives the object on success.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL context or out, and for classes 0
 *         or with a bit beside ANIRA_THREAD_REALTIME and ANIRA_THREAD_NORMAL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_inference_thread_create(anira_context* context,
                                                                uint32_t classes,
                                                                anira_inference_thread** out,
                                                                anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Runs the inference loop on the calling thread until anira_inference_thread_stop; sets
 * has_exited on return. The caller's thread is an inference thread while it is inside.
 * @param thread The object.
 * @par Thread contract
 * [inference-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_inference_thread_run_loop(anira_inference_thread* thread)
                                                          ANIRA_NOEXCEPT;

/**
 * @brief One step of the loop: takes one chunk from the run list and runs it, if one may start
 * now. One object serves one caller at a time: a call on an object whose own loop runs
 * (anira_inference_thread_start, _run_loop), or from a second thread while the first is
 * inside its pick, takes nothing and returns 0. The pick is allocation-free; the engine
 * call and host callbacks may allocate and block. A thread's first call may allocate
 * what its platform allocates at a thread's first access to the library's thread-local
 * storage (an Apple dynamic library, a dlopen'ed library on glibc); later calls do not,
 * but on glibc one may once after the process loaded or unloaded another library with
 * thread-local storage.
 * @param thread The object.
 * @return Nonzero when a chunk was run; 0 when none may start now (a hybrid offer the driver
 *         thread claimed first included), beside the object's own loop, and for a second caller
 *         of the object at once.
 * @par Thread contract
 * [inference-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_bool ANIRA_CALL anira_inference_thread_execute(anira_inference_thread* thread)
                                                               ANIRA_NOEXCEPT;

/**
 * @brief Spawns a thread that runs the loop: natively an OS thread of its group (the classes it
 * serves, anira_inference_thread_create), named and scheduled as the group's own
 * threads: "anira-realtime" at the real-time OS class (where granted) for a thread that
 * serves REALTIME work, "anira-normal" at the normal class for one that serves NORMAL
 * work alone; a loop on the host's own thread (anira_inference_thread_run_loop,
 * anira_inference_thread_execute) keeps the host's. This call waits for the thread until
 * it is inside the loop, so a prepare that warms up (its pass needs a thread in its
 * loop) finds it serving; on WebAssembly a Wasm Worker on the module's memory, which
 * imports the context's worker module (anira_em_context_config_set_worker_module) first
 * and enters the loop after this call returned. A second start while the loop runs, and
 * an operating system or browser that refuses the thread, are returned, never silent:
 * is_running stays 0 then.
 * @param thread The object.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL thread; ANIRA_ERROR_INVALID_STATE
 *         when it is already running; ANIRA_ERROR_OUT_OF_MEMORY when the operating system
 *         refused to create the thread (a thread limit or its stack).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_inference_thread_start(anira_inference_thread* thread,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Requests the loop to exit and joins the thread anira_inference_thread_start started
 * (WebAssembly: waits up to 5 s for its Wasm Worker to leave the loop, then terminates
 * it, inside its loop if it has not left: an engine call that does not return; the
 * thread then counts as out of its loop for every wait and warm-up, and
 * anira_inference_thread_has_exited answers nonzero; a Worker still booting, its
 * module's import or its engines' init in flight, is never terminated there: the stop
 * cancels its boot and returns, the Worker finishes the boot without entering the loop,
 * and a main-thread timer frees its region once it is done, terminating one that has not
 * finished within 10 s and leaving its region allocated). A loop the host runs itself
 * (anira_inference_thread_run_loop) is asked to return only; poll
 * anira_inference_thread_has_exited.
 * @param thread The object.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_inference_thread_stop(anira_inference_thread* thread)
                                                      ANIRA_NOEXCEPT;

/**
 * @brief Nonzero once a run of the loop returned, or (WebAssembly) once
 * anira_inference_thread_stop terminated its Worker inside the loop (a shared-memory
 * atomic, readable from every WebAssembly instance); required before
 * anira_inference_thread_destroy on WebAssembly.
 * @param thread The object.
 * @return Nonzero after the loop returned, or after anira_inference_thread_stop terminated its
 *         Worker inside the loop; 0 before it ran and while it runs.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_bool ANIRA_CALL anira_inference_thread_has_exited(const anira_inference_thread* thread)
                                                                  ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Nonzero once a stop was requested.
 * @param thread The object.
 * @return The stop flag.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_bool ANIRA_CALL anira_inference_thread_should_exit(const anira_inference_thread* thread)
                                                                   ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Nonzero while the loop is running (native: the OS thread exists and has not returned;
 * WebAssembly: between start and stop, the Wasm Worker's import included).
 * @param thread The object.
 * @return The running flag.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_bool ANIRA_CALL anira_inference_thread_is_running(const anira_inference_thread* thread)
                                                                  ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Destroys a stopped object. Native: stops and joins first if the caller did not.
 * WebAssembly: refused with one Error record unless has_exited (the Worker may still be
 * inside the loop). It no longer counts among the threads that serve its classes: a
 * thread that served REALTIME work may leave the Hard handlers covering every such
 * thread, which logs the reserve's Warning (anira_contract_async_set_policy). A destroy
 * that fails (natively, at the join) leaves the object as it was: destroy it again.
 * @param thread The object; NULL is a no-op.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_inference_thread_destroy(anira_inference_thread* thread)
                                                         ANIRA_NOEXCEPT;

/**
 * @brief The realtime threads anira runs in this copy now: a group's threads exist while a
 * session that runs on them does, so 0 before the first prepare of a handler whose work
 * they run, and under a count of 0 or ANIRA_THREADS_SHARED (on WebAssembly a group with
 * threads of its own starts with the first context that asks for them). Host threads
 * (anira_inference_thread_create) are not counted.
 * @return The realtime threads' count.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_num_realtime_threads(void) ANIRA_NOEXCEPT;

/**
 * @brief The normal threads anira runs in this copy now: 0 before the first prepare of a
 * handler whose work they run (NORMAL work, or REALTIME work under a realtime
 * ANIRA_THREADS_SHARED, so a host of Hard handlers alone has none; on WebAssembly a
 * group of their own starts with the first context that asks for them, its Workers
 * booting from then on), and under a count of 0 or ANIRA_THREADS_SHARED. Host threads
 * (anira_inference_thread_create) are not counted.
 * @return The normal threads' count.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_num_normal_threads(void) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_THREAD_H */
