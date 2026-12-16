#ifndef ANIRA_TEST_UNLOAD_MODULE_API_H
#define ANIRA_TEST_UNLOAD_MODULE_API_H

// C entry points of the plugin-shaped test module (module.cpp). The test executable
// (test_LibraryUnload.cpp) deliberately includes neither anira headers nor this file —
// it resolves these by name after dlopen/LoadLibrary and mirrors the signatures with
// function-pointer typedefs. Keep the two in sync.

#if defined(_WIN32)
#define ANIRA_TEST_EXPORT __declspec(dllexport)
#else
#define ANIRA_TEST_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

/// Creates a context and a C handler over it (the custom engine row, no model file);
/// nullptr if a step failed.
ANIRA_TEST_EXPORT void* unloadtest_create(void);
/// Creates a context and a C handler over the bundled gain model under the default candidate
/// set and prepares it as unloadtest_prepare does, so a built-in engine of this build runs it:
/// its code is libanira's and its runtime's, never this module's. nullptr, with nothing left
/// behind, if a step failed: on a build without a built-in engine that runs the model.
ANIRA_TEST_EXPORT void* unloadtest_create_builtin(void);
/// The engines of unloadtest_create_engine, all of this module on the custom row: an inference
/// that never ends on its own (it sleeps until the process dies); one that needs the loader
/// lock again and again until the process dies (dlopen on glibc, which a dlclose in progress
/// holds; elsewhere it stalls); one that sleeps slow_ms, then passes the block through; one
/// whose runtime keeps static state, built when the instance is created (before its prepare
/// starts the pool, as an engine's runtime builds its environment at its first load) and
/// torn down by the exit handler that construction registered, which sleeps slow_ms and then
/// exits the process with UNLOADTEST_TORN_DOWN_EXIT_CODE when that state is gone, else passes
/// the block through (with unloadtest_hold_until_exit, it waits for the process to start
/// exiting instead of sleeping, and writes UNLOADTEST_RAN_OVER_LIVE_STATE_MARKER to stderr
/// when it finds the state alive); one whose load (inside anira_handler_prepare, under the core's
/// lifecycle lock) writes UNLOADTEST_EXIT_IN_LOAD_MARKER to stderr and calls exit(0), so the
/// instance's create never returns.
enum {
    UNLOADTEST_ENGINE_STALLING = 1,
    UNLOADTEST_ENGINE_LOADER_LOCK = 2,
    UNLOADTEST_ENGINE_SLOW = 3,
    UNLOADTEST_ENGINE_RUNTIME_STATICS = 4,
    UNLOADTEST_ENGINE_EXIT_IN_LOAD = 5,
};
/// What an UNLOADTEST_ENGINE_RUNTIME_STATICS inference held until the exit writes to stderr when
/// the runtime's state is still alive once it runs on.
#define UNLOADTEST_RAN_OVER_LIVE_STATE_MARKER \
    "unloadtest: the inference ran over live runtime state\n"
/// How a held inference exits the process when no exit started within 10 s.
#define UNLOADTEST_HOLD_TIMEOUT_EXIT_CODE 7
/// What the load of UNLOADTEST_ENGINE_EXIT_IN_LOAD writes to stderr before it exits.
#define UNLOADTEST_EXIT_IN_LOAD_MARKER "unloadtest: the engine's load calls exit(0)\n"
/// The exit status of a process whose UNLOADTEST_ENGINE_RUNTIME_STATICS inference ran over
/// its torn-down runtime state.
#define UNLOADTEST_TORN_DOWN_EXIT_CODE 9
/// Creates and prepares an instance over the module engine of `behaviour` (above; slow_ms
/// for UNLOADTEST_ENGINE_SLOW and UNLOADTEST_ENGINE_RUNTIME_STATICS); nullptr, with nothing
/// left behind, if a step failed.
ANIRA_TEST_EXPORT void* unloadtest_create_engine(int behaviour, int slow_ms);
/// From now on an UNLOADTEST_ENGINE_RUNTIME_STATICS inference waits until the process starts
/// exiting: registers an exit handler that releases it, which runs ahead of every exit handler
/// registered before this call (the core's, which its prepare registered, among them).
ANIRA_TEST_EXPORT void unloadtest_hold_until_exit(void);
/// Linux: registers an exit handler that looks for anira's log drain thread ("anira-log") among
/// the process's threads (their names under /proc/self/task) and, when one is still there after
/// a second, writes UNLOADTEST_LOG_DRAIN_AT_EXIT_MARKER to stderr and exits the process with
/// UNLOADTEST_LOG_DRAIN_AT_EXIT_CODE. Called before the first instance is made, the handler runs
/// after the core's exit handler, which the instance's prepare registers. Elsewhere it registers
/// nothing.
ANIRA_TEST_EXPORT void unloadtest_check_log_drain_at_exit(void);
/// What the handler of unloadtest_check_log_drain_at_exit writes when the drain thread runs on.
#define UNLOADTEST_LOG_DRAIN_AT_EXIT_MARKER \
    "unloadtest: anira's log drain thread runs on into the exit's teardown\n"
/// How that handler exits the process then.
#define UNLOADTEST_LOG_DRAIN_AT_EXIT_CODE 10
/// The inferences of the engines of unloadtest_create_engine that reached their process.
ANIRA_TEST_EXPORT int unloadtest_engine_entered(void);
/// anira_handler_prepare with a 512-sample / 48 kHz Hard contract — starts the pool threads.
ANIRA_TEST_EXPORT void unloadtest_prepare(void* instance);
/// Runs num_blocks blocks through anira_handler_process(), in place over one planar tensor.
ANIRA_TEST_EXPORT void unloadtest_process(void* instance, int num_blocks);
/// unloadtest_process through anira_handler_process_wait: each block waits for its inference,
/// so no pool thread is inside an engine when it returns.
ANIRA_TEST_EXPORT void unloadtest_process_wait(void* instance, int num_blocks);
/// Destroys the instance (the handler releases its session, then the context goes).
ANIRA_TEST_EXPORT void unloadtest_destroy(void* instance);
/// Creates a handler over a model that does not load (an engine at a path that does not
/// exist); returns 1 if create or prepare failed (as one must), 0 if both succeeded.
ANIRA_TEST_EXPORT int unloadtest_create_throwing(void);

/// The module observes libanira through the C entries alone, as a plugin does: libanira exports
/// nothing else.
ANIRA_TEST_EXPORT unsigned int unloadtest_num_inference_threads(void);
ANIRA_TEST_EXPORT int unloadtest_has_core(void);
/// anira_release_core_if_idle: 1 when the core was idle (no context, no handler, no session) and
/// is freed now, 0 when something of anira still lives.
ANIRA_TEST_EXPORT int unloadtest_release_core_if_idle(void);
/// anira_shutdown — what a plugin calls from its module-exit entry point once it destroyed
/// what it created; the status (it refuses while a context or a handler lives).
ANIRA_TEST_EXPORT int unloadtest_shutdown(void);
/// Leaks a context and starts a user-managed inference thread on it that is never
/// stopped. The negative control: a thread that is still alive when the module is
/// unloaded must crash the process.
ANIRA_TEST_EXPORT void unloadtest_leak_thread(void);
}

#endif  // ANIRA_TEST_UNLOAD_MODULE_API_H
