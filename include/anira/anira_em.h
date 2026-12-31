/*
 * anira/anira_em.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
// clang-format off
#ifndef ANIRA_ANIRA_EM_H
#define ANIRA_ANIRA_EM_H

/**
 * @file anira_em.h
 * @brief The Emscripten companion: the trampolines into the JavaScript registry of each scope, the JS log hook, the context's worker module and the Wasm Audio Worklet node.
 *
 * Outside WebAssembly this header declares nothing; under __EMSCRIPTEN__ it declares the
 * entries JavaScript needs beside the C ABI and cannot write itself. The module runs on one
 * shared memory in every thread of the page: the main thread, the Wasm Workers anira starts
 * (the context's thread groups, anira_inference_thread_start), the context's Wasm Audio Worklet
 * (anira_em_audio_node_create). Emscripten gives each its stack and thread-local block. Each
 * scope has one registry object, globalThis[Symbol.for('anira.registry')], which the package's
 * defineProcessor and defineEngine install: { version, processor(Module, key, phase, a, b),
 * engine(Module, key, phase, a, b, engineIdPtr), log(Module, recordPtr), boot(Module) }, where
 * version is ANIRA_EM_HOOKS_VERSION and Module the instance of the scope. A JS processor or a
 * JS engine is a descriptor whose slots are C trampolines compiled into anira: each calls the
 * registry of the scope that runs the C call (the worklet for pre_process, post_process and
 * reset under a Hard contract, an inference Worker for before_inference, after_inference and
 * the engine's process, the main thread for init, prepare, unprepare, release and query) with
 * the processor's or engine's js_key (the package's keyOf of its name: the 32-bit FNV-1a hash
 * of its UTF-16 code units, the same in every scope; a registry refuses a second name whose key
 * is taken), the anira_phase of the call and two pointers into the shared memory, which
 * JavaScript reads through web/src/abi/layout.ts. For a processor, a is the anira_processor_ctx
 * and b the prepared pointer in pre_process, post_process, before_inference, after_inference
 * and reset; a the anira_prepare_info and b the address of the out_prepared slot in prepare; a
 * the prepared pointer in unprepare; a the anira_init_info in init; both 0 in release. For an
 * engine, a is the anira_engine_ctx and b the prepared pointer in ANIRA_PHASE_INFERENCE and
 * ANIRA_PHASE_RESET; a the anira_init_info and b the address of the uint64_t provider mask in
 * ANIRA_PHASE_QUERY. The prepared pointer of an engine call is anira's record of the call's
 * loaded model, five 32-bit words: the entry's row, the address and the size of its bytes (0
 * without), the address of its path (0 without), and the loaded model's serial, a number no
 * other loaded model of the module's life has. An engine's own object of a loaded model lives
 * in the scope that runs its calls: the registry builds it from the record at the scope's first
 * call for the model, keeps it under the serial, and releases it in ANIRA_PHASE_UNLOAD, the one
 * engine call without an engine (key 0): a the address of the uint32_t serials of the models
 * loaded now, b their count, and whatever the scope built for another model goes. A thread that
 * runs engine calls makes that call between two of its jobs once a model was unloaded since its
 * last one, and with no serial at all when it leaves its inference loop; a registry that knows
 * no such phase returns from it. The hook returns an anira_status (a void slot ignores it). A
 * hook that throws, and a scope without a registry, are caught in the trampoline: the exception
 * is reported with console.error (rate-limited, not through the anira log, which may be what
 * threw) and the call returns ANIRA_ERROR_UNKNOWN (a processor) or ANIRA_ERROR_ENGINE (an
 * engine), which fails the chunk the usual way (zeros, the real-time error latched); no
 * JavaScript exception unwinds through a C frame. A hook that answers with a status (a
 * processor's pre_process, post_process, before_inference, after_inference, prepare and init,
 * an engine's process) whose JavaScript method returns a Promise (an async method, also one
 * that never awaits: the C call returns before it settles) fails the same way: the package's
 * registry returns that status for it and, the first time in its scope, logs one Error record
 * naming the processor or the engine through the real-time queue; asynchronous JavaScript
 * callbacks are not supported until M4. A void slot's Promise (reset, unprepare, release) is
 * not read. An engine's init, which the registry's boot awaits, may be asynchronous. The
 * trampolines keep {js_key, the engine id} in a small heap record as the descriptor's user_data
 * and free it in the descriptor's release, which is always set for that purpose. An inference
 * Worker imports the context's worker module (anira_em_context_config_set_worker_module) and
 * awaits the registry's boot before its loop; the worklet's registry is booted at every
 * anira_em_audio_node_create.
 */

#include <stddef.h>
#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>
#include <anira/abi/processor.h>
#include <anira/abi/engine.h>
#include <anira/abi/handler.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__EMSCRIPTEN__) || defined(DOXYGEN)

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief The layout of a scope's registry object (the version field of
 * globalThis[Symbol.for('anira.registry')]): the functions the trampolines call and
 * their arguments. Appended to, never reordered. 2: the processor hook bits are 1u <<
 * ANIRA_PHASE_* (one index space with anira.hpp's Processor::k_* phase bits); 1 numbered
 * them 1u << n in their own order. Appended under 2: the engine function's call in
 * ANIRA_PHASE_UNLOAD.
 */
#define ANIRA_EM_HOOKS_VERSION 2u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_PRE_PROCESS: pre_process crosses into the hook.
 * An unset bit leaves the slot NULL, so that phase runs anira's default body and never
 * crosses into JavaScript. The bits are the phases' own (anira.hpp's
 * Processor::k_pre_process is the same value): one index space.
 */
#define ANIRA_EM_PROCESSOR_HOOK_PRE 1u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_POST_PROCESS: post_process crosses into the
 * hook.
 */
#define ANIRA_EM_PROCESSOR_HOOK_POST 2u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_BEFORE_INFERENCE: before_inference crosses into
 * the hook.
 */
#define ANIRA_EM_PROCESSOR_HOOK_BEFORE 4u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_AFTER_INFERENCE: after_inference crosses into
 * the hook (bit 3, ANIRA_PHASE_INFERENCE, is no processor phase).
 */
#define ANIRA_EM_PROCESSOR_HOOK_AFTER 16u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_PREPARE: prepare crosses into the hook.
 */
#define ANIRA_EM_PROCESSOR_HOOK_PREPARE 32u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_RELEASE: release crosses into the hook before
 * the trampolines' record is freed. A lifecycle phase, above the data phases.
 */
#define ANIRA_EM_PROCESSOR_HOOK_RELEASE 64u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_RESET: reset crosses into the hook, the first
 * chunk of a new stream, for a processor that keeps per-stream state.
 */
#define ANIRA_EM_PROCESSOR_HOOK_RESET 128u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_UNPREPARE: unprepare crosses into the hook.
 */
#define ANIRA_EM_PROCESSOR_HOOK_UNPREPARE 256u

/**
 * @brief Processor hook bit, 1u << ANIRA_PHASE_INIT: init crosses into the hook.
 */
#define ANIRA_EM_PROCESSOR_HOOK_INIT 512u

/**
 * @brief Engine hook bit: reset crosses into the hook (ANIRA_PHASE_RESET). process always
 * crosses; the other bits are opt-in.
 */
#define ANIRA_EM_ENGINE_HOOK_RESET 1u

/**
 * @brief Engine hook bit: query crosses into the hook (ANIRA_PHASE_QUERY); unset, every listed
 * provider is usable.
 */
#define ANIRA_EM_ENGINE_HOOK_QUERY 2u

/**
 * @brief Audio node flag: the node may leave Streamed slots of the model unserved; their
 * positions in the multi call stay empty tensors. Without it, every Streamed slot is
 * served by exactly one input or output of the node.
 */
#define ANIRA_EM_AUDIO_NODE_FLAG_PARTIAL_STREAMS 1u

/**
 * @brief Fills a processor descriptor whose slots are the trampolines into the scope registry's
 * processor: one per bit of hook_mask, every other slot NULL, the release slot always
 * (it frees the record behind user_data, after the hook's release when
 * ANIRA_EM_PROCESSOR_HOOK_RELEASE is set), and realtime_phases as given. The promise is
 * stated, never derived from the hook bits: under a Hard contract a processor with a
 * pre_process, post_process or reset hook runs it on the driver thread (the audio
 * worklet), and anira_handler_prepare refuses it with ANIRA_ERROR_CONFIG, naming the
 * phase, unless realtime_phases carries that phase's bit. The descriptor is for
 * anira_pipeline_add_processor; one that is never added keeps its record, so
 * anira_em_pipeline_add_js_processor is the call JavaScript makes.
 * @param desc The caller's descriptor, overwritten from ANIRA_PROCESSOR_DESC_INIT.
 * @param js_key The key the hook receives, the processor's entry in the instance's registry.
 * @param hook_mask An OR of the ANIRA_EM_PROCESSOR_HOOK_* bits: the slots that cross into the
 *        scope registry's processor.
 * @param realtime_phases The descriptor's realtime_phases, the processor's real-time promise
 *        per phase, which JavaScript cannot write into the descriptor itself:
 *        an OR of ANIRA_PHASE_BIT(phase) over the hooks that allocate nothing,
 *        lock nothing and block on nothing (of pre_process, post_process,
 *        before_inference, after_inference and reset), or 0 for no promise.
 *        Stored as given: the bit of any other phase is refused by
 *        anira_pipeline_add_processor.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL desc or a bit hook_mask does not
 *         define; ANIRA_ERROR_OUT_OF_MEMORY when the record cannot be allocated.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_processor_desc_init(anira_processor_desc* desc,
                                                               uint32_t js_key,
                                                               uint32_t hook_mask,
                                                               uint32_t realtime_phases) ANIRA_NOEXCEPT;

/**
 * @brief anira_em_processor_desc_init followed by anira_pipeline_add_processor: the pipeline's
 * one processor is a JavaScript processor. A refused addition frees the record; the
 * hook's release is not called then, as anira_pipeline_add_processor never calls release
 * on a refusal.
 * @param pipeline The pipeline.
 * @param js_key As in anira_em_processor_desc_init.
 * @param hook_mask As in anira_em_processor_desc_init.
 * @param realtime_phases As in anira_em_processor_desc_init: the processor's real-time promise
 *        per phase.
 * @param err Nullable.
 * @return As anira_em_processor_desc_init, then as anira_pipeline_add_processor
 *         (ANIRA_ERROR_INVALID_ARGUMENT for a realtime_phases bit of no per-chunk phase,
 *         ANIRA_ERROR_INVALID_STATE when the pipeline already has a processor).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_pipeline_add_js_processor(anira_pipeline* pipeline,
                                                                     uint32_t js_key,
                                                                     uint32_t hook_mask,
                                                                     uint32_t realtime_phases,
                                                                     anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Fills an engine descriptor whose process (always), reset and query (per bit) are
 * trampolines into the scope registry's engine, and whose release frees the record
 * behind user_data without crossing into JavaScript. The init slot stays NULL: a
 * JavaScript engine is ready when its Worker's registry booted (its init resolved),
 * before the Worker enters its loop. load, unload, prepare and unprepare are C
 * trampolines that never cross into JavaScript, since the engine lives in the scopes of
 * the threads that run its calls and not on the control thread: load builds anira's
 * record of the loaded model (the entry's row, its path copied, its bytes borrowed, a
 * serial) and enters the model in the list of the loaded ones, prepare hands the record
 * to every process and reset call as their prepared pointer, unprepare does nothing, and
 * unload takes the model out of the list, frees the record and wakes the inference
 * threads. The engine's own object of a loaded model (what its load returns in the
 * package, the twin of anira::Engine::Loaded) is built in each scope at the scope's
 * first call for the model and released there behind the unload, by the registry's
 * engine in ANIRA_PHASE_UNLOAD: at once on a thread parked in its loop, behind the
 * inference it is running on a thread inside one (of another model: the unload comes
 * behind the model's last inference), at its next call on a thread that drives
 * anira_inference_thread_execute itself. The unload does not wait for them: the control
 * entry that unloads returns before the scopes released. edge answers the statement of
 * the slot's direction where one was given and leaves the provider rule of that
 * direction where none was, and stays NULL when neither was given. flags is
 * engine_flags; providers stay empty (the CPU path alone), for a C caller to fill before
 * anira_custom_engine_create. A descriptor that is never created keeps its record.
 * @param desc The caller's descriptor, overwritten from ANIRA_ENGINE_DESC_INIT.
 * @param js_key The key the hook receives, the engine's entry in the instance's registry.
 * @param hook_mask An OR of the ANIRA_EM_ENGINE_HOOK_* bits; process crosses without one.
 * @param engine_flags The descriptor's flags, the engine's promises, which JavaScript cannot
 *        write into the descriptor itself: an OR of
 *        ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, ANIRA_ENGINE_FLAG_REALTIME_SAFE,
 *        ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_STATE_ALIAS, or 0
 *        for none. Stored as given: a bit the header does not define is refused by
 *        anira_custom_engine_create.
 * @param input_edge The engine's edge statement for every input slot, read within its
 *        struct_size and copied (the reason too): a JavaScript engine runs in the
 *        inference Workers, so the main thread states it here, where the plan report
 *        is built; the descriptor's edge answers it without crossing into
 *        JavaScript. Per direction, not per slot: the engine is added before the
 *        model is known. NULL: no statement for the inputs, the provider rule of an
 *        input (zero-copy on the CPU path).
 * @param output_edge As input_edge, for every output slot; NULL: the provider rule of an
 *        output.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL desc, a bit hook_mask does not
 *         define, or an input_edge or output_edge whose struct_size is below its edge_class or
 *         whose edge_class anira_edge_class does not name; ANIRA_ERROR_OUT_OF_MEMORY when the
 *         record cannot be allocated.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_engine_desc_init(anira_engine_desc* desc,
                                                            uint32_t js_key,
                                                            uint32_t hook_mask,
                                                            uint32_t engine_flags,
                                                            const anira_engine_edge* input_edge,
                                                            const anira_engine_edge* output_edge) ANIRA_NOEXCEPT;

/**
 * @brief anira_em_engine_desc_init with engine_flags, input_edge and output_edge,
 * anira_custom_engine_create under engine_id, anira_pipeline_add_engine and
 * anira_custom_engine_destroy of the handle: the pipeline holds the JavaScript engine,
 * and model entries name it as ANIRA_ENGINE_CUSTOM with engine_id. The descriptor has no
 * providers list, so the engine serves ANIRA_PROVIDER_CPU alone and a query bit has
 * nothing to answer; an engine with providers is built with anira_em_engine_desc_init. A
 * refused create frees the record; a refused addition destroys the handle, which
 * releases the engine and frees it.
 * @param pipeline The pipeline.
 * @param engine_id The engine's reverse-URI id, as anira_custom_engine_create takes it; copied.
 * @param js_key As in anira_em_engine_desc_init.
 * @param hook_mask As in anira_em_engine_desc_init.
 * @param engine_flags The descriptor's flags: an OR of ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
 *        ANIRA_ENGINE_FLAG_REALTIME_SAFE, ANIRA_ENGINE_FLAG_DYNAMIC_TIME and
 *        ANIRA_ENGINE_FLAG_STATE_ALIAS, which JavaScript cannot write into the
 *        descriptor itself.
 * @param input_edge The engine's edge statement for every input slot, read within its
 *        struct_size and copied (the reason too): a JavaScript engine runs in the
 *        inference Workers, so the main thread states it here, where the plan report
 *        is built; the descriptor's edge answers it without crossing into
 *        JavaScript. Per direction, not per slot: the engine is added before the
 *        model is known. NULL: no statement for the inputs, the provider rule of an
 *        input (zero-copy on the CPU path).
 * @param output_edge As input_edge, for every output slot; NULL: the provider rule of an
 *        output.
 * @param err Nullable.
 * @return As anira_em_engine_desc_init, then as anira_custom_engine_create
 *         (ANIRA_ERROR_INVALID_ARGUMENT for an id without a '.', with the prefix "anira." or a
 *         flags bit the header does not define), then as anira_pipeline_add_engine
 *         (ANIRA_ERROR_INVALID_STATE when the pipeline already has an engine under the id).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_pipeline_add_js_engine(anira_pipeline* pipeline,
                                                                  const char* engine_id,
                                                                  uint32_t js_key,
                                                                  uint32_t hook_mask,
                                                                  uint32_t engine_flags,
                                                                  const anira_engine_edge* input_edge,
                                                                  const anira_engine_edge* output_edge,
                                                                  anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Registers the scope registries' log as a log sink of this module, beside the C sinks
 * of the contexts (anira_context_config_set_log_sink works on WebAssembly too): every
 * record at any level the core logs reaches the registry of the scope that logs or
 * drains (anira_drain_log), as an anira_log_record pointer it reads through layout.ts
 * while it runs. One registration for the whole module: the threads share one memory and
 * so one sink list. While registered the hook takes the place of the platform sink,
 * which on WebAssembly is the console by level (console.debug, .info, .warn, .error;
 * tanh-lib's own stderr sink stays off), so a record reaches the console once: the same
 * hold on the platform sink a context's ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK takes,
 * released with the hook.
 * @param enable ANIRA_TRUE registers the hook as a log sink, ANIRA_FALSE removes it; a repeated
 *        call changes nothing.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_em_set_log_hook(anira_bool enable) ANIRA_NOEXCEPT;

/**
 * @brief The one web-only field of a context config: the ES module every inference Worker
 * imports before it enters its loop. The context's inference threads are Wasm Workers
 * (as natively they are OS threads), and anira_inference_thread_start starts one for a
 * user-driven thread; each imports this module first, which defines the JavaScript
 * engines and processors of its scope on the registry
 * globalThis[Symbol.for('anira.registry')] (the package's defineEngine and
 * defineProcessor), and awaits the registry's boot (the engines' async init) before the
 * loop. A module that fails to load, or a boot that fails (an engine's init), is
 * recorded (anira_em_inference_thread_boot_failure, which Context.ready() rejects with
 * and a prepare of a session on the inference threads is refused with), not logged, and
 * the Worker runs its loop without it. Like the idle waits, the first context's module
 * is the one in effect for the process's thread groups; a later context naming another
 * is warned about. Not part of the context config's JSON.
 * @param config The config.
 * @param url The absolute URL of an ES module, copied; NULL or empty for none.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_context_config_set_worker_module(anira_context_config* config,
                                                                            const char* url,
                                                                            anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The inference threads inside their loops now, whatever work they take: the thread
 * groups' (both groups, a normal group of its own included) and the user-driven ones
 * alike (anira_em_realtime_work_threads_in_loop counts those of them that take REALTIME
 * work). A Wasm Worker anira starts enters its loop asynchronously, once the browser has
 * started it (the main thread must yield to its event loop first) and its worker module
 * is imported and booted: a host that waits for the inferences of a prepared handler on
 * the main thread (an offline render, anira_handler_process_wait) first waits, yielding,
 * until anira_em_group_threads_in_loop reaches anira_num_realtime_threads plus
 * anira_num_normal_threads (this count, which the user-driven threads join, can reach it
 * first); natively the thread groups are inside their loops by the time
 * anira_handler_prepare returns. A Worker whose boot failed enters its loop too and is
 * counted: read anira_em_inference_thread_boot_failure beside the count.
 * @return The count.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_em_inference_threads_in_loop(void)
                                                                 ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The threads of the two thread groups inside their loops now, the realtime and the
 * normal threads anira started, the user-driven ones left out: a host that waits for the
 * groups' Workers to boot (a prepare whose pass runs on them, an offline render that
 * waits for its inferences) waits, yielding, until this reaches
 * anira_num_realtime_threads plus anira_num_normal_threads, as Context.ready() of the
 * web package does (anira_em_inference_threads_in_loop counts the user-driven threads
 * beside them, so it can reach that sum first). Takes the core's lifecycle lock.
 * @return The count.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_em_group_threads_in_loop(void) ANIRA_NOEXCEPT;

/**
 * @brief The inference threads inside their loops now that take REALTIME work: a thread group's
 * that runs it (the realtime threads, or the normal threads under a realtime
 * ANIRA_THREADS_SHARED) and a user-driven thread whose classes take REALTIME work
 * (ANIRA_THREAD_REALTIME, or ANIRA_THREAD_NORMAL under a realtime ANIRA_THREADS_SHARED).
 * A Hard handler's warm-up pass and the _wait twins run on one of these: a host that
 * prepares a Hard handler whose contract warms up waits, yielding, until this is at
 * least 1 as well (Context.ready() of the web package does); under realtime threads of 0
 * that is one of the host's own threads. Never more than
 * anira_em_inference_threads_in_loop.
 * @return The count.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_em_realtime_work_threads_in_loop(void)
                                                                     ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Why an inference thread's boot failed: the first Wasm Worker anira started (a thread
 * group's or a user-driven one) whose worker module failed to import, or whose scope
 * registry's boot rejected (a JavaScript engine's init threw), since the module started
 * or the thread groups last stopped. The Worker still enters its loop, without what the
 * module defines; it records the failure before it does, so a host that sees
 * anira_em_group_threads_in_loop reach anira_num_realtime_threads plus
 * anira_num_normal_threads sees the failure of every Worker counted there. Kept until
 * the thread groups stop (the last context destroyed, its sessions gone), when it is
 * forgotten and the next groups' Workers boot afresh; a Worker whose boot a stop
 * cancelled records nothing. While one is recorded, anira_handler_prepare refuses a
 * handler whose session runs on the inference threads (worker execution, the only one of
 * a JavaScript engine) with ANIRA_ERROR_INVALID_STATE and this text, before its warm-up
 * and before any inference; Context.ready() of the web package rejects with it.
 * @return NULL while no boot failed; else the message, UTF-8 in static storage, at most 1023
 *         bytes (a longer one cut at a character): "the inference Worker module <url> failed to
 *         load: <error>" or "the inference Worker module <url> failed its boot: the JavaScript
 *         engine '<id>' failed its init: <error>" (<url> "(none)" for a context without a
 *         worker module). Valid until the thread groups stop: copy it.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.5
 */
ANIRA_API const char* ANIRA_CALL anira_em_inference_thread_boot_failure(void)
                                                                        ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The handler's end word: a 32-bit counter in the module's shared memory that the thread
 * which ends one of the handler's jobs (an inference Worker, a thread that pumps the
 * inference with anira_inference_thread_execute, or the thread of a prepare or a destroy
 * of the handler, which ends the queued jobs, or of an anira_handler_remove_variant that
 * removes a job's variant, which ends such a job that has no window running (a running
 * window's thread ends the job otherwise); anira_handler_ticket_cancel never ends one
 * itself) increments, wrapping, behind the job's end, and then notifies every waiter on
 * (memory.atomic.notify: wait-free, no message, legal on a Worker and in the worklet). A
 * page waits on it with Atomics.waitAsync on the main thread, which may not block, and
 * then reads anira_handler_ended: the word says that an end happened, never which, and
 * an end that comes between a read of the word and the wait changes it, so a waiter that
 * compares against the value it read before its look at anira_handler_ended loses none.
 * The word belongs to the handler for its life, across its prepares; it starts at 0.
 * Every end of a job moves it once, the ends of the queued jobs a prepare or a destroy
 * cancels included (which get no on_end wake, anira_handler_prepare). The web package's
 * end pump waits on it (InferenceHandler.submit, Ticket.done); natively
 * anira_handler_wait_ended is the wait, and this entry does not exist.
 * @param handler The handler.
 * @return The word's address, 4-byte aligned, valid until the handler's destroy; NULL for a
 *         NULL handler.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API const uint32_t* ANIRA_CALL anira_em_handler_end_word(const anira_handler* handler)
                                                               ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Creates a Wasm Audio Worklet node that streams through the handler, asynchronously:
 * the first node of a context starts the context's worklet thread (once; its stack stays
 * the context's), a node of n AudioParams registers the processor anira-node-n once per
 * context, and the node is created after both, from the main thread's event loop;
 * out_status turns from ANIRA_INCOMPLETE to the result. Per render quantum, on the audio
 * thread, the C render callback hands the node's buffers to the handler as planar host
 * tensors (no copy: the output tensor is the node's output), stores an AudioParam's
 * value in its Static input when it changed (a tensor slot's value is stored by
 * anira_em_audio_node_set_static_input itself, on the main thread), and calls
 * anira_handler_process_multi (or anira_handler_process_multi_wait) once for every
 * Streamed slot it serves, an empty tensor at every other position, so a model with
 * several streams keeps every guarantee of the multi form (ANIRA_MISS_BYPASS passes the
 * anchored input through to every output, the driver ratio's wait for the block measured
 * on the anchored input, one anira_miss_fn call per block); the miss rule: ANIRA_MISSED
 * keeps the miss policy's fill, a failure is silence, a success silences what an output
 * was not delivered. Every Streamed slot of the model is served by exactly one input or
 * output of the node, unless ANIRA_EM_AUDIO_NODE_FLAG_PARTIAL_STREAMS leaves some out
 * (their positions stay empty). Driving one handler from several nodes, one slot each,
 * is not the supported form: the streams stay aligned, but a non-anchored call loses
 * BYPASS (zeros on a miss), the driver ratio's wait and the miss callback's view of the
 * block. A quantum other than the declared one is silence. A JavaScript processor of the
 * handler runs its worklet phases on the worklet scope's registry, which the caller
 * fills before (audioWorklet.addModule of a module that calls defineProcessor) and anira
 * boots over the worklet's instance at every create. The render callback allocates
 * nothing and locks nothing; nodes are at most 256 at once.
 * @param handler A handler prepared under a Hard contract whose block range holds the context's
 *        render quantum; it must outlive the node (anira_em_audio_node_destroy first).
 * @param audio_context The audio context: what emscriptenRegisterAudioObject returned for an
 *        AudioContext or an OfflineAudioContext.
 * @param input_slots num_input_slots Streamed input slots, input k of the node feeding the
 *        k-th; each input has the slot's channels (the node's channelCount is the
 *        largest of them, explicit, discrete; a slot reads its first channels).
 *        NULL: every Streamed input slot of the model, in slot order.
 * @param num_input_slots Their count, at most 32; ignored for NULL. 0 with a non-NULL list: a
 *        node without an input.
 * @param output_slots num_output_slots Streamed output slots, output k of the node playing the
 *        k-th with the slot's channels. NULL: every Streamed output slot of the
 *        model, in slot order.
 * @param num_output_slots Their count, at most 32; ignored for NULL.
 * @param param_slots num_param_slots input slots of float32 Static scalars (rank 1, one
 *        element), each driven by the AudioParam of its index ('0', '1', ...;
 *        k-rate, default 0); NULL for none.
 * @param num_param_slots Their count, at most 32.
 * @param tensor_slots num_tensor_slots Static input slots the main thread writes whole with
 *        anira_em_audio_node_set_static_input (any dtype, concrete extents); NULL
 *        for none.
 * @param num_tensor_slots Their count.
 * @param flags ANIRA_EM_AUDIO_NODE_FLAG_*; 0 for none.
 * @param wait_ms 0: every quantum calls anira_handler_process_multi (a live context); above 0:
 *        anira_handler_process_multi_wait with this bound, which waits for each
 *        quantum's own block (an offline render that never misses a block the bound
 *        allows; only ANIRA_WAIT_FOREVER waits for every inference in flight, and a
 *        bounded one over a range whose calls collect what they submit).
 * @param out_status Written later: ANIRA_INCOMPLETE now, the creation's status once it
 *        completed (written last, with release ordering); the caller keeps the word
 *        alive until then.
 * @param out_node Written later, before out_status: the node's handle (emscriptenGetAudioObject
 *        gives the AudioWorkletNode).
 * @param err Nullable.
 * @return ANIRA_OK when the creation is under way; ANIRA_ERROR_INVALID_ARGUMENT for a NULL
 *         handler or out word, a slot list longer than 32 or without its pointer, a slot listed
 *         twice, a slot that is not a Streamed slot of its side, a Streamed slot no input or
 *         output serves (without ANIRA_EM_AUDIO_NODE_FLAG_PARTIAL_STREAMS), a node without any
 *         input or output, a slot of more than 64 channels; ANIRA_ERROR_INVALID_STATE for an
 *         unprepared handler; ANIRA_ERROR_CONFIG for a contract that is not Hard or whose block
 *         range excludes the quantum, a Streamed slot whose ring dtype is not float32, a
 *         parameter slot that is not a float32 Static scalar, a tensor slot that is not Static
 *         or has a dynamic extent; ANIRA_ERROR_NOT_SUPPORTED when the context's worklet thread
 *         failed to start (later failures land in out_status: ANIRA_ERROR_NOT_SUPPORTED for a
 *         thread or processor that failed, ANIRA_ERROR_UNKNOWN for a node the browser refused);
 *         ANIRA_ERROR_OUT_OF_MEMORY.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_audio_node_create(anira_handler* handler,
                                                             uint32_t audio_context,
                                                             const uint32_t* input_slots,
                                                             uint32_t num_input_slots,
                                                             const uint32_t* output_slots,
                                                             uint32_t num_output_slots,
                                                             const uint32_t* param_slots,
                                                             uint32_t num_param_slots,
                                                             const uint32_t* tensor_slots,
                                                             uint32_t num_tensor_slots,
                                                             uint32_t flags,
                                                             double wait_ms,
                                                             int32_t* out_status,
                                                             uint32_t* out_node,
                                                             anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Stores a Static input a node serves in the node's handler, on the calling thread (the
 * main thread): anira_handler_set_static_input over the caller's bytes, in the spec's
 * shape and dtype. The render callback's next chunk takes the value stored last, never a
 * torn one and without a wait.
 * @param node A node of anira_em_audio_node_create.
 * @param slot One of its tensor slots.
 * @param bytes The whole value, the spec's bytes in its layout; copied.
 * @param size Their count: exactly the spec's.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for an unknown node, a slot it does not serve,
 *         NULL bytes, a size other than the spec's, or bytes that do not start on a multiple of
 *         the element size; ANIRA_ERROR_CONCURRENT_CALL, with nothing stored, when the store
 *         meets another one of the same slot (the render callback storing an AudioParam's
 *         value: a slot that is a parameter slot of a node as well has two sources): store
 *         again.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_audio_node_set_static_input(uint32_t node,
                                                                       uint32_t slot,
                                                                       const void* bytes,
                                                                       size_t size,
                                                                       anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Re-prepares the node's handler under contract while the node lives and its context
 * runs: the way to change the host blocks of a running node (a new host_block_max after
 * the output device changed). The render callback is held off first: from its next
 * quantum it outputs silence and leaves the handler alone, and this call waits (at most
 * 5000 ms, on the main thread; the callback never waits) until the quantum in flight
 * returned; then anira_handler_prepare's work runs, the node's state that depends on the
 * prepare is rebuilt off the audio thread (the handler's empty tensors; its Static
 * inputs are pushed again at the next quantum), and the callback resumes. The quanta in
 * between are silence. anira_handler_prepare itself refuses while a node streams through
 * the handler. Nothing allocates on the audio thread.
 * @param node A node of anira_em_audio_node_create.
 * @param contract A Hard contract whose block range holds the context's render quantum; copied
 *        by the prepare.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for an unknown node or a NULL contract;
 *         ANIRA_ERROR_CONFIG for a contract that is not Hard or whose block range excludes the
 *         render quantum (the handler untouched); ANIRA_ERROR_INVALID_STATE when the render
 *         callback did not return within the bound (the handler untouched); otherwise
 *         anira_handler_prepare's statuses, after which a failed prepare leaves the handler
 *         unprepared and the node silent until a prepare succeeds.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_audio_node_prepare(uint32_t node,
                                                              const anira_contract* contract,
                                                              anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Holds the node's render callback off, or releases it: from its next quantum a held
 * node outputs silence and leaves its handler alone (nothing pushed, nothing pulled, no
 * inference started), as anira_em_audio_node_prepare holds it while it re-prepares;
 * released, it streams on from where it was held. For a quiet audio thread while the
 * page measures the context's render geometry. Does not wait for the quantum in flight.
 * A hold and a re-prepare do not release each other's hold.
 * @param node A node of anira_em_audio_node_create.
 * @param held Nonzero holds the node, 0 releases it.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown node.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_em_audio_node_hold(uint32_t node,
                                                           int32_t held,
                                                           anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Stops the node's render callback calling into the handler (a quantum inside it
 * finishes first, at most its wait bound), disconnects the node and releases its handle;
 * the callback outputs silence and lets the browser drop the node. Destroy the nodes
 * before the handler they stream through.
 * @param node A node of anira_em_audio_node_create; an unknown one is a no-op.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_em_audio_node_destroy(uint32_t node) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#endif /* __EMSCRIPTEN__ || DOXYGEN */

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ANIRA_EM_H */
// clang-format on
