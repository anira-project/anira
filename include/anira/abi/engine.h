/*
 * anira/abi/engine.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_ENGINE_H
#define ANIRA_ABI_ENGINE_H

/**
 * @file engine.h
 * @brief The engine descriptor, its load record and the engine context: a custom engine as an object, added to pipelines.
 *
 * An engine is a descriptor, not a class: anira_engine_desc names a process function, a reset,
 * a prepare, an unprepare, a load, an unload, an init and a release function, one user_data
 * slot, the extension kinds it consumes and its flags. anira_custom_engine_create copies it,
 * under a reverse-URI id, into a refcounted anira_custom_engine, which
 * anira_pipeline_add_engine adds to pipelines: the object is what the engine is, the id is how
 * model entries name it, and both are fixed at create, so an engine has one id in every
 * pipeline it is added to. One engine may be added to any number of pipelines; the pipelines
 * and every handler created from them share it, and the engines of one pipeline have distinct
 * ids. The id is unique per pipeline, not per process: two engine objects may carry one id in
 * two pipelines (two instances of a plugin, each with its own engine). A model entry names the
 * engine as ANIRA_ENGINE_CUSTOM with its id (anira_model_config_add_model_path,
 * anira_model_config_add_model_bytes) and a candidate of anira_pipeline_add_inference with the
 * same pair selects it; wherever the engine-provider pair travels a custom engine is
 * ANIRA_ENGINE_CUSTOM with its id (anira_backend_id, anira_plan_info; a processor reads it with
 * anira_processor_engine). An added engine no entry names is not a plan and not an error; an
 * entry whose id no engine of the pipeline serves is ANIRA_ERROR_NOT_SUPPORTED at
 * anira_handler_create. Which of an engine's declared providers are usable here is its query's
 * answer (anira_engine_query_fn, a tail slot of the descriptor, the engine's own
 * GetAvailableProviders): anira_handler_create checks every candidate's provider of the engine
 * against it (and keeps the answer, which anira_handler_prepare checks the plans against again
 * without a query), and anira_pipeline_capabilities_backends / _edge report the engine's rows
 * beside the context's, so a custom engine's capabilities are declared, measured and visible as
 * a built-in engine's are. The lifecycle is the processor's (anira/abi/processor.h) with one
 * level more, the same words on both sides, from the outermost level in. init runs once per
 * engine object, at the first anira_handler_prepare that reaches it (a row of the engine
 * survives validation), with an anira_init_info (anira/abi/lifecycle.h: the log level and the
 * thread groups' sizes in effect, the handler's context), before the engine's first load; a
 * refused init fails that prepare and the next one calls init again. load runs once per loaded
 * model anira pools, with an anira_engine_load_info (the variant, the entry's row, a template
 * of every tensor on the engine's side, the name each slot binds to, the shared call slots) and
 * hands back a loaded pointer: this is where the weights are loaded; unload frees them, when
 * the last handler holding the loaded model is re-prepared or destroyed. prepare runs once per
 * handler and loaded model the handler runs on, at anira_handler_prepare, with the
 * anira_prepare_info the processor's prepare receives (the handler, its plan report, its entry
 * count, the model-end templates, the canonical names and the flags of the prepare) and the
 * loaded pointer, and hands back a prepared pointer: what the engine keeps per handler, the
 * executor of the handler's own included when the record's flags carry
 * ANIRA_PREPARE_OWN_EXECUTOR; unprepare gives it back, once per successful prepare, at the
 * handler's next prepare or its destroy, before the loaded model is released. Every process and
 * reset call receives the handler's prepared pointer beside the engine's user_data, as (ctx,
 * prepared, user_data), and the loaded pointer in the context (anira_engine_ctx.loaded).
 * release fires once, when the last reference to the engine dies (its handle, the pipelines it
 * was added to, their handlers, the loaded models), after every unload, whether or not init
 * ever ran. Two handlers share one loaded model when they run the same engine object on an
 * equal model configuration (the whole variant: every entry, spec and extension the engine may
 * read through load's record) resolved to equal tensors, on the same provider, whichever
 * pipelines they were created from; two engine objects never share, even under one id with the
 * same callbacks. The shared call slots of a loaded model are its instances
 * (anira_engine_load_info.instances, the model's max_instances, ANIRA_INSTANCES_AUTO resolved
 * to the thread count of the group that runs the handler's work): a process call of a handler
 * whose model is stateless claims one of them, and no two calls run at once on one instance. A
 * model declared ANIRA_MODEL_STATEFUL or with a declared State pair is loaded once too, with 0
 * shared slots: its handlers are exclusive (ANIRA_PREPARE_EXCLUSIVE at their prepare; their
 * inferences run one at a time and in order: the run list holds the session while one of its
 * chunks runs) and their prepare carries ANIRA_PREPARE_OWN_EXECUTOR: their calls carry
 * ANIRA_ENGINE_CALL_OWN_EXECUTOR with instance 0, claim no shared slot and run on the executor
 * their prepare built. An inline handler (ANIRA_EXECUTION_INLINE) is the same in that: its load
 * has 0 shared slots (another loaded model than a worker handler's of the same stateless
 * model), its prepare carries ANIRA_PREPARE_OWN_EXECUTOR (beside ANIRA_PREPARE_EXCLUSIVE only
 * for a stateful model), and its driver thread runs every call on the own executor. A handler's
 * prepare asks for one executor of its own with ANIRA_PREPARE_OWN_EXECUTOR in
 * anira_prepare_info.flags, beside the load's shared slots: a call carrying
 * ANIRA_ENGINE_CALL_OWN_EXECUTOR runs on it, every other call on the shared slot its instance
 * names, and the two kinds of one handler may run at once, so an engine never lets them meet on
 * one executor or one piece of per-slot state. The engine binds by name where its side has
 * names: the load record carries the name each slot binds to (the entry's tensors record, else
 * the canonical name), and an engine that cannot bind a slot refuses load. process runs on an
 * inference thread, or on the driver thread of an inline handler (inside the host's Hard entry,
 * and during its prepare's warm-up pass on the preparing thread), in ANIRA_PHASE_INFERENCE,
 * over an anira_engine_ctx, the engine's twin of the processor context (Tier 1, 64 bytes,
 * ANIRA_STRUCT_ENGINE_CTX, on anira's stack for the duration of the call): the instance of the
 * loaded model the call runs on, the chunk's entry, the two tensor arrays in slot order, State
 * tensors included, the ticket, the per-call flags and the loaded pointer. The engine rule:
 * read every extent and every memory handle (data pointer, byte_offset, strides, domain) from
 * the tensors of THIS call, never from a value kept at load or prepare, and never assume a
 * tensor is anira's own buffer (the halves of a declared State pair alternate between two
 * buffers; a later pre-release hands a caller's Buffer tensor over in place). A status other
 * than ANIRA_OK fails the chunk: it lands in anira_handler_rt_error with one latched record,
 * anira zeroes the outputs, the chunk delivers zeros at its stream position, a State pair keeps
 * its last good value (an aliasing engine, ANIRA_ENGINE_FLAG_STATE_ALIAS, writes in place: what
 * a failed call left in the buffer is its own). reset re-initialises the state an engine keeps
 * per handler: for an exclusive handler, at the first inference of a new stream (after prepare,
 * after anira_handler_reset), on that handler's prepared with that inference's context, right
 * before its process; a handler whose model is stateless is never reset. The flags are the
 * engine's promises, reported in anira_plan_info.engine_flags and consumed by later contract
 * options (ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, ANIRA_ENGINE_FLAG_REALTIME_SAFE,
 * ANIRA_ENGINE_FLAG_DYNAMIC_TIME, ANIRA_ENGINE_FLAG_STATE_ALIAS of anira/abi/enums.h); a bit
 * this header does not define is ANIRA_ERROR_INVALID_ARGUMENT at anira_custom_engine_create.
 * The callback typedefs carry no real-time attribute: whether process is real-time is the
 * engine's own promise, the flag. The C++ face is anira::Engine of anira/anira.hpp.
 */

#include <stddef.h>
#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>
#include <anira/abi/tensor.h>
#include <anira/abi/version.h>
#include <anira/abi/lifecycle.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief What anira_engine_load_fn receives: the model to load and the tensors the engine will
 * be handed. Tier 2, struct_size first, no implicit padding (LP64 96 bytes, ILP32 64);
 * anira fills it, so it carries no struct_id. Valid for the duration of the call: the
 * engine copies what it keeps and never keeps the pointers.
 */
typedef struct anira_engine_load_info {
    uint32_t struct_size;  /**< sizeof(anira_engine_load_info) of the library. */
    /**
     * This engine's entry in the variant's models[] list: the row whose path or bytes the
     * engine loads (anira_model_config_model_path, anira_model_config_model_bytes).
     */
    uint32_t row;
    /**
     * The variant, anira's own copy: read through the config getters during the call, never
     * kept.
     */
    const anira_model_config* model;
    /**
     * num_inputs templates in slot order, State tensors included: the ENGINE side of every
     * input, the spec's dtype and the extents in the engine's order (the entry's layout
     * applied) at the largest window a call runs (a flexible window's Time extent varies per
     * call between the windows at the smallest anchor hop and the largest a call holds, under
     * ANIRA_ENGINE_FLAG_DYNAMIC_TIME), all-zero strides, ANIRA_DOMAIN_HOST, no memory (never
     * dereferenced). What process will be handed, minus the data.
     */
    const anira_tensor* inputs;
    const anira_tensor* outputs;  /**< num_outputs templates, likewise. */
    /**
     * num_inputs strings: the name each input slot binds to, the entry's tensors record where
     * it names the slot, else the canonical name.
     */
    const char* const* input_names;
    const char* const* output_names;  /**< num_outputs strings, likewise. */
    uint32_t num_inputs;  /**< The tensors of the model's input list, State tensors included. */
    uint32_t num_outputs;  /**< The tensors of the model's output list, State tensors included. */
    /**
     * The shared call slots of this loaded model: the process calls that may run at once on
     * them, each on its own instance below this count (anira_engine_ctx.instance), the model's
     * max_instances for a stateless model (ANIRA_INSTANCES_AUTO resolved to the thread count of
     * the group that runs the handler's work, at least 1), at most that group's thread count; 0
     * for a model declared ANIRA_MODEL_STATEFUL or with a declared State pair, whose handlers
     * are exclusive and run on the executor their prepare builds (ANIRA_PREPARE_EXCLUSIVE and
     * ANIRA_PREPARE_OWN_EXECUTOR), never on a shared slot, and for the model of an inline
     * handler (ANIRA_EXECUTION_INLINE), which runs every call on the executor its prepare
     * builds and gets no shared slot it would never use. A hybrid handler
     * (ANIRA_EXECUTION_HYBRID) loads the stateless model's ordinary record, the worker's, with
     * its shared slots.
     */
    uint32_t instances;
    /**
     * anira_provider: the provider this load is for, ANIRA_PROVIDER_CUSTOM beside a
     * provider_id. A provider is part of the loaded model: two providers of one model load
     * twice; a load that cannot serve the one it is asked for returns
     * ANIRA_ERROR_NOT_SUPPORTED.
     */
    uint32_t provider;
    /**
     * NULL for a provider the enum names; the name of a custom provider in the engine's
     * vocabulary (provider ANIRA_PROVIDER_CUSTOM; an entry of the descriptor's providers list),
     * valid until the callback returns.
     */
    const char* provider_id;
    /**
     * num_options option names: the provider options of this backend, the set of the context
     * config's "provider_options" extension for the engine on this provider, handed to an
     * engine whose descriptor lists "context:provider_options" (a set for an engine that does
     * not list it is refused at anira_handler_create); NULL with a count of 0 for none. A tail
     * field: the options are part of the loaded model, two contexts with different options for
     * one backend load twice.
     */
    const char* const* option_keys;
    /**
     * num_options option values, one per key, NUL-terminated.
     */
    const char* const* option_values;
    uint32_t num_options;  /**< The number of key/value pairs. */
    uint32_t reserved;  /**< 0. */
} anira_engine_load_info;
/**
 * @brief No model: what a test fills by hand.
 */
#define ANIRA_ENGINE_LOAD_INFO_INIT ANIRA_INIT(anira_engine_load_info, sizeof(anira_engine_load_info), 0u, NULL, NULL, NULL, NULL, NULL, 0u, 0u, 0u, 0u, NULL, NULL, NULL, 0u, 0u)

/**
 * @brief What a process or reset call of an engine sees. Tier 1: 64 bytes, frozen, identical on
 * every target; no struct_size. anira fills one on its own stack per call, like
 * anira_processor_ctx: the record and the arrays it names are valid until the callback
 * returns. The tensors are in the record, one descriptor per slot of either side in slot
 * order (the tensor's position in the model config's list of its side, State tensors
 * included): the engine reads every extent and every memory handle from them on every
 * call, the engine rule of the file comment. The loaded model the call runs on is in the
 * record too (loaded, what load handed back); the handler's prepared pointer travels
 * beside the record, as the processor's does. The per-call facts grow through the
 * reserved slots, never through a second typedef.
 */
typedef struct anira_engine_ctx {
    /**
     * The shared slot of the loaded model this call runs on, 0 ..
     * anira_engine_load_info.instances - 1; never two calls at once on one instance. 0 under
     * ANIRA_ENGINE_CALL_OWN_EXECUTOR, where the call runs on the handler's own executor and no
     * slot was claimed: an engine that indexes per-slot state by instance checks the flag
     * first.
     */
    uint32_t instance;
    /**
     * The chunk's position in the handler's chunk pool (anira_processor_ctx.entry of the same
     * chunk).
     */
    uint32_t entry;
    /**
     * The length of inputs: the model's input list, State tensors included.
     */
    uint32_t num_inputs;
    /**
     * The length of outputs: the model's output list, State tensors included.
     */
    uint32_t num_outputs;
    /**
     * ANIRA_TICKET_INVALID under a Hard contract; the job's anira_ticket under an Async one.
     */
    uint32_t ticket;
    /**
     * Per-call flags: ANIRA_ENGINE_CALL_OWN_EXECUTOR for a call on the handler's own executor
     * (ANIRA_PREPARE_OWN_EXECUTOR at its prepare: it runs on what that handler's prepare built,
     * no shared slot was claimed, instance is 0); ANIRA_ENGINE_CALL_DISCONTINUITY where a break
     * comes ahead of the chunk (D32); no other bit is defined in this pre-release (the warm-up
     * pass's calls at prepare are ordinary calls, without the bit). Test each bit with &: a
     * call may carry both.
     */
    uint32_t flags;
    /**
     * The chunk's index in its stream (D32), modulo 2^32: under a Hard contract the chunks the
     * session formed since its prepare or its last reset, its warm-up's excepted (0 there);
     * under an Async one the job's window in its stream (anira_ticket_info.sequence plus the
     * window's index in the job; a NEW job is a stream of its own). A break ahead of the chunk
     * is ANIRA_ENGINE_CALL_DISCONTINUITY in flags.
     */
    uint32_t sequence;
    uint32_t reserved1;  /**< 0. */
    /**
     * num_inputs descriptors in slot order, State inputs included, over the memory the engine
     * reads: the spec's dtype and the engine-side extents of the load record's templates, with
     * the data.
     */
    ANIRA_PTR(const anira_tensor, inputs);
    /**
     * num_outputs descriptors in slot order, over the memory the engine writes.
     */
    ANIRA_PTR(anira_tensor, outputs);
    /**
     * What this loaded model's load handed back (the out_loaded of anira_engine_load_fn); NULL
     * for an engine without a load slot.
     */
    ANIRA_PTR(void, loaded);
    ANIRA_PTR(void, reserved_ptr1);  /**< NULL. */
} anira_engine_ctx;

/**
 * @brief The init function of an engine: called once per engine object, from the first
 * anira_handler_prepare that reaches it (a row of the engine survives validation), under
 * the core's lifecycle lock, before the engine's first load, with the facts of the core
 * in effect and the handler's context. It may allocate, log and query the context's
 * capabilities; it must not call an entry that takes the lifecycle lock (context create
 * and destroy, handler create, destroy and prepare, anira_inference_thread_create,
 * anira_shutdown, anira_release_core_if_idle). It may end the process (exit): anira's
 * exit handler and library-unload hook then run on this thread and do not wait for the
 * lock it holds. This is where an engine builds what it keeps for its whole life beside
 * user_data: a device context, a thread pool, a weights cache. A status other than
 * ANIRA_OK fails that anira_handler_prepare with it, the message naming the engine, and
 * leaves the object uninitialised: the next prepare calls init again. NULL: nothing to
 * init.
 * @param info The record; valid until the callback returns.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_init_fn)(const anira_init_info* info,
                                                        void* user_data);

/**
 * @brief The load function of an engine: called from anira_handler_prepare under the core's
 * lifecycle lock, once per loaded model anira pools (a provider is part of the loaded
 * model: two providers of one model load twice, and the record's provider and
 * provider_id say which one this load is for; a load that cannot serve it returns
 * ANIRA_ERROR_NOT_SUPPORTED). It may allocate, read files, log, call the config getters
 * and the tensor accessors; it must not call an entry that takes the lifecycle lock. It
 * may end the process (exit): anira's exit handler and library-unload hook then run on
 * this thread and do not wait for the lock it holds. This is where the engine loads the
 * row's model, binds the slots by the names of the record and sizes the shared call
 * slots the record counts (instances; 0 for a model whose handlers are exclusive). A
 * status other than ANIRA_OK fails anira_handler_prepare with it, the message naming the
 * engine; unload is not called then.
 * @param info The record; valid until the callback returns.
 * @param user_data The descriptor's user_data.
 * @param out_loaded Starts NULL; what it holds on return is the loaded pointer every prepare of
 *        THIS loaded model receives, every process and reset call sees in
 *        anira_engine_ctx.loaded, and unload gets back (NULL is legal).
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_load_fn)(const anira_engine_load_info* info,
                                                        void* user_data,
                                                        void** out_loaded);

/**
 * @brief Frees what one load loaded: called once per successful load, on the thread of the
 * anira_handler_prepare or anira_handler_destroy that drops the last handler holding the
 * loaded model, after every unprepare of that handler and after its in-flight inferences
 * drained, so no process, reset or prepare of the loaded model runs afterwards. It may
 * run under the core's lifecycle lock (it does when a later plan of the same prepare
 * fails and the plans loaded before it are unloaded on the way out), so like load it
 * must not call an entry that takes that lock. NULL: none.
 * @param loaded What the matching load handed back.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_engine_unload_fn)(void* loaded, void* user_data);

/**
 * @brief The prepare function of an engine: called by anira_handler_prepare on its caller's
 * thread, once per handler and loaded model the handler runs on, after the plan report
 * is built and while the handler already counts as prepared (its getters answer), with
 * the record the processor's prepare receives and the loaded pointer; before the
 * contract's warm-up pass, whose inferences it then runs. When the session sized again
 * after the pass has another entry count, the prepared handle is unprepared and the
 * engine prepared once more with the final record, inside the same
 * anira_handler_prepare. It may allocate: this is where an engine builds what it keeps
 * per handler, the executor of the handler's own (a session, an interpreter, a method)
 * included when the record's flags carry ANIRA_PREPARE_OWN_EXECUTOR, since the process
 * calls carrying ANIRA_ENGINE_CALL_OWN_EXECUTOR claim no shared slot of the loaded
 * model. A handler whose prepare carries no ANIRA_PREPARE_OWN_EXECUTOR runs on the
 * shared slots alone and may get NULL back. Of anira it may call the [callback-safe]
 * entries, the handler's getters and the two Static entries, never prepare, destroy or a
 * Hard entry. The prepares and unprepares of one loaded model never overlap: anira
 * serialises them per loaded model, so two handlers prepared on two threads reach the
 * same loaded pointer one after the other (those of different loaded models may run at
 * once, each on its handler's thread). A status other than ANIRA_OK fails
 * anira_handler_prepare with that status, the message naming the engine, and leaves the
 * handler unprepared; unprepare is not called then.
 * @param info The record; valid until the callback returns.
 * @param loaded What the load of the model this handler runs on handed back.
 * @param user_data The descriptor's user_data.
 * @param out_prepared Starts NULL; what it holds on return is the prepared pointer every
 *        process, reset and unprepare of THIS handler on THIS loaded model
 *        receives (NULL is legal).
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_prepare_fn)(const anira_prepare_info* info,
                                                           void* loaded,
                                                           void* user_data,
                                                           void** out_prepared);

/**
 * @brief The unprepare function of an engine: called once per successful prepare, at the next
 * anira_handler_prepare of the handler (once the previous session is released, before
 * the new prepare; a later prepare that fails earlier unprepares the previous one all
 * the same), inside a prepare whose warm-up pass moved the entry count (before the
 * prepare with the final record) and at anira_handler_destroy, after the handler's
 * in-flight inferences drained and before the loaded model it ran on is released, so no
 * process or reset with this prepared pointer runs afterwards; it never overlaps a
 * prepare or another unprepare of the same loaded model (anira serialises them per
 * loaded model). NULL: none.
 * @param prepared What the matching prepare handed back.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_engine_unprepare_fn)(void* prepared, void* user_data);

/**
 * @brief The engine call, ANIRA_PHASE_INFERENCE: one inference over the context's tensors, on
 * the shared slot the context names (ctx->instance) or, under
 * ANIRA_ENGINE_CALL_OWN_EXECUTOR, on the executor of the handler's own that its prepare
 * built (ANIRA_PREPARE_OWN_EXECUTOR); the two kinds of one handler may run at once. On
 * an inference thread, or on the driver thread of an inline handler
 * (ANIRA_EXECUTION_INLINE: inside the host's Hard entry, on the own executor, and during
 * its prepare on the preparing thread), whose host forced inline execution on this
 * engine or, for an engine that sets ANIRA_ENGINE_FLAG_REALTIME_SAFE, let anira choose
 * it (ANIRA_EXECUTION_AUTO). It may block; it must not allocate per call; on the driver
 * thread its time is the host's callback's. The engine rule of the file comment: every
 * extent and every memory handle comes from the tensors of THIS call, never from a value
 * kept at load, and no tensor is assumed to be anira's own buffer. A Time extent below
 * the template is legal only under ANIRA_ENGINE_FLAG_DYNAMIC_TIME. Return ANIRA_OK, or
 * any other status to fail the chunk: it lands in anira_handler_rt_error with one
 * latched record, anira zeroes the outputs, the chunk delivers zeros at its stream
 * position, a State pair keeps its last good value. A throw across this boundary is
 * undefined. The typedef carries no real-time attribute: whether the body is real-time
 * is the engine's promise, ANIRA_ENGINE_FLAG_REALTIME_SAFE, and the calls of an engine
 * without it run outside RealtimeSanitizer's scope. A control entry of the handler
 * called from inside it is refused, wherever it runs (anira_handler_prepare,
 * anira_handler_add_variant, anira_handler_remove_variant: ANIRA_ERROR_INVALID_STATE;
 * anira_handler_destroy does nothing).
 * @param ctx The context of this call; valid until the callback returns. Its loaded field is
 *        what this loaded model's load handed back.
 * @param prepared What this handler's prepare on this loaded model handed back; NULL when the
 *        engine has no prepare or it handed back NULL.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [driver-thread | inference-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_process_fn)(const anira_engine_ctx* ctx,
                                                           void* prepared,
                                                           void* user_data);

/**
 * @brief Re-initialises the state the engine keeps per handler: for an exclusive handler
 * (ANIRA_PREPARE_EXCLUSIVE at its prepare), at the first inference of a new stream
 * (after prepare, after anira_handler_reset) and at the first inference behind a switch
 * to another variant under ANIRA_VARIANT_STATE_FRESH
 * (anira_contract_hard_set_variant_state), on the thread that runs that inference (an
 * inference thread, or the driver thread of an inline handler), with that inference's
 * context, right before its process. The boundary is the plan's: behind each of them
 * every plan of the handler is reset at its own first inference, whichever plan ran
 * first, and a plan switch inside one variant, or any switch under
 * ANIRA_VARIANT_STATE_KEEP, is none. Never for a handler whose model is stateless, whose
 * calls keep nothing between them (on the shared slots, or on the own executor of an
 * inline handler). NULL: nothing to reset.
 * @param ctx The context of the first inference of the new stream, the one whose process
 *        follows; ANIRA_ENGINE_CALL_OWN_EXECUTOR is set.
 * @param prepared What this handler's prepare on this loaded model handed back.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [driver-thread | inference-thread]
 */
typedef void (ANIRA_CALL* anira_engine_reset_fn)(const anira_engine_ctx* ctx,
                                                 void* prepared,
                                                 void* user_data);

/**
 * @brief The release function of an engine: called exactly once, when the last reference to the
 * anira_custom_engine dies (anira_custom_engine_destroy, anira_pipeline_destroy or
 * anira_handler_destroy, whichever comes last), after every unload, whether or not init
 * ever ran. No callback of the engine runs afterwards. NULL: none.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_engine_release_fn)(void* user_data);

/**
 * @brief The query function of an engine, its own GetAvailableProviders: which of the providers
 * its descriptor declares it can serve here, now (a device present, a library loaded).
 * Called before init and any number of times, by three entries only and on the thread
 * that calls them (each is [main-thread]): anira_handler_create, which asks every engine
 * of its pipeline that declares providers, also one no plan of the handler runs on, and
 * checks every candidate's provider of the engine against the answer, and
 * anira_pipeline_capabilities_backends / _edge, which report the engine's rows. No other
 * entry calls it, and no thread of anira's. anira_handler_prepare and
 * anira_handler_add_variant, which may run on another thread, never do: the handler
 * keeps the answer its create got and checks the plans against that again. It must not
 * take the core's lifecycle lock (no context, handler or thread entry) and may log. A
 * status other than ANIRA_OK fails the calling entry with it, naming the engine
 * (ANIRA_PHASE_QUERY). NULL: every declared provider is usable, the rule for an engine
 * without a query.
 * @param info The facts of the core in effect at the call (the log level, the thread counts the
 *        context asks for, the context asking); valid until the callback returns.
 * @param user_data The descriptor's user_data.
 * @param out_available Receives a bitmask over the descriptor's providers list: bit i set means
 *        providers[i] is usable here, now; a bit beyond num_providers is ignored.
 *        The mask covers the listed providers alone: ANIRA_PROVIDER_CPU is served
 *        without a bit only by a descriptor without a list, and is a listed
 *        provider like any other in a list that names it. Under the default
 *        candidate set a plan on a provider whose bit is clear is dropped; a
 *        named candidate on it is refused.
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_query_fn)(const anira_init_info* info,
                                                         void* user_data,
                                                         uint64_t* out_available);

/**
 * @brief How a custom engine passes one slot to its runtime, as the plan report states it
 * (anira_plan_slot.edge_class and reason): what anira_engine_edge_fn writes. Tier 2,
 * struct_size first, no implicit padding (LP64 16 bytes, ILP32 12). The mover follows
 * from the class: a registered engine is handed the chunk's buffer itself, so whatever
 * moves the bytes is the engine's code, ANIRA_MOVER_ENGINE for any class but
 * ANIRA_EDGE_ZERO_COPY and ANIRA_MOVER_NONE for that.
 */
typedef struct anira_engine_edge {
    /**
     * sizeof(anira_engine_edge) of the library, as anira hands the record over; the engine
     * writes within it.
     */
    uint32_t struct_size;
    /**
     * anira_edge_class: where the engine takes the slot's bytes, from the slot's memory until
     * it computes on them and back for an output. Arrives as the provider rule's for the slot's
     * direction (the same class both ways): ANIRA_EDGE_ZERO_COPY on ANIRA_PROVIDER_CPU and
     * XNNPACK; on any other provider ANIRA_EDGE_UNIFIED_TRANSFER where its device computes in
     * unified memory, ANIRA_EDGE_DEDICATED_TRANSFER where it has its own memory and
     * ANIRA_EDGE_UNKNOWN where no probe established which (the plan's
     * anira_plan_info.memory_kind). An engine that leaves it states that.
     */
    uint32_t edge_class;
    /**
     * Why the edge is what it is; NULL with nothing to say (arrives as the provider rule's for
     * the slot's direction: a device provider's names the upload of an input or the readback of
     * an output). Copied before the callback returns.
     */
    const char* reason;
} anira_engine_edge;
/**
 * @brief Zero-copy, nothing to say.
 */
#define ANIRA_ENGINE_EDGE_INIT ANIRA_INIT(anira_engine_edge, sizeof(anira_engine_edge), ANIRA_EDGE_ZERO_COPY, NULL)

/**
 * @brief The edge statement of an engine, the built-in engines' Loaded::slot_edge for a custom
 * one: how it passes each slot to its runtime, for the plan report's slot rows and the
 * contract's edge cost (anira_contract_set_edge_cost). Called on the thread of
 * anira_handler_prepare, under the core's lifecycle lock as the load is, once per slot
 * of each loaded model right after its load succeeded, inputs first, in slot order;
 * anira keeps the answers for the loaded model's life. An engine that copies a slot into
 * host memory of its own says ANIRA_EDGE_COPY; one whose device computes on the slot's
 * memory as it is (a runtime that wraps the buffer on unified memory) says
 * ANIRA_EDGE_ZERO_COPY. A status other than ANIRA_OK, or an edge_class anira_edge_class
 * does not name (ANIRA_ERROR_ENGINE), fails the load: the prepare fails with it, and the
 * load's unload is called.
 * @param loaded What the load handed back (NULL for a descriptor without a load).
 * @param is_input 1 for an input slot, 0 for an output slot.
 * @param slot The slot: the tensor's position in the model config's input or output list.
 * @param out Arrives filled with the provider rule's edge for the load's provider in the slot's
 *        direction (is_input); the engine overwrites what differs, within out->struct_size.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_engine_edge_fn)(void* loaded,
                                                        uint32_t is_input,
                                                        uint32_t slot,
                                                        anira_engine_edge* out,
                                                        void* user_data);

/**
 * @brief A custom engine, handed once to anira_custom_engine_create and copied within
 * struct_size into the refcounted anira_custom_engine, which every pipeline it is added
 * to and every handler created from them share. Tier 2: struct_size first, user_data
 * third (its offset never moves), no implicit padding (LP64 128 bytes, ILP32 76), growth
 * at the tail. The slots are listed as the processor's, from the innermost level out:
 * the per-chunk call, reset, prepare, unprepare, load, unload, init, release; then the
 * providers the engine serves and the query that says which of them are usable here;
 * then the edge statement, how the engine passes each slot to its runtime. process is
 * required; every other slot may be NULL.
 */
typedef struct anira_engine_desc {
    uint32_t struct_size;  /**< sizeof(anira_engine_desc) of the caller's header. */
    uint32_t abi_version;  /**< ANIRA_ABI_VERSION the caller compiled against. */
    /**
     * Handed to every callback as it is; never read by anira. One per engine object, shared by
     * every pipeline it is added to, every loaded model of the engine and every handler
     * prepared on one: what one loaded model keeps lives behind the loaded pointer its load
     * hands back, what one handler keeps behind the prepared pointer its prepare hands back.
     */
    void* user_data;
    /**
     * The extensions the engine reads at load, as "<host>:<kind>" strings (hosts: tensor_spec,
     * model, model_config, context, contract), copied; NULL with a count of 0 for none. They
     * join the consumed-or-fail walk of anira_handler_create and anira_handler_prepare for the
     * entries of this engine, and each consumed slot is an anira_plan_ext row whose consumer
     * reads the engine's id.
     */
    const char* const* consumed_kinds;
    uint32_t num_consumed_kinds;  /**< The length of consumed_kinds. */
    /**
     * The engine's promises, an OR of ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
     * ANIRA_ENGINE_FLAG_REALTIME_SAFE, ANIRA_ENGINE_FLAG_DYNAMIC_TIME and
     * ANIRA_ENGINE_FLAG_STATE_ALIAS; 0 promises nothing. Reported in
     * anira_plan_info.engine_flags of every plan of the engine. A bit this header does not
     * define is ANIRA_ERROR_INVALID_ARGUMENT at anira_custom_engine_create.
     */
    uint32_t flags;
    /**
     * ANIRA_PHASE_INFERENCE, on an inference thread or the driver thread of an inline handler:
     * the engine call. Required.
     */
    anira_engine_process_fn process;
    /**
     * ANIRA_PHASE_RESET: the first inference of a new stream of an exclusive handler, on the
     * thread that runs that inference, right before its process. NULL: nothing to reset.
     */
    anira_engine_reset_fn reset;
    /**
     * ANIRA_PHASE_PREPARE: once per handler and loaded model, at anira_handler_prepare, handing
     * the prepared pointer back. NULL: nothing to prepare, and prepared is NULL in every later
     * call.
     */
    anira_engine_prepare_fn prepare;
    /**
     * ANIRA_PHASE_UNPREPARE: once per successful prepare, at the handler's next
     * anira_handler_prepare and at anira_handler_destroy. NULL: none.
     */
    anira_engine_unprepare_fn unprepare;
    /**
     * ANIRA_PHASE_LOAD: once per loaded model anira pools, at anira_handler_prepare, handing
     * the loaded pointer back. NULL: nothing to load, and loaded is NULL in every later call.
     */
    anira_engine_load_fn load;
    /**
     * ANIRA_PHASE_UNLOAD: once per successful load, when the last handler holding the loaded
     * model is re-prepared or destroyed, after every unprepare of it. NULL: none.
     */
    anira_engine_unload_fn unload;
    /**
     * ANIRA_PHASE_INIT: once per engine object, at the first anira_handler_prepare that reaches
     * it, before its first load. NULL: none.
     */
    anira_engine_init_fn init;
    /**
     * ANIRA_PHASE_RELEASE: once, when the last reference to the engine object dies, after every
     * unload. NULL: none.
     */
    anira_engine_release_fn release;
    /**
     * The providers the engine serves, as strings, copied: exactly the listed ones
     * (ANIRA_PROVIDER_CPU only if the list has "cpu"); NULL with a count of 0 serves
     * ANIRA_PROVIDER_CPU alone. The enum's JSON spellings name a provider of the enum ("cpu",
     * "cuda", "webgpu", "vulkan", "directml", "coreml", "xnnpack"); the words "default" and
     * "none" are refused (ANIRA_ERROR_INVALID_ARGUMENT at anira_custom_engine_create); any
     * other string is a custom provider in the engine's own vocabulary, ANIRA_PROVIDER_CUSTOM
     * with that name wherever the pair travels (a reverse-URI name is the convention, not a
     * rule). A candidate naming a provider the list lacks is ANIRA_ERROR_NOT_SUPPORTED at
     * anira_handler_create; load may still refuse one it cannot serve at run time. Under the
     * default candidate set a neutral entry of the engine runs on the CPU path when the engine
     * serves it, else on the first listed provider. A tail field: a caller whose header ends
     * before it serves ANIRA_PROVIDER_CPU alone.
     */
    const char* const* providers;
    uint32_t num_providers;  /**< The length of providers. */
    uint32_t reserved;  /**< 0. */
    /**
     * ANIRA_PHASE_QUERY: which of providers are usable here, now, as a bitmask over the list;
     * called by anira_handler_create and by the capabilities entries
     * (anira_pipeline_capabilities_backends / _edge) alone, on their caller's thread, before
     * init and any number of times; anira_handler_prepare uses the answer create got. NULL:
     * every listed provider. A tail field: a caller whose header ends before it has no query.
     */
    anira_engine_query_fn query;
    /**
     * How the engine passes each slot to its runtime (anira_engine_edge_fn), asked once per
     * slot after each load; NULL: the provider rule for each slot's direction, zero-copy on
     * ANIRA_PROVIDER_CPU and XNNPACK and a transfer the engine makes itself on every other
     * provider, an input's upload or an output's readback (anira_pipeline_capabilities_edge). A
     * tail field: a caller whose header ends before it has no edge statement.
     */
    anira_engine_edge_fn edge;
} anira_engine_desc;
/**
 * @brief An engine without a callback and without a promise (flags 0): process must be filled
 * before anira_custom_engine_create.
 */
#define ANIRA_ENGINE_DESC_INIT ANIRA_INIT(anira_engine_desc, sizeof(anira_engine_desc), ANIRA_ABI_VERSION, NULL, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0, NULL, NULL)

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_ENGINE_H */
