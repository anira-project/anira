/*
 * anira/abi/processor.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_PROCESSOR_H
#define ANIRA_ABI_PROCESSOR_H

/**
 * @file processor.h
 * @brief The ring accessors, the processor context and the processor descriptor (section 7).
 *
 * A processor is a descriptor, not a class: anira_processor_desc names up to four phase
 * callbacks (pre_process, post_process, before_inference, after_inference), a reset, a prepare,
 * an unprepare, an init and a release function, one user_data slot and the real-time phases,
 * and is handed once to anira_pipeline_add_processor, which copies it into a refcounted
 * carrier. A pipeline holds at most one processor (a second anira_pipeline_add_processor is
 * ANIRA_ERROR_INVALID_STATE): the processor owns every phase it fills, for every slot, and
 * composes what it does not handle itself by calling the default bodies, explicitly, in its own
 * code. The processor has no name: with one per pipeline a name identifies nothing, so every
 * record about it says "the processor" and the consumer column of its anira_plan_ext rows reads
 * "processor". The callbacks are the host's; nothing about a processor is a vtable in the
 * library. One registration serves every handler created from the pipeline. init runs once per
 * registration, at the first anira_handler_prepare of a handler of the pipeline, before that
 * handler's prepare, with an anira_init_info (anira/abi/lifecycle.h: the log level and the
 * thread groups' sizes in effect, the handler's context); a refused init fails that prepare and
 * the next one calls init again. Each handler is prepared on its own: anira_handler_prepare
 * calls the processor's prepare with an anira_prepare_info (the same header: the handler, the
 * plan report, the entry count, a template of the model end of every slot, the canonical names
 * and the flags of the prepare) and keeps the prepared pointer it hands back for that handler,
 * which every phase call, the reset and the unprepare of that handler receive beside the
 * registration's user_data, as (ctx, prepared, user_data). What a processor keeps per handler
 * (its per-entry scratch, sized by num_entries) lives behind prepared, never behind user_data,
 * which two handlers of one pipeline share. unprepare runs once per successful prepare, at the
 * next anira_handler_prepare and at anira_handler_destroy, after the last phase call; release
 * once, when the last carrier dies, whether or not init ever ran. The first chunk of a new
 * stream (after prepare, after anira_handler_reset) calls the processor's reset before its
 * pre_process, on the thread that runs pre_process, with that chunk's context in
 * ANIRA_PHASE_RESET, where the accessors answer the role only and refuse a ring or a model
 * tensor: what the processor keeps between chunks (a resampler, an overlap buffer, a filter's
 * history) starts over there. The same lifecycle, with the same words, is the engine
 * descriptor's (anira/abi/engine.h). The phases of one chunk. pre_process runs on the thread
 * where the host end is produced (the thread that drives the Hard entries; under an Async
 * contract the inference thread) and takes the host end of every slot, the ring of a Streamed
 * tensor, to the MODEL tensor of that slot: the chunking and every conversion, a spectrogram
 * model's FFT included, live here, in the domain of the host end. Then, on an inference thread:
 * anira feeds the State inputs, before_inference runs, anira crosses the edge into the
 * backend's domain, the engine runs, anira crosses the edge back, after_inference runs, anira
 * captures the State outputs. Then post_process takes the model tensor of every output slot
 * back to the host end, on the thread where the host end is consumed. The edge sits directly
 * before and after the engine and is anira's: a processor never crosses a domain, and in this
 * pre-release every host end and every model tensor is host memory (ANIRA_DOMAIN_HOST, the host
 * domain a contract declares per tensor with anira_contract_set_host_domain), each model tensor
 * in its spec's dtype. One pre_process call forms exactly one chunk; a host block that holds
 * several hops forms several chunks, one call each (where the calls vary in length, one per
 * window the call runs, each the largest legal one its elements allow). Every phase callback
 * receives an anira_processor_ctx that anira fills on its own stack for the duration of the
 * call: the phase, the engine and provider of the plan the chunk was submitted under, the
 * tensor counts of the model's input and output lists, the entry the chunk occupies, and an
 * opaque frame. The tensors and the rings are not in the record: a processor asks per slot, the
 * tensor's position in the model configuration's input or output list (the order the engine
 * binds, and the one number every entry of anira_handler uses). Every accessor returns a status
 * and fills an out-parameter, reset on any status but ANIRA_OK: anira_processor_input_role and
 * anira_processor_output_role answer what the tensor is (the spec's anira_role);
 * anira_processor_input_ring and anira_processor_output_ring hand out the ring of a Streamed
 * tensor in the phase that moves it (pre_process for an input, post_process for an output);
 * anira_processor_input_tensor and anira_processor_output_tensor fill a descriptor of the model
 * end of the slot (the inputs in pre_process and before_inference, the outputs in
 * after_inference and post_process; in pre_process and post_process a State slot has no host
 * end, in the two hooks every slot answers). A slot always has a role. Asking for a ring or a
 * model tensor the slot does not have in this phase is a bug in the processor, not an answer: a
 * processor knows what a slot is, from its model config or by asking the role first, so the
 * accessor answers ANIRA_ERROR_INVALID_STATE and records it in anira_handler_rt_error with one
 * latched record per kind naming the entry, the slot and the phase, as a slot out of range is
 * recorded (ANIRA_ERROR_INVALID_ARGUMENT). The descriptor of a model end is built on every call
 * over the memory the tensor has right now (an engine may swap it between two inferences), so
 * nothing about it may be cached across calls. Further accessors may be appended in a later
 * version; the record's layout does not change for them. The rings stay inside anira: a
 * processor moves elements through the ten anira_ring accessors, which state the dtype they
 * believe the ring holds and move nothing when it is another one (nothing converts, in either
 * direction). A NULL phase slot of the descriptor means anira's default body runs for that
 * phase (anira_processor_default_pre_process pops one hop per Streamed input into its model
 * tensor, anira_processor_default_post_process pushes one hop per Streamed output; a Static
 * slot is materialised ahead of pre_process and captured behind post_process by anira itself).
 * A filled slot means the processor owns the phase for every slot with a host end and calls the
 * default itself for what it does not handle. The hop is the chunk's: where the model declares
 * a flexible window each call runs the largest legal windows its elements allow, so a slot's
 * hop varies from chunk to chunk, and it is the slot's model tensor's Time extent in this chunk
 * less the slot's overlap. anira counts: after pre_process every Streamed input ring must have
 * given up exactly the chunk's hop of the slot per channel, after post_process every Streamed
 * output ring must have gained exactly its hop. A shortfall is repaired, so the stream stays
 * aligned (the missing elements are discarded from an input ring, an output ring is topped up
 * with zeros); an excess cannot be undone. Either way anira_handler_rt_error reads
 * ANIRA_ERROR_CONFIG and one latched record names the phase, the tensor, the expected and the
 * moved count. A phase callback that returns anything but ANIRA_OK fails its chunk: the status
 * goes into anira_handler_rt_error with one latched record naming the phase, and the chunk
 * delivers zeros at its stream position (a failed pre_process is not submitted to an engine; a
 * failed before_inference or after_inference skips the rest and zeroes the model outputs; after
 * a failed post_process anira tops every Streamed output ring up to the chunk's hop with zeros,
 * because a ring cannot take a push back). In a stateless session whose processor fills
 * pre_process alone, a chunk whose block a call already missed may complete as zeros without
 * its inference (it is passed over, since no call can deliver its samples); a processor that
 * fills before_inference, after_inference or post_process exempts its session, so those phases
 * see every chunk run. The real-time promise is the descriptor's realtime_phases, per phase,
 * not an attribute of the callback type: the bit of a phase (ANIRA_PHASE_BIT(ANIRA_PHASE_*) of
 * pre_process, post_process, before_inference, after_inference or reset) says that phase
 * allocates nothing, locks nothing and blocks on nothing. anira_handler_prepare checks the
 * promise against the placement: every filled phase the contract runs on the driver thread must
 * carry its bit, else ANIRA_ERROR_CONFIG naming the phase. Under a Hard contract those are
 * pre_process, post_process and reset, and under inline execution (ANIRA_EXECUTION_INLINE)
 * before_inference and after_inference too; under an Async contract none. A promised phase that
 * is not filled is no error. anira's own side is real-time whatever the bits say: the ring
 * accessors, the eight context accessors and the two default bodies are ANIRA_NONBLOCKING, so a
 * real-time processor body is composed of nonblocking calls, and an author who wants the
 * compiler's check declares the callback [[clang::nonblocking]] (ANIRA_NONBLOCKING) themselves.
 * ticket is the job's anira_ticket under an Async contract, ANIRA_TICKET_INVALID under a Hard
 * one. variant is the variant of the chunk's plan: its index in the inference stage's list.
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
 * @brief The element type the ring stores: the ring dtype the host declared for the slot on the
 * Hard contract (anira_contract_hard_set_ring_dtype), the spec's dtype when nothing was
 * declared. The two differ only where the contract names another dtype, which a
 * processor that converts goes with; every data accessor states the dtype it believes it
 * is reading or writing.
 * @param ring A ring of the processor context, or NULL.
 * @return The ring's dtype; 0, which is no dtype, for a NULL ring.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_dtype ANIRA_CALL anira_ring_dtype(const anira_ring* ring)
                                                  ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The channel count of the ring: the extent of the Channel axis of its Streamed tensor
 * spec, 1 without one.
 * @param ring A ring of the processor context, or NULL.
 * @return The number of channels; 0 for a NULL ring.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_ring_num_channels(const anira_ring* ring)
                                                      ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The unread elements of one channel.
 * @param ring A ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @return The count; 0 for a NULL ring, and 0 with ANIRA_ERROR_INVALID_ARGUMENT recorded in
 *         anira_handler_rt_error for a channel out of range.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_available(const anira_ring* ring,
                                                 uint32_t channel) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The consumed elements of one channel the ring still retains as history: what
 * anira_ring_peek_past_block can address. 0 right after prepare or reset, growing as
 * elements are popped, bounded by the ring's capacity.
 * @param ring A ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @return The count; 0 for a NULL ring, and 0 with ANIRA_ERROR_INVALID_ARGUMENT recorded in
 *         anira_handler_rt_error for a channel out of range.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_available_past(const anira_ring* ring,
                                                      uint32_t channel) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Pops count elements of one channel into out, oldest first. Exactly count elements are
 * written: those beyond the available ones are value-initialised (zero).
 * @param ring An input ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param out Room for count elements of dtype, packed.
 * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
 * @param count Elements to pop.
 * @return count; 0 with nothing popped and nothing written for a NULL ring, a NULL out with a
 *         count above 0 (ANIRA_ERROR_INVALID_ARGUMENT recorded), a channel out of range
 *         (ANIRA_ERROR_INVALID_ARGUMENT recorded) or a dtype that is not the ring's
 *         (ANIRA_ERROR_CONFIG recorded in anira_handler_rt_error with one latched record;
 *         nothing converts).
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_pop_block(anira_ring* ring,
                                                 uint32_t channel,
                                                 void* out,
                                                 anira_dtype dtype,
                                                 size_t count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Copies the count most recently consumed elements of one channel into out without
 * popping, oldest first, so that out[count - 1] is the element popped last: the
 * receptive field of a model whose window is longer than its hop. The range is not
 * checked against anira_ring_available_past: history the ring never held reads as zero
 * after prepare or reset.
 * @param ring An input ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param out Room for count elements of dtype, packed.
 * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
 * @param count Elements of history to copy.
 * @return count; 0 with nothing written under the refusals of anira_ring_pop_block.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_peek_past_block(const anira_ring* ring,
                                                       uint32_t channel,
                                                       void* out,
                                                       anira_dtype dtype,
                                                       size_t count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Pushes count elements into one channel. A full ring overwrites its oldest elements;
 * anira sizes an output ring so that the hop of every submitted chunk always fits.
 * @param ring An output ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param in count elements of dtype, packed.
 * @param dtype The dtype of the memory at in; it must be anira_ring_dtype(ring).
 * @param count Elements to push.
 * @return count; 0 with nothing pushed for a NULL ring, a NULL in with a count above 0
 *         (ANIRA_ERROR_INVALID_ARGUMENT recorded), a channel out of range
 *         (ANIRA_ERROR_INVALID_ARGUMENT recorded) or a dtype that is not the ring's
 *         (ANIRA_ERROR_CONFIG recorded in anira_handler_rt_error with one latched record;
 *         nothing converts).
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_push_block(anira_ring* ring,
                                                  uint32_t channel,
                                                  const void* in,
                                                  anira_dtype dtype,
                                                  size_t count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Pushes count copies of one element into one channel.
 * @param ring An output ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param value One element of dtype.
 * @param dtype The dtype of the element at value; it must be anira_ring_dtype(ring).
 * @param count Copies to push.
 * @return count; 0 with nothing pushed under the refusals of anira_ring_push_block (a NULL
 *         value is the NULL in).
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_push_fill(anira_ring* ring,
                                                 uint32_t channel,
                                                 const void* value,
                                                 anira_dtype dtype,
                                                 size_t count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Drops up to count unread elements of one channel; they become history like popped
 * ones. No element crosses the call, so it takes no dtype and has no dtype refusal.
 * @param ring An input ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param count Unread elements to drop.
 * @return The elements dropped, at most the available ones; 0 for a NULL ring, and 0 with
 *         ANIRA_ERROR_INVALID_ARGUMENT recorded in anira_handler_rt_error for a channel out of
 *         range.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_discard(anira_ring* ring,
                                               uint32_t channel,
                                               size_t count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Pops num_batches overlapping windows of one channel: window b lands at out + offset +
 * b * (num_new + num_old) and holds the num_old most recently consumed elements followed
 * by num_new freshly popped ones, the batched sliding-window layout a model with an
 * input shape [num_batches, ..., num_new + num_old] expects. It pops num_batches *
 * num_new elements in all; with num_batches 1 and offset 0 it is
 * anira_ring_peek_past_block followed by anira_ring_pop_block.
 * @param ring An input ring of the processor context, or NULL.
 * @param channel The channel, below anira_ring_num_channels.
 * @param out The base of the destination, in elements of dtype: room for offset + num_batches *
 *        (num_new + num_old) elements.
 * @param dtype The dtype of the memory at out; it must be anira_ring_dtype(ring).
 * @param num_new Freshly popped elements per window.
 * @param num_old Elements of history ahead of them per window.
 * @param offset Elements to skip at out before the first window.
 * @param num_batches The number of windows.
 * @return The elements written, num_batches * (num_new + num_old); 0 with nothing popped and
 *         nothing written under the refusals of anira_ring_pop_block.
 * @par Thread contract
 * [driver-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API size_t ANIRA_CALL anira_ring_pop_windows(anira_ring* ring,
                                                   uint32_t channel,
                                                   void* out,
                                                   anira_dtype dtype,
                                                   size_t num_new,
                                                   size_t num_old,
                                                   size_t offset,
                                                   uint32_t num_batches) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief What a phase callback of a processor sees. Tier 1: 64 bytes, frozen, identical on
 * every target; no struct_size. anira fills one on its own stack per call: the record
 * and the frame it names are valid until the callback returns, and a record kept beyond
 * it must not be handed to an accessor. Every scalar but phase has the same value in all
 * four phases of a chunk. The tensors and the rings are not in the record: a processor
 * asks for them per slot through anira_processor_input_role, anira_processor_input_ring,
 * anira_processor_input_tensor and their output twins, handing over the ctx as it
 * received it. What a phase exposes: pre_process the input rings and the model's input
 * tensors (a State input has no host end and is not exposed), before_inference the input
 * tensors, after_inference the output tensors, post_process the output tensors (State
 * outputs excepted) and the output rings, reset (ANIRA_PHASE_RESET, the processor's
 * reset slot) the roles alone. Under an Async contract a job's window has no ring: its
 * host ends are views of the job's tensors (anira_processor_input_view in pre_process,
 * anira_processor_output_view in post_process), and the four phases run on the inference
 * thread that runs the window.
 */
typedef struct anira_processor_ctx {
    uint32_t phase;  /**< anira_phase: the phase this call runs in. */
    /**
     * anira_engine of the plan the chunk was submitted under; ANIRA_ENGINE_CUSTOM for a custom
     * engine, whose id anira_processor_engine reads.
     */
    uint32_t engine;
    /**
     * anira_provider of that plan; ANIRA_PROVIDER_CUSTOM for a custom provider, whose name
     * anira_processor_provider reads.
     */
    uint32_t provider;
    /**
     * The variant of that plan: its index in the inference stage's list
     * (anira_plan_info.variant). The variants of a stage have one form, so every tensor and
     * ring of the context is the same under each of them.
     */
    uint32_t variant;
    /**
     * The tensors of the model's input list, State tensors included: the slots the input
     * accessors answer for. A slot is the tensor's position in the model config's input list:
     * the number every entry of anira_handler and every row of the plan report uses.
     */
    uint32_t num_inputs;
    /**
     * The tensors of the model's output list, State tensors included: the slots the output
     * accessors answer for, each the tensor's position in the model config's output list.
     */
    uint32_t num_outputs;
    /**
     * The anira_ticket of the submitting job under an Async contract; ANIRA_TICKET_INVALID
     * under a Hard contract.
     */
    uint32_t ticket;
    /**
     * The chunk's position in the handler's chunk pool: 0 .. anira_handler_num_entries() - 1
     * (anira_prepare_info.num_entries), the same value in every phase of the chunk, its reset
     * included, reused by a later chunk once this one has completed (under an Async contract a
     * chunk of the pool of parallel chunks, which a later job reuses; the job is the ticket).
     * Chunks of one handler may be in flight on several inference threads at once, and one
     * entry holds one chunk at a time: the index of a per-chunk scratch the processor sized at
     * prepare with anira_handler_num_entries, so that what pre_process pops or computes for a
     * chunk is found again by before_inference, and what before_inference keeps is found again
     * by after_inference (the two halves of an overlap-add, for one), without an allocation.
     */
    uint32_t entry;
    /**
     * anira's own: what the accessors read. Valid for the duration of the callback. A processor
     * never dereferences it and never writes it.
     */
    ANIRA_PTR(const void, frame);
    /**
     * anira's own: what anira_processor_engine reads beside the engine field (the plan's custom
     * engine id, NULL for a built-in engine). Valid for the duration of the callback. A
     * processor reads it through the accessor and never writes it.
     */
    ANIRA_PTR(const char, engine_id);
    /**
     * anira's own: what anira_processor_provider reads beside the provider field (the plan's
     * custom provider name, NULL for a provider of the enum). Valid for the duration of the
     * callback. A processor reads it through the accessor and never writes it.
     */
    ANIRA_PTR(const char, provider_id);
    ANIRA_PTR(void, reserved_ptr2);  /**< NULL. */
} anira_processor_ctx;

/**
 * @brief Fills out with what the tensor of an input slot is: the anira_role of its spec, the
 * same answer in all four phases. It is the first question of a processor about a slot
 * it does not know from its model config: a Streamed tensor has a ring in pre_process
 * (anira_processor_input_ring) and a model end, a Static and a State tensor have their
 * model end only (anira_processor_input_tensor). Every context accessor answers the same
 * way: a status, an out-parameter filled on ANIRA_OK and reset on anything else, and
 * every status but ANIRA_OK recorded in anira_handler_rt_error with one latched record
 * per kind naming the entry, the slot and the phase, since asking for what a slot does
 * not have is the processor's bug and not an answer. A NULL ctx and a ctx without a
 * frame name no handler to record into.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's input list, below num_inputs.
 * @param out Receives the role; ANIRA_ROLE_FORCE32, which is no role, whenever the status is
 *        not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx, a ctx without a frame, a NULL
 *         out, or a slot at or beyond num_inputs (the NULL out and the slot out of range are
 *         recorded). A slot always has a role: the two role accessors never answer
 *         ANIRA_ERROR_INVALID_STATE.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_input_role(const anira_processor_ctx* ctx,
                                                             uint32_t slot,
                                                             anira_role* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with what the tensor of an output slot is: the anira_role of its spec, the
 * same answer in all four phases. A Streamed tensor has a ring in post_process
 * (anira_processor_output_ring) and a model end, a Static and a State tensor have their
 * model end only (anira_processor_output_tensor).
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's output list, below num_outputs.
 * @param out Receives the role; ANIRA_ROLE_FORCE32, which is no role, whenever the status is
 *        not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT under the refusals of
 *         anira_processor_input_role, against num_outputs.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_output_role(const anira_processor_ctx* ctx,
                                                              uint32_t slot,
                                                              anira_role* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the ring of an input slot: the ring of a Streamed tensor in
 * ANIRA_PHASE_PRE_PROCESS, the one phase that moves the input rings. The pointer is
 * valid until the callback returns, and the processor advances the ring through the
 * anira_ring accessors. In every other case the slot has no ring here, and asking for
 * one is the processor's bug: a tensor of another role has none (ask
 * anira_processor_input_role first, or know the slot from the model config), no input
 * ring is handed out in another phase than pre_process, and an Async job's window has
 * none (its host end is a view: anira_processor_input_view).
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's input list, below num_inputs.
 * @param out Receives the ring, for the ten anira_ring accessors; NULL whenever the status is
 *        not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded in anira_handler_rt_error with one
 *         latched record naming the entry, the slot and the phase, when the slot has no ring
 *         here: a Static, State or Buffer tensor in any phase, a Streamed tensor outside
 *         pre_process or under an Async contract. ANIRA_ERROR_INVALID_ARGUMENT under the
 *         refusals of anira_processor_input_role.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_input_ring(const anira_processor_ctx* ctx,
                                                             uint32_t slot,
                                                             anira_ring** out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the ring of an output slot: the ring of a Streamed tensor in
 * ANIRA_PHASE_POST_PROCESS, the one phase that moves the output rings; valid until the
 * callback returns. A tensor of another role has no ring, no output ring is handed out
 * in another phase, and an Async job's window has none (anira_processor_output_view):
 * asking is the processor's bug, as for anira_processor_input_ring.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's output list, below num_outputs.
 * @param out Receives the ring, for the ten anira_ring accessors; NULL whenever the status is
 *        not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded, when the slot has no ring here
 *         (another role than Streamed, a phase other than post_process, an Async contract);
 *         ANIRA_ERROR_INVALID_ARGUMENT under the refusals of anira_processor_input_role,
 *         against num_outputs.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_output_ring(const anira_processor_ctx* ctx,
                                                              uint32_t slot,
                                                              anira_ring** out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the model end of an input slot: the tensor the engine binds, in the
 * spec's shape, memory owned by anira in the slot's host domain (readable from the
 * descriptor's domain field), for the processor to write. Available in
 * ANIRA_PHASE_PRE_PROCESS for a Streamed and a Static input (every Static input is
 * already materialised there; a State input has no host end and is fed after
 * pre_process, so there is no model end to hand out), and in
 * ANIRA_PHASE_BEFORE_INFERENCE for a tensor of every role, State included: there every
 * State input is already fed from the handler's state value, a processor may read or
 * alter it, and what it leaves is what the engine gets. Asking in after_inference or
 * post_process, which expose the model's outputs, or for a State input in pre_process,
 * is the processor's bug. The descriptor is built by this call over the memory the
 * tensor has right now; an engine may swap that memory between two inferences, so a
 * processor asks again in every callback and keeps neither the descriptor nor its data
 * pointer across calls.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's input list, below num_inputs.
 * @param out The caller's record, filled with a borrowed descriptor (release NULL); an all-zero
 *        record, which reads as dtype 0, whenever the status is not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded in anira_handler_rt_error with one
 *         latched record naming the entry, the slot and the phase, in a phase that does not
 *         expose the model's inputs (after_inference, post_process, reset) and for a State
 *         input in pre_process. ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx, a ctx without a
 *         frame, a NULL out, or a slot at or beyond num_inputs; the NULL out and the slot out
 *         of range are recorded too.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_input_tensor(const anira_processor_ctx* ctx,
                                                               uint32_t slot,
                                                               anira_tensor* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the model end of an output slot: the tensor the engine wrote, in the
 * spec's shape, memory owned by anira in the slot's host domain. Available in
 * ANIRA_PHASE_AFTER_INFERENCE for a tensor of every role, State included (there a State
 * output is not yet captured: what the processor leaves in it is what the next inference
 * is fed), and in ANIRA_PHASE_POST_PROCESS for a Streamed and a Static output (a State
 * output was captured ahead of post_process and has no host end). Asking in pre_process
 * or before_inference, or for a State output in post_process, is the processor's bug. A
 * chunk that completed without an inference (dropped, failed) reads as zeros. The
 * descriptor is built by this call and is not kept across calls, as for
 * anira_processor_input_tensor.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's output list, below num_outputs.
 * @param out The caller's record, filled with a borrowed descriptor (release NULL); an all-zero
 *        record, which reads as dtype 0, whenever the status is not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded, in a phase that does not expose the
 *         model's outputs (pre_process, before_inference, reset) and for a State output in
 *         post_process; ANIRA_ERROR_INVALID_ARGUMENT under the refusals of
 *         anira_processor_input_tensor, against num_outputs.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_output_tensor(const anira_processor_ctx* ctx,
                                                                uint32_t slot,
                                                                anira_tensor* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the view of an input slot under an Async contract: the host end a
 * processor's pre_process reads, the part of the job's tensor the chunk's window reads,
 * in ANIRA_PHASE_PRE_PROCESS. A Streamed input's view is the window's span of the slot's
 * stream (its overlap ahead of its hop) clipped to the job: a window that starts ahead
 * of the job's first element (the zero history of a job's first window) has a view
 * shorter than its model end, at offset above 0, and a window past the job's end (a tail
 * flush) a view of a Time extent 0; a continued job's (ANIRA_JOB_STREAM_CONTINUE) is the
 * window's span of its stream's ring (anira's memory, time-major), clipped to the stream
 * likewise, which the windows of other jobs read too: the processor reads an input's
 * view and never writes it. A Buffer input's view, in a model without a Streamed tensor
 * (one inference per job), is the job's whole tensor at offset 0 (shorter than its model
 * end where ANIRA_PAD_ZEROS padded the job). The model end
 * (anira_processor_input_tensor) is zeros outside the part the view fills when
 * pre_process starts; the processor writes that part, in the spec's dtype, converting
 * from the view's (anira_handler_submit takes a tensor of another dtype than the spec's
 * for a slot with a view when the processor fills pre_process; anira never converts),
 * and anira_processor_default_pre_process copies a view of the spec's dtype. A filled
 * pre_process owns every slot with a view: none is bound in place, every one staged
 * (anira_ticket_info.input_copies). A Static input, a State input and a Buffer input
 * beside a Streamed tensor have no view: anira materialises them into every window ahead
 * of pre_process. The descriptor is built by this call over the job's memory and is the
 * processor's to read until the callback returns, never to write.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's input list, below num_inputs.
 * @param out The caller's record, filled with a borrowed descriptor of the job's memory
 *        (release NULL): the host's dtype, its planes or its memory with the byte offset
 *        moved to the view's first element, its strides written out, the Time extent the
 *        window reads; an all-zero record whenever the status is not ANIRA_OK.
 * @param offset Receives the index along the model end's Time axis that the view's first
 *        element answers (above 0 for a window that starts ahead of the job's first
 *        element); 0 for a view without a Time axis, for an empty view (a window past
 *        the job's end: Time extent 0) and whenever the status is not ANIRA_OK. NULL
 *        when the caller does not need it.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded in anira_handler_rt_error with one
 *         latched record naming the entry, the slot and the phase, for a slot without a view,
 *         in a phase other than pre_process and under a Hard contract (whose host ends are
 *         rings: anira_processor_input_ring); ANIRA_ERROR_INVALID_ARGUMENT under the refusals
 *         of anira_processor_input_tensor.
 * @par Thread contract
 * [inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_input_view(const anira_processor_ctx* ctx,
                                                             uint32_t slot,
                                                             anira_tensor* out,
                                                             int64_t* offset) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills out with the view of an output slot under an Async contract: the host end a
 * processor's post_process writes, the part of the job's destination the chunk's window
 * writes, in ANIRA_PHASE_POST_PROCESS. A Streamed output's view is the newest hop of its
 * model end at the window's stream position, from the job's head trim on
 * (anira_job_options_set_head_trim) and inside the destination: a window whose hop lies
 * ahead of the trim or past the destination has a view of a Time extent 0, and the job's
 * empty tensor is the view of an output it discards. A Buffer output's view, in a model
 * without a Streamed tensor, is the whole destination at offset 0 (the model end's Time
 * extent above it where ANIRA_PAD_ZEROS padded the job: the outputs trimmed back). The
 * processor fills the view from the model end (anira_processor_output_tensor),
 * converting to the view's dtype where it is not the spec's, and
 * anira_processor_default_post_process copies a view of the spec's dtype. A filled
 * post_process owns every slot with a view: none is bound in place. A Static output, a
 * State output and a Buffer output beside a Streamed tensor have no view: anira captures
 * them from the job's last window behind post_process.
 * @param ctx The context the phase callback received.
 * @param slot The tensor's position in the model config's output list, below num_outputs.
 * @param out The caller's record, filled with a borrowed descriptor of the job's destination
 *        (release NULL), as anira_processor_input_view fills one; an all-zero record
 *        whenever the status is not ANIRA_OK.
 * @param offset Receives the index along the model end's Time axis whose element the view's
 *        first element receives (an output's overlap ahead of its hop); 0 for a view
 *        without a Time axis, for an empty view (a window outside what the destination
 *        takes: Time extent 0) and whenever the status is not ANIRA_OK. NULL when the
 *        caller does not need it.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE, recorded, for a slot without a view, in a phase
 *         other than post_process and under a Hard contract (anira_processor_output_ring);
 *         ANIRA_ERROR_INVALID_ARGUMENT under the refusals of anira_processor_input_tensor,
 *         against num_outputs.
 * @par Thread contract
 * [inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_output_view(const anira_processor_ctx* ctx,
                                                              uint32_t slot,
                                                              anira_tensor* out,
                                                              int64_t* offset) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills the chunk's continuity (D32), what its engine call carries too: its index in its
 * stream (a Hard session's chunks since its prepare or its last reset; an Async job's
 * window in its stream) and whether a break comes ahead of it (hops a Hard session
 * dropped under overload (no free chunk), or a chunk of it that found no room on the run
 * list, failed its pre_process or found no room in its call's batch (those complete as
 * zeros); a chunk that skips its inference after it was formed (a failed
 * before_inference, a stop) is no break the next chunk carries, and one that carried the
 * bit takes it along: no engine call sees that break, only this chunk's phases that ran;
 * the first window of the continued job that reports a loss of its stream
 * (anira_ticket_info.discontinuity: the first window behind a continued job of the
 * stream that ended cancelled or failed, the stream going on)). A processor that keeps
 * state of its own across chunks starts it over at a break, if it wants to; the declared
 * state carries on as the windows that ran left it. In every phase of a chunk; a reset
 * call, which runs on no chunk, answers 0 and 0.
 * @param ctx The context the phase callback received.
 * @param sequence Receives the chunk's index in its stream, as anira_engine_ctx.sequence
 *        carries it; 0 whenever the status is not ANIRA_OK.
 * @param discontinuity Receives 1 where a break comes ahead of the chunk
 *        (ANIRA_ENGINE_CALL_DISCONTINUITY in its engine call's flags), else 0; 0
 *        whenever the status is not ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx, a ctx without a frame, or a
 *         NULL sequence or discontinuity (recorded).
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_continuity(const anira_processor_ctx* ctx,
                                                             uint32_t* sequence,
                                                             anira_bool* discontinuity) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Fills the pair of the engine of the plan the chunk was submitted under (anira_engine's
 * pair rule): the value anira_processor_ctx.engine carries, and the id
 * anira_plan_info.engine_id carries for that plan, the reverse-URI id of a custom engine
 * beside ANIRA_ENGINE_CUSTOM, NULL for a built-in engine. The id out-parameter may be
 * NULL when the caller wants the value alone. The same answer in every phase of a chunk.
 * The string is anira's, valid for the duration of the callback.
 * @param ctx The context the phase callback received.
 * @param engine Receives the plan's engine (anira_processor_ctx.engine); ANIRA_ENGINE_FORCE32,
 *        which is no engine, whenever the status is not ANIRA_OK.
 * @param engine_id Receives the custom engine's id, NULL for a built-in engine and whenever the
 *        status is not ANIRA_OK; or NULL.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx, a ctx without a frame or a
 *         NULL engine (the NULL engine is recorded).
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_engine(const anira_processor_ctx* ctx,
                                                         anira_engine* engine,
                                                         const char** engine_id) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The provider twin of anira_processor_engine: the pair of the provider of the plan the
 * chunk was submitted under (anira_plan_info.provider and provider_id), the name of a
 * custom provider beside ANIRA_PROVIDER_CUSTOM, NULL for a provider of the enum.
 * @param ctx The context the phase callback received.
 * @param provider Receives the plan's provider (anira_processor_ctx.provider);
 *        ANIRA_PROVIDER_FORCE32, which is no provider, whenever the status is not
 *        ANIRA_OK.
 * @param provider_id Receives the custom provider's name, NULL for a provider of the enum and
 *        whenever the status is not ANIRA_OK; or NULL.
 * @return As anira_processor_engine.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_provider(const anira_processor_ctx* ctx,
                                                           anira_provider* provider,
                                                           const char** provider_id) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The init function of a processor: called once per registration (per carrier), by the
 * first anira_handler_prepare of a handler of the pipeline, on its caller's thread,
 * before that handler's prepare, with the facts of the core in effect and the handler's
 * context. It may allocate and log; of anira it may call the [callback-safe] entries and
 * the context's capabilities, never an entry that takes the lifecycle lock. A status
 * other than ANIRA_OK fails that anira_handler_prepare with it ("the processor refused
 * init") and leaves the carrier uninitialised: the next prepare calls init again. NULL:
 * nothing to init. What a processor keeps for its whole registration lives behind
 * user_data, whether init filled it or the caller did before
 * anira_pipeline_add_processor.
 * @param info The record; valid until the callback returns.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_processor_init_fn)(const anira_init_info* info,
                                                           void* user_data);

/**
 * @brief The prepare function of a processor: called by anira_handler_prepare on its caller's
 * thread, once per prepare, after the plan report is built and while the handler already
 * counts as prepared (its getters answer); before the contract's warm-up pass, whose
 * inferences run its before_inference and after_inference. When the session sized again
 * after the pass has another entry count, it is unprepared and called once more with the
 * final record, inside the same anira_handler_prepare (under a MEASURED budget whose
 * figure crosses an entry boundary). It may allocate: this is where a processor sizes
 * its per-chunk scratch, one slot per entry of info->num_entries, indexed at run time by
 * anira_processor_ctx.entry, and hands it back through out_prepared, never through
 * user_data, which every handler of the pipeline shares. Of anira it may call the
 * [callback-safe] entries, the handler's getters and the two Static entries, never
 * prepare, destroy or a Hard entry. A status other than ANIRA_OK fails
 * anira_handler_prepare with that status ("the processor refused prepare") and leaves
 * the handler unprepared; unprepare is not called then.
 * @param info The record; valid until the callback returns.
 * @param user_data The descriptor's user_data.
 * @param out_prepared Starts NULL; what it holds on return is the prepared pointer every phase
 *        call, reset and unprepare of THIS handler receives (NULL is legal).
 * @par Thread contract
 * [main-thread]
 */
typedef anira_status (ANIRA_CALL* anira_processor_prepare_fn)(const anira_prepare_info* info,
                                                              void* user_data,
                                                              void** out_prepared);

/**
 * @brief A phase callback of a processor. prepared is what this handler's prepare handed back,
 * beside the registration's user_data: the per-handler scratch lives behind the former,
 * what every handler of the pipeline shares behind the latter. pre_process and
 * post_process run on the thread where the host end is produced and consumed: under a
 * Hard contract the thread that drives the Hard entries (the driver thread, or the
 * thread inside a _wait twin), under an Async contract an inference thread;
 * before_inference and after_inference run on the thread that runs the inference, around
 * the engine call and its edges: an inference thread, or under inline execution
 * (ANIRA_EXECUTION_INLINE) the driver thread. The typedef carries no real-time
 * attribute: whether a body is real-time is the processor's own promise, stated per
 * phase in anira_processor_desc.realtime_phases (ANIRA_PHASE_BIT of the phase) and
 * checked against the placement at anira_handler_prepare. A body that promises it
 * allocates nothing, locks nothing, blocks on nothing and calls of anira only the
 * [callback-safe] entries, which are ANIRA_NONBLOCKING. A phase that runs inside a
 * driver-thread entry (pre_process, post_process and reset always, the two hooks when
 * the driver thread runs the inference), or on an inference thread inside a chunk of its
 * handler's session (the two hooks otherwise), is refused every control entry of its
 * handler (anira_handler_prepare, anira_handler_add_variant,
 * anira_handler_remove_variant: ANIRA_ERROR_INVALID_STATE; anira_handler_destroy does
 * nothing); an author who wants the compiler's check declares the function
 * ANIRA_NONBLOCKING itself. In a build of anira with RealtimeSanitizer a promised phase
 * runs inside its scope on whichever thread runs it, a phase without its bit outside it.
 * Return ANIRA_OK, or any other status to fail the chunk: the status goes into
 * anira_handler_rt_error with one latched record naming the phase, and the chunk
 * delivers zeros at its stream position (the file comment has the rule per phase).
 * @param ctx The context of this call; valid until the callback returns.
 * @param prepared What this handler's prepare handed back; NULL when the processor has no
 *        prepare or it handed back NULL.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [driver-thread | inference-thread]
 */
typedef anira_status (ANIRA_CALL* anira_processor_fn)(const anira_processor_ctx* ctx,
                                                      void* prepared,
                                                      void* user_data);

/**
 * @brief The reset function of a processor: called for the first chunk of a new stream (after
 * prepare, after anira_handler_reset), before that chunk's pre_process, on the thread
 * that runs pre_process (the driver thread under a Hard contract, where a filled reset
 * needs its own promise, ANIRA_PHASE_BIT(ANIRA_PHASE_RESET) in
 * anira_processor_desc.realtime_phases; an inference thread under an Async one), and
 * never mid-stream. ctx.phase is ANIRA_PHASE_RESET and the accessors answer the role
 * only: a ring or a model tensor asked here is ANIRA_ERROR_INVALID_STATE, recorded. What
 * the processor keeps between chunks (a resampler, an overlap buffer, a filter's
 * history) starts over here; a processor whose state is the rings' alone needs none.
 * NULL: nothing to reset.
 * @param ctx The context of the chunk whose pre_process follows, its phase ANIRA_PHASE_RESET;
 *        valid until the callback returns.
 * @param prepared What this handler's prepare handed back.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [driver-thread | inference-thread]
 */
typedef void (ANIRA_CALL* anira_processor_reset_fn)(const anira_processor_ctx* ctx,
                                                    void* prepared,
                                                    void* user_data);

/**
 * @brief The unprepare function of a processor: called once per successful prepare, at the next
 * anira_handler_prepare (once the previous session is released, before the new prepare;
 * a later prepare that fails earlier unprepares the previous one all the same, since the
 * handler is unprepared afterwards), inside a prepare whose warm-up pass moved the entry
 * count (before the prepare with the final record) and at anira_handler_destroy, after
 * the last phase call of this handler. NULL: none.
 * @param prepared What the matching prepare handed back.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_processor_unprepare_fn)(void* prepared, void* user_data);

/**
 * @brief The release function of a processor: called exactly once, when the last carrier of the
 * descriptor dies, on the thread of that destroy (anira_pipeline_destroy or
 * anira_handler_destroy, whichever comes last), after every unprepare, whether or not
 * init ever ran. No callback of the processor runs afterwards.
 * @param user_data The descriptor's user_data.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_processor_release_fn)(void* user_data);

/**
 * @brief The one processor of a pipeline, handed once to anira_pipeline_add_processor and
 * copied within struct_size into a refcounted carrier that the pipeline and every
 * handler created from it share. Tier 2: struct_size first, user_data third (its offset
 * never moves), no implicit padding (LP64 112 bytes, ILP32 64), growth at the tail. The
 * slots, from the innermost level out: the four phases, reset, prepare, unprepare, init,
 * release; every per-chunk slot receives (ctx, prepared, user_data), prepare hands
 * prepared back per handler and unprepare gets it back, init runs once per registration
 * with the shared init record, the shape the engine descriptor of anira/abi/engine.h
 * shares (with its model level, load and unload, between prepare and init). The
 * processor has no name: a pipeline holds one, so a name identifies nothing, and every
 * record about it says "the processor". Its optional id names its inference hooks for
 * the model's figure (below). A NULL phase slot means anira's default body runs for that
 * phase; a filled slot means the processor owns the phase for every slot with a host end
 * and calls the default itself for what it does not handle. The descriptor carries no
 * domain: the processor works at the host end of every slot, in the host domain the
 * contract declares for that tensor (anira_contract_set_host_domain), and never crosses
 * one.
 */
typedef struct anira_processor_desc {
    uint32_t struct_size;  /**< sizeof(anira_processor_desc) of the caller's header. */
    uint32_t abi_version;  /**< ANIRA_ABI_VERSION the caller compiled against. */
    /**
     * Handed to every callback as it is; never read by anira. One per registration, shared by
     * every handler of the pipeline: what one handler keeps lives behind the prepared pointer
     * its prepare hands back.
     */
    void* user_data;
    /**
     * The extensions the processor reads at prepare, as "<host>:<kind>" strings (hosts:
     * tensor_spec, model, model_config, context, contract), copied; NULL with a count of 0 for
     * none. They join the consumed-or-fail walk of anira_handler_create and
     * anira_handler_prepare, and each consumed slot is an anira_plan_ext row whose consumer
     * reads "processor".
     */
    const char* const* consumed_kinds;
    uint32_t num_consumed_kinds;  /**< The length of consumed_kinds. */
    /**
     * The processor's real-time promise, per phase: an OR of ANIRA_PHASE_BIT(phase) over the
     * per-chunk phases whose bodies allocate nothing, lock nothing and block on nothing
     * (ANIRA_PHASE_PRE_PROCESS, ANIRA_PHASE_POST_PROCESS, ANIRA_PHASE_BEFORE_INFERENCE,
     * ANIRA_PHASE_AFTER_INFERENCE, ANIRA_PHASE_RESET); 0 promises nothing.
     * anira_handler_prepare checks the promise against the placement: every filled phase that
     * the contract runs on the driver thread must carry its bit, else prepare fails with
     * ANIRA_ERROR_CONFIG naming the phase and realtime_phases. Under a Hard contract those are
     * pre_process, post_process and reset, and under inline execution (ANIRA_EXECUTION_INLINE)
     * before_inference and after_inference too; under an Async contract none. Under
     * ANIRA_EXECUTION_AUTO a filled inference hook without its bit is no error: the handler
     * runs worker, where the hook runs on an inference thread. A promised phase that is not
     * filled is no error, and a NULL slot needs no bit (the default bodies are real-time by
     * construction). The bit of any other phase is ANIRA_ERROR_INVALID_ARGUMENT at
     * anira_pipeline_add_processor.
     */
    uint32_t realtime_phases;
    /**
     * ANIRA_PHASE_PRE_PROCESS, on the thread where the host end is produced (the driver thread
     * under a Hard contract): takes the host end of every slot to its model tensor, the
     * chunking and the conversion. A filled slot owns the phase and calls
     * anira_processor_default_pre_process itself for the slots it wants the default fill on.
     * NULL: the default body runs.
     */
    anira_processor_fn pre_process;
    /**
     * ANIRA_PHASE_POST_PROCESS, on the thread where the host end is consumed: takes the model
     * tensor of every output slot back to its host end; anira_processor_default_post_process is
     * the default push. NULL: the default body runs.
     */
    anira_processor_fn post_process;
    /**
     * ANIRA_PHASE_BEFORE_INFERENCE, on the thread that runs the inference (an inference thread;
     * the driver thread under inline execution) behind the State feed and ahead of the edge
     * into the backend's domain. NULL: not taking part.
     */
    anira_processor_fn before_inference;
    /**
     * ANIRA_PHASE_AFTER_INFERENCE, on the thread that runs the inference behind the edge out of
     * the backend's domain and ahead of the State capture. NULL: not taking part.
     */
    anira_processor_fn after_inference;
    /**
     * ANIRA_PHASE_RESET: the first chunk of a new stream, before its pre_process, on the thread
     * that runs pre_process. NULL: nothing to reset.
     */
    anira_processor_reset_fn reset;
    /**
     * Called at every anira_handler_prepare, per handler, handing the prepared pointer back;
     * NULL for none (prepared is NULL in every later call).
     */
    anira_processor_prepare_fn prepare;
    /**
     * Called once per successful prepare, at the next anira_handler_prepare and at
     * anira_handler_destroy; NULL for none.
     */
    anira_processor_unprepare_fn unprepare;
    /**
     * ANIRA_PHASE_INIT: called once per registration, by the first anira_handler_prepare of a
     * handler of the pipeline, before that handler's prepare; NULL for none.
     */
    anira_processor_init_fn init;
    /**
     * Called once, when the last carrier dies, after every unprepare; NULL for none.
     */
    anira_processor_release_fn release;
    /**
     * What the processor's before_inference and after_inference are, for the model's figure: a
     * prepare's warm-up pass times them with the engine call, so the figure of a pipeline whose
     * processor fills either hook is the model's with these hooks, and is shared by every
     * handler whose processor gives the same id (identical plugins register the same id, a
     * reverse-URI name such as "com.example.myplugin.window", and so report identical latency).
     * NULL or empty: a processor with an inference hook is told apart by its registration, so
     * each one measures its own figure; a processor without one never enters the figure's key.
     * Copied. A tail field: a caller whose header ends before it registers no id.
     */
    const char* id;
} anira_processor_desc;
/**
 * @brief A processor without a callback and without a real-time promise (realtime_phases 0).
 */
#define ANIRA_PROCESSOR_DESC_INIT ANIRA_INIT(anira_processor_desc, sizeof(anira_processor_desc), ANIRA_ABI_VERSION, NULL, NULL, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)

/**
 * @brief The default pre_process, for a processor that wants it ("call super"): for every
 * Streamed input it pops one hop per channel from the ring into the model tensor, which
 * it reads as packed row-major memory: channel c of a tensor of n elements per channel
 * starts at element c * n. Where n is the hop (the chunk's: a flexible window's varies
 * per chunk), that is the plain pop. Where n is above the hop, the receptive field of a
 * sliding-window model, the n minus hop elements at the head of the channel are the
 * ring's history (anira_ring_peek_past_block) and the hop is popped behind them. It
 * never touches a tensor of another role. Under an Async contract a job's window has
 * views instead of rings: the default copies every input's view
 * (anira_processor_input_view) into its model end at the view's offset, a view the
 * engine reads in place excepted, the model end's elements outside it being zeros
 * already. Real-time by construction: no allocation, no lock, no system call. anira runs
 * it itself, once per chunk, when the processor's pre_process slot is NULL (or the
 * pipeline has no processor).
 * @param ctx The context the processor's pre_process received.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx or a ctx of another phase than
 *         ANIRA_PHASE_PRE_PROCESS; ANIRA_ERROR_CONFIG when the ring dtype of a Streamed input
 *         is not its tensor's dtype (under an Async contract, a view's dtype), with that tensor
 *         untouched and the others filled (nothing converts: a processor that declared another
 *         ring dtype pops that ring itself, one handed a job's tensor of another dtype converts
 *         its view). The status is returned, never recorded by the default itself: a processor
 *         that returns it fails the chunk with it.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_default_pre_process(const anira_processor_ctx* ctx)
                                                                      ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The default post_process, for a processor that wants it ("call super"): for every
 * Streamed output it pushes one hop per channel from the model tensor, read as packed
 * row-major memory, into the ring, in the layout anira_processor_default_pre_process
 * gives an input: channel c's window starts at element c * window (the tensor's elements
 * per channel) and its newest hop is the window's tail, so the last hop of each
 * channel's window is pushed. An output without an overlap is a window of one hop,
 * pushed whole; with an overlap the head of the window answers older positions of the
 * stream and is not pushed. It never touches a tensor of another role. Under an Async
 * contract the default copies every output's model end, from the view's offset, into its
 * view (anira_processor_output_view), a view the engine wrote in place excepted.
 * Real-time by construction. anira runs it itself, once per chunk, when the processor's
 * post_process slot is NULL (or the pipeline has no processor).
 * @param ctx The context the processor's post_process received.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL ctx or a ctx of another phase than
 *         ANIRA_PHASE_POST_PROCESS; ANIRA_ERROR_CONFIG when the ring dtype of a Streamed output
 *         is not its tensor's dtype (under an Async contract, a view's dtype), with that ring
 *         untouched and the others pushed. The status is returned, never recorded by the
 *         default itself: a processor that returns it fails the chunk with it.
 * @par Thread contract
 * [driver-thread | inference-thread] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_processor_default_post_process(const anira_processor_ctx* ctx)
                                                                       ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_PROCESSOR_H */
