/*
 * anira/abi/handler.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_HANDLER_H
#define ANIRA_ABI_HANDLER_H

/**
 * @file handler.h
 * @brief The pipeline, the handler, the plan report and the Hard entries (section 6).
 *
 * A pipeline is a config object: one inference stage (a model configuration and its candidate
 * backends), at most one processor around it, the custom pre- and post-processing
 * (anira_pipeline_add_processor, the descriptor of anira/abi/processor.h), and the custom
 * engines of the pipeline, which the inference stage's model entries name by id
 * (anira_custom_engine_create over the descriptor of anira/abi/engine.h, then
 * anira_pipeline_add_engine), copied by anira_handler_create and destroyable right after. A
 * handler is the runtime object over one context: anira_handler_prepare takes a Hard contract,
 * validates the configuration against it, loads the models of the surviving candidates, sizes
 * the rings and builds the plan report; from then on the driver thread pumps samples through
 * the Hard entries, which are ANIRA_NONBLOCKING and never wait, and a thread that may wait
 * calls their _wait twins. A _wait twin is its bare form with double timeout_ms appended as the
 * last parameter, and nothing else differs in the signature. The entries under the bare names
 * (anira_handler_process, push_data, pop_data, their _multi forms and the _wait twins) carry
 * the Streamed tensors: they take a host block as an anira_tensor of anira/abi/tensor.h, one
 * tensor per slot: the logical shape is [channels, samples], the sample count is shape[1], the
 * dtype must be the slot's ring dtype (nothing converts) and the memory is host memory in one
 * of three descriptions, for any channel count: planar (ANIRA_TENSOR_PLANAR, one pointer per
 * channel), one block read by strides in elements (contiguous is {samples, 1}, interleaved is
 * {1, channels}), or one block with all-zero strides (packed row-major). Every description is
 * copied straight between the host memory and the ring. A descriptor is never written, an
 * output's included (the memory it names is), so a host builds its tensors once and reuses
 * them; in place is the same tensor as input and output; an empty tensor (shape[1] == 0, its
 * memory arm not read, NULL legal) leaves a slot out. release, manager_ctx and acquire are not
 * read: the memory is borrowed until the call returns. A host that holds float channel pointers
 * (float* const*, what an audio host hands out) builds one planar tensor over its pointer array
 * with anira_tensor_init_host_planar, once, and stores shape[1] before each call. Every Hard
 * entry returns an anira_status: ANIRA_OK, ANIRA_MISSED for a block the miss policy filled (a
 * success), or a failure. The delivered counts come back through a nullable size_t* delivered,
 * a pure out parameter written on every return: zeroed first, then on ANIRA_OK shape[1] of each
 * Streamed output; 0 on ANIRA_MISSED and on a failure. It is never read: the request is
 * shape[1] of the output tensor. The count of one call on a Streamed slot is what the Hard
 * contract's host blocks sized the latency and the rings for: host_block_max samples of the
 * anchor at most, scaled by its hop to the hop of every other stream. A block b may be
 * fractional on a stream (a fractional host block, or a time ratio): the host then moves a
 * sample only once a whole one has accumulated, floor(k * b) samples by its k-th call, so one
 * call carries floor(b) or ceil(b) of them (0 or 1 under 0.25, the 1 on every fourth call);
 * under a block range the floor of the blocks so far, floor(b_1 + ... + b_k), the same rule for
 * a varying block (anira_contract_hard_set_host_block_quantum). ceil(b) of host_block_max is an
 * enforced upper bound: a Streamed tensor whose shape[1] is above it, on the push side or the
 * pop side of any Hard entry, is refused with ANIRA_ERROR_INVALID_ARGUMENT before anything
 * moves (no ring is touched, nothing is submitted), recorded in anira_handler_rt_error, never
 * cut to its tail; a host declares the largest block it passes as host_block_max. A count
 * within the bound that the stream cannot cover is a miss (ANIRA_MISSED). A Buffer spec under a
 * Hard contract is ANIRA_ERROR_NOT_SUPPORTED at anira_handler_prepare: a Buffer tensor is a
 * per-job payload and arrives with the Async contract; a persistent side input under a Hard
 * contract is the Static role. A Static tensor has one description everywhere: the whole tensor
 * in the spec's shape and dtype, any dtype, a Channel axis of any extent included. The handler
 * holds its value in a store of its own, zeroed at anira_handler_create and untouched by
 * prepare and by reset: anira_handler_set_static_input writes an input, which every inference
 * submitted afterwards sees whole (it is materialised into the model's input tensor ahead of
 * the processor's pre_process); anira_handler_get_static_output reads the value the latest
 * collected inference produced (captured from the model's output tensor behind the processor's
 * post_process; a chunk that completed as zeros, dropped or failed, captures nothing). Both
 * work from create on, prepared or not, and a processor's prepare may call them. The _multi
 * forms accept such a tensor as the element of its slot, the whole tensor or an empty one, and
 * are defined as the sequence they abbreviate: set_static_input for every non-empty Static
 * input element, the streamed call over the Streamed elements, get_static_output for every
 * non-empty Static output element. A single form names a Streamed slot only. A slot number is
 * the spec's position in its list. Real-time refusals carry no anira_error: the entry returns
 * the failure status, records it in anira_handler_rt_error and logs once through the real-time
 * queue. The variants of a handler's inference stage may change while its stream runs:
 * anira_handler_add_variant builds and measures the plans of one more model of the stage's form
 * beside the stream and appends them to the plan table, and anira_handler_remove_variant takes
 * a variant's plans out and frees its models. They are control entries, like
 * anira_handler_prepare and anira_handler_destroy: one of them runs on a handler at a time (a
 * second one on another thread waits for the first), none is real-time, and one called from
 * inside a callback of another (an engine's or a processor's init, load, prepare, unprepare or
 * unload, on the thread of the running entry) is refused with ANIRA_ERROR_INVALID_STATE
 * (anira_handler_destroy then does nothing). The indices a host holds stay what they were
 * between two prepares: plans are only appended, a removed plan keeps its row, marked
 * ANIRA_PLAN_REMOVED (anira_plan_info.state), and a variant's index is never given to another
 * variant. A handler counts as a user of the core: anira_shutdown is refused while one lives.
 * In this pre-release every handler is Host-only (every backend's domain is the host's), its
 * plans are one per variant, model entry of that variant and candidate naming that entry's
 * engine and a provider it accepts (anira_pipeline_add_inference: the variants of an inference
 * stage are models of one form, which one stream runs and anira_handler_set_plan switches
 * between), an Async contract's jobs are one inference over Buffer, Static and State tensors,
 * or a stretch of a Streamed tensor's stream cut into windows (anira/abi/ticket.h), and a ring
 * dtype that differs from its spec's dtype is refused at prepare unless the pipeline's
 * processor fills the phase that moves that ring (pre_process for an input, post_process for an
 * output), since nothing in anira converts. Every tensor of either side has one declared
 * host-end domain (anira_contract_set_host_domain, default ANIRA_DOMAIN_HOST): the domain anira
 * allocates the ring, the model tensor, the Static store and, overriding the backend's domain
 * of the plans that run the pair (host memory for every backend of this pre-release), the state
 * buffers of the slot in, and the domain all four processor phases work in; the plan report's
 * slot rows carry it as from_domain of an input and to_domain of an output, against the
 * backend's domain on the other side. Anything but ANIRA_DOMAIN_HOST is
 * ANIRA_ERROR_NOT_SUPPORTED at prepare in this pre-release.
 */

#include <stddef.h>
#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>
#include <anira/abi/tensor.h>
#include <anira/abi/context.h>
#include <anira/abi/processor.h>
#include <anira/abi/engine.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief One tensor slot of one plan: the edge the plan takes for it, its class, the class an
 * allocate_* handle would have gotten, how a completion on that edge is waited for, why
 * the edge is what it is and who moves the bytes, and the role of the tensor, which
 * decides the entries that take the slot. Tier 2, struct_size first; enumerated by
 * anira_plan_report_slots at the caller's stride (a caller whose header ends before a
 * tail field gets its rows without it). In this pre-release every slot is in host
 * memory: ANIRA_DOMAIN_HOST on both sides, recipe "host"; the edge is
 * ANIRA_EDGE_ZERO_COPY, moved by nobody, where the plan's engine binds the slot's buffer
 * in place on a provider that runs over host memory (the CPU path, XNNPACK, ONNX
 * Runtime's CPU-side execution providers); ANIRA_EDGE_COPY with the reason where the
 * slot is copied inside host memory, by the engine's adapter (ANIRA_MOVER_ANIRA:
 * LibTorch's outputs, a memory-planned ExecuTorch output) or by the runtime's own API
 * (ANIRA_MOVER_ENGINE: a memory-planned ExecuTorch input); and, moved by the engine
 * (ANIRA_MOVER_ENGINE), where a device provider's runtime moves the slot's host memory
 * to its device and reads the results back itself (a GPU execution provider, a LiteRT
 * accelerator), the class the memory kind of its device gives
 * (anira_plan_info.memory_kind: ANIRA_EDGE_UNIFIED_TRANSFER on unified memory,
 * ANIRA_EDGE_DEDICATED_TRANSFER on dedicated memory, ANIRA_EDGE_UNKNOWN on unknown
 * memory, the reason saying which, what the probe saw and the slot's move: an input's
 * upload, an output's readback), the class, mover and reason the capability row of the
 * slot's direction gives that edge.
 */
typedef struct anira_plan_slot {
    uint32_t struct_size;  /**< sizeof(anira_plan_slot) of the caller's header. */
    /**
     * The slot: the tensor's position in the model config's input list (is_input) or output
     * list. One row per tensor of each list, whatever its role.
     */
    uint32_t slot;
    uint32_t is_input;  /**< 1 for an input slot, 0 for an output slot. */
    /**
     * anira_domain: where the data enters the edge, its from end as anira_edge_info names it
     * (the host's side for an input, the backend's for an output).
     */
    uint32_t from_domain;
    /**
     * anira_domain: where the data leaves the edge, its to end (the backend's side for an
     * input, the host's for an output).
     */
    uint32_t to_domain;
    uint32_t edge_class;  /**< anira_edge_class: where the edge taken moves the slot's bytes. */
    /**
     * anira_edge_class: the class a handle from anira's own allocator would get for this slot;
     * equal to edge_class on a slot in host memory, every slot of this pre-release.
     */
    uint32_t allocate_class;
    /**
     * anira_wait_strategy: how the driver thread waits for a completion on this edge, the
     * handler's driver_wait as the last prepare resolved it
     * (anira_contract_hard_set_driver_wait; SPIN_BACKOFF on WebAssembly). The inference
     * threads' wait for work is the idle wait of the thread group that runs the plan's
     * inferences: the realtime threads' (anira_context_config_realtime_idle_wait), the normal
     * threads' under a realtime ANIRA_THREADS_SHARED.
     */
    uint32_t wait_strategy;
    /**
     * The chain of domains the edge crosses, "host" for a slot in host memory; static storage
     * of the library, valid while the report is.
     */
    const char* recipe;
    /**
     * Why the edge is what it is (who moves the bytes is moved_by), or NULL when there is
     * nothing to say; valid while the report is.
     */
    const char* reason;
    /**
     * anira_role of the slot's spec: what the tensor is to the handler and which entries take
     * the slot. ANIRA_ROLE_STREAMED: the block calls (process, push_data, pop_data, their
     * _multi and _wait forms); ANIRA_ROLE_STATIC: anira_handler_set_static_input /
     * anira_handler_get_static_output or an element of a _multi form; ANIRA_ROLE_STATE: no Hard
     * entry (its position in a _multi array is the empty tensor); ANIRA_ROLE_BUFFER never
     * appears under a Hard contract, which refuses the spec at prepare. The same in every plan
     * of the report: the role is the model config's, not the plan's.
     */
    uint32_t role;
    /**
     * anira_binding: how this plan bound the slot to the engine's tensor, by name where the
     * engine's side has names (the entry's tensors record, else the canonical name) and by
     * position otherwise, checked against the spec's shape and dtype at prepare either way;
     * ANIRA_BINDING_ENGINE for a custom engine, which received the names in its load record and
     * bound itself. A tail field: a caller whose header ends before it gets its rows without
     * it.
     */
    uint32_t binding;
    /**
     * The slot's spec's dtype: the model tensor's, what the engine binds and the chunk stores.
     * A tail field: a caller whose header ends before it gets its rows without it.
     */
    anira_dtype dtype;
    /**
     * The dtype the slot's ring holds, the host end of a Streamed tensor: the spec's unless the
     * contract names another (anira_contract_hard_set_ring_dtype), which a converting processor
     * goes with; 0 for a slot without a ring (Static, State). A host tensor of another dtype is
     * refused per call. A tail field: a caller whose header ends before it gets its rows
     * without it.
     */
    anira_dtype ring_dtype;
    /**
     * anira_mover_flags bits: who executes the slot's moves, an OR of ANIRA_MOVER_ANIRA where
     * anira's own code copies the slot (an engine adapter's copy, what anira counts) and
     * ANIRA_MOVER_ENGINE where the runtime moves it (a copy its own API makes, a device
     * provider's upload and readback, a registered engine's code); ANIRA_MOVER_NONE on a
     * zero-copy edge. A tail field: a caller whose header ends before it gets its rows without
     * it.
     */
    uint32_t moved_by;
    /**
     * 1 where the slot's window was derived, its Streamed or Buffer spec declaring none
     * (anira_tensor_spec_set_window never called or given (0, 0), a model file without
     * "window"): from a fixed Time extent the window of that extent, from a dynamic one a
     * flexible window, a Streamed one reported at the smallest anchor hop; 0 for a declared
     * window and for a slot without a window. The same in every plan of the report. A tail
     * field: a caller whose header ends before it gets its rows without it.
     */
    uint32_t window_derived;
    /**
     * The window the slot runs at, in elements along its Time axis per inference: a fixed
     * window as it is, for a flexible one the smallest a call runs, the window at the smallest
     * anchor hop the model allows (each call runs the largest legal windows its elements allow,
     * up to the largest a call can hold), declared or derived alike (window_derived); for a
     * Buffer slot (Async) its effective maximum, the smaller of its window_max and the
     * contract's (anira_contract_async_set_window_max); 0 for a slot without a window (Static,
     * State, a Buffer without a Time axis or with a data-dependent one). The same in every plan
     * of the report. A tail field: a caller whose header ends before it gets its rows without
     * it.
     */
    int64_t window;
    /**
     * The elements along the Time axis the slot advances per inference: its window less the
     * overlap (for a flexible window the smallest a call runs); 0 for a slot that never
     * advances (Static, State, Buffer). The same in every plan of the report. A tail field: a
     * caller whose header ends before it gets its rows without it.
     */
    int64_t hop;
} anira_plan_slot;
/**
 * @brief Output slot 0 in host memory, zero-copy, nothing moved, no window: the defaults the
 * enumerator overwrites.
 */
#define ANIRA_PLAN_SLOT_INIT ANIRA_INIT(anira_plan_slot, sizeof(anira_plan_slot), 0u, 0u, ANIRA_DOMAIN_HOST, ANIRA_DOMAIN_HOST, ANIRA_EDGE_ZERO_COPY, ANIRA_EDGE_ZERO_COPY, ANIRA_WAIT_SPIN_BACKOFF, NULL, NULL, ANIRA_ROLE_STREAMED, ANIRA_BINDING_POSITION, 0u, 0u, ANIRA_MOVER_NONE, 0u, 0, 0)

/**
 * @brief One extension a plan consumes: where it sits (the host and the tensor or entry it is
 * attached to), its kind and the processor or adapter that takes it ("entry ->
 * libtorch"). Tier 2, struct_size first; enumerated by anira_plan_report_exts at the
 * caller's stride. The strings are valid while the report is.
 */
typedef struct anira_plan_ext {
    uint32_t struct_size;  /**< sizeof(anira_plan_ext) of the caller's header. */
    uint32_t index;  /**< The row's index within the plan's extension list. */
    /**
     * The host of the slot: "tensor_spec 'name'", "model [i]", "model_config" or "contract".
     */
    const char* host;
    const char* kind;  /**< The extension kind (its registered reverse-URI name). */
    /**
     * Who consumes it: "processor" for the pipeline's processor, else the engine's word for a
     * built-in engine's adapter ("onnxruntime", "executorch", "libtorch") or the id of a custom
     * engine.
     */
    const char* consumer;
} anira_plan_ext;
/**
 * @brief No extension.
 */
#define ANIRA_PLAN_EXT_INIT ANIRA_INIT(anira_plan_ext, sizeof(anira_plan_ext), 0u, NULL, NULL, NULL)

/**
 * @brief One plan of the report, addressed by its dense index: the variant it runs, the backend
 * it runs on and its budget. Tier 2, struct_size first; enumerated by
 * anira_plan_report_plans at the caller's stride. budget_ms is the budget of this one
 * plan: under a MEASURED budget what the warm-up pass measured for it, under an EXPLICIT
 * one the contract's figure; the Hard promise is the worst case across every plan, the
 * session sized for the largest. The warm-up fields (warmup_iterations, warmup_outcome,
 * measured_ms, median_ms) say what the pass measured, the hook fields
 * (before_inference_ms, after_inference_ms, hook_source) what the processor's two
 * inference hooks took of it, and the real-time fields (rt_factor, rt_parallel,
 * rt_verdict) whether the plan keeps up on this machine, an estimate at prepare;
 * pickup_margin_ms is the pickup margin the latency is sized with beside the budget. The
 * measured points (measured_low_window, measured_mid_window, measured_high_window and
 * their times) are the window lengths the warm-up measured, from which every window's
 * inference time is estimated: for a flexible window, whose calls vary in length, an
 * inference of the anchor's window L takes T_est(L) = max(line(L), parabola(L)), the
 * line through the low and the high point, the parabola through all three, which counts
 * only where the middle point lies above the line by more than the warm-up's stability
 * tolerance (20 % of measured_mid_ms, at least one clock step), evaluated only inside
 * [measured_low_window, measured_high_window], never extrapolated; a fixed window's one
 * window is one point. The estimate's coefficients are not in the row: they follow from
 * the points, and the prepare's Info record per plan says which estimate it is and why.
 * The rows are read at any time after the prepare.
 */
typedef struct anira_plan_info {
    uint32_t struct_size;  /**< sizeof(anira_plan_info) of the caller's header. */
    /**
     * The index of the variant in the inference stage: its position in the list
     * anira_pipeline_add_inference took, or the index anira_handler_add_variant returned. The
     * plans of a variant are consecutive rows, and the variants come in their order. A
     * variant's index is its own for the handler's life: anira_handler_remove_variant leaves a
     * gap that no later variant fills.
     */
    uint32_t variant;
    /**
     * anira_engine; ANIRA_ENGINE_CUSTOM for a custom engine, which engine_id names.
     */
    uint32_t engine;
    /**
     * anira_provider of the plan; ANIRA_PROVIDER_CUSTOM beside a provider_id.
     */
    uint32_t provider;
    /**
     * NULL for a built-in engine; the registered name of a custom engine, valid while the
     * report is.
     */
    const char* engine_id;
    /**
     * The per-inference budget of this plan in milliseconds: its warm-up figure under a
     * MEASURED budget (measured_ms: the maximum of its last four inferences), the contract's
     * figure under an EXPLICIT one. For a flexible window, whose calls vary in length, under a
     * MEASURED budget the estimate at the largest window a call runs, measured_high_ms (the
     * line's value there); the session is sized at each window for an estimate at or above
     * every plan's there (the line through the larger figure at each end, with the larger bow),
     * and each band of the contract's blocks for the largest that estimate gives a window its
     * calls can hold. For an Async plan its figure under a contract deadline (measured_ms),
     * else 0.
     */
    double budget_ms;
    /**
     * The promises of the plan's engine (the ANIRA_ENGINE_FLAG_* bits) as its loaded model
     * answers them: a custom engine's descriptor's (anira_engine_desc.flags), a built-in
     * engine's own (ANIRA_ENGINE_FLAG_DYNAMIC_TIME on the CPU path of a native build; no other
     * flag of a built-in engine, and none under WebAssembly, in this pre-release). A tail
     * field: a caller whose header ends before it gets its rows without it.
     */
    uint32_t engine_flags;
    uint32_t reserved;  /**< 0. */
    /**
     * NULL for a provider the enum names; the name of the plan's custom provider
     * (anira_provider), valid while the report is. A tail field: a caller whose header ends
     * before it gets its rows without it.
     */
    const char* provider_id;
    /**
     * anira_memory_kind: the physical memory the plan's provider computes in, as the handler's
     * context probed it at the prepare that loaded the plan's model
     * (anira_edge_info.memory_kind): the fact a device provider's slot classes follow.
     * ANIRA_MEMORY_UNIFIED on a provider that runs over host memory. A tail field: a caller
     * whose header ends before it gets its rows without it.
     */
    uint32_t memory_kind;
    /**
     * The inferences the warm-up pass ran for this plan at this prepare (those of the stored
     * measurement under ANIRA_WARMUP_OUTCOME_REUSED), for a flexible window every pass's
     * together (one per measured window length, each under the contract's warm-up rule); 0
     * without a pass. A tail field: a caller whose header ends before it gets its rows without
     * it.
     */
    uint32_t warmup_iterations;
    /**
     * What the pass measured for this plan, in milliseconds: the maximum of its last four
     * inference times (of all of them below four), each timed on the inference thread that ran
     * it (the declared state's feed and capture, the processor's before_inference and
     * after_inference, the engine call), never below one clock step; under an explicit budget
     * the observation beside the declared figure; 0 without a pass. For a flexible window the
     * figure of the pass at the largest window a call runs (measured_high_ms), as median_ms,
     * the hook fields and, of a pass that did not settle, the times its Warning names are that
     * pass's. What the processor's two hooks took of it is in before_inference_ms and
     * after_inference_ms. For a plan anira_handler_add_variant brought, whose pass does not
     * call the processor, it is the engine's pass plus the two hook times the row reports as an
     * estimate (hook_source ANIRA_HOOK_SOURCE_ESTIMATED). A tail field: a caller whose header
     * ends before it gets its rows without it.
     */
    double measured_ms;
    /**
     * The median of the same times, the jitter at a glance beside measured_ms; 0 without a
     * pass. Under ANIRA_HOOK_SOURCE_ESTIMATED the median of the engine's pass plus the same two
     * hook times. A tail field: a caller whose header ends before it gets its rows without it.
     */
    double median_ms;
    /**
     * anira_warmup_outcome: how this plan's pass ended. A tail field: a caller whose header
     * ends before it gets its rows without it.
     */
    uint32_t warmup_outcome;
    /**
     * The inferences of this plan that run at once, n: 1 for an exclusive session (a stateful
     * model, a declared State pair) and for an inline one (ANIRA_EXECUTION_INLINE), k for a
     * hybrid one (ANIRA_EXECUTION_HYBRID: 1 + the shared instances below, the driver thread's
     * executor beside them), else the shared instances of the plan's model: the max_instances
     * its variant declares, ANIRA_INSTANCES_AUTO resolved to the thread count of the group that
     * runs the handler's work and a count clamped to it. The variants of a stage declare one
     * value (anira_pipeline_add_inference), so in the rows of a prepare it is the count the
     * session is sized for and the latency is computed with; a row anira_handler_add_variant
     * appends is resolved against the thread group that runs the handler's work as it is at
     * that call. A tail field: a caller whose header ends before it gets its rows without it.
     */
    uint32_t rt_parallel;
    /**
     * The real-time factor: the plan's inference time over the anchor's hop period (T *
     * host_rate / (1000 * hop), the latency model's kappa), T being measured_ms, or budget_ms
     * without a measurement (ANIRA_RT_UNMEASURED). For a flexible window, whose calls vary in
     * length, the worst over the windows they run: the largest T_est(L) * host_rate / (1000 *
     * h) over the legal anchor hops h, L the anchor's window at h and T_est the estimate
     * through the measured points (budget_ms for every window without a measurement), usually
     * at the smallest window, where an inference's overhead weighs most. 1.0 is an inference as
     * long as the audio it produces; the plan keeps up while rt_factor / rt_parallel stays
     * below 1. For an Async plan under a contract deadline: one window's figure (measured_ms)
     * over the contract's relative deadline (a deadline of 0 counts as a nanosecond), 1.0 a
     * window as long as the deadline; 0 without a figure. A tail field: a caller whose header
     * ends before it gets its rows without it.
     */
    double rt_factor;
    /**
     * anira_rt_verdict: the thresholds applied to rt_factor / rt_parallel (below 0.75
     * comfortable, below 1 marginal, else not real-time; hybrid execution's too, of its k
     * parallel inferences, unless the driver thread's share against the resolved driver_ratio
     * is worse: the worse of the two), under inline execution to the inline load (below the
     * resolved driver_ratio comfortable, below 1 marginal, else not real-time:
     * anira_rt_verdict), or ANIRA_RT_UNMEASURED without a measurement. For an Async plan the
     * thresholds applied to rt_factor itself (a job runs one window at least, whatever
     * parallel; a job of n windows takes about ceil(n / rt_parallel) of them), and
     * ANIRA_RT_UNMEASURED without a figure. A host that plays live holds a NOT_REALTIME plan
     * until its user agrees, and never gates an offline render. A tail field: a caller whose
     * header ends before it gets its rows without it.
     */
    uint32_t rt_verdict;
    uint32_t reserved2;  /**< 0. */
    /**
     * anira_plan_state: ANIRA_PLAN_READY, or ANIRA_PLAN_REMOVED for a plan of a variant
     * anira_handler_remove_variant took out, whose row stays at its index with what it said. A
     * tail field: a caller whose header ends before it gets its rows without it.
     */
    uint32_t state;
    uint32_t reserved3;  /**< 0. */
    /**
     * What the processor's own before_inference took inside the inferences measured_ms is taken
     * from, in milliseconds: the maximum of the hook's time over the same last four inferences
     * (of all of them below four). The time is the call of the processor's function alone,
     * taken on the inference thread around it; anira's feed of a declared state ahead of the
     * hook is not in it. As the clock gave it, not raised to the clock step. The maxima of
     * measured_ms and of the two hooks may come from different inferences: measured_ms is at
     * least each hook's time, and not always at least their sum. 0 for a hook the processor
     * does not fill, for a filled hook faster than one clock step, and wherever hook_source is
     * ANIRA_HOOK_SOURCE_NONE. Under ANIRA_HOOK_SOURCE_ESTIMATED (a plan
     * anira_handler_add_variant brought) not a time of this plan: the largest
     * before_inference_ms over the handler's ready plans that have hook times. pre_process and
     * post_process run on the driver thread, outside the inference time, and are in no figure
     * of the row. A tail field: a caller whose header ends before it gets its rows without it.
     */
    double before_inference_ms;
    /**
     * The same for the processor's own after_inference; anira's capture of a declared state
     * behind the hook is not in it. A tail field: a caller whose header ends before it gets its
     * rows without it.
     */
    double after_inference_ms;
    /**
     * anira_hook_source: where before_inference_ms and after_inference_ms come from;
     * ANIRA_HOOK_SOURCE_NONE where the row has none. A tail field: a caller whose header ends
     * before it gets its rows without it.
     */
    uint32_t hook_source;
    /**
     * anira_execution: where this plan's inferences run since the last prepare:
     * ANIRA_EXECUTION_WORKER (on an inference thread), ANIRA_EXECUTION_INLINE (on the driver
     * thread, inside the Hard entry that completes the hop) or ANIRA_EXECUTION_HYBRID (as
     * inline, a call's inferences shared with the inference threads, collected the calls later
     * the latency allows), never ANIRA_EXECUTION_AUTO, which the prepare resolved to worker or
     * inline. The handler's, the same in every row of a report and what
     * anira_handler_get_execution answers; a plan anira_handler_add_variant adds carries it,
     * and a removed plan's row keeps what it said. A tail field: a caller whose header ends
     * before it gets its rows without it.
     */
    uint32_t execution;
    /**
     * The pickup margin the plan's latency is sized with, in milliseconds: under
     * ANIRA_EXECUTION_WORKER and ANIRA_EXECUTION_HYBRID, where the inference threads run the
     * plan's inferences, an idle inference thread's worst pickup under the idle wait of the
     * thread group that runs the plan's inferences (the core's first context's:
     * anira_context_config_set_realtime_idle_wait, or anira_context_config_set_normal_idle_wait
     * under a realtime ANIRA_THREADS_SHARED), which the latency counts once per call as a delay
     * of a job's start beside the inference time; 0 under ANIRA_EXECUTION_INLINE, whose call
     * runs its inferences itself. It costs no throughput: rt_factor and a worker plan's verdict
     * leave it out, and a hybrid plan's verdict counts it once in the driver thread's share.
     * The handler's, the same in every row of a report; a plan anira_handler_add_variant adds
     * carries it, and a removed plan's row keeps what it said. A tail field: a caller whose
     * header ends before it gets its rows without it.
     */
    double pickup_margin_ms;
    /**
     * The smallest window the warm-up measured, the anchor's window in anchor elements: for a
     * flexible window, whose calls vary in length, the smallest legal window; for a fixed
     * window its one window, which measured_high_window repeats (an Async plan's: the anchor's
     * one window, 0 for a model without an anchor); 0 without a measurement (no pass and no
     * stored figure: ANIRA_RT_UNMEASURED). A reused figure (ANIRA_WARMUP_OUTCOME_REUSED) brings
     * the points it was measured with. A tail field: a caller whose header ends before it gets
     * its rows without it.
     */
    int64_t measured_low_window;
    /**
     * The middle window the warm-up measured, the anchor's window in anchor elements: for a
     * flexible window the legal window nearest the middle of measured_low_window and
     * measured_high_window (the lower of two equally near), the point that decides between the
     * line and the curve; 0 for a fixed window, for a flexible one with no legal window between
     * its two ends, and without a measurement. A tail field: a caller whose header ends before
     * it gets its rows without it.
     */
    int64_t measured_mid_window;
    /**
     * The largest window the warm-up measured, the anchor's window in anchor elements: for a
     * flexible window the largest window a call runs (fewer anchor elements than the smallest
     * legal window may wait beside a block of host_block_max), measured first, which primes the
     * engine's memory for the largest; for a fixed window its one window; 0 without a
     * measurement. A tail field: a caller whose header ends before it gets its rows without it.
     */
    int64_t measured_high_window;
    /**
     * What the warm-up measured at measured_low_window, in milliseconds: the figure of that
     * window's pass, the maximum of its last four inference times, as measured_ms is of the
     * largest window's (for a plan anira_handler_add_variant brought, with the hooks' estimate
     * added, hook_source ANIRA_HOOK_SOURCE_ESTIMATED); 0 without a measurement. A tail field: a
     * caller whose header ends before it gets its rows without it.
     */
    double measured_low_ms;
    /**
     * What the warm-up measured at measured_mid_window, in milliseconds, as measured_low_ms; 0
     * without that point. The estimate is the curve where it lies above the line through the
     * two ends by more than 20 % of itself (at least one clock step). A tail field: a caller
     * whose header ends before it gets its rows without it.
     */
    double measured_mid_ms;
    /**
     * What the warm-up measured at measured_high_window, in milliseconds, as measured_low_ms:
     * measured_ms, and under a MEASURED budget budget_ms; 0 without a measurement. A tail
     * field: a caller whose header ends before it gets its rows without it.
     */
    double measured_high_ms;
} anira_plan_info;
/**
 * @brief No plan.
 */
#define ANIRA_PLAN_INFO_INIT ANIRA_INIT(anira_plan_info, sizeof(anira_plan_info), 0u, ANIRA_ENGINE_NONE, ANIRA_PROVIDER_NONE, NULL, 0.0, 0u, 0u, NULL, ANIRA_MEMORY_UNKNOWN, 0u, 0.0, 0.0, ANIRA_WARMUP_OUTCOME_NONE, 0u, 0.0, ANIRA_RT_UNMEASURED, 0u, ANIRA_PLAN_READY, 0u, 0.0, 0.0, ANIRA_HOOK_SOURCE_NONE, ANIRA_EXECUTION_AUTO, 0.0, 0, 0, 0, 0.0, 0.0, 0.0)

/**
 * @brief The variant of an anira_plan_query that matches every variant (0 is a variant: the
 * first of the inference stage).
 */
#define ANIRA_VARIANT_ANY 0xffffffffu

/**
 * @brief What anira_plan_report_find looks for: every field names one property a plan must
 * have, or matches every plan. variant is ANIRA_VARIANT_ANY or a variant index. backend
 * names the engine (ANIRA_ENGINE_NONE: any engine; ANIRA_ENGINE_CUSTOM with engine_id:
 * the custom engine of that id) and the provider (ANIRA_PROVIDER_NONE: any provider;
 * ANIRA_PROVIDER_CUSTOM with provider_id: the custom provider of that name), each axis
 * under the pair rule of anira_engine and anira_provider. Tier 2, struct_size first, as
 * is backend's own: a caller whose header ends before a field, or whose backend record
 * ends before engine_id or provider_id, gets that field read as ANIRA_PLAN_QUERY_INIT
 * holds it (any). An input; anira never writes it.
 */
typedef struct anira_plan_query {
    uint32_t struct_size;  /**< sizeof(anira_plan_query) of the caller's header. */
    uint32_t variant;  /**< The variant index of the inference stage, or ANIRA_VARIANT_ANY. */
    /**
     * The engine and the provider; ANIRA_ENGINE_NONE and ANIRA_PROVIDER_NONE match every engine
     * and every provider.
     */
    anira_backend_id backend;
} anira_plan_query;
/**
 * @brief Every plan: any variant, any engine, any provider.
 */
#define ANIRA_PLAN_QUERY_INIT ANIRA_INIT(anira_plan_query, sizeof(anira_plan_query), ANIRA_VARIANT_ANY, {sizeof(anira_backend_id), ANIRA_ENGINE_NONE, ANIRA_PROVIDER_NONE, NULL, NULL})

/**
 * @brief Creates an empty pipeline. A pipeline holds exactly one inference stage
 * (anira_pipeline_add_inference) and at most one processor, the custom pre- and
 * post-processing (anira_pipeline_add_processor). Value-like: copied by
 * anira_handler_create, destroyable right after; the copy shares the carrier of the
 * processor and the custom engines added to it.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_create(anira_pipeline** out,
                                                        anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Adds the inference stage: the variants and the candidate backends. A variant is a
 * model of the stage's one form: the variants differ in what they compute (other
 * weights, another training of one architecture) and in nothing the stream can see, so
 * one handler loads and measures them together, runs them in one stream and switches
 * between them while audio runs, as it switches backends (anira_handler_set_plan). The
 * form rule, checked at anira_handler_create on the configurations alone and at
 * anira_handler_prepare under the contract (ANIRA_ERROR_CONFIG naming the variant, the
 * property and both values, and for a tensor's property the side, the slot and the
 * tensor's canonical name): every variant has the first one's number of tensors per side
 * and, at every position, its role, canonical name, dtype, resolved extents, channel
 * count, window in effect (minimum, maximum, overlap and the window it runs at), hop and
 * Time axis; its anchor and the range of anchor hops a call may run; its State pairs;
 * whether its handler is exclusive (a stateful model or a declared State pair); and,
 * unless the handler is exclusive, its max_instances. The comparison is on the resolved
 * quantities, so two files that spell one window differently are variants; max_instances
 * alone is compared as declared, before the pool resolves it (ANIRA_INSTANCES_AUTO
 * matches ANIRA_INSTANCES_AUTO alone): the latency is computed for one instance count,
 * and a variant with fewer instances would run below it. An exclusive handler runs one
 * inference at a time whatever its variants declare, so the value is not compared there.
 * Free per variant: its model entries (engines, providers, files or bytes), their
 * layouts and tensor binding names, its extensions, default_engine and default_provider
 * and the internal latency. A model of another form is another handler. One difference
 * only warns: the handler reports the largest internal latency per output over the
 * variants, and a variant with less plays that many samples early (one Warning at
 * prepare naming the variants and the figures). One plan is compiled per variant, model
 * entry of that variant and candidate that names its engine and a provider it accepts
 * (anira_handler_prepare; the plan table is in variant order, then entry order and,
 * within an entry, candidate order, an equal provider once), so one entry under two
 * providers of its engine is two plans, and two variants on one backend are two plans,
 * which anira_handler_set_plan switches between; a candidate without an entry is not a
 * plan and not an error; a variant whose entries match no candidate is
 * ANIRA_ERROR_CONFIG at anira_handler_create, naming the variant. Every variant stays
 * loaded for as long as the handler is prepared. The structure of every variant (axes,
 * roles, windows, layouts, the engines of the named candidates against this build, the
 * extensions on the model and its specs) is checked at anira_handler_create; the
 * contract rules at prepare. A custom engine is part of this inference stage and never a
 * processor of its own: it is one more implementation a candidate's engine_id resolves
 * to, added to the pipeline with anira_pipeline_add_engine (before or after this call),
 * and its call runs in ANIRA_PHASE_INFERENCE like a built-in engine's; an entry whose id
 * no engine of the pipeline serves is ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create:
 * every custom id, anira.v2.custom included, needs an engine on the pipeline.
 * @param pipeline The pipeline.
 * @param variants The model configurations the stage may run, copied, in the order that numbers
 *        them (anira_plan_info.variant): one, or several models of one form.
 * @param num_variants The number of variants, at least 1.
 * @param candidates The candidate backends, copied, or NULL (with num_candidates 0) for the
 *        default set: every engine this build carries on ANIRA_PROVIDER_CPU, every
 *        custom engine an entry names (ANIRA_ENGINE_CUSTOM with its id), and every
 *        provider a model entry is pinned to, on that entry's engine, over the
 *        entries of every variant. Under it every entry is one plan: a pinned entry
 *        on its pin, a neutral one on its engine's home provider, ANIRA_PROVIDER_CPU
 *        for a built-in engine and for a custom engine that serves it (no providers
 *        list, or "cpu" in it), else the custom engine's first listed provider.
 *        Under the default set a model entry for an engine this build lacks is
 *        skipped, not refused, and a plan whose provider its engine cannot use here
 *        (a built-in engine's provider the context's capabilities lack, a custom
 *        engine's declared provider its query cleared) is dropped at
 *        anira_handler_create and anira_handler_prepare, with its entry when no plan
 *        of the entry is left; a variant left with no plan is ANIRA_ERROR_CONFIG.
 *        Name a candidate to have it checked: a named candidate the engine cannot
 *        serve here is refused. A candidate names a built-in engine by its value or
 *        a custom engine as ANIRA_ENGINE_CUSTOM with its id; ANIRA_ENGINE_NONE names
 *        no engine. A candidate's provider (a value of the enum, or
 *        ANIRA_PROVIDER_CUSTOM with a provider_id for a custom one; never
 *        ANIRA_PROVIDER_NONE) is what its plans run on: a model entry without a pin
 *        runs on it, a pinned entry on its pin alone (a candidate naming another
 *        provider skips it); its syntax is checked here (a known value on both axes
 *        and the pair rule of anira_engine and anira_provider), whether the engine
 *        serves it at anira_handler_create.
 * @param num_candidates The number of candidates; 0 with a NULL list.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline, a NULL or empty variant
 *         list, a NULL entry in it, a NULL candidates with num_candidates above 0, a candidate
 *         whose struct_size is below the record's head or unlike the first candidate's (the
 *         array's one stride), or a candidate whose engine is neither a built-in engine nor
 *         ANIRA_ENGINE_CUSTOM, whose provider is ANIRA_PROVIDER_NONE or no value of
 *         anira_provider, or whose pair breaks the pair rule of anira_engine and anira_provider
 *         (an id beside a value other than CUSTOM, CUSTOM without an id, an empty provider_id,
 *         a custom engine id without a '.'); ANIRA_ERROR_CONFIG for a second inference stage.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_add_inference(anira_pipeline* pipeline,
                                                               const anira_model_config* const* variants,
                                                               uint32_t num_variants,
                                                               const anira_backend_id* candidates,
                                                               uint32_t num_candidates,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Sets the pipeline's one processor: the descriptor is copied into a refcounted carrier,
 * which the pipeline and every handler created from it share, and release fires exactly
 * once, when the last of them is destroyed, after every unprepare. One registration,
 * prepared per handler: every anira_handler_prepare calls the processor's prepare with
 * an anira_prepare_info and keeps the prepared pointer it hands back for that handler,
 * which its phase calls, its reset and its unprepare receive beside user_data (two
 * handlers of one pipeline never share a prepared pointer; user_data they do). A
 * pipeline holds at most one processor, and the processor owns every phase it fills for
 * every slot (it composes what it does not handle itself by calling the default bodies);
 * a second call is refused. The order relative to anira_pipeline_add_inference means
 * nothing. A refused call creates no carrier and never calls release. The descriptor is
 * 104 bytes on LP64 and 60 on ILP32 without implicit padding; its slots, from the
 * innermost level out: the four phases, reset, prepare, unprepare, init, release; init
 * runs once per registration, at the first anira_handler_prepare of a handler of the
 * pipeline, with an anira_init_info.
 * @param pipeline The pipeline.
 * @param desc The processor; min(struct_size, sizeof(anira_processor_desc)) bytes are copied,
 *        with the consumed kinds, so the record and its strings may die when the call
 *        returns. The slots a shorter struct_size does not cover read as in
 *        ANIRA_PROCESSOR_DESC_INIT.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE when the pipeline already has a processor;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline or desc, a struct_size below the
 *         three leading slots {struct_size, abi_version, user_data}, a flags bit this header
 *         does not define, or a NULL consumed_kinds (or a NULL entry in it) with a count above
 *         0; ANIRA_ERROR_ABI_VERSION for an abi_version this library does not serve
 *         (anira_check_abi).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_add_processor(anira_pipeline* pipeline,
                                                               const anira_processor_desc* desc,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Creates a custom engine: the id and the descriptor are copied into a refcounted
 * object, which anira_pipeline_add_engine adds to any number of pipelines. The object is
 * the engine's identity and the id its name, both fixed for the object's life: handlers
 * running the same object on an equal model configuration share one loaded model (one
 * load), whichever pipelines they come from; two objects never share one, even under one
 * id over the same callbacks and user_data, though they share the model's figure under
 * it (engine_id). The handle holds one reference and may be destroyed right after the
 * last anira_pipeline_add_engine; release fires exactly once, when the last reference
 * dies (the handle, the pipelines, their handlers, the loaded models), after every
 * unload. A refused call creates nothing and never calls release.
 * @param engine_id The engine's id, copied: the reverse-URI name model entries name the engine
 *        by (anira_model_config_add_model_path with ANIRA_ENGINE_CUSTOM), which
 *        anira_backend_id.engine_id, the plan report and every message about the
 *        engine carry; it must contain a '.', and the prefix "anira." is anira's own,
 *        with one exception: "anira.v2.custom", the id anira/compat/v2.hpp creates a
 *        2.x custom backend under, legal like any other id (a 2.x model file's
 *        "CUSTOM" row names it). The id belongs to the engine, in every pipeline it
 *        is added to, and is unique per pipeline (anira_pipeline_add_engine), not per
 *        process: two engine objects may carry one id in two pipelines. They share
 *        the model's figure, which a prepare's warm-up pass measures (identical
 *        plugins report the same latency), so an id names one implementation;
 *        "anira.v2.custom", which names every 2.x custom backend, is the exception,
 *        its figures kept per engine object.
 * @param desc The engine; min(struct_size, sizeof(anira_engine_desc)) bytes are copied, with
 *        the consumed kinds, so the record and its strings may die when the call returns.
 *        The slots a shorter struct_size does not cover read as in ANIRA_ENGINE_DESC_INIT.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL engine_id, desc or out, an id
 *         without a '.' or with the prefix "anira." ("anira.v2.custom" excepted), a struct_size
 *         below the three leading slots {struct_size, abi_version, user_data}, a flags bit this
 *         header does not define, a NULL process, a NULL consumed_kinds (or a NULL entry in it)
 *         with a count above 0, or a NULL providers (or a NULL or empty entry in it) with a
 *         count above 0; ANIRA_ERROR_ABI_VERSION for an abi_version this library does not serve
 *         (anira_check_abi).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_custom_engine_create(const char* engine_id,
                                                             const anira_engine_desc* desc,
                                                             anira_custom_engine** out,
                                                             anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Drops the handle's reference (or frees a detached handle). The pipelines the engine
 * was added to and the handlers created from them keep theirs; release fires here when
 * no one holds the engine any more.
 * @param engine The handle; NULL is a no-op.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_custom_engine_destroy(anira_custom_engine* engine) ANIRA_NOEXCEPT;

/**
 * @brief Detaches the handle from the engine's lifetime: from now on the handle keeps the
 * engine alive no longer and names it for anira_pipeline_add_engine only while a
 * pipeline, a handler created from one or a loaded model holds it; once they are gone
 * the engine is released and the addition is ANIRA_ERROR_INVALID_STATE.
 * anira_custom_engine_destroy still frees the handle. For a caller that keeps a handle
 * to add the engine to pipelines yet to come without keeping it alive itself
 * (anira.hpp's Engine object does, so that one object has one C engine for as long as
 * anything holds it). A handle nothing else holds the engine through is released here.
 * @param engine The handle; NULL, or a handle detached already, is a no-op.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_custom_engine_detach(anira_custom_engine* engine) ANIRA_NOEXCEPT;

/**
 * @brief Adds a custom engine to the pipeline, under the id it was created with
 * (anira_custom_engine_create): the pipeline's model entries name it so. The engines of
 * one pipeline have distinct ids. Legal before or after anira_pipeline_add_inference; a
 * handler copies the pipeline at anira_handler_create, so a later addition does not
 * reach that handler. An added engine no entry names is not a plan and not an error; an
 * entry whose id no engine of the pipeline has is ANIRA_ERROR_NOT_SUPPORTED at
 * anira_handler_create, naming the id.
 * @param pipeline The pipeline.
 * @param engine The engine; the pipeline takes a reference, so the handle may be destroyed
 *        right after.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL pipeline or engine;
 *         ANIRA_ERROR_INVALID_STATE when the pipeline already has an engine with the engine's
 *         id, this engine or another, or when a detached handle's engine was released
 *         (anira_custom_engine_detach). A refused call takes no reference.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_add_engine(anira_pipeline* pipeline,
                                                            const anira_custom_engine* engine,
                                                            anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The backends usable here for a handler of this pipeline on this context: the context's
 * rows first (anira_capabilities_backends: the built-in engines on the providers their
 * runtimes report, as the last anira_context_probe left them), then, for every custom
 * engine added to the pipeline, in the order they were added, one row per provider
 * usable here: ANIRA_PROVIDER_CPU alone for a descriptor without a providers list, else
 * each provider of the list whose query bit is set (anira_engine_query_fn; every listed
 * provider for an engine without a query), engine ANIRA_ENGINE_CUSTOM with the engine's
 * id in engine_id. Every call runs the custom engines' queries; the built-in rows are
 * refreshed by anira_context_probe alone. The strings point into the pipeline's engines
 * (engine_id, a custom provider's provider_id) and into the context's store (a built-in
 * engine's provider_id): valid until the pipeline is destroyed and until the context's
 * next probe. Stride-explicit enumeration: min(element_size, the library's record size)
 * bytes are written per element.
 * @param pipeline The pipeline whose custom engines are asked.
 * @param context The context whose probed rows lead the list.
 * @param element_size sizeof(anira_backend_id) of the caller's header, the stride of out.
 * @param count In: the capacity of out in elements; out: the number of backends.
 * @param out Receives the rows at the caller's stride, or NULL to ask for the count only.
 * @return ANIRA_OK, ANIRA_INCOMPLETE for a short buffer, ANIRA_ERROR_INVALID_ARGUMENT for a
 *         NULL pipeline, context or count or an element_size below the struct_size slot, or the
 *         status a custom engine's query returned when it failed.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_capabilities_backends(const anira_pipeline* pipeline,
                                                                       const anira_context* context,
                                                                       uint32_t element_size,
                                                                       uint32_t* count,
                                                                       anira_backend_id* out) ANIRA_NOEXCEPT;

/**
 * @brief One row of the edge registry a handler of this pipeline sees on this context, by its
 * two ends: where no end names an engine id, the context's row
 * (anira_capabilities_edge); where one does, the pipeline's rows of its custom engines:
 * for a custom engine added to the pipeline, on a provider usable here (its query runs,
 * as anira_pipeline_capabilities_backends runs it), the edge from ANIRA_DOMAIN_HOST to
 * the engine and the edge from the engine back to ANIRA_DOMAIN_HOST, each by the
 * provider rule for its direction (the same class and mover, each its direction's
 * reason): zero-copy to and from ANIRA_PROVIDER_CPU and XNNPACK, the CPU providers host
 * memory reaches without a copy; to and from every other provider a move the engine
 * makes itself (ANIRA_MOVER_ENGINE) whose class follows the memory kind of the
 * provider's device as the context probes it (memory_kind; ANIRA_EDGE_UNIFIED_TRANSFER
 * on unified memory, ANIRA_EDGE_DEDICATED_TRANSFER on dedicated memory,
 * ANIRA_EDGE_UNKNOWN on unknown memory), the reason saying the engine declared the
 * provider and its query reported it usable, and the memory kind with what the probe
 * saw. Only the row asked is probed. The row is copied as anira_capabilities_edge copies
 * it. The strings' lifetime is anira_pipeline_capabilities_backends's, the reason's the
 * context's.
 * @param pipeline The pipeline whose custom engines are asked.
 * @param context The context whose edge registry answers for a built-in engine.
 * @param edge In: the two ends of the edge asked for, as anira_capabilities_edge takes them (a
 *        custom engine by its engine id beside ANIRA_ENGINE_CUSTOM, a custom provider by
 *        its provider id beside ANIRA_PROVIDER_CUSTOM); out: the row, written within the
 *        caller's struct_size.
 * @return ANIRA_OK with the row; ANIRA_ERROR_EDGE_UNREACHABLE when neither registry has a row
 *         with those ends (*edge untouched: a custom engine the pipeline does not add, a
 *         provider it does not declare or its query cleared, a domain other than the host's,
 *         two domain ends, two backend ends); ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument
 *         or a struct_size below the baseline record (anira_capabilities_edge); or the status a
 *         custom engine's query returned when it failed.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_pipeline_capabilities_edge(const anira_pipeline* pipeline,
                                                                   const anira_context* context,
                                                                   anira_edge_info* edge) ANIRA_NOEXCEPT;

/**
 * @brief Destroys a pipeline; handlers created from it keep their copy. The release function of
 * a processor fires here when no handler shares its carrier any more, and a custom
 * engine's when neither its handle, another pipeline, a handler nor a loaded model holds
 * it any more.
 * @param pipeline The handle; NULL is a no-op.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_pipeline_destroy(anira_pipeline* pipeline) ANIRA_NOEXCEPT;

/**
 * @brief Creates a handler over a context from a pipeline, copying everything: the three
 * handles may be destroyed when the call returns. Validates the structure of every
 * variant and that each has the form of the first (the form rule of
 * anira_pipeline_add_inference, on the configurations alone, the range of anchor hops
 * included, which depends on the model alone; anira_handler_prepare compares again under
 * the contract), walks the extensions on each model and its specs, checks the named
 * candidates against this build (a named candidate whose engine is not in the build is
 * ANIRA_ERROR_NOT_SUPPORTED, and so is an entry whose custom id no engine of the
 * pipeline serves; under the default candidate set an entry for an absent engine is
 * skipped, and a variant left with no entry is ANIRA_ERROR_CONFIG) and checks every
 * plan's provider against what its engine serves: a built-in engine's against this
 * context's capabilities (anira_capabilities_backends, what its runtime reports), a
 * custom engine's against its descriptor's providers list (a descriptor without one
 * serves ANIRA_PROVIDER_CPU alone); a provider the engine does not serve is
 * ANIRA_ERROR_NOT_SUPPORTED naming the entry, the engine, the provider and the served
 * list (the engine's load may still refuse one at prepare, a device missing at run
 * time). Models are loaded at anira_handler_prepare in this pre-release, so a file that
 * will not load is reported there. The handler is unprepared until prepare succeeds:
 * every Hard entry returns 0 with ANIRA_ERROR_NOT_PREPARED in anira_handler_rt_error.
 * The handler counts as a user of the core until destroy.
 * @param context The context the handler runs on; the handler adds a reference and drops it at
 *        destroy.
 * @param pipeline The pipeline, copied.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL context, pipeline or out;
 *         ANIRA_ERROR_CONFIG for a pipeline without an inference stage, a variant that breaks a
 *         structural rule, one no candidate matches, or one of another form than the first (the
 *         message names the tensor or entry, and the variant when the stage has several);
 *         ANIRA_ERROR_NOT_SUPPORTED for what anira's runtime cannot do in this pre-release, a
 *         candidate's engine this build lacks or a plan's provider its engine does not serve
 *         among it; ANIRA_ERROR_EXTENSION_UNKNOWN or ANIRA_ERROR_EXTENSION_UNCONSUMED for an
 *         extension on the model or a spec that this build does not know or nothing consumes.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_create(anira_context* context,
                                                       const anira_pipeline* pipeline,
                                                       anira_handler** out,
                                                       anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Destroys a handler: releases its session (in-flight inferences are drained, the thread
 * groups join with the last session of this copy, which is why the call must not run
 * under a loader lock), then calls the processor's unprepare for this handler when its
 * prepare succeeded (no phase call runs afterwards), frees the plan report, stops
 * counting as a user of the core, drops the handler's reference on its context and its
 * share of the processor and engine carriers (the release function of a processor or an
 * engine fires here when this handler held the last one). The driver thread must have
 * stopped calling the Hard entries. A control entry of the handler that runs on another
 * thread (anira_handler_prepare, anira_handler_add_variant,
 * anira_handler_remove_variant) is waited for; called from inside a callback of one, on
 * its thread, the destroy does nothing and logs one Error record (the handler stays
 * alive); so it does from inside a driver-thread entry of the handler (a processor's
 * phase or hook, or the miss callback, which that entry runs on the driver thread), and
 * on an inference thread inside a chunk of the handler's session (a processor's
 * inference hook or an engine's process there), whose drain would wait for that chunk. A
 * plugin must destroy its handlers, then its contexts, before its host unloads it (its
 * instance teardown or module-exit entry point), and never from its own static
 * destructors or DllMain, which run inside the unload under the loader lock.
 * @param handler The handle; NULL is a no-op.
 * @par Thread contract
 * [main-thread & !loader-lock]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_handler_destroy(anira_handler* handler) ANIRA_NOEXCEPT;

/**
 * @brief The blocking quiescence point, and the one call no other handler entry may overlap:
 * validates every variant against the contract (the host blocks, the explicit budget,
 * the warm-up mode, the miss policy against the anchor, the ring dtypes by canonical
 * name, the contract's extensions) and compares each with the first under it (the form
 * rule of anira_pipeline_add_inference; ANIRA_ERROR_CONFIG naming the variant and the
 * property), checks every plan's provider against what its engine serves (a built-in
 * engine's runtime as the context reports it now, so a context probed again since the
 * create is seen; a custom engine's query as it answered at anira_handler_create, which
 * prepare never calls again; ANIRA_ERROR_NOT_SUPPORTED as at anira_handler_create), runs
 * the processor's init when it has not run yet (once per registration, before any model
 * loads), loads the model of every candidate with an entry, for every variant (a device
 * provider's with the memory kind of its device, the context's kept answer or its device
 * API's asked now, which its slot classes follow: anira_plan_info.memory_kind; every
 * executor of a built-in engine runs one inference over its own scratch when it is
 * made), drops every plan with a slot whose edge is above the contract's edge cost
 * (anira_contract_set_edge_cost: an ANIRA_EDGE_UNKNOWN edge is above every limit; an
 * Info record per dropped plan names the slots, their class, mover and reason), builds
 * the plan report over every variant, selects the plan of the first variant's default
 * engine when that engine has a plan (else plan 0), sizes the session (its entries, its
 * rings, the latency) for the contract's block range and the budget (an explicit
 * budget's figure; under a MEASURED one first a single clock step), calls every
 * registered engine's prepare and then the processor's prepare function, when the
 * pipeline has a processor with one, with an anira_prepare_info (the handler, the
 * report, the entry count, a template of the model end of every slot and the canonical
 * names) and keeps the prepared pointer it hands back for this handler (a status other
 * than ANIRA_OK fails this call with it, and unprepare is not called for a refused
 * prepare). Then the contract's warm-up pass, unless the warm-up is ANIRA_WARMUP_NONE or
 * FIXED 0: ordinary inferences of every plan of every variant through the session on the
 * inference threads, each timed on its thread (anira_warmup_mode), for a flexible window
 * one pass at each of three lengths per plan (the largest window a call runs, the
 * smallest legal window, the legal window nearest their middle), from which every
 * window's time is estimated (anira_plan_info.measured_low_window and the five fields
 * beside it); under a MEASURED budget each plan's row takes its figure and the session
 * the slowest (where the calls vary in length, an estimate at or above every plan's at
 * each window, each band of the grid's blocks sized for the largest it gives a window
 * the band's calls hold), so a switch to any variant runs within the latency the handler
 * reports. The core keeps what every pass measured as the model's figure (the pooled
 * model, a model given as bytes by a content hash of its bytes whoever owns them, a
 * registered engine's id, anira.v2.custom's engine object, and the processor's inference
 * hooks: anira_processor_desc.id), under either budget kind, for as long as its state
 * lives: a plan whose model has a figure at least as thorough as the contract's warm-up
 * (UNTIL_STABLE answers every warm-up, FIXED n a FIXED m <= n) runs no pass and reports
 * ANIRA_WARMUP_OUTCOME_REUSED with that measurement's counts and times, so identical
 * handlers report identical latency, and a prepare whose every plan reuses its figure
 * sizes the session once and needs no running inference thread; two prepares of one
 * model on two threads measure it once. ANIRA_WARMUP_NONE neither measures nor reads the
 * figure. The warm-up pass also measures the inference time; a measured budget is the
 * maximum of its last four inferences; under an explicit budget the timings are only
 * reported. The session is then sized again for the budget, which drains it, starts the
 * stream over (a new generation: every exclusive engine is reset at the stream's first
 * inference) and zeroes every declared State pair, so nothing of the pass reaches the
 * stream; when that changes the entry count, the registered engines and the processor
 * are unprepared and prepared again with the final record. Each plan row then carries
 * what the pass measured and the plan's real-time factor and verdict
 * (anira_plan_info.warmup_outcome, measured_ms, rt_factor, rt_verdict), and what the
 * processor's two inference hooks took of the inference time, each hook's own call timed
 * inside its inference (before_inference_ms, after_inference_ms, hook_source; a reused
 * figure brings the hook times it was measured with). Last it logs the measurement (one
 * record per plan of the group anira.capi, at Warning for a marginal or not real-time
 * plan, a pass that did not settle and an explicit budget below its measurement, then
 * one record for the session: its budget, the worst verdict, the latency and the
 * entries, at Warning when the inference threads cannot keep up), the report (Info
 * records: the counts and the selected plan, then one record per plan, per slot and per
 * consumed extension) and re-arms the real-time latches, logging the count of failures
 * suppressed since the last prepare or reset. A second prepare replaces the previous
 * session whole: the processor's unprepare of the previous prepare runs once the old
 * session is released, before the new prepare. It builds the variants the handler has
 * then: one anira_handler_add_variant added is among them, one
 * anira_handler_remove_variant took out is not; the remaining variants keep their
 * indices (anira_plan_info.variant), the plans are numbered anew without a removed row,
 * and the first variant the handler has takes the role of the first (the form the others
 * are compared with, the defaults that select the initial plan). A failed prepare leaves
 * the handler unprepared, the previous prepare's unprepare called all the same. A model
 * too slow for the stream is not refused: the session is sized as for an infeasible
 * explicit budget (for one host block's burst), and the plan rows carry what was
 * measured; the one exception is a forced inline execution (or a forced hybrid one that
 * resolves to inline) of a flexible window whose calls cannot fit their period
 * (ANIRA_ERROR_NOT_SUPPORTED naming the block). A prepare that warms up needs an
 * inference thread inside its loop (a context without inference threads of its own needs
 * a host thread in anira_inference_thread_run_loop; on WebAssembly the context's
 * inference Workers must have started) and fails with ANIRA_ERROR_INVALID_STATE without
 * one or when an inference of the pass has not completed within 10 s; an inference of
 * the pass that fails fails it with ANIRA_ERROR_ENGINE naming the plan. Under an Async
 * contract (anira/abi/ticket.h) the prepare validates every variant against its Async
 * half (the effective window, parallel and max_tickets), loads the models of its own (a
 * Hard handler and an Async handler of one model hold two loads, so an offline job never
 * holds an instance a Hard latency was sized for; Async handlers of one model share
 * one), builds the plan report (every row's execution ANIRA_EXECUTION_WORKER), builds
 * the ticket table of max_tickets and the pool of parallel chunks, each with storage for
 * its slots at their effective maximum (none for a slot whose effective maximum is
 * unbounded, for a data-dependent output, for a State slot, and for a Buffer input under
 * the edge cost ANIRA_EDGE_ZERO_COPY, which no job can stage), prepares the registered
 * engines and the processor, and puts the handler's session on the run list by its
 * scheduling class. Under a contract deadline it then warms each fixed-shape plan up on
 * the thread group that runs the handler's class (anira_contract_async_set_deadline: the
 * row's figure and its verdict; never a refusal for slowness, and no time limit on an
 * inference), and fails with ANIRA_ERROR_INVALID_STATE when no thread that takes the
 * handler's class of work is inside its loop (or every one left it while the pass
 * waits), and with ANIRA_ERROR_ENGINE when a warm-up inference fails. It refuses there:
 * beside a Streamed anchor a Buffer tensor with a Time axis the job sets and a
 * data-dependent output (ANIRA_ERROR_NOT_SUPPORTED in this pre-release, naming the
 * tensor: a job of several windows feeds a Buffer input whole to every window and takes
 * a Buffer output from its last), a parallel above 1 for a stateful model
 * (ANIRA_ERROR_NOT_SUPPORTED), a max_tickets above 65536, a window_max below the
 * anchor's window_min (for a Streamed anchor its smallest legal hop plus its overlap), a
 * fixed window without a time ratio beside a Streamed anchor of more than one legal hop
 * (it keeps a hop of its own), under an unbounded effective window a slot that could
 * need staging (a plan whose edge for it is not ANIRA_EDGE_ZERO_COPY, any input when the
 * processor fills before_inference, which stages every input, and a Streamed slot with
 * an overlap, a latency, or a processor that fills its side's pre_process or
 * post_process), a slot whose bytes at the extents every plan loads at (its largest
 * window), or a chunk whose storage, would not fit the address space (ANIRA_ERROR_CONFIG
 * naming the slot and what bounds it: a window_max, the spec's window, or the spec's
 * extents), a follower for which no count of the anchor's range is a multiple of its
 * ratio's denominator, or whose own window and the anchor's range by its time ratio
 * leave it no legal window, and one whose smallest window or, without a window of its
 * own, whose largest window by its time ratio passes int64 (ANIRA_ERROR_CONFIG naming
 * the slot), all ahead of any load, and under the edge cost ANIRA_EDGE_ZERO_COPY what
 * every job would stage (ANIRA_ERROR_CONFIG naming the input: no job could run): a
 * processor that fills before_inference when the model has a Buffer or a Streamed input
 * (every input is staged; a Static input a job leaves empty takes the store), one that
 * fills pre_process when it has an input with a view (a Streamed one, a Buffer one of a
 * model without a Streamed tensor), and a Streamed input with an overlap (every job's
 * first window stages its zero history). Refused in this pre-release: a MEASURED budget
 * whose warm-up runs no inference (ANIRA_WARMUP_NONE, FIXED 0; ANIRA_ERROR_CONFIG naming
 * the warm-up), ANIRA_MISS_BYPASS when the anchor is an output or when a streamed
 * output's channel count or ring dtype differs from the anchored input's,
 * ANIRA_MISS_CALLBACK without a function (anira_contract_hard_set_miss_fn), a ring dtype
 * that names no Streamed tensor, or one that differs from its spec's dtype while the
 * processor does not fill the phase that moves that ring (ANIRA_ERROR_CONFIG naming the
 * field), and a processor with a filled pre_process, post_process or reset whose bit is
 * missing from its realtime_phases, since under a Hard contract those three phases run
 * on the driver thread (ANIRA_ERROR_CONFIG naming the phase and realtime_phases). Under
 * an Async contract with a Streamed input anchor and a bounded effective window, prepare
 * allocates the stream's ring of each Streamed input, which continued jobs feed
 * (anira_handler_submit): 2 * parallel + 3 of the anchor's largest hops, the host's
 * block maximum (anira_contract_async_set_host_block_max) and two overlaps, by the
 * slot's ratio, times its frame; a ring past the address space is ANIRA_ERROR_CONFIG
 * naming window_max, parallel and host_block_max, and so is a block maximum where the
 * handler has no ring.
 * @param handler The handler.
 * @param contract A Hard contract, copied; the handle may be destroyed when the call returns.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or contract;
 *         ANIRA_ERROR_CONFIG for a rule the configuration breaks, with the offending field
 *         named in the message; ANIRA_ERROR_NOT_SUPPORTED for what this pre-release cannot do,
 *         a Buffer spec under a Hard contract included (a Buffer tensor is a job's, the Async
 *         contract's; the message names the tensor), and under an Async contract a parallel
 *         above 1 for a stateful model and, beside a Streamed anchor, a Buffer tensor with a
 *         Time axis the job sets and a data-dependent output, and on WebAssembly a forced
 *         ANIRA_EXECUTION_HYBRID and a forced ANIRA_EXECUTION_INLINE over a plan on a
 *         JavaScript engine (the message names the plan and the engine); a model of a flexible
 *         window (window_min below window_max on a dynamic Time axis, a Streamed or a Buffer
 *         one) whose plans' engines lack per-call lengths (ANIRA_ERROR_NOT_SUPPORTED naming the
 *         engine and the tensor: ANIRA_ENGINE_FLAG_DYNAMIC_TIME, and under a forced inline or
 *         hybrid execution ANIRA_ENGINE_FLAG_REALTIME_SAFE beside it), and under an inline
 *         execution a flexible window whose calls cannot fit their period (naming the block);
 *         ANIRA_ERROR_EXTENSION_UNKNOWN or ANIRA_ERROR_EXTENSION_UNCONSUMED for an extension on
 *         the contract, the model or a spec that this build does not know or nothing consumes;
 *         ANIRA_ERROR_NO_SUCH_FILE, ANIRA_ERROR_MODEL_LOAD or ANIRA_ERROR_ENGINE when a model
 *         does not load; ANIRA_ERROR_ENGINE when an inference of the warm-up pass fails,
 *         ANIRA_ERROR_INVALID_STATE when a warm-up finds no inference thread inside its loop
 *         that takes the handler's class of work, or (a Hard handler's) an inference of it does
 *         not complete within 10 s (an Async handler's pass has no time limit);
 *         ANIRA_ERROR_EDGE_UNREACHABLE when no plan is within the contract's edge cost, every
 *         dropped plan's slots named in the message; the status a processor's prepare function
 *         returned; ANIRA_ERROR_INVALID_STATE while an audio node streams through the handler
 *         (WebAssembly: its render callback may be inside a process call; re-prepare through
 *         anira_em_audio_node_prepare), and when called from inside a callback of a control
 *         entry of the same handler, or from inside a driver-thread entry of it (a processor's
 *         phase or hook, or the miss callback, which that entry runs on the driver thread: the
 *         call would wait for the entry it runs in, or tear down what that entry runs on), or
 *         on an inference thread inside a chunk of its session (a processor's inference hook or
 *         an engine's process, which run there inside the chunk, a warm-up pass's included: the
 *         call could wait for that chunk) (the handler as that entry leaves it).
 * @par Thread contract
 * [main-thread & !processing]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_prepare(anira_handler* handler,
                                                        const anira_contract* contract,
                                                        anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The handler-owned plan report, walked by anira_plan_report_num_plans / plans / slots /
 * exts: the one of the last successful prepare, or the one a later
 * anira_handler_add_variant or anira_handler_remove_variant published. Every such call
 * makes a new report and leaves the earlier ones as they were, so a pointer taken here
 * stays valid, with the rows it had, until the next prepare or destroy, and a host reads
 * the newest by calling again.
 * @param handler A prepared handler.
 * @return The newest report, or NULL for a NULL or unprepared handler.
 * @par Thread contract
 * [main-thread & prepared]
 * @since ABI 0.2
 */
ANIRA_API const anira_plan_report* ANIRA_CALL anira_handler_plan_report(const anira_handler* handler)
                                                                        ANIRA_NOEXCEPT;

/**
 * @brief The entries of the prepared handler: the chunks that can be in flight at once, each
 * holding one chunk from its pre_process to its post_process (under an Async contract
 * the pool of parallel chunks, anira_contract_async_set_policy, each holding one job's
 * inference). anira_processor_ctx.entry names one of them, 0 .. num_entries - 1, in
 * every phase callback: the size of a processor's per-chunk scratch, allocated in its
 * prepare function (the handler counts as prepared there, and
 * anira_prepare_info.num_entries carries the same count) and indexed by the entry at run
 * time. Fixed by anira_handler_prepare for the life of the session; the next prepare may
 * change it.
 * @param handler A prepared handler.
 * @return The count; 0 for a NULL or unprepared handler.
 * @par Thread contract
 * [main-thread & prepared]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_handler_num_entries(const anira_handler* handler)
                                                        ANIRA_NOEXCEPT;

/**
 * @brief The number of plans; the dense indices 0..num_plans-1 are what anira_handler_set_plan
 * takes.
 * @param report The report.
 * @return The count; 0 for a NULL report.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_plan_report_num_plans(const anira_plan_report* report)
                                                          ANIRA_NOEXCEPT;

/**
 * @brief Enumerates the plans in dense-index order; min(element_size, sizeof(anira_plan_info))
 * bytes are written per row.
 * @param report The report.
 * @param element_size sizeof(anira_plan_info) of the caller's header; rows are written at this
 *        stride.
 * @param count In: the capacity of out; out: the number of plans.
 * @param out Receives the rows, or NULL to ask for the count.
 * @return ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the total);
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL report or count, or an element_size below the
 *         record's fixed head.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_plan_report_plans(const anira_plan_report* report,
                                                          uint32_t element_size,
                                                          uint32_t* count,
                                                          anira_plan_info* out) ANIRA_NOEXCEPT;

/**
 * @brief Enumerates the input or output slots of one plan in tensor order; min(element_size,
 * sizeof(anira_plan_slot)) bytes are written per row.
 * @param report The report.
 * @param plan The dense plan index.
 * @param inputs Nonzero for the input slots, 0 for the output slots.
 * @param element_size sizeof(anira_plan_slot) of the caller's header.
 * @param count In: the capacity of out; out: the number of slots.
 * @param out Receives the rows, or NULL to ask for the count.
 * @return ANIRA_OK; ANIRA_INCOMPLETE when out is too short; ANIRA_ERROR_INVALID_ARGUMENT for a
 *         NULL report or count, a plan index out of range, or an element_size below the
 *         record's fixed head.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_plan_report_slots(const anira_plan_report* report,
                                                          uint32_t plan,
                                                          anira_bool inputs,
                                                          uint32_t element_size,
                                                          uint32_t* count,
                                                          anira_plan_slot* out) ANIRA_NOEXCEPT;

/**
 * @brief Enumerates the extensions one plan consumes; min(element_size, sizeof(anira_plan_ext))
 * bytes are written per row.
 * @param report The report.
 * @param plan The dense plan index.
 * @param element_size sizeof(anira_plan_ext) of the caller's header.
 * @param count In: the capacity of out; out: the number of rows.
 * @param out Receives the rows, or NULL to ask for the count.
 * @return ANIRA_OK; ANIRA_INCOMPLETE when out is too short; ANIRA_ERROR_INVALID_ARGUMENT for a
 *         NULL report or count, a plan index out of range, or an element_size below the
 *         record's fixed head.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_plan_report_exts(const anira_plan_report* report,
                                                         uint32_t plan,
                                                         uint32_t element_size,
                                                         uint32_t* count,
                                                         anira_plan_ext* out) ANIRA_NOEXCEPT;

/**
 * @brief The first plan, in dense-index order, that has every property the query names: the
 * variant unless ANIRA_VARIANT_ANY, the engine unless ANIRA_ENGINE_NONE (a custom engine
 * by ANIRA_ENGINE_CUSTOM and its engine_id, compared as a string), the provider unless
 * ANIRA_PROVIDER_NONE (a custom provider by ANIRA_PROVIDER_CUSTOM and its provider_id,
 * compared as a string). A row marked ANIRA_PLAN_REMOVED (anira_plan_info.state) is
 * skipped: the plan of a removed variant is never found. What a host looks the plan of a
 * backend choice up with, from the thread that picks it: the index goes to
 * anira_handler_set_plan. Reads the report's rows and nothing else: no allocation, no
 * lock. Callable from any thread while the report is valid (until the handler's next
 * prepare or its destroy).
 * @param report The report.
 * @param query What the plan must have; ANIRA_PLAN_QUERY_INIT matches every plan.
 * @param plan Receives the dense index of the first matching plan; untouched when none matches.
 * @return ANIRA_OK with the index in plan; ANIRA_ERROR_NOT_FOUND when no plan of the report
 *         matches (plan untouched); ANIRA_ERROR_INVALID_ARGUMENT for a NULL report, query or
 *         plan, a query whose struct_size is below its head (struct_size and variant), or a
 *         backend that breaks the pair rule (ANIRA_ENGINE_CUSTOM without an engine_id or an
 *         engine_id beside another engine; ANIRA_PROVIDER_CUSTOM without a provider_id or a
 *         provider_id beside another provider).
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_plan_report_find(const anira_plan_report* report,
                                                         const anira_plan_query* query,
                                                         uint32_t* plan) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Selects the plan the next submitted chunk runs on: one relaxed store, never planning.
 * The selection is a single atomic value, the dense index itself, so callers on several
 * threads cannot leave anira_handler_get_plan and the running engine in disagreement,
 * and two plans on one engine (two variants, two providers) stay distinct.
 * anira_handler_set_variant and anira_handler_set_backend move one axis of it (the
 * variant, or the backend) and keep the other. A chunk keeps the plan it was submitted
 * under from its pre-processing to its post-processing: one that is queued or in flight
 * when the call lands finishes on the old plan, and exactly one engine runs for it. A
 * plan switch inside one variant keeps the model's state: every plan runs the same
 * declared State pairs, and the next chunk's inference reads the state the last one
 * produced, whichever plan produced it and whether or not that plan's engine keeps its
 * own aliasing (ANIRA_ENGINE_FLAG_STATE_ALIAS). A switch to a plan of another variant
 * follows the contract's variant state (anira_contract_hard_set_variant_state): by
 * default the new variant starts from its initial state (the State pairs at zeros, its
 * engine reset, ahead of the first inference formed on it), under
 * ANIRA_VARIANT_STATE_KEEP it continues from the state the stream holds; either way
 * nothing restarts, and what is in flight is delivered. An index out of range is a no-op
 * recorded as ANIRA_ERROR_CONFIG in anira_handler_rt_error; a call on an unprepared
 * handler is a no-op recorded as ANIRA_ERROR_NOT_PREPARED. Not while
 * anira_handler_prepare runs (prepare is the quiescence point).
 * @param handler The handler.
 * @param plan A dense plan index the report handed out.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler; ANIRA_ERROR_NOT_PREPARED
 *         before a successful prepare; ANIRA_ERROR_CONFIG for an index out of range;
 *         ANIRA_ERROR_NOT_FOUND for the index of a removed plan (ANIRA_PLAN_REMOVED: the
 *         selection unchanged, recorded in anira_handler_rt_error); ANIRA_ERROR_CONCURRENT_CALL
 *         while another call of anira_handler_set_plan, anira_handler_set_variant or
 *         anira_handler_set_backend is inside the handler (the three read its plan rows through
 *         one reader slot): the selection unchanged and nothing recorded; call again, a
 *         real-time caller with its next block.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_set_plan(anira_handler* handler,
                                                         uint32_t plan) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The plan selected last: the one the next submitted chunk runs on (one relaxed load of
 * the value anira_handler_set_plan stores). Not while anira_handler_prepare runs.
 * @param handler The handler.
 * @return The dense plan index; 0 for a NULL or unprepared handler.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_handler_get_plan(const anira_handler* handler)
                                                     ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The driver ratio the last prepare resolved from its contract
 * (anira_contract_hard_set_driver_ratio): the value the contract set, or what
 * ANIRA_DRIVER_RATIO_AUTO resolved to, 0 under worker execution. What the latency is
 * sized with and the driver thread's waits follow until the next prepare. One relaxed
 * load. Not while anira_handler_prepare runs.
 * @param handler The handler.
 * @return The resolved ratio, from 0 to 1; ANIRA_DRIVER_RATIO_AUTO for a NULL or unprepared
 *         handler.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.4
 */
ANIRA_API double ANIRA_CALL anira_handler_get_driver_ratio(const anira_handler* handler)
                                                           ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Where the last prepare runs the handler's inferences
 * (anira_contract_hard_set_execution): ANIRA_EXECUTION_WORKER on the inference threads,
 * ANIRA_EXECUTION_INLINE on the driver thread, ANIRA_EXECUTION_HYBRID on the driver
 * thread and the inference threads, never ANIRA_EXECUTION_AUTO once prepared, which the
 * prepare resolved to worker or inline; what every row of the plan report says
 * (anira_plan_info.execution) until the next prepare. One relaxed load. Not while
 * anira_handler_prepare runs.
 * @param handler The handler.
 * @return The resolved execution; ANIRA_EXECUTION_AUTO, nothing resolved, for a NULL or
 *         unprepared handler.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.4
 */
ANIRA_API anira_execution ANIRA_CALL anira_handler_get_execution(const anira_handler* handler)
                                                                 ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The scheduling class and value the last prepare resolved from its contract
 * (anira_contract_set_scheduling): the pair the contract set, or what
 * ANIRA_SCHEDULING_AUTO resolved to (a Hard handler: ANIRA_SCHEDULING_REALTIME, priority
 * 80), never AUTO once prepared; the pair the prepare's Info record names.
 * ANIRA_SCHEDULING_AUTO and 0, nothing resolved, while the handler is unprepared or
 * NULL, as anira_handler_get_execution answers ANIRA_EXECUTION_AUTO. One relaxed load.
 * Not while anira_handler_prepare runs.
 * @param handler The handler.
 * @param policy Receives the scheduling class the last prepare resolved:
 *        ANIRA_SCHEDULING_REALTIME or ANIRA_SCHEDULING_NORMAL; ANIRA_SCHEDULING_AUTO
 *        while unprepared.
 * @param value Receives its value: the priority under REALTIME, the nice value under NORMAL; 0
 *        while unprepared.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL out-parameter (nothing written).
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_get_scheduling(const anira_handler* handler,
                                                               anira_scheduling* policy,
                                                               int32_t* value) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Selects the variant the next submitted chunk runs, on the backend that runs now: the
 * plan of that variant on the engine and the provider of the selected plan. One axis of
 * the selection moves, the other stays; anira_handler_set_backend moves the other one,
 * and anira_handler_set_plan sets both by a plan's index. A compare-and-swap on the
 * selection (the one atomic value anira_handler_get_plan reads): the plan is resolved
 * against the plan selected at that moment and stored only while that plan is still
 * selected, so a set_variant and a set_backend from two threads both land, in either
 * order, and a call never undoes the other's axis; one that finds the other inside the
 * handler returns ANIRA_ERROR_CONCURRENT_CALL and lands when it is called again. What a
 * switch between variants does to the model's state is the contract's
 * (anira_contract_hard_set_variant_state); a chunk queued or in flight finishes on its
 * plan, and nothing restarts. When the variant has no plan on that backend (its entries
 * run on other engines or providers, the index names no variant, or the variant was
 * removed: a row marked ANIRA_PLAN_REMOVED is no plan) the selection stays as it is: a
 * no-op recorded as ANIRA_ERROR_NOT_FOUND in anira_handler_rt_error. A call on an
 * unprepared handler is a no-op recorded as ANIRA_ERROR_NOT_PREPARED. No allocation, no
 * lock. Not while anira_handler_prepare runs (prepare is the quiescence point).
 * @param handler The handler.
 * @param variant The variant to run: its index in the inference stage's list
 *        (anira_plan_info.variant).
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler; ANIRA_ERROR_NOT_PREPARED
 *         before a successful prepare; ANIRA_ERROR_NOT_FOUND when the variant has no plan on
 *         the selected plan's backend (the selection unchanged); ANIRA_ERROR_CONCURRENT_CALL as
 *         anira_handler_set_plan, and when a control entry replaced the handler's plan rows
 *         under every read of them (the selection unchanged, nothing recorded; call again).
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_set_variant(anira_handler* handler,
                                                            uint32_t variant) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Selects the backend the next submitted chunk runs on, for the variant that runs now:
 * the first plan, in dense-index order, of the selected plan's variant that has every
 * property the backend names (a row marked ANIRA_PLAN_REMOVED is skipped). The twin of
 * anira_handler_set_variant on the other axis, with the same compare-and-swap on the
 * selection, so the two never undo each other. A backend switch inside one variant keeps
 * the model's state. When the variant has no plan on that backend the selection stays as
 * it is: a no-op recorded as ANIRA_ERROR_NOT_FOUND in anira_handler_rt_error. A NULL
 * backend, one whose struct_size is below its head (struct_size, engine, provider) or
 * one that breaks the pair rule is a no-op recorded as ANIRA_ERROR_INVALID_ARGUMENT; a
 * call on an unprepared handler one recorded as ANIRA_ERROR_NOT_PREPARED. No allocation,
 * no lock. Not while anira_handler_prepare runs.
 * @param handler The handler.
 * @param backend The backend to run on, read as the backend of an anira_plan_query within its
 *        struct_size: the engine (ANIRA_ENGINE_NONE: any engine; ANIRA_ENGINE_CUSTOM
 *        with engine_id: the custom engine of that id) and the provider
 *        (ANIRA_PROVIDER_NONE: any provider; ANIRA_PROVIDER_CUSTOM with provider_id:
 *        the custom provider of that name), each axis under the pair rule of
 *        anira_engine and anira_provider. Read during the call, never kept.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler, a NULL backend, a backend
 *         whose struct_size is below its head, or one that breaks the pair rule
 *         (ANIRA_ENGINE_CUSTOM without an engine_id or an engine_id beside another engine;
 *         ANIRA_PROVIDER_CUSTOM without a provider_id or a provider_id beside another
 *         provider); ANIRA_ERROR_NOT_PREPARED before a successful prepare;
 *         ANIRA_ERROR_NOT_FOUND when the selected plan's variant has no plan on that backend
 *         (the selection unchanged); ANIRA_ERROR_CONCURRENT_CALL as anira_handler_set_variant.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_set_backend(anira_handler* handler,
                                                            const anira_backend_id* backend) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Adds a variant to the handler's inference stage. A control entry: it blocks its
 * caller, and on a prepared handler it is legal while the driver thread and the
 * inference threads run, and the stream keeps playing. On an unprepared handler it
 * validates the model as anira_handler_create does (its structure, its form against the
 * handler's variants, its plans' providers) and appends it to the handler's copy of the
 * pipeline; the next anira_handler_prepare builds it. On a prepared handler it validates
 * the model under the contract of the last prepare and against the form of the handler's
 * variants (the form rule of anira_pipeline_add_inference; ANIRA_ERROR_CONFIG naming the
 * property), derives its plans from the handler's candidates (under the default
 * candidate set the set grows by the new variant's entries, as if the variant had been
 * in the list anira_pipeline_add_inference took; a variant left without a plan is
 * ANIRA_ERROR_CONFIG), and builds and measures them beside the stream, never in it: the
 * models load, the engines' handles are prepared for the entry count of the playing
 * stream (a registered engine's prepare receives an anira_prepare_info with
 * ANIRA_PREPARE_LIVE), a plan above the contract's edge cost is dropped as at prepare,
 * and the contract's warm-up pass runs for every new plan whose model has no stored
 * figure (anira_handler_prepare; for a flexible window one pass at each of three
 * lengths, each beside the playing stream), in a session of its own with its own chunks
 * and its own State buffers, which is dropped afterwards. Nothing of the playing stream
 * is touched: not its chunks, not its rings, not its declared state. The processor is
 * not called: it is not prepared again (every variant has the same shapes) and no phase
 * of it runs for the build, whose inferences would call its hooks beside the playing
 * stream's own, on the handler's one prepared pointer. The pass of an added plan
 * therefore measures the engine alone, and the plan's figure is that time plus the
 * hooks' times of the last prepare: per hook the largest time the handler's ready plans
 * report (anira_plan_info.before_inference_ms, after_inference_ms: measured or reused at
 * the last prepare, or estimated from it by an earlier add), added to measured_ms and
 * median_ms and reported in the row's own two hook fields with hook_source
 * ANIRA_HOOK_SOURCE_ESTIMATED; under a MEASURED budget the row's budget_ms, and under
 * either its real-time factor and verdict, follow that sum. Every variant runs the same
 * hooks, so the estimate is exact where a hook takes the same time for every variant and
 * backend; a hook that branches on the variant or the backend of its context, or whose
 * time depends on the tensors' values, can take longer on the added plan than the
 * estimate says, until the next anira_handler_prepare measures the whole. Nothing is
 * estimated where there is nothing to take: a contract without a warm-up (the row is
 * unmeasured), a processor that fills neither inference hook (ANIRA_HOOK_SOURCE_NONE),
 * and a plan whose model has a figure an earlier prepare measured with the same hooks,
 * which is reused as it is (ANIRA_HOOK_SOURCE_REUSED). The figure the core keeps for the
 * added plan's model is the engine's alone, never the estimate. The new plans are then
 * appended to the plan table behind the existing ones, whose indices do not move, each
 * row with its figure and verdict, and a new plan report is published:
 * anira_handler_plan_report returns it from then on, and a report pointer taken earlier
 * stays valid, with the rows it had, until the next prepare. The selection, the latency,
 * the entry count and the processor's prepared pointer do not change;
 * anira_handler_set_variant or anira_handler_set_plan selects the new variant, and what
 * the switch does to the model's state is the contract's
 * (anira_contract_hard_set_variant_state). The new plans run in the handler's execution
 * (anira_handler_get_execution), which the call never resolves again; only a prepare
 * does. Beside an inline stream (ANIRA_EXECUTION_INLINE) each model loads without a
 * shared slot (anira_engine_load_info.instances 0), each plan's engine builds an
 * executor of its own (ANIRA_PREPARE_OWN_EXECUTOR at its prepare), and the warm-up pass
 * runs on the calling thread, on that executor, one inference at a time: it needs no
 * inference thread and shares nothing with the stream, whose inferences go on running on
 * the driver thread inside its calls. The new rows say execution ANIRA_EXECUTION_INLINE
 * and rt_parallel 1, and their verdict reads the inline load of the figure, the hooks'
 * estimate included, against the resolved driver ratio. Differences that only warn (one
 * Warning record each, group anira.capi): an internal latency other than the one the
 * handler reports (the added variant plays that many samples early or late against the
 * reported latency, which a prepare computes again); beside a worker stream, a measured
 * inference time above the budget the stream is sized for (expect misses on that plan
 * until the next prepare); beside an inline stream, the plans on engines without
 * ANIRA_ENGINE_FLAG_REALTIME_SAFE, whose reset and process run on the driver thread
 * outside RealtimeSanitizer's scope (the Warning a forced inline prepare writes for
 * them); and beside an inline stream that ANIRA_EXECUTION_AUTO chose, the plans auto
 * would not have chosen inline for, each named with what it lacks of auto's own rule:
 * its engine's ANIRA_ENGINE_FLAG_REALTIME_SAFE, and an inline load below the driver
 * ratio. A variant with a plan on a JavaScript engine (WebAssembly), which never runs on
 * the driver thread, is no such plan: beside an inline stream, forced or chosen by auto,
 * the add is refused with ANIRA_ERROR_NOT_SUPPORTED before anything is built. Those
 * plans run inline all the same (a flexible window's excepted: a plan that lacks
 * ANIRA_ENGINE_FLAG_DYNAMIC_TIME or ANIRA_ENGINE_FLAG_REALTIME_SAFE is dropped or
 * refused, and one whose calls cannot fit their period refused,
 * ANIRA_ERROR_NOT_SUPPORTED) until the next prepare, which resolves the execution again
 * over every variant; under a forced inline nothing would resolve otherwise, and that
 * last record is not written. A first inference of an added plan in the stream may make
 * its engine bind memory: the pass reached one chunk of the build's own, and a built-in
 * engine binds a chunk's buffers at its first inference on each (LiteRT keeps a buffer
 * per chunk memory); no built-in engine promises real-time safety, so that runs outside
 * RealtimeSanitizer's scope. A plan whose engine binds a chunk's buffers on a coarser
 * boundary than the chunks of the playing stream start on is refused (ANIRA_ERROR_CONFIG
 * naming both figures): only a prepare builds the chunks. On a handler prepared under an
 * Async contract (anira/abi/ticket.h) the call builds the new plans as that prepare
 * builds the handler's, beside the jobs in flight, which it does not wait for and which
 * run on: the models load as the handler's own loads (an Async handler's, sized for its
 * instances), a plan above the contract's edge cost is dropped, each plan's binding of
 * the jobs' slots is decided and checked as at prepare (under an unbounded effective
 * window a slot the plan would stage, ANIRA_ERROR_CONFIG; a flexible Buffer window on an
 * engine without per-call lengths, ANIRA_ERROR_NOT_SUPPORTED), a plan whose engine binds
 * on a coarser boundary than the handler's chunks is refused as above, and the
 * registered engines' prepares receive ANIRA_PREPARE_LIVE. Under a contract deadline
 * (anira_contract_async_set_deadline) the new plans of a fixed-shape form are warmed up
 * as the Async prepare warms the handler's up: ordinary inferences over zeros on the
 * thread group that runs the handler's class, under ANIRA_WARMUP_UNTIL_STABLE, through a
 * session of the call's own (its State pairs its own, so the playing stream's declared
 * state does not move) without the processor's inference hooks, whose times at the
 * prepare the figure takes on (the row's hook times ANIRA_HOOK_SOURCE_ESTIMATED, as a
 * Hard add's; a figure a prepare measured with the same processor's hooks is taken
 * first, ANIRA_HOOK_SOURCE_REUSED), or the model's figure the core already has
 * (ANIRA_WARMUP_OUTCOME_REUSED); each new row reports the figure, rt_factor and
 * rt_verdict as a prepared row does, and admission reads the figure for the jobs that
 * choose the variant. The pass's inferences, one at a time, go ahead of the playing jobs
 * queued for the class's threads (under REALTIME of those not due yet, each inference
 * due at once; under NORMAL of the handler's, the fair share never charging the pass)
 * and behind the inferences those threads run, with no time limit; it fails the call,
 * the handler as it was, with ANIRA_ERROR_INVALID_STATE when no thread that takes the
 * handler's class of work is inside its loop and with ANIRA_ERROR_ENGINE when a warm-up
 * inference fails. Without a contract deadline, and for a dynamic form, each new row
 * says ANIRA_RT_UNMEASURED, with the handler's parallel (rt_parallel) on
 * ANIRA_EXECUTION_WORKER. A job whose options choose the new variant
 * (anira_ext_job_variant, anira_ext_job_backend) may be submitted from the call's
 * return; a job without a choice keeps running the selected plan. On a failure nothing
 * is published and everything the call built is released: the report, the plan count,
 * the latency, the entry count and anira_handler_rt_error are as before the call. So it
 * is when the call runs out of memory (ANIRA_ERROR_OUT_OF_MEMORY): everything it
 * allocates, the tables it publishes included, exists before the first new plan is
 * visible, and nothing behind that can fail. The callbacks of the call (an engine's
 * init, load, prepare, unprepare and unload) run on the calling thread beside the
 * playing stream: from inside one, every control entry of the handler is refused with
 * ANIRA_ERROR_INVALID_STATE; the getters answer and the two Static entries work. Beside
 * a worker stream the load and the warm-up share the inference threads and the core with
 * the playing stream, so misses during the call are possible. A model of another form is
 * another handler.
 * @param handler The handler; prepared or not.
 * @param model The variant: a model of the form the handler's variants have
 *        (anira_pipeline_add_inference). Copied; the handle may be destroyed when the
 *        call returns.
 * @param variant Receives the index of the new variant on success (anira_plan_info.variant,
 *        what anira_handler_set_variant takes): the next index of the inference stage,
 *        which no variant of the handler had before. Not written on a failure.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler, model or variant;
 *         ANIRA_ERROR_INVALID_STATE when called from inside a callback of a control entry of
 *         the same handler, or from inside a driver-thread entry of it (a processor's phase or
 *         hook, or the miss callback, which that entry runs on the driver thread: the call
 *         would wait for the entry it runs in, or tear down what that entry runs on), or on an
 *         inference thread inside a chunk of its session (a processor's inference hook or an
 *         engine's process, which run there inside the chunk, a warm-up pass's included: the
 *         call could wait for that chunk); ANIRA_ERROR_CONFIG for a rule the model breaks, a
 *         form other than the handler's (the message names the variant, the slot and the
 *         property), a variant without a plan, or a plan whose buffer alignment the chunks of
 *         the playing stream do not have; ANIRA_ERROR_NOT_SUPPORTED,
 *         ANIRA_ERROR_EXTENSION_UNKNOWN and ANIRA_ERROR_EXTENSION_UNCONSUMED as
 *         anira_handler_create. On a prepared handler also ANIRA_ERROR_NOT_SUPPORTED for a
 *         flexible variant whose plans' engines lack per-call lengths (and the real-time
 *         promise beside an inline or hybrid stream) or whose calls beside an inline stream
 *         cannot fit their period, naming the engine and the tensor or the block, and on
 *         WebAssembly for a variant with a plan on a JavaScript engine beside an inline stream,
 *         which would run it on the driver thread (the message names the plan, the engine and
 *         the remedy: under the inline ANIRA_EXECUTION_AUTO chose, a variant without that plan
 *         or a prepare under worker), the handler left as it was; ANIRA_ERROR_NO_SUCH_FILE,
 *         ANIRA_ERROR_MODEL_LOAD or ANIRA_ERROR_ENGINE when a model does not load, the status a
 *         registered engine's prepare returned, ANIRA_ERROR_EDGE_UNREACHABLE when no plan of
 *         the variant is within the contract's edge cost, ANIRA_ERROR_ENGINE when an inference
 *         of the warm-up fails, and ANIRA_ERROR_INVALID_STATE when the warm-up finds no
 *         inference thread inside its loop (beside a worker stream, or under an Async contract
 *         with a deadline no thread that takes the handler's class of work, the error naming
 *         the new plan by its index and by the call's own session's) or an inference of it does
 *         not complete within 10 s (an Async handler's pass has no time limit).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_add_variant(anira_handler* handler,
                                                            const anira_model_config* model,
                                                            uint32_t* variant,
                                                            anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Removes a variant from the handler's inference stage and frees what only it held. A
 * control entry: it blocks its caller, and on a prepared handler it is legal while the
 * driver thread and the inference threads run, and the stream keeps playing. Refused: an
 * index that names no variant, or one that was removed (ANIRA_ERROR_NOT_FOUND); the last
 * variant the handler has, and the variant of the selected plan
 * (ANIRA_ERROR_INVALID_STATE: select a plan of another variant first,
 * anira_handler_set_variant). On an unprepared handler the variant leaves the handler's
 * copy of the pipeline. On a prepared handler its plans leave the table: their rows stay
 * at their indices, marked ANIRA_PLAN_REMOVED (anira_plan_info.state) in a new plan
 * report (anira_handler_plan_report returns the newest; a report pointer taken earlier
 * stays valid, with the rows it had, until the next prepare); anira_plan_report_find,
 * anira_handler_set_variant and anira_handler_set_backend skip them, and
 * anira_handler_set_plan on one is ANIRA_ERROR_NOT_FOUND. A selection of such a plan
 * that raced the call is moved to the first ready plan (one Warning record). The call
 * then waits until no entry of the driver thread that could still stamp one of the plans
 * is running (a _wait twin inside its wait is waited for, for its timeout) and until
 * every chunk stamped with one of them has left the inference threads: a running
 * inference of the variant is waited for, without a timeout. Under
 * ANIRA_EXECUTION_HYBRID no offer of the variant is left to wait for: the call that
 * offered it takes back, before it returns, every offer no inference thread claimed.
 * Chunks of the variant that were in flight are delivered normally, and a driver thread
 * that is not running holds nothing back. Beside an inline stream
 * (ANIRA_EXECUTION_INLINE) the entry waited for is the one call that runs, its
 * inferences included, and nothing is in flight behind it. On a handler prepared under
 * an Async contract (anira/abi/ticket.h) the call first waits for the submits that could
 * still stamp a job with one of the plans (each holds its lease for its checks against
 * the plan, its publication and its push, and waits for nothing), then takes every job
 * of the variant off the run list and cuts the windows of it that no inference thread
 * took, a queued job's every one and a Streamed job's rest (a job of several windows
 * stays queued at the head of the run list until a thread takes its last one): the job
 * ends ANIRA_TICKET_CANCELLED with ANIRA_ERROR_NOT_FOUND (anira_handler_ticket_error:
 * the variant was removed), at once when no window of it is in flight, its counts with
 * it (anira_job_counts), else behind the last window in flight; the call waits for the
 * variant's windows in flight alone, one inference each, never for the windows queued: a
 * backlog of the variant ends at once. A job whose end an earlier cause decided keeps
 * that cause, as a job's first cause stands everywhere: one the host cancelled before
 * ends ANIRA_TICKET_CANCELLED with ANIRA_OK ("cancelled"), one with a failure of its
 * own, an extension nothing consumes (ANIRA_ERROR_EXTENSION_UNCONSUMED), a continued
 * job's destination short of its windows (ANIRA_ERROR_CAPACITY) or a window's,
 * ANIRA_TICKET_FAILED with its own error, as its own windows would have ended it. A
 * continued job's input is in its stream's ring already (anira_job_options_set_stream):
 * the stream goes on, and the job's windows are a loss that the stream's next continued
 * job reports (anira_ticket_info.discontinuity); submitting the input again would feed
 * it to the stream twice. A job it ends with no window in flight gets no on_end (the
 * calling thread runs no function of the host's, as at a prepare or a destroy); one with
 * a window in flight gets it behind the last of them, on its inference thread, before
 * the call returns. Its ticket stays open, ended, listed by anira_handler_ended, until
 * the host closes it. The other variants' jobs stay queued in their order and run as
 * before, also while the call waits; a job of the variant a later submit chooses
 * (anira_ext_job_variant, anira_ext_job_backend) is refused at submit with
 * ANIRA_ERROR_NOT_FOUND. Then, on the calling thread, the engines' prepared handles are
 * given back (a registered engine's unprepare) and the loaded models are released: a
 * model that no other plan of any handler runs is unloaded (the engine's unload), one
 * that another handler, or another variant of this one, still runs stays loaded. The
 * call returns when the memory is released. The variant's index is not given out again:
 * anira_handler_add_variant continues behind the highest index the stage has had, and a
 * later anira_handler_prepare keeps the indices of the variants that remain and numbers
 * the plans anew, without the removed rows. The selection (unless it raced), the entry
 * count and the processor's prepared pointer do not change, and neither does the
 * latency: the handler keeps reporting what its last prepare computed, also when the
 * removed variant had the largest internal latency, until a prepare computes it again.
 * The callbacks of the call (an engine's unprepare and unload) run on the calling thread
 * beside the playing stream: from inside one, every control entry of the handler is
 * refused with ANIRA_ERROR_INVALID_STATE; the getters answer and the two Static entries
 * work.
 * @param handler The handler; prepared or not.
 * @param variant The variant to remove: its index in the inference stage
 *        (anira_plan_info.variant).
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler; ANIRA_ERROR_NOT_FOUND for
 *         an index that names no variant of the handler, or one that was removed;
 *         ANIRA_ERROR_INVALID_STATE for the last variant the handler has, for the variant of
 *         the selected plan, and when called from inside a callback of a control entry of the
 *         same handler, or from inside a driver-thread entry of it (a processor's phase or
 *         hook, or the miss callback, which that entry runs on the driver thread: the call
 *         would wait for the entry it runs in, or tear down what that entry runs on), or on an
 *         inference thread inside a chunk of its session (a processor's inference hook or an
 *         engine's process, which run there inside the chunk, a warm-up pass's included: the
 *         call could wait for that chunk). A refused call changes nothing, and neither does one
 *         that runs out of memory (ANIRA_ERROR_OUT_OF_MEMORY): everything the removal allocates
 *         exists before the first row is marked, so the variant is still there and still runs.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_remove_variant(anira_handler* handler,
                                                               uint32_t variant,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Pushes one block into the input ring of in_slot, submits whatever inferences are due,
 * collects the completed ones and pops one block from the output ring of out_slot into
 * the memory of out; the two sample counts may differ under a time ratio, and the two
 * slots are independent (a model whose stream is input 1 and output 0 calls
 * anira_handler_process(handler, in, 1, out, 0, delivered)). Accepts a planar tensor
 * (ANIRA_TENSOR_PLANAR) as well as one block read by strides (interleaved is strides {1,
 * channels}) or packed, for any channel count; each side has its own description and its
 * own dtype, which must be its slot's ring dtype (nothing converts). A single form is
 * the form of a Streamed slot: the single form of a Static slot is
 * anira_handler_set_static_input / anira_handler_get_static_output, a State tensor is
 * carried by no Hard entry, and an in_slot or out_slot that names a Static or a State
 * tensor is refused (a generator with Static input 0 calls
 * anira_handler_set_static_input(0) and anira_handler_pop_data(0)). Every tensor is
 * validated before anything is pushed, so a refusal pushes nothing. Each tensor carries
 * one host block of the contract's host_block_max at most, ceil(b) samples of the block
 * b on its slot's stream (the header doc): a larger shape[1] is refused, never cut to
 * its tail. A block whose inference has not completed is an on_miss event: the
 * contract's policy fills out (ANIRA_MISS_ZEROS zeros, ANIRA_MISS_HOLD_LAST the last
 * delivered block, ANIRA_MISS_BYPASS min(shape[1] of in, shape[1] of out) samples per
 * channel of the input block when in_slot is the anchored input's slot and zeros past
 * it; any other slot zeros, ANIRA_MISS_CALLBACK what the contract's anira_miss_fn
 * writes) and the call returns ANIRA_MISSED, a success: the memory is valid and the
 * stream stays time-aligned. A refusal is a failure status (ANIRA_FAILED), recorded in
 * anira_handler_rt_error; a miss is not recorded. One tensor handed over as in and out
 * is in place, and ANIRA_MISS_BYPASS leaves it where it is; input and output memory that
 * overlap under two different descriptions (an interleaved input over planar views of
 * the same bytes) are undefined on an ANIRA_MISS_BYPASS miss. release, manager_ctx and
 * acquire of the tensors are not read: the memory is borrowed until the call returns. A
 * model with several Streamed inputs is driven by one call per host block over all of
 * them (anira_handler_process_multi); separate single-slot calls per stream keep the
 * streams aligned but lose ANIRA_MISS_BYPASS (the call that does not carry the anchored
 * slot fills zeros on a miss) and measure the driver ratio's wait of the other call by
 * the block the last anchored call moved. The submit: a call that hands chunks to the
 * inference threads (worker execution, a hybrid call's offered chunks) pushes them onto
 * the session's ring of the run list, which the inference threads take in the order
 * anira_contract_set_scheduling describes, and wakes the threads asleep on the semaphore
 * of the thread group that runs the handler's work once, for all of them, under
 * ANIRA_WAIT_BLOCKING, the idle wait of the thread group that runs the handler's work
 * (the default natively: anira_context_config_set_realtime_idle_wait;
 * anira_context_config_set_normal_idle_wait under a realtime ANIRA_THREADS_SHARED): a
 * system call on the driver thread while an inference thread sleeps there (on Apple
 * platforms one semaphore_signal per thread woken), made outside RealtimeSanitizer's
 * scope (the wake alone); under ANIRA_WAIT_SPIN_BACKOFF, and while no inference thread
 * sleeps, the submit makes no system call. Such a call reads the monotonic clock once,
 * when it pushes its first chunk (or at its start, when it waits under a finite budget),
 * and its chunks' deadlines count from that read (docs/sphinx/latency.rst, "A chunk's
 * deadline"); a call that hands no chunk to the inference threads reads none for them.
 * The wait: at a resolved driver_ratio of 0 (anira_contract_hard_set_driver_ratio;
 * ANIRA_DRIVER_RATIO_AUTO resolves to 0 under worker execution) the call never waits.
 * Above 0, a call that requests a Streamed output (shape[1] of out above 0) waits for
 * its block from the call's start, at most the ratio's share of the call's block's
 * period (shape[1] of the anchored tensor at the contract's host_rate; a call that does
 * not carry the anchored slot takes the block the last call that carried it moved, at
 * most host_block_max), and only until the block is deliverable, as a _wait twin with a
 * finite timeout waits (anira_handler_process_wait), and until the inferences the call
 * submitted are collected where the latency counts on that (a range whose every call's
 * inferences, run from idle inference threads, end inside the call's own wait; that
 * deadline is then no miss); the latency (anira_handler_get_latency) is sized for that
 * wait, so a block the inference completes within it is delivered and not missed. The
 * wait follows the chunks' completion words by the contract's driver_wait
 * (anira_contract_hard_set_driver_wait), runs outside RealtimeSanitizer's scope (the
 * wait alone, and the submit's wake below; the non-real-time mode's wait is not exempt),
 * and is bounded by its deadline whether or not an inference thread is inside its loop:
 * a host thread that lends itself through anira_inference_thread_execute may complete
 * the block meanwhile (on a context that starts no inference threads of its own
 * anira_handler_prepare logs a Warning for a ratio above 0). Each handler's ratio is its
 * own: several handlers on one driver thread may each spend their share of every block.
 * The entry stays ANIRA_NONBLOCKING: a host that sets a ratio above 0 accepts a wait of
 * that share of each block on its thread. An inline handler (ANIRA_EXECUTION_INLINE)
 * never waits: the call runs the inferences it completes on the handler's own executor,
 * after every pre_process of the call and before it collects, so the block it pops is
 * its own inferences' and nothing it does reads a clock on success; it takes their time
 * on the host's thread instead (the plan's verdict, anira_rt_verdict). A hybrid handler
 * (ANIRA_EXECUTION_HYBRID) runs its share the same way and hands a call's other chunks
 * to the inference threads; at a driver_ratio above 0 a call whose block is not
 * deliverable then waits for the chunks it needs (over a range whose calls collect what
 * they submit, for the chunks the inference threads took as well), from its start, at
 * most the ratio's share of its block's period, by the block rule and the contract's
 * driver_wait, outside RealtimeSanitizer's scope, and only where a wait can come (a
 * chunk of an earlier call in flight, or chunks this call shared): a call that runs
 * everything itself reads no clock.
 * @param handler The handler.
 * @param in The input block of in_slot: a host tensor of the logical shape [channels, samples]
 *        in the slot's dtype, planar, read by strides or packed; shape[1] is the number of
 *        samples pushed. Never written.
 * @param in_slot The slot of in: the tensor's position in the model config's input list; a
 *        Streamed tensor. A slot is that one number everywhere: every slot, in_slot and
 *        out_slot of this header, the positions of the arrays and delivered counts of
 *        the _multi forms and of anira_miss_fn, the latency vector, the plan report's
 *        slot rows and the slot of a processor's context accessors
 *        (anira_processor_input_role and its siblings) use it, each against the list of
 *        its side. The role of the tensor decides which entries take its slot: a
 *        Streamed one the block calls, a Static one anira_handler_set_static_input /
 *        anira_handler_get_static_output or an element of a _multi form, a State one no
 *        Hard entry. A host that does not want to hard-code the number resolves it by
 *        the tensor's canonical name at setup.
 * @param out The output block of out_slot, described the same way; shape[1] is the number of
 *        samples requested. The descriptor is never written, the memory it names is. The
 *        same tensor as in for in place.
 * @param out_slot The slot of out: the tensor's position in the model config's output list; a
 *        Streamed tensor. Independent of in_slot: the two lists are unrelated, and a
 *        model's stream need not stand at the same position on both sides.
 * @param delivered Receives the output samples delivered per channel, or NULL. A pure out
 *        parameter, written on every return: shape[1] of out on ANIRA_OK, 0 on
 *        ANIRA_MISSED and on a failure.
 * @return ANIRA_OK; ANIRA_MISSED for a missed block (out holds what the miss policy says);
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or tensor, an in_slot or out_slot out
 *         of range of its list or naming a Static or a State tensor, or a malformed tensor: a
 *         rank other than 2 (a zeroed tensor included), a domain other than ANIRA_DOMAIN_HOST
 *         and ANIRA_DOMAIN_HOST_PINNED, ANIRA_TENSOR_READ_ONLY on out, shape[0] other than the
 *         slot's channel count, a negative shape[1], and with shape[1] above 0: NULL memory, a
 *         plane count other than shape[0], a NULL plane, a negative stride, a stride of 0 on an
 *         axis longer than 1 unless every stride is 0, a channel that does not start on a
 *         multiple of the element size; and a shape[1] above one host block of host_block_max
 *         on the slot's stream (ceil of the block); ANIRA_ERROR_NOT_SUPPORTED for a flag bit
 *         this library does not know; ANIRA_ERROR_CONFIG for a dtype other than the slot's;
 *         ANIRA_ERROR_NOT_PREPARED before a successful prepare; ANIRA_ERROR_WRONG_CONTRACT on a
 *         handler prepared under an Async contract (its jobs go through anira_handler_submit),
 *         before any tensor is read. A tensor is checked in the order rank, domain, flags,
 *         shape, dtype, memory and strides, then its count against the block, in before out.
 *         Every failure but the NULL handler is recorded in anira_handler_rt_error.
 *         ANIRA_ERROR_CONCURRENT_CALL, behind every check and before anything moved, when
 *         another driver-thread entry of the handler is inside its call (the Hard entries,
 *         their _wait twins and anira_handler_get_available_samples read the plan table through
 *         one reader slot, each for the length of its call): two threads drive one handler,
 *         which the thread contract forbids, recorded like every other failure. One driver
 *         thread never meets it.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_process(anira_handler* handler,
                                                        const anira_tensor* in,
                                                        uint32_t in_slot,
                                                        const anira_tensor* out,
                                                        uint32_t out_slot,
                                                        size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief anira_handler_process over every slot at once, Static slots included. The call IS the
 * sequence it abbreviates, over the same functions: anira_handler_set_static_input for
 * every non-empty Static element of inputs, the streamed call over the Streamed
 * elements, anira_handler_get_static_output for every non-empty Static element of
 * outputs. So a Static input of the call is seen by every inference the call submits,
 * and a Static output holds the value of the latest inference the call or an earlier one
 * collected, whatever the block's status: ANIRA_MISS_ZEROS, ANIRA_MISS_HOLD_LAST and
 * ANIRA_MISS_BYPASS define nothing for a Static output, which is the stored value. Under
 * ANIRA_MISS_CALLBACK a missed block's non-empty Static output elements are filled with
 * the stored value first, then anira_miss_fn is called with these arrays and may
 * overwrite them; the get step is skipped for that block, and what the function wrote
 * never enters the store. The two arrays are handed to the copy path as they are; every
 * element is validated before anything is set or pushed, so one malformed tensor refuses
 * the whole call, no ring is written and no Static value changes. A Static input element
 * whose slot another thread is storing into at that moment
 * (anira_handler_set_static_input on a UI thread) is left out of this call, which waits
 * for no other writer: the block is processed, the slot takes the other store's value as
 * if that store had come a moment later, and nothing is recorded. Accepts planar tensors
 * for the Streamed elements, and each tensor has its own description and dtype; a Static
 * element is one block (ANIRA_TENSOR_PLANAR is refused). On a miss every requested
 * Streamed output holds what the policy says (ANIRA_MISS_BYPASS copies the anchored
 * input's block of this call into every requested streamed output of its dtype). Under a
 * resolved driver_ratio above 0 the call waits for its block as anira_handler_process
 * does when it requests a Streamed output; a call that requests none (every Streamed
 * output element empty, a model without a Streamed output) never waits here, and later
 * calls collect its inferences, the Static outputs they capture with them (only a _wait
 * twin waits for such a call).
 * @param handler The handler.
 * @param inputs One tensor per input slot, in slot order and covering every slot. The element
 *        of a Streamed slot is its host block, an empty tensor (shape[1] == 0) leaves
 *        the slot out. The element of a Static slot is the whole tensor in the spec's
 *        shape and dtype, exactly what anira_handler_set_static_input takes, or an empty
 *        tensor. The element of a State slot must be an empty tensor: anira feeds
 *        declared state itself, and anything else there is ANIRA_ERROR_INVALID_ARGUMENT.
 *        Empty is a rank of 1 or more with an extent of 0 (a spec extent is never 0; a
 *        zeroed record has rank 0 and is not empty); nothing else of it is read. Never
 *        written.
 * @param num_inputs The length of inputs; must be the number of tensors of the model config's
 *        input list, State tensors included.
 * @param outputs One tensor per output slot, in slot order and covering every slot; shape[1] of
 *        a Streamed element is the request, a Static element is the whole tensor in the
 *        spec's shape and dtype (what anira_handler_get_static_output takes), an empty
 *        tensor leaves its slot untouched, and the element of a State slot must be an
 *        empty tensor. The descriptors are never written.
 * @param num_outputs The length of outputs; must be the number of tensors of the model config's
 *        output list, State tensors included.
 * @param delivered An array of num_outputs counts, or NULL. A pure out parameter, written on
 *        every return: zeroed first; then, for a Streamed slot, delivered[i] is
 *        shape[1] of outputs[i] on ANIRA_OK and 0 on ANIRA_MISSED; for a Static slot
 *        it is the tensor's element count when the element is not empty and 0 when it
 *        is, on ANIRA_OK and on ANIRA_MISSED alike (the stored value is delivered
 *        either way); for a State slot it is always 0. All 0 on a refusal. It is
 *        never read: the request is shape[1] of each Streamed output tensor, so a
 *        miss leaves nothing to refill.
 * @return As anira_handler_process for the Streamed elements and as
 *         anira_handler_set_static_input / anira_handler_get_static_output for the Static ones
 *         (another shape ANIRA_ERROR_INVALID_ARGUMENT, another dtype ANIRA_ERROR_CONFIG,
 *         ANIRA_TENSOR_PLANAR ANIRA_ERROR_NOT_SUPPORTED), and ANIRA_ERROR_INVALID_ARGUMENT for
 *         a NULL array, a num_inputs or num_outputs other than the lengths of the model
 *         config's two lists, or an element at the position of a State tensor that is not the
 *         empty tensor. The inputs are checked before the outputs, each in slot order, the
 *         State positions in the same walk.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_process_multi(anira_handler* handler,
                                                              const anira_tensor* inputs,
                                                              uint32_t num_inputs,
                                                              const anira_tensor* outputs,
                                                              uint32_t num_outputs,
                                                              size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Pushes one block into the input ring of the slot and submits the inferences that are
 * due; nothing is popped (anira_handler_pop_data). Never waits, whatever the
 * driver_ratio: a later call collects the inferences. The submit wakes a sleeping
 * inference thread as anira_handler_process's does (a system call under the pool's
 * ANIRA_WAIT_BLOCKING). Accepts a planar tensor. A Static slot is refused (its single
 * form is anira_handler_set_static_input) and so is a State slot, which no Hard entry
 * carries, so a generator (no streamed input) has no slot this entry takes.
 * @param handler The handler.
 * @param in The input block of the slot, as in anira_handler_process.
 * @param slot The slot: the tensor's position in the model config's input list; a Streamed
 *        tensor.
 * @return ANIRA_OK, or a failure as in anira_handler_process (the checks of in), recorded in
 *         anira_handler_rt_error.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_push_data(anira_handler* handler,
                                                          const anira_tensor* in,
                                                          uint32_t slot) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief anira_handler_push_data over every input slot at once: anira_handler_set_static_input
 * for every non-empty Static element, then the push of the Streamed elements. Never
 * waits. Accepts planar tensors for the Streamed elements.
 * @param handler The handler.
 * @param inputs One tensor per input slot, as in anira_handler_process_multi.
 * @param num_inputs The length of inputs; must be the number of tensors of the model config's
 *        input list, State tensors included.
 * @return ANIRA_OK, or a failure as in anira_handler_process_multi (the checks of inputs),
 *         recorded in anira_handler_rt_error.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_push_data_multi(anira_handler* handler,
                                                                const anira_tensor* inputs,
                                                                uint32_t num_inputs) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Collects the completed inferences and pops one block from the output ring of the slot;
 * on a generator the request also pulls the next inference, whose submit wakes a
 * sleeping inference thread as anira_handler_process's does. At a resolved driver_ratio
 * of 0 it never waits, and it reads the clock only to date the chunks it hands to the
 * inference threads, once, as anira_handler_process does; above 0 a request (shape[1]
 * above 0) waits for its block as anira_handler_process does (over a range whose calls
 * collect what they submit, also for the inferences the push before it submitted), at
 * most the ratio's share of the call's block's period from the call's start: the pop's
 * own request on the anchored output of a generator, else the block the last push or
 * process carried on the anchored input (at most host_block_max). Accepts a planar
 * tensor. A missed block follows the miss policy and returns ANIRA_MISSED, where
 * ANIRA_MISS_BYPASS delivers zeros (a pop has no input block to pass through).
 * @param handler The handler.
 * @param out The output block of the slot, as in anira_handler_process; shape[1] is the
 *        request.
 * @param slot The slot: the tensor's position in the model config's output list; a Streamed
 *        tensor (a Static slot is refused: its single form is
 *        anira_handler_get_static_output; a State slot is refused: no Hard entry carries
 *        it).
 * @param delivered Receives the samples delivered per channel, or NULL; written on every return
 *        as in anira_handler_process.
 * @return ANIRA_OK; ANIRA_MISSED for a missed block; or a failure as in anira_handler_process
 *         (the checks of out), recorded in anira_handler_rt_error.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_pop_data(anira_handler* handler,
                                                         const anira_tensor* out,
                                                         uint32_t slot,
                                                         size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief anira_handler_pop_data over every output slot at once: the pop of the Streamed
 * elements, then anira_handler_get_static_output for every non-empty Static element
 * (under ANIRA_MISS_CALLBACK as in anira_handler_process_multi); an output whose tensor
 * is empty is left untouched. Under a resolved driver_ratio above 0 it waits as
 * anira_handler_pop_data does when it requests a Streamed output, and never when it
 * requests none. Accepts planar tensors for the Streamed elements.
 * @param handler The handler.
 * @param outputs One tensor per output slot, as in anira_handler_process_multi.
 * @param num_outputs The length of outputs; must be the number of tensors of the model config's
 *        output list, State tensors included.
 * @param delivered An array of num_outputs counts, or NULL; written on every return as in
 *        anira_handler_process_multi.
 * @return ANIRA_OK; ANIRA_MISSED for a missed block; or a failure as in
 *         anira_handler_process_multi (the checks of outputs), recorded in
 *         anira_handler_rt_error.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_pop_data_multi(anira_handler* handler,
                                                               const anira_tensor* outputs,
                                                               uint32_t num_outputs,
                                                               size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Stores the value of a Static input in the handler: the whole tensor, copied into a
 * buffer of the slot that no inference reads and then published as the slot's value with
 * one atomic exchange, so an inference never sees a torn tensor. Every inference
 * submitted after the call sees the new value, materialised into the model's input
 * tensor ahead of the processor's pre_process; a value set between two Hard calls
 * applies from the next submitted inference on. The store is the handler's, zeroed at
 * anira_handler_create, never resized, untouched by anira_handler_prepare and
 * anira_handler_reset: the entry is legal from create on, a value set before prepare
 * survives it, and a callback of any control entry may call it (an engine's or a
 * processor's prepare, of anira_handler_prepare and of anira_handler_add_variant alike).
 * 'Fits' is a check, never a clamp: there is no partial Static tensor and no count.
 * Legal on any thread, beside the playing stream too: a UI thread stores a parameter
 * while the driver thread processes. The driver thread, which takes the value when it
 * submits a chunk, never waits for a store and never retries: a slot holds three
 * buffers, the one the chunks read, the one a store writes and the one that changes
 * hands between them. One store of a slot at a time: a call that meets another thread
 * inside its store of the same slot stores nothing and returns
 * ANIRA_ERROR_CONCURRENT_CALL (call again); of two stores that do not overlap the later
 * one wins. No allocation, no lock, no wait.
 * @param handler The handler; prepared or not.
 * @param slot The slot: the tensor's position in the model config's input list; a Static
 *        tensor. A slot of any other role is refused.
 * @param tensor The whole tensor: a host tensor of exactly the spec's rank, extents and dtype
 *        (any dtype, the spec's; a Channel axis of any extent is one of its axes), over
 *        one block of host memory read by its strides in elements, all-zero strides
 *        being packed row-major. Never written; release, manager_ctx and acquire are not
 *        read, the memory is borrowed until the call returns.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or tensor, a slot out of
 *         range, a Streamed or a State slot, a domain other than ANIRA_DOMAIN_HOST and
 *         ANIRA_DOMAIN_HOST_PINNED, a rank or an extent other than the spec's (an empty tensor
 *         and a zeroed record included), NULL memory, a negative stride, a stride of 0 on an
 *         axis longer than 1 unless every stride is 0, memory that does not start on a multiple
 *         of the element size; ANIRA_ERROR_NOT_SUPPORTED for ANIRA_TENSOR_PLANAR (a Static
 *         tensor is one block) and for a flag bit this library does not know;
 *         ANIRA_ERROR_CONFIG for a dtype other than the spec's (nothing converts). Checked in
 *         the order slot, domain, flags, rank and extents, dtype, memory and strides. Each of
 *         these failures but the NULL handler is recorded in anira_handler_rt_error and logged
 *         once through the real-time queue; a refused call stores nothing.
 *         ANIRA_ERROR_CONCURRENT_CALL, behind every check, while another thread is inside its
 *         store of the same slot (another anira_handler_set_static_input, or a _multi form that
 *         carries the slot): a legal overlap, nothing stored, nothing recorded and nothing
 *         logged; call again.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_set_static_input(anira_handler* handler,
                                                                 uint32_t slot,
                                                                 const anira_tensor* tensor) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Reads the value of a Static output: the whole tensor the latest collected inference
 * produced, never torn. The handler captures it from the model's output tensor behind
 * the last processor's post_process, when a Hard entry collects the inference; after a
 * Hard call it is the value of the latest inference that call or an earlier one
 * collected. All zeros before the first capture. A chunk that completed as zeros
 * (dropped, or failed in a processor or in the engine) captures nothing, and
 * anira_handler_reset and anira_handler_prepare leave the store alone: it holds what the
 * model produced last. The miss policies define nothing for a Static output, and what an
 * anira_miss_fn writes into a caller's tensor never enters the store. Legal from
 * anira_handler_create on, on any thread and from several at once, beside the playing
 * stream too: a UI thread reads a meter while the driver thread processes. The capture
 * on the driver thread never waits for a reader. A read on another thread that overlaps
 * a capture takes its copy again, until one copy lies between two captures: it takes no
 * lock and holds the driver thread up by nothing, and it normally ends with its next
 * copy, but it has no fixed bound (the captures of one block's chunks follow one another
 * closely, and a driver thread that is preempted inside a capture keeps the read going
 * until it runs again). So a reader must not be a thread that keeps the driver thread
 * from running, such as a real-time thread of higher priority on the driver thread's
 * core. A read on the driver thread overlaps no capture. No allocation, no lock.
 * @param handler The handler; prepared or not. Not const: a refusal is recorded in its
 *        rt_error.
 * @param slot The slot: the tensor's position in the model config's output list; a Static
 *        tensor. A slot of any other role is refused.
 * @param out The whole tensor, described as for anira_handler_set_static_input; the descriptor
 *        is never written, the memory it names is, by its strides.
 * @return ANIRA_OK; the failures of anira_handler_set_static_input but
 *         ANIRA_ERROR_CONCURRENT_CALL (a read meets no other call), and
 *         ANIRA_ERROR_INVALID_ARGUMENT for ANIRA_TENSOR_READ_ONLY on out. Every failure but the
 *         NULL handler is recorded in anira_handler_rt_error; a refused call writes nothing.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_get_static_output(anira_handler* handler,
                                                                  uint32_t slot,
                                                                  const anira_tensor* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The stream latency of one output in samples of that output, valid from prepare on and
 * not while anira_handler_prepare runs: the 2.x arithmetic including the driver_ratio
 * credit: under a resolved driver_ratio above 0 the ordinary Hard entries wait for their
 * block up to that share of its period, and the latency counts on that wait. A generator
 * counts from its first process or pop after prepare or reset. Where the Hard contract
 * declared a stream latency for the slot (anira_contract_hard_set_latency), that figure
 * replaces the computed one.
 * @param handler A prepared handler.
 * @param slot The slot: the tensor's position in the model config's output list.
 * @return The latency; 0 for an output that is not Streamed (Static, State), a NULL or
 *         unprepared handler, a handler prepared under an Async contract (no stream) or an
 *         index out of range.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_handler_get_latency(const anira_handler* handler,
                                                        uint32_t slot) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The latency vector, index-aligned with the output list; valid from prepare on and not
 * while anira_handler_prepare runs. A slot the Hard contract declared a stream latency
 * for (anira_contract_hard_set_latency) reports that figure.
 * @param handler A prepared handler.
 * @param count In: the capacity of out; out: the number of output tensors.
 * @param out Receives one latency per output slot, in slot order: one entry per tensor of the
 *        model config's output list, 0 for one that is not Streamed (Static, State) and for
 *        every slot of a handler prepared under an Async contract; or NULL to ask for the
 *        count.
 * @return ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the total);
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or count; ANIRA_ERROR_NOT_PREPARED
 *         before a successful prepare.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_get_latencies(const anira_handler* handler,
                                                              uint32_t* count,
                                                              uint32_t* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Collects the completed inferences without waiting (running the post-processing of
 * each) and reports the samples waiting in the output ring of one channel; right after
 * prepare that is the reported latency.
 * @param handler The handler; not const, the call collects completed inferences.
 * @param slot The slot: the tensor's position in the model config's output list.
 * @param channel The channel, below the output's channel count.
 * @param out Receives the samples waiting in the output ring of that channel: 0 for an output
 *        without a ring (Static, State), and 0 on a failure.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or an index or a
 *         channel out of range; ANIRA_ERROR_NOT_PREPARED before a successful prepare;
 *         ANIRA_ERROR_WRONG_CONTRACT on a handler prepared under an Async contract. Every
 *         failure but the NULL handler is recorded in anira_handler_rt_error.
 *         ANIRA_ERROR_CONCURRENT_CALL as anira_handler_process.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_get_available_samples(anira_handler* handler,
                                                                      uint32_t slot,
                                                                      uint32_t channel,
                                                                      size_t* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Wait-free stream reset: the rings return to their post-prepare state (the latency
 * zeros re-seeded), in-flight results are discarded when they complete, the held block
 * of ANIRA_MISS_HOLD_LAST is dropped. Declared state (ANIRA_ROLE_STATE) is
 * re-initialised to zeros: not by this call, which stays one generation bump, but on the
 * inference thread at the first inference of the new stream, so an inference still in
 * flight across the reset can never seed the new stream with its state. The state a
 * session-exclusive engine keeps inside itself and the state a processor keeps between
 * chunks are re-initialised through their reset slots (anira_engine_desc.reset on the
 * inference thread, anira_processor_desc.reset on the thread that runs pre_process) at
 * the first chunk of the new stream; without a reset slot they stay untouched. Clears
 * anira_handler_rt_error and re-arms the real-time latches, logging the count of
 * failures suppressed since the last prepare or reset through the real-time queue.
 * @param handler The handler; NULL is a no-op.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_handler_reset(anira_handler* handler)
                                              ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The last real-time failure recorded on the handler: a contract violation of an
 * ANIRA_NONBLOCKING or _wait entry (ANIRA_ERROR_NOT_PREPARED,
 * ANIRA_ERROR_WRONG_CONTRACT, ANIRA_ERROR_CONFIG, ANIRA_ERROR_INVALID_STATE,
 * ANIRA_ERROR_INVALID_ARGUMENT, ANIRA_ERROR_NOT_SUPPORTED for a host tensor with a flag
 * this library does not know, ANIRA_ERROR_NOT_FOUND for an anira_handler_set_variant or
 * anira_handler_set_backend whose pair has no plan, ANIRA_ERROR_CONCURRENT_CALL for a
 * driver-thread entry that overlapped another one) or ANIRA_ERROR_ENGINE after a failed
 * inference (its output is zeros), or ANIRA_ERROR_CAPACITY after a hop the scheduler
 * dropped because no inference slot was free (its output is the miss policy's fill, at
 * its stream position) or because its session's ring of the run list had no room for its
 * chunk (its output is zeros at its stream position; the ring holds the whole chunk
 * pool, so only an anira bug gets there, logged once per prepare). An entry's
 * ANIRA_ERROR_CAPACITY return is back-pressure and never lands here, and neither does
 * the ANIRA_ERROR_CONCURRENT_CALL of a selection entry or of
 * anira_handler_set_static_input, a legal overlap. Last-wins; cleared by prepare and
 * reset. Each kind is logged once per prepare or reset through the real-time queue (a
 * violation flagged ANIRA_LOG_RECORD_CONTRACT_VIOLATION), later occurrences are counted
 * and the drain reports a persisting condition at most every 10 seconds. One relaxed
 * load: readable from any thread, a callback, a crash handler.
 * @param handler The handler.
 * @return ANIRA_OK when nothing was recorded since the last prepare or reset (or for a NULL
 *         handler); else the status.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_rt_error(const anira_handler* handler)
                                                         ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief anira_handler_process that waits for the block's inference, by the host's timeout
 * instead of the driver_ratio; an inline handler's (ANIRA_EXECUTION_INLINE) runs the
 * call's inferences itself and waits for nothing, with or without an inference thread,
 * as its ANIRA_NONBLOCKING entry does. A hybrid handler's (ANIRA_EXECUTION_HYBRID) runs
 * its share itself and waits by the timeout, by the rules below, for the chunks the
 * inference threads took; it is not refused for want of an inference thread (its call is
 * inline's work then), only when a chunk an inference thread holds finds none inside its
 * loop. A finite timeout counts from the start of the call and waits only until the
 * call's block is deliverable, at most to the timeout: every requested Streamed output's
 * ring holds the block, and the late samples of a missed block before it, which the call
 * discards first. Later inferences in flight are not waited for: one done by the time
 * the block is ready is collected by this call, one not done yet by a later call, and a
 * Static output it captures arrives with the call that collects it. Over a range whose
 * every call's inferences, run from idle inference threads, end inside the call's own
 * wait, the latency and the inference slots count on each call collecting the inferences
 * it submitted: there a call also waits, at most to the timeout, until they are
 * collected, and that timeout is no miss. A call that requests no Streamed output (a
 * _multi form that pops nothing, a model without a Streamed output) waits until the
 * inferences it submitted itself are collected. ANIRA_WAIT_FOREVER waits for every
 * inference in flight, this call's included. Each inference is waited for on its
 * completion word by the contract's driver_wait (anira_contract_hard_set_driver_wait):
 * the backoff schedule's immediate and paused looks and then asleep on its semaphore
 * under ANIRA_WAIT_BLOCKING, the native default, or polling the word with a backoff
 * whose every sleep ends at the deadline at the latest under ANIRA_WAIT_SPIN_BACKOFF. A
 * block not completed at the timeout is an on_miss event as in the ANIRA_NONBLOCKING
 * entry, ANIRA_MISSED. Without an inference thread inside its loop
 * (anira_inference_thread_run_loop, or the context's thread groups) the call does what
 * the ANIRA_NONBLOCKING entry does, records ANIRA_ERROR_INVALID_STATE in
 * anira_handler_rt_error and returns it at once; a thread leaving during a wait is
 * noticed within 10 ms. A host that pumps anira_inference_thread_execute itself is not
 * counted and uses the ANIRA_NONBLOCKING entries. Accepts a planar tensor. Legal from
 * the driver thread only if the host accepts a wait there; on WebAssembly every wait
 * spins. On an audio thread the wait is a priority inversion by construction: the audio
 * thread waits for an inference only an inference thread, at a lower priority, can
 * complete, and a semaphore or a futex has no owner to inherit the priority, so only the
 * timeout bounds it (the troubleshooting page's ordering rule). Whatever thread calls it
 * is the handler's driver thread for the length of the call, the wait included: a _wait
 * twin never overlaps another driver-thread entry or _wait twin of the same handler
 * (ANIRA_ERROR_CONCURRENT_CALL).
 * @param handler The handler.
 * @param in The input block of in_slot, as in anira_handler_process.
 * @param in_slot The slot of in: the tensor's position in the model config's input list; a
 *        Streamed tensor, as in anira_handler_process.
 * @param out The output block of out_slot, as in anira_handler_process; the same tensor as in
 *        for in place.
 * @param out_slot The slot of out: the tensor's position in the model config's output list; a
 *        Streamed tensor, independent of in_slot, as in anira_handler_process.
 * @param delivered Receives the output samples delivered per channel, or NULL; written on every
 *        return as in anira_handler_process, except on ANIRA_ERROR_INVALID_STATE,
 *        where it holds what the nonblocking stem delivered.
 * @param timeout_ms How long to wait for the block, counted from the start of the call: 0 or
 *        more milliseconds (a value at or above 1e12 is without limit), or
 *        ANIRA_WAIT_FOREVER, without limit and for every inference in flight. Any
 *        other negative value and NaN are ANIRA_ERROR_INVALID_ARGUMENT, recorded
 *        (3.0.0-alpha's ANIRA_WAIT_CONTRACT, -2.0, among them: the ordinary entry
 *        waits by the driver_ratio).
 * @return As anira_handler_process (ANIRA_MISSED for a block not completed at the timeout),
 *         ANIRA_ERROR_INVALID_ARGUMENT for a timeout_ms that is neither 0 or more nor
 *         ANIRA_WAIT_FOREVER, or ANIRA_ERROR_INVALID_STATE without an active inference thread.
 * @par Thread contract
 * [any-thread, blocking]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_process_wait(anira_handler* handler,
                                                             const anira_tensor* in,
                                                             uint32_t in_slot,
                                                             const anira_tensor* out,
                                                             uint32_t out_slot,
                                                             size_t* delivered,
                                                             double timeout_ms) ANIRA_NOEXCEPT;

/**
 * @brief anira_handler_process_multi that waits for the block's inference, as
 * anira_handler_process_wait does. Accepts planar tensors.
 * @param handler The handler.
 * @param inputs One tensor per input slot, as in anira_handler_process_multi.
 * @param num_inputs The length of inputs; must be the number of tensors of the model config's
 *        input list, State tensors included.
 * @param outputs One tensor per output slot, as in anira_handler_process_multi.
 * @param num_outputs The length of outputs; must be the number of tensors of the model config's
 *        output list, State tensors included.
 * @param delivered An array of num_outputs counts, or NULL; written on every return as in
 *        anira_handler_process_multi, except on ANIRA_ERROR_INVALID_STATE, where it
 *        holds what the nonblocking stem delivered.
 * @param timeout_ms As in anira_handler_process_wait.
 * @return As anira_handler_process_multi (ANIRA_MISSED for a block not completed at the
 *         timeout), ANIRA_ERROR_INVALID_ARGUMENT for a timeout_ms as in
 *         anira_handler_process_wait, or ANIRA_ERROR_INVALID_STATE without an active inference
 *         thread.
 * @par Thread contract
 * [any-thread, blocking]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_process_multi_wait(anira_handler* handler,
                                                                   const anira_tensor* inputs,
                                                                   uint32_t num_inputs,
                                                                   const anira_tensor* outputs,
                                                                   uint32_t num_outputs,
                                                                   size_t* delivered,
                                                                   double timeout_ms) ANIRA_NOEXCEPT;

/**
 * @brief anira_handler_pop_data that waits for the block's inference, as
 * anira_handler_process_wait does: a finite timeout until the block is deliverable (over
 * a range whose calls collect what they submit, until the inferences in flight are
 * collected too), ANIRA_WAIT_FOREVER for every inference in flight. A block not
 * completed at the timeout is ANIRA_MISSED (ANIRA_MISS_BYPASS delivers zeros, a pop has
 * no input block to pass through). Accepts a planar tensor.
 * @param handler The handler.
 * @param out The output block of the slot, as in anira_handler_process; shape[1] is the
 *        request.
 * @param slot The slot: the tensor's position in the model config's output list.
 * @param delivered Receives the samples delivered per channel, or NULL; written on every return
 *        as in anira_handler_process, except on ANIRA_ERROR_INVALID_STATE, where it
 *        holds what the nonblocking stem delivered.
 * @param timeout_ms As in anira_handler_process_wait.
 * @return As anira_handler_pop_data (ANIRA_MISSED for a block not completed at the timeout),
 *         ANIRA_ERROR_INVALID_ARGUMENT for a timeout_ms as in anira_handler_process_wait, or
 *         ANIRA_ERROR_INVALID_STATE without an active inference thread.
 * @par Thread contract
 * [any-thread, blocking]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_pop_data_wait(anira_handler* handler,
                                                              const anira_tensor* out,
                                                              uint32_t slot,
                                                              size_t* delivered,
                                                              double timeout_ms) ANIRA_NOEXCEPT;

/**
 * @brief anira_handler_pop_data_multi that waits for the block's inference, as
 * anira_handler_pop_data_wait does. Accepts planar tensors.
 * @param handler The handler.
 * @param outputs One tensor per output slot, as in anira_handler_process_multi.
 * @param num_outputs The length of outputs; must be the number of tensors of the model config's
 *        output list, State tensors included.
 * @param delivered An array of num_outputs counts, or NULL; written on every return as in
 *        anira_handler_process_multi, except on ANIRA_ERROR_INVALID_STATE, where it
 *        holds what the nonblocking stem delivered.
 * @param timeout_ms As in anira_handler_pop_data_wait.
 * @return As anira_handler_pop_data_multi (ANIRA_MISSED for a block not completed at the
 *         timeout), ANIRA_ERROR_INVALID_ARGUMENT for a timeout_ms as in
 *         anira_handler_process_wait, or ANIRA_ERROR_INVALID_STATE without an active inference
 *         thread.
 * @par Thread contract
 * [any-thread, blocking]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_pop_data_multi_wait(anira_handler* handler,
                                                                    const anira_tensor* outputs,
                                                                    uint32_t num_outputs,
                                                                    size_t* delivered,
                                                                    double timeout_ms) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_HANDLER_H */
