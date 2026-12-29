#ifndef ANIRA_INFERENCEMANAGER_H
#define ANIRA_INFERENCEMANAGER_H

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "Core.h"
#include "HardStream.h"
#include "InferenceThread.h"
#include "SessionElement.h"
#include "TimeEstimate.h"
#include "Warmup.h"

/// The context config the 3.x constructor takes (its body is src/capi/handles.h).
struct anira_context_config;

namespace anira {

/// The real-time latch the 3.x constructor hands the session (include/anira/utils/RtLatch.h).
struct RtLatch;

/**
 * @brief Central manager class for coordinating neural network inference operations
 *
 * The InferenceManager class serves as the primary coordinator for neural network
 * inference in real-time audio processing applications. It manages the complete
 * inference pipeline including input preprocessing, backend execution scheduling,
 * output postprocessing, and session management with multiple inference threads.
 *
 * Key responsibilities:
 * - Managing inference sessions and thread coordination
 * - Handling input/output data flow and buffering
 * - Running every chunk through the handler's processor runner
 * - Managing latency compensation and sample counting
 * - Providing thread-safe access to inference operations
 * - Supporting both real-time and non-real-time processing modes
 *
 * The manager supports multiple processing patterns:
 * - Synchronous processing with immediate input/output
 * - Asynchronous push/pop processing for decoupled operation
 * - Multi-tensor processing for complex model architectures
 * - Custom latency handling for different model types
 *
 * Host blocks reach the rings through one copy path, written over anira_tensor (see "The
 * tensor stems" below): one tensor per slot, of any ring element type, planar, contiguous or
 * interleaved. The manager takes host tensors and nothing else; a caller that holds channel
 * pointers, a host of the C ABI included, presents them as planar float32 tensors with
 * anira_tensor_init_host_planar().
 *
 * @note This class coordinates between multiple components and should be used
 *       as the primary interface for inference operations rather than directly
 *       accessing lower-level components.
 *
 * @see InferenceThread, Core, SessionElement
 */
class InferenceManager : private DroppedHops {
public:
    /**
     * @brief Default constructor is deleted to prevent uninitialized instances
     */
    InferenceManager() = delete;

    /**
     * @brief The session over exactly the plans asked for
     *
     * Creates the session through Core::create_session() with the plan requests (one plan
     * per entry, in dense-index order: a C-created handler's plans), the context config as
     * the handler's context holds it (the core reads its six scalars and reconciles them
     * against the configuration in effect) and the handler's real-time latch. The table is
     * the session's for its life: nothing replaces it.
     *
     * @param handler The C handler the session is made for (SessionElement::m_handler)
     * @param processor The handler's processor runner: the phases of every chunk, and the port
     * vectors that hold the session's rings (it outlives the manager)
     * @param bounds What sizes the session over the handler's variants (VariantBounds), copied
     * @param derived The form of the stream: what the validator derived for the handler's
     * variants under the contract
     * @param hard The Hard half of the contract the handler is prepared under (the two
     * outlive the manager: the session reads them by reference)
     * @param requests The plans, in dense-index order; never empty
     * @param context_config The context's configuration (anira_context_config_*)
     * @param rt_latch The handler's latch the session records its failures into; nullptr
     * gives the session its own
     * @param selection The handler's atomic that holds the selected plan (it outlives the
     * manager); nullptr gives the session its own
     * @throws std::invalid_argument for an empty request list
     */
    InferenceManager(const anira_handler& handler,
                     capi::ProcessorRunner& processor,
                     const VariantBounds& bounds,
                     const capi::Derived& derived,
                     const capi::HardContract& hard,
                     std::vector<engine::PlanRequest> requests,
                     const anira_context_config& context_config,
                     anira::RtLatch* rt_latch = nullptr,
                     std::atomic<uint32_t>* selection = nullptr);

    /**
     * @brief Destructor that properly cleans up inference resources
     *
     * Ensures proper shutdown of inference threads, cleanup of sessions,
     * and release of all managed resources.
     */
    ~InferenceManager() override;

    /**
     * @brief Prepares the session for the Hard contract it reads
     *
     * Sizes the session for the contract's host blocks, budget and driver ratio (Core::
     * prepare_session()), with the caller's latencies and the element type of every send and
     * receive ring named per slot, and readies the copy path. This method must be called
     * before processing begins, and again whenever the contract changes.
     *
     * @param custom_latencies A caller's latency per output tensor (see CustomLatencies)
     * @param ring_dtypes The ring dtype of every slot (see RingDtypes; float32 for every slot
     * not named)
     */
    void prepare(const CustomLatencies& custom_latencies = {}, const RingDtypes& ring_dtypes = {});

    /**
     * @brief The inference time at each window the next prepare() sizes the session for
     *
     * The contract's explicit budget for every window until it is set (HardStream::m_budget): a
     * handler sets it before each prepare, the provisional figure of its warm-up pass and then
     * the pass's result, the estimate covering every plan's (D34). Control thread, while no chunk
     * of the session exists.
     *
     * @param budget The inference time at each window in ms (LatencyCalculator's T)
     */
    void set_budget(const TimeEstimate& budget) noexcept;

    /**
     * @brief One plan's warm-up through the prepared session (Core::warm_up_plan()): one pass,
     * or one per window length D34 measures where the calls vary in length
     *
     * Control thread, after prepare() and before any chunk of the session exists; a
     * prepare() again clears what the passes left.
     *
     * @param plan The plan's dense index
     * @return What the passes measured, the points among it
     * @throws StatusError as Core::warm_up_plan()
     */
    WarmupFigure warm_up_plan(uint32_t plan);

    /**
     * @name The tensor stems
     *
     * The host<->ring copy path, and the only way into it: what an entry that takes host
     * tensors calls. A call hands over one anira_tensor per slot, in slot order and
     * covering every slot of that side: `inputs` has one tensor per input tensor of the
     * model config, `outputs` one per output tensor.
     *
     * The stems move the streamed slots. A non-streamable slot (no hop: a Static or a State
     * tensor) has no ring and is not the copy path's:
     * its tensor is never read, whatever it holds, its delivered count is always 0, and a miss
     * leaves its memory alone. Its values travel beside the stems: through the static ports of a
     * 3.x handler (whole tensors in the spec's shape, src/capi/port.h).
     *
     * The tensor of a streamed slot is a host block of the logical shape `[channels, samples]`,
     * over memory in one of three descriptions, for any channel count:
     * - planar (ANIRA_TENSOR_PLANAR): `handle.planes.ptrs[c]` is channel `c`; `byte_offset` and
     *   `strides[1]` apply inside each plane, `strides[0]` is ignored;
     * - one block read by `strides` (in elements): channel `c` starts `c * strides[0]`
     *   elements after `handle.host.ptr + byte_offset` and its samples are `strides[1]`
     *   elements apart. Interleaved is `{1, channels}`, contiguous is `{samples, 1}`;
     * - one block with all-zero strides: packed row-major, that is `{samples, 1}`.
     *
     * Every description is copied straight between the host memory and the ring, one strided
     * ring call per channel, with no intermediate copy; a unit stride is the ring's plain
     * block copy.
     *
     * The request of a slot is `shape[1]`: the samples to push, or to pop. A slot whose
     * `shape[1]` is 0 is not touched and its memory arm is not read, so an empty tensor may carry
     * NULL memory: that is how a call leaves a slot out. The descriptors are const: anira never
     * writes a tensor, an output's included; it writes the memory the output names. In place is the
     * same tensor on both sides (or two tensors that describe the same memory the same way).
     *
     * Trust. The descriptors are validated by the caller (the library's own check is
     * anira::tensor_run::check_host_tensor, src/scheduler/TensorRun.h). The manager takes on
     * trust the rank (2), the domain (host memory), `shape[0]` (the slot's channel count), the
     * pointers, `byte_offset` and the strides (1 or more on the sample axis, or all zero), and
     * does not check them again: a malformed tensor is undefined behaviour here. The one thing
     * it checks is the dtype, because the float faces reach it without a validator: the
     * tensor's dtype must be the slot's (the ring dtype, see RingDtypes), nothing
     * converts. A mismatched input is not pushed; a mismatched output is zero-filled at the
     * tensor's own element size, is not popped and reports 0; either is logged once through
     * the real-time queue (RtSite::TensorDtypeMismatch).
     *
     * The returned array is the manager's own, one delivered count per output slot, valid
     * until the next call: the request of a delivered block, 0 for a non-streamable slot and
     * for every slot of a missed block (last_block_missed()). Nothing bounds a
     * request by the host block size: a push larger than the send ring keeps its tail, a
     * request the receive ring cannot serve is a miss.
     *
     * On a miss, ZEROS and HOLD_LAST work for every description. BYPASS copies the anchored
     * input's channels to every streamed output whose dtype is the input's, whatever the two
     * descriptions, and leaves the samples where they are when both name the same run (the
     * in-place call); input and output memory that overlap under two different descriptions
     * (an interleaved input over planar views of the same bytes) are undefined on a BYPASS
     * miss. The delivered path is safe for any description: the input is read completely
     * before an output is written.
     *
     * None of them allocates. process_nowait(), pop_data_nowait() and push_data() never wait
     * and are real-time safe. process() and pop_data(), the ordinary Hard entries' stems, are
     * the two nowait stems unless the resolved driver ratio is above 0 and the call requests a
     * Streamed output (waits_by_ratio()): then they wait for the call's block, up to the
     * ratio's share of its period. process_wait(), pop_data_wait() and the deadline form of
     * pop_data() wait.
     *
     * The plan table. Every stem that submits a chunk stamps it from a published version of
     * the session's plan table, read through a lease (SessionElement::claim_plans). `plans` is
     * that version: a C entry claims the lease first, holds it for its whole call and passes
     * its table, so every chunk of the call is stamped from one version and the entry can
     * refuse before anything moved when the reader slot is held. A caller that holds no lease
     * (a white-box caller of the stems) passes NULL: the stem claims one for its submission,
     * and when another caller holds the slot it submits nothing in this call: the hops stay in the
     * send rings, and the next call submits them.
     */
    ///@{

    /**
     * @brief A read lease on the session's plan table for one call of the driver thread
     *
     * SessionElement::claim_plans(): what a C entry claims before its stem, holds until it
     * returns, and passes the stem as `plans` (`&lease->data()`).
     *
     * @return The lease, or nothing while another caller holds the reader slot
     */
    std::optional<SessionElement::PlanLease> claim_plans() const noexcept ANIRA_NONBLOCKING {
        return m_session->claim_plans();
    }

    /**
     * @brief The wait-free process call: push, submit, collect what completed, pop
     *
     * Pushes the input, registers the output demand, submits the block and collects the
     * results that have completed (Core::new_data_request(), which never waits) before
     * popping; a block that has not completed is delivered through the miss policy
     * (set_miss_policy()) and counted as missing. What a _wait twin runs without an inference
     * thread. Loads the call's counts (load_call_counts()) and runs its body,
     * process_nowait_loaded(), which process() runs on the counts it loaded when the call does
     * not wait (waits_by_ratio()).
     *
     * @param inputs One tensor per input slot (see "The tensor stems")
     * @param outputs One tensor per output slot; the same tensor as the input for in place
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @param share Whether the call shares its chunks with the inference threads, decided
     * once at the call's entry (shares_call()), never defaulted, so that no caller turns sharing
     * off unawares; false: the call runs every chunk it forms itself (a session that is not hybrid
     * never shares)
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Real-time safe: allocates nothing, never waits.
     */
    const size_t* process_nowait(const anira_tensor* inputs,
                                 const anira_tensor* outputs,
                                 const SessionElement::PlanTable* plans,
                                 bool share);

    /**
     * @brief The process call that waits up to a budget for the block's result
     *
     * Like process_nowait(), but waits for what the call needs. A finite budget counts from the
     * call's start (the clock is read before anything moves) and waits by the block rule
     * (wait_for_block()): until the call's block is deliverable, at most to the deadline, and
     * not for later chunks in flight; a call that requests no Streamed output, and every call of a
     * session whose figures count on it (LatencyCalculator::calls_collect_what_they_form), waits
     * until the chunks it formed are collected. A budget of
     * std::chrono::steady_clock::duration::max() waits without limit by the every-chunk rule
     * (Core::wait_for_every_chunk()): every chunk in flight is collected, this call's included.
     * Either way a chunk is waited for by Core::wait_for_chunk(), which re-checks that an inference
     * thread runs (Core::WaitOutcome::NoThread otherwise), unless `waiter` is the driver ratio's.
     * Reads the clock, loads the call's counts (load_call_counts()) and runs its body,
     * process_wait_loaded(), which process() runs on the counts it loaded when the call waits.
     *
     * @param inputs One tensor per input slot (see "The tensor stems")
     * @param outputs One tensor per output slot; the same tensor as the input for in place
     * @param budget How long to wait at most (duration::max() = without limit)
     * @param outcome How the wait ended
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @param waiter Whose wait (Core::Waiter): Explicit for a _wait twin, DriverRatio for the
     * ordinary entry's wait (process()), finite budgets only
     * @param share Whether the call shares its chunks with the inference threads, decided
     * once at the call's entry (shares_call()), never defaulted, so that no caller turns sharing
     * off unawares; false: the call runs every chunk it forms itself (a session that is not hybrid
     * never shares)
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Not real-time safe for as long as it waits.
     */
    const size_t* process_wait(const anira_tensor* inputs,
                               const anira_tensor* outputs,
                               std::chrono::steady_clock::duration budget,
                               Core::WaitOutcome& outcome,
                               const SessionElement::PlanTable* plans,
                               Core::Waiter waiter,
                               bool share);

    /**
     * @brief Pushes input to the inference pipeline for asynchronous processing
     *
     * Queues input for processing without waiting for results: the input side of the
     * decoupled push/pop pattern. Finished inferences are collected here as well, as long as
     * the receive buffers have room for them (Core::collect_completed()), so push-only usage
     * never exhausts the inference structs; a host that never pops a streamed output is
     * warned. On a generator session (no streamable input) there is nothing to push: inference
     * is driven by the output demand of the process and pop forms.
     *
     * @param inputs One tensor per input slot (see "The tensor stems")
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     *
     * @note Real-time safe: allocates nothing, never waits.
     */
    void push_data(const anira_tensor* inputs, const SessionElement::PlanTable* plans = nullptr);

    /**
     * @brief Pops processed output from the inference pipeline without waiting
     *
     * The output side of the decoupled push/pop pattern: collects what has completed and
     * pops, without waiting. On a generator session (no streamable input) this is the pull
     * that drives inference: the requested number of samples on the reference output is added
     * to the demand and one inference is submitted per postprocess_output_size demanded
     * samples, before results are collected. What a _wait twin runs without an inference
     * thread. Loads the call's counts (load_call_counts(), the empty tensors on the input side)
     * and runs its body, pop_data_nowait_loaded(), which pop_data() runs on the counts it loaded
     * when the call does not wait (waits_by_ratio()).
     *
     * @param outputs One tensor per output slot (see "The tensor stems")
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @param share Whether the call shares its chunks with the inference threads, decided
     * once at the call's entry (shares_call()), never defaulted, so that no caller turns sharing
     * off unawares; false: the call runs every chunk it forms itself (a session that is not hybrid
     * never shares)
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Real-time safe: allocates nothing, never waits.
     */
    const size_t* pop_data_nowait(const anira_tensor* outputs,
                                  const SessionElement::PlanTable* plans,
                                  bool share);

    /**
     * @brief The ordinary pop: pop_data_nowait(), or under the driver ratio a wait for the block
     *
     * When the call waits (waits_by_ratio(): a resolved driver ratio above 0 and a Streamed
     * output requested) this is pop_data_wait() with ratio_budget(), the deadline counted from
     * the call's start, as the driver ratio's wait (Core::Waiter::DriverRatio), the outcome
     * dropped; otherwise pop_data_nowait(), which never waits and reads the clock only to date
     * a chunk it hands to the inference threads (begin_call()). The call's counts are loaded
     * once, at its top (load_call_counts()), for the wait decision and the stem's body
     * (pop_data_wait_loaded(), pop_data_nowait_loaded()) alike. The stem of
     * anira_handler_pop_data and anira_handler_pop_data_multi.
     *
     * @param outputs One tensor per output slot (see "The tensor stems")
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Real-time safe when it does not wait; its wait runs outside RealtimeSanitizer's
     * scope (Core::wait_for_chunk).
     */
    const size_t* pop_data(const anira_tensor* outputs,
                           const SessionElement::PlanTable* plans = nullptr);

    /**
     * @brief pop_data() that waits up to a budget for the next result
     *
     * Registers the output demand (a generator is submitted here), then waits as
     * process_wait() does and pops. There is no input in a pop, so a BYPASS miss delivers
     * zeros. Reads the clock, loads the call's counts (load_call_counts(), the empty tensors on
     * the input side) and runs its body, pop_data_wait_loaded().
     *
     * @param outputs One tensor per output slot (see "The tensor stems")
     * @param budget How long to wait at most (duration::max() = without limit)
     * @param outcome How the wait ended
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @param waiter Whose wait (Core::Waiter), as process_wait()'s
     * @param share Whether the call shares its chunks with the inference threads, decided
     * once at the call's entry (shares_call()), never defaulted, so that no caller turns sharing
     * off unawares; false: the call runs every chunk it forms itself (a session that is not hybrid
     * never shares)
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Not real-time safe for as long as it waits.
     */
    const size_t* pop_data_wait(const anira_tensor* outputs,
                                std::chrono::steady_clock::duration budget,
                                Core::WaitOutcome& outcome,
                                const SessionElement::PlanTable* plans,
                                Core::Waiter waiter,
                                bool share);

    /**
     * @brief The ordinary process call: process_nowait(), or under the driver ratio a wait for
     * the block
     *
     * When the call waits (waits_by_ratio(): a resolved driver ratio above 0 and a Streamed
     * output requested) this is process_wait() with ratio_budget(), the ratio's share of the
     * call's block on the reference stream, the deadline counted from the call's start, as the
     * driver ratio's wait (Core::Waiter::DriverRatio: bounded by its deadline, whether an
     * inference thread is in its loop or not), the outcome dropped: the wait the latency was
     * sized for. Otherwise it is process_nowait(), which never waits and reads the clock only to
     * date a chunk it hands to the inference threads (begin_call()). The call's counts are
     * loaded once, at its top (load_call_counts()), for the wait decision and the stem's body
     * (process_wait_loaded(), process_nowait_loaded()) alike. The stem of
     * anira_handler_process and anira_handler_process_multi; the tensors pass through as they
     * are.
     *
     * @param inputs One tensor per input slot (see "The tensor stems")
     * @param outputs One tensor per output slot; the same tensor as the input for in place
     * @param plans The plan table of the caller's lease, or NULL (see "The plan table")
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Real-time safe when it does not wait; its wait runs outside RealtimeSanitizer's
     * scope (Core::wait_for_chunk).
     */
    const size_t* process(const anira_tensor* inputs,
                          const anira_tensor* outputs,
                          const SessionElement::PlanTable* plans = nullptr);

    /**
     * @brief The 2.x deadline pop over host tensors
     *
     * Registers the output demand (a generator is submitted here), then waits until
     * `wait_until` for the block by the block rule (wait_for_block(), by the handler's
     * driver_wait; time_point::max() is no deadline: every chunk in flight) and pops. As in 2.x
     * a session without a driver ratio (2.x's blocking ratio) waits for nothing and collects
     * nothing: the call pops what the receive rings hold, and the site
     * RtSite::DeadlinePopWithoutRatio records it once. The 2.x face's deadline pop;
     * pop_data_wait() is the 3.x form, which waits under any ratio and reports how the wait
     * ended.
     *
     * @param outputs One tensor per output slot (see "The tensor stems")
     * @param wait_until Time point until which the call waits for the result
     * @return The delivered count per output slot (0 on a miss)
     *
     * @note Not real-time safe for as long as it waits.
     */
    const size_t* pop_data(const anira_tensor* outputs,
                           std::chrono::steady_clock::time_point wait_until);

    /**
     * @brief Whether an ordinary call waits for its block (process(), pop_data())
     *
     * Its resolved driver ratio is above 0, the call requests a Streamed output
     * (requests_stream(): a Streamed output slot with `shape[1]` above 0, in its ring dtype),
     * and the session is not inline (an inline session runs the call's inferences inside the
     * call and never waits). A call that requests none (a push, a sink's process, a multi form
     * that pops nothing) never waits in an ordinary entry; its chunks are collected by later
     * calls.
     * - Worker: whether an inference thread is inside its loop does not matter: the wait is
     *   bounded by its deadline, and a host thread that pumps anira_inference_thread_execute may
     *   complete the chunks meanwhile.
     * - Hybrid: only when a wait can come, so that a call that runs everything itself reads no
     *   clock: a chunk of an earlier call is still in flight (the inference threads hold it, or
     *   it is done and not collected yet), or this call shares its chunks (`share`, and the call
     *   can form two chunks or more, forms_several_chunks()).
     *
     * Reads the counts its entry loaded (load_call_counts(), at the top of process() and
     * pop_data()); loads nothing.
     *
     * @param inputs One tensor per input slot, or NULL for a pop
     * @param outputs One tensor per output slot
     * @param share The call's sharing decision (shares_call(), read once by its entry)
     * @return Whether the call waits
     */
    bool waits_by_ratio(const anira_tensor* inputs, const anira_tensor* outputs, bool share) const;

    /**
     * @brief Whether a call of this session shares its chunks with the inference threads: a
     * hybrid session's while an inference thread is inside its loop
     * (InferenceThread::any_loop_active)
     *
     * Read once per call, by its entry (process(), pop_data(), push_data(), the deadline pop and
     * a C entry that runs a stem directly, a _wait twin's), and passed down: the wait decision
     * (waits_by_ratio()) and the batch runner (Core::run_batch, whose offers it decides) see one
     * answer for the call. Wait-free, one relaxed load.
     */
    bool shares_call() const noexcept;

    /**
     * @brief Whether the call could form two chunks or more before it forms any (an upper bound:
     * the call forms fewer when the struct pool runs out): what decides whether a hybrid call
     * shares its chunks
     *
     * The windows the call forms (D22, capi::CallAnchorHops::windows_over over the Hard stream's
     * call hops) over its anchor elements: an input-driven session's, per Streamed input the
     * samples its send ring holds and the call pushes, in anchor elements (a slot that follows the
     * anchor hop by its ratio; where only one anchor hop is legal in whole hops of each slot),
     * the fewest over the inputs (a pop pushes nothing and forms nothing); a generator's, the
     * demand and the call's request on the reference output. Reads the counts the call's entry
     * loaded (load_call_counts()); no clock.
     *
     * @param inputs One tensor per input slot, or NULL for a pop
     * @return Whether the call forms two chunks or more
     */
    bool forms_several_chunks(const anira_tensor* inputs) const;

    /**
     * @brief The wait of one ordinary call under the driver ratio: the ratio's share of the
     * call's block
     *
     * The resolved driver ratio times the duration of the call's block on the reference stream
     * at the contract's host_rate, truncated to whole microseconds. The call's block is
     * `shape[1]` of its reference tensor (the anchored input, or the anchored output of a
     * generator) when the call carries it; a call that does not (a pop of an input-driven
     * session, a multi form that leaves the anchored slot out) takes the reference block the
     * last call that carried it moved (m_reference_block, 0 before the first). Either is capped at
     * host_block_max. So a host that runs blocks of 64 samples under a range up to 1024 waits a
     * share of 64 samples, as the latency calculation's beta counts it, never of 1024.
     *
     * @param inputs One tensor per input slot, or NULL for a pop
     * @param outputs One tensor per output slot
     * @return The wait budget
     */
    std::chrono::steady_clock::duration ratio_budget(const anira_tensor* inputs,
                                                     const anira_tensor* outputs) const noexcept;

    /**
     * @brief How many ordinary calls took the driver ratio's wait since the session's prepare
     *
     * A test seam: process() and pop_data() count each call that waits_by_ratio() sent to the
     * waiting stem, before the wait. Driver thread only.
     */
    uint64_t ratio_waits() const noexcept { return m_ratio_waits; }

    ///@}

    /**
     * @brief Selects the plan the next submitted chunk runs on
     *
     * The whole runtime selection: one relaxed store of one atomic (the dense plan index),
     * wait-free and callable from any thread; nothing is reinitialized, every plan was
     * loaded when the session was created. The index and not the backend is what is stored,
     * so two plans on one backend stay distinct. The switch applies from the next submitted
     * chunk on: a chunk is stamped with the index at submission (Core::pre_process) and its
     * pre_process, before_inference, engine call, after_inference and post_process all run
     * under that stamp, so a chunk that is queued or in flight when the switch lands
     * finishes on the plan it started on.
     *
     * @param plan A dense index into the plan table
     * @return False, and the selection unchanged, for an index out of range
     */
    bool set_plan(uint32_t plan) noexcept;

    /// The plan selected last: one relaxed load of the value set_plan() stores.
    uint32_t get_plan() const noexcept;

    /**
     * @brief Selects a plan if the selection is still the one the caller computed it from
     *
     * One compare-and-swap of the selection (SessionElement::select_plan_if): what
     * anira_handler_set_variant and anira_handler_set_backend store with, each having resolved
     * its plan from the selected one (one axis kept, the other moved), so that two of them on
     * two threads both land.
     *
     * @param expected The plan the caller read as selected; the plan selected now on a false
     * return
     * @param plan A dense index into the plan table, in range
     * @return False, and nothing stored, when the selection is no longer `expected` (or
     * spuriously: the caller resolves again and loops)
     */
    bool set_plan_if(uint32_t& expected, uint32_t plan) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Gets the processing latency for all tensors
     *
     * Returns the latency introduced by the inference processing in samples for each output
     * tensor. This includes buffering delays, preprocessing/postprocessing latency, and
     * model-specific processing latency. Non-streamable outputs carry no stream latency and
     * report 0.
     *
     * @return Vector containing latency values in samples for each output tensor index
     */
    std::vector<unsigned int> get_latency() const;

    /**
     * @brief The session's latency vector by reference
     *
     * Index-aligned with the output list, 0 for a non-streamable output; valid from
     * prepare() on. No copy: the ANIRA_NONBLOCKING accessors read it.
     *
     * @return The latency in samples per output tensor index
     */
    const std::vector<unsigned int>& latencies() const noexcept { return m_stream.m_latency; }

    /**
     * @brief The session behind this manager
     *
     * For the processor runner of a 3.x handler, which binds to the session's structs and rings
     * after prepare() (the pre/post virtuals receive a struct's buffers, never the struct).
     * The session lives as long as the manager.
     *
     * @return The session
     */
    SessionElement& session() noexcept { return *m_session; }

    /**
     * @brief The session as the core's control plane takes it
     *
     * For the control thread of a 3.x handler that changes the session's plan list while the
     * stream runs (Core::add_plan_slot, take_plan_slot, wait_until_unused, which take the
     * shared pointer the core registered). The manager keeps its own reference.
     *
     * @return The shared pointer to the session
     */
    const std::shared_ptr<SessionElement>& shared_session() const noexcept { return m_session; }

    /**
     * @brief What a missed block delivers (anira_miss_policy)
     *
     * ANIRA_MISS_ZEROS is the 2.x behaviour and the default; ANIRA_MISS_HOLD_LAST repeats
     * the last delivered block of each output (the buffers are allocated at prepare());
     * ANIRA_MISS_BYPASS passes the anchored input's block through to the streamed outputs
     * of a process call, zeros elsewhere; ANIRA_MISS_CALLBACK calls the hook of
     * set_miss_hook() once for the whole block and zero-fills when it declines. Under every
     * policy a missed block returns 0 and counts as missing. Set before prepare(); never on
     * the driver thread.
     *
     * @param policy The miss policy
     */
    void set_miss_policy(anira_miss_policy policy) noexcept { m_on_miss = policy; }

    /// The policy set_miss_policy() stored (ANIRA_MISS_ZEROS by default). What a face that
    /// fills part of a missed block itself reads: the 2.x face's non-streamable outputs.
    anira_miss_policy miss_policy() const noexcept { return m_on_miss; }

    /**
     * @brief The function ANIRA_MISS_CALLBACK calls to fill a missed block
     *
     * Called once per missed block on the thread that drives the call, in the starvation path
     * of process_output(): after the catch-up and the all-or-nothing gate, before anything is
     * filled. It receives the arrays the stem was handed, as they are, so nothing is rebuilt
     * on a miss: the caller's tensors (under a float face of the library the planar float32
     * tensors that face presented, in which a slot the call did not carry is an empty tensor
     * without memory), and the manager's empty input tensors in a pop. The outputs' shape[1]
     * are the requests; the input block of a process form is already pushed and still intact
     * in host memory. It must be real-time safe and must not call back into this manager.
     */
    using MissHook = bool (*)(void* ctx,
                              const anira_tensor* inputs,
                              uint32_t num_inputs,
                              const anira_tensor* outputs,
                              uint32_t num_outputs) noexcept;

    /**
     * @brief Sets the hook of ANIRA_MISS_CALLBACK
     *
     * `true` from the hook means the outputs are filled; `false`, or no hook, zero-fills every
     * requested output. The accounting of a missed block (the missing samples, the record,
     * the returned counts of 0, last_block_missed()) is the same either way. Read under
     * ANIRA_MISS_CALLBACK only. Set before prepare(); never on the driver thread.
     *
     * @param hook The hook, or nullptr
     * @param ctx Handed to the hook as it is
     */
    void set_miss_hook(MissHook hook, void* ctx) noexcept {
        m_miss_hook = hook;
        m_miss_hook_ctx = ctx;
    }

    /**
     * @brief Sets the hook of ANIRA_MISS_CALLBACK for a dropped hop
     *
     * Called once per hop the scheduler drops (no inference slot was free), at the drop, on
     * the driver thread inside the entry whose call dropped it: `inputs` are one tensor per
     * input slot, the dropped hop of every Streamed one ([channels, hop] of the ring dtype,
     * packed, the manager's memory) and an empty tensor for every other; `outputs` one per
     * output slot, a [channels, hop] tensor of the ring dtype for every Streamed one, which the
     * hook fills and the manager places at the hop's stream position, and an empty tensor for
     * every other. `false`, or no hook, places zeros. Set before prepare(); never on the driver
     * thread.
     *
     * @param hook The hook, or nullptr
     * @param ctx Handed to the hook as it is
     */
    void set_drop_hook(MissHook hook, void* ctx) noexcept {
        m_drop_hook = hook;
        m_drop_hook_ctx = ctx;
    }

    /**
     * @brief Whether the last process or pop form delivered a missed block
     *
     * True when the last process_output() took the starvation path: the miss policy filled
     * every requested output and their counts came back 0. The 3.x Hard entries turn it into
     * ANIRA_MISSED. Driver thread only; false after prepare() and reset().
     */
    bool last_block_missed() const noexcept { return m_last_missed; }

    /**
     * @brief Gets the number of samples received for a specific tensor and channel (for unit
     * testing)
     *
     * This method is primarily used for unit testing and debugging purposes to
     * monitor the data flow through the inference pipeline.
     *
     * @param tensor_index Index of the tensor to query
     * @param channel Channel index to query
     * @return Number of samples received for the specified tensor and channel
     */
    size_t get_available_samples(size_t tensor_index, size_t channel) const;

    /**
     * @brief Gets the current session ID
     *
     * Returns the unique identifier for the current inference session.
     * This can be useful for debugging and session tracking purposes.
     *
     * @return The current session ID
     */
    int get_session_id() const;

    /**
     * @brief Configures the session for non-real-time (offline) operation
     *
     * When enabled, every collection (Core::collect_next()) blocks the calling thread until
     * every pending inference for this session completes, instead of returning
     * early (a driver ratio of 0) or giving up at a deadline (a driver ratio above 0).
     * This means process()/pop_data() always yield complete output -- never a
     * dropped/zero-filled chunk -- at the cost of an unbounded wait, so it is
     * intended for offline rendering (e.g. bounce-to-disk), not the live audio
     * thread.
     *
     * @param is_non_realtime True to block for complete output (non-real-time
     * mode), false to restore the bounded/non-blocking real-time behavior
     *
     * @warning Not real-time safe while enabled. Requires at least one
     * inference thread to exist (Core::has_inference_threads()) — without
     * one the blocking waits could never complete, so the call is refused with
     * a warning. On WebAssembly that means a context with at least one thread
     * (a Wasm Worker of the pool) before enabling this mode; the waits there are
     * busy-waits (spins), so run offline processing in a Worker or under an
     * OfflineAudioContext rather than on the main thread.
     * The check runs once at enable time: stopping all inference threads while
     * non-real-time mode is active re-creates the hang.
     */
    void set_non_realtime(bool is_non_realtime) const;

    /**
     * @brief Drains the core's real-time log queue into the log sinks
     * (see InferenceHandler::drain_log()). Not real-time safe.
     */
    size_t drain_log() const;

    /**
     * @brief Wait-free reset of the inference session to its initial state.
     *
     * Clears the session's buffers and re-anchors the inference grid without ever
     * blocking on in-flight inferences (see Core::reset_session): every
     * already-dispatched inference is invalidated via the session generation, its
     * result discarded and its structure reclaimed lazily. Safe to call from the
     * audio thread, for all session types. Also resets the missing-samples
     * bookkeeping.
     *
     * @note Does NOT wait for in-flight inferences: a worker thread may still be
     *       executing a (discarded) inference — including user code in a custom
     *       backend or the before_inference()/after_inference() hooks — after
     *       this returns. Call prepare() if you need that quiescence.
     */
    void reset();

private:
    /**
     * @brief What the copy path knows about one slot, read once at prepare()
     */
    struct SlotCopy {
        size_t m_channels = 1;  ///< Runs of the slot's host block: the channel count
        size_t m_element_size = sizeof(float);  ///< Bytes of one element of m_dtype
        anira_dtype m_dtype = ANIRA_DTYPE_F32;  ///< The ring dtype
        bool m_streamed = false;  ///< Whether the slot has a ring; the stems move no other
    };

    /**
     * @brief Host -> ring: pushes every carried input (the one implementation under every
     * process and push form)
     *
     * A streamed slot is one strided ring push per channel; a non-streamable slot is never
     * carried (load_counts()). An input whose count is 0 is not touched and its tensor's memory arm
     * is not read (the single-tensor forms hand the other slots over without memory). An input
     * whose dtype is not the slot's is not pushed, its count is set to 0 and the site
     * RtSite::TensorDtypeMismatch records it.
     *
     * @param inputs One tensor per input slot; trusted but for the dtype
     * @param num_samples The manager's input counts, loaded from shape[1]
     */
    void process_input(const anira_tensor* inputs, size_t* num_samples);

    /**
     * @brief Ring -> host: pops every requested output (the one implementation under every
     * process and pop form)
     *
     * Pops every requested output when the whole block has completed; otherwise delivers
     * the block through the miss policy (zeros, the held block, or the anchored input's
     * block), counts the request as missing and returns 0 for every output. An output
     * whose count is 0 is not touched on either path (the single-tensor forms hand the
     * other slots over without memory). An output whose dtype is not the slot's is zero-filled at
     * the tensor's element size before anything else moves, and is then a count of 0.
     *
     * @param outputs One tensor per output slot; trusted but for the dtype
     * @param num_samples The manager's output counts, loaded from shape[1]
     * @param bypass_inputs The inputs of a process call (the BYPASS source); the manager's
     * empty inputs in a pop
     * @param bypass_num_input Their sample counts (all 0 in a pop)
     * @return num_samples: the delivered counts
     */
    size_t* process_output(const anira_tensor* outputs,
                           size_t* num_samples,
                           const anira_tensor* bypass_inputs,
                           const size_t* bypass_num_input);

    /**
     * @brief Delivers the held block of one streamed output (ANIRA_MISS_HOLD_LAST)
     *
     * Copies what the last delivered block left in the hold storage, zero-filled beyond it
     * (nothing held since prepare() or reset(): zeros).
     *
     * @param output The output's tensor
     * @param num_samples The requested samples
     * @param tensor_index The streamed output to fill
     */
    void hold_output(const anira_tensor& output, size_t num_samples, size_t tensor_index);

    /**
     * @brief Passes the anchored input's block through to one streamed output
     * (ANIRA_MISS_BYPASS)
     *
     * Channel by channel up to the input's channel count, min(input, output) samples then
     * zeros; output channels beyond the input's are zeros. A channel whose input run and
     * output run are the same memory read the same way (an in-place call) is left where it
     * is.
     *
     * @param output The output's tensor
     * @param num_samples The requested samples
     * @param tensor_index The streamed output to fill
     * @param input The anchored input's tensor, of the output's dtype
     * @param num_input The samples the call pushed of it
     */
    void bypass_output(const anira_tensor& output,
                       size_t num_samples,
                       size_t tensor_index,
                       const anira_tensor& input,
                       size_t num_input);

    /**
     * @brief Zeros the requested samples of one output (the 2.x clear rule for one tensor)
     *
     * @param output The output's tensor
     * @param num_samples The requested samples
     * @param tensor_index The output to clear
     */
    void clear_output(const anira_tensor& output, size_t num_samples, size_t tensor_index);

    /**
     * @brief Whether a carried tensor has its slot's dtype; a mismatch is recorded
     * (RtSite::TensorDtypeMismatch)
     */
    bool has_slot_dtype(const anira_tensor& tensor,
                        const SlotCopy& slot,
                        const char* side,
                        size_t tensor_index) const;

    /// Loads the manager's count array of one side: shape[1] of the tensor of every streamed
    /// slot, 0 for a non-streamable slot, whose tensor is not read.
    static void load_counts(const anira_tensor* tensors,
                            const std::vector<SlotCopy>& slots,
                            std::vector<size_t>& counts) noexcept;

    /// Loads both count arrays of one call (load_counts()), once per call: by process() and
    /// pop_data() at their top, by the four stems a C entry calls directly, and by the deadline
    /// pop. A pop passes the empty tensors as its inputs.
    void load_call_counts(const anira_tensor* inputs, const anira_tensor* outputs) noexcept;

    /// The body of process_nowait() over the counts the call loaded (load_call_counts()).
    const size_t* process_nowait_loaded(const anira_tensor* inputs,
                                        const anira_tensor* outputs,
                                        const SessionElement::PlanTable* plans,
                                        bool share);

    /// The body of process_wait() over the counts the call loaded (load_call_counts()), its
    /// finite budget counted from `start`, the clock its caller read before anything moved
    /// (none for duration::max()).
    const size_t* process_wait_loaded(const anira_tensor* inputs,
                                      const anira_tensor* outputs,
                                      std::chrono::steady_clock::duration budget,
                                      Core::Deadline start,
                                      Core::WaitOutcome& outcome,
                                      const SessionElement::PlanTable* plans,
                                      Core::Waiter waiter,
                                      bool share);

    /// The body of pop_data_nowait() over the counts the call loaded (load_call_counts()).
    const size_t* pop_data_nowait_loaded(const anira_tensor* outputs,
                                         const SessionElement::PlanTable* plans,
                                         bool share);

    /// The body of pop_data_wait() over the counts the call loaded (load_call_counts()), its
    /// finite budget counted from `start`, as process_wait_loaded()'s.
    const size_t* pop_data_wait_loaded(const anira_tensor* outputs,
                                       std::chrono::steady_clock::duration budget,
                                       Core::Deadline start,
                                       Core::WaitOutcome& outcome,
                                       const SessionElement::PlanTable* plans,
                                       Core::Waiter waiter,
                                       bool share);

    /// The arithmetic of ratio_budget() for a block of `block` elements of the reference stream.
    std::chrono::steady_clock::duration ratio_budget_of(double block) const noexcept;

    /**
     * @brief The block rule: the wait of every call with a deadline
     *
     * While the call waits on (waits_on(): its block not deliverable, or, where the session's
     * figures count on every call collecting what it formed, a chunk in flight), collects the next
     * chunk in flight, waiting for it until the deadline; once it does not, collects only what is
     * done, without waiting (Core::collect_while()). Samples come out in order, so the oldest chunk
     * in flight is always one the block needs, or, after the block, one the call (or the push
     * before it) formed. In other sessions a
     * later chunk is not waited for: a later call collects it, its Static output with it, unless
     * it is done by the time this call's block is (then this call collects it). Under the
     * non-real-time mode every step waits without limit (the every-chunk rule).
     *
     * @param outputs The call's output tensors (their dtypes: an output the copy path refuses
     * is not waited for)
     * @param deadline The call's start plus its budget
     * @param formed The chunks this call formed (what a call without a Streamed output waits for,
     * and every call of a session that collects what it forms)
     * @param waiter Whose wait (Core::Waiter): a twin's or the 2.x deadline pop's (Explicit), or
     * the ordinary entry's under the driver ratio
     * @return Done (the block is deliverable, or nothing more can arrive; also where the deadline
     * ended the wait for the chunks the call formed), Deadline (a chunk the block needs was not
     * done by the deadline: a miss), NoThread (an Explicit wait only)
     */
    Core::WaitOutcome wait_for_block(const anira_tensor* outputs,
                                     Core::Deadline deadline,
                                     size_t formed,
                                     Core::Waiter waiter = Core::Waiter::Explicit);

    /**
     * @brief Whether the running call waits on: its block is not deliverable (block_deliverable()),
     * or, in a session whose figures count on every call collecting what it formed
     * (HardStream::m_calls_collect_what_they_form,
     * LatencyCalculator::calls_collect_what_they_form), a chunk is in flight: one the call formed,
     * or one of a push before a pop (a push never waits; the pop forms nothing)
     *
     * @param outputs The call's output tensors
     * @param formed The chunks this call formed
     */
    bool waits_on(const anira_tensor* outputs, size_t formed) const;

    /**
     * @brief Whether the running call's block is deliverable now
     *
     * rings_hold_block() over the call's requests, the test process_output() delivers by. A call
     * that requests no Streamed output (requests_stream()) has no block: true once the chunks it
     * formed are collected (nothing_in_flight(): samples come out in order, and nothing is formed
     * while a call waits), and at once when it formed none.
     *
     * @param outputs The call's output tensors
     * @param formed The chunks this call formed
     */
    bool block_deliverable(const anira_tensor* outputs, size_t formed) const;

    /// Whether no chunk of the stream is in flight: every chunk submitted is collected.
    bool nothing_in_flight() const noexcept;

    /// Whether output `slot` is a block the call delivers: a Streamed slot, requested, in its
    /// ring dtype (process_output() zero-fills one in another dtype and delivers nothing of it).
    bool delivers(const anira_tensor* outputs,
                  const size_t* num_samples,
                  size_t slot) const noexcept;
    /// Whether the call delivers any Streamed output (delivers()).
    bool requests_stream(const anira_tensor* outputs, const size_t* num_samples) const noexcept;
    /**
     * @brief Whether every output the call delivers has its block in its ring: the one test of
     * the delivery (process_output()) and of the block rule's wait (block_deliverable())
     *
     * Per output that delivers(), the ring holds the late samples the catch-up discards first
     * (m_missing_samples) and the request. In process_output(), after the catch-up, the late
     * samples are gone or the ring holds nothing more, so that is the request alone.
     *
     * @param outputs The call's output tensors
     * @param num_samples The requests per output slot
     */
    bool rings_hold_block(const anira_tensor* outputs, const size_t* num_samples) const;

    /**
     * @brief Marks the chunks in flight that no call can deliver any more (#338)
     *
     * Behind a missed block (process_output()'s starvation path): the oldest chunks in flight
     * whose samples, on every streamed output, all lie among the late ones the catch-up discards
     * (m_missing_samples) are undeliverable (SessionElement::ThreadSafeStruct::m_undeliverable),
     * and an inference thread that takes one passes it over instead of running it. A stateless
     * session under worker execution whose outputs all stream, without a processor that sees a
     * chunk after its pre_process, alone: a stateful session runs every chunk in order, a Static
     * output reaches the host from every chunk collected, and such a processor may carry a chunk
     * into the next. The driver thread's; reads no clock, allocates nothing, takes no lock.
     */
    void mark_undeliverable() ANIRA_NONBLOCKING;

    /// DroppedHops: consumes the hop every Streamed send ring holds at its read
    /// position and keeps its fill under the miss policy (ZEROS keeps none).
    void drop() ANIRA_NONBLOCKING override;
    /// DroppedHops: pushes the oldest fill not placed yet into every Streamed
    /// receive ring.
    void place() ANIRA_NONBLOCKING override;
    /// The fill of the dropped hop in store position `hop`, under the miss policy.
    void fill_dropped_hop(size_t hop) ANIRA_NONBLOCKING;
    /// The first byte of channel `channel` of output `slot` in store position `hop`.
    unsigned char* drop_store_at(size_t slot, size_t hop, size_t channel) noexcept;

    /**
     * @brief Registers the host's output demand on a generator session
     *
     * For a session without streamable input the requested sample count of the
     * reference output is what drives inference (see Core::new_data_submitted()).
     * No-op for input-driven sessions.
     *
     * @param num_output_samples Array of requested output sample counts for each tensor
     */
    void request_output(const size_t* num_output_samples);

    /**
     * @brief Collects finished inferences without waiting
     *
     * Core::collect_completed(): the chunks' completion words alone, never a semaphore.
     */
    void collect_nonblocking();

    /**
     * @brief Submits what the call made ready: Core::new_data_submitted() over a plan table
     *
     * `plans` when the caller holds a lease (a C entry's, for its whole call); else a lease
     * claimed here for the submission alone. When another caller holds the slot then, nothing is
     * submitted: the hops stay in the send rings, and the next call submits them.
     *
     * @param plans The plan table of the caller's lease, or NULL
     * @param share Whether the call shares its chunks (shares_call(), its entry's decision)
     */
    void submit(const SessionElement::PlanTable* plans, bool share);

    /**
     * @brief Starts a call with its start unread (m_call_start the epoch)
     *
     * The clock is read at most once per call, and only where the call needs it: at the start
     * of its wait (wait_start()), or else when it hands its first chunk to the inference threads
     * (Core::new_data_submitted), where its chunks' deadlines on the run list count from. A call
     * that does neither (an inline call, a hybrid call that shares nothing, a call that forms no
     * chunk) reads none. Driver thread, first thing in every entry that may submit.
     */
    void begin_call() noexcept ANIRA_NONBLOCKING { m_call_start = {}; }

    /**
     * @brief The start a wait of `budget` counts from: the clock now, which the call's chunks'
     * deadlines then count from too (m_call_start); none for duration::max() (every chunk,
     * without limit), which reads no clock
     */
    Core::Deadline wait_start(std::chrono::steady_clock::duration budget) noexcept
        ANIRA_NONBLOCKING;

    /**
     * @brief The least the call may carry on the reference stream, its block: what the deadlines
     * of the chunks it forms count from (ChunkDeadline::after_call_of_elements)
     *
     * From the call's loaded counts: an input reference's count, a generator's request on its
     * reference output (m_reference_request), an output reference's request where the call
     * carries one, each less the fraction of an element a position on a fractional grid may hold
     * (ChunkDeadline::reference_range); a call of an input-driven session that carries no request
     * on its output reference (a push) takes the least its Streamed inputs' counts allow
     * (HardStream::inputs_anchor_range). The least gives the earliest deadline. 0 or less where
     * the call carries none. A plain read, the driver thread's.
     */
    double reference_block_of_call() const noexcept;

private:
    std::shared_ptr<SessionElement> m_session;  ///< Shared pointer to the current inference session
    /// The session's Hard stream: what the stems drive (the rings, the time stamps, the
    /// latency, the contract's Hard half). Every manager's session is built under a Hard
    /// contract, so it has one; it lives as long as m_session.
    HardStream& m_stream;

    /// Per streamed output, the samples ahead of the chunk mark_undeliverable() looks at:
    /// sized by prepare(), so that the driver thread's look allocates nothing.
    std::vector<size_t> m_undeliverable_ahead;
    std::vector<size_t> m_missing_samples;  ///< Track missing samples for latency compensation and
                                            ///< buffering

    anira_miss_policy m_on_miss = ANIRA_MISS_ZEROS;  ///< What a missed block delivers
    MissHook m_miss_hook = nullptr;                  ///< ANIRA_MISS_CALLBACK: fills a missed block
    void* m_miss_hook_ctx = nullptr;                 ///< The hook's first argument
    std::vector<std::vector<unsigned char>> m_hold;  ///< HOLD_LAST: per streamed output, the
                                                     ///< bytes of channels x capacity elements
                                                     ///< of the ring dtype, channel after channel
    std::vector<size_t> m_hold_capacity;  ///< Per output: the largest block a call may request
    std::vector<size_t> m_hold_len;       ///< Per output: samples held (0 = nothing delivered
                                          ///< since prepare() or reset())
    bool m_last_missed = false;           ///< The last process_output() took the starvation path
                                          ///< (last_block_missed()); driver thread only

    // The copy state of the tensor stems: sized and filled by prepare(), never resized on the
    // driver thread.
    std::vector<SlotCopy> m_input_slots;   ///< Per input slot
    std::vector<SlotCopy> m_output_slots;  ///< Per output slot
    /// The reference block the last call that carried the reference tensor moved (process,
    /// push or pop of the anchored slot, in elements of its stream), what ratio_budget() takes
    /// for a call that does not carry it; 0 before the first such call of a prepare. Driver
    /// thread only.
    size_t m_reference_block = 0;
    /// The running call's request on an output reference (request_output(); 0 for an input
    /// reference and for a push, which carries no output): its block where the reference is an
    /// output (reference_block_of_call()). Driver thread only.
    size_t m_reference_request = 0;
    /// The running call's start, the epoch until the call reads the clock (begin_call(): at the
    /// start of its wait, or at its first chunk for the inference threads). Driver thread only.
    std::chrono::steady_clock::time_point m_call_start{};
    /// The calls process() and pop_data() sent to the driver ratio's wait (ratio_waits()).
    uint64_t m_ratio_waits = 0;
    std::vector<size_t> m_input_counts;        ///< Per input slot: the request of the running call
    std::vector<size_t> m_output_counts;       ///< Per output slot: the request, then the delivered
                                               ///< count; what the tensor stems return
    std::vector<anira_tensor> m_empty_inputs;  ///< One empty tensor per input slot: the inputs
                                               ///< of a pop

    // The fills of the hops the scheduler drops (DroppedHops), under m_on_miss,
    // in a ring of hops allocated by prepare(): a dropped hop's fill is made at the drop and
    // placed behind every chunk claimed before it. ZEROS keeps none (its fill is placed as
    // zeros). The ring holds the fills of the last m_drop_capacity dropped hops; a fill older
    // than that cannot be on time any more (see prepare()), and its hop is placed as zeros.
    MissHook m_drop_hook = nullptr;   ///< ANIRA_MISS_CALLBACK: fills a dropped hop
    void* m_drop_hook_ctx = nullptr;  ///< The hook's first argument
    size_t m_drop_capacity = 0;       ///< Hops the ring holds; 0 under ZEROS
    size_t m_drop_head = 0;           ///< The oldest fill held
    size_t m_drop_held = 0;           ///< Fills held
    size_t m_drop_clipped = 0;        ///< Dropped hops ahead of the held fills whose fill went
    std::vector<std::vector<unsigned char>> m_drop_store;   ///< Per output slot: capacity x
                                                            ///< channels x hop elements of the
                                                            ///< ring dtype, hop after hop
    std::vector<std::vector<unsigned char>> m_drop_inputs;  ///< Per input slot: channels x hop
                                                            ///< elements, the hop being dropped
    std::vector<anira_tensor> m_drop_input_tensors;         ///< ANIRA_MISS_CALLBACK: per input slot
    std::vector<anira_tensor> m_drop_output_tensors;  ///< ANIRA_MISS_CALLBACK: per output slot

#if DOXYGEN
    // Since Doxygen does not find classes structures nested in std::shared_ptr
    Core* __doxygen_force_0;  ///< Placeholder for Doxygen to find Core class documentation
    SessionElement* __doxygen_force_1;  ///< Placeholder for Doxygen to find SessionElement class
                                        ///< documentation
#endif
};

}  // namespace anira

#endif  // ANIRA_INFERENCEMANAGER_H