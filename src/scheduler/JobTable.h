#ifndef ANIRA_SCHEDULER_JOBTABLE_H
#define ANIRA_SCHEDULER_JOBTABLE_H
/*
 * The Async contract's part of a session (M3-C, #341): the form of its jobs, the ticket table and
 * the record of every job, as HardStream is the Hard contract's part. A session built under an
 * Async contract has one (SessionElement::jobs()); the C entries of anira/abi/ticket.h
 * (src/capi/ticket.cpp) submit through it and read it, and an inference thread runs a job it took
 * from the session's ring of the run list (InferenceThread::run_job).
 *
 * The ticket table. max_tickets records, one per slot; a ticket is the slot in its low 16 bits
 * and the slot's generation in its high 16 (anira_ticket). Every record has one state word,
 * generation << 16 | flags | state, which every transition changes with one compare-and-swap (or,
 * where one thread owns the slot, one store):
 *
 *   FREE --submit claims (free stack pop)--> CLAIMED --submit publishes--> QUEUED
 *   QUEUED --an inference thread starts it--> RUNNING --it ends--> ENDED
 *   QUEUED --an inference thread finds it cancelled, or past its deadline or refused at admission
 *     under DROP--> ENDED (CANCELLED, no inference)
 *   ENDED --close--> FREE, generation + 1 (pushed on the free stack)
 *   RUNNING --it ends, the host closed it while pending--> FREE, generation + 1
 *   QUEUED / RUNNING --close of a job that borrows nothing--> the same state, CLOSED set; its end
 *   frees the slot (a detached ticket)
 *   QUEUED / RUNNING --cancel--> the same state, CANCEL set (read when a thread starts the job)
 *   QUEUED / RUNNING --the control thread cuts its windows left, its reference off the ring (a
 *   prepare, a destroy, a removal of its variant: end_unclaimed()), with no window in flight-->
 *   ENDED (CANCELLED, or FAILED for a job with a failure of its own, at a removal), or FREE,
 *   generation + 1, for a ticket the host closed while it was pending; with a window in flight
 *   the last of them ends it, as above
 *
 * The free slots are a stack (a tagged head: a slot's index and a count that every change bumps,
 * so a slot popped and pushed back between a reader's two looks fails its compare-and-swap).
 * submit pops in O(1); none left is ANIRA_ERROR_CAPACITY. A slot's generation starts at the
 * table's first generation and skips 0, so no ticket equals ANIRA_TICKET_INVALID; the handler's
 * next table starts past every generation this one handed out (first_generation_after()), so a
 * ticket of this table answers stale there until the 16 bits wrap.
 *
 * Who writes what. The submitter owns a slot between its pop and its publication (a release
 * store of QUEUED): it writes the job's descriptors, its plan and every field below. The
 * inference thread that moves QUEUED to RUNNING (acquire) owns the job's run, and writes what the
 * accessors read as relaxed atomics, the final ones before the compare-and-swap that ends the job
 * (release). An accessor loads the word (acquire), checks the ticket's generation and the state,
 * reads atomics alone, and loads the word again: a slot that a close and a later submit reused
 * meanwhile answers stale, never a torn record. The descriptors and the plan are read by the
 * runner alone, after its acquire.
 *
 * End and close (D8). An end stamps the record with the table's next end order (ended(): the
 * earliest end first), moves the word to ENDED and counts the ticket ended and open (the level
 * that wait_ended() reads; a close of an ended ticket uncounts it), then signals the end: a count
 * of ends that every end bumps, and the waiters' places, each a semaphore of its own
 * (wait_for_end(): a waiter marks its place asleep, reads the count again and sleeps only while it
 * is unchanged; an end bumps the count, then posts the semaphore of every place marked asleep: one
 * of the two sees the other, all sequentially consistent, and no waiter takes another's post).
 * Behind the signal the job's on_end runs on the ending thread, an inference thread, with the
 * handler, the ticket and the status, from the pair its submit copied; a job a prepare, a destroy
 * or a removal of its variant cancels with no window of it in flight (queued, or between two
 * windows) is not woken (end_unclaimed()): the control thread that ends it runs no function of the
 * host's. One with a window in flight ends behind the last of them, on its inference thread, and
 * is woken there.
 *
 * The stream. A job takes its stream stamp when it starts (run(), stream_for()): a NEW job a new
 * stamp, which becomes the table's current one; a CONTINUE job the current one (a new one when
 * none started before). A stateful session's jobs start one at a time in the order of its ring,
 * the submit order, so the stamps follow the run order. The stamp is the job's dispatch
 * generation: a stateful model's engine, its declared state and the processor start over at a
 * stamp that differs from the previous inference's (Core::call_engine, ProcessorRunner).
 *
 * Windows (the ViewChunker, #346, D1). A job of a model with a Streamed anchor is a complete
 * stretch of its stream (D5: zero history before its first element, zeros past its end) cut into
 * windows: every window but the last advances the anchor by the full hop, the last by the last hop
 * (submit's plan, JobRecord::m_full_hop and m_last_hop), and each Streamed slot follows by its
 * time ratio, its window its hop plus its overlap. Window k of an input reads the slot's stream
 * from (k * hop - overlap) on; window k of an output writes the newest hop of its model end at
 * stream position k * hop, which the job's destination holds from the output's head trim on. A
 * window is a view of the job's tensor where it can be: the plan binds the slot in place, the
 * tensor conforms, the window lies inside the job and starts on the plan's boundary (an output's:
 * no overlap, its hop inside the destination); every other window is staged through the chunk's
 * storage, the elements outside the job zeros. A job of one window (every job without a Streamed
 * slot) is pushed as one reference and taken by one pick. A job of several is pushed as one
 * reference flagged ChunkRef::k_several_windows that stays at its ring's head until a pick claims
 * its last window (claim_windows: JobRecord::m_window_claims, generation << 32 | claimed, one
 * compare-and-swap per claim), so each window is one pick of the run list, in order, up to
 * `parallel` at once for a stateless model and one at a time, held, for a stateful one. The pick
 * claims behind a second look at the ring's head (the reference it read is still the head's, so
 * read whole: a ring's peek is proved only by a pop, or by that look), and a stale reference (its
 * job ended, the slot reused) claims nothing: open_windows stores the new generation ahead of the
 * new count (release), which the claim reads (acquire). Each window ends (ran, failed or skipped)
 * into the job's count of ended windows (acquire-release); the window that ends the last one ends
 * the job: DONE (LATE past its deadline), FAILED (the first failure's error) or CANCELLED (a window
 * skipped for a cancel, a quiesce, a removal of its variant, a boundary past the deadline or
 * admission, cut()). A pick that finds the job cancelled, failed or, under ANIRA_LATE_DROP, past
 * its deadline claims every window left at once, each skipped. A quiesce (prepare, destroy) and a
 * removal of the job's variant (anira_handler_remove_variant, the job's reference withdrawn off
 * the ring with its session set aside) claim every window left of a job and skip them: a job with
 * a window in flight ends with that window's run, on its inference thread, its on_end there; any
 * other (queued, or started with no window in flight) ends at the quiesce or the removal, without
 * one (end_unclaimed).
 *
 * Deadlines (D17, #354). A job's deadline (JobRecord::m_deadline_ms, negative for none) is the
 * submit's, else the submit time plus the contract's relative one; under REALTIME it orders the job
 * on the run list (JobForm::m_deadline_orders, the reference's ChunkRef::m_deadline_ns), in both
 * classes it judges the job. Its chunk boundaries are the starts of its windows: under
 * ANIRA_LATE_DROP a boundary past the deadline stops the job as a cancel does, read by the window's
 * claim (claim_windows: every window left at once) and by its run's first look (begin_window,
 * which names the error ANIRA_ERROR_DEADLINE with the boundary's time, first error first); the
 * windows before it are written, the running ones finish, and the job ends CANCELLED on the
 * inference thread that ends its last window, its on_end there. A job that completes, under
 * either policy, is judged by its end: past the deadline LATE, else DONE (end_job, the end's time
 * read once for the judgement and the stamp). The clock is read at a boundary only under
 * ANIRA_LATE_DROP with a deadline, and once at every end.
 *
 * Admission (D17, #355). Under ANIRA_LATE_DROP a job whose plan has a figure (one window's
 * inference, measured by the warm-up pass of a prepare, or of an add, under a contract deadline:
 * the plan's SessionElement::PlanSlot::m_figure_ms, which the submit copies into
 * JobRecord::m_figure_ms) is cancelled when a thread is about to start its first window if now +
 * figure * ceil(windows / parallel) lies past its deadline: ANIRA_ERROR_DEADLINE with the numbers
 * (JobError::Admission), no window run. A job of one window is admitted at its run's first look
 * (begin_window); a job of several at the claim of its window 0 (claim_windows: refused, every
 * window is claimed at once, and the run's first look finds the same, the clock having only moved
 * on; admitted, no later look asks again, so a window claimed behind it never runs ahead of a
 * refusal). A plan without a figure (a dynamic one, or a contract without a deadline) is cancelled
 * at boundaries only.
 *
 * The warm-up pass (D17, #355, #356). A prepare under a contract deadline measures each fixed-shape
 * plan (JobForm::fixed_shape), and an add each new one on its build's session, on the thread group
 * that runs the handler's class: one inference at a time, pushed on the session's ring as a
 * reference of one window naming k_warm_up_slot (no ticket's), so the run list takes it as it takes
 * a job (a chunk of the pool, a place of the reserve, an instance, the hold; the same give-backs
 * and looks behind it) and the taker runs it here (run(): run_warm_up()) instead of a job's window:
 * the chunk shaped at the plan's one window over its storage, zeros (a slot without storage over
 * the seat's scratch), the inference timed on its thread (Core::run_inference), the times left in
 * the seat (arm_warm_up(), warm_up_ended()).
 */
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <tanh/core/threading/RCU.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "../capi/validate.h"
#include "../utils/Backoff.h"
#include "../utils/RcuReaderSlot.h"
#include "Actor.h"
#include "JobStream.h"
#include "SessionElement.h"
#include "Warmup.h"

#if !defined(__EMSCRIPTEN__)
#include "../utils/NativeSemaphore.h"
#endif

namespace anira {

namespace engine {
class Loaded;       // src/engines/Adapter.h: the loaded model whose shared instance a job claims
struct StopSignal;  // the same header: whether the thread that runs a job was told to stop
}  // namespace engine

namespace scheduler {

/// The host tensors of a job as anira reads and writes them (submit's checks, the run's staging).
namespace job_tensor {

/// Whether `tensor` is empty: a rank of 1 or more with an extent of 0 on any axis, as the _multi
/// forms read the empty tensor. Rank 0 is one element (a zeroed record's too): never empty.
bool is_empty(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING;

/// Whether a host tensor's description gives strides: any stride other than 0, a planar
/// tensor's strides[0] aside (ANIRA_TENSOR_PLANAR ignores it); all-zero strides are packed.
bool has_strides(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING;

/// The element strides of a host tensor's description: without strides (has_strides) packed
/// row-major over its shape; with strides the descriptor's, but an axis of one element, which is
/// never stepped, has a stride of 1 whatever the descriptor says. Under ANIRA_TENSOR_PLANAR axis 0
/// picks the plane (its stride 0) and the strides of the other axes apply inside each plane
/// (without strides: packed over shape[1..]).
std::array<int64_t, ANIRA_MAX_RANK> strides_of(const anira_tensor& tensor) noexcept
    ANIRA_NONBLOCKING;

/// Whether a host tensor conforms for its memory to be bound in place: not planar, packed
/// (all-zero strides, or the packed strides of its shape), its first element (the memory plus
/// byte_offset) on `alignment` bytes.
bool conforms(const anira_tensor& tensor, size_t alignment) noexcept ANIRA_NONBLOCKING;

/// The first element of a host tensor that is not planar: its memory plus byte_offset.
void* first_element(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING;

/// Copies the box `extents` (one extent per axis of the two tensors' rank, at most each one's
/// shape) from `from` to `to`, both host tensors of one dtype described in any of the three ways
/// (packed, strided, planar), element by element where the strides differ. No allocation.
void copy_box(const anira_tensor& from,
              const anira_tensor& to,
              const int64_t* extents,
              size_t element_size) noexcept ANIRA_NONBLOCKING;

/// Zeroes the box `extents` of a host tensor described in any of the three ways, from its first
/// element on. No allocation.
void zero_box(const anira_tensor& tensor,
              const int64_t* extents,
              size_t element_size) noexcept ANIRA_NONBLOCKING;

/// The part of a host tensor whose index along `axis` lies in [begin, end) (0 <= begin <= end <=
/// the axis's extent), as a descriptor of the same memory: the tensor's dtype, flags and planes,
/// its strides written out (strides_of), the axis's extent end - begin and the byte offset moved
/// to element `begin`. `axis` is not a planar tensor's axis 0 (the planes).
anira_tensor slice(const anira_tensor& tensor,
                   size_t axis,
                   int64_t begin,
                   int64_t end,
                   size_t element_size) noexcept ANIRA_NONBLOCKING;

/// Whether every part of a host tensor along `axis` (slice()) is one packed run of its memory: the
/// tensor is packed and not planar, and every axis ahead of `axis` has one element (the Time axis
/// outermost of those above 1: [1, T], an interleaved [T, C]).
bool runs_along(const anira_tensor& tensor, size_t axis) noexcept ANIRA_NONBLOCKING;

}  // namespace job_tensor

/// How a job carries one slot's tensor into the chunk that runs it (decided at submit).
enum class JobBinding : uint8_t {
    /// The slot is no part of the job: a State slot, an output the job discards (it lands in
    /// the chunk's storage), a Static input that takes the handler's store.
    Empty,
    /// The chunk's descriptor points at the job's memory: the plan binds the slot in place and
    /// the tensor conforms.
    InPlace,
    /// anira copies the tensor into the chunk's storage (an input ahead of the inference) or out
    /// of it (an output behind it).
    Staged,
    /// A data-dependent output: the engine's adapter writes into the job's destination itself,
    /// its extent on the marked axis the capacity.
    Delivered,
};

/// What one slot of a side is to the jobs of an Async session: fixed by the prepare, read by
/// submit's checks and the run.
struct JobSlot {
    anira_role m_role = ANIRA_ROLE_BUFFER;
    anira_dtype m_dtype = 0;
    /// The spec's extents: ANIRA_DYNAMIC on a Time axis the job sets, ANIRA_DATA_DEPENDENT on an
    /// output's data-dependent axis, every other extent a count.
    std::vector<int64_t> m_dims;
    /// A Time axis the job sets (a Buffer tensor with a window): its extent is the job's.
    std::optional<size_t> m_time_axis;
    /// The legal Time extents: the multiples of m_quantum (every count where it is 0) inside
    /// [m_window_min, m_window_max]; m_window_max is the effective maximum, ANIRA_UNBOUNDED for
    /// none. Meaningful with a Time axis the job sets.
    int64_t m_window_min = 0;
    int64_t m_window_max = 0;
    int64_t m_quantum = 0;
    /// The slot's Time extent follows the anchor's by m_ratio_num / m_ratio_den, in lowest terms
    /// (the anchor itself 1/1, an output without a declared ratio 1/1); false for an input that is
    /// a window of its own (no ratio declared).
    bool m_follows_anchor = false;
    int64_t m_ratio_num = 1;
    int64_t m_ratio_den = 1;
    /// An output whose extent on this axis the model decides (ANIRA_DATA_DEPENDENT).
    std::optional<size_t> m_data_dependent_axis;
    /// A Streamed slot (m_role ANIRA_ROLE_STREAMED, #346): the elements of its window ahead of
    /// its hop (an input's receptive field, an output's older positions), and an output's own
    /// latency in its elements (the spec's: the head trim of -1). m_window_min and m_window_max
    /// are then the smallest and the largest window a job's windows run, its hop at the anchor's
    /// smallest and largest legal hop plus the overlap (ANIRA_UNBOUNDED for none).
    int64_t m_overlap = 0;
    int64_t m_latency = 0;
    /// The chunk's buffer of the slot: the extents (the Time axis at the effective maximum), or
    /// empty for a slot without storage (an unbounded Time axis, a data-dependent output, a State
    /// slot, a Buffer input under the edge cost ANIRA_EDGE_ZERO_COPY, which no job can stage).
    std::vector<int64_t> m_storage_dims;

    /// Whether the slot has storage in the chunk.
    bool has_storage() const noexcept { return !m_storage_dims.empty(); }
    /// Whether the slot's effective maximum is unbounded: anira holds nothing of its size.
    bool unbounded() const noexcept {
        return m_time_axis.has_value() && m_window_max == ANIRA_UNBOUNDED;
    }
    /// Whether the slot is a Streamed one, cut into windows.
    bool streamed() const noexcept { return m_role == ANIRA_ROLE_STREAMED; }
    /// Whether every job runs the slot at one set of extents (JobForm::fixed_shape): no Time axis
    /// the job sets, or one whose smallest and largest window are one bounded window, and no
    /// data-dependent axis.
    bool one_shape() const noexcept {
        if (m_data_dependent_axis.has_value()) { return false; }
        return !m_time_axis.has_value() || (!unbounded() && m_window_min == m_window_max);
    }
    /// The slot's elements at the anchor's stream position `anchor` (a multiple of m_ratio_den:
    /// every legal anchor hop is one, JobForm).
    int64_t at_anchor(int64_t anchor) const noexcept {
        return (anchor / m_ratio_den) * m_ratio_num;
    }
    /// The slot's elements in `anchor` elements of the anchor by its time ratio, rounded up (one
    /// per hop the anchor starts, for a ratio of 1/hop); -1 past int64.
    int64_t at_anchor_rounded_up(int64_t anchor) const noexcept ANIRA_NONBLOCKING {
        return capi::ceil_scaled(anchor, m_ratio_num, m_ratio_den);
    }
    /// The anchor elements `elements` of the slot take (the ratio's inverse), rounded up; -1 past
    /// int64.
    int64_t anchor_elements(int64_t elements) const noexcept ANIRA_NONBLOCKING {
        return capi::ceil_scaled(elements, m_ratio_den, m_ratio_num);
    }
};

/// What the jobs of an Async session are, fixed at prepare.
struct JobForm {
    std::vector<JobSlot> m_inputs;
    std::vector<JobSlot> m_outputs;
    /// The anchor: an input whose Time axis the job sets, which the tensors that follow it are
    /// measured by. None for a model without one (an image model). A Streamed anchor may be an
    /// output (a generator: m_anchor_is_input false), whose destination's extent is the job's.
    std::optional<size_t> m_anchor;
    bool m_anchor_is_input = true;
    /// A Streamed anchor (#346): every job is a stretch of the stream, cut into windows of the
    /// legal anchor hops m_hops (the model's, Derived::m_anchor_hops, capped by the effective
    /// maximum: m_hops.m_last INT64_MAX for none, a pass-through: one window per job). A fixed
    /// window has one legal hop (m_hops.m_step 0).
    bool m_streamed = false;
    anira::capi::AnchorHops m_hops;
    /// The processor fills pre_process (post_process): it moves the bytes of every input (output)
    /// slot with a view (a Streamed slot, a Buffer slot of a model without a Streamed one) from
    /// its view to its model end itself, so none of them binds in place, and its view may carry
    /// another dtype than the spec's, which the processor converts (anira never converts).
    bool m_processor_moves_inputs = false;
    bool m_processor_moves_outputs = false;
    /// The contract's edge cost (anira_contract_set_edge_cost): ANIRA_EDGE_ZERO_COPY refuses a
    /// tensor that would be staged.
    anira_edge_class m_edge_cost = ANIRA_EDGE_UNKNOWN;
    /// The contract's host block maximum (anira_contract_async_set_host_block_max), in anchor
    /// elements: the longest continued job, which the stream's rings hold beside the windows in
    /// flight (JobStream); 0 for none.
    int64_t m_host_block_max = 0;
    /// The contract's relative deadline in milliseconds; negative for none.
    double m_deadline_ms = -1.0;
    /// Whether a job's deadline orders it on the run list (D15): under REALTIME, earliest first
    /// within the handler's priority; under NORMAL the deadline orders nothing (the jobs run in
    /// submit order). What the deadline does to the job in both classes is m_on_late's.
    bool m_deadline_orders = false;
    /// What a job past its deadline does (the contract's on_late, D17): ANIRA_LATE_FINISH runs
    /// every window, and the job's end judges it DONE or LATE; ANIRA_LATE_DROP cancels it at its
    /// first chunk boundary past the deadline (a window's start: JobTable::begin_window), CANCELLED
    /// with ANIRA_ERROR_DEADLINE, and a job whose last window ends past it is LATE; a job its
    /// plan's figure says would end past it is cancelled at admission (JobTable::admission_misses).
    anira_late_policy m_on_late = ANIRA_LATE_FINISH;
    /// The processor fills before_inference, which sees the model inputs and may write them: no
    /// input of a job is bound in place (the host's memory is never handed to it), every one is
    /// staged.
    bool m_stage_inputs = false;

    /// Whether a slot of a side has a view, the host end a processor's pre_process (an input) or
    /// post_process (an output) reads through anira_processor_input_view (_output_view): a
    /// Streamed slot, and a Buffer slot of a model without a Streamed anchor. A Static slot, and
    /// a Buffer slot beside a Streamed anchor, are anira's (materialised into every window,
    /// captured from the job's last one).
    bool has_view(const JobSlot& slot) const noexcept { return viewed(slot.m_role, m_streamed); }
    /// Whether a slot of `role` has a view in a model with (`streamed`) or without a Streamed
    /// anchor: has_view()'s rule, for a prepare that has no form yet.
    static bool viewed(anira_role role, bool streamed) noexcept {
        return role == ANIRA_ROLE_STREAMED || (role == ANIRA_ROLE_BUFFER && !streamed);
    }
    /// Whether every job runs its windows at one set of extents (D17): no slot whose Time axis
    /// the job sets runs more than one window (its smallest and largest window equal, bounded)
    /// and no output is data-dependent. Its plans are fixed-shape: the warm-up pass measures them
    /// and admission projects a job's end by their figure. Every other form's plans are dynamic:
    /// no figure, no admission.
    bool fixed_shape() const noexcept;
    /// Whether slot `i` of a side (the inputs where `input`) is the anchor.
    bool is_anchor(bool input, size_t i) const noexcept {
        return m_anchor.has_value() && *m_anchor == i && m_anchor_is_input == input;
    }
    /// The anchor's slot.
    const JobSlot& anchor_slot() const noexcept {
        const size_t anchor = m_anchor.value_or(0);
        return m_anchor_is_input ? m_inputs[anchor] : m_outputs[anchor];
    }
};

/// The state of a ticket slot (the low bits of its word).
enum class JobState : uint32_t {
    Free = 0,     ///< no job: the next submit may take the slot
    Claimed = 1,  ///< a submit fills the record
    Queued = 2,   ///< submitted, on the session's ring, not started
    Running = 3,  ///< an inference thread runs it
    Ended = 4,    ///< anira ended it; the ticket is open until the host closes it
};

/// What the end of a job says beside its status, for anira_handler_ticket_error to compose its
/// message from (no text is stored: the record is a few words).
enum class JobError : uint32_t {
    None = 0,
    Cancelled,            ///< the host's cancel (ANIRA_OK, "cancelled")
    Quiesced,             ///< a prepare or a destroy of the handler (ANIRA_ERROR_INVALID_STATE)
    Removed,              ///< a removal of the job's variant (ANIRA_ERROR_NOT_FOUND)
    Deadline,             ///< ANIRA_LATE_DROP at a chunk boundary past the job's deadline
                          ///< (ANIRA_ERROR_DEADLINE: the deadline, the boundary's time, the
                          ///< windows that ran)
    Admission,            ///< ANIRA_LATE_DROP at admission: the plan's figure says the job would
                          ///< end past its deadline (ANIRA_ERROR_DEADLINE: the deadline, the
                          ///< time of the look, the figure, the windows, parallel)
    Phase,                ///< a processor hook or the engine failed: the phase and its status
    Capacity,             ///< a data-dependent output past its destination's capacity
    ExtensionUnconsumed,  ///< an extension of the job's options that nothing consumes
    NoPlan,               ///< the job's plan has no prepared handle (anira's own bug)
    Unstaged,             ///< a window anira could not stage: past its storage (anira's own bug)
};

/**
 * @brief One job: what its submit wrote and what its run reports
 *
 * Sized at the table's construction for the session's slot counts; nothing is allocated by a
 * submit or a run.
 */
struct JobRecord {
    /// generation << 16 | flags | state (JobState, k_cancel, k_closed).
    std::atomic<uint32_t> m_word{0};
    /// The next free slot below this one on the free stack (an index; k_none for none).
    std::atomic<uint32_t> m_next_free{0};

    // ---- the submitter's, read by the runner after its acquire --------------------------------
    std::unique_ptr<anira_tensor[]> m_inputs;        // NOLINT(modernize-avoid-c-arrays) sized once
    std::unique_ptr<anira_tensor[]> m_outputs;       // NOLINT(modernize-avoid-c-arrays) sized once
    std::unique_ptr<JobBinding[]> m_input_binding;   // NOLINT(modernize-avoid-c-arrays)
    std::unique_ptr<JobBinding[]> m_output_binding;  // NOLINT(modernize-avoid-c-arrays)
    /// The Time extent the job's inference runs at on each input slot with a Time axis the job
    /// sets (the job's extent, or above it where ANIRA_PAD_ZEROS padded it); and the output
    /// extents the inference makes (the anchor's run extent by each output's ratio), beside the
    /// extents the job's destinations hold.
    std::unique_ptr<int64_t[]> m_input_run;   // NOLINT(modernize-avoid-c-arrays)
    std::unique_ptr<int64_t[]> m_output_run;  // NOLINT(modernize-avoid-c-arrays)
    /// A job of a Streamed anchor (JobForm::m_streamed): the anchor's extent in the job (an
    /// input's, or a generator's destination's), the end of the stream its windows make (that
    /// extent and the tail flush: a destination's elements past it are zeros), the anchor hop
    /// of every window but the last and the last one's, and per output where its destination
    /// starts in its stream's positions (the head trim in effect for a job that is its own
    /// stretch: a Streamed output's, its latency for -1; 0 for every other one).
    int64_t m_anchor_extent = 0;
    int64_t m_stream_end = 0;
    int64_t m_full_hop = 0;
    int64_t m_last_hop = 0;
    /// A continued job's place in its stream (m_feeds_stream; JobStream, #350): its windows start
    /// at the stream's position m_stream_start (0 for any other job: the job's own stretch), the
    /// stream began at m_stream_origin and its elements end at m_data_end (zeros ahead of the
    /// one and from the other on).
    int64_t m_stream_start = 0;
    int64_t m_stream_origin = 0;
    int64_t m_data_end = 0;
    std::unique_ptr<int64_t[]> m_destination_start;  // NOLINT(modernize-avoid-c-arrays)
    /// The plan the submit stamped (its dense index and its slot, on which the job counts from
    /// the stamp until its run gives it back: SessionElement::PlanSlot::retain_chunk) and the
    /// model whose instance its inference claims (null: the session's own executor).
    uint32_t m_plan = 0;
    /// The job's stream (JobStream's epoch, #351), which a loss of the job names and its first
    /// window's look for one compares. Written by the submitter, read by the job's windows and its
    /// end.
    uint32_t m_stream_epoch = 0;
    SessionElement::PlanSlot* m_plan_slot = nullptr;
    engine::Loaded* m_model = nullptr;
    /// Whether the job continues the handler's stream (ANIRA_JOB_STREAM_CONTINUE) or starts one:
    /// its stream stamp is taken when it starts (JobTable::stream_for).
    bool m_continue_stream = false;
    /// A continued job that feeds the handler's stream of a Streamed input anchor (#350): its
    /// Streamed inputs read the stream's rings, not m_inputs (copied at submit, released at once),
    /// and its Streamed destinations are capacities its windows write the front of. One that
    /// completes no window (m_no_window, read by ticket_info too) runs no inference: one window
    /// that ends DONE.
    bool m_feeds_stream = false;
    std::atomic<bool> m_no_window{false};
    /// The job's place in its stream for the host (anira_ticket_info.sequence, .discontinuity;
    /// D9): the index of its first window in its stream (0 for a job that is its own stream),
    /// written by the submitter; and whether the job reports a loss of its stream ahead of it,
    /// written by its first window (false until then). Read by ticket_info and the job's windows.
    std::atomic<uint32_t> m_sequence{0};
    std::atomic<bool> m_discontinuity{false};
    /// The wake of the job's end (anira_job_options_set_on_end) and its user data: null for none.
    anira_job_end_fn m_on_end = nullptr;
    void* m_on_end_user_data = nullptr;
    /// Whether any tensor of the job is the host's (a non-empty one): such a pending ticket is
    /// not closed (D29). Written by the submitter before its publication, read by a close, which
    /// may race a later submit's claim of the slot: an atomic (relaxed). A close that reads it
    /// clear decides by its compare-and-swap of the word; one that reads it set looks at the word
    /// again behind an acquire fence (the claim's release fence pairs with it), stale when the
    /// record holds another job by then.
    std::atomic<bool> m_borrows{false};

    // ---- what the accessors read: relaxed atomics ---------------------------------------------
    std::atomic<void*> m_user_data{nullptr};
    std::atomic<uint32_t> m_status{ANIRA_TICKET_PENDING};
    std::atomic<uint32_t> m_plan_index{0};
    std::atomic<uint32_t> m_windows_done{0};
    /// The job's windows (the file's comment): how many (1 without a Streamed anchor, written
    /// by the submitter, read by a pick of a reference that may be stale: an atomic), the
    /// claimed ones beside the generation they belong to (generation << 32 | claimed), the ended
    /// ones (ran, failed or skipped; the one that ends the last ends the job) and the smallest
    /// that did not complete (failed or skipped; UINT32_MAX for none), which bounds the done
    /// prefix (anira_ticket_info.chunks_in_order).
    std::atomic<uint32_t> m_window_count{1};
    std::atomic<uint64_t> m_window_claims{0};
    std::atomic<uint32_t> m_windows_ended{0};
    std::atomic<uint32_t> m_first_gap{UINT32_MAX};
    /// A window was skipped for a cancel or a quiesce: the job ends CANCELLED unless one failed.
    std::atomic<bool> m_cut{false};
    /// The job's stream stamp (stream_for()), taken by the first of its windows to run; 0 before.
    std::atomic<uint64_t> m_stream_stamp{0};
    std::atomic<uint32_t> m_input_copies{0};
    std::atomic<uint32_t> m_output_copies{0};
    std::atomic<double> m_submit_ms{-1.0};
    std::atomic<double> m_start_ms{-1.0};
    std::atomic<double> m_end_ms{-1.0};
    std::atomic<double> m_deadline_ms{-1.0};
    /// The figure admission projects the job's end by (D17): one window's inference on its plan
    /// (SessionElement::PlanSlot::m_figure_ms, copied by the submit), negative for none (a plan
    /// without a figure is admitted unseen). An atomic: a pick's claim may read a stale record.
    std::atomic<double> m_figure_ms{-1.0};
    /// The job's place among the table's ends (JobTable::ended: earliest first): written ahead of
    /// the end's transition, read behind a look that saw the job ENDED.
    std::atomic<uint64_t> m_end_order{0};
    std::atomic<int32_t> m_error_status{ANIRA_OK};
    std::atomic<uint32_t> m_error{static_cast<uint32_t>(JobError::None)};
    std::atomic<uint32_t> m_error_phase{0};    ///< Phase: the anira_phase that failed
    std::atomic<uint32_t> m_error_slot{0};     ///< Capacity: the output slot
    std::atomic<uint32_t> m_error_axis{0};     ///< Capacity: its data-dependent axis
    std::atomic<int64_t> m_error_capacity{0};  ///< Capacity: the destination's extent there
    std::atomic<int64_t> m_error_needed{0};    ///< Capacity: the extent the model made
    /// Deadline: the time of the chunk boundary that dropped the job (anira_now_ms); Admission:
    /// the time of the look that refused it.
    std::atomic<double> m_error_boundary_ms{-1.0};
    /// Per input slot: anira reads the input no more (1).
    std::unique_ptr<std::atomic<uint8_t>[]> m_input_released;  // NOLINT(modernize-avoid-c-arrays)
    /// Per output slot: the extent written (-1 while not written).
    std::unique_ptr<std::atomic<int64_t>[]> m_output_extent;  // NOLINT(modernize-avoid-c-arrays)
};

/**
 * @brief The ticket table of an Async session (see the file's comment)
 */
class JobTable {
public:
    /// A ticket's slot and generation.
    static constexpr uint32_t k_slot_mask = 0xffffU;
    static constexpr uint32_t k_generation_shift = 16;
    /// The word's flags and state.
    static constexpr uint32_t k_state_mask = 0xfU;
    static constexpr uint32_t k_cancel = 0x10U;
    static constexpr uint32_t k_closed = 0x20U;
    /// The most slots a ticket numbers.
    static constexpr uint32_t k_max_tickets = 65536;
    /// No slot (the free stack's end).
    static constexpr uint32_t k_none = 0xffffffffU;

    /**
     * @param form What the jobs are
     * @param parallel The resolved parallel: the chunks of the session's pool
     * @param max_tickets The resolved table size, 1 to k_max_tickets
     * @param first_generation The generation every slot starts at (1 to 0xffff; 0 reads 1): the
     * handler's earlier table's first_generation_after(), so that no ticket of that table names
     * a job of this one until the 16 bits wrap
     * @param handler The handler a job's on_end is handed (null in a white-box test)
     * @param end_word The handler's end word, which every end increments and notifies on
     * WebAssembly (signal_end()); null in a white-box test, and unread on other targets
     */
    JobTable(JobForm form,
             uint32_t parallel,
             uint32_t max_tickets,
             uint16_t first_generation,
             anira_handler* handler = nullptr,
             std::atomic<uint32_t>* end_word = nullptr);
    ~JobTable() = default;
    JobTable(const JobTable&) = delete;
    JobTable& operator=(const JobTable&) = delete;
    JobTable(JobTable&&) = delete;
    JobTable& operator=(JobTable&&) = delete;

    const JobForm& form() const noexcept { return m_form; }
    /// The stream of the handler's continued jobs (JobStream): null for a form whose jobs cannot
    /// continue one (no Streamed input anchor, an unbounded window).
    JobStream* stream() noexcept { return m_stream.get(); }
    /// Whether the job of `slot` and `generation` has ended (or its slot moved on): what the
    /// stream's release asks (acquire: what its windows read of a ring happened before).
    bool job_ended(uint32_t slot, uint32_t generation) const noexcept ANIRA_NONBLOCKING;
    uint32_t parallel() const noexcept { return m_parallel; }
    uint32_t max_tickets() const noexcept { return m_max_tickets; }

    static uint32_t slot_of(anira_ticket ticket) noexcept { return ticket & k_slot_mask; }
    static uint32_t generation_of(anira_ticket ticket) noexcept {
        return ticket >> k_generation_shift;
    }
    static uint32_t state_of(uint32_t word) noexcept { return word & k_state_mask; }
    static uint32_t generation_of_word(uint32_t word) noexcept {
        return word >> k_generation_shift;
    }
    /// The generation after `generation`, skipping 0.
    static uint32_t next_generation(uint32_t generation) noexcept {
        return generation >= 0xffffU ? 1U : generation + 1U;
    }
    /// The generation a next table of the handler starts at: past every generation a slot of
    /// this one reached (the farthest from the first, on the cycle of 0xffff generations that
    /// skips 0). Control thread, once the session is released (no job runs; a close may still
    /// move a slot on, whose ticket is closed then).
    uint16_t first_generation_after() const noexcept;

    JobRecord& record(uint32_t slot) noexcept { return m_records[slot]; }
    const JobRecord& record(uint32_t slot) const noexcept { return m_records[slot]; }

    // ---- submit -------------------------------------------------------------------------------

    /// Takes a free slot for a submit: its record is the caller's (CLAIMED) until publish() or
    /// give_back(); nothing when every slot is open (the caller answers ANIRA_ERROR_CAPACITY and
    /// counts it, refuse()). Lock-free, no allocation.
    std::optional<uint32_t> claim() noexcept ANIRA_NONBLOCKING;
    /// The ticket of a claimed slot.
    anira_ticket ticket_of_claimed(uint32_t slot) const noexcept ANIRA_NONBLOCKING;
    /// Publishes a claimed slot's job (QUEUED, release): from here on an inference thread may
    /// start it. Counts it submitted, open and pending.
    void publish(uint32_t slot) noexcept ANIRA_NONBLOCKING;
    /// Gives a claimed slot back unpublished (a check behind the claim refused the job): FREE, the
    /// same generation (no ticket of it was handed out).
    void give_back(uint32_t slot) noexcept ANIRA_NONBLOCKING;
    /// Takes a published job back that no thread can see: its push on the session's ring failed
    /// (scheduler::Actor::push_shared), so no reference names it and no ticket of it was handed
    /// out. FREE at the same generation, its count on its plan slot given back, the submit's
    /// counts undone and the submit counted refused (the caller answers ANIRA_ERROR_CAPACITY).
    void unpublish(uint32_t slot) noexcept ANIRA_NONBLOCKING;
    /// Counts a submit refused for want of a free slot.
    void refuse() noexcept ANIRA_NONBLOCKING { m_refused.fetch_add(1, std::memory_order::relaxed); }

    // ---- the run ------------------------------------------------------------------------------

    /// What an inference thread finds when it takes a job off the ring.
    enum class Start : uint8_t {
        Run,        ///< RUNNING now: the caller runs it
        Cancelled,  ///< the host cancelled it before it started: the caller ends it CANCELLED
        Gone,       ///< no queued job of that generation (anira's own bug): nothing to do
    };
    /// QUEUED to RUNNING for the job of `slot` and `generation` (acquire: the submitter's record
    /// is the caller's to read); start_ms is stamped.
    Start start(uint32_t slot, uint32_t generation) noexcept ANIRA_NONBLOCKING;
    /// Ends the running (or cancelled queued) job of `slot` with `status` (DONE, LATE, CANCELLED,
    /// FAILED) on an inference thread: end_record(), then the job's on_end on the calling thread.
    /// The caller wrote the error fields before. Wait-free but for the wake of a sleeping waiter
    /// (one system call per waiter asleep) and the host's on_end.
    void end(uint32_t slot, anira_ticket_status status) noexcept ANIRA_NONBLOCKING;

    // ---- windows (#346, the file's comment) -----------------------------------------------------

    /// The windows of a claimed slot's job: `count`, 1 or more (submit, ahead of publish(); the
    /// generation the slot's word holds). A job of more than one is pushed flagged
    /// ChunkRef::k_several_windows.
    void open_windows(uint32_t slot, uint32_t count) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief The pick's claim of the next window of the job of `slot` and `generation`, which it
     * runs on `chunk` (a chunk of the session's pool it claimed)
     *
     * One window, the next one in order; every window left where the job is cancelled, failed or,
     * under ANIRA_LATE_DROP, past its deadline (drop_check_time(): each skipped by its run,
     * whose first look finds the same) or, at the claim of window 0, refused by admission
     * (admission_misses(), likewise). Nothing when no window is left or the slot holds another
     * job (a stale reference). Ahead of its compare-and-swap the claim marks `chunk` with the
     * ticket and the window (ThreadSafeStruct::m_job_window), so that a reader of the done prefix
     * that sees the claim sees the mark. Lock-free, no allocation.
     */
    WindowClaim claim_windows(uint32_t slot,
                              uint32_t generation,
                              SessionElement::ThreadSafeStruct& chunk) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Runs windows of the job of `slot` and `generation` that a pick took, on `chunk`:
     * the inference thread's part of a job (every window of a job of one)
     *
     * For `slot` k_warm_up_slot the armed warm-up inference runs instead (run_warm_up()).
     *
     * The first window of the job to run moves it QUEUED to RUNNING (a job the host cancelled
     * before, one whose submit found it failed, and, under ANIRA_LATE_DROP, one past its deadline
     * at this boundary or one admission refuses are skipped). The window `window` runs, or, for
     * more than one claimed (`windows`: the pick cut a cancelled or failed job, or under
     * ANIRA_LATE_DROP one past its deadline or one admission refused at window 0), every one of
     * them is skipped. A run takes its own count on the job's plan slot (retain_chunk; the job's
     * own count, its submit's, keeps the slot until the job ends), the chunk takes the job's plan,
     * its ticket and its stream stamp (stream_for(), taken by the job's first window: a NEW job's
     * starts a stateful model's engine and declared state over, and a session whose jobs run one
     * at a time resets its processor, ProcessorRunner::begin_job; a CONTINUE job's carries them).
     * Every slot's descriptor is the window's view of the job's memory (in place), the chunk's
     * storage (staged, the elements outside the job zeros; a discarded output; a Static input from
     * the handler's store) or the job's destination (a data-dependent output). pre_process (the
     * processor's, or the default body, which stages the views), the inference
     * (Core::run_inference) on `executor` and post_process (likewise) run; the job's last window
     * captures its Static outputs (and a Buffer output beside a Streamed anchor). The window that
     * ends the job's last one ends it: inputs released, every output's extent recorded, a
     * destination's tail that no window wrote zeroed, the job's count on its plan slot given back,
     * then DONE (LATE where the end comes past the job's deadline), FAILED with the first failure,
     * or CANCELLED (ANIRA_ERROR_DEADLINE where a boundary past the deadline dropped it). No
     * allocation, no lock (the store of a Static input excepted: StoreClaim).
     *
     * @return The plan slot of the run's own count, null for none (a stale reference): the
     * caller gives the count back (release_chunk) once it gave the model's instance back, as a
     * Hard chunk's taker does, since the slot keeps the model loaded.
     */
    [[nodiscard]] SessionElement::PlanSlot* run(SessionElement& session,
                                                uint32_t slot,
                                                uint32_t generation,
                                                uint32_t window,
                                                uint32_t windows,
                                                SessionElement::ThreadSafeStruct& chunk,
                                                uint32_t executor,
                                                engine::StopSignal stop) noexcept;

    /**
     * @brief Ends what no pick claimed of a job whose reference the control thread took off the
     * session's ring: every window left is claimed and skipped
     *
     * By a quiesce (a prepare or a destroy of the handler, `why` Quiesced:
     * ANIRA_ERROR_INVALID_STATE; its ticket goes stale with that call, so a job none of whose
     * windows was taken takes the quiesce's reason, and one with windows taken keeps a window's
     * failure) or by a removal of the job's variant (`why` Removed: ANIRA_ERROR_NOT_FOUND; its
     * ticket stays open, ended, until the host closes it, so the job's first cause stands, as its
     * own runs would have ended it: a job the host cancelled ends CANCELLED with the host's
     * ANIRA_OK, one with a failure, its submit's (an extension nothing consumes, a continued job's
     * destination short of its windows) or a window's, FAILED with its own error, and one whose
     * deadline a window's first look already named (begin_window under ANIRA_LATE_DROP)
     * CANCELLED with ANIRA_ERROR_DEADLINE). A continued job with windows that a removal ends notes
     * its stream's loss (end_job()); a quiesce takes the stream with the table. A job none of
     * whose windows is in flight (none taken, or every one taken already ended: a job of several
     * windows between two) ends here, CANCELLED, or FAILED where the job's own failure stands, its
     * count on its plan slot given back, the end signalled to the waiters, without its on_end: the
     * control thread runs no function of the host's, and the call that cancels the job is the
     * host's own. A job with a window in flight ends with the last of them, on its inference
     * thread, its on_end there. Nothing for a job of another generation, or one whose every window
     * a pick claimed. Only for a job whose reference the caller took off the ring: a job of one
     * window claims nothing in its record (its pick pops its reference at once), so it reads as
     * unclaimed while it runs, and a running one must never come here. `several_windows` is the
     * reference's (ChunkRef::several_windows): a running job of one window is refused (an
     * assertion; nothing ends), so a broken ring invariant cannot end a job twice.
     */
    void end_unclaimed(uint32_t slot,
                       uint32_t generation,
                       JobError why,
                       bool several_windows) noexcept ANIRA_NONBLOCKING;

    /// The plan slot a pending job counts on (its submit's stamp), queued or running (a job of
    /// several windows partly claimed), read by the control thread that holds the session's ring (a
    /// withdrawal of the jobs of removed plans: the session is off its run list, so no pick claims
    /// a window meanwhile); null when `slot` holds no pending job of `generation`.
    SessionElement::PlanSlot* pending_plan(uint32_t slot,
                                           uint32_t generation) const noexcept ANIRA_NONBLOCKING;

    /// Whether the job of `slot` and `generation` has a window no pick claimed yet (sequentially
    /// consistent, as the claims): false for a job whose last window a pick claimed (and pops) and
    /// for a stale reference. The run list's look at a head of several windows (head_may_start).
    bool windows_left(uint32_t slot, uint32_t generation) const noexcept ANIRA_NONBLOCKING;

    /// The done prefix of an open job (anira_ticket_info.chunks_in_order): every window below it
    /// ran. `pool` is the session's chunks, read for the windows claimed and not ended.
    uint32_t windows_in_order(uint32_t slot,
                              const std::vector<std::shared_ptr<SessionElement::ThreadSafeStruct>>&
                                  pool) const noexcept ANIRA_NONBLOCKING;

    // ---- the warm-up pass (D17, #355; the file's comment) -------------------------------------

    /// The slot a warm-up's reference names (ChunkRef::m_entry of a job's reference of one window,
    /// generation 0): no ticket's, the table numbering k_max_tickets slots at most.
    static constexpr uint32_t k_warm_up_slot = k_none;
    /// The stream stamp of a warm-up's inference (ThreadSafeStruct::m_dispatch_generation): no
    /// job's (stream_for() starts at 1), so a stateful plan's engine resets at the first job's
    /// inference behind the pass.
    static constexpr uint64_t k_warm_up_stream = 0;

    /**
     * @brief Makes the scratch of the warm-up's slots without storage in the chunk
     *
     * A slot no job stages (an input under ANIRA_EDGE_ZERO_COPY) has no storage in the chunk; the
     * warm-up binds it to a buffer of its own at the form's one window, zeros, on `alignment`
     * bytes (the largest any plan's engine needs). Control thread, before the first arm; may
     * allocate. Only for a fixed-shape form (JobForm::fixed_shape).
     */
    void make_warm_up_scratch(size_t alignment);

    /// Arms the seat for one warm-up inference of plan `plan` (its dense index) on `slot`:
    /// control thread, ahead of the push of k_warm_up_slot's reference (whose publication the
    /// taker acquires), with no inference of the seat in flight.
    void arm_warm_up(uint32_t plan, SessionElement::PlanSlot* slot) noexcept;

    /// Whether the armed inference ended (acquire: its times are the caller's to read).
    bool warm_up_ended() const noexcept {
        return m_warm_up.m_ended.load(std::memory_order::acquire);
    }
    /// The times of the inference that ended (warm_up_ended()): its whole and its two hooks'.
    const InferenceTimes& warm_up_times() const noexcept { return m_warm_up.m_times; }
    /// Whether that inference failed (a hook or the engine; the inference logged why).
    bool warm_up_failed() const noexcept { return m_warm_up.m_failed; }

    /// The figure a prepare keeps for a plan out of the one it measured: `measured_ms` (in a test
    /// the figure seam's answer instead, set_figure_seam()), within [0, 9e12] ms, so that
    /// admission's projected end stays finite. Control thread.
    static double figure_of(double measured_ms) noexcept;
    /// A test seam: `seam(context)` answers the figure an Async prepare keeps for each plan (its
    /// row, its admission) in place of the one its warm-up measured (the core's figure index
    /// keeps the measured one); null clears it. Only in a build with ANIRA_TEST_SEAMS.
    static void set_figure_seam(double (*seam)(void* context), void* context) noexcept;

    /// The rounds of a plan's figure a job of `windows` windows takes at the table's parallel:
    /// ceil(windows / parallel), what admission projects a job's end by and its error names.
    uint32_t admission_rounds(uint32_t windows) const noexcept ANIRA_NONBLOCKING {
        const uint32_t parallel = m_parallel > 0 ? m_parallel : 1U;
        return (windows / parallel) + (windows % parallel != 0U ? 1U : 0U);
    }

    // ---- the host's entries -------------------------------------------------------------------

    /// The word of `ticket`'s slot when the ticket names an open job (its generation, a state
    /// past CLAIMED, not closed by the host), else nothing: the ticket is stale (or invalid).
    std::optional<uint32_t> open_word(anira_ticket ticket) const noexcept ANIRA_NONBLOCKING;
    /// Whether `ticket` still names the open job open_word() read `word` for: the second look of
    /// an accessor that read relaxed fields in between.
    bool still_open(anira_ticket ticket, uint32_t word) const noexcept ANIRA_NONBLOCKING;
    /// anira_handler_ticket_cancel: ANIRA_OK (CANCEL set on a pending job, nothing on an ended
    /// one) or ANIRA_ERROR_TICKET_STALE.
    anira_status cancel(anira_ticket ticket) noexcept ANIRA_NONBLOCKING;
    /// anira_handler_ticket_close: ANIRA_OK (an ended job's slot freed, a pending one that
    /// borrows nothing detached), ANIRA_ERROR_INVALID_STATE (a pending job that borrows host
    /// memory) or ANIRA_ERROR_TICKET_STALE (invalid, stale, closed before).
    anira_status close(anira_ticket ticket) noexcept ANIRA_NONBLOCKING;

    /// What ended() found: how many tickets it wrote, and whether another ended open ticket
    /// followed the last one written.
    struct Ended {
        uint32_t m_written = 0;
        bool m_more = false;
    };

    /**
     * @brief The open tickets whose jobs have ended, earliest end first (anira_handler_ended)
     *
     * Writes at most `capacity` of them into `out`: one pass over the slots per ticket, each
     * finding the slot of the smallest end order past the last one written, its order read
     * between two looks at its word (a slot closed and reused between them is skipped). A pass
     * that finds one more with the capacity full says so (Ended::m_more) and writes nothing. A
     * ticket that ends or is closed during the call may or may not be listed. No allocation, no
     * lock.
     */
    Ended ended(anira_ticket* out, uint32_t capacity) const noexcept ANIRA_NONBLOCKING;
    /// How many open tickets have ended: one pass over the slots, each one acquire load.
    uint32_t count_ended() const noexcept ANIRA_NONBLOCKING;
    /// Whether an open ticket's job has ended (anira_handler_wait_ended's level): one load. Never
    /// false while an ended ticket is open (an end counts ahead of its transition, a close
    /// uncounts behind its own); true for a moment around an end that frees a closed ticket's
    /// slot and behind a close's transition (a caller then finds the list empty and waits
    /// again).
    bool any_ended() const noexcept ANIRA_NONBLOCKING {
        return m_ended_open.load(std::memory_order::seq_cst) > 0;
    }

    /**
     * @brief Waits until `done()` holds or `until` passes (anira_handler_wait_ended,
     * anira_handler_ticket_wait); whether it holds
     *
     * Natively the wait of ANIRA_WAIT_BLOCKING (detail::spin_then_block): the schedule's spin,
     * then sleeps on the semaphore of a waiter's place the caller owns for the call
     * (claim_wait_place()). A sleep reads the count of ends, looks at done(), marks its place
     * asleep and reads the count again, and sleeps only while it is unchanged: an end bumps the
     * count before it reads the places asleep, so either the sleeper sees the end or the end posts
     * the sleeper's own semaphore (all sequentially consistent). No waiter takes another's post,
     * whatever each waits for. A post is a hint: done() decides. Up to k_wait_places threads sleep
     * at once; a waiter beyond them, one whose semaphore the kernel refused, and every waiter on
     * WebAssembly polls, with the backoff's pauses and sleeps, none past `until`.
     */
    template <class Done>
    bool wait_for_end(Done&& done, std::chrono::steady_clock::time_point until) noexcept {
#if !defined(__EMSCRIPTEN__)
        if (const std::optional<uint32_t> place = claim_wait_place()) {
            const bool held = sleep_for_end(done, until, *place);
            give_back_wait_place(*place);
            return held;
        }
#endif
        return poll_for_end(done, until);
    }

    /**
     * @brief A test seam of wait_for_end(): `seam(context)` is called on the waiting thread behind
     * a sleep's look that found nothing, ahead of its registration; nullptr removes it
     *
     * A white-box test ends a job there, as an inference thread that ends one between the two
     * would: no waiter is registered for its post, and the sleep must see the end at its second
     * look at the count of ends. Only a build with tests (ANIRA_TEST_SEAMS) calls it; any other
     * build stores nothing. Set and removed while no thread waits.
     */
    static void set_wait_seam(void (*seam)(void* context), void* context) noexcept;

    /// The stream stamp of a job that starts now (run()): a NEW job's, a new stamp that becomes
    /// the table's current one; a CONTINUE job's, the current one (a new one when no job of the
    /// table started before). A stateful session's jobs start one at a time (its actor's hold),
    /// so the stamps follow their run order; the stamps of a session whose jobs run at once order
    /// nothing (it has no state to carry).
    uint64_t stream_for(bool continue_stream) noexcept ANIRA_NONBLOCKING;

    /// anira_job_counts' fields, each one relaxed load.
    struct Counts {
        uint32_t m_submitted = 0;
        uint32_t m_refused = 0;
        uint32_t m_open = 0;
        uint32_t m_pending = 0;
        uint32_t m_done = 0;
        uint32_t m_late = 0;
        uint32_t m_cancelled = 0;
        uint32_t m_failed = 0;
    };
    Counts counts() const noexcept ANIRA_NONBLOCKING;

    /// A new stream stamp (stream_for()): never the same twice in the table's life, never
    /// SessionElement::k_no_generation.
    uint64_t next_stream() noexcept ANIRA_NONBLOCKING {
        return m_next_stream.fetch_add(1, std::memory_order::relaxed);
    }

    /**
     * @brief Runs `read(table)` under a read lease on the session's published plan table, for a
     * submit
     *
     * A submit stamps its job's plan from the table, on any thread at once: the table's reader
     * slots (k_plan_readers of them, add_plan_readers()) are tried in turn, one compare-and-swap
     * each, and the first one free holds the lease for the call. No allocation, no lock.
     *
     * @return Whether a slot was free (false: as many submits are inside at once; the caller
     * answers ANIRA_ERROR_CAPACITY)
     */
    template <class Read>
    bool with_plans(Read&& read) const noexcept ANIRA_NONBLOCKING {
        for (const std::unique_ptr<RcuReaderSlot<SessionElement::PlanTable>>& reader :
             m_plan_readers) {
            if (std::optional<SessionElement::PlanLease> lease = reader->claim()) {
                read(lease->data());
                return true;
            }
        }
        return false;
    }
    /// The reader slots of the plan table for submits: as many submits stamp a plan at once.
    static constexpr size_t k_plan_readers = 8;

    /// Adds the reader slots of the session's plan table (each adds a reader to the RCU, which
    /// allocates and takes its writer lock): control thread, once, when the session installs the
    /// table (SessionElement::install_jobs). The RCU outlives the table.
    void add_plan_readers(const thl::RCU<SessionElement::PlanTable>& table);

    /**
     * @brief The claim of the handler's store of a Static input slot
     * (anira_handler_set_static_input), for one copy, given back at the end of its scope
     *
     * The store's triple buffer has one reader at a time: an inference thread that materialises
     * the store for a job holds the claim for the copy. A second one spins (yielding) while the
     * first copies the slot's bytes.
     */
    class StoreClaim {
    public:
        StoreClaim(JobTable& table, size_t slot) noexcept;
        ~StoreClaim();
        StoreClaim(const StoreClaim&) = delete;
        StoreClaim& operator=(const StoreClaim&) = delete;
        StoreClaim(StoreClaim&&) = delete;
        StoreClaim& operator=(StoreClaim&&) = delete;

    private:
        std::atomic<bool>& m_claim;
    };

private:
    /// Pushes `slot` on the free stack (release: its record is reset before).
    void push_free(uint32_t slot) noexcept ANIRA_NONBLOCKING;
    /// Frees a slot whose job ended and whose ticket the host closed (its word already moved on
    /// to the next generation): the slot goes on the free stack, the open count drops.
    void free_slot(uint32_t slot) noexcept ANIRA_NONBLOCKING;

    /// Calls the wait seam, when one is set (set_wait_seam()).
    static void at_wait_seam() noexcept;

    /// What end_record() hands end(): the job's wake, its user data and its ticket.
    struct EndWake {
        anira_job_end_fn m_fn = nullptr;
        void* m_user_data = nullptr;
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
    };
    /// end() at `end_ms` (anira_now_ms), the time the caller judged the job's status by.
    void end_at(uint32_t slot,
                anira_ticket_status status,
                double end_ms) noexcept ANIRA_NONBLOCKING;
    /// The end of a job but its wake: `end_ms` (anira_now_ms, the time its status was judged by),
    /// the status, the counts and the end order, then ENDED (counted ended and open), or FREE for
    /// a ticket the host closed while it was pending (the slot goes back on the free stack); then
    /// the end's signal (signal_end()). The wake pair is read before the transition, behind which
    /// a close and a new submit may reuse the record.
    EndWake end_record(uint32_t slot,
                       anira_ticket_status status,
                       double end_ms) noexcept ANIRA_NONBLOCKING;
    /// Bumps the count of ends and posts the semaphore of every waiter's place marked asleep,
    /// outside RealtimeSanitizer's scope for those posts (a system call per waiter asleep). On
    /// WebAssembly, where the waits poll the count, it then increments the handler's end word
    /// and notifies every waiter on it (memory.atomic.notify, wait-free): the page's end pump.
    void signal_end() noexcept ANIRA_NONBLOCKING;

    /// What the first look of a window's run finds (run()).
    enum class Begin : uint8_t {
        Run,   ///< the job runs (QUEUED moved to RUNNING by the job's first window to run)
        Skip,  ///< the job was cancelled, failed, dropped at its deadline or refused at admission:
               ///< the window ends without an inference
        Gone,  ///< no pending job of that generation (anira's own bug)
    };
    /// The window's chunk boundary: a cancel, another window's failure, or (under ANIRA_LATE_DROP)
    /// the job's deadline passed stops the job here; the first window to run moves it to RUNNING.
    /// A deadline passed names the job's error (name_deadline_error()) and skips the window.
    /// Where `decides_admission` (the run's claim holds every window of the job from window 0: a
    /// job of one window, or the cut of a job its window 0's claim refused) the job's start is its
    /// admission too: a job admission_misses() refuses names its error (name_admission_error())
    /// and skips.
    Begin begin_window(uint32_t slot,
                       uint32_t generation,
                       bool decides_admission) noexcept ANIRA_NONBLOCKING;
    /// The time a check under ANIRA_LATE_DROP reads (anira_now_ms, read here: a chunk boundary's
    /// or admission's), for a job with a deadline under ANIRA_LATE_DROP; nothing otherwise, and
    /// no clock read.
    std::optional<double> drop_check_time(const JobRecord& record) const noexcept ANIRA_NONBLOCKING;
    /// Whether admission refuses the job of `record` at `now_ms` (D17): its plan has a figure, the
    /// job runs an inference (a continued job that completes no window, m_no_window, runs none),
    /// and its projected end, now + figure * admission_rounds(windows), lies past its deadline.
    bool admission_misses(const JobRecord& record,
                          uint32_t windows,
                          double now_ms) const noexcept ANIRA_NONBLOCKING;
    /// Names the job's error at admission (ANIRA_ERROR_DEADLINE, the look's time `now_ms`), unless
    /// an error came first; the caller skips its windows. The caller holds the job's windows
    /// claimed, so the record is the job's.
    static void name_admission_error(JobRecord& record, double now_ms) noexcept ANIRA_NONBLOCKING;
    /// Whether the job of `record` has a deadline and `time_ms` (anira_now_ms) lies past it: the
    /// one comparison of a chunk boundary (at drop_check_time()'s time), of admission (at the
    /// projected end) and of a completed job's end (end_job(): ANIRA_TICKET_LATE).
    static bool past_deadline(const JobRecord& record, double time_ms) noexcept ANIRA_NONBLOCKING;
    /// Names the job's error ANIRA_ERROR_DEADLINE with the boundary's time `boundary_ms`, unless
    /// an error (a window's failure, a quiesce) came first; the caller skips its window. The
    /// caller holds a window of the job claimed and not ended, so the record is the job's.
    static void name_deadline_error(JobRecord& record,
                                    double boundary_ms) noexcept ANIRA_NONBLOCKING;
    /// Counts `count` windows of `slot`'s job ended (acquire-release: every window's writes
    /// happen before the end); whether this call ended the job's last one.
    bool windows_ended(uint32_t slot, uint32_t count) noexcept ANIRA_NONBLOCKING;
    /// Marks the windows from `first` on that did not complete (failed or skipped): the done
    /// prefix ends at the smallest.
    void mark_gap(JobRecord& record, uint32_t first) noexcept ANIRA_NONBLOCKING;
    /// The end of a job whose last window ended: every input released, every output's extent
    /// recorded, a Streamed destination's tail past what the windows wrote zeroed, the job's
    /// count on its plan slot given back, then the end with its status (FAILED for a failure,
    /// CANCELLED for a skipped window, else DONE, or LATE where it ends past its deadline); its
    /// on_end runs where `wake` (an inference thread), not for a quiesce.
    void end_job(uint32_t slot, bool wake) noexcept;
    /// One window of a job that began runs on `chunk` (run()): whether it completed.
    bool run_window(SessionElement& session,
                    uint32_t slot,
                    uint32_t generation,
                    uint32_t window,
                    SessionElement::ThreadSafeStruct& chunk,
                    uint32_t executor,
                    engine::StopSignal stop) noexcept;
    /// The armed warm-up inference on `chunk` (run() for k_warm_up_slot): the chunk takes the
    /// seat's plan and the run's own count on it, every slot's descriptor is the form's one window
    /// over the chunk's storage, zeros (a slot without storage the seat's scratch; a State slot
    /// before_inference's), and the inference runs timed (ThreadSafeStruct::m_timed) on
    /// `executor`, no pre_process or post_process, no ticket; its times and whether it failed go
    /// to the seat, then its end (release). No allocation, no lock.
    /// @return The plan slot of the run's own count, which the caller gives back as for a job.
    [[nodiscard]] SessionElement::PlanSlot* run_warm_up(SessionElement& session,
                                                        SessionElement::ThreadSafeStruct& chunk,
                                                        uint32_t executor,
                                                        engine::StopSignal stop) noexcept;

    /// The warm-up's one inference in flight: armed by the control thread (the plan, its slot),
    /// run by the inference thread that takes k_warm_up_slot's reference (the times, the failure,
    /// then the end, release), read by the control thread behind the end (acquire).
    struct WarmUpSeat {
        uint32_t m_plan = 0;
        SessionElement::PlanSlot* m_slot = nullptr;
        /// Per slot of a side, a buffer of the form's one window for a slot without storage in
        /// the chunk (zeros, on the alignment's boundary inside it); empty where the chunk's
        /// storage serves, or for a State slot.
        std::vector<std::vector<std::byte>> m_input_scratch;
        std::vector<std::vector<std::byte>> m_output_scratch;
        size_t m_alignment = 0;
        InferenceTimes m_times;
        bool m_failed = false;
        std::atomic<bool> m_ended{false};
    };

    /// The most threads that sleep on the end signal at once (wait_for_end()); a waiter beyond
    /// them polls.
    static constexpr uint32_t k_wait_places = 64;
    /// How long before its deadline a wait's sleep keeps the deadline exactly (Tight); before
    /// that it sleeps by the kernel's own timeout (Loose), which ends within a system timer's tick
    /// (15.6 ms on Windows) or a coalescing window (Apple platforms) of its time.
    static constexpr std::chrono::milliseconds k_tight_margin{20};
    /// Claims a free waiter's place, its semaphore made by its first owner (the claimer's thread,
    /// which may allocate): nothing when every place is owned, or the semaphore cannot be made.
    std::optional<uint32_t> claim_wait_place() noexcept;
    void give_back_wait_place(uint32_t place) noexcept;

#if !defined(__EMSCRIPTEN__)
    /// wait_for_end() on the semaphore of the caller's `place`.
    template <class Done>
    bool sleep_for_end(Done& done,
                       std::chrono::steady_clock::time_point until,
                       uint32_t place) noexcept {
        anira::detail::NativeSemaphore& signal =
            *m_wait_signals.at(place).load(std::memory_order::acquire);
        const uint64_t bit = uint64_t{1} << place;
        const auto sleep = [&](std::chrono::steady_clock::time_point slice_end) {
            const uint64_t ends = m_end_count.load(std::memory_order::seq_cst);
            if (done()) { return true; }
#ifdef ANIRA_TEST_SEAMS
            at_wait_seam();
#endif
            m_wait_asleep.fetch_or(bit, std::memory_order::seq_cst);
            if (m_end_count.load(std::memory_order::seq_cst) == ends) {
                // Far from the deadline a sleep takes the kernel's own timeout (Loose: one sleep,
                // no timer to arm; on Windows it ends on the system timer's tick, on Apple
                // platforms coalesced), up to k_tight_margin before it; the last stretch keeps
                // the deadline (Tight, the kernel's timer). A slice that ends before the deadline
                // only bounds the arithmetic.
                const auto now = std::chrono::steady_clock::now();
                const bool loose = slice_end < until || until - now > k_tight_margin;
                const auto sleep_end =
                    loose && slice_end >= until ? until - k_tight_margin : slice_end;
                static_cast<void>(
                    signal.try_acquire_until(sleep_end,
                                             loose ? anira::detail::DeadlineAccuracy::Loose
                                                   : anira::detail::DeadlineAccuracy::Tight));
            }
            m_wait_asleep.fetch_and(~bit, std::memory_order::seq_cst);
            // The posts of ends behind this one (each end posts every place marked asleep): taken
            // now, so that they do not wake the next sleep for nothing. done() reads every end
            // they stand for.
            while (signal.try_acquire()) {}
            return done();
        };
        // Nothing stops this wait but its deadline (no `stopped`): an end's post wakes a sleep, so
        // a slice only keeps the arithmetic of a wait without a deadline finite. A lost wake would
        // sleep to the deadline, which the tests see (AbiJobs.NoEndIsLostToAWaiter,
        // JobTable.AnEndWakesEveryWaiterAndNoneTakesAnothersPost).
        constexpr std::chrono::hours k_slice{1};
        return anira::detail::spin_then_block(
                   done,
                   sleep,
                   [] { return false; },
                   until,
                   k_slice) == anira::detail::WaitEnd::Done ||
               done();
    }
#endif

    /// wait_for_end() by polling: the backoff's pauses and sleeps, none past `until`.
    template <class Done>
    static bool poll_for_end(Done& done, std::chrono::steady_clock::time_point until) noexcept {
        anira::detail::Backoff backoff;
        while (!done()) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= until) { return done(); }
            backoff.pause(until - now);
        }
        return true;
    }

    JobForm m_form;
    /// The handler a job's on_end is handed.
    anira_handler* m_handler;
    /// The handler's end word (WebAssembly, read there alone; null in a white-box test).
    [[maybe_unused]] std::atomic<uint32_t>* m_end_word;
    uint32_t m_parallel;
    uint32_t m_max_tickets;
    /// The generation every slot started at (first_generation_after()).
    uint32_t m_first_generation;
    std::unique_ptr<JobRecord[]> m_records;  // NOLINT(modernize-avoid-c-arrays) sized once
    /// The free stack's head: the count of changes << 32 | the top slot (k_none: empty).
    std::atomic<uint64_t> m_free_head{0};
    std::atomic<uint64_t> m_next_stream{1};
    /// The stream a CONTINUE job joins (stream_for()): 0 before the table's first job.
    std::atomic<uint64_t> m_current_stream{0};
    /// The next end order (JobRecord::m_end_order), from 1.
    std::atomic<uint64_t> m_next_end{1};
    /// The open tickets whose jobs have ended (any_ended()): counted ahead of an end's
    /// transition, uncounted behind a close's (end_record()), never below 0.
    std::atomic<uint32_t> m_ended_open{0};
    /// The end signal (wait_for_end()): the count of ends; the waiters' places, owned by one
    /// waiter each for its call, and those whose owner is marked asleep; each place's semaphore,
    /// made by its first owner and kept with the table.
    std::atomic<uint64_t> m_end_count{0};
    std::atomic<uint64_t> m_wait_owned{0};
    std::atomic<uint64_t> m_wait_asleep{0};
#if !defined(__EMSCRIPTEN__)
    std::array<std::atomic<anira::detail::NativeSemaphore*>, k_wait_places> m_wait_signals{};
    std::array<std::unique_ptr<anira::detail::NativeSemaphore>, k_wait_places> m_wait_storage;
#endif
    std::unique_ptr<std::atomic<bool>[]> m_store_claims;  // NOLINT(modernize-avoid-c-arrays)
    /// The stream of the continued jobs (stream()), made with the table.
    std::unique_ptr<JobStream> m_stream;
    /// The reader slots of the session's plan table for submits (with_plans()).
    std::vector<std::unique_ptr<RcuReaderSlot<SessionElement::PlanTable>>> m_plan_readers;
    /// The warm-up pass's seat (D17, #355).
    WarmUpSeat m_warm_up;

    std::atomic<uint32_t> m_submitted{0};
    std::atomic<uint32_t> m_refused{0};
    std::atomic<uint32_t> m_open{0};
    std::atomic<uint32_t> m_pending{0};
    std::atomic<uint32_t> m_done{0};
    std::atomic<uint32_t> m_late{0};
    std::atomic<uint32_t> m_cancelled{0};
    std::atomic<uint32_t> m_failed{0};
};

}  // namespace scheduler

}  // namespace anira

#endif  // ANIRA_SCHEDULER_JOBTABLE_H
