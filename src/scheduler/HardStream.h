#ifndef ANIRA_HARDSTREAM_H
#define ANIRA_HARDSTREAM_H

#include <anira/abi/enums.h>
#include <concurrentqueue.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "../capi/validate.h"
#include "../utils/RealtimeSanitizer.h"
#include "../utils/RingBuffer.h"
#include "ChunkDeadline.h"
#include "LatencyCalculator.h"
#include "SessionElement.h"
#include "TimeEstimate.h"
#if defined(_WIN32)
#include "../utils/HighResolutionTimer.h"
#endif

namespace anira {

namespace capi {
/// The Hard half of the contract a handler was prepared under (src/capi/handles.h, private):
/// the Hard stream reads it by reference for as long as it lives; the handler holds it.
struct HardContract;
}  // namespace capi

/**
 * @brief The element type of every send and receive ring of a session, per slot.
 *
 * What the driver pushes into an input ring and pops out of an output ring: the ring dtype the
 * host declared for the slot on the Hard contract (`anira_contract_hard_set_ring_dtype`). A slot
 * beyond the end of a vector, or an empty vector, is float32.
 */
struct RingDtypes {
    std::vector<anira_dtype> m_inputs;   ///< Per input tensor: the send ring's element type
    std::vector<anira_dtype> m_outputs;  ///< Per output tensor: the receive ring's element type
};

/**
 * @brief A caller's latency per output tensor, replacing the computed one.
 *
 * One entry per output tensor, in samples of that output's stream: a value of 0 or more
 * replaces the latency LatencyCalculator computed for that output (clamped up to the model's
 * internal latency, which the receive ring must still cover), a negative value keeps the
 * computed one. An empty vector, or one whose length is not the number of output tensors,
 * keeps every computed latency. A non-streamable output has no stream latency whatever its
 * entry says.
 */
struct CustomLatencies {
    std::vector<long> m_outputs;  ///< Per output tensor: the latency in samples, or negative
};

/**
 * @brief What fills the hops a session's submission drops: the InferenceManager, under the
 * contract's miss policy
 *
 * drop() runs once per dropped hop, at the drop, while every Streamed send ring holds the hop at
 * its read position: it consumes the hop and keeps its fill. place() runs once per dropped hop at
 * its ordered placement (HardStream::place_pending_fills), in the order of the drops: it pushes
 * the oldest fill not yet placed into every Streamed receive ring, each of which has room for a
 * hop. Driver thread only; real-time safe.
 */
class DroppedHops {
public:
    DroppedHops() = default;
    virtual ~DroppedHops() = default;
    DroppedHops(const DroppedHops&) = delete;
    DroppedHops& operator=(const DroppedHops&) = delete;
    DroppedHops(DroppedHops&&) = delete;
    DroppedHops& operator=(DroppedHops&&) = delete;

    virtual void drop() ANIRA_NONBLOCKING = 0;
    virtual void place() ANIRA_NONBLOCKING = 0;
};

/**
 * @brief The Hard stream's part of a session: what a stream of host blocks needs beside the
 * session's contract-neutral part
 *
 * A session built under a Hard contract (Core::create_session with a Hard half) has one,
 * SessionElement::hard_stream(); a session built without one has none. The Hard stream owns
 * what the stream of host blocks needs: the contract's Hard half (m_contract), the latency and
 * its inputs (the budget, the pickup margin), the sizing of the rings of the Streamed slots
 * (the rings themselves live in the slots' stream ports, in the handler's port vectors), the
 * order in which the driver thread collects its chunks (the time stamps), a generator's pending
 * pull, the fills of the dropped hops, the batch of a call on the driver thread and its claim
 * sequence, the non-real-time collection, and the dispatch gate with its pending queue, which
 * lets one chunk of a stateful worker session be queued or running at a time. The session keeps
 * what any contract uses: the plan table, the chunk pool, the executors, the generation and the
 * state epoch, and the counts.
 *
 * Made with its session on the control thread and destroyed with it: it refers to its session
 * (m_session), which owns it.
 */
class HardStream {
public:
    /**
     * @param session The session the stream is part of, which owns it
     * @param contract The Hard half of the contract the handler is prepared under (it outlives
     * the session: the handler holds it)
     */
    HardStream(SessionElement& session, const capi::HardContract& contract);
    ~HardStream() = default;
    HardStream(const HardStream&) = delete;
    HardStream& operator=(const HardStream&) = delete;
    HardStream(HardStream&&) = delete;
    HardStream& operator=(HardStream&&) = delete;

    /**
     * @brief Sizes the stream for the Hard contract it reads
     *
     * Calculates the latencies, sizes the ring of every Streamed slot in its stream port, resets
     * the dispatch chain (and reserves the pending queue of a gated session) and makes room for
     * the time stamps and the batch, for the contract's host blocks, budget and driver ratio. The
     * session's prepare calls it first, then builds the chunk pool of the size it returns. The
     * host block in hops is stored in m_block_hops and whether an input streams in
     * m_input_driven, for the real-time path.
     *
     * @param custom_latencies A caller's latency per output tensor (see CustomLatencies; empty
     * keeps every computed latency); entries for non-streamable outputs are ignored, their
     * latency is always 0
     * @param ring_dtypes The element type of every send and receive ring, per slot (see
     * RingDtypes; float32 for every slot the vectors do not name); the ring sizes are element
     * counts, so they do not depend on it
     * @return The chunks the session's pool holds: twice the steady-state bound of
     * LatencyCalculator::get_num_structs(), so that the inferences a wait-free reset strands
     * until their workers finish never starve the fresh schedule
     * @throws std::invalid_argument if the contract's host blocks cannot size the session (see
     *         LatencyCalculator), or if a ring dtype is not one of the scalar dtypes the rings
     *         store
     */
    size_t prepare(const CustomLatencies& custom_latencies, const RingDtypes& ring_dtypes);

    /**
     * @brief Wait-free clear of the stream's driver-thread state
     *
     * Clears the rings of the Streamed slots, the time stamps, a generator's pending pull and
     * the owed fills, and primes every receive ring with its latency again (as prepare() did).
     * Driver thread only (SessionElement::clear, inside Core::reset_session).
     */
    void clear();

    /**
     * @brief Whether every streamable receive ring can take one more inference result
     *
     * True if each streamable output's ring has room for that output's hop under the anchor hop
     * `anchor_hop` (SessionElement::output_hop_at; trivially true when no output is streamable):
     * a chunk's (its ThreadSafeStruct::m_anchor_hop), or the smallest a call runs for the fill of
     * a dropped hop. Used by the collection (Core::collect_next) and the placement of the fills
     * (place_pending_fills) so that a result is only post-processed when it fits, and unread
     * output is never overwritten.
     *
     * @param anchor_hop The anchor hop of the result
     * @return True if the result can be placed without overflowing a ring
     */
    bool receive_rings_have_room(int64_t anchor_hop);

    /// Drops one hop: consumes it from every Streamed send ring and keeps its fill
    /// (m_dropped_hops; without one, the fill is silence). Driver thread only.
    void drop_hop();

    /**
     * @brief The anchor elements of the reference stream waiting for the next chunks, the next
     * window's first among them: ChunkDeadline's @f$A@f$
     *
     * The reference stream's own count, so that a slot the host feeds at another rate or on
     * another call moves nothing: an input reference's send ring (its first channel; every channel
     * of a slot moves by the same count), a generator's demand no chunk covers yet
     * (m_pending_pull_samples), each one figure. An input-driven stream whose reference is an
     * output has no ring of its own: the range its Streamed inputs' send rings allow
     * (inputs_anchor_range(), their first channels, held counts). No allocation, no lock: the
     * driver thread's, as ready_anchor_elements().
     *
     * @return The anchor elements, {0, 0} without a Streamed input
     */
    ElementRange waiting_anchor_elements() const;

    /// What a count of an input stands for (input_anchor_range()).
    enum class InputCount : uint8_t {
        Held,     ///< What its send ring holds: a floored position less whole windows
        Carried,  ///< What one call carries: the difference of two floored positions
    };

    /**
     * @brief `elements` of input `slot` as the anchor elements they allow, at the smallest legal
     * anchor hop
     *
     * In the latency's model of the host (every Streamed input at the call's position, each
     * count the floor of that position's: docs/sphinx/latency.rst), a count shows the position
     * up to ChunkDeadline::unseen_through() short: @f$x = @f$ elements * anchor hop / the slot's
     * hop at it (SessionElement::input_hop_at), and the position @f$[x, x + u]@f$ for a held
     * count, @f$[x - u, x + u]@f$ for a carried one. @f$u = 0@f$ where the lattice's positions
     * are whole elements of the slot. Nothing for a slot without a ring.
     */
    std::optional<ElementRange> input_anchor_range(size_t slot,
                                                   double elements,
                                                   InputCount count) const noexcept;

    /**
     * @brief The anchor elements every Streamed input's `elements_of(slot)` allows: the reading of
     * a reference stream that is an output (waiting_anchor_elements(), InferenceManager::
     * reference_block_of_call())
     *
     * Each slot's range (input_anchor_range()), intersected over the slots: an input that moves
     * with the anchor pins it. Where they do not meet, the host has fed some slot ahead of or
     * behind the call's position, outside the latency's model: every position any of them allows
     * (the least of their least, the most of their most), whose earliest is no later than any
     * one slot's reading. {0, 0} without a Streamed input. `elements_of` is called for a slot
     * with a ring only.
     */
    template <typename ElementsOf>
    ElementRange inputs_anchor_range(ElementsOf elements_of, InputCount count) const {
        bool any = false;
        ElementRange common;
        ElementRange every;
        for (size_t slot = 0; slot < m_session.num_inputs(); ++slot) {
            if (m_session.input_hop(slot) == 0) { continue; }
            const std::optional<ElementRange> range =
                input_anchor_range(slot, static_cast<double>(elements_of(slot)), count);
            if (!range.has_value()) { continue; }
            if (!any) {
                common = *range;
                every = *range;
                any = true;
                continue;
            }
            common.m_least = std::max(common.m_least, range->m_least);
            common.m_most = std::min(common.m_most, range->m_most);
            every.m_least = std::min(every.m_least, range->m_least);
            every.m_most = std::max(every.m_most, range->m_most);
        }
        const ElementRange& read = common.m_least <= common.m_most ? common : every;
        return ElementRange{.m_least = std::max(read.m_least, 0.0),
                            .m_most = std::max(read.m_most, 0.0)};
    }

    /// Whether every Streamed send ring holds one hop of its slot (SessionElement::input_hop) in
    /// every channel: the per-hop rule where the calls run one anchor hop, and what a drop
    /// consumes (drop_hop). Driver thread only.
    bool inputs_ready() const;

    /**
     * @brief The anchor elements every Streamed send ring holds for the next chunks
     *
     * Of each Streamed input slot, the elements of its emptiest channel in anchor elements
     * (SessionElement::input_anchor_elements); the fewest over the slots. A slot that keeps its
     * own hop (which only a session whose calls run one anchor hop has) holds as many as it may
     * (INT64_MAX) once it holds its hop, else none. Driver thread only.
     *
     * @return The anchor elements, at most INT64_MAX
     */
    int64_t ready_anchor_elements() const;

    /**
     * @brief The anchor hop of the call's next chunk (D22), 0 when the call forms none
     *
     * The largest legal window the stream's ready anchor elements allow (m_call_hops,
     * capi::CallAnchorHops::next_hop): an input-driven stream's over what its send rings hold
     * (ready_anchor_elements(); inputs_ready() where only one anchor hop is legal, the per-hop rule
     * exactly), a generator's over the demand no chunk covers yet (m_pending_pull_samples). Core::
     * new_data_submitted forms one chunk per answer until it is 0. No allocation, no lock: the
     * driver thread's.
     */
    int64_t next_anchor_hop() const;

    /**
     * @brief Owes the receive rings one hop of fill per dropped hop, in stream order
     *
     * A hop the submission dropped (no slot was free: every slot holds a chunk not yet
     * collected) produces one hop of fill on every streamable output at its own stream
     * position, behind every chunk claimed before it: counted on the youngest chunk not yet
     * collected (SessionElement::ThreadSafeStruct::m_fills_after), which Core::post_process
     * moves to m_pending_fills behind its own output. With no such chunk (after a wait-free reset
     * the slots in flight are stale), the fill is due at once. Driver thread only.
     *
     * @param hops The hops dropped
     */
    void owe_fills(size_t hops);

    /**
     * @brief Places the fills owed ahead of every chunk not yet collected
     *
     * One hop of fill on every streamable output per owed hop (DroppedHops::place, or zeros),
     * while every receive ring has room for one; the collection calls it before it places the
     * next chunk. Driver thread only.
     *
     * @return True when nothing is owed any more, false when a ring is full
     */
    bool place_pending_fills();

    /**
     * @brief The ring of a Streamed input or output slot
     *
     * The ring lives in the slot's stream port, in the handler's port vector the processor
     * runner holds (one container, one index space); prepare() sizes it in place. Only a
     * Streamed slot has one: the caller checks that the slot streams (its hop is above 0)
     * before it asks.
     *
     * @param slot The slot, the tensor's position in its side of the model config
     */
    RingBuffer& send_ring(size_t slot) const noexcept;
    RingBuffer& receive_ring(size_t slot) const noexcept;

    /// The Hard half of the contract of the prepare: the host blocks, the budget, the driver
    /// ratio, the execution, the driver wait and the variant state the stream reads.
    const capi::HardContract& m_contract;

    /// The anchor hops the calls of the stream run (D22, capi::call_anchor_hops of the session's
    /// form under m_contract): each call forms the largest legal windows its anchor elements allow
    /// (capi::CallAnchorHops::next_hop, Core::new_data_submitted), the smallest a hop that is
    /// dropped and filled (drop_hop, place_pending_fills), the largest the one the chunks are
    /// built for (SessionElement::prepare); the warm-up times the largest, and where they vary the
    /// smallest and the middle too (D34, Core::warm_up_plan). Set by prepare(); read on the driver
    /// thread.
    capi::CallAnchorHops m_call_hops;

    /// The inference time the next prepare() sizes the stream for at each window, in ms
    /// (LatencyCalculator's T): the contract's explicit budget for every window from the
    /// construction on; a 3.x handler sets it before each prepare (one clock step for its warm-up
    /// pass under a MEASURED budget, then the estimate covering every plan's, D34:
    /// TimeEstimate::covering; where the calls run one window its one figure, the slowest plan's).
    /// Its peak is the figure a record names. The contract keeps what the user set. Control thread
    /// only, while no chunk of the session exists.
    TimeEstimate m_budget;
    /// The wait strategy of the pool when the session was created, the one m_pickup_margin_ms was
    /// taken for (Core::create_session, scheduler::InferenceThread::worst_pickup): the core's, or
    /// the creating context's for the core's first user. Recorded for every Hard stream, an inline
    /// one too, whose margin is 0 whatever the strategy; the margins of the two strategies are
    /// equal on most platforms, so this is what tells them apart. Control thread only, as
    /// m_budget.
    anira_wait_strategy m_pickup_wait = ANIRA_WAIT_SPIN_BACKOFF;
    /// The pickup margin prepare() sizes the stream for beside m_budget, in ms
    /// (Core::create_session): for a session whose inferences the inference threads run (worker,
    /// a stateful one included, and hybrid; capi::uses_inference_threads) the longest an idle
    /// inference thread takes to pick up a job or a ticket under the pool's wait strategy
    /// (m_pickup_wait, scheduler::InferenceThread::worst_pickup), the same where the host lends the
    /// pool its threads; 0 for an inline session. A delay of a job's start, not part of its
    /// inference time: the latency counts it once per call (LatencyCalculator's pickup, beside its
    /// T, m_budget), since an inference thread that picks up from idle starts its job the margin
    /// late and one that is busy starts its next at once, and it moves no real-time verdict of the
    /// stream and no feasibility. Control thread only, as m_budget.
    double m_pickup_margin_ms = 0.0;

    /// The rule of when the driver thread will collect each chunk of the stream, counted from the
    /// start of the call that forms it (ChunkDeadline, D15): derived by prepare() from the latency
    /// the receive rings are primed with and the contract's grid, read on the driver thread when a
    /// call forms a chunk for the inference threads (Core::new_data_submitted), which stamps the
    /// chunk's deadline (ThreadSafeStruct::m_deadline_after_call).
    ChunkDeadline m_deadline_rule;

    unsigned long m_current_queue = 0;         ///< The time stamp of the next submitted chunk
    std::vector<unsigned long> m_time_stamps;  ///< Vector of timestamps for performance monitoring
    size_t m_pending_pull_samples = 0;  ///< Generator sessions only (!m_input_driven): samples of
                                        ///< the reference output the driver thread has demanded
                                        ///< that no submitted inference covers yet. Plain field,
                                        ///< written and read only on the session's driver thread
                                        ///< (like m_time_stamps).
    size_t m_pending_fills = 0;  ///< Hops of fill the receive rings owe behind the last chunk
                                 ///< collected and ahead of every later one (owe_fills,
                                 ///< place_pending_fills). Driver thread only; a reset clears
                                 ///< it.
    DroppedHops* m_dropped_hops = nullptr;  ///< What fills a dropped hop: the manager of the
                                            ///< session, set by its prepare and cleared before it
                                            ///< releases the session; nullptr: silence

    /// The chunks one call of a session on the driver thread formed, in the order it formed them:
    /// what the batch runner runs behind the call's formation loop (Core::run_batch). One entry per
    /// struct of the pool, made by prepare (a call forms one chunk per free struct at most), so a
    /// call writes it without allocating; empty for a session on the inference threads. Driver
    /// thread only, inside one call; the entries do not own.
    std::vector<SessionElement::ThreadSafeStruct*> m_batch;

    /// The claim sequence of the next chunk a session on the driver thread forms
    /// (CompletionWord::form_unclaimed): one more per chunk, wrapping, so that a hybrid ticket
    /// names its chunk's formation and finds nothing to claim once its struct holds another
    /// (CompletionWord::claim_for_pool). Driver thread only (Core::pre_process).
    uint32_t m_claim_sequence = 0;

    // Written by InferenceManager::set_non_realtime() -- typically from a control/UI
    // thread, e.g. a host toggling offline bounce/render mode -- and read on the
    // driver thread inside Core::collect_next(). A plain bool would be a
    // data race between those two threads, so this needs real synchronization.
    std::atomic<bool> m_is_non_real_time{false};  ///< True forces every collection to
                                                  ///< block until each pending inference
                                                  ///< completes, ignoring the driver ratio
                                                  ///< and any deadline, trading real-time
                                                  ///< safety for complete, deterministic
                                                  ///< output (see Core::collect_next).

    std::vector<unsigned int> m_latency;  ///< Calculated latency values for each output tensor in
                                          ///< samples, index-aligned with the output tensor list;
                                          ///< 0 for non-streamable outputs
    LatencyCalculator::Rational m_block_hops;  ///< The host block in hops, rho = host_block_max / R
                                               ///< (LatencyCalculator::get_block_hops), set by
                                               ///< prepare(): what a host block may carry on a
                                               ///< Streamed slot (LatencyCalculator::
                                               ///< block_samples)
    bool m_input_driven = true;  ///< True if any input tensor is streamable: inference is
                                 ///< triggered by arriving input samples. False for a generator
                                 ///< (no streamable input), whose inference is triggered by
                                 ///< output demand (see m_pending_pull_samples).
    std::vector<size_t> m_send_buffer_size;     ///< Calculated send ring sizes (for testing access)
    std::vector<size_t> m_receive_buffer_size;  ///< Calculated receive ring sizes (for testing
                                                ///< access)

    // --- Stateful in-order dispatch ---
    // For stateful models, only ONE of this session's tasks may be in the global
    // inference queue (and therefore running) at a time. Prepared tasks wait here
    // in submission order and are released one at a time as each completes, which
    // guarantees in-order, mutually-exclusive execution without spinning. Other
    // sessions are unaffected and keep using the shared thread pool in parallel.
    //
    // Gate word layout: bit 0 = busy (a task of this session is queued or
    // running), bits 63..1 = dispatch epoch. The epoch tells the eras of the gate
    // apart, not its holders: force_reset_dispatch_chain() (quiescent contexts only)
    // opens a new epoch on a free gate, and release_dispatch() is an epoch-checked
    // CAS — so any release still carrying a pre-reset token is inert, whatever the
    // interleaving with the new era. A safety invariant, not a specific-scenario
    // patch: it holds for every release path (worker tail, stale skip, dispatch
    // failure, drain). Within one epoch every holder carries the same token: a
    // second release by a holder that released already would free the gate under
    // the holder that acquired since. So each holder releases exactly once (a job's
    // last resort is guarded by the flag of its done signal), and the token protects
    // nothing beyond the epoch.
    static constexpr uint64_t k_dispatch_busy = 1;
    // The wait-free reset()/dispatch guarantees assume these 64-bit atomics are
    // implemented lock-free; a target where they are not would silently reintroduce
    // locks into [[clang::nonblocking]] paths — fail the build loudly instead.
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "anira's wait-free reset/dispatch requires lock-free 64-bit atomics");
    std::atomic<uint64_t> m_stateful_dispatch_gate{0};  ///< {epoch, busy} dispatch gate; busy while
                                                        ///< a stateful task of this session is
                                                        ///< queued or running
    // Built with no blocks and reserved at prepare for the struct pool
    // (reserve_pending_dispatch) — a pending entry is always a distinct
    // ThreadSafeStruct, so the depth is at most the pool's size — and fed exclusively
    // through m_dispatch_producer_token, so enqueues never allocate: neither on the
    // audio thread (real-time safety) nor, on WebAssembly, from a non-main WASM
    // instance (which must not touch the shared allocator).
    moodycamel::ConcurrentQueue<std::shared_ptr<SessionElement::ThreadSafeStruct>>
        m_dispatch_pending;  ///< Prepared-but-not-yet-dispatched stateful
                             ///< tasks, in submission order
    // Same single-producer discipline as SessionElement::m_producer_token: only the
    // session's driver thread enqueues pending dispatches.
    moodycamel::ProducerToken m_dispatch_producer_token;  ///< Explicit producer for
                                                          ///< m_dispatch_pending

    /** @brief Queue a prepared stateful task awaiting dispatch (called in submission order on the
     * session's driver thread; allocation-free). If the pending queue rejects the task — which
     * the reservation for the struct pool makes unreachable — it is completed with zeroed output
     * instead. */
    void enqueue_pending_dispatch(
        std::shared_ptr<SessionElement::ThreadSafeStruct> thread_safe_struct);
    /** @brief prepare's step for a gated session, after force_reset_dispatch_chain(): gives
     * m_dispatch_producer_token the blocks for every struct of the pool at once (one allocating
     * enqueue_bulk of placeholders, QueueCapacity.h), then takes the placeholders back. Holds
     * the gate meanwhile: the gate holder is the pending queue's only consumer, so nobody else
     * pops a placeholder (an empty struct pointer) or reuses a block before the ring holds
     * them all. Blocking (would wait out a gate holder in 50us steps) and allocating —
     * control thread only.
     * @param num_chunks The chunks of the pool the session builds behind this call
     * @throws std::bad_alloc when the blocks cannot be allocated */
    void reserve_pending_dispatch(size_t num_chunks) ANIRA_BLOCKING;
    /** @brief Claim the next stateful task to dispatch, or nullptr if one is already in flight or
     * none are pending. Pending entries whose dispatch generation is stale (a wait-free reset
     * bumped SessionElement::m_generation after they were prepared) are returned straight to the
     * free pool and skipped: they were never handed to a worker, so the gate-holder owns them
     * exclusively. The returned struct carries the gate token in m_dispatch_epoch, which the
     * holder must pass back to release_dispatch(). */
    std::shared_ptr<SessionElement::ThreadSafeStruct> try_acquire_next_dispatch();
    /** @brief Mark the in-flight stateful task finished, allowing the next to be dispatched.
     * Epoch-checked: a token from before a force_reset_dispatch_chain() fails silently. While
     * the session runs, the caller owes the pending queue a look behind this call (a call of
     * try_acquire_next_dispatch(), repeated until a task is dispatched or none is pending):
     * the invariant is spelled out there, with the releases that owe none. */
    void release_dispatch(uint64_t token);
    /** @brief Wait-free reset kick for the stateful dispatch chain (driver thread only, called
     * right after the generation bump): if no task is in flight, acquires the gate, returns every
     * pending entry to the free pool (all are stale — same driver thread, so nothing fresh can
     * have been prepared since the bump) and releases. Never enqueues, so the reset path stays
     * free of queue/semaphore/logging syscalls. If a task is in flight, does nothing: the worker
     * filters the stale prefix at its next task boundary. */
    void discard_pending_dispatches();
    /** @brief Quiescent-only (a drain has run; no task of this session is queued or running,
     * and nothing holds the gate: the drain counts every job from before its enqueue, so no
     * worker is left that it did not see): opens a new dispatch epoch on a free gate (so any
     * release carrying a pre-reset token is inert, whatever the interleaving), waiting out a
     * holder should there be one, then flushes the pending queue. Blocking (sleeps in 50us
     * steps while the gate is held) — called only from prepare(), never from a real-time
     * path. */
    void force_reset_dispatch_chain() ANIRA_BLOCKING;

    // What every ring of this session points at (anira_ring::owner), set by prepare(): the
    // session's latch (SessionElement::m_rt), and the name of the processor a 3.x handler's chain
    // is running on the driver thread.
    RingOwner m_ring_owner;

#if defined(_WIN32)
    /// Windows: the timer a driver_wait ANIRA_WAIT_SPIN_BACKOFF wait of this session sleeps on
    /// (Core::wait_for_chunk makes it the waiting thread's for the wait,
    /// src/utils/HighResolutionTimer.h), so that its sleeps end close to their time instead of
    /// on the system's 15.6 ms tick. Made with the stream, off every call path: the driver
    /// thread is the host's, which anira cannot give a timer at its start. One waiter per
    /// session at a time, by contract: the driver entries exclude each other, the warm-up pass
    /// runs inside the prepare, and an add warms up on a build session of its own, with its own
    /// timer.
    detail::HighResolutionTimer m_driver_timer;
#endif

private:
    /// The session the stream is part of: its form, its chunk pool, its latch, its generation.
    SessionElement& m_session;

    /**
     * @brief Whether any input tensor is streamable
     *
     * @return True if at least one input has a non-zero preprocess_input_size
     */
    bool has_streamable_input() const;

    /**
     * @brief ChunkDeadline's lead @f$\Lambda^+@f$, from what prepare() primed the receive rings
     * with
     *
     * Of each Streamed output, the zeros its ring is primed with (its latency less the model's
     * own) plus one sample, over its samples per anchor element at the smallest legal anchor hop:
     * the anchor elements past a window's first one at which a call pops that window's first
     * sample; the least over the outputs. A session without a Streamed output (a sink) has no ring
     * to pop: its latency in anchor elements plus one, as the slots are sized.
     *
     * @param calculator The latency of this prepare
     */
    double deadline_lead(const LatencyCalculator& calculator) const;
};

}  // namespace anira

#endif  // ANIRA_HARDSTREAM_H
