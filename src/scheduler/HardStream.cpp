#include "HardStream.h"

#include <anira/abi/enums.h>
#include <concurrentqueue.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../capi/handles.h"
#include "../capi/port.h"
#include "../capi/processor.h"
#include "../capi/validate.h"
#include "../utils/Logger.h"
#include "../utils/RingBuffer.h"
#include "../utils/RtLatch.h"
#include "ChunkDeadline.h"
#include "LatencyCalculator.h"
#include "QueueCapacity.h"
#include "SessionElement.h"

namespace anira {

HardStream::HardStream(SessionElement& session, const capi::HardContract& contract)
    : m_contract(contract)
    , m_budget(TimeEstimate::flat(contract.m_budget_ms))
    // No blocks: a gated session's prepare reserves them for its struct pool through the
    // token (reserve_pending_dispatch), so enqueue_pending_dispatch() never allocates.
    , m_dispatch_pending(0)
    , m_dispatch_producer_token(m_dispatch_pending)
    , m_session(session) {
#if defined(_WIN32)
    // Without a high-resolution timer (Windows before 10 1803 refuses the flag) the driver
    // thread's spin waits sleep on the system timer's tick: said once per session, at its
    // creation, so that the fallback is seen.
    if (!m_driver_timer.is_high_resolution()) {
        ANIRA_LOG_WARNING(log_group::k_scheduler,
                          "session %d: Windows gave no high-resolution waitable timer (before "
                          "Windows 10 1803, or out of kernel resources); the driver thread's "
                          "ANIRA_WAIT_SPIN_BACKOFF waits sleep on the system timer's tick "
                          "(15.6 ms)",
                          session.m_session_id);
    }
#endif
}

// A slot with a hop has a stream port: anira_handler_create and anira_handler_prepare refuse a
// derivation where it has not (capi::stream_port_refusal).
RingBuffer& HardStream::send_ring(size_t slot) const noexcept {
    const capi::StreamPort* port = capi::stream_port(m_session.m_processor.input_ports(), slot);
    assert(port != nullptr && "the ring of an input slot without a stream port");
    return port->m_ring;
}

RingBuffer& HardStream::receive_ring(size_t slot) const noexcept {
    const capi::StreamPort* port = capi::stream_port(m_session.m_processor.output_ports(), slot);
    assert(port != nullptr && "the ring of an output slot without a stream port");
    return port->m_ring;
}

void HardStream::clear() {
    // The driver thread's own state of the stream: the rings of the Streamed slots, the
    // timestamp bookkeeping, a generator's pending pull and the owed fills. The free chunks are
    // the session's to reset (SessionElement::clear).
    const SessionElement& session = m_session;
    for (size_t i = 0; i < session.num_inputs(); ++i) {
        if (session.input_hop(i) > 0) { send_ring(i).clear_with_positions(); }
    }
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) > 0) { receive_ring(i).clear_with_positions(); }
    }
    m_time_stamps.clear();
    m_current_queue = 0;
    m_pending_pull_samples = 0;
    m_pending_fills = 0;

    // Re-seed the latency zero-padding (matches prepare()'s seed). Only a streamable
    // output has a ring to seed.
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) > 0 && m_latency[i] > 0) {
            for (size_t j = 0; j < session.output_channels(i); ++j) {
                receive_ring(i).push_zeros(j, m_latency[i] - session.output_model_latency(i));
            }
        }
    }
}

void HardStream::enqueue_pending_dispatch(
    std::shared_ptr<SessionElement::ThreadSafeStruct> thread_safe_struct) {
    // Single producer (the audio thread for this session), so insertion order
    // equals submission order. The explicit token plus the capacity reserved at
    // prepare (reserve_pending_dispatch) keep this allocation-free; try_enqueue leaves
    // the argument untouched when it fails, so the fallback below may still use it.
    if (!m_dispatch_pending.try_enqueue(m_dispatch_producer_token, std::move(thread_safe_struct))) {
        // Unreachable while the reservation holds: pending entries are distinct
        // ThreadSafeStructs, and the queue's one consumer at a time (the gate holder) cannot
        // fall behind a lap of the ring without the entries it would let through. Handled like
        // any other queue-full drop: a dropped hop, ANIRA_ERROR_CAPACITY in rt_error.
        static_cast<void>(m_session.m_rt->record_drop());
        ANIRA_LOG_RT_ERROR_ONCE(RtSite::PendingDispatchDropped,
                                log_group::k_scheduler,
                                "Could not enqueue pending stateful dispatch! Dropping the "
                                "inference and zero-filling its output.");
        m_session.complete_with_zeros(thread_safe_struct);
    }
}

std::shared_ptr<SessionElement::ThreadSafeStruct> HardStream::try_acquire_next_dispatch() {
    // Only one task may be dispatched at a time. Whoever flips the busy bit from
    // 0 to 1 (same epoch) owns the right to release the next pending task.
    //
    // The driver thread enqueues a chunk and then calls this function; the gate's holder
    // releases the gate and then looks at the queue once more (below). Each side writes one
    // word and then reads the other's, which is the store-buffering pattern: without a full
    // barrier between its write and its read, both may read the old value, the enqueuer "busy"
    // and the holder "empty", and the chunk stays parked behind a free gate until the driver
    // thread's next call. One sequentially consistent fence per side, between that side's write
    // and its read, rules it out: of the two fences one comes first, and the read behind the
    // later one observes the write ahead of the earlier one. The queue's own stores and loads
    // are moodycamel's (release and relaxed), so the fences are explicit. This one stands
    // behind any enqueue of the calling thread and ahead of its read of the gate.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    uint64_t gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    if ((gate & k_dispatch_busy) != 0 ||
        !m_stateful_dispatch_gate.compare_exchange_strong(gate,
                                                          gate | k_dispatch_busy,
                                                          std::memory_order_acq_rel,
                                                          std::memory_order_relaxed)) {
        return nullptr;
    }
    const uint64_t token = gate | k_dispatch_busy;
    while (true) {
        std::shared_ptr<SessionElement::ThreadSafeStruct> next;
        if (m_dispatch_pending.try_dequeue(next)) {
            if (next->m_dispatch_generation !=
                m_session.m_generation.load(std::memory_order_seq_cst)) {
                // Stale entry (a wait-free reset bumped the generation after it was
                // prepared). It was never handed to a worker, so the gate-holder owns
                // it exclusively: return it to the free pool and keep filtering. Only
                // m_free is written — m_time_stamp stays audio-thread-owned, and the
                // retained stale stamp is harmless (pre_process overwrites it at
                // reuse; the generation guard rejects any lookup in between). A
                // filter racing a second bump may treat an about-to-be-stale entry
                // as fresh and dispatch it — benign: the worker's dequeue-time stale
                // check and the collection's generation guard catch it, at the
                // cost of one wasted dispatch. Do not "fix" this into a stronger
                // invariant.
                // No inference thread gets the entry: its count on its plan slot goes back
                // first, while the chunk is still the gate-holder's.
                next->leave_slot();
                next->m_free.store(true, std::memory_order_release);
                continue;
            }
            next->m_dispatch_epoch = token;
            return next;  // keep busy; the task is now in flight
        }
        // Nothing pending: release ownership. Re-check to avoid a lost task that
        // was enqueued between the failed dequeue and the release. The fence between the
        // release and the re-check is the holder's half of the pair described above.
        //
        // The invariant, for every site that frees the gate (release_dispatch) while the
        // session runs: the same thread then passes a sequentially consistent fence and looks
        // at the pending queue, and takes the gate again when the queue is not empty and the
        // gate still free. Here that is the code below. Everywhere else it is a call of this
        // function behind the release, whose first fence, acquire and dequeue are that look,
        // repeated until a chunk is in the inference queue (the gate stays busy with it) or
        // this function returns none: the end of a job and a dispatch the inference queue
        // refused (InferenceThread::dispatch_next_pending), the same refusal on the driver
        // thread (Core::try_dispatch_stateful), the last resort of a job that threw
        // (InferenceThread::process_job) and a drain that could not set aside or requeue
        // another session's job (Core::drop_taken_job). A release without the look leaves the
        // chunks behind it parked until the driver thread's next call. The releases that need
        // none: the driver thread's discard_pending_dispatches, which emptied the queue while
        // it held the gate and is the queue's one producer; reserve_pending_dispatch, at a
        // prepare; and every release for a session that does not run (found uninitialised by
        // a job, by its last resort or by another session's drain, or drained itself), whose
        // parked chunks its prepare flushes or its release drops.
        release_dispatch(token);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (m_dispatch_pending.size_approx() == 0) { return nullptr; }
        gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
        if ((gate & k_dispatch_busy) != 0 || (gate | k_dispatch_busy) != token ||
            !m_stateful_dispatch_gate.compare_exchange_strong(gate,
                                                              token,
                                                              std::memory_order_acq_rel,
                                                              std::memory_order_relaxed)) {
            return nullptr;  // re-acquired by another holder (it will handle dispatch)
                             // or the chain was force-reset (new epoch)
        }
    }
}

void HardStream::release_dispatch(uint64_t token) {
    // Epoch-checked release: only a holder of the CURRENT epoch's busy gate may
    // free it. A laggard worker finishing (or skipping) a task from before a
    // force_reset_dispatch_chain() carries a stale token, fails the CAS silently,
    // and cannot stomp a newer era's in-flight dispatch.
    uint64_t expected = token;
    m_stateful_dispatch_gate.compare_exchange_strong(expected,
                                                     token & ~k_dispatch_busy,
                                                     std::memory_order_acq_rel,
                                                     std::memory_order_relaxed);
}

void HardStream::discard_pending_dispatches() {
    // Reset kick, driver thread only, immediately after the generation bump: every
    // pending entry was prepared before the bump (same thread), so all are stale.
    // Free them all without dispatching anything — this keeps the reset path free
    // of queue/semaphore/logging syscalls. If the gate is busy, an in-flight task
    // owns the chain; its worker filters the stale prefix at the next task
    // boundary (try_acquire_next_dispatch generation filter).
    uint64_t gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    if ((gate & k_dispatch_busy) != 0 ||
        !m_stateful_dispatch_gate.compare_exchange_strong(gate,
                                                          gate | k_dispatch_busy,
                                                          std::memory_order_acq_rel,
                                                          std::memory_order_relaxed)) {
        return;
    }
    const uint64_t token = gate | k_dispatch_busy;
    std::shared_ptr<SessionElement::ThreadSafeStruct> pending;
    while (m_dispatch_pending.try_dequeue(pending)) {
        // Never handed to a worker while we hold the gate — the direct-free is
        // exclusive. Only m_free is written (see the filter above for why), behind the
        // chunk's count on its plan slot, which goes back with it.
        pending->leave_slot();
        pending->m_free.store(true, std::memory_order_release);
    }
    release_dispatch(token);
}

void HardStream::force_reset_dispatch_chain() {
    // Quiescent contexts only (Core::drain_inference_queue has run): no task of
    // this session is queued or running, its driver thread is in no call, and nothing holds
    // the gate. A job counts on the session from before its enqueue until its thread is done
    // with it (m_active_inferences), an inference thread touches the gate only inside such a
    // job, and the drain returns at a count of zero: the laggard worker this function was
    // written for, one the drain did not see, which woke later and held the gate while it
    // filtered the pending queue, no longer exists. The epoch is still bumped with a CAS that
    // only succeeds on a free gate, waiting out a holder, and never with a store: a store
    // would erase a live holder's busy bit if there ever were one again (a later dispatch
    // would acquire the "freed" gate while that holder still believes it owns it — two
    // holders, mutual exclusion broken), and the loop costs nothing while there is none.
    uint64_t gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    while ((gate & k_dispatch_busy) != 0 ||
           !m_stateful_dispatch_gate.compare_exchange_weak(gate,
                                                           ((gate >> 1U) + 1U) << 1U,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    }
    // Epoch bumped first: a release that still carried a token of the old epoch would be
    // inert from here. Flush whatever remains — the entries reference structs the caller is
    // about to rebuild or wipe. No inference thread gets them: each gives its count on its
    // plan slot back, since the slots outlive the structs.
    std::shared_ptr<SessionElement::ThreadSafeStruct> drained;
    while (m_dispatch_pending.try_dequeue(drained)) {
        if (drained != nullptr) { drained->leave_slot(); }
    }
}

void HardStream::reserve_pending_dispatch(size_t num_chunks) {
    // The gate, busy under the current epoch, for the whole reservation: only a holder
    // dequeues. Nothing else holds it at a prepare (see force_reset_dispatch_chain); the loop
    // takes it as that function does.
    uint64_t gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    while ((gate & k_dispatch_busy) != 0 ||
           !m_stateful_dispatch_gate.compare_exchange_weak(gate,
                                                           gate | k_dispatch_busy,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        gate = m_stateful_dispatch_gate.load(std::memory_order_acquire);
    }
    const uint64_t token = gate | k_dispatch_busy;
    bool reserved = false;
    try {
        reserved = detail::reserve_capacity(
            m_dispatch_pending,
            m_dispatch_producer_token,
            detail::reservation_size<decltype(m_dispatch_pending)>(num_chunks),
            std::shared_ptr<SessionElement::ThreadSafeStruct>{});
    } catch (...) {
        release_dispatch(token);
        throw;
    }
    std::shared_ptr<SessionElement::ThreadSafeStruct> placeholder;
    while (m_dispatch_pending.try_dequeue(placeholder)) {}
    release_dispatch(token);
    if (!reserved) { throw std::bad_alloc(); }
}

size_t HardStream::prepare(const CustomLatencies& custom_latencies, const RingDtypes& ring_dtypes) {
    const SessionElement& session = m_session;
    const std::vector<long>& custom_latency = custom_latencies.m_outputs;
    // Latency and inference-slot count in closed form (see LatencyCalculator): the
    // buffer-adaptation delay of Rath & Geier, the inference-queue term and, over a block
    // range, the worst case over every block of its grid (LatencyCalculator::block_grid) and every
    // sequence of them. Host blocks that cannot size the session throw here, before any session
    // state is touched.
    LatencyCalculator const latency_calculator(session.m_derived,
                                               m_contract,
                                               session.m_num_instances,
                                               m_budget,
                                               m_pickup_margin_ms);
    m_block_hops = latency_calculator.get_block_hops();
    m_call_hops = capi::call_anchor_hops(session.m_derived, m_contract);
    m_input_driven = has_streamable_input();
    m_latency = latency_calculator.get_synced_output_latencies();
    // Twice the steady-state bound: a wait-free reset() leaves every in-flight
    // inference in its struct until the worker publishes completion (see
    // Core::reclaim_stale_structs), while the fresh schedule already claims structs
    // of its own. One pool drains, one pool serves, so a single reset never drops a hop.
    const size_t num_chunks = 2 * latency_calculator.get_num_structs();

    // Add the internal model latency to the latency
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) > 0) { m_latency[i] += session.output_model_latency(i); }
    }

    // Overwrite with custom latency if provided. A custom value replaces the whole
    // latency, so it must still cover the model's internal latency: the receive
    // buffer is primed with (latency - internal_model_latency) zeros, and an
    // unsigned underflow there would prime it with ~4G samples.
    if (custom_latency.size() == session.num_outputs()) {
        for (size_t i = 0; i < custom_latency.size(); ++i) {
            if (custom_latency[i] < 0) { continue; }
            auto const internal_latency =
                static_cast<unsigned int>(session.output_model_latency(i));
            auto requested = static_cast<unsigned int>(custom_latency[i]);
            if (session.output_hop(i) > 0 && requested < internal_latency) {
                ANIRA_LOG_WARNING(log_group::k_scheduler,
                                  "Custom latency %u for tensor %zu is below the internal model "
                                  "latency %u; clamping.",
                                  requested,
                                  i,
                                  internal_latency);
                requested = internal_latency;
            }
            m_latency[i] = requested;
        }
    }

    // A non-streamable output has no stream and therefore no stream latency, whatever a
    // custom latency vector says: nothing downstream may assume m_latency[i] > 0 implies a
    // ring buffer.
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) == 0) { m_latency[i] = 0; }
    }

    // When the driver thread will collect a chunk (D15): from the latency the receive rings are
    // primed with, final from here on, and the contract's grid.
    m_deadline_rule =
        ChunkDeadline::of(session.m_derived, m_contract, deadline_lead(latency_calculator));

    // Send rings: one host block plus the adaptation leftover (LatencyCalculator).
    // Receive rings: every inference slot's result plus the latency priming, a result at the
    // largest window a call runs.
    m_send_buffer_size = latency_calculator.get_send_buffer_sizes();
    m_receive_buffer_size.clear();
    m_receive_buffer_size.reserve(session.num_outputs());
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        size_t const postprocess_output_size = session.output_hop_at(i, m_call_hops.m_largest);
        m_receive_buffer_size.push_back(
            postprocess_output_size > 0 ? num_chunks * postprocess_output_size + m_latency[i] : 0);
    }

    // Every ring lives in its slot's stream port (the handler's port vector) and is sized here,
    // in place: only a Streamed slot has one. Every ring stores the element type of its slot's ring
    // dtype (its spec's unless the contract names another one); the sizes above are element counts,
    // so they are the same whatever the type. A dtype the rings cannot store is a configuration
    // error, like an unresolvable reference stream.
    const auto ring_dtype = [](const std::vector<anira_dtype>& dtypes, size_t slot) {
        return slot < dtypes.size() ? dtypes[slot] : ANIRA_DTYPE_F32;
    };
    const auto refuse = [](const char* side, size_t slot, anira_dtype dtype) {
        std::array<char, 16> code{};
        (void)std::snprintf(code.data(), code.size(), "0x%x", static_cast<unsigned>(dtype));
        throw std::invalid_argument(std::string("HardStream::prepare: the ring dtype ") +
                                    code.data() + " of " + side + " " + std::to_string(slot) +
                                    " is not a scalar dtype the rings store (float32, float16, "
                                    "bfloat16, int8, uint8, bool8, int16, int32 or int64)");
    };
    // What the C ring accessors and the default processor bodies need of a ring besides its
    // storage: its hop, and the way back to this session's latch (abi/processor.h).
    m_ring_owner.m_rt = session.m_rt;
    for (size_t i = 0; i < session.num_inputs(); ++i) {
        if (m_send_buffer_size[i] == 0) { continue; }
        const anira_dtype dtype = ring_dtype(ring_dtypes.m_inputs, i);
        RingBuffer& ring = send_ring(i);
        if (!ring.initialize_with_positions(session.input_channels(i),
                                            m_send_buffer_size[i],
                                            dtype)) {
            refuse("input", i, dtype);
        }
        ring.set_owner(session.input_hop(i), &m_ring_owner);
    }
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (m_receive_buffer_size[i] == 0) { continue; }
        const anira_dtype dtype = ring_dtype(ring_dtypes.m_outputs, i);
        RingBuffer& ring = receive_ring(i);
        if (!ring.initialize_with_positions(session.output_channels(i),
                                            m_receive_buffer_size[i],
                                            dtype)) {
            refuse("output", i, dtype);
        }
        ring.set_owner(session.output_hop(i), &m_ring_owner);
        // The latency, primed with zeros of the ring's own element type.
        if (m_latency[i] == 0) { continue; }
        for (size_t j = 0; j < session.output_channels(i); ++j) {
            ring.push_zeros(j, m_latency[i] - session.output_model_latency(i));
        }
    }

    // The pending-dispatch chain must not survive the struct rebuild the session's prepare does
    // behind this call: a leftover entry would reference an orphaned struct and could be
    // dispatched into the rebuilt session. Also opens a new dispatch epoch: a gate token from
    // before the drain, should a release still carry one, is inert.
    force_reset_dispatch_chain();
    // A session with the dispatch gate parks its chunks in the pending queue until the gate lets
    // one go: room for every struct of the pool there, as the inference queue gets (Core::
    // reserve_inference_capacity).
    if (session.has_dispatch_gate()) { reserve_pending_dispatch(num_chunks); }

    // The batch runner's list of one call's chunks, one entry per struct (Core::run_batch).
    m_batch.assign(session.on_driver_thread() ? num_chunks : 0, nullptr);

    m_time_stamps.clear();
    m_time_stamps.reserve(num_chunks);
    m_pending_pull_samples = 0;
    return num_chunks;
}

bool HardStream::has_streamable_input() const {
    return std::ranges::any_of(m_session.m_derived.m_inputs,
                               [](const capi::DerivedSpec& spec) { return spec.m_hop > 0; });
}

double HardStream::deadline_lead(const LatencyCalculator& calculator) const {
    const SessionElement& session = m_session;
    const int64_t smallest = m_call_hops.m_smallest;
    double lead = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        const size_t hop = session.output_hop_at(i, smallest);
        if (session.output_hop(i) == 0 || hop == 0 || smallest <= 0) { continue; }
        // The zeros prepare() primed the ring with; a ring of no latency has none.
        const size_t zeros = m_latency[i] > 0 ? m_latency[i] - session.output_model_latency(i) : 0;
        const double per_element = static_cast<double>(hop) / static_cast<double>(smallest);
        lead = std::min(lead, (static_cast<double>(zeros) + 1.0) / per_element);
    }
    if (std::isinf(lead)) {
        // A sink: the latency the slots are sized for, in anchor elements.
        const capi::DerivedSpec* anchor = capi::anchor_spec(session.m_derived);
        const double anchor_hop = anchor != nullptr ? static_cast<double>(anchor->m_hop) : 0.0;
        lead = (calculator.get_latency_hops_over_sequences() * anchor_hop) + 1.0;
    }
    return lead;
}

ElementRange HardStream::waiting_anchor_elements() const {
    if (!m_input_driven) {
        return ElementRange::exactly(static_cast<double>(m_pending_pull_samples));
    }
    const SessionElement& session = m_session;
    // The reference stream is the anchor: its elements are anchor elements.
    if (session.reference_is_input()) {
        return ElementRange::exactly(
            static_cast<double>(send_ring(session.reference_slot()).available(0)));
    }
    // An output reference: what the Streamed inputs' rings allow.
    return inputs_in_anchor_elements([this](size_t slot) { return send_ring(slot).available(0); });
}

std::optional<ElementRange> HardStream::input_in_anchor_elements(size_t slot,
                                                                 double elements) const noexcept {
    const SessionElement& session = m_session;
    const int64_t smallest = m_call_hops.m_smallest;
    const size_t hop = session.input_hop_at(slot, smallest);
    if (session.input_hop(slot) == 0 || hop == 0 || smallest <= 0) { return std::nullopt; }
    // Anchor elements per element of the slot.
    const double per_element = static_cast<double>(smallest) / static_cast<double>(hop);
    const double anchor_elements = elements * per_element;
    // A whole number of the slot's elements per anchor element: the host passes the count
    // exactly. Else it rounds it, and the position lies within one of the slot's elements.
    const double unseen = hop % static_cast<size_t>(smallest) == 0 ? 0.0 : per_element;
    return ElementRange{.m_least = anchor_elements - unseen, .m_most = anchor_elements + unseen};
}

void HardStream::drop_hop() {
    if (m_dropped_hops != nullptr) {
        m_dropped_hops->drop();
        return;
    }
    const SessionElement& session = m_session;
    for (size_t i = 0; i < session.num_inputs(); ++i) {
        const size_t hop = session.input_hop(i);
        if (hop == 0) { continue; }
        for (size_t channel = 0; channel < session.input_channels(i); ++channel) {
            send_ring(i).discard(channel, hop);
        }
    }
}

bool HardStream::inputs_ready() const {
    const SessionElement& session = m_session;
    for (size_t slot = 0; slot < session.num_inputs(); ++slot) {
        const size_t hop = session.input_hop(slot);
        if (hop == 0) { continue; }
        for (size_t channel = 0; channel < session.input_channels(slot); ++channel) {
            if (send_ring(slot).available(channel) < hop) { return false; }
        }
    }
    return true;
}

int64_t HardStream::ready_anchor_elements() const {
    const SessionElement& session = m_session;
    int64_t ready = INT64_MAX;
    for (size_t slot = 0; slot < session.num_inputs(); ++slot) {
        const size_t hop = session.input_hop(slot);
        if (hop == 0) { continue; }
        size_t fewest = SIZE_MAX;
        for (size_t channel = 0; channel < session.input_channels(slot); ++channel) {
            fewest = std::min(fewest, send_ring(slot).available(channel));
        }
        const std::optional<int64_t> covered = session.input_anchor_elements(slot, fewest);
        if (!covered.has_value()) {
            // A hop of its own: one hop or nothing.
            if (fewest < hop) { return 0; }
            continue;
        }
        ready = std::min(ready, *covered);
    }
    return ready;
}

int64_t HardStream::next_anchor_hop() const {
    if (m_input_driven) {
        // One legal anchor hop: a chunk per full hop of every streamable input.
        if (!m_call_hops.varies()) { return inputs_ready() ? m_call_hops.m_smallest : 0; }
        return m_call_hops.next_hop(ready_anchor_elements());
    }
    // A generator: the demanded reference-output samples (the anchor's) no chunk covers yet.
    return m_call_hops.next_hop(static_cast<int64_t>(
        std::min<size_t>(m_pending_pull_samples, static_cast<size_t>(INT64_MAX))));
}

void HardStream::owe_fills(size_t hops) {
    // The youngest chunk not yet collected is the newest timestamp (pre_process inserts at the
    // front), held by a struct of the current generation: a reset clears the list and the new
    // stream numbers its chunks afresh, while a struct of the stream before it, still in flight
    // and not yet reclaimed, keeps its own stamp, which may be the same (reclaim_stale_structs
    // would drop fills credited to it).
    if (!m_time_stamps.empty()) {
        const uint64_t generation = m_session.m_generation.load(std::memory_order::relaxed);
        for (const auto& chunk : m_session.m_struct_pool) {
            if (!chunk->m_free.load(std::memory_order::relaxed) &&
                chunk->m_dispatch_generation == generation &&
                chunk->m_time_stamp == m_time_stamps.front()) {
                chunk->m_fills_after += hops;
                return;
            }
        }
    }
    m_pending_fills += hops;
    static_cast<void>(place_pending_fills());
}

bool HardStream::place_pending_fills() {
    const SessionElement& session = m_session;
    while (m_pending_fills > 0) {
        // A fill is one hop of the smallest anchor hop (drop_hop).
        if (!receive_rings_have_room(m_call_hops.m_smallest)) { return false; }
        if (m_dropped_hops != nullptr) {
            m_dropped_hops->place();
        } else {
            for (size_t i = 0; i < session.num_outputs(); ++i) {
                const size_t hop = session.output_hop(i);
                if (hop == 0) { continue; }
                for (size_t channel = 0; channel < session.output_channels(i); ++channel) {
                    receive_ring(i).push_zeros(channel, hop);
                }
            }
        }
        --m_pending_fills;
    }
    return true;
}

bool HardStream::receive_rings_have_room(int64_t anchor_hop) {
    const SessionElement& session = m_session;
    for (size_t i = 0; i < session.num_outputs(); ++i) {
        if (session.output_hop(i) == 0) { continue; }  // Non-streamable outputs have no ring
        size_t const hop = session.output_hop_at(i, anchor_hop);
        const RingBuffer& ring = receive_ring(i);
        if (ring.capacity() - ring.available(0) < hop) { return false; }
    }
    return true;
}

}  // namespace anira
