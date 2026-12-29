#include "InferenceManager.h"

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

#include "../capi/handles.h"
#include "../capi/processor.h"
#include "../engines/Adapters.h"
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "ChunkDeadline.h"
#include "Core.h"
#include "HardStream.h"
#include "InferenceThread.h"
#include "LatencyCalculator.h"
#include "SessionElement.h"
#include "TensorRun.h"
#include "Warmup.h"

namespace anira {

InferenceManager::InferenceManager(const anira_handler& handler,
                                   capi::ProcessorRunner& processor,
                                   const VariantBounds& bounds,
                                   const capi::Derived& derived,
                                   const capi::HardContract& hard,
                                   std::vector<engine::PlanRequest> requests,
                                   const anira_context_config& context_config,
                                   anira::RtLatch* rt_latch,
                                   std::atomic<uint32_t>* selection)
    : m_session(Core::create_session(&handler,
                                     processor,
                                     bounds,
                                     derived,
                                     &hard,
                                     std::move(requests),
                                     context_config,
                                     rt_latch,
                                     selection))
    , m_stream(m_session->hard_stream()) {}

InferenceManager::~InferenceManager() {
    m_stream.m_dropped_hops = nullptr;
    Core::release_session(m_session);
}

bool InferenceManager::set_plan(uint32_t plan) noexcept {
    return m_session->select_plan(plan);
}

uint32_t InferenceManager::get_plan() const noexcept {
    return m_session->m_current_plan.load(std::memory_order_relaxed);
}

bool InferenceManager::set_plan_if(uint32_t& expected, uint32_t plan) noexcept ANIRA_NONBLOCKING {
    return m_session->select_plan_if(expected, plan);
}

void InferenceManager::set_budget(const TimeEstimate& budget) noexcept {
    m_stream.m_budget = budget;
}

WarmupFigure InferenceManager::warm_up_plan(uint32_t plan) {
    return Core::warm_up_plan(m_session, plan);
}

void InferenceManager::prepare(const CustomLatencies& custom_latencies,
                               const RingDtypes& ring_dtypes) {
    m_last_missed = false;  // no block of the new stream has been processed
    m_reference_block = 0;  // no call of the new stream has carried the reference tensor
    m_reference_request = 0;
    m_ratio_waits = 0;

    Core::prepare_session(m_session, custom_latencies, ring_dtypes);

    const size_t num_outputs = m_session->num_outputs();
    m_missing_samples.clear();
    m_missing_samples.resize(num_outputs, 0);
    m_undeliverable_ahead.assign(num_outputs, 0);

    // What the copy path knows about every slot: a streamed slot has its ring's element type
    // and the config's channel count; a non-streamable slot has no ring and is not the copy
    // path's (m_streamed stays false: the stems leave its tensor alone).
    const size_t num_inputs = m_session->num_inputs();
    m_input_slots.assign(num_inputs, SlotCopy{});
    for (size_t i = 0; i < num_inputs; ++i) {
        if (m_session->input_hop(i) == 0) { continue; }
        m_input_slots[i].m_streamed = true;
        m_input_slots[i].m_channels = m_session->input_channels(i);
        m_input_slots[i].m_dtype = m_stream.send_ring(i).dtype();
        m_input_slots[i].m_element_size = m_stream.send_ring(i).element_size();
    }
    m_output_slots.assign(num_outputs, SlotCopy{});
    for (size_t i = 0; i < num_outputs; ++i) {
        if (m_session->output_hop(i) == 0) { continue; }
        m_output_slots[i].m_streamed = true;
        m_output_slots[i].m_channels = m_session->output_channels(i);
        m_output_slots[i].m_dtype = m_stream.receive_ring(i).dtype();
        m_output_slots[i].m_element_size = m_stream.receive_ring(i).element_size();
    }
    m_input_counts.assign(num_inputs, 0);
    m_output_counts.assign(num_outputs, 0);

    // The inputs of a pop: one empty tensor of the slot's dtype per input slot.
    m_empty_inputs.assign(num_inputs, anira_tensor{});
    for (size_t i = 0; i < num_inputs; ++i) {
        const std::array<int64_t, 2> shape{static_cast<int64_t>(m_input_slots[i].m_channels), 0};
        anira_tensor_init_host(&m_empty_inputs[i],
                               nullptr,
                               m_input_slots[i].m_dtype,
                               2,
                               shape.data());
    }

    // The HOLD_LAST storage: one block per streamed output channel, sized to the largest
    // block a call may request of that output, in bytes of the ring's element type,
    // allocated here and never on the driver thread. The other policies hold nothing.
    m_hold.assign(num_outputs, std::vector<unsigned char>{});
    m_hold_capacity.assign(num_outputs, 0);
    m_hold_len.assign(num_outputs, 0);
    if (m_on_miss == ANIRA_MISS_HOLD_LAST) {
        for (size_t i = 0; i < num_outputs; ++i) {
            if (!m_output_slots[i].m_streamed) { continue; }
            // One host block of host_block_max on the output's stream.
            const size_t capacity =
                LatencyCalculator::block_samples(m_stream.m_block_hops, m_session->output_hop(i));
            m_hold_capacity[i] = capacity;
            m_hold[i].assign(
                m_output_slots[i].m_channels * capacity * m_output_slots[i].m_element_size,
                0);
        }
    }

    // The fills of dropped hops (drop(), place()). A dropped hop's fill is placed behind every
    // chunk claimed before it, so it can wait for as long as those are late. It is on time only
    // while the host has not popped past it: a hop dropped in the call that pushed input up to
    // sample E starts at E - hop or earlier, its fill at E - hop + L of the output, and the host
    // has popped up to E (it pops what it pushes). A fill held for a hop more than
    // ceil(L / hop) + 1 hops older than the newest dropped one is therefore past the host
    // already, and under ZEROS, BYPASS, HOLD_LAST and CALLBACK alike a late fill is never
    // delivered as such (a miss stood in for it). The ring holds ceil(L / hop) + 2 hops of the
    // largest such count over the outputs, allocated here; when it is full the oldest fill goes
    // and its hop is placed as zeros.
    m_drop_capacity = 0;
    m_drop_head = 0;
    m_drop_held = 0;
    m_drop_clipped = 0;
    m_drop_store.assign(num_outputs, std::vector<unsigned char>{});
    m_drop_inputs.assign(num_inputs, std::vector<unsigned char>{});
    if (m_on_miss != ANIRA_MISS_ZEROS) {
        for (size_t i = 0; i < num_outputs; ++i) {
            if (!m_output_slots[i].m_streamed) { continue; }
            const size_t hop = m_session->output_hop(i);
            const size_t latency = m_stream.m_latency[i];
            m_drop_capacity = std::max(m_drop_capacity, ((latency + hop - 1) / hop) + 2);
        }
        for (size_t i = 0; i < num_outputs; ++i) {
            if (!m_output_slots[i].m_streamed) { continue; }
            m_drop_store[i].assign(m_drop_capacity * m_output_slots[i].m_channels *
                                       m_session->output_hop(i) * m_output_slots[i].m_element_size,
                                   0);
        }
        for (size_t i = 0; i < num_inputs; ++i) {
            if (!m_input_slots[i].m_streamed) { continue; }
            m_drop_inputs[i].assign(m_input_slots[i].m_channels * m_session->input_hop(i) *
                                        m_input_slots[i].m_element_size,
                                    0);
        }
    }
    // ANIRA_MISS_CALLBACK's arrays for a dropped hop: an empty tensor of the slot's dtype for
    // every slot; drop() points the Streamed ones at the hop.
    m_drop_input_tensors = m_empty_inputs;
    m_drop_output_tensors.assign(num_outputs, anira_tensor{});
    for (size_t i = 0; i < num_outputs; ++i) {
        const std::array<int64_t, 2> shape{static_cast<int64_t>(m_output_slots[i].m_channels), 0};
        anira_tensor_init_host(&m_drop_output_tensors[i],
                               nullptr,
                               m_output_slots[i].m_dtype,
                               2,
                               shape.data());
    }
    m_stream.m_dropped_hops = this;
}

unsigned char* InferenceManager::drop_store_at(size_t slot, size_t hop, size_t channel) noexcept {
    const size_t samples = m_session->output_hop(slot);
    return m_drop_store[slot].data() + (((hop * m_output_slots[slot].m_channels) + channel) *
                                        samples * m_output_slots[slot].m_element_size);
}

void InferenceManager::drop() {
    if (m_drop_capacity == 0) {  // ZEROS: the input goes, place() pushes zeros
        for (size_t i = 0; i < m_input_slots.size(); ++i) {
            if (!m_input_slots[i].m_streamed) { continue; }
            for (size_t channel = 0; channel < m_input_slots[i].m_channels; ++channel) {
                m_stream.send_ring(i).discard(channel, m_session->input_hop(i));
            }
        }
        return;
    }
    if (m_drop_held == m_drop_capacity) {
        // The oldest fill held is past the host (see prepare()): its hop is placed as zeros.
        m_drop_head = (m_drop_head + 1) % m_drop_capacity;
        --m_drop_held;
        ++m_drop_clipped;
    }
    // The hop of every Streamed input, out of the send rings: kept for BYPASS (the anchored
    // input's) and CALLBACK (every one's), discarded otherwise.
    for (size_t i = 0; i < m_input_slots.size(); ++i) {
        if (!m_input_slots[i].m_streamed) { continue; }
        const size_t hop = m_session->input_hop(i);
        const bool keep = m_on_miss == ANIRA_MISS_CALLBACK ||
                          (m_on_miss == ANIRA_MISS_BYPASS && m_session->reference_is_input() &&
                           i == m_session->reference_slot());
        for (size_t channel = 0; channel < m_input_slots[i].m_channels; ++channel) {
            if (keep) {
                m_stream.send_ring(i).pop_block(
                    channel,
                    m_drop_inputs[i].data() + (channel * hop * m_input_slots[i].m_element_size),
                    m_input_slots[i].m_dtype,
                    hop);
            } else {
                m_stream.send_ring(i).discard(channel, hop);
            }
        }
    }
    fill_dropped_hop((m_drop_head + m_drop_held) % m_drop_capacity);
    ++m_drop_held;
}

void InferenceManager::fill_dropped_hop(size_t hop) {
    const size_t num_outputs = m_output_slots.size();
    // CALLBACK: the host fills the hop of every Streamed output; zeros when it declines.
    if (m_on_miss == ANIRA_MISS_CALLBACK && m_drop_hook != nullptr) {
        for (size_t i = 0; i < m_input_slots.size(); ++i) {
            if (!m_input_slots[i].m_streamed) { continue; }
            const std::array<int64_t, 2> shape{static_cast<int64_t>(m_input_slots[i].m_channels),
                                               static_cast<int64_t>(m_session->input_hop(i))};
            anira_tensor_init_host(&m_drop_input_tensors[i],
                                   m_drop_inputs[i].data(),
                                   m_input_slots[i].m_dtype,
                                   2,
                                   shape.data());
        }
        for (size_t i = 0; i < num_outputs; ++i) {
            if (!m_output_slots[i].m_streamed) { continue; }
            const std::array<int64_t, 2> shape{static_cast<int64_t>(m_output_slots[i].m_channels),
                                               static_cast<int64_t>(m_session->output_hop(i))};
            anira_tensor_init_host(&m_drop_output_tensors[i],
                                   drop_store_at(i, hop, 0),
                                   m_output_slots[i].m_dtype,
                                   2,
                                   shape.data());
        }
        if (m_drop_hook(m_drop_hook_ctx,
                        m_drop_input_tensors.data(),
                        static_cast<uint32_t>(m_drop_input_tensors.size()),
                        m_drop_output_tensors.data(),
                        static_cast<uint32_t>(num_outputs))) {
            return;
        }
    }
    for (size_t i = 0; i < num_outputs; ++i) {
        if (!m_output_slots[i].m_streamed) { continue; }
        const SlotCopy& slot = m_output_slots[i];
        const size_t samples = m_session->output_hop(i);
        for (size_t channel = 0; channel < slot.m_channels; ++channel) {
            unsigned char* dst = drop_store_at(i, hop, channel);
            size_t copied = 0;
            if (m_on_miss == ANIRA_MISS_BYPASS && m_session->reference_is_input()) {
                // The dropped hop of the anchored input itself, the dry signal at its own
                // stream position (prepare refuses BYPASS without an anchored input of the
                // output's channel count); nothing converts, so another dtype is zeros.
                const size_t reference = m_session->reference_slot();
                const SlotCopy& source = m_input_slots[reference];
                const size_t in_hop = m_session->input_hop(reference);
                if (source.m_dtype == slot.m_dtype && channel < source.m_channels) {
                    copied = std::min(in_hop, samples);
                    tensor_run::copy_run(dst,
                                         1,
                                         m_drop_inputs[reference].data() +
                                             (channel * in_hop * source.m_element_size),
                                         1,
                                         copied,
                                         slot.m_element_size);
                }
            } else if (m_on_miss == ANIRA_MISS_HOLD_LAST) {
                // The head of the last block the output delivered, as a missed block repeats it.
                copied = std::min(samples, m_hold_len[i]);
                tensor_run::copy_run(
                    dst,
                    1,
                    m_hold[i].data() + (channel * m_hold_capacity[i] * slot.m_element_size),
                    1,
                    copied,
                    slot.m_element_size);
            }
            tensor_run::zero_run(dst + (copied * slot.m_element_size),
                                 1,
                                 samples - copied,
                                 slot.m_element_size);
        }
    }
}

void InferenceManager::place() {
    const bool zeros = m_drop_capacity == 0 || m_drop_clipped > 0 || m_drop_held == 0;
    for (size_t i = 0; i < m_output_slots.size(); ++i) {
        if (!m_output_slots[i].m_streamed) { continue; }
        const size_t samples = m_session->output_hop(i);
        for (size_t channel = 0; channel < m_output_slots[i].m_channels; ++channel) {
            if (zeros) {
                m_stream.receive_ring(i).push_zeros(channel, samples);
            } else {
                m_stream.receive_ring(i).push_block(channel,
                                                    drop_store_at(i, m_drop_head, channel),
                                                    m_output_slots[i].m_dtype,
                                                    samples);
            }
        }
    }
    if (m_drop_clipped > 0) {
        --m_drop_clipped;
    } else if (m_drop_held > 0 && m_drop_capacity > 0) {
        m_drop_head = (m_drop_head + 1) % m_drop_capacity;
        --m_drop_held;
    }
}

// ---- The tensor stems --------------------------------------------------------------------------

Core::Deadline InferenceManager::wait_start(std::chrono::steady_clock::duration budget) noexcept
    ANIRA_NONBLOCKING {
    if (budget == std::chrono::steady_clock::duration::max()) { return Core::Deadline{}; }
    // Read before anything of the call moves: the wait counts from it, and the deadlines of the
    // chunks the call hands to the inference threads (one read for both).
    m_call_start = std::chrono::steady_clock::now();
    return m_call_start;
}

void InferenceManager::load_counts(const anira_tensor* tensors,
                                   const std::vector<SlotCopy>& slots,
                                   std::vector<size_t>& counts) noexcept {
    for (size_t slot = 0; slot < counts.size(); ++slot) {
        // A non-streamable slot is never carried: its tensor, whatever it holds (a whole
        // Static tensor of any rank in a multi form of the C handler), is not read.
        const int64_t request = slots[slot].m_streamed ? tensors[slot].shape[1] : 0;
        counts[slot] = request > 0 ? static_cast<size_t>(request) : 0;
    }
}

void InferenceManager::load_call_counts(const anira_tensor* inputs,
                                        const anira_tensor* outputs) noexcept {
    load_counts(inputs, m_input_slots, m_input_counts);
    load_counts(outputs, m_output_slots, m_output_counts);
}

void InferenceManager::submit(const SessionElement::PlanTable* plans, bool share) {
    if (plans != nullptr) {
        Core::new_data_submitted(m_session, *plans, share, reference_block_of_call(), m_call_start);
        return;
    }
    // A caller without a lease: one for this submission.
    const std::optional<SessionElement::PlanLease> lease = m_session->claim_plans();
    // The reader slot is held: nothing is stamped in this call. What the call made ready stays
    // in the send rings, and the next call submits it.
    if (!lease.has_value()) { return; }
    Core::new_data_submitted(m_session,
                             lease->data(),
                             share,
                             reference_block_of_call(),
                             m_call_start);
}

double InferenceManager::reference_block_of_call() const noexcept {
    const ChunkDeadline& rule = m_stream.m_deadline_rule;
    if (m_session->reference_is_input()) {
        return rule
            .reference_range(static_cast<double>(m_input_counts[m_session->reference_slot()]))
            .m_least;
    }
    // A generator's request, or the request on an output reference of a call that carries one.
    if (!m_stream.m_input_driven || m_reference_request > 0) {
        return rule.reference_range(static_cast<double>(m_reference_request)).m_least;
    }
    // An input-driven call that carries none (a push): the least its inputs' counts allow.
    return m_stream.inputs_anchor_range([this](size_t slot) { return m_input_counts[slot]; })
        .m_least;
}

const size_t* InferenceManager::process_nowait(const anira_tensor* inputs,
                                               const anira_tensor* outputs,
                                               const SessionElement::PlanTable* plans,
                                               bool share) {
    begin_call();
    load_call_counts(inputs, outputs);
    return process_nowait_loaded(inputs, outputs, plans, share);
}

const size_t* InferenceManager::process_nowait_loaded(const anira_tensor* inputs,
                                                      const anira_tensor* outputs,
                                                      const SessionElement::PlanTable* plans,
                                                      bool share) {
    process_input(inputs, m_input_counts.data());
    request_output(m_output_counts.data());
    submit(plans, share);
    Core::new_data_request(m_session);
    return process_output(outputs, m_output_counts.data(), inputs, m_input_counts.data());
}

const size_t* InferenceManager::process_wait(const anira_tensor* inputs,
                                             const anira_tensor* outputs,
                                             std::chrono::steady_clock::duration budget,
                                             Core::WaitOutcome& outcome,
                                             const SessionElement::PlanTable* plans,
                                             Core::Waiter waiter,
                                             bool share) {
    // A finite budget counts from the call's start: the clock is read before anything moves.
    begin_call();
    const Core::Deadline start = wait_start(budget);
    load_call_counts(inputs, outputs);
    return process_wait_loaded(inputs, outputs, budget, start, outcome, plans, waiter, share);
}

const size_t* InferenceManager::process_wait_loaded(const anira_tensor* inputs,
                                                    const anira_tensor* outputs,
                                                    std::chrono::steady_clock::duration budget,
                                                    Core::Deadline start,
                                                    Core::WaitOutcome& outcome,
                                                    const SessionElement::PlanTable* plans,
                                                    Core::Waiter waiter,
                                                    bool share) {
    process_input(inputs, m_input_counts.data());
    request_output(m_output_counts.data());
    const size_t in_flight = m_stream.m_time_stamps.size();
    submit(plans, share);
    const size_t formed = m_stream.m_time_stamps.size() - in_flight;
    outcome = budget == std::chrono::steady_clock::duration::max()
                  ? Core::wait_for_every_chunk(m_session)
                  : wait_for_block(outputs, start + budget, formed, waiter);
    return process_output(outputs, m_output_counts.data(), inputs, m_input_counts.data());
}

const size_t* InferenceManager::pop_data_wait(const anira_tensor* outputs,
                                              std::chrono::steady_clock::duration budget,
                                              Core::WaitOutcome& outcome,
                                              const SessionElement::PlanTable* plans,
                                              Core::Waiter waiter,
                                              bool share) {
    // As process_wait(): the clock is read before anything moves.
    begin_call();
    const Core::Deadline start = wait_start(budget);
    load_call_counts(m_empty_inputs.data(), outputs);
    return pop_data_wait_loaded(outputs, budget, start, outcome, plans, waiter, share);
}

const size_t* InferenceManager::pop_data_wait_loaded(const anira_tensor* outputs,
                                                     std::chrono::steady_clock::duration budget,
                                                     Core::Deadline start,
                                                     Core::WaitOutcome& outcome,
                                                     const SessionElement::PlanTable* plans,
                                                     Core::Waiter waiter,
                                                     bool share) {
    request_output(m_output_counts.data());
    const size_t in_flight = m_stream.m_time_stamps.size();
    if (!m_stream.m_input_driven) { submit(plans, share); }
    const size_t formed = m_stream.m_time_stamps.size() - in_flight;
    outcome = budget == std::chrono::steady_clock::duration::max()
                  ? Core::wait_for_every_chunk(m_session)
                  : wait_for_block(outputs, start + budget, formed, waiter);
    return process_output(outputs,
                          m_output_counts.data(),
                          m_empty_inputs.data(),
                          m_input_counts.data());
}

const size_t* InferenceManager::process(const anira_tensor* inputs,
                                        const anira_tensor* outputs,
                                        const SessionElement::PlanTable* plans) {
    // The ordinary entry: under a driver ratio above 0 it waits for the call's block up to the
    // ratio's share of the block's period, the wait the latency was sized for. Every other
    // call is the wait-free stem, which reads the clock only to date a chunk it hands to the
    // inference threads (begin_call()). Whether a hybrid call shares its chunks is decided here,
    // once, for the wait and the batch runner alike, and the call's counts are loaded here, once,
    // for the wait decision and the stem's body alike.
    begin_call();
    const bool share = shares_call();
    load_call_counts(inputs, outputs);
    if (!waits_by_ratio(inputs, outputs, share)) {
        return process_nowait_loaded(inputs, outputs, plans, share);
    }
    ++m_ratio_waits;
    const std::chrono::steady_clock::duration budget = ratio_budget(inputs, outputs);
    // The budget counts from the call's start: the clock is read before anything moves.
    const Core::Deadline start = wait_start(budget);
    Core::WaitOutcome ignored = Core::WaitOutcome::Done;
    return process_wait_loaded(inputs,
                               outputs,
                               budget,
                               start,
                               ignored,
                               plans,
                               Core::Waiter::DriverRatio,
                               share);
}

const size_t* InferenceManager::pop_data(const anira_tensor* outputs,
                                         const SessionElement::PlanTable* plans) {
    // The ordinary pop, as process(): of an input-driven session it carries no reference
    // block, and the wait is the ratio's share of the block the last push or process carried.
    // A pop carries no input: its input counts are the empty tensors' (0).
    begin_call();
    const bool share = shares_call();
    load_call_counts(m_empty_inputs.data(), outputs);
    if (!waits_by_ratio(nullptr, outputs, share)) {
        return pop_data_nowait_loaded(outputs, plans, share);
    }
    ++m_ratio_waits;
    const std::chrono::steady_clock::duration budget = ratio_budget(nullptr, outputs);
    const Core::Deadline start = wait_start(budget);
    Core::WaitOutcome ignored = Core::WaitOutcome::Done;
    return pop_data_wait_loaded(outputs,
                                budget,
                                start,
                                ignored,
                                plans,
                                Core::Waiter::DriverRatio,
                                share);
}

const size_t* InferenceManager::pop_data(const anira_tensor* outputs,
                                         std::chrono::steady_clock::time_point wait_until) {
    // The 2.x deadline form keeps its own body: the driver ratio branch and its record.
    begin_call();
    load_call_counts(m_empty_inputs.data(), outputs);
    request_output(m_output_counts.data());
    const size_t in_flight = m_stream.m_time_stamps.size();
    if (!m_stream.m_input_driven) { submit(nullptr, shares_call()); }
    const size_t formed = m_stream.m_time_stamps.size() - in_flight;
    // 2.x waited only under a blocking ratio, the driver ratio; the primitive is driver_wait's.
    if (m_stream.m_contract.m_driver_ratio > 0.0) {
        // A deadline is a bounded wait, the block rule; time_point::max() is none, every chunk.
        if (wait_until == Core::k_forever) {
            static_cast<void>(Core::wait_for_every_chunk(m_session));
        } else {
            static_cast<void>(wait_for_block(outputs, wait_until, formed));
        }
    } else {
        ANIRA_LOG_RT_ERROR_ONCE(RtSite::DeadlinePopWithoutRatio,
                                log_group::k_scheduler,
                                "The contract has no driver ratio: the 2.x deadline pop does not "
                                "wait for data!");
    }
    return process_output(outputs,
                          m_output_counts.data(),
                          m_empty_inputs.data(),
                          m_input_counts.data());
}

bool InferenceManager::shares_call() const noexcept {
    switch (m_session->execution()) {
        case ANIRA_EXECUTION_HYBRID: return scheduler::InferenceThread::any_loop_active();
        case ANIRA_EXECUTION_WORKER:
        case ANIRA_EXECUTION_INLINE: return false;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: break;
    }
    capi::unresolved_execution();
    return false;
}

bool InferenceManager::waits_by_ratio(const anira_tensor* inputs,
                                      const anira_tensor* outputs,
                                      bool share) const {
    // What a worker and a hybrid call wait by, the ratio first: at 0, the default under worker,
    // nothing else is read; at 0 a hybrid call never waits either, and its helpers' chunks are
    // collected by later calls. Then a Streamed output the call requests, by the output counts
    // the entry loaded.
    const auto requests_wait = [this, outputs] {
        if (!(m_stream.m_contract.m_driver_ratio > 0.0)) { return false; }
        return requests_stream(outputs, m_output_counts.data());
    };
    switch (m_session->execution()) {
        case ANIRA_EXECUTION_INLINE:
            // An inline session runs its call's inferences itself (Core::run_batch): its block is
            // deliverable when the call collects, and the ratio is the share its inferences may
            // take, not a wait.
            return false;
        case ANIRA_EXECUTION_HYBRID:
            if (!requests_wait()) { return false; }
            // Hybrid: a wait can come only for a chunk of an earlier call still in flight, or for
            // one of this call's an inference thread takes (Core::run_batch shares a call of two
            // chunks or more when the call shares). Anything else runs on this thread and reads no
            // clock.
            if (!nothing_in_flight()) { return true; }
            if (!share) { return false; }
            return forms_several_chunks(inputs);
        case ANIRA_EXECUTION_WORKER: return requests_wait();
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: break;
    }
    capi::unresolved_execution();
    return requests_wait();
}

bool InferenceManager::forms_several_chunks(const anira_tensor* inputs) const {
    const capi::CallAnchorHops& calls = m_stream.m_call_hops;
    const auto in_anchor_elements = [](size_t elements) {
        return static_cast<int64_t>(std::min<size_t>(elements, static_cast<size_t>(INT64_MAX)));
    };
    if (!m_stream.m_input_driven) {
        // A generator: the demand and this call's request on the reference output, the anchor.
        const size_t slot = m_session->reference_slot();
        if (m_session->output_hop(slot) == 0) { return false; }
        const size_t held = m_stream.m_pending_pull_samples + m_output_counts[slot];
        return calls.windows_over(in_anchor_elements(held), 2) >= 2;
    }
    // A pop of an input-driven session pushes nothing and forms nothing.
    if (inputs == nullptr) { return false; }
    // One legal anchor hop: whole hops of every slot, the fewest over the inputs.
    if (!calls.varies()) {
        size_t hops = SIZE_MAX;
        for (size_t slot = 0; slot < m_input_slots.size(); ++slot) {
            const size_t hop = m_session->input_hop(slot);
            if (hop == 0) { continue; }
            hops = std::min(hops,
                            (m_stream.send_ring(slot).available(0) + m_input_counts[slot]) / hop);
        }
        return hops != SIZE_MAX && hops >= 2;
    }
    // Where the calls vary every Streamed input follows the anchor hop (capi::check_own_hops):
    // the anchor elements each holds, the fewest over the inputs.
    int64_t anchor_elements = INT64_MAX;
    for (size_t slot = 0; slot < m_input_slots.size(); ++slot) {
        if (m_session->input_hop(slot) == 0) { continue; }
        const size_t held = m_stream.send_ring(slot).available(0) + m_input_counts[slot];
        anchor_elements =
            std::min(anchor_elements,
                     m_session->input_anchor_elements(slot, held).value_or(INT64_MAX));
    }
    return calls.windows_over(anchor_elements, 2) >= 2;
}

std::chrono::steady_clock::duration InferenceManager::ratio_budget(
    const anira_tensor* inputs,
    const anira_tensor* outputs) const noexcept {
    // The call's own block where it carries the reference tensor, else the last one carried.
    const anira_tensor* side = m_session->reference_is_input() ? inputs : outputs;
    const int64_t carried = side != nullptr ? side[m_session->reference_slot()].shape[1] : 0;
    const double block =
        carried > 0 ? static_cast<double>(carried) : static_cast<double>(m_reference_block);
    return ratio_budget_of(std::min(block, m_stream.m_contract.m_host_block_max));
}

std::chrono::steady_clock::duration InferenceManager::ratio_budget_of(double block) const noexcept {
    // The block is measured in elements of the reference stream (input or output), at the
    // contract's host_rate; the wait is truncated to whole microseconds.
    const double block_seconds = block / m_stream.m_contract.m_host_rate;
    return std::chrono::microseconds(
        static_cast<long>(block_seconds * 1e6 * m_stream.m_contract.m_driver_ratio));
}

Core::WaitOutcome InferenceManager::wait_for_block(const anira_tensor* outputs,
                                                   Core::Deadline deadline,
                                                   size_t formed,
                                                   Core::Waiter waiter) {
    // One collection step after another: each waits until the deadline while the call waits on
    // (waits_on()), and only collects what is done once it does not. The step that collects
    // nothing ends the loop: the block is deliverable then, or it is a miss (a chunk it needs
    // not done at the deadline, no inference thread for an Explicit wait, nothing left in
    // flight, a full ring). A deadline that ends the wait for the chunks a call formed, its block
    // deliverable, is no miss.
    const Core::Collect last = Core::collect_while(
        m_session,
        [&] { return waits_on(outputs, formed) ? deadline : Core::k_no_wait; },
        waiter);
    return block_deliverable(outputs, formed) ? Core::WaitOutcome::Done : Core::outcome_of(last);
}

bool InferenceManager::waits_on(const anira_tensor* outputs, size_t formed) const {
    // Until the block is deliverable, and in a session whose figures count on every call
    // collecting what it formed (LatencyCalculator::calls_collect_what_they_form) until nothing is
    // in flight: the chunks the call formed, and those of a push before a pop, which forms nothing
    // and never waits. Earlier calls collected theirs.
    if (!block_deliverable(outputs, formed)) { return true; }
    return m_stream.m_calls_collect_what_they_form && !nothing_in_flight();
}

bool InferenceManager::block_deliverable(const anira_tensor* outputs, size_t formed) const {
    // A call that requests no Streamed output (a sink, a push, a multi form that pops nothing)
    // has no block: its wait ends once the chunks it formed are collected. Samples come out in
    // order and nothing is formed while it waits, so that is when nothing is in flight any more.
    if (!requests_stream(outputs, m_output_counts.data())) {
        return formed == 0 || nothing_in_flight();
    }
    return rings_hold_block(outputs, m_output_counts.data());
}

bool InferenceManager::nothing_in_flight() const noexcept {
    return m_stream.m_time_stamps.empty();
}

bool InferenceManager::delivers(const anira_tensor* outputs,
                                const size_t* num_samples,
                                size_t slot) const noexcept {
    return m_session->output_hop(slot) > 0 && num_samples[slot] > 0 &&
           outputs[slot].dtype == m_output_slots[slot].m_dtype;
}

bool InferenceManager::requests_stream(const anira_tensor* outputs,
                                       const size_t* num_samples) const noexcept {
    for (size_t i = 0; i < m_output_slots.size(); ++i) {
        if (delivers(outputs, num_samples, i)) { return true; }
    }
    return false;
}

bool InferenceManager::rings_hold_block(const anira_tensor* outputs,
                                        const size_t* num_samples) const {
    for (size_t i = 0; i < m_output_slots.size(); ++i) {
        if (!delivers(outputs, num_samples, i)) { continue; }
        if (m_stream.receive_ring(i).available(0) < m_missing_samples[i] + num_samples[i]) {
            return false;
        }
    }
    return true;
}

void InferenceManager::push_data(const anira_tensor* inputs,
                                 const SessionElement::PlanTable* plans) {
    begin_call();
    load_counts(inputs, m_input_slots, m_input_counts);
    // A push carries no output: no request on an output reference (reference_block_of_call()).
    m_reference_request = 0;
    process_input(inputs, m_input_counts.data());
    // Collect finished inferences before claiming a struct for this chunk (issue #99): a
    // push-only host -- an analyser reading its non-streamable outputs -- would otherwise
    // exhaust the pool after m_num_structs chunks, because results are only ever collected
    // on the pop side. Results are placed only while the receive rings have room; a host
    // that never pops a streamed output is told so instead of having unread output
    // overwritten.
    if (!Core::collect_completed(m_session)) {
        ANIRA_LOG_RT_WARNING_ONCE(RtSite::OutputNotConsumed,
                                  log_group::k_scheduler,
                                  "Output stream not consumed in session: %d! A receive buffer "
                                  "is full; call pop_data() or process() to pop the output "
                                  "stream.",
                                  m_session->m_session_id);
    }
    submit(plans, shares_call());
}

void InferenceManager::request_output(const size_t* num_output_samples) {
    // A generator is pulled: the samples the host asks for on the reference output are the
    // demand that drives inference (see Core::new_data_submitted). Input-driven sessions
    // are unaffected.
    if (!m_stream.m_input_driven) {
        m_stream.m_pending_pull_samples += num_output_samples[m_session->reference_slot()];
    }
    // The call's request on an output reference, its block (reference_block_of_call()).
    m_reference_request =
        m_session->reference_is_input() ? 0 : num_output_samples[m_session->reference_slot()];
    // The reference block of an output-anchored session, for a later call that does not carry
    // it (ratio_budget()).
    if (!m_session->reference_is_input() && num_output_samples[m_session->reference_slot()] > 0) {
        m_reference_block = num_output_samples[m_session->reference_slot()];
    }
}

void InferenceManager::collect_nonblocking() {
    // Collects what the completion words say is done, never waiting and never touching a
    // semaphore.
    Core::collect_completed(m_session);
}

const size_t* InferenceManager::pop_data_nowait(const anira_tensor* outputs,
                                                const SessionElement::PlanTable* plans,
                                                bool share) {
    begin_call();
    load_call_counts(m_empty_inputs.data(), outputs);
    return pop_data_nowait_loaded(outputs, plans, share);
}

const size_t* InferenceManager::pop_data_nowait_loaded(const anira_tensor* outputs,
                                                       const SessionElement::PlanTable* plans,
                                                       bool share) {
    request_output(m_output_counts.data());
    if (!m_stream.m_input_driven) { submit(plans, share); }
    collect_nonblocking();

    return process_output(outputs,
                          m_output_counts.data(),
                          m_empty_inputs.data(),
                          m_input_counts.data());
}

// ---- The copy path: host <-> ring, written once over anira_tensor ------------------------------

// The two names are read by the record only, which ANIRA_WITH_LOGGING=OFF compiles out.
bool InferenceManager::has_slot_dtype(const anira_tensor& tensor,
                                      const SlotCopy& slot,
                                      [[maybe_unused]] const char* side,
                                      [[maybe_unused]] size_t tensor_index) const {
    if (tensor.dtype == slot.m_dtype) { return true; }
    ANIRA_LOG_RT_ERROR_ONCE(RtSite::TensorDtypeMismatch,
                            log_group::k_scheduler,
                            "The host tensor of %s slot %zu in session %d has dtype %u, the "
                            "slot's is %u: nothing converts, so an input is not pushed and an "
                            "output is zero-filled and reports 0 samples.",
                            side,
                            tensor_index,
                            m_session->m_session_id,
                            static_cast<unsigned int>(tensor.dtype),
                            static_cast<unsigned int>(slot.m_dtype));
    return false;
}

void InferenceManager::process_input(const anira_tensor* inputs, size_t* num_samples) {
    for (size_t tensor_index = 0; tensor_index < m_input_slots.size(); ++tensor_index) {
        // An input whose count is 0 is not read: the single-tensor forms of the C handler
        // hand the other slots over as empty tensors without memory, and pushing nothing
        // needs no pointer.
        if (num_samples[tensor_index] == 0) { continue; }
        const anira_tensor& input = inputs[tensor_index];
        const SlotCopy& slot = m_input_slots[tensor_index];
        if (!has_slot_dtype(input, slot, "input", tensor_index)) {
            num_samples[tensor_index] = 0;
            continue;
        }
        for (size_t channel = 0; channel < slot.m_channels; ++channel) {
            const tensor_run::Run run =
                tensor_run::channel_run(input, channel, slot.m_element_size);
            m_stream.send_ring(tensor_index)
                .push_block(channel,
                            run.m_data,
                            slot.m_dtype,
                            num_samples[tensor_index],
                            static_cast<size_t>(run.m_step));
        }
    }
    // The reference block of an input-anchored session, for a later call that does not carry
    // it (ratio_budget(): a pop, a multi form that leaves the anchored slot out).
    if (m_session->reference_is_input() && num_samples[m_session->reference_slot()] > 0) {
        m_reference_block = num_samples[m_session->reference_slot()];
    }
}

size_t* InferenceManager::process_output(const anira_tensor* outputs,
                                         size_t* num_samples,
                                         const anira_tensor* bypass_inputs,
                                         const size_t* bypass_num_input) {
    const size_t num_outputs = m_session->num_outputs();
    m_last_missed = false;
    // Before anything moves: an output whose dtype is not the slot's is zero-filled at its
    // own element size and is from here on an output the call did not request.
    for (size_t i = 0; i < num_outputs; ++i) {
        if (num_samples[i] == 0 || has_slot_dtype(outputs[i], m_output_slots[i], "output", i)) {
            continue;
        }
        const size_t element_size = tensor_run::dtype_size(outputs[i].dtype);
        for (size_t channel = 0; channel < m_output_slots[i].m_channels; ++channel) {
            const tensor_run::Run run = tensor_run::channel_run(outputs[i], channel, element_size);
            tensor_run::zero_run(run.m_data, run.m_step, num_samples[i], element_size);
        }
        num_samples[i] = 0;
    }
    // Catch up: the rings deliver the stream in order, one hop per hop (an inferred hop's
    // result, or a dropped hop's fill), so the oldest m_missing_samples[i] samples of a ring are
    // the ones a missed block stood in for and are late. Every one of them that has arrived
    // goes, never into a block: a block is either the stream at its latency or, short of it, a
    // miss under the policy. What the discards free is filled again at once (the collection
    // places what waited for room: late chunks, the fills of dropped hops), until the late
    // samples are gone or nothing more has arrived.
    while (true) {
        size_t discarded = 0;
        for (size_t i = 0; i < num_outputs; ++i) {
            if (m_session->output_hop(i) == 0 || m_missing_samples[i] == 0) { continue; }
            size_t const available = m_stream.receive_ring(i).available(0);
            size_t const to_drop = std::min(m_missing_samples[i], available);
            if (to_drop == 0) { continue; }
            for (size_t channel = 0; channel < m_session->output_channels(i); ++channel) {
                m_stream.receive_ring(i).discard(channel, to_drop);
            }
            m_missing_samples[i] -= to_drop;
            discarded += to_drop;
            ANIRA_LOG_RT_WARNING_ONCE(RtSite::CatchUpMissingSamples,
                                      log_group::k_scheduler,
                                      "Catch up missing samples: %zu in session: %d for "
                                      "tensor index: %zu!",
                                      to_drop,
                                      m_session->m_session_id,
                                      i);
        }
        if (discarded == 0) { break; }
        static_cast<void>(Core::collect_completed(m_session));
    }
    // The test the block rule waits for (block_deliverable): after the catch-up the late samples
    // are gone or no ring holds anything more, so it is each requested ring's count against the
    // request.
    if (rings_hold_block(outputs, num_samples)) {
        for (size_t tensor_index = 0; tensor_index < num_outputs; ++tensor_index) {
            // An output the call did not request: none of its pointers is touched (the
            // single-tensor forms hand the other slots over without memory).
            if (num_samples[tensor_index] == 0) { continue; }
            const anira_tensor& output = outputs[tensor_index];
            const SlotCopy& slot = m_output_slots[tensor_index];
            for (size_t channel = 0; channel < slot.m_channels; ++channel) {
                const tensor_run::Run run =
                    tensor_run::channel_run(output, channel, slot.m_element_size);
                m_stream.receive_ring(tensor_index)
                    .pop_block(channel,
                               run.m_data,
                               slot.m_dtype,
                               num_samples[tensor_index],
                               static_cast<size_t>(run.m_step));
                if (m_on_miss == ANIRA_MISS_HOLD_LAST) {
                    // Keep the latest delivered block of every channel for a later miss: its
                    // head, read back from the host memory it was delivered into.
                    const size_t held =
                        std::min(num_samples[tensor_index], m_hold_capacity[tensor_index]);
                    tensor_run::copy_run(
                        m_hold[tensor_index].data() +
                            (channel * m_hold_capacity[tensor_index] * slot.m_element_size),
                        1,
                        run.m_data,
                        run.m_step,
                        held,
                        slot.m_element_size);
                    m_hold_len[tensor_index] = held;
                }
            }
        }
        return num_samples;
    }
    // The starvation path: one starved streamed output puts every output on it. The ring is
    // not popped; the request counts as missing so the catch-up realigns the stream when
    // the late block arrives (HOLD_LAST and BYPASS substitute a block, they do not shift
    // time); the returned count is 0 under every policy.
    m_last_missed = true;
    const size_t reference = m_session->reference_slot();
    // The source is read only under this: a pop, or a call that pushed another slot,
    // leaves the anchor's count at 0.
    const bool bypass_ready = m_on_miss == ANIRA_MISS_BYPASS && m_session->reference_is_input() &&
                              bypass_num_input[reference] > 0;
    // ANIRA_MISS_CALLBACK: one call for the whole block, with the arrays this call was handed.
    // The counts are not zeroed yet, shape[1] of every output is its request, and the input
    // of a process form is pushed and still intact in host memory. A hook that declines, or
    // no hook, leaves the fill to the loop (zeros).
    const bool host_filled = m_on_miss == ANIRA_MISS_CALLBACK && m_miss_hook != nullptr &&
                             m_miss_hook(m_miss_hook_ctx,
                                         bypass_inputs,
                                         static_cast<uint32_t>(m_input_slots.size()),
                                         outputs,
                                         static_cast<uint32_t>(num_outputs));
    // A requested output is a streamed one: load_counts() leaves every other slot at 0.
    for (size_t i = 0; i < num_outputs; ++i) {
        const bool streamed = m_output_slots[i].m_streamed;
        if (num_samples[i] > 0 && !host_filled) {
            switch (m_on_miss) {
                case ANIRA_MISS_HOLD_LAST: hold_output(outputs[i], num_samples[i], i); break;
                case ANIRA_MISS_BYPASS:
                    // Host memory to host memory, so the two dtypes must be one (nothing
                    // converts); both are their slots' by now.
                    if (bypass_ready && bypass_inputs[reference].dtype == outputs[i].dtype) {
                        bypass_output(outputs[i],
                                      num_samples[i],
                                      i,
                                      bypass_inputs[reference],
                                      bypass_num_input[reference]);
                    } else {
                        clear_output(outputs[i], num_samples[i], i);
                    }
                    break;
                case ANIRA_MISS_CALLBACK:  // the hook declined, or there is none
                case ANIRA_MISS_ZEROS:
                default: clear_output(outputs[i], num_samples[i], i); break;
            }
        }
        if (streamed) {
            m_missing_samples[i] += num_samples[i];
            ANIRA_LOG_RT_WARNING_ONCE(RtSite::MissingSamples,
                                      log_group::k_scheduler,
                                      "Missing samples: %zu in session: %d for tensor "
                                      "index: %zu!",
                                      m_missing_samples[i],
                                      m_session->m_session_id,
                                      i);
        }
        num_samples[i] = 0;  // Set num_samples to 0 if not enough samples are available
    }
    pass_over_undeliverable();
    return num_samples;  // Return the updated num_samples
}

void InferenceManager::pass_over_undeliverable() {
    // A stateless session under worker execution alone: a stateful session runs every chunk, in
    // order, since its state carries from one to the next, and the chunks of a session on the
    // driver thread are the call's own (an inference thread's offer is the call's, and the call
    // takes back what it did not claim).
    if (m_session->stateful() || m_session->execution() != ANIRA_EXECUTION_WORKER) { return; }
    // Every output streamed: a chunk's Static output reaches the host whenever it is collected,
    // late or not (the handler's store keeps the latest), so a session with one delivers part of
    // every chunk. Below, every output has a ring.
    for (size_t i = 0; i < m_session->num_outputs(); ++i) {
        if (m_session->output_hop(i) == 0) { return; }
    }
    // A processor that sees a chunk after its pre_process (before_inference, after_inference,
    // post_process) may carry what it saw into the next chunk (an overlap buffer, a filter's
    // history): a chunk passed over unrun would change samples the host is delivered.
    if (m_session->m_processor.fills_a_phase_after_pre_process()) { return; }
    // The receive rings take the stream in order (the catch-up's premise above): what a ring
    // holds, then the fills owed ahead of the oldest chunk in flight, then each chunk in flight
    // in collection order with the fills of the hops dropped behind it. The oldest
    // m_missing_samples[i] of those samples are the late ones of the missed blocks, which the
    // catch-up discards as they arrive, whatever they hold. A chunk all of whose samples, on
    // every output, lie among them is undeliverable: no call delivers a sample of it,
    // whatever the host does next (a later or longer call, a call later than its period) and
    // whatever the contract (a range, a driver ratio), since the missed blocks are what fixed
    // them. One sample beyond them on any output, or an output whose samples the missed blocks
    // did not stand for, and the chunk runs. A fill's length is taken at its longest, the
    // smallest anchor hop's output hop or the output's own (HardStream::place_pending_fills): a
    // longer guess places the chunks later and passes fewer over, never one too many.
    HardStream& stream = m_stream;
    const size_t num_outputs = m_session->num_outputs();
    const auto fill_hop = [this, &stream](size_t slot) {
        return std::max(m_session->output_hop(slot),
                        m_session->output_hop_at(slot, stream.m_call_hops.m_smallest));
    };
    for (size_t i = 0; i < num_outputs; ++i) {
        m_undeliverable_ahead[i] =
            stream.receive_ring(i).available(0) + (stream.m_pending_fills * fill_hop(i));
    }
    const uint64_t generation = m_session->m_generation.load(std::memory_order::relaxed);
    for (const unsigned long stamp : std::views::reverse(stream.m_time_stamps)) {
        SessionElement::ThreadSafeStruct* chunk = nullptr;
        for (const std::shared_ptr<SessionElement::ThreadSafeStruct>& candidate :
             m_session->m_struct_pool) {
            if (candidate->m_time_stamp == stamp &&
                candidate->m_dispatch_generation == generation) {
                chunk = candidate.get();
                break;
            }
        }
        // A stale stamp (a wait-free reset's): the order of what follows is not known here.
        if (chunk == nullptr) { return; }
        for (size_t i = 0; i < num_outputs; ++i) {
            const size_t end =
                m_undeliverable_ahead[i] + m_session->output_hop_at(i, chunk->m_anchor_hop);
            if (end > m_missing_samples[i]) { return; }
        }
        // Behind a release: the struct is in flight, so its clear (pre_process) is older.
        chunk->m_undeliverable.store(true, std::memory_order::release);
        for (size_t i = 0; i < num_outputs; ++i) {
            m_undeliverable_ahead[i] += m_session->output_hop_at(i, chunk->m_anchor_hop) +
                                        (chunk->m_fills_after * fill_hop(i));
        }
    }
}

void InferenceManager::hold_output(const anira_tensor& output,
                                   size_t num_samples,
                                   size_t tensor_index) {
    const SlotCopy& slot = m_output_slots[tensor_index];
    const size_t held = std::min(num_samples, m_hold_len[tensor_index]);
    for (size_t channel = 0; channel < slot.m_channels; ++channel) {
        const tensor_run::Run dst = tensor_run::channel_run(output, channel, slot.m_element_size);
        tensor_run::copy_run(dst.m_data,
                             dst.m_step,
                             m_hold[tensor_index].data() +
                                 (channel * m_hold_capacity[tensor_index] * slot.m_element_size),
                             1,
                             held,
                             slot.m_element_size);
        tensor_run::zero_run(tensor_run::sample_of(dst, held, slot.m_element_size),
                             dst.m_step,
                             num_samples - held,
                             slot.m_element_size);
    }
}

void InferenceManager::bypass_output(const anira_tensor& output,
                                     size_t num_samples,
                                     size_t tensor_index,
                                     const anira_tensor& input,
                                     size_t num_input) {
    const SlotCopy& slot = m_output_slots[tensor_index];
    const size_t in_channels = m_input_slots[m_session->reference_slot()].m_channels;
    const size_t copied = std::min(num_input, num_samples);
    for (size_t channel = 0; channel < slot.m_channels; ++channel) {
        const tensor_run::Run dst = tensor_run::channel_run(output, channel, slot.m_element_size);
        if (channel < in_channels) {
            const tensor_run::Run src =
                tensor_run::channel_run(input, channel, slot.m_element_size);
            // An in-place call: the input already is the output.
            if (!tensor_run::same_run(src, dst)) {
                tensor_run::copy_run(dst.m_data,
                                     dst.m_step,
                                     src.m_data,
                                     src.m_step,
                                     copied,
                                     slot.m_element_size);
            }
            tensor_run::zero_run(tensor_run::sample_of(dst, copied, slot.m_element_size),
                                 dst.m_step,
                                 num_samples - copied,
                                 slot.m_element_size);
        } else {
            tensor_run::zero_run(dst.m_data, dst.m_step, num_samples, slot.m_element_size);
        }
    }
}

void InferenceManager::clear_output(const anira_tensor& output,
                                    size_t num_samples,
                                    size_t tensor_index) {
    const SlotCopy& slot = m_output_slots[tensor_index];
    for (size_t channel = 0; channel < slot.m_channels; ++channel) {
        const tensor_run::Run run = tensor_run::channel_run(output, channel, slot.m_element_size);
        tensor_run::zero_run(run.m_data, run.m_step, num_samples, slot.m_element_size);
    }
}

std::vector<unsigned int> InferenceManager::get_latency() const {
    return m_stream.m_latency;
}

size_t InferenceManager::get_available_samples(size_t tensor_index, size_t channel) const {
    // Collects what the completion words say is done, never waiting.
    Core::collect_completed(m_session);
    if (m_session->output_hop(tensor_index) > 0) {
        return m_stream.receive_ring(tensor_index).available(channel);
    } else {
        return 0;
    }
}

int InferenceManager::get_session_id() const {
    return m_session->m_session_id;
}

size_t InferenceManager::drain_log() const {
    return Core::drain_log();
}

void InferenceManager::set_non_realtime(bool is_non_realtime) const {
    // The unbounded wait this flag triggers in every collection (Core::collect_next) is
    // only ever satisfied by an inference thread completing the task. Without
    // any thread that could do so — no auto-managed pool (always the case on
    // WebAssembly, where threads are JS Workers spun up externally) and no
    // externally driven thread active — process()/pop_data() would hang
    // instead of blocking briefly. Refuse instead of arming a guaranteed hang.
    if (is_non_realtime && !Core::has_inference_threads()) {
        ANIRA_LOG_WARNING(log_group::k_scheduler,
                          "set_non_realtime(true) refused: no inference threads are "
                          "configured or running, so the resulting blocking waits could never "
                          "complete. Give the thread group that runs REALTIME work threads (a "
                          "realtime count above 0, or a normal count under a realtime "
                          "ANIRA_THREADS_SHARED), or start a host thread that serves REALTIME "
                          "work first (anira_inference_thread_create).");
        return;
    }
    m_stream.m_is_non_real_time.store(is_non_realtime, std::memory_order::release);
}

void InferenceManager::reset() {
    Core::reset_session(m_session);
    for (size_t& missing_samples : m_missing_samples) {
        missing_samples = 0;  // Reset missing samples to zero
    }
    for (size_t& hold_len : m_hold_len) {
        hold_len = 0;  // HOLD_LAST holds nothing until the next delivered block
    }
    // The reset dropped the owed fills with the stream (SessionElement::clear).
    m_drop_head = 0;
    m_drop_held = 0;
    m_drop_clipped = 0;
    m_last_missed = false;
}

}  // namespace anira