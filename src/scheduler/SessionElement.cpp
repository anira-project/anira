#include "SessionElement.h"

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "../capi/handles.h"
#include "../capi/port.h"
#include "../capi/processor.h"
#include "../capi/validate.h"
#include "../engines/Adapter.h"  // IWYU pragma: keep (the complete Loaded and Prepared)
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "../utils/StatusError.h"
#include "ChunkStorage.h"
#include "HardStream.h"  // IWYU pragma: keep (the complete Hard stream of m_hard_stream)
#include "JobTable.h"    // IWYU pragma: keep (the complete job table of m_jobs)
#include "TensorRun.h"

namespace anira {

// The plan slot's special members live here, where engine::Loaded and engine::Prepared are
// complete (the public header forward-declares them).
SessionElement::PlanSlot::PlanSlot() = default;
SessionElement::PlanSlot::~PlanSlot() = default;

SessionElement::SessionElement(int new_session_id,
                               const anira_handler* handler,
                               capi::ProcessorRunner& processor,
                               std::vector<size_t> internal_latency,
                               const capi::Derived& derived,
                               const capi::HardContract* hard,
                               uint32_t num_instances,
                               anira::RtLatch* rt_latch,
                               std::atomic<uint32_t>* selection)
    : m_current_plan(selection != nullptr ? *selection : m_current_plan_own)
    , m_session_id(new_session_id)
    , m_priority(capi::k_auto_hard_priority)
    , m_handler(handler)
    , m_processor(processor)
    , m_internal_latency(std::move(internal_latency))
    , m_derived(derived)
    , m_num_instances(num_instances)
    // A 2.x session records into its own latch; a 3.x session into its handler's, which
    // outlives the session (the handler destroys its manager first).
    , m_rt(rt_latch != nullptr ? rt_latch : &m_rt_own) {
    // A new session starts on plan 0, whoever owns the atomic: a handler's keeps the value of
    // the session before this one.
    m_current_plan.store(0, std::memory_order_relaxed);
    // The Hard stream last: it refers to the session, whose members above it reads.
    if (hard != nullptr) { m_hard_stream = std::make_unique<HardStream>(*this, *hard); }
}

SessionElement::~SessionElement() = default;

engine::Loaded* SessionElement::PlanSlot::shared_model() const noexcept {
    return m_prepared != nullptr && m_prepared->claims_instance() ? &m_prepared->loaded() : nullptr;
}

SessionElement::OfferClaim SessionElement::claim_offer(uint32_t entry,
                                                       uint32_t sequence,
                                                       const engine::Loaded* model) noexcept {
    const std::shared_ptr<ThreadSafeStruct>& chunk = m_struct_pool[entry];
    if (!chunk->m_completion.claim_for_pool(sequence)) { return OfferClaim::Lost; }
    const PlanSlot* const stamped = chunk->m_slot;
    if (stamped != nullptr && stamped->shared_model() == model) { return OfferClaim::Claimed; }
    static_cast<void>(m_rt->record_drop());
    complete_with_zeros(chunk);
    return OfferClaim::Wrapped;
}

bool SessionElement::select_plan(uint32_t plan) noexcept {
    if (plan >= m_num_published_plans.load(std::memory_order_acquire)) { return false; }
    m_current_plan.store(plan, std::memory_order_relaxed);
    return true;
}

void SessionElement::publish_plans() {
    commit_plans(stage_plans());
}

SessionElement::StagedPlanTable SessionElement::stage_plans(
    std::span<const std::shared_ptr<PlanSlot>> added,
    std::span<const uint32_t> removed) {
    return m_plan_table.stage_replace([this, added, removed](PlanTable& table) {
        table.m_slots.reserve(m_plans.size() + added.size());
        for (const std::shared_ptr<PlanSlot>& slot : m_plans) {
            table.m_slots.push_back(slot.get());
        }
        for (const std::shared_ptr<PlanSlot>& slot : added) { table.m_slots.push_back(slot.get()); }
        for (const uint32_t plan : removed) {
            if (plan < m_plans.size()) { table.m_slots[plan] = nullptr; }
        }
    });
}

void SessionElement::commit_plans(StagedPlanTable&& table) noexcept {
    assert(std::ranges::equal(table->m_slots,
                              m_plans,
                              [](const PlanSlot* published, const std::shared_ptr<PlanSlot>& slot) {
                                  return published == slot.get();
                              }) &&
           "the plan list is not the one the table was staged for");
    const auto num_plans = static_cast<uint32_t>(table->m_slots.size());
    m_plan_table.commit(std::move(table));
    // Behind the table: an index select_plan lets through is one the newest table has.
    m_num_published_plans.store(num_plans, std::memory_order_release);
}

void SessionElement::synchronize_plans() {
    m_plan_table.synchronize();
}

bool SessionElement::select_plan_if(uint32_t& expected, uint32_t plan) noexcept ANIRA_NONBLOCKING {
    return m_current_plan.compare_exchange_weak(expected,
                                                plan,
                                                std::memory_order_relaxed,
                                                std::memory_order_relaxed);
}

uint64_t SessionElement::stamp_state_epoch(uint32_t variant) noexcept ANIRA_NONBLOCKING {
    if (variant != m_last_variant) {
        // The stream's first chunk is no switch, and under KEEP a switch starts nothing over. A
        // session without a Hard stream starts the state over at every switch (FRESH).
        const bool fresh = m_hard_stream == nullptr ||
                           m_hard_stream->m_contract.m_variant_state == ANIRA_VARIANT_STATE_FRESH;
        if (m_last_variant != k_no_variant && fresh) { ++m_state_epoch; }
        m_last_variant = variant;
    }
    return m_state_epoch;
}

void SessionElement::stamp_slot(ThreadSafeStruct& chunk,
                                uint32_t plan,
                                PlanSlot* slot) noexcept ANIRA_NONBLOCKING {
    // Counted before anything else can see the chunk: the slot is needed from here until
    // whoever runs the chunk's inference is done with it, whatever path the chunk takes. On the
    // driver thread this is inside the entry's read lease, so whoever takes the slot out of the
    // table and waits for the leases (synchronize_plans) reads a count that has this chunk in it.
    if (slot != nullptr) { slot->retain_chunk(); }
    stamp_counted_slot(chunk, plan, slot);
}

void SessionElement::stamp_counted_slot(ThreadSafeStruct& chunk,
                                        uint32_t plan,
                                        PlanSlot* slot) noexcept ANIRA_NONBLOCKING {
    chunk.m_plan = plan;
    if (slot == nullptr) {
        chunk.m_slot = nullptr;
        chunk.m_variant = 0;
        chunk.m_engine = ANIRA_ENGINE_NONE;
        chunk.m_provider = ANIRA_PROVIDER_NONE;
        chunk.m_engine_id = nullptr;
        chunk.m_provider_id = nullptr;
        chunk.m_state_alias = false;
        return;
    }
    chunk.m_slot = slot;
    chunk.m_variant = slot->m_variant;
    chunk.m_engine = slot->m_engine;
    chunk.m_provider = slot->m_provider;
    chunk.m_engine_id = slot->m_engine_id;
    chunk.m_provider_id = slot->m_provider_id;
    chunk.m_state_alias = slot->m_state_alias;
}

void SessionElement::stamp_selected_plan(ThreadSafeStruct& chunk,
                                         const PlanTable& table) noexcept ANIRA_NONBLOCKING {
    const std::vector<PlanSlot*>& slots = table.m_slots;
    const auto slot_of = [&slots](uint32_t plan) noexcept -> PlanSlot* {
        return plan < slots.size() ? slots[plan] : nullptr;
    };
    // The one load of the selection for this chunk.
    const uint32_t selected = m_current_plan.load(std::memory_order_relaxed);
    uint32_t plan = selected;
    PlanSlot* slot = slot_of(plan);
    if (slot == nullptr) {
        // This table has no plan under the selection: the chunk runs the plan of the chunk
        // before it, or the first plan the table has when that one was taken out as well.
        plan = m_applied_plan;
        slot = slot_of(plan);
        for (uint32_t first = 0; slot == nullptr && first < slots.size(); ++first) {
            plan = first;
            slot = slots[first];
        }
        if (slot == nullptr) {
            // A table without a plan: anira's own bug, and the chunk fails.
            stamp_slot(chunk, selected, nullptr);
            return;
        }
        if (selected < slots.size()) {
            // The index is the table's and its plan was taken out: the selection goes back to
            // the plan the stream runs, unless a caller selected another one meanwhile. An
            // index beyond the table is a plan of a newer table: it stands, silently.
            uint32_t expected = selected;
            static_cast<void>(m_current_plan.compare_exchange_strong(expected,
                                                                     plan,
                                                                     std::memory_order_relaxed,
                                                                     std::memory_order_relaxed));
            if (m_rt->record(ANIRA_ERROR_NOT_FOUND)) {
                ANIRA_LOG_RT_VIOLATION(log_group::k_scheduler,
                                       "session %d: the selected plan %u was removed; the stream "
                                       "stays on plan %u",
                                       m_session_id,
                                       static_cast<unsigned int>(selected),
                                       static_cast<unsigned int>(plan));
            }
        }
    }
    m_applied_plan = plan;
    stamp_slot(chunk, plan, slot);
}

void SessionElement::stamp_plan(ThreadSafeStruct& chunk, uint32_t plan) noexcept {
    stamp_slot(chunk, plan, plan < m_plans.size() ? m_plans[plan].get() : nullptr);
}

const char* SessionElement::intern_id(const std::string& id) {
    if (id.empty()) { return nullptr; }
    return m_interned_ids.insert(id).first->c_str();
}

const char* SessionElement::StagedIds::stage(const SessionElement& session, const char* id) {
    if (id == nullptr || *id == '\0') { return nullptr; }
    std::string key(id);
    if (const auto held = session.m_interned_ids.find(key); held != session.m_interned_ids.end()) {
        return held->c_str();
    }
    return m_ids.insert(std::move(key)).first->c_str();
}

void SessionElement::adopt_ids(StagedIds&& ids) noexcept {
    // Node by node: nothing is copied, so nothing is allocated and a string stays where
    // stage() found it. A string the store has already would stay behind; stage() makes none.
    m_interned_ids.merge(ids.m_ids);
    assert(ids.m_ids.empty() && "a staged id was the session's already");
}

SessionElement::PlanSlot* SessionElement::ThreadSafeStruct::take_slot() noexcept {
    return std::exchange(m_slot, nullptr);
}

void SessionElement::ThreadSafeStruct::leave_slot() noexcept {
    if (PlanSlot* const slot = take_slot()) { slot->release_chunk(); }
}

SessionElement::ThreadSafeStruct::ThreadSafeStruct(const std::vector<capi::DerivedSpec>& inputs,
                                                   const std::vector<capi::DerivedSpec>& outputs,
                                                   const std::vector<bool>& input_state,
                                                   const std::vector<bool>& output_state,
                                                   ChunkStorage& storage,
                                                   size_t alignment) {
    // The bytes of each slot's buffer, elements of the spec's dtype (none for a State slot), and
    // where it starts: rounded up to the alignment, so that the next one starts on a boundary
    // too. Every product and sum is checked: a block past the address space (an Async slot at a
    // window_max of its order) is refused before anything is allocated, never wrapped into a
    // smaller one.
    const auto refuse = [](bool is_input, size_t slot, const capi::DerivedSpec& spec) {
        std::string extents;
        for (const int64_t extent : spec.m_dims) {
            extents += (extents.empty() ? "" : ", ") + std::to_string(extent);
        }
        return StatusError(ANIRA_ERROR_CONFIG,
                           std::string("a chunk's storage does not fit this address space: ") +
                               (is_input ? "input" : "output") + " slot " + std::to_string(slot) +
                               " holds [" + extents + "] elements of " +
                               std::to_string(tensor_run::dtype_size(spec.m_dtype)) +
                               " bytes beside the chunk's other slots; smaller extents (an Async "
                               "contract's window_max, or the spec's window) bound it");
    };
    const auto stored = [](const std::vector<bool>& state, size_t slot) {
        return slot >= state.size() || !state[slot];
    };
    size_t total = 0;
    const auto sizes_of = [&](bool is_input,
                              const std::vector<capi::DerivedSpec>& specs,
                              const std::vector<bool>& state) {
        std::vector<size_t> bytes(specs.size(), 0);
        for (size_t slot = 0; slot < specs.size(); ++slot) {
            if (!stored(state, slot)) { continue; }
            const std::optional<size_t> count =
                tensor_run::bytes_of(specs[slot].m_dims, specs[slot].m_dtype);
            const std::optional<size_t> padded =
                count.has_value() ? tensor_run::padded(*count, alignment) : std::nullopt;
            if (!padded.has_value() || *padded > SIZE_MAX - total) {
                throw refuse(is_input, slot, specs[slot]);
            }
            total += *padded;
            bytes[slot] = *count;
        }
        return bytes;
    };
    const std::vector<size_t> input_sizes = sizes_of(true, inputs, input_state);
    const std::vector<size_t> output_sizes = sizes_of(false, outputs, output_state);
    // The storage zeroes the block and starts it on the boundary: every buffer starts at zeros,
    // on the chunk's alignment.
    m_block = ChunkBlock(storage, total, alignment);
    size_t offset = 0;
    // The spec's rank, extents and dtype over the slot's buffer, all-zero strides; a State
    // slot's descriptor has the shape and the dtype and no memory until the processor runner
    // binds it over its pair.
    const auto side = [&](const std::vector<capi::DerivedSpec>& specs,
                          const std::vector<bool>& state,
                          const std::vector<size_t>& sizes,
                          std::vector<anira_tensor>& tensors,
                          std::vector<std::span<std::byte>>& buffers) {
        tensors.assign(specs.size(), anira_tensor{});
        buffers.assign(specs.size(), std::span<std::byte>{});
        for (size_t slot = 0; slot < specs.size(); ++slot) {
            const std::vector<int64_t>& dims = specs[slot].m_dims;
            std::byte* data = nullptr;
            if (stored(state, slot)) {
                data = m_block.data() + offset;
                buffers[slot] = std::span<std::byte>(data, sizes[slot]);
                // Checked in sizes_of: the round-up fits, and so does the running sum.
                offset += tensor_run::padded(sizes[slot], alignment).value_or(0);
            }
            anira_tensor_init_host(&tensors[slot],
                                   data,
                                   specs[slot].m_dtype,
                                   static_cast<uint32_t>(dims.size()),
                                   dims.data());
        }
    };
    side(inputs, input_state, input_sizes, m_input_tensors, m_input_bytes);
    side(outputs, output_state, output_sizes, m_output_tensors, m_output_bytes);
}

void SessionElement::ThreadSafeStruct::zero_inputs() noexcept {
    for (const std::span<std::byte> buffer : m_input_bytes) {
        if (!buffer.empty()) { std::memset(buffer.data(), 0, buffer.size()); }
    }
}

void SessionElement::ThreadSafeStruct::zero_outputs() noexcept {
    for (const std::span<std::byte> buffer : m_output_bytes) {
        if (!buffer.empty()) { std::memset(buffer.data(), 0, buffer.size()); }
    }
}

size_t SessionElement::num_inputs() const noexcept {
    return m_derived.m_inputs.size();
}

size_t SessionElement::num_outputs() const noexcept {
    return m_derived.m_outputs.size();
}

size_t SessionElement::input_hop(size_t slot) const noexcept {
    return static_cast<size_t>(m_derived.m_inputs[slot].m_hop);
}

size_t SessionElement::output_hop(size_t slot) const noexcept {
    return static_cast<size_t>(m_derived.m_outputs[slot].m_hop);
}

size_t SessionElement::input_hop_at(size_t slot, int64_t anchor_hop) const noexcept {
    return static_cast<size_t>(capi::hop_at_anchor_hop(m_derived.m_inputs[slot], anchor_hop));
}

size_t SessionElement::output_hop_at(size_t slot, int64_t anchor_hop) const noexcept {
    return static_cast<size_t>(capi::hop_at_anchor_hop(m_derived.m_outputs[slot], anchor_hop));
}

std::optional<int64_t> SessionElement::input_anchor_elements(size_t slot,
                                                             size_t elements) const noexcept {
    const capi::DerivedSpec& spec = m_derived.m_inputs[slot];
    if (spec.m_follow_den <= 0 || spec.m_follow_num <= 0) { return std::nullopt; }
    // In two parts, the whole multiples of num and the rest, so that no product passes int64
    // before the bound caps it.
    const auto num = static_cast<uint64_t>(spec.m_follow_num);
    const auto den = static_cast<uint64_t>(spec.m_follow_den);
    const uint64_t whole = elements / num;
    constexpr auto k_most = static_cast<uint64_t>(INT64_MAX);
    if (whole >= k_most / den) { return INT64_MAX; }
    const uint64_t covered = (whole * den) + ((elements % num) * den / num);
    return static_cast<int64_t>(std::min(covered, k_most));
}

void SessionElement::shape_chunk(ThreadSafeStruct& chunk,
                                 int64_t anchor_hop) const noexcept ANIRA_NONBLOCKING {
    chunk.m_anchor_hop = anchor_hop;
    if (m_hard_stream == nullptr) { return; }
    // Where the calls vary every Streamed slot follows the anchor hop (capi::check_own_hops) on a
    // dynamic Time axis (a flexible window), whose extent is the chunk's window.
    const capi::CallAnchorHops& calls = m_hard_stream->m_call_hops;
    const auto side = [&calls, anchor_hop](const std::vector<capi::DerivedSpec>& specs,
                                           std::vector<anira_tensor>& tensors) noexcept {
        for (size_t slot = 0; slot < specs.size() && slot < tensors.size(); ++slot) {
            const capi::DerivedSpec& spec = specs[slot];
            if (const std::optional<size_t> time = calls.varying_time_axis(spec)) {
                tensors[slot].shape[*time] = capi::window_at_anchor_hop(spec, anchor_hop);
            }
        }
    };
    side(m_derived.m_inputs, chunk.m_input_tensors);
    side(m_derived.m_outputs, chunk.m_output_tensors);
}

size_t SessionElement::input_channels(size_t slot) const noexcept {
    return static_cast<size_t>(m_derived.m_inputs[slot].m_channels);
}

size_t SessionElement::output_channels(size_t slot) const noexcept {
    return static_cast<size_t>(m_derived.m_outputs[slot].m_channels);
}

bool SessionElement::reference_is_input() const noexcept {
    return m_derived.m_anchor_is_input;
}

size_t SessionElement::reference_slot() const noexcept {
    return m_derived.m_anchor_index;
}

bool SessionElement::stateful() const noexcept {
    return m_derived.m_stateful;
}

anira_execution SessionElement::execution() const noexcept {
    // The execution the handler's prepare resolved, in the snapshot the Hard stream reads.
    return execution_under(m_hard_stream != nullptr ? &m_hard_stream->m_contract : nullptr);
}

anira_execution SessionElement::execution_under(const capi::HardContract* hard) noexcept {
    return hard != nullptr ? hard->m_execution : ANIRA_EXECUTION_WORKER;
}

bool SessionElement::on_driver_thread() const noexcept {
    return capi::runs_on_driver_thread(execution());
}

bool SessionElement::uses_inference_threads() const noexcept {
    return capi::uses_inference_threads(execution());
}

bool SessionElement::inference_threads_run_own_executor() const noexcept {
    return stateful() && !on_driver_thread();
}

bool SessionElement::one_chunk_at_a_time() const noexcept {
    return (m_hard_stream != nullptr || m_jobs != nullptr) && inference_threads_run_own_executor();
}

void SessionElement::install_jobs(std::unique_ptr<scheduler::JobTable> jobs) {
    assert(m_hard_stream == nullptr && "an Async session has no Hard stream");
    jobs->add_plan_readers(m_plan_table);
    m_jobs = std::move(jobs);
}

bool SessionElement::claim_job_chunk(uint32_t& entry) noexcept ANIRA_NONBLOCKING {
    // The count first: a claim within it finds a free chunk in the pool below, whichever thread
    // freed which one.
    uint32_t free = m_free_job_chunks.load(std::memory_order::seq_cst);
    do {
        if (free == 0) { return false; }
    } while (!m_free_job_chunks.compare_exchange_weak(free,
                                                      free - 1,
                                                      std::memory_order::seq_cst,
                                                      std::memory_order::seq_cst));
    for (;;) {
        for (const std::shared_ptr<ThreadSafeStruct>& chunk : m_struct_pool) {
            bool was_free = true;
            if (chunk->m_free.compare_exchange_strong(was_free,
                                                      false,
                                                      std::memory_order::acquire,
                                                      std::memory_order::relaxed)) {
                entry = chunk->m_entry;
                return true;
            }
        }
        // The count said one is free: a releaser stores its chunk free before it counts it,
        // so the scan finds one; another claimer that took the chunk this scan saw took it
        // within its own count. Never reached with the counts as they are.
    }
}

void SessionElement::release_job_chunk(uint32_t entry) noexcept ANIRA_NONBLOCKING {
    // The chunk free before it counts (claim_job_chunk's scan relies on it), the count
    // sequentially consistent: the look that follows (the run list's any_startable) and a pick
    // see one another.
    m_struct_pool[entry]->m_free.store(true, std::memory_order::release);
    m_free_job_chunks.fetch_add(1, std::memory_order::seq_cst);
}

bool SessionElement::own_executor() const noexcept {
    return stateful() || on_driver_thread();
}

size_t SessionElement::output_model_latency(size_t slot) const noexcept {
    return slot < m_internal_latency.size() ? m_internal_latency[slot] : 0;
}

void SessionElement::clear() {
    // Wait-free: NO quiesce is required, so inference threads may still be mid-inference
    // on this session's in-flight structs. We therefore reset only state the audio
    // thread owns exclusively right now:
    //   - the Hard stream's rings, timestamp bookkeeping and latency priming
    //     (HardStream::clear, audio-thread only), and
    //   - the internals of structs that are currently FREE.
    // In-flight structs (m_free == false) are left entirely untouched. The generation
    // bump in Core::reset_session() makes their eventual result be ignored
    // (the generation guard of Core::collect_next) and Core::reclaim_stale_structs()
    // (run from new_data_submitted) reclaims them once the worker publishes completion.
    if (m_hard_stream != nullptr) { m_hard_stream->clear(); }

    for (auto& inference : m_struct_pool) {
        // Only a free struct is exclusively ours to reset; skip anything a worker may
        // still be reading/writing.
        if (!inference->m_free.load(std::memory_order_acquire)) { continue; }
        // The word alone, never its semaphore: a count left there by a waiter that gave up
        // costs the next waiter one spurious wake (CompletionWord).
        inference->m_completion.reset();
        inference->m_time_stamp = 0;
        inference->zero_inputs();
        inference->zero_outputs();
    }
}

void SessionElement::complete_with_zeros(
    const std::shared_ptr<ThreadSafeStruct>& thread_safe_struct) noexcept {
    // The chunk is not run (its ring had no room, its session is not running, an offer's
    // sequence wrapped onto another plan, or its block was already missed: a pass-over). Completing
    // it with zeroed output keeps the stream time-aligned: the output side consumes it at its
    // correct position like any other and frees the struct, it just yields silence for this chunk.
    // noexcept: a memset, plain stores, and the done signal (the completion word's fetch_or,
    // and the semaphore's release for a registered waiter, see anira::Semaphore). What the
    // caller gives back behind a drop (an instance, a session's hold) therefore always goes back.
    thread_safe_struct->zero_outputs();
    thread_safe_struct->m_completed_as_zeros = true;  // before the done signal
    // The chunk's count on its plan slot goes back here while the chunk is the caller's: the
    // driver thread's, or an inference thread's that claimed it through a hybrid offer and drops
    // it (InferenceThread::run_taken, a sequence that wrapped onto another plan). Nothing for a
    // chunk an inference thread took off its slot first: that thread gives the count back at its
    // end.
    thread_safe_struct->leave_slot();
    thread_safe_struct->m_completion.complete();
}

SessionElement::ThreadSafeStruct* SessionElement::offer_chunk(uint32_t entry,
                                                              uint32_t sequence) const noexcept {
    if (!m_initialized.load(std::memory_order::seq_cst) || entry >= m_struct_pool.size()) {
        return nullptr;
    }
    ThreadSafeStruct& chunk = *m_struct_pool[entry];
    return chunk.m_completion.unclaimed(sequence) ? &chunk : nullptr;
}

void SessionElement::prepare() {
    prepare(CustomLatencies{}, RingDtypes{});
}

void SessionElement::prepare(const CustomLatencies& custom_latencies,
                             const RingDtypes& ring_dtypes) {
    // The Hard stream first: its latency sizes the pool (twice the steady-state bound) and its
    // rings. An Async session runs its table's parallel chunks. A session with neither part
    // runs one chunk per instance, the parallel inferences it is sized for.
    if (m_hard_stream != nullptr) {
        m_num_structs = m_hard_stream->prepare(custom_latencies, ring_dtypes);
    } else if (m_jobs != nullptr) {
        m_num_structs = m_jobs->parallel();
    } else {
        m_num_structs = m_num_instances;
    }

    // Create the session's struct pool, each struct with its storage and the
    // descriptors of its tensors over it, and its position in the pool, the chunk's entry. A
    // State slot gets no storage: its port's pair is bound per inference.
    m_struct_pool.clear();

    const auto state_slots = [](const capi::Ports& ports) {
        std::vector<bool> state(ports.size(), false);
        for (size_t slot = 0; slot < ports.size(); ++slot) {
            state[slot] = std::holds_alternative<capi::StatePort>(ports[slot]);
        }
        return state;
    };
    const std::vector<bool> input_state = state_slots(m_processor.input_ports());
    const std::vector<bool> output_state = state_slots(m_processor.output_ports());

    // Every chunk's buffers start on the boundary the session's engines need to bind them in
    // place: the largest any plan's engine asks for (engine::Loaded::buffer_alignment).
    size_t alignment = engine::Loaded::k_default_buffer_alignment;
    for (const std::shared_ptr<PlanSlot>& plan : m_plans) {
        if (plan != nullptr && plan->m_loaded != nullptr) {
            alignment = std::max(alignment, plan->m_loaded->buffer_alignment());
        }
    }
    m_chunk_alignment = alignment;
    // Every chunk holds the largest window a call runs (D22): where the calls vary in length, a
    // Streamed slot's Time extent at the largest anchor hop a call can hold, which is also the
    // template of the engines' load (model_of_row); else the extents as derived. A chunk is shaped
    // for its own anchor hop where it is formed (shape_chunk).
    const capi::CallAnchorHops calls =
        m_hard_stream != nullptr ? m_hard_stream->m_call_hops : capi::CallAnchorHops{};
    std::vector<capi::DerivedSpec> inputs = m_derived.m_inputs;
    std::vector<capi::DerivedSpec> outputs = m_derived.m_outputs;
    for (std::vector<capi::DerivedSpec>* side : {&inputs, &outputs}) {
        for (capi::DerivedSpec& spec : *side) {
            if (const std::optional<size_t> time = calls.varying_time_axis(spec)) {
                spec.m_dims[*time] = capi::window_at_anchor_hop(spec, calls.m_largest);
            }
        }
    }
    // An Async session's chunk holds every slot at its effective maximum (a Time axis the job
    // sets), and nothing of a slot without storage (an unbounded Time axis, a data-dependent
    // output, a Buffer input under the edge cost ANIRA_EDGE_ZERO_COPY: scheduler::JobSlot): one
    // axis of extent 0. Every job shapes the descriptors it runs with.
    if (m_jobs != nullptr) {
        const auto storage_of = [](const std::vector<scheduler::JobSlot>& slots,
                                   std::vector<capi::DerivedSpec>& specs) {
            for (size_t slot = 0; slot < specs.size() && slot < slots.size(); ++slot) {
                specs[slot].m_dims = slots[slot].has_storage() ? slots[slot].m_storage_dims
                                                               : std::vector<int64_t>{0};
            }
        };
        storage_of(m_jobs->form().m_inputs, inputs);
        storage_of(m_jobs->form().m_outputs, outputs);
    }
    for (size_t i = 0; i < m_num_structs; ++i) {
        m_struct_pool.emplace_back(std::make_shared<ThreadSafeStruct>(inputs,
                                                                      outputs,
                                                                      input_state,
                                                                      output_state,
                                                                      host_chunk_storage(),
                                                                      alignment));
        m_struct_pool.back()->m_entry = static_cast<uint32_t>(i);
        m_struct_pool.back()->m_anchor_hop = calls.m_largest;
        // An Async chunk's views, one per slot (JobTable::run fills them per window).
        if (m_jobs != nullptr) {
            m_struct_pool.back()->m_input_views.resize(inputs.size());
            m_struct_pool.back()->m_output_views.resize(outputs.size());
        }
    }
    // Every chunk of an Async session's pool is free (claim_job_chunk).
    m_free_job_chunks.store(m_jobs != nullptr ? static_cast<uint32_t>(m_num_structs) : 0U,
                            std::memory_order::seq_cst);

    // The first inference of the new session is the first of a new stream: the engine of each
    // stateful plan resets before its own first one. The state epoch starts over with
    // it: no chunk has been formed, so the stream's first one is no variant switch.
    for (const std::shared_ptr<PlanSlot>& plan : m_plans) {
        if (plan == nullptr) { continue; }  // an index whose plan was taken out
        plan->m_engine_generation = k_no_generation;
        plan->m_engine_state_epoch = 0;
    }
    m_state_epoch = 0;
    m_last_variant = k_no_variant;
    // The plan the stream starts on: the selection as it stands (the C handler selected its
    // initial plan before this prepare).
    m_applied_plan = m_current_plan.load(std::memory_order_relaxed);
}

}  // namespace anira
