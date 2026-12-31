#include "JobTable.h"

#include <anira/abi/core.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <tanh/core/threading/RCU.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "../capi/port.h"
#include "../capi/processor.h"
#include "../engines/Adapter.h"  // IWYU pragma: keep (the complete StopSignal and Loaded)
#include "../utils/RcuReaderSlot.h"
#include "../utils/RealtimeSanitizer.h"
#include "Core.h"
#include "SessionElement.h"
#include "TensorRun.h"

#if !defined(__EMSCRIPTEN__)
#include "../utils/NativeSemaphore.h"
#endif

namespace anira::scheduler {

// ==== the host tensors of a job ===============================================================

namespace job_tensor {

bool is_empty(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING {
    for (uint32_t axis = 0; axis < tensor.ndim && axis < ANIRA_MAX_RANK; ++axis) {
        if (tensor.shape[axis] == 0) { return true; }
    }
    return false;
}

std::array<int64_t, ANIRA_MAX_RANK> strides_of(const anira_tensor& tensor) noexcept
    ANIRA_NONBLOCKING {
    std::array<int64_t, ANIRA_MAX_RANK> strides{};
    const uint32_t ndim = tensor.ndim < ANIRA_MAX_RANK ? tensor.ndim : ANIRA_MAX_RANK;
    const bool planar = tensor_run::is_planar(tensor);
    // An axis of one element is never stepped: its stride is 1, whatever the descriptor says
    // (submit bounds the strides of the others).
    if (has_strides(tensor)) {
        for (uint32_t axis = 0; axis < ndim; ++axis) {
            strides.at(axis) = tensor.shape[axis] > 1 ? tensor.strides[axis] : 1;
        }
    } else {
        // Packed row-major over the shape, inside each plane under PLANAR.
        int64_t step = 1;
        for (uint32_t axis = ndim; axis-- > (planar ? 1U : 0U);) {
            strides.at(axis) = step;
            step *= tensor.shape[axis];
        }
    }
    if (planar && ndim > 0) { strides.at(0) = 0; }
    return strides;
}

bool has_strides(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING {
    const uint32_t ndim = tensor.ndim < ANIRA_MAX_RANK ? tensor.ndim : ANIRA_MAX_RANK;
    for (uint32_t axis = tensor_run::is_planar(tensor) ? 1U : 0U; axis < ndim; ++axis) {
        if (tensor.strides[axis] != 0) { return true; }
    }
    return false;
}

bool conforms(const anira_tensor& tensor, size_t alignment) noexcept ANIRA_NONBLOCKING {
    if (tensor_run::is_planar(tensor)) { return false; }
    // Packed: every stride the packed one (all-zero strides are).
    const std::array<int64_t, ANIRA_MAX_RANK> strides = strides_of(tensor);
    int64_t step = 1;
    for (uint32_t axis = tensor.ndim; axis-- > 0;) {
        // An axis of one element is never stepped: any stride is packed there.
        if (tensor.shape[axis] != 1 && strides.at(axis) != step) { return false; }
        step *= tensor.shape[axis];
    }
    const auto address = reinterpret_cast<uintptr_t>(first_element(tensor));  // NOLINT
    return alignment == 0 || address % alignment == 0;
}

void* first_element(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING {
    return static_cast<unsigned char*>(tensor.handle.host.ptr) + tensor.byte_offset;
}

namespace {

/// The address of the element at `index` (one entry per axis) of a host tensor described by
/// `strides` (strides_of).
unsigned char* element_at(const anira_tensor& tensor,
                          const std::array<int64_t, ANIRA_MAX_RANK>& strides,
                          const std::array<int64_t, ANIRA_MAX_RANK>& index,
                          size_t element_size) noexcept ANIRA_NONBLOCKING {
    unsigned char* base = nullptr;
    if (tensor_run::is_planar(tensor)) {
        base = static_cast<unsigned char*>(tensor.handle.planes.ptrs[index.at(0)]);
    } else {
        base = static_cast<unsigned char*>(tensor.handle.host.ptr);
    }
    base += tensor.byte_offset;
    int64_t offset = 0;
    for (uint32_t axis = 0; axis < tensor.ndim; ++axis) {
        offset += index.at(axis) * strides.at(axis);
    }
    return base + (offset * static_cast<int64_t>(element_size));
}

}  // namespace

void copy_box(const anira_tensor& from,
              const anira_tensor& to,
              const int64_t* extents,
              size_t element_size) noexcept ANIRA_NONBLOCKING {
    const uint32_t ndim = from.ndim;
    if (ndim == 0) {
        std::memcpy(first_element(to), first_element(from), element_size);
        return;
    }
    for (uint32_t axis = 0; axis < ndim; ++axis) {
        if (extents[axis] <= 0) { return; }
    }
    const std::array<int64_t, ANIRA_MAX_RANK> from_strides = strides_of(from);
    const std::array<int64_t, ANIRA_MAX_RANK> to_strides = strides_of(to);
    const uint32_t last = ndim - 1;
    if (last == 0 && (tensor_run::is_planar(from) || tensor_run::is_planar(to))) {
        // A planar tensor of rank 1: every element is a plane of its own.
        std::array<int64_t, ANIRA_MAX_RANK> index{};
        for (int64_t i = 0; i < extents[0]; ++i) {
            index.at(0) = i;
            std::memcpy(element_at(to, to_strides, index, element_size),
                        element_at(from, from_strides, index, element_size),
                        element_size);
        }
        return;
    }
    const auto run = static_cast<size_t>(extents[last]);
    // An odometer over every axis but the last; the last one is one run per step.
    std::array<int64_t, ANIRA_MAX_RANK> index{};
    for (;;) {
        tensor_run::copy_run(element_at(to, to_strides, index, element_size),
                             to_strides.at(last),
                             element_at(from, from_strides, index, element_size),
                             from_strides.at(last),
                             run,
                             element_size);
        uint32_t axis = last;
        for (;;) {
            if (axis == 0) { return; }
            --axis;
            if (++index.at(axis) < extents[axis]) { break; }
            index.at(axis) = 0;
        }
    }
}

}  // namespace job_tensor

namespace {

/// The cycle of generations (1 to 0xffff: 0 is skipped).
constexpr uint32_t k_generations = 0xffffU;

constexpr uint32_t word_of(uint32_t generation, JobState state) noexcept {
    return (generation << JobTable::k_generation_shift) | static_cast<uint32_t>(state);
}

constexpr uint32_t slot_of_head(uint64_t head) noexcept {
    return static_cast<uint32_t>(head & 0xffffffffULL);
}

constexpr uint64_t head_of(uint64_t previous, uint32_t slot) noexcept {
    return (((previous >> 32) + 1) << 32) | slot;
}

}  // namespace

JobTable::JobTable(JobForm form,
                   uint32_t parallel,
                   uint32_t max_tickets,
                   uint16_t first_generation,
                   anira_handler* handler)
    : m_form(std::move(form))
    , m_handler(handler)
    , m_parallel(parallel)
    , m_max_tickets(max_tickets)
    , m_first_generation(first_generation == 0 ? 1U : first_generation) {
    const size_t num_inputs = m_form.m_inputs.size();
    const size_t num_outputs = m_form.m_outputs.size();
    const uint32_t generation = m_first_generation;
    // NOLINTBEGIN(modernize-avoid-c-arrays) every array is sized here, once
    m_records = std::make_unique<JobRecord[]>(m_max_tickets);
    for (uint32_t slot = 0; slot < m_max_tickets; ++slot) {
        JobRecord& record = m_records[slot];
        record.m_inputs = std::make_unique<anira_tensor[]>(num_inputs);
        record.m_outputs = std::make_unique<anira_tensor[]>(num_outputs);
        record.m_input_binding = std::make_unique<JobBinding[]>(num_inputs);
        record.m_output_binding = std::make_unique<JobBinding[]>(num_outputs);
        record.m_input_run = std::make_unique<int64_t[]>(num_inputs);
        record.m_output_run = std::make_unique<int64_t[]>(num_outputs);
        record.m_input_released = std::make_unique<std::atomic<uint8_t>[]>(num_inputs);
        record.m_output_extent = std::make_unique<std::atomic<int64_t>[]>(num_outputs);
        record.m_word.store(word_of(generation, JobState::Free), std::memory_order::relaxed);
        // The free stack holds every slot, the lowest on top.
        record.m_next_free.store(slot + 1 < m_max_tickets ? slot + 1 : k_none,
                                 std::memory_order::relaxed);
    }
    m_store_claims = std::make_unique<std::atomic<bool>[]>(num_inputs);
    // NOLINTEND(modernize-avoid-c-arrays)
    m_free_head.store(m_max_tickets > 0 ? 0U : k_none, std::memory_order::release);
}

std::optional<uint32_t> JobTable::claim() noexcept ANIRA_NONBLOCKING {
    uint64_t head = m_free_head.load(std::memory_order::acquire);
    uint32_t top = 0;
    for (;;) {
        top = slot_of_head(head);
        if (top == k_none) { return std::nullopt; }
        // A slot another submit popped meanwhile changed the head's count: the swap below fails.
        const uint32_t next = m_records[top].m_next_free.load(std::memory_order::relaxed);
        if (m_free_head.compare_exchange_weak(head,
                                              head_of(head, next),
                                              std::memory_order::acq_rel,
                                              std::memory_order::acquire)) {
            break;
        }
    }
    JobRecord& record = m_records[top];
    const uint32_t generation = generation_of_word(record.m_word.load(std::memory_order::relaxed));
    record.m_word.store(word_of(generation, JobState::Claimed), std::memory_order::relaxed);
    // The writer's side of an accessor's two looks (a seqlock's): the claimer's writes of the
    // record's fields come behind this fence, so an accessor of the record's earlier ticket that
    // read one of them, and then its acquire fence, finds the word changed at its second look.
    std::atomic_thread_fence(std::memory_order::release);
    return top;
}

anira_ticket JobTable::ticket_of_claimed(uint32_t slot) const noexcept ANIRA_NONBLOCKING {
    const uint32_t word = m_records[slot].m_word.load(std::memory_order::relaxed);
    return (generation_of_word(word) << k_generation_shift) | slot;
}

void JobTable::publish(uint32_t slot) noexcept ANIRA_NONBLOCKING {
    m_submitted.fetch_add(1, std::memory_order::relaxed);
    m_open.fetch_add(1, std::memory_order::relaxed);
    m_pending.fetch_add(1, std::memory_order::relaxed);
    JobRecord& record = m_records[slot];
    const uint32_t generation = generation_of_word(record.m_word.load(std::memory_order::relaxed));
    // The record's fields happen before an inference thread's start() and an accessor's look.
    record.m_word.store(word_of(generation, JobState::Queued), std::memory_order::release);
}

void JobTable::give_back(uint32_t slot) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    const uint32_t generation = generation_of_word(record.m_word.load(std::memory_order::relaxed));
    record.m_word.store(word_of(generation, JobState::Free), std::memory_order::relaxed);
    push_free(slot);
}

void JobTable::unpublish(uint32_t slot) noexcept ANIRA_NONBLOCKING {
    const JobRecord& record = m_records[slot];
    if (SessionElement::PlanSlot* plan = record.m_plan_slot) { plan->release_chunk(); }
    m_submitted.fetch_sub(1, std::memory_order::relaxed);
    m_open.fetch_sub(1, std::memory_order::relaxed);
    m_pending.fetch_sub(1, std::memory_order::relaxed);
    m_refused.fetch_add(1, std::memory_order::relaxed);
    give_back(slot);
}

void JobTable::push_free(uint32_t slot) noexcept ANIRA_NONBLOCKING {
    uint64_t head = m_free_head.load(std::memory_order::relaxed);
    for (;;) {
        m_records[slot].m_next_free.store(slot_of_head(head), std::memory_order::relaxed);
        if (m_free_head.compare_exchange_weak(head,
                                              head_of(head, slot),
                                              std::memory_order::release,
                                              std::memory_order::relaxed)) {
            return;
        }
    }
}

uint16_t JobTable::first_generation_after() const noexcept {
    // Each slot's distance from the first generation, on the cycle that skips 0; the next table
    // starts one past the farthest.
    uint32_t farthest = 0;
    for (uint32_t slot = 0; slot < m_max_tickets; ++slot) {
        const uint32_t generation =
            generation_of_word(m_records[slot].m_word.load(std::memory_order::relaxed));
        const uint32_t distance = (generation + k_generations - m_first_generation) % k_generations;
        farthest = std::max(farthest, distance);
    }
    return static_cast<uint16_t>(((m_first_generation - 1U + farthest + 1U) % k_generations) + 1U);
}

void JobTable::free_slot(uint32_t slot) noexcept ANIRA_NONBLOCKING {
    m_open.fetch_sub(1, std::memory_order::relaxed);
    push_free(slot);
}

JobTable::Start JobTable::start(uint32_t slot, uint32_t generation) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    uint32_t word = record.m_word.load(std::memory_order::acquire);
    for (;;) {
        if (generation_of_word(word) != generation ||
            state_of(word) != static_cast<uint32_t>(JobState::Queued)) {
            return Start::Gone;
        }
        if ((word & k_cancel) != 0U) { return Start::Cancelled; }
        const uint32_t running = (word & ~k_state_mask) | static_cast<uint32_t>(JobState::Running);
        if (record.m_word.compare_exchange_weak(word,
                                                running,
                                                std::memory_order::acq_rel,
                                                std::memory_order::acquire)) {
            record.m_start_ms.store(anira_now_ms(), std::memory_order::relaxed);
            return Start::Run;
        }
    }
}

void JobTable::end(uint32_t slot, anira_ticket_status status) noexcept ANIRA_NONBLOCKING {
    const EndWake wake = end_record(slot, status);
    if (wake.m_fn != nullptr) { wake.m_fn(m_handler, wake.m_ticket, status, wake.m_user_data); }
}

JobTable::EndWake JobTable::end_record(uint32_t slot,
                                       anira_ticket_status status) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    record.m_status.store(static_cast<uint32_t>(status), std::memory_order::relaxed);
    record.m_end_ms.store(anira_now_ms(), std::memory_order::relaxed);
    m_pending.fetch_sub(1, std::memory_order::relaxed);
    switch (status) {
        case ANIRA_TICKET_DONE: m_done.fetch_add(1, std::memory_order::relaxed); break;
        case ANIRA_TICKET_LATE: m_late.fetch_add(1, std::memory_order::relaxed); break;
        case ANIRA_TICKET_CANCELLED: m_cancelled.fetch_add(1, std::memory_order::relaxed); break;
        case ANIRA_TICKET_FAILED:
        case ANIRA_TICKET_PENDING:
        case ANIRA_TICKET_STATUS_FORCE32: m_failed.fetch_add(1, std::memory_order::relaxed); break;
    }
    // The wake and its pair, read now: behind the transition a close and a new submit may reuse
    // the record.
    EndWake wake{.m_fn = record.m_on_end, .m_user_data = record.m_on_end_user_data};
    // The end order, released: a listing that reads it, then its acquire fence, finds the word
    // moved on at its second look when the order is a later job's of the slot (ended()).
    record.m_end_order.store(m_next_end.fetch_add(1, std::memory_order::relaxed),
                             std::memory_order::release);
    // Counted ended and open ahead of the transition: a close that reads the ticket ended
    // uncounts it behind, so the level never reads low while an ended ticket is open (a close's
    // decrement cannot come first and hide another ticket); it reads high for a moment, which a
    // waiter answers by finding the list empty and waiting again.
    m_ended_open.fetch_add(1, std::memory_order::seq_cst);
    uint32_t word = record.m_word.load(std::memory_order::relaxed);
    for (;;) {
        const uint32_t generation = generation_of_word(word);
        wake.m_ticket = (generation << k_generation_shift) | slot;
        if ((word & k_closed) != 0U) {
            // A ticket the host closed while its job was pending: its slot frees now.
            if (record.m_word.compare_exchange_weak(
                    word,
                    word_of(next_generation(generation), JobState::Free),
                    std::memory_order::acq_rel,
                    std::memory_order::relaxed)) {
                // Never ENDED and open: the count taken ahead goes back.
                m_ended_open.fetch_sub(1, std::memory_order::seq_cst);
                free_slot(slot);
                break;
            }
            continue;
        }
        // Everything the job wrote (its status, its times, its end order, its outputs) happens
        // before a look that reads it ended (release).
        if (record.m_word.compare_exchange_weak(word,
                                                word_of(generation, JobState::Ended),
                                                std::memory_order::release,
                                                std::memory_order::relaxed)) {
            break;
        }
    }
    signal_end();
    return wake;
}

void JobTable::signal_end() noexcept ANIRA_NONBLOCKING {
    // The count of ends first, then the places asleep (wait_for_end()).
    m_end_count.fetch_add(1, std::memory_order::seq_cst);
#if !defined(__EMSCRIPTEN__)
    uint64_t asleep = m_wait_asleep.load(std::memory_order::seq_cst);
    if (asleep == 0) { return; }
    // One post per waiter asleep, each on its own semaphore: a system call per sleeper, outside
    // RealtimeSanitizer's scope (the posts alone).
    const anira::detail::RtsanExempt waking;
    for (; asleep != 0; asleep &= asleep - 1) {
        const auto place = static_cast<size_t>(std::countr_zero(asleep));
        if (anira::detail::NativeSemaphore* signal =
                m_wait_signals.at(place).load(std::memory_order::acquire)) {
            signal->release();
        }
    }
#endif
}

std::optional<uint32_t> JobTable::claim_wait_place() noexcept {
#if !defined(__EMSCRIPTEN__)
    uint64_t owned = m_wait_owned.load(std::memory_order::relaxed);
    for (;;) {
        if (owned == ~uint64_t{0}) { return std::nullopt; }
        const auto place = static_cast<uint32_t>(std::countr_one(owned));
        if (!m_wait_owned.compare_exchange_weak(owned,
                                                owned | (uint64_t{1} << place),
                                                std::memory_order::acquire,
                                                std::memory_order::relaxed)) {
            continue;
        }
        // The place's first owner makes its semaphore; every later owner finds it (the
        // previous owner's give-back released it).
        if (m_wait_signals.at(place).load(std::memory_order::relaxed) == nullptr) {
            try {
                m_wait_storage.at(place) = std::make_unique<anira::detail::NativeSemaphore>(0);
            } catch (...) {
                give_back_wait_place(place);
                return std::nullopt;
            }
            // Released for an end that reads the place asleep (signal_end()).
            m_wait_signals.at(place).store(m_wait_storage.at(place).get(),
                                           std::memory_order::release);
        }
        return place;
    }
#else
    return std::nullopt;
#endif
}

void JobTable::give_back_wait_place(uint32_t place) noexcept {
    m_wait_owned.fetch_and(~(uint64_t{1} << place), std::memory_order::release);
}

JobTable::Ended JobTable::ended(anira_ticket* out,
                                uint32_t capacity) const noexcept ANIRA_NONBLOCKING {
    Ended listed;
    uint64_t after = 0;
    for (;;) {
        uint64_t earliest = UINT64_MAX;
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        for (uint32_t slot = 0; slot < m_max_tickets; ++slot) {
            const JobRecord& record = m_records[slot];
            const uint32_t word = record.m_word.load(std::memory_order::acquire);
            if (state_of(word) != static_cast<uint32_t>(JobState::Ended)) { continue; }
            const uint64_t order = record.m_end_order.load(std::memory_order::relaxed);
            // The order belongs to the job the word named: the slot was not closed and reused
            // between the two looks (a seqlock's second look, as an accessor's).
            std::atomic_thread_fence(std::memory_order::acquire);
            if (record.m_word.load(std::memory_order::relaxed) != word) { continue; }
            if (order > after && order < earliest) {
                earliest = order;
                ticket = (generation_of_word(word) << k_generation_shift) | slot;
            }
        }
        if (ticket == ANIRA_TICKET_INVALID) { return listed; }
        if (listed.m_written == capacity) {
            listed.m_more = true;
            return listed;
        }
        out[listed.m_written++] = ticket;
        after = earliest;
    }
}

uint32_t JobTable::count_ended() const noexcept ANIRA_NONBLOCKING {
    uint32_t count = 0;
    for (uint32_t slot = 0; slot < m_max_tickets; ++slot) {
        if (state_of(m_records[slot].m_word.load(std::memory_order::acquire)) ==
            static_cast<uint32_t>(JobState::Ended)) {
            ++count;
        }
    }
    return count;
}

namespace {

#ifdef ANIRA_TEST_SEAMS
std::atomic<void (*)(void*)> s_wait_seam{nullptr};
std::atomic<void*> s_wait_seam_context{nullptr};
#endif

}  // namespace

void JobTable::set_wait_seam([[maybe_unused]] void (*seam)(void* context),
                             [[maybe_unused]] void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_wait_seam_context.store(context, std::memory_order::relaxed);
    s_wait_seam.store(seam, std::memory_order::release);
#endif
}

void JobTable::at_wait_seam() noexcept {
#ifdef ANIRA_TEST_SEAMS
    if (void (*seam)(void*) = s_wait_seam.load(std::memory_order::acquire)) {
        seam(s_wait_seam_context.load(std::memory_order::relaxed));
    }
#endif
}

uint64_t JobTable::stream_for(bool continue_stream) noexcept ANIRA_NONBLOCKING {
    if (!continue_stream) {
        const uint64_t stream = next_stream();
        m_current_stream.store(stream, std::memory_order::relaxed);
        return stream;
    }
    uint64_t current = m_current_stream.load(std::memory_order::relaxed);
    if (current != 0) { return current; }
    // The table's first job continues nothing: a new stream, unless another submit made one first.
    const uint64_t stream = next_stream();
    if (m_current_stream.compare_exchange_strong(current,
                                                 stream,
                                                 std::memory_order::relaxed,
                                                 std::memory_order::relaxed)) {
        return stream;
    }
    return current;
}

std::optional<uint32_t> JobTable::open_word(anira_ticket ticket) const noexcept ANIRA_NONBLOCKING {
    if (ticket == ANIRA_TICKET_INVALID) { return std::nullopt; }
    const uint32_t slot = slot_of(ticket);
    if (slot >= m_max_tickets) { return std::nullopt; }
    const uint32_t word = m_records[slot].m_word.load(std::memory_order::acquire);
    if (!still_open(ticket, word)) { return std::nullopt; }
    return word;
}

bool JobTable::still_open(anira_ticket ticket, uint32_t word) const noexcept ANIRA_NONBLOCKING {
    const uint32_t state = state_of(word);
    return generation_of_word(word) == generation_of(ticket) &&
           state != static_cast<uint32_t>(JobState::Free) &&
           state != static_cast<uint32_t>(JobState::Claimed) && (word & k_closed) == 0U;
}

anira_status JobTable::cancel(anira_ticket ticket) noexcept ANIRA_NONBLOCKING {
    const std::optional<uint32_t> seen = open_word(ticket);
    if (!seen.has_value()) { return ANIRA_ERROR_TICKET_STALE; }
    JobRecord& record = m_records[slot_of(ticket)];
    uint32_t word = *seen;
    for (;;) {
        if (!still_open(ticket, word)) { return ANIRA_ERROR_TICKET_STALE; }
        if (state_of(word) == static_cast<uint32_t>(JobState::Ended) || (word & k_cancel) != 0U) {
            return ANIRA_OK;
        }
        if (record.m_word.compare_exchange_weak(word,
                                                word | k_cancel,
                                                std::memory_order::acq_rel,
                                                std::memory_order::acquire)) {
            return ANIRA_OK;
        }
    }
}

anira_status JobTable::close(anira_ticket ticket) noexcept ANIRA_NONBLOCKING {
    const std::optional<uint32_t> seen = open_word(ticket);
    if (!seen.has_value()) { return ANIRA_ERROR_TICKET_STALE; }
    const uint32_t slot = slot_of(ticket);
    JobRecord& record = m_records[slot];
    uint32_t word = *seen;
    for (;;) {
        if (!still_open(ticket, word)) { return ANIRA_ERROR_TICKET_STALE; }
        const uint32_t generation = generation_of_word(word);
        if (state_of(word) == static_cast<uint32_t>(JobState::Ended)) {
            if (record.m_word.compare_exchange_weak(
                    word,
                    word_of(next_generation(generation), JobState::Free),
                    std::memory_order::acq_rel,
                    std::memory_order::acquire)) {
                m_ended_open.fetch_sub(1, std::memory_order::seq_cst);
                free_slot(slot);
                return ANIRA_OK;
            }
            continue;
        }
        // Pending: the job may still read or write the host's memory (D29), unless it has none.
        // The flag is read again behind a second look at the word: a close and a new submit may
        // have reused the record since the first, and its flag is then another job's.
        if (record.m_borrows.load(std::memory_order::relaxed)) {
            std::atomic_thread_fence(std::memory_order::acquire);
            if (!still_open(ticket, record.m_word.load(std::memory_order::relaxed))) {
                return ANIRA_ERROR_TICKET_STALE;
            }
            return ANIRA_ERROR_INVALID_STATE;
        }
        if (record.m_word.compare_exchange_weak(word,
                                                word | k_closed,
                                                std::memory_order::acq_rel,
                                                std::memory_order::acquire)) {
            return ANIRA_OK;
        }
    }
}

JobTable::Counts JobTable::counts() const noexcept ANIRA_NONBLOCKING {
    return Counts{.m_submitted = m_submitted.load(std::memory_order::relaxed),
                  .m_refused = m_refused.load(std::memory_order::relaxed),
                  .m_open = m_open.load(std::memory_order::relaxed),
                  .m_pending = m_pending.load(std::memory_order::relaxed),
                  .m_done = m_done.load(std::memory_order::relaxed),
                  .m_late = m_late.load(std::memory_order::relaxed),
                  .m_cancelled = m_cancelled.load(std::memory_order::relaxed),
                  .m_failed = m_failed.load(std::memory_order::relaxed)};
}

void JobTable::add_plan_readers(const thl::RCU<SessionElement::PlanTable>& table) {
    m_plan_readers.reserve(k_plan_readers);
    for (size_t i = 0; i < k_plan_readers; ++i) {
        m_plan_readers.push_back(std::make_unique<RcuReaderSlot<SessionElement::PlanTable>>(table));
    }
}

JobTable::StoreClaim::StoreClaim(JobTable& table, size_t slot) noexcept
    : m_claim(table.m_store_claims[slot]) {
    bool free = false;
    while (!m_claim.compare_exchange_weak(free,
                                          true,
                                          std::memory_order::acquire,
                                          std::memory_order::relaxed)) {
        free = false;
        std::this_thread::yield();
    }
}

JobTable::StoreClaim::~StoreClaim() {
    m_claim.store(false, std::memory_order::release);
}

namespace {

/// Whether a descriptor over a slot's storage stays inside it (a debug check of submit's).
[[maybe_unused]] bool fits_storage(const anira_tensor& model_end,
                                   std::span<std::byte> storage,
                                   size_t element_size) noexcept {
    return static_cast<size_t>(anira_tensor_num_elements(&model_end)) * element_size <=
           storage.size();
}

/// The Time extent a recorded output reports (anira_handler_ticket_output_extent): its Time axis
/// the job set, else its first axis; 1 for a rank-0 tensor.
int64_t reported_extent(const JobSlot& form, const anira_tensor& tensor) noexcept {
    if (tensor.ndim == 0) { return 1; }
    const size_t axis = form.m_time_axis.value_or(0);
    return axis < tensor.ndim ? tensor.shape[axis] : tensor.shape[0];
}

}  // namespace

void JobTable::end_unstarted(uint32_t slot,
                             uint32_t generation,
                             JobError why) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    const uint32_t word = record.m_word.load(std::memory_order::acquire);
    if (generation_of_word(word) != generation ||
        state_of(word) != static_cast<uint32_t>(JobState::Queued)) {
        return;
    }
    if (SessionElement::PlanSlot* plan = record.m_plan_slot) { plan->release_chunk(); }
    // No wake: the control thread that cancels the job, inside a call of the host's own (a
    // prepare, a destroy, a removal of the variant), runs no function of the host's.
    if (why == JobError::Removed) {
        // A job's first cause stands, as everywhere a job ends: a ticket the removal leaves open
        // reads the host's cancel of a job it had cancelled (ANIRA_OK, "cancelled"), and the
        // failure a job's submit found (FAILED, its own error), as the job's start would have
        // ended it (run(): the cancel first). The removal's NOT_FOUND is the cause of the jobs it
        // is the first to end. A quiesce's tickets go stale with its call: its reason is its own.
        if ((word & k_cancel) != 0U) {
            record.m_error_status.store(ANIRA_OK, std::memory_order::relaxed);
            record.m_error.store(static_cast<uint32_t>(JobError::Cancelled),
                                 std::memory_order::relaxed);
            static_cast<void>(end_record(slot, ANIRA_TICKET_CANCELLED));
            return;
        }
        if (record.m_error.load(std::memory_order::relaxed) !=
            static_cast<uint32_t>(JobError::None)) {
            static_cast<void>(end_record(slot, ANIRA_TICKET_FAILED));
            return;
        }
    }
    record.m_error_status.store(
        why == JobError::Removed ? ANIRA_ERROR_NOT_FOUND : ANIRA_ERROR_INVALID_STATE,
        std::memory_order::relaxed);
    record.m_error.store(static_cast<uint32_t>(why), std::memory_order::relaxed);
    static_cast<void>(end_record(slot, ANIRA_TICKET_CANCELLED));
}

SessionElement::PlanSlot* JobTable::queued_plan(uint32_t slot, uint32_t generation) const noexcept
    ANIRA_NONBLOCKING {
    const JobRecord& record = m_records[slot];
    // Acquire: the submitter's stamp, written before its publication, is this thread's to read.
    // A queued job keeps its record until a thread starts it or the control thread ends it.
    const uint32_t word = record.m_word.load(std::memory_order::acquire);
    if (generation_of_word(word) != generation ||
        state_of(word) != static_cast<uint32_t>(JobState::Queued)) {
        return nullptr;
    }
    return record.m_plan_slot;
}

SessionElement::PlanSlot* JobTable::run(SessionElement& session,
                                        uint32_t slot,
                                        uint32_t generation,
                                        SessionElement::ThreadSafeStruct& chunk,
                                        uint32_t executor,
                                        engine::StopSignal stop) noexcept {
    JobRecord& record = m_records[slot];
    switch (start(slot, generation)) {
        case Start::Gone: return nullptr;
        case Start::Cancelled: {
            // Cancelled before it started: its next chunk boundary is here, ahead of its one
            // inference. The count on its plan slot goes back with the caller's instance: read
            // before end(), behind which a close and a new submit may reuse the record.
            SessionElement::PlanSlot* const counted = record.m_plan_slot;
            record.m_error_status.store(ANIRA_OK, std::memory_order::relaxed);
            record.m_error.store(static_cast<uint32_t>(JobError::Cancelled),
                                 std::memory_order::relaxed);
            end(slot, ANIRA_TICKET_CANCELLED);
            return counted;
        }
        case Start::Run: break;
    }
    if (record.m_error.load(std::memory_order::relaxed) != static_cast<uint32_t>(JobError::None)) {
        // A job its submit found failed (an extension of its options that nothing consumes, the
        // submit's consumed-or-fail check): it ends FAILED here, at its start, without an
        // inference, on the thread that runs its on_end. Its count on its plan slot goes back with
        // the caller's instance, read before end(), as a cancelled job's.
        SessionElement::PlanSlot* const counted = record.m_plan_slot;
        end(slot, ANIRA_TICKET_FAILED);
        return counted;
    }
    // The chunk takes the job's plan: the count the submit took on the plan slot is the chunk's
    // from here (ThreadSafeStruct::m_slot), and what the slot reports is copied as a stream's
    // stamp copies it.
    SessionElement::stamp_counted_slot(chunk, record.m_plan, record.m_plan_slot);
    chunk.m_ticket = (generation << k_generation_shift) | slot;
    // The job's stream stamp, taken at its start (stream_for()): a NEW job's starts the declared
    // state, a stateful engine and the processor over at its inference, a CONTINUE job's carries
    // them. A stateful session's jobs start one at a time in submit order, so a job cancelled or
    // failed before here leaves its stream as it was.
    chunk.m_dispatch_generation = stream_for(record.m_continue_stream);
    chunk.m_state_epoch = 0;
    chunk.m_timed = false;
    chunk.m_completed_as_zeros = false;
    chunk.m_undeliverable.store(false, std::memory_order::relaxed);

    // Every slot's descriptor: the job's memory, the chunk's storage or the destination. A staged
    // tensor's run extents fit the slot's storage (submit's checks hold each run in its slot's
    // legal windows, whose largest sized the storage: fits_storage).
    capi::Ports& input_ports = session.m_processor.input_ports();
    for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
        const JobSlot& form = m_form.m_inputs[i];
        if (form.m_role == ANIRA_ROLE_STATE) { continue; }  // bound by before_inference
        anira_tensor& model_end = chunk.m_input_tensors[i];
        const anira_tensor& host = record.m_inputs[i];
        const std::span<std::byte> storage = chunk.input_storage(i);
        switch (record.m_input_binding[i]) {
            case JobBinding::InPlace:
                anira_tensor_init_host(&model_end,
                                       job_tensor::first_element(host),
                                       form.m_dtype,
                                       host.ndim,
                                       host.shape);
                break;
            case JobBinding::Staged: {
                std::array<int64_t, ANIRA_MAX_RANK> run{};
                for (uint32_t axis = 0; axis < host.ndim; ++axis) {
                    run.at(axis) = host.shape[axis];
                }
                if (form.m_time_axis.has_value()) {
                    run.at(*form.m_time_axis) = record.m_input_run[i];
                }
                anira_tensor_init_host(&model_end,
                                       storage.data(),
                                       form.m_dtype,
                                       host.ndim,
                                       run.data());
                const size_t element_size = tensor_run::dtype_size(form.m_dtype);
                assert(fits_storage(model_end, storage, element_size) &&
                       "a staged input past its storage");
                if (form.m_time_axis.has_value() &&
                    record.m_input_run[i] != host.shape[*form.m_time_axis]) {
                    // ANIRA_PAD_ZEROS: the job's elements at the front, zeros behind them.
                    std::memset(
                        storage.data(),
                        0,
                        static_cast<size_t>(anira_tensor_num_elements(&model_end)) * element_size);
                }
                job_tensor::copy_box(host, model_end, host.shape, element_size);
                record.m_input_copies.fetch_add(1, std::memory_order::relaxed);
                // The copy's reads of the host's memory happen before the host's look that
                // reads the input released (release; ticket_input_released's acquire).
                record.m_input_released[i].store(1, std::memory_order::release);
                break;
            }
            case JobBinding::Empty:
            case JobBinding::Delivered: {  // an output's binding alone: no input is Delivered
                // A Static input that takes the handler's store, whole, in the spec's shape.
                anira_tensor_init_host(&model_end,
                                       storage.data(),
                                       form.m_dtype,
                                       static_cast<uint32_t>(form.m_storage_dims.size()),
                                       form.m_storage_dims.data());
                if (capi::StaticInputSlot* stored = capi::static_input_slot(input_ports, i)) {
                    const StoreClaim claim(*this, i);
                    stored->read_packed(storage.data(), storage.size());
                }
                record.m_input_released[i].store(1, std::memory_order::release);
                break;
            }
        }
    }
    for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
        const JobSlot& form = m_form.m_outputs[o];
        if (form.m_role == ANIRA_ROLE_STATE) { continue; }
        anira_tensor& model_end = chunk.m_output_tensors[o];
        const anira_tensor& host = record.m_outputs[o];
        const std::span<std::byte> storage = chunk.output_storage(o);
        // The extents the inference makes: the destination's, the Time axis at the run's.
        std::array<int64_t, ANIRA_MAX_RANK> run{};
        const auto ndim = static_cast<uint32_t>(form.m_dims.size());
        for (uint32_t axis = 0; axis < ndim; ++axis) {
            run.at(axis) = form.m_dims[axis] > 0 ? form.m_dims[axis] : 0;
        }
        if (form.m_time_axis.has_value()) { run.at(*form.m_time_axis) = record.m_output_run[o]; }
        switch (record.m_output_binding[o]) {
            case JobBinding::InPlace:
            case JobBinding::Delivered:
                // The destination itself: written in place, or by the engine's adapter at its
                // capacity (a data-dependent output).
                anira_tensor_init_host(&model_end,
                                       job_tensor::first_element(host),
                                       form.m_dtype,
                                       host.ndim,
                                       host.shape);
                break;
            case JobBinding::Staged:
            case JobBinding::Empty:
                anira_tensor_init_host(&model_end, storage.data(), form.m_dtype, ndim, run.data());
                assert(fits_storage(model_end, storage, tensor_run::dtype_size(form.m_dtype)) &&
                       "a staged output past its storage");
                break;
        }
    }

    // A session whose jobs run one at a time starts its processor's stream at every job.
    if (session.one_chunk_at_a_time()) { session.m_processor.begin_job(chunk); }
    SessionElement::PlanSlot* const taken = chunk.take_slot();
    const InferenceOutcome outcome = Core::run_inference(session, chunk, taken, executor, stop);
    // anira reads no input of the job any more: the engine's reads of the host's memory happen
    // before the host's look that reads an input released (release).
    for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
        record.m_input_released[i].store(1, std::memory_order::release);
    }
    record.m_chunks_done.store(1, std::memory_order::relaxed);

    if (outcome.m_status != ANIRA_OK) {
        // Which data-dependent output ran past its capacity: the adapter wrote the extent the
        // model made into the chunk's descriptor (CallSlot::deliver_data_dependent).
        JobError error = JobError::Phase;
        if (outcome.m_status == ANIRA_ERROR_CAPACITY) {
            for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
                const std::optional<size_t> axis = m_form.m_outputs[o].m_data_dependent_axis;
                if (!axis.has_value()) { continue; }
                const int64_t needed = chunk.m_output_tensors[o].shape[*axis];
                const int64_t capacity = record.m_outputs[o].shape[*axis];
                if (needed > capacity) {
                    error = JobError::Capacity;
                    record.m_error_slot.store(static_cast<uint32_t>(o), std::memory_order::relaxed);
                    record.m_error_axis.store(static_cast<uint32_t>(*axis),
                                              std::memory_order::relaxed);
                    record.m_error_capacity.store(capacity, std::memory_order::relaxed);
                    record.m_error_needed.store(needed, std::memory_order::relaxed);
                    break;
                }
            }
        }
        if (error == JobError::Phase) {
            record.m_error_phase.store(static_cast<uint32_t>(outcome.m_phase),
                                       std::memory_order::relaxed);
        }
        if (taken == nullptr) { error = JobError::NoPlan; }
        record.m_error_status.store(outcome.m_status, std::memory_order::relaxed);
        record.m_error.store(static_cast<uint32_t>(error), std::memory_order::relaxed);
        end(slot, ANIRA_TICKET_FAILED);
        return taken;
    }
    // The outputs: a staged one copied back (to its destination's extents, which ANIRA_PAD_ZEROS
    // trims), every one's extent recorded.
    for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
        const JobSlot& form = m_form.m_outputs[o];
        if (form.m_role == ANIRA_ROLE_STATE) {
            record.m_output_extent[o].store(0, std::memory_order::relaxed);
            continue;
        }
        const anira_tensor& host = record.m_outputs[o];
        const anira_tensor& model_end = chunk.m_output_tensors[o];
        int64_t extent = 0;
        switch (record.m_output_binding[o]) {
            case JobBinding::Staged:
                job_tensor::copy_box(model_end,
                                     host,
                                     host.shape,
                                     tensor_run::dtype_size(form.m_dtype));
                record.m_output_copies.fetch_add(1, std::memory_order::relaxed);
                extent = reported_extent(form, host);
                break;
            case JobBinding::Delivered:
                extent = model_end.shape[form.m_data_dependent_axis.value_or(0)];
                break;
            case JobBinding::InPlace: extent = reported_extent(form, host); break;
            case JobBinding::Empty: extent = reported_extent(form, model_end); break;
        }
        record.m_output_extent[o].store(extent, std::memory_order::relaxed);
    }
    end(slot, ANIRA_TICKET_DONE);
    return taken;
}

}  // namespace anira::scheduler
