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
#include "Actor.h"
#include "Core.h"
#include "JobStream.h"
#include "JobView.h"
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

void zero_box(const anira_tensor& tensor,
              const int64_t* extents,
              size_t element_size) noexcept ANIRA_NONBLOCKING {
    const uint32_t ndim = tensor.ndim;
    if (ndim == 0) {
        std::memset(first_element(tensor), 0, element_size);
        return;
    }
    for (uint32_t axis = 0; axis < ndim; ++axis) {
        if (extents[axis] <= 0) { return; }
    }
    const std::array<int64_t, ANIRA_MAX_RANK> strides = strides_of(tensor);
    const uint32_t last = ndim - 1;
    const auto run = static_cast<size_t>(extents[last]);
    // An odometer over every axis but the last, as copy_box's; the last one is one run per step,
    // one memset where its stride is 1.
    std::array<int64_t, ANIRA_MAX_RANK> index{};
    for (;;) {
        unsigned char* at = element_at(tensor, strides, index, element_size);
        if (strides.at(last) == 1 && !tensor_run::is_planar(tensor)) {
            std::memset(at, 0, run * element_size);
        } else {
            for (size_t i = 0; i < run; ++i) {
                std::memset(at + (static_cast<int64_t>(i) * strides.at(last) *
                                  static_cast<int64_t>(element_size)),
                            0,
                            element_size);
            }
        }
        uint32_t axis = last;
        for (;;) {
            if (axis == 0) { return; }
            --axis;
            if (++index.at(axis) < extents[axis]) { break; }
            index.at(axis) = 0;
        }
    }
}

anira_tensor slice(const anira_tensor& tensor,
                   size_t axis,
                   int64_t begin,
                   int64_t end,
                   size_t element_size) noexcept ANIRA_NONBLOCKING {
    anira_tensor part = tensor;
    const std::array<int64_t, ANIRA_MAX_RANK> strides = strides_of(tensor);
    // The strides written out: a packed descriptor's are its shape's, which the new extent would
    // change.
    for (uint32_t i = 0; i < tensor.ndim && i < ANIRA_MAX_RANK; ++i) {
        part.strides[i] = strides.at(i);
    }
    if (tensor_run::is_planar(tensor)) { part.strides[0] = 0; }
    part.shape[axis] = end - begin;
    part.byte_offset =
        tensor.byte_offset +
        static_cast<uint64_t>(begin * strides.at(axis) * static_cast<int64_t>(element_size));
    // Borrowed: whoever holds the job's descriptor releases its memory, never a view of it.
    part.release = nullptr;
    part.manager_ctx = nullptr;
    return part;
}

bool runs_along(const anira_tensor& tensor, size_t axis) noexcept ANIRA_NONBLOCKING {
    if (tensor_run::is_planar(tensor) || !conforms(tensor, 0)) { return false; }
    for (size_t outer = 0; outer < axis && outer < tensor.ndim; ++outer) {
        if (tensor.shape[outer] != 1) { return false; }
    }
    return true;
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
                   anira_handler* handler,
                   std::atomic<uint32_t>* end_word)
    : m_form(std::move(form))
    , m_handler(handler)
    , m_end_word(end_word)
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
        record.m_destination_start = std::make_unique<int64_t[]>(num_outputs);
        record.m_input_released = std::make_unique<std::atomic<uint8_t>[]>(num_inputs);
        record.m_output_extent = std::make_unique<std::atomic<int64_t>[]>(num_outputs);
        record.m_word.store(word_of(generation, JobState::Free), std::memory_order::relaxed);
        // The free stack holds every slot, the lowest on top.
        record.m_next_free.store(slot + 1 < m_max_tickets ? slot + 1 : k_none,
                                 std::memory_order::relaxed);
    }
    m_store_claims = std::make_unique<std::atomic<bool>[]>(num_inputs);
    // NOLINTEND(modernize-avoid-c-arrays)
    // The rings of the continued jobs' stream (#350): every one allocated here, at prepare.
    if (JobStream::streams(m_form)) {
        m_stream = std::make_unique<JobStream>(m_form, m_parallel, m_max_tickets);
    }
    m_free_head.store(m_max_tickets > 0 ? 0U : k_none, std::memory_order::release);
}

bool JobTable::job_ended(uint32_t slot, uint32_t generation) const noexcept ANIRA_NONBLOCKING {
    const uint32_t word = m_records[slot].m_word.load(std::memory_order::acquire);
    const uint32_t state = state_of(word);
    // A slot comes free (Free) behind its job's end and close, which move its generation on.
    return generation_of_word(word) != generation ||
           state == static_cast<uint32_t>(JobState::Ended);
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
    // Release: a look at the word that reads Claimed (JobTable::job_ended, the stream's) sees
    // what the record's earlier job did before its slot came free (the free stack's acquire).
    record.m_word.store(word_of(generation, JobState::Claimed), std::memory_order::release);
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
    // Release, as claim()'s store: a look that reads Free sees what came before the claim.
    record.m_word.store(word_of(generation, JobState::Free), std::memory_order::release);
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
    end_at(slot, status, anira_now_ms());
}

void JobTable::end_at(uint32_t slot,
                      anira_ticket_status status,
                      double end_ms) noexcept ANIRA_NONBLOCKING {
    const EndWake wake = end_record(slot, status, end_ms);
    if (wake.m_fn != nullptr) { wake.m_fn(m_handler, wake.m_ticket, status, wake.m_user_data); }
}

JobTable::EndWake JobTable::end_record(uint32_t slot,
                                       anira_ticket_status status,
                                       double end_ms) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    record.m_status.store(static_cast<uint32_t>(status), std::memory_order::relaxed);
    record.m_end_ms.store(end_ms, std::memory_order::relaxed);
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
#else
    // The page's end pump (anira_em_handler_end_word): the count behind the job's end, then
    // every waiter woken, the main thread's Atomics.waitAsync among them.
    if (m_end_word == nullptr) { return; }
    m_end_word->fetch_add(1, std::memory_order::seq_cst);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the builtin takes an int*
    __builtin_wasm_memory_atomic_notify(reinterpret_cast<int*>(m_end_word), UINT32_MAX);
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
std::atomic<double (*)(void*)> s_figure_seam{nullptr};
std::atomic<void*> s_figure_seam_context{nullptr};
#endif

}  // namespace

double JobTable::figure_of(double measured_ms) noexcept {
    double figure = measured_ms;
#ifdef ANIRA_TEST_SEAMS
    if (double (*seam)(void*) = s_figure_seam.load(std::memory_order::acquire)) {
        figure = seam(s_figure_seam_context.load(std::memory_order::relaxed));
    }
#endif
    // Within [0, 9e12] ms (about 285 years, the clock's range): admission's projected end, the
    // figure times the rounds (at most 2^32) from now, stays finite.
    constexpr double k_most_ms = 9.0e12;
    return std::clamp(figure, 0.0, k_most_ms);
}

void JobTable::set_figure_seam([[maybe_unused]] double (*seam)(void* context),
                               [[maybe_unused]] void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_figure_seam_context.store(context, std::memory_order::relaxed);
    s_figure_seam.store(seam, std::memory_order::release);
#endif
}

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

/// The Time extent a recorded output reports (anira_handler_ticket_output_extent): its Time axis
/// the job set, else its first axis; 1 for a rank-0 tensor.
int64_t reported_extent(const JobSlot& form, const anira_tensor& tensor) noexcept {
    if (tensor.ndim == 0) { return 1; }
    const size_t axis = form.m_time_axis.value_or(0);
    return axis < tensor.ndim ? tensor.shape[axis] : tensor.shape[0];
}

/// Whether a job's error fails it (FAILED); a cancel, a quiesce, a removal of its variant and a
/// drop at the deadline (a boundary past it, or admission) cancel it.
bool fails(JobError error) noexcept {
    switch (error) {
        case JobError::Phase:
        case JobError::Capacity:
        case JobError::ExtensionUnconsumed:
        case JobError::NoPlan:
        case JobError::Unstaged: return true;
        case JobError::None:
        case JobError::Cancelled:
        case JobError::Quiesced:
        case JobError::Removed:
        case JobError::Deadline:
        case JobError::Admission: return false;
    }
    return false;
}

/// The part of a Streamed output's destination of `extent` elements its job writes: up to the
/// stream's end (the job's extent and its tail flush, JobRecord::m_stream_end) by the slot's
/// ratio, rounded up, less the head trim; the rest is zeros (end_job). The windows cover the
/// stream, so they write all of it.
int64_t written_extent(const JobSlot& form,
                       const JobRecord& record,
                       size_t o,
                       int64_t extent) noexcept {
    const int64_t stream_end = form.at_anchor_rounded_up(record.m_stream_end);
    assert(stream_end >= 0 && "submit counts the stream's end (window_plan)");
    return std::clamp<int64_t>(stream_end - record.m_destination_start[o], 0, extent);
}

/// The anchor's stretch of window `window` of a job of a Streamed anchor (JobRecord): where it
/// starts in the anchor's stream, and its hop.
struct AnchorSpan {
    int64_t m_position = 0;
    int64_t m_hop = 0;
};

AnchorSpan anchor_span(const JobRecord& record, uint32_t window, uint32_t windows) noexcept {
    // A continued job's windows start where the stream's next one did at its submit.
    return AnchorSpan{
        .m_position = record.m_stream_start + (static_cast<int64_t>(window) * record.m_full_hop),
        .m_hop = window + 1 >= windows ? record.m_last_hop : record.m_full_hop};
}

/// A model end over the chunk's storage of a slot: the slot's extents, its Time axis, where it has
/// one, at `time_extent`. Whether it fits the storage: submit stages nothing past it (a slot
/// without storage binds every window in place), so a window that does not fit fails its job
/// rather than bind past the chunk's block.
[[nodiscard]] bool storage_end(anira_tensor& model_end,
                               std::span<std::byte> storage,
                               const JobSlot& form,
                               int64_t time_extent) noexcept {
    std::array<int64_t, ANIRA_MAX_RANK> dims{};
    const auto ndim = static_cast<uint32_t>(form.m_dims.size());
    for (uint32_t axis = 0; axis < ndim; ++axis) {
        dims.at(axis) = form.m_dims[axis] > 0 ? form.m_dims[axis] : 0;
    }
    if (form.m_time_axis.has_value()) { dims.at(*form.m_time_axis) = time_extent; }
    anira_tensor_init_host(&model_end, storage.data(), form.m_dtype, ndim, dims.data());
    const bool fits = static_cast<size_t>(anira_tensor_num_elements(&model_end)) *
                          tensor_run::dtype_size(form.m_dtype) <=
                      storage.size();
    assert(fits && "a staged window past its storage");
    return fits;
}

/// Zeroes a staged model end outside the part a view fills, along `axis`: its elements below
/// `begin` and from `end` on (a window ahead of the job's first element or past its last, a
/// Buffer padded under ANIRA_PAD_ZEROS).
void zero_outside(const anira_tensor& model_end,
                  size_t axis,
                  int64_t begin,
                  int64_t end,
                  size_t element_size) noexcept {
    const int64_t extent = model_end.shape[axis];
    if (begin > 0) {
        const anira_tensor head = job_tensor::slice(model_end, axis, 0, begin, element_size);
        job_tensor::zero_box(head, head.shape, element_size);
    }
    if (end < extent) {
        const anira_tensor tail =
            job_tensor::slice(model_end, axis, std::max<int64_t>(end, 0), extent, element_size);
        job_tensor::zero_box(tail, tail.shape, element_size);
    }
}

}  // namespace

void JobTable::open_windows(uint32_t slot, uint32_t count) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    const uint32_t generation = generation_of_word(record.m_word.load(std::memory_order::relaxed));
    record.m_windows_ended.store(0, std::memory_order::relaxed);
    record.m_first_gap.store(UINT32_MAX, std::memory_order::relaxed);
    record.m_cut.store(false, std::memory_order::relaxed);
    record.m_stream_stamp.store(0, std::memory_order::relaxed);
    // The new generation ahead of the new count (release): a stale reference's claim that reads
    // the new count (acquire) compares its swap against the new generation and fails; one that
    // reads the old count finds the old job's windows all claimed. Published with the job
    // (publish()'s release, the ring's publication): a pick reads both behind the reference it
    // took.
    record.m_window_claims.store(static_cast<uint64_t>(generation) << 32U,
                                 std::memory_order::relaxed);
    record.m_window_count.store(count == 0 ? 1U : count, std::memory_order::release);
}

WindowClaim JobTable::claim_windows(uint32_t slot,
                                    uint32_t generation,
                                    SessionElement::ThreadSafeStruct& chunk) noexcept
    ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    uint64_t windows = record.m_window_claims.load(std::memory_order::acquire);
    const uint64_t ticket = (generation << k_generation_shift) | slot;
    // A claim of nothing leaves no mark (a mark of a lost race would hold the prefix back).
    const auto nothing = [&chunk]() noexcept {
        chunk.m_job_window.store(SessionElement::ThreadSafeStruct::k_no_job_window,
                                 std::memory_order::seq_cst);
        return WindowClaim{};
    };
    for (;;) {
        // A reference of another job (the slot reused behind a stale look) claims nothing.
        if ((windows >> 32U) != generation) { return nothing(); }
        const auto claimed = static_cast<uint32_t>(windows);
        // Acquire: a count of a newer job than the word's generation names brings that job's
        // generation, which the swap below then reads and fails on (open_windows).
        const uint32_t count = record.m_window_count.load(std::memory_order::acquire);
        if (claimed >= count) { return nothing(); }
        // A cancelled or failed job, or, under ANIRA_LATE_DROP, one this boundary finds past its
        // deadline or, at its window 0, one admission refuses (D17): every window left at once,
        // each skipped by its run (a hint read relaxed: a window claimed alone finds the same at
        // its run's first look; the clock only moves on, so a deadline this claim saw passed, or an
        // end it saw past the deadline, the run sees so too, and names the error). With one window
        // left the claim takes it either way: no clock read for it.
        bool cut = (record.m_word.load(std::memory_order::relaxed) & k_cancel) != 0U ||
                   record.m_error.load(std::memory_order::relaxed) !=
                       static_cast<uint32_t>(JobError::None);
        if (!cut && count - claimed > 1U) {
            if (const std::optional<double> now = drop_check_time(record)) {
                cut = past_deadline(record, *now) ||
                      (claimed == 0 && admission_misses(record, count, *now));
            }
        }
        const uint32_t take = cut ? count - claimed : 1U;
        // The chunk's mark ahead of the claim: a reader of the done prefix that reads the claim
        // reads the mark (sequentially consistent, both), until the window ends.
        chunk.m_job_window.store((ticket << 32U) | claimed, std::memory_order::seq_cst);
        if (record.m_window_claims.compare_exchange_weak(windows,
                                                         windows + take,
                                                         std::memory_order::seq_cst,
                                                         std::memory_order::acquire)) {
            return WindowClaim{.m_first = claimed,
                               .m_count = take,
                               .m_last = claimed + take == count};
        }
    }
}

JobTable::Begin JobTable::begin_window(uint32_t slot,
                                       uint32_t generation,
                                       bool decides_admission) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    uint32_t word = record.m_word.load(std::memory_order::acquire);
    // The clock of this boundary (under ANIRA_LATE_DROP with a deadline alone), read once.
    std::optional<double> now;
    bool read = false;
    for (;;) {
        const uint32_t state = state_of(word);
        if (generation_of_word(word) != generation ||
            (state != static_cast<uint32_t>(JobState::Queued) &&
             state != static_cast<uint32_t>(JobState::Running))) {
            return Begin::Gone;
        }
        // The job's next chunk boundary: a cancel, or another window's failure, stops it here.
        if ((word & k_cancel) != 0U || record.m_error.load(std::memory_order::relaxed) !=
                                           static_cast<uint32_t>(JobError::None)) {
            return Begin::Skip;
        }
        if (!read) {
            now = drop_check_time(record);
            read = true;
        }
        if (now.has_value()) {
            // Under ANIRA_LATE_DROP a boundary past the job's deadline drops it (#354): this
            // window and every later one are skipped, the running ones finish.
            if (past_deadline(record, *now)) {
                name_deadline_error(record, *now);
                return Begin::Skip;
            }
            // The job's start, where this run decides its admission (D17): one the plan's figure
            // says would end past the deadline is cancelled here, no window run.
            if (decides_admission && state == static_cast<uint32_t>(JobState::Queued) &&
                admission_misses(record,
                                 record.m_window_count.load(std::memory_order::relaxed),
                                 *now)) {
                name_admission_error(record, *now);
                return Begin::Skip;
            }
        }
        if (state == static_cast<uint32_t>(JobState::Running)) { return Begin::Run; }
        const uint32_t running = (word & ~k_state_mask) | static_cast<uint32_t>(JobState::Running);
        if (record.m_word.compare_exchange_weak(word,
                                                running,
                                                std::memory_order::acq_rel,
                                                std::memory_order::acquire)) {
            record.m_start_ms.store(anira_now_ms(), std::memory_order::relaxed);
            return Begin::Run;
        }
    }
}

bool JobTable::past_deadline(const JobRecord& record, double time_ms) noexcept ANIRA_NONBLOCKING {
    const double deadline = record.m_deadline_ms.load(std::memory_order::relaxed);
    return deadline >= 0.0 && time_ms > deadline;
}

std::optional<double> JobTable::drop_check_time(const JobRecord& record) const noexcept
    ANIRA_NONBLOCKING {
    // No clock read under ANIRA_LATE_FINISH or for a job without a deadline.
    if (m_form.m_on_late != ANIRA_LATE_DROP ||
        record.m_deadline_ms.load(std::memory_order::relaxed) < 0.0) {
        return std::nullopt;
    }
    return anira_now_ms();
}

bool JobTable::admission_misses(const JobRecord& record,
                                uint32_t windows,
                                double now_ms) const noexcept ANIRA_NONBLOCKING {
    const double figure = record.m_figure_ms.load(std::memory_order::relaxed);
    if (figure < 0.0) { return false; }
    // A continued job that completes no window runs no inference (its input waits in the stream
    // for a later job's window): its projected end is its start, which the boundary judges.
    if (record.m_no_window.load(std::memory_order::relaxed)) { return false; }
    // ceil(windows / parallel) rounds of the figure: the windows run parallel at a time.
    const uint32_t rounds = admission_rounds(windows);
    return past_deadline(record, now_ms + (figure * static_cast<double>(rounds)));
}

void JobTable::name_admission_error(JobRecord& record, double now_ms) noexcept ANIRA_NONBLOCKING {
    // The job's first error names it (a quiesce may have come first).
    auto none = static_cast<uint32_t>(JobError::None);
    if (record.m_error.compare_exchange_strong(none,
                                               static_cast<uint32_t>(JobError::Admission),
                                               std::memory_order::relaxed)) {
        record.m_error_status.store(ANIRA_ERROR_DEADLINE, std::memory_order::relaxed);
        record.m_error_boundary_ms.store(now_ms, std::memory_order::relaxed);
    }
}

void JobTable::name_deadline_error(JobRecord& record,
                                   double boundary_ms) noexcept ANIRA_NONBLOCKING {
    // The job's first error names it (a window's failure, or a quiesce, may have come first).
    auto none = static_cast<uint32_t>(JobError::None);
    if (record.m_error.compare_exchange_strong(none,
                                               static_cast<uint32_t>(JobError::Deadline),
                                               std::memory_order::relaxed)) {
        record.m_error_status.store(ANIRA_ERROR_DEADLINE, std::memory_order::relaxed);
        record.m_error_boundary_ms.store(boundary_ms, std::memory_order::relaxed);
    }
}

bool JobTable::windows_ended(uint32_t slot, uint32_t count) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    // Acquire-release: what every window of the job wrote (its outputs, its failure) happens
    // before the end that the window ending the last one makes.
    const uint32_t ended =
        record.m_windows_ended.fetch_add(count, std::memory_order::acq_rel) + count;
    return ended == record.m_window_count.load(std::memory_order::relaxed);
}

void JobTable::mark_gap(JobRecord& record, uint32_t first) noexcept ANIRA_NONBLOCKING {
    uint32_t gap = record.m_first_gap.load(std::memory_order::relaxed);
    while (first < gap && !record.m_first_gap.compare_exchange_weak(gap,
                                                                    first,
                                                                    std::memory_order::seq_cst,
                                                                    std::memory_order::relaxed)) {}
}

void JobTable::end_unclaimed(uint32_t slot,
                             uint32_t generation,
                             JobError why,
                             bool several_windows) noexcept ANIRA_NONBLOCKING {
    JobRecord& record = m_records[slot];
    // A job of one window claims nothing in its record, so a running one would read as unclaimed
    // and end twice: its pick pops its reference before it runs, so none is ever on the ring.
    if (!several_windows) {
        const uint32_t word = record.m_word.load(std::memory_order::acquire);
        if (generation_of_word(word) == generation &&
            state_of(word) == static_cast<uint32_t>(JobState::Running)) {
            assert(false && "a running job of one window on its session's ring");
            return;
        }
    }
    uint64_t windows = record.m_window_claims.load(std::memory_order::acquire);
    uint32_t first = 0;
    uint32_t left = 0;
    for (;;) {
        if ((windows >> 32U) != generation) { return; }
        first = static_cast<uint32_t>(windows);
        const uint32_t count = record.m_window_count.load(std::memory_order::acquire);
        // Every window claimed: the window that ends the last one ends the job.
        if (first >= count) { return; }
        left = count - first;
        // The gap ahead of the claim (a reader of the done prefix that reads the claim reads the
        // gap; the windows cut here carry no chunk's mark).
        mark_gap(record, first);
        if (record.m_window_claims.compare_exchange_weak(windows,
                                                         windows + left,
                                                         std::memory_order::seq_cst,
                                                         std::memory_order::acquire)) {
            break;
        }
    }
    const auto none = static_cast<uint32_t>(JobError::None);
    if (why == JobError::Quiesced) {
        // The quiesce's error: the job's own where no window was taken (none ran or will run; its
        // ticket goes stale with the call), else unless a window's failure came first.
        if (first == 0) {
            record.m_error_status.store(ANIRA_ERROR_INVALID_STATE, std::memory_order::relaxed);
            record.m_error.store(static_cast<uint32_t>(JobError::Quiesced),
                                 std::memory_order::relaxed);
        } else {
            auto expected = none;
            if (record.m_error.compare_exchange_strong(expected,
                                                       static_cast<uint32_t>(JobError::Quiesced),
                                                       std::memory_order::relaxed)) {
                record.m_error_status.store(ANIRA_ERROR_INVALID_STATE, std::memory_order::relaxed);
            }
        }
    } else if ((record.m_word.load(std::memory_order::acquire) & k_cancel) != 0U) {
        // A removal of the job's variant leaves its ticket open, so the job's first cause stands,
        // as its own runs would have ended it (run(): a window skipped at the host's cancel cuts
        // the job, a failure names its own error): the host's cancel, CANCELLED with ANIRA_OK
        // unless a failure came first (end_job()).
        record.m_cut.store(true, std::memory_order::relaxed);
    } else {
        // Likewise a failure stands (the submit's, an extension nothing consumes, or a window's);
        // the removal's NOT_FOUND is the cause of the jobs it is the first to end.
        auto expected = none;
        if (record.m_error.compare_exchange_strong(expected,
                                                   static_cast<uint32_t>(why),
                                                   std::memory_order::relaxed)) {
            record.m_error_status.store(ANIRA_ERROR_NOT_FOUND, std::memory_order::relaxed);
        }
    }
    // No wake: the control thread that cancels the job, inside a call of the host's own (a
    // prepare, a destroy, a removal of the variant), runs no function of the host's. A job with a
    // window in flight ends with that window's run, on its inference thread, its wake there; a job
    // none of whose windows is in flight (none taken, or every one taken ended) ends here, without
    // one, its count on its plan slot given back (end_job()).
    if (windows_ended(slot, left)) { end_job(slot, /*wake=*/false); }
}

bool JobTable::windows_left(uint32_t slot, uint32_t generation) const noexcept ANIRA_NONBLOCKING {
    const JobRecord& record = m_records[slot];
    const uint64_t claims = record.m_window_claims.load(std::memory_order::seq_cst);
    if ((claims >> 32U) != generation) { return false; }
    return static_cast<uint32_t>(claims) < record.m_window_count.load(std::memory_order::acquire);
}

uint32_t JobTable::windows_in_order(
    uint32_t slot,
    const std::vector<std::shared_ptr<SessionElement::ThreadSafeStruct>>& pool) const noexcept
    ANIRA_NONBLOCKING {
    const JobRecord& record = m_records[slot];
    // The windows claimed, then the windows claimed and not ended (each marked in its chunk ahead
    // of its claim, unmarked behind its end), then the first that did not complete (marked ahead
    // of its unmarking): a window below all three ran. All sequentially consistent.
    const uint64_t windows = record.m_window_claims.load(std::memory_order::seq_cst);
    auto prefix = static_cast<uint32_t>(windows);
    const uint64_t ticket = ((windows >> 32U) << k_generation_shift) | slot;
    for (const std::shared_ptr<SessionElement::ThreadSafeStruct>& chunk : pool) {
        const uint64_t mark = chunk->m_job_window.load(std::memory_order::seq_cst);
        if ((mark >> 32U) == ticket) { prefix = std::min(prefix, static_cast<uint32_t>(mark)); }
    }
    return std::min(prefix, record.m_first_gap.load(std::memory_order::seq_cst));
}

SessionElement::PlanSlot* JobTable::pending_plan(uint32_t slot, uint32_t generation) const noexcept
    ANIRA_NONBLOCKING {
    const JobRecord& record = m_records[slot];
    // Acquire: the submitter's stamp, written before its publication, is this thread's to read.
    // A job whose reference is on the ring keeps its record until its end, which comes behind its
    // last window's claim (no pick claims one meanwhile: the session is set aside) or here.
    const uint32_t word = record.m_word.load(std::memory_order::acquire);
    const uint32_t state = state_of(word);
    if (generation_of_word(word) != generation ||
        (state != static_cast<uint32_t>(JobState::Queued) &&
         state != static_cast<uint32_t>(JobState::Running))) {
        return nullptr;
    }
    return record.m_plan_slot;
}

SessionElement::PlanSlot* JobTable::run(SessionElement& session,
                                        uint32_t slot,
                                        uint32_t generation,
                                        uint32_t window,
                                        uint32_t windows,
                                        SessionElement::ThreadSafeStruct& chunk,
                                        uint32_t executor,
                                        engine::StopSignal stop) noexcept {
    // A warm-up's reference names no ticket's slot (k_warm_up_slot): its one inference.
    if (slot == k_warm_up_slot) { return run_warm_up(session, chunk, executor, stop); }
    JobRecord& record = m_records[slot];
    // This run decides the job's admission where its claim holds every window from window 0 (a job
    // of one window, or the cut that window 0's claim made on a refusal); a claim of window 0 alone
    // was admitted at the claim (claim_windows), and nobody asks again.
    const bool decides_admission =
        window == 0 && windows == record.m_window_count.load(std::memory_order::relaxed);
    const Begin begin = begin_window(slot, generation, decides_admission);
    if (begin == Begin::Gone) {
        chunk.m_job_window.store(SessionElement::ThreadSafeStruct::k_no_job_window,
                                 std::memory_order::seq_cst);
        return nullptr;
    }
    // The run's own count on the job's plan slot, which its caller gives back behind the model's
    // instance (the slot keeps the model loaded); the job's own count, its submit's, keeps the
    // slot until the job ends, so it is alive here.
    SessionElement::PlanSlot* const plan = record.m_plan_slot;
    if (plan != nullptr) { plan->retain_chunk(); }
    bool completed = false;
    // A claim of several windows (a cut: the job cancelled, failed, or under ANIRA_LATE_DROP past
    // its deadline or refused at admission) always begins Skip: its reason never goes away
    // (k_cancel and m_error are never cleared while the job lives), and the claim and this run are
    // one thread reading one steady clock, so a deadline the claim saw passed is passed here too,
    // and a projected end it saw past the deadline is projected so here too (the same windows,
    // figure and parallel, from a later time), and its error named.
    assert((begin != Begin::Run || windows == 1) && "a cut claim's run finds its reason");
    if (begin == Begin::Run && windows == 1) {
        // A continued job that completes no window of the stream runs no inference (#350).
        completed = record.m_no_window.load(std::memory_order::relaxed) ||
                    run_window(session, slot, generation, window, chunk, executor, stop);
    } else if (record.m_error.load(std::memory_order::relaxed) ==
               static_cast<uint32_t>(JobError::None)) {
        // Skipped at the host's cancel: the job ends CANCELLED (a failure of another window, a
        // quiesce, a boundary past the deadline or admission names its own error).
        record.m_cut.store(true, std::memory_order::relaxed);
    }
    if (!completed) { mark_gap(record, window); }
    chunk.m_job_window.store(SessionElement::ThreadSafeStruct::k_no_job_window,
                             std::memory_order::seq_cst);
    if (windows_ended(slot, windows)) { end_job(slot, /*wake=*/true); }
    return plan;
}

bool JobForm::fixed_shape() const noexcept {
    const auto fixed = [](const std::vector<JobSlot>& slots) {
        return std::ranges::all_of(slots, [](const JobSlot& slot) { return slot.one_shape(); });
    };
    return fixed(m_inputs) && fixed(m_outputs);
}

namespace {

/// A slot's extents at a fixed-shape form's one window (JobForm::fixed_shape): the spec's, its
/// Time axis the job sets at its window.
std::vector<int64_t> one_window_extents(const JobSlot& slot) {
    std::vector<int64_t> dims = slot.m_dims;
    if (slot.m_time_axis.has_value()) { dims[*slot.m_time_axis] = slot.m_window_max; }
    return dims;
}

/// The first byte of `scratch` on `alignment` bytes (made with that much room ahead).
std::byte* aligned_start(std::vector<std::byte>& scratch, size_t alignment) noexcept {
    void* start = scratch.data();
    size_t room = scratch.size();
    return static_cast<std::byte*>(std::align(std::max<size_t>(alignment, 1), 1, start, room));
}

}  // namespace

void JobTable::make_warm_up_scratch(size_t alignment) {
    m_warm_up.m_alignment = alignment;
    const auto side = [alignment](const std::vector<JobSlot>& slots) {
        std::vector<std::vector<std::byte>> scratch(slots.size());
        for (size_t i = 0; i < slots.size(); ++i) {
            const JobSlot& slot = slots[i];
            if (slot.m_role == ANIRA_ROLE_STATE || slot.has_storage()) { continue; }
            const std::vector<int64_t> dims = one_window_extents(slot);
            // The form fits the address space at these extents (the prepare's job_form).
            const size_t bytes = tensor_run::bytes_of(dims, slot.m_dtype).value_or(0);
            scratch[i].assign(bytes + alignment, std::byte{0});
        }
        return scratch;
    };
    m_warm_up.m_input_scratch = side(m_form.m_inputs);
    m_warm_up.m_output_scratch = side(m_form.m_outputs);
}

void JobTable::arm_warm_up(uint32_t plan, SessionElement::PlanSlot* slot) noexcept {
    m_warm_up.m_plan = plan;
    m_warm_up.m_slot = slot;
    m_warm_up.m_times = InferenceTimes{};
    m_warm_up.m_failed = false;
    // Relaxed: the push of the reference behind it publishes the seat to its taker.
    m_warm_up.m_ended.store(false, std::memory_order::relaxed);
}

SessionElement::PlanSlot* JobTable::run_warm_up(SessionElement& session,
                                                SessionElement::ThreadSafeStruct& chunk,
                                                uint32_t executor,
                                                engine::StopSignal stop) noexcept {
    WarmUpSeat& seat = m_warm_up;
    // The run's own count on the plan's slot, which the caller gives back behind the model's
    // instance, as for a job's window; the chunk takes the plan and that count.
    SessionElement::PlanSlot* const plan = seat.m_slot;
    if (plan != nullptr) { plan->retain_chunk(); }
    SessionElement::stamp_counted_slot(chunk, seat.m_plan, plan);
    chunk.m_ticket = ANIRA_TICKET_INVALID;
    chunk.m_dispatch_generation = k_warm_up_stream;
    chunk.m_state_epoch = 0;
    chunk.m_completed_as_zeros = false;
    chunk.m_undeliverable.store(false, std::memory_order::relaxed);
    // The one chunk that is timed (Core::run_inference): the whole and the two hooks.
    chunk.m_timed = true;
    chunk.m_inference_ns = 0;
    chunk.m_before_inference_ns = 0;
    chunk.m_after_inference_ns = 0;

    // Every slot's model end at the form's one window: over the chunk's storage, the inputs zeros;
    // a slot without storage over the seat's scratch (zeros from its making, which no inference
    // writes: an input); a State slot is before_inference's.
    const auto side = [&](const std::vector<JobSlot>& slots,
                          std::vector<anira_tensor>& tensors,
                          std::vector<std::vector<std::byte>>& scratch,
                          bool is_input) noexcept {
        for (size_t i = 0; i < slots.size() && i < tensors.size(); ++i) {
            const JobSlot& form = slots[i];
            if (form.m_role == ANIRA_ROLE_STATE) { continue; }
            anira_tensor& model_end = tensors[i];
            const int64_t window = form.m_time_axis.has_value() ? form.m_window_max : 0;
            if (form.has_storage()) {
                const std::span<std::byte> storage =
                    is_input ? chunk.input_storage(i) : chunk.output_storage(i);
                static_cast<void>(storage_end(model_end, storage, form, window));
                if (is_input) {
                    const size_t bytes =
                        static_cast<size_t>(anira_tensor_num_elements(&model_end)) *
                        tensor_run::dtype_size(form.m_dtype);
                    std::memset(storage.data(), 0, std::min(bytes, storage.size()));
                }
                continue;
            }
            std::array<int64_t, ANIRA_MAX_RANK> dims{};
            const auto ndim = static_cast<uint32_t>(form.m_dims.size());
            for (uint32_t axis = 0; axis < ndim; ++axis) { dims.at(axis) = form.m_dims[axis]; }
            if (form.m_time_axis.has_value()) { dims.at(*form.m_time_axis) = window; }
            anira_tensor_init_host(&model_end,
                                   aligned_start(scratch[i], seat.m_alignment),
                                   form.m_dtype,
                                   ndim,
                                   dims.data());
        }
    };
    side(m_form.m_inputs, chunk.m_input_tensors, seat.m_input_scratch, true);
    side(m_form.m_outputs, chunk.m_output_tensors, seat.m_output_scratch, false);

    // The inference as a job's window runs it, its processor's stream started where the
    // session's jobs run one at a time; no pre_process or post_process (the pass times the
    // inference alone, PR 4's figure).
    if (session.one_chunk_at_a_time()) { session.m_processor.begin_job(chunk); }
    SessionElement::PlanSlot* const taken = chunk.take_slot();
    const InferenceOutcome outcome = Core::run_inference(session, chunk, taken, executor, stop);
    seat.m_times = InferenceTimes{.m_inference_ns = chunk.m_inference_ns,
                                  .m_before_inference_ns = chunk.m_before_inference_ns,
                                  .m_after_inference_ns = chunk.m_after_inference_ns};
    seat.m_failed = outcome.m_status != ANIRA_OK || chunk.m_completed_as_zeros;
    chunk.m_timed = false;
    // Release: the times and the failure happen before the control thread's look at the end.
    seat.m_ended.store(true, std::memory_order::release);
    return plan;
}

bool JobTable::run_window(SessionElement& session,
                          uint32_t slot,
                          uint32_t generation,
                          uint32_t window,
                          SessionElement::ThreadSafeStruct& chunk,
                          uint32_t executor,
                          engine::StopSignal stop) noexcept {
    JobRecord& record = m_records[slot];
    const uint32_t windows = record.m_window_count.load(std::memory_order::relaxed);
    const bool last = window + 1 >= windows;
    SessionElement::PlanSlot* const plan = record.m_plan_slot;
    // The chunk takes the job's plan and the run's count on it (ThreadSafeStruct::m_slot), and what
    // the slot reports, copied as a stream's stamp copies it.
    SessionElement::stamp_counted_slot(chunk, record.m_plan, plan);
    chunk.m_ticket = (generation << k_generation_shift) | slot;
    // The chunk's continuity (D32): the window's index in its stream, and a break ahead of the
    // first window of a job behind a lost one of its stream, which reports the loss (D9): the
    // stream goes on, the lost job's input in the ring the history of the windows behind it.
    const uint32_t first = record.m_sequence.load(std::memory_order::relaxed);
    chunk.m_sequence = first + window;
    bool discontinuity = false;
    if (window == 0 && record.m_feeds_stream && m_stream != nullptr &&
        m_stream->take_loss(record.m_stream_epoch, first)) {
        record.m_discontinuity.store(true, std::memory_order::relaxed);
        discontinuity = true;
    }
    chunk.m_discontinuity = discontinuity;
    // The job's stream stamp, taken by its first window to run (stream_for()): a NEW job's starts
    // the declared state, a stateful engine and the processor over at its inference, a CONTINUE
    // job's carries them. A stateful session's jobs start one at a time in submit order (and its
    // windows in order), so a job cancelled or failed before here leaves its stream as it was. Two
    // windows of a job whose session runs several at once may both take one; the first stored
    // holds, and such a session has no state to carry.
    uint64_t stamp = record.m_stream_stamp.load(std::memory_order::acquire);
    if (stamp == 0) {
        const uint64_t taken = stream_for(record.m_continue_stream);
        stamp = record.m_stream_stamp.compare_exchange_strong(stamp,
                                                              taken,
                                                              std::memory_order::acq_rel,
                                                              std::memory_order::acquire)
                    ? taken
                    : stamp;
    }
    chunk.m_dispatch_generation = stamp;
    chunk.m_state_epoch = 0;
    chunk.m_timed = false;
    chunk.m_completed_as_zeros = false;
    chunk.m_undeliverable.store(false, std::memory_order::relaxed);

    const AnchorSpan span = m_form.m_streamed ? anchor_span(record, window, windows) : AnchorSpan{};
    const size_t alignment = plan != nullptr ? plan->m_buffer_alignment : 0;
    uint32_t input_copies = 0;
    uint32_t output_copies = 0;
    // Every slot's model end within its storage (storage_end); a window that is not fails the job.
    bool bound = true;

    // Every input slot's model end and view (D10): the window's view of the job's memory in place,
    // or the chunk's storage, which the view (pre_process) or anira fills, zeros outside it.
    capi::Ports& input_ports = session.m_processor.input_ports();
    for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
        const JobSlot& form = m_form.m_inputs[i];
        JobView& view = chunk.m_input_views[i];
        view = JobView{};
        if (form.m_role == ANIRA_ROLE_STATE) { continue; }  // bound by before_inference
        anira_tensor& model_end = chunk.m_input_tensors[i];
        const anira_tensor& host = record.m_inputs[i];
        const std::span<std::byte> storage = chunk.input_storage(i);
        const size_t element_size = tensor_run::dtype_size(form.m_dtype);
        if (form.streamed() && record.m_feeds_stream && m_stream != nullptr) {
            // A continued job's window reads its slot's ring (#350): the stream's elements from the
            // window's overlap ahead of its hop on, zeros ahead of the stream's first element and
            // past its last (a flush). Staged: the ring is anira's, its view a run of it.
            const size_t time = form.m_time_axis.value_or(0);
            const int64_t position = form.at_anchor(span.m_position);
            const int64_t begin = position - form.m_overlap;
            const int64_t end = position + form.at_anchor(span.m_hop);
            const int64_t low =
                std::clamp<int64_t>(form.at_anchor(record.m_stream_origin), begin, end);
            const int64_t high = std::clamp<int64_t>(form.at_anchor(record.m_data_end), low, end);
            view.m_tensor = m_stream->view(i, low, high);
            view.m_offset = high > low ? low - begin : 0;
            view.m_axis = time;
            view.m_present = true;
            if (!storage_end(model_end, storage, form, end - begin)) {
                bound = false;
                continue;
            }
            zero_outside(model_end,
                         time,
                         view.m_offset,
                         view.m_offset + (high - low),
                         element_size);
            ++input_copies;
            continue;
        }
        if (form.streamed()) {
            // The window's span of the slot's stream: its overlap ahead of its hop, from its
            // position on; the part inside the job is its view, the rest zeros (D5).
            const size_t time = form.m_time_axis.value_or(0);
            const int64_t position = form.at_anchor(span.m_position);
            const int64_t begin = position - form.m_overlap;
            const int64_t end = position + form.at_anchor(span.m_hop);
            const int64_t extent = host.shape[time];
            const int64_t low = std::clamp<int64_t>(begin, 0, extent);
            const int64_t high = std::clamp<int64_t>(end, low, extent);
            view.m_tensor =
                job_tensor::slice(host, time, low, high, tensor_run::dtype_size(host.dtype));
            // An empty view (a window past the job's end) moves nothing: offset 0.
            view.m_offset = high > low ? low - begin : 0;
            view.m_axis = time;
            view.m_present = true;
            if (record.m_input_binding[i] == JobBinding::InPlace && low == begin && high == end &&
                job_tensor::conforms(view.m_tensor, alignment)) {
                anira_tensor_init_host(&model_end,
                                       job_tensor::first_element(view.m_tensor),
                                       form.m_dtype,
                                       host.ndim,
                                       view.m_tensor.shape);
                view.m_in_place = true;
                continue;
            }
            if (!storage_end(model_end, storage, form, end - begin)) {
                bound = false;
                continue;
            }
            zero_outside(model_end,
                         time,
                         view.m_offset,
                         view.m_offset + (high - low),
                         element_size);
            ++input_copies;
            continue;
        }
        const bool viewed = m_form.has_view(form);
        switch (record.m_input_binding[i]) {
            case JobBinding::InPlace:
                anira_tensor_init_host(&model_end,
                                       job_tensor::first_element(host),
                                       form.m_dtype,
                                       host.ndim,
                                       host.shape);
                if (viewed) {
                    view = JobView{.m_tensor = host,
                                   .m_axis = form.m_time_axis,
                                   .m_present = true,
                                   .m_in_place = true};
                }
                break;
            case JobBinding::Staged: {
                // A Time axis the job sets runs at the job's extent, or above it where
                // ANIRA_PAD_ZEROS padded it (the zeros behind the job's elements).
                if (!storage_end(model_end, storage, form, record.m_input_run[i])) {
                    bound = false;
                    break;
                }
                ++input_copies;
                if (viewed) {
                    view = JobView{.m_tensor = host, .m_axis = form.m_time_axis, .m_present = true};
                    if (form.m_time_axis.has_value()) {
                        zero_outside(model_end,
                                     *form.m_time_axis,
                                     0,
                                     host.shape[*form.m_time_axis],
                                     element_size);
                    }
                    break;
                }
                // A Static input, or a Buffer input beside a Streamed anchor: anira's, whole, into
                // every window.
                job_tensor::copy_box(host, model_end, host.shape, element_size);
                if (windows == 1) {
                    // The copy's reads of the host's memory happen before the host's look that
                    // reads the input released (release; ticket_input_released's acquire).
                    record.m_input_released[i].store(1, std::memory_order::release);
                }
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

    // Every output slot's model end and view: the window's part of the job's destination in place,
    // or the chunk's storage, which the view (post_process) or anira empties.
    for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
        const JobSlot& form = m_form.m_outputs[o];
        JobView& view = chunk.m_output_views[o];
        view = JobView{};
        if (form.m_role == ANIRA_ROLE_STATE) { continue; }
        anira_tensor& model_end = chunk.m_output_tensors[o];
        const anira_tensor& host = record.m_outputs[o];
        const std::span<std::byte> storage = chunk.output_storage(o);
        if (form.streamed()) {
            // The window writes the newest hop of its model end at the slot's stream position:
            // the part the destination holds from the head trim on is its view.
            const size_t time = form.m_time_axis.value_or(0);
            const int64_t position = form.at_anchor(span.m_position);
            const int64_t hop = form.at_anchor(span.m_hop);
            const int64_t window_extent = hop + form.m_overlap;
            view.m_axis = time;
            view.m_present = true;
            view.m_offset = form.m_overlap;
            if (job_tensor::is_empty(host)) {
                // A discarded output: its view is the empty tensor the job passed, offset 0.
                view.m_tensor = host;
                view.m_offset = 0;
                bound = storage_end(model_end, storage, form, window_extent) && bound;
                continue;
            }
            const int64_t extent = host.shape[time];
            // The window's place in the destination (which starts at its stream position
            // m_destination_start: submit), up to the destination's end or the stream's,
            // whichever comes first (the destination past the stream is zeros, end_job).
            const int64_t at = position - record.m_destination_start[o];
            const int64_t written = written_extent(form, record, o, extent);
            const int64_t low = std::clamp<int64_t>(at, 0, written);
            const int64_t high = std::clamp<int64_t>(at + hop, low, written);
            view.m_tensor =
                job_tensor::slice(host, time, low, high, tensor_run::dtype_size(host.dtype));
            // An empty view (a window outside what the destination takes) moves nothing: offset 0.
            view.m_offset = high > low ? form.m_overlap + (low - at) : 0;
            if (record.m_output_binding[o] == JobBinding::InPlace && form.m_overlap == 0 &&
                low == at && high == at + hop && job_tensor::conforms(view.m_tensor, alignment)) {
                anira_tensor_init_host(&model_end,
                                       job_tensor::first_element(view.m_tensor),
                                       form.m_dtype,
                                       host.ndim,
                                       view.m_tensor.shape);
                view.m_in_place = true;
                continue;
            }
            if (!storage_end(model_end, storage, form, window_extent)) {
                bound = false;
                continue;
            }
            if (high > low) { ++output_copies; }
            continue;
        }
        const bool viewed = m_form.has_view(form);
        const std::optional<size_t> axis = form.m_time_axis;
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
                if (viewed) {
                    view = JobView{.m_tensor = host,
                                   .m_axis = axis,
                                   .m_present = true,
                                   .m_in_place = true};
                }
                break;
            case JobBinding::Staged:
                bound = storage_end(model_end, storage, form, record.m_output_run[o]) && bound;
                if (viewed) {
                    view = JobView{.m_tensor = host, .m_axis = axis, .m_present = true};
                    ++output_copies;
                }
                break;
            case JobBinding::Empty:
                bound = storage_end(model_end, storage, form, record.m_output_run[o]) && bound;
                if (viewed) { view = JobView{.m_tensor = host, .m_axis = axis, .m_present = true}; }
                break;
        }
    }

    // pre_process (the processor's, or the default body: each staged view into its model end),
    // the inference, post_process (the processor's, or the default: each staged model end into
    // its view). A session whose jobs run one at a time starts its processor's stream at every
    // job (its first window: the stamp).
    if (session.one_chunk_at_a_time()) { session.m_processor.begin_job(chunk); }
    InferenceOutcome outcome{.m_status = ANIRA_ERROR_UNKNOWN, .m_phase = ANIRA_PHASE_PRE_PROCESS};
    if (bound) { outcome.m_status = session.m_processor.pre_process_job(chunk); }
    // A window that did not fit its storage ran no phase: its own error, not a processor's.
    if (windows == 1 && outcome.m_status == ANIRA_OK) {
        // A staged input of a job of one window is read no more once pre_process copied its view
        // (release: the copy's reads happen before the host's look that reads it released).
        for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
            if (record.m_input_binding[i] == JobBinding::Staged) {
                record.m_input_released[i].store(1, std::memory_order::release);
            }
        }
    }
    SessionElement::PlanSlot* const taken = chunk.take_slot();
    if (outcome.m_status == ANIRA_OK) {
        outcome = Core::run_inference(session, chunk, taken, executor, stop);
    }
    if (outcome.m_status == ANIRA_OK) {
        outcome = InferenceOutcome{.m_status = session.m_processor.post_process_job(chunk),
                                   .m_phase = ANIRA_PHASE_POST_PROCESS};
    }
    record.m_input_copies.fetch_add(input_copies, std::memory_order::relaxed);
    if (windows == 1) {
        // anira reads no input of the job any more: the engine's reads of the host's memory
        // happen before the host's look that reads an input released (release). A job of several
        // windows releases its inputs at its end.
        for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
            record.m_input_released[i].store(1, std::memory_order::release);
        }
    }

    if (outcome.m_status != ANIRA_OK) {
        // The job's first failure names it (another window's, or a quiesce, may have come first).
        JobError error = !bound             ? JobError::Unstaged
                         : taken == nullptr ? JobError::NoPlan
                                            : JobError::Phase;
        int64_t capacity = 0;
        int64_t needed = 0;
        size_t failed_slot = 0;
        if (outcome.m_status == ANIRA_ERROR_CAPACITY && taken != nullptr) {
            // Which data-dependent output ran past its capacity: the adapter wrote the extent the
            // model made into the chunk's descriptor (CallSlot::deliver_data_dependent).
            for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
                const std::optional<size_t> marked = m_form.m_outputs[o].m_data_dependent_axis;
                if (!marked.has_value()) { continue; }
                needed = chunk.m_output_tensors[o].shape[*marked];
                capacity = record.m_outputs[o].shape[*marked];
                if (needed > capacity) {
                    error = JobError::Capacity;
                    failed_slot = o;
                    break;
                }
            }
        }
        auto none = static_cast<uint32_t>(JobError::None);
        if (record.m_error.compare_exchange_strong(none,
                                                   static_cast<uint32_t>(error),
                                                   std::memory_order::relaxed)) {
            record.m_error_status.store(outcome.m_status, std::memory_order::relaxed);
            record.m_error_phase.store(static_cast<uint32_t>(outcome.m_phase),
                                       std::memory_order::relaxed);
            if (error == JobError::Capacity) {
                record.m_error_slot.store(static_cast<uint32_t>(failed_slot),
                                          std::memory_order::relaxed);
                record.m_error_axis.store(
                    static_cast<uint32_t>(
                        m_form.m_outputs[failed_slot].m_data_dependent_axis.value_or(0)),
                    std::memory_order::relaxed);
                record.m_error_capacity.store(capacity, std::memory_order::relaxed);
                record.m_error_needed.store(needed, std::memory_order::relaxed);
            }
        }
        record.m_output_copies.fetch_add(output_copies, std::memory_order::relaxed);
        return false;
    }
    // The job's last window: the outputs that hold its last value (a Static output, a Buffer one
    // beside a Streamed anchor) into their destinations, and a data-dependent output's extent.
    if (last) {
        for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
            const JobSlot& form = m_form.m_outputs[o];
            if (form.m_role == ANIRA_ROLE_STATE || form.streamed()) { continue; }
            if (record.m_output_binding[o] == JobBinding::Delivered) {
                record.m_output_run[o] =
                    chunk.m_output_tensors[o].shape[form.m_data_dependent_axis.value_or(0)];
                continue;
            }
            if (record.m_output_binding[o] != JobBinding::Staged || m_form.has_view(form)) {
                continue;
            }
            const anira_tensor& host = record.m_outputs[o];
            job_tensor::copy_box(chunk.m_output_tensors[o],
                                 host,
                                 host.shape,
                                 tensor_run::dtype_size(form.m_dtype));
            ++output_copies;
        }
    }
    record.m_output_copies.fetch_add(output_copies, std::memory_order::relaxed);
    record.m_windows_done.fetch_add(1, std::memory_order::relaxed);
    return true;
}

void JobTable::end_job(uint32_t slot, bool wake) noexcept {
    JobRecord& record = m_records[slot];
    // anira reads no input of the job any more (release, as behind a window).
    for (size_t i = 0; i < m_form.m_inputs.size(); ++i) {
        record.m_input_released[i].store(1, std::memory_order::release);
    }
    const auto error = static_cast<JobError>(record.m_error.load(std::memory_order::relaxed));
    anira_ticket_status status = ANIRA_TICKET_DONE;
    if (fails(error)) {
        status = ANIRA_TICKET_FAILED;
    } else if (error == JobError::Quiesced || error == JobError::Removed ||
               error == JobError::Deadline || error == JobError::Admission) {
        // A prepare or a destroy of the handler, a removal of the job's variant
        // (end_unclaimed()), a boundary past the deadline under ANIRA_LATE_DROP (the windows
        // before it are written), or admission (no window ran).
        status = ANIRA_TICKET_CANCELLED;
    } else if (record.m_cut.load(std::memory_order::relaxed)) {
        // A window skipped at the host's cancel: the windows before it are written.
        record.m_error_status.store(ANIRA_OK, std::memory_order::relaxed);
        record.m_error.store(static_cast<uint32_t>(JobError::Cancelled),
                             std::memory_order::relaxed);
        status = ANIRA_TICKET_CANCELLED;
    }
    // A continued job with windows that ended cancelled or failed loses their output: the first
    // window of a job of its stream behind it reports the loss, the stream going on (D5, D9). One
    // without a window loses nothing (its input is the next window's), and a quiesce takes the
    // stream with the table.
    if ((status == ANIRA_TICKET_CANCELLED || status == ANIRA_TICKET_FAILED) &&
        error != JobError::Quiesced && record.m_feeds_stream && m_stream != nullptr &&
        !record.m_no_window.load(std::memory_order::relaxed)) {
        m_stream->note_loss(record.m_stream_epoch,
                            record.m_sequence.load(std::memory_order::relaxed) +
                                record.m_window_count.load(std::memory_order::relaxed));
    }
    if (status == ANIRA_TICKET_DONE) {
        // A completed job (DONE or LATE, judged below): every output's extent; a Streamed
        // destination's tail past the stream (a head trim without a tail flush) zeroed: the
        // stream's silence, whatever the windows' grid.
        for (size_t o = 0; o < m_form.m_outputs.size(); ++o) {
            const JobSlot& form = m_form.m_outputs[o];
            const anira_tensor& host = record.m_outputs[o];
            int64_t extent = 0;
            if (form.m_role == ANIRA_ROLE_STATE) {
                extent = 0;
            } else if (form.streamed()) {
                const size_t time = form.m_time_axis.value_or(0);
                if (job_tensor::is_empty(host)) {
                    extent = 0;
                } else {
                    extent = host.shape[time];
                    const int64_t written = written_extent(form, record, o, extent);
                    // A continued job's destination holds what its windows completed (#350).
                    if (record.m_feeds_stream) { extent = std::max<int64_t>(written, 0); }
                    if (written < extent) {
                        const size_t element_size = tensor_run::dtype_size(host.dtype);
                        const anira_tensor tail =
                            job_tensor::slice(host, time, written, extent, element_size);
                        job_tensor::zero_box(tail, tail.shape, element_size);
                    }
                }
            } else {
                switch (record.m_output_binding[o]) {
                    case JobBinding::Staged:
                    case JobBinding::InPlace: extent = reported_extent(form, host); break;
                    case JobBinding::Delivered: extent = record.m_output_run[o]; break;
                    case JobBinding::Empty:
                        extent = form.m_time_axis.has_value() ? record.m_output_run[o]
                                 : form.m_dims.empty()        ? 1
                                                              : form.m_dims.front();
                        break;
                }
            }
            record.m_output_extent[o].store(extent, std::memory_order::relaxed);
        }
    }
    // The job's own count on its plan slot (its submit's): every run holds one of its own until
    // its model's instance went back, so the slot keeps the model loaded for them.
    if (SessionElement::PlanSlot* plan = record.m_plan_slot) { plan->release_chunk(); }
    // The end's time, read once: a completed job is judged by it (D17: LATE past its deadline,
    // under either policy, since no chunk boundary is left behind its last window), and it is the
    // end's stamp (anira_ticket_info.end_ms).
    const double end_ms = anira_now_ms();
    if (status == ANIRA_TICKET_DONE && past_deadline(record, end_ms)) {
        status = ANIRA_TICKET_LATE;
    }
    if (wake) {
        end_at(slot, status, end_ms);
    } else {
        static_cast<void>(end_record(slot, status, end_ms));
    }
}

}  // namespace anira::scheduler
