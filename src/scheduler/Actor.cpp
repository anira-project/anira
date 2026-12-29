#include "Actor.h"

#include <anira/abi/export.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace anira::scheduler {

void Actor::prepare(size_t capacity, int32_t priority, bool one_at_a_time) {
    // NOLINTNEXTLINE(modernize-avoid-c-arrays) the ring's slots, sized once here
    m_slots = std::make_unique<Slot[]>(capacity == 0 ? 1 : capacity);
    m_capacity = capacity == 0 ? 1 : capacity;
    m_priority = priority;
    m_one_at_a_time = one_at_a_time;
    m_held.store(0, std::memory_order::relaxed);
    m_head.store(0, std::memory_order::relaxed);
    m_tail.store(0, std::memory_order::relaxed);
}

bool Actor::push(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    const uint64_t tail = m_tail.load(std::memory_order::relaxed);
    if (tail - m_head.load(std::memory_order::acquire) >= m_capacity) { return false; }
    Slot& slot = m_slots[tail % m_capacity];
    slot.m_ref.store(
        static_cast<uint64_t>(ref.m_entry) | (static_cast<uint64_t>(ref.m_offer) << 32),
        std::memory_order::relaxed);
    slot.m_model.store(ref.m_model, std::memory_order::relaxed);
    slot.m_deadline_ns.store(ref.m_deadline_ns, std::memory_order::relaxed);
    // The publication (a consumer's acquire of the tail sees the entry), and the store the run
    // list's post pairs with a let-go or an instance's release (sequentially consistent, the
    // pusher's look follows it: Core's push of a chunk).
    m_tail.store(tail + 1, std::memory_order::seq_cst);
    return true;
}

bool Actor::peek(uint64_t& head, ChunkRef& ref) const noexcept ANIRA_NONBLOCKING {
    head = m_head.load(std::memory_order::seq_cst);
    if (head == m_tail.load(std::memory_order::seq_cst)) { return false; }
    const Slot& slot = m_slots[head % m_capacity];
    const uint64_t packed = slot.m_ref.load(std::memory_order::relaxed);
    ref.m_entry = static_cast<uint32_t>(packed & 0xffffffffU);
    ref.m_offer = static_cast<uint32_t>(packed >> 32);
    ref.m_model = slot.m_model.load(std::memory_order::relaxed);
    ref.m_deadline_ns = slot.m_deadline_ns.load(std::memory_order::relaxed);
    return true;
}

bool Actor::pop(uint64_t head) noexcept ANIRA_NONBLOCKING {
    // Sequentially consistent, which includes what it needs of acquire-release: the entry's
    // reads above are ordered before the producer's later overwrite of the slot, which waits for
    // the head to pass it (push's acquire of the head).
    return m_head.compare_exchange_strong(head,
                                          head + 1,
                                          std::memory_order::seq_cst,
                                          std::memory_order::relaxed);
}

}  // namespace anira::scheduler
