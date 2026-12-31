#include "Actor.h"

#include <anira/abi/export.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>

namespace anira::scheduler {

void Actor::prepare(size_t capacity, int32_t priority, bool one_at_a_time, bool multi_producer) {
    // NOLINTNEXTLINE(modernize-avoid-c-arrays) the ring's slots, sized once here
    m_slots = std::make_unique<Slot[]>(capacity == 0 ? 1 : capacity);
    m_capacity = capacity == 0 ? 1 : capacity;
    m_priority = priority;
    m_one_at_a_time = one_at_a_time;
    m_multi_producer = multi_producer;
    // Position p of the first lap is free for its producer at p.
    for (size_t i = 0; i < m_capacity; ++i) {
        m_slots[i].m_sequence.store(i, std::memory_order::relaxed);
    }
    m_held.store(0, std::memory_order::relaxed);
    m_head.store(0, std::memory_order::relaxed);
    m_tail.store(0, std::memory_order::relaxed);
}

uint32_t Actor::weight_of_nice(int32_t nice) noexcept {
    // Linux's sched_prio_to_weight (kernel/sched/core.c): nice -20 to 19.
    static constexpr std::array<uint32_t, 40> k_weights{
        88761, 71755, 56483, 46273, 36291, 29154, 23254, 18705, 14949, 11916,
        9548,  7620,  6100,  4904,  3906,  3121,  2501,  1991,  1586,  1277,
        1024,  820,   655,   526,   423,   335,   272,   215,   172,   137,
        110,   87,    70,    56,    45,    36,    29,    23,    18,    15};
    // The table's index: nice -20 is its first entry.
    const int32_t index = std::clamp(nice, -20, 19) + 20;
    return k_weights.at(static_cast<size_t>(index));
}

void Actor::write(Slot& slot, const ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    slot.m_ref.store(
        static_cast<uint64_t>(ref.m_entry) | (static_cast<uint64_t>(ref.m_offer) << 32),
        std::memory_order::relaxed);
    slot.m_model.store(ref.m_model, std::memory_order::relaxed);
    slot.m_deadline_ns.store(ref.m_deadline_ns, std::memory_order::relaxed);
}

void Actor::read(const Slot& slot, ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    const uint64_t packed = slot.m_ref.load(std::memory_order::relaxed);
    ref.m_entry = static_cast<uint32_t>(packed & 0xffffffffU);
    ref.m_offer = static_cast<uint32_t>(packed >> 32);
    ref.m_model = slot.m_model.load(std::memory_order::relaxed);
    ref.m_deadline_ns = slot.m_deadline_ns.load(std::memory_order::relaxed);
}

bool Actor::push(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    const uint64_t tail = m_tail.load(std::memory_order::relaxed);
    if (tail - m_head.load(std::memory_order::acquire) >= m_capacity) { return false; }
    write(m_slots[tail % m_capacity], ref);
    // The publication (a consumer's acquire of the tail sees the entry), and the store the run
    // list's post pairs with a let-go or an instance's release (sequentially consistent, the
    // pusher's look follows it: Core's push of a chunk).
    m_tail.store(tail + 1, std::memory_order::seq_cst);
    return true;
}

bool Actor::push_shared(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    uint64_t tail = m_tail.load(std::memory_order::relaxed);
    for (;;) {
        Slot& slot = m_slots[tail % m_capacity];
        const uint64_t sequence = slot.m_sequence.load(std::memory_order::acquire);
        if (sequence == tail) {
            // The position is free: claim it, then write and publish the entry.
            if (m_tail.compare_exchange_weak(tail,
                                             tail + 1,
                                             std::memory_order::seq_cst,
                                             std::memory_order::relaxed)) {
                // Release, ahead of the entry's stores: a consumer that reads one of them and then
                // looks at the head (still_head()'s acquire fence) reads the pop of the previous
                // lap's entry, which the sequence's acquire above follows.
                std::atomic_thread_fence(std::memory_order::release);
                write(slot, ref);
                // Sequentially consistent: the pusher's look behind it (the session's hold, a
                // free chunk, an instance) and a releaser's look at the ring after its release
                // see one another (the run list's post rule).
                slot.m_sequence.store(tail + 1, std::memory_order::seq_cst);
                return true;
            }
        } else if (sequence < tail) {
            // The entry of the previous lap has not been popped: the ring is full.
            return false;
        } else {
            // Another producer took the position: look at the tail again.
            tail = m_tail.load(std::memory_order::relaxed);
        }
    }
}

bool Actor::peek(uint64_t& head, ChunkRef& ref) const noexcept ANIRA_NONBLOCKING {
    head = m_head.load(std::memory_order::seq_cst);
    if (head == m_tail.load(std::memory_order::seq_cst)) { return false; }
    const Slot& slot = m_slots[head % m_capacity];
    // Several producers: the position may be claimed and its entry not yet published.
    if (m_multi_producer && slot.m_sequence.load(std::memory_order::seq_cst) != head + 1) {
        return false;
    }
    read(slot, ref);
    return true;
}

bool Actor::still_head(uint64_t head) const noexcept ANIRA_NONBLOCKING {
    assert(m_multi_producer && "still_head pairs with push_shared's fence alone");
    // Acquire: the entry's reads above (peek) are ordered before the head's load, so a read of
    // the next lap's entry (behind push_shared()'s release fence) makes the load read the pop.
    std::atomic_thread_fence(std::memory_order::acquire);
    return m_head.load(std::memory_order::seq_cst) == head;
}

bool Actor::pop(uint64_t head) noexcept ANIRA_NONBLOCKING {
    // Sequentially consistent, which includes what it needs of acquire-release: the entry's
    // reads above are ordered before the producer's later overwrite of the slot, which waits for
    // the head to pass it (push's acquire of the head; push_shared's of the entry's sequence).
    if (!m_head.compare_exchange_strong(head,
                                        head + 1,
                                        std::memory_order::seq_cst,
                                        std::memory_order::relaxed)) {
        return false;
    }
    if (m_multi_producer) {
        // The entry is free for the producer of the next lap's position.
        m_slots[head % m_capacity].m_sequence.store(head + m_capacity, std::memory_order::release);
    }
    return true;
}

uint32_t Actor::withdraw(Withdrawn withdrawn, void* context) noexcept {
    // A single-producer ring (a Hard session's) has no sequences to wait on and no jobs: nothing
    // to withdraw.
    if (!m_multi_producer) { return 0; }
    // The one consumer: the head moves only here until the session is back on its list.
    const uint64_t head = m_head.load(std::memory_order::seq_cst);
    const uint64_t end = m_tail.load(std::memory_order::seq_cst);
    // Every position up to the tail is claimed; a producer publishes the one it claimed right
    // behind its claim. Acquire: its entry is this thread's to read and to move. Natively the
    // control thread sleeps between two looks, so a producer that a control thread of a higher
    // priority preempted on its CPU gets to publish; on WebAssembly it spins, as
    // Core::wait_until_unused does and for its reasons.
    for (uint64_t position = head; position < end; ++position) {
        const Slot& slot = m_slots[position % m_capacity];
        while (slot.m_sequence.load(std::memory_order::acquire) != position + 1) {
#ifndef __EMSCRIPTEN__
            std::this_thread::sleep_for(std::chrono::microseconds(1));
#endif
        }
    }
    // The first pass, in ring order: which entries leave (marked in place; no producer writes a
    // published position before a pop gave it back).
    uint32_t taken = 0;
    for (uint64_t position = head; position < end; ++position) {
        Slot& slot = m_slots[position % m_capacity];
        ChunkRef ref;
        read(slot, ref);
        if (withdrawn(context, ref)) {
            slot.m_ref.store(k_withdrawn, std::memory_order::relaxed);
            ++taken;
        }
    }
    if (taken == 0) { return 0; }
    // The second pass, from the tail back: every kept entry moves up behind the ones kept after
    // it, so they keep their order and end at the tail; the positions left at the head are the
    // ones taken off. A moved entry keeps its position's sequence (published).
    uint64_t kept_from = end;
    for (uint64_t position = end; position-- > head;) {
        const Slot& from = m_slots[position % m_capacity];
        if (from.m_ref.load(std::memory_order::relaxed) == k_withdrawn) { continue; }
        --kept_from;
        if (kept_from == position) { continue; }
        ChunkRef ref;
        read(from, ref);
        write(m_slots[kept_from % m_capacity], ref);
    }
    // The positions at the head go back to the producers, as a consumer's pops give them back.
    // Behind the moves: a pick that reads the new head (sequentially consistent) reads them.
    for (uint64_t position = head; position < kept_from; ++position) {
        [[maybe_unused]] const bool popped = pop(position);
        assert(popped && "a pick popped a ring its session's control thread holds");
    }
    return taken;
}

}  // namespace anira::scheduler
