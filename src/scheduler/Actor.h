#ifndef ANIRA_SCHEDULER_ACTOR_H
#define ANIRA_SCHEDULER_ACTOR_H

#include <anira/abi/export.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace anira {

namespace engine {
class Loaded;  // src/engines/Adapter.h: the loaded model whose shared instance a chunk claims
}  // namespace engine

namespace scheduler {

/// How far apart two atomics that different threads write are kept: 128 bytes on 64-bit ARM,
/// whose cores (Apple's among them) move lines of 128 bytes between them, 64 elsewhere.
#if defined(__aarch64__) || defined(_M_ARM64)
inline constexpr size_t k_false_sharing_span = 128;
#else
inline constexpr size_t k_false_sharing_span = 64;
#endif

/**
 * @brief One chunk of a session as the run list names it: a reference, never the chunk
 *
 * The driver thread pushes it on its session's ring (Actor::push) when it forms the chunk for
 * the inference threads; an inference thread reads it at the ring's head to choose (the order:
 * the session's priority, then this deadline) and to claim what the chunk needs before taking
 * it (an instance of m_model), and takes it by popping the head (Actor::pop).
 */
struct ChunkRef {
    /// The chunk's struct: its index in the session's pool (ThreadSafeStruct::m_entry).
    uint32_t m_entry = 0;
    /// 0 for a chunk the inference threads run (worker execution); for a hybrid call's offer,
    /// k_offer with the claim sequence of the chunk's formation in the low 24 bits, which the
    /// taker claims the chunk under (CompletionWord::claim_for_pool).
    uint32_t m_offer = 0;
    /// The loaded model whose shared instance the chunk runs on, claimed before the chunk is
    /// taken; null for a chunk that claims none (a session's own executor, or the engine room's
    /// claim loop).
    engine::Loaded* m_model = nullptr;
    /// When the driver thread will collect the chunk (D15): nanoseconds of
    /// std::chrono::steady_clock (the forming call's start plus the chunk's deadline after it).
    int64_t m_deadline_ns = 0;

    static constexpr uint32_t k_offer = 1U << 31;
    static constexpr uint32_t k_sequence_mask = (1U << 24) - 1;

    bool offer() const noexcept { return (m_offer & k_offer) != 0; }
    uint32_t sequence() const noexcept { return m_offer & k_sequence_mask; }
};

/**
 * @brief A session on the run list (D15, #337): its single-producer ring of chunk references
 *
 * The session's driver thread (or, at quiescence, its control thread: a warm-up pass) pushes;
 * any inference thread pops. The ring's own indices are the session's runnable flag: a push
 * publishes its entry with the tail (release), and nothing is linked anywhere, so the push is a
 * few stores and allocates nothing.
 *
 * A pop is one compare-and-swap of the head. A consumer reads the entry at the head before its
 * compare-and-swap (an entry's fields are atomics, read relaxed): when the producer overwrote
 * the slot meanwhile the head had moved, and the compare-and-swap fails, so a torn read is
 * never used. The head and the tail only grow (64 bits).
 *
 * A session whose chunks run one at a time, in order (a stateful worker session: its own
 * executor carries the model's state from one chunk to the next), is held by the thread that
 * takes its chunk (try_hold(), a compare-and-swap) until that chunk is done (let_go()); only the
 * holder pops. Its next chunk becomes claimable at the let-go: that thread posts its unit.
 */
class Actor {
public:
    Actor() = default;
    ~Actor() = default;
    Actor(const Actor&) = delete;
    Actor& operator=(const Actor&) = delete;
    Actor(Actor&&) = delete;
    Actor& operator=(Actor&&) = delete;

    /**
     * @brief Sizes the ring for `capacity` chunks and sets what the run list orders by
     *
     * Control thread, while no thread pushes or pops (the session is off the run list and its
     * ring empty): allocates. Every index starts over.
     *
     * @param capacity The most chunk references the ring holds: the session's struct pool
     * @param priority The session's priority on its list (anira_handler_get_scheduling's value)
     * @param one_at_a_time Whether the session's chunks run one at a time, in order
     */
    void prepare(size_t capacity, int32_t priority, bool one_at_a_time);

    /// Producer: appends `ref`; false, and nothing appended, when the ring is full.
    bool push(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING;

    /// Consumer: the head's index and its entry; false when the ring is empty. The entry is
    /// valid only if pop(head) succeeds afterwards.
    bool peek(uint64_t& head, ChunkRef& ref) const noexcept ANIRA_NONBLOCKING;

    /// Consumer: takes the entry at `head` (peek()'s); false when another consumer took it.
    bool pop(uint64_t head) noexcept ANIRA_NONBLOCKING;

    /// Whether the ring holds no chunk (sequentially consistent: the run list's posts pair it
    /// with the hold and the instances).
    bool empty() const noexcept ANIRA_NONBLOCKING {
        return m_head.load(std::memory_order::seq_cst) == m_tail.load(std::memory_order::seq_cst);
    }

    /// Whether the ring holds one reference at most: nothing ahead of the one its producer just
    /// pushed (sequentially consistent, the push's look: Core::push_chunk).
    bool holds_one_at_most() const noexcept ANIRA_NONBLOCKING {
        return m_tail.load(std::memory_order::seq_cst) - m_head.load(std::memory_order::seq_cst) <=
               1;
    }

    /// How many chunk references the ring holds now (a relaxed snapshot; a test seam).
    size_t size() const noexcept {
        return static_cast<size_t>(m_tail.load(std::memory_order::relaxed) -
                                   m_head.load(std::memory_order::relaxed));
    }

    /// Whether the session's chunks run one at a time (prepare()).
    bool one_at_a_time() const noexcept { return m_one_at_a_time; }

    /// The session's priority on its list (prepare()).
    int32_t priority() const noexcept { return m_priority; }

    /// Takes the session's hold (one at a time): one compare-and-swap, false while another
    /// thread holds it.
    bool try_hold() noexcept ANIRA_NONBLOCKING {
        uint32_t free = 0;
        return m_held.compare_exchange_strong(free,
                                              1,
                                              std::memory_order::seq_cst,
                                              std::memory_order::relaxed);
    }

    /// Gives the hold back (sequentially consistent: a push that read it held is seen by the
    /// look at the ring after this, InferenceThread::run_taken's and RunList::take's).
    void let_go() noexcept ANIRA_NONBLOCKING { m_held.store(0, std::memory_order::seq_cst); }

    /// Whether a thread holds the session (one at a time).
    bool held() const noexcept ANIRA_NONBLOCKING {
        return m_held.load(std::memory_order::seq_cst) != 0;
    }

    /// The ring's capacity (prepare()).
    size_t capacity() const noexcept { return m_capacity; }

private:
    /// One entry of the ring: ChunkRef's fields, each an atomic (see the class's comment).
    struct Slot {
        std::atomic<uint64_t> m_ref{0};  ///< m_entry | m_offer << 32
        std::atomic<engine::Loaded*> m_model{nullptr};
        std::atomic<int64_t> m_deadline_ns{0};
    };

    static_assert(std::atomic<uint64_t>::is_always_lock_free &&
                      std::atomic<int64_t>::is_always_lock_free &&
                      std::atomic<engine::Loaded*>::is_always_lock_free,
                  "the run list's ring is read and written on real-time threads: it requires "
                  "lock-free 64-bit atomics");

    /// The next entry to pop: the consumers' (compare-and-swap). On the consumers' line, beside
    /// what a pick reads with it and the hold it takes; the producer's tail on a line of its own.
    alignas(k_false_sharing_span) std::atomic<uint64_t> m_head{0};
    std::unique_ptr<Slot[]> m_slots;  // NOLINT(modernize-avoid-c-arrays) sized at prepare
    size_t m_capacity = 0;
    int32_t m_priority = 0;
    std::atomic<uint32_t> m_held{0};
    bool m_one_at_a_time = false;
    /// The next entry to push: the producer's alone.
    alignas(k_false_sharing_span) std::atomic<uint64_t> m_tail{0};
};

}  // namespace scheduler

}  // namespace anira

#endif  // ANIRA_SCHEDULER_ACTOR_H
