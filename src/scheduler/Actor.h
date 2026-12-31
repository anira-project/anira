#ifndef ANIRA_SCHEDULER_ACTOR_H
#define ANIRA_SCHEDULER_ACTOR_H

#include <anira/abi/export.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "../utils/AtomicMax.h"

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
    /// An Async job's: its deadline, INT64_MAX for a job without one (last in its priority).
    int64_t m_deadline_ns = 0;

    static constexpr uint32_t k_offer = 1U << 31;
    static constexpr uint32_t k_sequence_mask = (1U << 24) - 1;
    /// An Async job (scheduler::JobTable): m_entry is its ticket's slot, not a struct of the pool,
    /// and the low 16 bits of m_offer its generation. The pick claims a free chunk of the
    /// session's pool for it before it takes it (SessionElement::claim_job_chunk).
    static constexpr uint32_t k_job = 1U << 30;
    static constexpr uint32_t k_generation_mask = 0xffffU;
    /// An Async job of several windows (a Streamed job the ViewChunker cuts, #346): the reference
    /// stays at its ring's head until a pick claims the job's last window
    /// (scheduler::JobTable::claim_windows), so each window is one pick; that pick pops it.
    static constexpr uint32_t k_several_windows = 1U << 29;

    bool offer() const noexcept { return (m_offer & k_offer) != 0; }
    uint32_t sequence() const noexcept { return m_offer & k_sequence_mask; }
    bool job() const noexcept { return (m_offer & k_job) != 0; }
    uint32_t generation() const noexcept { return m_offer & k_generation_mask; }
    bool several_windows() const noexcept { return (m_offer & k_several_windows) != 0; }
};

/// What a pick claimed of the job a reference names (scheduler::JobTable::claim_windows): the
/// first window and how many; one window, the job's first and last, for a job of one window.
struct WindowClaim {
    uint32_t m_first = 0;  ///< the first window claimed
    uint32_t m_count = 0;  ///< how many (0: none left, or the reference is stale)
    bool m_last = false;   ///< the claim took the job's last window: its taker pops the ring
};

/**
 * @brief A session on the run list (D15, #337): its ring of chunk references, single-producer
 * (a Hard session's) or multi-producer (an Async session's)
 *
 * The session's driver thread (or, at quiescence, its control thread: a warm-up pass) pushes;
 * any inference thread pops, and so does the control thread of an Async session it set aside
 * off its run list (withdraw(): a removal of a variant takes the references of the variant's
 * jobs off, a job of several windows that stays at the head while partly claimed included). The
 * ring's own indices are the session's runnable flag: a push publishes its entry with the tail
 * (release), and nothing is linked anywhere, so the push is a few stores and allocates nothing.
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
 *
 * An Async session's ring has several producers: every thread that submits a job pushes
 * (push_shared(), from any thread at once). Each entry then carries a sequence word (Vyukov's
 * bounded queue): a producer claims a position with a compare-and-swap of the tail, writes the
 * entry and publishes it by its sequence; a consumer reads an entry only once its sequence says
 * published, and the pop gives the entry back to the producers by its sequence. The tail and the
 * head still only grow, and a pop is still one compare-and-swap of the head.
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
     * @param capacity The most chunk references the ring holds: the session's struct pool (an
     * Async session's ticket table)
     * @param priority The session's priority on its list (anira_handler_get_scheduling's value)
     * @param one_at_a_time Whether the session's chunks run one at a time, in order
     * @param multi_producer Whether several threads push at once (push_shared(): an Async
     * session's submits); else one producer pushes (push())
     */
    void prepare(size_t capacity,
                 int32_t priority,
                 bool one_at_a_time,
                 bool multi_producer = false);

    /// The single producer: appends `ref`; false, and nothing appended, when the ring is full.
    bool push(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING;

    /// One of several producers (a ring prepared multi_producer): appends `ref`, from any thread
    /// at once; false, and nothing appended, when the ring is full. Lock-free: a producer whose
    /// claim of the tail loses to another one's claims the next position. The publication (the
    /// entry's sequence) is sequentially consistent: the producer's look behind it pairs with a
    /// release and its thread's look at the ring.
    bool push_shared(const ChunkRef& ref) noexcept ANIRA_NONBLOCKING;

    /// Consumer: the head's index and its entry; false when the ring is empty. The entry is
    /// valid only if pop(head) succeeds afterwards.
    bool peek(uint64_t& head, ChunkRef& ref) const noexcept ANIRA_NONBLOCKING;

    /// Consumer: takes the entry at `head` (peek()'s); false when another consumer took it.
    bool pop(uint64_t head) noexcept ANIRA_NONBLOCKING;

    /// Consumer: whether `head` (peek()'s) is still the ring's head, which proves the entry peek()
    /// read there whole without a pop: the producer of the slot's next lap writes it only behind a
    /// pop of `head` (an acquire fence ahead of the head's load, against push_shared()'s release
    /// fence ahead of the entry's stores: a read of a later lap's entry reads the head moved). For
    /// a reference that stays at the head while several picks take it (ChunkRef::several_windows),
    /// which only a ring of several producers (an Async session's) holds: push() has no such fence,
    /// and peek() reads no sequence there. withdraw() moves entries without a pop, but only while
    /// no pick reads the ring (its session set aside), so no pick's look spans it.
    bool still_head(uint64_t head) const noexcept ANIRA_NONBLOCKING;

    /// Whether withdraw() takes an entry off the ring: `context` is withdraw()'s.
    using Withdrawn = bool (*)(void* context, const ChunkRef& ref) noexcept;

    /**
     * @brief Takes the entries `withdrawn` names off a multi-producer ring and keeps the others
     * in their order (an Async session's, at a removal of a variant: RunLists::withdraw_jobs)
     *
     * The control thread, as the ring's one consumer: its session is off its run list
     * (RunList::Aside), so no pick reads the ring, while its producers may still push behind
     * the tail. Over the entries from the head to the tail as the call first reads it: it waits
     * until each is published (a producer between its claim of the position and its
     * publication, a few stores; natively it sleeps between two looks), asks `withdrawn(context,
     * ref)` of each in ring order, then moves the kept ones toward that tail, in order, and pops as
     * many positions at the head as it took entries off (their producers' next lap may reuse them).
     * An entry pushed behind that tail is not looked at. No allocation. Nothing on a
     * single-producer ring.
     *
     * @return How many entries it took off
     */
    uint32_t withdraw(Withdrawn withdrawn, void* context) noexcept;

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

    /**
     * @brief The session's weight in a fair-share list (RunList::Order::FairShare): the kernel's
     * weight of its nice value (weight_of_nice(); nice 0 is 1024), set at prepare
     *
     * Control thread, while the session is off its list. Its virtual time starts over at 0: the
     * list places it at its floor when it adds it (RunList::add).
     */
    void set_weight(uint32_t weight) noexcept {
        m_weight = weight == 0 ? 1U : weight;
        m_vtime.store(0, std::memory_order::relaxed);
    }

    /// The session's weight (set_weight(); 1024 unless set).
    uint32_t weight() const noexcept { return m_weight; }

    /// The session's virtual time: the run time its chunks took, each nanosecond counted 1024 /
    /// weight() times (relaxed: a fair share is an order, not a guarantee of each pick).
    uint64_t vtime() const noexcept ANIRA_NONBLOCKING {
        return m_vtime.load(std::memory_order::relaxed);
    }

    /// Charges `run_ns` nanoseconds of a chunk's run to the session's virtual time (the taker,
    /// behind the chunk; several takers at once add each their own).
    void charge(uint64_t run_ns) noexcept ANIRA_NONBLOCKING {
        m_vtime.fetch_add(run_ns * 1024U / m_weight, std::memory_order::relaxed);
    }

    /// Raises the virtual time to `floor` when it is below (a session that was idle, or new,
    /// starts at the list's floor and does not run ahead for the time it was away).
    void lift_vtime(uint64_t floor) noexcept ANIRA_NONBLOCKING { detail::raise_to(m_vtime, floor); }

    /// The kernel's weight of a nice value (its fair class's table: nice 0 is 1024, each step
    /// about 1.25 times; -20 is 88761, 19 is 15). A value out of -20 to 19 is clamped.
    static uint32_t weight_of_nice(int32_t nice) noexcept;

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
    /// look at the list after this, InferenceThread::run_taken's and run_job's, and the look at
    /// the ring in RunList::take).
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
        /// A multi-producer ring's sequence (the class's comment): position p's entry is free
        /// for its producer at p, published at p + 1, free again for position p + capacity.
        std::atomic<uint64_t> m_sequence{0};
    };

    /// What withdraw() marks an entry it takes off with, between its two passes: no reference has
    /// both k_offer and k_job.
    static constexpr uint64_t k_withdrawn = ~uint64_t{0};

    /// Writes `ref` into `slot` (relaxed: the publication orders it).
    static void write(Slot& slot, const ChunkRef& ref) noexcept ANIRA_NONBLOCKING;
    /// Reads `slot` into `ref` (relaxed: valid only when the pop that follows succeeds).
    static void read(const Slot& slot, ChunkRef& ref) noexcept ANIRA_NONBLOCKING;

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
    uint32_t m_weight = 1024;
    std::atomic<uint64_t> m_vtime{0};
    std::atomic<uint32_t> m_held{0};
    bool m_one_at_a_time = false;
    bool m_multi_producer = false;
    /// The next entry to push: the single producer's alone, or claimed by a compare-and-swap of
    /// the producers of a multi-producer ring.
    alignas(k_false_sharing_span) std::atomic<uint64_t> m_tail{0};
};

}  // namespace scheduler

}  // namespace anira

#endif  // ANIRA_SCHEDULER_ACTOR_H
