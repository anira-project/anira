#ifndef ANIRA_SCHEDULER_RESERVE_H
#define ANIRA_SCHEDULER_RESERVE_H

#include <anira/abi/export.h>

#include <atomic>
#include <cstdint>

#include "../utils/AtomicMax.h"

namespace anira::scheduler {

/**
 * @brief The Hard reserve (D15): how many Async chunks may run at once on the threads that serve
 * REALTIME work
 *
 * Chunks are not preempted, so a priority alone cannot keep a Hard latency's threads free: an
 * Async chunk that holds a realtime thread for its whole inference holds it from the Hard
 * session that needs it. Async chunks on the threads that serve REALTIME work (the realtime
 * threads, a host's REALTIME threads, and NORMAL work on them while it rides there) therefore run
 * at most the limit(): those threads minus the parallel inferences of every prepared Hard session
 * on them (its instances under worker execution, the shared slots under hybrid), and one when the
 * Hard sessions reserve them all (the change that makes it so logs a Warning). The normal-only
 * threads carry Async alone and need no reserve (under a realtime ANIRA_THREADS_SHARED there are
 * none: every thread that serves NORMAL work serves REALTIME work too, and NORMAL work rides within
 * the reserve).
 *
 * The threads and the Hard sessions' inferences share one word (the threads in its low half, the
 * inferences in its high half), so that limit() is one load and each change knows exactly what
 * it did to the limit (add_thread(), add_hard(): the places gained, which its caller posts for).
 *
 * A pick claims a place (try_claim()) for an Async chunk it takes on such a thread, after the
 * chunk of its session's pool and before the instance, and gives it back on a lost race; the
 * chunk's taker gives it back behind the chunk (release()), before its look at the lists. Every
 * look that posts a unit for an Async chunk reads may_take() (RunList::any_startable), so a unit
 * stands for a chunk a thread may start; a submit posts its job's unit whatever the reserve
 * (RunLists::post_for_job), a spurious one while the reserve is full. All sequentially
 * consistent, as the hold and the instances: a release and its thread's look against a look that
 * read the reserve full and posted nothing.
 */
class Reserve {
public:
    /// How many Async chunks the threads that serve REALTIME work may run at once: those threads
    /// minus the Hard sessions' parallel inferences, at least one.
    uint32_t limit() const noexcept ANIRA_NONBLOCKING {
        return limit_of(m_capacity.load(std::memory_order::seq_cst));
    }

    /// Whether a place is free now (the look's question; claims nothing).
    bool may_take() const noexcept ANIRA_NONBLOCKING {
        return m_running.load(std::memory_order::seq_cst) < limit();
    }

    /// Claims a place for an Async chunk: one compare-and-swap below the limit, false when the
    /// reserve leaves none.
    bool try_claim() noexcept ANIRA_NONBLOCKING {
        uint32_t running = m_running.load(std::memory_order::seq_cst);
        while (running < limit()) {
            if (m_running.compare_exchange_weak(running,
                                                running + 1,
                                                std::memory_order::seq_cst,
                                                std::memory_order::seq_cst)) {
#ifdef ANIRA_TEST_SEAMS
                detail::raise_to(m_high_water, running + 1);
#endif
                return true;
            }
        }
        return false;
    }

    /// Gives a place back (behind the chunk, ahead of its taker's look).
    void release() noexcept ANIRA_NONBLOCKING {
        m_running.fetch_sub(1, std::memory_order::seq_cst);
    }

    /// One thread object that serves REALTIME work counted in (`joins`) or out: the places the
    /// limit gained by this change alone, which the caller posts for (0 when it lost or kept).
    uint32_t add_thread(bool joins) noexcept { return change(k_thread, joins ? 1 : -1); }

    /// A Hard session's parallel inferences on those threads added (`delta` > 0, its prepare) or
    /// taken back (< 0, its release or its next prepare): the places the limit gained by this
    /// change alone, which the caller posts for.
    uint32_t add_hard(int32_t delta) noexcept { return change(k_hard, delta); }

    /// The thread objects that serve REALTIME work counted in.
    uint32_t threads() const noexcept {
        return static_cast<uint32_t>(m_capacity.load(std::memory_order::seq_cst) & k_half);
    }
    /// The Hard sessions' parallel inferences.
    uint32_t hard() const noexcept {
        return static_cast<uint32_t>(m_capacity.load(std::memory_order::seq_cst) >> 32U);
    }
    /// The Async chunks running on those threads now.
    uint32_t running() const noexcept { return m_running.load(std::memory_order::seq_cst); }

    /// The most Async chunks that ran on those threads at once since reset_high_water(): a test
    /// seam, counted in a build with tests (ANIRA_TEST_SEAMS), 0 in any other.
    uint32_t high_water() const noexcept { return m_high_water.load(std::memory_order::relaxed); }
    void reset_high_water() noexcept { m_high_water.store(0, std::memory_order::relaxed); }

private:
    static constexpr uint64_t k_half = 0xffffffffULL;
    static constexpr uint64_t k_thread = 1;                ///< one thread, in the low half
    static constexpr uint64_t k_hard = uint64_t{1} << 32;  ///< one inference, in the high half

    /// The limit a word of threads and inferences gives.
    static uint32_t limit_of(uint64_t capacity) noexcept {
        const auto threads = static_cast<uint32_t>(capacity & k_half);
        const auto hard = static_cast<uint32_t>(capacity >> 32U);
        return threads > hard ? threads - hard : 1U;
    }

    /// Adds `count` units of `unit` to the word (subtracts for a negative count) and returns the
    /// places the limit gained from the word before to the word after.
    uint32_t change(uint64_t unit, int32_t count) noexcept {
        if (count == 0) { return 0; }
        const uint64_t amount = unit * static_cast<uint64_t>(count < 0 ? -int64_t{count} : count);
        const uint64_t before = count > 0
                                    ? m_capacity.fetch_add(amount, std::memory_order::seq_cst)
                                    : m_capacity.fetch_sub(amount, std::memory_order::seq_cst);
        const uint64_t after = count > 0 ? before + amount : before - amount;
        const uint32_t limit_before = limit_of(before);
        const uint32_t limit_after = limit_of(after);
        return limit_after > limit_before ? limit_after - limit_before : 0U;
    }

    std::atomic<uint64_t> m_capacity{0};  ///< threads (low half), Hard inferences (high half)
    std::atomic<uint32_t> m_running{0};
    std::atomic<uint32_t> m_high_water{0};
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_RESERVE_H
