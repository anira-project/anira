#ifndef ANIRA_SCHEDULER_RESERVE_H
#define ANIRA_SCHEDULER_RESERVE_H

#include <anira/abi/export.h>

#include <atomic>
#include <cstdint>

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
 * Hard sessions reserve them all (the prepare that makes it so logs a Warning). The normal-only
 * threads carry Async alone and need no reserve.
 *
 * A pick claims a place (try_claim()) for an Async chunk it takes on such a thread, after the
 * chunk of its session's pool and before the instance, and gives it back on a lost race; the
 * chunk's taker gives it back behind the chunk (release()), before its look at the lists. Every
 * look that posts a unit for an Async chunk reads may_take() (RunList::any_startable, the
 * submit's look), so a unit stands for a chunk a thread may start. All sequentially consistent,
 * as the hold and the instances: a release and its thread's look against a look that read the
 * reserve full and posted nothing.
 */
class Reserve {
public:
    /// How many Async chunks the threads that serve REALTIME work may run at once: those threads
    /// minus the Hard sessions' parallel inferences, at least one.
    uint32_t limit() const noexcept ANIRA_NONBLOCKING {
        const uint32_t threads = m_threads.load(std::memory_order::seq_cst);
        const uint32_t hard = m_hard.load(std::memory_order::seq_cst);
        return threads > hard ? threads - hard : 1U;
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
                note_running(running + 1);
                return true;
            }
        }
        return false;
    }

    /// Gives a place back (behind the chunk, ahead of its taker's look).
    void release() noexcept ANIRA_NONBLOCKING {
        m_running.fetch_sub(1, std::memory_order::seq_cst);
    }

    /// A thread object that serves REALTIME work made (+1) or destroyed (-1): control thread.
    void add_thread(int32_t delta) noexcept {
        m_threads.fetch_add(static_cast<uint32_t>(delta), std::memory_order::seq_cst);
    }

    /// A Hard session's parallel inferences on those threads added (its prepare) or taken back
    /// (its release, its next prepare): control thread.
    void add_hard(int32_t delta) noexcept {
        m_hard.fetch_add(static_cast<uint32_t>(delta), std::memory_order::seq_cst);
    }

    /// The thread objects that serve REALTIME work.
    uint32_t threads() const noexcept { return m_threads.load(std::memory_order::seq_cst); }
    /// The Hard sessions' parallel inferences.
    uint32_t hard() const noexcept { return m_hard.load(std::memory_order::seq_cst); }
    /// The Async chunks running on those threads now.
    uint32_t running() const noexcept { return m_running.load(std::memory_order::seq_cst); }

    /// The most Async chunks that ran on those threads at once since reset_high_water() (a test
    /// seam, kept in every build: one relaxed maximum per claim).
    uint32_t high_water() const noexcept { return m_high_water.load(std::memory_order::relaxed); }
    void reset_high_water() noexcept { m_high_water.store(0, std::memory_order::relaxed); }

private:
    void note_running(uint32_t running) noexcept {
        uint32_t seen = m_high_water.load(std::memory_order::relaxed);
        while (running > seen &&
               !m_high_water.compare_exchange_weak(seen, running, std::memory_order::relaxed)) {}
    }

    std::atomic<uint32_t> m_threads{0};
    std::atomic<uint32_t> m_hard{0};
    std::atomic<uint32_t> m_running{0};
    std::atomic<uint32_t> m_high_water{0};
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_RESERVE_H
