#ifndef ANIRA_SCHEDULER_COMPLETIONWORD_H
#define ANIRA_SCHEDULER_COMPLETIONWORD_H

#include <atomic>
#include <chrono>
#include <cstdint>

#include "../utils/Semaphore.h"

namespace anira {

/**
 * @brief A chunk's completion word: whether its inference is done, and whether a waiter
 * sleeps for it
 *
 * One atomic word per chunk (SessionElement::ThreadSafeStruct::m_completion) and the semaphore
 * a blocked waiter sleeps on. The word holds five bits and a sequence:
 * - DONE (k_done): the chunk's inference is over (run, failed, or completed as zeros) and its
 *   outputs are written. Set once per chunk, by whoever completes it.
 * - WAITER (k_waiter): a waiter registered for the chunk and may be asleep on the semaphore.
 * - The claim state of a chunk of a session on the driver thread (inline and hybrid execution):
 *   UNCLAIMED (k_state_unclaimed) from its formation until somebody claims it to run it; DRIVER
 *   (k_state_driver) from the driver thread's claim (claim_for_driver()), which sets DONE itself
 *   behind the inference in the same call (Core::run_batch); POOL (k_state_pool) from the claim
 *   of an inference thread that took the chunk's offer under hybrid execution
 *   (claim_for_pool()), which sets DONE at the end of its run. Nobody waits for an UNCLAIMED or a
 *   DRIVER chunk (awaits_driver()); the driver thread waits for a POOL one as for a worker chunk.
 * - The claim sequence (bits k_sequence_shift and up): which formation of the struct the claim
 *   state belongs to, the session's count of the chunks it formed (form_unclaimed()). A hybrid
 *   offer carries it, so an offer that outlived its chunk (the struct collected and formed again
 *   meanwhile) finds another sequence and claims nothing.
 * No bit: a worker chunk formed and in flight (on its session's ring, or running on an inference
 * thread), or a free struct.
 *
 * Who writes what, and with which order:
 * - The driver thread clears the word (reset(), relaxed) when it frees the struct after
 *   collecting the chunk or reclaiming it as stale, and a reset of the session clears every
 *   free struct's. A formed chunk therefore starts with neither bit; the hand-off to the
 *   inference threads (the push on the session's ring of the run list) publishes that to the
 *   completer.
 * - The driver thread forms a driver-thread session's chunk UNCLAIMED with its sequence (a
 *   release store: what the chunk's formation wrote is the claimer's to read once its claim
 *   acquired the word). Each claim is one compare-and-swap from that exact value, the driver
 *   thread's and an inference thread's alike, so exactly one of them runs the chunk.
 * - The completer (an inference thread at the end of its run, a release's or a prepare's
 *   quiesce, the driver thread for a chunk it drops) sets DONE with one fetch_or (acq_rel: the
 * chunk's outputs are published by it) and calls the semaphore's release only when WAITER was set
 * before it. The fetch_or is its last access of the word; the release that may follow touches the
 * semaphore alone.
 * - A waiter (wait_until(): the driver thread inside a bounded or unbounded wait, prepare's
 *   thread in a warm-up pass) sets WAITER with a fetch_or (acq_rel) and sleeps only when DONE
 *   was not set before it. It gives up at its deadline by clearing WAITER with a fetch_and
 *   (acq_rel), whose old value says whether DONE came first after all.
 * - Every path that does not wait reads the word alone (done(), an acquire load): the
 *   nonblocking collection, the reclaim of stale structs, the reset. None of them calls the
 *   semaphore, and the completer calls it only for a registered waiter, so a stream nobody
 *   waits for never touches it.
 *
 * Why no wake is lost: the two fetch_ors are read-modify-writes of one atomic, so one of them
 * is first in the word's modification order and the second reads the first's bit. Either the
 * waiter sees DONE and does not sleep, or the completer sees WAITER and releases.
 *
 * Why a wake is only a hint: a waiter that wakes re-reads the word, and sleeps again without
 * DONE until its deadline. A wake from this chunk's completer always finds DONE: the
 * completer's fetch_or is sequenced before its release, and the release happens before the
 * acquire it ends. A wake without DONE is a count left behind by an earlier chunk of the same
 * struct.
 *
 * Where a leftover count comes from: only from a waiter that returned true without consuming
 * the release its completer owed it, because it read DONE in the word instead. That is a slice
 * that timed out and whose re-read then found DONE, the withdrawal's fetch_and that read DONE,
 * and a wake on a leftover count whose re-read found DONE: each time the completer had seen the
 * WAITER bit, and its release lands on the semaphore after the waiter stopped taking. Such a
 * count costs the next waiter of this struct one spurious wake and nothing else, and the
 * semaphore counts, so a second release on top of it never overflows.
 */
class CompletionWord {
public:
    /// The chunk's inference is over and its outputs are written.
    static constexpr uint32_t k_done = 1U << 0U;
    /// A waiter registered for the chunk.
    static constexpr uint32_t k_waiter = 1U << 1U;
    /// A driver-thread session's chunk, formed and not claimed yet.
    static constexpr uint32_t k_state_unclaimed = 1U << 2U;
    /// A driver-thread session's chunk the driver thread claimed and runs.
    static constexpr uint32_t k_state_driver = 1U << 3U;
    /// A hybrid session's chunk an inference thread claimed through its offer and runs.
    static constexpr uint32_t k_state_pool = 1U << 4U;
    /// The claim states together.
    static constexpr uint32_t k_states = k_state_unclaimed | k_state_driver | k_state_pool;
    /// Where the claim sequence starts in the word.
    static constexpr uint32_t k_sequence_shift = 8U;
    /// The claim sequence's values: 24 bits, wrapping.
    static constexpr uint32_t k_sequence_mask = (1U << (32U - k_sequence_shift)) - 1U;

    CompletionWord() = default;
    ~CompletionWord() = default;
    CompletionWord(const CompletionWord&) = delete;
    CompletionWord& operator=(const CompletionWord&) = delete;
    CompletionWord(CompletionWord&&) = delete;
    CompletionWord& operator=(CompletionWord&&) = delete;

    /// No chunk done, nobody waits: what a free struct reads. The driver thread, while the
    /// struct is not in flight (no completer and no waiter can touch the word).
    void reset() noexcept { m_word.store(0, std::memory_order::relaxed); }

    /// The chunk is done: DONE, and the semaphore's release for a registered waiter. Exactly
    /// once per chunk, by whoever completes it, after its outputs are written. Wait-free unless
    /// a waiter registered (the release may then enter the kernel to wake it).
    void complete() noexcept {
        const uint32_t before = m_word.fetch_or(k_done, std::memory_order::acq_rel);
        if ((before & k_waiter) != 0) { m_semaphore.release(); }
    }

    /// Whether the chunk is done; when it is, its outputs are visible to the caller. One
    /// acquire load: no semaphore, no clock.
    [[nodiscard]] bool done() const noexcept {
        return (m_word.load(std::memory_order::acquire) & k_done) != 0;
    }

    /// The word of an UNCLAIMED chunk of claim sequence `sequence` (taken modulo the mask).
    [[nodiscard]] static constexpr uint32_t unclaimed_word(uint32_t sequence) noexcept {
        return k_state_unclaimed | ((sequence & k_sequence_mask) << k_sequence_shift);
    }

    /// The chunk is formed for the driver thread to run, or for an inference thread to claim
    /// through its offer: UNCLAIMED, with the claim sequence of this formation. The driver
    /// thread, while it forms the chunk in a free struct (its word cleared, nobody else holds
    /// it); a release store, so that a claim that acquires the word reads the chunk as formed.
    void form_unclaimed(uint32_t sequence) noexcept {
        m_word.store(unclaimed_word(sequence), std::memory_order::release);
    }

    /// The claim sequence the word carries (0 for a worker chunk, which has none).
    [[nodiscard]] uint32_t sequence() const noexcept {
        return (m_word.load(std::memory_order::relaxed) >> k_sequence_shift) & k_sequence_mask;
    }

    /// Whether the chunk is UNCLAIMED: formed, nobody claimed it, not done.
    [[nodiscard]] bool unclaimed() const noexcept {
        return (m_word.load(std::memory_order::acquire) & (k_done | k_states)) == k_state_unclaimed;
    }

    /// Whether the chunk is UNCLAIMED in the formation of claim sequence `sequence`: what an
    /// inference thread's pick looks at before it claims an instance for the offered chunk. One
    /// relaxed load: it decides nothing on its own (claim_for_pool() does), so it reads none of the
    /// chunk's formation.
    [[nodiscard]] bool unclaimed(uint32_t sequence) const noexcept {
        return m_word.load(std::memory_order::relaxed) == unclaimed_word(sequence);
    }

    /// The driver thread claims an UNCLAIMED chunk to run it: UNCLAIMED -> DRIVER, one
    /// compare-and-swap from the exact word it read (its sequence kept). False for a chunk that
    /// is not UNCLAIMED any more (completed as zeros at its formation, or claimed by an inference
    /// thread through its offer), which the driver thread leaves alone.
    [[nodiscard]] bool claim_for_driver() noexcept {
        uint32_t expected = m_word.load(std::memory_order::relaxed);
        if ((expected & (k_done | k_states)) != k_state_unclaimed) { return false; }
        return m_word.compare_exchange_strong(expected,
                                              (expected & ~k_state_unclaimed) | k_state_driver,
                                              std::memory_order::acq_rel,
                                              std::memory_order::relaxed);
    }

    /// An inference thread claims the chunk its offer names to run it: UNCLAIMED -> POOL, one
    /// compare-and-swap from the exact word of the offer's formation (unclaimed_word(sequence)).
    /// False when the chunk is claimed already (the driver thread ran it, or runs it), or when the
    /// struct holds another formation now: the offer outlived its chunk.
    [[nodiscard]] bool claim_for_pool(uint32_t sequence) noexcept {
        uint32_t expected = unclaimed_word(sequence);
        return m_word.compare_exchange_strong(expected,
                                              (expected & ~k_state_unclaimed) | k_state_pool,
                                              std::memory_order::acq_rel,
                                              std::memory_order::relaxed);
    }

    /// Whether only the driver thread can complete the chunk: UNCLAIMED or DRIVER, not done. A
    /// wait for it would never end by a completion (Core::wait_for_chunk does not start one). A
    /// POOL chunk is an inference thread's to complete, and waited for as a worker chunk is.
    [[nodiscard]] bool awaits_driver() const noexcept {
        const uint32_t word = m_word.load(std::memory_order::acquire);
        return (word & k_done) == 0 && (word & (k_state_unclaimed | k_state_driver)) != 0;
    }

    /// done() for a waiter that polls the word (a SPIN_BACKOFF wait of the driver thread, and
    /// every wait on WebAssembly). In a build with tests (ANIRA_TEST_SEAMS, which the library gets
    /// with ANIRA_WITH_TESTS or ANIRA_WITH_ABI_TESTS) it also counts the poll (polls()); in any
    /// other build it is done() and nothing else, so spinning waiters share no counter. A step that
    /// does not wait reads done() and is not counted, and so does the spin a BLOCKING wait runs
    /// before it sleeps (detail::spin_then_block): the count tells a SPIN_BACKOFF wait from a
    /// BLOCKING one.
    [[nodiscard]] bool poll() noexcept {
#ifdef ANIRA_TEST_SEAMS
        count_poll();
#endif
        return done();
    }

    /// The polls of every completion word of the process so far (a test seam: a SPIN_BACKOFF
    /// waiter's polls count, a BLOCKING waiter's spin and sleep do not; 0 in a build without
    /// tests). Relaxed, wrapping.
    [[nodiscard]] static uint32_t polls() noexcept;

    /**
     * @brief Sleeps on the semaphore until the chunk is done or `until` passes
     *
     * Registers as the chunk's waiter, sleeps only when the chunk was not done at the
     * registration, and re-reads the word at every wake; at `until` it withdraws. One waiter at
     * a time (the thread that drives the session, or prepare's in a warm-up pass).
     *
     * @param until The end of this wait (a time in the past still registers and reads once)
     * @return Whether the chunk is done; when it is, its outputs are visible to the caller
     */
    bool wait_until(std::chrono::steady_clock::time_point until) {
        if ((m_word.fetch_or(k_waiter, std::memory_order::acq_rel) & k_done) != 0) { return true; }
        while (true) {
            // A wake is a hint: the word decides.
            const bool woken = m_semaphore.try_acquire_until(until);
            if (done()) { return true; }
            if (!woken) { break; }
        }
        // The deadline: withdraw. A DONE stored between the last read and the withdrawal is the
        // chunk's completion after all; its completer saw the WAITER bit, and its release stays
        // on the semaphore as a leftover count.
        return (m_word.fetch_and(~k_waiter, std::memory_order::acq_rel) & k_done) != 0;
    }

    /// Whether a waiter is registered (a test seam).
    [[nodiscard]] bool has_waiter() const noexcept {
        return (m_word.load(std::memory_order::acquire) & k_waiter) != 0;
    }
    /// The semaphore a waiter sleeps on, for its call counts (a test seam; Semaphore::releases,
    /// Semaphore::waits).
    [[nodiscard]] Semaphore& semaphore() noexcept { return m_semaphore; }
    [[nodiscard]] const Semaphore& semaphore() const noexcept { return m_semaphore; }

private:
    /// One more poll (CompletionWord.cpp: a counter of static storage duration, not an inline
    /// static member, as InferenceThread's counters are).
    static void count_poll() noexcept;

    std::atomic<uint32_t> m_word{0};
    Semaphore m_semaphore{0};
};

}  // namespace anira

#endif  // ANIRA_SCHEDULER_COMPLETIONWORD_H
