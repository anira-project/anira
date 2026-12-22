#ifndef ANIRA_SCHEDULER_JOBQUEUE_H
#define ANIRA_SCHEDULER_JOBQUEUE_H
/*
 * The inference threads' job queue (#302): a moodycamel ConcurrentQueue and, natively, a
 * detail::NativeSemaphore that counts its jobs, so that an idle inference thread under
 * ANIRA_WAIT_BLOCKING sleeps until a job comes. It replaces moodycamel's BlockingConcurrentQueue,
 * whose LightweightSemaphore spun 10,000 looks at its count, without a pause hint, before every
 * sleep: the spin of anira's blocking wait is the backoff schedule's (detail::spin_then_block),
 * in front of a semaphore that never spins.
 *
 * The count is the number of jobs in the queue that no consumer has claimed yet, and every
 * consumer claims one before it takes one:
 * - A producer enqueues first and then adds one unit per job: no unit stands for a job that is
 *   not in the queue yet. Then it wakes the threads asleep on the semaphore, as many as it added
 *   jobs at most, in one call into the kernel (on Apple platforms one semaphore_signal per thread
 *   woken), and not at all while no thread sleeps there (an atomic add and a load). A producer of
 *   several jobs in a row (the driver thread's call that forms several chunks,
 *   Core::new_data_submitted; the tickets of a hybrid call, Core::enqueue_tickets; a bulk
 *   enqueue) adds each unit at once, so that a thread awake takes it at once, and wakes once for
 *   all of them (try_enqueue_unwoken, then wake()): one wake per call of the driver thread, not
 *   one per job, which would wake threads that the first wake woke already. That wake is the one
 *   place the driver thread's ordinary Hard entries call into the kernel under the pool's
 *   ANIRA_WAIT_BLOCKING, and the one place they leave RealtimeSanitizer's scope (wake(); the
 *   semaphore itself does not). Under the pool's ANIRA_WAIT_SPIN_BACKOFF no thread ever sleeps
 *   there.
 * - A consumer takes a unit (try_acquire, or a wait on the semaphore) and then dequeues; holding
 *   a unit, it finds a job: every unit was added after its job was enqueued, and every other
 *   consumer took a unit of its own before its dequeue. The dequeue is retried until it succeeds
 *   (take()), as BlockingConcurrentQueue's is: moodycamel's try_dequeue can fail while the queue
 *   holds the job for as long as another consumer's dequeue is in flight, one that thread
 *   started and has not finished, so a consumer preempted inside its dequeue (the drain, on a
 *   control thread of normal priority) makes the retry last until it runs again. Without a unit
 *   try_dequeue returns at once, a relaxed load.
 * So no job is taken twice (a job is the queue's to hand out once) and none is lost (each has a
 * unit, which some consumer takes as long as one looks).
 *
 * The idle inference thread's wait (wait_dequeue_until) has a deadline only so that it sees its
 * pool's stop, which the semaphore does not count: a loose one (DeadlineAccuracy::Loose), one
 * sleep in the kernel's own timeout per slice, never a chain of short sleeps or a timer per
 * waiter.
 *
 * On WebAssembly the queue has no count: an idle Wasm Worker parks on the wake word
 * (InferenceThread::notify_work) under either wait strategy, and nothing there sleeps on a
 * semaphore; the dequeue is moodycamel's own.
 *
 * Every producer path is moodycamel's, behind the same producer tokens: PR Q's per-session
 * reservation (QueueCapacity.h, Core::reserve_inference_capacity) gives a session's token the
 * blocks for every job it can have queued, so the driver thread's try_enqueue never allocates,
 * and the queue is built with no blocks of its own.
 */
#include <concurrentqueue.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#if !defined(__EMSCRIPTEN__)
#include "../utils/Backoff.h"
#include "../utils/NativeSemaphore.h"
#include "../utils/RealtimeSanitizer.h"
#endif

namespace anira::detail {

/**
 * @brief A moodycamel ConcurrentQueue whose items a NativeSemaphore counts, natively (see the
 * file's comment)
 *
 * @tparam T The item: the core's queue holds InferenceData (InferenceQueue)
 */
template <class T>
class JobQueue {
public:
    using Clock = std::chrono::steady_clock;

    /// The slots of one block of the queue: what a reservation counts in
    /// (detail::reservation_size reads it under moodycamel's name).
    static constexpr size_t BLOCK_SIZE =  // NOLINT(readability-identifier-naming) moodycamel's
        moodycamel::ConcurrentQueue<T>::BLOCK_SIZE;

    /// A queue with room for `capacity` items in its own blocks (the core's has none: every
    /// session reserves its own, see the file's comment).
    explicit JobQueue(size_t capacity) : m_queue(capacity) {}
    ~JobQueue() = default;
    JobQueue(const JobQueue&) = delete;
    JobQueue& operator=(const JobQueue&) = delete;
    JobQueue(JobQueue&&) = delete;
    JobQueue& operator=(JobQueue&&) = delete;

    /// A producer token on the queue: a session's, whose reservation its enqueues use.
    [[nodiscard]] moodycamel::ProducerToken make_producer_token() {
        return moodycamel::ProducerToken(m_queue);
    }

    /// Enqueues `item` through `token` without allocating (false when the token's blocks are
    /// full) and posts its unit: adds it, and wakes a thread asleep on the queue.
    bool try_enqueue(const moodycamel::ProducerToken& token, const T& item) {
        if (!m_queue.try_enqueue(token, item)) { return false; }
        post(1);
        return true;
    }
    /// Enqueues `item` through `token` without allocating (false when the token's blocks are
    /// full, `item` left as it was) and posts its unit: adds it, and wakes a thread asleep on
    /// the queue.
    bool try_enqueue(const moodycamel::ProducerToken& token, T&& item) {
        if (!m_queue.try_enqueue(token, std::move(item))) { return false; }
        post(1);
        return true;
    }

    /// Enqueues `item` through `token` without allocating (false when the token's blocks are
    /// full, `item` left as it was) and adds its unit, waking nobody: the caller owes wake() for
    /// every job it enqueued so, once after the last (see the file's comment).
    bool try_enqueue_unwoken(const moodycamel::ProducerToken& token, T&& item) {
        if (!m_queue.try_enqueue(token, std::move(item))) { return false; }
#if !defined(__EMSCRIPTEN__)
        m_jobs.add(1);
#endif
        return true;
    }

    /// The wake owed for `count` jobs enqueued by try_enqueue_unwoken(): as many threads asleep
    /// on the queue as that at most, in one call into the kernel (on Apple platforms one
    /// semaphore_signal per thread woken), outside RealtimeSanitizer's scope (the call alone);
    /// none, and no system call, while no thread sleeps there. Nothing on WebAssembly.
    void wake([[maybe_unused]] size_t count) noexcept {
#if !defined(__EMSCRIPTEN__)
        if (count == 0 || m_jobs.waiters() == 0) { return; }
        const RtsanExempt waking;
        static_cast<void>(m_jobs.wake(units(count)));
#endif
    }

    /// Enqueues `item` into the calling thread's implicit producer, allocating its blocks as
    /// needed (false without memory, `item` left as it was), adds its unit and wakes a thread
    /// asleep on the queue (one wake for the call). Control threads only: the drain's requeue.
    bool enqueue(T&& item) {
        if (!m_queue.enqueue(std::move(item))) { return false; }
        post(1);
        return true;
    }

    /// Enqueues `count` items from `first` through `token` in one step, allocating the blocks
    /// they need (false without memory, nothing enqueued), adds their `count` units at once and
    /// wakes once for all of them: as many threads asleep on the queue as it added units at most
    /// (wake()). Control threads only: a session's reservation (detail::reserve_capacity).
    template <class It>
    bool enqueue_bulk(const moodycamel::ProducerToken& token, It first, size_t count) {
        if (!m_queue.enqueue_bulk(token, first, count)) { return false; }
        post(count);
        return true;
    }

    /// Takes an item if one is in the queue: false at once otherwise, without a system call.
    bool try_dequeue(T& item) {
#if defined(__EMSCRIPTEN__)
        return m_queue.try_dequeue(item);
#else
        if (!m_jobs.try_acquire()) { return false; }
        take(item);
        return true;
#endif
    }

#if !defined(__EMSCRIPTEN__)
    /// Takes an item, asleep on the queue's semaphore until one comes or `until` passes (a
    /// loose deadline, see the file's comment): whether it took one.
    bool wait_dequeue_until(T& item, Clock::time_point until) {
        if (!m_jobs.try_acquire_until(until, DeadlineAccuracy::Loose)) { return false; }
        take(item);
        return true;
    }

    /// How many threads are registered on the queue's semaphore (a test seam: an idle thread
    /// asleep there, or about to be).
    [[nodiscard]] uint32_t sleepers() const noexcept { return m_jobs.waiters(); }

    /// How many wakes called into the kernel (a test seam, NativeSemaphore::wake_calls: counted
    /// in a build with tests).
    [[nodiscard]] uint32_t wake_calls() const noexcept { return m_jobs.wake_calls(); }

#ifdef ANIRA_TEST_SEAMS
    /// Test seams for take()'s retry (a build with tests only): a unit added ahead of its item,
    /// the order no producer of the library uses, so that a consumer that takes the unit finds
    /// no item until enqueue_without_unit() enqueues it; and the sleeps take() made between two
    /// failed dequeues, past its k_take_spins paused ones (relaxed, wrapping).
    void add_unit_ahead_of_its_item() noexcept { m_jobs.add(1); }
    bool enqueue_without_unit(const moodycamel::ProducerToken& token, T&& item) {
        return m_queue.try_enqueue(token, std::move(item));
    }
    [[nodiscard]] uint32_t take_sleeps() const noexcept {
        return m_take_sleeps.load(std::memory_order::relaxed);
    }
#endif
#endif

private:
#if !defined(__EMSCRIPTEN__)
    /// How many failed dequeues take() retries behind a CPU pause hint before it sleeps between
    /// two (k_take_sleep): a consumer preempted inside its dequeue gets the CPU back.
    static constexpr uint32_t k_take_spins = 128;
    static constexpr std::chrono::microseconds k_take_sleep{10};
#endif

    /// Posts `count` units, one per item just enqueued: adds them, then wakes as many threads
    /// asleep on the queue at most (wake()). Nothing on WebAssembly.
    void post([[maybe_unused]] size_t count) noexcept {
#if !defined(__EMSCRIPTEN__)
        m_jobs.add(units(count));
        wake(count);
#endif
    }

#if !defined(__EMSCRIPTEN__)
    /// `count` items as units of the 32-bit count. The queue never holds more: no producer
    /// reserves more than a session's struct pool, nor enqueues more than it reserved.
    static uint32_t units(size_t count) noexcept {
        assert(count <= std::numeric_limits<uint32_t>::max() && "more jobs than the count holds");
        return static_cast<uint32_t>(count);
    }

    /// The dequeue behind a unit the caller took: an item is in the queue for it (see the file's
    /// comment), which try_dequeue misses while another consumer's dequeue is in flight. The
    /// retry spins behind a CPU pause hint, and after k_take_spins failures it sleeps
    /// k_take_sleep between two, so that a consumer preempted inside its dequeue (the drain, of
    /// normal priority, below an inference thread's real-time one) runs and finishes it.
    void take(T& item) {
        for (uint32_t failed = 0; !m_queue.try_dequeue(item); ++failed) {
            if (failed < k_take_spins) {
                cpu_pause();
            } else {
#ifdef ANIRA_TEST_SEAMS
                m_take_sleeps.fetch_add(1, std::memory_order::relaxed);
#endif
                sleep_for(k_take_sleep);
            }
        }
    }

    NativeSemaphore m_jobs{0};  ///< the items no consumer has claimed
#ifdef ANIRA_TEST_SEAMS
    std::atomic<uint32_t> m_take_sleeps{0};  ///< take()'s sleeps (take_sleeps())
#endif
#endif
    moodycamel::ConcurrentQueue<T> m_queue;
};

}  // namespace anira::detail

#endif  // ANIRA_SCHEDULER_JOBQUEUE_H
