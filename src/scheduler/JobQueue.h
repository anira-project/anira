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
 * - A producer enqueues first and then releases one unit per job, a bulk enqueue its n jobs at
 *   once (release(n)): no unit stands for a job that is not in the queue yet. The release is an
 *   atomic add and a load while no thread sleeps on the semaphore; with a sleeper it wakes one per
 *   unit, a system call on the producer's thread (outside RealtimeSanitizer's scope, see
 *   NativeSemaphore.h). Under the pool's ANIRA_WAIT_SPIN_BACKOFF no thread ever sleeps there.
 * - A consumer takes a unit (try_acquire, or a wait on the semaphore) and then dequeues; holding
 *   a unit, it finds a job: every unit was released after its job was enqueued, and every other
 *   consumer took a unit of its own before its dequeue. The dequeue is retried until it succeeds,
 *   as BlockingConcurrentQueue's: moodycamel's dequeue may miss an item while other consumers'
 *   dequeues are in flight. Without a unit try_dequeue returns at once, a relaxed load.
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

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#if !defined(__EMSCRIPTEN__)
#include "../utils/NativeSemaphore.h"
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
    /// full) and releases its unit.
    bool try_enqueue(const moodycamel::ProducerToken& token, const T& item) {
        if (!m_queue.try_enqueue(token, item)) { return false; }
        post(1);
        return true;
    }
    /// Enqueues `item` through `token` without allocating (false when the token's blocks are
    /// full, `item` left as it was) and releases its unit.
    bool try_enqueue(const moodycamel::ProducerToken& token, T&& item) {
        if (!m_queue.try_enqueue(token, std::move(item))) { return false; }
        post(1);
        return true;
    }

    /// Enqueues `item` into the calling thread's implicit producer, allocating its blocks as
    /// needed (false without memory, `item` left as it was), and releases its unit. Control
    /// threads only: the drain's requeue.
    bool enqueue(T&& item) {
        if (!m_queue.enqueue(std::move(item))) { return false; }
        post(1);
        return true;
    }

    /// Enqueues `count` items from `first` through `token` in one step, allocating the blocks
    /// they need (false without memory, nothing enqueued), and releases their `count` units at
    /// once: one add, and one wake per unit for the threads asleep on the queue at most. Control
    /// threads only: a session's reservation (detail::reserve_capacity).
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
#endif

private:
    /// Releases `count` units, one per item just enqueued (none on WebAssembly).
    void post([[maybe_unused]] size_t count) noexcept {
#if !defined(__EMSCRIPTEN__)
        // The count is 32 bits, as many as the queue ever holds: no producer reserves more than
        // a session's struct pool.
        m_jobs.release(
            static_cast<uint32_t>(std::min<size_t>(count, std::numeric_limits<uint32_t>::max())));
#endif
    }

#if !defined(__EMSCRIPTEN__)
    /// The dequeue behind a unit the caller took: an item is in the queue for it (see the file's
    /// comment), which a dequeue that raced another consumer's may miss once.
    void take(T& item) {
        while (!m_queue.try_dequeue(item)) {}
    }

    NativeSemaphore m_jobs{0};  ///< the items no consumer has claimed
#endif
    moodycamel::ConcurrentQueue<T> m_queue;
};

}  // namespace anira::detail

#endif  // ANIRA_SCHEDULER_JOBQUEUE_H
