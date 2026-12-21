#include <concurrentqueue.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "scheduler/JobQueue.h"
#include "scheduler/QueueCapacity.h"

// detail::JobQueue (scheduler/JobQueue.h, #302): the inference threads' job queue, a moodycamel
// ConcurrentQueue whose jobs a NativeSemaphore counts. The core's queue and its reservations are
// test_InferenceQueue.cpp's; an inference thread's wait on it is test_InferenceThread.cpp's.

using namespace anira;

#if !defined(__EMSCRIPTEN__)
// A build under ThreadSanitizer (clang's feature test, GCC's macro).
#if defined(__SANITIZE_THREAD__)
#define ANIRA_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define ANIRA_TEST_TSAN 1
#endif
#endif
#ifndef ANIRA_TEST_TSAN
#define ANIRA_TEST_TSAN 0
#endif

namespace {

using IntQueue = detail::JobQueue<int>;
using QueueClock = std::chrono::steady_clock;

constexpr int k_placeholder = -1;  ///< a reservation's item, which a consumer skips

#if !ANIRA_TEST_TSAN
/// Enqueues `item` through `token`, retrying while the token's blocks are full (consumers free
/// them): what a test producer does where the library's producer would drop the job.
void enqueue_retrying(IntQueue& queue, const moodycamel::ProducerToken& token, int item) {
    while (!queue.try_enqueue(token, item)) { std::this_thread::yield(); }
}
#endif

}  // namespace

// No job is lost or taken twice: producers of every enqueue the library uses (a token's
// try_enqueue, the implicit producer's enqueue, a token's enqueue_bulk of eight) race consumers
// that sleep on the queue's semaphore in short slices and consumers that only look
// (try_dequeue, the spin's look). Every job is taken exactly once, and afterwards the count
// holds no unit: a look finds nothing and a wait runs to its deadline. Under ThreadSanitizer the
// token's single items go as bulks of one: moodycamel's explicit producer reuses a block it found
// empty behind an acquire fence (Block::is_empty), which ThreadSanitizer does not model, so it
// reports the reuse as a race with the consumer that emptied the block, a false positive the
// queue's header names (MOODYCAMEL_NO_TSAN, which exempts enqueue_bulk alone). The count's post
// is the same for one item either way.
TEST(JobQueue, EveryJobIsTakenOnceBySleepersAndLookers) {
    constexpr int k_per_producer = 20000;
    constexpr int k_bulk = 8;
    constexpr int k_producers = 3;  // a token's try_enqueue, enqueue, a token's enqueue_bulk
    constexpr int k_total = k_per_producer * k_producers;
    IntQueue queue(0);
    std::vector<std::atomic<int>> taken(k_total);
    std::atomic<int> count{0};
    std::atomic<bool> done{false};

    const auto consume = [&](bool sleeps) {
        int item = 0;
        while (!done.load()) {
            const bool got = sleeps ? queue.wait_dequeue_until(
                                          item,
                                          QueueClock::now() + std::chrono::microseconds(200))
                                    : queue.try_dequeue(item);
            if (!got || item == k_placeholder) { continue; }
            taken[static_cast<size_t>(item)].fetch_add(1);
            if (count.fetch_add(1) + 1 == k_total) { done.store(true); }
        }
    };
    std::vector<std::thread> consumers;
    consumers.reserve(4);
    consumers.emplace_back(consume, true);
    consumers.emplace_back(consume, true);
    consumers.emplace_back(consume, false);
    consumers.emplace_back(consume, false);

    std::vector<std::thread> producers;
    producers.reserve(k_producers);
    producers.emplace_back([&queue] {
        // A token with a reservation (placeholders, -1, which the consumers skip), as a
        // session's.
        moodycamel::ProducerToken token = queue.make_producer_token();
        ASSERT_TRUE(detail::reserve_capacity(queue,
                                             token,
                                             detail::reservation_size<IntQueue>(64),
                                             k_placeholder));
        for (int i = 0; i < k_per_producer; ++i) {
#if ANIRA_TEST_TSAN
            ASSERT_TRUE(queue.enqueue_bulk(token, &i, 1));
#else
            enqueue_retrying(queue, token, i);
#endif
        }
    });
    producers.emplace_back([&queue] {
        for (int i = k_per_producer; i < 2 * k_per_producer; ++i) {
            ASSERT_TRUE(queue.enqueue(int{i}));
        }
    });
    producers.emplace_back([&queue] {
        const moodycamel::ProducerToken token = queue.make_producer_token();
        std::vector<int> batch(k_bulk);
        for (int i = 2 * k_per_producer; i < 3 * k_per_producer; i += k_bulk) {
            for (int j = 0; j < k_bulk; ++j) { batch[static_cast<size_t>(j)] = i + j; }
            ASSERT_TRUE(queue.enqueue_bulk(token, batch.begin(), batch.size()));
        }
    });
    for (std::thread& producer : producers) { producer.join(); }
    const auto deadline = QueueClock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!done.load() && QueueClock::now() < deadline) { std::this_thread::yield(); }
    done.store(true);
    for (std::thread& consumer : consumers) { consumer.join(); }

    EXPECT_EQ(count.load(), k_total);
    int twice = 0;
    int never = 0;
    for (const std::atomic<int>& times : taken) {
        if (times.load() > 1) { ++twice; }
        if (times.load() == 0) { ++never; }
    }
    EXPECT_EQ(twice, 0) << "jobs taken twice";
    EXPECT_EQ(never, 0) << "jobs lost";
    int item = 0;
    EXPECT_FALSE(queue.try_dequeue(item)) << "a unit without a job";
    EXPECT_FALSE(queue.wait_dequeue_until(item, QueueClock::now() + std::chrono::milliseconds(2)));
    EXPECT_EQ(queue.sleepers(), 0U);
}

// A bulk enqueue releases its jobs' count at once and wakes one sleeper per job: four consumers
// asleep on the queue (a deadline far away), one enqueue_bulk of four jobs, and each of them takes
// one long before its deadline. Two more jobs with nobody asleep wait for the next looks.
TEST(JobQueue, ABulkEnqueueWakesEverySleeperItHasJobsFor) {
    constexpr int k_sleepers = 4;
    IntQueue queue(0);
    std::atomic<int> woken{0};
    const auto start = QueueClock::now();
    std::vector<std::thread> sleepers;
    sleepers.reserve(k_sleepers);
    for (int i = 0; i < k_sleepers; ++i) {
        sleepers.emplace_back([&] {
            int item = 0;
            if (queue.wait_dequeue_until(item,
                                         start + std::chrono::seconds(anira_test::k_wait_s))) {
                woken.fetch_add(1);
            }
        });
    }
    while (queue.sleepers() != static_cast<uint32_t>(k_sleepers)) { std::this_thread::yield(); }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // asleep in the kernel
    const moodycamel::ProducerToken token = queue.make_producer_token();
    std::vector<int> jobs{0, 1, 2, 3};
    ASSERT_TRUE(queue.enqueue_bulk(token, jobs.begin(), jobs.size()));
    for (std::thread& sleeper : sleepers) { sleeper.join(); }
    EXPECT_EQ(woken.load(), k_sleepers);
    EXPECT_LT(QueueClock::now() - start, std::chrono::seconds(anira_test::k_wait_s / 2))
        << "woken by the enqueue, not by the deadline";
    EXPECT_EQ(queue.sleepers(), 0U);

    std::vector<int> more{4, 5};
    ASSERT_TRUE(queue.enqueue_bulk(token, more.begin(), more.size()));
    int item = -1;
    EXPECT_TRUE(queue.try_dequeue(item));
    EXPECT_TRUE(queue.try_dequeue(item));
    EXPECT_FALSE(queue.try_dequeue(item));
}
#endif
