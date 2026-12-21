#include <concurrentqueue.h>

#include <algorithm>
#include <array>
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

// A producer of several jobs in a row counts each at once and owes one wake for all of them
// (try_enqueue_unwoken, then wake: a call of the driver thread that forms several chunks): with
// one consumer asleep on the queue, four jobs cost one call into the kernel, where a wake per job
// would wake the thread the first one woke already. A thread awake takes a job counted so before
// the wake comes; with nobody asleep the wake makes no call.
TEST(JobQueue, ARunOfJobsOwesOneWakeForItsSleepers) {
    IntQueue queue(64);  // blocks of its own, which a token's try_enqueue takes
    const moodycamel::ProducerToken token = queue.make_producer_token();
    const uint32_t calls_before = queue.wake_calls();

    std::atomic<int> taken{0};
    std::thread sleeper([&] {
        int item = 0;
        const auto until = QueueClock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (taken.load() < 4 && QueueClock::now() < until) {
            if (queue.wait_dequeue_until(item, until)) { taken.fetch_add(1); }
        }
    });
    // No ASSERT while the sleeper runs: it ends by its jobs or at its deadline, and is joined.
    const auto asleep_by = QueueClock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (queue.sleepers() != 1 && QueueClock::now() < asleep_by) { std::this_thread::yield(); }
    EXPECT_EQ(queue.sleepers(), 1U) << "the consumer never slept on the queue";
    std::this_thread::sleep_for(std::chrono::milliseconds(20));  // asleep in the kernel
    for (int i = 0; i < 4; ++i) { EXPECT_TRUE(queue.try_enqueue_unwoken(token, int{i})); }
    EXPECT_EQ(queue.wake_calls(), calls_before) << "an unwoken enqueue wakes nobody";
    queue.wake(4);
    sleeper.join();
    EXPECT_EQ(taken.load(), 4);
    EXPECT_EQ(queue.wake_calls(), calls_before + 1U) << "one call for the run";

    // Nobody asleep: a look takes a job counted without a wake, and the wake makes no call.
    ASSERT_TRUE(queue.try_enqueue_unwoken(token, 4));
    int item = -1;
    EXPECT_TRUE(queue.try_dequeue(item));
    EXPECT_EQ(item, 4);
    queue.wake(1);
    EXPECT_EQ(queue.wake_calls(), calls_before + 1U);
}

// No wake of the driver thread's path is lost: producers that count each job at once and wake
// once per run (try_enqueue_unwoken, then wake(n): a call that forms several chunks, a hybrid
// call's tickets), each through its own token and reservation as a session's, race consumers that
// sleep on the queue in slices of 2 s, so that a lost wake shows as a run that waits for a slice to
// end, not as a short delay. Each producer waits for its run of one to four jobs to be taken before
// the next: no later wake of its own rescues a lost one. Every job is taken exactly once, and every
// run within 500 ms, a quarter of a slice.
TEST(JobQueue, ARunWokenOnceIsTakenBySleepersWithoutALostWake) {
    constexpr int k_producers = 2;
    constexpr int k_consumers = 3;
    constexpr int k_runs = 1500;  // per producer
    constexpr int k_longest_run = 4;
    constexpr int k_per_producer = k_runs * k_longest_run;  // the item space of one producer
    constexpr int k_stop = -2;                              ///< ends a consumer
    constexpr auto k_slice = std::chrono::seconds(2);
    constexpr auto k_bound = std::chrono::milliseconds(500);
    IntQueue queue(0);
    const uint32_t wake_calls_before = queue.wake_calls();
    std::vector<std::atomic<int>> taken(static_cast<size_t>(k_producers * k_per_producer));
    std::array<std::atomic<int>, k_producers> taken_of{};

    const auto consume = [&] {
        int item = 0;
        while (true) {
            if (!queue.wait_dequeue_until(item, QueueClock::now() + k_slice)) { continue; }
            if (item == k_stop) { return; }
            if (item == k_placeholder) { continue; }
            taken[static_cast<size_t>(item)].fetch_add(1);
            taken_of[static_cast<size_t>(item / k_per_producer)].fetch_add(1);
        }
    };
    std::vector<std::thread> consumers;
    consumers.reserve(k_consumers);
    for (int c = 0; c < k_consumers; ++c) { consumers.emplace_back(consume); }

    std::array<std::chrono::nanoseconds, k_producers> slowest{};
    std::array<int, k_producers> posted{};
    const auto produce = [&](int producer) {
        moodycamel::ProducerToken token = queue.make_producer_token();
        if (!detail::reserve_capacity(queue,
                                      token,
                                      detail::reservation_size<IntQueue>(k_longest_run),
                                      k_placeholder)) {
            ADD_FAILURE() << "the reservation found no memory";
            return;
        }
        const auto index = static_cast<size_t>(producer);
        int next = producer * k_per_producer;
        for (int run = 0; run < k_runs; ++run) {
            const int length = 1 + (run % k_longest_run);
            for (int j = 0; j < length; ++j) {
                if (!queue.try_enqueue_unwoken(token, int{next})) {
                    ADD_FAILURE() << "the reservation had no room";
                    return;
                }
                ++next;
            }
            posted[index] += length;
            const auto start = QueueClock::now();
            queue.wake(static_cast<size_t>(length));
            const auto deadline = start + k_slice + k_slice;
            while (taken_of[index].load() < posted[index] && QueueClock::now() < deadline) {
                std::this_thread::yield();
            }
            const auto took =
                std::chrono::duration_cast<std::chrono::nanoseconds>(QueueClock::now() - start);
            slowest[index] = std::max(slowest[index], took);
            // A run past the bound fails the case below; the next runs would only add time.
            if (took >= k_bound) { return; }
        }
    };
    std::vector<std::thread> producers;
    producers.reserve(k_producers);
    for (int producer = 0; producer < k_producers; ++producer) {
        producers.emplace_back(produce, producer);
    }
    for (std::thread& producer : producers) { producer.join(); }
    EXPECT_GT(queue.wake_calls(), wake_calls_before) << "no run found a consumer asleep";

    // One stop per consumer, through the implicit producer (the drain's enqueue): each takes one.
    for (int c = 0; c < k_consumers; ++c) { ASSERT_TRUE(queue.enqueue(int{k_stop})); }
    for (std::thread& consumer : consumers) { consumer.join(); }

    for (int producer = 0; producer < k_producers; ++producer) {
        SCOPED_TRACE(producer);
        EXPECT_EQ(taken_of[static_cast<size_t>(producer)].load(),
                  posted[static_cast<size_t>(producer)]);
        EXPECT_LT(slowest[static_cast<size_t>(producer)], k_bound)
            << "a run waited for a consumer's slice to end: a lost wake";
    }
    int twice = 0;
    int never = 0;
    for (int producer = 0; producer < k_producers; ++producer) {
        for (int i = 0; i < posted[static_cast<size_t>(producer)]; ++i) {
            const int index = (producer * k_per_producer) + i;
            const int times = taken[static_cast<size_t>(index)].load();
            if (times > 1) { ++twice; }
            if (times == 0) { ++never; }
        }
    }
    EXPECT_EQ(twice, 0) << "jobs taken twice";
    EXPECT_EQ(never, 0) << "jobs lost";
    // What the consumers left behind their stops is the reservations' placeholders alone, and
    // the count holds a unit for each of them and no more.
    int item = 0;
    while (queue.try_dequeue(item)) { EXPECT_EQ(item, k_placeholder) << "a job left behind"; }
    EXPECT_FALSE(queue.wait_dequeue_until(item, QueueClock::now() + std::chrono::milliseconds(2)))
        << "a unit without a job";
}

#ifdef ANIRA_TEST_SEAMS
// take()'s retry past its paused looks (#302): a consumer that holds a unit and finds no item
// retries k_take_spins times behind a CPU pause hint, then sleeps between two looks until the item
// comes, and returns it. The unit goes ahead of its item here (a test seam; no producer of the
// library does that), and the item comes 20 ms later from another thread, long after the spins.
TEST(JobQueue, ATakeThatFindsNoItemSleepsBetweenItsLooksUntilItComes) {
    IntQueue queue(64);  // blocks of its own, which a token's try_enqueue takes
    const moodycamel::ProducerToken token = queue.make_producer_token();
    const uint32_t sleeps_before = queue.take_sleeps();
    queue.add_unit_ahead_of_its_item();
    std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_TRUE(queue.enqueue_without_unit(token, 42));
    });
    int item = -1;
    const bool took = queue.try_dequeue(item);  // the unit at once, then take() until the item
    producer.join();
    EXPECT_TRUE(took);
    EXPECT_EQ(item, 42);
    EXPECT_GT(queue.take_sleeps(), sleeps_before) << "take() never slept past its paused looks";
    EXPECT_FALSE(queue.try_dequeue(item)) << "a unit without a job";
}
#endif
#endif
