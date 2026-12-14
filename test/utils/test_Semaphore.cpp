#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "utils/Semaphore.h"

#if defined(_WIN32)
#include "utils/HighResolutionTimer.h"
#endif

using namespace anira;

// These tests exercise whichever backend anira::Semaphore selected at compile
// time: std::binary_semaphore on macOS 11.0+/iOS 14+/Linux,
// detail::WindowsSemaphore on Windows, or moodycamel::LightweightSemaphore on
// older Apple deployment targets. The observable behavior is expected to be
// identical for all.

// A freshly constructed semaphore with count 0 has nothing to acquire.
TEST(SemaphoreTest, TryAcquireOnEmptyFails) {
    Semaphore sem{0};
    EXPECT_FALSE(sem.try_acquire());
}

// release() makes exactly one acquire succeed; the next try_acquire fails.
TEST(SemaphoreTest, ReleaseThenTryAcquireSucceedsOnce) {
    Semaphore sem{0};
    sem.release();
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
}

// A semaphore constructed with an initial count is immediately acquirable.
TEST(SemaphoreTest, InitialCountIsAcquirable) {
    Semaphore sem{1};
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
}

// Blocking acquire() returns promptly when a permit is already available.
TEST(SemaphoreTest, AcquireReturnsWhenPermitAvailable) {
    Semaphore sem{0};
    sem.release();
    sem.acquire();  // must not deadlock
    SUCCEED();
}

// try_acquire_until on an empty semaphore returns false and actually waits
// for approximately the requested timeout before giving up.
TEST(SemaphoreTest, TryAcquireUntilTimesOut) {
    Semaphore sem{0};
    constexpr auto k_timeout = std::chrono::milliseconds(20);

    const auto start = std::chrono::steady_clock::now();
    const bool acquired = sem.try_acquire_until(start + k_timeout);
    const auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_FALSE(acquired);
    // It should have waited at least most of the timeout. Allow a small slack
    // to tolerate timer granularity / early wakeups across platforms.
    EXPECT_GE(elapsed, k_timeout - std::chrono::milliseconds(5));
}

// try_acquire_until succeeds immediately when a permit is available, well
// before the deadline elapses.
TEST(SemaphoreTest, TryAcquireUntilSucceedsImmediately) {
    Semaphore sem{0};
    sem.release();

    const auto start = std::chrono::steady_clock::now();
    const bool acquired = sem.try_acquire_until(start + std::chrono::seconds(5));
    const auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, std::chrono::seconds(1));
}

// An already-elapsed deadline must not block: it behaves like a non-blocking
// poll and returns promptly (exercises the clamp-to-zero path in the wrapper).
TEST(SemaphoreTest, TryAcquireUntilPastDeadlineDoesNotBlock) {
    Semaphore sem{0};
    const auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);

    const auto start = std::chrono::steady_clock::now();
    const bool acquired = sem.try_acquire_until(past);
    const auto elapsed = std::chrono::steady_clock::now() - start;

    EXPECT_FALSE(acquired);
    EXPECT_LT(elapsed, std::chrono::milliseconds(100));
}

// A timed wait that nobody releases ends at its deadline: never before it (a tenth of a
// millisecond of slack for the clocks), and on Windows within a few milliseconds of it rather
// than on the system's 15.6 ms timer tick (#282: the backend's high-resolution timer). Loose, as
// a bound on a time must be on a shared machine: the median of 11 waits of 1 ms under 8 ms,
// which a tick-bound wait (15-16 ms each) never meets. Where Windows has no high-resolution
// timer (before Windows 10 1803) only the lower bound holds.
TEST(SemaphoreTest, TryAcquireUntilEndsCloseToItsDeadline) {
    constexpr int k_waits = 11;
    constexpr auto k_timeout = std::chrono::milliseconds(1);
    Semaphore sem{0};
    std::vector<std::chrono::nanoseconds> waited;
    for (int i = 0; i < k_waits; ++i) {
        const auto start = std::chrono::steady_clock::now();
        EXPECT_FALSE(sem.try_acquire_until(start + k_timeout));
        waited.emplace_back(std::chrono::steady_clock::now() - start);
    }
    std::ranges::sort(waited);
    const std::chrono::nanoseconds median = waited[k_waits / 2];
    EXPECT_GE(median, k_timeout - std::chrono::microseconds(100));
#if defined(_WIN32)
    // The backend's timer is of the kind this one is.
    if (const detail::HighResolutionTimer timer; timer.is_high_resolution()) {
        EXPECT_LT(median, std::chrono::milliseconds(8))
            << "the timed wait ended on the system's timer tick, not at its deadline";
    }
#endif
}

// A release wakes a waiter parked in a timed wait, long before its deadline: the wait succeeds.
TEST(SemaphoreTest, AReleaseEndsAParkedTimedWait) {
    Semaphore sem{0};
    std::atomic<bool> acquired{false};
    std::thread waiter([&] {
        acquired.store(
            sem.try_acquire_until(std::chrono::steady_clock::now() + std::chrono::seconds(30)));
    });
    // Likely parked by now; a release before the park is the immediate path, also correct.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    sem.release();
    waiter.join();
    EXPECT_TRUE(acquired.load());
    EXPECT_FALSE(sem.try_acquire());
}

// Timed waits that run out race releases that come at any moment of them. Every release is taken
// exactly once, by a wait that succeeds or by one whose deadline passed while the release was
// counting it: none is lost (the waiter would wait for it forever) and none is left over. The
// releaser releases only once the waiter took the last one, as a done signal is released.
TEST(SemaphoreTest, TimedWaitsThatRunOutTakeEveryReleaseOnce) {
    constexpr int k_releases = 500;
    Semaphore sem{0};
    std::atomic<int> taken{0};
    std::atomic<bool> stop{false};  // a lost release: the releaser gives up too
    std::thread releaser([&] {
        for (int i = 0; i < k_releases; ++i) {
            while (taken.load(std::memory_order::acquire) < i) {
                if (stop.load(std::memory_order::acquire)) { return; }
                std::this_thread::yield();
            }
            // Each release at another point of the waiter's 50 us: from at once to past it.
            const auto at =
                std::chrono::steady_clock::now() + std::chrono::microseconds(i % 9 * 10);
            while (std::chrono::steady_clock::now() < at) {}
            sem.release();
        }
    });
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (taken.load(std::memory_order::relaxed) < k_releases &&
           std::chrono::steady_clock::now() < give_up) {
        if (sem.try_acquire_until(std::chrono::steady_clock::now() +
                                  std::chrono::microseconds(50))) {
            taken.fetch_add(1, std::memory_order::release);
        }
    }
    stop.store(true, std::memory_order::release);
    releaser.join();
    EXPECT_EQ(taken.load(), k_releases) << "a release was lost";
    EXPECT_FALSE(sem.try_acquire()) << "a release was taken twice or left over";
}

// Several threads in timed waits on one semaphore at once, with deadlines of their own (on
// Windows they share the semaphore's one timer, which each re-arms), race the releases: every
// release is taken by exactly one of them, none is lost and none left over. As above, a release
// comes only once the one before it was taken.
TEST(SemaphoreTest, ConcurrentTimedWaitersTakeEveryReleaseOnce) {
    constexpr int k_waiters = 3;
    constexpr int k_releases = 300;
    Semaphore sem{0};
    std::atomic<int> taken{0};
    std::atomic<bool> stop{false};  // the end, or a lost release: everybody gives up
    std::vector<std::thread> waiters;
    waiters.reserve(k_waiters);
    std::array<std::atomic<int>, k_waiters> taken_by{};
    for (int w = 0; w < k_waiters; ++w) {
        waiters.emplace_back([&, w] {
            // Deadlines of 20, 50 and 140 us: the threads re-arm a shared timer at other moments.
            const auto timeout = std::chrono::microseconds(20 + (w * w * 30));
            while (!stop.load(std::memory_order::acquire)) {
                if (sem.try_acquire_until(std::chrono::steady_clock::now() + timeout)) {
                    taken_by[static_cast<std::size_t>(w)].fetch_add(1, std::memory_order::relaxed);
                    taken.fetch_add(1, std::memory_order::release);
                }
            }
        });
    }
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    for (int i = 0; i < k_releases; ++i) {
        while (taken.load(std::memory_order::acquire) < i &&
               std::chrono::steady_clock::now() < give_up) {
            std::this_thread::yield();
        }
        if (taken.load(std::memory_order::acquire) < i) { break; }  // a release was lost
        sem.release();
    }
    while (taken.load(std::memory_order::acquire) < k_releases &&
           std::chrono::steady_clock::now() < give_up) {
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order::release);
    for (std::thread& waiter : waiters) { waiter.join(); }
    EXPECT_EQ(taken.load(), k_releases) << "a release was lost or taken twice";
    int sum = 0;
    for (const std::atomic<int>& count : taken_by) { sum += count.load(); }
    EXPECT_EQ(sum, k_releases);
    EXPECT_FALSE(sem.try_acquire()) << "a release was left over";
}
