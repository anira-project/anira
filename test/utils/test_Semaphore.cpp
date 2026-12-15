#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "utils/Semaphore.h"

#if defined(_WIN32)
#include "utils/HighResolutionTimer.h"
#endif

using namespace anira;

// These tests exercise whichever backend anira::Semaphore selected at compile time:
// detail::NativeSemaphore on Linux, Android and Apple platforms, detail::WindowsSemaphore on
// Windows, std::counting_semaphore on WebAssembly. The observable behavior is expected to be
// identical for all of them. test_NativeSemaphore.cpp looks inside the native backend.

namespace {

using Clock = std::chrono::steady_clock;

// A deadline no case reaches: a wait that returns before it was ended by a release.
constexpr auto k_far = std::chrono::seconds(10);
// Well below k_far and far above any scheduling delay: a wait that returned within it after a
// release was woken by the release, not by its deadline.
constexpr auto k_woken_within = std::chrono::seconds(5);
// How long a releasing thread lets the waiter go to sleep first.
constexpr auto k_release_after = std::chrono::milliseconds(20);

}  // namespace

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

// The semaphore counts on every backend: two releases make two acquires succeed (a completion
// word's leftover count and the next chunk's release can both be on it, CompletionWord), the
// third fails; the seam counts every call.
TEST(SemaphoreTest, TwoReleasesAllowTwoAcquires) {
    Semaphore sem{0};
    sem.release();
    sem.release();
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire_until(Clock::now() + k_far));
    EXPECT_FALSE(sem.try_acquire());
    EXPECT_EQ(sem.releases(), 2U);
    EXPECT_EQ(sem.waits(), 3U);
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

// Blocking acquire() returns once another thread releases.
TEST(SemaphoreTest, AcquireReturnsOnARelease) {
    Semaphore sem{0};
    std::thread releaser([&sem] {
        std::this_thread::sleep_for(k_release_after);
        sem.release();
    });
    sem.acquire();
    releaser.join();
    EXPECT_FALSE(sem.try_acquire());
}

// The deadline missed: try_acquire_until on an empty semaphore returns false,
// and never before its deadline.
TEST(SemaphoreTest, TryAcquireUntilTimesOut) {
    Semaphore sem{0};
    constexpr auto k_timeout = std::chrono::milliseconds(20);

    const auto deadline = Clock::now() + k_timeout;
    const bool acquired = sem.try_acquire_until(deadline);
    const auto returned = Clock::now();

    EXPECT_FALSE(acquired);
    EXPECT_GE(returned, deadline);
}

// A release before the wait: try_acquire_until succeeds immediately, well
// before the deadline elapses.
TEST(SemaphoreTest, TryAcquireUntilSucceedsImmediately) {
    Semaphore sem{0};
    sem.release();

    const auto start = Clock::now();
    const bool acquired = sem.try_acquire_until(start + k_far);
    const auto elapsed = Clock::now() - start;

    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, k_woken_within);
    EXPECT_FALSE(sem.try_acquire());
}

// A release during the wait: the deadline is met, and the release ends the
// wait, not the deadline.
TEST(SemaphoreTest, TryAcquireUntilIsWokenByARelease) {
    Semaphore sem{0};
    const auto start = Clock::now();
    std::thread releaser([&sem] {
        std::this_thread::sleep_for(k_release_after);
        sem.release();
    });
    const bool acquired = sem.try_acquire_until(start + k_far);
    const auto elapsed = Clock::now() - start;
    releaser.join();

    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, k_woken_within);
    EXPECT_FALSE(sem.try_acquire());
}

// A release after a missed deadline is kept: the next wait takes it at once.
TEST(SemaphoreTest, AReleaseAfterAMissedDeadlineIsKept) {
    Semaphore sem{0};
    EXPECT_FALSE(sem.try_acquire_until(Clock::now() + std::chrono::milliseconds(1)));
    sem.release();
    EXPECT_TRUE(sem.try_acquire_until(Clock::now() + k_far));
    EXPECT_FALSE(sem.try_acquire());
}

// An already-elapsed deadline must not block: it behaves like a non-blocking
// poll and returns promptly.
TEST(SemaphoreTest, TryAcquireUntilPastDeadlineDoesNotBlock) {
    Semaphore sem{0};
    const auto past = Clock::now() - std::chrono::seconds(1);

    const auto start = Clock::now();
    const bool acquired = sem.try_acquire_until(past);
    const auto elapsed = Clock::now() - start;

    EXPECT_FALSE(acquired);
    EXPECT_LT(elapsed, std::chrono::milliseconds(100));
}

// An already-elapsed deadline still takes a count that is there.
TEST(SemaphoreTest, TryAcquireUntilPastDeadlineTakesAPermit) {
    Semaphore sem{0};
    sem.release();
    EXPECT_TRUE(sem.try_acquire_until(Clock::now() - std::chrono::seconds(1)));
    EXPECT_FALSE(sem.try_acquire());
}

// Two threads hand a turn back and forth through two semaphores, every wait
// timed: a release that a waiter about to sleep missed would leave that wait to
// run into its deadline. The first miss ends both loops.
TEST(SemaphoreTest, TimedWaitsLoseNoRelease) {
    constexpr int k_rounds = 2000;
    Semaphore ping{0};
    Semaphore pong{0};
    std::atomic<bool> missed{false};
    std::thread partner([&] {
        for (int round = 0; round < k_rounds && !missed.load(); ++round) {
            if (!ping.try_acquire_until(Clock::now() + k_far)) {
                missed.store(true);
                break;
            }
            pong.release();
        }
    });
    for (int round = 0; round < k_rounds && !missed.load(); ++round) {
        ping.release();
        if (!pong.try_acquire_until(Clock::now() + k_far)) {
            missed.store(true);
            break;
        }
    }
    partner.join();
    EXPECT_FALSE(missed.load());
}

// No unit is lost or counted twice: releasers and waiters whose deadlines are
// about 10 us away race, so waits time out while releases land. Every release
// is taken once, by a wait or by the drain at the end.
TEST(SemaphoreTest, EveryReleaseIsTakenOnce) {
    constexpr int k_releasers = 4;
    constexpr int k_releases_each = 2000;
    constexpr int k_waiters = 4;
    constexpr auto k_short = std::chrono::microseconds(10);
    // The releases come about 5 us apart, so that waits time out between them.
    constexpr auto k_apart = std::chrono::microseconds(5);
    Semaphore sem{0};
    std::atomic<bool> releasing{true};
    std::atomic<int> acquired{0};
    std::vector<std::thread> waiters;
    waiters.reserve(k_waiters);
    for (int w = 0; w < k_waiters; ++w) {
        waiters.emplace_back([&] {
            while (releasing.load()) {
                if (sem.try_acquire_until(Clock::now() + k_short)) { acquired.fetch_add(1); }
            }
        });
    }
    std::vector<std::thread> releasers;
    releasers.reserve(k_releasers);
    for (int r = 0; r < k_releasers; ++r) {
        releasers.emplace_back([&] {
            for (int i = 0; i < k_releases_each; ++i) {
                sem.release();
                const auto next = Clock::now() + k_apart;
                while (Clock::now() < next) {}
            }
        });
    }
    for (std::thread& releaser : releasers) { releaser.join(); }
    releasing.store(false);
    for (std::thread& waiter : waiters) { waiter.join(); }
    int drained = 0;
    while (sem.try_acquire()) { ++drained; }
    EXPECT_EQ(acquired.load() + drained, k_releasers * k_releases_each);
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
