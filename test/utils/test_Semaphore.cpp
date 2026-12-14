
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

#include "gtest/gtest.h"
#include "utils/Semaphore.h"

using namespace anira;

// These tests exercise whichever backend anira::Semaphore selected at compile time:
// detail::NativeSemaphore on Linux, Android and Apple platforms, std::binary_semaphore
// elsewhere. The observable behavior is expected to be identical for all of them. The
// NativeSemaphoreTest cases at the end look inside the native backend.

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

#if ANIRA_NATIVE_SEMAPHORE

#include "utils/NativeSemaphore.h"

using anira::detail::NativeSemaphore;

namespace {

// Spins until `count` waiters are registered on `sem`, then gives them the time to fall asleep
// in the kernel, so that a release after it wakes a sleeper.
void until_waiters_sleep(const NativeSemaphore& sem, uint32_t count) {
    while (sem.waiters() != count) { std::this_thread::yield(); }
    std::this_thread::sleep_for(k_release_after);
}

}  // namespace

// Nobody waits: a release is an add, no wake's system call.
TEST(NativeSemaphoreTest, AReleaseWithoutAWaiterMakesNoSystemCall) {
    NativeSemaphore sem{0};
    sem.release();
    sem.release();
    EXPECT_EQ(sem.wakes(), 0U);
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
}

// A release during a timed wait: the waiter registered, the release wakes it
// with one system call, and the wait returns long before its deadline.
TEST(NativeSemaphoreTest, AReleaseWakesARegisteredWaiter) {
    NativeSemaphore sem{0};
    const auto start = Clock::now();
    bool acquired = false;
    std::thread waiter([&] { acquired = sem.try_acquire_until(start + k_far); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    const auto elapsed = Clock::now() - start;

    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, k_woken_within);
    EXPECT_EQ(sem.wakes(), 1U);
    EXPECT_EQ(sem.waiters(), 0U);
}

// A missed deadline leaves no registration behind: the next release makes no
// system call, and its count waits for the next acquire.
TEST(NativeSemaphoreTest, AMissedDeadlineLeavesNoWaiter) {
    NativeSemaphore sem{0};
    const auto deadline = Clock::now() + std::chrono::milliseconds(5);
    EXPECT_FALSE(sem.try_acquire_until(deadline));
    EXPECT_GE(Clock::now(), deadline);
    EXPECT_EQ(sem.waiters(), 0U);
    sem.release();
    EXPECT_EQ(sem.wakes(), 0U);
    EXPECT_TRUE(sem.try_acquire());
}

// A deadline that passed already registers nobody.
TEST(NativeSemaphoreTest, APastDeadlineRegistersNobody) {
    NativeSemaphore sem{0};
    EXPECT_FALSE(sem.try_acquire_until(Clock::now() - std::chrono::seconds(1)));
    EXPECT_FALSE(sem.try_acquire_until(Clock::time_point{}));
    EXPECT_EQ(sem.waiters(), 0U);
}

// The semaphore counts: two sleeping waiters, two releases, both take one, and
// each release finds a waiter to wake (the second waiter stays registered until
// the second release).
TEST(NativeSemaphoreTest, TwoWaitersTakeTwoReleases) {
    NativeSemaphore sem{0};
    const auto deadline = Clock::now() + k_far;
    bool first = false;
    bool second = false;
    std::thread one([&] { first = sem.try_acquire_until(deadline); });
    std::thread two([&] { second = sem.try_acquire_until(deadline); });
    until_waiters_sleep(sem, 2);
    sem.release();
    sem.release();
    one.join();
    two.join();

    EXPECT_TRUE(first);
    EXPECT_TRUE(second);
    EXPECT_FALSE(sem.try_acquire());
    EXPECT_EQ(sem.wakes(), 2U);
    EXPECT_EQ(sem.waiters(), 0U);
}

// The latest deadline steady_clock can name is a wait without a deadline, and a
// release ends it (the timeout's seconds are clamped to what the kernel takes).
TEST(NativeSemaphoreTest, TheLatestDeadlineWaitsForARelease) {
    NativeSemaphore sem{0};
    bool acquired = false;
    std::thread waiter([&] { acquired = sem.try_acquire_until(Clock::time_point::max()); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    EXPECT_TRUE(acquired);
    EXPECT_EQ(sem.wakes(), 1U);
}

// acquire() sleeps until a release.
TEST(NativeSemaphoreTest, AcquireSleepsUntilARelease) {
    NativeSemaphore sem{0};
    std::thread waiter([&sem] { sem.acquire(); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    EXPECT_EQ(sem.wakes(), 1U);
    EXPECT_EQ(sem.waiters(), 0U);
    EXPECT_FALSE(sem.try_acquire());
}

#endif  // ANIRA_NATIVE_SEMAPHORE
