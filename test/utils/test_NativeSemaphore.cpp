#include <atomic>
#include <chrono>
#include <cstdint>
#include <new>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "utils/NativeSemaphore.h"

// detail::NativeSemaphore, anira::Semaphore's backend on Linux, Android, Apple platforms and
// Windows (built there alone): what test_Semaphore.cpp cannot see from outside. The kernel wait
// is the real one (a futex, a Mach semaphore, a Windows kernel semaphore with its timer) behind a
// kernel that counts its calls, or one that refuses them, or a stepped one whose wait and wake a
// case releases one at a time.

namespace {

using anira::detail::BasicNativeSemaphore;
using anira::detail::KernelWait;
using anira::detail::KernelWaitEnd;
using anira::detail::NativeSemaphore;
using Clock = std::chrono::steady_clock;

// A deadline no case reaches: a wait that returns before it was ended by a release.
constexpr auto k_far = std::chrono::seconds(10);
// Well below k_far and far above any scheduling delay: a wait that returned within it after a
// release was woken by the release, not by its deadline.
constexpr auto k_woken_within = std::chrono::seconds(5);
// How long a test lets its waiters fall asleep in the kernel.
constexpr auto k_fall_asleep = std::chrono::milliseconds(20);

// The real kernel wait, counting the wakes and the waits.
class CountingKernel {
public:
    void wake_one(std::atomic<uint32_t>& word) noexcept {
        m_wakes.fetch_add(1);
        m_kernel.wake_one(word);
    }
    KernelWaitEnd wait(std::atomic<uint32_t>& word, const Clock::time_point* until) noexcept {
        m_waits.fetch_add(1);
        return m_kernel.wait(word, until);
    }
    [[nodiscard]] uint32_t wakes() const noexcept { return m_wakes.load(); }
    [[nodiscard]] uint32_t waits() const noexcept { return m_waits.load(); }

private:
    KernelWait m_kernel;
    std::atomic<uint32_t> m_wakes{0};
    std::atomic<uint32_t> m_waits{0};
};

// A kernel that refuses every wait (as a futex a seccomp filter forbids), counting them.
class RefusingKernel {
public:
    void wake_one(std::atomic<uint32_t>& /*word*/) noexcept {}
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/) noexcept {
        m_waits.fetch_add(1);
        return KernelWaitEnd::Refused;
    }
    [[nodiscard]] uint32_t waits() const noexcept { return m_waits.load(); }

private:
    std::atomic<uint32_t> m_waits{0};
};

// A kernel without the resources for a wait's object (as a refused Mach semaphore).
class UnavailableKernel {
public:
    UnavailableKernel() { throw std::bad_alloc(); }
    void wake_one(std::atomic<uint32_t>& /*word*/) noexcept {}
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/) noexcept {
        return KernelWaitEnd::Refused;
    }
};

// A kernel a case steps through: its wait returns only once the case lets it (a timer that
// fires), and its wake holds the releasing thread until the case lets it go (a releaser
// preempted between its add to the count and its signal). The flags are mutable: the semaphore
// hands out its kernel as const (kernel()).
class SteppedKernel {
public:
    void wake_one(std::atomic<uint32_t>& /*word*/) noexcept {
        m_wake_entered.store(true);
        while (!m_wake_may_go.load()) { std::this_thread::yield(); }
        m_wakes.fetch_add(1);
    }
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/) noexcept {
        m_waits.fetch_add(1);
        while (!m_timer_fired.load()) { std::this_thread::yield(); }
        return KernelWaitEnd::Returned;
    }

    mutable std::atomic<bool> m_wake_entered{false};
    mutable std::atomic<bool> m_wake_may_go{false};
    mutable std::atomic<bool> m_timer_fired{false};
    mutable std::atomic<uint32_t> m_wakes{0};
    mutable std::atomic<uint32_t> m_waits{0};
};

using CountingSemaphore = BasicNativeSemaphore<CountingKernel>;

// Spins until `count` waiters are registered on `sem`, then gives them the time to fall asleep
// in the kernel, so that a release after it wakes a sleeper.
template <typename Semaphore>
void until_waiters_sleep(const Semaphore& sem, uint32_t count) {
    while (sem.waiters() != count) { std::this_thread::yield(); }
    std::this_thread::sleep_for(k_fall_asleep);
}

}  // namespace

// Nobody waits: a release is an add, no wake's system call.
TEST(NativeSemaphoreTest, AReleaseWithoutAWaiterMakesNoSystemCall) {
    CountingSemaphore sem{0};
    sem.release();
    sem.release();
    EXPECT_EQ(sem.kernel().wakes(), 0U);
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
    EXPECT_EQ(sem.kernel().waits(), 0U);
}

// A release during a timed wait: the waiter registered and slept, the release wakes it with one
// system call at most, and the wait returns long before its deadline. At most, not exactly: on
// Apple platforms a timed wait sleeps in a chain, and a release that lands between two sleeps
// may find the waiter's look at the count taking it and deregistering before the release looks
// for a waiter (AcquireSleepsUntilARelease counts the wake of an untimed wait exactly).
TEST(NativeSemaphoreTest, AReleaseWakesARegisteredWaiter) {
    CountingSemaphore sem{0};
    const auto start = Clock::now();
    bool acquired = false;
    std::thread waiter([&] { acquired = sem.try_acquire_until(start + k_far); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    const auto elapsed = Clock::now() - start;

    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, k_woken_within);
    EXPECT_LE(sem.kernel().wakes(), 1U);
    EXPECT_GE(sem.kernel().waits(), 1U);
    EXPECT_EQ(sem.waiters(), 0U);
}

// A missed deadline leaves no registration behind: the next release makes no system call, and
// its count waits for the next acquire.
TEST(NativeSemaphoreTest, AMissedDeadlineLeavesNoWaiter) {
    CountingSemaphore sem{0};
    const auto deadline = Clock::now() + std::chrono::milliseconds(5);
    EXPECT_FALSE(sem.try_acquire_until(deadline));
    EXPECT_GE(Clock::now(), deadline);
    EXPECT_EQ(sem.waiters(), 0U);
    sem.release();
    EXPECT_EQ(sem.kernel().wakes(), 0U);
    EXPECT_TRUE(sem.try_acquire());
}

// The release's count is published before its wake: a waiter whose sleep ends for another reason
// (its timer) while the releaser is held between the two (preempted before its signal) takes
// the count at once and returns, without waiting for the wake. The wake that comes later finds
// no waiter's unit to deliver: it is a stray signal for the kernel (a Windows or Mach semaphore
// keeps it for a later sleep's early return) and leaves the count at 0. Deterministic: the
// stepped kernel holds both sides where the case says (#282's review: a Windows wait that
// waited for that wake overran its deadline by the releaser's preemption).
TEST(NativeSemaphoreTest, AWaitTakesAPublishedCountWhoseWakeIsLate) {
    BasicNativeSemaphore<SteppedKernel> sem{0};
    std::atomic<bool> acquired{false};
    std::atomic<bool> returned{false};
    std::thread waiter([&] {
        acquired.store(sem.try_acquire_until(Clock::now() + k_far));
        returned.store(true);
    });
    // The waiter registered, found no count and sleeps in the kernel.
    while (sem.kernel().m_waits.load() == 0) { std::this_thread::yield(); }
    // The releaser adds to the count and is held before its signal.
    std::thread releaser([&sem] { sem.release(); });
    while (!sem.kernel().m_wake_entered.load()) { std::this_thread::yield(); }
    // The waiter's timer fires: it takes the published count and returns, the wake still held.
    sem.kernel().m_timer_fired.store(true);
    while (!returned.load()) { std::this_thread::yield(); }
    EXPECT_TRUE(acquired.load());
    EXPECT_EQ(sem.waiters(), 0U);
    EXPECT_EQ(sem.kernel().m_wakes.load(), 0U) << "the wait waited for the wake";
    EXPECT_EQ(sem.kernel().m_waits.load(), 1U);
    // The late wake goes to the kernel alone; the count stays taken.
    sem.kernel().m_wake_may_go.store(true);
    releaser.join();
    waiter.join();
    EXPECT_EQ(sem.kernel().m_wakes.load(), 1U);
    EXPECT_FALSE(sem.try_acquire());
}

// A deadline that passed already registers nobody and never sleeps.
TEST(NativeSemaphoreTest, APastDeadlineRegistersNobody) {
    CountingSemaphore sem{0};
    EXPECT_FALSE(sem.try_acquire_until(Clock::now() - std::chrono::seconds(1)));
    EXPECT_FALSE(sem.try_acquire_until(Clock::time_point{}));
    EXPECT_EQ(sem.waiters(), 0U);
    EXPECT_EQ(sem.kernel().waits(), 0U);
}

// The semaphore counts: two waiters asleep without a deadline, two releases, both take one, and
// each release finds a waiter to wake: the second waiter stays registered until the second
// release, since an untimed wait sleeps until a signal (a timed one may wake between two sleeps
// of its chain on Apple platforms, see AReleaseWakesARegisteredWaiter).
TEST(NativeSemaphoreTest, TwoWaitersTakeTwoReleases) {
    CountingSemaphore sem{0};
    std::thread one([&sem] { sem.acquire(); });
    std::thread two([&sem] { sem.acquire(); });
    until_waiters_sleep(sem, 2);
    sem.release();
    sem.release();
    one.join();
    two.join();

    EXPECT_FALSE(sem.try_acquire());
    EXPECT_EQ(sem.kernel().wakes(), 2U);
    EXPECT_EQ(sem.waiters(), 0U);
}

// The latest deadline steady_clock can name is a wait without a deadline, and a release ends it
// (with one wake at most, as in AReleaseWakesARegisteredWaiter).
TEST(NativeSemaphoreTest, TheLatestDeadlineWaitsForARelease) {
    CountingSemaphore sem{0};
    bool acquired = false;
    std::thread waiter([&] { acquired = sem.try_acquire_until(Clock::time_point::max()); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    EXPECT_TRUE(acquired);
    EXPECT_LE(sem.kernel().wakes(), 1U);
}

// acquire() sleeps until a release.
TEST(NativeSemaphoreTest, AcquireSleepsUntilARelease) {
    CountingSemaphore sem{0};
    std::thread waiter([&sem] { sem.acquire(); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    EXPECT_EQ(sem.kernel().wakes(), 1U);
    EXPECT_EQ(sem.waiters(), 0U);
    EXPECT_FALSE(sem.try_acquire());
}

// No unit is lost or counted twice on the native semaphore, whose waiters register and leave
// around every release: releasers and waiters with deadlines about 10 us away race. Every
// release is taken once, by a wait or by the drain, and no waiter stays registered.
TEST(NativeSemaphoreTest, EveryReleaseIsTakenOnceAndNoWaiterStays) {
    constexpr int k_releasers = 4;
    constexpr int k_releases_each = 5000;
    constexpr int k_waiters = 4;
    constexpr auto k_short = std::chrono::microseconds(10);
    // The releases come about 5 us apart, so that waits time out between them.
    constexpr auto k_apart = std::chrono::microseconds(5);
    CountingSemaphore sem{0};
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
    EXPECT_EQ(sem.waiters(), 0U);
    EXPECT_LE(sem.kernel().wakes(), static_cast<uint32_t>(k_releasers * k_releases_each));
}

// A kernel that refuses every wait makes the timed wait a poll, not a hot loop: about one look
// per k_refused_wait_sleep, and false no earlier than the deadline.
TEST(NativeSemaphoreTest, ARefusedWaitPollsUntilTheDeadline) {
    BasicNativeSemaphore<RefusingKernel> sem{0};
    constexpr auto k_wait = std::chrono::milliseconds(20);
    const auto deadline = Clock::now() + k_wait;
    EXPECT_FALSE(sem.try_acquire_until(deadline));
    EXPECT_GE(Clock::now(), deadline);
    // 20 polls of 1 ms; a hot loop makes millions.
    const uint32_t polls = sem.kernel().waits();
    EXPECT_GE(polls, 1U);
    EXPECT_LE(polls,
              2U * static_cast<uint32_t>(
                       k_wait / BasicNativeSemaphore<RefusingKernel>::k_refused_wait_sleep) +
                  2U);
    EXPECT_EQ(sem.waiters(), 0U);
}

// Under a refusing kernel a release still ends a wait, at the next poll.
TEST(NativeSemaphoreTest, ARefusedWaitStillTakesARelease) {
    BasicNativeSemaphore<RefusingKernel> sem{0};
    std::thread releaser([&sem] {
        std::this_thread::sleep_for(k_fall_asleep);
        sem.release();
    });
    const auto start = Clock::now();
    const bool acquired = sem.try_acquire_until(start + k_far);
    const auto elapsed = Clock::now() - start;
    releaser.join();
    EXPECT_TRUE(acquired);
    EXPECT_LT(elapsed, k_woken_within);
    sem.release();
    sem.acquire();  // the untimed wait polls too
    EXPECT_EQ(sem.waiters(), 0U);
}

// A kernel that cannot make the wait's object fails the semaphore's construction with
// std::bad_alloc, which a prepare reports as ANIRA_ERROR_OUT_OF_MEMORY.
TEST(NativeSemaphoreTest, AnUnavailableKernelFailsTheConstruction) {
    EXPECT_THROW(BasicNativeSemaphore<UnavailableKernel>{0}, std::bad_alloc);
}

// The library's semaphore is the one over the real kernel wait.
TEST(NativeSemaphoreTest, TheLibrarysSemaphoreWaitsInTheKernel) {
    NativeSemaphore sem{0};
    const auto deadline = Clock::now() + std::chrono::milliseconds(2);
    EXPECT_FALSE(sem.try_acquire_until(deadline));
    EXPECT_GE(Clock::now(), deadline);
    sem.release();
    EXPECT_TRUE(sem.try_acquire_until(Clock::now() + k_far));
}

// ---- the chain of sleeps of a timed wait on Apple platforms (chained_sleep) ----------------

using anira::detail::chained_sleep;
using anira::detail::k_shortest_chained_sleep;
using anira::detail::k_tolerated_sleep_stretch;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;

namespace {

// The sleeps of a chain over `wait` where every sleep lasts its length: how many it takes.
int sleeps_in_chain(nanoseconds wait) {
    int sleeps = 0;
    for (nanoseconds left = wait; left.count() > 0; left -= chained_sleep(left)) { ++sleeps; }
    return sleeps;
}

}  // namespace

// A sleep is a quarter of the time left, never shorter than 100 us, and never longer than the
// time left.
TEST(ChainedSleepTest, ASleepIsAQuarterOfTheTimeLeftAndNoShorterThan100us) {
    EXPECT_EQ(k_tolerated_sleep_stretch, 4);
    EXPECT_EQ(k_shortest_chained_sleep, microseconds(100));
    EXPECT_EQ(chained_sleep(milliseconds(10)), microseconds(2500));
    EXPECT_EQ(chained_sleep(milliseconds(1)), microseconds(250));
    EXPECT_EQ(chained_sleep(microseconds(400)), microseconds(100));
    EXPECT_EQ(chained_sleep(microseconds(300)), microseconds(100));
    EXPECT_EQ(chained_sleep(microseconds(100)), microseconds(100));
    EXPECT_EQ(chained_sleep(microseconds(50)), microseconds(50));
    EXPECT_EQ(chained_sleep(nanoseconds(1)), nanoseconds(1));
}

// A sleep the kernel stretches to four times its length still ends by the deadline, wherever a
// quarter of the time left is above the shortest sleep.
TEST(ChainedSleepTest, ASleepStretchedToFourTimesItsLengthEndsByTheDeadline) {
    for (const nanoseconds left : {nanoseconds(microseconds(400)),
                                   nanoseconds(milliseconds(1)),
                                   nanoseconds(milliseconds(10)),
                                   nanoseconds(milliseconds(50)),
                                   nanoseconds(std::chrono::seconds(10))}) {
        EXPECT_LE(chained_sleep(left) * k_tolerated_sleep_stretch, left)
            << left.count() << " ns left";
    }
}

// Where every sleep lasts its length, a chain ends exactly at the deadline in few sleeps: 8 for
// 1 ms, 16 for 10 ms, 21 for 50 ms, where 100 us sleeps took 10, 100 and 500.
TEST(ChainedSleepTest, AChainEndsAtTheDeadlineInFewSleeps) {
    EXPECT_EQ(sleeps_in_chain(milliseconds(1)), 8);
    EXPECT_EQ(sleeps_in_chain(milliseconds(10)), 16);
    EXPECT_EQ(sleeps_in_chain(milliseconds(50)), 21);
    nanoseconds slept{0};
    for (nanoseconds left = milliseconds(10); left.count() > 0;) {
        const nanoseconds sleep = chained_sleep(left);
        EXPECT_LE(sleep, left);
        slept += sleep;
        left -= sleep;
    }
    EXPECT_EQ(slept, milliseconds(10)) << "the chain ends at the deadline, not past it";
}
