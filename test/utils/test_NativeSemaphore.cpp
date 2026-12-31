#include <atomic>
#include <chrono>
#include <cstdint>
#include <new>
#include <thread>
#include <utility>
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
using anira::detail::DeadlineAccuracy;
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

// The real kernel wait, counting the wakes (the calls, and the waiters they were for) and the
// waits.
class CountingKernel {
public:
    void wake(std::atomic<uint32_t>& word, uint32_t count) noexcept {
        m_wake_calls.fetch_add(1);
        m_wakes.fetch_add(count);
        m_kernel.wake(word, count);
    }
    KernelWaitEnd wait(std::atomic<uint32_t>& word,
                       const Clock::time_point* until,
                       DeadlineAccuracy accuracy) noexcept {
        m_waits.fetch_add(1);
        return m_kernel.wait(word, until, accuracy);
    }
    /// The waiters the wakes were for, summed.
    [[nodiscard]] uint32_t wakes() const noexcept { return m_wakes.load(); }
    /// The calls into the kernel to wake.
    [[nodiscard]] uint32_t wake_calls() const noexcept { return m_wake_calls.load(); }
    [[nodiscard]] uint32_t waits() const noexcept { return m_waits.load(); }

private:
    KernelWait m_kernel;
    std::atomic<uint32_t> m_wakes{0};
    std::atomic<uint32_t> m_wake_calls{0};
    std::atomic<uint32_t> m_waits{0};
};

// A kernel that refuses every wait (as a futex a seccomp filter forbids), counting them.
class RefusingKernel {
public:
    void wake(std::atomic<uint32_t>& /*word*/, uint32_t /*count*/) noexcept {}
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/,
                       DeadlineAccuracy /*accuracy*/) noexcept {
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
    void wake(std::atomic<uint32_t>& /*word*/, uint32_t /*count*/) noexcept {}
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/,
                       DeadlineAccuracy /*accuracy*/) noexcept {
        return KernelWaitEnd::Refused;
    }
};

// A kernel a case steps through: its wait returns only once the case lets it (a timer that
// fires), and its wake holds the releasing thread until the case lets it go (a releaser
// preempted between its add to the count and its signal). The flags are mutable: the semaphore
// hands out its kernel as const (kernel()).
class SteppedKernel {
public:
    void wake(std::atomic<uint32_t>& /*word*/, uint32_t /*count*/) noexcept {
        m_wake_entered.store(true);
        while (!m_wake_may_go.load()) { std::this_thread::yield(); }
        m_wakes.fetch_add(1);
    }
    KernelWaitEnd wait(std::atomic<uint32_t>& /*word*/,
                       const Clock::time_point* /*until*/,
                       DeadlineAccuracy /*accuracy*/) noexcept {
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

// An add below a cap (an inference thread's post on the run list, InferenceThread::owe_unit) adds
// one unit while the count holds less than the cap, and nothing once it holds that many or more;
// it wakes nobody.
TEST(NativeSemaphoreTest, AnAddBelowACapStopsAtTheCap) {
    CountingSemaphore sem{0};
    EXPECT_FALSE(sem.add_one_below(0)) << "a cap of none";
    EXPECT_TRUE(sem.add_one_below(2));
    EXPECT_TRUE(sem.add_one_below(2));
    EXPECT_FALSE(sem.add_one_below(2)) << "at the cap";
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.add_one_below(2)) << "below the cap again";
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
    CountingSemaphore above{5};
    EXPECT_FALSE(above.add_one_below(3)) << "above the cap";
    EXPECT_EQ(sem.kernel().wakes(), 0U);
    EXPECT_EQ(above.kernel().wakes(), 0U);
}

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

// A release of several units adds them at once and wakes one sleeper per unit, no more than are
// registered, in one call into the kernel (#302: a call that pushes several chunks on the run list
// releases its count once): three waiters asleep without a deadline, a release of 2 wakes two of
// them with one system call, a release of 5 the third with one more, and four units stay for later
// acquires. A release of 0 does nothing.
TEST(NativeSemaphoreTest, AReleaseOfSeveralUnitsWakesOneSleeperPerUnit) {
    CountingSemaphore sem{0};
    std::atomic<int> acquired{0};
    std::vector<std::thread> waiters;
    waiters.reserve(3);
    for (int i = 0; i < 3; ++i) {
        waiters.emplace_back([&] {
            sem.acquire();
            acquired.fetch_add(1);
        });
    }
    until_waiters_sleep(sem, 3);
    sem.release(0);
    EXPECT_EQ(sem.kernel().wakes(), 0U);
    sem.release(2);
    while (acquired.load() < 2) { std::this_thread::yield(); }
    EXPECT_EQ(sem.kernel().wakes(), 2U) << "one wake per unit";
    EXPECT_EQ(sem.kernel().wake_calls(), 1U) << "in one call";
    until_waiters_sleep(sem, 1);
    EXPECT_EQ(acquired.load(), 2) << "two units, two waiters";
    sem.release(5);
    for (std::thread& waiter : waiters) { waiter.join(); }
    EXPECT_EQ(sem.kernel().wakes(), 3U) << "no more wakes than registered waiters";
    EXPECT_EQ(sem.kernel().wake_calls(), 2U);
    EXPECT_EQ(sem.wake_calls(), 2U) << "the seam counts the calls";
    EXPECT_EQ(sem.waiters(), 0U);
    int left = 0;
    while (sem.try_acquire()) { ++left; }
    EXPECT_EQ(left, 4);
}

// Units added one at a time (add) wake nobody, and the wake owed for them is one call for the
// sleeper (#302: a call of the driver thread that forms several jobs): a sleeper takes one of
// the units at once once woken, the others wait for later acquires.
TEST(NativeSemaphoreTest, AddedUnitsOweOneWakeForTheirSleepers) {
    CountingSemaphore sem{0};
    std::atomic<bool> acquired{false};
    std::thread waiter([&] {
        sem.acquire();
        acquired.store(true);
    });
    until_waiters_sleep(sem, 1);
    sem.add(1);
    sem.add(1);
    sem.add(1);
    EXPECT_EQ(sem.kernel().wake_calls(), 0U) << "an add wakes nobody";
    EXPECT_TRUE(sem.wake(3));
    waiter.join();
    EXPECT_TRUE(acquired.load());
    EXPECT_EQ(sem.kernel().wake_calls(), 1U);
    EXPECT_EQ(sem.kernel().wakes(), 1U) << "one sleeper, one woken";
    EXPECT_FALSE(sem.wake(2)) << "nobody sleeps: no call";
    EXPECT_EQ(sem.kernel().wake_calls(), 1U);
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
}

// Without a waiter a release of several units makes no system call either.
TEST(NativeSemaphoreTest, AReleaseOfSeveralUnitsWithoutAWaiterMakesNoSystemCall) {
    CountingSemaphore sem{0};
    sem.release(3);
    EXPECT_EQ(sem.kernel().wakes(), 0U);
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_TRUE(sem.try_acquire());
    EXPECT_FALSE(sem.try_acquire());
}

// A loose deadline (an idle inference thread's slice) ends no earlier than the deadline, and a
// release still wakes its waiter at once, on the real kernel wait.
TEST(NativeSemaphoreTest, ALooseDeadlineEndsNoEarlierAndAReleaseWakesItAtOnce) {
    NativeSemaphore sem{0};
    const auto deadline = Clock::now() + std::chrono::milliseconds(2);
    EXPECT_FALSE(sem.try_acquire_until(deadline, DeadlineAccuracy::Loose));
    EXPECT_GE(Clock::now(), deadline);
    EXPECT_EQ(sem.waiters(), 0U);

    const auto start = Clock::now();
    bool acquired = false;
    std::thread waiter(
        [&] { acquired = sem.try_acquire_until(start + k_far, DeadlineAccuracy::Loose); });
    until_waiters_sleep(sem, 1);
    sem.release();
    waiter.join();
    EXPECT_TRUE(acquired);
    EXPECT_LT(Clock::now() - start, k_woken_within);
}

// A loose wait longer than a second ends at its deadline and no earlier: on Apple platforms its
// one sleep's timeout carries whole seconds (mach_timespec_t's tv_sec) beside the nanoseconds.
// Apple platforms alone: the other kernels keep a loose deadline as a tight one.
TEST(NativeSemaphoreTest, ALooseWaitLongerThanASecondEndsAtItsDeadline) {
#if !defined(__APPLE__)
    GTEST_SKIP() << "the seconds of a Mach timeout: Apple platforms only";
#endif
    NativeSemaphore sem{0};
    const auto start = Clock::now();
    const auto deadline = start + std::chrono::milliseconds(1100);
    EXPECT_FALSE(sem.try_acquire_until(deadline, DeadlineAccuracy::Loose));
    const auto end = Clock::now();
    EXPECT_GE(end, deadline);
    // The kernel coalesces a long timeout (milliseconds late); a second off is a broken timeout.
    EXPECT_LT(end - deadline, std::chrono::milliseconds(500));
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

// ---- the sleeps of a timed wait on Apple platforms (timed_sleep) ---------------------------

using anira::detail::k_longest_timed_sleep;
using anira::detail::timed_sleep;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;

// A sleep is the time left, and 100 us at most: a deadline 10 ms away sleeps 100 us, one 50 us
// away sleeps 50 us.
TEST(TimedSleepTest, ASleepIsTheTimeLeftAnd100usAtMost) {
    EXPECT_EQ(k_longest_timed_sleep, microseconds(100));
    EXPECT_EQ(timed_sleep(std::chrono::seconds(10)), microseconds(100));
    EXPECT_EQ(timed_sleep(milliseconds(10)), microseconds(100));
    EXPECT_EQ(timed_sleep(milliseconds(1)), microseconds(100));
    EXPECT_EQ(timed_sleep(microseconds(101)), microseconds(100));
    EXPECT_EQ(timed_sleep(microseconds(100)), microseconds(100));
    EXPECT_EQ(timed_sleep(microseconds(50)), microseconds(50));
    EXPECT_EQ(timed_sleep(nanoseconds(1)), nanoseconds(1));
}

// Where every sleep lasts its length, a wait's sleeps end exactly at its deadline, one per
// 100 us: 10 for 1 ms, 100 for 10 ms, 11 for 1.05 ms (the last one 50 us).
TEST(TimedSleepTest, TheSleepsEndAtTheDeadlineOnePer100us) {
    for (const auto& [wait, expected] : {std::pair{nanoseconds(milliseconds(1)), 10},
                                         std::pair{nanoseconds(milliseconds(10)), 100},
                                         std::pair{nanoseconds(microseconds(1050)), 11}}) {
        int sleeps = 0;
        nanoseconds slept{0};
        for (nanoseconds left = wait; left.count() > 0;) {
            const nanoseconds sleep = timed_sleep(left);
            EXPECT_LE(sleep, left);
            slept += sleep;
            left -= sleep;
            ++sleeps;
        }
        EXPECT_EQ(sleeps, expected) << wait.count() << " ns";
        EXPECT_EQ(slept, wait) << "the sleeps end at the deadline, not past it";
    }
}
