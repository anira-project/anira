#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>

#include "../support/timed_waits.h"
#include "gtest/gtest.h"
#include "utils/Backoff.h"

#if defined(_WIN32)
#include "utils/HighResolutionTimer.h"
#endif

using anira::detail::Backoff;
using anira::detail::BackoffSchedule;
using anira::detail::k_backoff_schedule;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;

// The steps of a Backoff by counts: how many pauses each phase takes and the sleeps of the last
// phase, in order (Backoff::next_sleep() before each pause). Nothing here reads a clock but
// AOneMillisecondSleepEndsCloseToIt; the last phase's pauses do sleep, for the few microseconds
// the schedules below ask for.

namespace {

/// Pauses `backoff` through its spin phases; the number of pauses that took.
int pauses_to_last_phase(Backoff& backoff, int bound) {
    int pauses = 0;
    while (!backoff.in_last_phase() && pauses < bound) {
        backoff.pause();
        ++pauses;
    }
    return pauses;
}

/// The next `count` sleeps of the last phase.
std::vector<nanoseconds> sleeps(Backoff& backoff, int count) {
    std::vector<nanoseconds> taken;
    for (int i = 0; i < count; ++i) {
        taken.push_back(backoff.next_sleep());
        backoff.pause();
    }
    return taken;
}

}  // namespace

// The spin phases take exactly the immediate and the paused retries; the sleeps start at the
// first, grow by the factor and stay at the cap.
TEST(Backoff, TheSleepsGrowByTheFactorUpToTheCap) {
    const BackoffSchedule schedule{.m_immediate = 3,
                                   .m_paused = 5,
                                   .m_yield = false,
                                   .m_first_sleep = microseconds(1),
                                   .m_factor = 4,
                                   .m_cap = microseconds(20)};
    Backoff backoff(schedule);
    EXPECT_FALSE(backoff.in_last_phase());
    EXPECT_EQ(pauses_to_last_phase(backoff, 100), 8);
    const std::vector<nanoseconds> expected{microseconds(1),
                                            microseconds(4),
                                            microseconds(16),
                                            microseconds(20),
                                            microseconds(20)};
    EXPECT_EQ(sleeps(backoff, 5), expected);
    EXPECT_TRUE(backoff.in_last_phase());
}

// A factor of 1 is a fixed sleep, and a first sleep above the cap is the cap.
TEST(Backoff, AFactorOfOneSleepsTheFirstSleepEveryTime) {
    Backoff fixed(BackoffSchedule{.m_first_sleep = microseconds(3),
                                  .m_factor = 1,
                                  .m_cap = microseconds(50)});
    EXPECT_EQ(pauses_to_last_phase(fixed, 100), 0);
    EXPECT_EQ(sleeps(fixed, 3), std::vector<nanoseconds>(3, microseconds(3)));

    Backoff capped(
        BackoffSchedule{.m_first_sleep = microseconds(9), .m_factor = 2, .m_cap = microseconds(5)});
    EXPECT_EQ(sleeps(capped, 2), std::vector<nanoseconds>(2, microseconds(5)));
}

// A sleep of the last phase (detail::sleep_for) lasts at least about its time, and on Windows, on
// the thread's high-resolution timer (as an inference thread has one), ends close to it instead
// of on the system's 15.6 ms tick (#282). One of the three bounds on a time in the suites (the
// others: SemaphoreTest.TryAcquireUntilEndsCloseToItsDeadline,
// WaitForChunkWindows.ASpinWaitSleepsOnTheSessionsTimer), so a loose one: the shortest of 11
// sleeps of 1 ms under 8 ms, which a tick-bound sleep (15-16 ms each) never meets, so the case
// fails on Windows without the timer (test/support/timed_waits.h says how the sleeps are timed).
// Where Windows has no high-resolution timer (before Windows 10 1803) only the lower bound holds.
TEST(Backoff, AOneMillisecondSleepEndsCloseToIt) {
    constexpr int k_sleeps = 11;
    constexpr auto k_sleep = std::chrono::milliseconds(1);
#if defined(_WIN32)
    anira::detail::HighResolutionTimer timer;
    ASSERT_TRUE(timer.valid());
    const anira::detail::HighResolutionTimer::ThreadScope scope(timer);
#endif
    Backoff backoff(BackoffSchedule{.m_first_sleep = k_sleep, .m_factor = 1, .m_cap = k_sleep});
    ASSERT_TRUE(backoff.in_last_phase());
    const std::vector<nanoseconds> slept = anira_test::timed_waits(
        k_sleeps,
        [&](std::chrono::steady_clock::time_point /*start*/) { backoff.pause(); });
    const nanoseconds median = slept[k_sleeps / 2];
    // The high-resolution timer's due time is in the system's interrupt time, which may run a
    // little apart from the steady clock: a tenth of the sleep of slack below.
    EXPECT_GE(median, k_sleep - microseconds(100));
#if defined(_WIN32)
    if (timer.is_high_resolution()) {
        EXPECT_LT(slept.front(), std::chrono::milliseconds(8))
            << "the sleep ended on the system's timer tick, not on the high-resolution timer";
    }
#endif
}

// A default Backoff runs the library's schedule: its spin phases, then its first sleep, each
// next one the factor times the last, until the cap.
TEST(Backoff, TheDefaultIsTheLibrarysSchedule) {
    ASSERT_GE(k_backoff_schedule.m_factor, 1);
    ASSERT_LE(k_backoff_schedule.m_first_sleep, k_backoff_schedule.m_cap);
    Backoff backoff;
    EXPECT_EQ(pauses_to_last_phase(backoff, 10000),
              k_backoff_schedule.m_immediate + k_backoff_schedule.m_paused);
    nanoseconds expected = k_backoff_schedule.m_first_sleep;
    for (const nanoseconds sleep : sleeps(backoff, 12)) {
        EXPECT_EQ(sleep, expected);
        expected = std::min(expected * k_backoff_schedule.m_factor, k_backoff_schedule.m_cap);
    }
}

// A polling wait with a deadline never sleeps past it: the last phase's sleep is the schedule's
// step or the time the deadline leaves, whichever is shorter, and nothing once it passed. A
// clamped pause moves the schedule on as an unclamped one does.
TEST(Backoff, TheLastPhaseSleepsNoLongerThanTheDeadlineLeaves) {
    Backoff backoff(BackoffSchedule{.m_first_sleep = microseconds(50),
                                    .m_factor = 2,
                                    .m_cap = microseconds(80)});
    EXPECT_EQ(backoff.sleep_within(nanoseconds::max()), microseconds(50));
    EXPECT_EQ(backoff.sleep_within(std::chrono::milliseconds(1)), microseconds(50));
    EXPECT_EQ(backoff.sleep_within(microseconds(30)), microseconds(30));
    EXPECT_EQ(backoff.sleep_within(nanoseconds(1)), nanoseconds(1));
    EXPECT_EQ(backoff.sleep_within(nanoseconds(0)), nanoseconds(0));
    EXPECT_EQ(backoff.sleep_within(microseconds(-5)), nanoseconds(0));
    backoff.pause(nanoseconds(1));
    EXPECT_EQ(backoff.next_sleep(), microseconds(80)) << "the step after the first, at the cap";
    EXPECT_EQ(backoff.sleep_within(microseconds(30)), microseconds(30));
}

// ---- the spin-then-block wait (#302) -------------------------------------------------------

using anira::detail::spin_then_block;
using anira::detail::WaitEnd;
using Clock = std::chrono::steady_clock;

namespace {
// A slice longer than any case runs: one sleep is the whole wait.
constexpr Clock::duration k_long_slice = std::chrono::seconds(10);
}  // namespace

// The spin of ANIRA_WAIT_BLOCKING is the schedule's immediate and paused looks alone: a look
// before each and one after the last, then the sleep; its length comes from the schedule and
// nothing else (the library's and another one).
TEST(SpinThenBlock, TheSpinIsTheSchedulesImmediateAndPausedLooks) {
    for (const BackoffSchedule& schedule :
         {k_backoff_schedule,
          BackoffSchedule{.m_immediate = 3, .m_paused = 5, .m_first_sleep = microseconds(10)},
          BackoffSchedule{.m_first_sleep = microseconds(10)}}) {
        int looks = 0;
        int sleeps = 0;
        const WaitEnd end = spin_then_block(
            [&looks] {
                ++looks;
                return false;
            },
            [&sleeps](Clock::time_point /*until*/) {
                ++sleeps;
                return true;
            },
            [] { return false; },
            Clock::time_point::max(),
            k_long_slice,
            schedule);
        EXPECT_EQ(end, WaitEnd::Done) << "what the sleep returned";
        EXPECT_EQ(looks, schedule.m_immediate + schedule.m_paused + 1);
        EXPECT_EQ(sleeps, 1);
    }
}

// What comes within the spin ends the wait there, without a sleep.
TEST(SpinThenBlock, ALookThatFindsItEndsTheWaitWithoutASleep) {
    int looks = 0;
    int sleeps = 0;
    EXPECT_EQ(spin_then_block([&looks] { return ++looks == 7; },
                              [&sleeps](Clock::time_point /*until*/) {
                                  ++sleeps;
                                  return true;
                              },
                              [] { return true; },
                              Clock::time_point::max(),
                              k_long_slice),
              WaitEnd::Done);
    EXPECT_EQ(looks, 7);
    EXPECT_EQ(sleeps, 0);
}

// The sleeps last a slice each, the deadline's rest at most, and a slice that ends without what
// the wait is for asks whether the wait was stopped: a stop ends it (Stopped) after that slice;
// without a deadline the slices go on until one.
TEST(SpinThenBlock, EverySliceThatEndsEmptyAsksForAStop) {
    int sleeps = 0;
    int asked = 0;
    EXPECT_EQ(spin_then_block([] { return false; },
                              [&sleeps](Clock::time_point until) {
                                  ++sleeps;
                                  const Clock::time_point now = Clock::now();
                                  EXPECT_GT(until, now - milliseconds(1)) << "a slice ahead";
                                  EXPECT_LE(until - now, milliseconds(5)) << "a slice at most";
                                  return false;
                              },
                              [&asked] { return ++asked == 3; },
                              Clock::time_point::max(),
                              milliseconds(5)),
              WaitEnd::Stopped);
    EXPECT_EQ(sleeps, 3) << "a stop is asked after each slice";
    EXPECT_EQ(asked, 3);
}

// A bounded wait whose deadline passed ends in the spin, at its next look, never in a sleep; one
// with a deadline ahead sleeps up to it, its last slice cut to the deadline, and ends there
// (Deadline) once the stop it asks about says no.
TEST(SpinThenBlock, ABoundedWaitEndsAtItsDeadline) {
    int looks = 0;
    int sleeps = 0;
    EXPECT_EQ(spin_then_block(
                  [&looks] {
                      ++looks;
                      return false;
                  },
                  [&sleeps](Clock::time_point /*until*/) {
                      ++sleeps;
                      return true;
                  },
                  [] { return true; },
                  Clock::now() - microseconds(1),
                  k_long_slice),
              WaitEnd::Deadline);
    EXPECT_EQ(looks, 1) << "one look, then the deadline";
    EXPECT_EQ(sleeps, 0);

    const Clock::time_point ahead = Clock::now() + milliseconds(3);
    std::vector<Clock::time_point> ends;
    int asked = 0;
    EXPECT_EQ(spin_then_block([] { return false; },
                              [&ends](Clock::time_point until) {
                                  ends.push_back(until);
                                  std::this_thread::sleep_until(until);
                                  return false;
                              },
                              [&asked] {
                                  ++asked;
                                  return false;
                              },
                              ahead,
                              k_long_slice),
              WaitEnd::Deadline);
    ASSERT_EQ(ends.size(), 1U) << "one slice, cut to the deadline";
    EXPECT_EQ(ends.front(), ahead);
    EXPECT_EQ(asked, 1);
}
