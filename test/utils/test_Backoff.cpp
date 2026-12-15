#include <algorithm>
#include <chrono>
#include <vector>

#include "gtest/gtest.h"
#include "utils/Backoff.h"

using anira::detail::Backoff;
using anira::detail::BackoffSchedule;
using anira::detail::k_backoff_schedule;
using std::chrono::microseconds;
using std::chrono::nanoseconds;

// The steps of a Backoff by counts: how many pauses each phase takes and the sleeps of the last
// phase, in order (Backoff::next_sleep() before each pause). Nothing here reads a clock; the
// last phase's pauses do sleep, for the few microseconds the schedules below ask for.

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
