// detail::Backoff (src/utils/Backoff.h) by counts, never a time: the clamp of the last phase's
// sleep to the time a deadline leaves.
#include <chrono>

#include "gtest/gtest.h"
#include "utils/Backoff.h"

// A polling wait with a deadline never sleeps past it: the last phase's sleep is the schedule's
// step or the time the deadline leaves, whichever is shorter, and nothing once it passed.
TEST(Backoff, TheLastPhaseSleepsNoLongerThanTheDeadlineLeaves) {
    using anira::detail::Backoff;
    using std::chrono::microseconds;
    using std::chrono::nanoseconds;
    EXPECT_EQ(Backoff::sleep_within(nanoseconds::max()), Backoff::k_sleep);
    EXPECT_EQ(Backoff::sleep_within(std::chrono::milliseconds(1)), Backoff::k_sleep);
    EXPECT_EQ(Backoff::sleep_within(microseconds(30)), microseconds(30));
    EXPECT_EQ(Backoff::sleep_within(nanoseconds(1)), nanoseconds(1));
    EXPECT_EQ(Backoff::sleep_within(nanoseconds(0)), nanoseconds(0));
    EXPECT_EQ(Backoff::sleep_within(microseconds(-5)), nanoseconds(0));
}
