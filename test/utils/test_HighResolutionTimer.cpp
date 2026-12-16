// The timer anira's waits end by on Windows (src/utils/HighResolutionTimer.h, #282). Windows
// alone: the file holds no test elsewhere. No case reads a clock (the bounds on a sleep and a
// timed wait are in test_Backoff.cpp and test_Semaphore.cpp).
#if defined(_WIN32)

#include <chrono>

#include "gtest/gtest.h"
#include "utils/HighResolutionTimer.h"

using anira::detail::HighResolutionTimer;

// A thread has no timer until a scope installs one; a nested scope's timer is the thread's while
// it lasts, and each scope's end gives the thread back the timer before it.
TEST(HighResolutionTimer, AThreadScopeRestoresTheTimerBeforeIt) {
    EXPECT_EQ(HighResolutionTimer::of_this_thread(), nullptr);
    HighResolutionTimer outer;
    HighResolutionTimer inner;
    {
        const HighResolutionTimer::ThreadScope outer_scope(outer);
        EXPECT_EQ(HighResolutionTimer::of_this_thread(), &outer);
        {
            const HighResolutionTimer::ThreadScope inner_scope(inner);
            EXPECT_EQ(HighResolutionTimer::of_this_thread(), &inner);
        }
        EXPECT_EQ(HighResolutionTimer::of_this_thread(), &outer);
    }
    EXPECT_EQ(HighResolutionTimer::of_this_thread(), nullptr);
}

// The timer exists, and a sleep on it sleeps (true); a sleep of no time returns at once.
TEST(HighResolutionTimer, ASleepOnTheTimerSleeps) {
    HighResolutionTimer timer;
    ASSERT_TRUE(timer.valid());
    EXPECT_NE(timer.handle(), nullptr);
    EXPECT_TRUE(timer.sleep_for(std::chrono::microseconds(100)));
    EXPECT_TRUE(timer.sleep_for(std::chrono::nanoseconds::zero()));
}

#endif
