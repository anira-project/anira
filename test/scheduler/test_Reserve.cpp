// The Hard reserve (src/scheduler/Reserve.h, #342), white-box: its limit, the places a change of
// the threads or of the Hard sessions' inferences gains, the claim within the limit and its
// high-water mark, and the bound under several claiming threads while the limit moves. Its claim
// inside a pick: test_RunList.cpp.

#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "scheduler/Reserve.h"

namespace {

using anira::scheduler::Reserve;

}  // namespace

// The limit: the threads that serve REALTIME work minus the Hard sessions' parallel inferences,
// one when the Hard sessions reserve them all (Async work takes one anyway). Each change returns
// the places it alone gained, what its caller posts for.
TEST(Reserve, TheLimitIsTheThreadsTheHardSessionsLeaveAndAtLeastOne) {
    Reserve reserve;
    EXPECT_EQ(reserve.limit(), 1U) << "no thread yet";
    EXPECT_EQ(reserve.add_thread(true), 0U) << "one thread: still the one place";
    EXPECT_EQ(reserve.add_thread(true), 1U);
    EXPECT_EQ(reserve.add_thread(true), 1U);
    EXPECT_EQ(reserve.limit(), 3U);
    EXPECT_EQ(reserve.add_hard(2), 0U) << "a loss gains nothing";
    EXPECT_EQ(reserve.limit(), 1U);
    EXPECT_EQ(reserve.add_hard(5), 0U);
    EXPECT_EQ(reserve.limit(), 1U) << "every thread reserved: one all the same";
    EXPECT_EQ(reserve.add_hard(-5), 0U) << "two inferences of three threads: still one place";
    EXPECT_EQ(reserve.add_hard(-2), 2U) << "the last inferences back: two places";
    EXPECT_EQ(reserve.add_thread(false), 0U);
    EXPECT_EQ(reserve.threads(), 2U);
    EXPECT_EQ(reserve.hard(), 0U);
    EXPECT_EQ(reserve.limit(), 2U);
}

// A claim takes a place below the limit and none at it; a place given back frees one; the
// high-water mark counts the most at once (a test seam, counted in a build with tests).
TEST(Reserve, AClaimTakesAPlaceBelowTheLimit) {
    Reserve reserve;
    reserve.add_thread(true);
    reserve.add_thread(true);
    EXPECT_TRUE(reserve.try_claim());
    EXPECT_TRUE(reserve.try_claim());
    EXPECT_FALSE(reserve.try_claim()) << "the limit holds";
    EXPECT_FALSE(reserve.may_take());
    EXPECT_EQ(reserve.high_water(), 2U);
    reserve.release();
    EXPECT_TRUE(reserve.may_take());
    reserve.release();
    EXPECT_EQ(reserve.running(), 0U);
    reserve.reset_high_water();
    EXPECT_EQ(reserve.high_water(), 0U);
}

// A limit that falls under running claims holds back new ones only: the running claims keep their
// places until they give them back, and a claim succeeds again once they are below the new limit.
TEST(Reserve, AFallingLimitHoldsBackNewClaimsOnly) {
    Reserve reserve;
    for (int i = 0; i < 3; ++i) { reserve.add_thread(true); }
    ASSERT_TRUE(reserve.try_claim());
    ASSERT_TRUE(reserve.try_claim());
    reserve.add_hard(2);
    EXPECT_EQ(reserve.limit(), 1U);
    EXPECT_EQ(reserve.running(), 2U) << "no claim is taken away";
    EXPECT_FALSE(reserve.try_claim());
    reserve.release();
    EXPECT_FALSE(reserve.try_claim()) << "one running, the limit one";
    reserve.release();
    EXPECT_TRUE(reserve.try_claim());
    reserve.release();
}

// Several threads claim and give back at once while the control side moves the limit between
// one and four: the places held never pass the largest limit, and every claim is given back once.
// Run under ThreadSanitizer, this is the claim's race check.
TEST(Reserve, TheClaimsHoldTheLimitUnderSeveralClaimers) {
    Reserve reserve;
    for (int i = 0; i < 4; ++i) { reserve.add_thread(true); }
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> over{0};
    std::vector<std::thread> claimers;
    claimers.reserve(6);
    for (int i = 0; i < 6; ++i) {
        claimers.emplace_back([&] {
            while (!stop.load()) {
                if (!reserve.try_claim()) { continue; }
                if (reserve.running() > 4) { over.fetch_add(1); }
                reserve.release();
            }
        });
    }
    for (int round = 0; round < 2000; ++round) {
        reserve.add_hard(3);
        reserve.add_hard(-3);
    }
    stop.store(true);
    for (std::thread& claimer : claimers) { claimer.join(); }
    EXPECT_EQ(over.load(), 0U);
    EXPECT_LE(reserve.high_water(), 4U);
    EXPECT_EQ(reserve.running(), 0U);
}
