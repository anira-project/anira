// The two run lists and the routes of NORMAL work's units (src/scheduler/RunLists.h, #342),
// white-box: which semaphore a chunk of each class goes to and which reserve it reads, under each
// thread configuration of the semaphore rule, and what a thread object's count owes when it moves
// the route or the reserve's limit.

#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "scheduler/RunLists.h"

namespace {

using anira::scheduler::RunLists;

constexpr uint32_t k_both = ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL;

}  // namespace

// REALTIME work goes to the REALTIME semaphore within the reserve, whatever the threads; NORMAL
// work to the NORMAL semaphore without one, except where no thread serves it alone and one serves
// it beside REALTIME work: then to the REALTIME semaphore, within the reserve.
TEST(RunLists, EachClassGoesWhereAThreadServesIt) {
    RunLists lists;
    EXPECT_EQ(lists.route(ANIRA_THREAD_REALTIME).m_list, &lists.m_realtime);
    EXPECT_EQ(lists.route(ANIRA_THREAD_REALTIME).m_reserve, &lists.m_reserve);
    EXPECT_EQ(lists.route(ANIRA_THREAD_NORMAL).m_list, &lists.m_normal) << "no thread serves it";
    EXPECT_EQ(lists.route(ANIRA_THREAD_NORMAL).m_reserve, nullptr);

    lists.count_thread(k_both, true);
    EXPECT_TRUE(lists.normal_on_realtime()) << "a thread of both classes alone";
    EXPECT_EQ(lists.route(ANIRA_THREAD_NORMAL).m_list, &lists.m_realtime);
    EXPECT_EQ(lists.route(ANIRA_THREAD_NORMAL).m_reserve, &lists.m_reserve);

    lists.count_thread(ANIRA_THREAD_NORMAL, true);
    EXPECT_FALSE(lists.normal_on_realtime()) << "beside a normal-only thread";
    EXPECT_EQ(lists.route(ANIRA_THREAD_NORMAL).m_list, &lists.m_normal);
    EXPECT_EQ(lists.normal_takers(), 2U);
    EXPECT_EQ(lists.m_reserve.threads(), 1U) << "the thread of both classes serves REALTIME work";

    EXPECT_EQ(&lists.list_of(ANIRA_THREAD_NORMAL), &lists.m_normal);
    EXPECT_EQ(&lists.list_of(ANIRA_THREAD_REALTIME), &lists.m_realtime);
}

// A count that moves the route owes the new route a unit per thread that may sleep there; one
// that leaves it owes nothing for it; a thread that serves REALTIME work owes a unit per place
// the reserve's limit gained by it.
TEST(RunLists, ACountThatMovesTheRouteOrTheLimitOwesTheUnits) {
    RunLists lists;
    // Two realtime threads: the first keeps the limit at one, the second adds a place.
    RunLists::Posts posts = lists.count_thread(ANIRA_THREAD_REALTIME, true);
    EXPECT_EQ(posts.m_realtime, 0U);
    posts = lists.count_thread(ANIRA_THREAD_REALTIME, true);
    EXPECT_EQ(posts.m_realtime, 1U);
    EXPECT_EQ(posts.m_normal, 0U);

    // A thread of both classes: a third place, and NORMAL work moves to the REALTIME semaphore,
    // where three threads may sleep.
    posts = lists.count_thread(k_both, true);
    EXPECT_EQ(posts.m_realtime, 1U + 3U);
    EXPECT_EQ(posts.m_normal, 0U);

    // A normal-only thread: NORMAL work moves back, a unit for the one thread there.
    posts = lists.count_thread(ANIRA_THREAD_NORMAL, true);
    EXPECT_EQ(posts.m_realtime, 0U);
    EXPECT_EQ(posts.m_normal, 1U);

    // A second normal-only one leaves the route, and owes its semaphore one unit all the same:
    // a backlog the move paid one thread for reaches the threads that join after it.
    posts = lists.count_thread(ANIRA_THREAD_NORMAL, true);
    EXPECT_EQ(posts.m_realtime, 0U);
    EXPECT_EQ(posts.m_normal, 1U);

    // Both counted out: the route moves to the REALTIME semaphore again.
    lists.count_thread(ANIRA_THREAD_NORMAL, false);
    posts = lists.count_thread(ANIRA_THREAD_NORMAL, false);
    EXPECT_EQ(posts.m_realtime, 3U);
    EXPECT_TRUE(lists.normal_on_realtime());

    // The thread of both classes counted out: the reserve loses a place, NORMAL work has no
    // thread, its units go to the NORMAL semaphore (one unit owed there for a thread to come).
    posts = lists.count_thread(k_both, false);
    EXPECT_EQ(posts.m_realtime, 0U);
    EXPECT_EQ(posts.m_normal, 1U);
    EXPECT_FALSE(lists.normal_on_realtime());
    EXPECT_EQ(lists.normal_takers(), 0U);
}

// Thread objects counted in and out from several threads at once: each change reports from its
// own atomic step, so a leave that leaves no normal-only thread reports the route's move back to
// the REALTIME semaphore whatever the others did meanwhile, and the counts end where they began.
// Run under ThreadSanitizer, this is the counts' race check.
TEST(RunLists, CountsFromSeveralThreadsEndWhereTheyBegan) {
    RunLists lists;
    lists.count_thread(k_both, true);  // NORMAL rides on the REALTIME semaphore
    std::atomic<uint32_t> moves_back{0};
    std::vector<std::thread> counters;
    counters.reserve(4);
    for (int i = 0; i < 4; ++i) {
        counters.emplace_back([&lists, &moves_back] {
            for (int round = 0; round < 2000; ++round) {
                static_cast<void>(lists.count_thread(ANIRA_THREAD_NORMAL, true));
                if (lists.count_thread(ANIRA_THREAD_NORMAL, false).m_realtime > 0) {
                    moves_back.fetch_add(1);
                }
            }
        });
    }
    for (std::thread& counter : counters) { counter.join(); }
    EXPECT_TRUE(lists.normal_on_realtime());
    EXPECT_EQ(lists.normal_takers(), 1U);
    EXPECT_EQ(lists.m_reserve.threads(), 1U);
    EXPECT_GT(moves_back.load(), 0U) << "the last leave of a round moved the route back";
}
