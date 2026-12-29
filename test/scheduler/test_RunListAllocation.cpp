// What the run list allocates (src/scheduler/RunList.h, #337), under the allocation probe of the
// executable test_allocation (test/CMakeLists.txt): a session's removal and a grace period
// allocate nothing, since a release runs in destructors, and an add whose allocation fails leaves
// the list as it was.

#include <gtest/gtest.h>

#include <cstdint>
#include <new>

#include "../support/allocation_probe.h"
#include "run_list_support.h"
#include "scheduler/RunList.h"

namespace {

using anira::scheduler::RunList;
using anira::scheduler::Taken;
using anira_test::StandIn;

}  // namespace

// A removal and a grace period make no request of operator new, with a reader slot made before
// and a session on the list.
TEST(RunListAllocation, ARemovalAndAGracePeriodAllocateNothing) {
    const StandIn session(80, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(session.session());
    const uint64_t before = anira_test::t_probe.m_requests;
    list.synchronize();
    list.remove(session.session());
    list.release_reader(reader);
    EXPECT_EQ(anira_test::t_probe.m_requests, before);
    EXPECT_EQ(list.size(), 0U);
}

// An add whose every request in turn fails throws std::bad_alloc and leaves the list as it was:
// nothing on it, and an add behind it that can allocate puts the session there, where a pick
// takes its chunk.
TEST(RunListAllocation, AnAddWhoseAllocationFailsLeavesTheListAsItWas) {
    for (uint64_t nth = 1;; ++nth) {
        SCOPED_TRACE(nth);
        const StandIn session(80, 1);
        ASSERT_TRUE(session.push(0, 100));
        RunList list;
        const RunList::Reader reader = list.acquire_reader();
        bool failed = false;
        anira_test::t_probe.m_fail_in = nth;
        try {
            list.add(session.session());
        } catch (const std::bad_alloc&) { failed = true; }
        anira_test::t_probe.m_fail_in = 0;
        if (!failed) {
            EXPECT_EQ(list.size(), 1U);
            list.remove(session.session());
            break;
        }
        EXPECT_EQ(list.size(), 0U);
        Taken taken;
        EXPECT_FALSE(list.take(reader, taken)) << "a session the failed add left on the list";
        list.add(session.session());
        ASSERT_TRUE(list.take(reader, taken));
        EXPECT_EQ(taken.m_session, &session.session());
        anira_test::give_back(taken);
        list.remove(session.session());
    }
}
