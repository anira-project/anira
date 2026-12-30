// What the run list allocates (src/scheduler/RunList.h, #337), under the allocation probe of the
// executable test_allocation (test/CMakeLists.txt): a session's removal and a grace period
// allocate nothing, since a release runs in destructors, and an add whose allocation fails leaves
// the list as it was. A thread object whose making fails gives back the reader slots it made.

#include <anira/abi/enums.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <new>
#include <utility>

#include "../support/allocation_probe.h"
#include "run_list_support.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/RunList.h"
#include "scheduler/RunLists.h"
#include "scheduler/ThreadGroup.h"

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

// A thread object whose making fails at any request of operator new gives back the reader slots it
// made by then (the destructor of an object whose constructor threw does not run, its members'
// do): the next slot of a list whose slot it made comes from the spare ones, with no request, and
// the object counts among the lists' users no longer.
TEST(RunListAllocation, AThreadObjectWhoseMakingFailsGivesItsReaderSlotsBack) {
    // The requests one slot's making takes from an empty list.
    uint64_t per_slot = 0;
    {
        RunList list;
        const uint64_t before = anira_test::t_probe.m_requests;
        const RunList::Reader reader = list.acquire_reader();
        per_slot = anira_test::t_probe.m_requests - before;
        list.release_reader(reader);
    }
    ASSERT_GT(per_slot, 0U);
    for (uint64_t nth = 1;; ++nth) {
        SCOPED_TRACE(nth);
        anira::scheduler::RunLists lists;
        bool failed = false;
        anira_test::t_probe.m_fail_in = nth;
        try {
            const anira::scheduler::InferenceThread thread(lists,
                                                           ANIRA_WAIT_BLOCKING,
                                                           anira::scheduler::ThreadGroup::Realtime,
                                                           ANIRA_THREAD_REALTIME);
        } catch (const std::bad_alloc&) { failed = true; }
        anira_test::t_probe.m_fail_in = 0;
        EXPECT_EQ(lists.m_objects.load(), 0U);
        if (!failed) { break; }
        // The REALTIME list's slot was made when the failure came after its requests, the
        // NORMAL list's when it came after both.
        for (const auto& [list, made] : {std::pair{&lists.m_realtime, nth > per_slot},
                                         std::pair{&lists.m_normal, nth > 2 * per_slot}}) {
            if (!made) { continue; }
            const uint64_t before = anira_test::t_probe.m_requests;
            const RunList::Reader reader = list->acquire_reader();
            EXPECT_EQ(anira_test::t_probe.m_requests, before) << "a slot made was not given back";
            list->release_reader(reader);
        }
    }
}
