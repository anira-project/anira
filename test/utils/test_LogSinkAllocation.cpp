// What the log-sink registry (src/utils/LogSinks.cpp) does when a request to the allocator fails
// while it dispatches a record, under the allocation suites' allocator (test/support/
// allocation_probe.h, the executable test_allocation), which counts the calling thread's requests
// and makes the n-th fail: the record is lost to the sinks (tanh-lib writes a record it cannot
// make or dispatch to stderr), and no sink stays counted in flight, so that its removal returns.

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/log.h>
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>

#include "../abi/handler_support.h"
#include "../support/allocation_probe.h"
#include "utils/Logger.h"

namespace {

void ANIRA_CALL count_record(const anira_log_record* /*record*/, void* user_data) {
    static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
}

/// Removes the sink on a thread of its own and waits up to two seconds for it: whether the removal
/// returned. A removal that waits for a call counted in flight that never ends spins for good; its
/// thread is left to the process's end.
bool removed_in_time(anira::detail::LogSinkId id) {
    const auto done = std::make_shared<std::atomic<bool>>(false);
    std::thread([id, done] {
        static_cast<void>(anira::detail::remove_log_sink(id));
        done->store(true);
    }).detach();
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!done->load() && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return done->load();
}

}  // namespace

// A Warning dispatched to two sinks with each request of its record and its dispatch failing in
// turn: both sinks are removed at once after it, and the record that could be made and dispatched
// reaches both.
TEST(LogSinkAllocation, ARecordWhoseDispatchCannotAllocateLeavesNoSinkInFlight) {
    const anira_test::Context context(0, ANIRA_WAIT_BLOCKING, ANIRA_LOG_WARNING);
    for (uint64_t nth = 1;; ++nth) {
        SCOPED_TRACE(nth);
        // Static: a sink whose removal never returned stays registered with this address.
        static std::atomic<int> calls{0};
        calls.store(0);
        const anira::detail::LogSinkId first =
            anira::detail::add_log_sink(count_record, &calls, ANIRA_LOG_WARNING);
        const anira::detail::LogSinkId second =
            anira::detail::add_log_sink(count_record, &calls, ANIRA_LOG_WARNING);
        ASSERT_NE(first, 0U);
        ASSERT_NE(second, 0U);
        anira_test::t_probe.m_fail_in = nth;
        ANIRA_LOG_WARNING(anira::log_group::k_capi, "a record of the allocation sweep");
        const bool failed = anira_test::t_probe.m_fail_in == 0;
        anira_test::t_probe.m_fail_in = 0;
        ASSERT_TRUE(removed_in_time(first)) << "the first sink stayed counted in flight";
        ASSERT_TRUE(removed_in_time(second)) << "the second sink stayed counted in flight";
        if (!failed) {
            EXPECT_EQ(calls.load(), 2) << "the record no request failed in reaches both sinks";
            EXPECT_GT(nth, 1U) << "the record made no request";
            break;
        }
    }
}
