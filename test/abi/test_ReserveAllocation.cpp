// What the Hard reserve's control paths (#342) do when a request to the allocator fails, under
// the allocation suites' allocator (test/support/allocation_probe.h, the executable
// test_allocation), which counts the calling thread's requests and makes the n-th fail:
//
//   a re-prepare    whose first request fails, the one of the hold that keeps the previous
//                   session's places counted (Core::ReserveHold, made inside the prepare's try),
//                   fails as any of its steps does: the handler unprepared, its places given
//                   back, and the same re-prepare then succeeds;
//   a destroy       of a host thread that leaves the Hard sessions covering the one realtime
//                   thread, which raises the reserve's Warning behind its join, completes
//                   whatever request of it fails: nothing behind the join throws (the Warning's
//                   names take no memory, and the logger writes a record it cannot make to stderr
//                   instead), so the thread is counted out and no failure is reported.

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <chrono>
#include <cstdint>
#include <ratio>
#include <vector>

#include "../support/allocation_probe.h"
#include "../support/log_record_collector.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/Reserve.h"

namespace {

using anira_test::Context;
using anira_test::custom_candidates;
using anira_test::GateEngine;
using anira_test::Handler;

constexpr int64_t k_hard_block = 128;
constexpr int64_t k_window_max = 64;

/// A Hard worker contract for mono_stream_model(k_hard_block): one parallel inference in the
/// reserve, no warm-up.
anira::ContractHandle hard_contract() {
    anira::Hard hard{.host_block_min = static_cast<double>(k_hard_block),
                     .host_block_max = static_cast<double>(k_hard_block),
                     .host_rate = 48000.0,
                     .budget = std::chrono::duration<double, std::milli>(2.0)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_WORKER;
    return anira::ContractHandle(hard);
}

/// A Buffer tensor [1, T] of float32 whose Time extent a job sets.
anira::TensorSpec buffer_tensor(const char* name, bool window) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    if (window) { spec.window(1, k_window_max, 0); }
    return spec;
}

/// The custom row with a Buffer input and output [1, T]: an Async job's identity.
anira::ModelConfig buffer_model() {
    anira::ModelConfig model = anira_test::custom_model(1);
    model.input(buffer_tensor("in", /*window=*/true));
    model.output(buffer_tensor("out", /*window=*/false));
    return model;
}

/// An Async contract of parallel 1 on the REALTIME list.
anira::ContractHandle async_contract() {
    anira::Async async;
    async.parallel = 1;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    return anira::ContractHandle(async);
}

}  // namespace

// A re-prepare whose first request fails, the hold's (on a fresh core no handler has held places
// before, so the hold's entry is the first of its kind), fails whole: the handler unprepared, the
// reserve without its place. Made outside the prepare's try, the hold's failure left the handler
// prepared on its previous session.
TEST(ReserveAllocation, AReprepareWhoseHoldCannotAllocateLeavesTheHandlerUnprepared) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    GateEngine engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context,
                    anira_test::mono_stream_model(k_hard_block, 1),
                    candidates,
                    {},
                    engine.engine());
    const anira::ContractHandle contract = hard_contract();
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    ASSERT_EQ(reserve->hard(), 1U);
    anira_error err = ANIRA_ERROR_INIT;
    anira_test::t_probe.m_fail_in = 1;
    const anira_status status = anira_handler_prepare(handler.m_handler, contract.native(), &err);
    const bool failed = anira_test::t_probe.m_fail_in == 0;
    anira_test::t_probe.m_fail_in = 0;
    ASSERT_TRUE(failed) << "the re-prepare made no request";
    EXPECT_EQ(status, ANIRA_ERROR_OUT_OF_MEMORY) << err.message;
    EXPECT_EQ(anira_handler_num_entries(handler.m_handler), 0U) << "the handler stayed prepared";
    EXPECT_EQ(reserve->hard(), 0U) << "its place stayed in the reserve";
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(reserve->hard(), 1U);
}

// A host thread's destroy that raises the reserve's Warning completes with each of its requests
// failing in turn: the thread counted out, no failure reported. One realtime thread, a Hard
// session of one inference and an Async handler on the REALTIME list: a host thread of
// ANIRA_THREAD_REALTIME lifts the reserve off the threads, its destroy makes it cover them again.
TEST(ReserveAllocation, ADestroyThatWarnsCompletesWhateverRequestFails) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1}, ANIRA_LOG_WARNING);
    GateEngine hard_engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler hard(context,
                 anira_test::mono_stream_model(k_hard_block, 1),
                 candidates,
                 {},
                 hard_engine.engine());
    ASSERT_EQ(hard.prepare(hard_contract()), ANIRA_OK) << hard.m_err.message;
    GateEngine async_engine;
    async_engine.m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
    Handler async(context, buffer_model(), candidates, {}, async_engine.engine());
    ASSERT_EQ(async.prepare(async_contract()), ANIRA_OK) << async.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    ASSERT_EQ(anira_test::count_records(collector, "reserve all 1 realtime threads", "native"), 1U);
    for (uint64_t nth = 1;; ++nth) {
        SCOPED_TRACE(nth);
        anira_inference_thread* host = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(
            anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &host, &err),
            ANIRA_OK)
            << err.message;
        ASSERT_EQ(reserve->threads(), 2U);
        anira_test::t_probe.m_fail_in = nth;
        anira_inference_thread_destroy(host);
        const bool failed = anira_test::t_probe.m_fail_in == 0;
        anira_test::t_probe.m_fail_in = 0;
        ASSERT_EQ(reserve->threads(), 1U) << "the destroy failed";
        EXPECT_FALSE(collector.has("anira_inference_thread_destroy", "native"));
        if (!failed) {
            EXPECT_GT(nth, 1U) << "the destroy made no request: the Warning was not logged";
            break;
        }
    }
}
