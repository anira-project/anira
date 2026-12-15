// What the Hard entries ask the allocator for on the driver thread (#267): nothing, under inline
// execution, under worker execution at a driver ratio above 0, whose entries wait, and under
// hybrid execution (#260), whose calls hand tickets to the inference threads and wait. The run of
// realtime_run.h (every block shape, the six Hard entries, under inline the four twins too,
// resets, a variant switch and Static stores beside it) with a meter around each entry that
// counts the driver thread's requests to operator new. The allocator is the allocation suites'
// (test/support/allocation_probe.h, the executable test_allocation): it counts per thread, so
// what the bystanders, the inference threads and the test's own code allocate is not counted.
// RealtimeSanitizer sees malloc too, but only on its own leg; this check runs on every leg that
// builds test_allocation.

#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <cstdint>

#include "../support/allocation_probe.h"
#include "handler_support.h"
#include "realtime_run.h"

namespace {

using anira_test::RunExecution;
using anira_test::RunHandler;
using anira_test::t_probe;

/// The requests to operator new the driver thread makes inside the entries of a drive.
struct AllocationMeter {
    uint64_t m_entered = 0;
    uint64_t m_requests = 0;

    void enter() noexcept { m_entered = t_probe.m_requests; }
    void leave() noexcept { m_requests += t_probe.m_requests - m_entered; }
};

/// The run of realtime_run.h under `run` on a handler of the run's pipeline, every shape driven
/// with the bystanders beside it (the twins under inline alone): no call fails, and the entries
/// ask the allocator for nothing on the driver thread. A hybrid run takes the pipeline without the
/// State pair (a stateful model would resolve to inline).
void expect_a_run_without_an_allocation(const anira_test::Context& context,
                                        const RunExecution& run) {
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context,
                       pipeline,
                       anira_test::k_realtime_engine_id,
                       counts,
                       /*with_state=*/run.m_execution != ANIRA_EXECUTION_HYBRID);
    for (const anira_test::BlockShape& shape : anira_test::block_shapes()) {
        SCOPED_TRACE(shape.m_name);
        ASSERT_EQ(handler.prepare(anira_test::run_contract(shape, run)), ANIRA_OK)
            << handler.m_err.message;
        const anira_test::Bystanders bystanders(handler.m_handler);
        AllocationMeter meter;
        const anira_test::DriveTally tally =
            anira_test::drive(handler.m_handler,
                              shape,
                              run.m_execution == ANIRA_EXECUTION_INLINE,
                              &bystanders,
                              meter,
                              handler.m_slots);
        EXPECT_EQ(tally.m_failed, 0U) << "the first failure: " << tally.m_first_failure;
        EXPECT_GT(tally.m_calls, 0U);
        EXPECT_EQ(meter.m_requests, 0U) << "requests inside " << tally.m_calls << " calls";
    }
    EXPECT_GT(engine.m_calls.load(), 0);
}

}  // namespace

TEST(HardEntryAllocation, AnInlineRunAllocatesNothing) {
    const anira_test::Context context(0);
    expect_a_run_without_an_allocation(context, {.m_execution = ANIRA_EXECUTION_INLINE});
}

// Under either driver_wait: the chunk's semaphore, or the backoff's polls and sleeps.
TEST(HardEntryAllocation, AWorkerRunUnderARatioAllocatesNothing) {
    const anira_test::Context context(2);
    for (const anira_wait_strategy wait : {ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "driver_wait blocking" : "driver_wait spin");
        expect_a_run_without_an_allocation(
            context,
            {.m_execution = ANIRA_EXECUTION_WORKER, .m_driver_ratio = 0.5, .m_driver_wait = wait});
    }
}

// Hybrid (#260): the tickets of a call of several hops, the driver thread's own share, and its
// wait for the inference threads' chunks, under either driver_wait.
TEST(HardEntryAllocation, AHybridRunAllocatesNothing) {
    const anira_test::Context context(3);
    for (const anira_wait_strategy wait : {ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "driver_wait blocking" : "driver_wait spin");
        expect_a_run_without_an_allocation(
            context,
            {.m_execution = ANIRA_EXECUTION_HYBRID, .m_driver_wait = wait});
    }
}
