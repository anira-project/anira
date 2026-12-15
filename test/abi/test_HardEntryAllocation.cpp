// What the Hard entries ask the allocator for on the driver thread (#267): nothing, under inline
// execution and under worker execution at a driver ratio above 0, whose entries wait. The run of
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

using anira_test::CountingMeter;
using anira_test::RunExecution;
using anira_test::RunHandler;

/// The calling thread's requests to operator new so far.
uint64_t allocation_requests() noexcept {
    return anira_test::t_probe.m_requests;
}

/// A meter of the driver thread's requests to operator new inside the entries.
CountingMeter allocation_meter() {
    return CountingMeter{.m_read = allocation_requests};
}

/// The run of realtime_run.h under `run` (drive_every_shape) on a handler of the run's pipeline:
/// the entries ask the allocator for nothing on the driver thread.
void expect_a_run_without_an_allocation(const anira_test::Context& context,
                                        const RunExecution& run) {
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    CountingMeter meter = allocation_meter();
    anira_test::drive_every_shape(handler, run, meter);
    EXPECT_EQ(meter.m_count, 0U) << "requests to operator new inside the entries";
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
