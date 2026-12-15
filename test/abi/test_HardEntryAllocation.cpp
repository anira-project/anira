// What the Hard entries ask the allocator for on the driver thread (#267): nothing, under inline
// execution, under worker execution at a driver ratio above 0, whose entries wait, and under
// hybrid execution (#260), whose calls hand tickets to the inference threads and wait. The run of
// realtime_run.h (every block shape, the six Hard entries, under inline the four twins too,
// resets, a variant switch and Static stores beside it) with a meter around each entry that
// counts the driver thread's requests to operator new. The allocator is the allocation suites'
// (test/support/allocation_probe.h, the executable test_allocation): it counts per thread, so
// what the bystanders, the inference threads and the test's own code allocate is not counted.
// The meter's own control: an engine that allocates in its process, forced inline, allocates
// inside the entries, and the meter counts it. RealtimeSanitizer sees malloc too, but only on its
// own leg; this check runs on every leg that builds test_allocation.

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <atomic>
#include <cstdint>
#include <new>
#include <vector>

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
/// the entries ask the allocator for nothing on the driver thread. A hybrid run takes the
/// pipeline without the State pair (a stateful model would resolve to inline).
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
    CountingMeter meter = allocation_meter();
    anira_test::drive_every_shape(handler, run, meter);
    EXPECT_EQ(meter.m_count, 0U) << "requests to operator new inside the entries";
    EXPECT_GT(engine.m_calls.load(), 0);
}

inline constexpr const char* k_allocating_engine_id = "org.anira.test.allocating";

/// A C engine that does not promise real-time safety and allocates (and frees) once in every
/// process, then passes through; it counts its calls. ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, for
/// run_model(). Forced inline it runs on the driver thread, outside RealtimeSanitizer's scope.
class AllocatingEngine {
public:
    AllocatingEngine() {
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.user_data = this;
        desc.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;
        desc.process = process_slot;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_custom_engine_create(k_allocating_engine_id, &desc, &m_engine, &err),
                  ANIRA_OK)
            << err.message;
    }
    ~AllocatingEngine() { anira_custom_engine_destroy(m_engine); }
    AllocatingEngine(const AllocatingEngine&) = delete;
    AllocatingEngine& operator=(const AllocatingEngine&) = delete;
    AllocatingEngine(AllocatingEngine&&) = delete;
    AllocatingEngine& operator=(AllocatingEngine&&) = delete;

    const anira_custom_engine* engine() const noexcept { return m_engine; }

    // What the callback counts through its user data: mutable, so that a const engine counts.
    mutable std::atomic<int> m_calls{0};

private:
    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        auto* volatile scratch = new (std::nothrow) int(1);
        delete scratch;
        static_cast<const AllocatingEngine*>(user_data)->m_calls.fetch_add(1);
        return anira_test::passthrough(*ctx);
    }

    anira_custom_engine* m_engine = nullptr;
};

}  // namespace

// The meter's control: an engine that allocates in its process, forced inline, runs inside the
// entries on the driver thread, so the meter counts at least one request per inference.
TEST(HardEntryAllocation, TheMeterCountsAnAllocationInsideAnEntry) {
    const anira_test::Context context(0);
    const AllocatingEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context, pipeline, k_allocating_engine_id, counts);
    const std::vector<anira_test::BlockShape> shapes = anira_test::block_shapes();
    const anira_test::BlockShape& one_hop = shapes[1];
    ASSERT_EQ(
        handler.prepare(anira_test::run_contract(one_hop, {.m_execution = ANIRA_EXECUTION_INLINE})),
        ANIRA_OK)
        << handler.m_err.message;
    CountingMeter meter = allocation_meter();
    const anira_test::DriveTally tally =
        anira_test::drive(handler.m_handler, one_hop, anira_test::Twins::Inline, nullptr, meter);
    EXPECT_EQ(tally.m_failed, 0U) << "the first failure: " << tally.m_first_failure;
    EXPECT_GT(engine.m_calls.load(), 0);
    EXPECT_GE(meter.m_count, static_cast<uint64_t>(engine.m_calls.load()))
        << "the engine's allocations inside the entries";
}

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
