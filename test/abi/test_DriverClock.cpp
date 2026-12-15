// What the driver thread reads of the clock (#267), in the executable test_clock, whose
// clock_gettime and gettimeofday count every call per thread (test/support/clock_probe.h).
// RealtimeSanitizer intercepts no clock function, so this is the proof where it is blind:
// inline's success path reads no clock across the run of realtime_run.h (every block shape, the
// six Hard entries and the four twins, resets, a variant switch and Static stores beside it);
// worker's reads none at a driver ratio of 0; and under a ratio above 0 a call that requests no
// Streamed output reads none, where one that requests a block reads the clock for its wait; a
// hybrid call (#260) that shares nothing and has nothing in flight reads none either. Only
// what the entries read counts: a meter around each call, which sees nothing of the test's own
// code. Each case first counts what a measuring prepare reads on the same thread, the control,
// and skips where the probe saw nothing (an interposition that did not take), never passing on
// a blind probe. Linux alone (test/CMakeLists.txt); elsewhere the inline path's proof is a stream
// chunk's timing flag (test_Execution.cpp, AnInlineStreamReadsNoClockAndWaitsForNothing).

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../support/clock_probe.h"
#include "float_face.h"
#include "handler_support.h"
#include "realtime_run.h"

namespace {

using anira_test::BlockShape;
using anira_test::clock_reads;
using anira_test::RunExecution;
using anira_test::RunHandler;

/// The clock reads the driver thread makes inside the entries of a drive.
struct ClockMeter {
    uint64_t m_entered = 0;
    uint64_t m_reads = 0;

    void enter() noexcept { m_entered = clock_reads(); }
    void leave() noexcept { m_reads += clock_reads() - m_entered; }
};

/// The control: the clock reads of the calling thread across a measuring prepare of `handler`
/// under `run` over the first block shape. The warm-up's deadlines and its timed pass read the
/// clock on the preparing thread, so a probe that sees the process's clock counts some.
uint64_t reads_of_a_measuring_prepare(RunHandler& handler, RunExecution run) {
    run.m_measured = true;
    const uint64_t before = clock_reads();
    EXPECT_EQ(handler.prepare(anira_test::run_contract(anira_test::block_shapes().front(), run)),
              ANIRA_OK)
        << handler.m_err.message;
    return clock_reads() - before;
}

/// The run of realtime_run.h under `run`, every shape prepared with the explicit budget and
/// driven with the bystanders beside it (the twins under inline alone): no call fails, and the
/// entries read no clock on the driver thread.
void expect_a_run_without_a_clock(RunHandler& handler, const RunExecution& run) {
    for (const BlockShape& shape : anira_test::block_shapes()) {
        SCOPED_TRACE(shape.m_name);
        ASSERT_EQ(handler.prepare(anira_test::run_contract(shape, run)), ANIRA_OK)
            << handler.m_err.message;
        const anira_test::Bystanders bystanders(handler.m_handler);
        ClockMeter meter;
        const anira_test::DriveTally tally =
            anira_test::drive(handler.m_handler,
                              shape,
                              run.m_execution == ANIRA_EXECUTION_INLINE,
                              &bystanders,
                              meter);
        EXPECT_EQ(tally.m_failed, 0U) << "the first failure: " << tally.m_first_failure;
        EXPECT_GT(tally.m_calls, 0U);
        EXPECT_EQ(meter.m_reads, 0U) << "clock reads inside " << tally.m_calls << " calls";
    }
}

}  // namespace

// Inline's success path reads no clock: realtime_run.h's run on a context without a pool.
TEST(DriverClock, AnInlineRunReadsNoClock) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(0);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    const RunExecution run{.m_execution = ANIRA_EXECUTION_INLINE};
    if (reads_of_a_measuring_prepare(handler, run) == 0) {
        GTEST_SKIP() << "the probe saw no clock read of a measuring prepare";
    }
    expect_a_run_without_a_clock(handler, run);
    EXPECT_GT(engine.m_calls.load(), 0);
}

// Worker's entries at a driver ratio of 0 never wait, so they read no clock either: the same run
// on a context with a pool.
TEST(DriverClock, AWorkerRunAtARatioOfZeroReadsNoClock) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    const RunExecution run{.m_execution = ANIRA_EXECUTION_WORKER, .m_driver_ratio = 0.0};
    if (reads_of_a_measuring_prepare(handler, run) == 0) {
        GTEST_SKIP() << "the probe saw no clock read of a measuring prepare";
    }
    expect_a_run_without_a_clock(handler, run);
}

// Under a driver ratio above 0 a worker's ordinary call that requests no Streamed output never
// waits (#263), so it reads no clock: a push, a multi push, and a multi form that carries the
// stream in and pops nothing, each followed by an ordinary pop of the block it pushed, which
// requests the stream and reads the clock for its wait (so the probe sees the entries); and the
// multi process of a sink model (a Streamed input, a Static output, nothing Streamed out).
TEST(DriverClock, AnOrdinaryCallWithoutAStreamedOutputReadsNoClock) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    const RunExecution run{.m_execution = ANIRA_EXECUTION_WORKER, .m_driver_ratio = 1.0};
    if (reads_of_a_measuring_prepare(handler, run) == 0) {
        GTEST_SKIP() << "the probe saw no clock read of a measuring prepare";
    }
    const std::vector<BlockShape> shapes = anira_test::block_shapes();
    const BlockShape& one_hop = shapes[1];
    ASSERT_EQ(handler.prepare(anira_test::run_contract(one_hop, run)), ANIRA_OK)
        << handler.m_err.message;
    std::vector<float> block(anira_test::k_block, 0.25F);
    std::vector<float> popped(anira_test::k_block);
    float peak = 0.0F;
    const std::array<float*, 1> in_planes{block.data()};
    const std::array<float*, 1> out_planes{popped.data()};
    const anira_tensor stream = anira_test::planar_f32(in_planes.data(), 1, block.size());
    const anira_tensor pop = anira_test::planar_f32(out_planes.data(), 1, popped.size());
    const anira_tensor empty = anira_test::empty_planar_f32(1);
    const anira_tensor peak_out = anira_test::whole_f32(&peak, {1});
    const std::array<anira_tensor, 3> inputs{stream, empty, empty};
    const std::array<anira_tensor, 3> no_stream_out{empty, peak_out, empty};
    std::array<size_t, 3> counts_out{};
    size_t delivered = 0;
    ClockMeter pushes;
    ClockMeter pops;
    size_t failed = 0;
    for (int round = 0; round < 16; ++round) {
        for (int form = 0; form < 3; ++form) {
            pushes.enter();
            const anira_status pushed =
                form == 0   ? anira_handler_push_data(handler.m_handler, &stream, 0)
                : form == 1 ? anira_handler_push_data_multi(handler.m_handler, inputs.data(), 3)
                            : anira_handler_process_multi(handler.m_handler,
                                                          inputs.data(),
                                                          3,
                                                          no_stream_out.data(),
                                                          3,
                                                          counts_out.data());
            pushes.leave();
            pops.enter();
            const anira_status popped_status =
                anira_handler_pop_data(handler.m_handler, &pop, 0, &delivered);
            pops.leave();
            failed += ANIRA_FAILED(pushed) ? 1U : 0U;
            failed += ANIRA_FAILED(popped_status) ? 1U : 0U;
        }
    }
    EXPECT_EQ(failed, 0U);
    EXPECT_EQ(pushes.m_reads, 0U) << "a call without a Streamed output read the clock";
    EXPECT_GT(pops.m_reads, 0U) << "a pop under the ratio reads the clock for its wait";

    anira::ModelConfig sink;
    sink.add_model(anira_test::k_realtime_engine_id);
    sink.input(anira_test::stream_tensor("in", 1, anira_test::k_block, anira_test::k_block));
    sink.output(anira_test::static_tensor("peak", {1}));
    anira::Pipeline sink_pipeline;
    anira_test::add_engine(sink_pipeline.native(), engine.engine());
    const anira::BackendId candidate{.struct_size = sizeof(anira_backend_id),
                                     .engine = ANIRA_ENGINE_CUSTOM,
                                     .provider = ANIRA_PROVIDER_CPU,
                                     .engine_id = anira_test::k_realtime_engine_id};
    sink_pipeline.add_inference(sink, {candidate});
    anira_handler* sink_handler = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_create(context.m_context, sink_pipeline.native(), &sink_handler, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(
        anira_handler_prepare(sink_handler, anira_test::run_contract(one_hop, run).native(), &err),
        ANIRA_OK)
        << err.message;
    ClockMeter sinks;
    for (int call = 0; call < 16; ++call) {
        size_t sunk = 0;
        sinks.enter();
        const anira_status status =
            anira_handler_process_multi(sink_handler, &stream, 1, &peak_out, 1, &sunk);
        sinks.leave();
        EXPECT_FALSE(ANIRA_FAILED(status)) << "call " << call;
    }
    EXPECT_EQ(sinks.m_reads, 0U) << "a sink's process read the clock";
    anira_handler_destroy(sink_handler);
}

// A hybrid call reads the clock only where a wait can come (#260): over a range up to two hops,
// calls of exactly one hop share nothing (no ticket) and leave nothing in flight, and read no
// clock, as inline's; calls of two hops share their second chunk with the inference threads and
// read the clock at their start (and in a wait, if one comes).
TEST(DriverClock, AHybridCallReadsTheClockOnlyWhereAWaitCanCome) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(3);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    RunHandler handler(context,
                       pipeline,
                       anira_test::k_realtime_engine_id,
                       counts,
                       /*with_state=*/false);
    const RunExecution run{.m_execution = ANIRA_EXECUTION_HYBRID};
    if (reads_of_a_measuring_prepare(handler, run) == 0) {
        GTEST_SKIP() << "the probe saw no clock read of a measuring prepare";
    }
    const BlockShape range{.m_name = "a range up to two hops",
                           .m_min = 1,
                           .m_max = 2 * anira_test::k_block,
                           .m_blocks = {anira_test::k_block}};
    ASSERT_EQ(handler.prepare(anira_test::run_contract(range, run)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    std::vector<float> block(2 * anira_test::k_block, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const auto call = [&](size_t samples, ClockMeter& meter) {
        const anira_tensor io = anira_test::planar_f32(planes.data(), 1, samples);
        size_t delivered = 0;
        meter.enter();
        const anira_status status =
            anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
        meter.leave();
        return status;
    };
    ClockMeter one_hop;
    for (int index = 0; index < 32; ++index) {
        EXPECT_FALSE(ANIRA_FAILED(call(anira_test::k_block, one_hop))) << index;
    }
    EXPECT_EQ(one_hop.m_reads, 0U) << "a call that shares nothing read the clock";
    ClockMeter two_hops;
    for (int index = 0; index < 8; ++index) {
        EXPECT_FALSE(ANIRA_FAILED(call(2 * anira_test::k_block, two_hops))) << index;
    }
    EXPECT_GE(two_hops.m_reads, 8U) << "a call that shares its chunks reads the clock at its start";
}
