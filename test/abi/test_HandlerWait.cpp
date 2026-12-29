// anira/abi/handler.h: the _wait twins over a generator engine on the custom row, and the
// ordinary entries' wait under a driver_ratio above 0. The ordinary entry under driver_ratio 1
// reproduces the 2.x blocking_ratio deadline (#264: where the alpha's twins took
// ANIRA_WAIT_CONTRACT), ANIRA_WAIT_FOREVER makes the generator deterministic, an explicit timeout
// is a miss and not a refusal, and a twin without an active inference thread refuses with
// ANIRA_ERROR_INVALID_STATE after running its nonblocking stem. The twins are not
// ANIRA_NONBLOCKING, and the ordinary entries' wait runs outside RealtimeSanitizer's scope: these
// cases run under RTSan. The block rule (a finite timeout waits for its block alone) has its own
// cases at the end.
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <ratio>
#include <thread>
#include <utility>
#include <vector>

#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::Context;
using anira_test::DestroyFirst;
using anira_test::explicit_contract;
using anira_test::generator_model;
using anira_test::Handler;
using anira_test::k_rate;
using anira_test::RecordCollector;
using anira_test::SleepingParamFillEngine;

constexpr size_t k_hop = 2048;
/// Which entry a helper calls: the ordinary one, or its _wait twin with a timeout.
struct Entry {
    bool m_twin = false;
    double m_timeout_ms = 0.0;
};
/// The ordinary entry (it waits by the contract's driver_ratio, never by a timeout).
constexpr Entry k_ordinary{};
/// The _wait twin with `timeout_ms`.
constexpr Entry twin(double timeout_ms) {
    return {.m_twin = true, .m_timeout_ms = timeout_ms};
}
constexpr int k_thread_timeout_s = 30;

/// The NONE entry alone: the custom row is the generator's only plan.
std::vector<anira_backend_id> none_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = anira_test::k_custom}};
}

/// One pull through anira_handler_process_multi, or its twin anira_handler_process_multi_wait,
/// over planar float32 tensors: the parameter travels with the multi form ([1, 4], a Static
/// slot), the stream comes back in `out`.
struct Pull {
    anira_status m_status = ANIRA_OK;
    size_t m_received = 0;   ///< the samples of a delivered block (ANIRA_OK), else 0
    size_t m_delivered = 0;  ///< what the entry wrote into `delivered`, whatever the status
    std::chrono::milliseconds m_elapsed{0};
};

Pull pull(anira_handler* handler, float param, std::vector<float>& out, Entry entry) {
    const size_t n = out.size();
    const std::array<float, 4> params{param, 0.0F, 0.0F, 0.0F};
    std::ranges::fill(out, -1.0F);
    const std::array<float*, 1> out_ch{out.data()};
    // The Static input of a multi form is the whole tensor in the spec's shape, [1, 4].
    const anira_tensor in = anira_test::whole_f32(params.data(), {1, 4});
    const anira_tensor outs = anira_test::planar_f32(out_ch.data(), 1, n);
    std::array<size_t, 1> delivered{7};
    Pull result;
    const auto start = std::chrono::steady_clock::now();
    result.m_status =
        entry.m_twin ? anira_handler_process_multi_wait(handler,
                                                        &in,
                                                        1,
                                                        &outs,
                                                        1,
                                                        delivered.data(),
                                                        entry.m_timeout_ms)
                     : anira_handler_process_multi(handler, &in, 1, &outs, 1, delivered.data());
    result.m_elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    result.m_delivered = delivered[0];
    // `delivered` is a pure out parameter, written on every return: the request is shape[1]
    // of the tensor, which no call writes, so a miss costs the caller nothing to refill.
    if (result.m_status == ANIRA_MISSED) { EXPECT_EQ(delivered[0], 0U) << "a miss delivers 0"; }
    EXPECT_EQ(outs.shape[1], static_cast<int64_t>(n)) << "the descriptor is never written";
    result.m_received = result.m_status == ANIRA_OK ? delivered[0] : 0;
    return result;
}

/// The port of test_OneSidedStreaming's drive_blocking_generator: a generator with
/// driver_ratio 1 pulled through the ordinary multi entry (which waits by the ratio, where the
/// alpha's twin took ANIRA_WAIT_CONTRACT) for `blocks` host blocks by an engine that sleeps
/// `sleep_us` per inference (`first_sleep_us` for its very first one). A starved pull is
/// tolerated as long as the entry demonstrably waited for the reference stream's deadline; the
/// block is then pulled again with its full demand. The delivered samples are checked against
/// the parameter range the starvation lag allows.
void drive_ratio_wait(int first_sleep_us,
                      int sleep_us,
                      size_t host_block,
                      size_t blocks,
                      int& starved) {
    const Context context;
    const std::vector<anira_backend_id> none = none_only();
    SleepingParamFillEngine generator;
    generator.m_first_sleep_us = first_sleep_us;
    generator.m_sleep_us = sleep_us;
    Handler handler(context, generator_model(), none, {}, generator.engine());
    const DestroyFirst destroy_first(handler, &generator);
    ASSERT_EQ(handler.prepare(explicit_contract(static_cast<uint32_t>(host_block),
                                                k_rate,
                                                ANIRA_MISS_ZEROS,
                                                /*driver_ratio=*/1.0,
                                                10.0)),
              ANIRA_OK)
        << handler.m_err.message;
    anira_handler* h = handler.m_handler;
    const size_t latency = anira_handler_get_latency(h, 0);

    const size_t n = host_block;
    const long long deadline_us = static_cast<long long>(n) * 1000000LL / 48000LL;
    std::vector<float> submitted;  // the parameter captured by each hop, in submission order
    size_t demand = 0;             // samples requested so far, starved requests included
    size_t starved_samples = 0;    // upper bound of the output's lag behind the demand
    const auto param_at = [&](size_t position) -> float {
        if (position < latency) { return 0.0F; }
        const size_t hop = (position - latency) / k_hop;
        return hop < submitted.size() ? submitted[hop] : submitted.back();
    };

    starved = 0;
    for (size_t block = 0; block < blocks; ++block) {
        const float param = 1.0F + static_cast<float>(block);
        std::vector<float> out(n, -1.0F);
        size_t received = 0;
        for (int attempt = 0; attempt < 5 && received != n; ++attempt) {
            // Every call is a pull, a starved one included: one hop per k_hop demanded
            // samples, capturing the parameter current at that pull.
            while ((submitted.size() + 1) * k_hop <= demand + n) { submitted.push_back(param); }
            const Pull result = pull(h, param, out, k_ordinary);
            received = result.m_received;
            if (received == n) {
                ASSERT_EQ(result.m_status, ANIRA_OK) << "block " << block;
                break;
            }
            ASSERT_EQ(result.m_status, ANIRA_MISSED) << "block " << block << ": a starved pull";
            ASSERT_EQ(received, 0U) << "block " << block << ": a pop is all-or-nothing";
            const long long elapsed_us =
                std::chrono::duration_cast<std::chrono::microseconds>(result.m_elapsed).count();
            ASSERT_GE(elapsed_us, deadline_us / 2)
                << "block " << block << ": the pull gave up after " << elapsed_us
                << " us -- a deadline not derived from the reference stream";
            ++starved;
            starved_samples += n;
            demand += n;
        }
        ASSERT_EQ(received, n) << "block " << block << ": starved on five attempts in a row";
        for (size_t s = 0; s < n; ++s) {
            const size_t position = demand + s;
            const float high = param_at(position);
            const float low = param_at(position - std::min(starved_samples, position));
            ASSERT_GE(out[s], low) << "block " << block << ", sample " << s;
            ASSERT_LE(out[s], high) << "block " << block << ", sample " << s;
        }
        demand += n;
        EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK) << "a miss is not a refusal";
    }
}

class AbiHandlerWaitRatio : public ::testing::TestWithParam<double> {};

}  // namespace

TEST(AbiHandlerWait, TheRatioReproducesTheBlockingRatioDeadline) {
    // The engine sleeps 1 ms per inference: far shorter than the 85 ms deadline of a
    // 4096-sample block, so every pull is expected to succeed; a loaded runner may still
    // starve one, which drive_ratio_wait tolerates.
    int starved = 0;
    drive_ratio_wait(/*first_sleep_us=*/0,
                     /*sleep_us=*/1000,
                     /*host_block=*/4096,
                     /*blocks=*/20,
                     starved);
    RecordProperty("starved_pops", starved);
}

TEST(AbiHandlerWait, AStarvedRatioWaitIsRetriedWithFullDemand) {
    // The first inference stalls for 500 ms against a 341 ms deadline (a 16384-sample
    // block): the first pull starves whatever the runner does, and the retry pulls the block
    // again with its full demand.
    int starved = 0;
    drive_ratio_wait(/*first_sleep_us=*/500000,
                     /*sleep_us=*/1000,
                     /*host_block=*/16384,
                     /*blocks=*/3,
                     starved);
    EXPECT_GT(starved, 0) << "a 500 ms stall must starve the first pull of a 341 ms deadline";
    RecordProperty("starved_pops", starved);
}

TEST_P(AbiHandlerWaitRatio, ForeverIsTheDeterministicGenerator) {
    const Context context;
    const std::vector<anira_backend_id> none = none_only();
    SleepingParamFillEngine generator;
    generator.m_first_sleep_us = 50000;
    generator.m_sleep_us = 5000;
    Handler handler(context, generator_model(), none, {}, generator.engine());
    const DestroyFirst destroy_first(handler, &generator);
    ASSERT_EQ(handler.prepare(explicit_contract(k_hop, k_rate, ANIRA_MISS_ZEROS, GetParam(), 10.0)),
              ANIRA_OK)
        << handler.m_err.message;
    anira_handler* h = handler.m_handler;
    const size_t latency = anira_handler_get_latency(h, 0);

    const auto start = std::chrono::steady_clock::now();
    std::vector<float> out(k_hop);
    size_t position = 0;
    for (size_t block = 0; block < 10; ++block) {
        const Pull result =
            pull(h, 1.0F + static_cast<float>(block), out, twin(ANIRA_WAIT_FOREVER));
        ASSERT_EQ(result.m_status, ANIRA_OK) << "block " << block;
        ASSERT_EQ(result.m_received, k_hop) << "block " << block << ": never a miss";
        for (size_t s = 0; s < k_hop; ++s, ++position) {
            const size_t hop = position < latency ? 0 : (position - latency) / k_hop;
            const float expected = position < latency ? 0.0F : 1.0F + static_cast<float>(hop);
            ASSERT_EQ(out[s], expected) << "block " << block << ", sample " << s;
        }
    }
    EXPECT_EQ(generator.m_calls.load(), 10);
    EXPECT_GE(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(50));
    EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
}

// The tensor twins on the generator: the four parameters as a [1, 4] tensor, the stream as
// [1, k_hop]. A deadline is a miss (ANIRA_MISSED, delivered 0), ANIRA_WAIT_FOREVER delivers,
// and delivered is written on every return.
TEST(AbiHandlerWait, TheTensorTwinsMissAtTheDeadlineAndDeliverWithoutLimit) {
    const Context context;
    const std::vector<anira_backend_id> none = none_only();
    std::vector<float> out(k_hop, -1.0F);
    std::array<float, 4> params{1.0F, 0.0F, 0.0F, 0.0F};
    const std::array<int64_t, 2> param_shape{1, 4};
    const std::array<int64_t, 2> out_shape{1, static_cast<int64_t>(k_hop)};
    anira_tensor param_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&param_tensor, params.data(), ANIRA_DTYPE_F32, 2, param_shape.data());
    anira_tensor_init_host(&out_tensor, out.data(), ANIRA_DTYPE_F32, 2, out_shape.data());

    SleepingParamFillEngine generator;
    generator.m_first_sleep_us = 1000000;
    generator.m_sleep_us = 1000000;
    Handler handler(context, generator_model(), none, {}, generator.engine());
    const DestroyFirst destroy_first(handler, &generator);
    ASSERT_EQ(handler.prepare(explicit_contract(k_hop, k_rate, ANIRA_MISS_ZEROS, 0.0, 10.0)),
              ANIRA_OK)
        << handler.m_err.message;
    anira_handler* h = handler.m_handler;
    // Every inference stalls for 1 s, far beyond the 20 ms deadlines and the 500 ms bounds.

    // The first pull delivers the priming zeros; the second finds the ring starved.
    size_t delivered = 7;
    EXPECT_EQ(
        anira_handler_process_multi_wait(h, &param_tensor, 1, &out_tensor, 1, &delivered, 20.0),
        ANIRA_OK);
    EXPECT_EQ(delivered, k_hop);
    delivered = 7;
    auto start = std::chrono::steady_clock::now();
    EXPECT_EQ(
        anira_handler_process_multi_wait(h, &param_tensor, 1, &out_tensor, 1, &delivered, 20.0),
        ANIRA_MISSED)
        << "a miss, not a refusal";
    auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(delivered, 0U);
    EXPECT_GE(elapsed, std::chrono::milliseconds(20));
    EXPECT_LT(elapsed, std::chrono::milliseconds(500)) << "the deadline, not the stall";
    EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
    // A generator's single forms: input 0 is Static, so the parameter goes through
    // anira_handler_set_static_input and the pull is the pop twin.
    delivered = 7;
    EXPECT_EQ(anira_handler_set_static_input(h, 0, &param_tensor), ANIRA_OK);
    EXPECT_EQ(anira_handler_pop_data_wait(h, &out_tensor, 0, &delivered, ANIRA_WAIT_FOREVER),
              ANIRA_OK);
    EXPECT_EQ(delivered, k_hop);

    // The pop twins from a re-seeded stream: the priming block, then the stalled one.
    anira_handler_reset(h);
    delivered = 7;
    EXPECT_EQ(anira_handler_pop_data_wait(h, &out_tensor, 0, &delivered, 20.0), ANIRA_OK);
    EXPECT_EQ(delivered, k_hop);
    delivered = 7;
    start = std::chrono::steady_clock::now();
    EXPECT_EQ(anira_handler_pop_data_multi_wait(h, &out_tensor, 1, &delivered, 20.0), ANIRA_MISSED);
    elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_EQ(delivered, 0U);
    EXPECT_GE(elapsed, std::chrono::milliseconds(20));
    EXPECT_LT(elapsed, std::chrono::milliseconds(500));
    delivered = 7;
    EXPECT_EQ(anira_handler_pop_data_wait(h, &out_tensor, 0, &delivered, ANIRA_WAIT_FOREVER),
              ANIRA_OK);
    EXPECT_EQ(delivered, k_hop);
    EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
}

TEST(AbiHandlerWait, AnExplicitTimeoutIsAMissNotARefusal) {
    const Context context;
    const std::vector<anira_backend_id> none = none_only();
    std::vector<float> out(k_hop);
    {
        SleepingParamFillEngine generator;
        generator.m_first_sleep_us = 1000000;
        generator.m_sleep_us = 1000000;
        Handler handler(context, generator_model(), none, {}, generator.engine());
        const DestroyFirst destroy_first(handler, &generator);
        ASSERT_EQ(handler.prepare(explicit_contract(k_hop, k_rate, ANIRA_MISS_ZEROS, 0.0, 10.0)),
                  ANIRA_OK)
            << handler.m_err.message;
        anira_handler* h = handler.m_handler;
        // Every inference stalls for 1 s: far beyond the deadlines and the 500 ms bounds
        // below, so a loaded runner cannot let an inference land inside a wait that is
        // expected to miss.

        // The first pull delivers the priming zeros; the second finds the ring starved.
        const Pull first = pull(h, 1.0F, out, twin(20.0));
        EXPECT_EQ(first.m_status, ANIRA_OK);
        EXPECT_EQ(first.m_received, k_hop);
        const Pull second = pull(h, 2.0F, out, twin(20.0));
        EXPECT_EQ(second.m_status, ANIRA_MISSED) << "a miss, not a refusal";
        EXPECT_TRUE(ANIRA_SUCCEEDED(second.m_status));
        EXPECT_EQ(second.m_received, 0U);
        EXPECT_GE(second.m_elapsed, std::chrono::milliseconds(20));
        EXPECT_LT(second.m_elapsed, std::chrono::milliseconds(500))
            << "the deadline, not the stall";
        EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
        const Pull forever = pull(h, 3.0F, out, twin(ANIRA_WAIT_FOREVER));
        EXPECT_EQ(forever.m_status, ANIRA_OK);
        EXPECT_EQ(forever.m_received, k_hop);

        // The pop twin with an explicit timeout, from a re-seeded stream: the priming block,
        // then the stalled one.
        anira_handler_reset(h);
        const std::array<float*, 1> out_ch{out.data()};
        const anira_tensor popped = anira_test::planar_f32(out_ch.data(), 1, k_hop);
        size_t delivered = 0;
        EXPECT_EQ(anira_handler_pop_data_wait(h, &popped, 0, &delivered, 20.0), ANIRA_OK);
        EXPECT_EQ(delivered, k_hop);
        const auto start = std::chrono::steady_clock::now();
        EXPECT_EQ(anira_handler_pop_data_wait(h, &popped, 0, &delivered, 20.0), ANIRA_MISSED);
        EXPECT_EQ(delivered, 0U);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start);
        EXPECT_GE(elapsed, std::chrono::milliseconds(20));
        EXPECT_LT(elapsed, std::chrono::milliseconds(500)) << "the deadline, not the stall";
        EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);

        // A timeout at or above 1e12 ms is without limit: the pull delivers, never early.
        const Pull huge = pull(h, 4.0F, out, twin(1e13));
        EXPECT_EQ(huge.m_status, ANIRA_OK);
        EXPECT_EQ(huge.m_received, k_hop);
        EXPECT_GE(huge.m_elapsed, std::chrono::milliseconds(100)) << "it waited for the stall";
    }
    {
        // The ordinary pop of a generator under driver_ratio 1 waits driver_ratio x its own block
        // (the request on the anchored output) / host_rate, where the alpha's pop twin took
        // ANIRA_WAIT_CONTRACT: about the block's duration on a stalled block.
        SleepingParamFillEngine generator;
        generator.m_first_sleep_us = 1000000;
        generator.m_sleep_us = 1000000;
        Handler handler(context, generator_model(), none, {}, generator.engine());
        const DestroyFirst destroy_first(handler, &generator);
        ASSERT_EQ(handler.prepare(explicit_contract(k_hop, k_rate, ANIRA_MISS_ZEROS, 1.0, 10.0)),
                  ANIRA_OK)
            << handler.m_err.message;
        anira_handler* h = handler.m_handler;
        const std::array<float*, 1> out_ch{out.data()};
        const anira_tensor popped = anira_test::planar_f32(out_ch.data(), 1, k_hop);
        size_t delivered = 0;
        if (anira_handler_get_latency(h, 0) > 0) {
            EXPECT_EQ(anira_handler_pop_data(h, &popped, 0, &delivered), ANIRA_OK)
                << "the priming block";
            EXPECT_EQ(delivered, k_hop) << "the priming block";
        }
        const auto start = std::chrono::steady_clock::now();
        EXPECT_EQ(anira_handler_pop_data(h, &popped, 0, &delivered), ANIRA_MISSED);
        EXPECT_EQ(delivered, 0U);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start);
        EXPECT_GE(elapsed, std::chrono::milliseconds(21)) << "2048 / 48000 s";
        EXPECT_LT(elapsed, std::chrono::milliseconds(500)) << "the deadline, not the stall";
        EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
    }
}

TEST_P(AbiHandlerWaitRatio, InvalidStateWithoutAnActiveThread) {
    const Context context(0);
    EXPECT_EQ(anira_num_realtime_threads(), 0U);
    const std::vector<anira_backend_id> none = none_only();
    SleepingParamFillEngine generator;
    Handler handler(context, generator_model(), none, {}, generator.engine());
    const DestroyFirst destroy_first(handler, &generator);
    ASSERT_EQ(handler.prepare(explicit_contract(k_hop, k_rate, ANIRA_MISS_ZEROS, GetParam(), 10.0)),
              ANIRA_OK)
        << handler.m_err.message;
    anira_handler* h = handler.m_handler;
    anira_drain_log();
    RecordCollector collector;
    std::vector<float> out(k_hop);
    // Under driver_ratio 1 the latency model counts on the host's wait: no priming block.
    const size_t priming = anira_handler_get_latency(h, 0) > 0 ? k_hop : 0;

    // Both primitives refuse at once; the stem ran first: the priming block on the first
    // call, a miss on the second.
    const Pull first = pull(h, 1.0F, out, twin(ANIRA_WAIT_FOREVER));
    EXPECT_EQ(first.m_status, ANIRA_ERROR_INVALID_STATE);
    EXPECT_LT(first.m_elapsed, std::chrono::milliseconds(500)) << "refused, not waited for";
    EXPECT_EQ(anira_handler_rt_error(h), ANIRA_ERROR_INVALID_STATE);
    // On this refusal, and on this one only, `delivered` holds what the nonblocking stem
    // delivered: on a fresh stream the priming block, or a miss where the latency model
    // counts on the host's wait and primes nothing.
    EXPECT_EQ(first.m_delivered, priming) << "the stem's count";
    // A later stem delivers a miss, or, once the pulls have claimed every inference struct the
    // session has, the hop of zeros an exhausted pool delivers (Core::new_data_submitted);
    // which of the two depends on the struct count driver_ratio selects.
    const auto expect_stem_count = [&](size_t delivered, const char* what) {
        EXPECT_TRUE(delivered == 0 || delivered == k_hop) << what << ": " << delivered;
        if (delivered == k_hop) { anira_test::expect_all(out, 0.0F, what); }
    };
    const Pull second = pull(h, 2.0F, out, twin(ANIRA_WAIT_FOREVER));
    EXPECT_EQ(second.m_status, ANIRA_ERROR_INVALID_STATE);
    expect_stem_count(second.m_delivered, "the multi twin's second stem");
    // The single-tensor pop twin refuses the same way, and its count is the stem's too. (A
    // generator has no single process form: its input slot 0 is Static, whose single form is
    // anira_handler_set_static_input.)
    const std::array<float*, 1> out_ch{out.data()};
    const anira_tensor io = anira_test::planar_f32(out_ch.data(), 1, k_hop);
    size_t delivered = 7;
    EXPECT_EQ(anira_handler_pop_data_wait(h, &io, 0, &delivered, 20.0), ANIRA_ERROR_INVALID_STATE);
    expect_stem_count(delivered, "the pop twin's stem");
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "anira_handler_process_multi_wait: invalid state",
                                        "rt"),
              1U);
    EXPECT_EQ(anira_test::count_records(collector, "invalid state", "rt"), 1U)
        << "the kind is latched: the later refusals are suppressed";
#endif

    // A user-driven thread on the same context: the queued inferences complete and the
    // catch-up discard realigns the stream.
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(
        anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &thread, &err),
        ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(k_thread_timeout_s);
    // The twins read the count of threads inside run_loop, which the started thread enters
    // asynchronously: poll that count, not only the flag.
    while ((anira_inference_thread_is_running(thread) == 0U ||
            anira::scheduler::InferenceThread::get_num_loop_active() == 0) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_NE(anira_inference_thread_is_running(thread), 0U);
    ASSERT_GT(anira::scheduler::InferenceThread::get_num_loop_active(), 0U);
    const Pull served = pull(h, 3.0F, out, twin(ANIRA_WAIT_FOREVER));
    EXPECT_EQ(served.m_status, ANIRA_OK);
    EXPECT_EQ(served.m_received, k_hop);
    anira_inference_thread_stop(thread);
    anira_inference_thread_destroy(thread);
}

INSTANTIATE_TEST_SUITE_P(WaitRatio, AbiHandlerWaitRatio, ::testing::Values(0.0, 1.0));

// ---- the block rule (#263) -------------------------------------------------------------------
// A wait with a deadline waits until the call's block is deliverable, at most to the deadline;
// a wait without one (ANIRA_WAIT_FOREVER) collects every chunk in flight; an ordinary call waits
// by the same rule under the driver ratio (#264, its own cases in test_DriverRatio.cpp), and a call
// that requests no Streamed output waits only in a _wait twin, for the chunks it formed. Counts and
// orders: a gate engine holds the chunks, the semaphore's call counts (anira::Semaphore::waits) say
// whether a call slept, and a chunk that must be waited for is released by a thread of its own once
// the driver thread sleeps on it. Every case runs under a driver ratio, so a wait sleeps on the
// chunk's semaphore and registers as its waiter.

namespace {

using anira_test::GateEngine;
using anira_test::ramp;
using Clock = std::chrono::steady_clock;

constexpr size_t k_block = anira_test::k_block;
/// A driver ratio and an explicit budget that put the latency at one block of one hop: the
/// inference takes 0.75 of the block's period, the driver thread may wait 0.5 of it.
constexpr double k_ratio = 0.5;
constexpr double k_budget_ms = 8.0;
/// A timeout a passing run never reaches.
constexpr double k_long_ms = 1000.0 * anira_test::k_wait_s;

/// The semaphore waits of every struct of the session so far (anira::Semaphore::waits).
uint32_t semaphore_waits(const anira::SessionElement& session) {
    uint32_t waits = 0;
    for (const auto& chunk : session.m_struct_pool) {
        waits += chunk->m_completion.semaphore().waits();
    }
    return waits;
}

/// Waits until every chunk the session formed is done; false after k_wait_s.
bool settle(const anira::SessionElement& session) {
    const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!std::ranges::all_of(session.m_struct_pool, [](const auto& chunk) {
        return chunk->m_free.load() || chunk->m_completion.done();
    })) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// Runs `release` from a thread of its own once the driver thread registered as the waiter of
/// a chunk of the session (the WAITER bit of its completion word): the call's wait began before
/// the chunk it waits for could complete. After k_wait_s it runs it anyway. The gate form opens a
/// GateEngine's gate.
class OpenOnWaiter {
public:
    OpenOnWaiter(const anira::SessionElement& session, std::function<void()> release)
        : m_release(std::move(release)), m_thread([this, &session] {
            const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (Clock::now() < deadline) {
                for (const auto& chunk : session.m_struct_pool) {
                    if (chunk->m_completion.has_waiter()) {
                        m_saw_waiter.store(true);
                        m_release();
                        return;
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            m_release();
        }) {}
    OpenOnWaiter(GateEngine& gate, const anira::SessionElement& session)
        : OpenOnWaiter(session, [&gate] { gate.m_open.store(true); }) {}
    ~OpenOnWaiter() { join(); }
    OpenOnWaiter(const OpenOnWaiter&) = delete;
    OpenOnWaiter& operator=(const OpenOnWaiter&) = delete;
    OpenOnWaiter(OpenOnWaiter&&) = delete;
    OpenOnWaiter& operator=(OpenOnWaiter&&) = delete;

    /// Whether the release ran for a waiter (joins the thread).
    bool saw_waiter() {
        join();
        return m_saw_waiter.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_saw_waiter{false};
    std::function<void()> m_release;
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// One process call over a mono block: the ordinary entry or its twin.
struct Block {
    anira_status m_status = ANIRA_OK;
    size_t m_delivered = 0;
    std::vector<float> m_out;
};

Block process(anira_handler* handler, const std::vector<float>& in, Entry entry) {
    Block result;
    result.m_out.assign(in.size(), -1.0F);
    const std::array<const float*, 1> in_planes{in.data()};
    const std::array<float*, 1> out_planes{result.m_out.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, in.size());
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, in.size());
    result.m_status =
        entry.m_twin
            ? anira_handler_process_wait(handler,
                                         &in_tensor,
                                         0,
                                         &out_tensor,
                                         0,
                                         &result.m_delivered,
                                         entry.m_timeout_ms)
            : anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &result.m_delivered);
    return result;
}

/// The mono stream on a gate engine, prepared under `hard` (one host block of a hop under the
/// driver ratio unless the case says otherwise).
struct BlockRig {
    explicit BlockRig(
        const anira::ModelConfig& model,
        const anira::ContractHandle& contract = anira_test::explicit_contract(k_block,
                                                                              anira_test::k_rate,
                                                                              ANIRA_MISS_ZEROS,
                                                                              k_ratio,
                                                                              k_budget_ms))
        : m_handler(m_context, model, none_only(), {}, m_gate.engine()) {
        EXPECT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    anira_handler* h() const { return m_handler.m_handler; }

    anira_test::Context m_context;
    GateEngine m_gate;
    anira_test::Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<anira::SessionElement> m_session;
};

/// A sink: one Streamed input of a hop, one Static output of the same 512 elements, which the
/// pass-through fills with the chunk's input.
anira::ModelConfig sink_model() {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    model.output(anira_test::static_tensor("level", {1, static_cast<int64_t>(k_block)}));
    return model;
}

}  // namespace

// A collection that does not wait reads the completion words alone: whatever the ordinary
// entries collect, under a driver ratio too (each call's block is done before the call, so none
// waits), and across a reset whose stale chunks a later call reclaims, no semaphore is called
// (#249's yield came from the semaphore the collection polled).
TEST(AbiHandlerBlockRule, ANonWaitingCollectionCallsNoSemaphore) {
    BlockRig rig(anira_test::mono_stream_model());
    ASSERT_NE(rig.m_session, nullptr);
    for (size_t block = 0; block < 32; ++block) {
        const Block result = process(rig.h(), ramp(block + 1), k_ordinary);
        ASSERT_FALSE(ANIRA_FAILED(result.m_status)) << "block " << block;
        ASSERT_TRUE(settle(*rig.m_session));
        static_cast<void>(anira_test::available(rig.h()));  // its collection too
    }
    // A reset with a chunk in flight: the next calls reclaim its struct by its word.
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(process(rig.h(), ramp(40), k_ordinary).m_status));
    anira_handler_reset(rig.h());
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(settle(*rig.m_session));
    for (size_t block = 0; block < 4; ++block) {
        ASSERT_FALSE(ANIRA_FAILED(process(rig.h(), ramp(41 + block), k_ordinary).m_status));
        ASSERT_TRUE(settle(*rig.m_session));
    }
    EXPECT_EQ(semaphore_waits(*rig.m_session), 0U);
    for (const auto& chunk : rig.m_session->m_struct_pool) {
        EXPECT_EQ(chunk->m_completion.semaphore().releases(), 0U) << "nobody registered";
    }
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

namespace {

/// The pass-through behind a gate per chunk: it holds every inference whose Static input (input
/// 1, element 0) lies in [m_hold_from, m_hold_below) until the range moves off it; a
/// m_hold_from of infinity holds none.
class ParamGateEngine : public GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        const float* param = ctx.num_inputs > 1 ? anira_tensor_data_f32(&ctx.inputs[1]) : nullptr;
        const float value = param != nullptr ? param[0] : 0.0F;
        while (value >= m_hold_from.load() && value < m_hold_below.load()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        const anira_status status = anira_test::passthrough(ctx);
        m_calls.fetch_add(1);
        return status;
    }

    std::atomic<float> m_hold_from{std::numeric_limits<float>::infinity()};
    std::atomic<float> m_hold_below{std::numeric_limits<float>::infinity()};
};

/// The mono stream beside a Static parameter in and a Static level out, of four elements each:
/// the pass-through copies the stream and the parameter, so a chunk's Static output is the
/// parameter of the call that formed it.
anira::ModelConfig stream_with_static_model() {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    model.input(anira_test::static_tensor("param", {1, 4}));
    model.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    model.output(anira_test::static_tensor("level", {1, 4}));
    return model;
}

/// stream_with_static_model() on a ParamGateEngine under the one-block contract.
struct ParamRig {
    ParamRig()
        : m_handler(m_context, stream_with_static_model(), none_only(), {}, m_gate.engine()) {
        EXPECT_EQ(m_handler.prepare(anira_test::explicit_contract(k_block,
                                                                  anira_test::k_rate,
                                                                  ANIRA_MISS_ZEROS,
                                                                  k_ratio,
                                                                  k_budget_ms)),
                  ANIRA_OK)
            << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    /// One process_multi_wait call: the stream block `in`, the parameter `param`; what the call
    /// delivered on the stream and the Static level it returned.
    struct Call {
        anira_status m_status = ANIRA_OK;
        size_t m_delivered = 0;
        std::vector<float> m_out;
        float m_level = -1.0F;
    };
    Call call(const std::vector<float>& in, float param, double timeout_ms) const {
        Call result;
        result.m_out.assign(in.size(), -1.0F);
        std::array<float, 4> params{param, 0.0F, 0.0F, 0.0F};
        std::array<float, 4> level{-1.0F, -1.0F, -1.0F, -1.0F};
        const std::array<const float*, 1> in_planes{in.data()};
        const std::array<float*, 1> out_planes{result.m_out.data()};
        const std::array<anira_tensor, 2> inputs{
            anira_test::planar_f32(in_planes.data(), 1, in.size()),
            anira_test::whole_f32(params.data(), {1, 4})};
        const std::array<anira_tensor, 2> outputs{
            anira_test::planar_f32(out_planes.data(), 1, in.size()),
            anira_test::whole_f32(level.data(), {1, 4})};
        std::array<size_t, 2> delivered{7, 7};
        result.m_status = anira_handler_process_multi_wait(m_handler.m_handler,
                                                           inputs.data(),
                                                           2,
                                                           outputs.data(),
                                                           2,
                                                           delivered.data(),
                                                           timeout_ms);
        result.m_delivered = delivered[0];
        result.m_level = level[0];
        return result;
    }

    anira_handler* h() const { return m_handler.m_handler; }

    anira_test::Context m_context;
    ParamGateEngine m_gate;
    anira_test::Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<anira::SessionElement> m_session;
    /// Releases every held chunk ahead of the handler's destroy (declared last: destroyed first).
    struct ReleaseHolds {
        ParamGateEngine& m_gate;
        ~ReleaseHolds() { m_gate.m_hold_from.store(std::numeric_limits<float>::infinity()); }
    } m_release_holds{m_gate};
};

}  // namespace

// The deadline picks the loop. With the latency at one block, block k is chunk k - 1:
//  - a twin whose block an earlier chunk completed returns it without waiting for its own chunk,
//    which the engine holds (no semaphore wait), and leaves that chunk to a later call: the
//    Static output it returns is the collected chunk's, not its own;
//  - the next twin's block is the held chunk: it waits for it and misses at its deadline, and
//    the held chunk's Static output has not arrived;
//  - the twin after it waits until the ring holds the late samples the catch-up discards and
//    its own block, then delivers it exactly, with the Static output of the newest chunk it
//    collected; its own chunk, held, stays in flight.
TEST(AbiHandlerBlockRule, AFiniteTwinWaitsForItsBlockAndNoFurther) {
    ParamRig rig;
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block) << "the case needs one block";
    const anira::SessionElement& session = *rig.m_session;

    const ParamRig::Call priming = rig.call(ramp(1), 1.0F, k_long_ms);
    ASSERT_EQ(priming.m_status, ANIRA_OK);
    anira_test::expect_all(priming.m_out, 0.0F, "the priming block");
    ASSERT_TRUE(settle(session));

    rig.m_gate.m_hold_from.store(2.0F);  // chunk 1 on
    const uint32_t waits = semaphore_waits(session);
    const ParamRig::Call first = rig.call(ramp(2), 2.0F, k_long_ms);
    EXPECT_EQ(first.m_status, ANIRA_OK);
    EXPECT_EQ(first.m_out, ramp(1)) << "chunk 0, done before the call";
    EXPECT_EQ(first.m_level, 1.0F) << "chunk 0's Static output came with it";
    EXPECT_EQ(semaphore_waits(session), waits) << "the call slept on no chunk";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U)
        << "its own chunk, held, is left in flight";

    const ParamRig::Call missed = rig.call(ramp(3), 3.0F, 30.0);
    EXPECT_EQ(missed.m_status, ANIRA_MISSED) << "its block is the held chunk";
    EXPECT_EQ(missed.m_delivered, 0U);
    EXPECT_EQ(missed.m_level, 1.0F) << "the held chunk's Static output has not arrived";
    EXPECT_GT(semaphore_waits(session), waits) << "it waited for the held chunk";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK) << "a miss is not recorded";

    // Chunks 1 and 2 are released once the call waits; its own chunk 3 stays held.
    OpenOnWaiter opener(session, [&rig] { rig.m_gate.m_hold_from.store(4.0F); });
    const ParamRig::Call caught_up = rig.call(ramp(4), 4.0F, k_long_ms);
    EXPECT_TRUE(opener.saw_waiter()) << "the call waited for the late chunk";
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp(3)) << "the late block discarded, this one exact";
    EXPECT_EQ(caught_up.m_level, 3.0F) << "the Static output of chunk 2, which it collected";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U)
        << "its own chunk, held, is left in flight";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A later chunk that is done by the time the block is ready is collected by the same call, its
// Static output with it. With the latency at one block and two inference threads: the call's
// block is chunk 1, held, and its own chunk 2 is held too. Once the call waits, chunk 2 is let
// through first and completes on the other thread while chunk 1 is still held; then chunk 1 is
// let through. The call waits for chunk 1 alone, and when its block is ready chunk 2 is done:
// the call collects it as well, and returns chunk 2's Static output with nothing left in flight.
TEST(AbiHandlerBlockRule, ALaterChunkDoneByTheBlocksReadinessIsCollectedByTheSameCall) {
    ParamRig rig;
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block) << "the case needs one block";
    ASSERT_GE(anira_num_realtime_threads(), 2U) << "chunk 2 runs while chunk 1 is held";
    const anira::SessionElement& session = *rig.m_session;

    ASSERT_EQ(rig.call(ramp(1), 1.0F, k_long_ms).m_status, ANIRA_OK) << "the priming block";
    ASSERT_TRUE(settle(session));
    rig.m_gate.m_hold_from.store(2.0F);  // chunk 1 on
    const ParamRig::Call first = rig.call(ramp(2), 2.0F, k_long_ms);
    ASSERT_EQ(first.m_status, ANIRA_OK);
    EXPECT_EQ(first.m_level, 1.0F);
    ASSERT_EQ(session.hard_stream().m_time_stamps.size(), 1U) << "chunk 1, held";

    const int calls = rig.m_gate.m_calls.load();
    std::atomic<bool> in_order{false};
    OpenOnWaiter opener(session, [&rig, calls, &in_order] {
        rig.m_gate.m_hold_below.store(3.0F);  // chunk 2 (3) through, chunk 1 (2) still held
        const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (rig.m_gate.m_calls.load() < calls + 1 && Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        in_order.store(rig.m_gate.m_calls.load() == calls + 1);
        rig.m_gate.m_hold_from.store(std::numeric_limits<float>::infinity());  // chunk 1 through
    });
    const ParamRig::Call second = rig.call(ramp(3), 3.0F, k_long_ms);
    EXPECT_TRUE(opener.saw_waiter()) << "the call waited for chunk 1";
    EXPECT_TRUE(in_order.load()) << "chunk 2 completed while chunk 1 was held";
    EXPECT_EQ(second.m_status, ANIRA_OK);
    EXPECT_EQ(second.m_out, ramp(2)) << "the block: chunk 1";
    EXPECT_EQ(second.m_level, 3.0F) << "chunk 2's Static output, collected by this call";
    EXPECT_TRUE(session.hard_stream().m_time_stamps.empty()) << "chunk 2 collected too";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A call whose every requested Streamed output is in another dtype than its slot's delivers
// none of them (process_output zero-fills it), so it waits as a call that requests no Streamed
// output: a finite wait until the chunk it formed is collected. Through the manager's stem, as
// the C entries refuse such a tensor before anything moves.
TEST(AbiHandlerBlockRule, ACallWhoseStreamsAreAllInAnotherDtypeWaitsForItsOwnChunks) {
    BlockRig rig(anira_test::mono_stream_model());
    ASSERT_NE(rig.m_session, nullptr);
    const anira::SessionElement& session = *rig.m_session;
    anira::InferenceManager& manager = *rig.h()->m_manager;
    const std::vector<float> in = ramp(1);
    const std::array<const float*, 1> in_planes{in.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, k_block);
    std::vector<double> out(k_block, -1.0);
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(k_block)};
    anira_tensor out_tensor{};
    anira_tensor_init_host(&out_tensor, out.data(), ANIRA_DTYPE_F64, 2, shape.data());

    rig.m_gate.m_open.store(false);
    anira::Core::WaitOutcome outcome = anira::Core::WaitOutcome::Deadline;
    OpenOnWaiter opener(rig.m_gate, session);
    const size_t* counts = manager.process_wait(&in_tensor,
                                                &out_tensor,
                                                std::chrono::seconds(anira_test::k_wait_s),
                                                outcome,
                                                nullptr,
                                                anira::Core::Waiter::Explicit,
                                                manager.shares_call());
    EXPECT_TRUE(opener.saw_waiter()) << "it waited for the chunk it formed";
    EXPECT_EQ(outcome, anira::Core::WaitOutcome::Done);
    EXPECT_EQ(counts[0], 0U) << "an output in another dtype delivers nothing";
    EXPECT_TRUE(std::ranges::all_of(out, [](double sample) { return sample == 0.0; }))
        << "and is zero-filled";
    EXPECT_TRUE(session.hard_stream().m_time_stamps.empty()) << "its chunk collected";
}

namespace {

/// A processor whose pre_process takes k_slow_submit_ms on the driver thread while m_slow is
/// set (the twin's submit then takes that long), then pops the hop as the default does.
struct SlowSubmit {
    static constexpr int k_slow_submit_ms = 40;
    std::atomic<bool> m_slow{false};

    static anira_status ANIRA_CALL pre_process(const anira_processor_ctx* ctx,
                                               void* /*prepared*/,
                                               void* user_data) noexcept {
        if (static_cast<SlowSubmit*>(user_data)->m_slow.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(k_slow_submit_ms));
        }
        return anira_processor_default_pre_process(ctx);
    }

    anira_processor_desc desc() noexcept {
        anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
        processor.user_data = this;
        processor.pre_process = &SlowSubmit::pre_process;
        // A Hard contract takes a filled pre_process only with its bit. The sleep breaks the
        // promise on purpose, and a phase with its bit runs in RealtimeSanitizer's real-time
        // context (ProcessorRunner::run_phase) even inside a twin: the one call that sleeps runs
        // under anira_test::RtsanDisabled.
        processor.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS);
        return processor;
    }
};

}  // namespace

// A finite timeout counts from the start of the call, not from after its submit: a twin whose
// submit takes longer than its timeout (a slow pre_process) and whose block is a held chunk
// gives up as soon as it would wait, without sleeping on the chunk's semaphore. Counted from
// after the submit, it would have slept there for its whole timeout.
TEST(AbiHandlerBlockRule, AFiniteTimeoutCountsFromTheStartOfTheCall) {
    SlowSubmit slow;
    const std::array<anira_processor_desc, 1> processors{slow.desc()};
    const anira_test::Context context;
    GateEngine gate;
    anira_test::Handler handler(context,
                                anira_test::mono_stream_model(),
                                none_only(),
                                processors,
                                gate.engine());
    const anira_test::DestroyFirst destroy_first(handler, &gate);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract(k_block,
                                                            anira_test::k_rate,
                                                            ANIRA_MISS_ZEROS,
                                                            k_ratio,
                                                            k_budget_ms)),
              ANIRA_OK)
        << handler.m_err.message;
    anira_handler* const h = handler.m_handler;
    ASSERT_EQ(anira_handler_get_latency(h, 0), k_block) << "the case needs one block";
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(h);
    ASSERT_NE(session, nullptr);

    ASSERT_EQ(process(h, ramp(1), twin(k_long_ms)).m_status, ANIRA_OK);
    ASSERT_TRUE(settle(*session));
    gate.m_open.store(false);
    ASSERT_EQ(process(h, ramp(2), twin(k_long_ms)).m_status, ANIRA_OK) << "chunk 0's block";
    const uint32_t waits = semaphore_waits(*session);

    slow.m_slow.store(true);
    const Block late = [&] {
        // The slow submit is the case's point, not a finding: exempt from RTSan's report.
        const anira_test::RtsanDisabled sleeping_on_purpose;
        return process(h, ramp(3), twin(SlowSubmit::k_slow_submit_ms / 4.0));
    }();
    slow.m_slow.store(false);
    EXPECT_EQ(late.m_status, ANIRA_MISSED) << "its block is the held chunk";
    EXPECT_EQ(semaphore_waits(*session), waits)
        << "the deadline had passed in the submit: the call never slept on the held chunk";
    gate.m_open.store(true);
}

// The manager's deadline pop (InferenceManager::pop_data with a time point, the stem the
// copy-path oracle drives; the 2.x shim's deadline pop goes through
// anira_handler_pop_data_multi_wait) under a driver ratio: a deadline is the block rule,
// time_point::max() the every-chunk rule. A pop whose block an
// earlier chunk completed returns without waiting for the chunk pushed since, which the gate
// holds; the next pop, whose block that chunk is, waits for it and misses at its deadline; a pop
// until time_point::max() collects every chunk in flight and delivers its block behind the late
// samples.
TEST(AbiHandlerBlockRule, TheManagersDeadlinePopFollowsTheBlock) {
    BlockRig rig(anira_test::mono_stream_model());
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block) << "the case needs one block";
    const anira::SessionElement& session = *rig.m_session;
    anira::InferenceManager& manager = *rig.h()->m_manager;
    std::vector<float> out(k_block, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor pop_tensor = anira_test::planar_f32(out_planes.data(), 1, k_block);
    const auto push = [&](size_t index) {
        const std::vector<float> in = ramp(index);
        const std::array<const float*, 1> planes{in.data()};
        const anira_tensor tensor = anira_test::planar_f32(planes.data(), 1, k_block);
        return anira_handler_push_data(rig.h(), &tensor, 0);
    };
    const auto pop_until = [&](Clock::time_point until) {
        std::ranges::fill(out, -1.0F);
        return manager.pop_data(&pop_tensor, until)[0];
    };

    ASSERT_EQ(push(1), ANIRA_OK);
    EXPECT_EQ(pop_until(Clock::now() + std::chrono::seconds(anira_test::k_wait_s)), k_block);
    anira_test::expect_all(out, 0.0F, "the priming block");
    ASSERT_TRUE(settle(session));

    rig.m_gate.m_open.store(false);
    ASSERT_EQ(push(2), ANIRA_OK);
    const uint32_t waits = semaphore_waits(session);
    EXPECT_EQ(pop_until(Clock::now() + std::chrono::seconds(anira_test::k_wait_s)), k_block);
    EXPECT_EQ(out, ramp(1)) << "chunk 0, done before the pop";
    EXPECT_EQ(semaphore_waits(session), waits) << "the pop slept on no chunk";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U)
        << "the pushed chunk, held, is left in flight";

    EXPECT_EQ(pop_until(Clock::now() + std::chrono::milliseconds(30)), 0U) << "a miss";
    EXPECT_TRUE(manager.last_block_missed());
    EXPECT_GT(semaphore_waits(session), waits) << "it waited for the held chunk";

    ASSERT_EQ(push(3), ANIRA_OK);
    OpenOnWaiter opener(rig.m_gate, session);
    EXPECT_EQ(pop_until(Clock::time_point::max()), k_block);
    EXPECT_TRUE(opener.saw_waiter());
    EXPECT_EQ(out, ramp(3)) << "the late block discarded, this one exact";
    EXPECT_TRUE(session.hard_stream().m_time_stamps.empty())
        << "time_point::max(): every chunk collected";
}

// ANIRA_WAIT_FOREVER is the every-chunk rule: it returns with every submitted inference
// collected, its own included, although its block needed none of them.
TEST(AbiHandlerBlockRule, ForeverCollectsEveryChunk) {
    BlockRig rig(anira_test::mono_stream_model());
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    OpenOnWaiter opener(rig.m_gate, *rig.m_session);
    const Block result = process(rig.h(), ramp(1), twin(ANIRA_WAIT_FOREVER));
    EXPECT_TRUE(opener.saw_waiter());
    EXPECT_EQ(result.m_status, ANIRA_OK);
    anira_test::expect_all(result.m_out, 0.0F, "the priming block");
    EXPECT_TRUE(rig.m_session->hard_stream().m_time_stamps.empty())
        << "its own chunk was collected too";
}

// A sink (no Streamed output): the ordinary entry never waits; a later call collects its chunk
// and delivers the Static output that chunk captured; a finite twin waits until the chunks its
// call formed are collected, or gives up at its deadline (no miss: there is no block); an
// ANIRA_WAIT_FOREVER twin collects every chunk.
TEST(AbiHandlerBlockRule, ACallWithoutAStreamedOutputWaitsOnlyInATwin) {
    BlockRig rig(sink_model());
    ASSERT_NE(rig.m_session, nullptr);
    const anira::SessionElement& session = *rig.m_session;
    std::vector<float> level(k_block, -1.0F);
    const auto call = [&](size_t index, Entry entry) {
        const std::vector<float> in = ramp(index);
        const std::array<const float*, 1> planes{in.data()};
        const anira_tensor in_tensor = anira_test::planar_f32(planes.data(), 1, k_block);
        const anira_tensor out_tensor =
            anira_test::whole_f32(level.data(), {1, static_cast<int64_t>(k_block)});
        std::ranges::fill(level, -1.0F);
        std::array<size_t, 1> delivered{7};
        return entry.m_twin ? anira_handler_process_multi_wait(rig.h(),
                                                               &in_tensor,
                                                               1,
                                                               &out_tensor,
                                                               1,
                                                               delivered.data(),
                                                               entry.m_timeout_ms)
                            : anira_handler_process_multi(rig.h(),
                                                          &in_tensor,
                                                          1,
                                                          &out_tensor,
                                                          1,
                                                          delivered.data());
    };

    rig.m_gate.m_open.store(false);
    EXPECT_EQ(call(1, k_ordinary), ANIRA_OK);
    anira_test::expect_all(level, 0.0F, "nothing collected yet");
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U);
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(settle(session));
    rig.m_gate.m_open.store(false);
    EXPECT_EQ(call(2, k_ordinary), ANIRA_OK);
    EXPECT_EQ(level, ramp(1)) << "the later call collected chunk 1 and its Static output";
    EXPECT_EQ(semaphore_waits(session), 0U) << "the ordinary entry never waited";

    {
        OpenOnWaiter opener(rig.m_gate, session);
        EXPECT_EQ(call(3, twin(k_long_ms)), ANIRA_OK);
        EXPECT_TRUE(opener.saw_waiter());
    }
    EXPECT_EQ(level, ramp(3)) << "the twin waited for its own chunk";
    EXPECT_TRUE(session.hard_stream().m_time_stamps.empty());

    rig.m_gate.m_open.store(false);
    const uint32_t waits = semaphore_waits(session);
    EXPECT_EQ(call(4, twin(30.0)), ANIRA_OK) << "no block, no miss";
    EXPECT_GT(semaphore_waits(session), waits) << "it waited, then gave up";
    EXPECT_EQ(level, ramp(3)) << "chunk 4 is still in flight";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U);

    {
        OpenOnWaiter opener(rig.m_gate, session);
        EXPECT_EQ(call(5, twin(ANIRA_WAIT_FOREVER)), ANIRA_OK);
        EXPECT_TRUE(opener.saw_waiter());
    }
    EXPECT_EQ(level, ramp(5));
    EXPECT_TRUE(session.hard_stream().m_time_stamps.empty());
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// On a stream model: a multi twin that pops nothing waits for the chunk it formed; a push never
// waits; the pop twin behind it waits by the block rule, for the pushed chunk once its block
// needs it.
TEST(AbiHandlerBlockRule, APushNeverWaitsAndThePopBehindItWaitsForItsBlock) {
    BlockRig rig(anira_test::mono_stream_model());
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block);
    const anira::SessionElement& session = *rig.m_session;

    rig.m_gate.m_open.store(false);
    {
        const std::vector<float> in = ramp(1);
        const std::array<const float*, 1> planes{in.data()};
        const anira_tensor in_tensor = anira_test::planar_f32(planes.data(), 1, k_block);
        const anira_tensor nothing = anira_test::empty_planar_f32(1);
        std::array<size_t, 1> delivered{7};
        OpenOnWaiter opener(rig.m_gate, session);
        EXPECT_EQ(anira_handler_process_multi_wait(rig.h(),
                                                   &in_tensor,
                                                   1,
                                                   &nothing,
                                                   1,
                                                   delivered.data(),
                                                   k_long_ms),
                  ANIRA_OK);
        EXPECT_TRUE(opener.saw_waiter()) << "it waited for the chunk it formed";
        EXPECT_EQ(delivered[0], 0U);
        EXPECT_TRUE(session.hard_stream().m_time_stamps.empty());
    }

    rig.m_gate.m_open.store(false);
    const uint32_t waits = semaphore_waits(session);
    const std::vector<float> pushed = ramp(2);
    const std::array<const float*, 1> planes{pushed.data()};
    const anira_tensor push_tensor = anira_test::planar_f32(planes.data(), 1, k_block);
    EXPECT_EQ(anira_handler_push_data(rig.h(), &push_tensor, 0), ANIRA_OK);
    EXPECT_EQ(semaphore_waits(session), waits) << "a push never waits";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U);

    std::vector<float> out(k_block, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor pop_tensor = anira_test::planar_f32(out_planes.data(), 1, k_block);
    size_t delivered = 0;
    // The ring holds the priming block and chunk 0: two pops need no chunk in flight.
    EXPECT_EQ(anira_handler_pop_data_wait(rig.h(), &pop_tensor, 0, &delivered, k_long_ms),
              ANIRA_OK);
    anira_test::expect_all(out, 0.0F, "the priming block");
    EXPECT_EQ(anira_handler_pop_data_wait(rig.h(), &pop_tensor, 0, &delivered, k_long_ms),
              ANIRA_OK);
    EXPECT_EQ(out, ramp(1));
    EXPECT_EQ(semaphore_waits(session), waits) << "neither pop waited";
    // The third pop's block is the pushed chunk, held: it waits for it.
    OpenOnWaiter opener(rig.m_gate, session);
    EXPECT_EQ(anira_handler_pop_data_wait(rig.h(), &pop_tensor, 0, &delivered, k_long_ms),
              ANIRA_OK);
    EXPECT_TRUE(opener.saw_waiter());
    EXPECT_EQ(out, pushed);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

namespace {

/// The mono stream under a host block range of one to two hops.
anira::ContractHandle range_contract() {
    anira::Hard hard{.host_block_min = static_cast<double>(k_block),
                     .host_block_max = static_cast<double>(2 * k_block),
                     .host_rate = anira_test::k_rate,
                     .budget = std::chrono::duration<double, std::milli>(k_budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.driver_ratio = k_ratio;
    return anira::ContractHandle(hard);
}

/// The input sample at stream position `position`: the position itself, exact in float32.
float input_at(size_t position) {
    return static_cast<float>(position);
}

std::vector<float> input_block(size_t start, size_t n) {
    std::vector<float> block(n);
    for (size_t i = 0; i < n; ++i) { block[i] = input_at(start + i); }
    return block;
}

/// Whether the block delivered at stream position `start` is the input `latency` samples
/// earlier (silence before it).
bool is_delayed_input(const std::vector<float>& out, size_t start, size_t latency) {
    for (size_t i = 0; i < out.size(); ++i) {
        const size_t position = start + i;
        const float expected = position < latency ? 0.0F : input_at(position - latency);
        if (out[i] != expected) { return false; }
    }
    return true;
}

}  // namespace

// Varying blocks: the samples a call's block needs decide what it waits for, whichever call
// formed them. A short call forms a chunk its own block does not need; the longer call behind
// it needs that chunk and waits for it in that call, and delivers it without a miss. Then a
// random sequence inside the range: every block delivered, exactly at the latency.
TEST(AbiHandlerBlockRule, ALongerCallWaitsForTheChunkAnEarlierShortCallFormed) {
    BlockRig rig(anira_test::mono_stream_model(), range_contract());
    ASSERT_NE(rig.m_session, nullptr);
    const size_t latency = anira_handler_get_latency(rig.h(), 0);
    // Chunk 0 is the input [0, 512), formed by the first call (512 samples). That call's block
    // is the input [-latency, 512 - latency): none of it when latency >= 512. The second call
    // (1024) needs [512 - latency, 1536 - latency), chunk 0 among it when latency < 1536.
    ASSERT_GE(latency, k_block) << "the first call must not need its own chunk";
    ASSERT_LT(latency, 3 * k_block) << "the second call must need the first call's chunk";
    const anira::SessionElement& session = *rig.m_session;

    rig.m_gate.m_open.store(false);
    const uint32_t waits = semaphore_waits(session);
    const Block short_call = process(rig.h(), input_block(0, k_block), twin(k_long_ms));
    EXPECT_EQ(short_call.m_status, ANIRA_OK);
    EXPECT_TRUE(is_delayed_input(short_call.m_out, 0, latency));
    EXPECT_EQ(semaphore_waits(session), waits) << "its block needed no chunk in flight";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 1U) << "chunk 0, held";

    OpenOnWaiter opener(rig.m_gate, session);
    const Block long_call = process(rig.h(), input_block(k_block, 2 * k_block), twin(k_long_ms));
    EXPECT_TRUE(opener.saw_waiter()) << "the longer call waited for chunk 0";
    EXPECT_EQ(long_call.m_status, ANIRA_OK) << "and delivered it without a miss";
    EXPECT_TRUE(is_delayed_input(long_call.m_out, k_block, latency));

    std::minstd_rand random(263);
    std::uniform_int_distribution<size_t> size(k_block, 2 * k_block);
    size_t position = 3 * k_block;
    for (size_t call = 0; call < 200; ++call) {
        const size_t n = size(random);
        const Block result = process(rig.h(), input_block(position, n), twin(k_long_ms));
        ASSERT_EQ(result.m_status, ANIRA_OK) << "call " << call << " of " << n << " samples";
        ASSERT_TRUE(is_delayed_input(result.m_out, position, latency))
            << "call " << call << " of " << n << " samples";
        position += n;
    }
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}
