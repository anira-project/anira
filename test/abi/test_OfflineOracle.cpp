// The M3 exit oracle (#347, REVIEW §6): an Async job (a head trim of -1 on every output, the tail
// flush on) equals the Hard path's non-real-time output (a worker handler whose calls wait for
// every inference) advanced by that handler's reported latency, sample for sample, over twin
// configurations and never literals: the gain fixture, an overlap model, the stateful accumulator,
// two inputs and two outputs, a time ratio, and every built-in engine over the typed gain fixtures;
// lengths on the hop, off it and shorter than a hop; two jobs of each length with different inputs,
// the second checked against the first for a stale output. The bundled models run on every
// built-in engine of the build (none: the custom-row cases alone run); test_Compat.cpp holds the
// same against the 2.x shim's non-real-time mode.
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "../../extras/models/model_files.h"
#include "handler_support.h"
#include "offline_oracle.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;
using anira_test::Context;
using anira_test::GateEngine;
using anira_test::Handler;
namespace offline = anira_test::offline;

/// The Hard twin's contract: host blocks of one hop, worker execution (the inference threads'
/// floating-point mode, #306), an explicit budget and no warm-up.
ContractHandle worker_contract(int64_t hop) {
    anira::Hard hard{.host_block_min = static_cast<double>(hop),
                     .host_block_max = static_cast<double>(hop),
                     .host_rate = 48000.0,
                     .budget = std::chrono::duration<double, std::milli>(5.0)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    hard.execution = ANIRA_EXECUTION_WORKER;
    return ContractHandle(hard);
}

/// The Async handler's contract: REALTIME 50, the model's own windows.
ContractHandle job_contract() {
    anira::Async async;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    return ContractHandle(async);
}

/// One oracle case: a model, the candidates both handlers run it on, its slots, the Static
/// inputs, the anchor hop.
struct Fixture {
    std::string m_name;
    ModelConfig m_model;
    std::vector<anira_backend_id> m_candidates;
    offline::Layout m_layout;
    offline::Statics m_statics;
    int64_t m_hop = 0;
};

/// The oracle over one fixture: a Hard twin and an Async handler of the model (each over its own
/// custom engine where the fixture has one), and for every oracle length two jobs of different
/// inputs. Each job's Streamed outputs equal the Hard twin's, rendered from a fresh stream of the
/// same input, advanced by its latency, and differ from the previous job's.
void run_oracle(const Context& context,
                const Fixture& fixture,
                const anira_custom_engine* hard_engine = nullptr,
                const anira_custom_engine* async_engine = nullptr) {
    SCOPED_TRACE(fixture.m_name);
    Handler hard(context, fixture.m_model, fixture.m_candidates, {}, hard_engine);
    ASSERT_EQ(hard.prepare(worker_contract(fixture.m_hop)), ANIRA_OK) << hard.m_err.message;
    Handler async(context, fixture.m_model, fixture.m_candidates, {}, async_engine);
    ASSERT_EQ(async.prepare(job_contract()), ANIRA_OK) << async.m_err.message;
    offline::StaleCheck stale;
    uint32_t seed = 1;
    for (const int64_t length : offline::oracle_lengths(fixture.m_hop)) {
        for (int job = 0; job < 2; ++job, ++seed) {
            const std::string what = fixture.m_name + ", " + std::to_string(length) +
                                     " elements, seed " + std::to_string(seed);
            std::vector<offline::Stream> inputs(fixture.m_layout.m_inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                const offline::Slot& slot = fixture.m_layout.m_inputs[i];
                if (slot.m_role != ANIRA_ROLE_STREAMED) { continue; }
                inputs[i] = offline::input_stream(slot,
                                                  slot.extent_of(length),
                                                  seed + (100 * static_cast<uint32_t>(i)));
            }
            std::vector<size_t> latencies;
            const std::vector<offline::Stream> reference = offline::hard_render(hard.m_handler,
                                                                                fixture.m_layout,
                                                                                inputs,
                                                                                fixture.m_statics,
                                                                                length,
                                                                                fixture.m_hop,
                                                                                latencies);
            const std::vector<offline::Stream> rendered = offline::async_render(async.m_handler,
                                                                                fixture.m_layout,
                                                                                inputs,
                                                                                fixture.m_statics,
                                                                                length);
            ASSERT_FALSE(::testing::Test::HasFatalFailure()) << what;
            for (size_t o = 0; o < rendered.size(); ++o) {
                if (fixture.m_layout.m_outputs[o].m_role != ANIRA_ROLE_STREAMED) { continue; }
                const std::string output = what + ", output " + std::to_string(o);
                offline::expect_advanced(rendered[o], reference[o], latencies[o], output.c_str());
            }
            stale.check(rendered, what.c_str());
        }
    }
}

/// One candidate: a built-in engine on the CPU path.
std::vector<anira_backend_id> on(anira_engine engine) {
    return {anira_test::cpu_backend(engine)};
}

// ---- custom-row fixtures: two inputs and two outputs, a time ratio -----------------------------

/// A Streamed tensor of one channel, [Channel, Time], whose window is `window` with `overlap`.
TensorSpec mono_stream(const char* name, int64_t window, int64_t overlap) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, window);
    spec.window(window, window, overlap);
    return spec;
}

/// Two streams in, two out, over a receptive field: per window of hop H and overlap O,
/// sum[j] = a[O + j] + b[O + j], and diff[j] = a[O + j - D] - b[O + j - D], the second output
/// D elements late (its declared latency).
class SumAndDelayedDifference : public GateEngine {
public:
    static constexpr int64_t k_delay = 8;
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* a = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* b = anira_tensor_data_f32(&ctx.inputs[1]);
        float* sum = anira_tensor_data_f32(&ctx.outputs[0]);
        float* diff = anira_tensor_data_f32(&ctx.outputs[1]);
        if (a == nullptr || b == nullptr || sum == nullptr || diff == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const int64_t hop = ctx.outputs[0].shape[1];
        const int64_t overlap = ctx.inputs[0].shape[1] - hop;
        for (int64_t j = 0; j < hop; ++j) {
            sum[j] = a[overlap + j] + b[overlap + j];
            diff[j] = a[overlap + j - k_delay] - b[overlap + j - k_delay];
        }
        return ANIRA_OK;
    }
};

Fixture two_by_two() {
    constexpr int64_t k_window = 48;
    constexpr int64_t k_overlap = 16;
    ModelConfig model = anira_test::custom_model(2);
    model.input(mono_stream("a", k_window, k_overlap));
    model.input(mono_stream("b", k_window, k_overlap));
    TensorSpec sum = mono_stream("sum", k_window - k_overlap, 0);
    sum.time_ratio(1, 1);
    TensorSpec diff = mono_stream("diff", k_window - k_overlap, 0);
    diff.time_ratio(1, 1).latency(SumAndDelayedDifference::k_delay);
    model.output(sum);
    model.output(diff);
    const offline::Slot stream{.m_shape = {1, -1}};
    return Fixture{.m_name = "two inputs and two outputs, an overlap, a declared latency",
                   .m_model = std::move(model),
                   .m_candidates = anira_test::custom_candidates(),
                   .m_layout = {.m_inputs = {stream, stream}, .m_outputs = {stream, stream}},
                   .m_statics = offline::Statics(2),
                   .m_hop = k_window - k_overlap};
}

/// A time ratio of 1/2: element j of the output is the mean of the input's elements 2j and
/// 2j + 1 of the window.
class Halve : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        for (size_t j = 0; j < anira_test::elements_of(ctx.outputs[0]); ++j) {
            y[j] = (x[2 * j] + x[(2 * j) + 1]) * 0.5F;
        }
        return ANIRA_OK;
    }
};

Fixture time_ratio() {
    constexpr int64_t k_window = 64;
    ModelConfig model = anira_test::custom_model(2);
    model.input(mono_stream("in", k_window, 0));
    TensorSpec half = mono_stream("out", k_window / 2, 0);
    half.time_ratio(1, 2);
    model.output(half);
    return Fixture{.m_name = "a time ratio of 1/2",
                   .m_model = std::move(model),
                   .m_candidates = anira_test::custom_candidates(),
                   .m_layout = {.m_inputs = {offline::Slot{.m_shape = {1, -1}}},
                                .m_outputs = {offline::Slot{.m_shape = {1, -1}, .m_den = 2}}},
                   .m_statics = offline::Statics(1),
                   .m_hop = k_window};
}

// ---- the bundled models
// --------------------------------------------------------------------------

/// The gain fixture (gain.model.json): the stream times the Static gain, 2.
Fixture gain(std::vector<anira_backend_id> candidates, std::string name, ModelConfig model) {
    return Fixture{.m_name = std::move(name),
                   .m_model = std::move(model),
                   .m_candidates = std::move(candidates),
                   .m_layout = offline::gain_layout(),
                   .m_statics = offline::gain_statics(ANIRA_DTYPE_F32, 2.0F),
                   .m_hop = 512};
}

/// The overlap model (small_cnn.model.json): a window of 2180 over a hop of 2048.
Fixture small_cnn(anira_engine engine) {
    const offline::Slot stream{.m_shape = {1, 1, -1}};
    return Fixture{
        .m_name = std::string("the small CNN (an overlap) on ") + anira_test::engine_word(engine),
        .m_model = ModelConfig::from_file(k_small_cnn_model_json),
        .m_candidates = on(engine),
        .m_layout = {.m_inputs = {stream}, .m_outputs = {stream}},
        .m_statics = offline::Statics(1),
        .m_hop = 2048};
}

/// The stateful accumulator (stateful_accumulator.model.json): stereo, a window of 64, its
/// state carried from window to window, from zeros at a NEW job and at the Hard twin's reset.
Fixture accumulator(anira_engine engine) {
    const offline::Slot state{.m_role = ANIRA_ROLE_STATE, .m_shape = {1, 2, 2}};
    const offline::Slot stream{.m_shape = {1, 2, -1}};
    return Fixture{
        .m_name = std::string("the stateful accumulator on ") + anira_test::engine_word(engine),
        .m_model = ModelConfig::from_file(k_stateful_accumulator_model_json),
        .m_candidates = on(engine),
        .m_layout = {.m_inputs = {state, stream}, .m_outputs = {stream, state}},
        .m_statics = offline::Statics(2),
        .m_hop = 64};
}

/// The name of a typed gain fixture's dtype.
const char* dtype_name(anira_dtype dtype) {
    switch (dtype) {
        case ANIRA_DTYPE_I16: return "int16";
        case ANIRA_DTYPE_I8: return "int8";
        case ANIRA_DTYPE_F16: return "float16";
        default: return "float32";
    }
}

/// A typed gain fixture (typed_gain_*.model.json): the stream times the Static gain, 2, in the
/// file's dtype.
Fixture typed_gain(anira_engine engine, const char* model_json, anira_dtype dtype) {
    return Fixture{.m_name = std::string("the typed gain (") + dtype_name(dtype) + ") on " +
                             anira_test::engine_word(engine),
                   .m_model = ModelConfig::from_file(model_json),
                   .m_candidates = on(engine),
                   .m_layout = offline::gain_layout(dtype),
                   .m_statics = offline::gain_statics(dtype, 2.0F),
                   .m_hop = 512};
}

}  // namespace

// The gain fixture on the custom row's pass-through (every build) and on every built-in engine.
TEST(AbiOfflineOracle, TheGainFixtureEqualsItsHardTwin) {
    const Context context;
    run_oracle(context,
               gain(anira_test::custom_candidates(),
                    "the gain fixture on the custom row",
                    anira_test::gain_with_custom()));
    for (const anira_engine engine : anira_test::built_in_engines()) {
        run_oracle(context,
                   gain(on(engine),
                        std::string("the gain fixture on ") + anira_test::engine_word(engine),
                        ModelConfig::from_file(k_gain_model_json)));
    }
}

// An overlap model on every built-in engine: each window reads its overlap ahead of its hop, the
// job's first from zero history as the Hard twin's first.
TEST(AbiOfflineOracle, AnOverlapModelEqualsItsHardTwin) {
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const Context context;
    for (const anira_engine engine : engines) { run_oracle(context, small_cnn(engine)); }
}

// The stateful accumulator on every built-in engine: a NEW job's windows carry the state in
// order from zeros, as the Hard twin's stream does from its reset.
TEST(AbiOfflineOracle, TheStatefulAccumulatorEqualsItsHardTwin) {
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const Context context;
    for (const anira_engine engine : engines) { run_oracle(context, accumulator(engine)); }
}

// Two inputs and two outputs, an overlap, and a second output with a declared latency, which a
// head trim of -1 drops: each output aligned with the inputs.
TEST(AbiOfflineOracle, TwoInputsAndTwoOutputsEqualTheirHardTwin) {
    const Context context;
    SumAndDelayedDifference hard_engine;
    SumAndDelayedDifference async_engine;
    run_oracle(context, two_by_two(), hard_engine.engine(), async_engine.engine());
}

// A Streamed output at a time ratio of 1/2: its destination is the job's extent by the ratio,
// rounded up (an odd length's last element from the zeros past the job).
TEST(AbiOfflineOracle, ATimeRatioEqualsItsHardTwin) {
    const Context context;
    Halve hard_engine;
    Halve async_engine;
    run_oracle(context, time_ratio(), hard_engine.engine(), async_engine.engine());
}

// Every built-in engine over the typed gain fixtures (int16, int8, float16), bit for bit.
TEST(AbiOfflineOracle, TheTypedGainFixturesEqualTheirHardTwinsOnEveryEngine) {
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const Context context;
    const std::array<std::pair<const char*, anira_dtype>, 3> sets{{
        {k_typed_gain_int16_model_json, ANIRA_DTYPE_I16},
        {k_typed_gain_int8_model_json, ANIRA_DTYPE_I8},
        {k_typed_gain_float16_model_json, ANIRA_DTYPE_F16},
    }};
    for (const anira_engine engine : engines) {
        for (const auto& [model_json, dtype] : sets) {
            run_oracle(context, typed_gain(engine, model_json, dtype));
        }
    }
}
