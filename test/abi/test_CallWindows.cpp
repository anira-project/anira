// Per-call windows of a Hard session (D22, #328): each call of a session whose model declares a
// flexible window runs the largest legal windows its elements allow. The elements accumulate until
// the smallest legal anchor hop (a small block waits for the next), every window is then the
// largest legal one at or below what has accumulated (a large block becomes several inferences),
// each inference at its own Time extent, on the window quantum's multiples, the overlap retained.
//
// What every case checks: the extent of every inference, in order, against an independent walk of
// the rule over the blocks (a processor's after_inference reads output slot 0's model tensor), and
// the output stream against the input delayed by the reported latency, sample for sample. Worker
// calls wait for every inference (ANIRA_WAIT_FOREVER), so the streams are deterministic; inline
// calls run their own inferences inside the ordinary, real-time entry, which RealtimeSanitizer
// checks in its tree. Through a custom engine that copies by element count, through one that
// reads the overlap, and through ONNX Runtime and LibTorch over the bundled gain model, whose Time
// axis is dynamic in every format.

#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ratio>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "handler_support.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::Tensor;
using anira::TensorSpec;

// ---- what the inferences saw ------------------------------------------------------------------

/// The Time extents of the inferences a handler ran, in their order: one per inference, what its
/// after_inference reads of output slot 0's model tensor (its last axis, the Time axis of every
/// model here; a generator has no Streamed input). A fixed array and an atomic count: the hook is
/// real-time.
struct WindowLog {
    static constexpr size_t k_capacity = 4096;
    std::array<int64_t, k_capacity> m_extents{};
    std::atomic<size_t> m_count{0};

    void clear() noexcept { m_count.store(0, std::memory_order_relaxed); }
    std::vector<int64_t> extents() const {
        const size_t count = std::min(m_count.load(std::memory_order_acquire), k_capacity);
        return {m_extents.begin(), m_extents.begin() + static_cast<std::ptrdiff_t>(count)};
    }
};

anira_status ANIRA_CALL log_window(const anira_processor_ctx* ctx,
                                   void* /*prepared*/,
                                   void* user_data) noexcept {
    auto& log = *static_cast<WindowLog*>(user_data);
    anira_tensor tensor{};
    if (anira_processor_output_tensor(ctx, 0, &tensor) != ANIRA_OK || tensor.ndim == 0) {
        return ANIRA_ERROR_INTERNAL;
    }
    const size_t index = log.m_count.load(std::memory_order_relaxed);
    if (index < WindowLog::k_capacity) { log.m_extents[index] = tensor.shape[tensor.ndim - 1]; }
    log.m_count.store(index + 1, std::memory_order_release);
    return ANIRA_OK;
}

/// A processor of after_inference alone, promised real-time (inline runs it on the driver
/// thread), that logs every inference's Time extent into `log`.
anira_processor_desc window_logger(WindowLog& log) noexcept {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.after_inference = &log_window;
    desc.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE);
    desc.user_data = &log;
    return desc;
}

// ---- the rule, walked independently -----------------------------------------------------------

/// The legal windows of a model's input: window - overlap is the anchor hop, the legal hops
/// m_first + i m_step up to m_last.
struct Legal {
    int64_t m_first = 1;
    int64_t m_step = 1;
    int64_t m_last = 1;
    int64_t m_overlap = 0;
};

/// The windows (hop plus overlap) the calls of `blocks` run, in order: each call's elements join
/// what waits, and while at least the smallest hop waits the largest legal hop at or below it
/// runs, found by walking down.
std::vector<int64_t> walk_windows(const std::vector<size_t>& blocks, const Legal& legal) {
    std::vector<int64_t> windows;
    int64_t waiting = 0;
    for (const size_t block : blocks) {
        waiting += static_cast<int64_t>(block);
        while (waiting >= legal.m_first) {
            int64_t hop = std::min(waiting, legal.m_last);
            while ((hop - legal.m_first) % legal.m_step != 0) { --hop; }
            waiting -= hop;
            windows.push_back(hop + legal.m_overlap);
        }
    }
    return windows;
}

// ---- the engines -------------------------------------------------------------------------------

constexpr uint32_t k_per_call_flags =
    ANIRA_ENGINE_FLAG_DYNAMIC_TIME | ANIRA_ENGINE_FLAG_REALTIME_SAFE;
constexpr int64_t k_overlap = 16;

/// The difference engine: out[i] = in[i] - in[i - 16] over one window of float32 (and in[i] for
/// the overlap's first 16, which no ring receives): the newest hop of its output reads the
/// window's history, so every window's overlap must be the 16 elements ahead of its hop.
anira_status ANIRA_CALL difference_process(const anira_engine_ctx* ctx,
                                           void* /*prepared*/,
                                           void* /*user_data*/) noexcept {
    const anira_tensor& in = ctx->inputs[0];
    const anira_tensor& out = ctx->outputs[0];
    const auto* source = static_cast<const float*>(anira_tensor_data(&in, ANIRA_DTYPE_F32));
    auto* target = static_cast<float*>(anira_tensor_data(&out, ANIRA_DTYPE_F32));
    const size_t count = anira_test::elements_of(in);
    if (source == nullptr || target == nullptr || anira_test::elements_of(out) != count) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < count; ++i) {
        target[i] = i < static_cast<size_t>(k_overlap) ? source[i] : source[i] - source[i - 16];
    }
    return ANIRA_OK;
}

/// The ones engine, a generator's: every element of output 0 is 1, at the call's extent.
anira_status ANIRA_CALL ones_process(const anira_engine_ctx* ctx,
                                     void* /*prepared*/,
                                     void* /*user_data*/) noexcept {
    const anira_tensor& out = ctx->outputs[0];
    auto* target = static_cast<float*>(anira_tensor_data(&out, ANIRA_DTYPE_F32));
    if (target == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    std::fill_n(target, anira_test::elements_of(out), 1.0F);
    return ANIRA_OK;
}

/// What an engine of make_engine() computes.
enum class Body { PassThrough, Difference, Ones };

/// A new engine object under anira.v2.custom of `body`, with per-call lengths and the real-time
/// promise. The caller owns the handle.
anira_custom_engine* make_engine(Body body) {
    anira_engine_desc desc = anira_test::passthrough_desc(k_per_call_flags);
    if (body == Body::Difference) { desc.process = &difference_process; }
    if (body == Body::Ones) { desc.process = &ones_process; }
    anira_custom_engine* engine = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_custom_engine_create(anira_test::k_custom, &desc, &engine, &err), ANIRA_OK)
        << err.message;
    return engine;
}

/// The custom row's candidate.
std::vector<anira_backend_id> custom_row() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = anira_test::k_custom}};
}

// ---- the model and the contract ----------------------------------------------------------------

/// A mono Streamed tensor `name` of `axes` (its Time axis dynamic, the last) with the flexible
/// window [window_min, window_max] and `overlap`, on the window quantum `quantum` (0: none).
TensorSpec flexible_tensor(const char* name,
                           bool batch,
                           int64_t window_min,
                           int64_t window_max,
                           int64_t overlap,
                           int64_t quantum) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    uint32_t axis = 0;
    if (batch) { spec.axis(axis++, ANIRA_AXIS_BATCH, 1); }
    spec.axis(axis++, ANIRA_AXIS_CHANNEL, 1).axis(axis, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    spec.window(window_min, window_max, overlap);
    if (quantum > 0) { spec.window_quantum(quantum); }
    return spec;
}

/// The custom row's model: "in" and "out", [Channel 1, Time], each of the window `legal` gives.
ModelConfig custom_flexible_model(const Legal& legal, int64_t window_max, int64_t quantum = 0) {
    ModelConfig model;
    model.add_model_path(anira_test::k_custom, "custom-processor");
    for (const bool input : {true, false}) {
        const TensorSpec spec = flexible_tensor(input ? "in" : "out",
                                                false,
                                                legal.m_first + legal.m_overlap,
                                                window_max,
                                                legal.m_overlap,
                                                quantum);
        if (input) {
            model.input(spec);
        } else {
            model.output(spec);
        }
    }
    return model;
}

/// A Hard contract over the host blocks [smallest, largest] at `rate`, an explicit budget and no
/// warm-up pass, misses as zeros, in `execution`.
ContractHandle range_contract(double smallest,
                              double largest,
                              double rate,
                              anira_execution execution,
                              double budget_ms) {
    anira::Hard hard{.host_block_min = smallest,
                     .host_block_max = largest,
                     .host_rate = rate,
                     .budget = std::chrono::duration<double, std::milli>(budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = execution;
    return ContractHandle(hard);
}

// ---- the stream --------------------------------------------------------------------------------

/// Sample n of the input stream: a ramp of 1000 steps, exact in float32, and so are its doubles
/// and differences.
float input_sample(size_t n) {
    return static_cast<float>((n % 1000) + 1) / 1024.0F;
}

/// Streams `blocks` of the input stream through a prepared handler, one call per block, worker
/// calls waiting for every inference (anira_handler_process_wait without limit), inline calls the
/// ordinary entry; every call delivers its block. The output stream.
std::vector<float> stream(anira_handler* handler, const std::vector<size_t>& blocks, bool wait) {
    std::vector<float> output;
    size_t position = 0;
    for (const size_t block : blocks) {
        std::vector<float> in(block);
        for (size_t i = 0; i < block; ++i) { in[i] = input_sample(position + i); }
        std::vector<float> out(block, -1.0F);
        const std::array<int64_t, 2> extents{1, static_cast<int64_t>(block)};
        const Tensor source = Tensor::from_host(in.data(), ANIRA_DTYPE_F32, extents);
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
        size_t delivered = 0;
        const anira_status status =
            wait ? anira_handler_process_wait(handler,
                                              &source,
                                              0,
                                              &sink,
                                              0,
                                              &delivered,
                                              ANIRA_WAIT_FOREVER)
                 : anira_handler_process(handler, &source, 0, &sink, 0, &delivered);
        EXPECT_EQ(status, ANIRA_OK) << "the call of block " << block << " at " << position;
        EXPECT_EQ(delivered, block) << "the call of block " << block << " at " << position;
        output.insert(output.end(), out.begin(), out.end());
        position += block;
    }
    return output;
}

/// A generator's stream: one pop per block of output slot 0, each waiting for every inference
/// (anira_handler_pop_data_wait without limit) and delivering its block. The output stream.
std::vector<float> pop_stream(anira_handler* handler, const std::vector<size_t>& blocks) {
    std::vector<float> output;
    for (const size_t block : blocks) {
        std::vector<float> out(block, -1.0F);
        const std::array<int64_t, 2> extents{1, static_cast<int64_t>(block)};
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
        size_t delivered = 0;
        EXPECT_EQ(anira_handler_pop_data_wait(handler, &sink, 0, &delivered, ANIRA_WAIT_FOREVER),
                  ANIRA_OK)
            << "the pop of block " << block;
        EXPECT_EQ(delivered, block) << "the pop of block " << block;
        output.insert(output.end(), out.begin(), out.end());
    }
    return output;
}

/// Expects the output stream to be what `model` makes of the input stream, delayed by `latency`
/// samples of silence.
template <typename Model>
void expect_delayed(const std::vector<float>& output, size_t latency, const Model& model) {
    for (size_t n = 0; n < output.size(); ++n) {
        const float want = n < latency ? 0.0F : model(n - latency);
        ASSERT_EQ(output[n], want) << "output sample " << n << ", latency " << latency;
    }
}

/// The blocks of the worker cases, on the host range [1, 512]: small ones that accumulate, ones
/// that run at once, ones above the largest window that split, and leftovers between.
const std::vector<size_t> k_blocks{32, 32,  32,  100, 512, 1,   63,  64, 300, 512,
                                   7,  200, 256, 255, 1,   511, 128, 40, 40,  480};

/// What one case builds: a context of one inference thread (so that the inferences run, and are
/// logged, in their order) and a handler of `model` over `candidates`, with the window logger.
struct Rig {
    Rig(const ModelConfig& model,
        const std::vector<anira_backend_id>& candidates,
        const anira_custom_engine* engine)
        : m_processor(window_logger(m_log))
        , m_handler(m_context,
                    model,
                    candidates,
                    std::span<const anira_processor_desc>(&m_processor, 1),
                    engine) {}

    /// Prepares under `contract` and forgets what a warm-up logged.
    void prepare(const ContractHandle& contract) {
        ASSERT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        m_log.clear();
    }

    WindowLog m_log;
    anira_processor_desc m_processor;
    anira_test::Context m_context{1};
    anira_test::Handler m_handler;
};

}  // namespace

// Under worker execution a flexible window [64, 256] runs every call's largest legal windows: a
// block of 32 waits, and with the next one 64 run as one window; the third waits for the 100 of
// the next call, and 132 run at once; 512 splits into 256 and 256; a block of 1 beside 63 waits,
// and so on; every inference at its own Time extent, and the output is the input delayed by the
// reported latency.
TEST(AbiCallWindows, SmallBlocksAccumulateAndLargeBlocksSplit) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        const std::vector<int64_t> expected = walk_windows(k_blocks, legal);
        EXPECT_EQ(rig.m_log.extents(), expected);
        ASSERT_GE(expected.size(), 4U);
        EXPECT_EQ(expected[0], 64) << "two blocks of 32 accumulate into one window";
        EXPECT_EQ(expected[1], 132) << "what waits runs with the next block, at once";
        EXPECT_EQ(expected[2], 256) << "a block above the window splits";
        EXPECT_EQ(expected[3], 256) << "a block above the window splits";
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

// A window quantum narrows the legal windows to its multiples: [64, 256] on 48 runs 96, 144, 192
// and 240 alone, the largest of them at or below what has accumulated.
TEST(AbiCallWindows, EveryWindowIsOnTheQuantum) {
    const Legal legal{.m_first = 96, .m_step = 48, .m_last = 240};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(Legal{.m_first = 64}, 256, 48), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        const std::vector<int64_t> extents = rig.m_log.extents();
        EXPECT_EQ(extents, walk_windows(k_blocks, legal));
        for (const int64_t extent : extents) { EXPECT_EQ(extent % 48, 0) << extent; }
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

// The overlap is retained across windows of every length: windows [80, 272] with an overlap of 16
// (hops 64 to 256) through the difference engine give out[n] = in[n] - in[n - 16] for every
// sample, the first 16 of each hop read from the window's history, whatever the window before.
TEST(AbiCallWindows, TheOverlapIsRetainedAcrossWindowsOfEveryLength) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256, .m_overlap = k_overlap};
    anira_custom_engine* engine = make_engine(Body::Difference);
    {
        Rig rig(custom_flexible_model(legal, 256 + k_overlap), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        EXPECT_EQ(rig.m_log.extents(), walk_windows(k_blocks, legal));
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), [](size_t n) {
            const float older = n < 16 ? 0.0F : input_sample(n - 16);
            return input_sample(n) - older;
        });
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

// Inline, with every block of the range a legal window (from a smallest window of 1): every call
// runs its block as one window inside the ordinary entry, and the stream has no latency at all.
// From a smallest window of 16 the blocks below it accumulate, inside the calls too, and the
// latency is what may wait, 15. RealtimeSanitizer checks the entries in its tree.
TEST(AbiCallWindows, InlineRunsEachCallsWindowsInsideTheCall) {
    const std::vector<size_t> blocks{1, 7, 512, 64, 3, 300, 16, 15, 1, 200, 511, 2};
    for (const int64_t smallest : {int64_t{1}, int64_t{16}}) {
        SCOPED_TRACE("smallest window " + std::to_string(smallest));
        const Legal legal{.m_first = smallest, .m_step = 1, .m_last = 4096};
        anira_custom_engine* engine = make_engine(Body::PassThrough);
        {
            Rig rig(custom_flexible_model(legal, 4096), custom_row(), engine);
            // 1 kHz: a sample's period is 1 ms, which the pass-through's call fits under any
            // sanitizer (the refusal of a call that does not fit its period reads the budget).
            ASSERT_NO_FATAL_FAILURE(
                rig.prepare(range_contract(1.0, 512.0, 1000.0, ANIRA_EXECUTION_INLINE, 0.001)));
            ASSERT_EQ(anira_handler_get_latency(rig.m_handler.m_handler, 0),
                      static_cast<uint32_t>(smallest - 1));
            const std::vector<float> output = stream(rig.m_handler.m_handler, blocks, false);
            const std::vector<int64_t> expected = walk_windows(blocks, legal);
            EXPECT_EQ(rig.m_log.extents(), expected);
            if (smallest == 1) {
                EXPECT_EQ(expected, std::vector<int64_t>(blocks.begin(), blocks.end()))
                    << "every block its own window";
            }
            expect_delayed(output, static_cast<size_t>(smallest - 1), input_sample);
            EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
        }
        anira_custom_engine_destroy(engine);
    }
}

// A generator (no Streamed input) runs the windows of its demand: the samples its pops ask for
// accumulate and run by the same rule, a pop of 512 as two windows of 256, and the stream is the
// engine's ones behind the latency's silence.
TEST(AbiCallWindows, AGeneratorRunsTheWindowsOfItsDemand) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::Ones);
    {
        ModelConfig model;
        model.add_model_path(anira_test::k_custom, "custom-processor");
        model.input(anira_test::static_tensor("gain", {1}));
        model.output(flexible_tensor("out", false, 64, 256, 0, 0));
        Rig rig(model, custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = pop_stream(rig.m_handler.m_handler, k_blocks);
        EXPECT_EQ(rig.m_log.extents(), walk_windows(k_blocks, legal));
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), [](size_t) {
            return 1.0F;
        });
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

// Under hybrid execution a call of several windows shares them with the inference threads: the
// windows are the rule's (in the order their threads finish them), and the stream is the input
// delayed by the latency.
TEST(AbiCallWindows, HybridSharesTheWindowsOfACall) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_HYBRID, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        std::vector<int64_t> extents = rig.m_log.extents();
        std::vector<int64_t> expected = walk_windows(k_blocks, legal);
        std::ranges::sort(extents);
        std::ranges::sort(expected);
        EXPECT_EQ(extents, expected);
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

#if defined(USE_ONNXRUNTIME) || defined(USE_LIBTORCH)
// Through the built-in engines that run each call at its own extents (M3-B), over the bundled gain
// model's "double" variant, whose Time axis is dynamic in every format: under a flexible window
// [64, 256] the inferences are the rule's windows, each at its own Time extent, and the output is
// the input doubled and delayed by the latency.
TEST(AbiCallWindows, TheBuiltInEnginesRunEachWindowAtItsOwnExtent) {
    std::vector<std::pair<anira_engine, const char*>> engines;
#ifdef USE_ONNXRUNTIME
    engines.emplace_back(ANIRA_ENGINE_ONNXRUNTIME, "onnx");
#endif
#ifdef USE_LIBTORCH
    engines.emplace_back(ANIRA_ENGINE_LIBTORCH, "pt");
#endif
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    for (const auto& [engine, extension] : engines) {
        SCOPED_TRACE(anira_test::engine_word(engine));
        ModelConfig model;
        model.add_model_path(engine,
                             std::string(ANIRA_EXTRAS_MODELS_DIR) +
                                 "/model-pool/example-models/VariantGainNetwork/models/"
                                 "variant_gain_network_double_mono." +
                                 extension);
        model.input(flexible_tensor("data", true, 64, 256, 0, 0));
        model.output(flexible_tensor("processed_data", true, 64, 256, 0, 0));
        Rig rig(model, {anira_test::cpu_backend(engine)}, nullptr);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 1.0)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        EXPECT_EQ(rig.m_log.extents(), walk_windows(k_blocks, legal));
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), [](size_t n) {
            return 2.0F * input_sample(n);
        });
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
}
#endif
