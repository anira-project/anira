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
#include <anira/abi/lifecycle.h>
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
#include <mutex>
#include <ratio>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../support/guarded_host.h"
#include "../support/log_record_collector.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/RunList.h"
#include "scheduler/ThreadGroup.h"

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
    /// Each logged chunk's continuity (anira_processor_continuity in post_process).
    std::array<std::pair<uint32_t, bool>, k_capacity> m_continuity{};
    std::atomic<size_t> m_count{0};
    /// The Time extent of input slot 0's template in the processor's prepare record.
    int64_t m_template = 0;
    /// The handler a Moves::ResetOnce processor resets from its first pre_process (none: no
    /// reset), and whether it did.
    anira_handler* m_reset = nullptr;
    bool m_reset_done = false;
    /// A Moves::FailOnce processor: the pre_process call that fails (its index since the
    /// prepare; none below 0), the calls so far, and the continuity the first reset calls read
    /// (a fixed array: the reset is real-time). Plain fields: an inline handler runs every phase
    /// on the calling thread.
    int m_fail_pre_at = -1;
    int m_pre_calls = 0;
    std::array<std::pair<uint32_t, bool>, 4> m_reset_continuity{};
    size_t m_resets = 0;

    void clear() noexcept { m_count.store(0, std::memory_order_relaxed); }
    std::vector<int64_t> extents() const {
        const size_t count = std::min(m_count.load(std::memory_order_acquire), k_capacity);
        return {m_extents.begin(), m_extents.begin() + static_cast<std::ptrdiff_t>(count)};
    }
    std::vector<std::pair<uint32_t, bool>> continuity() const {
        const size_t count = std::min(m_count.load(std::memory_order_acquire), k_capacity);
        return {m_continuity.begin(), m_continuity.begin() + static_cast<std::ptrdiff_t>(count)};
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
    uint32_t sequence = 0;
    anira_bool discontinuity = 0;
    if (anira_processor_continuity(ctx, &sequence, &discontinuity) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    const size_t index = log.m_count.load(std::memory_order_relaxed);
    if (index < WindowLog::k_capacity) {
        log.m_extents[index] = tensor.shape[tensor.ndim - 1];
        log.m_continuity[index] = {sequence, discontinuity != 0U};
    }
    log.m_count.store(index + 1, std::memory_order_release);
    return ANIRA_OK;
}

/// The processor's prepare: keeps the Time extent of input slot 0's template.
anira_status ANIRA_CALL log_template(const anira_prepare_info* info,
                                     void* user_data,
                                     void** /*out_prepared*/) noexcept {
    auto& log = *static_cast<WindowLog*>(user_data);
    if (info->num_inputs == 0 || info->inputs[0].ndim == 0) { return ANIRA_ERROR_INTERNAL; }
    log.m_template = info->inputs[0].shape[info->inputs[0].ndim - 1];
    return ANIRA_OK;
}

/// How a processor moves the rings: the default bodies, its own phases at the chunk's hop (the
/// model tensor's Time extent, D22), its own phases at a fixed hop of 64, or the default bodies
/// behind a reset of the stream from the first pre_process (anira_handler_reset, legal there).
enum class Moves { Default, ChunksHop, FixedHop, ResetOnce, FailOnce };

constexpr size_t k_fixed_hop = 64;

/// pre_process and post_process of a processor that moves slot 0's ring itself, mono and without
/// an overlap: `count` elements per chunk, the chunk's hop or a fixed one.
anira_status move_slot_zero(const anira_processor_ctx* ctx, bool input, bool fixed) noexcept {
    anira_tensor tensor{};
    anira_ring* ring = nullptr;
    const anira_status exposed = input ? anira_processor_input_tensor(ctx, 0, &tensor)
                                       : anira_processor_output_tensor(ctx, 0, &tensor);
    const anira_status ringed = input ? anira_processor_input_ring(ctx, 0, &ring)
                                      : anira_processor_output_ring(ctx, 0, &ring);
    if (exposed != ANIRA_OK || ringed != ANIRA_OK) { return ANIRA_ERROR_INTERNAL; }
    auto* data = static_cast<float*>(anira_tensor_data(&tensor, ANIRA_DTYPE_F32));
    const size_t extent = anira_test::elements_of(tensor);
    const size_t count = fixed ? std::min(k_fixed_hop, extent) : extent;
    if (input) {
        anira_ring_pop_block(ring, 0, data, ANIRA_DTYPE_F32, count);
    } else {
        anira_ring_push_block(ring, 0, data, ANIRA_DTYPE_F32, count);
    }
    return ANIRA_OK;
}

anira_status ANIRA_CALL pre_chunks_hop(const anira_processor_ctx* ctx, void*, void*) noexcept {
    return move_slot_zero(ctx, true, false);
}
anira_status ANIRA_CALL post_chunks_hop(const anira_processor_ctx* ctx, void*, void*) noexcept {
    return move_slot_zero(ctx, false, false);
}
anira_status ANIRA_CALL pre_fixed_hop(const anira_processor_ctx* ctx, void*, void*) noexcept {
    return move_slot_zero(ctx, true, true);
}
anira_status ANIRA_CALL pre_reset_once(const anira_processor_ctx* ctx,
                                       void* /*prepared*/,
                                       void* user_data) noexcept {
    auto& log = *static_cast<WindowLog*>(user_data);
    if (log.m_reset != nullptr && !log.m_reset_done) {
        log.m_reset_done = true;
        anira_handler_reset(log.m_reset);
    }
    return anira_processor_default_pre_process(ctx);
}
anira_status ANIRA_CALL post_fixed_hop(const anira_processor_ctx* ctx, void*, void*) noexcept {
    return move_slot_zero(ctx, false, true);
}
/// The default pre_process, which fails at the call m_fail_pre_at names (behind its pop of the
/// input, so the stream stays aligned): the chunk completes as zeros.
anira_status ANIRA_CALL pre_fail_once(const anira_processor_ctx* ctx,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
    auto& log = *static_cast<WindowLog*>(user_data);
    const anira_status status = anira_processor_default_pre_process(ctx);
    const bool fails = log.m_pre_calls++ == log.m_fail_pre_at;
    return status == ANIRA_OK && fails ? ANIRA_ERROR_INTERNAL : status;
}
/// The reset of a Moves::FailOnce processor: what anira_processor_continuity reads there.
void ANIRA_CALL reset_logs_continuity(const anira_processor_ctx* ctx,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
    auto& log = *static_cast<WindowLog*>(user_data);
    uint32_t sequence = 7;
    anira_bool discontinuity = 1;
    if (anira_processor_continuity(ctx, &sequence, &discontinuity) == ANIRA_OK &&
        log.m_resets < log.m_reset_continuity.size()) {
        log.m_reset_continuity.at(log.m_resets) = {sequence, discontinuity != 0U};
    }
    ++log.m_resets;
}

/// A processor, promised real-time in every phase it fills (inline runs them on the driver
/// thread), that logs every inference's Time extent and its prepare record's template into `log`,
/// and moves the rings as `moves` says.
anira_processor_desc window_logger(WindowLog& log, Moves moves = Moves::Default) noexcept {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.prepare = &log_template;
    desc.after_inference = &log_window;
    desc.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE) |
                           ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) |
                           ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS);
    if (moves == Moves::ChunksHop) {
        desc.pre_process = &pre_chunks_hop;
        desc.post_process = &post_chunks_hop;
    } else if (moves == Moves::FixedHop) {
        desc.pre_process = &pre_fixed_hop;
        desc.post_process = &post_fixed_hop;
    } else if (moves == Moves::ResetOnce) {
        desc.pre_process = &pre_reset_once;
    } else if (moves == Moves::FailOnce) {
        desc.pre_process = &pre_fail_once;
        desc.reset = &reset_logs_continuity;
        desc.realtime_phases |= ANIRA_PHASE_BIT(ANIRA_PHASE_RESET);
    }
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

/// The upsampling engine: output 0 holds every element of input 0 twice (out[2i] = out[2i + 1] =
/// in[i]), the engine of an output at the time ratio 2/1.
anira_status ANIRA_CALL upsample_process(const anira_engine_ctx* ctx,
                                         void* /*prepared*/,
                                         void* /*user_data*/) noexcept {
    const anira_tensor& in = ctx->inputs[0];
    const anira_tensor& out = ctx->outputs[0];
    const auto* source = static_cast<const float*>(anira_tensor_data(&in, ANIRA_DTYPE_F32));
    auto* target = static_cast<float*>(anira_tensor_data(&out, ANIRA_DTYPE_F32));
    const size_t count = anira_test::elements_of(in);
    if (source == nullptr || target == nullptr || anira_test::elements_of(out) != 2 * count) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    for (size_t i = 0; i < count; ++i) {
        target[2 * i] = source[i];
        target[(2 * i) + 1] = source[i];
    }
    return ANIRA_OK;
}

/// Whether the gated engine's calls may run; while not, each waits in process.
std::atomic<bool> g_gate_open{true};
/// The gated engine's calls waiting at the closed gate right now.
std::atomic<size_t> g_gate_waiting{0};

/// Waits in an engine's process while the gate is closed, counted in g_gate_waiting.
void wait_at_gate() noexcept {
    if (g_gate_open.load(std::memory_order_acquire)) { return; }
    g_gate_waiting.fetch_add(1, std::memory_order_acq_rel);
    while (!g_gate_open.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    g_gate_waiting.fetch_sub(1, std::memory_order_acq_rel);
}

/// The gated engine: the pass-through, or the ones engine of a generator, behind g_gate_open.
/// Each gated call's continuity words (anira_engine_ctx::sequence, its
/// ANIRA_ENGINE_CALL_DISCONTINUITY bit), in the order the calls ran.
std::mutex g_continuity_mutex;
std::vector<std::pair<uint32_t, bool>> g_continuity;

anira_status ANIRA_CALL gated_process(const anira_engine_ctx* ctx,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
    wait_at_gate();
    {
        const std::scoped_lock lock(g_continuity_mutex);
        g_continuity.emplace_back(ctx->sequence,
                                  (ctx->flags & ANIRA_ENGINE_CALL_DISCONTINUITY) != 0U);
    }
    return user_data != nullptr ? ones_process(ctx, nullptr, nullptr)
                                : anira_test::passthrough(*ctx);
}

/// What an engine of make_engine() computes.
enum class Body { PassThrough, Difference, Ones, Upsample, GatedPassThrough, GatedOnes };

/// A new engine object under anira.v2.custom of `body`, with per-call lengths and, but for the
/// gated engines (worker only: they wait), the real-time promise. The caller owns the handle.
anira_custom_engine* make_engine(Body body) {
    anira_engine_desc desc = anira_test::passthrough_desc(k_per_call_flags);
    if (body == Body::Difference) { desc.process = &difference_process; }
    if (body == Body::Ones) { desc.process = &ones_process; }
    if (body == Body::Upsample) { desc.process = &upsample_process; }
    if (body == Body::GatedPassThrough || body == Body::GatedOnes) {
        desc.process = &gated_process;
        desc.flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
        static int ones_marker = 0;
        desc.user_data = body == Body::GatedOnes ? &ones_marker : nullptr;
    }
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
/// ordinary entry; every call delivers its block, `ratio` output samples per input sample. The
/// input stream from its sample `start` on. The output stream.
std::vector<float> stream(anira_handler* handler,
                          const std::vector<size_t>& blocks,
                          bool wait,
                          size_t ratio = 1,
                          size_t start = 0) {
    std::vector<float> output;
    size_t position = start;
    for (const size_t block : blocks) {
        std::vector<float> in(block);
        for (size_t i = 0; i < block; ++i) { in[i] = input_sample(position + i); }
        // On guarded pages, read-only from the call's return (#340): another writer faults.
        anira_test::GuardedFloats out(ratio * block, -1.0F);
        const std::array<int64_t, 2> extents{1, static_cast<int64_t>(block)};
        const std::array<int64_t, 2> out_extents{1, static_cast<int64_t>(ratio * block)};
        const Tensor source = Tensor::from_host(in.data(), ANIRA_DTYPE_F32, extents);
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, out_extents);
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
        out.seal();
        EXPECT_EQ(status, ANIRA_OK) << "the call of block " << block << " at " << position;
        EXPECT_EQ(delivered, ratio * block) << "the call of block " << block << " at " << position;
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
        anira_test::GuardedFloats out(block, -1.0F);  // read-only from the pop's return (#340)
        const std::array<int64_t, 2> extents{1, static_cast<int64_t>(block)};
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
        size_t delivered = 0;
        EXPECT_EQ(anira_handler_pop_data_wait(handler, &sink, 0, &delivered, ANIRA_WAIT_FOREVER),
                  ANIRA_OK)
            << "the pop of block " << block;
        out.seal();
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
        const anira_custom_engine* engine,
        Moves moves = Moves::Default)
        : m_processor(window_logger(m_log, moves))
        , m_handler(m_context,
                    model,
                    candidates,
                    std::span<const anira_processor_desc>(&m_processor, 1),
                    engine) {}

    /// Prepares under `contract`; what a warm-up pass logged moves to m_warm_up.
    void prepare(const ContractHandle& contract) {
        ASSERT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        m_warm_up = m_log.extents();
        m_log.clear();
    }

    std::vector<int64_t> m_warm_up;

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
// latency is what may wait, 15. Under a largest window of 64 a call of 512 runs eight windows,
// each shaped on the driver thread. RealtimeSanitizer checks the entries in its tree.
TEST(AbiCallWindows, InlineRunsEachCallsWindowsInsideTheCall) {
    const std::vector<size_t> blocks{1, 7, 512, 64, 3, 300, 16, 15, 1, 200, 511, 2};
    for (const auto& [smallest, largest] : {std::pair{int64_t{1}, int64_t{4096}},
                                            std::pair{int64_t{16}, int64_t{4096}},
                                            std::pair{int64_t{16}, int64_t{64}}}) {
        SCOPED_TRACE("window [" + std::to_string(smallest) + ", " + std::to_string(largest) + "]");
        const Legal legal{.m_first = smallest, .m_step = 1, .m_last = largest};
        anira_custom_engine* engine = make_engine(Body::PassThrough);
        {
            Rig rig(custom_flexible_model(legal, largest), custom_row(), engine);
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
            if (largest == 64) {
                EXPECT_EQ(std::ranges::count(expected, 64), 24)
                    << "512 and 511 split into eight windows of 64 each, 300 into four, 200 into "
                       "three, 64 is one";
            }
            expect_delayed(output, static_cast<size_t>(smallest - 1), input_sample);
            EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
        }
        anira_custom_engine_destroy(engine);
    }
}

// D22's plugin case through a real inline handler: windows of 64 to 4096 under host blocks of 64 to
// 512 on the quantum 64. Every block of the grid is a legal window, so each call runs one window of
// exactly its block and nothing waits: the handler reports a latency of 0 and delivers every block
// of a sequence of the grid's blocks in any order as the input itself, in the call that brings it.
TEST(AbiCallWindows, InlineAddsNoLatencyWhereEveryBlockIsALegalWindow) {
    const std::vector<size_t> blocks{512, 64, 128, 448, 64, 64, 320, 192, 512, 256, 384, 64};
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 4096};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 4096), custom_row(), engine);
        anira::Hard hard{.host_block_min = 64.0,
                         .host_block_max = 512.0,
                         .host_block_quantum = 64.0,
                         .host_rate = 1000.0,
                         .budget = std::chrono::duration<double, std::milli>(0.001)};
        hard.warmup = ANIRA_WARMUP_FIXED;
        hard.warmup_iterations = 0;
        hard.on_miss = ANIRA_MISS_ZEROS;
        hard.execution = ANIRA_EXECUTION_INLINE;
        ASSERT_NO_FATAL_FAILURE(rig.prepare(ContractHandle(hard)));
        EXPECT_EQ(anira_handler_get_latency(rig.m_handler.m_handler, 0), 0U);
        const std::vector<float> output = stream(rig.m_handler.m_handler, blocks, false);
        EXPECT_EQ(rig.m_log.extents(), std::vector<int64_t>(blocks.begin(), blocks.end()))
            << "every block its own window";
        expect_delayed(output, 0, input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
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

// The warm-up measures D34's three lengths, each with a pass of its own: the largest window a call
// runs first (63 elements waiting beside a block of 512 under a window [64, 4096], 575), which
// primes the engine for the largest (D33), then the smallest legal one, 64, then the legal one
// nearest their middle, 319; the processor's prepare record carries the largest.
TEST(AbiCallWindows, TheWarmUpMeasuresThreeLengthsAndThePrepareRecordTakesTheLargest) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(Legal{.m_first = 64}, 4096), custom_row(), engine);
        ContractHandle contract(anira::Hard{.host_block_min = 1.0,
                                            .host_block_max = 512.0,
                                            .host_rate = anira_test::k_rate,
                                            .budget = anira::Budget::measured()});
        contract.hard_warmup(ANIRA_WARMUP_FIXED, 3);
        contract.hard_execution(ANIRA_EXECUTION_WORKER);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(contract));
        EXPECT_EQ(rig.m_warm_up, (std::vector<int64_t>{575, 575, 575, 64, 64, 64, 319, 319, 319}));
        EXPECT_EQ(rig.m_log.m_template, 575);
    }
    anira_custom_engine_destroy(engine);
}

// An output at the time ratio 2/1 follows the anchor hop: each window of the input's T elements
// is one of 2T on the output, and the upsampled stream comes out whole, at the latency in the
// output's samples.
TEST(AbiCallWindows, AnOutputAtATimeRatioFollowsEachWindow) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::Upsample);
    {
        ModelConfig model;
        model.add_model_path(anira_test::k_custom, "custom-processor");
        model.input(flexible_tensor("in", false, 64, 256, 0, 0));
        model.output(flexible_tensor("out", false, 128, 512, 0, 0).time_ratio(2, 1));
        Rig rig(model, custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true, 2);
        std::vector<int64_t> expected = walk_windows(k_blocks, legal);
        for (int64_t& window : expected) { window *= 2; }
        EXPECT_EQ(rig.m_log.extents(), expected);
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), [](size_t n) {
            return input_sample(n / 2);
        });
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    anira_custom_engine_destroy(engine);
}

// A processor that moves the rings itself moves the chunk's hop, its model tensor's Time extent,
// and the stream comes out whole; one that moves a fixed hop of 64 meets anira's count check, which
// records ANIRA_ERROR_CONFIG at the first window of another length.
TEST(AbiCallWindows, AProcessorMovesTheChunksHop) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine, Moves::ChunksHop);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        EXPECT_EQ(rig.m_log.extents(), walk_windows(k_blocks, legal));
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
    }
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine, Moves::FixedHop);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        static_cast<void>(stream(rig.m_handler.m_handler, {64}, true));
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK)
            << "a window of 64 is the fixed hop";
        static_cast<void>(stream(rig.m_handler.m_handler, {100}, true, 1, 64));
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_ERROR_CONFIG)
            << "a window of 100 moved by 64";
    }
    anira_custom_engine_destroy(engine);
}

namespace {

/// Holds the gated engine's gate closed for its scope and opens it when the scope ends, whatever
/// a test's assertion did.
struct GateHeld {
    GateHeld() { g_gate_open.store(false, std::memory_order_release); }
    ~GateHeld() { g_gate_open.store(true, std::memory_order_release); }
    GateHeld(const GateHeld&) = delete;
    GateHeld& operator=(const GateHeld&) = delete;
    GateHeld(GateHeld&&) = delete;
    GateHeld& operator=(GateHeld&&) = delete;
};

/// One ordinary call per block, from input sample `start` on (a pop of each block for a
/// generator, `pop`), which may miss: the output stream.
std::vector<float> stream_missing(anira_handler* handler,
                                  const std::vector<size_t>& blocks,
                                  size_t start,
                                  bool pop) {
    std::vector<float> output;
    size_t position = start;
    for (const size_t block : blocks) {
        std::vector<float> in(block);
        for (size_t i = 0; i < block; ++i) { in[i] = input_sample(position + i); }
        anira_test::GuardedFloats out(block, -1.0F);  // read-only from the call's return (#340)
        const std::array<int64_t, 2> extents{1, static_cast<int64_t>(block)};
        const Tensor source = Tensor::from_host(in.data(), ANIRA_DTYPE_F32, extents);
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
        size_t delivered = 0;
        const anira_status status =
            pop ? anira_handler_pop_data(handler, &sink, 0, &delivered)
                : anira_handler_process(handler, &source, 0, &sink, 0, &delivered);
        out.seal();
        EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << status;
        output.insert(output.end(), out.begin(), out.end());
        position += block;
    }
    return output;
}

/// The model of a generator: a Static input and the Streamed output "out" of the window
/// [64, 256].
ModelConfig generator_model() {
    ModelConfig model;
    model.add_model_path(anira_test::k_custom, "custom-processor");
    model.input(anira_test::static_tensor("gain", {1}));
    model.output(flexible_tensor("out", false, 64, 256, 0, 0));
    return model;
}

}  // namespace

// Under overload every hop of the smallest anchor hop a call made ready is dropped and filled
// (ANIRA_ERROR_CAPACITY), whatever windows the calls run: while the engine is held, calls of 512
// run out of chunks; once it runs again every output sample is the stream at its latency or a
// fill (zeros), never a shifted one, and the stream is back at its latency. A generator drops the
// hops of its demand the same way.
TEST(AbiCallWindows, ADropUnderOverloadKeepsTheStreamAligned) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    for (const bool generator : {false, true}) {
        SCOPED_TRACE(generator ? "generator" : "input-driven");
        anira_custom_engine* engine =
            make_engine(generator ? Body::GatedOnes : Body::GatedPassThrough);
        {
            Rig rig(generator ? generator_model() : custom_flexible_model(legal, 256),
                    custom_row(),
                    engine);
            ASSERT_NO_FATAL_FAILURE(rig.prepare(
                range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
            {
                // The warm-up's calls run on no stream.
                const std::scoped_lock lock(g_continuity_mutex);
                g_continuity.clear();
            }
            anira_handler* h = rig.m_handler.m_handler;
            // Enough calls of two windows each to run out of the session's chunks, whatever the
            // latency over sequences of blocks (#330) sized them for.
            const std::vector<size_t> blocks((anira_handler_num_entries(h) / 2) + 6, 512);
            std::vector<float> output;
            {
                const GateHeld held;
                output = stream_missing(h, blocks, 0, generator);
                EXPECT_EQ(anira_handler_rt_error(h), ANIRA_ERROR_CAPACITY);
            }
            const std::vector<float> after =
                generator ? pop_stream(h, blocks)
                          : stream(h, blocks, true, 1, size_t{512} * blocks.size());
            output.insert(output.end(), after.begin(), after.end());
            // The same stream on read-only pages (#340): the macOS x86_64 single-process pass saw
            // a sample of the heap copy that was neither the stream nor a fill and read 0 a moment
            // later. The sealed copy cannot be written: where the heap copy and it disagree,
            // something wrote the heap behind the test; where a read of either changes, a read
            // went wrong.
            anira_test::GuardedFloats sealed(output.size(), 0.0F);
            std::ranges::copy(output, sealed.data());
            sealed.seal();
            const size_t latency = anira_handler_get_latency(h, 0);
            for (size_t n = 0; n < output.size(); ++n) {
                const float exact =
                    n < latency ? 0.0F : (generator ? 1.0F : input_sample(n - latency));
                const float got = output[n];
                ASSERT_TRUE(got == exact || got == 0.0F)
                    << "output sample " << n << " is " << got << ", the stream " << exact
                    << "; read again " << *static_cast<const volatile float*>(&output[n])
                    << ", the sealed copy " << sealed[n];
            }
            for (size_t n = output.size() - (size_t{4} * 512); n < output.size(); ++n) {
                ASSERT_EQ(output[n], generator ? 1.0F : input_sample(n - latency))
                    << "output sample " << n << ": back at the latency";
            }
            // The chunks' continuity (D32): their sequences count every chunk formed, 0 on,
            // dropped hops being none, and a break (the drop) comes ahead of at least one of them.
            const std::scoped_lock lock(g_continuity_mutex);
            std::vector<uint32_t> sequences;
            size_t breaks = 0;
            for (const auto& [sequence, discontinuity] : g_continuity) {
                sequences.push_back(sequence);
                breaks += discontinuity ? 1U : 0U;
            }
            std::ranges::sort(sequences);
            for (size_t k = 0; k < sequences.size(); ++k) {
                ASSERT_EQ(sequences[k], k) << "the chunks' sequence";
            }
            EXPECT_GE(breaks, 1U) << "a break ahead of the chunk after the dropped hops";
            // The processor sees the same in its post_process: each chunk's index once, the break.
            std::vector<uint32_t> seen;
            size_t seen_breaks = 0;
            for (const auto& [sequence, discontinuity] : rig.m_log.continuity()) {
                seen.push_back(sequence);
                seen_breaks += discontinuity ? 1U : 0U;
            }
            std::ranges::sort(seen);
            EXPECT_TRUE(std::ranges::adjacent_find(seen) == seen.end()) << "each chunk once";
            EXPECT_GE(seen_breaks, 1U) << "the processor sees the break";
        }
        anira_custom_engine_destroy(engine);
    }
}

// The continuity of a Hard stream's chunks, inline (every chunk runs inside its call, so each step
// is exact): the chunks count from 0, one each; a chunk whose pre_process fails completes as zeros
// without an inference, and the next one carries the break, its sequence counting on (the failed
// one was a chunk); a reset starts the count over at 0, and the processor's reset call, which
// runs on no chunk, reads 0 and no break. Every block is a legal window: one chunk per call.
TEST(AbiCallWindows, AHardChunkBehindAFailedPreProcessCarriesTheBreak) {
    const Legal legal{.m_first = 1, .m_step = 1, .m_last = 4096};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 4096), custom_row(), engine, Moves::FailOnce);
        ASSERT_NO_FATAL_FAILURE(
            rig.prepare(range_contract(1.0, 512.0, 1000.0, ANIRA_EXECUTION_INLINE, 0.001)));
        anira_handler* const h = rig.m_handler.m_handler;
        rig.m_log.m_fail_pre_at = 3;
        const auto calls = [h](size_t count) {
            std::vector<float> block(64, 0.5F);
            std::vector<float> out(64);
            const std::array<int64_t, 2> extents{1, 64};
            const Tensor source = Tensor::from_host(block.data(), ANIRA_DTYPE_F32, extents);
            const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
            for (size_t k = 0; k < count; ++k) {
                size_t delivered = 0;
                static_cast<void>(anira_handler_process(h, &source, 0, &sink, 0, &delivered));
                EXPECT_EQ(delivered, 64U) << "call " << k;
            }
        };
        calls(6);
        using Seen = std::vector<std::pair<uint32_t, bool>>;
        EXPECT_EQ(rig.m_log.continuity(),
                  (Seen{{0, false}, {1, false}, {2, false}, {4, true}, {5, false}}))
            << "chunk 3's pre_process failed: no inference, the break ahead of chunk 4";
        anira_handler_reset(h);
        rig.m_log.clear();
        calls(3);
        EXPECT_EQ(rig.m_log.continuity(), (Seen{{0, false}, {1, false}, {2, false}}))
            << "a reset starts the count over";
        ASSERT_EQ(rig.m_log.m_resets, 2U) << "the reset of the prepare's stream and of the reset's";
        for (size_t k = 0; k < 2; ++k) {
            EXPECT_EQ(rig.m_log.m_reset_continuity.at(k), std::make_pair(uint32_t{0}, false))
                << "reset " << k;
        }
    }
    anira_custom_engine_destroy(engine);
}

// A reset while chunks of the stream before it are still in flight: their structs keep the time
// stamps the new stream numbers its own chunks with, and a drop of the new stream owes its fills
// to the new stream's youngest chunk, never to a stale struct of the same stamp (whose fills its
// reclaim would lose, the output then short of them for good). With the engine held, calls of 256
// (one window each) fill all structs but two; a reset; the new stream's chunks take the two, and
// the next call finds none and drops its hops. Once the engine runs, every output sample after
// the reset is the stream at its latency or a fill, never a shifted one, and back at its latency.
TEST(AbiCallWindows, ADropAfterAResetOwesItsFillsToTheNewStream) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::GatedPassThrough);
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_WORKER, 0.1)));
        anira_handler* h = rig.m_handler.m_handler;
        const size_t structs = h->m_manager->session().m_struct_pool.size();
        ASSERT_GE(structs, 4U) << "two stale structs below the new stream's two";
        constexpr size_t k_block = 256;
        const size_t reset_at = (structs - 2) * k_block;
        std::vector<float> output;
        {
            const GateHeld held;
            // Every inference thread inside the engine with a chunk of the old stream before the
            // reset: none is left to dequeue the rest, which would complete them as stale at once
            // and free their structs before the new stream's calls. One call per thread, each
            // waited into the engine before the next: a later call misses a block, and a thread
            // still free would pass the chunks of the missed blocks over (#338), completing them.
            const size_t threads =
                std::min(anira::Core::get_group_size(anira::scheduler::ThreadGroup::Realtime),
                         structs - 2);
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            for (size_t thread = 0; thread < threads; ++thread) {
                static_cast<void>(stream_missing(h, {k_block}, thread * k_block, false));
                while (g_gate_waiting.load(std::memory_order_acquire) < thread + 1 &&
                       std::chrono::steady_clock::now() < until) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
            }
            ASSERT_GE(g_gate_waiting.load(std::memory_order_acquire), threads);
            static_cast<void>(stream_missing(h,
                                             std::vector<size_t>(structs - 2 - threads, k_block),
                                             threads * k_block,
                                             false));
            anira_handler_reset(h);
            output = stream_missing(h, std::vector<size_t>(3, k_block), reset_at, false);
            EXPECT_EQ(anira_handler_rt_error(h), ANIRA_ERROR_CAPACITY) << "the third call dropped";
        }
        const std::vector<float> after =
            stream(h, std::vector<size_t>(16, k_block), true, 1, reset_at + (3 * k_block));
        output.insert(output.end(), after.begin(), after.end());
        const size_t latency = anira_handler_get_latency(h, 0);
        for (size_t n = 0; n < output.size(); ++n) {
            const float exact = n < latency ? 0.0F : input_sample(reset_at + n - latency);
            ASSERT_TRUE(output[n] == exact || output[n] == 0.0F)
                << "output sample " << n << " after the reset is " << output[n] << ", the stream "
                << exact;
        }
        for (size_t n = output.size() - (size_t{4} * k_block); n < output.size(); ++n) {
            ASSERT_EQ(output[n], input_sample(reset_at + n - latency))
                << "output sample " << n << " after the reset: back at the latency";
        }
    }
    anira_custom_engine_destroy(engine);
}

namespace {

/// The windows each call of `blocks` runs, by the rule (walk_windows), per call.
std::vector<size_t> windows_per_call(const std::vector<size_t>& blocks, const Legal& legal) {
    std::vector<size_t> counts;
    std::vector<size_t> prefix;
    size_t before = 0;
    for (const size_t block : blocks) {
        prefix.push_back(block);
        const size_t total = walk_windows(prefix, legal).size();
        counts.push_back(total - before);
        before = total;
    }
    return counts;
}

/// The offers the inference threads took off the queue so far, served or dropped.
uint64_t offers_taken() {
    using anira::scheduler::InferenceThread;
    using anira::scheduler::RunList;
    return RunList::num_offers_served() + RunList::num_offers_dropped();
}

}  // namespace

// Under hybrid execution a call of several windows shares them with the inference threads: every
// window but the first of such a call is offered (served or dropped by an inference thread, once
// each), the windows are the rule's (in the order their threads finish them), and the stream is
// the input delayed by the latency.
TEST(AbiCallWindows, HybridSharesTheWindowsOfACall) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    anira_custom_engine* engine = make_engine(Body::PassThrough);
    {
        Rig rig(custom_flexible_model(legal, 256), custom_row(), engine);
        ASSERT_NO_FATAL_FAILURE(rig.prepare(
            range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_HYBRID, 0.1)));
        const uint64_t taken = offers_taken();
        const std::vector<float> output = stream(rig.m_handler.m_handler, k_blocks, true);
        std::vector<int64_t> extents = rig.m_log.extents();
        std::vector<int64_t> expected = walk_windows(k_blocks, legal);
        std::ranges::sort(extents);
        std::ranges::sort(expected);
        EXPECT_EQ(extents, expected);
        expect_delayed(output, anira_handler_get_latency(rig.m_handler.m_handler, 0), input_sample);
        EXPECT_EQ(anira_handler_rt_error(rig.m_handler.m_handler), ANIRA_OK);
        uint64_t offers = 0;
        for (const size_t count : windows_per_call(k_blocks, legal)) {
            offers += count >= 2 ? count - 1 : 0;
        }
        ASSERT_GT(offers, 0U);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (offers_taken() - taken < offers && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(offers_taken() - taken, offers);
    }
    anira_custom_engine_destroy(engine);
}

// Under hybrid execution an ordinary call waits by the driver ratio only where it shares, a call
// of two windows or more: a block of 130 runs one window (it holds two hops of the smallest anchor
// hop, 64) and does not wait; a block of 512 runs two windows and does. The same for a generator's
// pops.
TEST(AbiCallWindows, AHybridCallWaitsWhereItFormsSeveralWindows) {
    const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
    for (const bool generator : {false, true}) {
        SCOPED_TRACE(generator ? "generator" : "input-driven");
        anira_custom_engine* engine = make_engine(generator ? Body::Ones : Body::PassThrough);
        {
            Rig rig(generator ? generator_model() : custom_flexible_model(legal, 256),
                    custom_row(),
                    engine);
            ASSERT_NO_FATAL_FAILURE(rig.prepare(
                range_contract(1.0, 512.0, anira_test::k_rate, ANIRA_EXECUTION_HYBRID, 0.1)));
            anira_handler* h = rig.m_handler.m_handler;
            const anira::InferenceManager& manager = *h->m_manager;
            // A call that collects everything ahead of each probe: nothing is in flight then.
            const auto flush = [&](size_t start) {
                if (generator) {
                    static_cast<void>(pop_stream(h, {64}));
                } else {
                    static_cast<void>(stream(h, {64}, true, 1, start));
                }
            };
            flush(0);
            const uint64_t waits = manager.ratio_waits();
            static_cast<void>(stream_missing(h, {130}, 64, generator));
            EXPECT_EQ(manager.ratio_waits(), waits) << "one window: no wait";
            flush(194);
            static_cast<void>(stream_missing(h, {512}, 258, generator));
            EXPECT_EQ(manager.ratio_waits(), waits + 1) << "two windows: the ratio's wait";
        }
        anira_custom_engine_destroy(engine);
    }
}

// A forced hybrid of a flexible window resolves by the windows a call runs, not by the hops of the
// smallest it holds: under a window [1, 4096] every block of [1, 512] is one window, so no call has
// a second inference to share and the handler runs inline, with the Info record that says so; under
// a window [16, 64] a call of 512 runs eight windows and stays hybrid.
TEST(AbiCallWindows, AForcedHybridResolvesByTheWindowsACallRuns) {
    for (const auto& [largest, resolved] : {std::pair{int64_t{4096}, ANIRA_EXECUTION_INLINE},
                                            std::pair{int64_t{64}, ANIRA_EXECUTION_HYBRID}}) {
        SCOPED_TRACE("window up to " + std::to_string(largest));
        const int64_t smallest = largest == 64 ? 16 : 1;
        anira_custom_engine* engine = make_engine(Body::PassThrough);
        {
            const anira_test::Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
            anira_test::RecordCollector collector;
            anira_test::Handler handler(
                context,
                custom_flexible_model(Legal{.m_first = smallest, .m_last = largest}, largest),
                custom_row(),
                {},
                engine);
            // 1 kHz, as InlineRunsEachCallsWindowsInsideTheCall: the inline it resolves to fits.
            ASSERT_EQ(
                handler.prepare(range_contract(1.0, 512.0, 1000.0, ANIRA_EXECUTION_HYBRID, 0.001)),
                ANIRA_OK)
                << handler.m_err.message;
            EXPECT_EQ(anira_handler_get_execution(handler.m_handler), resolved);
#ifdef ENABLE_LOGGING
            const size_t records = anira_test::count_records(collector,
                                                             "execution hybrid resolves to inline",
                                                             "native");
            if (resolved == ANIRA_EXECUTION_HYBRID) {
                EXPECT_EQ(records, 0U);
            } else {
                ASSERT_EQ(records, 1U);
                const std::string message =
                    anira_test::find_record(collector,
                                            "execution hybrid resolves to inline",
                                            "native")
                        .m_message;
                EXPECT_NE(message.find("runs two inferences"), std::string::npos) << message;
                EXPECT_NE(message.find("1 at most"), std::string::npos) << message;
            }
#endif
        }
        anira_custom_engine_destroy(engine);
    }
}

// A processor may reset the stream from a chunk's pre_process (anira_handler_reset is the driver
// thread's): a generator's demand, emptied by the reset, is never taken below zero by the chunk
// being formed (with the decrement behind the pre_process it wrapped, and the next call's drop
// loop ran for good), and the reset's stale chunk completes as zeros outside the new stream, whose
// collection never waits for it. For a generator's pops and an input-driven stream's calls, under
// worker, inline and hybrid execution: every call returns. Under worker execution, whose latency
// here holds a block, the stream then runs again.
TEST(AbiCallWindows, EveryCallReturnsAfterAResetInsidePreProcess) {
    for (const bool generator : {true, false}) {
        for (const anira_execution execution :
             {ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE, ANIRA_EXECUTION_HYBRID}) {
            SCOPED_TRACE(std::string(generator ? "generator" : "input-driven") + ", execution " +
                         std::to_string(static_cast<int>(execution)));
            anira_custom_engine* engine = make_engine(generator ? Body::Ones : Body::PassThrough);
            {
                const Legal legal{.m_first = 64, .m_step = 1, .m_last = 256};
                Rig rig(generator ? generator_model() : custom_flexible_model(legal, 256),
                        custom_row(),
                        engine,
                        Moves::ResetOnce);
                // 1 kHz under inline, as InlineRunsEachCallsWindowsInsideTheCall.
                const bool inline_calls = execution == ANIRA_EXECUTION_INLINE;
                ASSERT_NO_FATAL_FAILURE(
                    rig.prepare(range_contract(1.0,
                                               512.0,
                                               inline_calls ? 1000.0 : anira_test::k_rate,
                                               execution,
                                               inline_calls ? 0.001 : 0.1)));
                anira_handler* h = rig.m_handler.m_handler;
                rig.m_log.m_reset = h;
                // One call of a block of 512, whatever its status: a worker or hybrid call waits
                // for every inference, an inline one is the ordinary entry.
                std::vector<float> in(512);
                std::vector<float> out(512, -1.0F);
                const std::array<int64_t, 2> extents{1, 512};
                const Tensor source = Tensor::from_host(in.data(), ANIRA_DTYPE_F32, extents);
                const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
                for (size_t call = 0; call < 4; ++call) {
                    for (size_t i = 0; i < in.size(); ++i) {
                        in[i] = input_sample((call * 512) + i);
                    }
                    size_t delivered = 0;
                    if (generator) {
                        static_cast<void>(inline_calls
                                              ? anira_handler_pop_data(h, &sink, 0, &delivered)
                                              : anira_handler_pop_data_wait(h,
                                                                            &sink,
                                                                            0,
                                                                            &delivered,
                                                                            ANIRA_WAIT_FOREVER));
                    } else {
                        static_cast<void>(
                            inline_calls
                                ? anira_handler_process(h, &source, 0, &sink, 0, &delivered)
                                : anira_handler_process_wait(h,
                                                             &source,
                                                             0,
                                                             &sink,
                                                             0,
                                                             &delivered,
                                                             ANIRA_WAIT_FOREVER));
                    }
                }
                EXPECT_TRUE(rig.m_log.m_reset_done);
                if (execution == ANIRA_EXECUTION_WORKER) {
                    // Every sample of either stream is above 0.
                    EXPECT_GT(out.back(), 0.0F) << "the stream runs again";
                }
            }
            anira_custom_engine_destroy(engine);
        }
    }
}

namespace {

/// The slow engine: the pass-through after a busy wait of 7.5 ms and 0.15 ms per element of the
/// window (D34's line; busy, so that no platform's timer tick lengthens it), behind the gated
/// engines' gate (g_gate_open), worker only.
anira_status ANIRA_CALL slow_process(const anira_engine_ctx* ctx,
                                     void* /*prepared*/,
                                     void* /*user_data*/) noexcept {
    wait_at_gate();
    const auto elements = static_cast<double>(anira_test::elements_of(ctx->inputs[0]));
    const auto until = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                           std::chrono::duration<double, std::milli>(7.5 + (0.15 * elements)));
    while (std::chrono::steady_clock::now() < until) {}
    return anira_test::passthrough(*ctx);
}

/// A new engine object under anira.v2.custom of the slow engine. The caller owns the handle.
anira_custom_engine* make_slow_engine() {
    anira_engine_desc desc = anira_test::passthrough_desc(ANIRA_ENGINE_FLAG_DYNAMIC_TIME);
    desc.process = &slow_process;
    anira_custom_engine* engine = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_custom_engine_create(anira_test::k_custom, &desc, &engine, &err), ANIRA_OK)
        << err.message;
    return engine;
}

/// What prepare_burst() found: the reported latency, and whether the figures count on each call
/// collecting what it formed (HardStream::m_calls_collect_what_they_form).
struct Burst {
    size_t m_latency = 0;
    bool m_collects = false;
};

/// The burst cases' rig, prepared (#330): windows of 32 to 256 on the quantum 32 and host blocks of
/// 128 to 384 on the quantum 32 at 1000 Hz, the slow engine (measured by the warm-up), one
/// inference thread and a driver ratio of 1/4. At the engine's own times every call's windows, run
/// from an idle pool, end inside the call's own wait, so the figures count on each call collecting
/// what it formed, and the reported latency (352 samples) lets the stream's first block of 256 need
/// nothing and its next of 128 need the first's window. A machine that runs the warm-up a fifth
/// slower or more (a loaded sanitizer leg) measures the session out of that regime.
Burst prepare_burst(Rig& rig) {
    anira::Hard hard{.host_block_min = 128.0,
                     .host_block_max = 384.0,
                     .host_block_quantum = 32.0,
                     .host_rate = 1000.0,
                     .budget = anira::Budget::measured()};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 2;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_WORKER;
    hard.driver_ratio = 0.25;
    rig.prepare(ContractHandle(hard));
    return {.m_latency = anira_handler_get_latency(rig.m_handler.m_handler, 0),
            .m_collects = anira_test::session_of(rig.m_handler.m_handler)
                              ->hard_stream()
                              .m_calls_collect_what_they_form};
}

/// How the burst period's blocks are called: the ordinary process, the process twin waiting at
/// most the driver ratio's share of the block, or a push and a pop of the same block.
enum class BurstCall { Process, ProcessWait, PushPop };

/// Streams `blocks` of the input stream, a block per call as `how` says, each delivering its
/// block. The output stream.
std::vector<float> burst_stream(anira_handler* handler,
                                const std::vector<size_t>& blocks,
                                BurstCall how) {
    if (how == BurstCall::Process) { return stream(handler, blocks, false); }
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
        if (how == BurstCall::PushPop) {
            EXPECT_EQ(anira_handler_push_data(handler, &source, 0), ANIRA_OK)
                << "the push at " << position;
            EXPECT_EQ(anira_handler_pop_data(handler, &sink, 0, &delivered), ANIRA_OK)
                << "the pop at " << position;
        } else {
            // The ratio's share of the block's period: a quarter of a millisecond per sample.
            const double timeout_ms = static_cast<double>(block) / 4.0;
            EXPECT_EQ(
                anira_handler_process_wait(handler, &source, 0, &sink, 0, &delivered, timeout_ms),
                ANIRA_OK)
                << "the call at " << position;
        }
        EXPECT_EQ(delivered, block) << "the call at " << position;
        output.insert(output.end(), out.begin(), out.end());
        position += block;
    }
    return output;
}

/// The burst period of 256 and then 128 samples at once, as `how` calls them: the second needs the
/// first's window of 256 (about 46 ms) within its own wait of 32 ms. Had the first returned at
/// once, the second would miss; the first waits for its window instead, and the second delivers the
/// input behind the latency. A warm-up measured out of that regime (prepare_burst()) skips.
void expect_burst_delivered(BurstCall how) {
    anira_custom_engine* engine = make_slow_engine();
    Burst burst;
    {
        Rig rig(custom_flexible_model(Legal{.m_first = 32, .m_step = 1, .m_last = 256}, 256, 32),
                custom_row(),
                engine);
        burst = prepare_burst(rig);
        if (burst.m_collects && burst.m_latency >= 256 && burst.m_latency < 384) {
            anira_handler* handler = rig.m_handler.m_handler;
            expect_delayed(burst_stream(handler, {256, 128}, how), burst.m_latency, input_sample);
            EXPECT_EQ(anira_handler_rt_error(handler), ANIRA_OK);
        }
    }
    anira_custom_engine_destroy(engine);
    if (!burst.m_collects || burst.m_latency < 256 || burst.m_latency >= 384) {
        GTEST_SKIP() << "the warm-up measured the session out of the regime (latency "
                     << burst.m_latency << ", collects " << burst.m_collects << ")";
    }
}

}  // namespace

// A burst host's period of 256 and 128 samples at a stream's start through a real worker handler
// (#330, expect_burst_delivered()): the first call needs nothing at the reported latency and waits
// for its window, which the second needs within its shorter wait; the second delivers.
TEST(AbiCallWindows, AFirstCallCollectsItsWindowBeforeTheNextCallOfItsPeriod) {
    expect_burst_delivered(BurstCall::Process);
}

// The same period through the process twin with a finite timeout, the ratio's share of each block.
TEST(AbiCallWindows, AWaitTwinCollectsItsWindowBeforeTheNextCallOfItsPeriod) {
    expect_burst_delivered(BurstCall::ProcessWait);
}

// The same period through the ordinary push and pop: the pop after the first push forms nothing
// and needs nothing, and waits for the window the push formed (a push never waits), so the pop
// after the second push finds it collected.
TEST(AbiCallWindows, APopCollectsWhatThePushBeforeItFormed) {
    expect_burst_delivered(BurstCall::PushPop);
}

// A call that waits for its own window past its block (#330) and reaches its deadline first: its
// block deliverable, the call is no miss. The first call of 256 samples needs nothing; its window
// is held at the gate, so the call waits its whole share of the block (64 ms) and returns
// ANIRA_OK with the latency's silence, and rt_error stays clear. A warm-up measured out of the
// regime (the figures not counting on the call's wait, or its block needing the window) skips.
TEST(AbiCallWindows, ADeadlineThatEndsTheWaitForACallsOwnWindowIsNoMiss) {
    anira_custom_engine* engine = make_slow_engine();
    Burst burst;
    {
        Rig rig(custom_flexible_model(Legal{.m_first = 32, .m_step = 1, .m_last = 256}, 256, 32),
                custom_row(),
                engine);
        burst = prepare_burst(rig);
        if (burst.m_collects && burst.m_latency >= 256) {
            anira_handler* handler = rig.m_handler.m_handler;
            std::vector<float> output;
            std::chrono::steady_clock::duration waited{};
            {
                const GateHeld held;
                const auto start = std::chrono::steady_clock::now();
                output = stream(handler, {256}, false);
                waited = std::chrono::steady_clock::now() - start;
            }
            EXPECT_GE(waited, std::chrono::milliseconds(60)) << "the call waited for its window";
            expect_delayed(output, burst.m_latency, input_sample);
            EXPECT_EQ(anira_handler_rt_error(handler), ANIRA_OK);
        }
    }
    anira_custom_engine_destroy(engine);
    if (!burst.m_collects || burst.m_latency < 256) {
        GTEST_SKIP() << "the warm-up measured the session out of the regime (latency "
                     << burst.m_latency << ", collects " << burst.m_collects << ")";
    }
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
