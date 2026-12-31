// Streamed jobs cut into windows (#346, the ViewChunker of D1): a job of a model with a Streamed
// anchor is a complete stretch of its stream (D5), cut into windows at the effective maximum on
// the anchor hops' grid (D3), each window a view of the job's memory, in place where it conforms
// and staged otherwise (D10); generators and analysers; the processor's views
// (anira_processor_input_view, _output_view) and the default bodies under an Async contract.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "handler_support.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;
using anira_test::Context;
using anira_test::custom_candidates;
using anira_test::custom_model;
using anira_test::GateEngine;
using anira_test::Handler;

// ---- the memory of a job ---------------------------------------------------------------------

/// Elements of type T on a 64-byte boundary (the plans' buffer alignment), zeroed.
template <class T>
class Aligned {
public:
    explicit Aligned(size_t count)
        : m_count(count)
        , m_data(static_cast<T*>(
              ::operator new(std::max<size_t>(count, 1) * sizeof(T), std::align_val_t{64}))) {
        std::memset(m_data, 0, std::max<size_t>(count, 1) * sizeof(T));
    }
    ~Aligned() { ::operator delete(m_data, std::align_val_t{64}); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
    Aligned(Aligned&&) = delete;
    Aligned& operator=(Aligned&&) = delete;

    T* data() noexcept { return m_data; }
    T& operator[](size_t i) noexcept { return m_data[i]; }
    size_t size() const noexcept { return m_count; }

private:
    size_t m_count;
    T* m_data;
};

/// A packed host tensor of the given shape and dtype over `data`.
anira_tensor host(void* data, std::initializer_list<int64_t> extents, anira_dtype dtype) {
    anira_tensor tensor{};
    const std::vector<int64_t> shape(extents);
    anira_tensor_init_host(&tensor, data, dtype, static_cast<uint32_t>(shape.size()), shape.data());
    return tensor;
}

anira_tensor host(float* data, std::initializer_list<int64_t> extents) {
    return host(data, extents, ANIRA_DTYPE_F32);
}

/// The empty tensor: a slot the job leaves out.
anira_tensor empty_tensor() {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, 0};
    anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// The input stream every test feeds: distinct values, none of them 0.
float sample(size_t n) {
    return static_cast<float>((n % 997) + 1) / 1024.0F;
}

/// Waits for a ticket's job to end; its status (ANIRA_TICKET_PENDING at the timeout).
anira_ticket_status wait_ended(const anira_handler* handler, anira_ticket ticket) {
    return anira_handler_ticket_wait(handler, ticket, 10000.0);
}

anira_ticket_info info_of(const anira_handler* handler, anira_ticket ticket) {
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    EXPECT_EQ(anira_handler_ticket_info(handler, ticket, &info), ANIRA_OK);
    return info;
}

// ---- the models ------------------------------------------------------------------------------

/// A Streamed tensor of `channels` channels, [Channel, Time] (`interleaved`: [Time, Channel]),
/// whose window is [window_min, window_max] with `overlap`, on `quantum`'s grid.
TensorSpec stream(const char* name,
                  int64_t channels,
                  int64_t window_min,
                  int64_t window_max,
                  int64_t overlap,
                  bool interleaved = false,
                  int64_t quantum = 0) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    const int64_t time = window_min == window_max ? window_min : ANIRA_DYNAMIC;
    if (interleaved) {
        spec.axis(0, ANIRA_AXIS_TIME, time).axis(1, ANIRA_AXIS_CHANNEL, channels);
    } else {
        spec.axis(0, ANIRA_AXIS_CHANNEL, channels).axis(1, ANIRA_AXIS_TIME, time);
    }
    spec.window(window_min, window_max, overlap);
    if (quantum > 0) { spec.window_quantum(quantum); }
    return spec;
}

/// A filter over the receptive field, the model every Streamed test runs: per channel, output
/// element j of a window of hop H is sum over m of in[overlap + j - m] / (m + 1), m from 0 to the
/// input's overlap (the window's history), so that a window's output depends on its overlap. The
/// Time axis of both tensors is `time_axis`; the output has no overlap. Behind the gate: every call
/// records its input's Time extent, and the calls inside process at once.
class FilterEngine : public GateEngine {
public:
    explicit FilterEngine(size_t time_axis = 1, uint32_t flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME)
        : m_time_axis(time_axis) {
        m_flags = flags;
    }

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const int inside = m_inside.fetch_add(1) + 1;
        int most = m_most_inside.load();
        while (inside > most && !m_most_inside.compare_exchange_weak(most, inside)) {}
        const anira_tensor& in = ctx.inputs[0];
        const anira_tensor& out = ctx.outputs[0];
        const float* x = anira_tensor_data_f32(&in);
        float* y = anira_tensor_data_f32(&out);
        if (x == nullptr || y == nullptr) {
            m_inside.fetch_sub(1);
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const size_t channel_axis = 1 - m_time_axis;
        const auto window = static_cast<size_t>(in.shape[m_time_axis]);
        const auto hop = static_cast<size_t>(out.shape[m_time_axis]);
        const auto channels = static_cast<size_t>(in.shape[channel_axis]);
        const size_t overlap = window - hop;
        {
            const std::scoped_lock lock(m_mutex);
            if (m_windows.size() < m_windows.capacity()) { m_windows.push_back(window); }
            if (m_continuity.size() < m_continuity.capacity()) {
                m_continuity.emplace_back(ctx.sequence,
                                          (ctx.flags & ANIRA_ENGINE_CALL_DISCONTINUITY) != 0U);
            }
        }
        const auto at = [&](size_t t, size_t c, size_t extent) {
            return m_time_axis == 1 ? (c * extent) + t : (t * channels) + c;
        };
        for (size_t c = 0; c < channels; ++c) {
            for (size_t j = 0; j < hop; ++j) {
                float sum = 0.0F;
                for (size_t m = 0; m <= overlap; ++m) {
                    sum += x[at(overlap + j - m, c, window)] / static_cast<float>(m + 1);
                }
                y[at(j, c, hop)] = sum;
            }
        }
        m_inside.fetch_sub(1);
        return ANIRA_OK;
    }

    /// The Time extents of the inputs of the calls so far, in their order.
    std::vector<size_t> windows() const {
        const std::scoped_lock lock(m_mutex);
        return m_windows;
    }

    /// Each call's continuity words so far (anira_engine_ctx::sequence and its
    /// ANIRA_ENGINE_CALL_DISCONTINUITY bit), in the order the calls ran; and forgetting them.
    std::vector<std::pair<uint32_t, bool>> continuity() const {
        const std::scoped_lock lock(m_mutex);
        return m_continuity;
    }
    void forget_continuity() {
        const std::scoped_lock lock(m_mutex);
        m_continuity.clear();
    }

    std::atomic<int> m_inside{0};
    std::atomic<int> m_most_inside{0};

private:
    size_t m_time_axis;
    mutable std::mutex m_mutex;
    std::vector<size_t> m_windows = [] {
        std::vector<size_t> windows;
        windows.reserve(1024);
        return windows;
    }();
    std::vector<std::pair<uint32_t, bool>> m_continuity = [] {
        std::vector<std::pair<uint32_t, bool>> continuity;
        continuity.reserve(1024);
        return continuity;
    }();
};

/// The filter's output over a whole stream of `n` elements per channel (the reference): the
/// stream with zero history before its first element, element n of the output from elements n to
/// n - overlap of the input.
std::vector<float> filtered(const std::vector<float>& x, size_t overlap) {
    std::vector<float> y(x.size(), 0.0F);
    for (size_t n = 0; n < x.size(); ++n) {
        float sum = 0.0F;
        for (size_t m = 0; m <= overlap && m <= n; ++m) {
            sum += x[n - m] / static_cast<float>(m + 1);
        }
        y[n] = sum;
    }
    return y;
}

/// The filter model: a Streamed input of `channels` channels, window `window` with `overlap`
/// (a flexible [window, window_max] where window_max is above it, on `quantum`'s grid), a
/// Streamed output of the hop, no overlap, following it 1:1.
ModelConfig filter_model(int64_t window,
                         int64_t overlap,
                         int64_t channels = 1,
                         bool interleaved = false,
                         int64_t window_max = 0,
                         int64_t quantum = 0,
                         uint32_t max_instances = 2) {
    ModelConfig model = custom_model(max_instances);
    const int64_t largest = window_max > 0 ? window_max : window;
    model.input(stream("in", channels, window, largest, overlap, interleaved, quantum));
    TensorSpec out = stream("out",
                            channels,
                            window - overlap,
                            largest == ANIRA_UNBOUNDED ? ANIRA_UNBOUNDED : largest - overlap,
                            0,
                            interleaved);
    out.time_ratio(1, 1);
    model.output(out);
    return model;
}

/// An Async contract, REALTIME 50, with the given parallel, window_max and edge cost.
ContractHandle async_contract(uint32_t parallel = 0,
                              std::optional<int64_t> window_max = {},
                              std::optional<anira_edge_class> edge_cost = {}) {
    anira::Async async;
    async.parallel = parallel;
    async.window_max = window_max;
    async.edge_cost = edge_cost;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    return ContractHandle(async);
}

/// The engine (declared first, so the handler goes first) and a handler of `model` over it,
/// prepared under `contract`.
struct Rig {
    Rig(const Context& context,
        const ModelConfig& model,
        const ContractHandle& contract,
        size_t time_axis = 1,
        std::span<const anira_processor_desc> processors = {})
        : m_engine(time_axis)
        , m_handler(context, model, m_candidates, processors, m_engine.engine()) {
        m_status = m_handler.prepare(contract);
    }
    ~Rig() { m_engine.m_open.store(true); }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    FilterEngine m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

/// Submits one job of an input and an output tensor; the ticket, or ANIRA_TICKET_INVALID with
/// `status` set.
anira_ticket submit(anira_handler* handler,
                    const anira_tensor& in,
                    const anira_tensor& out,
                    const anira_job_options* options = nullptr,
                    anira_status* status = nullptr) {
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    const anira_status result =
        anira_handler_submit(handler, &in, 1, &out, 1, options, -1.0, nullptr, &ticket);
    if (status != nullptr) { *status = result; }
    return ticket;
}

/// Job options with the given head trim of the one output and tail flush.
struct Options {
    Options(int64_t trim, bool flush, anira_pad_policy pad = ANIRA_PAD_REJECT) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_head_trim(m_options, 1, &trim), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_tail_flush(m_options, flush ? 1U : 0U), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_pad(m_options, pad), ANIRA_OK);
    }
    ~Options() { anira_job_options_destroy(m_options); }
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
    Options(Options&&) = delete;
    Options& operator=(Options&&) = delete;

    anira_job_options* m_options = nullptr;
};

// ============================================================================================
// The raw stream against the Hard path
// ============================================================================================

// The raw stream (no head trim, no tail flush) of a job is the model's stream with zero history
// before the job: what a Hard handler of the same model streams after its buffering, sample for
// sample. The Hard twin runs worker calls that wait for every inference; its output is the raw
// stream delayed by its reported latency (the model declares none of its own). A length that is
// no multiple of the hop: the job's last window runs past its end on zeros.
TEST(AbiJobWindows, TheRawStreamEqualsTheHardPathsFirstSamples) {
    constexpr int64_t k_window = 64;
    constexpr int64_t k_overlap = 16;
    constexpr int64_t k_hop = k_window - k_overlap;
    constexpr size_t k_length = 1000;
    const ModelConfig model = filter_model(k_window, k_overlap);
    const Context context;

    // The Hard twin: blocks of one hop.
    FilterEngine hard_engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler hard(context, model, candidates, {}, hard_engine.engine());
    anira::Hard contract{.host_block_min = static_cast<double>(k_hop),
                         .host_block_max = static_cast<double>(k_hop),
                         .host_rate = 48000.0};
    contract.execution = ANIRA_EXECUTION_WORKER;
    ASSERT_EQ(hard.prepare(ContractHandle(contract)), ANIRA_OK) << hard.m_err.message;
    const size_t latency = anira_handler_get_latency(hard.m_handler, 0);
    const size_t blocks = (k_length + latency + k_hop - 1) / k_hop;
    std::vector<float> hard_out;
    for (size_t block = 0; block < blocks; ++block) {
        std::vector<float> in(k_hop);
        for (size_t i = 0; i < k_hop; ++i) { in[i] = sample((block * k_hop) + i); }
        std::vector<float> out(k_hop, -1.0F);
        const anira_tensor source = host(in.data(), {1, k_hop});
        const anira_tensor sink = host(out.data(), {1, k_hop});
        size_t delivered = 0;
        ASSERT_EQ(anira_handler_process_wait(hard.m_handler,
                                             &source,
                                             0,
                                             &sink,
                                             0,
                                             &delivered,
                                             ANIRA_WAIT_FOREVER),
                  ANIRA_OK);
        hard_out.insert(hard_out.end(), out.begin(), out.end());
    }

    // The Async job: the first k_length samples, the raw stream.
    const Rig rig(context, model, async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    const Options raw(0, false);
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, k_length}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info info = info_of(rig.get(), ticket);
    const uint32_t windows = (k_length + k_hop - 1) / k_hop;
    EXPECT_EQ(info.chunks, windows);
    EXPECT_EQ(info.chunks_done, windows);
    EXPECT_EQ(info.chunks_in_order, windows);
    for (size_t n = 0; n < k_length; ++n) {
        ASSERT_EQ(out[n], hard_out[n + latency]) << "sample " << n << ", Hard latency " << latency;
    }
    // And the stream it is: the filter over the input with zero history.
    std::vector<float> x(k_length);
    for (size_t i = 0; i < k_length; ++i) { x[i] = sample(i); }
    const std::vector<float> want = filtered(x, k_overlap);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_FLOAT_EQ(out[n], want[n]) << "sample " << n; }
    anira_handler_ticket_close(rig.get(), ticket);
}

// A head trim of -1 drops each output's own latency, and the tail flush runs the stream on past the
// job's end until the trimmed destination is complete: the output input-aligned. A trim without a
// flush leaves the destination's tail that no window wrote zeros.
TEST(AbiJobWindows, AHeadTrimAndATailFlushAlignTheOutput) {
    constexpr int64_t k_window = 32;
    constexpr int64_t k_trim = 20;
    constexpr size_t k_length = 200;
    const Context context;
    const Rig rig(context, filter_model(k_window, 0), async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    for (const bool flush : {true, false}) {
        Aligned<float> out(k_length);
        const Options options(k_trim, flush);
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, k_length}),
                                           host(out.data(), {1, k_length}),
                                           options.m_options);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        // The flush adds the trim's elements to the stream: (200 + 20) / 32, rounded up.
        EXPECT_EQ(info_of(rig.get(), ticket).chunks, 7U);
        for (size_t n = 0; n < k_length; ++n) {
            const float want = n + k_trim < k_length ? sample(n + k_trim) : 0.0F;
            // Without a flush the stream ends at 7 windows * 32 = 224 >= 200 + 20 here too; a
            // shorter stream leaves zeros (below).
            ASSERT_EQ(out[n], want)
                << "sample " << n << (flush ? " with" : " without") << " a flush";
        }
        anira_handler_ticket_close(rig.get(), ticket);
    }
    // A trim the stream does not reach without a flush: 64 elements, a window of 32, a trim of 40:
    // the windows write 64 - 40 = 24 elements, the rest of the destination is zeros.
    Aligned<float> short_in(64);
    Aligned<float> short_out(64);
    for (size_t i = 0; i < 64; ++i) {
        short_in[i] = sample(i);
        short_out[i] = -1.0F;
    }
    const Options unflushed(40, false);
    const anira_ticket ticket = submit(rig.get(),
                                       host(short_in.data(), {1, 64}),
                                       host(short_out.data(), {1, 64}),
                                       unflushed.m_options);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < 64; ++n) {
        ASSERT_EQ(short_out[n], n < 24 ? sample(n + 40) : 0.0F) << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), ticket);
}

/// A delay of `delay` elements inside the receptive field: element j of the output is element
/// overlap + j - delay of the input window, so the model's stream is its input `delay` elements
/// late (the output's declared latency).
class Delay : public GateEngine {
public:
    explicit Delay(int64_t delay) : m_delay(delay) { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const int64_t hop = ctx.outputs[0].shape[1];
        const int64_t overlap = ctx.inputs[0].shape[1] - hop;
        for (int64_t j = 0; j < hop; ++j) { y[j] = x[overlap + j - m_delay]; }
        return ANIRA_OK;
    }

private:
    int64_t m_delay;
};

// A head trim of -1 drops each output's own latency (its spec's), and the tail flush runs the
// stream on until the destination is complete: a model that delays its stream by its declared
// latency returns the job's input, aligned with it, to the last sample.
TEST(AbiJobWindows, ATrimOfItsLatencyAlignsTheOutputWithTheInput) {
    constexpr int64_t k_delay = 10;
    const Context context;
    Delay engine(k_delay);
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 48, 48, 16));
    TensorSpec delayed = stream("out", 1, 32, 32, 0);
    delayed.time_ratio(1, 1).latency(k_delay);
    model.output(delayed);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = 250;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    const Options aligned(-1, true);
    const anira_ticket ticket = submit(handler.m_handler,
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, k_length}),
                                       aligned.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    // (250 + 10) / 32, rounded up.
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 9U);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    anira_handler_ticket_close(handler.m_handler, ticket);
}

// ============================================================================================
// Views in place or staged (D10)
// ============================================================================================

// The staged counts follow the conformance rule: a window is the job's memory in place where it
// lies inside the job, on the plan's boundary, as a run of packed memory (a mono [1, T] tensor, an
// interleaved [T, C] one); a window that starts ahead of the job (its zero history) or runs past
// its end, and every window of a planar tensor or of a channel-major [C, T] one, is staged.
TEST(AbiJobWindows, TheStagedCountsFollowTheConformanceRule) {
    const Context context;
    // Hops of 64 float elements (256 bytes, on the 64-byte boundary).
    constexpr int64_t k_hop = 64;
    constexpr size_t k_length = 10 * k_hop;
    struct Case {
        const char* m_name;
        int64_t m_channels;
        bool m_interleaved;
        bool m_planar;
        int64_t m_overlap;
        uint32_t m_inputs_staged;  ///< of the 10 windows
        uint32_t m_outputs_staged;
    };
    const std::array<Case, 6> cases{{
        {.m_name = "mono",
         .m_channels = 1,
         .m_interleaved = false,
         .m_planar = false,
         .m_overlap = 0,
         .m_inputs_staged = 0,
         .m_outputs_staged = 0},
        {.m_name = "mono with an overlap",
         .m_channels = 1,
         .m_interleaved = false,
         .m_planar = false,
         .m_overlap = 16,
         .m_inputs_staged = 1,
         .m_outputs_staged = 0},  // the first window's history
        {.m_name = "interleaved",
         .m_channels = 2,
         .m_interleaved = true,
         .m_planar = false,
         .m_overlap = 0,
         .m_inputs_staged = 0,
         .m_outputs_staged = 0},
        {.m_name = "interleaved with an overlap",
         .m_channels = 2,
         .m_interleaved = true,
         .m_planar = false,
         .m_overlap = 16,
         .m_inputs_staged = 1,
         .m_outputs_staged = 0},
        {.m_name = "channel-major",
         .m_channels = 2,
         .m_interleaved = false,
         .m_planar = false,
         .m_overlap = 0,
         .m_inputs_staged = 10,
         .m_outputs_staged = 10},
        {.m_name = "planar",
         .m_channels = 2,
         .m_interleaved = false,
         .m_planar = true,
         .m_overlap = 0,
         .m_inputs_staged = 10,
         .m_outputs_staged = 10},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.m_name);
        const Rig rig(context,
                      filter_model(k_hop + c.m_overlap, c.m_overlap, c.m_channels, c.m_interleaved),
                      async_contract(),
                      c.m_interleaved ? 0 : 1);
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        const auto channels = static_cast<size_t>(c.m_channels);
        Aligned<float> in(channels * k_length);
        Aligned<float> out(channels * k_length);
        Aligned<float> in_plane(k_length);
        Aligned<float> out_plane(k_length);
        // Channel c's sample n.
        const auto value = [](size_t ch, size_t n) {
            return sample(n) + (static_cast<float>(ch) * 10.0F);
        };
        anira_tensor input{};
        anira_tensor output{};
        std::array<void*, 2> in_planes{in.data(), in_plane.data()};
        std::array<void*, 2> out_planes{out.data(), out_plane.data()};
        const std::array<int64_t, 2> planar_shape{c.m_channels, static_cast<int64_t>(k_length)};
        if (c.m_planar) {
            anira_tensor_init_host_planar(&input,
                                          static_cast<const void*>(in_planes.data()),
                                          2,
                                          ANIRA_DTYPE_F32,
                                          2,
                                          planar_shape.data());
            anira_tensor_init_host_planar(&output,
                                          static_cast<const void*>(out_planes.data()),
                                          2,
                                          ANIRA_DTYPE_F32,
                                          2,
                                          planar_shape.data());
            for (size_t n = 0; n < k_length; ++n) {
                in[n] = value(0, n);
                in_plane[n] = value(1, n);
            }
        } else if (c.m_interleaved) {
            input = host(in.data(), {static_cast<int64_t>(k_length), c.m_channels});
            output = host(out.data(), {static_cast<int64_t>(k_length), c.m_channels});
            for (size_t n = 0; n < k_length; ++n) {
                for (size_t ch = 0; ch < channels; ++ch) { in[(n * channels) + ch] = value(ch, n); }
            }
        } else {
            input = host(in.data(), {c.m_channels, static_cast<int64_t>(k_length)});
            output = host(out.data(), {c.m_channels, static_cast<int64_t>(k_length)});
            for (size_t ch = 0; ch < channels; ++ch) {
                for (size_t n = 0; n < k_length; ++n) { in[(ch * k_length) + n] = value(ch, n); }
            }
        }
        const Options raw(0, false);
        const anira_ticket ticket = submit(rig.get(), input, output, raw.m_options);
        ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        const anira_ticket_info info = info_of(rig.get(), ticket);
        EXPECT_EQ(info.chunks, 10U);
        EXPECT_EQ(info.input_copies, c.m_inputs_staged);
        EXPECT_EQ(info.output_copies, c.m_outputs_staged);
        // Every channel the filter of its own stream.
        for (size_t ch = 0; ch < channels; ++ch) {
            std::vector<float> x(k_length);
            for (size_t n = 0; n < k_length; ++n) { x[n] = value(ch, n); }
            const std::vector<float> want = filtered(x, static_cast<size_t>(c.m_overlap));
            for (size_t n = 0; n < k_length; ++n) {
                const float got = c.m_planar        ? (ch == 0 ? out[n] : out_plane[n])
                                  : c.m_interleaved ? out[(n * channels) + ch]
                                                    : out[(ch * k_length) + n];
                ASSERT_FLOAT_EQ(got, want[n]) << "channel " << ch << ", sample " << n;
            }
        }
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// Under the edge cost ANIRA_EDGE_ZERO_COPY a job whose every window binds in place runs; one with
// a window that would be staged is refused at submit, naming why.
TEST(AbiJobWindows, ZeroCopyRefusesAJobWithAStagedWindow) {
    const Context context;
    const Rig rig(context, filter_model(64, 0), async_contract(0, {}, ANIRA_EDGE_ZERO_COPY));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(640);
    Aligned<float> out(640);
    const Options raw(0, false);
    const anira_ticket ticket =
        submit(rig.get(), host(in.data(), {1, 640}), host(out.data(), {1, 640}), raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(rig.get(), ticket).input_copies, 0U);
    EXPECT_EQ(info_of(rig.get(), ticket).output_copies, 0U);
    anira_handler_ticket_close(rig.get(), ticket);
    // 600 elements: the last window runs past the job's end.
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 600}),
                     host(out.data(), {1, 600}),
                     raw.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
}

// ============================================================================================
// Windows at the effective maximum (D3)
// ============================================================================================

// A contract window_max cuts a long job of a flexible window into legal windows: every window but
// the last at the largest legal window under the cap, the last at the next legal one at or above
// what is left, each a multiple of the quantum within the spec's window; the output is the
// filter's over the whole stream.
TEST(AbiJobWindows, AContractWindowMaxCutsALongJobIntoLegalWindows) {
    constexpr int64_t k_overlap = 8;
    constexpr int64_t k_quantum = 16;
    constexpr size_t k_length = 1000;
    const Context context;
    // The input window [32, 4096] on 16's grid with an overlap of 8; the contract caps it at 270:
    // the largest legal window below is 256 (a hop of 248).
    const Rig rig(context,
                  filter_model(32, k_overlap, 1, false, 4096, k_quantum),
                  async_contract(0, 270));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length);
    std::vector<float> x(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = x[i] = sample(i); }
    const Options raw(0, false);
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, k_length}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    // 1000 = 4 * 248 + 8: four windows of 256, the last hop the next legal at or above 8 (24: a
    // window of 32).
    const std::vector<size_t> windows = rig.m_engine.windows();
    ASSERT_EQ(windows.size(), 5U);
    std::vector<size_t> sorted = windows;
    std::ranges::sort(sorted);
    EXPECT_EQ(sorted, (std::vector<size_t>{32, 256, 256, 256, 256}));
    for (const size_t window : windows) {
        EXPECT_LE(window, 270U);
        EXPECT_EQ(window % k_quantum, 0U);
    }
    EXPECT_EQ(info_of(rig.get(), ticket).chunks, 5U);
    const std::vector<float> want = filtered(x, k_overlap);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_FLOAT_EQ(out[n], want[n]) << "sample " << n; }
    anira_handler_ticket_close(rig.get(), ticket);
}

// A job within the largest window runs in one shot, at its own length where that is a legal one;
// a job whose length is no legal window is refused (ANIRA_PAD_REJECT, the default) or padded with
// zeros up to the next legal one (ANIRA_PAD_ZEROS), its output trimmed back.
TEST(AbiJobWindows, AJobWithinOneWindowRunsInOneShot) {
    const Context context;
    const Rig rig(context, filter_model(16, 0, 1, false, 4096, 16), async_contract(0, 4096));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(256);
    Aligned<float> out(256);
    for (size_t i = 0; i < 256; ++i) { in[i] = sample(i); }
    const Options raw(0, false);
    const anira_ticket exact =
        submit(rig.get(), host(in.data(), {1, 208}), host(out.data(), {1, 208}), raw.m_options);
    ASSERT_NE(exact, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), exact), ANIRA_TICKET_DONE);
    EXPECT_EQ(rig.m_engine.windows(), (std::vector<size_t>{208}));
    EXPECT_EQ(info_of(rig.get(), exact).chunks, 1U);
    anira_handler_ticket_close(rig.get(), exact);

    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 200}),
                     host(out.data(), {1, 200}),
                     raw.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "200 is off the window quantum's grid";

    const Options padded(0, false, ANIRA_PAD_ZEROS);
    std::fill_n(out.data(), 256, -1.0F);
    const anira_ticket zeros =
        submit(rig.get(), host(in.data(), {1, 200}), host(out.data(), {1, 200}), padded.m_options);
    ASSERT_NE(zeros, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), zeros), ANIRA_TICKET_DONE);
    EXPECT_EQ(rig.m_engine.windows().back(), 208U);
    for (size_t n = 0; n < 200; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    EXPECT_EQ(out[200], -1.0F) << "the padded window's tail stays out of the destination";
    anira_handler_ticket_close(rig.get(), zeros);
}

// ============================================================================================
// Parallel windows, cancel
// ============================================================================================

// A stateless model's windows run in parallel: a job of several windows on a handler of parallel
// 2 holds two calls inside the engine at once; with parallel 1 never more than one.
TEST(AbiJobWindows, AStatelessModelsWindowsRunInParallel) {
    const Context context(3);
    for (const uint32_t parallel : {2U, 1U}) {
        SCOPED_TRACE(parallel);
        Rig rig(context, filter_model(64, 0, 1, false, 64, 0, 2), async_contract(parallel));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        rig.m_engine.m_open.store(false);
        Aligned<float> in(size_t{64} * 8);
        Aligned<float> out(size_t{64} * 8);
        const Options raw(0, false);
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, int64_t{64} * 8}),
                                           host(out.data(), {1, int64_t{64} * 8}),
                                           raw.m_options);
        ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (rig.m_engine.m_in_process.load() < static_cast<int>(parallel) &&
               std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_EQ(rig.m_engine.m_in_process.load(), static_cast<int>(parallel));
        rig.m_engine.m_open.store(true);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_LE(rig.m_engine.m_most_inside.load(), static_cast<int>(parallel));
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// A cancel stops a job at its next window: the windows that ran wrote their part of the
// destination, the rest end without an inference, and the ticket ends CANCELLED with the done
// prefix of the windows that ran.
TEST(AbiJobWindows, ACancelStopsAJobAtItsNextWindow) {
    const Context context;
    Rig rig(context, filter_model(64, 0), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    rig.m_engine.m_open.store(false);
    Aligned<float> in(size_t{64} * 6);
    Aligned<float> out(size_t{64} * 6);
    for (size_t i = 0; i < size_t{64} * 6; ++i) {
        in[i] = sample(i);
        out[i] = -1.0F;
    }
    const Options raw(0, false);
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, int64_t{64} * 6}),
                                       host(out.data(), {1, int64_t{64} * 6}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (rig.m_engine.m_in_process.load() < 1 && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), ticket), ANIRA_OK);
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
    const anira_ticket_info info = info_of(rig.get(), ticket);
    EXPECT_EQ(info.chunks, 6U);
    EXPECT_EQ(info.chunks_done, 1U);
    EXPECT_EQ(info.chunks_in_order, 1U);
    for (size_t n = 0; n < 64; ++n) {
        ASSERT_EQ(out[n], in[n]) << "the first window's sample " << n;
    }
    for (size_t n = 64; n < size_t{64} * 6; ++n) {
        ASSERT_EQ(out[n], -1.0F) << "an unrun window, " << n;
    }
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// Generators and analysers
// ============================================================================================

/// The generator's engine: every element of output 0 is element 0 of input 0 (a Static value)
/// plus the call's index.
class Generator : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* value = anira_tensor_data_f32(&ctx.inputs[0]);
        float* out = anira_tensor_data_f32(&ctx.outputs[0]);
        if (value == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        for (size_t i = 0; i < anira_test::elements_of(ctx.outputs[0]); ++i) { out[i] = *value; }
        return ANIRA_OK;
    }
};

// A generator (a Static input, a Streamed output) runs as many windows as its destination's extent
// needs, the anchor being its output: every element the Static value.
TEST(AbiJobWindows, AGeneratorFillsItsDestination) {
    const Context context;
    Generator engine;
    ModelConfig model = custom_model(1);
    model.input(anira_test::static_tensor("value", {1}));
    model.output(stream("out", 1, 32, 32, 0));
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    Aligned<float> value(1);
    value[0] = 0.25F;
    Aligned<float> out(100);
    const anira_tensor in = host(value.data(), {1});
    const anira_tensor sink = host(out.data(), {1, 100});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(
        anira_handler_submit(handler.m_handler, &in, 1, &sink, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 4U);
    for (size_t n = 0; n < 100; ++n) { ASSERT_EQ(out[n], 0.25F) << "sample " << n; }
    anira_handler_ticket_close(handler.m_handler, ticket);
}

// Under ANIRA_EDGE_ZERO_COPY a generator's destination binds in place where every window lies
// inside the part its job writes (up to the stream's end, less the trim) or wholly outside it: a
// trim of one hop without a flush over 96 elements runs in place, its last hop's place zeros; over
// 100 the last window would cross the written part's end (68), which stages it: refused.
TEST(AbiJobWindows, ZeroCopyTakesTheWrittenPartOfAGeneratorsDestination) {
    const Context context;
    Generator engine;
    ModelConfig model = custom_model(1);
    model.input(anira_test::static_tensor("value", {1}));
    model.output(stream("out", 1, 32, 32, 0));
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract(0, {}, ANIRA_EDGE_ZERO_COPY)), ANIRA_OK)
        << handler.m_err.message;
    Aligned<float> value(1);
    value[0] = 0.25F;
    Aligned<float> out(128);
    std::fill_n(out.data(), 128, -1.0F);
    const anira_tensor in = host(value.data(), {1});
    const Options trimmed(32, false);
    const anira_tensor fits = host(out.data(), {1, 96});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &in,
                                   1,
                                   &fits,
                                   1,
                                   trimmed.m_options,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).output_copies, 0U);
    for (size_t n = 0; n < 64; ++n) { ASSERT_EQ(out[n], 0.25F) << "sample " << n; }
    for (size_t n = 64; n < 96; ++n) { ASSERT_EQ(out[n], 0.0F) << "sample " << n; }
    EXPECT_EQ(out[96], -1.0F) << "nothing past the destination";
    anira_handler_ticket_close(handler.m_handler, ticket);

    const anira_tensor crosses = host(out.data(), {1, 100});
    EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                   &in,
                                   1,
                                   &crosses,
                                   1,
                                   trimmed.m_options,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_ERROR_CONFIG);
}

/// The analyser's engine: output 0 (a Static [1]) is the sum of input 0's window.
class Analyser : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* in = anira_tensor_data_f32(&ctx.inputs[0]);
        float* sum = anira_tensor_data_f32(&ctx.outputs[0]);
        if (in == nullptr || sum == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        *sum = 0.0F;
        for (size_t i = 0; i < anira_test::elements_of(ctx.inputs[0]); ++i) { *sum += in[i]; }
        return ANIRA_OK;
    }
};

// An analyser (a Streamed input, a Static output) runs the windows of its input, and its Static
// output holds the job's last window's value: the sum of the job's last hop and the zeros past
// its end.
TEST(AbiJobWindows, AnAnalysersStaticOutputHoldsTheLastWindowsValue) {
    const Context context;
    Analyser engine;
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 32, 32, 0));
    model.output(anira_test::static_tensor("sum", {1}));
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    Aligned<float> in(100);
    float want = 0.0F;
    for (size_t i = 0; i < 100; ++i) {
        in[i] = 1.0F + static_cast<float>(i);
        if (i >= 96) { want += in[i]; }
    }
    Aligned<float> sum(1);
    const anira_tensor source = host(in.data(), {1, 100});
    const anira_tensor sink = host(sum.data(), {1});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &source,
                                   1,
                                   &sink,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 4U);
    EXPECT_EQ(sum[0], want);
    anira_handler_ticket_close(handler.m_handler, ticket);
}

// ============================================================================================
// The processor's views (anira_processor_input_view, _output_view)
// ============================================================================================

/// What the converting processor saw.
struct Seen {
    std::atomic<int> m_inputs{0};
    std::atomic<int> m_offset_above_zero{0};
    std::atomic<int> m_static_refused{0};
};

/// pre_process: the int16 view of input 0 into the f32 model end (x / 32768) at the view's offset,
/// zeros elsewhere being anira's.
anira_status ANIRA_CALL convert_in(const anira_processor_ctx* ctx,
                                   void* /*prepared*/,
                                   void* user_data) noexcept {
    auto& seen = *static_cast<Seen*>(user_data);
    anira_tensor view{};
    int64_t offset = -1;
    if (anira_processor_input_view(ctx, 0, &view, &offset) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    anira_tensor model_end{};
    if (anira_processor_input_tensor(ctx, 0, &model_end) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    seen.m_inputs.fetch_add(1);
    if (offset > 0) { seen.m_offset_above_zero.fetch_add(1); }
    if (view.dtype != ANIRA_DTYPE_I16) { return ANIRA_ERROR_INTERNAL; }
    const auto* x =
        reinterpret_cast<const int16_t*>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            static_cast<const unsigned char*>(view.handle.host.ptr) + view.byte_offset);
    float* y = anira_tensor_data_f32(&model_end);
    if (y == nullptr) { return ANIRA_ERROR_INTERNAL; }
    for (int64_t i = 0; i < view.shape[1]; ++i) {
        y[offset + i] = static_cast<float>(x[i]) / 32768.0F;
    }
    return ANIRA_OK;
}

/// post_process: the f32 model end of output 0 into its int16 view (y * 32768).
anira_status ANIRA_CALL convert_out(const anira_processor_ctx* ctx,
                                    void* /*prepared*/,
                                    void* /*user_data*/) noexcept {
    anira_tensor view{};
    int64_t offset = -1;
    if (anira_processor_output_view(ctx, 0, &view, &offset) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    anira_tensor model_end{};
    if (anira_processor_output_tensor(ctx, 0, &model_end) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    const float* y = anira_tensor_data_f32(&model_end);
    auto* x = reinterpret_cast<int16_t*>(  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        static_cast<unsigned char*>(view.handle.host.ptr) + view.byte_offset);
    if (y == nullptr) { return ANIRA_ERROR_INTERNAL; }
    for (int64_t i = 0; i < view.shape[1]; ++i) {
        x[i] = static_cast<int16_t>(std::lround(y[offset + i] * 32768.0F));
    }
    return ANIRA_OK;
}

// A processor that fills pre_process and post_process reads its views and converts the slots it
// fills: an int16 host stream through a float model, the views in the host's dtype (anira
// converts nothing), every window staged.
TEST(AbiJobWindows, AProcessorReadingItsViewsConvertsASlotItFills) {
    const Context context;
    Seen seen;
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.user_data = &seen;
    desc.pre_process = &convert_in;
    desc.post_process = &convert_out;
    // A window of 48 with an overlap of 16 (the first window's view at offset 16) whose model
    // passes its hop through (the filter of no overlap would not: here the output is the last hop
    // of the input window, the filter's first tap).
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 48, 48, 16));
    TensorSpec output = stream("out", 1, 32, 32, 0);
    output.time_ratio(1, 1);
    model.output(output);
    class Hop : public GateEngine {
    public:
        anira_status run(const anira_engine_ctx& ctx) noexcept override {
            const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
            float* y = anira_tensor_data_f32(&ctx.outputs[0]);
            if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            for (int64_t j = 0; j < 32; ++j) { y[j] = x[16 + j]; }
            return ANIRA_OK;
        }
    } engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, std::span(&desc, 1), engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = size_t{32} * 5;
    Aligned<int16_t> in(k_length);
    Aligned<int16_t> out(k_length);
    for (size_t i = 0; i < k_length; ++i) {
        in[i] = static_cast<int16_t>(static_cast<int>((i * 37) % 2000) - 1000);
    }
    const anira_tensor source = host(in.data(), {1, k_length}, ANIRA_DTYPE_I16);
    const anira_tensor sink = host(out.data(), {1, k_length}, ANIRA_DTYPE_I16);
    const Options raw(0, false);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &source,
                                   1,
                                   &sink,
                                   1,
                                   raw.m_options,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    const anira_ticket_info info = info_of(handler.m_handler, ticket);
    EXPECT_EQ(info.chunks, 5U);
    EXPECT_EQ(info.input_copies, 5U) << "the processor moves every window's view";
    EXPECT_EQ(info.output_copies, 5U);
    EXPECT_EQ(seen.m_inputs.load(), 5);
    EXPECT_EQ(seen.m_offset_above_zero.load(), 1) << "the first window's history";
    anira_handler_ticket_close(handler.m_handler, ticket);
}

/// pre_process and post_process that call the default bodies (call super), counting the calls.
std::atomic<int> g_super_calls{0};

anira_status ANIRA_CALL super_pre(const anira_processor_ctx* ctx, void*, void*) noexcept {
    g_super_calls.fetch_add(1);
    return anira_processor_default_pre_process(ctx);
}

anira_status ANIRA_CALL super_post(const anira_processor_ctx* ctx, void*, void*) noexcept {
    g_super_calls.fetch_add(1);
    return anira_processor_default_post_process(ctx);
}

// The default bodies work under an Async contract: a processor that fills both phases and calls
// them gets the filter's output, every window staged (the processor owns the phase).
TEST(AbiJobWindows, TheDefaultBodiesMoveTheViews) {
    const Context context;
    g_super_calls.store(0);
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.pre_process = &super_pre;
    desc.post_process = &super_post;
    const Rig rig(context, filter_model(64, 16), async_contract(), 1, std::span(&desc, 1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    constexpr size_t k_length = size_t{48} * 7;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length);
    std::vector<float> x(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = x[i] = sample(i); }
    const Options raw(0, false);
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, k_length}),
                                       raw.m_options);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    const std::vector<float> want = filtered(x, 16);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_FLOAT_EQ(out[n], want[n]) << "sample " << n; }
    EXPECT_EQ(g_super_calls.load(), 14);
    EXPECT_EQ(info_of(rig.get(), ticket).input_copies, 7U);
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// Time ratios, state across windows, a prepare beside a running window
// ============================================================================================

/// A decimator: element j of output 0 is element 2j of input 0 (an output of half the rate).
class Decimator : public GateEngine {
public:
    Decimator() { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        for (size_t j = 0; j < anira_test::elements_of(ctx.outputs[0]); ++j) { y[j] = x[2 * j]; }
        return ANIRA_OK;
    }
};

// A Streamed output that follows the anchor by a time ratio of 1/2 runs half the anchor's extent:
// its destination is the job's extent by the ratio, every window writes half its hop.
TEST(AbiJobWindows, AnOutputFollowsTheAnchorByItsTimeRatio) {
    const Context context;
    Decimator engine;
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 64, 64, 0));
    TensorSpec half = stream("out", 1, 32, 32, 0);
    half.time_ratio(1, 2);
    model.output(half);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = 300;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length / 2);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    const Options raw(0, false);
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(handler.m_handler,
                     host(in.data(), {1, k_length}),
                     host(out.data(), {1, k_length}),
                     raw.m_options,
                     &status),
              ANIRA_TICKET_INVALID)
        << "an output of the anchor's extent, not half of it";
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    const anira_ticket ticket = submit(handler.m_handler,
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, k_length / 2}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 5U);
    for (size_t j = 0; j < k_length / 2; ++j) { ASSERT_EQ(out[j], in[2 * j]) << "sample " << j; }
    anira_handler_ticket_close(handler.m_handler, ticket);
}

/// A stateful stream: element j of output 0 is input 0's plus the state's first element, which
/// every inference counts up by one.
class Counting : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* state_in = anira_tensor_data_f32(&ctx.inputs[1]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        float* state_out = anira_tensor_data_f32(&ctx.outputs[1]);
        if (x == nullptr || state_in == nullptr || y == nullptr || state_out == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        for (size_t j = 0; j < anira_test::elements_of(ctx.outputs[0]); ++j) {
            y[j] = x[j] + state_in[0];
        }
        state_out[0] = state_in[0] + 1.0F;
        return ANIRA_OK;
    }
};

std::atomic<int> g_resets{0};

void ANIRA_CALL count_reset(const anira_processor_ctx* /*ctx*/, void*, void*) noexcept {
    g_resets.fetch_add(1);
}

// A stateful model's windows run one at a time, in order, the state carried from window to
// window within a job: window k sees k earlier inferences of its job. A NEW job starts over (the
// processor's reset once per job, ahead of its first window); a CONTINUE job carries on.
TEST(AbiJobWindows, AStatefulModelsWindowsCarryTheStateInOrder) {
    const Context context(3);
    Counting engine;
    ModelConfig model = custom_model(1);
    model.input(stream("in", 1, 16, 16, 0));
    TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 1);
    ASSERT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    model.input(state_in);
    TensorSpec out = stream("out", 1, 16, 16, 0);
    out.time_ratio(1, 1);
    model.output(out);
    TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 1);
    model.output(state_out);
    g_resets.store(0);
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.reset = &count_reset;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, std::span(&desc, 1), engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    // Three windows: a continued job of a stateful model's stream fits its ring (2 * parallel + 1
    // = 3 of its hops).
    constexpr size_t k_length = size_t{16} * 3;
    Aligned<float> in(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = static_cast<float>(i); }
    const anira_tensor none = empty_tensor();
    const auto run = [&](anira_job_stream stream, Aligned<float>& out) {
        anira_job_options* options = nullptr;
        EXPECT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_stream(options, stream), ANIRA_OK);
        const std::array<anira_tensor, 2> inputs{host(in.data(), {1, k_length}), none};
        const std::array<anira_tensor, 2> outputs{host(out.data(), {1, k_length}), none};
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                       inputs.data(),
                                       2,
                                       outputs.data(),
                                       2,
                                       options,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_OK);
        anira_job_options_destroy(options);
        EXPECT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(handler.m_handler, ticket);
    };
    Aligned<float> first(k_length);
    Aligned<float> second(k_length);
    Aligned<float> continued(k_length);
    run(ANIRA_JOB_STREAM_NEW, first);
    run(ANIRA_JOB_STREAM_NEW, second);
    run(ANIRA_JOB_STREAM_CONTINUE, continued);
    for (size_t i = 0; i < k_length; ++i) {
        const size_t index = i / 16;  // the window of sample i
        const auto window = static_cast<float>(index);
        ASSERT_EQ(first[i], in[i] + window) << "sample " << i;
        ASSERT_EQ(second[i], in[i] + window) << "a NEW job starts over, sample " << i;
        ASSERT_EQ(continued[i], in[i] + 3.0F + window) << "a CONTINUE job carries on, " << i;
    }
    EXPECT_EQ(g_resets.load(), 2) << "the processor's reset once per NEW job";
}

/// What a job's on_end saw: its calls and its status.
struct Ended {
    std::atomic<int> m_calls{0};
    std::atomic<int> m_status{-1};
};

void ANIRA_CALL record_end(anira_handler* /*handler*/,
                           anira_ticket /*ticket*/,
                           anira_ticket_status status,
                           void* user_data) ANIRA_NONBLOCKING {
    auto& ended = *static_cast<Ended*>(user_data);
    ended.m_status.store(status);
    ended.m_calls.fetch_add(1);
}

/// Waits until `count` calls are inside `engine`'s process (10 s at most).
void wait_inside(const GateEngine& engine, int count) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (engine.m_in_process.load() < count && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// A prepare while a window of a job runs: the windows no pick claimed end skipped, the running one
// is waited for and ends the job (CANCELLED, its on_end on the inference thread), and the handler
// prepares and runs a job again.
TEST(AbiJobWindows, APrepareBesideARunningWindowEndsTheJob) {
    const Context context;
    // Ahead of the handler: a job's on_end may run after a wait saw its end, until the handler's
    // destroy returns.
    Ended ended;
    Rig rig(context, filter_model(64, 0), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    rig.m_engine.m_open.store(false);
    Aligned<float> in(size_t{64} * 8);
    Aligned<float> out(size_t{64} * 8);
    const Options raw(0, false);
    ASSERT_EQ(anira_job_options_set_on_end(raw.m_options, &record_end, &ended), ANIRA_OK);
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, int64_t{64} * 8}),
                                       host(out.data(), {1, int64_t{64} * 8}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    wait_inside(rig.m_engine, 1);
    // The window stays inside the engine well past the quiesce's claim of the windows left.
    std::thread opener([&rig] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        rig.m_engine.m_open.store(true);
    });
    EXPECT_EQ(rig.m_handler.prepare(async_contract(1)), ANIRA_OK) << rig.m_handler.m_err.message;
    opener.join();
    EXPECT_EQ(ended.m_calls.load(), 1);
    EXPECT_EQ(ended.m_status.load(), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(anira_handler_ticket_status(rig.get(), ticket), ANIRA_TICKET_FAILED)
        << "the ticket of the dropped table is stale";
    const anira_ticket again = submit(rig.get(),
                                      host(in.data(), {1, int64_t{64} * 8}),
                                      host(out.data(), {1, int64_t{64} * 8}),
                                      raw.m_options);
    ASSERT_EQ(wait_ended(rig.get(), again), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), again);
}

// A prepare that finds a job between two of its windows (window 0 ran, no window in flight) ends
// it there, without its on_end, as a queued one. One inference thread: window 0 runs, a second
// handler's job with an earlier deadline takes the thread, and the first handler prepares again
// while its job waits for window 1.
TEST(AbiJobWindows, APrepareBetweenTwoWindowsEndsTheJobWithoutItsOnEnd) {
    const Context context(1);
    Ended ended;  // ahead of the handlers, as every on_end's user_data
    Rig first(context, filter_model(64, 0), async_contract(1));
    Rig second(context, filter_model(64, 0), async_contract(1));
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_handler.m_err.message;
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_handler.m_err.message;
    first.m_engine.m_open.store(false);
    second.m_engine.m_open.store(false);
    Aligned<float> in(192);
    Aligned<float> out(192);
    const Options raw(0, false);
    ASSERT_EQ(anira_job_options_set_on_end(raw.m_options, &record_end, &ended), ANIRA_OK);
    const anira_ticket job =
        submit(first.get(), host(in.data(), {1, 192}), host(out.data(), {1, 192}), raw.m_options);
    ASSERT_NE(job, ANIRA_TICKET_INVALID);
    wait_inside(first.m_engine, 1);
    // The second handler's job, with a deadline: ahead of the first job's window 1 (none).
    Aligned<float> other_in(64);
    Aligned<float> other_out(64);
    const anira_tensor source = host(other_in.data(), {1, 64});
    const anira_tensor sink = host(other_out.data(), {1, 64});
    anira_ticket other = ANIRA_TICKET_INVALID;
    ASSERT_EQ(
        anira_handler_submit(second.get(), &source, 1, &sink, 1, nullptr, 10000.0, nullptr, &other),
        ANIRA_OK);
    first.m_engine.m_open.store(true);
    wait_inside(second.m_engine, 1);
    ASSERT_EQ(info_of(first.get(), job).chunks_done, 1U) << "window 0 ran, window 1 waits";

    ASSERT_EQ(first.m_handler.prepare(async_contract(1)), ANIRA_OK)
        << first.m_handler.m_err.message;
    EXPECT_EQ(ended.m_calls.load(), 0) << "no window in flight: no on_end";
    EXPECT_EQ(anira_handler_ticket_status(first.get(), job), ANIRA_TICKET_FAILED)
        << "the ticket of the dropped table is stale";
    second.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(second.get(), other), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(second.get(), other);
}

/// The stream plus one: element j of output 0 is element overlap + j of input 0, plus 1 (a model
/// whose output over the stream's zeros is not zeros).
class PlusOne : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const int64_t hop = ctx.outputs[0].shape[1];
        const int64_t overlap = ctx.inputs[0].shape[1] - hop;
        for (int64_t j = 0; j < hop; ++j) { y[j] = x[overlap + j] + 1.0F; }
        return ANIRA_OK;
    }
};

// With the tail flush off a trimmed destination's tail past the job's stream is zeros, whatever
// the windows' grid: the windows run past the job's end on zeros (a model that maps zeros to
// ones here), and none of that reaches the destination.
TEST(AbiJobWindows, WithoutAFlushTheTailPastTheStreamIsZeros) {
    const Context context;
    PlusOne engine;
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 64, 64, 0));
    TensorSpec out = stream("out", 1, 64, 64, 0);
    out.time_ratio(1, 1);
    model.output(out);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = 100;
    constexpr size_t k_trim = 10;
    Aligned<float> in(k_length);
    Aligned<float> dest(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    std::fill_n(dest.data(), k_length, -1.0F);
    const Options trimmed(k_trim, false);
    const anira_ticket ticket = submit(handler.m_handler,
                                       host(in.data(), {1, k_length}),
                                       host(dest.data(), {1, k_length}),
                                       trimmed.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n + k_trim < k_length; ++n) {
        ASSERT_EQ(dest[n], in[n + k_trim] + 1.0F) << "sample " << n;
    }
    for (size_t n = k_length - k_trim; n < k_length; ++n) {
        ASSERT_EQ(dest[n], 0.0F) << "sample " << n << " lies past the job's stream";
    }
    anira_handler_ticket_close(handler.m_handler, ticket);
}

/// What the view accessors answered in a phase (the last call's statuses), through the C++
/// wrappers (ProcessorContext::input_view, output_view), which answer as the C entries.
struct Answers {
    std::atomic<int> m_input_view{1};
    std::atomic<int> m_static_view{1};
    std::atomic<int> m_ring{1};
    std::atomic<int> m_output_view{1};
    std::atomic<int> m_output_ring{1};
    std::atomic<int> m_wrappers_agree{1};
};

anira_status ANIRA_CALL ask_views(const anira_processor_ctx* ctx,
                                  void* /*prepared*/,
                                  void* user_data) noexcept {
    auto& answers = *static_cast<Answers*>(user_data);
    const anira::ProcessorContext context(ctx);
    anira::Tensor view{};
    int64_t offset = 0;
    const anira_status viewed = context.input_view(0, view, offset);
    answers.m_input_view.store(viewed);
    anira_tensor raw{};
    int64_t raw_offset = 0;
    if (anira_processor_input_view(ctx, 0, &raw, &raw_offset) != viewed || offset != raw_offset ||
        view.shape[1] != raw.shape[1]) {
        answers.m_wrappers_agree.store(0);
    }
    if (ctx->num_inputs > 1) { answers.m_static_view.store(context.input_view(1, view, offset)); }
    anira::RingView ring;
    answers.m_ring.store(context.input_ring(0, ring));
    return anira_processor_default_pre_process(ctx);
}

anira_status ANIRA_CALL ask_output_views(const anira_processor_ctx* ctx,
                                         void* /*prepared*/,
                                         void* user_data) noexcept {
    auto& answers = *static_cast<Answers*>(user_data);
    const anira::ProcessorContext context(ctx);
    anira::Tensor view{};
    int64_t offset = 0;
    answers.m_output_view.store(context.output_view(0, view, offset));
    anira::RingView ring;
    answers.m_output_ring.store(context.output_ring(0, ring));
    return anira_processor_default_post_process(ctx);
}

// A view exists under an Async contract for a Streamed slot, never for a Static one, and a ring
// never; under a Hard contract the host end is the ring, and a view is no answer (each refusal
// ANIRA_ERROR_INVALID_STATE, recorded); on both sides, the C++ wrappers answering as the C
// entries.
TEST(AbiJobWindows, AViewIsAnAsyncWindowsAndARingAHardChunks) {
    const Context context;
    Answers answers;
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.user_data = &answers;
    desc.pre_process = &ask_views;
    desc.post_process = &ask_output_views;
    desc.realtime_phases =
        ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS);
    ModelConfig model = filter_model(32, 0);
    model.input(anira_test::static_tensor("gain", {1}));
    FilterEngine engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, std::span(&desc, 1), engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    Aligned<float> in(64);
    Aligned<float> gain(1);
    Aligned<float> out(64);
    const std::array<anira_tensor, 2> inputs{host(in.data(), {1, 64}), host(gain.data(), {1})};
    const anira_tensor output = host(out.data(), {1, 64});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   inputs.data(),
                                   2,
                                   &output,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(handler.m_handler, ticket);
    EXPECT_EQ(answers.m_input_view.load(), ANIRA_OK);
    EXPECT_EQ(answers.m_static_view.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(answers.m_ring.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(answers.m_output_view.load(), ANIRA_OK);
    EXPECT_EQ(answers.m_output_ring.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(answers.m_wrappers_agree.load(), 1);

    // The same pipeline under a Hard contract: the ring answers, the view does not.
    anira::Hard hard{.host_block_min = 32.0, .host_block_max = 32.0, .host_rate = 48000.0};
    hard.execution = ANIRA_EXECUTION_WORKER;
    ASSERT_EQ(handler.prepare(ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
    const std::array<anira_tensor, 2> block{host(in.data(), {1, 32}), host(gain.data(), {1})};
    const std::array<anira_tensor, 2> sink{host(out.data(), {1, 32}), empty_tensor()};
    ASSERT_EQ(anira_handler_process_multi_wait(handler.m_handler,
                                               block.data(),
                                               2,
                                               sink.data(),
                                               1,
                                               nullptr,
                                               ANIRA_WAIT_FOREVER),
              ANIRA_OK);
    EXPECT_EQ(answers.m_input_view.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(answers.m_ring.load(), ANIRA_OK);
    EXPECT_EQ(answers.m_output_view.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(answers.m_output_ring.load(), ANIRA_OK);
    EXPECT_EQ(answers.m_wrappers_agree.load(), 1);
}

// ============================================================================================
// The ends of a job, an analyser's stream
// ============================================================================================

// The pad option decides on the job's extent, not on its stream with the tail flush: a job of a
// legal length runs under ANIRA_PAD_REJECT (the default) with a trim of its output's latency, its
// stream (the length plus the flush) rounded up to the next legal window with zeros; a length off
// the grid is refused, or padded under ANIRA_PAD_ZEROS; either way the output is aligned with the
// input.
TEST(AbiJobWindows, ThePadOptionDecidesOnTheJobsExtentNotItsFlush) {
    constexpr int64_t k_delay = 10;
    const Context context;
    Delay engine(k_delay);
    ModelConfig model = custom_model(2);
    // Windows of 32 to 4096 on 16's grid with an overlap of 16: the legal hops are 16's multiples.
    model.input(stream("in", 1, 32, 4096, 16, false, 16));
    TensorSpec delayed = stream("out", 1, 16, 4080, 0);
    delayed.time_ratio(1, 1).latency(k_delay);
    model.output(delayed);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract(0, 4096)), ANIRA_OK) << handler.m_err.message;
    Aligned<float> in(256);
    Aligned<float> out(256);
    for (size_t i = 0; i < 256; ++i) { in[i] = sample(i); }
    // 208 is a legal hop; its stream, 208 + 10, is not, and runs at 224.
    const Options aligned(-1, true);
    const anira_ticket legal = submit(handler.m_handler,
                                      host(in.data(), {1, 208}),
                                      host(out.data(), {1, 208}),
                                      aligned.m_options);
    ASSERT_NE(legal, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, legal), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, legal).chunks, 1U);
    for (size_t n = 0; n < 208; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    anira_handler_ticket_close(handler.m_handler, legal);

    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(handler.m_handler,
                     host(in.data(), {1, 200}),
                     host(out.data(), {1, 200}),
                     aligned.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "200 is off the hops' grid";
    const Options padded(-1, true, ANIRA_PAD_ZEROS);
    std::fill_n(out.data(), 256, -1.0F);
    const anira_ticket zeros = submit(handler.m_handler,
                                      host(in.data(), {1, 200}),
                                      host(out.data(), {1, 200}),
                                      padded.m_options);
    ASSERT_NE(zeros, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, zeros), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < 200; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    EXPECT_EQ(out[200], -1.0F) << "nothing past the destination";
    anira_handler_ticket_close(handler.m_handler, zeros);
}

// With the tail flush off a head trim may not pass the job's stream (it would drop every element
// the job makes): refused at submit, leaving no ticket.
TEST(AbiJobWindows, SubmitRefusesAHeadTrimPastTheStream) {
    const Context context;
    const Rig rig(context, filter_model(64, 0), async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(256);
    Aligned<float> out(256);
    anira_status status = ANIRA_OK;
    const Options past(257, false);
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 256}),
                     host(out.data(), {1, 256}),
                     past.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    const Options huge(INT64_MAX, false);
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 256}),
                     host(out.data(), {1, 256}),
                     huge.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    // With the flush on, a trim whose flush passes int64 beside the job, or whose stream comes
    // within a window of int64, is refused before any window is formed.
    const Options overflowing(INT64_MAX, true);
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 256}),
                     host(out.data(), {1, 256}),
                     overflowing.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    const Options near(INT64_MAX - 300, true);
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 256}),
                     host(out.data(), {1, 256}),
                     near.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    // The flush runs the stream on past such a trim: the destination then holds zeros' output.
    const Options flushed(256, true);
    const anira_ticket ticket =
        submit(rig.get(), host(in.data(), {1, 256}), host(out.data(), {1, 256}), flushed.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), ticket);
}

/// An analyser of one element per hop: element 0 of output 0 is the sum of input 0's window.
class PerHop : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        y[0] = 0.0F;
        for (size_t i = 0; i < anira_test::elements_of(ctx.inputs[0]); ++i) { y[0] += x[i]; }
        return ANIRA_OK;
    }
};

// An analyser's Streamed output of one element per hop (a time ratio of 1/32) over a file whose
// length is no multiple of the hop: one element per hop the job starts (the anchor's extent by
// the ratio, rounded up), the last one over the file's tail and the zeros past its end.
TEST(AbiJobWindows, AnAnalysersOutputHoldsOneElementPerHopTheJobStarts) {
    const Context context;
    PerHop engine;
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 32, 32, 0));
    TensorSpec per_hop = stream("out", 1, 1, 1, 0);
    per_hop.time_ratio(1, 32);
    model.output(per_hop);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = 100;
    Aligned<float> in(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = 1.0F + static_cast<float>(i); }
    Aligned<float> out(4);
    const Options raw(0, false);
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(handler.m_handler,
                     host(in.data(), {1, k_length}),
                     host(out.data(), {1, 3}),
                     raw.m_options,
                     &status),
              ANIRA_TICKET_INVALID)
        << "the hops the job starts, not the whole ones";
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    const anira_ticket ticket = submit(handler.m_handler,
                                       host(in.data(), {1, k_length}),
                                       host(out.data(), {1, 4}),
                                       raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 4U);
    for (size_t k = 0; k < 4; ++k) {
        float want = 0.0F;
        for (size_t i = k * 32; i < std::min<size_t>((k + 1) * 32, k_length); ++i) {
            want += in[i];
        }
        EXPECT_EQ(out[k], want) << "hop " << k;
    }
    anira_handler_ticket_close(handler.m_handler, ticket);
}

// ============================================================================================
// A Buffer slot beside a Streamed anchor, allocated tensors
// ============================================================================================

/// The stream plus a Buffer input's first element; a Buffer output of [the Buffer input's first
/// element, the window's last input element].
class Biased : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* bias = anira_tensor_data_f32(&ctx.inputs[1]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        float* last = anira_tensor_data_f32(&ctx.outputs[1]);
        if (x == nullptr || bias == nullptr || y == nullptr || last == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const size_t hop = anira_test::elements_of(ctx.outputs[0]);
        for (size_t j = 0; j < hop; ++j) { y[j] = x[j] + bias[0]; }
        last[0] = bias[0];
        last[1] = x[hop - 1];
        return ANIRA_OK;
    }
};

/// A Buffer tensor of fixed extents [1, n] without a Time axis.
TensorSpec fixed_buffer(const char* name, int64_t n) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, n);
    return spec;
}

/// The Biased model: a Streamed input of window 32, a Buffer input [1, 4], a Streamed output and
/// a Buffer output [1, 2].
ModelConfig biased_model() {
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 32, 32, 0));
    model.input(fixed_buffer("bias", 4));
    TensorSpec out = stream("out", 1, 32, 32, 0);
    out.time_ratio(1, 1);
    model.output(out);
    model.output(fixed_buffer("last", 2));
    return model;
}

// A Buffer slot beside a Streamed anchor is anira's, as a Static one: the input fed whole to every
// window, the output the job's last window's (staged for a job of several windows, so that
// windows in parallel never write one destination at once). Under ANIRA_EDGE_ZERO_COPY a job of
// one window binds it in place and runs; a job of several is refused at submit.
TEST(AbiJobWindows, ABufferBesideAStreamedAnchorIsFedToEveryWindow) {
    const Context context;
    Biased engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, biased_model(), candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    constexpr size_t k_length = 128;
    Aligned<float> in(k_length);
    for (size_t i = 0; i < k_length; ++i) { in[i] = sample(i); }
    Aligned<float> bias(4);
    bias[0] = 0.5F;
    Aligned<float> out(k_length);
    Aligned<float> last(2);
    const std::array<anira_tensor, 2> inputs{host(in.data(), {1, k_length}),
                                             host(bias.data(), {1, 4})};
    std::array<anira_tensor, 2> outputs{host(out.data(), {1, k_length}), host(last.data(), {1, 2})};
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   inputs.data(),
                                   2,
                                   outputs.data(),
                                   2,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).chunks, 4U);
    for (size_t n = 0; n < k_length; ++n) { ASSERT_EQ(out[n], in[n] + 0.5F) << "sample " << n; }
    EXPECT_EQ(last[0], 0.5F);
    EXPECT_EQ(last[1], in[k_length - 1]) << "the last window's value";
    anira_handler_ticket_close(handler.m_handler, ticket);

    ASSERT_EQ(handler.prepare(async_contract(0, {}, ANIRA_EDGE_ZERO_COPY)), ANIRA_OK)
        << handler.m_err.message;
    anira_status status = ANIRA_ERROR_UNKNOWN;
    status = anira_handler_submit(handler.m_handler,
                                  inputs.data(),
                                  2,
                                  outputs.data(),
                                  2,
                                  nullptr,
                                  -1.0,
                                  nullptr,
                                  &ticket);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "the Buffer output of four windows is staged";
    const std::array<anira_tensor, 2> one_window{host(in.data(), {1, 32}),
                                                 host(bias.data(), {1, 4})};
    outputs[0] = host(out.data(), {1, 32});
    last[1] = -1.0F;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   one_window.data(),
                                   2,
                                   outputs.data(),
                                   2,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, ticket).output_copies, 0U);
    EXPECT_EQ(last[1], in[31]);
    anira_handler_ticket_close(handler.m_handler, ticket);
}

// anira_handler_allocate_input and _output hand out tensors of a Streamed slot at any length the
// host asks, which conform: every window of a job over them binds in place.
TEST(AbiJobWindows, AllocatedTensorsOfAStreamedSlotBindInPlace) {
    const Context context;
    const Rig rig(context, filter_model(64, 0), async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const std::array<int64_t, 2> shape{1, 640};
    anira_tensor in{};
    anira_tensor out{};
    ASSERT_EQ(anira_handler_allocate_input(rig.get(),
                                           0,
                                           ANIRA_DOMAIN_HOST,
                                           2,
                                           shape.data(),
                                           &in,
                                           nullptr),
              ANIRA_OK);
    ASSERT_EQ(anira_handler_allocate_output(rig.get(),
                                            0,
                                            ANIRA_DOMAIN_HOST,
                                            2,
                                            shape.data(),
                                            &out,
                                            nullptr),
              ANIRA_OK);
    float* x = anira_tensor_data_f32(&in);
    const float* y = anira_tensor_data_f32(&out);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    for (size_t i = 0; i < 640; ++i) { x[i] = sample(i); }
    const Options raw(0, false);
    const anira_ticket ticket = submit(rig.get(), in, out, raw.m_options);
    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info info = info_of(rig.get(), ticket);
    EXPECT_EQ(info.chunks, 10U);
    EXPECT_EQ(info.input_copies, 0U);
    EXPECT_EQ(info.output_copies, 0U);
    for (size_t n = 0; n < 640; ++n) { ASSERT_EQ(y[n], x[n]) << "sample " << n; }
    anira_handler_ticket_close(rig.get(), ticket);
    EXPECT_EQ(anira_handler_free_tensor(rig.get(), &in), ANIRA_OK);
    EXPECT_EQ(anira_handler_free_tensor(rig.get(), &out), ANIRA_OK);
}

// ============================================================================================
// An unbounded window: a pass-through
// ============================================================================================

/// A model of an unbounded flexible window on 16's grid (`overlap`; an output `latency`).
ModelConfig unbounded_model(int64_t overlap, int64_t latency) {
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 16 + overlap, ANIRA_UNBOUNDED, overlap, false, 16));
    TensorSpec out = stream("out", 1, 16, ANIRA_UNBOUNDED, 0);
    out.time_ratio(1, 1);
    if (latency > 0) { out.latency(latency); }
    model.output(out);
    return model;
}

// An unbounded effective window (no window_max in the spec or the contract) is a pass-through:
// every job is one window at its own extent, bound in place. What would stage is refused: at
// prepare an overlap, a latency, a processor that moves the slot; at submit a length off the grid
// (anira pads nothing there, ANIRA_PAD_ZEROS or not), a tensor that does not conform, a discarded
// output and a head trim (its window would leave the destination).
TEST(AbiJobWindows, AnUnboundedWindowIsAPassThrough) {
    const Context context;
    {
        const Rig rig(context, unbounded_model(0, 0), async_contract());
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        Aligned<float> in(256);
        Aligned<float> out(256);
        for (size_t i = 0; i < 256; ++i) { in[i] = sample(i); }
        const Options raw(0, false);
        const anira_ticket ticket =
            submit(rig.get(), host(in.data(), {1, 208}), host(out.data(), {1, 208}), raw.m_options);
        ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        const anira_ticket_info info = info_of(rig.get(), ticket);
        EXPECT_EQ(info.chunks, 1U);
        EXPECT_EQ(info.input_copies, 0U);
        EXPECT_EQ(info.output_copies, 0U);
        EXPECT_EQ(rig.m_engine.windows(), (std::vector<size_t>{208}));
        for (size_t n = 0; n < 208; ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
        anira_handler_ticket_close(rig.get(), ticket);

        const auto refused = [&](const anira_tensor& source,
                                 const anira_tensor& sink,
                                 const anira_job_options* options,
                                 const char* what) {
            anira_status status = ANIRA_OK;
            EXPECT_EQ(submit(rig.get(), source, sink, options, &status), ANIRA_TICKET_INVALID)
                << what;
            EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << what;
        };
        const Options padded(0, false, ANIRA_PAD_ZEROS);
        refused(host(in.data(), {1, 200}), host(out.data(), {1, 200}), padded.m_options, "200");
        refused(host(in.data() + 1, {1, 208}),
                host(out.data(), {1, 208}),
                raw.m_options,
                "a misaligned input");
        refused(host(in.data(), {1, 208}), empty_tensor(), raw.m_options, "a discarded output");
        // A trim of 16 puts the window off the destination's boundary; one of the whole stream
        // puts it wholly outside the destination, which a slot with storage would take (the
        // window lands in the storage) and a pass-through has none for.
        const Options trimmed(16, false);
        refused(host(in.data(), {1, 208}),
                host(out.data(), {1, 208}),
                trimmed.m_options,
                "a head trim");
        const Options flushed(8, true);
        refused(host(in.data(), {1, 208}),
                host(out.data(), {1, 208}),
                flushed.m_options,
                "a flush that puts the stream off the grid");
        const Options trimmed_whole(208, false);
        refused(host(in.data(), {1, 208}),
                host(out.data(), {1, 208}),
                trimmed_whole.m_options,
                "a head trim of the whole stream");
    }
    const auto refused_at_prepare = [&](const ModelConfig& model,
                                        std::span<const anira_processor_desc> processors,
                                        const char* why) {
        const Rig rig(context, model, async_contract(), 1, processors);
        EXPECT_EQ(rig.m_status, ANIRA_ERROR_CONFIG) << why;
        const std::string message = rig.m_handler.m_err.message;
        EXPECT_NE(message.find("window_max"), std::string::npos) << message;
        EXPECT_NE(message.find(why), std::string::npos) << message;
    };
    refused_at_prepare(unbounded_model(16, 0), {}, "overlap");
    refused_at_prepare(unbounded_model(0, 4), {}, "latency");
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.pre_process = &super_pre;
    refused_at_prepare(unbounded_model(0, 0), std::span(&desc, 1), "pre_process");
}

// ============================================================================================
// The real-time contract
// ============================================================================================

/// Submits a Streamed job of several windows and reads its info (the done prefix's scan of the
/// pool), inside a nonblocking scope: under RealtimeSanitizer (the desktop-tests-rtsan leg) an
/// allocation, a lock or a system call in the window plan, the stretch's checks or the scan aborts
/// the test (the wake of a sleeping inference thread is exempted for that call alone).
anira_status submit_windows_and_read(anira_handler* handler,
                                     const anira_tensor* in,
                                     const anira_tensor* out,
                                     const anira_job_options* options,
                                     anira_ticket* ticket) ANIRA_NONBLOCKING {
    const anira_status submitted =
        anira_handler_submit(handler, in, 1, out, 1, options, -1.0, nullptr, ticket);
    if (submitted != ANIRA_OK) { return submitted; }
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    return anira_handler_ticket_info(handler, *ticket, &info);
}

// A Streamed job's submit (its windows planned, a trim flushed) and its info run inside a
// nonblocking scope, round after round, while earlier jobs' windows run.
TEST(AbiJobWindows, SubmitAndTheInfoOfAStreamedJobRunInsideANonblockingScope) {
    const Context context;
    const Rig rig(context, filter_model(48, 16), async_contract(2));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    constexpr size_t k_length = 500;
    Aligned<float> in(k_length);
    Aligned<float> out(k_length);
    const anira_tensor input = host(in.data(), {1, k_length});
    const anira_tensor output = host(out.data(), {1, k_length});
    const Options flushed(-1, true);
    for (int round = 0; round < 20; ++round) {
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        ASSERT_EQ(submit_windows_and_read(rig.get(), &input, &output, flushed.m_options, &ticket),
                  ANIRA_OK);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// ============================================================================================
// Refusals
// ============================================================================================

// A Streamed job's tensors run the job's whole stretch: an input of another length than the
// anchor's by its ratio, an empty Streamed input and head trims not one per output are refused,
// leaving no ticket.
TEST(AbiJobWindows, SubmitRefusesAStretchOfAnotherLength) {
    const Context context;
    const Rig rig(context, filter_model(64, 0), async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(256);
    Aligned<float> out(256);
    anira_status status = ANIRA_OK;
    EXPECT_EQ(
        submit(rig.get(), host(in.data(), {1, 256}), host(out.data(), {1, 128}), nullptr, &status),
        ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    EXPECT_EQ(submit(rig.get(), empty_tensor(), host(out.data(), {1, 128}), nullptr, &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT);
    anira_job_options* options = nullptr;
    ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    const std::array<int64_t, 2> trims{0, 0};
    ASSERT_EQ(anira_job_options_set_head_trim(options, 2, trims.data()), ANIRA_OK);
    EXPECT_EQ(
        submit(rig.get(), host(in.data(), {1, 256}), host(out.data(), {1, 256}), options, &status),
        ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT);
    anira_job_options_destroy(options);
}

// Beside a Streamed anchor, refused at prepare in this pre-release, naming the tensor: a Buffer
// tensor with a Time axis the job sets and a data-dependent output (ANIRA_ERROR_NOT_SUPPORTED),
// and a fixed window without a time ratio beside an anchor of more than one legal hop
// (ANIRA_ERROR_CONFIG).
TEST(AbiJobWindows, PrepareRefusesWhatAJobOfSeveralWindowsDoesNotCarry) {
    const Context context;
    const auto refused = [&](const ModelConfig& model, anira_status want, const char* name) {
        const Rig rig(context, model, async_contract(0, 1024));
        EXPECT_EQ(rig.m_status, want) << name << ": " << rig.m_handler.m_err.message;
        EXPECT_NE(std::string(rig.m_handler.m_err.message).find(name), std::string::npos)
            << rig.m_handler.m_err.message;
    };
    {
        ModelConfig model = filter_model(32, 0);
        TensorSpec timed("timed", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        timed.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        timed.window(1, 64, 0);
        model.input(timed);
        refused(model, ANIRA_ERROR_NOT_SUPPORTED, "'timed'");
    }
    {
        ModelConfig model = filter_model(32, 0);
        TensorSpec boxes("boxes", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        boxes.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT);
        model.output(boxes);
        refused(model, ANIRA_ERROR_NOT_SUPPORTED, "'boxes'");
    }
    {
        ModelConfig model = filter_model(16, 0, 1, false, 256, 16);
        model.output(stream("fixed", 1, 32, 32, 0));
        refused(model, ANIRA_ERROR_CONFIG, "'fixed'");
    }
}

// Under the edge cost ANIRA_EDGE_ZERO_COPY a setup no job could run is refused at prepare, naming
// the input: a Streamed input with an overlap (every job's first window stages its zero history),
// and a processor that fills pre_process (it moves every input with a view itself).
TEST(AbiJobWindows, ZeroCopyRefusesAtPrepareWhatEveryJobWouldStage) {
    const Context context;
    {
        const Rig rig(context, filter_model(64, 16), async_contract(0, {}, ANIRA_EDGE_ZERO_COPY));
        EXPECT_EQ(rig.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = rig.m_handler.m_err.message;
        EXPECT_NE(message.find("overlap"), std::string::npos) << message;
        EXPECT_NE(message.find("'in'"), std::string::npos) << message;
    }
    {
        anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
        desc.pre_process = &super_pre;
        const Rig rig(context,
                      filter_model(64, 0),
                      async_contract(0, {}, ANIRA_EDGE_ZERO_COPY),
                      1,
                      std::span(&desc, 1));
        EXPECT_EQ(rig.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = rig.m_handler.m_err.message;
        EXPECT_NE(message.find("pre_process"), std::string::npos) << message;
        EXPECT_NE(message.find("'in'"), std::string::npos) << message;
    }
}

// A generator's destination sets its job's extent, never empty; a planar tensor's planes are its
// first axis, which may not be the Time axis (an interleaved [Time, Channel] stream): both
// refused at submit.
TEST(AbiJobWindows, SubmitRefusesAnEmptyGeneratorAndPlanesAlongTime) {
    const Context context;
    {
        Generator engine;
        ModelConfig model = custom_model(1);
        model.input(anira_test::static_tensor("value", {1}));
        model.output(stream("out", 1, 32, 32, 0));
        const std::vector<anira_backend_id> candidates = custom_candidates();
        Handler handler(context, model, candidates, {}, engine.engine());
        ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
        Aligned<float> value(1);
        const anira_tensor in = host(value.data(), {1});
        const anira_tensor sink = empty_tensor();
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                       &in,
                                       1,
                                       &sink,
                                       1,
                                       nullptr,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_ERROR_INVALID_ARGUMENT);
    }
    {
        const Rig rig(context, filter_model(64, 0, 2, true), async_contract(), 0);
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        constexpr size_t k_length = 64;
        std::vector<std::array<float, 2>> frames(k_length);
        std::array<const void*, k_length> planes{};
        for (size_t t = 0; t < k_length; ++t) { planes.at(t) = frames[t].data(); }
        const std::array<int64_t, 2> shape{k_length, 2};
        anira_tensor planar{};
        anira_tensor_init_host_planar(&planar,
                                      static_cast<const void*>(planes.data()),
                                      k_length,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        Aligned<float> out(k_length * 2);
        anira_status status = ANIRA_OK;
        EXPECT_EQ(submit(rig.get(), planar, host(out.data(), {k_length, 2}), nullptr, &status),
                  ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    }
}

// The default bodies move views of the spec's dtype alone: a job whose view carries another (the
// processor fills the phase, so submit takes it) fails in that phase with ANIRA_ERROR_CONFIG, the
// ticket's error naming the phase.
TEST(AbiJobWindows, TheDefaultBodiesRefuseAViewOfAnotherDtype) {
    const Context context;
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.pre_process = &super_pre;
    desc.post_process = &super_post;
    const Rig rig(context, filter_model(64, 0), async_contract(), 1, std::span(&desc, 1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<int16_t> words(128);
    Aligned<float> floats(128);
    const auto fails_in =
        [&](const anira_tensor& source, const anira_tensor& sink, const char* in) {
            const Options raw(0, false);
            const anira_ticket ticket = submit(rig.get(), source, sink, raw.m_options);
            ASSERT_NE(ticket, ANIRA_TICKET_INVALID) << in;
            ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_FAILED) << in;
            anira_error error = ANIRA_ERROR_INIT;
            ASSERT_EQ(anira_handler_ticket_error(rig.get(), ticket, &error), ANIRA_OK);
            EXPECT_EQ(error.status, ANIRA_ERROR_CONFIG) << error.message;
            EXPECT_NE(std::string(error.message).find(in), std::string::npos) << error.message;
            anira_handler_ticket_close(rig.get(), ticket);
        };
    fails_in(host(words.data(), {1, 128}, ANIRA_DTYPE_I16),
             host(floats.data(), {1, 128}),
             "pre_process");
    fails_in(host(floats.data(), {1, 128}),
             host(words.data(), {1, 128}, ANIRA_DTYPE_I16),
             "post_process");
}

// ============================================================================================
// Continued streams (#350): the Streamed history across continued jobs
// ============================================================================================

/// Options of a continued job (ANIRA_JOB_STREAM_CONTINUE): the head trim of the one output where
/// one is given, and the tail flush where one is given (unset: none, a continued job's default).
struct Continued {
    explicit Continued(std::optional<bool> flush = {}, int64_t trim = 0) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_stream(m_options, ANIRA_JOB_STREAM_CONTINUE), ANIRA_OK);
        if (trim != 0) {
            EXPECT_EQ(anira_job_options_set_head_trim(m_options, 1, &trim), ANIRA_OK);
        }
        if (flush.has_value()) {
            EXPECT_EQ(anira_job_options_set_tail_flush(m_options, *flush ? 1U : 0U), ANIRA_OK);
        }
    }
    ~Continued() { anira_job_options_destroy(m_options); }
    Continued(const Continued&) = delete;
    Continued& operator=(const Continued&) = delete;
    Continued(Continued&&) = delete;
    Continued& operator=(Continued&&) = delete;

    anira_job_options* m_options = nullptr;
};

/// The produced extent of a job's output slot `slot`.
size_t output_extent(const anira_handler* handler, anira_ticket ticket, uint32_t slot = 0) {
    size_t extent = 0;
    EXPECT_EQ(anira_handler_ticket_output_extent(handler, ticket, slot, &extent), ANIRA_OK);
    return extent;
}

/// A signal of one vector per channel.
using Channels = std::vector<std::vector<float>>;

/// `frames` frames of `signal` from frame `from` on into `out`, laid out as a tensor [C, T] or
/// (interleaved) [T, C] of `frames` frames.
void pack(const Channels& signal, size_t from, size_t frames, bool interleaved, float* out) {
    const size_t channels = signal.size();
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < frames; ++t) {
            out[interleaved ? (t * channels) + c : (c * frames) + t] = signal[c][from + t];
        }
    }
}

/// The first `frames` frames of a tensor [C, T] or [T, C] of `capacity` frames at `in`, appended
/// to `signal`.
void unpack(const float* in, size_t frames, size_t capacity, bool interleaved, Channels& signal) {
    const size_t channels = signal.size();
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < frames; ++t) {
            signal[c].push_back(in[interleaved ? (t * channels) + c : (c * capacity) + t]);
        }
    }
}

/// A tensor of `channels` channels and `frames` frames over `data`.
anira_tensor frames_tensor(float* data, size_t channels, size_t frames, bool interleaved) {
    const auto c = static_cast<int64_t>(channels);
    const auto t = static_cast<int64_t>(frames);
    return interleaved ? host(data, {t, c}) : host(data, {c, t});
}

/// The input every continued test feeds, `frames` frames of `channels` channels: distinct
/// values, none of them 0.
Channels signal_of(size_t channels, size_t frames) {
    Channels signal(channels, std::vector<float>(frames));
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < frames; ++t) { signal[c][t] = sample(t + (c * 389)); }
    }
    return signal;
}

/// Submits a job, again while the handler answers ANIRA_ERROR_CAPACITY (back-pressure: the
/// stream's ring holds what the jobs ahead read), for up to ten seconds.
anira_ticket submit_retrying(anira_handler* handler,
                             const anira_tensor& in,
                             const anira_tensor& out,
                             const anira_job_options* options) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        anira_status status = ANIRA_OK;
        const anira_ticket ticket = submit(handler, in, out, options, &status);
        if (status != ANIRA_ERROR_CAPACITY || std::chrono::steady_clock::now() > until) {
            EXPECT_EQ(status, ANIRA_OK);
            return ticket;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

/// What a stream fed as continued jobs gave back: each job's produced part in order, and each
/// job's ticket info.
struct ContinuedRun {
    Channels m_output;
    std::vector<anira_ticket_info> m_infos;
    std::vector<size_t> m_extents;
};

/// Feeds `x` to the handler as continued jobs of `sizes` frames, the last one flushing, the first
/// with head trim `trim` and every later one with another (the stream's first job's holds), one
/// input buffer for every job
/// (overwritten as soon as a submit returns: the job's input was copied), each destination
/// `spare` frames longer than its job. `wait_each`: each job ends before the next is submitted;
/// else they are submitted back to back, windows of several in flight at once.
ContinuedRun run_continued(anira_handler* handler,
                           const Channels& x,
                           bool interleaved,
                           const std::vector<size_t>& sizes,
                           int64_t trim,
                           size_t spare,
                           bool wait_each) {
    const size_t channels = x.size();
    const size_t longest = *std::ranges::max_element(sizes);
    Aligned<float> in(channels * longest);
    const Continued first({}, trim);
    const Continued along({}, trim + 17);
    const Continued last(true, trim + 17);
    struct Job {
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
        std::unique_ptr<Aligned<float>> m_out;
        size_t m_capacity = 0;
    };
    std::vector<Job> jobs;
    ContinuedRun run;
    run.m_output.assign(channels, {});
    const auto collect = [&](Job& job) {
        EXPECT_EQ(wait_ended(handler, job.m_ticket), ANIRA_TICKET_DONE);
        const size_t extent = output_extent(handler, job.m_ticket);
        EXPECT_LE(extent, job.m_capacity);
        unpack(job.m_out->data(), extent, job.m_capacity, interleaved, run.m_output);
        run.m_infos.push_back(info_of(handler, job.m_ticket));
        run.m_extents.push_back(extent);
        anira_handler_ticket_close(handler, job.m_ticket);
    };
    size_t at = 0;
    for (size_t j = 0; j < sizes.size(); ++j) {
        const size_t frames = sizes[j];
        pack(x, at, frames, interleaved, in.data());
        Job job;
        job.m_capacity = frames + spare;
        job.m_out = std::make_unique<Aligned<float>>(channels * job.m_capacity);
        const anira_tensor input =
            frames == 0 ? empty_tensor() : frames_tensor(in.data(), channels, frames, interleaved);
        job.m_ticket =
            submit_retrying(handler,
                            input,
                            frames_tensor(job.m_out->data(), channels, job.m_capacity, interleaved),
                            j + 1 == sizes.size() ? last.m_options
                            : j == 0              ? first.m_options
                                                  : along.m_options);
        // The input was copied at submit: the buffer is the host's again.
        std::fill_n(in.data(), channels * longest, -7.0F);
        at += frames;
        jobs.push_back(std::move(job));
        if (wait_each) { collect(jobs.back()); }
    }
    if (!wait_each) {
        for (Job& job : jobs) { collect(job); }
    }
    return run;
}

/// One NEW job over all of `x` with head trim `trim` and a tail flush: the oracle of a stream.
Channels run_new(anira_handler* handler, const Channels& x, bool interleaved, int64_t trim) {
    const size_t channels = x.size();
    const size_t frames = x.front().size();
    Aligned<float> in(channels * frames);
    Aligned<float> out(channels * frames);
    pack(x, 0, frames, interleaved, in.data());
    const Options flushed(trim, true);
    const anira_ticket ticket = submit(handler,
                                       frames_tensor(in.data(), channels, frames, interleaved),
                                       frames_tensor(out.data(), channels, frames, interleaved),
                                       flushed.m_options);
    EXPECT_EQ(wait_ended(handler, ticket), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(handler, ticket);
    Channels y(channels);
    unpack(out.data(), frames, frames, interleaved, y);
    return y;
}

// The oracle (§4.3): a stream fed as continued jobs of any sizes, its last job flushing, makes
// exactly what one NEW job over the concatenated input makes, here for a stateless model whose
// windows read an overlap: jobs shorter than a hop (completing no window), longer than several,
// an empty one, a head trim at the stream's first job, both tensor layouts, a fixed and a
// flexible window, each job ended before the next and all of them in flight at once. Every
// job's input buffer is overwritten as soon as its submit returns.
TEST(AbiJobStream, ContinuedJobsOfAnySizesMakeWhatOneNewJobMakes) {
    const Context context;
    const std::vector<size_t> sizes{5, 13, 0, 31, 7, 20, 3, 40, 1, 9};
    size_t total = 0;
    for (const size_t size : sizes) { total += size; }
    struct Case {
        int64_t m_window_max;
        int64_t m_quantum;
        bool m_interleaved;
    };
    for (const Case& shape : {Case{.m_window_max = 0, .m_quantum = 0, .m_interleaved = false},
                              Case{.m_window_max = 0, .m_quantum = 0, .m_interleaved = true},
                              Case{.m_window_max = 64, .m_quantum = 4, .m_interleaved = false}}) {
        for (const int64_t trim : {int64_t{0}, int64_t{6}}) {
            for (const bool wait_each : {true, false}) {
                SCOPED_TRACE(testing::Message()
                             << "window_max " << shape.m_window_max << ", interleaved "
                             << shape.m_interleaved << ", trim " << trim << ", wait_each "
                             << wait_each);
                const Rig rig(context,
                              filter_model(16,
                                           4,
                                           2,
                                           shape.m_interleaved,
                                           shape.m_window_max,
                                           shape.m_quantum),
                              async_contract(2),
                              shape.m_interleaved ? 0 : 1);
                ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
                const Channels x = signal_of(2, total);
                const Channels oracle = run_new(rig.get(), x, shape.m_interleaved, trim);
                const ContinuedRun run =
                    run_continued(rig.get(), x, shape.m_interleaved, sizes, trim, 64, wait_each);
                ASSERT_EQ(run.m_output.front().size(), total);
                for (size_t c = 0; c < 2; ++c) {
                    for (size_t t = 0; t < total; ++t) {
                        ASSERT_EQ(run.m_output[c][t], oracle[c][t])
                            << "channel " << c << ", frame " << t;
                    }
                }
                // The first job (5 frames, below the smallest hop of 12) completes no window: it
                // ends DONE, its output's extent 0, no chunk run, its input copied into the ring.
                EXPECT_EQ(run.m_infos.front().status, ANIRA_TICKET_DONE);
                EXPECT_EQ(run.m_infos.front().chunks, 0U);
                EXPECT_EQ(run.m_extents.front(), 0U);
                EXPECT_EQ(run.m_infos.front().input_copies, 1U);
                // Each job's first window is the stream's window that many windows on (D9).
                uint32_t windows = 0;
                for (const anira_ticket_info& info : run.m_infos) {
                    EXPECT_EQ(info.sequence, windows);
                    EXPECT_EQ(info.discontinuity, 0U);
                    windows += info.chunks;
                }
            }
        }
    }
}

/// A stateful filter: the FilterEngine's sum over the receptive field (one channel, [1, T]) plus
/// the state, which each inference counts up: the output of window k of a stream carries k.
class StatefulFilter : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const anira_tensor& in = ctx.inputs[0];
        const float* x = anira_tensor_data_f32(&in);
        const float* state_in = anira_tensor_data_f32(&ctx.inputs[1]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        float* state_out = anira_tensor_data_f32(&ctx.outputs[1]);
        if (x == nullptr || state_in == nullptr || y == nullptr || state_out == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const auto window = static_cast<size_t>(in.shape[1]);
        const auto hop = static_cast<size_t>(ctx.outputs[0].shape[1]);
        const size_t overlap = window - hop;
        for (size_t j = 0; j < hop; ++j) {
            float sum = state_in[0];
            for (size_t m = 0; m <= overlap; ++m) {
                sum += x[overlap + j - m] / static_cast<float>(m + 1);
            }
            y[j] = sum;
        }
        state_out[0] = state_in[0] + 1.0F;
        return ANIRA_OK;
    }
};

/// The stateful filter's model: a Streamed input of window 16 with an overlap of 4, a hop of 12
/// out, the state pair.
ModelConfig stateful_filter_model() {
    ModelConfig model = custom_model(1);
    model.input(stream("in", 1, 16, 16, 4));
    TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 1);
    EXPECT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    model.input(state_in);
    TensorSpec out = stream("out", 1, 12, 12, 0);
    out.time_ratio(1, 1);
    model.output(out);
    TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 1);
    model.output(state_out);
    return model;
}

// The oracle for a stateful model: the declared state passes from window to window across the
// jobs of the stream as the Streamed history does, so continued jobs of any sizes make what one
// NEW job over the concatenation makes (its window k carrying k), one by one or back to back, each
// stream behind a prepare (which starts the declared state over). Behind a NEW job a stream's
// Streamed history starts over (the NEW job ran its stretch to its end) while its declared state
// carries the NEW job's on (D5): the same stream then makes the oracle plus the NEW job's windows.
TEST(AbiJobStream, AStatefulModelsContinuedJobsMakeWhatOneNewJobMakes) {
    const Context context;
    StatefulFilter engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, stateful_filter_model(), candidates, {}, engine.engine());
    // A stateful model runs one window at a time: a continued job holds up to 3 of its hops.
    // Its last job flushes with empty inputs: it adds nothing, it runs the rest.
    const std::vector<size_t> sizes{7, 20, 3, 30, 0, 11, 36, 5, 0};
    size_t total = 0;
    for (const size_t size : sizes) { total += size; }
    const auto frames_of = [](size_t frames) { return static_cast<int64_t>(frames); };
    const Channels x = signal_of(1, total);
    const anira_tensor none = empty_tensor();
    const auto submit_two =
        [&](const anira_tensor& in, const anira_tensor& out, const anira_job_options* options) {
            const std::array<anira_tensor, 2> inputs{in, none};
            const std::array<anira_tensor, 2> outputs{out, none};
            anira_ticket ticket = ANIRA_TICKET_INVALID;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            anira_status status = ANIRA_ERROR_CAPACITY;
            while (status == ANIRA_ERROR_CAPACITY && std::chrono::steady_clock::now() < until) {
                status = anira_handler_submit(handler.m_handler,
                                              inputs.data(),
                                              2,
                                              outputs.data(),
                                              2,
                                              options,
                                              -1.0,
                                              nullptr,
                                              &ticket);
                if (status == ANIRA_ERROR_CAPACITY) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            EXPECT_EQ(status, ANIRA_OK);
            return ticket;
        };
    // One NEW job over the concatenation, flushed: ceil(112 / 12) = 10 windows.
    const auto whole = [&]() {
        Aligned<float> in(total);
        Aligned<float> out(total);
        pack(x, 0, total, false, in.data());
        anira_job_options* flushed = nullptr;
        EXPECT_EQ(anira_job_options_create(&flushed, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_tail_flush(flushed, 1U), ANIRA_OK);
        const anira_ticket ticket = submit_two(host(in.data(), {1, frames_of(total)}),
                                               host(out.data(), {1, frames_of(total)}),
                                               flushed);
        anira_job_options_destroy(flushed);
        EXPECT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(handler.m_handler, ticket);
        return std::vector<float>(out.data(), out.data() + total);
    };
    const auto continued = [&](bool wait_each) {
        const Continued along;
        const Continued last(true);
        Aligned<float> in(36);
        std::vector<std::pair<anira_ticket, std::unique_ptr<Aligned<float>>>> jobs;
        std::vector<float> stream;
        const auto collect = [&](std::pair<anira_ticket, std::unique_ptr<Aligned<float>>>& job) {
            EXPECT_EQ(wait_ended(handler.m_handler, job.first), ANIRA_TICKET_DONE);
            const size_t extent = output_extent(handler.m_handler, job.first);
            for (size_t t = 0; t < extent; ++t) { stream.push_back((*job.second)[t]); }
            anira_handler_ticket_close(handler.m_handler, job.first);
        };
        size_t at = 0;
        for (size_t j = 0; j < sizes.size(); ++j) {
            const size_t frames = sizes[j];
            pack(x, at, frames, false, in.data());
            auto out = std::make_unique<Aligned<float>>(frames + 24);
            const anira_tensor input = frames == 0 ? none : host(in.data(), {1, frames_of(frames)});
            const anira_ticket ticket =
                submit_two(input,
                           host(out->data(), {1, frames_of(frames + 24)}),
                           j + 1 == sizes.size() ? last.m_options : along.m_options);
            std::fill_n(in.data(), 36, -7.0F);
            at += frames;
            jobs.emplace_back(ticket, std::move(out));
            if (wait_each) { collect(jobs.back()); }
        }
        if (!wait_each) {
            for (auto& job : jobs) { collect(job); }
        }
        return stream;
    };
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    const std::vector<float> oracle = whole();
    for (const bool wait_each : {true, false}) {
        SCOPED_TRACE(wait_each ? "one by one" : "back to back");
        ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
        const std::vector<float> stream = continued(wait_each);
        ASSERT_EQ(stream.size(), total);
        for (size_t t = 0; t < total; ++t) { ASSERT_EQ(stream[t], oracle[t]) << "frame " << t; }
    }
    // Behind a NEW job (its 10 windows): the declared state carries on, the history starts over.
    EXPECT_EQ(whole(), oracle);
    const std::vector<float> behind = continued(true);
    ASSERT_EQ(behind.size(), total);
    for (size_t t = 0; t < total; ++t) {
        ASSERT_NEAR(behind[t], oracle[t] + 10.0F, 1.0e-4F) << "frame " << t;
    }
}

/// A model of two Streamed inputs, the anchor `in` (window 16, overlap 4) and `coarse`, which
/// follows it at half its rate (window 8, overlap 2): output element j of a window at stream
/// position p (a multiple of the hop 12) is in[p + j] + coarse[(p + j) / 2], each position's output
/// a function of the inputs at that position alone, whatever the windows.
class FollowerEngine : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* c = anira_tensor_data_f32(&ctx.inputs[1]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        if (x == nullptr || c == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const auto hop = static_cast<size_t>(ctx.outputs[0].shape[1]);
        const auto overlap = static_cast<size_t>(ctx.inputs[0].shape[1]) - hop;
        const size_t coarse_overlap = static_cast<size_t>(ctx.inputs[1].shape[1]) - (hop / 2);
        for (size_t j = 0; j < hop; ++j) { y[j] = x[overlap + j] + c[coarse_overlap + (j / 2)]; }
        return ANIRA_OK;
    }
};

ModelConfig follower_model() {
    ModelConfig model = custom_model(2);
    model.input(stream("in", 1, 16, 16, 4));
    TensorSpec coarse = stream("coarse", 1, 8, 8, 2);
    coarse.time_ratio(1, 2);
    model.input(coarse);
    TensorSpec out = stream("out", 1, 12, 12, 0);
    out.time_ratio(1, 1);
    model.output(out);
    return model;
}

// A Streamed input that follows the anchor at a time ratio of its own has a ring of its own, read
// at its positions (half the anchor's here): continued jobs of even sizes, the last flushing, make
// what one NEW job over the concatenation makes. A continued job off its ratio's grid (an odd
// extent) is ANIRA_ERROR_CONFIG, and one whose follower is empty beside a filled anchor
// ANIRA_ERROR_INVALID_ARGUMENT, no ticket either.
TEST(AbiJobStream, AFollowerAtItsOwnRateCarriesItsHistory) {
    const Context context;
    FollowerEngine engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, follower_model(), candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract(2)), ANIRA_OK) << handler.m_err.message;
    const std::vector<size_t> sizes{6, 14, 0, 30, 2, 20, 8};
    size_t total = 0;
    for (const size_t size : sizes) { total += size; }
    const auto frames_of = [](size_t frames) { return static_cast<int64_t>(frames); };
    Aligned<float> x(total);
    Aligned<float> c(total / 2);
    for (size_t i = 0; i < total; ++i) { x[i] = sample(i); }
    for (size_t i = 0; i < total / 2; ++i) { c[i] = sample(i + 500); }
    const auto submit_two = [&](const anira_tensor& in,
                                const anira_tensor& coarse,
                                const anira_tensor& out,
                                const anira_job_options* options,
                                anira_status* status) {
        const std::array<anira_tensor, 2> inputs{in, coarse};
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        *status = anira_handler_submit(handler.m_handler,
                                       inputs.data(),
                                       2,
                                       &out,
                                       1,
                                       options,
                                       -1.0,
                                       nullptr,
                                       &ticket);
        return ticket;
    };
    // The oracle: one NEW job, flushed.
    Aligned<float> whole(total);
    anira_status status = ANIRA_OK;
    const Options flushed(0, true);
    const anira_ticket oracle = submit_two(host(x.data(), {1, frames_of(total)}),
                                           host(c.data(), {1, frames_of(total / 2)}),
                                           host(whole.data(), {1, frames_of(total)}),
                                           flushed.m_options,
                                           &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, oracle), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(handler.m_handler, oracle);
    for (size_t t = 0; t < total; ++t) {
        ASSERT_EQ(whole[t], x[t] + c[t / 2]) << "the oracle, frame " << t;
    }
    // The stream, one job at a time.
    const Continued along;
    const Continued last(true);
    Aligned<float> out(30 + 24);
    std::vector<float> stream;
    size_t at = 0;
    for (size_t j = 0; j < sizes.size(); ++j) {
        const size_t frames = sizes[j];
        const anira_tensor in = frames == 0 ? empty_tensor() : host(&x[at], {1, frames_of(frames)});
        const anira_tensor coarse =
            frames == 0 ? empty_tensor() : host(&c[at / 2], {1, frames_of(frames / 2)});
        const anira_ticket ticket =
            submit_two(in,
                       coarse,
                       host(out.data(), {1, frames_of(frames + 24)}),
                       j + 1 == sizes.size() ? last.m_options : along.m_options,
                       &status);
        ASSERT_EQ(status, ANIRA_OK) << "job " << j;
        ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
        const size_t extent = output_extent(handler.m_handler, ticket);
        for (size_t t = 0; t < extent; ++t) { stream.push_back(out[t]); }
        anira_handler_ticket_close(handler.m_handler, ticket);
        at += frames;
    }
    ASSERT_EQ(stream.size(), total);
    for (size_t t = 0; t < total; ++t) { ASSERT_EQ(stream[t], whole[t]) << "frame " << t; }
    // Off the follower's grid, and a follower left out beside a filled anchor.
    EXPECT_EQ(submit_two(host(x.data(), {1, 7}),
                         host(c.data(), {1, 4}),
                         host(out.data(), {1, 30}),
                         along.m_options,
                         &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "an odd extent";
    EXPECT_EQ(submit_two(host(x.data(), {1, 8}),
                         empty_tensor(),
                         host(out.data(), {1, 30}),
                         along.m_options,
                         &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << "an empty follower";
}

// A continued job's Streamed input of another dtype than its spec's (which a processor that fills
// pre_process may convert for a NEW job) is ANIRA_ERROR_CONFIG: the ring holds the spec's; and a
// stretch of another rank is ANIRA_ERROR_CONFIG as a NEW job's is.
TEST(AbiJobStream, SubmitRefusesAContinuedInputOfAnotherDtypeOrRank) {
    const Context context;
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.pre_process = &super_pre;
    const Rig rig(context, filter_model(16, 4), async_contract(1), 1, std::span(&desc, 1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<int16_t> words(24);
    Aligned<float> floats(24);
    Aligned<float> out(48);
    const Continued along;
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(rig.get(),
                     host(words.data(), {1, 24}, ANIRA_DTYPE_I16),
                     host(out.data(), {1, 48}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "another dtype";
    EXPECT_EQ(submit(rig.get(),
                     host(floats.data(), {24}),
                     host(out.data(), {1, 48}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "another rank";
}

// The rings hold what the jobs ahead may read: with the inference held, continued jobs of a hop
// each fill the ring of a handler of parallel 1 (four of its hops, the overlap beside them) and
// the fifth is refused, ANIRA_ERROR_CAPACITY, no ticket, the stream unchanged: once the jobs
// ahead ended the same submit goes through and the stream goes on where it was.
TEST(AbiJobStream, SubmitIsCapacityWhileTheRingHoldsWhatTheJobsAheadRead) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 60);
    const std::vector<float> want = filtered(x.front(), 4);
    Aligned<float> in(12);
    std::array<Aligned<float>, 5> outs{Aligned<float>(12),
                                       Aligned<float>(12),
                                       Aligned<float>(12),
                                       Aligned<float>(12),
                                       Aligned<float>(12)};
    const Continued along;
    std::array<anira_ticket, 5> tickets{};
    rig.m_engine.m_open.store(false);
    for (size_t j = 0; j < 4; ++j) {
        pack(x, j * 12, 12, false, in.data());
        anira_status status = ANIRA_OK;
        tickets[j] = submit(rig.get(),
                            host(in.data(), {1, 12}),
                            host(outs[j].data(), {1, 12}),
                            along.m_options,
                            &status);
        ASSERT_EQ(status, ANIRA_OK) << "job " << j;
    }
    pack(x, 48, 12, false, in.data());
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 12}),
                     host(outs[4].data(), {1, 12}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CAPACITY);
    rig.m_engine.m_open.store(true);
    for (size_t j = 0; j < 4; ++j) {
        ASSERT_EQ(wait_ended(rig.get(), tickets[j]), ANIRA_TICKET_DONE);
    }
    tickets[4] = submit(rig.get(),
                        host(in.data(), {1, 12}),
                        host(outs[4].data(), {1, 12}),
                        along.m_options,
                        &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.get(), tickets[4]), ANIRA_TICKET_DONE);
    for (size_t j = 0; j < 5; ++j) {
        EXPECT_EQ(output_extent(rig.get(), tickets[j]), 12U);
        for (size_t t = 0; t < 12; ++t) {
            ASSERT_EQ(outs[j][t], want[(j * 12) + t]) << "job " << j << ", frame " << t;
        }
        anira_handler_ticket_close(rig.get(), tickets[j]);
    }
}

// The host's buffer is its own again when submit returns: a continued job whose inference is held
// reads its input released at once, and its output is the stream's although the host overwrote
// the buffer before the inference ran.
TEST(AbiJobStream, TheHostsBufferIsReusableWhenSubmitReturns) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 36);
    const std::vector<float> want = filtered(x.front(), 4);
    Aligned<float> in(36);
    Aligned<float> out(36);
    pack(x, 0, 36, false, in.data());
    const Continued along;
    rig.m_engine.m_open.store(false);
    anira_status status = ANIRA_OK;
    const anira_ticket ticket = submit(rig.get(),
                                       host(in.data(), {1, 36}),
                                       host(out.data(), {1, 36}),
                                       along.m_options,
                                       &status);
    ASSERT_EQ(status, ANIRA_OK);
    anira_sync_token token{};
    EXPECT_EQ(anira_handler_ticket_input_released(rig.get(), ticket, 0, &token), ANIRA_OK)
        << "released at submit, its inference held";
    std::fill_n(in.data(), 36, 1.0e6F);
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    ASSERT_EQ(output_extent(rig.get(), ticket), 36U);
    for (size_t t = 0; t < 36; ++t) { ASSERT_EQ(out[t], want[t]) << "frame " << t; }
    anira_handler_ticket_close(rig.get(), ticket);
}

// A stream ends at a tail flush and at a NEW job (a stretch of its own): the next continued job
// starts one with zero history, its head trim applied again.
TEST(AbiJobStream, AFlushOrANewJobEndsTheStream) {
    const Context context;
    const Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 30);
    // The flush runs the stream 3 elements past its data, on zeros.
    std::vector<float> extended = x.front();
    extended.resize(33, 0.0F);
    const std::vector<float> fresh = filtered(extended, 4);
    Aligned<float> in(30);
    pack(x, 0, 30, false, in.data());
    const auto continued = [&](const Continued& options) {
        Aligned<float> out(60);
        std::fill_n(out.data(), 60, -1.0F);
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, 30}),
                                           host(out.data(), {1, 60}),
                                           options.m_options);
        EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        std::vector<float> made(output_extent(rig.get(), ticket));
        for (size_t t = 0; t < made.size(); ++t) { made[t] = out[t]; }
        anira_handler_ticket_close(rig.get(), ticket);
        return made;
    };
    const Continued flushed(true, 3);
    // The stream's first and only job: trimmed by 3, flushed (30 + 3 elements, three windows).
    std::vector<float> made = continued(flushed);
    ASSERT_EQ(made.size(), 30U);
    for (size_t t = 0; t < 30; ++t) { ASSERT_EQ(made[t], fresh[t + 3]) << "frame " << t; }
    // Behind the flush a new stream: the same input makes the same output.
    EXPECT_EQ(continued(flushed), made);
    // A continued job without a flush (a stream of its own, untrimmed: two windows, 6 elements
    // carried), a NEW job, then the flushed one: a new stream again, not the carried one's.
    const Continued along;
    EXPECT_EQ(continued(along).size(), 24U);
    Aligned<float> new_out(30);
    const Options raw(0, false);
    const anira_ticket job =
        submit(rig.get(), host(in.data(), {1, 30}), host(new_out.data(), {1, 30}), raw.m_options);
    ASSERT_EQ(wait_ended(rig.get(), job), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), job);
    EXPECT_EQ(continued(flushed), made);
}

// A continued job's destination is a capacity (D4's rule, §4.3 (c)): its windows' outputs go to
// its front, and a job whose windows write more than it holds fails ANIRA_ERROR_CAPACITY, nothing
// written, the needed extent in its error; the stream goes on behind it.
TEST(AbiJobStream, AContinuedJobPastItsDestinationsCapacityFails) {
    const Context context;
    const Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 48);
    Aligned<float> in(24);
    Aligned<float> out(30);
    std::fill_n(out.data(), 30, -1.0F);
    const Continued along;
    pack(x, 0, 24, false, in.data());
    const anira_ticket short_job =
        submit(rig.get(), host(in.data(), {1, 24}), host(out.data(), {1, 20}), along.m_options);
    ASSERT_EQ(wait_ended(rig.get(), short_job), ANIRA_TICKET_FAILED);
    anira_error error = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_ticket_error(rig.get(), short_job, &error), ANIRA_OK);
    EXPECT_EQ(error.status, ANIRA_ERROR_CAPACITY) << error.message;
    EXPECT_NE(std::string(error.message).find("capacity of 20 (it needs 24)"), std::string::npos)
        << error.message;
    for (size_t t = 0; t < 30; ++t) { ASSERT_EQ(out[t], -1.0F) << "nothing written, frame " << t; }
    anira_handler_ticket_close(rig.get(), short_job);
    // Its windows' output is lost and the stream goes on (D5, D9): the next continued job's
    // windows read the failed job's input as their history, its sequence counts the lost windows,
    // and it reports the break, on its ticket and on its first window's engine call.
    pack(x, 24, 24, false, in.data());
    const std::vector<float> want =
        filtered(std::vector<float>(x.front().begin(), x.front().begin() + 48), 4);
    const anira_ticket next =
        submit(rig.get(), host(in.data(), {1, 24}), host(out.data(), {1, 30}), along.m_options);
    ASSERT_EQ(wait_ended(rig.get(), next), ANIRA_TICKET_DONE);
    EXPECT_EQ(output_extent(rig.get(), next), 24U);
    for (size_t t = 0; t < 24; ++t) { ASSERT_EQ(out[t], want[24 + t]) << "frame " << t; }
    const anira_ticket_info info = info_of(rig.get(), next);
    EXPECT_EQ(info.discontinuity, 1U);
    EXPECT_EQ(info.sequence, 2U) << "behind the failed job's two windows";
    anira_handler_ticket_close(rig.get(), next);
    const auto calls = rig.m_engine.continuity();
    ASSERT_EQ(calls.size(), 2U) << "the failed job ran no inference";
    EXPECT_EQ(calls[0], std::make_pair(uint32_t{2}, true));
    EXPECT_EQ(calls[1], std::make_pair(uint32_t{3}, false));
}

// A cancelled continued job breaks its stream (D5, D9, D32), which goes on: its successor,
// submitted once it ended, makes what the stream with the lost windows skipped makes (its windows
// read the lost job's input as their history), reports the discontinuity on its ticket, and its
// first window's engine call carries ANIRA_ENGINE_CALL_DISCONTINUITY; its sequence counts the lost
// windows, and the one behind it reports nothing more. Before the break the windows count on from
// the stream's first.
TEST(AbiJobStream, ACancelledJobsSuccessorContinuesTheStreamAndSaysSo) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 96);
    Aligned<float> in(24);
    Aligned<float> out(48);
    const Continued along;
    const auto run = [&](size_t from) {
        pack(x, from, 24, false, in.data());
        const anira_ticket ticket =
            submit(rig.get(), host(in.data(), {1, 24}), host(out.data(), {1, 48}), along.m_options);
        EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        const anira_ticket_info info = info_of(rig.get(), ticket);
        anira_handler_ticket_close(rig.get(), ticket);
        return info;
    };
    EXPECT_EQ(run(0).sequence, 0U);
    EXPECT_EQ(run(24).sequence, 2U) << "two windows of 12 before it";
    // A job held at the gate, cancelled before it ran.
    rig.m_engine.m_open.store(false);
    pack(x, 48, 24, false, in.data());
    const anira_ticket cancelled =
        submit(rig.get(), host(in.data(), {1, 24}), host(out.data(), {1, 48}), along.m_options);
    ASSERT_EQ(anira_handler_ticket_cancel(rig.get(), cancelled), ANIRA_OK);
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(rig.get(), cancelled), ANIRA_TICKET_CANCELLED);
    anira_handler_ticket_close(rig.get(), cancelled);
    rig.m_engine.forget_continuity();
    const anira_ticket_info successor = run(72);
    EXPECT_EQ(successor.discontinuity, 1U);
    EXPECT_EQ(successor.sequence, 6U) << "behind the cancelled job's two windows";
    const std::vector<float> want = filtered(x.front(), 4);
    for (size_t t = 0; t < 24; ++t) {
        ASSERT_EQ(out[t], want[72 + t]) << "the stream goes on, frame " << t;
    }
    const auto calls = rig.m_engine.continuity();
    ASSERT_EQ(calls.size(), 2U);
    EXPECT_EQ(calls[0], std::make_pair(uint32_t{6}, true)) << "the first window after the break";
    EXPECT_EQ(calls[1], std::make_pair(uint32_t{7}, false));
    const anira_ticket_info behind = run(0);
    EXPECT_EQ(behind.discontinuity, 0U);
    EXPECT_EQ(behind.sequence, 8U);
}

// A job already on the run list behind a lost one (the analyser's case: jobs in flight) reports
// the loss at its run (D9, D32): its first window's engine call carries
// ANIRA_ENGINE_CALL_DISCONTINUITY and its ticket discontinuity 1, the stream goes on (its windows
// read the lost job's input, so its output is the stream's) and its sequence counts on; the job
// behind it reports nothing more.
TEST(AbiJobStream, AJobInFlightBehindALostOneReportsTheBreakAtItsRun) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 96);
    const std::vector<float> want = filtered(x.front(), 4);
    Aligned<float> in(24);
    std::array<Aligned<float>, 4> outs{Aligned<float>(48),
                                       Aligned<float>(48),
                                       Aligned<float>(48),
                                       Aligned<float>(48)};
    const Continued along;
    std::array<anira_ticket, 4> tickets{};
    const auto submit_part = [&](size_t j) {
        pack(x, j * 24, 24, false, in.data());
        anira_status status = ANIRA_OK;
        tickets.at(j) = submit(rig.get(),
                               host(in.data(), {1, 24}),
                               host(outs.at(j).data(), {1, 48}),
                               along.m_options,
                               &status);
        EXPECT_EQ(status, ANIRA_OK) << "job " << j;
    };
    submit_part(0);
    ASSERT_EQ(wait_ended(rig.get(), tickets[0]), ANIRA_TICKET_DONE);
    rig.m_engine.m_open.store(false);
    submit_part(1);  // lost below
    submit_part(2);  // on the run list behind it
    ASSERT_EQ(anira_handler_ticket_cancel(rig.get(), tickets[1]), ANIRA_OK);
    rig.m_engine.forget_continuity();
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(rig.get(), tickets[1]), ANIRA_TICKET_CANCELLED);
    ASSERT_EQ(wait_ended(rig.get(), tickets[2]), ANIRA_TICKET_DONE);
    const anira_ticket_info behind = info_of(rig.get(), tickets[2]);
    EXPECT_EQ(behind.discontinuity, 1U);
    EXPECT_EQ(behind.sequence, 4U);
    for (size_t t = 0; t < 24; ++t) {
        ASSERT_EQ(outs[2][t], want[48 + t]) << "the stream goes on, frame " << t;
    }
    submit_part(3);
    ASSERT_EQ(wait_ended(rig.get(), tickets[3]), ANIRA_TICKET_DONE);
    const anira_ticket_info next = info_of(rig.get(), tickets[3]);
    EXPECT_EQ(next.discontinuity, 0U) << "one report per loss";
    EXPECT_EQ(next.sequence, 6U);
    bool reported = false;
    for (const auto& [sequence, discontinuity] : rig.m_engine.continuity()) {
        if (sequence == 4) { reported = discontinuity; }
        if (sequence > 4) { EXPECT_FALSE(discontinuity) << "window " << sequence; }
    }
    EXPECT_TRUE(reported) << "the bit on the first window of the job behind the lost one";
    for (const anira_ticket ticket : tickets) { anira_handler_ticket_close(rig.get(), ticket); }
}

// Where a loss is reported (D9): a job that completes no window reports nothing and leaves the
// loss to the stream's next window, whose job reports it; a NEW job between a loss and the next
// continued job ends the lost stream, and the next one reports nothing; a submit refused behind a
// loss leaves it to the next job; a job that flushes behind a loss reports it, and the stream
// behind the flush starts clean; a lost job that flushed ended its stream, so nothing reports it.
TEST(AbiJobStream, ALossWaitsForTheNextWindowOfItsStream) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(24);
    Aligned<float> out(48);
    const Continued along;
    const auto run = [&](int64_t frames, const Continued& options) {
        anira_status status = ANIRA_OK;
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, frames}),
                                           host(out.data(), {1, 48}),
                                           options.m_options,
                                           &status);
        EXPECT_EQ(status, ANIRA_OK);
        EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        const anira_ticket_info info = info_of(rig.get(), ticket);
        anira_handler_ticket_close(rig.get(), ticket);
        return info;
    };
    const auto lose = [&](const Continued& options) {
        rig.m_engine.m_open.store(false);
        const anira_ticket lost = submit(rig.get(),
                                         host(in.data(), {1, 24}),
                                         host(out.data(), {1, 48}),
                                         options.m_options);
        EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), lost), ANIRA_OK);
        rig.m_engine.m_open.store(true);
        EXPECT_EQ(wait_ended(rig.get(), lost), ANIRA_TICKET_CANCELLED);
        anira_handler_ticket_close(rig.get(), lost);
    };
    run(24, along);
    lose(along);
    rig.m_engine.forget_continuity();
    const anira_ticket_info windowless = run(5, along);
    EXPECT_EQ(windowless.discontinuity, 0U);
    EXPECT_EQ(windowless.chunks, 0U);
    EXPECT_EQ(windowless.sequence, 4U);
    const anira_ticket_info next = run(24, along);
    EXPECT_EQ(next.discontinuity, 1U);
    EXPECT_EQ(next.sequence, 4U);
    const auto calls = rig.m_engine.continuity();
    ASSERT_FALSE(calls.empty());
    EXPECT_EQ(calls.front(), std::make_pair(uint32_t{4}, true)) << "the loss waited for a window";

    // A loss, then a NEW job: the next continued job starts a stream behind a clean end.
    lose(along);
    const Options raw(0, false);
    anira_status status = ANIRA_OK;
    const anira_ticket fresh = submit(rig.get(),
                                      host(in.data(), {1, 24}),
                                      host(out.data(), {1, 24}),
                                      raw.m_options,
                                      &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.get(), fresh), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), fresh);
    const anira_ticket_info behind_new = run(24, along);
    EXPECT_EQ(behind_new.discontinuity, 0U) << "behind a NEW job";
    EXPECT_EQ(behind_new.sequence, 0U);

    // A loss, then a continued submit refused (longer than the ring takes: 3 hops of 12 at
    // parallel 1): the next job reports it.
    lose(along);
    Aligned<float> longer(48);
    EXPECT_EQ(submit(rig.get(),
                     host(longer.data(), {1, 48}),
                     host(out.data(), {1, 48}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    EXPECT_EQ(run(24, along).discontinuity, 1U) << "the refused submit left the loss";

    // A loss, then a job that flushes the stream: it is behind the loss and reports it; the next
    // continued job starts a stream of its own.
    const Continued flushed(true);
    lose(along);
    EXPECT_EQ(run(24, flushed).discontinuity, 1U) << "the flushing job behind the loss";
    const anira_ticket_info behind_flush = run(24, along);
    EXPECT_EQ(behind_flush.discontinuity, 0U);
    EXPECT_EQ(behind_flush.sequence, 0U);

    // A lost job that flushed: its stream ended with it, so the next continued job, which starts
    // a stream, reports nothing.
    lose(flushed);
    const anira_ticket_info behind_lost_flush = run(24, along);
    EXPECT_EQ(behind_lost_flush.discontinuity, 0U);
    EXPECT_EQ(behind_lost_flush.sequence, 0U);
}

// A loss never restarts a stream (D9): a continued job that ends cancelled loses its windows'
// output alone, and the stream goes on as if those windows were skipped, here for a stateful
// model whose declared state counts its inferences. The job of the stream behind the lost one
// reports the break, whether it was on the run list already or was submitted once the lost one
// ended: its windows read the lost job's input as their history, its state is what the windows
// that ran left, and its sequence counts the lost windows. A cancelled job that completes no
// window loses nothing: its input is the next window's.
TEST(AbiJobStream, AStatefulStreamGoesOnPastALostJobAsIfItsWindowsWereSkipped) {
    const Context context;
    StatefulFilter engine;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, stateful_filter_model(), candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    const Channels x = signal_of(1, 108);
    const std::vector<float> f = filtered(x.front(), 4);
    const anira_tensor none = empty_tensor();
    const Continued along;
    std::vector<std::unique_ptr<Aligned<float>>> outs;
    struct Job {
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
        Aligned<float>* m_out = nullptr;
    };
    // A continued job of x's frames [from, from + frames), its destination 24 frames.
    const auto job = [&](size_t from, size_t frames) {
        Aligned<float> in(frames);
        pack(x, from, frames, false, in.data());
        outs.push_back(std::make_unique<Aligned<float>>(24));
        const std::array<anira_tensor, 2> inputs{host(in.data(), {1, static_cast<int64_t>(frames)}),
                                                 none};
        const std::array<anira_tensor, 2> outputs{host(outs.back()->data(), {1, 24}), none};
        Job made{.m_ticket = ANIRA_TICKET_INVALID, .m_out = outs.back().get()};
        EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                       inputs.data(),
                                       2,
                                       outputs.data(),
                                       2,
                                       along.m_options,
                                       -1.0,
                                       nullptr,
                                       &made.m_ticket),
                  ANIRA_OK);
        return made;
    };
    // A job that ends DONE: its sequence, whether it reports a loss, and its one window, the
    // filter at its stream position `at` plus the state, the inferences that ran before it.
    const auto check =
        [&](const Job& done, size_t at, uint32_t sequence, bool reports, float state) {
            ASSERT_EQ(wait_ended(handler.m_handler, done.m_ticket), ANIRA_TICKET_DONE);
            const anira_ticket_info info = info_of(handler.m_handler, done.m_ticket);
            EXPECT_EQ(info.sequence, sequence) << "frame " << at;
            EXPECT_EQ(info.discontinuity, reports ? 1U : 0U) << "frame " << at;
            ASSERT_EQ(output_extent(handler.m_handler, done.m_ticket), 12U);
            for (size_t t = 0; t < 12; ++t) {
                ASSERT_NEAR((*done.m_out)[t], f[at + t] + state, 1.0e-4F) << "frame " << at + t;
            }
            anira_handler_ticket_close(handler.m_handler, done.m_ticket);
        };
    const auto cancelled = [&](const Job& lost) {
        EXPECT_EQ(wait_ended(handler.m_handler, lost.m_ticket), ANIRA_TICKET_CANCELLED);
        const anira_ticket_info info = info_of(handler.m_handler, lost.m_ticket);
        anira_handler_ticket_close(handler.m_handler, lost.m_ticket);
        return info;
    };
    check(job(0, 12), 0, 0, false, 0.0F);

    // A job on the run list behind the lost one reports the loss: the stateful jobs start one at
    // a time in submit order, the first one held at the gate.
    engine.m_open.store(false);
    const Job ahead = job(12, 12);
    const Job lost = job(24, 12);
    const Job behind = job(36, 12);
    ASSERT_EQ(anira_handler_ticket_cancel(handler.m_handler, lost.m_ticket), ANIRA_OK);
    engine.m_open.store(true);
    check(ahead, 12, 1, false, 1.0F);
    cancelled(lost);
    check(behind, 36, 3, true, 2.0F);

    // A job submitted once the lost one ended reports it.
    engine.m_open.store(false);
    const Job held = job(48, 12);
    const Job dropped = job(60, 12);
    ASSERT_EQ(anira_handler_ticket_cancel(handler.m_handler, dropped.m_ticket), ANIRA_OK);
    engine.m_open.store(true);
    check(held, 48, 4, false, 3.0F);
    cancelled(dropped);
    check(job(72, 12), 72, 6, true, 4.0F);

    // A cancelled job that completes no window loses nothing.
    engine.m_open.store(false);
    const Job before = job(84, 12);
    const Job windowless = job(96, 6);
    ASSERT_EQ(anira_handler_ticket_cancel(handler.m_handler, windowless.m_ticket), ANIRA_OK);
    engine.m_open.store(true);
    check(before, 84, 7, false, 5.0F);
    EXPECT_EQ(cancelled(windowless).chunks, 0U);
    check(job(102, 6), 96, 8, false, 6.0F);
}

/// What a processor's pre_process saw of each chunk's continuity (anira_processor_continuity).
std::mutex g_seen_mutex;
std::vector<std::pair<uint32_t, bool>> g_seen_continuity;

anira_status ANIRA_CALL record_continuity(const anira_processor_ctx* ctx, void*, void*) noexcept {
    uint32_t sequence = 7;
    anira_bool discontinuity = 7;
    if (anira_processor_continuity(ctx, &sequence, &discontinuity) != ANIRA_OK) {
        return ANIRA_ERROR_INTERNAL;
    }
    {
        const std::scoped_lock lock(g_seen_mutex);
        g_seen_continuity.emplace_back(sequence, discontinuity != 0U);
    }
    return anira_processor_default_pre_process(ctx);
}

// The processor sees what the engine sees (D32): anira_processor_continuity in pre_process
// answers each window's index in its stream, consecutive across a stream's continued jobs.
TEST(AbiJobStream, AProcessorSeesTheChunksContinuity) {
    const Context context;
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.pre_process = &record_continuity;
    const Rig rig(context, filter_model(16, 4), async_contract(1), 1, std::span(&desc, 1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    {
        const std::scoped_lock lock(g_seen_mutex);
        g_seen_continuity.clear();
    }
    Aligned<float> in(24);
    Aligned<float> out(48);
    const Continued along;
    for (int j = 0; j < 3; ++j) {
        const anira_ticket ticket =
            submit(rig.get(), host(in.data(), {1, 24}), host(out.data(), {1, 48}), along.m_options);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(rig.get(), ticket);
    }
    const std::scoped_lock lock(g_seen_mutex);
    ASSERT_EQ(g_seen_continuity.size(), 6U);
    for (uint32_t k = 0; k < 6; ++k) {
        EXPECT_EQ(g_seen_continuity[k], std::make_pair(k, false)) << "window " << k;
    }
    // A NULL out is refused.
    uint32_t sequence = 0;
    EXPECT_EQ(anira_processor_continuity(nullptr, &sequence, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

// What a continued job cannot be, refused at submit with no ticket: under an unbounded effective
// window (no ring), under the edge cost ANIRA_EDGE_ZERO_COPY (its inputs are copied), and longer
// than the ring takes.
TEST(AbiJobStream, SubmitRefusesWhatAContinuedJobCannotBe) {
    const Context context;
    Aligned<float> in(256);
    Aligned<float> out(256);
    const Continued along;
    const auto refused = [&](const Rig& rig, int64_t frames, anira_status want, const char* what) {
        anira_status status = ANIRA_OK;
        EXPECT_EQ(submit(rig.get(),
                         host(in.data(), {1, frames}),
                         host(out.data(), {1, 256}),
                         along.m_options,
                         &status),
                  ANIRA_TICKET_INVALID)
            << what;
        EXPECT_EQ(status, want) << what;
    };
    {
        const Rig rig(context, unbounded_model(0, 0), async_contract());
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        refused(rig, 32, ANIRA_ERROR_CONFIG, "an unbounded window");
    }
    {
        const Rig rig(context, filter_model(16, 0), async_contract(1, {}, ANIRA_EDGE_ZERO_COPY));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        refused(rig, 32, ANIRA_ERROR_CONFIG, "the edge cost ANIRA_EDGE_ZERO_COPY");
    }
    {
        // Parallel 1, a hop of 12: a continued job holds up to 3 * 12 = 36 elements.
        const Rig rig(context, filter_model(16, 4), async_contract(1));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        refused(rig, 37, ANIRA_ERROR_CONFIG, "longer than the ring takes");
        anira_status status = ANIRA_OK;
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, 36}),
                                           host(out.data(), {1, 256}),
                                           along.m_options,
                                           &status);
        EXPECT_EQ(status, ANIRA_OK) << "the longest";
        EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// A continued stream's head trim and tail flush are checked at submit as a NEW job's are: a flush
// that runs the stream past int64, or past 2^32 - 1 windows, and a trim that starts a destination
// past int64 are ANIRA_ERROR_CONFIG, no ticket, the stream unchanged.
TEST(AbiJobStream, SubmitRefusesATrimOrAFlushPastWhatAStreamHolds) {
    const Context context;
    const Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const Channels x = signal_of(1, 24);
    const std::vector<float> want = filtered(x.front(), 4);
    Aligned<float> in(24);
    Aligned<float> out(64);
    pack(x, 0, 24, false, in.data());
    const auto status_of = [&](const Continued& options) {
        anira_status status = ANIRA_OK;
        const anira_ticket ticket = submit(rig.get(),
                                           host(in.data(), {1, 24}),
                                           host(out.data(), {1, 64}),
                                           options.m_options,
                                           &status);
        if (ticket != ANIRA_TICKET_INVALID) {
            EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
            anira_handler_ticket_close(rig.get(), ticket);
        }
        return status;
    };
    EXPECT_EQ(status_of(Continued(true, INT64_MAX)), ANIRA_ERROR_CONFIG) << "a flush past int64";
    EXPECT_EQ(status_of(Continued(true, int64_t{1} << 40)), ANIRA_ERROR_CONFIG)
        << "a flush of 2^40 / 12 windows";
    // A flushed stream: the next one begins at 24, where a trim of int64 starts no destination.
    EXPECT_EQ(status_of(Continued(true)), ANIRA_OK);
    EXPECT_EQ(status_of(Continued({}, INT64_MAX)), ANIRA_ERROR_CONFIG)
        << "a destination past int64";
    // Nothing of the refused jobs stayed: a stream starts with zero history.
    std::fill_n(out.data(), 64, -1.0F);
    EXPECT_EQ(status_of(Continued(true)), ANIRA_OK);
    for (size_t t = 0; t < 24; ++t) { ASSERT_EQ(out[t], want[t]) << "frame " << t; }

    // An output at half the anchor's rate: a trim of its elements whose anchor elements (twice
    // as many) pass int64 is refused when the job flushes.
    ModelConfig half = custom_model(2);
    half.input(stream("in", 1, 16, 16, 4));
    TensorSpec slow = stream("out", 1, 6, 6, 0);
    slow.time_ratio(1, 2);
    half.output(slow);
    const Rig halved(context, half, async_contract(1));
    ASSERT_EQ(halved.m_status, ANIRA_OK) << halved.m_handler.m_err.message;
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(halved.get(),
                     host(in.data(), {1, 24}),
                     host(out.data(), {1, 32}),
                     Continued(true, (INT64_MAX / 2) + 1).m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "a flush whose trim passes int64 in anchor elements";
}

// A stream that starts behind a flush begins at the end of the flushed stream's data, not behind
// the zero windows its flush ran past it: while those windows are held, a continued job that fits
// the ring beside the flushed job's data is accepted (behind the flush's windows it would not
// be), and makes a fresh stream's output.
TEST(AbiJobStream, AStreamBehindAFlushBeginsAtItsDataNotItsFlush) {
    const Context context;
    Rig rig(context, filter_model(16, 4), async_contract(1));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    // Parallel 1, a hop of 12: the ring holds 4 * 12 elements and the overlap of 4.
    const Channels x = signal_of(1, 36);
    const std::vector<float> fresh = filtered(x.front(), 4);
    Aligned<float> first(12);
    Aligned<float> second(36);
    Aligned<float> flushed_out(64);
    Aligned<float> out(48);
    pack(x, 0, 12, false, first.data());
    pack(x, 0, 36, false, second.data());
    rig.m_engine.m_open.store(false);
    // 12 elements and a flush of a trim of 40: five windows, to 60, held at the gate.
    const Continued flushed(true, 40);
    anira_status status = ANIRA_OK;
    const anira_ticket held = submit(rig.get(),
                                     host(first.data(), {1, 12}),
                                     host(flushed_out.data(), {1, 64}),
                                     flushed.m_options,
                                     &status);
    ASSERT_EQ(status, ANIRA_OK);
    // The next stream begins at 12: its 36 elements and the held job's (from 12 - 12 - 4) fit the
    // 52 frames; from 60 on they would not.
    const Continued last(true);
    const anira_ticket next = submit(rig.get(),
                                     host(second.data(), {1, 36}),
                                     host(out.data(), {1, 48}),
                                     last.m_options,
                                     &status);
    ASSERT_EQ(status, ANIRA_OK) << "a stream behind a flush begins at its data's end";
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(rig.get(), held), ANIRA_TICKET_DONE);
    // The held job's destination from its trim on: the flush's zeros alone (its windows read its
    // 12 elements, which the next stream left untouched, and zeros past them).
    ASSERT_EQ(output_extent(rig.get(), held), 12U);
    for (size_t t = 0; t < 12; ++t) { ASSERT_EQ(flushed_out[t], 0.0F) << "flushed, frame " << t; }
    ASSERT_EQ(wait_ended(rig.get(), next), ANIRA_TICKET_DONE);
    ASSERT_EQ(output_extent(rig.get(), next), 36U);
    for (size_t t = 0; t < 36; ++t) { ASSERT_EQ(out[t], fresh[t]) << "frame " << t; }
    anira_handler_ticket_close(rig.get(), held);
    anira_handler_ticket_close(rig.get(), next);
}

// A generator's continued job (its Streamed output the anchor) carries the declared state alone,
// a stretch of its own, and its tail flush follows its stream as every job's does: unset, a
// CONTINUE job does not flush, so a trimmed destination's tail past its stream is zeros; asked
// for, it flushes as a NEW job does by default.
TEST(AbiJobStream, AContinuedGeneratorFlushesWhereItAsks) {
    const Context context;
    Generator engine;
    ModelConfig model = custom_model(1);
    model.input(anira_test::static_tensor("value", {1}));
    model.output(stream("out", 1, 32, 32, 0));
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    Aligned<float> value(1);
    value[0] = 0.25F;
    Aligned<float> out(100);
    const auto run = [&](std::optional<bool> flush) {
        const Continued options(flush, 10);
        std::fill_n(out.data(), 100, -1.0F);
        const anira_tensor in = host(value.data(), {1});
        const anira_tensor sink = host(out.data(), {1, 100});
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                       &in,
                                       1,
                                       &sink,
                                       1,
                                       options.m_options,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_OK);
        EXPECT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(handler.m_handler, ticket);
    };
    run({});
    for (size_t n = 0; n < 100; ++n) {
        ASSERT_EQ(out[n], n < 90 ? 0.25F : 0.0F) << "unset: no flush, sample " << n;
    }
    run(true);
    for (size_t n = 0; n < 100; ++n) { ASSERT_EQ(out[n], 0.25F) << "flushed, sample " << n; }
}

// A model whose Streamed anchor is an output, with a Streamed input beside it: a continued job is
// ANIRA_ERROR_NOT_SUPPORTED, no ticket (no stream carries the input's history yet); a NEW job runs.
TEST(AbiJobStream, AContinuedJobOfAnOutputAnchorWithAStreamedInputIsNotSupported) {
    const Context context;
    ModelConfig model = custom_model(1);
    TensorSpec in = stream("in", 1, 16, 16, 0);
    in.time_ratio(1, 1);
    model.input(in);
    model.output(stream("out", 1, 16, 16, 0));
    model.anchor("out");
    const Rig rig(context, model, async_contract());
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> input(32);
    Aligned<float> output(32);
    for (size_t i = 0; i < 32; ++i) { input[i] = sample(i); }
    const Continued along;
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit(rig.get(),
                     host(input.data(), {1, 32}),
                     host(output.data(), {1, 32}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_NOT_SUPPORTED);
    const anira_ticket ticket =
        submit(rig.get(), host(input.data(), {1, 32}), host(output.data(), {1, 32}));
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 32; ++i) { ASSERT_EQ(output[i], input[i]) << "sample " << i; }
    anira_handler_ticket_close(rig.get(), ticket);
}

/// An Async contract of parallel 1, with the host's block maximum where one is given.
ContractHandle block_contract(std::optional<int64_t> host_block_max) {
    anira::Async async;
    async.parallel = 1;
    async.host_block_max = host_block_max;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    return ContractHandle(async);
}

// The analyser case (#349): a hop of 256 at parallel 1 takes continued jobs of up to 3 hops (768
// elements), so a host's 1024-element block is refused at submit, ANIRA_ERROR_CONFIG; with the
// host's block maximum of 1024 declared the stream's ring holds it, and blocks of 1024 make what
// one NEW job over their concatenation makes.
TEST(AbiJobStream, AHostBlockMaximumLetsLongerBlocksFeedTheStream) {
    const Context context;
    const Channels x = signal_of(1, size_t{1024} * 6);
    Aligned<float> in(1024);
    Aligned<float> out(1024 + 256);
    pack(x, 0, 1024, false, in.data());
    {
        const Rig rig(context, filter_model(260, 4), block_contract(std::nullopt));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        const Continued along;
        anira_status status = ANIRA_OK;
        EXPECT_EQ(submit(rig.get(),
                         host(in.data(), {1, 1024}),
                         host(out.data(), {1, 1280}),
                         along.m_options,
                         &status),
                  ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "longer than 3 hops, none declared";
    }
    const Rig rig(context, filter_model(260, 4), block_contract(1024));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    {
        // Up to 3 hops and the block maximum: 768 + 1024 = 1792 elements, one more refused (a
        // stream of its own that flushes, so the next stream starts afresh).
        Aligned<float> longest(1793);
        Aligned<float> sink(1793 + 256);
        const Continued flushed(true);
        anira_status status = ANIRA_OK;
        EXPECT_EQ(submit(rig.get(),
                         host(longest.data(), {1, 1793}),
                         host(sink.data(), {1, 1793 + 256}),
                         flushed.m_options,
                         &status),
                  ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "past 3 hops and the declared block";
        const anira_ticket fits = submit(rig.get(),
                                         host(longest.data(), {1, 1792}),
                                         host(sink.data(), {1, 1792 + 256}),
                                         flushed.m_options,
                                         &status);
        EXPECT_EQ(status, ANIRA_OK) << "3 hops and the declared block";
        EXPECT_EQ(wait_ended(rig.get(), fits), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(rig.get(), fits);
    }
    const Channels oracle = run_new(rig.get(), x, false, 0);
    const ContinuedRun run =
        run_continued(rig.get(), x, false, std::vector<size_t>(6, 1024), 0, 256, false);
    ASSERT_EQ(run.m_output.front().size(), x.front().size());
    for (size_t t = 0; t < x.front().size(); ++t) {
        ASSERT_EQ(run.m_output.front()[t], oracle.front()[t]) << "frame " << t;
    }
}

// The host's block maximum sizes the stream's ring: prepare refuses one where the handler has
// none (an unbounded effective window, a generator's output anchor, a model without a Streamed
// tensor, the edge cost ANIRA_EDGE_ZERO_COPY) and one at which the ring
// passes the address space, ANIRA_ERROR_CONFIG naming host_block_max.
TEST(AbiJobStream, PrepareRefusesAHostBlockMaximumWithoutARingToSize) {
    const Context context;
    const auto refused = [&](const ModelConfig& model, int64_t host_block_max, const char* what) {
        const Rig rig(context, model, block_contract(host_block_max));
        EXPECT_EQ(rig.m_status, ANIRA_ERROR_CONFIG) << what;
        EXPECT_NE(std::string(rig.m_handler.m_err.message).find("host_block_max"),
                  std::string::npos)
            << what << ": " << rig.m_handler.m_err.message;
    };
    refused(unbounded_model(0, 0), 1024, "an unbounded effective window");
    ModelConfig generator = custom_model(1);
    generator.input(anira_test::static_tensor("value", {1}));
    generator.output(stream("out", 1, 32, 32, 0));
    refused(generator, 1024, "a generator's output anchor");
    // 8192 channels and a block of 2^53 - 1 elements: the ring's bytes pass int64.
    refused(filter_model(16, 4, 8192), (int64_t{1} << 53) - 1, "a ring past the address space");
    // A model of Buffer tensors alone: its jobs are one inference each, no stream.
    ModelConfig buffers = custom_model(1);
    TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    in.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, 16);
    buffers.input(in);
    TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    out.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, 16);
    buffers.output(out);
    refused(buffers, 1024, "a model without a Streamed tensor");
    // Under the edge cost ANIRA_EDGE_ZERO_COPY no continued job runs: its inputs are copied.
    anira::Async zero_copy;
    zero_copy.parallel = 1;
    zero_copy.host_block_max = 1024;
    zero_copy.edge_cost = ANIRA_EDGE_ZERO_COPY;
    const Rig copied(context, filter_model(16, 0), ContractHandle(zero_copy));
    EXPECT_EQ(copied.m_status, ANIRA_ERROR_CONFIG) << "the edge cost ANIRA_EDGE_ZERO_COPY";
    EXPECT_NE(std::string(copied.m_handler.m_err.message).find("host_block_max"), std::string::npos)
        << copied.m_handler.m_err.message;
}

// The list of the jobs that may read a ring holds 2 * max_tickets of them, and a job with windows
// joins it: with its head held and the jobs behind it ended (failed at their start, a destination
// past its capacity) yet not let go, a continued job with windows is ANIRA_ERROR_CAPACITY, while
// one that completes no window joins no list and is taken.
TEST(AbiJobStream, AFullListRefusesAJobWithWindowsAlone) {
    const Context context;
    anira::Async async;
    async.parallel = 2;
    async.max_tickets = 2;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    Rig rig(context, filter_model(16, 4), ContractHandle(async));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(12);
    Aligned<float> out(12);
    const Continued along;
    rig.m_engine.m_open.store(false);
    anira_status status = ANIRA_OK;
    const anira_ticket head = submit(rig.get(),
                                     host(in.data(), {1, 12}),
                                     host(out.data(), {1, 12}),
                                     along.m_options,
                                     &status);
    ASSERT_EQ(status, ANIRA_OK);
    // Three jobs whose one window writes 12 into a destination of 4: each fails at its start on
    // the second thread, ends and is closed, its entry behind the held head.
    for (int j = 0; j < 3; ++j) {
        const anira_ticket failed = submit(rig.get(),
                                           host(in.data(), {1, 12}),
                                           host(out.data(), {1, 4}),
                                           along.m_options,
                                           &status);
        ASSERT_EQ(status, ANIRA_OK) << "job " << j;
        ASSERT_EQ(wait_ended(rig.get(), failed), ANIRA_TICKET_FAILED) << "job " << j;
        anira_handler_ticket_close(rig.get(), failed);
    }
    EXPECT_EQ(submit(rig.get(),
                     host(in.data(), {1, 12}),
                     host(out.data(), {1, 12}),
                     along.m_options,
                     &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CAPACITY) << "a job with a window: the list is full";
    const anira_ticket windowless = submit(rig.get(),
                                           host(in.data(), {1, 4}),
                                           host(out.data(), {1, 12}),
                                           along.m_options,
                                           &status);
    EXPECT_EQ(status, ANIRA_OK) << "a job that completes no window";
    rig.m_engine.m_open.store(true);
    EXPECT_EQ(wait_ended(rig.get(), head), ANIRA_TICKET_DONE);
    EXPECT_EQ(wait_ended(rig.get(), windowless), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), head);
    anira_handler_ticket_close(rig.get(), windowless);
}

// Continued submits from two threads at once, NEW ones on a third: one feeds the stream at a
// time, the other is refused ANIRA_ERROR_CONCURRENT_CALL (or, the ring full,
// ANIRA_ERROR_CAPACITY), no ticket; every accepted job ends DONE.
TEST(AbiJobStream, ConcurrentContinuedSubmitsFeedTheStreamOneAtATime) {
    const Context context;
    const Rig rig(context, filter_model(16, 4), async_contract(2));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    std::atomic<int> accepted{0};
    std::atomic<int> concurrent{0};
    const auto feed = [&](int seed) {
        Aligned<float> in(12);
        Aligned<float> out(48);
        const Continued along;
        for (size_t i = 0; i < 12; ++i) { in[i] = sample(i + static_cast<size_t>(seed)); }
        for (int round = 0; round < 300; ++round) {
            anira_status status = ANIRA_OK;
            const anira_ticket ticket = submit(rig.get(),
                                               host(in.data(), {1, 12}),
                                               host(out.data(), {1, 48}),
                                               along.m_options,
                                               &status);
            if (status == ANIRA_OK) {
                accepted.fetch_add(1);
                EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
                anira_handler_ticket_close(rig.get(), ticket);
            } else {
                EXPECT_TRUE(status == ANIRA_ERROR_CONCURRENT_CALL || status == ANIRA_ERROR_CAPACITY)
                    << anira_status_string(status);
                EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
                if (status == ANIRA_ERROR_CONCURRENT_CALL) { concurrent.fetch_add(1); }
            }
        }
    };
    // NEW jobs on a third thread reuse the ticket slots the stream's look reads, and end its
    // stream now and then.
    std::atomic<bool> feeding{true};
    std::thread news([&] {
        Aligned<float> in(24);
        Aligned<float> out(24);
        while (feeding.load()) {
            anira_status status = ANIRA_OK;
            const anira_ticket ticket = submit(rig.get(),
                                               host(in.data(), {1, 24}),
                                               host(out.data(), {1, 24}),
                                               nullptr,
                                               &status);
            if (status != ANIRA_OK) {
                EXPECT_EQ(status, ANIRA_ERROR_CAPACITY) << anira_status_string(status);
                continue;
            }
            EXPECT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
            anira_handler_ticket_close(rig.get(), ticket);
        }
    });
    std::thread other(feed, 100);
    feed(0);
    other.join();
    feeding.store(false);
    news.join();
    EXPECT_GT(accepted.load(), 0);
    RecordProperty("concurrent_refusals", concurrent.load());
}

// A continued job's submit (the ring's release, the copy into the ring, wrapping round it, the
// plan of its windows) and its info run inside a nonblocking scope, round after round, a flush
// now and then starting the stream over.
TEST(AbiJobStream, AContinuedSubmitRunsInsideANonblockingScope) {
    const Context context;
    const Rig rig(context, filter_model(16, 4, 2, true, 64, 4), async_contract(2), 0);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Aligned<float> in(size_t{2} * 70);
    Aligned<float> out(size_t{2} * 140);
    for (size_t i = 0; i < size_t{2} * 70; ++i) { in[i] = sample(i); }
    const Continued along;
    const Continued flushed(true, 5);
    const std::array<int64_t, 6> sizes{7, 23, 70, 1, 44, 12};
    for (int round = 0; round < 60; ++round) {
        const int64_t frames = sizes[static_cast<size_t>(round) % sizes.size()];
        const anira_tensor input = host(in.data(), {frames, 2});
        const anira_tensor output = host(out.data(), {frames + 70, 2});
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        ASSERT_EQ(submit_windows_and_read(rig.get(),
                                          &input,
                                          &output,
                                          round % 7 == 6 ? flushed.m_options : along.m_options,
                                          &ticket),
                  ANIRA_OK)
            << "round " << round;
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

}  // namespace
