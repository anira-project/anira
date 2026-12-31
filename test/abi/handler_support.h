// The shared fixtures of the anira/abi/handler.h tests (test_Handler, test_HandlerWait,
// test_Prepare, test_RtError and the AbiCxx pipeline cases): a context and a handler with
// their lifetimes, the bundled gain model with the custom row, the hand-built generator and
// channel-mismatch models, the contracts, the block data, the waits, the engines a custom row
// runs on (the pass-through every Handler adds under anira.v2.custom, the gate engines of the
// C rigs), and the guard that destroys the handler before a gate engine's rig dies.
#ifndef ANIRA_TEST_ABI_HANDLER_SUPPORT_H
#define ANIRA_TEST_ABI_HANDLER_SUPPORT_H

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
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
#include <cstdio>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../extras/models/model_files.h"
#include "../support/file_contracts.h"
#include "../support/guarded_host.h"
#include "../support/log_record_collector.h"
#include "capi/handler.h"
#include "capi/handles.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/SessionElement.h"
#include "utils/RtLatch.h"

namespace anira_test {

constexpr size_t k_block = 512;  // the gain model's hop (gain.model.json: window 512/512)
constexpr double k_rate = 48000.0;
constexpr int k_wait_s = 20;  // a passing test never waits this long; an ExecuTorch CNN block
                              // takes about 0.7 s here and several seconds under a loaded runner
constexpr const char* k_custom = "anira.v2.custom";

// ---- the pickup margin -------------------------------------------------------------------------

/// The wait strategy of a Context's pool unless a test sets one: the library's default
/// (capi::k_default_wait), ANIRA_WAIT_BLOCKING natively and ANIRA_WAIT_SPIN_BACKOFF on
/// WebAssembly. What a session's pickup margin is taken for wherever the test's context is the
/// core's first user (a test binary started per case; Core::create_session).
inline constexpr anira_wait_strategy k_default_wait = anira::capi::k_default_wait;

/// Whether this platform's pickup margin under ANIRA_WAIT_SPIN_BACKOFF is Windows' 0.5 ms rather
/// than the 0.1 ms of every other platform (scheduler::InferenceThread::worst_pickup;
/// ANIRA_WAIT_BLOCKING's is 0.1 ms everywhere). The one switch of the hand-set figures the margin
/// moves (by_pickup).
#if defined(_WIN32)
inline constexpr bool k_windows_pickup = true;
#else
inline constexpr bool k_windows_pickup = false;
#endif

/// A hand-set figure that the pickup margin of a pool waiting by `wait` moves: `windows` at
/// Windows' 0.5 ms (ANIRA_WAIT_SPIN_BACKOFF where k_windows_pickup), `elsewhere` at the 0.1 ms
/// margin of every other platform and of ANIRA_WAIT_BLOCKING on every platform. `wait` is the
/// strategy the test's pool runs: its context's (k_default_wait unless the test sets one), or a
/// 2.x shim's SpinBackoff. Both figures are stated, neither computed, so that a case checks the
/// sizing rather than itself.
template <typename T>
T by_pickup(anira_wait_strategy wait, T elsewhere, T windows) {
    return k_windows_pickup && wait == ANIRA_WAIT_SPIN_BACKOFF ? windows : elsewhere;
}

/// The pickup margin under `wait` as the records print it ("0.100 ms"): worst_pickup_ms's value,
/// three decimals.
inline std::string pickup_text(anira_wait_strategy wait) {
    std::array<char, 32> text{};
    std::snprintf(text.data(),
                  text.size(),
                  "%.3f ms",
                  anira::scheduler::InferenceThread::worst_pickup_ms(wait));
    return text.data();
}

// ---- context and handler ---------------------------------------------------------------------

/// A context over its own config: MANUAL drain by default, so a test decides when
/// anira_drain_log() delivers the real-time records to its RecordCollector.
struct Context {
    /// `queue_capacity` 0 keeps the config's default capacity of the real-time log queue.
    explicit Context(uint32_t threads = 2,
                     anira_wait_strategy wait = k_default_wait,
                     anira_log_level level = ANIRA_LOG_ERROR,
                     anira_log_drain drain = ANIRA_LOG_DRAIN_MANUAL,
                     uint32_t interval_ms = 10,
                     uint32_t queue_capacity = 0) {
        EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK) << m_err.message;
        EXPECT_EQ(anira_context_config_set_realtime_threads(m_config, threads), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_realtime_idle_wait(m_config, wait), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_log_level(m_config, level), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_log_drain(m_config, drain, interval_ms), ANIRA_OK);
        if (queue_capacity > 0) {
            EXPECT_EQ(anira_context_config_set_log_queue_capacity(m_config, queue_capacity),
                      ANIRA_OK);
        }
        EXPECT_EQ(anira_context_create(m_config, &m_context, &m_err), ANIRA_OK) << m_err.message;
    }

    /// The two thread groups' counts (a count, 0, ANIRA_THREADS_SHARED or ANIRA_THREADS_AUTO).
    struct Groups {
        uint32_t m_realtime = ANIRA_THREADS_AUTO;
        uint32_t m_normal = ANIRA_THREADS_AUTO;
        /// The idle waits, left to the platform when empty (a SHARED group refuses a set one).
        std::optional<anira_wait_strategy> m_realtime_idle_wait{};
        std::optional<anira_wait_strategy> m_normal_idle_wait{};
        /// The thread policies, every field AUTO when empty.
        std::optional<anira_thread_policy> m_realtime_thread_policy{};
        std::optional<anira_thread_policy> m_normal_thread_policy{};
    };

    /// A context over the two groups' counts, idle waits and thread policies.
    explicit Context(Groups groups, anira_log_level level = ANIRA_LOG_ERROR) {
        EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK) << m_err.message;
        EXPECT_EQ(anira_context_config_set_realtime_threads(m_config, groups.m_realtime), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_normal_threads(m_config, groups.m_normal), ANIRA_OK);
        if (groups.m_realtime_idle_wait) {
            EXPECT_EQ(
                anira_context_config_set_realtime_idle_wait(m_config, *groups.m_realtime_idle_wait),
                ANIRA_OK);
        }
        if (groups.m_normal_idle_wait) {
            EXPECT_EQ(
                anira_context_config_set_normal_idle_wait(m_config, *groups.m_normal_idle_wait),
                ANIRA_OK);
        }
        if (groups.m_realtime_thread_policy) {
            EXPECT_EQ(
                anira_context_config_set_realtime_thread_policy(m_config,
                                                                &*groups.m_realtime_thread_policy),
                ANIRA_OK);
        }
        if (groups.m_normal_thread_policy) {
            EXPECT_EQ(
                anira_context_config_set_normal_thread_policy(m_config,
                                                              &*groups.m_normal_thread_policy),
                ANIRA_OK);
        }
        EXPECT_EQ(anira_context_config_set_log_level(m_config, level), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_log_drain(m_config, ANIRA_LOG_DRAIN_MANUAL, 10),
                  ANIRA_OK);
        EXPECT_EQ(anira_context_create(m_config, &m_context, &m_err), ANIRA_OK) << m_err.message;
    }
    ~Context() {
        anira_context_destroy(m_context);
        anira_context_config_destroy(m_config);
    }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    anira_context_config* m_config = nullptr;
    anira_context* m_context = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A std::thread joined at the end of its scope, as a std::jthread is without its stop token: the
/// tests build for iOS deployment targets below 14.0, where std::jthread is unavailable.
class JoiningThread {
public:
    JoiningThread() noexcept = default;
    template <class Body>
        requires(!std::is_same_v<std::remove_cvref_t<Body>, JoiningThread>)
    explicit JoiningThread(Body&& body) : m_thread(std::forward<Body>(body)) {}
    ~JoiningThread() { join(); }
    JoiningThread(const JoiningThread&) = delete;
    JoiningThread& operator=(const JoiningThread&) = delete;
    JoiningThread(JoiningThread&&) noexcept = default;
    /// Joins the thread this one ran, then takes the other's.
    JoiningThread& operator=(JoiningThread&& other) noexcept {
        if (this != &other) {
            join();
            m_thread = std::move(other.m_thread);
        }
        return *this;
    }

    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

private:
    std::thread m_thread;
};

/// A realtime thread of the host's own on `context` (one without threads of its own, typically)
/// that the test steps by hand.
struct HostThread {
    explicit HostThread(const Context& context) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_inference_thread_create(context.m_context,
                                                ANIRA_THREAD_REALTIME,
                                                &m_thread,
                                                &err),
                  ANIRA_OK)
            << err.message;
    }
    ~HostThread() { anira_inference_thread_destroy(m_thread); }
    HostThread(const HostThread&) = delete;
    HostThread& operator=(const HostThread&) = delete;
    HostThread(HostThread&&) = delete;
    HostThread& operator=(HostThread&&) = delete;

    /// Takes every chunk the run list lets it start, on the calling thread: runs it, or passes it
    /// over (its block already missed). Returns how many it took.
    size_t take_all() const {
        size_t taken = 0;
        while (anira_inference_thread_execute(m_thread) != 0U) { ++taken; }
        return taken;
    }

    anira_inference_thread* m_thread = nullptr;
};

/// The bundled gain model plus the custom row, which a Handler runs on its pass-through (an
/// exact copy on this model, since both slots agree in element count). With default_custom the
/// handler starts on the custom plan.
inline anira::ModelConfig gain_with_custom(bool default_custom = true) {
    anira::ModelConfig model = anira::ModelConfig::from_file(k_gain_model_json);
    model.add_model_path(k_custom, "custom-processor");
    if (default_custom) { model.default_engine(k_custom); }
    return model;
}

/// The stereo twin of gain_with_custom(): the bundled stereo gain model ([batch 1, channel 2,
/// time 512] and the static gain) plus the custom row. Two channels are what tells
/// an interleaved block from a planar one; the mono model cannot.
inline anira::ModelConfig stereo_gain_with_custom(bool default_custom = true) {
    anira::ModelConfig model = anira::ModelConfig::from_file(k_stereo_gain_model_json);
    model.add_model_path(k_custom, "custom-processor");
    if (default_custom) { model.default_engine(k_custom); }
    return model;
}

/// The engines of this build the bundled gain and CNN files run on in the suites that also
/// drive the shim's 2.x configurations. LiteRT is left out: its signature lists the gain
/// export's outputs as [peak, processed], which the file's litert row names (a tensors record),
/// and a 2.x configuration, which has no tensor names, binds them by position and fails the
/// shape check at prepare.
inline std::vector<anira_engine> oracle_engines() {
    std::vector<anira_engine> out;
    for (const anira::BackendId& id : anira::enabled_engines()) {
        if (id.engine == static_cast<uint32_t>(ANIRA_ENGINE_LITERT)) { continue; }
        out.push_back(static_cast<anira_engine>(id.engine));
    }
    return out;
}

/// The edge of a plan slot row and who moves its bytes (anira_plan_slot.edge_class, moved_by).
struct SlotEdge {
    anira_edge_class m_class = ANIRA_EDGE_ZERO_COPY;
    uint32_t m_moved_by = ANIRA_MOVER_NONE;  ///< anira_mover_flags bits
};

/// The edge a plan of `engine` reports for a slot of the bundled gain files on the CPU path
/// (engine::Loaded::slot_edge): ExecuTorch copies both sides once (the bundled .pte is memory
/// planned: set_input copies an input, the adapter an output), LibTorch's adapter copies its
/// outputs (a TorchScript method returns tensors of its own), every other built-in engine and a
/// registered one bind the chunk's buffer in place. A test that reads a plan's slot rows
/// expects this for the plan's own engine, whichever engine the build puts first (TFLite in a
/// TFLite-only build, the iOS leg's shape).
inline SlotEdge gain_edge(uint32_t engine, bool is_input) {
    if (engine == static_cast<uint32_t>(ANIRA_ENGINE_EXECUTORCH)) {
        return {
            .m_class = ANIRA_EDGE_COPY,
            .m_moved_by = static_cast<uint32_t>(is_input ? ANIRA_MOVER_ENGINE : ANIRA_MOVER_ANIRA)};
    }
    if (engine == static_cast<uint32_t>(ANIRA_ENGINE_LIBTORCH) && !is_input) {
        return {.m_class = ANIRA_EDGE_COPY, .m_moved_by = ANIRA_MOVER_ANIRA};
    }
    return {};
}

/// The query of a capability edge lookup (anira_capabilities_edge,
/// anira_pipeline_capabilities_edge) from the host domain to `backend`, the way an input goes.
inline anira_edge_info host_to(const anira_backend_id& backend) noexcept {
    anira_edge_info query = ANIRA_EDGE_INFO_INIT;
    query.from_domain = static_cast<uint32_t>(ANIRA_DOMAIN_HOST);
    query.to_engine = backend.engine;
    query.to_provider = backend.provider;
    query.to_engine_id = backend.engine_id;
    query.to_provider_id = backend.provider_id;
    return query;
}

/// The query from `backend` back to the host domain, the way an output goes.
inline anira_edge_info to_host(const anira_backend_id& backend) noexcept {
    anira_edge_info query = ANIRA_EDGE_INFO_INIT;
    query.from_engine = backend.engine;
    query.from_provider = backend.provider;
    query.from_engine_id = backend.engine_id;
    query.from_provider_id = backend.provider_id;
    query.to_domain = static_cast<uint32_t>(ANIRA_DOMAIN_HOST);
    return query;
}

/// The built-in engines of this build, in the order of anira_enabled_engines: what a case over
/// a bundled model file with a row for every engine runs on (the accumulator and its negated
/// twin, the variant gain models).
inline std::vector<anira_engine> built_in_engines() {
    std::vector<anira_engine> out;
    for (const anira::BackendId& id : anira::enabled_engines()) {
        const auto engine = static_cast<anira_engine>(id.engine);
        if (engine == ANIRA_ENGINE_LIBTORCH || engine == ANIRA_ENGINE_ONNXRUNTIME ||
            engine == ANIRA_ENGINE_EXECUTORCH || engine == ANIRA_ENGINE_TFLITE ||
            engine == ANIRA_ENGINE_LITERT) {
            out.push_back(engine);
        }
    }
    return out;
}

/// The word a model file names a built-in engine by: a case's trace says which engine it is on.
inline const char* engine_word(anira_engine engine) {
    switch (engine) {
        case ANIRA_ENGINE_LIBTORCH: return "libtorch";
        case ANIRA_ENGINE_ONNXRUNTIME: return "onnxruntime";
        case ANIRA_ENGINE_EXECUTORCH: return "executorch";
        case ANIRA_ENGINE_TFLITE: return "tflite";
        case ANIRA_ENGINE_LITERT: return "litert";
        default: return "another engine";
    }
}

/// A built-in engine on its CPU path, as a candidate of an inference stage and as the backend of
/// a plan query.
inline anira_backend_id cpu_backend(anira_engine engine) {
    return {.struct_size = sizeof(anira_backend_id),
            .engine = static_cast<uint32_t>(engine),
            .provider = ANIRA_PROVIDER_CPU,
            .engine_id = nullptr};
}

/// One candidate per engine of oracle_engines() plus the custom engine anira.v2.custom (k_custom,
/// ANIRA_ENGINE_CUSTOM with its id): the shape of the default set anira_pipeline_add_inference
/// builds for a NULL list.
inline std::vector<anira_backend_id> custom_candidates() {
    std::vector<anira_backend_id> out;
    for (anira_engine engine : oracle_engines()) {
        out.push_back({.struct_size = sizeof(anira_backend_id),
                       .engine = static_cast<uint32_t>(engine),
                       .provider = ANIRA_PROVIDER_CPU,
                       .engine_id = nullptr});
    }
    out.push_back({.struct_size = sizeof(anira_backend_id),
                   .engine = ANIRA_ENGINE_CUSTOM,
                   .provider = ANIRA_PROVIDER_CPU,
                   .engine_id = k_custom});
    return out;
}

/// The engines of custom_candidates() without the custom one.
inline std::vector<anira_backend_id> engine_candidates() {
    std::vector<anira_backend_id> out;
    for (anira_engine engine : oracle_engines()) {
        out.push_back({.struct_size = sizeof(anira_backend_id),
                       .engine = static_cast<uint32_t>(engine),
                       .provider = ANIRA_PROVIDER_CPU,
                       .engine_id = nullptr});
    }
    return out;
}

/// The bundled CNN without a custom row (the pass-through would zero its 15380 -> 2048 output).
inline anira::ModelConfig cnn_model() {
    return anira::ModelConfig::from_file(k_cnn_model_json);
}

/// The C twin of test_OneSidedStreaming's generator: four static parameters in, a
/// 2048-sample stream out, so the anchor resolves to the output.
inline anira::ModelConfig generator_model() {
    anira::ModelConfig model;
    model.add_model_path(k_custom, "custom-processor");
    anira::TensorSpec param("param", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC);
    param.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, 4);
    model.input(param);
    anira::TensorSpec audio_out("audio_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    audio_out.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_TIME, 2048).window(2048, 2048, 0);
    model.output(audio_out);
    model.max_instances(2);
    return model;
}

/// A mono streamed input against a stereo streamed output, both 512 wide: BYPASS has no
/// anchored input with the output's channel count.
inline anira::ModelConfig mismatched_channels_model() {
    anira::ModelConfig model;
    model.add_model_path(k_custom, "custom-processor");
    anira::TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    in.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 1).axis(2, ANIRA_AXIS_TIME, 512);
    in.window(512, 512, 0);
    model.input(in);
    anira::TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    out.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 2).axis(2, ANIRA_AXIS_TIME, 512);
    out.window(512, 512, 0);
    model.output(out);
    return model;
}

/// A Hard contract with an explicit budget and a fixed warm-up (5 ms is gain.contract.json's
/// figure; the generator tests pass 10 ms, test_OneSidedStreaming's max_inference_time).
inline anira::ContractHandle explicit_contract(uint32_t block = k_block,
                                               double host_rate = k_rate,
                                               anira_miss_policy on_miss = ANIRA_MISS_BYPASS,
                                               double driver_ratio = 0.0,
                                               double budget_ms = 5.0,
                                               uint32_t warmup_iterations = 0) {
    anira::Hard hard{.host_block_min = static_cast<double>(block),
                     .host_block_max = static_cast<double>(block),
                     .host_rate = host_rate,
                     .budget = std::chrono::duration<double, std::milli>(budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = warmup_iterations;
    hard.on_miss = on_miss;
    hard.driver_ratio = driver_ratio;
    return anira::ContractHandle(hard);
}

/// A Streamed tensor of `channels` channels of `time` samples ([Channel, Time]) that moves `hop`
/// samples per inference (a window of `hop`, no overlap): the 2.x tensor of channels * time
/// elements with that preprocess or postprocess size.
inline anira::TensorSpec stream_tensor(std::string_view name,
                                       int64_t channels,
                                       int64_t time,
                                       int64_t hop) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_CHANNEL, channels).axis(1, ANIRA_AXIS_TIME, time).window(hop, hop, 0);
    return spec;
}

/// A Static tensor of the given extents, every axis ANIRA_AXIS_ANY.
inline anira::TensorSpec static_tensor(std::string_view name,
                                       std::initializer_list<int64_t> extents) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC);
    uint32_t axis = 0;
    for (const int64_t extent : extents) { spec.axis(axis++, ANIRA_AXIS_ANY, extent); }
    return spec;
}

/// The custom row alone (a Handler runs it on the pass-through, or on the engine it is handed)
/// with `max_instances` instances; the caller adds the tensors.
inline anira::ModelConfig custom_model(uint32_t max_instances = 2) {
    anira::ModelConfig model;
    model.add_model_path(k_custom, "custom-processor");
    model.max_instances(max_instances);
    return model;
}

/// custom_model() with one mono Streamed tensor of `window` samples on either side ("in",
/// "out"): the 2.x [1, 1, window] in and out of the engine-free scheduler suites.
inline anira::ModelConfig mono_stream_model(int64_t window = k_block, uint32_t max_instances = 2) {
    anira::ModelConfig model = custom_model(max_instances);
    model.input(stream_tensor("in", 1, window, window));
    model.output(stream_tensor("out", 1, window, window));
    return model;
}

/// A bundled contract file with its 2.x figures pinned (pinned_file_contract: the file itself
/// runs the measured defaults) and the host blocks patched in.
inline anira::ContractHandle file_contract(const char* contract_json,
                                           uint32_t block,
                                           double host_rate = k_rate) {
    anira::ContractHandle contract = pinned_file_contract(contract_json);
    contract.hard_host_blocks(block, block, host_rate);
    return contract;
}

// ---- engines -----------------------------------------------------------------------------------

/// The elements of a tensor: the product of its extents (rank 0 is one element).
inline size_t elements_of(const anira_tensor& tensor) noexcept {
    size_t count = 1;
    for (uint32_t axis = 0; axis < tensor.ndim; ++axis) {
        count *= static_cast<size_t>(tensor.shape[axis]);
    }
    return count;
}

/// Bytes of one element of `dtype` (bits x lanes / 8).
inline size_t dtype_bytes(anira_dtype dtype) noexcept {
    return static_cast<size_t>(ANIRA_DTYPE_BITS(dtype)) *
           static_cast<size_t>(ANIRA_DTYPE_LANES(dtype)) / 8;
}

/// A packed host tensor of `dtype` and `extents` over `data`.
inline anira_tensor host_tensor(void* data, anira_dtype dtype, std::span<const int64_t> extents) {
    anira_tensor tensor{};
    anira_tensor_init_host(&tensor,
                           data,
                           dtype,
                           static_cast<uint32_t>(extents.size()),
                           extents.data());
    return tensor;
}

/// The empty tensor (a rank of 2 with an extent of 0): a slot an entry leaves out (a job's
/// discarded output, a State slot, a Static input that takes the handler's store).
inline anira_tensor empty_tensor() {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, 0};
    anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// float32 to float16 (round to nearest, ties to even; finite inputs whose half is normal), what
/// a host's converting processor computes: anira converts nothing.
inline uint16_t to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const uint32_t magnitude = bits & 0x7fffffffU;
    if (magnitude == 0) { return static_cast<uint16_t>(sign); }
    const int exponent = static_cast<int>(magnitude >> 23) - 127 + 15;
    uint32_t mantissa = (magnitude & 0x7fffffU) | 0x800000U;
    // 24 bits of mantissa to 11: round the 13 dropped bits to nearest, ties to even.
    const uint32_t dropped = mantissa & 0x1fffU;
    mantissa >>= 13;
    if (dropped > 0x1000U || (dropped == 0x1000U && (mantissa & 1U) != 0)) { ++mantissa; }
    auto half_exponent = static_cast<uint32_t>(exponent);
    if (mantissa == 0x800U) {
        mantissa >>= 1;
        ++half_exponent;
    }
    return static_cast<uint16_t>(sign | (half_exponent << 10) | (mantissa & 0x3ffU));
}

inline float from_half(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000U) << 16;
    const uint32_t exponent = (half >> 10) & 0x1fU;
    const uint32_t mantissa = half & 0x3ffU;
    uint32_t bits = sign;
    if (exponent != 0) { bits |= ((exponent - 15 + 127) << 23) | (mantissa << 13); }
    float value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

/// A small integer as an element of `dtype` (exact in every dtype anira names; bool: nonzero).
inline void store_value(std::byte* at, anira_dtype dtype, float value) {
    const auto store = [at](const auto element) { std::memcpy(at, &element, sizeof(element)); };
    switch (dtype) {
        case ANIRA_DTYPE_F32: store(value); break;
        case ANIRA_DTYPE_F64: store(static_cast<double>(value)); break;
        case ANIRA_DTYPE_F16: store(to_half(value)); break;
        case ANIRA_DTYPE_BF16: {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            store(static_cast<uint16_t>(bits >> 16));
        } break;
        case ANIRA_DTYPE_I8: store(static_cast<int8_t>(value)); break;
        case ANIRA_DTYPE_U8: store(static_cast<uint8_t>(value)); break;
        case ANIRA_DTYPE_I16: store(static_cast<int16_t>(value)); break;
        case ANIRA_DTYPE_I32: store(static_cast<int32_t>(value)); break;
        case ANIRA_DTYPE_I64: store(static_cast<int64_t>(value)); break;
        case ANIRA_DTYPE_BOOL8: store(static_cast<uint8_t>(value != 0.0F ? 1 : 0)); break;
        default: ADD_FAILURE() << "no store for dtype " << dtype;
    }
}

inline float load_value(const std::byte* at, anira_dtype dtype) {
    const auto load = [at](auto element) {
        std::memcpy(&element, at, sizeof(element));
        return element;
    };
    switch (dtype) {
        case ANIRA_DTYPE_F32: return load(0.0F);
        case ANIRA_DTYPE_F64: return static_cast<float>(load(0.0));
        case ANIRA_DTYPE_F16: return from_half(load(uint16_t{0}));
        case ANIRA_DTYPE_BF16: {
            const uint32_t bits = static_cast<uint32_t>(load(uint16_t{0})) << 16;
            float value = 0;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        case ANIRA_DTYPE_I8: return load(int8_t{0});
        case ANIRA_DTYPE_U8: return load(uint8_t{0});
        case ANIRA_DTYPE_I16: return load(int16_t{0});
        case ANIRA_DTYPE_I32: return static_cast<float>(load(int32_t{0}));
        case ANIRA_DTYPE_I64: return static_cast<float>(load(int64_t{0}));
        case ANIRA_DTYPE_BOOL8: return load(uint8_t{0}) != 0 ? 1.0F : 0.0F;
        default: ADD_FAILURE() << "no load for dtype " << dtype; return 0.0F;
    }
}

/// The bundled typed gain models (TypedGainNetwork) and their dtypes.
inline constexpr std::array<std::pair<const char*, anira_dtype>, 3> k_typed_gain_models{{
    {k_typed_gain_int16_model_json, ANIRA_DTYPE_I16},
    {k_typed_gain_int8_model_json, ANIRA_DTYPE_I8},
    {k_typed_gain_float16_model_json, ANIRA_DTYPE_F16},
}};

/// An Async contract, REALTIME 50, with the given parallel, window_max and edge cost.
inline anira::ContractHandle realtime_async_contract(
    uint32_t parallel = 0,
    std::optional<int64_t> window_max = {},
    std::optional<anira_edge_class> edge_cost = {}) {
    anira::Async async;
    async.parallel = parallel;
    async.window_max = window_max;
    async.edge_cost = edge_cost;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    return anira::ContractHandle(async);
}

/// A float32 Streamed tensor of `channels` channels, [Channel, Time] (`interleaved`: [Time,
/// Channel]), whose window is [window_min, window_max] with `overlap`, on `quantum`'s grid.
inline anira::TensorSpec window_stream(const char* name,
                                       int64_t channels,
                                       int64_t window_min,
                                       int64_t window_max,
                                       int64_t overlap,
                                       bool interleaved = false,
                                       int64_t quantum = 0) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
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

/// The C twin of the 2.x pass-through (2.x's BackendBase::process):
/// output i is a copy of input i when both carry the same element count and dtype, zeros
/// otherwise; every output beyond the input count is zeros; State and Static slots pair by
/// index like every other slot. ANIRA_ERROR_INVALID_ARGUMENT for a tensor that is no packed
/// host tensor (anira_tensor_data answers NULL), which no C handler hands an engine.
inline anira_status passthrough(const anira_engine_ctx& ctx) noexcept {
    for (uint32_t slot = 0; slot < ctx.num_outputs; ++slot) {
        const anira_tensor& out = ctx.outputs[slot];
        void* target = anira_tensor_data(&out, out.dtype);
        if (target == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const size_t bytes =
            elements_of(out) * ANIRA_DTYPE_BITS(out.dtype) * ANIRA_DTYPE_LANES(out.dtype) / 8;
        const anira_tensor* in = slot < ctx.num_inputs ? &ctx.inputs[slot] : nullptr;
        if (in != nullptr && in->dtype == out.dtype && elements_of(*in) == elements_of(out)) {
            const void* source = anira_tensor_data(in, in->dtype);
            if (source == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            std::memmove(target, source, bytes);
        } else {
            std::memset(target, 0, bytes);
        }
    }
    return ANIRA_OK;
}

/// The process slot of the pass-through engine: passthrough() over the call's tensors.
inline anira_status ANIRA_CALL passthrough_process(const anira_engine_ctx* ctx,
                                                   void* /*prepared*/,
                                                   void* /*user_data*/) noexcept {
    return passthrough(*ctx);
}

/// The pass-through engine: of the nine slots it fills process alone. load and prepare are
/// NULL, so loaded and prepared are NULL in every call and a shared and an exclusive call run
/// the same body; no init, reset, unprepare, unload or release; no providers list
/// (ANIRA_PROVIDER_CPU alone); `flags` 0 by default. It copies by element count, so it runs a
/// call at any Time extent: a test of a flexible window declares ANIRA_ENGINE_FLAG_DYNAMIC_TIME.
inline anira_engine_desc passthrough_desc(uint32_t flags = 0) noexcept {
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.process = passthrough_process;
    desc.flags = flags;
    return desc;
}

/// A new pass-through engine object under `id` (anira.v2.custom by default) with the
/// descriptor's `flags`; the caller owns the handle (anira_custom_engine_destroy).
inline anira_custom_engine* make_passthrough(const char* id = k_custom, uint32_t flags = 0) {
    const anira_engine_desc desc = passthrough_desc(flags);
    anira_custom_engine* engine = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_custom_engine_create(id, &desc, &engine, &err), ANIRA_OK) << err.message;
    return engine;
}

/// Adds an engine to a pipeline under the id it was created with, before the handler exists
/// (a handler copies the pipeline at create).
inline void add_engine(anira_pipeline* pipeline, const anira_custom_engine* engine) {
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_pipeline_add_engine(pipeline, engine, &err), ANIRA_OK) << err.message;
}

/// Adds a pass-through engine object of its own to a pipeline under anira.v2.custom and drops
/// the handle: the pipeline and the handlers created from it hold the object. One object per
/// pipeline, as the engine-free roundtrip it replaces was one per session and never pooled: two
/// pipelines that shared one object would share one loaded model per equal variant (the object
/// is the pool's identity). Its loaded model is NULL (no load), and each handler gets its own
/// prepared handle (NULL).
inline void add_passthrough(anira_pipeline* pipeline) {
    anira_custom_engine* engine = make_passthrough();
    add_engine(pipeline, engine);
    anira_custom_engine_destroy(engine);
}

// ---- a processor whose inference hooks take a known time ---------------------------------------

constexpr int k_spin_before_ms = 2;  ///< what spinning_processor()'s before_inference takes
constexpr int k_spin_after_ms = 1;   ///< and its after_inference

/// Spins until `ms` milliseconds of steady_clock have passed: a hook whose time is known from
/// below whatever the machine does, since the two readings anira takes around a hook's call lie
/// around the hook's own on the same clock. Preemption and a sanitizer only lengthen it.
inline anira_status spin_for_ms(int ms) noexcept {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < until) {}
    return ANIRA_OK;
}

inline anira_status ANIRA_CALL spin_before_inference(const anira_processor_ctx* /*ctx*/,
                                                     void* /*prepared*/,
                                                     void* /*user_data*/) noexcept {
    return spin_for_ms(k_spin_before_ms);
}

inline anira_status ANIRA_CALL spin_after_inference(const anira_processor_ctx* /*ctx*/,
                                                    void* /*prepared*/,
                                                    void* /*user_data*/) noexcept {
    return spin_for_ms(k_spin_after_ms);
}

/// A processor of inference hooks alone: before_inference spins k_spin_before_ms and
/// after_inference k_spin_after_ms; `before` and `after` say which of the two it fills. `id`
/// names its hooks for the model's figure (NULL: each registration is its own), so two
/// pipelines that each add one under the same id share the figure measured with them.
inline anira_processor_desc spinning_processor(const char* id = nullptr,
                                               bool before = true,
                                               bool after = true) noexcept {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.id = id;
    if (before) { desc.before_inference = &spin_before_inference; }
    if (after) { desc.after_inference = &spin_after_inference; }
    return desc;
}

/// A C engine object over a virtual body, created under anira.v2.custom on the first engine()
/// (user_data = this; process alone of the nine slots) and owned by the rig: its own pooling
/// identity. process waits while the gate is closed, then fails (m_fail_next once, m_fail while
/// set: the status returned, ANIRA_ERROR_ENGINE for m_fail, plus one "test backend: inference
/// failed" record through anira_log_rt, what the legacy room did for a 2.x throw) or runs
/// run(), then counts. Declared BEFORE the Handler that adds it, so the handler, and every
/// inference thread inside process, is gone before the object dies; a DestroyFirst declared
/// after the Handler opens the gate before the handler's destroy drains the in-flight work.
/// A closed gate holds one inference thread per shared slot of the loaded model inside process;
/// the chunks beyond them wait on their sessions' rings of the run list (no thread holds one); a
/// test that needs N calls inside process at once sets max_instances(N).
class GateEngine {
public:
    GateEngine() = default;
    virtual ~GateEngine() {
        m_open.store(true);
        anira_custom_engine_destroy(m_engine);
    }
    GateEngine(const GateEngine&) = delete;
    GateEngine& operator=(const GateEngine&) = delete;
    GateEngine(GateEngine&&) = delete;
    GateEngine& operator=(GateEngine&&) = delete;

    anira_engine_desc desc() noexcept {
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.user_data = this;
        desc.flags = m_flags;
        desc.process = process_slot;
        return desc;
    }

    /// The engine object, created from desc() under anira.v2.custom on the first call.
    anira_custom_engine* engine() {
        if (m_engine == nullptr) {
            const anira_engine_desc engine_desc = desc();
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(anira_custom_engine_create(k_custom, &engine_desc, &m_engine, &err), ANIRA_OK)
                << err.message;
        }
        return m_engine;
    }

    /// One inference: the gate, the failure or run(), the count.
    virtual anira_status process(const anira_engine_ctx& ctx) noexcept {
        m_in_process.fetch_add(1);
        wait_open();
        anira_status status = failure();
        if (status == ANIRA_OK) { status = run(ctx); }
        m_calls.fetch_add(1);
        m_in_process.fetch_sub(1);
        return status;
    }

    /// The body of an inference that does not fail: the pass-through.
    virtual anira_status run(const anira_engine_ctx& ctx) noexcept { return passthrough(ctx); }

    std::atomic<bool> m_open{true};
    std::atomic<int> m_calls{0};
    std::atomic<int> m_in_process{0};  ///< inferences inside process(): at the gate or running
    /// Chunks passed over at this gate (copy_oracle.h's pass-over seam), counted once let through.
    std::atomic<int> m_passed_over{0};
    std::atomic<bool> m_fail{false};                  ///< every inference fails while set
    std::atomic<anira_status> m_fail_next{ANIRA_OK};  ///< the next inference fails with it, once
    uint32_t m_flags = 0;                             ///< the descriptor's, set before engine()

protected:
    void wait_open() const noexcept {
        while (!m_open.load()) { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
    }

    /// The status this inference fails with (ANIRA_OK: it does not), logged once per failure.
    anira_status failure() noexcept {
        anira_status status = m_fail_next.exchange(ANIRA_OK);
        if (status == ANIRA_OK && m_fail.load()) { status = ANIRA_ERROR_ENGINE; }
        if (status != ANIRA_OK) {
            anira_log_rt(ANIRA_LOG_ERROR,
                         "anira.test",
                         "test backend: inference failed",
                         status,
                         0);
        }
        return status;
    }

private:
    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        return static_cast<GateEngine*>(user_data)->process(*ctx);
    }

    anira_custom_engine* m_engine = nullptr;
};

/// The pass-over seam (anira::scheduler::InferenceThread::set_pass_over_seam) of a test whose
/// engine holds every inference at a gate: a chunk an inference thread passes over (its block
/// missed, #338) waits at the same gate, inside it as an inference in the engine is (m_in_process),
/// and is counted once let through (m_passed_over). So it completes no sooner than one that runs,
/// and what a test reads of the chunks in flight, or of the rings, while the gate is closed does
/// not depend on whether a thread took a chunk before a miss marked it or after.
inline void pass_over_at_the_gate(void* gate) noexcept {
    if (gate == nullptr) { return; }
    GateEngine& held = *static_cast<GateEngine*>(gate);
    held.m_in_process.fetch_add(1);
    while (!held.m_open.load()) { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
    held.m_passed_over.fetch_add(1);
    held.m_in_process.fetch_sub(1);
}

/// Holds every chunk passed over at `gate` while it lives (pass_over_at_the_gate()), and gives the
/// seam it found back: guards of a test live nested, the last one's gate holding. Declared after
/// the gate and destroyed after the handler is (its in-flight work drained).
class PassOversAtTheGate {
public:
    explicit PassOversAtTheGate(GateEngine& gate)
        : m_previous(anira::scheduler::InferenceThread::pass_over_seam()) {
        anira::scheduler::InferenceThread::set_pass_over_seam(&pass_over_at_the_gate, &gate);
    }
    ~PassOversAtTheGate() {
        anira::scheduler::InferenceThread::set_pass_over_seam(m_previous.m_seam,
                                                              m_previous.m_context);
    }
    PassOversAtTheGate(const PassOversAtTheGate&) = delete;
    PassOversAtTheGate& operator=(const PassOversAtTheGate&) = delete;
    PassOversAtTheGate(PassOversAtTheGate&&) = delete;
    PassOversAtTheGate& operator=(PassOversAtTheGate&&) = delete;

private:
    anira::scheduler::InferenceThread::PassOverSeam m_previous;
};

/// The port of test_OneSidedStreaming's ParamFillGeneratorBackend: sleeps m_first_sleep_us on
/// its first call and m_sleep_us afterwards, then fills every element of output 0 with element
/// 0 of input 0.
class SleepingParamFillEngine : public GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const int sleep_us =
            m_started.fetch_add(1) == 0 && m_first_sleep_us > 0 ? m_first_sleep_us : m_sleep_us;
        if (sleep_us > 0) { std::this_thread::sleep_for(std::chrono::microseconds(sleep_us)); }
        const float* param = anira_tensor_data_f32(&ctx.inputs[0]);
        float* out = anira_tensor_data_f32(&ctx.outputs[0]);
        if (param == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const float value = param[0];
        for (size_t i = 0; i < elements_of(ctx.outputs[0]); ++i) { out[i] = value; }
        return ANIRA_OK;
    }

    std::atomic<int> m_started{0};
    int m_sleep_us = 0;
    int m_first_sleep_us = 0;
};

/// A pipeline with one inference stage, the processors of `processors` (at most one in this
/// pre-release) and the handler over it. An empty span means NULL candidates: the default set
/// (every engine of this build plus the custom entries). Before the inference stage the
/// pipeline gets the engine a custom row runs on: `custom` (a GateEngine's engine(), declared
/// before this Handler), else a pass-through object of its own (add_passthrough).
struct Handler {
    Handler(const Context& context,
            const anira::ModelConfig& model,
            std::span<const anira_backend_id> candidates = {},
            std::span<const anira_processor_desc> processors = {},
            const anira_custom_engine* custom = nullptr)
        : Handler(context,
                  std::array<const anira_model_config*, 1>{model.native()},
                  candidates,
                  processors,
                  custom) {}

    /// The inference stage over several variants (models of one form), in this order.
    Handler(const Context& context,
            std::span<const anira_model_config* const> variants,
            std::span<const anira_backend_id> candidates = {},
            std::span<const anira_processor_desc> processors = {},
            const anira_custom_engine* custom = nullptr) {
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &m_err), ANIRA_OK) << m_err.message;
        if (custom != nullptr) {
            add_engine(m_pipeline, custom);
        } else {
            add_passthrough(m_pipeline);
        }
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               variants.data(),
                                               static_cast<uint32_t>(variants.size()),
                                               candidates.empty() ? nullptr : candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &m_err),
                  ANIRA_OK)
            << m_err.message;
        for (const anira_processor_desc& processor : processors) {
            EXPECT_EQ(anira_pipeline_add_processor(m_pipeline, &processor, &m_err), ANIRA_OK)
                << m_err.message;
        }
        EXPECT_EQ(anira_handler_create(context.m_context, m_pipeline, &m_handler, &m_err), ANIRA_OK)
            << m_err.message;
    }
    ~Handler() { destroy(); }
    Handler(const Handler&) = delete;
    Handler& operator=(const Handler&) = delete;

    anira_status prepare(const anira::ContractHandle& contract, anira_error* err = nullptr) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), err != nullptr ? err : &m_err);
    }

    /// Destroys the handler and the pipeline now and nulls the pointers (idempotent; the
    /// destructor calls it): the destroy drains the in-flight work and joins the pool with
    /// the last session.
    void destroy() {
        anira_handler_destroy(m_handler);
        m_handler = nullptr;
        anira_pipeline_destroy(m_pipeline);
        m_pipeline = nullptr;
    }

    anira_handler* m_handler = nullptr;
    anira_pipeline* m_pipeline = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// One "plugin instance": a context over its own config (Context's arguments) and a handler
/// over the mono pass-through (mono_stream_model), prepared on construction under the explicit
/// contract, so that a session (and with it the pool) exists.
struct Instance {
    explicit Instance(uint32_t threads = 2,
                      anira_wait_strategy wait = k_default_wait,
                      anira_log_level level = ANIRA_LOG_ERROR,
                      anira_log_drain drain = ANIRA_LOG_DRAIN_MANUAL,
                      uint32_t interval_ms = 10,
                      uint32_t queue_capacity = 0)
        : m_context(threads, wait, level, drain, interval_ms, queue_capacity) {
        EXPECT_EQ(m_handler.prepare(explicit_contract()), ANIRA_OK) << m_handler.m_err.message;
    }
    ~Instance() = default;
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;
    Instance(Instance&&) = delete;
    Instance& operator=(Instance&&) = delete;

    Context m_context;
    Handler m_handler{m_context, mono_stream_model()};
};

// ---- data, waiting, comparing ------------------------------------------------------------------

/// Block block_index of a deterministic ramp: distinct across blocks, exactly representable.
inline std::vector<float> ramp(size_t block_index, size_t n = k_block) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) { out[i] = static_cast<float>(block_index * n + i) / 65536.0F; }
    return out;
}

/// anira_handler_get_available_samples as a value: the samples waiting in channel 0 of the
/// output ring, 0 on a failure (a test that cares about the status calls the entry itself).
inline size_t available(anira_handler* handler, uint32_t slot = 0) {
    size_t count = 0;
    anira_handler_get_available_samples(handler, slot, 0, &count);
    return count;
}

/// Waits until the output ring of slot holds `expected` samples again (the loop of
/// test_InferenceHandler.cpp); fails after k_wait_s.
inline void wait_for_available(anira_handler* handler, size_t expected, uint32_t slot = 0) {
    const auto start = std::chrono::steady_clock::now();
    while (available(handler, slot) != expected) {
        if (std::chrono::steady_clock::now() > start + std::chrono::seconds(k_wait_s)) {
            FAIL() << "timeout while waiting for " << expected << " available samples (have "
                   << available(handler, slot) << ")";
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
}

// After a process form: wait_for_block, below session_of, whose lookup its timeout report reads.

/// After a push: the inference of the pushed block adds one hop to the ring.
inline void wait_for_push(anira_handler* handler, size_t prev, size_t block) {
    wait_for_available(handler, prev + block);
}

/// The closed form of a stream through a model that maps every sample on its own (the gain
/// model, a pass-through) when every block's inference is waited for: the processed input
/// delayed by the reported latency, silence first. Fed the input blocks in order since the
/// prepare (or the last reset), each with the factor the plan that ran it applies (the gain an
/// engine of the gain model multiplies by; 1 for a pass-through, which copies), it answers each
/// output block. A plan switch between blocks keeps the line: what is in flight comes out as
/// it was processed.
class DelayLine {
public:
    explicit DelayLine(size_t latency = 0) : m_latency(latency) { reset(); }

    /// The stream restarts: the latency's silence comes first again.
    void reset() { m_pending.assign(m_latency, 0.0F); }

    std::vector<float> next(std::span<const float> in, float factor = 1.0F) {
        for (const float sample : in) { m_pending.push_back(sample * factor); }
        std::vector<float> out(m_pending.begin(),
                               m_pending.begin() + static_cast<std::ptrdiff_t>(in.size()));
        m_pending.erase(m_pending.begin(),
                        m_pending.begin() + static_cast<std::ptrdiff_t>(in.size()));
        return out;
    }

    size_t latency() const noexcept { return m_latency; }

private:
    size_t m_latency;
    std::deque<float> m_pending;
};

/// The Static output of the gain model's engines for one window: the peak, max |x * gain|.
inline float gain_peak(std::span<const float> in, float gain) {
    float peak = 0.0F;
    for (const float sample : in) { peak = std::max(peak, std::abs(sample * gain)); }
    return peak;
}

/// Bit equality per sample.
inline void expect_same_block(std::span<const float> c,
                              std::span<const float> v2,
                              size_t block_index) {
    ASSERT_EQ(c.size(), v2.size()) << "block " << block_index;
    for (size_t i = 0; i < c.size(); ++i) {
        EXPECT_EQ(c[i], v2[i]) << "block " << block_index << ", sample " << i;
    }
}

inline void expect_all(std::span<const float> block, float value, const char* what) {
    for (size_t i = 0; i < block.size(); ++i) {
        ASSERT_EQ(block[i], value) << what << ", sample " << i;
    }
}

/// White-box: the session the handler's manager holds, found through the core's list, and how
/// many registered sessions carry its id (matches). Records nothing: session_of checks matches.
inline std::shared_ptr<anira::SessionElement> find_session(const anira_handler* handler,
                                                           size_t& matches) {
    std::shared_ptr<anira::SessionElement> found;
    matches = 0;
    if (handler != nullptr && handler->m_manager != nullptr) {
        const int session_id = handler->m_manager->get_session_id();
        for (const auto& session : anira::Core::get_sessions()) {
            if (session->m_session_id == session_id) {
                found = session;
                ++matches;
            }
        }
    }
    return found;
}

/// White-box: the session the handler's manager holds, found through the core's list.
inline std::shared_ptr<anira::SessionElement> session_of(const anira_handler* handler) {
    size_t matches = 0;
    std::shared_ptr<anira::SessionElement> found = find_session(handler, matches);
    EXPECT_EQ(matches, 1U) << "the handler's session is not registered exactly once";
    return found;
}

/// After a process form: the call popped one block and its inference pushes one hop back, so
/// "available returns to prev" means the block's inference completed and was collected. It waits
/// until the ring holds prev samples or more: a block whose inference came back late (after the
/// wait for it timed out) is collected beside the next block's, and fails the test once, at its
/// own timeout, not again here. More than prev without such an earlier failure is one.
///
/// A timeout says what the scheduler showed meanwhile, so that a recurrence names its mechanism
/// (lane S's macOS-universal-static leg stalled one CNN block past k_wait_s once, in the x86_64
/// slice's single-process pass, #349): the realtime run list's units posted, threads asleep and
/// kernel wakes; the session's chunks on its ring (no thread took them) and in flight (a thread
/// took them: inside the engine, for a session without a processor), and its chunks done but not
/// collected; and when, into the wait, a chunk was last seen to go in flight. A chunk on the ring
/// while a thread sleeps and no unit is posted is a lost wakeup; one in flight since early in the
/// wait is a slow inference. anira counts no engine calls of a built-in engine: the chunks in
/// flight stand for the call in progress.
inline void wait_for_block(anira_handler* handler, size_t prev, uint32_t slot = 0) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    size_t matches = 0;
    const std::shared_ptr<anira::SessionElement> session = find_session(handler, matches);
    int in_flight = 0;
    size_t on_ring = 0;
    std::optional<Clock::duration> went_in_flight;  // the last 0 -> >0 the wait saw
    for (;;) {
        const size_t have = available(handler, slot);
        if (have >= prev) {
            if (have != prev && !::testing::Test::HasFailure()) {
                ADD_FAILURE() << "the ring holds " << have << " samples, more than the " << prev
                              << " one block's inference returns it to";
            }
            return;
        }
        const auto now = Clock::now();
        if (session != nullptr && matches == 1) {
            const int seen = session->m_active_inferences->load(std::memory_order::relaxed);
            if (seen > 0 && in_flight == 0) { went_in_flight = now - start; }
            in_flight = seen;
            on_ring = session->m_actor.size();
        }
        if (now > start + std::chrono::seconds(k_wait_s)) {
            size_t in_use = 0;
            size_t done = 0;
            if (session != nullptr && matches == 1) {
                for (const auto& chunk : session->m_struct_pool) {
                    if (chunk->m_free.load(std::memory_order::relaxed)) { continue; }
                    ++in_use;
                    if (chunk->m_completion.done()) { ++done; }
                }
            }
            const uint32_t units = anira::Core::num_realtime_units();
            const uint32_t sleepers = anira::Core::num_realtime_sleepers();
            const char* verdict = "neither a chunk on the ring nor one in flight";
            if (on_ring > 0 && in_flight == 0 && units == 0 && sleepers > 0) {
                verdict =
                    "a chunk waits on the ring while a thread sleeps and no unit is posted: "
                    "a lost wakeup";
            } else if (on_ring > 0 && in_flight == 0) {
                verdict = "a chunk waits on the ring and no thread runs it";
            } else if (in_flight > 0) {
                verdict = "a chunk is in flight: a slow inference, or a thread stalled in it";
            }
            const auto ms = [](Clock::duration d) {
                return std::chrono::duration_cast<std::chrono::milliseconds>(d).count();
            };
            FAIL() << "timeout while waiting for " << prev << " available samples (have " << have
                   << "); realtime run list: " << units << " units posted, " << sleepers
                   << " threads asleep, " << anira::Core::num_realtime_wake_calls()
                   << " kernel wakes; the session ("
                   << (matches == 1 ? "found" : "not found exactly once") << "): " << on_ring
                   << " chunks on its ring, " << in_flight << " in flight, " << in_use
                   << " structs in use (" << done << " done, not collected); a chunk went in "
                   << "flight "
                   << (went_in_flight.has_value()
                           ? std::to_string(ms(*went_in_flight)) + " ms into the wait"
                           : std::string("at no point of the wait"))
                   << ": " << verdict;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
}

/// The core freed, so the test starts with no model's figure (Core's figure index, which lives
/// as long as the core): what a test that asserts a fresh measurement (a pass's outcome and
/// counts, an engine's calls during its prepare) calls first. The mobile legs run every test
/// binary as one process, so an earlier test's figure of the same model would otherwise be reused.
/// Fails when the core cannot be freed: an earlier test left a context, a handler or a thread
/// alive.
inline ::testing::AssertionResult fresh_core() {
    static_cast<void>(anira_shutdown());  // refused, and harmless, while the core has a user
    if (anira_has_core() != 0U && anira_release_core_if_idle() == 0U) {
        return ::testing::AssertionFailure()
               << "the core is in use: an earlier test left a context, a handler or a thread alive";
    }
    if (anira_has_core() != 0U) { return ::testing::AssertionFailure() << "the core survived"; }
    return ::testing::AssertionSuccess();
}

/// Lowers the drain summary's interval for the test's lifetime.
struct SummaryInterval {
    explicit SummaryInterval(uint32_t ms) { anira::detail::set_rt_summary_interval_ms(ms); }
    ~SummaryInterval() { anira::detail::set_rt_summary_interval_ms(10000); }
    SummaryInterval(const SummaryInterval&) = delete;
    SummaryInterval& operator=(const SummaryInterval&) = delete;
};

/// The records of the collector whose message contains the fragment, from that source.
inline size_t count_records(RecordCollector& collector, const char* fragment, const char* source) {
    const std::scoped_lock<std::mutex> lock(collector.m_mutex);
    size_t count = 0;
    for (const auto& record : collector.m_records) {
        if (record.m_message.find(fragment) != std::string::npos && record.m_source == source) {
            ++count;
        }
    }
    return count;
}

/// The first record whose message contains the fragment, from that source (an empty record
/// when none does).
inline RecordCollector::Record find_record(RecordCollector& collector,
                                           const char* fragment,
                                           const char* source) {
    const std::scoped_lock<std::mutex> lock(collector.m_mutex);
    for (const auto& record : collector.m_records) {
        if (record.m_message.find(fragment) != std::string::npos && record.m_source == source) {
            return record;
        }
    }
    return {};
}

/**
 * @brief A background "audio" thread over one handler: the driver thread of a test whose own
 * thread does something else meanwhile (a control call, a switch, a table that is replaced)
 *
 * The thread feeds a ramp, one block of `block` samples per call, through the single form of
 * one mono Streamed input and output, in place, and checks what comes back against the delay
 * line of the handler's latency (DelayLine): every sample of an output block must be the
 * delayed input times one factor, the factor of the engine that ran the chunk (1 for a
 * pass-through; a test's engines multiply by their own). It keeps the status and the factor of
 * every block, and counts the blocks that are no such multiple (a zero-filled one included: a
 * miss or a drop breaks the stream).
 *
 * The entry is anira_handler_process, after which the thread waits for the block's inference
 * through anira_handler_get_available_samples (so the stream is complete: no block misses), or
 * anira_handler_process_wait under ANIRA_WAIT_FOREVER, which waits inside the call for every
 * chunk in flight, its own included: with the block's engine held on a closed gate the thread is
 * parked inside the entry, its read lease out (inside_call()); or anira_handler_process_wait with
 * a finite timeout (k_wait_s), which waits for the block alone, the chunk an earlier call formed
 * (the block rule: the call's own chunk is collected by a later call, or by this one when it is
 * done in time).
 *
 * Stepped (step(): so many more blocks, then parked between two calls) or free-running
 * (run_free(), until stop()). The results are read while the thread is parked (wait() returned
 * true): they are the thread's own plain data. The block is one hop of the model and the
 * latency a whole number of blocks (checked), so block k of the output is the chunk formed by
 * call k - latency_blocks().
 */
class BackgroundDriver {
public:
    enum class Entry : uint8_t { Process, ProcessWait, ProcessWaitBounded };

    explicit BackgroundDriver(anira_handler* handler,
                              size_t block = k_block,
                              Entry entry = Entry::Process)
        : m_handler(handler)
        , m_block(block)
        , m_entry(entry)
        , m_latency(anira_handler_get_latency(handler, 0))
        , m_line(m_latency)
        , m_thread([this] { loop(); }) {
        EXPECT_EQ(m_latency % m_block, 0U) << "the latency is no whole number of blocks";
    }
    ~BackgroundDriver() {
        m_quit.store(true, std::memory_order_release);
        m_thread.join();
    }
    BackgroundDriver(const BackgroundDriver&) = delete;
    BackgroundDriver& operator=(const BackgroundDriver&) = delete;
    BackgroundDriver(BackgroundDriver&&) = delete;
    BackgroundDriver& operator=(BackgroundDriver&&) = delete;

    /// `blocks` more blocks, then the thread parks. Returns at once: wait() for the parking.
    void step(size_t blocks) { m_target.fetch_add(blocks, std::memory_order_release); }
    /// Blocks until stop(), at most `limit` of them.
    void run_free(size_t limit) { step(limit); }
    /// No block after the one that runs now. Returns at once: wait() for the parking.
    void stop() {
        m_target.store(m_done.load(std::memory_order_acquire), std::memory_order_release);
    }
    /// Waits until every block asked for is done and the thread is parked between two calls;
    /// false after k_wait_s (the thread is stuck inside a call).
    bool wait() const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_wait_s);
        while (!parked()) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    }
    bool parked() const {
        return m_parked.load(std::memory_order_acquire) &&
               m_done.load(std::memory_order_acquire) >= m_target.load(std::memory_order_acquire);
    }
    /// The blocks done so far (readable while the thread runs).
    size_t done() const { return m_done.load(std::memory_order_acquire); }
    /// Whether the thread is inside the handler's process entry right now.
    bool inside_call() const { return m_inside.load(std::memory_order_acquire); }

    /// The latency in blocks: block k of the output is the chunk formed by call k minus this.
    size_t latency_blocks() const { return m_latency / m_block; }
    /// Per block, in order: the status of its call. Parked only.
    const std::vector<anira_status>& statuses() const { return m_statuses; }
    /// Per block, in order: the factor between its samples and the delayed input; 0 for a
    /// block of the latency's silence and for a broken one. Parked only.
    const std::vector<float>& factors() const { return m_factors; }
    /// The blocks that are no multiple of the delayed input, and what the first one was.
    /// Parked only.
    size_t broken() const { return m_broken; }
    const std::string& first_break() const { return m_first_break; }

    /// The stream is ordered and complete: every call returned ANIRA_OK, and every block is
    /// the delayed input times one factor. Parked only.
    void expect_continuous() const {
        EXPECT_EQ(m_broken, 0U) << m_first_break;
        for (size_t block = 0; block < m_statuses.size(); ++block) {
            ASSERT_EQ(m_statuses[block], ANIRA_OK) << "block " << block;
        }
    }

private:
    void loop() {
        while (!m_quit.load(std::memory_order_acquire)) {
            if (m_done.load(std::memory_order_relaxed) >=
                    m_target.load(std::memory_order_acquire) ||
                m_stuck) {
                m_parked.store(true, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            m_parked.store(false, std::memory_order_release);
            one_block(m_done.load(std::memory_order_relaxed));
            m_done.fetch_add(1, std::memory_order_release);
        }
    }

    void one_block(size_t index) {
        // Block 0 of the ramp starts at sample 0, which no factor shows on: the ramp starts
        // at block 1.
        const std::vector<float> input = ramp(index + 1, m_block);
        const std::vector<float> expected = m_line.next(input);
        // The call's memory, in place, on guarded pages (#340): writable for the call, read-only
        // from its return. A write into it from anywhere but the call faults with the writer's
        // backtrace; a check that reads it differently twice read it wrong, since nothing can
        // have written it in between (the macOS x86_64 single-process pass saw a block wrong
        // at the check and right a moment later).
        GuardedFloats block(m_block, 0.0F);
        std::ranges::copy(input, block.data());
        const std::array<float*, 1> planes{block.data()};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(m_block)};
        anira_tensor io{};
        anira_tensor_init_host_planar(&io,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        const size_t before = m_entry == Entry::Process ? available(m_handler) : 0;
        size_t delivered = 0;
        m_inside.store(true, std::memory_order_release);
        // ANIRA_WAIT_FOREVER: the every-chunk rule waits for the call's own chunk too. A finite
        // timeout follows the block, and the block of a call is one an earlier call formed.
        const double timeout_ms =
            m_entry == Entry::ProcessWaitBounded ? 1000.0 * k_wait_s : ANIRA_WAIT_FOREVER;
        const anira_status status =
            m_entry == Entry::Process
                ? anira_handler_process(m_handler, &io, 0, &io, 0, &delivered)
                : anira_handler_process_wait(m_handler, &io, 0, &io, 0, &delivered, timeout_ms);
        block.seal();
        m_inside.store(false, std::memory_order_release);
        m_statuses.push_back(status);
        m_sealed = block.sealed();
        m_factors.push_back(factor_of({block.data(), block.size()}, expected, index));
        if (m_entry != Entry::Process || status != ANIRA_OK) { return; }
        // The block's inference, collected, before the next call: the stream stays complete.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_wait_s);
        while (available(m_handler) != before) {
            if (m_quit.load(std::memory_order_acquire)) { return; }
            if (std::chrono::steady_clock::now() > deadline) {
                note_break(index, "its inference was never collected");
                m_stuck = true;
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
    }

    /// The factor of one output block against the delayed input; 0, and a break noted, when
    /// the block is no multiple of it.
    float factor_of(std::span<const float> out, std::span<const float> expected, size_t index) {
        float factor = 0.0F;
        bool silence = true;
        for (size_t i = 0; i < out.size(); ++i) {
            if (expected[i] == 0.0F) {
                if (out[i] != 0.0F) {
                    note_bad_block(index,
                                   "a sample where the delayed input is silent",
                                   out,
                                   expected,
                                   factor);
                    return 0.0F;
                }
                continue;
            }
            if (silence) {
                silence = false;
                factor = out[i] / expected[i];
            }
            if (factor == 0.0F || out[i] != expected[i] * factor) {
                note_bad_block(index,
                               factor == 0.0F ? "zeros where the delayed input is not"
                                              : "not the delayed input times one factor",
                               out,
                               expected,
                               factor);
                return 0.0F;
            }
        }
        return factor;
    }

    /// The samples a first break names: enough to tell a run of zeros, the stream of an earlier
    /// block and a stray value apart.
    static constexpr size_t k_break_samples = 8;

    /// A block that is no multiple of the delayed input: the first one is described with its
    /// samples (its first output and delayed input sample, the factor its first non-silent
    /// sample gave, and every sample that is not the delayed input times that factor, or times 1
    /// where the factor is 0, as "index: output/expected", the first k_break_samples of them
    /// beside their count), so that a break seen once on a machine nobody can reproduce it on
    /// says what went wrong; a later one is counted.
    void note_bad_block(size_t index,
                        const char* what,
                        std::span<const float> out,
                        std::span<const float> expected,
                        float factor) {
        if (m_broken > 0 || out.empty()) {
            note_break(index, what);
            return;
        }
        const auto value = [](float sample) {
            std::array<char, 32> text{};
            std::snprintf(text.data(), text.size(), "%.9g", static_cast<double>(sample));
            return std::string(text.data());
        };
        const float reference = factor != 0.0F ? factor : 1.0F;
        std::string samples;
        size_t off = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == expected[i] * reference) { continue; }
            if (off < k_break_samples) {
                samples +=
                    " " + std::to_string(i) + ": " + value(out[i]) + "/" + value(expected[i]);
            }
            ++off;
        }
        // Read again for this record: on a sealed block nothing can have written it since the
        // check, so a record that finds no sample off says the check's read went wrong (#340).
        const char* reread = off == 0 && m_sealed
                                 ? "; the block was read-only since the call returned: the "
                                   "check read it wrong"
                                 : "";
        note_break(index,
                   std::string(what) + " (out[0] " + value(out[0]) + ", expected[0] " +
                       value(expected[0]) + ", factor " + value(factor) + "; " +
                       std::to_string(off) + " of " + std::to_string(out.size()) +
                       " samples off:" + samples + ")" + reread);
    }

    void note_break(size_t index, const std::string& what) {
        if (m_broken++ == 0) { m_first_break = "block " + std::to_string(index) + ": " + what; }
    }

    anira_handler* m_handler;
    size_t m_block;
    Entry m_entry;
    size_t m_latency;
    DelayLine m_line;
    std::atomic<bool> m_quit{false};
    std::atomic<bool> m_parked{false};
    std::atomic<bool> m_inside{false};
    std::atomic<size_t> m_target{0};
    std::atomic<size_t> m_done{0};
    // The thread's own, read by the test while it is parked.
    bool m_stuck = false;
    bool m_sealed = false;  ///< whether the block being checked is read-only (GuardedFloats)
    std::vector<anira_status> m_statuses;
    std::vector<float> m_factors;
    size_t m_broken = 0;
    std::string m_first_break;
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// Declared right after the Handler a gate engine runs in, so at scope exit it runs first: it
/// opens the held gate so the in-flight inference can finish, then destroys the handler, which
/// drains the in-flight work and joins the pool.
struct DestroyFirst {
    explicit DestroyFirst(Handler& handler, GateEngine* gate = nullptr)
        : m_handler(handler), m_gate(gate) {}
    ~DestroyFirst() {
        if (m_gate != nullptr) { m_gate->m_open.store(true); }
        m_handler.destroy();
    }
    DestroyFirst(const DestroyFirst&) = delete;
    DestroyFirst& operator=(const DestroyFirst&) = delete;
    DestroyFirst(DestroyFirst&&) = delete;
    DestroyFirst& operator=(DestroyFirst&&) = delete;

    Handler& m_handler;
    GateEngine* m_gate = nullptr;
};

}  // namespace anira_test

#endif  // ANIRA_TEST_ABI_HANDLER_SUPPORT_H
