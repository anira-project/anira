// anira/compat/v2.hpp, the 2.x API over the 3.x handles. Suite AbiCompatConfig is the
// configuration half (the enum and its conversions, ModelData, TensorShape, ProcessingSpec,
// InferenceConfig, JsonConfigLoader, ContextConfig): the upgrade of what the constructors
// write, every getter against its value computed from the constructor's arguments (the 2.x
// rules, spelled out in expect_getters_of), the normalisation table row by row, the loader
// over the version-2 documents of test/support/v2_documents.h. Suite AbiCompat is the runtime
// half: the PassthroughEngine's copy rule and the LegacyProcessor on C handlers built through
// anira::Pipeline, the shim's handler on every plan against the closed form of its streams
// (anira_test::DelayLine), and the extras' 2.x processors, a 2.x user's program, against
// their 3.x equivalents on C handlers.
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <anira/compat/v2.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../extras/models/hybrid-nn/HybridNNProcessor.h"
#include "../support/engine_oracle.h"
#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "../support/v2_documents.h"
#include "capi/handler.h"
#include "capi/handles.h"
#include "fixtures.h"
#include "float_face.h"
#include "handler_support.h"
#include "offline_oracle.h"
#include "scheduler/HardStream.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/SessionElement.h"
#include "utils/Logger.h"

namespace {

namespace v2 = anira::v2;

/// A value outside the enum, as a cast from an int of a stale 2.x build would give.
// NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) the out-of-range value is the point
const auto k_no_backend = static_cast<v2::InferenceBackend>(17);

constexpr std::array<v2::InferenceBackend, 6> k_backends{v2::LIBTORCH,
                                                         v2::ONNX,
                                                         v2::TFLITE,
                                                         v2::LITERT,
                                                         v2::EXECUTORCH,
                                                         v2::CUSTOM};

// ---- the arguments ---------------------------------------------------------------------------

/// One model entry: a path (or bytes) for a backend, with an entry point.
struct Row {
    Row(v2::InferenceBackend backend, std::string path, std::string function = "")
        : m_backend(backend), m_path(std::move(path)), m_function(std::move(function)) {}

    v2::InferenceBackend m_backend;
    std::string m_path;
    std::string m_function;
};

/// One tensor-shape row: universal, or of a backend.
struct Shapes {
    Shapes(v2::TensorShapeList inputs,
           v2::TensorShapeList outputs,
           std::optional<v2::InferenceBackend> backend = std::nullopt)
        : m_inputs(std::move(inputs)), m_outputs(std::move(outputs)), m_backend(backend) {}

    v2::TensorShapeList m_inputs;
    v2::TensorShapeList m_outputs;
    std::optional<v2::InferenceBackend> m_backend;
};

/// Everything the 2.x constructor takes.
struct Arguments {
    std::vector<Row> m_rows;
    std::vector<Shapes> m_shapes;
    std::vector<size_t> m_in_channels;
    std::vector<size_t> m_out_channels;
    std::vector<size_t> m_in_sizes;
    std::vector<size_t> m_out_sizes;
    std::vector<size_t> m_latencies;
    float m_max_inference_time = 5.F;
    unsigned m_warm_up = 0;
    bool m_exclusive = false;
    float m_blocking_ratio = 0.F;
    unsigned m_processors = 2;
};

/// The rows of this build only, as a 2.x program built with it names them.
std::vector<Row> rows_of_build(const std::vector<Row>& rows) {
    std::vector<Row> kept;
    for (const Row& row : rows) {
        if (v2::is_available(row.m_backend)) { kept.push_back(row); }
    }
    return kept;
}

/// The universal shape rows and those of a backend this build has.
std::vector<Shapes> shapes_of_build(const std::vector<Shapes>& shapes) {
    std::vector<Shapes> kept;
    for (const Shapes& row : shapes) {
        if (!row.m_backend.has_value() || v2::is_available(*row.m_backend)) { kept.push_back(row); }
    }
    return kept;
}

v2::InferenceConfig make_shim(const Arguments& args) {
    std::vector<v2::ModelData> rows;
    rows.reserve(args.m_rows.size());
    for (const Row& row : args.m_rows) {
        rows.emplace_back(row.m_path, row.m_backend, row.m_function);
    }
    std::vector<v2::TensorShape> shapes;
    shapes.reserve(args.m_shapes.size());
    for (const Shapes& row : args.m_shapes) {
        if (row.m_backend.has_value()) {
            shapes.emplace_back(row.m_inputs, row.m_outputs, row.m_backend.value());
        } else {
            shapes.emplace_back(row.m_inputs, row.m_outputs);
        }
    }
    return {rows,
            shapes,
            v2::ProcessingSpec(args.m_in_channels,
                               args.m_out_channels,
                               args.m_in_sizes,
                               args.m_out_sizes,
                               args.m_latencies),
            args.m_max_inference_time,
            args.m_warm_up,
            args.m_exclusive,
            args.m_blocking_ratio,
            args.m_processors};
}

std::string model_path(const char* relative) {
    return std::string(ANIRA_EXTRAS_MODELS_DIR) + "/" + relative;
}

/// SimpleGainNetwork, mono: a 512-sample stream and a static gain, both ways; the TensorFlow
/// exports hold the gain at rank 3.
Arguments gain_arguments() {
    const std::string stem =
        model_path("model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono");
    Arguments args;
    args.m_rows = rows_of_build({{v2::LIBTORCH, stem + ".pt", ""},
                                 {v2::ONNX, stem + ".onnx", ""},
                                 {v2::TFLITE, stem + ".tflite", ""},
                                 {v2::LITERT, stem + ".tflite", ""},
                                 {v2::EXECUTORCH, stem + ".pte", ""},
                                 {v2::CUSTOM, "placeholder", ""}});
    args.m_shapes = shapes_of_build({{{{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::TFLITE},
                                     {{{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::LITERT},
                                     {{{1, 1, 512}, {1}}, {{1, 1, 512}, {1}}, std::nullopt}});
    args.m_in_channels = {1, 1};
    args.m_out_channels = {1, 1};
    args.m_in_sizes = {512, 0};
    args.m_out_sizes = {512, 0};
    args.m_warm_up = 1;
    return args;
}

/// GuitarLSTM: 256 windows of 150 samples in, 256 samples out; the TensorFlow exports hold the
/// input channels last.
Arguments hybridnn_arguments() {
    const std::string dir = model_path("hybrid-nn/GuitarLSTM/");
    Arguments args;
    args.m_rows = rows_of_build(
        {{v2::LIBTORCH, dir + "pytorch-version/models/model_0/GuitarLSTM-dynamic.pt", ""},
         {v2::ONNX, dir + "pytorch-version/models/model_0/GuitarLSTM-libtorch-dynamic.onnx", ""},
         {v2::TFLITE, dir + "tensorflow-version/models/model_0/GuitarLSTM-256.tflite", ""},
         {v2::LITERT, dir + "tensorflow-version/models/model_0/GuitarLSTM-256.tflite", ""}});
    args.m_shapes = shapes_of_build({{{{256, 1, 150}}, {{256, 1}}, std::nullopt},
                                     {{{256, 150, 1}}, {{256, 1}}, v2::TFLITE},
                                     {{{256, 150, 1}}, {{256, 1}}, v2::LITERT}});
    args.m_in_channels = {1};
    args.m_out_channels = {1};
    args.m_in_sizes = {256};
    args.m_out_sizes = {256};
    return args;
}

/// The steerable-nafx CNN: a 15380-sample window of which 2048 are new, 2048 out; the
/// TensorFlow exports channels last on both sides.
Arguments cnn_arguments() {
    const std::string dir = model_path("cnn/steerable-nafx/models/model_0/steerable-nafx");
    Arguments args;
    args.m_rows = rows_of_build({{v2::LIBTORCH, dir + "-dynamic.pt", ""},
                                 {v2::ONNX, dir + "-libtorch-dynamic.onnx", ""},
                                 {v2::TFLITE, dir + "-dynamic.tflite", ""},
                                 {v2::LITERT, dir + "-dynamic.tflite", ""}});
    args.m_shapes = shapes_of_build({{{{1, 1, 15380}}, {{1, 1, 2048}}, std::nullopt},
                                     {{{1, 15380, 1}}, {{1, 2048, 1}}, v2::TFLITE},
                                     {{{1, 15380, 1}}, {{1, 2048, 1}}, v2::LITERT}});
    args.m_in_channels = {1};
    args.m_out_channels = {1};
    args.m_in_sizes = {2048};
    args.m_out_sizes = {2048};
    args.m_max_inference_time = 10.F;
    return args;
}

/// RAVE, the whole model: stateful, 2048 samples of latency, a fractional budget.
Arguments rave_arguments() {
    Arguments args;
    args.m_rows = rows_of_build(
        {{v2::LIBTORCH, model_path("third-party/ircam-acids/RAVE/rave_funk_drum.ts"), ""},
         {v2::CUSTOM, "placeholder", ""}});
    args.m_shapes = {{{{1, 1, 2048}}, {{1, 1, 2048}}, std::nullopt}};
    args.m_in_channels = {1};
    args.m_out_channels = {1};
    args.m_in_sizes = {2048};
    args.m_out_sizes = {2048};
    args.m_latencies = {2048};
    args.m_max_inference_time = 42.66F;
    args.m_warm_up = 5;
    args.m_exclusive = true;
    args.m_blocking_ratio = 0.5F;
    args.m_processors = 4;
    return args;
}

/// A stereo stream with a Static output and the default processing sizes.
Arguments stereo_arguments() {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder", ""}};
    args.m_shapes = {{{{1, 2, 256}}, {{1, 2, 256}, {1, 4}}, std::nullopt}};
    args.m_in_channels = {2};
    args.m_out_channels = {2, 1};
    args.m_out_sizes = {128, 0};
    args.m_latencies = {64, 0};
    return args;
}

// ---- the comparison ----------------------------------------------------------------------------

/// The 2.x constructor's getters as closed forms of its arguments, against the shim: the shapes
/// as given (the universal row, else the first; a backend's own row, else the universal one),
/// the tensor sizes the products of the first row's shapes, a processing vector as given when
/// it has one entry per tensor and defaulted otherwise (one channel, the size over the
/// channels, latency 0), one processor when session-exclusive or below one, every entry in
/// order. The backends asked are this build's.
void expect_getters_of(const Arguments& args, const v2::InferenceConfig& shim) {
    ASSERT_FALSE(args.m_shapes.empty());
    const auto universal = std::ranges::find_if(args.m_shapes, [](const Shapes& row) {
        return !row.m_backend.has_value();
    });
    const Shapes& canonical = universal != args.m_shapes.end() ? *universal : args.m_shapes[0];
    EXPECT_EQ(shim.get_tensor_input_shape(), canonical.m_inputs);
    EXPECT_EQ(shim.get_tensor_output_shape(), canonical.m_outputs);
    const auto products = [](const v2::TensorShapeList& shapes) {
        std::vector<size_t> sizes;
        for (const std::vector<int64_t>& shape : shapes) {
            size_t size = 1;
            for (const int64_t extent : shape) { size *= static_cast<size_t>(extent); }
            sizes.push_back(size);
        }
        return sizes;
    };
    const std::vector<size_t> in_size = products(args.m_shapes[0].m_inputs);
    const std::vector<size_t> out_size = products(args.m_shapes[0].m_outputs);
    EXPECT_EQ(shim.get_tensor_input_size(), in_size);
    EXPECT_EQ(shim.get_tensor_output_size(), out_size);
    const auto or_default = [](const std::vector<size_t>& given,
                               size_t count,
                               const std::function<size_t(size_t)>& value_of) {
        if (given.size() == count) { return given; }
        std::vector<size_t> out(count);
        for (size_t j = 0; j < count; ++j) { out[j] = value_of(j); }
        return out;
    };
    const auto one = [](size_t /*j*/) { return size_t{1}; };
    const std::vector<size_t> in_channels = or_default(args.m_in_channels, in_size.size(), one);
    const std::vector<size_t> out_channels = or_default(args.m_out_channels, out_size.size(), one);
    EXPECT_EQ(shim.get_preprocess_input_channels(), in_channels);
    EXPECT_EQ(shim.get_postprocess_output_channels(), out_channels);
    EXPECT_EQ(shim.get_preprocess_input_size(),
              or_default(args.m_in_sizes, in_size.size(), [&](size_t j) {
                  return in_size[j] / in_channels[j];
              }));
    EXPECT_EQ(shim.get_postprocess_output_size(),
              or_default(args.m_out_sizes, out_size.size(), [&](size_t j) {
                  return out_size[j] / out_channels[j];
              }));
    EXPECT_EQ(
        shim.get_internal_model_latency(),
        or_default(args.m_latencies, out_size.size(), [](size_t /*j*/) { return size_t{0}; }));
    EXPECT_FLOAT_EQ(shim.m_max_inference_time, args.m_max_inference_time);
    EXPECT_EQ(shim.m_warm_up, args.m_warm_up);
    EXPECT_EQ(shim.m_session_exclusive_processor, args.m_exclusive);
    EXPECT_FLOAT_EQ(shim.m_blocking_ratio, args.m_blocking_ratio);
    EXPECT_EQ(shim.m_num_parallel_processors,
              args.m_exclusive ? 1U : std::max(args.m_processors, 1U));
    for (const v2::InferenceBackend backend : k_backends) {
        if (!v2::is_available(backend)) { continue; }
        SCOPED_TRACE(v2::to_engine(backend).kind);
        const auto own = std::ranges::find_if(args.m_shapes, [backend](const Shapes& row) {
            return row.m_backend == backend;
        });
        const Shapes& shapes = own != args.m_shapes.end() ? *own : canonical;
        EXPECT_EQ(shim.get_tensor_input_shape(backend), shapes.m_inputs);
        EXPECT_EQ(shim.get_tensor_output_shape(backend), shapes.m_outputs);
        const auto row = std::ranges::find_if(args.m_rows, [backend](const Row& entry) {
            return entry.m_backend == backend;
        });
        const v2::ModelData* entry = shim.get_model_data(backend);
        ASSERT_EQ(entry != nullptr, row != args.m_rows.end());
        EXPECT_FALSE(shim.is_model_binary(backend));
        if (entry == nullptr) {
            EXPECT_EQ(shim.get_model_function(backend), "");
            continue;
        }
        EXPECT_EQ(shim.get_model_function(backend), row->m_function);
        EXPECT_EQ(shim.get_model_path(backend), row->m_path);
        EXPECT_EQ(entry->m_backend, backend);
        EXPECT_EQ(entry->m_size, row->m_path.size());
        EXPECT_FALSE(entry->m_is_binary);
    }
    ASSERT_EQ(shim.m_model_data.size(), args.m_rows.size());
    for (size_t i = 0; i < args.m_rows.size(); ++i) {
        EXPECT_EQ(shim.m_model_data[i].m_backend, args.m_rows[i].m_backend)
            << "model_data[" << i << "]";
        EXPECT_EQ(shim.m_model_data[i].m_model_function, args.m_rows[i].m_function);
    }
}

/// Raises the log level to Warning for a scope, so that the shim's warnings are delivered in
/// every build type, and puts the previous level back.
struct WarningLevel {
    WarningLevel() : m_previous(anira::get_log_level()) { anira::set_log_level(ANIRA_LOG_WARNING); }
    ~WarningLevel() { anira::set_log_level(m_previous); }
    WarningLevel(const WarningLevel&) = delete;
    WarningLevel& operator=(const WarningLevel&) = delete;
    WarningLevel(WarningLevel&&) = delete;
    WarningLevel& operator=(WarningLevel&&) = delete;

    anira_log_level m_previous;
};

/// The status of the anira::Error a call throws; ANIRA_OK when it throws none.
template <class Call>
anira_status status_of(Call&& call) {
    try {
        call();
    } catch (const anira::Error& error) { return error.status; }
    return ANIRA_OK;
}

}  // namespace

// ---- the enum --------------------------------------------------------------------------------

// The shim's values are the anira_engine values under the 2.x names, and CUSTOM is the pair on
// anira.v2.custom: an entry of another custom id is CUSTOM to a processor but not the shim's.
TEST(AbiCompatConfig, TheBackendsConvertByName) {
    const std::vector<anira::BackendId> enabled = anira::enabled_engines();
    const std::array<std::pair<v2::InferenceBackend, anira_engine>, 5> built_in{{
        {v2::LIBTORCH, ANIRA_ENGINE_LIBTORCH},
        {v2::ONNX, ANIRA_ENGINE_ONNXRUNTIME},
        {v2::TFLITE, ANIRA_ENGINE_TFLITE},
        {v2::LITERT, ANIRA_ENGINE_LITERT},
        {v2::EXECUTORCH, ANIRA_ENGINE_EXECUTORCH},
    }};
    for (const auto& [backend, engine] : built_in) {
        EXPECT_EQ(static_cast<uint32_t>(backend), static_cast<uint32_t>(engine))
            << "the value is the engine's";
        EXPECT_EQ(v2::to_engine(backend).kind, engine);
        EXPECT_TRUE(v2::to_engine(backend).id.empty());
        EXPECT_EQ(v2::to_backend(anira::EngineRef{.kind = engine, .id = {}}), backend);
        EXPECT_TRUE(v2::names(anira::EngineRef{.kind = engine, .id = {}}, backend));
        EXPECT_FALSE(v2::names(anira::EngineRef{.kind = engine, .id = {}}, v2::CUSTOM));
        const auto kind = static_cast<uint32_t>(engine);
        EXPECT_EQ(
            v2::is_available(backend),
            std::ranges::any_of(enabled,
                                [kind](const anira::BackendId& id) { return id.engine == kind; }))
            << "available: an engine of this build";
    }
    EXPECT_EQ(v2::to_engine(v2::CUSTOM).kind, ANIRA_ENGINE_CUSTOM);
    EXPECT_EQ(v2::to_engine(v2::CUSTOM).id, "anira.v2.custom");
    EXPECT_EQ(v2::to_backend(v2::to_engine(v2::CUSTOM)), v2::CUSTOM);
    const anira::EngineRef other{.kind = ANIRA_ENGINE_CUSTOM, .id = "org.example.gain"};
    EXPECT_EQ(v2::to_backend(other), v2::CUSTOM);
    EXPECT_FALSE(v2::names(other, v2::CUSTOM));
    EXPECT_EQ(v2::to_backend(anira::EngineRef{}), v2::CUSTOM);
    EXPECT_TRUE(v2::is_available(v2::CUSTOM));
    EXPECT_EQ(v2::to_engine(k_no_backend).kind, ANIRA_ENGINE_NONE);
    EXPECT_FALSE(v2::is_available(k_no_backend));
}

// ---- InferenceConfig
// -----------------------------------------------------------------------------

// What the constructor writes is a version-2 document: its upgrade equals the upgrade of the
// same configuration spelled as a 2.x file, the model file and the legacy contract alike.
TEST(AbiCompatConfig, TheConstructorUpgradesLikeTheDocument) {
    const std::string stem =
        model_path("model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono");
    const v2::InferenceConfig shim(
        {v2::ModelData(stem + ".onnx", v2::ONNX), v2::ModelData(stem + ".tflite", v2::LITERT)},
        {v2::TensorShape({{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::LITERT),
         v2::TensorShape({{1, 1, 512}, {1}}, {{1, 1, 512}, {1}})},
        v2::ProcessingSpec({1, 1}, {1, 1}, {512, 0}, {512, 0}),
        5.F,
        1,
        false,
        0.25F,
        3);
    const std::string document = R"({ "inference_config": {
    "model_data": [ { "model_path": ")" +
                                 stem + R"(.onnx", "inference_backend": "ONNX" },
                    { "model_path": ")" +
                                 stem + R"(.tflite", "inference_backend": "LITERT" } ],
    "tensor_shape": [ { "input_shape": [[1, 1, 512], [1, 1, 1]], "output_shape": [[1, 1, 512], [1]],
                        "inference_backend": "LITERT" },
                      { "input_shape": [[1, 1, 512], [1]], "output_shape": [[1, 1, 512], [1]] } ],
    "processing_spec": { "preprocess_input_channels": [1, 1], "postprocess_output_channels": [1, 1],
                         "preprocess_input_size": [512, 0], "postprocess_output_size": [512, 0] },
    "max_inference_time": 5.0, "warm_up": 1, "blocking_ratio": 0.25, "num_parallel_processors": 3 } })";
    anira::ModelConfig upgraded = anira::ModelConfig::from_json(document);
    ASSERT_TRUE(upgraded.upgraded());
    EXPECT_EQ(shim.model_config().to_json(), upgraded.to_json());
    const std::optional<anira::ContractHandle> legacy = upgraded.take_legacy_contract();
    if (!legacy.has_value()) { FAIL() << "the upgrade holds no legacy contract"; }
    const anira::Hard expected = legacy->hard();
    const anira::Hard actual = shim.hard();
    EXPECT_EQ(actual.budget.kind(), ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(actual.budget.value(), expected.budget.value());
    EXPECT_EQ(actual.warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(actual.warmup_iterations, 1U);
    EXPECT_EQ(actual.on_miss, ANIRA_MISS_ZEROS);
    EXPECT_DOUBLE_EQ(actual.driver_ratio, expected.driver_ratio);
    EXPECT_EQ(actual.host_block_max, 0U) << "no host blocks: the handler's prepare sets them";
    EXPECT_TRUE(actual.ring_dtypes.empty());
    EXPECT_TRUE(actual.latencies.empty());
}

// Every getter against its value computed from the arguments: the gain (a Static tensor, a unit
// axis inserted on the TensorFlow rows), GuitarLSTM and the CNN (channels-last rows, a window
// longer than its hop), RAVE (stateful, latency, a fractional budget) and a stereo stream with
// a Static output and the default sizes.
TEST(AbiCompatConfig, TheGettersFollowTheArguments) {
    for (const auto& [name, args] : std::vector<std::pair<const char*, Arguments>>{
             {"gain", gain_arguments()},
             {"hybridnn", hybridnn_arguments()},
             {"cnn", cnn_arguments()},
             {"rave", rave_arguments()},
             {"stereo", stereo_arguments()},
         }) {
        SCOPED_TRACE(name);
        expect_getters_of(args, make_shim(args));
    }
}

// blocking_ratio is the contract's driver_ratio one-to-one up to 1 (#264): the class's legacy
// contract carries it, and the class reads it back; a ratio above 1 waited past the block's
// period, and is clamped to 1 (the upgrade's Warning, test_DriverRatio).
TEST(AbiCompatConfig, TheBlockingRatioIsTheDriverRatioUpToOne) {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 1, 512}}, {{1, 1, 512}}}};
    args.m_in_sizes = {512};
    args.m_out_sizes = {512};
    for (const auto& [given, expected] :
         {std::pair{0.F, 0.0}, std::pair{0.25F, 0.25}, std::pair{1.F, 1.0}, std::pair{1.5F, 1.0}}) {
        SCOPED_TRACE(given);
        args.m_blocking_ratio = given;
        const v2::InferenceConfig shim = make_shim(args);
        EXPECT_DOUBLE_EQ(shim.hard().driver_ratio, expected);
        EXPECT_FLOAT_EQ(shim.m_blocking_ratio, static_cast<float>(expected));
    }
}

// The backend-qualified shape getter answers the entry's layout over the canonical shape (what
// the 2.x HybridNN processor reads as its window length) and the canonical shape for a backend
// without an entry or without a layout.
TEST(AbiCompatConfig, TheBackendShapeGetterAppliesTheLayout) {
    const v2::InferenceConfig hybridnn = make_shim(hybridnn_arguments());
    const v2::TensorShapeList canonical{{256, 1, 150}};
    EXPECT_EQ(hybridnn.get_tensor_input_shape(), canonical);
    for (const v2::InferenceBackend backend : {v2::TFLITE, v2::LITERT}) {
        if (hybridnn.get_model_data(backend) == nullptr) {
            EXPECT_EQ(hybridnn.get_tensor_input_shape(backend), canonical);
            continue;
        }
        EXPECT_EQ(hybridnn.get_tensor_input_shape(backend)[0][1], 150);
        EXPECT_EQ(hybridnn.get_tensor_input_shape(backend), (v2::TensorShapeList{{256, 150, 1}}));
    }
    EXPECT_EQ(hybridnn.get_tensor_input_shape(v2::CUSTOM), canonical);
    EXPECT_EQ(hybridnn.get_tensor_input_shape(k_no_backend), canonical);

    // The shim keeps the rows of every backend, present in this build or not.
    const v2::InferenceConfig gain(
        {v2::ModelData("gain.tflite", v2::TFLITE), v2::ModelData("gain.onnx", v2::ONNX)},
        {v2::TensorShape({{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::TFLITE),
         v2::TensorShape({{1, 1, 512}, {1}}, {{1, 1, 512}, {1}})},
        v2::ProcessingSpec({1, 1}, {1, 1}, {512, 0}, {512, 0}),
        5.F);
    EXPECT_EQ(gain.get_tensor_input_shape(v2::TFLITE),
              (v2::TensorShapeList{{1, 1, 512}, {1, 1, 1}}));
    EXPECT_EQ(gain.get_tensor_input_shape(v2::ONNX), (v2::TensorShapeList{{1, 1, 512}, {1}}));
    EXPECT_EQ(gain.get_tensor_output_shape(v2::TFLITE), (v2::TensorShapeList{{1, 1, 512}, {1}}));
    // The rows: the universal one, TFLITE's own, a universal clone for ONNX (the 2.x set).
    ASSERT_EQ(gain.m_tensor_shape.size(), 3U);
    EXPECT_TRUE(gain.m_tensor_shape[0].is_universal());
    EXPECT_FALSE(gain.m_tensor_shape[1].is_universal());
    EXPECT_EQ(gain.m_tensor_shape[1].m_backend, v2::TFLITE);
    EXPECT_TRUE(gain.m_tensor_shape[2].is_universal());
    EXPECT_EQ(gain.m_tensor_shape[2].m_backend, v2::ONNX);
}

// A bytes entry is borrowed: the handle, the read-back and a copy all point at the caller's
// buffer; the path getter answers the bytes as a string, as 2.x did.
TEST(AbiCompatConfig, BytesEntriesAreBorrowed) {
    const std::string bytes = "not really a model, but bytes";
    std::vector<char> buffer(bytes.begin(), bytes.end());
    Arguments args = stereo_arguments();
    args.m_rows.clear();
    const v2::InferenceConfig shim(
        {v2::ModelData(buffer.data(), buffer.size(), v2::CUSTOM),
         v2::ModelData("entry.pt", v2::LIBTORCH, "forward_streaming")},
        {v2::TensorShape(args.m_shapes[0].m_inputs, args.m_shapes[0].m_outputs)},
        v2::ProcessingSpec(args.m_in_channels,
                           args.m_out_channels,
                           args.m_in_sizes,
                           args.m_out_sizes,
                           args.m_latencies),
        5.F);
    EXPECT_TRUE(shim.is_model_binary(v2::CUSTOM));
    EXPECT_EQ(shim.get_model_data(v2::CUSTOM)->m_data, buffer.data());
    EXPECT_EQ(shim.get_model_path(v2::CUSTOM), bytes);
    EXPECT_EQ(shim.model_config().model_bytes(0).data(),
              reinterpret_cast<const std::byte*>(buffer.data()));
    EXPECT_FALSE(shim.is_model_binary(v2::LIBTORCH));
    EXPECT_EQ(shim.get_model_path(v2::LIBTORCH), "entry.pt");
    EXPECT_EQ(shim.get_model_function(v2::LIBTORCH), "forward_streaming");

    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) the copy is the subject
    const v2::InferenceConfig copy = shim;
    EXPECT_EQ(copy, shim);
    EXPECT_NE(copy.model_config().native(), shim.model_config().native());
    EXPECT_EQ(copy.get_model_data(v2::CUSTOM)->m_data, buffer.data());
    EXPECT_EQ(copy.model_config().model_bytes(0).data(),
              reinterpret_cast<const std::byte*>(buffer.data()));
    const anira::ModelConfig own = shim.model_config_copy();
    EXPECT_EQ(own.model_bytes(0).data(), reinterpret_cast<const std::byte*>(buffer.data()));
    EXPECT_EQ(own.to_json(), shim.model_config().to_json());

    // Another buffer with the same bytes is another configuration (the 2.x rule: by pointer).
    std::vector<char> other(bytes.begin(), bytes.end());
    const v2::InferenceConfig elsewhere(
        {v2::ModelData(other.data(), other.size(), v2::CUSTOM),
         v2::ModelData("entry.pt", v2::LIBTORCH, "forward_streaming")},
        {v2::TensorShape(args.m_shapes[0].m_inputs, args.m_shapes[0].m_outputs)},
        v2::ProcessingSpec(args.m_in_channels,
                           args.m_out_channels,
                           args.m_in_sizes,
                           args.m_out_sizes,
                           args.m_latencies),
        5.F);
    EXPECT_NE(elsewhere, shim);
}

// A copy loads its document again and equals the original; equality is the configuration's,
// not the spelling's (an explicit default equals the default); an empty configuration answers
// empty and has no model config; the handler's private copy takes an anchor the original never
// sees.
TEST(AbiCompatConfig, CopiesAndEquality) {
    const v2::InferenceConfig rave = make_shim(rave_arguments());
    v2::InferenceConfig copy = rave;
    EXPECT_EQ(copy, rave);
    EXPECT_NE(copy.model_config().native(), rave.model_config().native());
    const v2::InferenceConfig moved = std::move(copy);
    EXPECT_EQ(moved, rave);

    Arguments spelled = stereo_arguments();
    Arguments defaulted = spelled;
    spelled.m_in_sizes = {256};  // what the default computes
    EXPECT_EQ(make_shim(spelled), make_shim(defaulted));
    defaulted.m_warm_up = 3;
    EXPECT_NE(make_shim(spelled), make_shim(defaulted));

    v2::InferenceConfig assigned = make_shim(stereo_arguments());
    assigned = rave;
    EXPECT_EQ(assigned, rave);

    const v2::InferenceConfig empty;
    EXPECT_TRUE(empty.get_tensor_input_shape().empty());
    EXPECT_TRUE(empty.get_tensor_input_shape(v2::ONNX).empty());
    EXPECT_TRUE(empty.get_preprocess_input_size().empty());
    EXPECT_TRUE(empty.m_model_data.empty());
    EXPECT_EQ(empty.get_model_data(v2::ONNX), nullptr);
    EXPECT_EQ(empty.get_model_path(v2::ONNX), "");
    EXPECT_EQ(status_of([&] { static_cast<void>(empty.model_config()); }),
              ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(status_of([&] { static_cast<void>(empty.model_config_copy()); }),
              ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(status_of([&] { static_cast<void>(empty.hard()); }), ANIRA_ERROR_INVALID_STATE);
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) the copy is the subject
    const v2::InferenceConfig empty_copy = empty;
    EXPECT_EQ(empty_copy, empty);
    EXPECT_NE(empty, rave);

    anira::ModelConfig own = rave.model_config_copy();
    own.anchor("output_0");
    EXPECT_EQ(own.anchor(), "output_0");
    EXPECT_TRUE(rave.model_config().anchor().empty());
}

// The normalisation table, row by row: what the 2.x constructor did that the upgrade does not,
// and what anira 3 refuses where 2.x ran.
TEST(AbiCompatConfig, TheNormalisationTable) {
    const WarningLevel level;
    anira_test::RecordCollector collector;

    // max_inference_time <= 0: refused first (2.x threw std::invalid_argument).
    Arguments args = stereo_arguments();
    args.m_max_inference_time = 0.F;
    EXPECT_EQ(status_of([&] { make_shim(args); }), ANIRA_ERROR_CONFIG);

    // Session-exclusive: one processor, as in 2.x.
    args = stereo_arguments();
    args.m_exclusive = true;
    args.m_processors = 4;
    EXPECT_EQ(make_shim(args).m_num_parallel_processors, 1U);

    // A count below 1: 1, with the 2.x warning.
    args = stereo_arguments();
    args.m_processors = 0;
    EXPECT_EQ(make_shim(args).m_num_parallel_processors, 1U);
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.has("parallel processors must be at least 1", "native"));
#endif

    // A spec vector with the wrong entry count: dropped and defaulted, as in 2.x, with a warning.
    args = stereo_arguments();
    args.m_in_channels = {2, 2, 2};
    args.m_in_sizes = {256, 256};
    args.m_latencies = {1};
    {
        const v2::InferenceConfig shim = make_shim(args);
        EXPECT_EQ(shim.get_preprocess_input_channels(), (std::vector<size_t>{1}));
        expect_getters_of(args, shim);
    }
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.has("preprocess_input_channels has 3 entries", "native"));
    EXPECT_TRUE(collector.has("internal_model_latency has 1 entries", "native"));
#endif

    // A non-streamable tensor with more than one channel: refused (2.x threw).
    args = stereo_arguments();
    args.m_out_channels = {2, 2};
    EXPECT_EQ(status_of([&] { make_shim(args); }), ANIRA_ERROR_CONFIG);

    // A model_function on a backend that has none: the shim drops it with the 2.x message.
    {
        const v2::InferenceConfig shim({v2::ModelData("gain.onnx", v2::ONNX, "forward")},
                                       {v2::TensorShape({{1, 1, 512}}, {{1, 1, 512}})},
                                       5.F);
        EXPECT_EQ(shim.get_model_function(v2::ONNX), "");
        EXPECT_FALSE(shim.model_config().model_ext<anira::ext::Entry>(0).has_value());
    }
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.has("Model function is only applicable", "native"));
#endif

    // A backend row that reshapes (the same element count, other extents): 2.x ran it, anira 3
    // permutes axes per engine and cannot reshape.
    EXPECT_EQ(status_of([] {
                  const v2::InferenceConfig shim(
                      {v2::ModelData("gain.onnx", v2::ONNX)},
                      {v2::TensorShape({{1, 1, 512}}, {{1, 1, 512}}),
                       v2::TensorShape({{1, 2, 256}}, {{1, 1, 512}}, v2::ONNX)},
                      5.F);
              }),
              ANIRA_ERROR_JSON);

    // A backend row of a backend without an entry is dropped, whatever it holds.
    {
        const v2::InferenceConfig shim({v2::ModelData("gain.onnx", v2::ONNX)},
                                       {v2::TensorShape({{1, 1, 512}}, {{1, 1, 512}}),
                                        v2::TensorShape({{1, 2, 256}}, {{1, 1, 512}}, v2::TFLITE)},
                                       5.F);
        EXPECT_EQ(shim.get_tensor_input_shape(v2::TFLITE), (v2::TensorShapeList{{1, 1, 512}}));
    }

    // A streamed tensor with two channels and no axis of extent 2: refused.
    args = stereo_arguments();
    args.m_shapes = {{{{1, 1, 512}}, {{1, 2, 256}, {1, 4}}, std::nullopt}};
    EXPECT_EQ(status_of([&] { make_shim(args); }), ANIRA_ERROR_JSON);

    // The value types refuse what 2.x asserted.
    EXPECT_EQ(status_of([] { const v2::ModelData data(nullptr, 4, v2::ONNX); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([] { const v2::ModelData data("", v2::ONNX); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([] { const v2::TensorShape shape({}, {{1}}); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([] {
                  const v2::InferenceConfig shim({v2::ModelData("gain.onnx", k_no_backend)},
                                                 {v2::TensorShape({{1, 1, 512}}, {{1, 1, 512}})},
                                                 5.F);
              }),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

// A path entry owns its characters: copies and moves point at their own, equal by content.
TEST(AbiCompatConfig, ModelDataOwnsItsPath) {
    std::string path = "a/path/to/model.onnx";
    const v2::ModelData entry(path, v2::ONNX);
    path.assign(path.size(), 'x');
    EXPECT_EQ(std::string(static_cast<const char*>(entry.m_data), entry.m_size),
              "a/path/to/model.onnx");
    v2::ModelData copy = entry;
    EXPECT_NE(copy.m_data, entry.m_data);
    EXPECT_EQ(copy, entry);
    const v2::ModelData moved = std::move(copy);
    EXPECT_EQ(moved, entry);
    v2::ModelData assigned("other.pt", v2::LIBTORCH, "forward");
    assigned = entry;
    EXPECT_EQ(assigned, entry);
    EXPECT_NE(assigned.m_data, entry.m_data);
    EXPECT_NE(v2::ModelData("a/path/to/model.onnx", v2::LITERT), entry);
    std::vector<char> bytes(8);
    const v2::ModelData binary(bytes.data(), bytes.size(), v2::ONNX);
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization) the copy is the subject
    const v2::ModelData binary_copy = binary;
    EXPECT_EQ(binary_copy.m_data, bytes.data()) << "bytes are borrowed";
}

// ---- ContextConfig ----------------------------------------------------------------------------

// The 2.x fields mint an anira::ContextConfig and read back from one; the default thread count
// is the sentinel anira resolves.
TEST(AbiCompatConfig, TheContextConfigMintsAndReadsBack) {
    const v2::ContextConfig defaults;
    EXPECT_EQ(defaults.m_num_threads, v2::ContextConfig::k_threads_auto);
    EXPECT_EQ(defaults.m_wait_strategy, v2::WaitStrategy::SpinBackoff);
    EXPECT_EQ(defaults.m_log, v2::LogConfig());
    EXPECT_EQ(defaults.m_log.m_level, v2::default_log_level());

    v2::ContextConfig config(3, v2::WaitStrategy::Blocking, v2::LogLevel::Debug);
    config.m_log.m_drain = v2::LogDrain::Manual;
    config.m_log.m_queue_capacity = 1024;
    config.m_log.m_drain_interval_ms = 5;
    const v2::ContextConfig read(config.to_context_config());
    EXPECT_EQ(read.m_num_threads, 3U);
    EXPECT_EQ(read.m_wait_strategy, v2::WaitStrategy::Blocking);
    EXPECT_EQ(read.m_log, config.m_log);

    const v2::ContextConfig two = 2;  // the 2.x implicit form
    EXPECT_EQ(two.m_num_threads, 2U);
    EXPECT_STREQ(v2::to_string(v2::WaitStrategy::Blocking), "blocking");
    EXPECT_STREQ(v2::to_string(v2::LogLevel::Warning), "warning");
    EXPECT_STREQ(v2::to_string(v2::LogDrain::Manual), "manual");
    const v2::HostConfig host(512.F, 48000.F);
    EXPECT_EQ(host,
              v2::HostConfig(512.F, 48000.F, false, v2::HostConfig::k_first_streamable, true));
    EXPECT_NE(host, v2::HostConfig(512.F, 44100.F));
}

// ---- JsonConfigLoader ------------------------------------------------------------------------

namespace {

/// What a version-2 document of v2_documents.h spells, as the constructors' arguments (every
/// entry, in this build or not: the loader keeps them all), and the context's thread count
/// (none: the document has no context_config).
struct Document {
    const char* m_name;
    std::string m_text;
    Arguments m_args;
    std::optional<unsigned> m_threads;
};

std::vector<Document> v2_documents() {
    const std::string gain =
        model_path("model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono");
    const std::string rave = model_path("third-party/ircam-acids/RAVE/rave_funk_drum.ts");
    // 2.x's default count, which the shim reads back for a document without one.
    const unsigned processors = v2::InferenceConfig::Defaults::num_parallel_processors();
    Arguments gain_args;
    gain_args.m_rows = {{v2::LIBTORCH, gain + ".pt"},
                        {v2::ONNX, gain + ".onnx"},
                        {v2::TFLITE, gain + ".tflite"},
                        {v2::LITERT, gain + ".tflite"},
                        {v2::EXECUTORCH, gain + ".pte"}};
    gain_args.m_shapes = {{{{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::TFLITE},
                          {{{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::LITERT},
                          {{{1, 1, 512}, {1}}, {{1, 1, 512}, {1}}, std::nullopt}};
    gain_args.m_in_channels = {1, 1};
    gain_args.m_out_channels = {1, 1};
    gain_args.m_in_sizes = {512, 0};
    gain_args.m_out_sizes = {512, 0};
    gain_args.m_warm_up = 1;
    gain_args.m_processors = processors;

    Arguments rave_args;
    rave_args.m_rows = {{v2::LIBTORCH, rave}};
    rave_args.m_shapes = {{{{1, 1, 2048}}, {{1, 1, 2048}}, std::nullopt}};
    rave_args.m_in_channels = {1};
    rave_args.m_out_channels = {1};
    rave_args.m_in_sizes = {2048};
    rave_args.m_out_sizes = {2048};
    rave_args.m_latencies = {2048};
    rave_args.m_max_inference_time = 42.66F;
    rave_args.m_warm_up = 5;
    rave_args.m_exclusive = true;
    rave_args.m_processors = processors;

    Arguments encoder_args = rave_args;
    encoder_args.m_rows = {{v2::LIBTORCH, rave, "encode"}};
    encoder_args.m_shapes = {{{{1, 1, 2048}}, {{1, 4, 1}}, std::nullopt}};
    encoder_args.m_out_channels = {4};
    encoder_args.m_in_sizes = {};
    encoder_args.m_out_sizes = {};
    encoder_args.m_latencies = {};

    Arguments decoder_args = rave_args;
    decoder_args.m_rows = {{v2::LIBTORCH, rave, "decode"}};
    decoder_args.m_shapes = {{{{1, 4, 1}}, {{1, 1, 2048}}, std::nullopt}};
    decoder_args.m_in_channels = {4};
    decoder_args.m_in_sizes = {1};

    return {{.m_name = "gain",
             .m_text = anira_test::gain_v2_document(),
             .m_args = gain_args,
             .m_threads = 1U},
            {.m_name = "rave",
             .m_text = anira_test::rave_funk_drum_v2_document(),
             .m_args = rave_args,
             .m_threads = 1U},
            {.m_name = "encoder",
             .m_text = anira_test::rave_funk_drum_encoder_v2_document(),
             .m_args = encoder_args,
             .m_threads = std::nullopt},
            {.m_name = "decoder",
             .m_text = anira_test::rave_funk_drum_decoder_v2_document(),
             .m_args = decoder_args,
             .m_threads = std::nullopt}};
}

}  // namespace

// The four version-2 documents through the istream constructor: the context's thread count where
// the document sets it, and every getter of the configuration against what the document spells.
TEST(AbiCompatConfig, TheLoaderReadsTheDocuments) {
    for (const Document& document : v2_documents()) {
        const std::string& text = document.m_text;
        SCOPED_TRACE(document.m_name);
        std::istringstream stream(text);
        v2::JsonConfigLoader loader(stream);
        const std::unique_ptr<v2::ContextConfig> context = loader.get_context_config();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->m_num_threads,
                  document.m_threads.value_or(v2::ContextConfig::k_threads_auto));
        EXPECT_EQ(loader.get_context_config(), nullptr) << "once, as in 2.x";
        // Every entry, in this build or not: 2.x dropped the others, the shim keeps them.
        const std::unique_ptr<v2::InferenceConfig> config = loader.get_inference_config();
        ASSERT_NE(config, nullptr);
        EXPECT_EQ(loader.get_inference_config(), nullptr) << "once, as in 2.x";
        expect_getters_of(document.m_args, *config);
    }
}

// The path constructor: a relative model_path resolves against the document's directory (the
// 3.x rule), and every entry of the document is kept, present in this build or not.
TEST(AbiCompatConfig, TheLoaderReadsAFile) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "anira_test_compat_loader";
    std::filesystem::create_directories(dir);
    const std::filesystem::path file = dir / "gain.json";
    {
        std::ofstream out(file);
        out << R"({ "context_config": { "num_threads": 2, "wait_strategy": "blocking",
                  "log": { "level": "debug", "drain": "manual", "queue_capacity": 1024,
                           "drain_interval_ms": 7 } },
  "inference_config": {
    "model_data": [ { "model_path": "models/gain.onnx", "inference_backend": "ONNX" },
                    { "model_path": "models/gain.pte", "inference_backend": "EXECUTORCH",
                      "model_function": "forward" } ],
    "tensor_shape": [ { "input_shape": [1, 1, 512], "output_shape": [1, 1, 512] } ],
    "max_inference_time": 2.5 } })";
    }
    v2::JsonConfigLoader loader(file.string());
    const std::unique_ptr<v2::ContextConfig> context = loader.get_context_config();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(context->m_num_threads, 2U);
    EXPECT_EQ(context->m_wait_strategy, v2::WaitStrategy::Blocking);
    EXPECT_EQ(context->m_log.m_level, v2::LogLevel::Debug);
    EXPECT_EQ(context->m_log.m_drain, v2::LogDrain::Manual);
    EXPECT_EQ(context->m_log.m_queue_capacity, 1024U);
    EXPECT_EQ(context->m_log.m_drain_interval_ms, 7U);
    const std::unique_ptr<v2::InferenceConfig> config = loader.get_inference_config();
    ASSERT_NE(config, nullptr);
    EXPECT_EQ(config->get_model_path(v2::ONNX),
              (dir / "models/gain.onnx").lexically_normal().generic_string());
    EXPECT_EQ(config->get_model_function(v2::EXECUTORCH), "forward");
    EXPECT_FLOAT_EQ(config->m_max_inference_time, 2.5F);
    EXPECT_EQ(config->get_preprocess_input_size(), (std::vector<size_t>{512}));
    std::filesystem::remove_all(dir);
}

// No leniency: what the 2.x loader logged and answered with nullptr is an anira::Error, from
// the constructor; a document with a context_config alone has no InferenceConfig to give.
TEST(AbiCompatConfig, TheLoaderRefuses) {
    EXPECT_EQ(status_of([] { const v2::JsonConfigLoader loader("/no/such/anira/config.json"); }),
              ANIRA_ERROR_NO_SUCH_FILE);
    const auto from_text = [](const std::string& text) {
        return status_of([&text] {
            std::istringstream stream(text);
            const v2::JsonConfigLoader loader(stream);
        });
    };
    EXPECT_EQ(from_text("{ \"inference_config\": "), ANIRA_ERROR_JSON);
    EXPECT_EQ(from_text(anira_test::k_model_v3), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(from_text(anira_test::k_context_v3), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(from_text(R"({ "inference_config": { "model_data": [],
        "tensor_shape": [ { "input_shape": [1, 512], "output_shape": [1, 512] } ],
        "max_inference_time": 5.0, "warm_up": "five" } })"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(from_text(R"({ "context_config": { "num_threads": "two" } })"), ANIRA_ERROR_JSON);

    std::istringstream context_only(R"({ "context_config": { "num_threads": 3 } })");
    v2::JsonConfigLoader loader(context_only);
    const std::unique_ptr<v2::ContextConfig> context = loader.get_context_config();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(context->m_num_threads, 3U);
    EXPECT_EQ(status_of([&loader] { static_cast<void>(loader.get_inference_config()); }),
              ANIRA_ERROR_CONFIG);
}

// ---- the runtime half: the pass-through and the processor (suite AbiCompat)
// ----------------------

namespace {

/// A C handler created from a C++ Pipeline, destroyed with the object.
struct PipelineHandler {
    PipelineHandler(const anira_test::Context& context, const anira::Pipeline& pipeline) {
        m_status = anira_handler_create(context.m_context, pipeline.native(), &m_handler, &m_err);
    }
    ~PipelineHandler() { anira_handler_destroy(m_handler); }
    PipelineHandler(const PipelineHandler&) = delete;
    PipelineHandler& operator=(const PipelineHandler&) = delete;
    PipelineHandler(PipelineHandler&&) = delete;
    PipelineHandler& operator=(PipelineHandler&&) = delete;

    anira_status prepare(const anira::ContractHandle& contract) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), &m_err);
    }

    anira_handler* m_handler = nullptr;
    anira_status m_status = ANIRA_OK;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// The legacy contract of a shim configuration with fixed host blocks of `block` samples.
anira::ContractHandle contract_of(const v2::InferenceConfig& config, uint32_t block) {
    anira::Hard hard = config.hard();
    hard.host_block_min = block;
    hard.host_block_max = block;
    hard.host_rate = anira_test::k_rate;
    return anira::ContractHandle(hard);
}

/// The plan rows of a prepared handler.
std::vector<anira_plan_info> plans_of(const anira_handler* handler) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    EXPECT_NE(report, nullptr);
    uint32_t count = anira_plan_report_num_plans(report);
    std::vector<anira_plan_info> rows(count);
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    return rows;
}

/// The backend a plan row runs on, as the processor context hands it to a processor.
v2::InferenceBackend backend_of(const anira_plan_info& info) {
    return v2::to_backend(anira::EngineRef{
        .kind = static_cast<anira_engine>(info.engine),
        .id = info.engine_id != nullptr ? std::string_view(info.engine_id) : std::string_view()});
}

/// The pass-through's three outputs against its two inputs: a copy, a pair of other sizes, an
/// output without an input.
constexpr size_t k_stream = 512;
constexpr size_t k_small_in = 2;
constexpr size_t k_small_out = 4;

}  // namespace

// The pass-through is 2.x's BackendBase::process: output i a copy of input i of the same size,
// zeros for a pair of other sizes and for an output beyond the inputs. Once on the kernel (the
// engine's three levels over host tensors), once through a C handler built on an
// anira::Pipeline with the LegacyProcessor: the stream behind the latency, bit for bit.
TEST(AbiCompat, ThePassthroughEngineCopiesEachInputOfItsIndex) {
    const std::shared_ptr<v2::PassthroughEngine> engine = std::make_shared<v2::PassthroughEngine>();
    EXPECT_EQ(engine->id(), v2::k_custom_engine_id);
    EXPECT_EQ(engine->flags(), ANIRA_ENGINE_FLAG_REALTIME_SAFE | ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL);
    EXPECT_TRUE(engine->providers().empty()) << "the CPU path alone";

    // The kernel: 64 and 16 elements in, 64, 32 and 64 out.
    {
        std::vector<float> in0 = anira_test::ramp(1, 64);
        std::vector<float> in1(16, 0.25F);
        std::vector<float> out0(64, 7.F);
        std::vector<float> out1(32, 7.F);
        std::vector<float> out2(64, 7.F);
        const std::array<int64_t, 2> wide{1, 64};
        const std::array<int64_t, 2> narrow{1, 16};
        const std::array<int64_t, 2> middle{1, 32};
        const std::array<anira::Tensor, 2> inputs{
            anira::Tensor::from_host(in0.data(), ANIRA_DTYPE_F32, wide),
            anira::Tensor::from_host(in1.data(), ANIRA_DTYPE_F32, narrow)};
        std::array<anira::Tensor, 3> outputs{
            anira::Tensor::from_host(out0.data(), ANIRA_DTYPE_F32, wide),
            anira::Tensor::from_host(out1.data(), ANIRA_DTYPE_F32, middle),
            anira::Tensor::from_host(out2.data(), ANIRA_DTYPE_F32, wide)};
        const anira_engine_load_info load_info{};
        const anira_prepare_info prepare_info{};
        const std::unique_ptr<anira::Engine::Loaded> loaded =
            engine->load(anira::EngineLoadInfo(&load_info));
        ASSERT_NE(loaded, nullptr);
        const std::unique_ptr<anira::Engine::Prepared> prepared =
            loaded->prepare(anira::PrepareInfo(&prepare_info));
        ASSERT_NE(prepared, nullptr);
        anira_engine_ctx record{};
        record.num_inputs = static_cast<uint32_t>(inputs.size());
        record.num_outputs = static_cast<uint32_t>(outputs.size());
        record.inputs = inputs.data();
        record.outputs = outputs.data();
        anira::EngineContext context(&record);
        EXPECT_EQ(prepared->process(context), ANIRA_OK);

        anira_test::expect_same_block(out0, in0, 0);
        anira_test::expect_all(out1, 0.F, "a pair of other sizes");
        anira_test::expect_all(out2, 0.F, "an output without an input");
    }

    // Through the handlers: a stream and a Static pair of other sizes in, a stream, a Static
    // output and a stream without an input out.
    const anira_test::Context context;
    v2::InferenceConfig config(
        {v2::ModelData("placeholder", v2::CUSTOM)},
        {v2::TensorShape({{1, 1, k_stream}, {1, k_small_in}},
                         {{1, 1, k_stream}, {1, k_small_out}, {1, 1, k_stream}})},
        v2::ProcessingSpec({1, 1}, {1, 1, 1}, {k_stream, 0}, {k_stream, 0, k_stream}),
        5.F,
        0,
        false,
        0.F,
        2);
    v2::PrePostProcessor pp(config);
    // Every phase and reset, and the 2.x promise: pre_process, post_process and reset run on
    // the audio thread, real-time; the hooks promise nothing.
    const auto legacy = std::make_shared<v2::LegacyProcessor>(pp);
    EXPECT_EQ(legacy->phases(), anira::Processor::k_all_phases);
    EXPECT_EQ(legacy->realtime_phases(),
              anira::Processor::k_pre_process | anira::Processor::k_post_process |
                  anira::Processor::k_reset);
    anira::Pipeline pipeline;
    pipeline.add_engine(engine);
    pipeline.add_inference(config.model_config());
    pipeline.add_processor(legacy);
    PipelineHandler handler(context, pipeline);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(contract_of(config, k_stream)), ANIRA_OK) << handler.m_err.message;
    const std::vector<anira_plan_info> plans = plans_of(handler.m_handler);
    ASSERT_EQ(plans.size(), 1U);
    EXPECT_EQ(plans[0].engine, ANIRA_ENGINE_CUSTOM);
    EXPECT_STREQ(plans[0].engine_id, v2::k_custom_engine_id);
    EXPECT_EQ(plans[0].provider, ANIRA_PROVIDER_CPU);
    EXPECT_EQ(plans[0].engine_flags,
              ANIRA_ENGINE_FLAG_REALTIME_SAFE | ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL);
    anira_test::FloatFace face(handler.m_handler);

    anira_test::DelayLine line(anira_handler_get_latency(handler.m_handler, 0));
    bool delivered_signal = false;
    for (size_t k = 1; k <= 12; ++k) {
        const std::vector<float> in = anira_test::ramp(k, k_stream);
        for (size_t j = 0; j < k_small_in; ++j) { pp.set_input(static_cast<float>(k + j), 1, j); }
        std::vector<float> c0(k_stream, -1.F);
        std::vector<float> c2(k_stream, -1.F);
        const std::array<const float*, 1> c_in_ch{in.data()};
        const std::array<const float* const*, 2> c_in{c_in_ch.data(), nullptr};
        const std::array<size_t, 2> num_in{k_stream, 0};
        const std::array<float*, 1> c_out0{c0.data()};
        const std::array<float*, 1> c_out2{c2.data()};
        const std::array<float* const*, 3> c_out{c_out0.data(), nullptr, c_out2.data()};
        const std::array<size_t, 3> num_out{k_stream, 0, k_stream};
        std::array<size_t, 3> delivered{};
        const size_t prev = anira_test::available(handler.m_handler);
        ASSERT_EQ(face.process_multi(c_in.data(),
                                     num_in.data(),
                                     c_out.data(),
                                     num_out.data(),
                                     delivered.data()),
                  ANIRA_OK);
        anira_test::wait_for_block(handler.m_handler, prev);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());

        EXPECT_EQ(delivered[0], k_stream) << "block " << k;
        anira_test::expect_same_block(c0, line.next(in), k);
        anira_test::expect_all(c2, 0.F, "an output without an input");
        for (size_t j = 0; j < k_small_out; ++j) {
            EXPECT_EQ(pp.get_output(1, j), 0.F) << "a pair of other sizes, block " << k;
        }
        delivered_signal = delivered_signal || c0.back() != 0.F;
    }
    EXPECT_TRUE(delivered_signal) << "the stream came through within twelve blocks";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
}

namespace {

/// A 2.x processor that records the backend each of the four phases was called with.
class RecordingProcessor : public v2::PrePostProcessor {
public:
    explicit RecordingProcessor(v2::InferenceConfig& config) : v2::PrePostProcessor(config) {
        forget();
    }

    void pre_process(std::vector<v2::RingBuffer>& input,
                     std::vector<v2::BufferF>& output,
                     v2::InferenceBackend backend) override {
        m_pre.store(static_cast<int>(backend));
        v2::PrePostProcessor::pre_process(input, output, backend);
    }
    void post_process(std::vector<v2::BufferF>& input,
                      std::vector<v2::RingBuffer>& output,
                      v2::InferenceBackend backend) override {
        m_post.store(static_cast<int>(backend));
        v2::PrePostProcessor::post_process(input, output, backend);
    }
    void before_inference(std::vector<v2::BufferF>& /*input*/,
                          v2::InferenceBackend backend) override {
        m_before.store(static_cast<int>(backend));
    }
    void after_inference(std::vector<v2::BufferF>& /*output*/,
                         v2::InferenceBackend backend) override {
        m_after.store(static_cast<int>(backend));
    }

    void forget() {
        m_pre.store(-1);
        m_post.store(-1);
        m_before.store(-1);
        m_after.store(-1);
    }

    std::atomic<int> m_pre{-1};
    std::atomic<int> m_post{-1};
    std::atomic<int> m_before{-1};
    std::atomic<int> m_after{-1};
};

}  // namespace

// The processor sees the backend of the chunk's plan in all four phases: CUSTOM on the custom
// plan (the processor saw ANIRA_ENGINE_CUSTOM with anira.v2.custom), the engine's backend on a
// built-in plan. Every plan of the default candidate set is on the CPU path.
TEST(AbiCompat, TheProcessorReceivesTheBackendOfThePlan) {
    const std::string stem =
        model_path("model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono");
    std::vector<v2::ModelData> rows;
    for (const anira_engine engine : anira_test::oracle_engines()) {
        const v2::InferenceBackend backend =
            v2::to_backend(anira::EngineRef{.kind = engine, .id = {}});
        const char* extension = backend == v2::ONNX         ? ".onnx"
                                : backend == v2::LIBTORCH   ? ".pt"
                                : backend == v2::EXECUTORCH ? ".pte"
                                                            : ".tflite";
        rows.emplace_back(stem + extension, backend);
    }
    rows.emplace_back("placeholder", v2::CUSTOM);
    v2::InferenceConfig config(
        rows,
        {v2::TensorShape({{1, 1, 512}, {1, 1, 1}}, {{1, 1, 512}, {1}}, v2::TFLITE),
         v2::TensorShape({{1, 1, 512}, {1}}, {{1, 1, 512}, {1}})},
        v2::ProcessingSpec({1, 1}, {1, 1}, {512, 0}, {512, 0}),
        5.F,
        0,
        false,
        0.F,
        2);
    RecordingProcessor pp(config);
    pp.set_input(1.F, 1, 0);
    anira::Pipeline pipeline;
    pipeline.add_engine(std::make_shared<v2::PassthroughEngine>());
    pipeline.add_inference(config.model_config());
    pipeline.add_processor(std::make_shared<v2::LegacyProcessor>(pp));
    const anira_test::Context context;
    PipelineHandler handler(context, pipeline);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(contract_of(config, 512)), ANIRA_OK) << handler.m_err.message;
    const std::vector<anira_plan_info> plans = plans_of(handler.m_handler);
    ASSERT_EQ(plans.size(), rows.size()) << "one plan per entry";
    anira_test::FloatFace face(handler.m_handler);

    bool custom_seen = false;
    for (uint32_t plan = 0; plan < plans.size(); ++plan) {
        SCOPED_TRACE(plan);
        EXPECT_EQ(plans[plan].provider, ANIRA_PROVIDER_CPU);
        const v2::InferenceBackend expected = backend_of(plans[plan]);
        custom_seen = custom_seen || expected == v2::CUSTOM;
        ASSERT_EQ(anira_handler_set_plan(handler.m_handler, plan), ANIRA_OK);
        // The chunks in flight when the plan switched ran on the previous plan: drive until the
        // switch is through, then record from a clean slate.
        for (size_t pass = 0; pass < 2; ++pass) {
            if (pass == 1) { pp.forget(); }
            for (size_t k = 0; k < 4; ++k) {
                std::vector<float> block = anira_test::ramp(k, 512);
                const std::array<float*, 1> channels{block.data()};
                size_t delivered = 0;
                const size_t prev = anira_test::available(handler.m_handler);
                ASSERT_EQ(face.process_inplace(channels.data(), 512, 0, &delivered), ANIRA_OK);
                anira_test::wait_for_block(handler.m_handler, prev);
                ASSERT_FALSE(::testing::Test::HasFatalFailure());
            }
        }
        EXPECT_EQ(pp.m_pre.load(), static_cast<int>(expected));
        EXPECT_EQ(pp.m_before.load(), static_cast<int>(expected));
        EXPECT_EQ(pp.m_after.load(), static_cast<int>(expected));
        EXPECT_EQ(pp.m_post.load(), static_cast<int>(expected));
    }
    EXPECT_TRUE(custom_seen);
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
}

namespace {

/// A 2.x processor whose post_process throws on demand: an anira::Error, or anything else.
class ThrowingProcessor : public v2::PrePostProcessor {
public:
    explicit ThrowingProcessor(v2::InferenceConfig& config) : v2::PrePostProcessor(config) {}

    void post_process(std::vector<v2::BufferF>& input,
                      std::vector<v2::RingBuffer>& output,
                      v2::InferenceBackend backend) override {
        if (m_throw_error.load()) { throw anira::Error(ANIRA_ERROR_CONFIG, "post_process"); }
        if (m_throw_other.load()) { throw std::runtime_error("post_process"); }
        v2::PrePostProcessor::post_process(input, output, backend);
    }

    std::atomic<bool> m_throw_error{false};
    std::atomic<bool> m_throw_other{false};
};

}  // namespace

// A throw never crosses the C boundary: the processor's trampoline turns an anira::Error into its
// status and anything else into ANIRA_ERROR_ENGINE, which fails the chunk (zeros at its stream
// position) and lands in anira_handler_rt_error; the handler keeps running (in 2.x the throw
// reached the host).
TEST(AbiCompat, AThrowingProcessorFailsItsChunk) {
    v2::InferenceConfig config({v2::ModelData("placeholder", v2::CUSTOM)},
                               {v2::TensorShape({{1, 1, k_stream}}, {{1, 1, k_stream}})},
                               5.F,
                               0,
                               false,
                               0.F,
                               2);
    ThrowingProcessor pp(config);
    anira::Pipeline pipeline;
    pipeline.add_engine(std::make_shared<v2::PassthroughEngine>());
    pipeline.add_inference(config.model_config());
    pipeline.add_processor(std::make_shared<v2::LegacyProcessor>(pp));
    const anira_test::Context context;
    PipelineHandler handler(context, pipeline);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(contract_of(config, k_stream)), ANIRA_OK) << handler.m_err.message;
    anira_test::FloatFace face(handler.m_handler);
    const auto run_blocks = [&](size_t count) {
        for (size_t k = 0; k < count; ++k) {
            std::vector<float> block = anira_test::ramp(k, k_stream);
            const std::array<float*, 1> channels{block.data()};
            size_t delivered = 0;
            const size_t prev = anira_test::available(handler.m_handler);
            EXPECT_EQ(face.process_inplace(channels.data(), k_stream, 0, &delivered), ANIRA_OK);
            anira_test::wait_for_block(handler.m_handler, prev);
        }
    };
    run_blocks(4);
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);

    // A throw allocates its exception, which RealtimeSanitizer reports inside the nonblocking
    // call that runs the processor (anira_handler_get_available_samples collects, and so runs
    // post_process, on this thread): the throw is the case under test, so the blocks that
    // throw run with RealtimeSanitizer off on this thread, and the ones before stay checked.
    pp.m_throw_other.store(true);
    {
        const anira_test::RtsanDisabled throwing;
        run_blocks(4);
    }
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_ENGINE);
    pp.m_throw_other.store(false);

    anira_handler_reset(handler.m_handler);
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK) << "reset clears it";
    pp.m_throw_error.store(true);
    {
        const anira_test::RtsanDisabled throwing;
        run_blocks(4);
    }
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_CONFIG);
    pp.m_throw_error.store(false);
}

// ---- the handler on the closed forms of its streams (suite AbiCompat) -------------------------

namespace {

/// The shim's context: what anira_test::Context sets, so the users of the one core reconcile
/// without a mismatch.
v2::ContextConfig shim_context_config(unsigned threads = 2) {
    v2::ContextConfig config(threads, v2::WaitStrategy::SpinBackoff, v2::LogLevel::Error);
    config.m_log.m_drain = v2::LogDrain::Manual;
    return config;
}

/// Waits until the output ring of slot 0 holds `expected` samples; fails after k_wait_s.
void wait_ring(const v2::InferenceHandler& handler, size_t expected) {
    const auto start = std::chrono::steady_clock::now();
    while (handler.get_available_samples(0) != expected) {
        if (std::chrono::steady_clock::now() > start + std::chrono::seconds(anira_test::k_wait_s)) {
            FAIL() << "timeout while waiting for " << expected << " available samples (have "
                   << handler.get_available_samples(0) << ")";
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
}

/// Polls a condition for up to four seconds.
bool eventually(const std::function<bool()>& condition) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    while (std::chrono::steady_clock::now() < deadline) {
        if (condition()) { return true; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return condition();
}

/// The call form a handler is driven through.
enum class Form { InPlace, Separate, Multi, PushPop, PushPopMulti };

constexpr std::array<Form, 5> k_forms{Form::InPlace,
                                      Form::Separate,
                                      Form::Multi,
                                      Form::PushPop,
                                      Form::PushPopMulti};

/// One block of a gain-shaped handler (a stream and a Static value in, a stream and a Static
/// value out) through `form`, waited for: `out` receives the stream, `static_out` the Static
/// output of the multi forms (untouched by the others). Returns the delivered count of slot 0.
size_t run_gain_block(v2::InferenceHandler& handler,
                      Form form,
                      size_t k,
                      float gain,
                      std::vector<float>& out,
                      float& static_out) {
    const size_t block = anira_test::k_block;
    const std::vector<float> in = anira_test::ramp(k, block);
    out.assign(block, -1.F);
    const size_t prev = handler.get_available_samples(0);
    const std::array<const float*, 1> in_ch{in.data()};
    const std::array<float*, 1> out_ch{out.data()};
    const std::array<const float*, 1> gain_ch{&gain};
    const std::array<float*, 1> static_ch{&static_out};
    const std::array<const float* const*, 2> ins{in_ch.data(), gain_ch.data()};
    const std::array<float* const*, 2> outs{out_ch.data(), static_ch.data()};
    std::array<size_t, 2> num_in{block, 1};
    std::array<size_t, 2> num_out{block, 1};
    size_t delivered = 0;
    switch (form) {
        case Form::InPlace: {
            out = in;
            const std::array<float*, 1> io{out.data()};
            delivered = handler.process(io.data(), block);
            wait_ring(handler, prev);
            break;
        }
        case Form::Separate:
            delivered = handler.process(in_ch.data(), block, out_ch.data(), block);
            wait_ring(handler, prev);
            break;
        case Form::Multi:
            delivered = handler.process(ins.data(), num_in.data(), outs.data(), num_out.data())[0];
            wait_ring(handler, prev);
            break;
        case Form::PushPop:
            handler.push_data(in_ch.data(), block);
            wait_ring(handler, prev + block);
            delivered = handler.pop_data(out_ch.data(), block);
            break;
        case Form::PushPopMulti:
            handler.push_data(ins.data(), num_in.data());
            wait_ring(handler, prev + block);
            delivered = handler.pop_data(outs.data(), num_out.data())[0];
            break;
    }
    return delivered;
}

/// The Static output of one gain-shaped block. The value a multi call hands back is what that
/// call had collected: the previous inference's, or its own when it completed within the call,
/// which depends on timing. So the call's value must be one of the two; the test compares the
/// value the processor holds once run_gain_block has waited for the block's own inference (the
/// settled value). `previous` is the settled value before the block and becomes the one after
/// it.
void expect_static(const v2::PrePostProcessor& pp, float call, float& previous, size_t k) {
    const float before = previous;
    const float settled = pp.get_output(1, 0);
    previous = settled;
    // A form without a Static element (in-place, separate, the push/pop pair) leaves the call
    // value as the caller set it: nothing to check beyond the settled value.
    constexpr float k_untouched = -1.F;
    if (call == k_untouched) { return; }
    EXPECT_TRUE(call == before || call == settled)
        << "block " << k << ": the call answered " << call << ", neither the previous " << before
        << " nor the settled " << settled;
}

/// The gain rows: every engine of oracle_engines() (LiteRT is left out: its gain export lists
/// the outputs in another order, which a configuration without tensor names binds wrongly) and
/// the CUSTOM row.
Arguments oracle_gain_arguments() {
    Arguments args = gain_arguments();
    std::erase_if(args.m_rows, [](const Row& row) { return row.m_backend == v2::LITERT; });
    std::erase_if(args.m_shapes, [](const Shapes& row) { return row.m_backend == v2::LITERT; });
    args.m_warm_up = 0;
    return args;
}

/// The gain shape with the CUSTOM row alone.
Arguments gain_custom_arguments(float blocking_ratio = 0.F) {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 1, 512}, {1}}, {{1, 1, 512}, {1}}}};
    args.m_in_channels = {1, 1};
    args.m_out_channels = {1, 1};
    args.m_in_sizes = {512, 0};
    args.m_out_sizes = {512, 0};
    args.m_blocking_ratio = blocking_ratio;
    return args;
}

/// One stream in, two out (test_InferenceHandlerApi's two-output model), with the given
/// internal latency per output.
Arguments two_output_arguments(size_t latency = 0) {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 1, 512}}, {{1, 1, 512}, {1, 1, 512}}}};
    args.m_in_channels = {1};
    args.m_out_channels = {1, 1};
    args.m_in_sizes = {512};
    args.m_out_sizes = {512, 512};
    args.m_latencies = {latency, latency};
    args.m_max_inference_time = 10.F;
    return args;
}

/// A generator: four Static parameters in, a 2048-sample stream out.
Arguments generator_arguments() {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 4}}, {{1, 2048}}}};
    args.m_in_channels = {1};
    args.m_out_channels = {1};
    args.m_in_sizes = {0};
    args.m_out_sizes = {2048};
    args.m_max_inference_time = 10.F;
    return args;
}

/// An analyser: a 2048-sample stream and a Static parameter in, a Static scalar out.
Arguments analyser_arguments() {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 2048}, {1, 1}}, {{1, 1}}}};
    args.m_in_channels = {1, 1};
    args.m_out_channels = {1};
    args.m_in_sizes = {2048, 0};
    args.m_out_sizes = {0};
    args.m_max_inference_time = 10.F;
    return args;
}

// ---- kernels: the arithmetic of a custom engine ---------------------------------------------

/// The model ends of one inference as float pointers.
struct Io {
    static constexpr size_t k_max = 4;
    std::array<const float*, k_max> m_in{};
    std::array<size_t, k_max> m_in_size{};
    std::array<float*, k_max> m_out{};
    std::array<size_t, k_max> m_out_size{};
    size_t m_num_in = 0;
    size_t m_num_out = 0;
};

Io io_of(const anira::EngineContext& ctx) noexcept {
    Io io;
    io.m_num_in = std::min(ctx.inputs().size(), Io::k_max);
    io.m_num_out = std::min(ctx.outputs().size(), Io::k_max);
    for (size_t i = 0; i < io.m_num_in; ++i) {
        io.m_in[i] = ctx.inputs()[i].data_f32();
        io.m_in_size[i] = ctx.inputs()[i].num_elements();
    }
    for (size_t i = 0; i < io.m_num_out; ++i) {
        io.m_out[i] = ctx.outputs()[i].data_f32();
        io.m_out_size[i] = ctx.outputs()[i].num_elements();
    }
    return io;
}

/// The gain model's arithmetic: the stream times the Static gain, the gain mirrored.
struct GainKernel {
    void operator()(const Io& io) const noexcept {
        const float gain = io.m_in[1][0];
        for (size_t i = 0; i < io.m_out_size[0]; ++i) { io.m_out[0][i] = io.m_in[0][i] * gain; }
        io.m_out[1][0] = gain;
    }
};

/// GainKernel behind a gate: the inference waits while the gate is closed.
struct GateKernel {
    std::atomic<bool>* m_open = nullptr;
    void operator()(const Io& io) const noexcept {
        while (!m_open->load()) { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
        GainKernel{}(io);
    }
};

/// The generator: every output sample the value of parameter 0.
struct ParamFillKernel {
    void operator()(const Io& io) const noexcept {
        for (size_t i = 0; i < io.m_out_size[0]; ++i) { io.m_out[0][i] = io.m_in[0][0]; }
    }
};

/// The analyser: the mean of the window plus the parameter.
struct MeanPlusParamKernel {
    void operator()(const Io& io) const noexcept {
        double sum = 0.0;
        for (size_t i = 0; i < io.m_in_size[0]; ++i) { sum += static_cast<double>(io.m_in[0][i]); }
        const float mean = io.m_in_size[0] > 0
                               ? static_cast<float>(sum / static_cast<double>(io.m_in_size[0]))
                               : 0.F;
        io.m_out[0][0] = mean + io.m_in[1][0];
    }
};

/// An anira::Engine under anira.v2.custom over a kernel, counting its levels.
template <class Kernel>
class KernelEngine : public anira::Engine {
public:
    explicit KernelEngine(Kernel kernel = {})
        : anira::Engine(v2::k_custom_engine_id), m_kernel(kernel) {}

    std::span<const char* const> providers() const noexcept override { return m_providers; }
    std::uint64_t query(const anira::InitInfo& /*info*/) const override { return m_query; }
    void init(const anira::InitInfo& /*info*/) override { m_inits.fetch_add(1); }
    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& /*info*/) override {
        m_loads.fetch_add(1);
        return std::make_unique<Loaded>(*this);
    }
    void release() noexcept override { m_releases.fetch_add(1); }

    Kernel m_kernel;
    std::vector<const char*> m_providers;
    std::uint64_t m_query = ~std::uint64_t{0};
    std::atomic<int> m_inits{0};
    std::atomic<int> m_loads{0};
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_releases{0};
    std::atomic<int> m_calls{0};

private:
    class Prepared : public anira::Engine::Prepared {
    public:
        explicit Prepared(KernelEngine& owner) : m_owner(owner) {}
        anira_status process(anira::EngineContext& ctx) noexcept override {
            m_owner.m_kernel(io_of(ctx));
            m_owner.m_calls.fetch_add(1);
            return ANIRA_OK;
        }

    private:
        KernelEngine& m_owner;
    };
    class Loaded : public anira::Engine::Loaded {
    public:
        explicit Loaded(KernelEngine& owner) : m_owner(owner) {}
        std::unique_ptr<anira::Engine::Prepared> prepare(
            const anira::PrepareInfo& /*info*/) override {
            m_owner.m_prepares.fetch_add(1);
            return std::make_unique<Prepared>(m_owner);
        }

    private:
        KernelEngine& m_owner;
    };
};

/// A shim handler over the arguments: the CUSTOM row on the default pass-through (the
/// PassthroughEngine), the built-in rows on their engines.
struct Shim {
    explicit Shim(const Arguments& args)
        : m_config(make_shim(args))
        , m_pp(m_config)
        , m_handler(m_pp, m_config, shim_context_config()) {}

    void prepare(const v2::HostConfig& host) { m_handler.prepare(host); }
    void prepare(size_t block = anira_test::k_block) {
        prepare(v2::HostConfig(static_cast<float>(block), static_cast<float>(anira_test::k_rate)));
    }
    void set_gain(float gain) { m_pp.set_input(gain, 1, 0); }

    v2::InferenceConfig m_config;
    v2::PrePostProcessor m_pp;
    v2::InferenceHandler m_handler;
};

/// The same over a kernel: the CUSTOM row on a KernelEngine.
template <class Kernel>
struct KernelShim {
    KernelShim(const Arguments& args, Kernel kernel)
        : m_config(make_shim(args))
        , m_pp(m_config)
        , m_engine(kernel)
        , m_handler(m_pp, m_config, m_engine, shim_context_config()) {}

    void prepare(size_t block = anira_test::k_block) {
        m_handler.prepare(
            v2::HostConfig(static_cast<float>(block), static_cast<float>(anira_test::k_rate)));
    }

    v2::InferenceConfig m_config;
    v2::PrePostProcessor m_pp;
    KernelEngine<Kernel> m_engine;
    v2::InferenceHandler m_handler;
};

/// The backends the gain plans run on: the oracle engines and CUSTOM.
std::vector<v2::InferenceBackend> gain_backends() {
    std::vector<v2::InferenceBackend> out;
    for (const anira_engine engine : anira_test::oracle_engines()) {
        out.push_back(v2::to_backend(anira::EngineRef{.kind = engine, .id = {}}));
    }
    out.push_back(v2::CUSTOM);
    return out;
}

class AbiCompatForm : public ::testing::TestWithParam<Form> {};

}  // namespace

// Case 1: every plan, every form, 20 blocks: the counts and the samples of the closed form.
TEST_P(AbiCompatForm, GainMatchesOnEveryPlan) {
    Shim shim(oracle_gain_arguments());
    shim.prepare();
    shim.set_gain(0.5F);
    size_t k = 1;
    float previous_static = shim.m_pp.get_output(1, 0);
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    for (const v2::InferenceBackend backend : gain_backends()) {
        SCOPED_TRACE(static_cast<uint32_t>(backend));
        shim.m_handler.set_inference_backend(backend);
        EXPECT_EQ(shim.m_handler.get_inference_backend(), backend);
        // The custom plan's pass-through copies the stream and the gain; the gain model's
        // engines multiply by the gain and answer the peak of the window.
        const bool pass_through = backend == v2::CUSTOM;
        for (size_t i = 0; i < 20; ++i, ++k) {
            std::vector<float> c;
            float c_static = -1.F;
            const size_t n_c = run_gain_block(shim.m_handler, GetParam(), k, 0.5F, c, c_static);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            EXPECT_EQ(n_c, anira_test::k_block) << "block " << k;
            expect_static(shim.m_pp, c_static, previous_static, k);
            const std::vector<float> in = anira_test::ramp(k);
            anira_test::expect_same_block(c, line.next(in, pass_through ? 1.F : 0.5F), k);
            EXPECT_EQ(previous_static, pass_through ? 0.5F : anira_test::gain_peak(in, 0.5F))
                << "block " << k << ": the settled Static output";
        }
    }
    EXPECT_EQ(shim.m_handler.rt_error(), ANIRA_OK);
}

INSTANTIATE_TEST_SUITE_P(Forms,
                         AbiCompatForm,
                         ::testing::ValuesIn(k_forms),
                         [](const ::testing::TestParamInfo<Form>& info) {
                             switch (info.param) {
                                 case Form::InPlace: return std::string("InPlace");
                                 case Form::Separate: return std::string("Separate");
                                 case Form::Multi: return std::string("Multi");
                                 case Form::PushPop: return std::string("PushPop");
                                 case Form::PushPopMulti: return std::string("PushPopMulti");
                             }
                             return std::string("Unknown");
                         });

// Case 2: a switch of backend before every block: the backend reads back, and the stream is the
// closed form across the switches.
TEST(AbiCompat, SetInferenceBackendSwitchesThePlan) {
    const Arguments args = oracle_gain_arguments();
    Shim shim(args);
    shim.prepare();
    shim.set_gain(1.F);
    // The 2.x initial rule: the first entry this build runs, else CUSTOM.
    const auto first_built_in = std::ranges::find_if(args.m_rows, [](const Row& row) {
        return row.m_backend != v2::CUSTOM;
    });
    EXPECT_EQ(shim.m_handler.get_inference_backend(),
              first_built_in != args.m_rows.end() ? first_built_in->m_backend : v2::CUSTOM);
    // A gain of 1: every plan answers the stream behind the latency.
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    const std::vector<v2::InferenceBackend> backends = gain_backends();
    for (size_t k = 1; k <= 24; ++k) {
        const v2::InferenceBackend backend = backends[k % backends.size()];
        shim.m_handler.set_inference_backend(backend);
        std::vector<float> c;
        float c_static = -1.F;
        const size_t n_c = run_gain_block(shim.m_handler, Form::InPlace, k, 1.F, c, c_static);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        EXPECT_EQ(n_c, anira_test::k_block);
        EXPECT_EQ(shim.m_handler.get_inference_backend(), backend) << "block " << k;
        anira_test::expect_same_block(c, line.next(anira_test::ramp(k)), k);
    }
}

// Case 5: a custom kernel as an anira::Engine under anira.v2.custom, driven through the multi
// form with the gain changing through the Static count: the stream times the gain of its block,
// the gain as the Static output, one inference per block.
TEST(AbiCompat, ACustomEngineRunsTheKernel) {
    KernelShim<GainKernel> shim(gain_custom_arguments(), GainKernel{});
    shim.prepare();
    EXPECT_EQ(shim.m_handler.get_inference_backend(), v2::CUSTOM);
    // The kernel's Static output is the gain of its inference (expect_static: a fast runner
    // saw a call at the block's own gain, a slow one at the previous block's).
    float previous_static = shim.m_pp.get_output(1, 0);
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    for (size_t k = 1; k <= 20; ++k) {
        const float gain = 0.25F * static_cast<float>(k % 5);
        std::vector<float> c;
        float c_static = -1.F;
        run_gain_block(shim.m_handler, Form::Multi, k, gain, c, c_static);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        expect_static(shim.m_pp, c_static, previous_static, k);
        EXPECT_EQ(previous_static, gain) << "block " << k << ": the kernel's Static output";
        anira_test::expect_same_block(c, line.next(anira_test::ramp(k), gain), k);
    }
    EXPECT_EQ(shim.m_engine.m_calls.load(), 20) << "one inference per block, no warm-up";
}

// Case 6: the Static values travel through the processor's atomics: set with set_input, read
// with get_output after every block.
TEST(AbiCompat, StaticInputsAndOutputsTravelThroughTheProcessor) {
    KernelShim<GainKernel> shim(gain_custom_arguments(), GainKernel{});
    shim.prepare();
    EXPECT_EQ(shim.m_pp.get_output(1, 0), 0.F) << "zero until an inference is collected";
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    for (size_t k = 1; k <= 12; ++k) {
        const auto gain = static_cast<float>(k);
        shim.m_pp.set_input(gain, 1, 0);
        std::vector<float> c;
        float unused = 0.F;
        run_gain_block(shim.m_handler, Form::InPlace, k, gain, c, unused);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        anira_test::expect_same_block(c, line.next(anira_test::ramp(k), gain), k);
        EXPECT_EQ(shim.m_pp.get_output(1, 0), gain) << "block " << k;
    }
}

// Case 7: a starved block (the kernel's gate held closed): the stream count is 0, the Static
// request is zeroed and reports 0, the processor's atomics keep the last collected value.
TEST(AbiCompat, AMissedBlockZeroesTheStaticRequest) {
    std::atomic<bool> open{true};
    KernelShim<GateKernel> shim(gain_custom_arguments(), GateKernel{.m_open = &open});
    struct OpenAtExit {
        std::atomic<bool>& m_open;
        ~OpenAtExit() { m_open.store(true); }
    };
    const OpenAtExit open_at_exit{open};
    shim.prepare();
    for (size_t k = 1; k <= 4; ++k) {
        std::vector<float> out;
        float static_out = -1.F;
        run_gain_block(shim.m_handler, Form::Multi, k, 2.F, out, static_out);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
    const float held = shim.m_pp.get_output(1, 0);
    EXPECT_EQ(held, 2.F);
    open.store(false);
    bool missed = false;
    for (size_t k = 5; k <= 16 && !missed; ++k) {
        const std::vector<float> in = anira_test::ramp(k);
        std::vector<float> out(anira_test::k_block, -1.F);
        const float gain = 3.F;
        float static_out = -1.F;
        const std::array<const float*, 1> in_ch{in.data()};
        const std::array<float*, 1> out_ch{out.data()};
        const std::array<const float*, 1> gain_ch{&gain};
        const std::array<float*, 1> static_ch{&static_out};
        const std::array<const float* const*, 2> ins{in_ch.data(), gain_ch.data()};
        const std::array<float* const*, 2> outs{out_ch.data(), static_ch.data()};
        std::array<size_t, 2> num_in{anira_test::k_block, 1};
        std::array<size_t, 2> num_out{anira_test::k_block, 1};
        shim.m_handler.process(ins.data(), num_in.data(), outs.data(), num_out.data());
        if (num_out[0] == 0) {
            missed = true;
            EXPECT_EQ(num_out[1], 0U) << "a missed block reports 0 for the Static slot";
            EXPECT_EQ(static_out, 0.F) << "the Static request is zeroed";
            EXPECT_EQ(shim.m_pp.get_output(1, 0), held) << "the atomics keep the last value";
        }
    }
    EXPECT_TRUE(missed) << "a closed gate starves a block within twelve";
    open.store(true);
}

// The 2.x blocking ratio is the block rule through the C handler's ordinary entry under the
// contract's driver_ratio (#264; the alpha's shim took the twin with ANIRA_WAIT_CONTRACT): with
// the latency at one block, a process whose block an earlier inference completed returns it
// without waiting for its own inference, which the gate holds (no semaphore wait); the next
// process, whose block that inference is, waits for it up to the ratio's share of its block and
// misses.
TEST(AbiCompat, ABlockingRatioWaitsForTheBlockAlone) {
    std::atomic<bool> open{true};
    Arguments args = gain_custom_arguments(0.5F);
    args.m_max_inference_time = 8.F;  // 0.75 of the 512-sample block: one block of latency
    KernelShim<GateKernel> shim(args, GateKernel{.m_open = &open});
    struct OpenAtExit {
        std::atomic<bool>& m_open;
        ~OpenAtExit() { m_open.store(true); }
    };
    const OpenAtExit open_at_exit{open};
    shim.prepare();
    anira_handler* const h = shim.m_handler.native();
    ASSERT_EQ(anira_handler_get_latency(h, 0), anira_test::k_block) << "the case needs one block";
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(h);
    ASSERT_NE(session, nullptr);
    const auto semaphore_waits = [&session] {
        uint32_t waits = 0;
        for (const auto& chunk : session->m_struct_pool) {
            waits += chunk->m_completion.semaphore().waits();
        }
        return waits;
    };
    const auto block = [&](size_t k, std::vector<float>& out) {
        const std::vector<float> in = anira_test::ramp(k);
        out.assign(anira_test::k_block, -1.F);
        const float gain = 2.F;
        float static_out = -1.F;
        const std::array<const float*, 1> in_ch{in.data()};
        const std::array<float*, 1> out_ch{out.data()};
        const std::array<const float*, 1> gain_ch{&gain};
        const std::array<float*, 1> static_ch{&static_out};
        const std::array<const float* const*, 2> ins{in_ch.data(), gain_ch.data()};
        const std::array<float* const*, 2> outs{out_ch.data(), static_ch.data()};
        std::array<size_t, 2> num_in{anira_test::k_block, 1};
        std::array<size_t, 2> num_out{anira_test::k_block, 1};
        return shim.m_handler.process(ins.data(), num_in.data(), outs.data(), num_out.data())[0];
    };

    std::vector<float> out;
    ASSERT_EQ(block(1, out), anira_test::k_block) << "the priming block";
    const auto settled = [&session] {
        return std::ranges::all_of(session->m_struct_pool, [](const auto& chunk) {
            return chunk->m_free.load() || chunk->m_completion.done();
        });
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!settled()) {
        ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "the inference never completed";
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    open.store(false);
    const uint32_t waits = semaphore_waits();
    EXPECT_EQ(block(2, out), anira_test::k_block);
    std::vector<float> expected = anira_test::ramp(1);
    for (float& sample : expected) { sample *= 2.F; }
    EXPECT_EQ(out, expected) << "the first block's inference, done before the call";
    EXPECT_EQ(semaphore_waits(), waits) << "the call slept on no inference";

    EXPECT_EQ(block(3, out), 0U) << "its block is the held inference: a miss";
    EXPECT_GT(semaphore_waits(), waits) << "it waited for the held inference";
    open.store(true);
}

// Case 8: the samples waiting in the output ring: the latency after prepare, after every
// settled block and after reset.
TEST(AbiCompat, AvailableSamplesAreTheLatencyWhenSettled) {
    Shim shim(gain_custom_arguments());
    shim.prepare();
    shim.set_gain(1.F);
    EXPECT_EQ(shim.m_handler.get_available_samples(0), shim.m_handler.get_latency(0));
    for (size_t k = 1; k <= 6; ++k) {
        std::vector<float> out;
        float unused = 0.F;
        run_gain_block(shim.m_handler, Form::InPlace, k, 1.F, out, unused);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        EXPECT_EQ(shim.m_handler.get_available_samples(0), shim.m_handler.get_latency(0))
            << "block " << k << ": a settled block leaves the latency waiting";
    }
    shim.m_handler.reset();
    EXPECT_EQ(shim.m_handler.get_available_samples(0), shim.m_handler.get_latency(0))
        << "the priming re-seeded";
    EXPECT_EQ(shim.m_handler.get_available_samples(1), 0U) << "a Static output has no ring";
    EXPECT_EQ(shim.m_handler.get_available_samples(9), 0U) << "out of range";
}

// Case 9: the latency figures under blocking ratio 0 and 1: per index and as the vector,
// index-aligned, 0 for the Static output.
TEST(AbiCompat, LatencyFiguresFollowTheClosedForm) {
    for (const float ratio : {0.F, 1.F}) {
        SCOPED_TRACE(ratio);
        Shim shim(gain_custom_arguments(ratio));
        shim.prepare();
        const std::vector<unsigned> c = shim.m_handler.get_latency_vector();
        // The closed form at 512 samples, 48 kHz and a 5 ms budget: one hop without a driver
        // ratio, ratio 1 waits for the inference in the block and needs none.
        EXPECT_EQ(c, (std::vector<unsigned>{ratio == 0.F ? 512U : 0U, 0U}));
        ASSERT_EQ(c.size(), 2U);
        EXPECT_EQ(shim.m_handler.get_latency(0), c[0]);
        EXPECT_EQ(shim.m_handler.get_latency(1), 0U);
        EXPECT_EQ(c[1], 0U);
        EXPECT_EQ(shim.m_handler.get_latency(7), 0U) << "out of range";
    }
}

// Case 10: reset restarts the stream: the latency's silence first again.
TEST(AbiCompat, ResetReSeedsTheStream) {
    Shim shim(gain_custom_arguments());
    shim.prepare();
    shim.set_gain(1.F);
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    for (size_t round = 0; round < 2; ++round) {
        for (size_t k = 1; k <= 5; ++k) {
            std::vector<float> c;
            float unused = 0.F;
            run_gain_block(shim.m_handler, Form::Separate, k, 1.F, c, unused);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            anira_test::expect_same_block(c, line.next(anira_test::ramp(k)), (round * 10) + k);
        }
        shim.m_handler.reset();
        line.reset();
    }
    EXPECT_EQ(shim.m_handler.rt_error(), ANIRA_OK);
}

// Case 11: set_non_realtime makes the generator deterministic: 40 blocks, no wait between them,
// the samples of the closed form.
TEST(AbiCompat, NonRealtimeIsDeterministic) {
    KernelShim<ParamFillKernel> shim(generator_arguments(), ParamFillKernel{});
    shim.prepare();
    shim.m_handler.set_non_realtime(true);
    for (size_t k = 0; k < 40; ++k) {
        const std::array<float, 4> params{1.F + static_cast<float>(k), 0.F, 0.F, 0.F};
        std::vector<float> c(anira_test::k_block, -1.F);
        const std::array<const float*, 1> param_ch{params.data()};
        const std::array<float*, 1> out_ch{c.data()};
        const std::array<const float* const*, 1> ins{param_ch.data()};
        const std::array<float* const*, 1> outs{out_ch.data()};
        std::array<size_t, 1> num_in{4};
        std::array<size_t, 1> num_out{anira_test::k_block};
        const size_t delivered =
            shim.m_handler.process(ins.data(), num_in.data(), outs.data(), num_out.data())[0];
        EXPECT_EQ(delivered, anira_test::k_block);
        // The closed form: one hop of 2048 samples of latency, silent; then every hop holds the
        // parameter of the call that completed the hop before it (call 4m - 1 sets 4m).
        constexpr size_t k_blocks_per_hop = 2048 / anira_test::k_block;
        const size_t hop = k / k_blocks_per_hop;
        anira_test::expect_all(c,
                               static_cast<float>(hop * k_blocks_per_hop),
                               "the generator's stream");
    }
    EXPECT_EQ(shim.m_handler.rt_error(), ANIRA_OK);
}

// Case 12: the deadline pop returns by its deadline, under ratio 0 (the shim polls) and ratio 1
// (a semaphore; no latency, so nothing is primed to pop).
TEST(AbiCompat, PopDataWithDeadlineReturnsByTheDeadline) {
    for (const float ratio : {0.F, 1.F}) {
        SCOPED_TRACE(ratio);
        Shim shim(gain_custom_arguments(ratio));
        shim.prepare();
        std::vector<float> out(anira_test::k_block, -1.F);
        const std::array<float*, 1> out_ch{out.data()};
        const auto started = std::chrono::steady_clock::now();
        const size_t c = shim.m_handler.pop_data(out_ch.data(),
                                                 anira_test::k_block,
                                                 started + std::chrono::milliseconds(50));
        EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(2));
        EXPECT_LE(c, anira_test::k_block);
        if (ratio > 0.F) { EXPECT_EQ(c, 0U) << "ratio 1 has no latency: nothing is primed to pop"; }
    }
}

// Case 12b: the blocking process is the C handler's ordinary entry (#264), which waits by the
// contract's driver_ratio (the blocking_ratio), no longer the _wait twin the alpha called with
// ANIRA_WAIT_CONTRACT. The seam: on a context without inference threads the twin refused with
// ANIRA_ERROR_INVALID_STATE, which rt_error() recorded; the ordinary entry waits to its deadline
// (half a block, about 5.3 ms), misses the block (nothing runs the inference: the ratio 0.5 covers
// the 5 ms and the pickup margin of 0.1 ms, Windows' 4.6 ms and 0.5 ms, and leaves no latency) and
// records nothing.
TEST(AbiCompat, TheBlockingProcessIsTheOrdinaryEntry) {
    Arguments args = gain_custom_arguments(0.5F);
    args.m_max_inference_time = anira_test::by_pickup(ANIRA_WAIT_SPIN_BACKOFF, 5.F, 4.6F);
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config(0));
    handler.prepare(v2::HostConfig(static_cast<float>(anira_test::k_block),
                                   static_cast<float>(anira_test::k_rate)));
    EXPECT_EQ(handler.get_latency(0), 0U) << "the ratio covers the inference";
    // Two blocks: the session's two structs, which nothing frees here (a third block would be
    // a dropped hop, ANIRA_ERROR_CAPACITY).
    for (size_t k = 1; k <= 2; ++k) {
        const std::vector<float> in = anira_test::ramp(k);
        std::vector<float> out(anira_test::k_block, -1.F);
        const float gain = 1.F;
        float static_out = -1.F;
        const std::array<const float*, 1> in_ch{in.data()};
        const std::array<float*, 1> out_ch{out.data()};
        const std::array<const float*, 1> gain_ch{&gain};
        const std::array<float*, 1> static_ch{&static_out};
        const std::array<const float* const*, 2> ins{in_ch.data(), gain_ch.data()};
        const std::array<float* const*, 2> outs{out_ch.data(), static_ch.data()};
        std::array<size_t, 2> num_in{anira_test::k_block, 1};
        std::array<size_t, 2> num_out{anira_test::k_block, 1};
        handler.process(ins.data(), num_in.data(), outs.data(), num_out.data());
        EXPECT_EQ(num_out[0], 0U) << "block " << k << ": no thread ran the inference";
    }
    EXPECT_EQ(handler.rt_error(), ANIRA_OK) << "the ordinary entry, not the twin's refusal";
}

// The 2.x class runs on worker, as 2.x did, whatever its engines promise (#268): it sets worker
// on the contract it builds, where the 3.x default, ANIRA_EXECUTION_AUTO, decides by the promises
// (its PassthroughEngine sets ANIRA_ENGINE_FLAG_REALTIME_SAFE; its processor's inference hooks
// promise nothing, which alone would keep auto on worker today).
TEST(AbiCompat, TheClassRunsOnWorker) {
    const Arguments args = gain_custom_arguments(0.F);
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    handler.prepare(v2::HostConfig(static_cast<float>(anira_test::k_block),
                                   static_cast<float>(anira_test::k_rate)));
    EXPECT_EQ(anira_handler_get_execution(handler.native()), ANIRA_EXECUTION_WORKER);
    EXPECT_EQ(anira_handler_get_driver_ratio(handler.native()), 0.0);
}

// Case 13: a push-only analyser updates its Static output: the processor's atomics hold the
// latest collected value, polled through push_data(nullptr, 0), which collects.
TEST(AbiCompat, PushOnlyAnalyserUpdatesGetOutput) {
    KernelShim<MeanPlusParamKernel> shim(analyser_arguments(), MeanPlusParamKernel{});
    shim.prepare();
    shim.m_pp.set_input(2.F, 1, 0);
    const std::vector<float> audio(anira_test::k_block, 3.F);
    const std::array<const float*, 1> audio_ch{audio.data()};
    for (size_t block = 0; block < 2048 / anira_test::k_block; ++block) {
        shim.m_handler.push_data(audio_ch.data(), anira_test::k_block, 0);
    }
    EXPECT_TRUE(eventually([&shim] {
        shim.m_handler.push_data(nullptr, 0, 0);
        return shim.m_pp.get_output(0, 0) == 5.F;
    })) << "mean 3 plus parameter 2";
    EXPECT_EQ(shim.m_engine.m_calls.load(), 1);
    EXPECT_EQ(shim.m_handler.rt_error(), ANIRA_OK);
}

// Case 16: the two custom-latency prepare forms: the declared figures replace the computed ones,
// the receive ring is primed with them (zeros first), a request below the model's internal
// latency is raised to it (with the Warning), an index out of range or not streamable throws
// anira::Error (2.x: std::invalid_argument), and a plain prepare returns to the computed
// figures.
TEST(AbiCompat, CustomLatencyReplacesTheComputedFigures) {
    Shim shim(two_output_arguments());
    const v2::HostConfig host(512.F, static_cast<float>(anira_test::k_rate));
    const auto run_two_outputs = [&shim](size_t blocks) {
        // Output 0 copies the input behind its latency; output 1 has no input to copy.
        anira_test::DelayLine line(shim.m_handler.get_latency(0));
        for (size_t k = 1; k <= blocks; ++k) {
            const std::vector<float> in = anira_test::ramp(k);
            std::vector<float> c0(anira_test::k_block, -1.F);
            std::vector<float> c1(anira_test::k_block, -1.F);
            const std::array<const float*, 1> in_ch{in.data()};
            const std::array<float*, 1> out0_ch{c0.data()};
            const std::array<float*, 1> out1_ch{c1.data()};
            const std::array<const float* const*, 1> ins{in_ch.data()};
            const std::array<float* const*, 2> outs{out0_ch.data(), out1_ch.data()};
            std::array<size_t, 1> num_in{anira_test::k_block};
            std::array<size_t, 2> num_out{anira_test::k_block, anira_test::k_block};
            const size_t prev = shim.m_handler.get_available_samples(0);
            shim.m_handler.process(ins.data(), num_in.data(), outs.data(), num_out.data());
            wait_ring(shim.m_handler, prev);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            anira_test::expect_same_block(c0, line.next(in), k);
            anira_test::expect_all(c1, 0.F, "an output without an input");
        }
    };

    shim.m_handler.prepare(host, 1024, 1);
    EXPECT_EQ(shim.m_handler.get_latency(1), 1024U);
    EXPECT_EQ(shim.m_handler.get_latency_vector(), (std::vector<unsigned>{512, 1024}));
    run_two_outputs(6);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    shim.m_handler.prepare(host, std::vector<unsigned>{512, 1024});
    EXPECT_EQ(shim.m_handler.get_latency(0), 512U);
    EXPECT_EQ(shim.m_handler.get_latency(1), 1024U);
    EXPECT_EQ(shim.m_handler.get_latency_vector(), (std::vector<unsigned>{512, 1024}));
    run_two_outputs(6);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());

    shim.m_handler.prepare(host);
    EXPECT_EQ(shim.m_handler.get_latency_vector(), (std::vector<unsigned>{512, 512}))
        << "a plain prepare returns to the computed figures";

    EXPECT_EQ(status_of([&] { shim.m_handler.prepare(host, 128U, 5); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { shim.m_handler.prepare(host, std::vector<unsigned>{1, 2, 3}); }),
              ANIRA_ERROR_INVALID_ARGUMENT);

    // Below the model's internal latency: raised to it.
    Shim floor_shim(two_output_arguments(256));
    // After the context exists: it reconciles the level of this copy of anira at its create.
    const WarningLevel level;
    anira_test::RecordCollector collector;
    floor_shim.m_handler.prepare(host, 100U, 0);
    EXPECT_EQ(floor_shim.m_handler.get_latency(0), 256U);
    EXPECT_EQ(floor_shim.m_handler.get_latency_vector(), (std::vector<unsigned>{256, 768}));
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.has("is below the internal model latency 256; clamping", "native"));
#endif

    // A non-streamable output has no stream latency.
    Shim gain(gain_custom_arguments());
    EXPECT_EQ(status_of([&] { gain.m_handler.prepare(host, 100U, 1); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { gain.m_handler.prepare(host, std::vector<unsigned>{0, 5}); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    gain.m_handler.prepare(host, std::vector<unsigned>{600, 0});
    EXPECT_EQ(gain.m_handler.get_latency(0), 600U);
}

// Case 17: a block size of none and a rate of 0 are refused; a fractional block size is not
// (2.x took it as a float, the shim passes it through to the double Hard host block).
TEST(AbiCompat, ANonPositiveHostConfigIsRefused) {
    const Arguments args = gain_custom_arguments();
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(0.F, 48000.F)); }),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(-512.F, 48000.F)); }),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.F, 0.F)); }), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.5F, 48000.F)); }), ANIRA_OK);
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.F, 48000.F)); }), ANIRA_OK);
}

// Case 32, a deviation: a block above the HostConfig buffer size is refused through the shim,
// as every Hard entry refuses a call above the declared block. process, push_data and pop_data
// of one sample more move nothing (no ring changes, 0 is delivered, the output memory is left
// alone) and rt_error() reports ANIRA_ERROR_INVALID_ARGUMENT; 2.x took the block. The buffer
// size itself passes.
TEST(AbiCompat, ABlockAboveTheBufferSizeIsRefused) {
    Shim shim(gain_custom_arguments());
    shim.prepare();
    shim.set_gain(1.F);
    constexpr size_t k_above = anira_test::k_block + 1;
    std::vector<float> in(k_above, 1.F);
    std::vector<float> out(k_above, -1.F);
    const std::array<const float*, 1> in_ch{in.data()};
    const std::array<float*, 1> out_ch{out.data()};

    const size_t available = shim.m_handler.get_available_samples(0);
    EXPECT_EQ(shim.m_handler.process(in_ch.data(), k_above, out_ch.data(), k_above), 0U);
    EXPECT_EQ(shim.m_handler.rt_error(), ANIRA_ERROR_INVALID_ARGUMENT);
    shim.m_handler.push_data(in_ch.data(), k_above);
    EXPECT_EQ(shim.m_handler.pop_data(out_ch.data(), k_above), 0U);
    EXPECT_EQ(shim.m_handler.get_available_samples(0), available) << "nothing moved";
    for (const float value : out) { EXPECT_EQ(value, -1.F) << "nothing was written"; }

    EXPECT_EQ(shim.m_handler.process(in_ch.data(),
                                     anira_test::k_block,
                                     out_ch.data(),
                                     anira_test::k_block),
              anira_test::k_block)
        << "the buffer size passes";
}

namespace {

/// The decoder shape of a control-rate model: one latent sample in, k_upsample audio samples
/// out, each the latent value (the RAVE decoder of the JUCE example, in miniature).
constexpr size_t k_upsample = 8;
struct UpsampleKernel {
    void operator()(const Io& io) const noexcept {
        for (size_t i = 0; i < io.m_out_size[0]; ++i) {
            io.m_out[0][i] = io.m_in[0][i / k_upsample];
        }
    }
};

Arguments upsample_arguments() {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 1, 1}}, {{1, 1, static_cast<int64_t>(k_upsample)}}}};
    args.m_in_channels = {1};
    args.m_out_channels = {1};
    args.m_in_sizes = {1};
    args.m_out_sizes = {k_upsample};
    return args;
}

/// The samples of a stream whose block is `block` that the host moves in call k (1-based): the
/// whole ones accumulated since call k - 1, floor(k b) - floor((k - 1) b) -- the accounting of
/// LatencyCalculator. `block` is a double: the host's own count, not the float the 2.x
/// HostConfig rounds it to.
size_t whole_samples_of_call(double block, size_t k) {
    const auto upto = [block](size_t calls) {
        return static_cast<size_t>(std::floor(static_cast<double>(calls) * block + 1e-9));
    };
    return upto(k) - upto(k - 1);
}

}  // namespace

// Case 31: a fractional host block on a control-rate reference (the latent input of a
// decoder, prepared with samplesPerBlock / 2048.f in the JUCE example): the latency, the
// available samples and every output sample of the closed form over 96 calls (24 and 32 latent
// samples), the host moving a latent sample only once a whole one has accumulated (0 or 1 per
// call) and popping its audio block of 2 (0.25 x 8) or 8/3 (1/3 x 8: 2 or 3) samples per call.
TEST(AbiCompat, AFractionalBlockFollowsTheClosedForm) {
    for (const double block : {0.25, 1.0 / 3.0}) {
        SCOPED_TRACE(block);
        KernelShim<UpsampleKernel> shim(upsample_arguments(), UpsampleKernel{});
        // 100 latent samples per second: 5 ms of inference is half a hop, the pool keeps up. At a
        // quarter of a hop per call it is two calls exactly: an idle inference thread's pickup
        // (0.1 ms, once per call) carries the inference into a third, 2 audio samples later.
        shim.m_handler.prepare(v2::HostConfig(static_cast<float>(block), 100.F));
        const std::vector<unsigned> latency = shim.m_handler.get_latency_vector();
        EXPECT_EQ(latency, (std::vector<unsigned>{block == 0.25 ? 12U : 10U}))
            << "the closed form, one latent hop at 100 Hz";
        ASSERT_EQ(latency.size(), 1U);
        ASSERT_EQ(shim.m_handler.get_available_samples(0), latency[0]);

        size_t pushed = 0;
        size_t popped = 0;
        size_t latent_out = 0;
        for (size_t k = 1; k <= 96; ++k) {
            const size_t num_in = whole_samples_of_call(block, k);
            const size_t num_out = whole_samples_of_call(block * k_upsample, k);
            ASSERT_LE(num_in, 1U);
            const auto latent = static_cast<float>(pushed + 1);
            const std::array<const float*, 1> in_ch{&latent};
            std::vector<float> out(num_out + 1, -1.F);
            const std::array<float*, 1> out_ch{out.data()};
            pushed += num_in;
            popped += num_out;
            // Settled: every inference the call submitted has landed in the output ring.
            const size_t settled = latency[0] + (k_upsample * pushed) - popped;
            EXPECT_EQ(shim.m_handler.process(in_ch.data(), num_in, out_ch.data(), num_out), num_out)
                << "call " << k;
            wait_ring(shim.m_handler, settled);
            ASSERT_FALSE(::testing::Test::HasFatalFailure()) << "call " << k;
            EXPECT_EQ(out[num_out], -1.F) << "nothing past the block";
            // The closed form: the latency's silence, then latent n (from 1) as k_upsample
            // samples of the value n.
            for (size_t i = 0; i < num_out; ++i) {
                const size_t sample = popped - num_out + i;
                // The latent number, a whole count: the division truncates on purpose.
                const size_t latent_number =
                    sample < latency[0] ? 0 : ((sample - latency[0]) / k_upsample) + 1;
                EXPECT_EQ(out[i], static_cast<float>(latent_number))
                    << "call " << k << ", sample " << sample;
            }
            latent_out +=
                static_cast<size_t>(std::count_if(out.begin(),
                                                  out.begin() + static_cast<ptrdiff_t>(num_out),
                                                  [](float value) { return value > 0.F; }));
        }
        EXPECT_EQ(pushed, block == 0.25 ? 24U : 32U);
        // Every latent value was inferred, and the stream carried them out behind the latency.
        EXPECT_EQ(shim.m_engine.m_calls.load(), static_cast<int>(pushed));
        EXPECT_EQ(latent_out, popped - latency[0]);
    }
}

// allow_smaller_buffers is 2.x's grid of smaller blocks, every whole sample of the finest stream up
// to the buffer size: the shim's contract starts the range at one sample of the finest stream (an
// eighth of a latent sample beside the upsampled audio) and declares it as the range's quantum, so
// the latency counts every such block, the reference named by its index alike. A range from one
// latent sample without a quantum counts whole latent samples alone and asks less here; without
// allow_smaller_buffers the buffer size is the one block.
TEST(AbiCompat, SmallerBuffersAreTheFinestStreamsSamples) {
    KernelShim<UpsampleKernel> shim(upsample_arguments(), UpsampleKernel{});
    const double eighth = 1.0 / static_cast<double>(k_upsample);
    for (const v2::HostConfig& host :
         {v2::HostConfig(4.F, 100.F, true), v2::HostConfig(4.F, 100.F, true, 0, true)}) {
        shim.m_handler.prepare(host);
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(shim.m_handler.native());
        ASSERT_NE(session, nullptr);
        const anira::HardStream& stream = session->hard_stream();
        EXPECT_EQ(stream.m_contract.m_host_block_min, eighth);
        EXPECT_EQ(stream.m_contract.m_host_block_quantum, eighth);
        EXPECT_EQ(stream.m_contract.m_host_block_max, 4.0);
        anira::capi::HardContract from_one = stream.m_contract;
        from_one.m_host_block_min = 1.0;
        from_one.m_host_block_quantum = 0.0;
        const anira::LatencyCalculator whole_latent_samples(session->m_derived,
                                                            from_one,
                                                            session->m_num_instances,
                                                            stream.m_budget,
                                                            stream.m_pickup_margin_ms);
        EXPECT_GT(shim.m_handler.get_latency(0),
                  whole_latent_samples.get_synced_output_latencies()[0])
            << "the finest stream's samples are blocks the whole latent samples do not count";
    }
    // The reference named by its index is read: the audio output, the finest stream itself, whose
    // sample is one anchor element.
    shim.m_handler.prepare(v2::HostConfig(32.F, 800.F, true, 0, false));
    const std::shared_ptr<anira::SessionElement> audio =
        anira_test::session_of(shim.m_handler.native());
    ASSERT_NE(audio, nullptr);
    EXPECT_EQ(audio->hard_stream().m_contract.m_host_block_min, 1.0);
    EXPECT_EQ(audio->hard_stream().m_contract.m_host_block_quantum, 1.0);
    EXPECT_EQ(audio->hard_stream().m_contract.m_host_block_max, 32.0);
    // A buffer below one sample of the finest stream is its own smallest block: one block.
    shim.m_handler.prepare(v2::HostConfig(0.1F, 100.F, true));
    const std::shared_ptr<anira::SessionElement> below =
        anira_test::session_of(shim.m_handler.native());
    ASSERT_NE(below, nullptr);
    EXPECT_EQ(below->hard_stream().m_contract.m_host_block_min, static_cast<double>(0.1F));
    EXPECT_EQ(below->hard_stream().m_contract.m_host_block_max, static_cast<double>(0.1F));
    shim.m_handler.prepare(v2::HostConfig(4.F, 100.F));
    const std::shared_ptr<anira::SessionElement> fixed =
        anira_test::session_of(shim.m_handler.native());
    ASSERT_NE(fixed, nullptr);
    EXPECT_EQ(fixed->hard_stream().m_contract.m_host_block_min, 4.0);
    EXPECT_EQ(fixed->hard_stream().m_contract.m_host_block_quantum, 0.0);
}

// Case 18: a reference tensor that is out of range or not streamable is refused.
TEST(AbiCompat, AnUnstreamableReferenceIsRefused) {
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.F, 48000.F, false, 1, true)); }),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "input 1 is the Static gain";
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.F, 48000.F, false, 1, false)); }),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "output 1 is Static";
    EXPECT_EQ(status_of([&] { handler.prepare(v2::HostConfig(512.F, 48000.F, false, 5, true)); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_THROW(handler.prepare(v2::HostConfig(512.F, 48000.F, false, 5, true)),
                 std::runtime_error)
        << "a catch of the standard base still sees it";
}

// Case 19: another reference tensor rebuilds the C handler on the private model config; the
// caller's config is untouched and the stream is the closed form behind the new latency.
TEST(AbiCompat, ReAnchoringRebuildsTheHandler) {
    Shim shim(gain_custom_arguments());
    shim.prepare();
    const anira_handler* first = shim.m_handler.native();
    shim.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate), false, 0, false));
    EXPECT_NE(shim.m_handler.native(), first) << "a new C handler";
    EXPECT_TRUE(shim.m_config.model_config().anchor().empty())
        << "the caller's config is untouched";
    shim.set_gain(1.F);
    anira_test::DelayLine line(shim.m_handler.get_latency(0));
    for (size_t k = 1; k <= 8; ++k) {
        std::vector<float> c;
        float unused = 0.F;
        run_gain_block(shim.m_handler, Form::InPlace, k, 1.F, c, unused);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        anira_test::expect_same_block(c, line.next(anira_test::ramp(k)), k);
    }
}

// Case 20: a backend of the build without a row keeps the selection and logs once through the
// real-time queue; rt_error() is untouched.
TEST(AbiCompat, SetBackendWithoutAPlanKeepsTheSelection) {
    const Arguments args = oracle_gain_arguments();
    // An engine of the build without a row where there is one, else any engine without a row
    // (an engine-free build).
    std::optional<v2::InferenceBackend> missing;
    for (const bool of_the_build : {true, false}) {
        for (const v2::InferenceBackend backend : k_backends) {
            const bool has_row = std::ranges::any_of(args.m_rows, [backend](const Row& row) {
                return row.m_backend == backend;
            });
            if (backend == v2::CUSTOM || has_row || (of_the_build && !v2::is_available(backend))) {
                continue;
            }
            missing = backend;
            break;
        }
        if (missing.has_value()) { break; }
    }
    if (!missing.has_value()) { FAIL() << "the gain rows leave LiteRT out at least"; }
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    anira_drain_log();
    anira_test::RecordCollector collector;
    const v2::InferenceBackend before = handler.get_inference_backend();
    handler.set_inference_backend(*missing);
    EXPECT_EQ(handler.get_inference_backend(), before) << "the selection is unchanged";
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.has("set_inference_backend: no plan runs on this backend", "rt"));
#endif
}

// Case 21: without an inference loop a waiting form runs the nonblocking stem, returns its
// count and leaves ANIRA_ERROR_INVALID_STATE in rt_error(); nothing is thrown.
TEST(AbiCompat, NoLoopReturnsTheStemCount) {
    const Arguments args = generator_arguments();
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    KernelEngine<ParamFillKernel> engine;
    v2::InferenceHandler handler(pp, config, engine, shim_context_config(0));
    handler.prepare(v2::HostConfig(2048.F, static_cast<float>(anira_test::k_rate)));
    EXPECT_EQ(v2::InferenceHandler::get_num_inference_threads(), 0U);
    handler.set_non_realtime(true);
    const size_t priming = handler.get_latency(0) > 0 ? 2048 : 0;
    std::vector<float> out(2048, -1.F);
    const std::array<float, 4> params{1.F, 0.F, 0.F, 0.F};
    const std::array<const float*, 1> param_ch{params.data()};
    const std::array<float*, 1> out_ch{out.data()};
    const std::array<const float* const*, 1> ins{param_ch.data()};
    const std::array<float* const*, 1> outs{out_ch.data()};
    std::array<size_t, 1> num_in{4};
    std::array<size_t, 1> num_out{2048};
    const auto started = std::chrono::steady_clock::now();
    const size_t delivered =
        handler.process(ins.data(), num_in.data(), outs.data(), num_out.data())[0];
    EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::milliseconds(500))
        << "refused, not waited for";
    EXPECT_EQ(delivered, priming) << "the stem's count";
    EXPECT_EQ(handler.rt_error(), ANIRA_ERROR_INVALID_STATE);
}

// Case 22: nothing loads at construction; a model that does not load fails prepare.
TEST(AbiCompat, AModelThatDoesNotLoadFailsAtPrepare) {
    const std::vector<anira_engine> engines = anira_test::oracle_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const v2::InferenceBackend backend =
        v2::to_backend(anira::EngineRef{.kind = engines.front(), .id = {}});
    Arguments args = gain_custom_arguments();
    args.m_rows = {{backend, "/no/such/anira/model.file"}};
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    std::optional<v2::InferenceHandler> handler;
    ASSERT_NO_THROW(handler.emplace(pp, config, shim_context_config()));
    if (!handler.has_value()) { FAIL() << "the constructor threw"; }
    const anira_status status =
        status_of([&] { handler->prepare(v2::HostConfig(512.F, 48000.F)); });
    EXPECT_TRUE(status == ANIRA_ERROR_NO_SUCH_FILE || status == ANIRA_ERROR_MODEL_LOAD)
        << anira_status_string(status);
    // Unprepared: every real-time form returns 0 and records ANIRA_ERROR_NOT_PREPARED.
    std::vector<float> block(512, 0.F);
    const std::array<float*, 1> channels{block.data()};
    EXPECT_EQ(handler->process(channels.data(), 512), 0U);
    EXPECT_EQ(handler->rt_error(), ANIRA_ERROR_NOT_PREPARED);
}

namespace {

/// Case 23's routes: every form that never waits on a handler without a blocking ratio, with
/// the non-realtime flag off, and the members that never wait, called from a nonblocking
/// function. The forms carry no attribute (a waiting route may reach them), so the
/// compile-time analysis is silenced here; under ANIRA_WITH_RTSAN the runtime check stands: an
/// allocation, a lock or a syscall inside this extent aborts the test.
struct Buffers {
    std::vector<float> m_in = std::vector<float>(anira_test::k_block, 0.25F);
    std::vector<float> m_out = std::vector<float>(anira_test::k_block, 0.F);
    float m_gain = 1.F;
    float m_static = 0.F;
};

#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfunction-effects"
#endif
size_t drive_nonblocking(v2::InferenceHandler& handler,
                         v2::PrePostProcessor& pp,
                         Buffers& buffers) noexcept ANIRA_NONBLOCKING {
    size_t delivered = 0;
    const std::array<const float*, 1> in_ch{buffers.m_in.data()};
    const std::array<float*, 1> out_ch{buffers.m_out.data()};
    const std::array<const float*, 1> gain_ch{&buffers.m_gain};
    const std::array<float*, 1> static_ch{&buffers.m_static};
    const std::array<const float* const*, 2> ins{in_ch.data(), gain_ch.data()};
    const std::array<float* const*, 2> outs{out_ch.data(), static_ch.data()};
    std::array<size_t, 2> num_in{anira_test::k_block, 1};
    std::array<size_t, 2> num_out{anira_test::k_block, 1};
    delivered += handler.process(out_ch.data(), anira_test::k_block);
    delivered +=
        handler.process(in_ch.data(), anira_test::k_block, out_ch.data(), anira_test::k_block);
    delivered += handler.process(ins.data(), num_in.data(), outs.data(), num_out.data())[0];
    handler.push_data(in_ch.data(), anira_test::k_block);
    handler.push_data(ins.data(), num_in.data());
    delivered += handler.pop_data(out_ch.data(), anira_test::k_block);
    delivered += handler.pop_data(outs.data(), num_out.data())[0];
    delivered += handler.get_available_samples(0);
    delivered += handler.get_latency(0);
    handler.set_inference_backend(v2::CUSTOM);
    delivered += handler.get_inference_backend() == v2::CUSTOM ? 1 : 0;
    handler.reset();
    delivered += handler.rt_error() == ANIRA_OK ? 1 : 0;
    pp.set_input(2.F, 1, 0);
    delivered += pp.get_output(1, 0) >= 0.F ? 1 : 0;
    return delivered;
}
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic pop
#endif

}  // namespace

// Case 23: the routes that never wait run inside a nonblocking extent (the RTSan proof on the
// RTSan leg; elsewhere they run and are checked for their results).
TEST(AbiCompat, NonblockingRoutesUnderRtsan) {
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    Buffers buffers;
    for (size_t round = 0; round < 4; ++round) {
        EXPECT_GT(drive_nonblocking(handler, pp, buffers), 0U);
    }
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
}

// A set_inference_backend that meets another thread's inside the C handler stores nothing there
// (the selection entries run one at a time: ANIRA_ERROR_CONCURRENT_CALL), and the 2.x member
// has no status to say so. The request is kept, and the thread that drives the handler applies
// it with its next block: no request is lost, and none waits for another. The other call is
// played by the lease on the C handler's plan rows, held white-box.
//
// Engine-free, so that every build runs it, the sanitizer legs without engines among them. Such
// a build has one 2.x backend, CUSTOM, and to the shim every custom engine is CUSTOM, so the
// plan the request moves the selection from is a second variant of the shim's own model, added
// to its C handler (white-box): plan 1. The shim selects a backend's first plan, here plan 0,
// so that is where the request must move the selection, and only with the next block.
TEST(AbiCompat, ABackendRequestThatMeetsAnotherCallIsAppliedWithTheNextBlock) {
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    anira_handler* native = handler.native();
    ASSERT_EQ(anira_handler_get_plan(native), 0U);
    // Cloned first: the add appends to the vector the original lies in.
    const anira_model_config model =
        anira::capi::clone_model_config(native->m_pipeline.m_variants.at(0));
    uint32_t variant = 0;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(native, &model, &variant, &err), ANIRA_OK) << err.message;
    ASSERT_EQ(variant, 1U);
    ASSERT_EQ(anira_handler_set_plan(native, 1), ANIRA_OK);
    ASSERT_EQ(handler.get_inference_backend(), v2::CUSTOM);

    {
        const auto held = native->m_plan_row_reader.claim();
        ASSERT_TRUE(held.has_value());
        handler.set_inference_backend(v2::CUSTOM);
        EXPECT_EQ(anira_handler_get_plan(native), 1U)
            << "another selection entry is inside the handler: nothing was stored";
    }
    EXPECT_EQ(anira_handler_get_plan(native), 1U) << "nothing applies it but a block";
    Buffers buffers;
    const std::array<const float*, 1> in_ch{buffers.m_in.data()};
    const std::array<float*, 1> out_ch{buffers.m_out.data()};
    static_cast<void>(
        handler.process(in_ch.data(), anira_test::k_block, out_ch.data(), anira_test::k_block));
    EXPECT_EQ(anira_handler_get_plan(native), 0U)
        << "the next block applied the request: the first plan of CUSTOM";
    static_cast<void>(
        handler.process(in_ch.data(), anira_test::k_block, out_ch.data(), anira_test::k_block));
    EXPECT_EQ(anira_handler_get_plan(native), 0U);
    EXPECT_EQ(handler.get_inference_backend(), v2::CUSTOM);
    EXPECT_EQ(handler.rt_error(), ANIRA_OK) << "a legal overlap records nothing";
}

// Case 24: the 2.x statics forward to the core entries.
TEST(AbiCompat, ContextStaticsForward) {
    {
        v2::InferenceConfig config = make_shim(gain_custom_arguments());
        v2::PrePostProcessor pp(config);
        v2::InferenceHandler handler(pp, config, shim_context_config());
        handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
        EXPECT_TRUE(v2::Context::has_core());
        EXPECT_EQ(v2::Context::get_num_inference_threads(), 2U);
        EXPECT_EQ(v2::InferenceHandler::get_num_inference_threads(), 2U);
        EXPECT_EQ(v2::Context::shutdown(), ANIRA_ERROR_INVALID_STATE)
            << "refused while a handler lives";
        EXPECT_FALSE(v2::Context::release_core_if_idle());
        static_cast<void>(v2::Context::drain_log());
        static_cast<void>(handler.drain_log());
    }
    EXPECT_EQ(v2::Context::shutdown(), ANIRA_OK);
}

// Case 25: the caller's engine outlives the handlers: two living handlers on one Engine& with
// equal configurations share one C engine (one init, one load, two prepares); once both are
// gone its release runs once and the object lives on; a third handler gets a fresh C engine and
// a second init.
TEST(AbiCompat, TheEngineOutlivesTheHandler) {
    KernelEngine<GainKernel> engine;
    const Arguments args = gain_custom_arguments();
    {
        v2::InferenceConfig first_config = make_shim(args);
        v2::InferenceConfig second_config = make_shim(args);
        v2::PrePostProcessor first_pp(first_config);
        v2::PrePostProcessor second_pp(second_config);
        v2::InferenceHandler first(first_pp, first_config, engine, shim_context_config());
        v2::InferenceHandler second(second_pp, second_config, engine, shim_context_config());
        first.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
        second.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
        EXPECT_EQ(engine.m_inits.load(), 1);
        EXPECT_EQ(engine.m_loads.load(), 1) << "equal configurations load once";
        EXPECT_EQ(engine.m_prepares.load(), 2);
        EXPECT_EQ(engine.m_releases.load(), 0);
    }
    EXPECT_EQ(engine.m_releases.load(), 1);
    {
        v2::InferenceConfig config = make_shim(args);
        v2::PrePostProcessor pp(config);
        v2::InferenceHandler third(pp, config, engine, shim_context_config());
        third.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
        EXPECT_EQ(engine.m_inits.load(), 2) << "a fresh C engine";
    }
    EXPECT_EQ(engine.m_releases.load(), 2);

    // An engine of another id, and a configuration without a CUSTOM row, are refused.
    class Other : public anira::Engine {
    public:
        Other() : anira::Engine("org.example.other") {}
        std::unique_ptr<anira::Engine::Loaded> load(
            const anira::EngineLoadInfo& /*info*/) override {
            return nullptr;
        }
    };
    Other other;
    v2::InferenceConfig config = make_shim(args);
    v2::PrePostProcessor pp(config);
    EXPECT_EQ(status_of([&] { const v2::InferenceHandler refused(pp, config, other); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    Arguments built_in = oracle_gain_arguments();
    std::erase_if(built_in.m_rows, [](const Row& row) { return row.m_backend == v2::CUSTOM; });
    if (!built_in.m_rows.empty()) {
        v2::InferenceConfig no_custom = make_shim(built_in);
        v2::PrePostProcessor no_custom_pp(no_custom);
        EXPECT_EQ(
            status_of([&] { const v2::InferenceHandler refused(no_custom_pp, no_custom, engine); }),
            ANIRA_ERROR_CONFIG);
    }
}

// Case 28: a prepare with the settings of the last one resets the stream and loads nothing;
// other host blocks load again; another reference tensor rebuilds the handler and loads again.
TEST(AbiCompat, AnUnchangedPrepareResetsWithoutReloading) {
    KernelEngine<GainKernel> engine;
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, engine, shim_context_config());
    const v2::HostConfig host(512.F, static_cast<float>(anira_test::k_rate));
    handler.prepare(host);
    EXPECT_EQ(engine.m_loads.load(), 1);
    pp.set_input(1.F, 1, 0);
    for (size_t k = 1; k <= 3; ++k) {
        std::vector<float> out;
        float unused = 0.F;
        run_gain_block(handler, Form::InPlace, k, 1.F, out, unused);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
    }
    const anira_handler* native = handler.native();
    handler.prepare(host);
    EXPECT_EQ(engine.m_loads.load(), 1) << "unchanged: nothing loads";
    EXPECT_EQ(handler.native(), native);
    EXPECT_EQ(handler.get_available_samples(0), handler.get_latency(0)) << "the stream restarts";

    handler.prepare(v2::HostConfig(256.F, static_cast<float>(anira_test::k_rate)));
    EXPECT_EQ(engine.m_loads.load(), 2) << "other host blocks load again";
    EXPECT_EQ(handler.native(), native);

    handler.prepare(v2::HostConfig(256.F, static_cast<float>(anira_test::k_rate), false, 0, false));
    EXPECT_EQ(engine.m_loads.load(), 3) << "another anchor rebuilds and loads again";
    EXPECT_NE(handler.native(), native);
    EXPECT_EQ(engine.m_inits.load(), 1) << "one C engine throughout";
    EXPECT_EQ(handler.get_inference_backend(), v2::CUSTOM);
}

// Case 29: a custom engine off the CPU path runs on its first listed provider: one custom plan
// on that provider, CUSTOM to the host, the kernel's stream and Static output.
TEST(AbiCompat, ACustomEngineOffTheCpuPathRunsOnItsFirstProvider) {
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    KernelEngine<GainKernel> engine;
    engine.m_providers = {"com.example.npu"};
    v2::InferenceHandler handler(pp, config, engine, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    const std::vector<anira_plan_info> plans = plans_of(handler.native());
    ASSERT_EQ(plans.size(), 1U);
    EXPECT_EQ(plans[0].engine, ANIRA_ENGINE_CUSTOM);
    EXPECT_EQ(plans[0].provider, ANIRA_PROVIDER_CUSTOM);
    EXPECT_STREQ(plans[0].provider_id, "com.example.npu");
    EXPECT_EQ(handler.get_inference_backend(), v2::CUSTOM);
    float previous_static = pp.get_output(1, 0);
    anira_test::DelayLine line(handler.get_latency(0));
    for (size_t k = 1; k <= 8; ++k) {
        std::vector<float> c;
        float c_static = -1.F;
        run_gain_block(handler, Form::Multi, k, 0.5F, c, c_static);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        expect_static(pp, c_static, previous_static, k);
        anira_test::expect_same_block(c, line.next(anira_test::ramp(k), 0.5F), k);
        EXPECT_EQ(previous_static, 0.5F) << "block " << k << ": the kernel's Static output";
    }
}

// Case 30: the same engine whose query clears its one provider leaves the CUSTOM row without a
// plan; as the only row, that is ANIRA_ERROR_CONFIG at construction.
TEST(AbiCompat, ACustomEngineWithoutAUsableProviderIsConfig) {
    v2::InferenceConfig config = make_shim(gain_custom_arguments());
    v2::PrePostProcessor pp(config);
    KernelEngine<GainKernel> engine;
    engine.m_providers = {"com.example.npu"};
    engine.m_query = 0;
    EXPECT_EQ(status_of([&] {
                  const v2::InferenceHandler handler(pp, config, engine, shim_context_config());
              }),
              ANIRA_ERROR_CONFIG);
}

// ---- the 2.x processors (cases 3, 4), and the forms' own rules (cases 14, 15) -----------------

// The extras' two 2.x processors (extras/models/cnn/CNNPrePostProcessor.h and
// extras/models/hybrid-nn/HybridNNPrePostProcessor.h as they were before the extras became 3.x
// processors), verbatim: a 2.x user's program, compiled against the shim through the namespace
// alias `anira`.
namespace user_v2 {
namespace anira = ::anira::v2;
// NOLINTBEGIN
class CNNPrePostProcessor : public anira::PrePostProcessor {
public:
    using anira::PrePostProcessor::PrePostProcessor;

    virtual void pre_process(
        std::vector<anira::RingBuffer>& input,
        std::vector<anira::BufferF>& output,
        [[maybe_unused]] anira::InferenceBackend current_inference_backend) override {
        pop_samples_from_buffer(input[0],
                                output[0],
                                m_inference_config.get_tensor_output_size()[0],
                                m_inference_config.get_tensor_input_size()[0] -
                                    m_inference_config.get_tensor_output_size()[0]);
    }
};

class HybridNNPrePostProcessor : public anira::PrePostProcessor {
public:
    using anira::PrePostProcessor::PrePostProcessor;

    virtual void pre_process(
        std::vector<anira::RingBuffer>& input,
        std::vector<anira::BufferF>& output,
        [[maybe_unused]] anira::InferenceBackend current_inference_backend) override {
        int64_t num_batches = 0;
        int64_t num_input_samples = 0;
        int64_t num_output_samples = 0;

        bool channels_last = false;
        anira::InferenceBackend channels_last_backend = anira::InferenceBackend::CUSTOM;
#ifdef USE_TFLITE
        if (current_inference_backend == anira::InferenceBackend::TFLITE) {
            channels_last = true;
            channels_last_backend = anira::InferenceBackend::TFLITE;
        }
#endif
#ifdef USE_LITERT
        if (current_inference_backend == anira::InferenceBackend::LITERT) {
            channels_last = true;
            channels_last_backend = anira::InferenceBackend::LITERT;
        }
#endif
        if (channels_last) {
            num_batches = m_inference_config.get_tensor_input_shape(channels_last_backend)[0][0];
            num_input_samples =
                m_inference_config.get_tensor_input_shape(channels_last_backend)[0][1];
            num_output_samples =
                m_inference_config.get_tensor_output_shape(channels_last_backend)[0][1];
        } else {
            num_batches = m_inference_config.get_tensor_input_shape()[0][0];
            num_input_samples = m_inference_config.get_tensor_input_shape()[0][2];
            num_output_samples = m_inference_config.get_tensor_output_shape()[0][1];
        }
        if (
#ifdef USE_LIBTORCH
            current_inference_backend != anira::InferenceBackend::LIBTORCH &&
#endif
#ifdef USE_ONNXRUNTIME
            current_inference_backend != anira::InferenceBackend::ONNX &&
#endif
#ifdef USE_TFLITE
            current_inference_backend != anira::InferenceBackend::TFLITE &&
#endif
#ifdef USE_LITERT
            current_inference_backend != anira::InferenceBackend::LITERT &&
#endif
#ifdef USE_EXECUTORCH
            current_inference_backend != anira::InferenceBackend::EXECUTORCH &&
#endif
            current_inference_backend != anira::InferenceBackend::CUSTOM) {
            throw std::runtime_error("Invalid inference backend");
        }

        for (size_t batch = 0; batch < (size_t)num_batches; batch++) {
            size_t base_index = batch * (size_t)num_input_samples;
            pop_samples_from_buffer(input[0],
                                    output[0],
                                    (size_t)num_output_samples,
                                    (size_t)(num_input_samples - num_output_samples),
                                    base_index);
        }
    }
};
// NOLINTEND
}  // namespace user_v2

namespace {

/// The rows of a bundled model on the oracle engines (LiteRT left out, as for the gain).
Arguments without_litert(Arguments args) {
    std::erase_if(args.m_rows, [](const Row& row) { return row.m_backend == v2::LITERT; });
    std::erase_if(args.m_shapes, [](const Shapes& row) { return row.m_backend == v2::LITERT; });
    return args;
}

/// One block in place on a mono handler of `block` samples; returns the delivered count.
size_t run_in_place(v2::InferenceHandler& handler,
                    size_t k,
                    size_t block,
                    std::vector<float>& out) {
    out = anira_test::ramp(k, block);
    const size_t prev = handler.get_available_samples(0);
    const std::array<float*, 1> io{out.data()};
    const size_t delivered = handler.process(io.data(), block);
    wait_ring(handler, prev);
    return delivered;
}

/// The pipeline of a shim configuration's model with the 3.x processor `processor` (none: the
/// default fill).
anira::Pipeline pipeline_of(const v2::InferenceConfig& config,
                            const std::shared_ptr<anira::Processor>& processor) {
    anira::Pipeline pipeline;
    pipeline.add_inference(config.model_config());
    if (processor != nullptr) { pipeline.add_processor(processor); }
    return pipeline;
}

/// The windows the model of a referee takes for inference j of a signal: what the oracle runs.
using Windows = std::function<std::vector<float>(std::span<const float> signal, size_t j)>;

/// A shim handler running a 2.x user's processor, and its referee: a C handler over the same
/// model config and contract running the 3.x equivalent. Both are checked against the oracle of
/// the model run directly on its windows (anira_test::EngineOracle), one inference per block.
template <class UserProcessor>
struct Referee {
    Referee(const Arguments& args,
            uint32_t block,
            Windows windows,
            const std::shared_ptr<anira::Processor>& processor = nullptr)
        : m_windows(std::move(windows))
        , m_config(make_shim(args))
        , m_pp(m_config)
        , m_handler(m_pp, m_config, shim_context_config())
        , m_native(m_context, pipeline_of(m_config, processor)) {
        m_handler.prepare(
            v2::HostConfig(static_cast<float>(block), static_cast<float>(anira_test::k_rate)));
        EXPECT_EQ(m_native.m_status, ANIRA_OK) << m_native.m_err.message;
        EXPECT_EQ(m_native.prepare(contract_of(m_config, block)), ANIRA_OK)
            << m_native.m_err.message;
        m_face = std::make_unique<anira_test::FloatFace>(m_native.m_handler);
    }

    /// Every plan the shim has a row for, `blocks` blocks each in place on both handlers, the
    /// referee on the plan of the same engine: bit for bit. Then the referee's whole stream
    /// against the oracle: the latency priming, then per block the model of the block's plan run
    /// directly on the block's windows of the input signal.
    void expect_every_plan_matches(size_t block, size_t blocks) {
        const std::vector<anira_plan_info> plans = plans_of(m_native.m_handler);
        bool ran = false;
        size_t k = 1;
        const size_t priming = anira_test::available(m_native.m_handler);
        std::vector<float> signal;
        std::vector<float> stream;
        std::vector<uint32_t> plan_of_block;
        for (const v2::InferenceBackend backend : k_backends) {
            if (backend == v2::CUSTOM || !v2::is_available(backend) ||
                m_config.get_model_data(backend) == nullptr) {
                continue;
            }
            SCOPED_TRACE(static_cast<uint32_t>(backend));
            const auto plan = std::ranges::find_if(plans, [backend](const anira_plan_info& info) {
                return info.engine == static_cast<uint32_t>(v2::to_engine(backend).kind);
            });
            ASSERT_NE(plan, plans.end()) << "the referee has no plan of the engine";
            m_handler.set_inference_backend(backend);
            ASSERT_EQ(anira_handler_set_plan(m_native.m_handler,
                                             static_cast<uint32_t>(plan - plans.begin())),
                      ANIRA_OK);
            ran = true;
            for (size_t i = 0; i < blocks; ++i, ++k) {
                std::vector<float> c;
                const size_t n_c = run_in_place(m_handler, k, block, c);
                ASSERT_FALSE(::testing::Test::HasFatalFailure());
                std::vector<float> n = anira_test::ramp(k, block);
                signal.insert(signal.end(), n.begin(), n.end());
                plan_of_block.push_back(static_cast<uint32_t>(plan - plans.begin()));
                const std::array<float*, 1> io{n.data()};
                size_t n_n = 0;
                const size_t prev = anira_test::available(m_native.m_handler);
                ASSERT_EQ(m_face->process_inplace(io.data(), block, 0, &n_n), ANIRA_OK);
                anira_test::wait_for_block(m_native.m_handler, prev);
                ASSERT_FALSE(::testing::Test::HasFatalFailure());
                EXPECT_EQ(n_c, n_n) << "block " << k;
                EXPECT_EQ(n_n, block) << "block " << k << " missed";
                anira_test::expect_same_block(c, n, k);
                stream.insert(stream.end(), n.begin(), n.end());
            }
        }
        EXPECT_TRUE(ran) << "no engine of this build runs the model";
        expect_the_oracles_stream(priming, signal, stream, plan_of_block);
        EXPECT_EQ(m_handler.rt_error(), ANIRA_OK);
        EXPECT_EQ(anira_handler_rt_error(m_native.m_handler), ANIRA_OK);
    }

    /// The stream against the oracle: `priming` zeros, then the output of every block's
    /// inference, from the model of its plan on its windows.
    void expect_the_oracles_stream(size_t priming,
                                   const std::vector<float>& signal,
                                   const std::vector<float>& stream,
                                   const std::vector<uint32_t>& plan_of_block) {
        std::map<uint32_t, std::unique_ptr<anira_test::EngineOracle>> oracles;
        std::vector<float> expected(priming, 0.0F);
        for (size_t j = 0; j < plan_of_block.size() && expected.size() < stream.size(); ++j) {
            std::unique_ptr<anira_test::EngineOracle>& oracle = oracles[plan_of_block[j]];
            if (oracle == nullptr) {
                oracle = std::make_unique<anira_test::EngineOracle>(m_native.m_handler,
                                                                    plan_of_block[j]);
            }
            ASSERT_TRUE(oracle->ready()) << "plan " << plan_of_block[j];
            const std::vector<std::vector<float>> out = oracle->run({m_windows(signal, j)});
            ASSERT_FALSE(out.empty()) << "the oracle's inference " << j << " failed";
            expected.insert(expected.end(), out[0].begin(), out[0].end());
        }
        ASSERT_GE(expected.size(), stream.size());
        size_t wrong = 0;
        for (size_t n = 0; n < stream.size(); ++n) {
            if (std::abs(stream[n] - expected[n]) > 1e-5F) {
                if (wrong == 0) {
                    ADD_FAILURE() << "sample " << n << ": " << stream[n] << ", the oracle "
                                  << expected[n];
                }
                ++wrong;
            }
        }
        EXPECT_EQ(wrong, 0U) << "of " << stream.size() << " samples";
    }

    Windows m_windows;
    const anira_test::Context m_context;
    v2::InferenceConfig m_config;
    UserProcessor m_pp;
    v2::InferenceHandler m_handler;
    PipelineHandler m_native;
    std::unique_ptr<anira_test::FloatFace> m_face;
};

}  // namespace

// Case 3: the steerable-nafx CNN through the 2.x user's processor (a window of 15380 samples,
// 2048 of them new) on every engine of the oracle, in place: the samples of a C handler with no
// processor, whose default fill is the same window, and of the CNN itself on the windows built
// by hand (anira_test::receptive_window), run directly in the engine room.
TEST(AbiCompat, CnnMatchesThroughTheUsersProcessor) {
    if (anira_test::oracle_engines().empty()) {
        GTEST_SKIP() << "no built-in engine in this build";
    }
    Referee<user_v2::CNNPrePostProcessor> referee(
        without_litert(cnn_arguments()),
        2048,
        [](std::span<const float> signal, size_t j) {
            return anira_test::receptive_window(signal, j, 2048, 15380);
        });
    referee.expect_every_plan_matches(2048, 4);
}

// Case 4: GuitarLSTM through the 2.x user's processor, which reads the backend-qualified shape
// (the channels-last TensorFlow rows read [256, 150, 1] through the entry's layout, decision
// 8.1) and pops 256 windows of 150 samples per inference: the samples of a C handler running
// the extras' 3.x HybridNNProcessor, and of GuitarLSTM itself on the windows built by hand
// (anira_test::batched_windows), run directly in the engine room.
TEST(AbiCompat, HybridNnMatchesThroughTheUsersProcessor) {
    if (anira_test::oracle_engines().empty()) {
        GTEST_SKIP() << "no built-in engine in this build";
    }
    Referee<user_v2::HybridNNPrePostProcessor> referee(
        without_litert(hybridnn_arguments()),
        256,
        [](std::span<const float> signal, size_t j) {
            return anira_test::batched_windows(signal, j, 256, 150);
        },
        std::make_shared<HybridNNProcessor>());
    referee.expect_every_plan_matches(256, 6);
}

// Case 14: a single form carries its one slot per side: after a pop of both outputs, a single
// pop of output 0 leaves output 1's memory and ring alone (2.x resent the last pointers of
// every slot, and re-popped output 1 into the previous call's memory). A shim rule, no 2.x
// comparison.
TEST(AbiCompat, ASingleFormCarriesOneSlotPerSide) {
    v2::InferenceConfig config = make_shim(two_output_arguments());
    v2::PrePostProcessor pp(config);
    v2::InferenceHandler handler(pp, config, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    // One block in, so both output rings hold more than the pops below take.
    const std::vector<float> in = anira_test::ramp(1);
    const std::array<const float*, 1> in_ch{in.data()};
    const size_t prev = handler.get_available_samples(0);
    handler.push_data(in_ch.data(), 512);
    wait_ring(handler, prev + 512);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    std::vector<float> out0(256, -1.F);
    std::vector<float> out1(256, -1.F);
    const std::array<float*, 1> out0_ch{out0.data()};
    const std::array<float*, 1> out1_ch{out1.data()};
    const std::array<float* const*, 2> outs{out0_ch.data(), out1_ch.data()};
    std::array<size_t, 2> num_out{256, 256};
    handler.pop_data(outs.data(), num_out.data());
    EXPECT_EQ(num_out[0], 256U);
    EXPECT_EQ(num_out[1], 256U);
    const size_t ring1 = handler.get_available_samples(1);
    std::ranges::fill(out1, 7.F);
    EXPECT_EQ(handler.pop_data(out0_ch.data(), 128, 0), 128U);
    anira_test::expect_all(out1, 7.F, "output 1's memory is not written");
    EXPECT_EQ(handler.get_available_samples(1), ring1) << "output 1's ring is not popped";
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
}

// Case 15: the in-place single form on a generator (its input slot 0 is the Static parameter
// tensor, its output slot 0 the stream) stores min(count, 4) values into the processor and
// pulls the stream; the stream-sized count writes nothing past the parameters.
TEST(AbiCompat, AGeneratorSingleFormClampsTheStaticCount) {
    v2::InferenceConfig config = make_shim(generator_arguments());
    v2::PrePostProcessor pp(config);
    KernelEngine<ParamFillKernel> engine;
    v2::InferenceHandler handler(pp, config, engine, shim_context_config());
    handler.prepare(v2::HostConfig(512.F, static_cast<float>(anira_test::k_rate)));
    for (size_t block = 0; block < 8; ++block) {
        std::vector<float> buffer(512);
        for (size_t i = 0; i < buffer.size(); ++i) {
            buffer[i] = static_cast<float>(block * 1000 + i);
        }
        const std::vector<float> sent = buffer;
        const std::array<float*, 1> channels{buffer.data()};
        const size_t received = handler.process(channels.data(), 512, 0);
        EXPECT_TRUE(received == 0 || received == 512U) << "received " << received;
        for (size_t j = 0; j < 4; ++j) { EXPECT_EQ(pp.get_input(0, j), sent[j]); }
        EXPECT_EQ(pp.get_input(0, 4), 0.F) << "nothing past the tensor's four values";
    }
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
}

// ---- the M3 exit against 2.x (#347): the shim's non-real-time output and an Async render ----

namespace {

namespace offline = anira_test::offline;

/// One 2.x configuration of the oracle: its arguments, its slots as the Async twin's jobs see
/// them, its Static inputs (the shim's set through the processor), the hop.
struct ShimOracle {
    const char* m_name;
    Arguments m_args;
    offline::Layout m_layout;
    offline::Statics m_statics;
    int64_t m_hop;
    /// The Static gain the shim sets through its processor (0: none, no gain input).
    float m_gain = 0.F;
};

/// The shim's non-real-time render of one job's input: blocks of k_block through the multi
/// process entry (set_non_realtime: each waits for its inference), the input then zeros, until
/// every Streamed output holds the job's extent plus the shim's latency for it. One Stream per
/// Streamed output (1:1 with the input in every 2.x configuration here), its latency beside it.
std::vector<offline::Stream> shim_render(v2::InferenceHandler& handler,
                                         const offline::Layout& layout,
                                         const std::vector<offline::Stream>& inputs,
                                         int64_t length,
                                         std::vector<size_t>& latencies) {
    const size_t num_in = layout.m_inputs.size();
    const size_t num_out = layout.m_outputs.size();
    const auto block = static_cast<int64_t>(anira_test::k_block);
    latencies.assign(num_out, 0);
    int64_t blocks = 0;
    for (size_t o = 0; o < num_out; ++o) {
        if (layout.m_outputs[o].m_role != ANIRA_ROLE_STREAMED) { continue; }
        latencies[o] = handler.get_latency(o);
        blocks =
            std::max(blocks, (length + static_cast<int64_t>(latencies[o]) + block - 1) / block);
    }
    std::vector<offline::Stream> outputs(num_out);
    for (size_t o = 0; o < num_out; ++o) {
        if (layout.m_outputs[o].m_role == ANIRA_ROLE_STREAMED) {
            outputs[o] = offline::Stream(ANIRA_DTYPE_F32, 1, blocks * block);
        }
    }
    std::vector<std::vector<float>> in_blocks(num_in, std::vector<float>(anira_test::k_block));
    std::vector<std::vector<float>> out_blocks(num_out, std::vector<float>(anira_test::k_block));
    std::vector<const float*> in_channels(num_in);
    std::vector<float*> out_channels(num_out);
    std::vector<const float* const*> ins(num_in);
    std::vector<float* const*> outs(num_out);
    std::vector<size_t> num_in_samples(num_in, 0);
    std::vector<size_t> num_out_samples(num_out, 0);
    for (size_t i = 0; i < num_in; ++i) {
        in_channels[i] = in_blocks[i].data();
        ins[i] = &in_channels[i];
        if (layout.m_inputs[i].m_role == ANIRA_ROLE_STREAMED) {
            num_in_samples[i] = anira_test::k_block;
        }
    }
    for (size_t o = 0; o < num_out; ++o) {
        out_channels[o] = out_blocks[o].data();
        outs[o] = &out_channels[o];
        if (layout.m_outputs[o].m_role == ANIRA_ROLE_STREAMED) {
            num_out_samples[o] = anira_test::k_block;
        }
    }
    for (int64_t k = 0; k < blocks; ++k) {
        // A sentinel in every output block: a block the shim never wrote shows it.
        for (std::vector<float>& out_block : out_blocks) { std::ranges::fill(out_block, -12345.F); }
        for (size_t i = 0; i < num_in; ++i) {
            if (layout.m_inputs[i].m_role != ANIRA_ROLE_STREAMED) { continue; }
            for (int64_t n = 0; n < block; ++n) {
                const int64_t at = (k * block) + n;
                float& element = in_blocks[i][static_cast<size_t>(n)];
                element = 0.F;
                if (at < length) { std::memcpy(&element, inputs[i].at(0, at), sizeof(float)); }
            }
        }
        std::vector<size_t> want_in = num_in_samples;
        std::vector<size_t> want_out = num_out_samples;
        const size_t* delivered =
            handler.process(ins.data(), want_in.data(), outs.data(), want_out.data());
        for (size_t o = 0; o < num_out; ++o) {
            if (layout.m_outputs[o].m_role != ANIRA_ROLE_STREAMED) { continue; }
            EXPECT_EQ(delivered[o], anira_test::k_block) << "block " << k << ", output " << o;
            std::memcpy(outputs[o].at(0, k * block),
                        out_blocks[o].data(),
                        anira_test::k_block * sizeof(float));
        }
    }
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
    return outputs;
}

/// Two streams in, two out, each output with a declared latency (`latencies`), on the custom
/// row's pass-through (each output a copy of its input).
Arguments two_by_two_arguments(std::vector<size_t> latencies) {
    Arguments args;
    args.m_rows = {{v2::CUSTOM, "placeholder"}};
    args.m_shapes = {{{{1, 1, 512}, {1, 1, 512}}, {{1, 1, 512}, {1, 1, 512}}}};
    args.m_in_channels = {1, 1};
    args.m_out_channels = {1, 1};
    args.m_in_sizes = {512, 512};
    args.m_out_sizes = {512, 512};
    args.m_latencies = std::move(latencies);
    args.m_max_inference_time = 10.F;
    return args;
}

/// The 2.x configurations of the oracle: the gain fixture (the stream times the Static gain, 2),
/// an overlap model (the steerable-nafx CNN: a window of 15380 over a hop of 2048), and two
/// inputs and two outputs with declared latencies of 128 and 384 (the pass-through: a head trim
/// of -1 drops each output's own).
std::vector<ShimOracle> shim_oracles() {
    const offline::Slot streamed{.m_shape = {1, 1, -1}};
    std::vector<ShimOracle> cases;
    cases.push_back(ShimOracle{.m_name = "the gain fixture",
                               .m_args = oracle_gain_arguments(),
                               .m_layout = offline::gain_layout(),
                               .m_statics = offline::gain_statics(ANIRA_DTYPE_F32, 2.0F),
                               .m_hop = static_cast<int64_t>(anira_test::k_block),
                               .m_gain = 2.F});
    cases.push_back(ShimOracle{.m_name = "an overlap model (the steerable-nafx CNN)",
                               .m_args = without_litert(cnn_arguments()),
                               .m_layout = {.m_inputs = {streamed}, .m_outputs = {streamed}},
                               .m_statics = offline::Statics(1),
                               .m_hop = 2048});
    cases.push_back(ShimOracle{
        .m_name = "two inputs and two outputs with declared latencies",
        .m_args = two_by_two_arguments({128, 384}),
        .m_layout = {.m_inputs = {streamed, streamed}, .m_outputs = {streamed, streamed}},
        .m_statics = offline::Statics(2),
        .m_hop = static_cast<int64_t>(anira_test::k_block)});
    return cases;
}

}  // namespace

// The M3 exit against 2.x (#347): the shim's non-real-time output (set_non_realtime: every
// block waited for) equals an Async render (a head trim of -1 on every output, the tail flush on)
// of the shim's own model configuration (InferenceConfig::model_config_copy, the twin by
// construction), advanced by the shim's latency per output, sample for sample, on every plan of
// each configuration: the gain fixture, an overlap model, two inputs and two outputs with declared
// latencies; lengths on the hop, off it and shorter than a hop, two jobs of different inputs
// each, none stale.
TEST(AbiCompat, TheNonRealtimeOutputEqualsTheAsyncRender) {
    const anira_test::Context context;
    for (const ShimOracle& oracle : shim_oracles()) {
        SCOPED_TRACE(oracle.m_name);
        // The plans: the built-in rows of the configuration this build has, and the custom row.
        std::vector<std::pair<v2::InferenceBackend, std::optional<anira_engine>>> plans;
        for (const Row& row : oracle.m_args.m_rows) {
            if (row.m_backend == v2::CUSTOM) {
                plans.emplace_back(v2::CUSTOM, std::nullopt);
                continue;
            }
            for (const anira_engine engine : anira_test::oracle_engines()) {
                if (v2::to_backend(anira::EngineRef{.kind = engine, .id = {}}) == row.m_backend) {
                    plans.emplace_back(row.m_backend, engine);
                }
            }
        }
        if (plans.empty()) {
            // An overlap model without a custom row: no plan of it in a build without its
            // engines (the sanitizer trees), said so rather than passed silently.
            std::printf("[ SKIPPED  ] %s: no plan of it in this build\n", oracle.m_name);
            continue;
        }
        for (const auto& [backend, engine] : plans) {
            SCOPED_TRACE(engine.has_value() ? anira_test::engine_word(*engine) : "the custom row");
            Shim shim(oracle.m_args);
            shim.prepare();
            if (oracle.m_gain != 0.F) { shim.set_gain(oracle.m_gain); }
            shim.m_handler.set_non_realtime(true);
            shim.m_handler.set_inference_backend(backend);
            const std::vector<anira_backend_id> candidates =
                engine.has_value() ? std::vector<anira_backend_id>{anira_test::cpu_backend(*engine)}
                                   : anira_test::custom_candidates();
            anira::ModelConfig twin = shim.m_config.model_config_copy();
            if (!engine.has_value()) { twin.default_engine(anira_test::k_custom); }
            anira_test::Handler async(context, twin, candidates);
            ASSERT_EQ(async.prepare(anira_test::realtime_async_contract()), ANIRA_OK)
                << async.m_err.message;
            offline::StaleCheck stale;
            uint32_t seed = 1;
            for (const int64_t length : offline::oracle_lengths(oracle.m_hop)) {
                for (int job = 0; job < 2; ++job, ++seed) {
                    const std::string what =
                        std::to_string(length) + " elements, seed " + std::to_string(seed);
                    std::vector<offline::Stream> inputs(oracle.m_layout.m_inputs.size());
                    for (size_t i = 0; i < inputs.size(); ++i) {
                        const offline::Slot& slot = oracle.m_layout.m_inputs[i];
                        if (slot.m_role != ANIRA_ROLE_STREAMED) { continue; }
                        inputs[i] = offline::input_stream(slot,
                                                          length,
                                                          seed + (100 * static_cast<uint32_t>(i)));
                    }
                    std::vector<size_t> latencies;
                    const std::vector<offline::Stream> reference =
                        shim_render(shim.m_handler, oracle.m_layout, inputs, length, latencies);
                    const std::vector<offline::Stream> rendered =
                        offline::async_render(async.m_handler,
                                              oracle.m_layout,
                                              inputs,
                                              oracle.m_statics,
                                              length);
                    ASSERT_FALSE(::testing::Test::HasFatalFailure()) << what;
                    for (size_t o = 0; o < rendered.size(); ++o) {
                        if (oracle.m_layout.m_outputs[o].m_role != ANIRA_ROLE_STREAMED) {
                            continue;
                        }
                        const std::string output = what + ", output " + std::to_string(o);
                        offline::expect_advanced(rendered[o],
                                                 reference[o],
                                                 latencies[o],
                                                 output.c_str());
                    }
                    stale.check(rendered, what.c_str());
                    // The shim's stream starts over for the next job.
                    shim.m_handler.reset();
                }
            }
        }
    }
}
