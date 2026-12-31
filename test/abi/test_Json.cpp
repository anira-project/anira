#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "capi/ext_registry.h"
#include "capi/handles.h"
#include "fixtures.h"
#include "pair_read.h"

namespace {

struct Loaded {
    anira_model_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
    anira_status m_status = ANIRA_OK;
    Loaded(const char* text, const char* base_dir = nullptr) {
        m_status =
            anira_model_config_from_json(text, std::strlen(text), base_dir, &m_config, &m_err);
    }
    ~Loaded() { anira_model_config_destroy(m_config); }
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;
};

std::string model_text(const anira_model_config* config) {
    size_t len = 0;
    EXPECT_EQ(anira_model_config_to_json(config, nullptr, 0, &len), ANIRA_ERROR_BUFFER_TOO_SMALL);
    std::vector<char> buf(len + 1);
    EXPECT_EQ(anira_model_config_to_json(config, buf.data(), buf.size(), &len), ANIRA_OK);
    return {buf.data(), len};
}

std::string context_text(const anira_context_config* config) {
    size_t len = 0;
    EXPECT_EQ(anira_context_config_to_json(config, nullptr, 0, &len), ANIRA_ERROR_BUFFER_TOO_SMALL);
    std::vector<char> buf(len + 1);
    EXPECT_EQ(anira_context_config_to_json(config, buf.data(), buf.size(), &len), ANIRA_OK);
    return {buf.data(), len};
}

anira_status load_fails(const char* text, const char* expected_fragment) {
    anira_model_config* config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    const anira_status status =
        anira_model_config_from_json(text, std::strlen(text), nullptr, &config, &err);
    EXPECT_TRUE(ANIRA_FAILED(status)) << text;
    EXPECT_EQ(config, nullptr) << "out-parameters are written only on success";
    EXPECT_NE(std::strstr(err.message, expected_fragment), nullptr) << err.message;
    anira_model_config_destroy(config);
    return status;
}

}  // namespace

// ---- model file ------------------------------------------------------------------------------

TEST(AbiJsonModel, LoadsTheDocumentExample) {
    const Loaded m(anira_test::k_model_v3, "/base");
    ASSERT_EQ(m.m_status, ANIRA_OK) << m.m_err.message;
    const anira_model_config& cfg = *m.m_config;
    ASSERT_EQ(cfg.m_models.size(), 3u);
    EXPECT_EQ(cfg.m_models[0].m_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_EQ(cfg.m_models[0].m_path, "/base/model.onnx")
        << "relative paths resolve against base_dir";
    EXPECT_EQ(cfg.m_models[0].m_tensors.at("audio_in").m_name, "input_0")
        << "the string form of a tensor record";
    EXPECT_EQ(cfg.m_models[1].m_tensors.at("audio_in").m_name, "x") << "the object form";
    EXPECT_EQ(cfg.m_models[1].m_tensors.at("gain").m_layout,
              (std::vector<uint32_t>{0, ANIRA_AXIS_INSERT}))
        << "a layout with an inserted unit axis";
    EXPECT_TRUE(cfg.m_models[1].m_tensors.at("gain").m_name.empty());
    EXPECT_TRUE(cfg.m_models[2].m_tensors.empty()) << "no record: positional, the spec's order";
    EXPECT_EQ(cfg.m_models[1].m_engine, ANIRA_ENGINE_LIBTORCH);
    const auto* entry = cfg.m_models[1].m_ext.payload<anira::capi::EntryPayload>("entry");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->m_name, "forward_streaming");
    EXPECT_TRUE(cfg.m_models[2].is_custom());
    EXPECT_EQ(cfg.m_models[2].m_engine_id, "de.tu-berlin.coreml");
    EXPECT_EQ(cfg.m_models[2].m_path, "/abs/model.mlpackage") << "absolute paths stay";
    EXPECT_EQ(cfg.m_default_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_EQ(cfg.m_state, ANIRA_MODEL_STATELESS);
    EXPECT_EQ(cfg.m_max_instances, 4u);
    EXPECT_EQ(cfg.m_anchor, "mask_out");
    ASSERT_EQ(cfg.m_inputs.size(), 2u);
    const anira_tensor_spec& in = cfg.m_inputs[0];
    EXPECT_EQ(in.m_name, "audio_in");
    EXPECT_EQ(in.m_dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(in.m_role, ANIRA_ROLE_STREAMED);
    EXPECT_EQ(in.m_ndim, 3u);
    EXPECT_EQ(in.m_axes[1].m_tag, ANIRA_AXIS_CHANNEL);
    EXPECT_EQ(in.m_axes[1].m_extent, 2);
    EXPECT_EQ(in.m_axes[2].m_tag, ANIRA_AXIS_TIME);
    EXPECT_EQ(in.m_axes[2].m_extent, ANIRA_DYNAMIC);
    EXPECT_EQ(in.m_window_min, 2048);
    EXPECT_EQ(in.m_window_max, 8192);
    EXPECT_EQ(in.m_overlap, 1024);
    EXPECT_EQ(cfg.m_inputs[1].m_role, ANIRA_ROLE_STATIC);
    EXPECT_EQ(cfg.m_inputs[1].m_dtype, ANIRA_DTYPE_F32) << "dtype defaults to float32";
    ASSERT_EQ(cfg.m_outputs.size(), 1u);
    EXPECT_EQ(cfg.m_outputs[0].m_window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(cfg.m_outputs[0].m_latency, 512);
    EXPECT_EQ(cfg.m_outputs[0].m_ratio_num, 1);
    EXPECT_EQ(cfg.m_outputs[0].m_ratio_den, 2);
    EXPECT_FALSE(cfg.m_upgraded);
    anira_contract* legacy = nullptr;
    EXPECT_EQ(anira_model_config_take_legacy_contract(m.m_config, &legacy), ANIRA_OK);
    EXPECT_EQ(legacy, nullptr) << "a v3 document carries no legacy contract";
}

TEST(AbiJsonModel, RoundTripIsByteStable) {
    const Loaded first(anira_test::k_model_v3);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
    const std::string once = model_text(first.m_config);
    const Loaded second(once.c_str());
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
    EXPECT_EQ(model_text(second.m_config), once);
    EXPECT_NE(once.find("\"entry\": {"), std::string::npos) << "extensions are written back";
    EXPECT_NE(once.find("\"anchor\": \"mask_out\""), std::string::npos);
    EXPECT_NE(once.find("\"audio_in\": \"input_0\""), std::string::npos)
        << "a name-only record is written as a string";
    EXPECT_NE(once.find("\"gain\": {\n          \"layout\": [\n            0,\n            "
                        "\"insert\"\n          ]\n        }"),
              std::string::npos)
        << "a layout record is written as an object:\n"
        << once;
    EXPECT_NE(once.find("\"max\": \"unbounded\""), std::string::npos);
}

TEST(AbiJsonModel, BufferProtocol) {
    const Loaded m(anira_test::k_model_v3);
    ASSERT_EQ(m.m_status, ANIRA_OK);
    size_t len = 0;
    EXPECT_EQ(anira_model_config_to_json(m.m_config, nullptr, 0, &len),
              ANIRA_ERROR_BUFFER_TOO_SMALL);
    EXPECT_GT(len, 0u);
    std::vector<char> small(len);  // one byte short of the NUL
    size_t reported = 0;
    EXPECT_EQ(anira_model_config_to_json(m.m_config, small.data(), small.size(), &reported),
              ANIRA_ERROR_BUFFER_TOO_SMALL);
    EXPECT_EQ(reported, len) << "out_len is always written";
    EXPECT_EQ(anira_model_config_to_json(m.m_config, small.data(), small.size(), nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

// Declared state: "role": "state" on both halves of a pair, "state_source" on the input half
// only. The document's order is the model's: the state first on the input side, last on the
// output side.
TEST(AbiJsonModel, AStatePairRoundTrips) {
    constexpr const char* k_text = R"({
        "models": [{"engine": "anira.v2.custom", "path": "custom-processor"}],
        "inputs": [
            {"name": "h_in", "dtype": "float32", "role": "state",
             "axes": [["batch", 1], ["feature", 64]], "state_source": "h_out"},
            {"name": "audio_in", "dtype": "float32", "role": "streamed",
             "axes": [["batch", 1], ["time", 512]], "window": {"min": 512, "max": 512}}
        ],
        "outputs": [
            {"name": "audio_out", "dtype": "float32", "role": "streamed",
             "axes": [["batch", 1], ["time", 512]], "window": {"min": 512, "max": 512}},
            {"name": "h_out", "dtype": "float32", "role": "state",
             "axes": [["batch", 1], ["feature", 64]]}
        ]
    })";
    const Loaded first(k_text);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
    ASSERT_EQ(first.m_config->m_inputs.size(), 2U);
    EXPECT_EQ(first.m_config->m_inputs[0].m_role, ANIRA_ROLE_STATE);
    EXPECT_EQ(first.m_config->m_inputs[0].m_state_source, "h_out");
    EXPECT_EQ(first.m_config->m_outputs[1].m_role, ANIRA_ROLE_STATE);
    EXPECT_TRUE(first.m_config->m_outputs[1].m_state_source.empty());

    const std::string once = model_text(first.m_config);
    EXPECT_NE(once.find("\"role\": \"state\""), std::string::npos) << once;
    EXPECT_NE(once.find("\"state_source\": \"h_out\""), std::string::npos) << once;
    EXPECT_EQ(once.find("\"state_source\""), once.rfind("\"state_source\""))
        << "written once, on the input half:\n"
        << once;
    const Loaded second(once.c_str());
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
    EXPECT_EQ(second.m_config->m_inputs[0].m_state_source, "h_out");
    EXPECT_EQ(model_text(second.m_config), once);

    // A source set from C is the same member.
    anira_tensor_spec* spec = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_tensor_spec_create("h_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE, &spec, &err),
              ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_set_state_source(spec, "h_out"), ANIRA_OK);
    EXPECT_EQ(spec->m_state_source, "h_out");
    anira_tensor_spec_destroy(spec);
}

// A Streamed tensor's window is optional, and both cases round-trip: a window is written back
// exactly when it was declared. The window a validation derives for "audio_in" (its Time extent)
// lives in the derived form only, so the file written back still declares none; an overlap
// without a window, which validation refuses, is kept as it was read.
TEST(AbiJsonModel, AWindowIsWrittenBackExactlyWhenDeclared) {
    constexpr const char* k_text = R"({
        "models": [{"engine": "anira.v2.custom", "path": "custom-processor"}],
        "inputs": [
            {"name": "audio_in", "dtype": "float32", "role": "streamed",
             "axes": [["batch", 1], ["time", 512]]}
        ],
        "outputs": [
            {"name": "audio_out", "dtype": "float32", "role": "streamed",
             "axes": [["batch", 1], ["time", 512]], "window": {"min": 512, "max": 512},
             "overlap": 0},
            {"name": "env", "dtype": "float32", "role": "streamed",
             "axes": [["batch", 1], ["time", "dynamic"]], "overlap": 64}
        ]
    })";
    const Loaded first(k_text);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
    const anira_model_config& cfg = *first.m_config;
    EXPECT_FALSE(cfg.m_inputs[0].window_declared());
    EXPECT_TRUE(cfg.m_outputs[0].window_declared());
    EXPECT_FALSE(cfg.m_outputs[1].window_declared());
    EXPECT_EQ(cfg.m_outputs[1].m_overlap, 64);
    int64_t window_min = -1;
    int64_t window_max = -1;
    int64_t overlap = -1;
    ASSERT_EQ(anira_tensor_spec_window(&cfg.m_inputs[0], &window_min, &window_max, &overlap),
              ANIRA_OK);
    EXPECT_EQ(window_min, 0);
    EXPECT_EQ(window_max, 0);
    EXPECT_EQ(overlap, 0);

    const std::string once = model_text(first.m_config);
    const auto count = [&once](const char* key) {
        size_t found = 0;
        for (size_t at = once.find(key); at != std::string::npos; at = once.find(key, at + 1)) {
            ++found;
        }
        return found;
    };
    EXPECT_EQ(count("\"window\""), 1U) << "audio_out's alone:\n" << once;
    EXPECT_EQ(count("\"overlap\""), 2U) << "audio_out's beside its window, env's alone:\n" << once;
    EXPECT_NE(once.find("\"overlap\": 64"), std::string::npos) << once;
    const Loaded second(once.c_str());
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
    EXPECT_FALSE(second.m_config->m_inputs[0].window_declared());
    EXPECT_TRUE(second.m_config->m_outputs[0].window_declared());
    EXPECT_EQ(model_text(second.m_config), once);
}

// What one inference accepts, in a model file (D3, D4): a Buffer tensor's window on a dynamic
// Time axis, a window quantum, and a data-dependent output axis by its word. Each is read into the
// spec, written back as it was declared and reads back the same.
TEST(AbiJsonModel, TheDeclarationsOfOneInferenceRoundTrip) {
    constexpr const char* k_text = R"({
        "models": [{"engine": "onnxruntime", "path": "detector.onnx"}],
        "inputs": [
            {"name": "tokens", "dtype": "int64", "role": "buffer",
             "axes": [["batch", 1], ["time", "dynamic"]], "window": {"min": 1, "max": 512},
             "window_quantum": 8},
            {"name": "audio", "dtype": "float32", "role": "streamed",
             "axes": [["time", "dynamic"]], "window_quantum": 128}
        ],
        "outputs": [
            {"name": "boxes", "dtype": "float32", "role": "buffer",
             "axes": [["batch", 1], ["any", "data_dependent"], ["feature", 6]]}
        ],
        "anchor": "tokens"
    })";
    const Loaded first(k_text);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
    const anira_model_config& cfg = *first.m_config;
    EXPECT_TRUE(cfg.m_inputs[0].window_declared());
    EXPECT_EQ(cfg.m_inputs[0].m_window_max, 512);
    EXPECT_EQ(anira_tensor_spec_window_quantum(&cfg.m_inputs[0]), 8);
    EXPECT_FALSE(cfg.m_inputs[1].window_declared());
    EXPECT_EQ(anira_tensor_spec_window_quantum(&cfg.m_inputs[1]), 128);
    EXPECT_EQ(cfg.m_outputs[0].m_axes[1].m_extent, ANIRA_DATA_DEPENDENT);

    const std::string once = model_text(first.m_config);
    EXPECT_NE(once.find("\"window_quantum\": 8"), std::string::npos) << once;
    EXPECT_NE(once.find("\"window_quantum\": 128"), std::string::npos) << once;
    EXPECT_NE(once.find("\"data_dependent\""), std::string::npos) << once;
    EXPECT_NE(once.find("\"max\": 512"), std::string::npos) << "the Buffer's window:\n" << once;
    const Loaded second(once.c_str());
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
    EXPECT_EQ(model_text(second.m_config), once);

    // A Buffer's overlap without a window, which validation refuses, is kept as it was read.
    const Loaded overlapped(R"({"inputs": [{"name": "clip", "role": "buffer",
                                           "axes": [["time", 64]], "overlap": 16}]})");
    ASSERT_EQ(overlapped.m_status, ANIRA_OK) << overlapped.m_err.message;
    const std::string kept = model_text(overlapped.m_config);
    EXPECT_NE(kept.find("\"overlap\": 16"), std::string::npos) << kept;
    EXPECT_EQ(kept.find("\"window\""), std::string::npos) << kept;
}

TEST(AbiJsonModel, StateSourceRejectionsNameTheKeyPath) {
    // The pairing is stated on the input: the key on an output spec is refused where it stands.
    EXPECT_EQ(load_fails(R"({"outputs": [{"name": "h_out", "role": "state",
                                          "state_source": "h_out"}]})",
                         "outputs[0].state_source"),
              ANIRA_ERROR_JSON);
    // The name is a string.
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "h_in", "role": "state", "state_source": 3}]})",
                         "inputs[0].state_source"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(
        load_fails(R"({"inputs": [{"name": "h_in", "role": "state", "state_source": ["h_out"]}]})",
                   "inputs[0].state_source"),
        ANIRA_ERROR_JSON);
}

// The "provider" key beside "engine" pins the entry: the enum's spelling to its value ("cpu"
// to the CPU path), any other word to a custom provider's name, no key to a neutral entry
// (ANIRA_PROVIDER_NONE), "default" and "none" refused as no provider's name; to_json writes the
// key back, so the pin survives a round trip and two entries of one engine may
// differ in it alone. The pair is two keys: a ':' in the engine word is refused naming the key.
TEST(AbiJsonModel, AProviderKeyPinsTheEntry) {
    const Loaded loaded(R"({"models": [
        {"engine": "executorch", "provider": "coreml", "path": "net.coreml.pte"},
        {"engine": "executorch", "provider": "com.example.npu", "path": "net.npu.pte"},
        {"engine": "com.example.engine", "provider": "fast", "path": "net.bin"},
        {"engine": "onnxruntime", "provider": "cpu", "path": "net.onnx"},
        {"engine": "libtorch", "path": "net.pt"}]})");
    ASSERT_EQ(loaded.m_status, ANIRA_OK) << loaded.m_err.message;
    const anira_model_config* config = loaded.m_config;
    EXPECT_EQ(anira_test::model_engine(config, 0),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_EXECUTORCH, ""}));
    EXPECT_EQ(anira_test::model_provider(config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_COREML, ""}));
    EXPECT_EQ(anira_test::model_provider(config, 1),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_CUSTOM, "com.example.npu"}));
    EXPECT_EQ(anira_test::model_engine(config, 2),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_CUSTOM, "com.example.engine"}));
    EXPECT_EQ(anira_test::model_provider(config, 2),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_CUSTOM, "fast"}));
    EXPECT_EQ(anira_test::model_provider(config, 3),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_CPU, ""}))
        << "\"cpu\" pins the entry to the CPU path";
    EXPECT_EQ(anira_test::model_provider(config, 4),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}));
    const std::string text = model_text(loaded.m_config);
    EXPECT_NE(text.find("\"engine\": \"executorch\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"provider\": \"coreml\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"provider\": \"com.example.npu\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"provider\": \"fast\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"provider\": \"cpu\""), std::string::npos) << text;
    EXPECT_EQ(text.find("\"provider\": \"none\""), std::string::npos)
        << "a neutral entry carries no provider key:\n"
        << text;
    const Loaded again(text.c_str());
    ASSERT_EQ(again.m_status, ANIRA_OK) << again.m_err.message;
    EXPECT_EQ(model_text(again.m_config), text);
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "executorch:coreml", "path": "x"}]})",
                         "models[0].engine"),
              ANIRA_ERROR_JSON)
        << "a suffix on the engine word: the pair is two keys";
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "executorch", "provider": "", "path": "x"}]})",
                         "models[0].provider"),
              ANIRA_ERROR_JSON)
        << "an empty provider";
    for (const char* reserved : {"default", "none"}) {
        const std::string json =
            std::string(R"({"models": [{"engine": "executorch", "provider": ")") + reserved +
            R"(", "path": "x"}]})";
        EXPECT_EQ(load_fails(json.c_str(), "is no provider's name"), ANIRA_ERROR_JSON)
            << reserved << ": no provider's name (no key is a neutral entry, \"cpu\" the CPU path)";
    }
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "foo", "provider": "coreml", "path": "x"}]})",
                         "models[0].engine"),
              ANIRA_ERROR_JSON)
        << "the engine word is checked as before";
}

TEST(AbiJsonModel, RejectionsNameTheKeyPath) {
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "foo", "path": "x"}]})", "models[0].engine"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"models": [{"path": "x"}]})", "models[0].engine"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "a", "role": "weird"}]})", "inputs[0].role"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(
        load_fails(R"({"inputs": [{"name": "a", "axes": [["time", 0]]}]})", "inputs[0].axes[0][1]"),
        ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "a", "axes": [["sideways", 1]]}]})",
                         "inputs[0].axes[0][0]"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"outputs": [{"name": "a", "axes": [["any", "data-dependent"]]}]})",
                         R"(an extent is a positive integer, "dynamic" or "data_dependent")"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"outputs": [{"name": "a", "axes": [["any", -2]]}]})",
                         "outputs[0].axes[0][1]"),
              ANIRA_ERROR_JSON)
        << "the markers are words, never the C values";
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "a", "window_quantum": -1}]})",
                         "inputs[0].window_quantum"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "a", "window_quantum": 1.5}]})",
                         "inputs[0].window_quantum"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"inputs": [{"name": "a", "latency": 3}]})", "inputs[0].latency"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"inputs": [{"role": "streamed"}]})", "inputs[0].name"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"anchor": "nope"})", "anchor"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"anchor": {"output": "x"}})", "anchor"), ANIRA_ERROR_JSON)
        << "the anchor is a bare canonical name";
    EXPECT_EQ(
        load_fails(R"({"inputs": [{"name": "a"}], "outputs": [{"name": "a"}]})", "outputs[0].name"),
        ANIRA_ERROR_JSON)
        << "canonical names are unique across both sides";
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m",
                             "tensor_names": {"a": "b"}}]})",
                         "models[0].tensor_names"),
              ANIRA_ERROR_JSON)
        << "the pre-release key is refused by name, never read as an extension";
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m",
                             "tensors": {"a": {"layout": [0, 0]}}}]})",
                         "models[0].tensors.a.layout"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m",
                             "tensors": {"a": {"layout": [0, "flip"]}}}]})",
                         "models[0].tensors.a.layout[1]"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m",
                             "tensors": {"a": {"nam": "x"}}}]})",
                         "models[0].tensors.a.nam"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m", "tensors": {"a": {}}}]})",
                         "models[0].tensors.a"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"models": [{"engine": "tflite", "path": "m", "tensors": {"a": ""}}]})",
                         "models[0].tensors.a"),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"max_instances": 0})", "max_instances"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"state": 1})", "state"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails("{not json", "malformed"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails("[1, 2]", "not a JSON object"), ANIRA_ERROR_JSON);
    EXPECT_EQ(load_fails(R"({"mystery": 3})", "mystery"), ANIRA_ERROR_JSON)
        << "a non-object unknown key cannot be an extension";
    EXPECT_EQ(
        load_fails(
            R"({"models": [{"engine": "libtorch", "path": "x", "entry": {"version": 2, "name": "f"}}]})",
            "version 2"),
        ANIRA_ERROR_EXTENSION_VERSION);
}

TEST(AbiJsonModel, UnknownObjectKeysAreStoredAsExtensions) {
    const Loaded m(
        R"({"models": [{"engine": "onnxruntime", "path": "x", "ort_session": {"graph_capture": true}}], "mystery": {"a": 1}})");
    ASSERT_EQ(m.m_status, ANIRA_OK) << m.m_err.message;
    const anira::capi::ExtSlot* slot = m.m_config->m_ext.find("mystery");
    ASSERT_NE(slot, nullptr);
    EXPECT_FALSE(slot->known());
    const anira::capi::ExtSlot* row = m.m_config->m_models[0].m_ext.find("ort_session");
    ASSERT_NE(row, nullptr);
    EXPECT_FALSE(row->known());
    const std::string text = model_text(m.m_config);
    EXPECT_NE(text.find("\"graph_capture\": true"), std::string::npos)
        << "unknown text is written back verbatim";
}

TEST(AbiJsonModel, FromFileUsesTheFilesDirectoryAsBaseDir) {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "anira-abi-json-test";
    std::filesystem::create_directories(dir);
    const std::filesystem::path file = dir / "model.json";
    {
        std::ofstream out(file);
        out << R"({"models": [{"engine": "onnxruntime", "path": "sub/m.onnx"}]})";
    }
    anira_model_config* config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_model_config_from_json_file(file.string().c_str(), &config, &err), ANIRA_OK)
        << err.message;
    // Resolved paths are joined in generic form: forward slashes on every platform.
    EXPECT_EQ(config->m_models[0].m_path,
              (dir / "sub" / "m.onnx").lexically_normal().generic_string());
    anira_model_config_destroy(config);
    config = nullptr;
    EXPECT_EQ(
        anira_model_config_from_json_file((dir / "missing.json").string().c_str(), &config, &err),
        ANIRA_ERROR_NO_SUCH_FILE);
    EXPECT_EQ(config, nullptr);
    EXPECT_NE(std::strstr(err.message, "missing.json"), nullptr);
    std::filesystem::remove_all(dir);
}

// ---- context file ----------------------------------------------------------------------------

TEST(AbiJsonContext, LoadsTheDocumentExampleAndRoundTrips) {
    anira_context_config* context_config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_context_config_from_json(anira_test::k_context_v3,
                                             std::strlen(anira_test::k_context_v3),
                                             &context_config,
                                             &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(context_config->m_realtime_threads, 0u) << "0 = bring your own threads";
    EXPECT_EQ(context_config->m_realtime_idle_wait, ANIRA_WAIT_SPIN_BACKOFF);
    EXPECT_EQ(context_config->m_normal_threads, ANIRA_THREADS_SHARED) << "the word \"shared\"";
    EXPECT_FALSE(context_config->m_normal_idle_wait.has_value()) << "unset";
    EXPECT_EQ(context_config->m_log_level, ANIRA_LOG_WARNING);
    EXPECT_EQ(context_config->m_log_drain, ANIRA_LOG_DRAIN_THREAD);
    EXPECT_EQ(context_config->m_queue_capacity, 512u);
    ASSERT_TRUE(context_config->m_cuda.has_value());
    const anira_cuda_desc cuda = context_config->m_cuda.value_or(anira_cuda_desc{});
    EXPECT_EQ(cuda.device, 1);
    EXPECT_EQ(cuda.pinned_pool_limit, 67108864u);
    EXPECT_EQ(cuda.ownership, static_cast<uint32_t>(ANIRA_OWNERSHIP_OWNED))
        << "JSON blocks are owned";
    ASSERT_TRUE(context_config->m_vulkan.has_value());
    EXPECT_EQ(context_config->m_vulkan.value_or(anira_vulkan_desc{}).device_index, 2);
    EXPECT_EQ(context_config->m_vulkan.value_or(anira_vulkan_desc{}).queue_family, 3u);
    EXPECT_TRUE(context_config->m_metal.has_value());
    ASSERT_TRUE(context_config->m_gl.has_value());
    EXPECT_EQ(context_config->m_gl.value_or(anira_gl_desc{}).threads,
              static_cast<uint32_t>(ANIRA_GL_CALLER_THREAD));
    EXPECT_FALSE(context_config->m_d3d12.has_value());
    EXPECT_FALSE(context_config->m_upgraded);
    const std::string once = context_text(context_config);
    anira_context_config* again = nullptr;
    ASSERT_EQ(anira_context_config_from_json(once.c_str(), once.size(), &again, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(context_text(again), once);
    anira_context_config_destroy(again);
    anira_context_config_destroy(context_config);
}

TEST(AbiJsonContext, AVulkanDeviceIndexSetFromCSurvivesToJson) {
    anira_context_config* context_config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_context_config_create(&context_config, &err), ANIRA_OK) << err.message;
    anira_vulkan_desc vulkan = ANIRA_VULKAN_DESC_INIT;
    vulkan.queue_family = 3;
    vulkan.device_index = 2;
    ASSERT_EQ(anira_context_config_set_vulkan(context_config, &vulkan), ANIRA_OK);
    const std::string text = context_text(context_config);
    EXPECT_NE(text.find("\"device\""), std::string::npos) << "the JSON key stays vulkan.device";
    anira_context_config* again = nullptr;
    ASSERT_EQ(anira_context_config_from_json(text.c_str(), text.size(), &again, &err), ANIRA_OK)
        << err.message;
    const anira_vulkan_desc loaded = again->m_vulkan.value_or(anira_vulkan_desc{});
    EXPECT_EQ(loaded.device_index, 2) << "the slot the C setter filled, through to_json and back";
    EXPECT_EQ(loaded.queue_family, 3u);
    EXPECT_EQ(context_text(again), text);
    anira_context_config_destroy(again);
    anira_context_config_destroy(context_config);
}

TEST(AbiJsonContext, Rejections) {
    const char* npu = R"({"npu": {"plugins": "/opt"}})";
    const std::vector<std::pair<const char*, const char*>> cases = {
        {R"({"log_level": "warning"})", "version 2"},
        {R"({"log": {"colour": "blue"}})", "log.colour"},
        {R"({"cuda": {"foo": 1}})", "cuda.foo"},
        {R"({"realtime_idle_wait": "nap"})", "realtime_idle_wait"},
        {R"({"normal_idle_wait": "nap"})", "normal_idle_wait"},
        {R"({"realtime_threads": -1})", "realtime_threads"},
        {R"({"normal_threads": "all"})", "normal_threads"},
        {R"({"num_threads": 2})", R"("num_threads" is now "realtime_threads")"},
        {R"({"wait_strategy": "blocking"})", R"("wait_strategy" is now "realtime_idle_wait")"},
        {R"({"gl": {"threads": "many"}})", "gl.threads"},
    };
    for (const auto& [text, fragment] : cases) {
        anira_context_config* context_config = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_context_config_from_json(text, std::strlen(text), &context_config, &err),
                  ANIRA_ERROR_JSON)
            << text;
        EXPECT_EQ(context_config, nullptr);
        EXPECT_NE(std::strstr(err.message, fragment), nullptr) << err.message;
    }
    anira_context_config* context_config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_context_config_from_json(npu, std::strlen(npu), &context_config, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_NE(context_config->m_ext.find("npu"), nullptr)
        << "unknown keys are extensions that fail prepare by name";
    anira_context_config_destroy(context_config);
}

// The four keys of the two thread groups round-trip: a count, 0 or "shared" for a group, an idle
// wait for a group that has threads; ANIRA_THREADS_AUTO and an idle wait never set are the keys
// left out, so the text reads back as the config it came from.
TEST(AbiJsonContext, TheThreadGroupsRoundTrip) {
    for (const char* text : {
             R"({"realtime_threads": 3, "realtime_idle_wait": "spin_backoff", "normal_threads": 2,
                 "normal_idle_wait": "blocking"})",
             R"({"realtime_threads": "shared", "normal_threads": 4,
                 "normal_idle_wait": "spin_backoff"})",
             R"({"realtime_threads": 0, "realtime_idle_wait": "blocking",
                 "normal_threads": "shared"})",
             R"({"normal_threads": 0})",
             R"({})",
         }) {
        SCOPED_TRACE(text);
        anira_context_config* config = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err), ANIRA_OK)
            << err.message;
        const std::string once = context_text(config);
        anira_context_config* again = nullptr;
        ASSERT_EQ(anira_context_config_from_json(once.c_str(), once.size(), &again, &err), ANIRA_OK)
            << err.message;
        EXPECT_EQ(context_text(again), once);
        EXPECT_EQ(again->m_realtime_threads, config->m_realtime_threads);
        EXPECT_EQ(again->m_normal_threads, config->m_normal_threads);
        EXPECT_EQ(again->m_realtime_idle_wait, config->m_realtime_idle_wait);
        EXPECT_EQ(again->m_normal_idle_wait, config->m_normal_idle_wait);
        const bool shared = config->m_realtime_threads == ANIRA_THREADS_SHARED ||
                            config->m_normal_threads == ANIRA_THREADS_SHARED;
        EXPECT_EQ(once.find("\"shared\"") != std::string::npos, shared) << once;
        EXPECT_EQ(once.find("realtime_threads") != std::string::npos,
                  config->m_realtime_threads != ANIRA_THREADS_AUTO)
            << once;
        anira_context_config_destroy(again);
        anira_context_config_destroy(config);
    }
    // The values themselves.
    const char* text = R"({"realtime_threads": "shared", "normal_threads": 4,
                           "normal_idle_wait": "spin_backoff"})";
    anira_context_config* config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira_context_config_realtime_threads(config), ANIRA_THREADS_SHARED);
    EXPECT_EQ(anira_context_config_normal_threads(config), 4U);
    EXPECT_EQ(anira_context_config_normal_idle_wait(config), ANIRA_WAIT_SPIN_BACKOFF);
    anira_context_config_destroy(config);
}

// The context file refuses what anira_context_create refuses, with ANIRA_ERROR_CONFIG naming the
// settings: both groups "shared", and an idle wait beside a "shared" group.
TEST(AbiJsonContext, TheThreadGroupsThatCannotRunAreRefused) {
    for (const auto& [text, fragment] : std::vector<std::pair<const char*, const char*>>{
             {R"({"realtime_threads": "shared", "normal_threads": "shared"})", "both"},
             {R"({"realtime_threads": "shared", "realtime_idle_wait": "blocking"})",
              "realtime_idle_wait is set"},
             {R"({"normal_idle_wait": "spin_backoff", "normal_threads": "shared"})",
              "normal_idle_wait is set"},
         }) {
        SCOPED_TRACE(text);
        anira_context_config* config = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err),
                  ANIRA_ERROR_CONFIG);
        EXPECT_EQ(config, nullptr);
        EXPECT_NE(std::strstr(err.message, fragment), nullptr) << err.message;
    }
}

// The two thread policies round-trip: "priority" by word, the "linux" and "apple" blocks, every
// key left out AUTO; the writer writes what was set alone, so the text reads back as the config it
// came from, and a policy left AUTO writes no key.
TEST(AbiJsonContext, TheThreadPoliciesRoundTrip) {
    for (const char* text : {
             R"({"realtime_thread_policy": {"priority": "realtime", "linux": {"fifo_priority": 4,
                 "nice": -10}, "apple": {"computation_ms": 2.5, "constraint_ms": 5,
                 "period_ms": 10}}, "normal_thread_policy": {"priority": "low",
                 "apple": {"relative_priority": -3}}})",
             R"({"realtime_thread_policy": {"priority": "very_high"},
                 "normal_thread_policy": {"priority": "background", "linux": {"nice": 19}}})",
             R"({"realtime_thread_policy": {"priority": "high"}})",
             R"({"normal_thread_policy": {"linux": {"nice": 0}}})",
             R"({"realtime_thread_policy": {}})",
         }) {
        SCOPED_TRACE(text);
        anira_context_config* config = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err), ANIRA_OK)
            << err.message;
        const std::string once = context_text(config);
        anira_context_config* again = nullptr;
        ASSERT_EQ(anira_context_config_from_json(once.c_str(), once.size(), &again, &err), ANIRA_OK)
            << err.message;
        EXPECT_EQ(context_text(again), once);
        for (const auto& [first_set, second_set] :
             {std::pair{&config->m_realtime_thread_policy, &again->m_realtime_thread_policy},
              std::pair{&config->m_normal_thread_policy, &again->m_normal_thread_policy}}) {
            ASSERT_EQ(first_set->has_value(), second_set->has_value());
            if (!first_set->has_value() || !second_set->has_value()) { continue; }
            const anira_thread_policy* first = &**first_set;
            const anira_thread_policy* second = &**second_set;
            EXPECT_EQ(first->priority, second->priority);
            EXPECT_EQ(first->linux_fifo_priority, second->linux_fifo_priority);
            EXPECT_EQ(first->linux_nice, second->linux_nice);
            EXPECT_EQ(first->apple_computation_ms, second->apple_computation_ms);
            EXPECT_EQ(first->apple_constraint_ms, second->apple_constraint_ms);
            EXPECT_EQ(first->apple_period_ms, second->apple_period_ms);
            EXPECT_EQ(first->apple_relative_priority, second->apple_relative_priority);
        }
        anira_context_config_destroy(again);
        anira_context_config_destroy(config);
    }
    // The values themselves, and the empty object as a policy set with every field AUTO (written
    // back as one, as an idle wait set to its default is).
    const char* text = R"({"realtime_thread_policy": {"priority": "realtime", "linux":
                           {"fifo_priority": 9, "nice": -4}, "apple": {"computation_ms": 2.5,
                           "constraint_ms": 5, "period_ms": 10}},
                           "normal_thread_policy": {"priority": "low", "apple":
                           {"relative_priority": -3}}})";
    anira_context_config* config = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err), ANIRA_OK)
        << err.message;
    anira_thread_policy realtime = ANIRA_THREAD_POLICY_INIT;
    ASSERT_EQ(anira_context_config_realtime_thread_policy(config, &realtime), ANIRA_OK);
    EXPECT_EQ(realtime.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_REALTIME));
    EXPECT_EQ(realtime.linux_fifo_priority, 9);
    EXPECT_EQ(realtime.linux_nice, -4);
    EXPECT_EQ(realtime.apple_computation_ms, 2.5);
    EXPECT_EQ(realtime.apple_constraint_ms, 5.0);
    EXPECT_EQ(realtime.apple_period_ms, 10.0);
    EXPECT_EQ(realtime.apple_relative_priority, 0);
    anira_thread_policy normal = ANIRA_THREAD_POLICY_INIT;
    ASSERT_EQ(anira_context_config_normal_thread_policy(config, &normal), ANIRA_OK);
    EXPECT_EQ(normal.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_LOW));
    EXPECT_EQ(normal.linux_nice, ANIRA_NICE_AUTO);
    EXPECT_EQ(normal.apple_relative_priority, -3);
    anira_context_config_destroy(config);
    const char* empty = R"({"realtime_thread_policy": {}})";
    ASSERT_EQ(anira_context_config_from_json(empty, std::strlen(empty), &config, &err), ANIRA_OK)
        << err.message;
    ASSERT_TRUE(config->m_realtime_thread_policy.has_value());
    EXPECT_NE(context_text(config).find("realtime_thread_policy"), std::string::npos);
    EXPECT_EQ(context_text(config).find("normal_thread_policy"), std::string::npos) << "never set";
    anira_context_config_destroy(config);
}

// The context file refuses what anira_context_create refuses in a thread policy, with
// ANIRA_ERROR_CONFIG naming the field (anira_context_create's own text), and a policy that is no
// policy with ANIRA_ERROR_JSON naming the key.
TEST(AbiJsonContext, TheThreadPoliciesThatCannotApplyAreRefused) {
    for (const auto& [text, status, fragment] :
         std::vector<std::tuple<const char*, anira_status, const char*>>{
             {R"({"realtime_thread_policy": {"linux": {"fifo_priority": 100}}})",
              ANIRA_ERROR_CONFIG,
              "realtime_thread_policy.linux_fifo_priority 100 is outside 1 to 99"},
             {R"({"normal_thread_policy": {"linux": {"fifo_priority": 2}}})",
              ANIRA_ERROR_CONFIG,
              "normal_thread_policy.linux_fifo_priority 2 is read by the realtime level only"},
             {R"({"realtime_thread_policy": {"priority": "low"}})",
              ANIRA_ERROR_CONFIG,
              "realtime_thread_policy.priority low is not above normal_thread_policy.priority "
              "normal"},
             {R"({"realtime_threads": "shared", "realtime_thread_policy": {"priority": "low"}})",
              ANIRA_ERROR_CONFIG,
              "realtime_thread_policy is set for realtime_threads ANIRA_THREADS_SHARED"},
             {R"({"normal_threads": "shared", "normal_thread_policy": {}})",
              ANIRA_ERROR_CONFIG,
              "normal_thread_policy is set for normal_threads ANIRA_THREADS_SHARED"},
             {R"({"realtime_thread_policy": {"apple": {"constraint_ms": 5000}}})",
              ANIRA_ERROR_CONFIG,
              "apple_constraint_ms 5000 ms is above 4294 ms"},
             {R"({"realtime_thread_policy": {"apple": {"computation_ms": 60}}})",
              ANIRA_ERROR_CONFIG,
              "apple_computation_ms 60 is outside 0.05 to 50 ms"},
             {R"({"realtime_thread_policy": {"priority": "auto"}})",
              ANIRA_ERROR_JSON,
              R"("auto" is not one of)"},
             {R"({"realtime_thread_policy": {"level": "low"}})",
              ANIRA_ERROR_JSON,
              "realtime_thread_policy.level: unknown thread policy key"},
             {R"({"normal_thread_policy": {"linux": {"rtprio": 4}}})",
              ANIRA_ERROR_JSON,
              "normal_thread_policy.linux.rtprio: unknown linux key"},
             {R"({"normal_thread_policy": {"apple": {"qos": 1}}})",
              ANIRA_ERROR_JSON,
              "normal_thread_policy.apple.qos: unknown apple key"},
             {R"({"normal_thread_policy": {"linux": {"nice": 4294967296}}})",
              ANIRA_ERROR_JSON,
              "normal_thread_policy.linux.nice: a 32-bit integer is required"},
             {R"({"normal_thread_policy": "low"})",
              ANIRA_ERROR_JSON,
              "normal_thread_policy: an object is required"},
         }) {
        SCOPED_TRACE(text);
        anira_context_config* config = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_context_config_from_json(text, std::strlen(text), &config, &err), status);
        EXPECT_EQ(config, nullptr);
        EXPECT_NE(std::strstr(err.message, fragment), nullptr) << err.message;
    }
}

// ---- contract file ---------------------------------------------------------------------------

TEST(AbiJsonContract, HardAndAsyncFiles) {
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_from_json(anira_test::k_contract_hard_v3,
                                       std::strlen(anira_test::k_contract_hard_v3),
                                       &hard,
                                       &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira_contract_get_kind(hard), ANIRA_CONTRACT_HARD);
    EXPECT_EQ(hard->hard()->m_host_block_max, 512u);
    EXPECT_EQ(hard->hard()->m_host_rate, 48000.0);
    EXPECT_EQ(hard->hard()->m_budget, ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(hard->hard()->m_warmup, ANIRA_WARMUP_UNTIL_STABLE);
    EXPECT_EQ(hard->m_edge_cost, ANIRA_EDGE_UNKNOWN) << "no edge_cost key: no limit";
    anira_contract_destroy(hard);

    anira_contract* async_contract = nullptr;
    ASSERT_EQ(anira_contract_from_json(anira_test::k_contract_async_v3,
                                       std::strlen(anira_test::k_contract_async_v3),
                                       &async_contract,
                                       &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira_contract_get_kind(async_contract), ANIRA_CONTRACT_ASYNC);
    EXPECT_DOUBLE_EQ(async_contract->asynchronous()->m_deadline_ms, 33.3);
    EXPECT_EQ(async_contract->asynchronous()->m_on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(async_contract->asynchronous()->m_parallel, 2u);
    EXPECT_EQ(async_contract->asynchronous()->m_max_tickets, 3u);
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, 48000);
    EXPECT_EQ(async_contract->m_edge_cost, ANIRA_EDGE_ZERO_COPY);
    anira_contract_destroy(async_contract);

    // The bound itself is taken.
    const char* bound_text = R"({"async": {"window_max": 9007199254740991}})";
    ASSERT_EQ(anira_contract_from_json(bound_text, std::strlen(bound_text), &async_contract, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, (int64_t{1} << 53) - 1);
    anira_contract_destroy(async_contract);

    // The host's block maximum: a positive count; absent, none.
    const char* block_text = R"({"async": {"host_block_max": 1024}})";
    ASSERT_EQ(anira_contract_from_json(block_text, std::strlen(block_text), &async_contract, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(async_contract->asynchronous()->m_host_block_max, 1024);
    anira_contract_destroy(async_contract);

    // The host's limit spells no limit as a spec window's maximum does; absent, none.
    for (const char* text : {R"({"async": {"window_max": "unbounded"}})", R"({"async": {}})"}) {
        ASSERT_EQ(anira_contract_from_json(text, std::strlen(text), &async_contract, &err),
                  ANIRA_OK)
            << err.message;
        EXPECT_EQ(async_contract->asynchronous()->m_window_max, ANIRA_UNBOUNDED) << text;
        anira_contract_destroy(async_contract);
    }

    const char* explicit_text =
        R"({"hard": {"budget": {"ms": 1.8}, "warmup": {"fixed": 200}, "on_miss": "zeros"}})";
    ASSERT_EQ(anira_contract_from_json(explicit_text, std::strlen(explicit_text), &hard, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(hard->hard()->m_budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_DOUBLE_EQ(hard->hard()->m_budget_ms, 1.8);
    EXPECT_EQ(hard->hard()->m_warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(hard->hard()->m_warmup_iterations, 200u);
    EXPECT_EQ(hard->hard()->m_on_miss, ANIRA_MISS_ZEROS);
    EXPECT_EQ(hard->hard()->m_host_block_max, 0u)
        << "the host-block keys are optional; the host patches them";
    anira_contract_destroy(hard);
}

// A contract file's "edge_cost" takes one word per edge class, in the enum's order of cost:
// nothing moves, a copy within one domain, a crossing within unified memory, any crossing.
TEST(AbiJsonContract, TheEdgeCostWordsNameTheFourClasses) {
    const std::vector<std::pair<const char*, anira_edge_class>> words{
        {"zero_copy", ANIRA_EDGE_ZERO_COPY},
        {"copy", ANIRA_EDGE_COPY},
        {"unified_transfer", ANIRA_EDGE_UNIFIED_TRANSFER},
        {"dedicated_transfer", ANIRA_EDGE_DEDICATED_TRANSFER},
    };
    for (const auto& [word, edge_class] : words) {
        const std::string text = std::string(R"({"hard": {}, "edge_cost": ")") + word + R"("})";
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_contract_from_json(text.c_str(), text.size(), &contract, &err), ANIRA_OK)
            << err.message;
        EXPECT_EQ(anira_contract_edge_cost(contract), edge_class) << word;
        anira_contract_destroy(contract);
    }
}

// A contract file's top-level "scheduling" (anira_contract_set_scheduling): a class and the one
// value key it takes, read back as stored; no key is AUTO. Malformed or out of range is the file's
// fault (ANIRA_ERROR_JSON); NORMAL under a Hard contract is the setter's refusal,
// ANIRA_ERROR_CONFIG.
TEST(AbiJsonContract, TheSchedulingKeyNamesAClassAndItsValue) {
    struct Case {
        const char* m_text;
        anira_scheduling m_policy;
        int32_t m_value;
    };
    const std::vector<Case> accepted{
        {.m_text = R"({"hard": {}})", .m_policy = ANIRA_SCHEDULING_AUTO, .m_value = 0},
        {.m_text = R"({"hard": {}, "scheduling": {"policy": "auto"}})",
         .m_policy = ANIRA_SCHEDULING_AUTO,
         .m_value = 0},
        {.m_text = R"({"hard": {}, "scheduling": {"policy": "realtime", "priority": 60}})",
         .m_policy = ANIRA_SCHEDULING_REALTIME,
         .m_value = 60},
        {.m_text = R"({"scheduling": {"priority": 99, "policy": "realtime"}, "hard": {}})",
         .m_policy = ANIRA_SCHEDULING_REALTIME,
         .m_value = 99},
        {.m_text = R"({"async": {}, "scheduling": {"policy": "normal", "nice": -20}})",
         .m_policy = ANIRA_SCHEDULING_NORMAL,
         .m_value = -20},
        {.m_text = R"({"async": {}, "scheduling": {"policy": "realtime", "priority": 1}})",
         .m_policy = ANIRA_SCHEDULING_REALTIME,
         .m_value = 1},
    };
    for (const Case& c : accepted) {
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_contract_from_json(c.m_text, std::strlen(c.m_text), &contract, &err),
                  ANIRA_OK)
            << c.m_text << ": " << err.message;
        anira_scheduling policy = ANIRA_SCHEDULING_FORCE32;
        int32_t value = -1;
        ASSERT_EQ(anira_contract_scheduling(contract, &policy, &value), ANIRA_OK);
        EXPECT_EQ(policy, c.m_policy) << c.m_text;
        EXPECT_EQ(value, c.m_value) << c.m_text;
        anira_contract_destroy(contract);
    }

    const std::vector<std::pair<const char*, const char*>> malformed{
        {R"({"hard": {}, "scheduling": "realtime"})", "scheduling"},
        {R"({"hard": {}, "scheduling": {"priority": 80}})", "scheduling is {"},
        {R"({"hard": {}, "scheduling": {"policy": "fifo", "priority": 80}})",
         R"("fifo" is not one of "realtime", "normal", "auto")"},
        {R"({"hard": {}, "scheduling": {"policy": "realtime"}})", "scheduling is {"},
        {R"({"hard": {}, "scheduling": {"policy": "realtime", "nice": 0}})", "scheduling.nice"},
        {R"({"hard": {}, "scheduling": {"policy": "auto", "priority": 80}})",
         "scheduling.priority"},
        {R"({"hard": {}, "scheduling": {"policy": "realtime", "priority": 0}})",
         "a priority from 1 to 99, got 0"},
        {R"({"hard": {}, "scheduling": {"policy": "realtime", "priority": 100}})",
         "a priority from 1 to 99, got 100"},
        {R"({"async": {}, "scheduling": {"policy": "normal", "nice": 20}})",
         "a nice value from -20 to 19, got 20"},
        {R"({"async": {}, "scheduling": {"policy": "normal", "nice": 1.5}})", "scheduling.nice"},
    };
    for (const auto& [text, fragment] : malformed) {
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(text, std::strlen(text), &contract, &err),
                  ANIRA_ERROR_JSON)
            << text;
        EXPECT_EQ(contract, nullptr);
        EXPECT_NE(std::strstr(err.message, fragment), nullptr) << text << ": " << err.message;
    }

    // A Hard handler is always REALTIME, whichever key the file names first, and whatever the nice
    // value: the class is refused ahead of its range, as the setter refuses it.
    for (const char* text : {R"({"hard": {}, "scheduling": {"policy": "normal", "nice": 0}})",
                             R"({"scheduling": {"policy": "normal", "nice": 0}, "hard": {}})",
                             R"({"hard": {}, "scheduling": {"policy": "normal", "nice": 50}})"}) {
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(text, std::strlen(text), &contract, &err),
                  ANIRA_ERROR_CONFIG)
            << text;
        EXPECT_EQ(contract, nullptr);
        EXPECT_NE(std::strstr(err.message, "a Hard handler is always realtime"), nullptr)
            << err.message;
    }
}

// "callback" names the policy; a file cannot carry the function, so a parsed contract has
// none and the host sets the pair afterwards (prepare refuses the policy without one).
TEST(AbiJsonContract, OnMissCallbackNamesThePolicyOnly) {
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    const char* text =
        R"({"hard": {"budget": {"ms": 1.8}, "warmup": {"fixed": 2}, "on_miss": "callback"}})";
    ASSERT_EQ(anira_contract_from_json(text, std::strlen(text), &hard, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(hard->hard()->m_on_miss, ANIRA_MISS_CALLBACK);
    EXPECT_EQ(hard->hard()->m_miss_fn, nullptr);
    EXPECT_EQ(hard->hard()->m_miss_user_data, nullptr);
    anira_contract_destroy(hard);

    const char* unknown = R"({"hard": {"on_miss": "call_back"}})";
    EXPECT_EQ(anira_contract_from_json(unknown, std::strlen(unknown), &hard, &err),
              ANIRA_ERROR_JSON);
}

TEST(AbiJsonContract, RingDtypesAreReadByTensorName) {
    static constexpr const char* k_text = R"({ "hard": {
        "host_block_min": 512, "host_block_max": 512, "host_rate": 48000, "budget": {"ms": 5},
        "ring_dtypes": {"audio_in": "int16", "audio_out": "float32"}
    } })";
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_from_json(k_text, std::strlen(k_text), &hard, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(hard->hard()->m_ring_dtypes.size(), 2u);
    EXPECT_EQ(hard->hard()->m_ring_dtypes.at("audio_in"), ANIRA_DTYPE_I16);
    EXPECT_EQ(hard->hard()->m_ring_dtypes.at("audio_out"), ANIRA_DTYPE_F32);
    anira_contract_destroy(hard);

    static constexpr const char* k_bad = R"({ "hard": { "ring_dtypes": {"audio_in": "f32"} } })";
    hard = nullptr;
    EXPECT_EQ(anira_contract_from_json(k_bad, std::strlen(k_bad), &hard, &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::string(err.message).find("hard.ring_dtypes.audio_in"), std::string::npos)
        << err.message;
    EXPECT_EQ(hard, nullptr);
}

// The declared stream latency per output (anira_contract_hard_set_latency): non-negative
// integers by canonical name, at most INT32_MAX like the setter; whether a name is a Streamed
// output is prepare's question.
TEST(AbiJsonContract, LatenciesAreReadByTensorName) {
    static constexpr const char* k_text = R"({ "hard": {
        "host_block_min": 512, "host_block_max": 512, "host_rate": 48000, "budget": {"ms": 5},
        "latencies": {"audio_out": 1024, "aux_out": 0}
    } })";
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_from_json(k_text, std::strlen(k_text), &hard, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(hard->hard()->m_latencies.size(), 2u);
    EXPECT_EQ(hard->hard()->m_latencies.at("audio_out"), 1024u);
    EXPECT_EQ(hard->hard()->m_latencies.at("aux_out"), 0u);
    anira_contract_destroy(hard);

    for (const char* bad : {R"({ "hard": { "latencies": {"audio_out": -1} } })",
                            R"({ "hard": { "latencies": {"audio_out": 1024.5} } })",
                            R"({ "hard": { "latencies": {"audio_out": "1024"} } })",
                            R"({ "hard": { "latencies": {"audio_out": 2147483648} } })"}) {
        hard = nullptr;
        err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(bad, std::strlen(bad), &hard, &err), ANIRA_ERROR_JSON)
            << bad;
        EXPECT_NE(std::string(err.message).find("hard.latencies.audio_out"), std::string::npos)
            << err.message;
        EXPECT_EQ(hard, nullptr);
    }
    static constexpr const char* k_not_object = R"({ "hard": { "latencies": [1024] } })";
    EXPECT_EQ(anira_contract_from_json(k_not_object, std::strlen(k_not_object), &hard, &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::string(err.message).find("hard.latencies"), std::string::npos) << err.message;
}

// The declared host-end domain per tensor is a top-level key, common to both kinds like
// edge_cost, the words the lower-case suffixes of anira_domain.
TEST(AbiJsonContract, HostDomainsAreReadByTensorName) {
    static constexpr const char* k_hard = R"({ "hard": {
        "host_block_min": 512, "host_block_max": 512, "host_rate": 48000, "budget": {"ms": 5}
    }, "host_domains": {"audio_in": "host", "gain": "host_pinned"} })";
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_from_json(k_hard, std::strlen(k_hard), &contract, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(contract->m_host_domains.size(), 2u);
    EXPECT_EQ(contract->m_host_domains.at("audio_in"), ANIRA_DOMAIN_HOST);
    EXPECT_EQ(contract->m_host_domains.at("gain"), ANIRA_DOMAIN_HOST_PINNED);
    anira_contract_destroy(contract);

    static constexpr const char* k_async = R"({ "async": {}, "host_domains": {"x": "cuda"} })";
    contract = nullptr;
    ASSERT_EQ(anira_contract_from_json(k_async, std::strlen(k_async), &contract, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(contract->m_host_domains.size(), 1u);
    EXPECT_EQ(contract->m_host_domains.at("x"), ANIRA_DOMAIN_CUDA);
    anira_contract_destroy(contract);

    static constexpr const char* k_bad = R"({ "hard": {}, "host_domains": {"audio_in": "gpu"} })";
    contract = nullptr;
    EXPECT_EQ(anira_contract_from_json(k_bad, std::strlen(k_bad), &contract, &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::string(err.message).find("host_domains.audio_in"), std::string::npos)
        << err.message;
    EXPECT_EQ(contract, nullptr);

    static constexpr const char* k_not_object = R"({ "hard": {}, "host_domains": "host" })";
    EXPECT_EQ(anira_contract_from_json(k_not_object, std::strlen(k_not_object), &contract, &err),
              ANIRA_ERROR_JSON);
    EXPECT_EQ(contract, nullptr);
}

// What the host provides carries the host_ prefix, one spelling per fact: a contract file with a
// key of the 3.0 alphas ("block_min", "block_max", "rate") is refused, naming the key it is now.
TEST(AbiJsonContract, TheHostKeysOfTheAlphasAreRefusedWithTheirNewName) {
    for (const auto& [old_key, new_key] : {std::pair{"block_min", "host_block_min"},
                                           std::pair{"block_max", "host_block_max"},
                                           std::pair{"rate", "host_rate"}}) {
        SCOPED_TRACE(old_key);
        const std::string text = std::string(R"({"hard": {")") + old_key + R"(": 512}})";
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(text.c_str(), text.size(), &contract, &err),
                  ANIRA_ERROR_JSON);
        EXPECT_EQ(contract, nullptr);
        const std::string expected = std::string("\"") + old_key + "\" is now \"" + new_key + "\"";
        EXPECT_NE(std::strstr(err.message, expected.c_str()), nullptr) << err.message;
    }
}

// The host-block keys take any number: a fractional block reads back as the double the text
// spells (the shortest round-trip form of 1/3 included), an integer as itself.
TEST(AbiJsonContract, FractionalHostBlocks) {
    static constexpr const char* k_text =
        R"({"hard": {"host_block_min": 0.3333333333333333, "host_block_max": 0.25, "host_rate": 93.75}})";
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    // host_block_min above host_block_max: refused, naming both values.
    EXPECT_EQ(anira_contract_from_json(k_text, std::strlen(k_text), &contract, &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "host_block_min 0.333333 exceeds host_block_max 0.25"),
              nullptr)
        << err.message;
    EXPECT_EQ(contract, nullptr);

    static constexpr const char* k_fractional =
        R"({"hard": {"host_block_min": 0.25, "host_block_max": 0.3333333333333333, "host_rate": 93.75}})";
    ASSERT_EQ(anira_contract_from_json(k_fractional, std::strlen(k_fractional), &contract, &err),
              ANIRA_OK)
        << err.message;
    double host_block_min = 0.0;
    double host_block_max = 0.0;
    double host_rate = 0.0;
    ASSERT_EQ(
        anira_contract_hard_host_blocks(contract, &host_block_min, &host_block_max, &host_rate),
        ANIRA_OK);
    EXPECT_EQ(host_block_min, 0.25);
    EXPECT_EQ(host_block_max, 1.0 / 3.0);
    EXPECT_EQ(host_rate, 93.75);
    anira_contract_destroy(contract);

    static constexpr const char* k_whole =
        R"({"hard": {"host_block_min": 1, "host_block_max": 512}})";
    contract = nullptr;
    ASSERT_EQ(anira_contract_from_json(k_whole, std::strlen(k_whole), &contract, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(
        anira_contract_hard_host_blocks(contract, &host_block_min, &host_block_max, &host_rate),
        ANIRA_OK);
    EXPECT_EQ(host_block_min, 1.0);
    EXPECT_EQ(host_block_max, 512.0);
    anira_contract_destroy(contract);
}

// "host_block_quantum": the quantum of the range, read back as stored; absent, none (0). Its own
// rule alone applies (finite and > 0), whatever the file's host blocks: a quantum wider than the
// range, a fixed contract's one block and blocks the host patches in later take any.
TEST(AbiJsonContract, TheHostBlockQuantumKey) {
    const auto quantum_of = [](const char* text) {
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(text, std::strlen(text), &contract, &err), ANIRA_OK)
            << err.message;
        double quantum = -1.0;
        EXPECT_EQ(anira_contract_hard_host_block_quantum(contract, &quantum), ANIRA_OK);
        anira_contract_destroy(contract);
        return quantum;
    };
    EXPECT_EQ(quantum_of(R"({"hard": {}})"), 0.0);
    EXPECT_EQ(
        quantum_of(
            R"({"hard": {"host_block_min": 0.00048828125, "host_block_max": 0.25, "host_block_quantum": 0.00048828125}})"),
        1.0 / 2048.0);
    EXPECT_EQ(quantum_of(R"({"hard": {"host_block_quantum": 4}})"), 4.0) << "the blocks come later";
    EXPECT_EQ(
        quantum_of(
            R"({"hard": {"host_block_min": 1, "host_block_max": 512, "host_block_quantum": 0}})"),
        0.0)
        << "0 declares none";
    EXPECT_EQ(
        quantum_of(
            R"({"hard": {"host_block_min": 32, "host_block_max": 64, "host_block_quantum": 64}})"),
        64.0)
        << "as wide as the range: its two ends";
    EXPECT_EQ(
        quantum_of(
            R"({"hard": {"host_block_min": 2, "host_block_max": 2, "host_block_quantum": 64}})"),
        64.0)
        << "a fixed contract's one block takes any quantum";
}

TEST(AbiJsonContract, Rejections) {
    const std::vector<std::pair<const char*, const char*>> cases = {
        {R"({"hard": {}, "async": {}})", "exactly one root"},
        {R"({"edge_cost": "zero_copy"})", "exactly one root"},
        {R"({"hard": {}, "edge_cost": "strict"})",
         R"("strict" is not one of "zero_copy", "copy", "unified_transfer", "dedicated_transfer")"},
        // No limit is the missing key: ANIRA_EDGE_UNKNOWN has no word.
        {R"({"hard": {}, "edge_cost": "unknown"})",
         R"("unknown" is not one of "zero_copy", "copy", "unified_transfer", "dedicated_transfer")"},
        {R"({"hard": {"budget": "guess"}})", "hard.budget"},
        {R"({"hard": {"warmup": {"fixed": -1}}})", "hard.warmup.fixed"},
        {R"({"hard": {"host_block_min": 9, "host_block_max": 1}})",
         "host_block_min 9 exceeds host_block_max 1"},
        {R"({"hard": {"host_block_min": 0.5, "host_block_max": 0.25}})",
         "host_block_min 0.5 exceeds host_block_max 0.25"},
        {R"({"hard": {"host_block_min": -1, "host_block_max": 1}})",
         "host_block_min -1 must be finite and > 0"},
        {R"({"hard": {"host_block_max": 0.25}})", "host_block_min 0 must be finite and > 0"},
        {R"({"hard": {"host_block_min": "1/4", "host_block_max": 1}})", "hard.host_block_min"},
        {R"({"hard": {"host_block_quantum": -1}})", "host_block_quantum -1 must be finite and > 0"},
        {R"({"hard": {"host_block_quantum": "1/2048"}})", "hard.host_block_quantum"},
        // The key of 0.4, renamed with the multiples rule.
        {R"({"hard": {"host_block_step": 1}})", R"("host_block_step" is now "host_block_quantum")"},
        {R"({"async": {"parallel": "two"}})", "async.parallel"},
        {R"({"async": {"max_tickets": -1}})", "async.max_tickets"},
        {R"({"async": {"deadline_ms": "soon"}})", "async.deadline_ms"},
        {R"({"async": {"deadline_ms": 1e13}})", "a deadline of at most 9223372036854 ms"},
        // A number that overflows a double is the text's fault, never an infinite deadline.
        {R"({"async": {"deadline_ms": 1e999}})", "number overflow"},
        // The setter's rule: a positive count of anchor elements up to 2^53 - 1, or "unbounded"
        // (-1, the C value, is no word of the file).
        {R"({"async": {"window_max": 0}})", "a window_max is a positive integer of at most"},
        {R"({"async": {"window_max": -1}})", "a window_max is a positive integer of at most"},
        {R"({"async": {"window_max": 9007199254740992}})",
         "a window_max is a positive integer of at most 9007199254740991 (2^53 - 1)"},
        {R"({"async": {"window_max": "none"}})", "a window_max is a positive integer of at most"},
        {R"({"async": {"window_max": 1.5}})", "async.window_max"},
        // Leaving the key out is the one spelling of no block maximum.
        {R"({"async": {"host_block_max": 0}})", "a host_block_max is a positive integer"},
        {R"({"async": {"host_block_max": -4}})", "a host_block_max is a positive integer"},
        {R"({"async": {"host_block_max": 9007199254740992}})",
         "a host_block_max is a positive integer of at most 9007199254740991"},
        {R"({"async": {"host_block_max": "1024"}})", "async.host_block_max"},
        // The names before the decided ones are unknown keys.
        {R"({"async": {"lanes": 2}})", "async.lanes"},
        {R"({"async": {"max_in_flight": 2}})", "async.max_in_flight"},
        {R"({"async": {"priority": "auto"}})", "async.priority"},
        {R"({"async": {"delivery": "polled"}})", "async.delivery"},
        {R"({"async": {"deadline_ms": 1, "colour": 2}})", "async.colour"},
    };
    for (const auto& [text, fragment] : cases) {
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_from_json(text, std::strlen(text), &contract, &err),
                  ANIRA_ERROR_JSON)
            << text;
        EXPECT_EQ(contract, nullptr);
        EXPECT_NE(std::strstr(err.message, fragment), nullptr) << err.message;
    }
}
