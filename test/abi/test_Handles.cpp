#include <anira/abi/build_info.h>
#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <anira/abi/version.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "capi/handles.h"
#include "capi/layout.h"
#include "pair_read.h"

namespace {

struct Spec {
    Spec(const char* name, anira_role role = ANIRA_ROLE_STREAMED) {
        EXPECT_EQ(anira_tensor_spec_create(name, ANIRA_DTYPE_F32, role, &m_spec, &m_err), ANIRA_OK)
            << m_err.message;
    }
    ~Spec() { anira_tensor_spec_destroy(m_spec); }
    Spec(const Spec&) = delete;
    Spec& operator=(const Spec&) = delete;
    anira_tensor_spec* m_spec = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

struct Model {
    Model() { EXPECT_EQ(anira_model_config_create(&m_config, &m_err), ANIRA_OK); }
    ~Model() { anira_model_config_destroy(m_config); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    anira_model_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

struct Config {
    Config() { EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK); }
    ~Config() { anira_context_config_destroy(m_config); }
    Config(const Config&) = delete;
    Config& operator=(const Config&) = delete;
    anira_context_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

struct Release {
    static void fire(const void* bytes, void* ctx) {
        auto* self = static_cast<Release*>(ctx);
        self->m_count += 1;
        self->m_last = bytes;
    }
    int m_count = 0;
    const void* m_last = nullptr;
};

// An out-of-range value on purpose: every setter must refuse what a newer header or a
// corrupt caller may hand it.
template <class Enum>
Enum bad_enum(int value) {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    return static_cast<Enum>(value);
}

}  // namespace

// ---- tensor spec ---------------------------------------------------------------------------

TEST(AbiTensorSpec, CreateRejectsBadArguments) {
    anira_tensor_spec* spec = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_tensor_spec_create(nullptr, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED, &spec, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "name"), nullptr);
    EXPECT_EQ(anira_tensor_spec_create("", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED, &spec, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_create("x", ANIRA_DTYPE_F32, bad_enum<anira_role>(7), &spec, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "role"), nullptr);
    EXPECT_EQ(anira_tensor_spec_create("x", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED, nullptr, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(spec, nullptr) << "out-parameters are written only on success";
    anira_tensor_spec_destroy(nullptr);
}

TEST(AbiTensorSpec, DefaultsAndSetters) {
    const Spec s("audio_in");
    EXPECT_EQ(s.m_spec->m_name, "audio_in");
    EXPECT_EQ(s.m_spec->m_dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(s.m_spec->m_ndim, 0u);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 2, ANIRA_AXIS_TIME, 512), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, ANIRA_AXIS_BATCH, 1), ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_ndim, 3u);
    EXPECT_TRUE(s.m_spec->m_axes[2].m_written);
    EXPECT_FALSE(s.m_spec->m_axes[1].m_written) << "slot 1 stays unwritten until set";
    EXPECT_EQ(s.m_spec->m_axes[2].m_extent, 512);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_set_window(s.m_spec, 512, ANIRA_UNBOUNDED, 128), ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(anira_tensor_spec_set_time_ratio(s.m_spec, 1, 2), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_set_time_ratio(s.m_spec, 0, 0), ANIRA_OK) << "(0, 0) = derive";
    EXPECT_EQ(anira_tensor_spec_set_latency(s.m_spec, 2048), ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_latency, 2048);
    // The window quantum: none until set, a second set replaces, 0 declares none again.
    EXPECT_EQ(s.m_spec->m_window_quantum, 0);
    EXPECT_EQ(anira_tensor_spec_set_window_quantum(s.m_spec, 128), ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_window_quantum, 128);
    EXPECT_EQ(anira_tensor_spec_set_window_quantum(s.m_spec, 0), ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_window_quantum, 0);
    // The data-dependent marker on any axis: where it may stand is validation's question.
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT),
              ANIRA_OK);
    EXPECT_EQ(s.m_spec->m_axes[0].m_extent, ANIRA_DATA_DEPENDENT);
}

TEST(AbiTensorSpec, SingleArgumentRejections) {
    const Spec s("x");
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, ANIRA_MAX_RANK, ANIRA_AXIS_TIME, 1),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, bad_enum<anira_axis_tag>(99), 1),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, ANIRA_AXIS_TIME, 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, ANIRA_AXIS_TIME, -3),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "below ANIRA_DATA_DEPENDENT: no marker";
    EXPECT_EQ(s.m_spec->m_ndim, 0u) << "a rejected call leaves the spec as it was";
    EXPECT_EQ(anira_tensor_spec_set_window_quantum(s.m_spec, 64), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_set_window_quantum(s.m_spec, -1), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(s.m_spec->m_window_quantum, 64) << "a rejected quantum leaves the stored one";
    EXPECT_EQ(anira_tensor_spec_set_window_quantum(nullptr, 64), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_window(s.m_spec, -1, 0, 0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_window(s.m_spec, 1, -2, 0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_window(s.m_spec, 1, 1, -1), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_time_ratio(s.m_spec, 1, 0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_time_ratio(s.m_spec, -1, 1), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_latency(s.m_spec, -1), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_set_axis(nullptr, 0, ANIRA_AXIS_TIME, 1),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

// ---- model config ----------------------------------------------------------------------------

TEST(AbiModelConfig, DefaultsAndEntries) {
    Model m;
    EXPECT_EQ(anira_model_config_model_count(m.m_config), 0u);
    EXPECT_EQ(anira_model_config_model_count(nullptr), 0u);
    uint32_t index = 99;
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                nullptr,
                                                "model.onnx",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(index, 0u);
    const std::array<unsigned char, 4> blob{1, 2, 3, 4};
    EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                 ANIRA_ENGINE_LIBTORCH,
                                                 nullptr,
                                                 blob.data(),
                                                 blob.size(),
                                                 ANIRA_BYTES_COPY,
                                                 nullptr,
                                                 nullptr,
                                                 &index,
                                                 &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(index, 1u);
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_CUSTOM,
                                                "com.example.engine",
                                                "model.bin",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(index, 2u);
    EXPECT_EQ(anira_model_config_model_count(m.m_config), 3u);
    EXPECT_EQ(anira_test::model_engine(m.m_config, 0),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_ONNXRUNTIME, ""}));
    EXPECT_STREQ(anira_model_config_model_path(m.m_config, 0), "model.onnx");
    EXPECT_EQ(anira_model_config_model_path(m.m_config, 1), nullptr) << "a bytes entry has no path";
    const void* bytes = nullptr;
    size_t size = 0;
    EXPECT_EQ(anira_model_config_model_bytes(m.m_config, 1, &bytes, &size), ANIRA_OK);
    EXPECT_EQ(size, blob.size());
    EXPECT_NE(bytes, blob.data()) << "COPY holds its own bytes";
    EXPECT_EQ(std::memcmp(bytes, blob.data(), size), 0);
    EXPECT_EQ(anira_model_config_model_bytes(m.m_config, 0, &bytes, &size),
              ANIRA_ERROR_INVALID_STATE)
        << "a path entry";
    EXPECT_EQ(anira_test::model_engine(m.m_config, 2),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_CUSTOM, "com.example.engine"}));
    EXPECT_EQ(anira_test::model_engine(m.m_config, 3).status, ANIRA_ERROR_INVALID_ARGUMENT)
        << "out of range";
    EXPECT_EQ(anira_model_config_model_path(m.m_config, 3), nullptr);
}

// An entry is neutral until it is pinned to a provider: the enum's, or a custom name beside
// ANIRA_PROVIDER_CUSTOM; NONE unpins; the refusals name the argument.
TEST(AbiModelConfig, ProviderPinAndItsRefusals) {
    Model m;
    uint32_t index = 0;
    ASSERT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_EXECUTORCH,
                                                nullptr,
                                                "net.pte",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_test::model_provider(m.m_config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}))
        << "neutral until pinned";
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_COREML,
                                                    nullptr,
                                                    &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_test::model_provider(m.m_config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_COREML, ""}));
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_CUSTOM,
                                                    "com.example.npu",
                                                    &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_test::model_provider(m.m_config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_CUSTOM, "com.example.npu"}))
        << "a custom provider is CUSTOM with its name";
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_NONE,
                                                    nullptr,
                                                    &m.m_err),
              ANIRA_OK)
        << "unpinned again";
    EXPECT_EQ(anira_test::model_provider(m.m_config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}));
    // The refusals.
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    1,
                                                    ANIRA_PROVIDER_CUDA,
                                                    nullptr,
                                                    &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "out of range";
    EXPECT_NE(std::strstr(m.m_err.message, "out of range"), nullptr) << m.m_err.message;
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_CUDA,
                                                    "com.example.npu",
                                                    &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "both at once";
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_NONE,
                                                    "com.example.npu",
                                                    &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "a name beside DEFAULT";
    EXPECT_EQ(
        anira_model_config_set_model_provider(m.m_config, 0, ANIRA_PROVIDER_CUSTOM, "", &m.m_err),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "an empty name";
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    ANIRA_PROVIDER_CUSTOM,
                                                    nullptr,
                                                    &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "CUSTOM without a name";
    EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                    0,
                                                    bad_enum<anira_provider>(0x1000),
                                                    nullptr,
                                                    &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "a value the enum does not name";
    EXPECT_EQ(
        anira_model_config_set_model_provider(nullptr, 0, ANIRA_PROVIDER_CUDA, nullptr, &m.m_err),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_test::model_provider(m.m_config, 0),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}))
        << "a refused call leaves the entry as it was";
    EXPECT_EQ(anira_test::model_provider(nullptr, 0).status, ANIRA_ERROR_INVALID_ARGUMENT);
}

TEST(AbiModelConfig, EntryRejections) {
    Model m;
    uint32_t index = 0;
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_NONE,
                                                nullptr,
                                                "x",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(m.m_err.message, "engine"), nullptr);
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                bad_enum<anira_engine>(0x1000),
                                                nullptr,
                                                "x",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                nullptr,
                                                "",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                 ANIRA_ENGINE_ONNXRUNTIME,
                                                 nullptr,
                                                 nullptr,
                                                 4,
                                                 ANIRA_BYTES_COPY,
                                                 nullptr,
                                                 nullptr,
                                                 &index,
                                                 &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    const std::array<unsigned char, 4> blob{};
    EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                 ANIRA_ENGINE_ONNXRUNTIME,
                                                 nullptr,
                                                 blob.data(),
                                                 0,
                                                 ANIRA_BYTES_COPY,
                                                 nullptr,
                                                 nullptr,
                                                 &index,
                                                 &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                 ANIRA_ENGINE_ONNXRUNTIME,
                                                 nullptr,
                                                 blob.data(),
                                                 4,
                                                 bad_enum<anira_bytes_ownership>(5),
                                                 nullptr,
                                                 nullptr,
                                                 &index,
                                                 &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_CUSTOM,
                                                "noDot",
                                                "x",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(m.m_err.message, "reverse-URI"), nullptr);
    // The pair rule: an id if and only if the engine is ANIRA_ENGINE_CUSTOM.
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_CUSTOM,
                                                nullptr,
                                                "x",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "CUSTOM without an id";
    EXPECT_NE(std::strstr(m.m_err.message, "if and only if"), nullptr) << m.m_err.message;
    EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                "com.example.engine",
                                                "x",
                                                &index,
                                                &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "an id beside a built-in engine";
    EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                 ANIRA_ENGINE_CUSTOM,
                                                 nullptr,
                                                 blob.data(),
                                                 4,
                                                 ANIRA_BYTES_COPY,
                                                 nullptr,
                                                 nullptr,
                                                 &index,
                                                 &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "the bytes twin: CUSTOM without an id";
    EXPECT_EQ(anira_model_config_model_count(m.m_config), 0u) << "every refusal adds nothing";
    EXPECT_EQ(anira_model_config_set_model_bytes(m.m_config,
                                                 0,
                                                 blob.data(),
                                                 4,
                                                 ANIRA_BYTES_COPY,
                                                 nullptr,
                                                 nullptr,
                                                 &m.m_err),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "no entry yet";
    EXPECT_EQ(anira_model_config_model_count(m.m_config), 0u);
}

TEST(AbiModelConfig, SetModelBytesPatchesAPathEntry) {
    Model m;
    uint32_t index = 0;
    ASSERT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_EXECUTORCH,
                                                nullptr,
                                                "model.pte",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    const std::array<unsigned char, 3> blob{7, 8, 9};
    EXPECT_EQ(anira_model_config_set_model_bytes(m.m_config,
                                                 0,
                                                 blob.data(),
                                                 blob.size(),
                                                 ANIRA_BYTES_BORROW,
                                                 nullptr,
                                                 nullptr,
                                                 &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_model_config_model_path(m.m_config, 0), nullptr)
        << "model_path() is NULL for a bytes entry";
    EXPECT_EQ(m.m_config->m_models[0].m_path, "model.pte") << "the path is kept for to_json";
    const void* bytes = nullptr;
    size_t size = 0;
    EXPECT_EQ(anira_model_config_model_bytes(m.m_config, 0, &bytes, &size), ANIRA_OK);
    EXPECT_EQ(bytes, blob.data()) << "BORROW points at the caller's memory";
}

TEST(AbiModelConfig, BorrowedBytesReleaseFiresOnceWhenTheLastCarrierDies) {
    Release release;
    const std::array<unsigned char, 2> blob{1, 2};
    {
        Model m;
        uint32_t index = 0;
        ASSERT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                     ANIRA_ENGINE_LIBTORCH,
                                                     nullptr,
                                                     blob.data(),
                                                     blob.size(),
                                                     ANIRA_BYTES_BORROW,
                                                     &Release::fire,
                                                     &release,
                                                     &index,
                                                     &m.m_err),
                  ANIRA_OK);
        // A second carrier shares the bytes (what a handler copy would do); no release yet.
        const std::shared_ptr<anira::capi::BytesCarrier> shared = m.m_config->m_models[0].m_bytes;
        EXPECT_EQ(release.m_count, 0);
        anira_model_config_destroy(m.m_config);
        m.m_config = nullptr;
        EXPECT_EQ(release.m_count, 0) << "the shared carrier still holds the bytes";
    }
    EXPECT_EQ(release.m_count, 1);
    EXPECT_EQ(release.m_last, blob.data());
    // COPY never calls a release callback.
    Release copy_release;
    {
        Model m;
        uint32_t index = 0;
        ASSERT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                     ANIRA_ENGINE_LIBTORCH,
                                                     nullptr,
                                                     blob.data(),
                                                     blob.size(),
                                                     ANIRA_BYTES_COPY,
                                                     &Release::fire,
                                                     &copy_release,
                                                     &index,
                                                     &m.m_err),
                  ANIRA_OK);
    }
    EXPECT_EQ(copy_release.m_count, 0);
}

TEST(AbiModelConfig, SpecsAreCopiedAndTheRestIsScalar) {
    Model m;
    {
        const Spec in("audio_in");
        EXPECT_EQ(anira_tensor_spec_set_axis(in.m_spec, 0, ANIRA_AXIS_TIME, 512), ANIRA_OK);
        EXPECT_EQ(anira_model_config_add_input(m.m_config, in.m_spec), ANIRA_OK);
        EXPECT_EQ(anira_tensor_spec_set_axis(in.m_spec, 0, ANIRA_AXIS_TIME, 1024), ANIRA_OK);
        EXPECT_EQ(m.m_config->m_inputs[0].m_axes[0].m_extent, 512) << "add_input copied";
        const Spec out("audio_out", ANIRA_ROLE_STATIC);
        EXPECT_EQ(anira_model_config_add_output(m.m_config, out.m_spec), ANIRA_OK);
    }
    EXPECT_EQ(m.m_config->m_inputs.size(), 1u);
    EXPECT_EQ(m.m_config->m_outputs[0].m_role, ANIRA_ROLE_STATIC);
    EXPECT_EQ(anira_model_config_add_input(m.m_config, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(
        anira_model_config_set_default_engine(m.m_config, ANIRA_ENGINE_TFLITE, nullptr, nullptr),
        ANIRA_OK);
    EXPECT_EQ(anira_model_config_set_default_engine(m.m_config,
                                                    bad_enum<anira_engine>(42),
                                                    nullptr,
                                                    nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_default_engine(m.m_config,
                                                    ANIRA_ENGINE_CUSTOM,
                                                    "com.example.x",
                                                    nullptr),
              ANIRA_OK);
    EXPECT_EQ(m.m_config->m_default_engine, ANIRA_ENGINE_CUSTOM);
    EXPECT_EQ(
        anira_model_config_set_default_engine(m.m_config, ANIRA_ENGINE_CUSTOM, "nodot", nullptr),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(
        anira_model_config_set_default_engine(m.m_config, ANIRA_ENGINE_CUSTOM, nullptr, nullptr),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "CUSTOM without an id";
    EXPECT_EQ(anira_model_config_set_default_engine(m.m_config,
                                                    ANIRA_ENGINE_TFLITE,
                                                    "com.example.x",
                                                    nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "an id beside a built-in engine";
    EXPECT_EQ(anira_model_config_set_default_engine(m.m_config,
                                                    ANIRA_ENGINE_NONE,
                                                    "com.example.x",
                                                    nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "an id beside NONE";
    EXPECT_EQ(anira_model_config_set_state(m.m_config, ANIRA_MODEL_STATEFUL), ANIRA_OK);
    EXPECT_EQ(anira_model_config_set_state(m.m_config, bad_enum<anira_model_state>(3)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_max_instances(m.m_config, 0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_max_instances(m.m_config, 4), ANIRA_OK);
    EXPECT_EQ(anira_model_config_set_anchor(m.m_config, "mask_out"), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_anchor, "mask_out");
    EXPECT_EQ(anira_model_config_set_anchor(m.m_config, nullptr), ANIRA_OK)
        << "NULL restores the default";
    EXPECT_TRUE(m.m_config->m_anchor.empty());
    EXPECT_EQ(anira_model_config_set_anchor(nullptr, "x"), ANIRA_ERROR_INVALID_ARGUMENT);
    uint32_t index = 0;
    ASSERT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                nullptr,
                                                "m.onnx",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_model_config_set_tensor_name(m.m_config, 0, "audio_in", "input_0"), ANIRA_OK);
    EXPECT_EQ(anira_model_config_set_tensor_name(m.m_config, 0, "", "x"),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_tensor_name(m.m_config, 1, "a", "b"),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.at("audio_in").m_name, "input_0");
}

TEST(AbiModelConfig, TensorLayoutRecord) {
    Model m;
    uint32_t index = 0;
    ASSERT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_TFLITE,
                                                nullptr,
                                                "m.tflite",
                                                &index,
                                                &m.m_err),
              ANIRA_OK);
    const std::array<uint32_t, 3> nhwc{0, 2, 1};
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "audio_in", nhwc.data(), 3),
              ANIRA_OK);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.at("audio_in").m_layout,
              (std::vector<uint32_t>{0, 2, 1}));
    EXPECT_TRUE(m.m_config->m_models[0].m_tensors.at("audio_in").m_name.empty())
        << "a layout without a name: positional binding, permuted axes";
    // The name and the layout share one record.
    EXPECT_EQ(anira_model_config_set_tensor_name(m.m_config, 0, "audio_in", "args_0"), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.size(), 1u);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.at("audio_in").m_layout.size(), 3u);
    // Rejections: index, name, NULL axes, rank, a spec axis out of range, a duplicate axis.
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 1, "audio_in", nhwc.data(), 3),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "", nhwc.data(), 3),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "audio_in", nullptr, 3),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config,
                                                   0,
                                                   "audio_in",
                                                   nhwc.data(),
                                                   ANIRA_MAX_RANK + 1),
              ANIRA_ERROR_INVALID_ARGUMENT);
    const std::array<uint32_t, 2> out_of_range{0, ANIRA_MAX_RANK};
    EXPECT_EQ(
        anira_model_config_set_tensor_layout(m.m_config, 0, "audio_in", out_of_range.data(), 2),
        ANIRA_ERROR_INVALID_ARGUMENT);
    const std::array<uint32_t, 3> twice{0, 1, 1};
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "audio_in", twice.data(), 3),
              ANIRA_ERROR_INVALID_ARGUMENT);
    const std::array<uint32_t, 2> with_insert{0, ANIRA_AXIS_INSERT};
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "gain", with_insert.data(), 2),
              ANIRA_OK)
        << "insert: a unit axis the spec lacks";
    // Clearing: ndim 0 with NULL axes; a record without a name disappears.
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "gain", nhwc.data(), 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "gain", nullptr, 0), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.count("gain"), 0u);
    EXPECT_EQ(anira_model_config_set_tensor_layout(m.m_config, 0, "audio_in", nullptr, 0),
              ANIRA_OK);
    EXPECT_EQ(m.m_config->m_models[0].m_tensors.at("audio_in").m_name, "args_0")
        << "clearing the layout keeps the name";
}

TEST(AbiModelConfig, CanonicalNamesAreUniqueAcrossSides) {
    const Model m;
    const Spec in("audio");
    const Spec out("audio");
    const Spec other("other");
    EXPECT_EQ(anira_model_config_add_input(m.m_config, in.m_spec), ANIRA_OK);
    EXPECT_EQ(anira_model_config_add_input(m.m_config, in.m_spec), ANIRA_ERROR_INVALID_ARGUMENT)
        << "the same name twice on one side";
    EXPECT_EQ(anira_model_config_add_output(m.m_config, out.m_spec), ANIRA_ERROR_INVALID_ARGUMENT)
        << "the same name on the other side";
    EXPECT_EQ(anira_model_config_add_output(m.m_config, other.m_spec), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_inputs.size(), 1u);
    EXPECT_EQ(m.m_config->m_outputs.size(), 1u);
}

// ---- layout helpers (src/capi/layout.h): what the loader, the upgrade and the validator share

namespace {

anira_tensor_spec spec_with(const std::vector<int64_t>& extents) {
    anira_tensor_spec spec;
    spec.m_name = "t";
    spec.m_ndim = static_cast<uint32_t>(extents.size());
    for (size_t i = 0; i < extents.size(); ++i) {
        spec.m_axes[i] =
            anira::capi::Axis{.m_tag = ANIRA_AXIS_ANY, .m_extent = extents[i], .m_written = true};
    }
    return spec;
}

}  // namespace

TEST(AbiLayout, ClassifiesViewsAndTransposes) {
    using anira::capi::classify_layout;
    using anira::capi::LayoutKind;
    const anira_tensor_spec cnn = spec_with({1, 1, 15380});
    EXPECT_EQ(classify_layout(cnn, {}, nullptr), LayoutKind::Identity);
    EXPECT_EQ(classify_layout(cnn, {0, 1, 2}, nullptr), LayoutKind::Identity);
    EXPECT_EQ(classify_layout(cnn, {0, 2, 1}, nullptr), LayoutKind::View) << "channels-last CNN";
    EXPECT_EQ(classify_layout(spec_with({2048, 1, 1}), {1, 0, 2}, nullptr), LayoutKind::View)
        << "time-first RNN";
    EXPECT_EQ(classify_layout(spec_with({256, 1, 150}), {0, 2, 1}, nullptr), LayoutKind::View)
        << "HybridNN: batch and time keep their order";
    EXPECT_EQ(classify_layout(spec_with({1, 2, 512}), {0, 2, 1}, nullptr), LayoutKind::Transpose)
        << "stereo channels-last moves an axis of extent 2";
    EXPECT_EQ(classify_layout(spec_with({1, 2, ANIRA_DYNAMIC}), {0, 2, 1}, nullptr),
              LayoutKind::Transpose)
        << "a dynamic extent is material";
    EXPECT_EQ(classify_layout(spec_with({1}), {0, ANIRA_AXIS_INSERT, ANIRA_AXIS_INSERT}, nullptr),
              LayoutKind::View)
        << "the rank-3 TFLite scalar over a rank-1 spec";
    EXPECT_EQ(classify_layout(spec_with({1, 1, 512}), {0, 2}, nullptr), LayoutKind::View)
        << "a unit axis left out";
    std::string why;
    EXPECT_EQ(classify_layout(spec_with({1, 2, 512}), {0, 2}, &why), LayoutKind::Invalid)
        << "a material axis left out";
    EXPECT_NE(why.find("left out"), std::string::npos) << why;
    EXPECT_EQ(classify_layout(cnn, {0, 1, 3}, &why), LayoutKind::Invalid) << "beyond the rank";
    EXPECT_EQ(classify_layout(cnn, {0, 1, 1}, &why), LayoutKind::Invalid) << "twice";
}

TEST(AbiLayout, EngineDimsFollowTheLayout) {
    using anira::capi::engine_dims;
    EXPECT_EQ(engine_dims(spec_with({1, 1, 15380}), {0, 2, 1}),
              (std::vector<int64_t>{1, 15380, 1}));
    EXPECT_EQ(engine_dims(spec_with({1, 1, 15380}), {}), (std::vector<int64_t>{1, 1, 15380}));
    EXPECT_EQ(engine_dims(spec_with({1}), {0, ANIRA_AXIS_INSERT, ANIRA_AXIS_INSERT}),
              (std::vector<int64_t>{1, 1, 1}));
    EXPECT_EQ(engine_dims(spec_with({1, 1, 512}), {0, 2}), (std::vector<int64_t>{1, 512}));
}

TEST(AbiLayout, StableFillReproducesTheTreesPerBackendShapes) {
    using anira::capi::stable_fill_layout;
    using Axes = std::vector<uint32_t>;
    EXPECT_EQ(stable_fill_layout({1, 1, 15380}, {1, 15380, 1}).value_or(Axes{}), (Axes{0, 2, 1}))
        << "CNN";
    EXPECT_EQ(stable_fill_layout({256, 1, 150}, {256, 150, 1}).value_or(Axes{}), (Axes{0, 2, 1}))
        << "HybridNN";
    EXPECT_EQ(stable_fill_layout({2048, 1, 1}, {1, 2048, 1}).value_or(Axes{}), (Axes{1, 0, 2}))
        << "StatefulRNN";
    EXPECT_EQ(stable_fill_layout({1, 1, 512}, {1, 512}).value_or(Axes{}), (Axes{0, 2}))
        << "a squeezed batch axis";
    EXPECT_EQ(stable_fill_layout({1}, {1, 1, 1}).value_or(Axes{}),
              (Axes{0, ANIRA_AXIS_INSERT, ANIRA_AXIS_INSERT}))
        << "SimpleGain's rank-3 TFLite gain";
    EXPECT_EQ(stable_fill_layout({1, 1, 512}, {1, 1, 512}).value_or(Axes{}), (Axes{0, 1, 2}))
        << "equal dims: the identity";
    EXPECT_FALSE(stable_fill_layout({1, 2, 512}, {1, 512, 2}).has_value())
        << "a material axis moved: not a view";
    EXPECT_FALSE(stable_fill_layout({1, 1, 512}, {1, 1, 256}).has_value()) << "another extent";
    EXPECT_FALSE(stable_fill_layout({1, 2, 512}, {1, 512}).has_value())
        << "a material axis missing";
}

// ---- context config --------------------------------------------------------------------------

TEST(AbiContextConfig, DefaultsScalarsAndClamps) {
    const Config m;
    EXPECT_EQ(m.m_config->m_realtime_threads, ANIRA_THREADS_AUTO);
    EXPECT_EQ(m.m_config->m_normal_threads, ANIRA_THREADS_AUTO);
    EXPECT_EQ(m.m_config->m_queue_capacity, 512u);
    EXPECT_EQ(anira_context_config_set_realtime_threads(m.m_config, 2), ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_realtime_idle_wait(m.m_config, ANIRA_WAIT_BLOCKING),
              ANIRA_OK);
    EXPECT_EQ(
        anira_context_config_set_realtime_idle_wait(m.m_config, bad_enum<anira_wait_strategy>(9)),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(
        anira_context_config_set_normal_idle_wait(m.m_config, bad_enum<anira_wait_strategy>(9)),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_log_level(m.m_config, ANIRA_LOG_DEBUG), ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_log_level(m.m_config, bad_enum<anira_log_level>(4)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_log_drain(m.m_config, ANIRA_LOG_DRAIN_MANUAL, 0), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_drain_interval_ms, 10u) << "0 keeps the default";
    EXPECT_EQ(anira_context_config_set_log_queue_capacity(m.m_config, 63), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_queue_capacity, 64u);
    EXPECT_EQ(anira_context_config_set_log_queue_capacity(m.m_config, 70000), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_queue_capacity, 65536u);
    EXPECT_EQ(anira_context_config_set_log_flags(m.m_config, ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK),
              ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_log_flags(m.m_config, ANIRA_LOG_FLAG_TRACE_FAILURES),
              ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_log_flags(m.m_config, 4u), ANIRA_ERROR_INVALID_ARGUMENT);
    int user_data = 0;
    EXPECT_EQ(anira_context_config_set_log_sink(m.m_config, nullptr, &user_data), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_sink_user_data, nullptr) << "no sink, no user data";
}

TEST(AbiContextConfig, LogDescriptorIsReadWithinItsSizeAndChecksTheAbi) {
    const Config m;
    anira_log_desc desc = ANIRA_LOG_DESC_INIT;
    desc.level = ANIRA_LOG_ERROR;
    desc.queue_capacity = 32;
    EXPECT_EQ(anira_context_config_set_log(m.m_config, &desc), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_log_level, ANIRA_LOG_ERROR);
    EXPECT_EQ(m.m_config->m_queue_capacity, 64u) << "clamped";
    desc.abi_version = ANIRA_MAKE_ABI_VERSION(ANIRA_ABI_MAJOR + 1, 0);
    EXPECT_EQ(anira_context_config_set_log(m.m_config, &desc), ANIRA_ERROR_ABI_VERSION);
    desc = ANIRA_LOG_DESC_INIT;
    desc.struct_size = 8;
    EXPECT_EQ(anira_context_config_set_log(m.m_config, &desc), ANIRA_ERROR_INVALID_ARGUMENT)
        << "shorter than {struct_size, abi_version, user_data}";
    EXPECT_EQ(anira_context_config_set_log(m.m_config, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
}

TEST(AbiContextConfig, DeviceDescriptorsAreCopiedWithinStructSize) {
    const Config m;
    anira_cuda_desc cuda{};
    cuda.struct_size = 12;  // struct_size, ownership, device: an older, shorter header
    cuda.ownership = ANIRA_OWNERSHIP_BORROWED;
    cuda.device = 3;
    EXPECT_EQ(anira_context_config_set_cuda(m.m_config, &cuda), ANIRA_OK);
    ASSERT_TRUE(m.m_config->m_cuda.has_value());
    const anira_cuda_desc stored = m.m_config->m_cuda.value_or(anira_cuda_desc{});
    EXPECT_EQ(stored.struct_size, sizeof(anira_cuda_desc)) << "normalized to this build's size";
    EXPECT_EQ(stored.ownership, static_cast<uint32_t>(ANIRA_OWNERSHIP_BORROWED));
    EXPECT_EQ(stored.device, 3);
    EXPECT_EQ(stored.pinned_pool_limit, 0u) << "the tail keeps the default";
    EXPECT_EQ(anira_context_config_set_cuda(m.m_config, nullptr), ANIRA_OK);
    EXPECT_FALSE(m.m_config->m_cuda.has_value()) << "NULL clears the block";
    anira_gl_desc gl = ANIRA_GL_DESC_INIT;
    gl.struct_size = 2;
    EXPECT_EQ(anira_context_config_set_gl(m.m_config, &gl), ANIRA_ERROR_INVALID_ARGUMENT);
    const anira_vulkan_desc vulkan = ANIRA_VULKAN_DESC_INIT;
    const anira_metal_desc metal = ANIRA_METAL_DESC_INIT;
    const anira_d3d12_desc d3d12 = ANIRA_D3D12_DESC_INIT;
    const anira_webgpu_desc webgpu = ANIRA_WEBGPU_DESC_INIT;
    EXPECT_EQ(anira_context_config_set_vulkan(m.m_config, &vulkan), ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_metal(m.m_config, &metal), ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_d3d12(m.m_config, &d3d12), ANIRA_OK);
    EXPECT_EQ(anira_context_config_set_webgpu(m.m_config, &webgpu), ANIRA_OK);
    EXPECT_TRUE(m.m_config->m_vulkan && m.m_config->m_metal && m.m_config->m_d3d12 &&
                m.m_config->m_webgpu);
}

TEST(AbiContextConfig, TheVulkanDeviceIndexIsATailSlot) {
    const Config m;
    anira_vulkan_desc vulkan = ANIRA_VULKAN_DESC_INIT;
    EXPECT_EQ(vulkan.device_index, 0) << "ANIRA_VULKAN_DESC_INIT: device index 0";
    vulkan.queue_index = 1;
    vulkan.device_index = 7;
    ASSERT_EQ(anira_context_config_set_vulkan(m.m_config, &vulkan), ANIRA_OK);
    EXPECT_EQ(m.m_config->m_vulkan.value_or(anira_vulkan_desc{}).device_index, 7);
    // An older, shorter header: the record ends where device_index begins, so the slot is
    // not read and keeps the default, as pinned_pool_limit does in the CUDA case above.
    vulkan.struct_size = static_cast<uint32_t>(offsetof(anira_vulkan_desc, device_index));
    ASSERT_EQ(anira_context_config_set_vulkan(m.m_config, &vulkan), ANIRA_OK);
    const anira_vulkan_desc stored = m.m_config->m_vulkan.value_or(anira_vulkan_desc{});
    EXPECT_EQ(stored.struct_size, sizeof(anira_vulkan_desc)) << "normalized to this build's size";
    EXPECT_EQ(stored.queue_index, 1u);
    EXPECT_EQ(stored.device_index, 0) << "the tail keeps the default";
}

// ---- contract ---------------------------------------------------------------------------------

namespace {
// A backup function of ANIRA_MISS_CALLBACK; never called here.
anira_status ANIRA_CALL decline_miss(anira_handler* /*handler*/,
                                     const anira_tensor* /*inputs*/,
                                     uint32_t /*num_inputs*/,
                                     const anira_tensor* /*outputs*/,
                                     uint32_t /*num_outputs*/,
                                     void* /*user_data*/) ANIRA_NONBLOCKING {
    return ANIRA_ERROR_NOT_SUPPORTED;
}
}  // namespace

// The state of a variant switch is a field of the Hard half, fresh by default, and the copy a
// handler snapshots at prepare carries it.
TEST(AbiContract, TheVariantStateIsAFieldOfTheHardHalf) {
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(0, 0, 0.0, &hard, &err), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_variant_state, ANIRA_VARIANT_STATE_FRESH);
    EXPECT_EQ(anira_contract_hard_set_variant_state(hard, ANIRA_VARIANT_STATE_KEEP), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_variant_state, ANIRA_VARIANT_STATE_KEEP);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
    EXPECT_EQ(anira_contract_hard_set_variant_state(hard, static_cast<anira_variant_state>(2)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(hard->hard()->m_variant_state, ANIRA_VARIANT_STATE_KEEP)
        << "a refusal stores nothing";
    const anira_contract copy = *hard;
    EXPECT_EQ(copy.hard()->m_variant_state, ANIRA_VARIANT_STATE_KEEP);
    anira_contract_destroy(hard);
}

TEST(AbiContract, TheMissFunctionIsAPairOnAHardContract) {
    anira_contract* hard = nullptr;
    anira_contract* async_contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(0, 0, 0.0, &hard, &err), ANIRA_OK);
    ASSERT_EQ(anira_contract_create_async(&async_contract, &err), ANIRA_OK);
    int user = 0;
    EXPECT_EQ(hard->hard()->m_miss_fn, nullptr);
    // The two setters work in either order: the function before the policy.
    EXPECT_EQ(anira_contract_hard_set_miss_fn(hard, &decline_miss, &user), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_miss_fn, &decline_miss);
    EXPECT_EQ(hard->hard()->m_miss_user_data, &user);
    EXPECT_EQ(hard->hard()->m_on_miss, ANIRA_MISS_BYPASS) << "the function does not set the policy";
    EXPECT_EQ(anira_contract_hard_set_on_miss(hard, ANIRA_MISS_CALLBACK), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_on_miss, ANIRA_MISS_CALLBACK);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
    EXPECT_EQ(anira_contract_hard_set_on_miss(hard, static_cast<anira_miss_policy>(4)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    // The copy a handler snapshots carries the pair.
    const anira_contract copy = *hard;
    EXPECT_EQ(copy.hard()->m_miss_fn, &decline_miss);
    EXPECT_EQ(copy.hard()->m_miss_user_data, &user);
    // NULL clears the pair, the user_data with it.
    EXPECT_EQ(anira_contract_hard_set_miss_fn(hard, nullptr, &user), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_miss_fn, nullptr);
    EXPECT_EQ(hard->hard()->m_miss_user_data, nullptr);

    EXPECT_EQ(anira_contract_hard_set_miss_fn(async_contract, &decline_miss, nullptr),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_set_miss_fn(nullptr, &decline_miss, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract_destroy(hard);
    anira_contract_destroy(async_contract);
}

TEST(AbiContract, HardAndAsyncGateTheirSetters) {
    anira_contract* hard = nullptr;
    anira_contract* async_contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(0, 0, 0.0, &hard, &err), ANIRA_OK)
        << "0, 0, 0 is legal here";
    ASSERT_EQ(anira_contract_create_async(&async_contract, &err), ANIRA_OK);
    EXPECT_EQ(anira_contract_get_kind(hard), ANIRA_CONTRACT_HARD);
    EXPECT_EQ(anira_contract_get_kind(async_contract), ANIRA_CONTRACT_ASYNC);
    EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, 1, 512, 48000.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, 512, 1, 48000.0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_budget(hard, ANIRA_BUDGET_EXPLICIT, 42.66), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_budget(hard, ANIRA_BUDGET_EXPLICIT, 0.0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_warmup(hard, ANIRA_WARMUP_FIXED, 5), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_warmup_iterations, 5u);
    EXPECT_EQ(anira_contract_hard_set_on_miss(hard, ANIRA_MISS_ZEROS), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard, -0.5), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard, 0.5), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(hard, "audio_in", ANIRA_DTYPE_I16), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_ring_dtypes.at("audio_in"), ANIRA_DTYPE_I16);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(hard, "audio_in", ANIRA_DTYPE_F32), ANIRA_OK)
        << "a second set replaces";
    EXPECT_EQ(hard->hard()->m_ring_dtypes.at("audio_in"), ANIRA_DTYPE_F32);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(hard, "", ANIRA_DTYPE_F32),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(hard, nullptr, ANIRA_DTYPE_F32),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(hard, "audio_in", 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(nullptr, "audio_in", ANIRA_DTYPE_F32),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_ring_dtype(async_contract, "audio_in", ANIRA_DTYPE_F32),
              ANIRA_ERROR_WRONG_CONTRACT);
    // The declared stream latency: by canonical name, a second set replaces, at most INT32_MAX;
    // the name resolves at prepare.
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "audio_out", 1024), ANIRA_OK);
    EXPECT_EQ(hard->hard()->m_latencies.at("audio_out"), 1024u);
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "audio_out", 4096), ANIRA_OK)
        << "a second set replaces";
    EXPECT_EQ(hard->hard()->m_latencies.at("audio_out"), 4096u);
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "ghost", 0), ANIRA_OK) << "resolved at prepare";
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "audio_out", INT32_MAX), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "audio_out", uint32_t{INT32_MAX} + 1U),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(hard->hard()->m_latencies.at("audio_out"), static_cast<uint32_t>(INT32_MAX))
        << "untouched by the refused set";
    EXPECT_EQ(anira_contract_hard_set_latency(hard, "", 1024), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_latency(hard, nullptr, 1024), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_latency(nullptr, "audio_out", 1024),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_latency(async_contract, "audio_out", 1024),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(hard->hard()->m_latencies.size(), 2u);
    EXPECT_EQ(anira_contract_async_set_deadline(hard, 10.0), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_policy(hard, ANIRA_LATE_DROP, 0, 0),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_set_budget(async_contract, ANIRA_BUDGET_EXPLICIT, 1.0),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_set_host_blocks(async_contract, 1, 1, 1.0),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, 10.0), ANIRA_OK);
    // A NaN, an infinite deadline and one past the range of a 64-bit count of nanoseconds are
    // refused and leave the stored one; the bound itself and a huge negative value (none) pass.
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, std::nan("")),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, HUGE_VAL),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, -HUGE_VAL),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, 9223372036855.0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_deadline(nullptr, 10.0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_contract->asynchronous()->m_deadline_ms, 10.0);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, 9223372036854.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, -1e300), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract, 10.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_policy(async_contract, ANIRA_LATE_DROP, 2, 3), ANIRA_OK);
    EXPECT_EQ(async_contract->asynchronous()->m_parallel, 2u);
    EXPECT_EQ(async_contract->asynchronous()->m_max_tickets, 3u);
    EXPECT_EQ(anira_contract_async_set_policy(async_contract, bad_enum<anira_late_policy>(5), 0, 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_policy(nullptr, ANIRA_LATE_DROP, 0, 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_contract->asynchronous()->m_parallel, 2u) << "a refusal leaves the policy";
    // The host's limit on one inference: unbounded until set, a positive count or ANIRA_UNBOUNDED;
    // 0 and any other negative value are refused and leave the stored one.
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, 48000), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, 0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, -2),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, INT64_MIN),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, 48000) << "a refusal leaves it";
    // At most 2^53 - 1, which a JavaScript number holds exactly: every TS read-back mints again.
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, (int64_t{1} << 53) - 1),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, int64_t{1} << 53),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, INT64_MAX),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, (int64_t{1} << 53) - 1);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract, ANIRA_UNBOUNDED), ANIRA_OK);
    EXPECT_EQ(async_contract->asynchronous()->m_window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(anira_contract_async_set_window_max(hard, 48000), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_window_max(nullptr, 48000), ANIRA_ERROR_INVALID_ARGUMENT);
    // The host's block maximum: none (0) until set, a count up to 2^53 - 1 or 0 again; a negative
    // value or one past the bound is refused and leaves the stored one.
    EXPECT_EQ(async_contract->asynchronous()->m_host_block_max, 0);
    EXPECT_EQ(anira_contract_async_set_host_block_max(async_contract, 1024), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_host_block_max(async_contract, -1),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_set_host_block_max(async_contract, int64_t{1} << 53),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_contract->asynchronous()->m_host_block_max, 1024) << "a refusal leaves it";
    EXPECT_EQ(anira_contract_async_set_host_block_max(async_contract, (int64_t{1} << 53) - 1),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_async_set_host_block_max(async_contract, 0), ANIRA_OK);
    EXPECT_EQ(async_contract->asynchronous()->m_host_block_max, 0) << "none again";
    EXPECT_EQ(anira_contract_async_set_host_block_max(hard, 1024), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_host_block_max(nullptr, 1024), ANIRA_ERROR_INVALID_ARGUMENT);
    int64_t host_block_max = 7;
    EXPECT_EQ(anira_contract_async_host_block_max(async_contract, &host_block_max), ANIRA_OK);
    EXPECT_EQ(host_block_max, 0);
    EXPECT_EQ(anira_contract_async_host_block_max(hard, &host_block_max),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_host_block_max(async_contract, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_set_edge_cost(async_contract, ANIRA_EDGE_ZERO_COPY), ANIRA_OK);
    EXPECT_EQ(anira_contract_set_edge_cost(hard, bad_enum<anira_edge_class>(4)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_set_edge_cost(hard, bad_enum<anira_edge_class>(254)),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "between the scale and ANIRA_EDGE_UNKNOWN: room for classes to come";
    EXPECT_EQ(anira_contract_set_edge_cost(hard, ANIRA_EDGE_UNKNOWN), ANIRA_OK) << "no limit";
    EXPECT_EQ(anira_contract_create_hard(2, 1, 48000.0, &hard, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "host_block_min"), nullptr);
    anira_contract_destroy(hard);
    anira_contract_destroy(async_contract);
    anira_contract_destroy(nullptr);
}

// The host blocks are doubles: a fractional block is stored as it is; a block that is NaN,
// infinite or not above 0 (unless both are 0, the host blocks unset), host_block_min above
// host_block_max and a negative host_rate are refused with a message naming the value, and a
// refused patch leaves the host blocks as they were.
TEST(AbiContract, TheHostBlockRules) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    anira_contract* hard = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(0.25, 1.0 / 3.0, 93.75, &hard, &err), ANIRA_OK)
        << err.message;
    double host_block_min = 0.0;
    double host_block_max = 0.0;
    double host_rate = 0.0;
    ASSERT_EQ(anira_contract_hard_host_blocks(hard, &host_block_min, &host_block_max, &host_rate),
              ANIRA_OK);
    EXPECT_EQ(host_block_min, 0.25);
    EXPECT_EQ(host_block_max, 1.0 / 3.0);
    EXPECT_EQ(host_rate, 93.75);

    struct Refusal {
        double m_min;
        double m_max;
        double m_host_rate;
        const char* m_message;
    };
    const auto refusal = [](double min, double max, double host_rate, const char* message) {
        return Refusal{.m_min = min, .m_max = max, .m_host_rate = host_rate, .m_message = message};
    };
    for (const Refusal& r :
         {refusal(nan, 1.0, 1.0, "host_block_min nan must be finite and > 0"),
          refusal(1.0, inf, 1.0, "host_block_max inf must be finite and > 0"),
          refusal(-0.5, 1.0, 1.0, "host_block_min -0.5 must be finite and > 0"),
          refusal(0.0, 512.0, 1.0, "host_block_min 0 must be finite and > 0"),
          refusal(0.5, 0.0, 1.0, "host_block_max 0 must be finite and > 0"),
          refusal(0.5, 0.25, 1.0, "host_block_min 0.5 exceeds host_block_max 0.25"),
          refusal(1.0, 1.0, -1.0, "host_rate -1 must not be negative"),
          refusal(0.0, 0.0, nan, "host_rate nan must not be negative")}) {
        SCOPED_TRACE(r.m_message);
        anira_contract* refused = nullptr;
        err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_contract_create_hard(r.m_min, r.m_max, r.m_host_rate, &refused, &err),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(refused, nullptr);
        EXPECT_NE(std::strstr(err.message, r.m_message), nullptr) << err.message;
        EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, r.m_min, r.m_max, r.m_host_rate),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        ASSERT_EQ(
            anira_contract_hard_host_blocks(hard, &host_block_min, &host_block_max, &host_rate),
            ANIRA_OK);
        EXPECT_EQ(host_block_min, 0.25) << "untouched";
        EXPECT_EQ(host_block_max, 1.0 / 3.0) << "untouched";
    }
    // Both 0 leaves the host blocks unset, whatever the host_rate.
    EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, 0.0, 0.0, 48000.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, 512, 512, 48000.0), ANIRA_OK)
        << "integers convert";
    anira_contract_destroy(hard);
}

// host_block_quantum: 0 (none declared, the default) or finite and > 0, whatever the host blocks
// (a quantum wider than the range, a fixed contract's one block and unset blocks take any: the
// multiples between the ends are the blocks, none for a quantum at or above host_block_max); read
// back as stored, and a refused quantum leaves the stored one.
TEST(AbiContract, TheHostBlockQuantumRules) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double sample = 1.0 / 2048.0;
    anira_contract* hard = nullptr;
    ASSERT_EQ(anira_contract_create_hard(sample, 512.0 * sample, 48000.0 / 2048.0, &hard, nullptr),
              ANIRA_OK);
    const auto stored = [hard] {
        double quantum = -1.0;
        EXPECT_EQ(anira_contract_hard_host_block_quantum(hard, &quantum), ANIRA_OK);
        return quantum;
    };
    EXPECT_EQ(stored(), 0.0) << "none declared by default";
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, sample), ANIRA_OK);
    EXPECT_EQ(stored(), sample);
    for (const double refused : {nan, inf, -inf, -sample}) {
        SCOPED_TRACE(refused);
        EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, refused),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(stored(), sample) << "untouched";
    }
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, 511.0 * sample), ANIRA_OK)
        << "the range's width itself";
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, 0.25), ANIRA_OK)
        << "the largest block itself: its two ends alone";
    EXPECT_EQ(stored(), 0.25);
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, 0.0), ANIRA_OK) << "none again";
    EXPECT_EQ(stored(), 0.0);

    ASSERT_EQ(anira_contract_hard_set_host_blocks(hard, 0.25, 0.25, 93.75), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, 4.0), ANIRA_OK) << "a fixed block";
    ASSERT_EQ(anira_contract_hard_set_host_blocks(hard, 0.0, 0.0, 0.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(hard, 1000.0), ANIRA_OK) << "blocks unset";
    EXPECT_EQ(anira_contract_hard_set_host_blocks(hard, 1.0, 2.0, 48000.0), ANIRA_OK)
        << "the blocks' patch does not look at the quantum";
    EXPECT_EQ(stored(), 1000.0);

    double quantum = 0.0;
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(nullptr, 1.0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_host_block_quantum(nullptr, &quantum),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_host_block_quantum(hard, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract* async_contract = nullptr;
    ASSERT_EQ(anira_contract_create_async(&async_contract, nullptr), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_host_block_quantum(async_contract, 1.0),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_host_block_quantum(async_contract, &quantum),
              ANIRA_ERROR_WRONG_CONTRACT);
    anira_contract_destroy(async_contract);
    anira_contract_destroy(hard);
}

// ---- the resolved execution (src/capi/handles.h) ---------------------------------------------

// The two facts the readers of a resolved execution ask, each an exhaustive switch over it:
// whether its inferences run on the driver thread (inline, hybrid) and on the inference threads
// (worker, hybrid); and the share ANIRA_DRIVER_RATIO_AUTO resolves to under it, which reads the
// first (0 under worker, 0.5 on the driver thread; an explicit share stays).
TEST(AbiResolvedExecution, ThePredicatesAnswerPerExecution) {
    struct Row {
        anira_execution m_execution;
        bool m_on_driver_thread;
        bool m_uses_inference_threads;
        double m_auto_ratio;
    };
    const std::array<Row, 3> rows{{
        {.m_execution = ANIRA_EXECUTION_WORKER,
         .m_on_driver_thread = false,
         .m_uses_inference_threads = true,
         .m_auto_ratio = 0.0},
        {.m_execution = ANIRA_EXECUTION_INLINE,
         .m_on_driver_thread = true,
         .m_uses_inference_threads = false,
         .m_auto_ratio = 0.5},
        {.m_execution = ANIRA_EXECUTION_HYBRID,
         .m_on_driver_thread = true,
         .m_uses_inference_threads = true,
         .m_auto_ratio = 0.5},
    }};
    for (const Row& row : rows) {
        EXPECT_EQ(anira::capi::runs_on_driver_thread(row.m_execution), row.m_on_driver_thread)
            << "execution " << row.m_execution;
        EXPECT_EQ(anira::capi::uses_inference_threads(row.m_execution),
                  row.m_uses_inference_threads)
            << "execution " << row.m_execution;
        EXPECT_EQ(anira::capi::resolved_driver_ratio(ANIRA_DRIVER_RATIO_AUTO, row.m_execution),
                  row.m_auto_ratio)
            << "execution " << row.m_execution;
        EXPECT_EQ(anira::capi::resolved_driver_ratio(0.25, row.m_execution), 0.25)
            << "execution " << row.m_execution << ": an explicit share stays";
    }
}

// ANIRA_EXECUTION_AUTO, which a prepare resolves, and ANIRA_EXECUTION_FORCE32, which the validator
// refuses, never reach a reader of the resolved execution (unresolved_execution): an assertion in
// a debug build, which a death test checks where googletest has them (not on iOS, whose
// simulator legs build this binary too).
#ifdef GTEST_HAS_DEATH_TEST
TEST(AbiResolvedExecutionDeathTest, AnUnresolvedExecutionIsAnAssertion) {
    // The threadsafe style off Windows alone: a Windows death test always runs its statement in
    // a new process (CreateProcess), so the style changes nothing there, and where googletest is
    // a DLL, clang's objects do not import the flag's data symbol (the test would not link; the
    // unload test passes the style on its command line for the same reason).
#ifndef _WIN32
    const std::string style = GTEST_FLAG_GET(death_test_style);
    GTEST_FLAG_SET(death_test_style, "threadsafe");
#endif
    for (const anira_execution execution : {ANIRA_EXECUTION_AUTO, ANIRA_EXECUTION_FORCE32}) {
        EXPECT_DEBUG_DEATH(static_cast<void>(anira::capi::runs_on_driver_thread(execution)),
                           "did not resolve")
            << "execution " << execution;
        EXPECT_DEBUG_DEATH(static_cast<void>(anira::capi::uses_inference_threads(execution)),
                           "did not resolve")
            << "execution " << execution;
    }
#ifndef _WIN32
    GTEST_FLAG_SET(death_test_style, style);
#endif
}
#endif

// Every other build, on every platform, answers an unresolved execution as worker execution.
#ifdef NDEBUG
TEST(AbiResolvedExecution, AnUnresolvedExecutionAnswersAsWorkerWithoutAssertions) {
    for (const anira_execution execution : {ANIRA_EXECUTION_AUTO, ANIRA_EXECUTION_FORCE32}) {
        EXPECT_FALSE(anira::capi::runs_on_driver_thread(execution)) << "execution " << execution;
        EXPECT_TRUE(anira::capi::uses_inference_threads(execution)) << "execution " << execution;
    }
}
#endif

// ---- job options --------------------------------------------------------------------------------

TEST(AbiJobOptions, ScalarsAndBorrowedExtensions) {
    anira_job_options* options = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_job_options_create(&options, &err), ANIRA_OK);
    EXPECT_FALSE(options->m_tail_flush.has_value()) << "unset: the job's stream decides";
    const std::array<int64_t, 2> trims{-1, 128};
    EXPECT_EQ(anira_job_options_set_head_trim(options, 2, trims.data()), ANIRA_OK);
    EXPECT_EQ(options->m_head_trim.size(), 2u);
    const std::array<int64_t, 1> bad{-2};
    EXPECT_EQ(anira_job_options_set_head_trim(options, 1, bad.data()),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_job_options_set_head_trim(options, 1, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_job_options_set_tail_flush(options, 0), ANIRA_OK);
    EXPECT_EQ(options->m_tail_flush, std::optional<bool>(false));
    EXPECT_EQ(options->m_pad, ANIRA_PAD_REJECT) << "the default";
    EXPECT_EQ(anira_job_options_set_pad(options, ANIRA_PAD_ZEROS), ANIRA_OK);
    EXPECT_EQ(anira_job_options_set_pad(options, bad_enum<anira_pad_policy>(2)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(options->m_pad, ANIRA_PAD_ZEROS) << "a refusal leaves the policy";
    EXPECT_EQ(anira_job_options_set_pad(nullptr, ANIRA_PAD_ZEROS), ANIRA_ERROR_INVALID_ARGUMENT);
    const anira_ext_entry first = ANIRA_EXT_ENTRY_INIT;
    const anira_ext_entry second = ANIRA_EXT_ENTRY_INIT;
    EXPECT_EQ(anira_job_options_set_ext(options, &first.header), ANIRA_OK);
    EXPECT_EQ(options->m_borrowed_ext.size(), 1u);
    EXPECT_EQ(options->m_borrowed_ext[0].m_header, &first.header) << "borrowed: pointer identity";
    EXPECT_EQ(anira_job_options_set_ext(options, &second.header), ANIRA_OK);
    EXPECT_EQ(options->m_borrowed_ext.size(), 1u) << "a second set of the same kind replaces";
    EXPECT_EQ(options->m_borrowed_ext[0].m_header, &second.header);
    const anira_ext_header short_header{.struct_size = 2, .version = 1, .kind = "entry"};
    EXPECT_EQ(anira_job_options_set_ext(options, &short_header), ANIRA_ERROR_INVALID_ARGUMENT);
    const std::string json = R"({"name": "decode"})";
    EXPECT_EQ(anira_job_options_set_ext_json(options, "entry", json.c_str(), json.size()),
              ANIRA_OK);
    EXPECT_NE(options->m_json_ext.find("entry"), nullptr);
    anira_job_options_destroy(options);
    anira_job_options_destroy(nullptr);
}

// A record the options borrowed may be let go once the submits that read it have returned: a later
// set of a kind, in either form, compares the names of the kinds the options copied and reads no
// record set before. (Up to #358 set_ext read the kind of every record set earlier: under
// AddressSanitizer, a heap-use-after-free.)
TEST(AbiJobOptions, ALaterSetReadsNoRecordLetGoBefore) {
    anira_job_options* options = nullptr;
    ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    auto entry = std::make_unique<anira_ext_entry>();
    *entry = ANIRA_EXT_ENTRY_INIT;
    entry->name = "forward";
    ASSERT_EQ(anira_job_options_set_ext(options, &entry->header), ANIRA_OK);
    entry.reset();  // its submits have returned: the host lets the record go
    const anira_ext_job_variant variant = ANIRA_EXT_JOB_VARIANT_INIT;
    EXPECT_EQ(anira_job_options_set_ext(options, &variant.header), ANIRA_OK);
    const std::string json = R"({"variant": 1})";
    EXPECT_EQ(anira_job_options_set_ext_json(options, "job_variant", json.c_str(), json.size()),
              ANIRA_OK);
    ASSERT_EQ(options->m_borrowed_ext.size(), 1u) << "the kind set as JSON replaced its record";
    EXPECT_EQ(options->m_borrowed_ext[0].m_kind, "entry");
    anira_job_options_destroy(options);
}

// ---- enums at their full width --------------------------------------------------------------
//
// In C++ every ABI enum has the fixed underlying type int32_t, so every int32_t is one of its
// values: a negative one, which an upper bound alone used to refuse by wrapping, must meet the
// entry's refusal. One case per validator, each value of k_negative.

namespace {
constexpr std::array<int, 2> k_negative{-1, std::numeric_limits<int32_t>::min()};
}  // namespace

TEST(AbiEnums, TheFreeFunctionsAnswerANegativeValue) {
    // -1 is ANIRA_ERROR_UNKNOWN: -25 is the first negative value anira_status does not name.
    EXPECT_STREQ(anira_status_string(bad_enum<anira_status>(-25)), "unknown status");
    EXPECT_STREQ(anira_status_string(bad_enum<anira_status>(std::numeric_limits<int32_t>::min())),
                 "unknown status");
    for (const int value : k_negative) {
        EXPECT_EQ(anira_sizeof(bad_enum<anira_struct_id>(value)), 0u) << value;
        // No refusal to observe: a level the enum does not name logs at ANIRA_LOG_ERROR.
        anira_log(bad_enum<anira_log_level>(value), "test", "a negative level (expected)");
        anira_log_rt(bad_enum<anira_log_level>(value), "test", "a negative level (expected)", 0, 0);
    }
}

TEST(AbiEnums, TheTensorSpecRefusesANegativeValue) {
    const Spec s("x");
    for (const int value : k_negative) {
        anira_tensor_spec* spec = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_tensor_spec_create("x",
                                           ANIRA_DTYPE_F32,
                                           bad_enum<anira_role>(value),
                                           &spec,
                                           &err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(spec, nullptr);
        EXPECT_EQ(anira_tensor_spec_set_axis(s.m_spec, 0, bad_enum<anira_axis_tag>(value), 1),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
    }
}

TEST(AbiEnums, TheContractRefusesANegativeValue) {
    anira_contract* hard = nullptr;
    anira_contract* async_contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(0, 0, 0.0, &hard, &err), ANIRA_OK);
    ASSERT_EQ(anira_contract_create_async(&async_contract, &err), ANIRA_OK);
    for (const int value : k_negative) {
        EXPECT_EQ(anira_contract_hard_set_budget(hard, bad_enum<anira_budget_kind>(value), 1.0),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_hard_set_warmup(hard, bad_enum<anira_warmup_mode>(value), 1),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_hard_set_on_miss(hard, bad_enum<anira_miss_policy>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_hard_set_driver_wait(hard, bad_enum<anira_wait_strategy>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_hard_set_variant_state(hard, bad_enum<anira_variant_state>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_hard_set_execution(hard, bad_enum<anira_execution>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_async_set_policy(async_contract,
                                                  bad_enum<anira_late_policy>(value),
                                                  0,
                                                  0),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_set_edge_cost(hard, bad_enum<anira_edge_class>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_contract_set_host_domain(hard, "host", bad_enum<anira_domain>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
    }
    // A refusal stores nothing: the defaults stand.
    EXPECT_EQ(hard->hard()->m_variant_state, ANIRA_VARIANT_STATE_FRESH);
    EXPECT_EQ(hard->m_edge_cost, ANIRA_EDGE_UNKNOWN);
    EXPECT_TRUE(hard->m_host_domains.empty());
    anira_contract_destroy(hard);
    anira_contract_destroy(async_contract);
}

TEST(AbiEnums, TheContextConfigRefusesANegativeValue) {
    const Config c;
    for (const int value : k_negative) {
        EXPECT_EQ(anira_context_config_set_realtime_idle_wait(c.m_config,
                                                              bad_enum<anira_wait_strategy>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_context_config_set_normal_idle_wait(c.m_config,
                                                            bad_enum<anira_wait_strategy>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_context_config_set_log_level(c.m_config, bad_enum<anira_log_level>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(
            anira_context_config_set_log_drain(c.m_config, bad_enum<anira_log_drain>(value), 0),
            ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
    }
}

TEST(AbiEnums, TheModelConfigRefusesANegativeValue) {
    Model m;
    const std::array<std::byte, 4> bytes{};
    ASSERT_EQ(anira_model_config_add_model_path(m.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                nullptr,
                                                "model.onnx",
                                                nullptr,
                                                &m.m_err),
              ANIRA_OK)
        << m.m_err.message;
    for (const int value : k_negative) {
        EXPECT_EQ(anira_model_config_add_model_path(m.m_config,
                                                    bad_enum<anira_engine>(value),
                                                    nullptr,
                                                    "model.onnx",
                                                    nullptr,
                                                    &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                     bad_enum<anira_engine>(value),
                                                     nullptr,
                                                     bytes.data(),
                                                     bytes.size(),
                                                     ANIRA_BYTES_COPY,
                                                     nullptr,
                                                     nullptr,
                                                     nullptr,
                                                     &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_add_model_bytes(m.m_config,
                                                     ANIRA_ENGINE_ONNXRUNTIME,
                                                     nullptr,
                                                     bytes.data(),
                                                     bytes.size(),
                                                     bad_enum<anira_bytes_ownership>(value),
                                                     nullptr,
                                                     nullptr,
                                                     nullptr,
                                                     &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_set_model_bytes(m.m_config,
                                                     0,
                                                     bytes.data(),
                                                     bytes.size(),
                                                     bad_enum<anira_bytes_ownership>(value),
                                                     nullptr,
                                                     nullptr,
                                                     &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_set_model_provider(m.m_config,
                                                        0,
                                                        bad_enum<anira_provider>(value),
                                                        nullptr,
                                                        &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_set_default_engine(m.m_config,
                                                        bad_enum<anira_engine>(value),
                                                        nullptr,
                                                        &m.m_err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_set_default_provider(m.m_config,
                                                          bad_enum<anira_provider>(value),
                                                          nullptr),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        EXPECT_EQ(anira_model_config_set_state(m.m_config, bad_enum<anira_model_state>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
    }
    EXPECT_EQ(anira_model_config_model_count(m.m_config), 1u) << "a refused entry adds nothing";
}

TEST(AbiEnums, TheJobOptionsRefuseANegativeValue) {
    anira_job_options* options = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_job_options_create(&options, &err), ANIRA_OK);
    for (const int value : k_negative) {
        EXPECT_EQ(anira_job_options_set_pad(options, bad_enum<anira_pad_policy>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
    }
    anira_job_options_destroy(options);
}

// ---- registry enumeration --------------------------------------------------------------------

TEST(AbiExtKinds, ScalarEnumerationConvention) {
    uint32_t count = 0;
    EXPECT_EQ(anira_registered_ext_kinds(&count, nullptr), ANIRA_OK);
    EXPECT_EQ(count, 4u)
        << "this pre-release registers four kinds: entry, provider_options, job_variant, "
           "job_backend";
    std::array<const char*, 6> kinds{};
    count = 0;
    EXPECT_EQ(anira_registered_ext_kinds(&count, kinds.data()), ANIRA_INCOMPLETE) << "capacity 0";
    EXPECT_EQ(count, 4u);
    count = kinds.size();
    EXPECT_EQ(anira_registered_ext_kinds(&count, kinds.data()), ANIRA_OK);
    EXPECT_EQ(count, 4u);
    EXPECT_STREQ(kinds[0], "entry");
    EXPECT_STREQ(kinds[1], "provider_options");
    EXPECT_STREQ(kinds[2], "job_variant");
    EXPECT_STREQ(kinds[3], "job_backend");
    EXPECT_EQ(anira_registered_ext_kinds(nullptr, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
}
