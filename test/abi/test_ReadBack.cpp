// The read-back of anira/abi/config.h: every getter against the setter or the loader that
// stored its answer, through the public entries only. The value getters answer a no-value
// constant for NULL; the status getters write their out-parameters on success only, after
// the checks in the order NULL handle, NULL out-parameter, contract kind, index. The suite
// AbiReadBackCxx reads the same through anira.hpp (SpecView, the ModelConfig getters,
// ContractHandle::hard() and ContractHandle::async()).
#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/version.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <ratio>
#include <string>
#include <utility>
#include <vector>

#include "fixtures.h"
#include "pair_read.h"

namespace {

struct Spec {
    Spec(const char* name,
         anira_dtype dtype = ANIRA_DTYPE_F32,
         anira_role role = ANIRA_ROLE_STREAMED) {
        EXPECT_EQ(anira_tensor_spec_create(name, dtype, role, &m_spec, &m_err), ANIRA_OK)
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
    explicit Model(const char* text) {
        m_status =
            anira_model_config_from_json(text, std::strlen(text), nullptr, &m_config, &m_err);
    }
    ~Model() { anira_model_config_destroy(m_config); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    anira_model_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
    anira_status m_status = ANIRA_OK;
};

struct Contract {
    // A Hard contract with host blocks, an Async one, or one loaded from JSON text.
    Contract(double host_block_min, double host_block_max, double host_rate) {
        EXPECT_EQ(anira_contract_create_hard(host_block_min,
                                             host_block_max,
                                             host_rate,
                                             &m_contract,
                                             &m_err),
                  ANIRA_OK);
    }
    Contract() { EXPECT_EQ(anira_contract_create_async(&m_contract, &m_err), ANIRA_OK); }
    explicit Contract(const char* text) {
        m_status = anira_contract_from_json(text, std::strlen(text), &m_contract, &m_err);
    }
    ~Contract() { anira_contract_destroy(m_contract); }
    Contract(const Contract&) = delete;
    Contract& operator=(const Contract&) = delete;
    anira_contract* m_contract = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
    anira_status m_status = ANIRA_OK;
};

struct ContextConfig {
    ContextConfig() { EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK); }
    explicit ContextConfig(const char* text) {
        m_status = anira_context_config_from_json(text, std::strlen(text), &m_config, &m_err);
    }
    ~ContextConfig() { anira_context_config_destroy(m_config); }
    ContextConfig(const ContextConfig&) = delete;
    ContextConfig& operator=(const ContextConfig&) = delete;
    anira_context_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
    anira_status m_status = ANIRA_OK;
};

// The layout of one tensor of one entry through the count protocol: the length first, then
// the axes into a buffer of exactly that length.
std::vector<uint32_t> layout_of(const anira_model_config* config,
                                uint32_t model_index,
                                const char* canonical) {
    uint32_t count = 0;
    EXPECT_EQ(anira_model_config_tensor_layout(config, model_index, canonical, &count, nullptr),
              ANIRA_OK);
    std::vector<uint32_t> axes(count);
    if (count > 0) {
        EXPECT_EQ(
            anira_model_config_tensor_layout(config, model_index, canonical, &count, axes.data()),
            ANIRA_OK);
    }
    return axes;
}

// A backup function of ANIRA_MISS_CALLBACK; never called here.
anira_status ANIRA_CALL decline_miss(anira_handler* /*handler*/,
                                     const anira_tensor* /*inputs*/,
                                     uint32_t /*num_inputs*/,
                                     const anira_tensor* /*outputs*/,
                                     uint32_t /*num_outputs*/,
                                     void* /*user_data*/) ANIRA_NONBLOCKING {
    return ANIRA_ERROR_NOT_SUPPORTED;
}

void on_record(const anira_log_record* /*record*/, void* /*user_data*/) {}

}  // namespace

// ---- the tensor spec ------------------------------------------------------------------------

TEST(AbiReadBack, SpecAnswersWhatCreateStored) {
    const Spec spec("gain", ANIRA_DTYPE_I16, ANIRA_ROLE_STATIC);
    EXPECT_STREQ(anira_tensor_spec_name(spec.m_spec), "gain");
    EXPECT_EQ(anira_tensor_spec_dtype(spec.m_spec), ANIRA_DTYPE_I16);
    EXPECT_EQ(anira_tensor_spec_role(spec.m_spec), ANIRA_ROLE_STATIC);
    EXPECT_EQ(anira_tensor_spec_ndim(spec.m_spec), 0u) << "no axis set yet";
    EXPECT_EQ(anira_tensor_spec_latency(spec.m_spec), 0);
    EXPECT_EQ(anira_tensor_spec_state_source(spec.m_spec), nullptr);
    int64_t window_min = -1;
    int64_t window_max = -1;
    int64_t overlap = -1;
    EXPECT_EQ(anira_tensor_spec_window(spec.m_spec, &window_min, &window_max, &overlap), ANIRA_OK);
    EXPECT_EQ(window_min, 0) << "0, 0, 0 until set_window ran, on every role";
    EXPECT_EQ(window_max, 0);
    EXPECT_EQ(overlap, 0);
    int64_t num = -1;
    int64_t den = -1;
    EXPECT_EQ(anira_tensor_spec_time_ratio(spec.m_spec, &num, &den), ANIRA_OK);
    EXPECT_EQ(num, 0) << "(0, 0) = derive";
    EXPECT_EQ(den, 0);
}

TEST(AbiReadBack, SpecAxesIncludingAHoleAndDynamic) {
    const Spec spec("audio_in");
    ASSERT_EQ(anira_tensor_spec_set_axis(spec.m_spec, 0, ANIRA_AXIS_BATCH, 1), ANIRA_OK);
    ASSERT_EQ(anira_tensor_spec_set_axis(spec.m_spec, 2, ANIRA_AXIS_TIME, ANIRA_DYNAMIC), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_ndim(spec.m_spec), 3u) << "one more than the highest axis set";
    anira_axis_tag tag = ANIRA_AXIS_CHANNEL;
    int64_t extent = -7;
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 0, &tag, &extent), ANIRA_OK);
    EXPECT_EQ(tag, ANIRA_AXIS_BATCH);
    EXPECT_EQ(extent, 1);
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 1, &tag, &extent), ANIRA_OK);
    EXPECT_EQ(tag, ANIRA_AXIS_ANY) << "a hole reads the default of an unset axis";
    EXPECT_EQ(extent, 0);
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 2, &tag, &extent), ANIRA_OK);
    EXPECT_EQ(tag, ANIRA_AXIS_TIME);
    EXPECT_EQ(extent, ANIRA_DYNAMIC);
    // Out of range and NULL out-parameters: nothing written.
    tag = ANIRA_AXIS_CHANNEL;
    extent = -7;
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 3, &tag, &extent), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 0, nullptr, &extent),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_axis(spec.m_spec, 0, &tag, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_axis(nullptr, 0, &tag, &extent), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(tag, ANIRA_AXIS_CHANNEL);
    EXPECT_EQ(extent, -7);
}

TEST(AbiReadBack, SpecWindowRatioLatencyAndStateSource) {
    const Spec spec("audio_out");
    ASSERT_EQ(anira_tensor_spec_set_window(spec.m_spec, 2048, ANIRA_UNBOUNDED, 1024), ANIRA_OK);
    ASSERT_EQ(anira_tensor_spec_set_time_ratio(spec.m_spec, 1, 2), ANIRA_OK);
    ASSERT_EQ(anira_tensor_spec_set_latency(spec.m_spec, 512), ANIRA_OK);
    int64_t window_min = 0;
    int64_t window_max = 0;
    int64_t overlap = 0;
    EXPECT_EQ(anira_tensor_spec_window(spec.m_spec, &window_min, &window_max, &overlap), ANIRA_OK);
    EXPECT_EQ(window_min, 2048);
    EXPECT_EQ(window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(overlap, 1024);
    int64_t num = 0;
    int64_t den = 0;
    EXPECT_EQ(anira_tensor_spec_time_ratio(spec.m_spec, &num, &den), ANIRA_OK);
    EXPECT_EQ(num, 1);
    EXPECT_EQ(den, 2);
    EXPECT_EQ(anira_tensor_spec_latency(spec.m_spec), 512);
    EXPECT_EQ(anira_tensor_spec_window_quantum(spec.m_spec), 0) << "none until set";
    ASSERT_EQ(anira_tensor_spec_set_window_quantum(spec.m_spec, 128), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_window_quantum(spec.m_spec), 128);

    const Spec state("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    EXPECT_EQ(anira_tensor_spec_state_source(state.m_spec), nullptr) << "unset";
    ASSERT_EQ(anira_tensor_spec_set_state_source(state.m_spec, "state_out"), ANIRA_OK);
    EXPECT_STREQ(anira_tensor_spec_state_source(state.m_spec), "state_out");

    // The NULL answers of both shapes.
    EXPECT_EQ(anira_tensor_spec_window(spec.m_spec, nullptr, &window_max, &overlap),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_window(nullptr, &window_min, &window_max, &overlap),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_time_ratio(spec.m_spec, &num, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_tensor_spec_time_ratio(nullptr, &num, &den), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(window_min, 2048) << "untouched on failure";
    EXPECT_EQ(anira_tensor_spec_name(nullptr), nullptr);
    EXPECT_EQ(anira_tensor_spec_dtype(nullptr), 0u);
    EXPECT_EQ(anira_tensor_spec_role(nullptr), ANIRA_ROLE_FORCE32);
    EXPECT_EQ(anira_tensor_spec_ndim(nullptr), 0u);
    EXPECT_EQ(anira_tensor_spec_latency(nullptr), 0);
    EXPECT_EQ(anira_tensor_spec_window_quantum(nullptr), 0);
    EXPECT_EQ(anira_tensor_spec_state_source(nullptr), nullptr);
}

// ---- the model config ------------------------------------------------------------------------

// The pointers are the config's own copies, valid until the next add_input or add_output moves
// them: every read below is taken right after the add it follows (reading a dead pointer is
// undefined behaviour, so the rule is stated here, not tested).
TEST(AbiReadBack, ConfigSpecsAreTheConfigsCopies) {
    const Model model;
    const Spec in("audio_in");
    const Spec gain("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC);
    const Spec out("audio_out");
    ASSERT_EQ(anira_tensor_spec_set_latency(out.m_spec, 256), ANIRA_OK);
    EXPECT_EQ(anira_model_config_num_inputs(model.m_config), 0u);
    ASSERT_EQ(anira_model_config_add_input(model.m_config, in.m_spec), ANIRA_OK);
    ASSERT_EQ(anira_model_config_add_input(model.m_config, gain.m_spec), ANIRA_OK);
    ASSERT_EQ(anira_model_config_add_output(model.m_config, out.m_spec), ANIRA_OK);
    EXPECT_EQ(anira_model_config_num_inputs(model.m_config), 2u);
    EXPECT_EQ(anira_model_config_num_outputs(model.m_config), 1u);
    const anira_tensor_spec* first = anira_model_config_input(model.m_config, 0);
    ASSERT_NE(first, nullptr);
    EXPECT_NE(first, in.m_spec) << "the config's own copy, not the caller's spec";
    EXPECT_STREQ(anira_tensor_spec_name(first), "audio_in");
    EXPECT_EQ(anira_tensor_spec_role(anira_model_config_input(model.m_config, 1)),
              ANIRA_ROLE_STATIC);
    const anira_tensor_spec* output = anira_model_config_output(model.m_config, 0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(anira_tensor_spec_latency(output), 256);
    // A later change of the caller's spec does not reach the copy.
    ASSERT_EQ(anira_tensor_spec_set_latency(out.m_spec, 1024), ANIRA_OK);
    EXPECT_EQ(anira_tensor_spec_latency(anira_model_config_output(model.m_config, 0)), 256);

    EXPECT_EQ(anira_model_config_input(model.m_config, 2), nullptr) << "out of range";
    EXPECT_EQ(anira_model_config_output(model.m_config, 1), nullptr);
    EXPECT_EQ(anira_model_config_input(nullptr, 0), nullptr);
    EXPECT_EQ(anira_model_config_output(nullptr, 0), nullptr);
    EXPECT_EQ(anira_model_config_num_inputs(nullptr), 0u);
    EXPECT_EQ(anira_model_config_num_outputs(nullptr), 0u);
}

TEST(AbiReadBack, ConfigScalars) {
    const Model model;
    // The defaults a fresh config answers.
    EXPECT_EQ(anira_test::default_engine(model.m_config),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_NONE, ""}));
    EXPECT_EQ(anira_model_config_state(model.m_config), ANIRA_MODEL_STATELESS);
    EXPECT_EQ(anira_model_config_max_instances(model.m_config), ANIRA_INSTANCES_AUTO)
        << "never set: left to the pool, stored unresolved";
    EXPECT_EQ(anira_model_config_anchor(model.m_config), nullptr);

    ASSERT_EQ(anira_model_config_set_default_engine(model.m_config,
                                                    ANIRA_ENGINE_LIBTORCH,
                                                    nullptr,
                                                    nullptr),
              ANIRA_OK);
    EXPECT_EQ(anira_test::default_engine(model.m_config),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_LIBTORCH, ""}));
    ASSERT_EQ(anira_model_config_set_default_engine(model.m_config,
                                                    ANIRA_ENGINE_CUSTOM,
                                                    "org.example.engine",
                                                    nullptr),
              ANIRA_OK);
    EXPECT_EQ(anira_test::default_engine(model.m_config),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_CUSTOM, "org.example.engine"}))
        << "a custom default";
    ASSERT_EQ(
        anira_model_config_set_default_engine(model.m_config, ANIRA_ENGINE_NONE, nullptr, nullptr),
        ANIRA_OK);
    EXPECT_EQ(anira_test::default_engine(model.m_config),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_NONE, ""}))
        << "back to plan 0";

    // The default provider: none, one of the enum, a custom name, none again.
    EXPECT_EQ(anira_test::default_provider(model.m_config),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}));
    ASSERT_EQ(
        anira_model_config_set_default_provider(model.m_config, ANIRA_PROVIDER_COREML, nullptr),
        ANIRA_OK);
    EXPECT_EQ(anira_test::default_provider(model.m_config),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_COREML, ""}));
    ASSERT_EQ(anira_model_config_set_default_provider(model.m_config,
                                                      ANIRA_PROVIDER_CUSTOM,
                                                      "com.example.npu"),
              ANIRA_OK);
    EXPECT_EQ(anira_test::default_provider(model.m_config),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_CUSTOM, "com.example.npu"}))
        << "a custom default provider";
    ASSERT_EQ(anira_model_config_set_default_provider(model.m_config, ANIRA_PROVIDER_NONE, nullptr),
              ANIRA_OK);
    EXPECT_EQ(anira_test::default_provider(model.m_config),
              (anira_test::ProviderRead{ANIRA_OK, ANIRA_PROVIDER_NONE, ""}))
        << "none again";

    ASSERT_EQ(anira_model_config_set_state(model.m_config, ANIRA_MODEL_STATEFUL), ANIRA_OK);
    EXPECT_EQ(anira_model_config_state(model.m_config), ANIRA_MODEL_STATEFUL);
    ASSERT_EQ(anira_model_config_set_max_instances(model.m_config, 4), ANIRA_OK);
    EXPECT_EQ(anira_model_config_max_instances(model.m_config), 4u);

    ASSERT_EQ(anira_model_config_set_anchor(model.m_config, "audio_out"), ANIRA_OK);
    EXPECT_STREQ(anira_model_config_anchor(model.m_config), "audio_out")
        << "as written, unresolved";
    ASSERT_EQ(anira_model_config_set_anchor(model.m_config, nullptr), ANIRA_OK);
    EXPECT_EQ(anira_model_config_anchor(model.m_config), nullptr) << "NULL restores the default";
    ASSERT_EQ(anira_model_config_set_anchor(model.m_config, "audio_out"), ANIRA_OK);
    ASSERT_EQ(anira_model_config_set_anchor(model.m_config, ""), ANIRA_OK);
    EXPECT_EQ(anira_model_config_anchor(model.m_config), nullptr) << "so does the empty name";

    // The pair getters' refusals: a NULL config, a NULL value out-parameter, an entry out of
    // range; nothing is written then. The id out-parameter may be NULL (the value alone).
    anira_engine engine = ANIRA_ENGINE_FORCE32;
    const char* id = "untouched";
    EXPECT_EQ(anira_model_config_default_engine(nullptr, &engine, &id),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_default_engine(model.m_config, nullptr, &id),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(engine, ANIRA_ENGINE_FORCE32) << "written on ANIRA_OK only";
    EXPECT_STREQ(id, "untouched");
    EXPECT_EQ(anira_model_config_default_engine(model.m_config, &engine, nullptr), ANIRA_OK);
    EXPECT_EQ(engine, ANIRA_ENGINE_NONE);
    anira_provider provider = ANIRA_PROVIDER_FORCE32;
    EXPECT_EQ(anira_model_config_default_provider(nullptr, &provider, &id),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_default_provider(model.m_config, nullptr, &id),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_default_provider(model.m_config, &provider, nullptr), ANIRA_OK);
    EXPECT_EQ(provider, ANIRA_PROVIDER_NONE);
    EXPECT_EQ(anira_model_config_model_engine(model.m_config, 0, &engine, &id),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "no entry";
    EXPECT_EQ(anira_model_config_model_provider(model.m_config, 0, &provider, &id),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "no entry";
    EXPECT_STREQ(id, "untouched");
    EXPECT_EQ(anira_model_config_state(nullptr), ANIRA_MODEL_STATE_FORCE32);
    EXPECT_EQ(anira_model_config_max_instances(nullptr), 0u);
    EXPECT_EQ(anira_model_config_anchor(nullptr), nullptr);
}

TEST(AbiReadBack, ConfigTensorRecords) {
    Model model;
    uint32_t index = 99;
    ASSERT_EQ(anira_model_config_add_model_path(model.m_config,
                                                ANIRA_ENGINE_ONNXRUNTIME,
                                                nullptr,
                                                "model.onnx",
                                                &index,
                                                &model.m_err),
              ANIRA_OK);
    ASSERT_EQ(index, 0u);
    EXPECT_EQ(anira_model_config_tensor_name(model.m_config, 0, "audio_in"), nullptr)
        << "positional without a record";
    ASSERT_EQ(anira_model_config_set_tensor_name(model.m_config, 0, "audio_in", "input_0"),
              ANIRA_OK);
    EXPECT_STREQ(anira_model_config_tensor_name(model.m_config, 0, "audio_in"), "input_0");

    // The count protocol: no record is count 0 and OK, the NULL array asks for the length, a
    // short array is ANIRA_INCOMPLETE with its capacity written and the length in count.
    EXPECT_TRUE(layout_of(model.m_config, 0, "audio_in").empty()) << "a name record alone";
    EXPECT_TRUE(layout_of(model.m_config, 0, "gain").empty()) << "no record";
    const std::array<uint32_t, 3> layout = {0, 2, 1};
    ASSERT_EQ(anira_model_config_set_tensor_layout(model.m_config, 0, "audio_in", layout.data(), 3),
              ANIRA_OK);
    EXPECT_EQ(layout_of(model.m_config, 0, "audio_in"), (std::vector<uint32_t>{0, 2, 1}));
    std::array<uint32_t, 3> shorter = {7, 7, 7};
    uint32_t count = 2;
    EXPECT_EQ(
        anira_model_config_tensor_layout(model.m_config, 0, "audio_in", &count, shorter.data()),
        ANIRA_INCOMPLETE);
    EXPECT_EQ(count, 3u) << "the length";
    EXPECT_EQ(shorter[0], 0u);
    EXPECT_EQ(shorter[1], 2u);
    EXPECT_EQ(shorter[2], 7u) << "nothing past the capacity";
    const std::array<uint32_t, 2> inserted = {0, ANIRA_AXIS_INSERT};
    ASSERT_EQ(anira_model_config_set_tensor_layout(model.m_config, 0, "gain", inserted.data(), 2),
              ANIRA_OK);
    EXPECT_EQ(layout_of(model.m_config, 0, "gain"), (std::vector<uint32_t>{0, ANIRA_AXIS_INSERT}));
    EXPECT_EQ(anira_model_config_tensor_name(model.m_config, 0, "gain"), nullptr)
        << "a layout record alone binds positionally";
    // The clear: the layout goes, the name stays.
    ASSERT_EQ(anira_model_config_set_tensor_layout(model.m_config, 0, "audio_in", nullptr, 0),
              ANIRA_OK);
    EXPECT_TRUE(layout_of(model.m_config, 0, "audio_in").empty());
    EXPECT_STREQ(anira_model_config_tensor_name(model.m_config, 0, "audio_in"), "input_0");

    count = 5;
    EXPECT_EQ(anira_model_config_tensor_layout(model.m_config, 1, "gain", &count, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "index out of range";
    EXPECT_EQ(anira_model_config_tensor_layout(model.m_config, 0, "", &count, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_tensor_layout(model.m_config, 0, nullptr, &count, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_tensor_layout(model.m_config, 0, "gain", nullptr, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_model_config_tensor_layout(nullptr, 0, "gain", &count, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(count, 5u) << "untouched on failure";
    EXPECT_EQ(anira_model_config_tensor_name(model.m_config, 1, "audio_in"), nullptr);
    EXPECT_EQ(anira_model_config_tensor_name(model.m_config, 0, nullptr), nullptr);
    EXPECT_EQ(anira_model_config_tensor_name(nullptr, 0, "audio_in"), nullptr);
}

TEST(AbiReadBack, ConfigModelExtensions) {
    Model model;
    ASSERT_EQ(anira_model_config_add_model_path(model.m_config,
                                                ANIRA_ENGINE_LIBTORCH,
                                                nullptr,
                                                "model.pt",
                                                nullptr,
                                                &model.m_err),
              ANIRA_OK);
    ASSERT_EQ(anira_model_config_add_model_path(model.m_config,
                                                ANIRA_ENGINE_EXECUTORCH,
                                                nullptr,
                                                "model.pte",
                                                nullptr,
                                                &model.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_model_config_model_ext(model.m_config, 0, "entry"), nullptr) << "absent";

    // Set as a struct: the name is copied, the record read within its struct_size.
    std::string name = "forward_streaming";
    anira_ext_entry entry = ANIRA_EXT_ENTRY_INIT;
    entry.name = name.c_str();
    ASSERT_EQ(anira_model_config_set_model_ext(model.m_config, 0, &entry.header, &model.m_err),
              ANIRA_OK);
    name.assign("changed");
    const anira_ext_header* header = anira_model_config_model_ext(model.m_config, 0, "entry");
    ASSERT_NE(header, nullptr);
    EXPECT_STREQ(header->kind, "entry");
    EXPECT_EQ(header->version, 1u);
    ASSERT_GE(header->struct_size, sizeof(anira_ext_entry));
    EXPECT_NE(header, &entry.header) << "the config's own record";
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the header is the first member
    EXPECT_STREQ(reinterpret_cast<const anira_ext_entry*>(header)->name, "forward_streaming");

    // Set as JSON: the same typed record.
    static constexpr const char* k_entry = R"({"name": "decode"})";
    ASSERT_EQ(anira_model_config_set_model_ext_json(model.m_config,
                                                    1,
                                                    "entry",
                                                    k_entry,
                                                    std::strlen(k_entry),
                                                    &model.m_err),
              ANIRA_OK);
    header = anira_model_config_model_ext(model.m_config, 1, "entry");
    ASSERT_NE(header, nullptr);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the header is the first member
    EXPECT_STREQ(reinterpret_cast<const anira_ext_entry*>(header)->name, "decode");

    // An unknown kind is stored for prepare to name, and answers NULL.
    static constexpr const char* k_unknown = R"({"flag": true})";
    ASSERT_EQ(anira_model_config_set_model_ext_json(model.m_config,
                                                    0,
                                                    "com.example.unknown",
                                                    k_unknown,
                                                    std::strlen(k_unknown),
                                                    &model.m_err),
              ANIRA_OK);
    EXPECT_EQ(anira_model_config_model_ext(model.m_config, 0, "com.example.unknown"), nullptr);
    EXPECT_NE(anira_model_config_model_ext(model.m_config, 0, "entry"), nullptr)
        << "one slot per kind: the entry is still there";
    EXPECT_EQ(anira_model_config_model_ext(model.m_config, 2, "entry"), nullptr);
    EXPECT_EQ(anira_model_config_model_ext(model.m_config, 0, nullptr), nullptr);
    EXPECT_EQ(anira_model_config_model_ext(nullptr, 0, "entry"), nullptr);
}

TEST(AbiReadBack, ALoadedModelFileAnswersTheSame) {
    const Model model(anira_test::k_model_v3);
    ASSERT_EQ(model.m_status, ANIRA_OK) << model.m_err.message;
    const anira_model_config* config = model.m_config;
    EXPECT_EQ(anira_test::default_engine(config),
              (anira_test::EngineRead{ANIRA_OK, ANIRA_ENGINE_ONNXRUNTIME, ""}));
    EXPECT_EQ(anira_model_config_state(config), ANIRA_MODEL_STATELESS);
    EXPECT_EQ(anira_model_config_max_instances(config), 4u);
    EXPECT_STREQ(anira_model_config_anchor(config), "mask_out");
    // The entries' tensor records: the string form, the object form, the inserted unit axis.
    EXPECT_STREQ(anira_model_config_tensor_name(config, 0, "audio_in"), "input_0");
    EXPECT_STREQ(anira_model_config_tensor_name(config, 1, "audio_in"), "x");
    EXPECT_EQ(layout_of(config, 1, "gain"), (std::vector<uint32_t>{0, ANIRA_AXIS_INSERT}));
    EXPECT_EQ(anira_model_config_tensor_name(config, 1, "gain"), nullptr);
    const anira_ext_header* header = anira_model_config_model_ext(config, 1, "entry");
    ASSERT_NE(header, nullptr);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): the header is the first member
    EXPECT_STREQ(reinterpret_cast<const anira_ext_entry*>(header)->name, "forward_streaming");
    EXPECT_EQ(anira_model_config_model_ext(config, 0, "entry"), nullptr);

    ASSERT_EQ(anira_model_config_num_inputs(config), 2u);
    ASSERT_EQ(anira_model_config_num_outputs(config), 1u);
    const anira_tensor_spec* audio_in = anira_model_config_input(config, 0);
    EXPECT_STREQ(anira_tensor_spec_name(audio_in), "audio_in");
    EXPECT_EQ(anira_tensor_spec_dtype(audio_in), ANIRA_DTYPE_F32);
    EXPECT_EQ(anira_tensor_spec_role(audio_in), ANIRA_ROLE_STREAMED);
    ASSERT_EQ(anira_tensor_spec_ndim(audio_in), 3u);
    anira_axis_tag tag = ANIRA_AXIS_ANY;
    int64_t extent = 0;
    EXPECT_EQ(anira_tensor_spec_axis(audio_in, 1, &tag, &extent), ANIRA_OK);
    EXPECT_EQ(tag, ANIRA_AXIS_CHANNEL);
    EXPECT_EQ(extent, 2);
    EXPECT_EQ(anira_tensor_spec_axis(audio_in, 2, &tag, &extent), ANIRA_OK);
    EXPECT_EQ(tag, ANIRA_AXIS_TIME);
    EXPECT_EQ(extent, ANIRA_DYNAMIC) << "the dynamic Time extent";
    int64_t window_min = 0;
    int64_t window_max = 0;
    int64_t overlap = 0;
    EXPECT_EQ(anira_tensor_spec_window(audio_in, &window_min, &window_max, &overlap), ANIRA_OK);
    EXPECT_EQ(window_min, 2048);
    EXPECT_EQ(window_max, 8192);
    EXPECT_EQ(overlap, 1024);
    EXPECT_EQ(anira_tensor_spec_role(anira_model_config_input(config, 1)), ANIRA_ROLE_STATIC);

    const anira_tensor_spec* mask_out = anira_model_config_output(config, 0);
    EXPECT_STREQ(anira_tensor_spec_name(mask_out), "mask_out");
    EXPECT_EQ(anira_tensor_spec_latency(mask_out), 512);
    EXPECT_EQ(anira_tensor_spec_window(mask_out, &window_min, &window_max, &overlap), ANIRA_OK);
    EXPECT_EQ(window_max, ANIRA_UNBOUNDED);
    int64_t num = 0;
    int64_t den = 0;
    EXPECT_EQ(anira_tensor_spec_time_ratio(mask_out, &num, &den), ANIRA_OK);
    EXPECT_EQ(num, 1);
    EXPECT_EQ(den, 2);
}

// ---- the contract ----------------------------------------------------------------------------

TEST(AbiReadBack, HardContractAnswersEverySetter) {
    const Contract hard(64, 512, 48000.0);
    double host_block_min = 0.0;
    double host_block_max = 0.0;
    double host_rate = 0.0;
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract,
                                              &host_block_min,
                                              &host_block_max,
                                              &host_rate),
              ANIRA_OK);
    EXPECT_EQ(host_block_min, 64.0);
    EXPECT_EQ(host_block_max, 512.0);
    EXPECT_EQ(host_rate, 48000.0);
    // The defaults of a fresh Hard contract.
    anira_budget_kind budget = ANIRA_BUDGET_EXPLICIT;
    double budget_ms = -1.0;
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, &budget, &budget_ms), ANIRA_OK);
    EXPECT_EQ(budget, ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(budget_ms, 0.0);
    anira_warmup_mode warmup = ANIRA_WARMUP_NONE;
    uint32_t iterations = 99;
    EXPECT_EQ(anira_contract_hard_warmup(hard.m_contract, &warmup, &iterations), ANIRA_OK);
    EXPECT_EQ(warmup, ANIRA_WARMUP_UNTIL_STABLE);
    EXPECT_EQ(iterations, 0u);
    anira_miss_policy policy = ANIRA_MISS_ZEROS;
    EXPECT_EQ(anira_contract_hard_on_miss(hard.m_contract, &policy), ANIRA_OK);
    EXPECT_EQ(policy, ANIRA_MISS_BYPASS);
    int user = 0;
    anira_miss_fn fn = &decline_miss;
    void* user_data = &user;
    EXPECT_EQ(anira_contract_hard_miss_fn(hard.m_contract, &fn, &user_data), ANIRA_OK);
    EXPECT_EQ(fn, nullptr);
    EXPECT_EQ(user_data, nullptr);
    double ratio = 0.5;
    EXPECT_EQ(anira_contract_hard_driver_ratio(hard.m_contract, &ratio), ANIRA_OK);
    EXPECT_EQ(ratio, ANIRA_DRIVER_RATIO_AUTO) << "never set: stored as AUTO, resolved by prepare";
    EXPECT_EQ(anira_contract_hard_num_ring_dtypes(hard.m_contract), 0u);
    EXPECT_EQ(anira_contract_edge_cost(hard.m_contract), ANIRA_EDGE_UNKNOWN) << "no limit";

    // Every setter, then its getter.
    ASSERT_EQ(anira_contract_hard_set_host_blocks(hard.m_contract, 128, 1024, 44100.0), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_budget(hard.m_contract, ANIRA_BUDGET_EXPLICIT, 42.66),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_warmup(hard.m_contract, ANIRA_WARMUP_FIXED, 5), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_on_miss(hard.m_contract, ANIRA_MISS_CALLBACK), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_miss_fn(hard.m_contract, &decline_miss, &user), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, 0.5), ANIRA_OK);
    ASSERT_EQ(anira_contract_set_edge_cost(hard.m_contract, ANIRA_EDGE_ZERO_COPY), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract,
                                              &host_block_min,
                                              &host_block_max,
                                              &host_rate),
              ANIRA_OK);
    EXPECT_EQ(host_block_min, 128.0);
    EXPECT_EQ(host_block_max, 1024.0);
    EXPECT_EQ(host_rate, 44100.0);
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, &budget, &budget_ms), ANIRA_OK);
    EXPECT_EQ(budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(budget_ms, 42.66);
    EXPECT_EQ(anira_contract_hard_warmup(hard.m_contract, &warmup, &iterations), ANIRA_OK);
    EXPECT_EQ(warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(iterations, 5u);
    EXPECT_EQ(anira_contract_hard_on_miss(hard.m_contract, &policy), ANIRA_OK);
    EXPECT_EQ(policy, ANIRA_MISS_CALLBACK);
    EXPECT_EQ(anira_contract_hard_miss_fn(hard.m_contract, &fn, &user_data), ANIRA_OK);
    EXPECT_EQ(fn, &decline_miss);
    EXPECT_EQ(user_data, &user);
    EXPECT_EQ(anira_contract_hard_driver_ratio(hard.m_contract, &ratio), ANIRA_OK);
    EXPECT_EQ(ratio, 0.5);
    EXPECT_EQ(anira_contract_edge_cost(hard.m_contract), ANIRA_EDGE_ZERO_COPY);
    // A budget kind back to MEASURED reads 0 ms; a warmup that is not FIXED reads 0 iterations.
    ASSERT_EQ(anira_contract_hard_set_budget(hard.m_contract, ANIRA_BUDGET_MEASURED, 0.0),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_warmup(hard.m_contract, ANIRA_WARMUP_UNTIL_STABLE, 7),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, &budget, &budget_ms), ANIRA_OK);
    EXPECT_EQ(budget_ms, 0.0);
    EXPECT_EQ(anira_contract_hard_warmup(hard.m_contract, &warmup, &iterations), ANIRA_OK);
    EXPECT_EQ(iterations, 0u);
}

TEST(AbiReadBack, RingDtypesAreEnumeratedInBytewiseOrder) {
    const Contract hard(512, 512, 48000.0);
    // Set out of order; "Z" sorts before "a" bytewise.
    ASSERT_EQ(anira_contract_hard_set_ring_dtype(hard.m_contract, "mask_out", ANIRA_DTYPE_F32),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_ring_dtype(hard.m_contract, "audio_in", ANIRA_DTYPE_I16),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_ring_dtype(hard.m_contract, "Zeta", ANIRA_DTYPE_I32),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_num_ring_dtypes(hard.m_contract), 3u);
    const std::array<const char*, 3> names = {"Zeta", "audio_in", "mask_out"};
    const std::array<anira_dtype, 3> dtypes = {ANIRA_DTYPE_I32, ANIRA_DTYPE_I16, ANIRA_DTYPE_F32};
    for (uint32_t i = 0; i < 3; ++i) {
        const char* canonical = nullptr;
        anira_dtype dtype = 0;
        EXPECT_EQ(anira_contract_hard_ring_dtype(hard.m_contract, i, &canonical, &dtype), ANIRA_OK);
        EXPECT_STREQ(canonical, names.at(i)) << i;
        EXPECT_EQ(dtype, dtypes.at(i)) << i;
    }
    // An overwrite keeps the count; set to F32 it is still listed (what a lookup could not tell).
    ASSERT_EQ(anira_contract_hard_set_ring_dtype(hard.m_contract, "audio_in", ANIRA_DTYPE_F32),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_num_ring_dtypes(hard.m_contract), 3u);
    const char* canonical = "untouched";
    anira_dtype dtype = ANIRA_DTYPE_I8;
    EXPECT_EQ(anira_contract_hard_ring_dtype(hard.m_contract, 1, &canonical, &dtype), ANIRA_OK);
    EXPECT_EQ(dtype, ANIRA_DTYPE_F32);
    canonical = "untouched";
    dtype = ANIRA_DTYPE_I8;
    EXPECT_EQ(anira_contract_hard_ring_dtype(hard.m_contract, 3, &canonical, &dtype),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_ring_dtype(hard.m_contract, 0, nullptr, &dtype),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_ring_dtype(hard.m_contract, 0, &canonical, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_ring_dtype(nullptr, 0, &canonical, &dtype),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_STREQ(canonical, "untouched");
    EXPECT_EQ(dtype, ANIRA_DTYPE_I8);
    EXPECT_EQ(anira_contract_hard_num_ring_dtypes(nullptr), 0u);
}

TEST(AbiReadBack, DeclaredLatenciesAreEnumeratedInBytewiseOrder) {
    const Contract hard(512, 512, 48000.0);
    EXPECT_EQ(anira_contract_hard_num_latencies(hard.m_contract), 0u) << "none declared";
    ASSERT_EQ(anira_contract_hard_set_latency(hard.m_contract, "mask_out", 2048), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_set_latency(hard.m_contract, "audio_out", 1024), ANIRA_OK);
    ASSERT_EQ(anira_contract_hard_num_latencies(hard.m_contract), 2u);
    const char* canonical = nullptr;
    uint32_t samples = 0;
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 0, &canonical, &samples), ANIRA_OK);
    EXPECT_STREQ(canonical, "audio_out");
    EXPECT_EQ(samples, 1024u);
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 1, &canonical, &samples), ANIRA_OK);
    EXPECT_STREQ(canonical, "mask_out");
    EXPECT_EQ(samples, 2048u);
    // The overwrite keeps the count; the bound is refused at set and leaves the figure.
    ASSERT_EQ(anira_contract_hard_set_latency(hard.m_contract, "audio_out", 4096), ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_set_latency(hard.m_contract, "audio_out", 0x80000000U),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_num_latencies(hard.m_contract), 2u);
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 0, &canonical, &samples), ANIRA_OK);
    EXPECT_EQ(samples, 4096u);

    canonical = "untouched";
    samples = 7;
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 2, &canonical, &samples),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 0, nullptr, &samples),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_latency(hard.m_contract, 0, &canonical, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_latency(nullptr, 0, &canonical, &samples),
              ANIRA_ERROR_INVALID_ARGUMENT);
    const Contract async_contract;
    EXPECT_EQ(anira_contract_hard_latency(async_contract.m_contract, 0, &canonical, &samples),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_STREQ(canonical, "untouched");
    EXPECT_EQ(samples, 7u);
    EXPECT_EQ(anira_contract_hard_num_latencies(async_contract.m_contract), 0u);
    EXPECT_EQ(anira_contract_hard_num_latencies(nullptr), 0u);

    // A contract file carries them under "latencies".
    static constexpr const char* k_file = R"({ "hard": {
        "host_block_min": 512, "host_block_max": 512, "host_rate": 48000, "latencies": {"audio_out": 1536}
    } })";
    const Contract loaded(k_file);
    ASSERT_EQ(loaded.m_status, ANIRA_OK) << loaded.m_err.message;
    ASSERT_EQ(anira_contract_hard_num_latencies(loaded.m_contract), 1u);
    EXPECT_EQ(anira_contract_hard_latency(loaded.m_contract, 0, &canonical, &samples), ANIRA_OK);
    EXPECT_STREQ(canonical, "audio_out");
    EXPECT_EQ(samples, 1536u);
}

TEST(AbiReadBack, TheHardFamilyIsWrongContractOnAsync) {
    const Contract async_contract;
    uint32_t u = 7;
    double d = -1.0;
    anira_budget_kind budget = ANIRA_BUDGET_EXPLICIT;
    anira_warmup_mode warmup = ANIRA_WARMUP_NONE;
    anira_miss_policy policy = ANIRA_MISS_ZEROS;
    anira_miss_fn fn = &decline_miss;
    void* user_data = &u;
    const char* canonical = "untouched";
    anira_dtype dtype = ANIRA_DTYPE_I8;
    const anira_contract* c = async_contract.m_contract;
    EXPECT_EQ(anira_contract_hard_host_blocks(c, &d, &d, &d), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_budget(c, &budget, &d), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_warmup(c, &warmup, &u), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_on_miss(c, &policy), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_miss_fn(c, &fn, &user_data), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_driver_ratio(c, &d), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_ring_dtype(c, 0, &canonical, &dtype), ANIRA_ERROR_WRONG_CONTRACT)
        << "the kind before the index";
    EXPECT_EQ(anira_contract_hard_num_ring_dtypes(c), 0u);
    // Nothing written on any of them.
    EXPECT_EQ(u, 7u);
    EXPECT_EQ(d, -1.0);
    EXPECT_EQ(budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(warmup, ANIRA_WARMUP_NONE);
    EXPECT_EQ(policy, ANIRA_MISS_ZEROS);
    EXPECT_EQ(fn, &decline_miss);
    EXPECT_EQ(user_data, &u);
    EXPECT_STREQ(canonical, "untouched");
    EXPECT_EQ(dtype, ANIRA_DTYPE_I8);
    // The edge cost is common to both kinds.
    EXPECT_EQ(anira_contract_edge_cost(c), ANIRA_EDGE_UNKNOWN) << "no limit";
    ASSERT_EQ(anira_contract_set_edge_cost(async_contract.m_contract, ANIRA_EDGE_ZERO_COPY),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_edge_cost(c), ANIRA_EDGE_ZERO_COPY);
    // ANIRA_EDGE_UNKNOWN as the limit restores no limit.
    ASSERT_EQ(anira_contract_set_edge_cost(async_contract.m_contract, ANIRA_EDGE_UNKNOWN),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_edge_cost(c), ANIRA_EDGE_UNKNOWN);
}

TEST(AbiReadBack, TheNullAnswersOfTheContract) {
    const Contract hard(1, 1, 1.0);
    uint32_t u = 7;
    double d = -1.0;
    anira_budget_kind budget = ANIRA_BUDGET_EXPLICIT;
    anira_warmup_mode warmup = ANIRA_WARMUP_NONE;
    anira_miss_policy policy = ANIRA_MISS_ZEROS;
    anira_miss_fn fn = &decline_miss;
    void* user_data = &u;
    // A NULL handle first, then a NULL out-parameter: INVALID_ARGUMENT before the kind.
    EXPECT_EQ(anira_contract_hard_host_blocks(nullptr, &d, &d, &d), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract, nullptr, &d, &d),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract, &d, nullptr, &d),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract, &d, &d, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_budget(nullptr, &budget, &d), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, nullptr, &d),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, &budget, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_warmup(nullptr, &warmup, &u), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_warmup(hard.m_contract, nullptr, &u),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_warmup(hard.m_contract, &warmup, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_on_miss(nullptr, &policy), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_on_miss(hard.m_contract, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_miss_fn(nullptr, &fn, &user_data), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_miss_fn(hard.m_contract, nullptr, &user_data),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_miss_fn(hard.m_contract, &fn, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_driver_ratio(nullptr, &d), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_driver_ratio(hard.m_contract, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    const Contract async_contract;
    EXPECT_EQ(anira_contract_hard_driver_ratio(async_contract.m_contract, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "the NULL out-parameter before the kind";
    EXPECT_EQ(u, 7u);
    EXPECT_EQ(d, -1.0);
    EXPECT_EQ(budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(warmup, ANIRA_WARMUP_NONE);
    EXPECT_EQ(policy, ANIRA_MISS_ZEROS);
    EXPECT_EQ(fn, &decline_miss);
    EXPECT_EQ(anira_contract_edge_cost(nullptr), ANIRA_EDGE_UNKNOWN) << "no limit";
}

// anira_contract_set_scheduling, common to both kinds as the edge cost: AUTO and 0 until set, a
// pair read back as stored, each policy's range; a Hard contract refuses NORMAL with CONFIG
// (a Hard handler is always REALTIME), and a refusal leaves the pair as it was.
TEST(AbiReadBack, TheSchedulingIsCommonToBothKindsAndHardRefusesNormal) {
    const Contract hard(1, 1, 1.0);
    const Contract async_contract;
    const auto read = [](const anira_contract* contract) {
        anira_scheduling policy = ANIRA_SCHEDULING_FORCE32;
        int32_t value = -99;
        EXPECT_EQ(anira_contract_scheduling(contract, &policy, &value), ANIRA_OK);
        return std::pair{policy, value};
    };
    for (const anira_contract* contract : {hard.m_contract, async_contract.m_contract}) {
        EXPECT_EQ(read(contract), std::pair(ANIRA_SCHEDULING_AUTO, int32_t{0})) << "never set";
    }

    // REALTIME on either kind, its priority from 1 to 99; AUTO back again with 0.
    for (anira_contract* contract : {hard.m_contract, async_contract.m_contract}) {
        for (const int32_t priority : {1, 60, 99}) {
            ASSERT_EQ(anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_REALTIME, priority),
                      ANIRA_OK);
            EXPECT_EQ(read(contract), std::pair(ANIRA_SCHEDULING_REALTIME, priority));
        }
        for (const int32_t priority : {0, 100, -1}) {
            EXPECT_EQ(anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_REALTIME, priority),
                      ANIRA_ERROR_INVALID_ARGUMENT)
                << priority;
        }
        EXPECT_EQ(anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_AUTO, 80),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << "AUTO takes 0";
        EXPECT_EQ(anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_FORCE32, 0),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << "a value anira_scheduling does not name";
        EXPECT_EQ(read(contract), std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{99}))
            << "a refusal leaves the pair as it was";
        ASSERT_EQ(anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_AUTO, 0), ANIRA_OK);
        EXPECT_EQ(read(contract), std::pair(ANIRA_SCHEDULING_AUTO, int32_t{0}));
    }

    // NORMAL: an Async contract's, its nice value from -20 to 19.
    for (const int32_t nice : {-20, 0, 19}) {
        ASSERT_EQ(
            anira_contract_set_scheduling(async_contract.m_contract, ANIRA_SCHEDULING_NORMAL, nice),
            ANIRA_OK);
        EXPECT_EQ(read(async_contract.m_contract), std::pair(ANIRA_SCHEDULING_NORMAL, nice));
    }
    for (const int32_t nice : {-21, 20}) {
        EXPECT_EQ(
            anira_contract_set_scheduling(async_contract.m_contract, ANIRA_SCHEDULING_NORMAL, nice),
            ANIRA_ERROR_INVALID_ARGUMENT)
            << nice;
    }
    // A Hard contract refuses NORMAL whatever its value, a legal nice included.
    ASSERT_EQ(anira_contract_set_scheduling(hard.m_contract, ANIRA_SCHEDULING_REALTIME, 70),
              ANIRA_OK);
    for (const int32_t nice : {0, -20, 19, 40}) {
        EXPECT_EQ(anira_contract_set_scheduling(hard.m_contract, ANIRA_SCHEDULING_NORMAL, nice),
                  ANIRA_ERROR_CONFIG)
            << nice;
    }
    EXPECT_EQ(read(hard.m_contract), std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{70}));

    // The NULL answers: nothing written.
    anira_scheduling policy = ANIRA_SCHEDULING_NORMAL;
    int32_t value = 7;
    EXPECT_EQ(anira_contract_set_scheduling(nullptr, ANIRA_SCHEDULING_AUTO, 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_scheduling(nullptr, &policy, &value), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_scheduling(hard.m_contract, nullptr, &value),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_scheduling(hard.m_contract, &policy, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(policy, ANIRA_SCHEDULING_NORMAL);
    EXPECT_EQ(value, 7);
}

TEST(AbiReadBack, ALoadedContractFileAnswersTheSame) {
    const Contract hard(anira_test::k_contract_hard_v3);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_err.message;
    double host_block_min = 0.0;
    double host_block_max = 0.0;
    double host_rate = 0.0;
    EXPECT_EQ(anira_contract_hard_host_blocks(hard.m_contract,
                                              &host_block_min,
                                              &host_block_max,
                                              &host_rate),
              ANIRA_OK);
    EXPECT_EQ(host_block_min, 512.0);
    EXPECT_EQ(host_block_max, 512.0);
    EXPECT_EQ(host_rate, 48000.0);
    anira_budget_kind budget = ANIRA_BUDGET_EXPLICIT;
    double budget_ms = -1.0;
    EXPECT_EQ(anira_contract_hard_budget(hard.m_contract, &budget, &budget_ms), ANIRA_OK);
    EXPECT_EQ(budget, ANIRA_BUDGET_MEASURED);
    anira_miss_policy policy = ANIRA_MISS_ZEROS;
    EXPECT_EQ(anira_contract_hard_on_miss(hard.m_contract, &policy), ANIRA_OK);
    EXPECT_EQ(policy, ANIRA_MISS_BYPASS);
    EXPECT_EQ(anira_contract_hard_num_ring_dtypes(hard.m_contract), 0u);

    static constexpr const char* k_typed = R"({ "hard": {
        "host_block_min": 256, "host_block_max": 1024, "host_rate": 44100,
        "budget": {"ms": 2.5}, "warmup": {"fixed": 3}, "on_miss": "zeros", "driver_ratio": 0.25,
        "ring_dtypes": {"audio_in": "int16"}
    }, "edge_cost": "zero_copy" })";
    const Contract typed(k_typed);
    ASSERT_EQ(typed.m_status, ANIRA_OK) << typed.m_err.message;
    EXPECT_EQ(anira_contract_hard_budget(typed.m_contract, &budget, &budget_ms), ANIRA_OK);
    EXPECT_EQ(budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(budget_ms, 2.5);
    anira_warmup_mode warmup = ANIRA_WARMUP_NONE;
    uint32_t iterations = 0;
    EXPECT_EQ(anira_contract_hard_warmup(typed.m_contract, &warmup, &iterations), ANIRA_OK);
    EXPECT_EQ(warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(iterations, 3u);
    EXPECT_EQ(anira_contract_hard_on_miss(typed.m_contract, &policy), ANIRA_OK);
    EXPECT_EQ(policy, ANIRA_MISS_ZEROS);
    double ratio = 0.0;
    EXPECT_EQ(anira_contract_hard_driver_ratio(typed.m_contract, &ratio), ANIRA_OK);
    EXPECT_EQ(ratio, 0.25);
    ASSERT_EQ(anira_contract_hard_num_ring_dtypes(typed.m_contract), 1u);
    const char* canonical = nullptr;
    anira_dtype dtype = 0;
    EXPECT_EQ(anira_contract_hard_ring_dtype(typed.m_contract, 0, &canonical, &dtype), ANIRA_OK);
    EXPECT_STREQ(canonical, "audio_in");
    EXPECT_EQ(dtype, ANIRA_DTYPE_I16);
    EXPECT_EQ(anira_contract_edge_cost(typed.m_contract), ANIRA_EDGE_ZERO_COPY);

    const Contract async_contract(anira_test::k_contract_async_v3);
    ASSERT_EQ(async_contract.m_status, ANIRA_OK) << async_contract.m_err.message;
    EXPECT_EQ(anira_contract_hard_on_miss(async_contract.m_contract, &policy),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_edge_cost(async_contract.m_contract), ANIRA_EDGE_ZERO_COPY);
    double deadline_ms = 0.0;
    EXPECT_EQ(anira_contract_async_deadline(async_contract.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, 33.3);
    anira_late_policy on_late = ANIRA_LATE_FINISH;
    uint32_t parallel = 0;
    uint32_t max_tickets = 0;
    EXPECT_EQ(
        anira_contract_async_policy(async_contract.m_contract, &on_late, &parallel, &max_tickets),
        ANIRA_OK);
    EXPECT_EQ(on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(parallel, 2u);
    EXPECT_EQ(max_tickets, 3u);
    int64_t window_max = 0;
    EXPECT_EQ(anira_contract_async_window_max(async_contract.m_contract, &window_max), ANIRA_OK);
    EXPECT_EQ(window_max, 48000);
    // A file without the keys answers the defaults, as a contract made in code does.
    const Contract offline(R"({ "async": {} })");
    ASSERT_EQ(offline.m_status, ANIRA_OK) << offline.m_err.message;
    EXPECT_EQ(anira_contract_async_deadline(offline.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, -1.0);
    EXPECT_EQ(anira_contract_async_policy(offline.m_contract, &on_late, &parallel, &max_tickets),
              ANIRA_OK);
    EXPECT_EQ(on_late, ANIRA_LATE_FINISH);
    EXPECT_EQ(parallel, 0u);
    EXPECT_EQ(max_tickets, 0u);
    EXPECT_EQ(anira_contract_async_window_max(offline.m_contract, &window_max), ANIRA_OK);
    EXPECT_EQ(window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(anira_contract_edge_cost(offline.m_contract), ANIRA_EDGE_UNKNOWN);
}

// The Async read-back (anira_contract_async_deadline, anira_contract_async_policy): the defaults
// of a fresh contract (no deadline, FINISH, parallel and max_tickets auto), then every setter and
// its getter; a refused set leaves what was stored.
TEST(AbiReadBack, AsyncContractAnswersEverySetter) {
    const Contract async_contract;
    double deadline_ms = 0.0;
    anira_late_policy on_late = ANIRA_LATE_DROP;
    uint32_t parallel = 7;
    uint32_t max_tickets = 7;
    EXPECT_EQ(anira_contract_async_deadline(async_contract.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, -1.0) << "none: the offline posture";
    EXPECT_EQ(
        anira_contract_async_policy(async_contract.m_contract, &on_late, &parallel, &max_tickets),
        ANIRA_OK);
    EXPECT_EQ(on_late, ANIRA_LATE_FINISH);
    EXPECT_EQ(parallel, 0u) << "auto, stored as 0";
    EXPECT_EQ(max_tickets, 0u) << "auto, stored as 0";
    int64_t window_max = 7;
    EXPECT_EQ(anira_contract_async_window_max(async_contract.m_contract, &window_max), ANIRA_OK);
    EXPECT_EQ(window_max, ANIRA_UNBOUNDED) << "no limit";

    ASSERT_EQ(anira_contract_async_set_deadline(async_contract.m_contract, 16.6), ANIRA_OK);
    ASSERT_EQ(anira_contract_async_set_policy(async_contract.m_contract, ANIRA_LATE_DROP, 4, 9),
              ANIRA_OK);
    ASSERT_EQ(anira_contract_async_set_window_max(async_contract.m_contract, 48000), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_window_max(async_contract.m_contract, &window_max), ANIRA_OK);
    EXPECT_EQ(window_max, 48000);
    EXPECT_EQ(anira_contract_async_deadline(async_contract.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, 16.6);
    EXPECT_EQ(
        anira_contract_async_policy(async_contract.m_contract, &on_late, &parallel, &max_tickets),
        ANIRA_OK);
    EXPECT_EQ(on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(parallel, 4u);
    EXPECT_EQ(max_tickets, 9u);

    // Refusals leave what was stored.
    EXPECT_EQ(anira_contract_async_set_deadline(async_contract.m_contract, std::nan("")),
              ANIRA_ERROR_INVALID_ARGUMENT);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
    const auto unnamed = static_cast<anira_late_policy>(2);
    EXPECT_EQ(anira_contract_async_set_policy(async_contract.m_contract, unnamed, 1, 1),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_deadline(async_contract.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, 16.6);
    EXPECT_EQ(
        anira_contract_async_policy(async_contract.m_contract, &on_late, &parallel, &max_tickets),
        ANIRA_OK);
    EXPECT_EQ(parallel, 4u);
    EXPECT_EQ(max_tickets, 9u);
    EXPECT_EQ(anira_contract_async_set_window_max(async_contract.m_contract, 0),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_window_max(async_contract.m_contract, &window_max), ANIRA_OK);
    EXPECT_EQ(window_max, 48000);

    // A negative deadline is none, read back as stored.
    ASSERT_EQ(anira_contract_async_set_deadline(async_contract.m_contract, -5.0), ANIRA_OK);
    EXPECT_EQ(anira_contract_async_deadline(async_contract.m_contract, &deadline_ms), ANIRA_OK);
    EXPECT_EQ(deadline_ms, -5.0);
}

// The Async getters on a Hard contract are WRONG_CONTRACT, as the Hard family is on an Async one;
// a NULL handle, then a NULL out-parameter, is INVALID_ARGUMENT before the kind. Nothing is
// written on any refusal.
TEST(AbiReadBack, TheAsyncFamilyIsWrongContractOnHard) {
    const Contract hard(512, 512, 48000.0);
    double deadline_ms = 7.0;
    anira_late_policy on_late = ANIRA_LATE_DROP;
    uint32_t parallel = 7;
    uint32_t max_tickets = 7;
    int64_t window_max = 7;
    const anira_contract* c = hard.m_contract;
    EXPECT_EQ(anira_contract_async_deadline(c, &deadline_ms), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_policy(c, &on_late, &parallel, &max_tickets),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_window_max(c, &window_max), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_window_max(hard.m_contract, 1), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_window_max(nullptr, &window_max), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_window_max(c, nullptr), ANIRA_ERROR_INVALID_ARGUMENT)
        << "the NULL out-parameter before the kind";
    EXPECT_EQ(anira_contract_async_set_deadline(hard.m_contract, 1.0), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_set_policy(hard.m_contract, ANIRA_LATE_DROP, 1, 1),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_async_deadline(nullptr, &deadline_ms), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_deadline(c, nullptr), ANIRA_ERROR_INVALID_ARGUMENT)
        << "the NULL out-parameter before the kind";
    EXPECT_EQ(anira_contract_async_policy(nullptr, &on_late, &parallel, &max_tickets),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_policy(c, nullptr, &parallel, &max_tickets),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_policy(c, &on_late, nullptr, &max_tickets),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_async_policy(c, &on_late, &parallel, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(deadline_ms, 7.0);
    EXPECT_EQ(on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(parallel, 7u);
    EXPECT_EQ(max_tickets, 7u);
    EXPECT_EQ(window_max, 7);
}

// The state of a variant switch (anira_contract_hard_set_variant_state): FRESH unless set, by the
// setter or by the contract file's "variant_state"; a Hard option, so WRONG_CONTRACT on Async,
// and a value the enum does not name, a NULL handle and a NULL out-parameter are
// INVALID_ARGUMENT, which leave what was stored.
TEST(AbiReadBack, TheVariantStateIsFreshUnlessSet) {
    const Contract hard(512, 512, 48000.0);
    anira_variant_state state = ANIRA_VARIANT_STATE_KEEP;
    EXPECT_EQ(anira_contract_hard_variant_state(hard.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_FRESH) << "the default";

    ASSERT_EQ(anira_contract_hard_set_variant_state(hard.m_contract, ANIRA_VARIANT_STATE_KEEP),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_variant_state(hard.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_KEEP);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
    EXPECT_EQ(
        anira_contract_hard_set_variant_state(hard.m_contract, static_cast<anira_variant_state>(2)),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_set_variant_state(nullptr, ANIRA_VARIANT_STATE_FRESH),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_variant_state(nullptr, &state), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_variant_state(hard.m_contract, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_KEEP) << "a refusal writes nothing";
    state = ANIRA_VARIANT_STATE_FRESH;
    EXPECT_EQ(anira_contract_hard_variant_state(hard.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_KEEP) << "and stores nothing";
    ASSERT_EQ(anira_contract_hard_set_variant_state(hard.m_contract, ANIRA_VARIANT_STATE_FRESH),
              ANIRA_OK);
    EXPECT_EQ(anira_contract_hard_variant_state(hard.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_FRESH);

    const Contract async_contract;
    state = ANIRA_VARIANT_STATE_KEEP;
    EXPECT_EQ(
        anira_contract_hard_set_variant_state(async_contract.m_contract, ANIRA_VARIANT_STATE_KEEP),
        ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_variant_state(async_contract.m_contract, &state),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_KEEP) << "nothing written";

    // The contract file: the key of the hard object, one of two words.
    const Contract kept(R"({"hard": {"budget": {"ms": 5}, "variant_state": "keep"}})");
    ASSERT_EQ(kept.m_status, ANIRA_OK) << kept.m_err.message;
    EXPECT_EQ(anira_contract_hard_variant_state(kept.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_KEEP);
    const Contract fresh(R"({"hard": {"budget": {"ms": 5}, "variant_state": "fresh"}})");
    ASSERT_EQ(fresh.m_status, ANIRA_OK) << fresh.m_err.message;
    EXPECT_EQ(anira_contract_hard_variant_state(fresh.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_FRESH);
    const Contract left_out(R"({"hard": {"budget": {"ms": 5}}})");
    ASSERT_EQ(left_out.m_status, ANIRA_OK) << left_out.m_err.message;
    state = ANIRA_VARIANT_STATE_KEEP;
    EXPECT_EQ(anira_contract_hard_variant_state(left_out.m_contract, &state), ANIRA_OK);
    EXPECT_EQ(state, ANIRA_VARIANT_STATE_FRESH) << "a file without the key";
    const Contract unknown(R"({"hard": {"variant_state": "reset"}})");
    EXPECT_EQ(unknown.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(std::string(unknown.m_err.message).find("hard.variant_state"), std::string::npos)
        << unknown.m_err.message;
    const Contract misplaced(R"({"async": {"variant_state": "keep"}})");
    EXPECT_EQ(misplaced.m_status, ANIRA_ERROR_JSON) << "a key of the hard object alone";
}

// ---- the context config ----------------------------------------------------------------------

TEST(AbiReadBack, ContextConfigThreadsAndLog) {
    const ContextConfig config;
    // Each group's count and idle wait, unset, then set, then read back.
    for (const bool realtime : {true, false}) {
        SCOPED_TRACE(realtime ? "realtime" : "normal");
        const auto threads = [&] {
            return realtime ? anira_context_config_realtime_threads(config.m_config)
                            : anira_context_config_normal_threads(config.m_config);
        };
        const auto idle_wait = [&] {
            return realtime ? anira_context_config_realtime_idle_wait(config.m_config)
                            : anira_context_config_normal_idle_wait(config.m_config);
        };
        EXPECT_EQ(threads(), ANIRA_THREADS_AUTO) << "unset";
        EXPECT_EQ(idle_wait(), ANIRA_WAIT_BLOCKING) << "unset: the native default (#302)";
        for (const uint32_t count : {3u, 0u, ANIRA_THREADS_SHARED, ANIRA_THREADS_AUTO}) {
            ASSERT_EQ(realtime ? anira_context_config_set_realtime_threads(config.m_config, count)
                               : anira_context_config_set_normal_threads(config.m_config, count),
                      ANIRA_OK);
            EXPECT_EQ(threads(), count);
        }
        for (const anira_wait_strategy set : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
            ASSERT_EQ(realtime ? anira_context_config_set_realtime_idle_wait(config.m_config, set)
                               : anira_context_config_set_normal_idle_wait(config.m_config, set),
                      ANIRA_OK);
            EXPECT_EQ(idle_wait(), set);
        }
    }

    // The defaults read back as the record's initializer spells them.
    anira_log_desc desc = ANIRA_LOG_DESC_INIT;
    desc.level = ANIRA_LOG_DEBUG;
    EXPECT_EQ(anira_context_config_log(config.m_config, &desc), ANIRA_OK);
    const anira_log_desc defaults = ANIRA_LOG_DESC_INIT;
    EXPECT_EQ(desc.struct_size, sizeof(anira_log_desc));
    EXPECT_EQ(desc.abi_version, ANIRA_ABI_VERSION);
    EXPECT_EQ(desc.callback, nullptr);
    EXPECT_EQ(desc.user_data, nullptr);
    EXPECT_EQ(desc.level, defaults.level);
    EXPECT_EQ(desc.drain, defaults.drain);
    EXPECT_EQ(desc.queue_capacity, defaults.queue_capacity);
    EXPECT_EQ(desc.drain_interval_ms, defaults.drain_interval_ms);
    EXPECT_EQ(desc.flags, 0u);

    // Every field set_log stores, back through the getter.
    int user = 0;
    anira_log_desc set = ANIRA_LOG_DESC_INIT;
    set.callback = on_record;
    set.user_data = &user;
    set.level = ANIRA_LOG_ERROR;
    set.drain = ANIRA_LOG_DRAIN_MANUAL;
    set.queue_capacity = 10;  // clamped to 64
    set.drain_interval_ms = 25;
    set.flags = ANIRA_LOG_FLAG_TRACE_FAILURES;
    ASSERT_EQ(anira_context_config_set_log(config.m_config, &set), ANIRA_OK);
    anira_log_desc got = ANIRA_LOG_DESC_INIT;
    EXPECT_EQ(anira_context_config_log(config.m_config, &got), ANIRA_OK);
    EXPECT_EQ(got.callback, &on_record);
    EXPECT_EQ(got.user_data, &user);
    EXPECT_EQ(got.level, static_cast<uint32_t>(ANIRA_LOG_ERROR));
    EXPECT_EQ(got.drain, static_cast<uint32_t>(ANIRA_LOG_DRAIN_MANUAL));
    EXPECT_EQ(got.queue_capacity, 64u) << "clamped as the setter clamps it";
    EXPECT_EQ(got.drain_interval_ms, 25u);
    EXPECT_EQ(got.flags, static_cast<uint32_t>(ANIRA_LOG_FLAG_TRACE_FAILURES));

    // A shorter record is written within its struct_size, which it keeps.
    anira_log_desc shorter = ANIRA_LOG_DESC_INIT;
    shorter.struct_size = static_cast<uint32_t>(offsetof(anira_log_desc, level));
    shorter.level = ANIRA_LOG_INFO;
    EXPECT_EQ(anira_context_config_log(config.m_config, &shorter), ANIRA_OK);
    EXPECT_EQ(shorter.struct_size, offsetof(anira_log_desc, level));
    EXPECT_EQ(shorter.callback, &on_record);
    EXPECT_EQ(shorter.level, static_cast<uint32_t>(ANIRA_LOG_INFO)) << "past struct_size";
    // Below the three leading slots, and the NULL answers.
    anira_log_desc tiny = ANIRA_LOG_DESC_INIT;
    tiny.struct_size = static_cast<uint32_t>(sizeof(uint32_t));
    EXPECT_EQ(anira_context_config_log(config.m_config, &tiny), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_log(config.m_config, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_log(nullptr, &got), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_realtime_threads(nullptr), 0U);
    EXPECT_EQ(anira_context_config_normal_threads(nullptr), 0U);
    EXPECT_EQ(anira_context_config_realtime_idle_wait(nullptr), ANIRA_WAIT_STRATEGY_FORCE32);
    EXPECT_EQ(anira_context_config_normal_idle_wait(nullptr), ANIRA_WAIT_STRATEGY_FORCE32);
    EXPECT_EQ(anira_context_config_set_realtime_threads(nullptr, 2), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_normal_threads(nullptr, 2), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_realtime_idle_wait(nullptr, ANIRA_WAIT_BLOCKING),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_normal_idle_wait(nullptr, ANIRA_WAIT_BLOCKING),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

// Each group's thread policy: every field AUTO unset, then each field back as set (unresolved:
// the setter checks nothing but the record's size), NULL back to AUTO, a shorter record read and
// written within its struct_size, and a record below its fields refused.
TEST(AbiReadBack, ContextConfigThreadPolicies) {
    const ContextConfig config;
    for (const bool realtime : {true, false}) {
        SCOPED_TRACE(realtime ? "realtime" : "normal");
        const auto set = [&](const anira_thread_policy* policy) {
            return realtime
                       ? anira_context_config_set_realtime_thread_policy(config.m_config, policy)
                       : anira_context_config_set_normal_thread_policy(config.m_config, policy);
        };
        const auto get = [&](anira_thread_policy* out) {
            return realtime ? anira_context_config_realtime_thread_policy(config.m_config, out)
                            : anira_context_config_normal_thread_policy(config.m_config, out);
        };
        anira_thread_policy got = ANIRA_THREAD_POLICY_INIT;
        got.priority = ANIRA_THREAD_PRIORITY_HIGH;
        ASSERT_EQ(get(&got), ANIRA_OK);
        EXPECT_EQ(got.struct_size, sizeof(anira_thread_policy));
        EXPECT_EQ(got.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_AUTO)) << "unset";
        EXPECT_EQ(got.linux_fifo_priority, 0);
        EXPECT_EQ(got.linux_nice, ANIRA_NICE_AUTO);
        EXPECT_EQ(got.apple_computation_ms, 0.0);
        EXPECT_EQ(got.apple_constraint_ms, 0.0);
        EXPECT_EQ(got.apple_period_ms, 0.0);
        EXPECT_EQ(got.apple_relative_priority, 0);

        anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
        policy.priority = ANIRA_THREAD_PRIORITY_REALTIME;
        policy.linux_fifo_priority = 7;
        policy.linux_nice = -3;
        policy.apple_computation_ms = 2.5;
        policy.apple_constraint_ms = 5.0;
        policy.apple_period_ms = 10.0;
        policy.apple_relative_priority = -200;  // stored as set: anira_context_create refuses it
        ASSERT_EQ(set(&policy), ANIRA_OK);
        got = ANIRA_THREAD_POLICY_INIT;
        ASSERT_EQ(get(&got), ANIRA_OK);
        EXPECT_EQ(got.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_REALTIME));
        EXPECT_EQ(got.linux_fifo_priority, 7);
        EXPECT_EQ(got.linux_nice, -3);
        EXPECT_EQ(got.apple_computation_ms, 2.5);
        EXPECT_EQ(got.apple_constraint_ms, 5.0);
        EXPECT_EQ(got.apple_period_ms, 10.0);
        EXPECT_EQ(got.apple_relative_priority, -200);

        // A shorter getter record is written within its struct_size, which it keeps.
        anira_thread_policy shorter = ANIRA_THREAD_POLICY_INIT;
        shorter.struct_size = static_cast<uint32_t>(offsetof(anira_thread_policy, reserved));
        shorter.reserved = 99U;
        ASSERT_EQ(get(&shorter), ANIRA_OK);
        EXPECT_EQ(shorter.struct_size, offsetof(anira_thread_policy, reserved));
        EXPECT_EQ(shorter.apple_relative_priority, -200);
        EXPECT_EQ(shorter.reserved, 99U) << "past struct_size";

        // NULL is every field AUTO again.
        ASSERT_EQ(set(nullptr), ANIRA_OK);
        got = ANIRA_THREAD_POLICY_INIT;
        got.linux_nice = 1;
        ASSERT_EQ(get(&got), ANIRA_OK);
        EXPECT_EQ(got.linux_nice, ANIRA_NICE_AUTO);
        EXPECT_EQ(got.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_AUTO));

        // A record below its fields, either way, and the NULL answers.
        anira_thread_policy tiny = ANIRA_THREAD_POLICY_INIT;
        tiny.struct_size =
            static_cast<uint32_t>(offsetof(anira_thread_policy, apple_relative_priority));
        EXPECT_EQ(set(&tiny), ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(get(&tiny), ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(get(nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    }
    anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
    EXPECT_EQ(anira_context_config_set_realtime_thread_policy(nullptr, &policy),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_set_normal_thread_policy(nullptr, &policy),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_realtime_thread_policy(nullptr, &policy),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_context_config_normal_thread_policy(nullptr, &policy),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

TEST(AbiReadBack, ALoadedContextFileAnswersTheSame) {
    const ContextConfig config(anira_test::k_context_v3);
    ASSERT_EQ(config.m_status, ANIRA_OK) << config.m_err.message;
    EXPECT_EQ(anira_context_config_realtime_threads(config.m_config), 0u)
        << "0 = bring your own threads, as the file says";
    EXPECT_EQ(anira_context_config_realtime_idle_wait(config.m_config), ANIRA_WAIT_SPIN_BACKOFF);
    EXPECT_EQ(anira_context_config_normal_threads(config.m_config), ANIRA_THREADS_SHARED)
        << "the file's \"shared\"";
    anira_log_desc desc = ANIRA_LOG_DESC_INIT;
    EXPECT_EQ(anira_context_config_log(config.m_config, &desc), ANIRA_OK);
    EXPECT_EQ(desc.level, static_cast<uint32_t>(ANIRA_LOG_WARNING));
    EXPECT_EQ(desc.drain, static_cast<uint32_t>(ANIRA_LOG_DRAIN_THREAD));
    EXPECT_EQ(desc.queue_capacity, 512u);
    EXPECT_EQ(desc.drain_interval_ms, 10u);

    // The version 2 spelling the loader shim reads: the context_config root.
    const ContextConfig upgraded(anira_test::k_rave_v2);
    ASSERT_EQ(upgraded.m_status, ANIRA_SUCCESS_UPGRADED) << upgraded.m_err.message;
    EXPECT_EQ(anira_context_config_realtime_threads(upgraded.m_config), 2u)
        << "2.x's pool is the realtime threads";
    EXPECT_EQ(anira_context_config_realtime_idle_wait(upgraded.m_config), ANIRA_WAIT_BLOCKING);
    EXPECT_EQ(anira_context_config_normal_threads(upgraded.m_config), ANIRA_THREADS_AUTO)
        << "2.x has no normal threads to set";
    EXPECT_EQ(anira_context_config_log(upgraded.m_config, &desc), ANIRA_OK);
    EXPECT_EQ(desc.level, static_cast<uint32_t>(ANIRA_LOG_ERROR));
}

// ============================================================================================
// anira.hpp: SpecView, the ModelConfig getters, ContractHandle::hard()
// ============================================================================================

namespace {

// A backup function of ANIRA_MISS_CALLBACK for the aggregate; never called here.
anira_status ANIRA_CALL fill_miss(anira_handler* /*handler*/,
                                  const anira_tensor* /*inputs*/,
                                  uint32_t /*num_inputs*/,
                                  const anira_tensor* /*outputs*/,
                                  uint32_t /*num_outputs*/,
                                  void* /*user_data*/) ANIRA_NONBLOCKING {
    return ANIRA_OK;
}

anira_status status_of(const std::function<void()>& call) {
    try {
        call();
    } catch (const anira::Error& e) { return e.status; }
    return ANIRA_OK;
}

}  // namespace

TEST(AbiReadBackCxx, SpecViewOverATensorSpecBeingBuilt) {
    anira::TensorSpec spec("audio_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    const anira::SpecView view = spec.view();
    EXPECT_EQ(view.name(), "audio_out");
    EXPECT_EQ(view.dtype(), ANIRA_DTYPE_F32);
    EXPECT_EQ(view.role(), ANIRA_ROLE_STREAMED);
    EXPECT_EQ(view.ndim(), 0u);
    // The view reads the spec as it is now: later setters are seen through the same view.
    spec.axis(0, ANIRA_AXIS_BATCH, 1)
        .axis(2, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
        .window(2048, ANIRA_UNBOUNDED, 1024)
        .window_quantum(128)
        .time_ratio(1, 2)
        .latency(512);
    EXPECT_EQ(view.ndim(), 3u);
    EXPECT_EQ(view.window_quantum(), 128);
    EXPECT_EQ(view.axis(0).tag, ANIRA_AXIS_BATCH);
    EXPECT_EQ(view.axis(0).extent, 1);
    EXPECT_EQ(view.axis(1).tag, ANIRA_AXIS_ANY) << "a hole";
    EXPECT_EQ(view.axis(1).extent, 0);
    EXPECT_EQ(view.axis(2).extent, ANIRA_DYNAMIC);
    EXPECT_EQ(view.axis(3).tag, ANIRA_AXIS_ANY) << "at ndim: the extent of no axis";
    EXPECT_EQ(view.axis(3).extent, 0);
    EXPECT_EQ(view.window().min, 2048);
    EXPECT_EQ(view.window().max, ANIRA_UNBOUNDED);
    EXPECT_EQ(view.window().overlap, 1024);
    EXPECT_EQ(view.time_ratio().num, 1);
    EXPECT_EQ(view.time_ratio().den, 2);
    EXPECT_EQ(view.latency(), 512);
    EXPECT_TRUE(view.state_source().empty());
    EXPECT_EQ(view.native(), spec.native());

    anira::TensorSpec state("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state.state_source("state_out");
    EXPECT_EQ(state.view().state_source(), "state_out");
    // A view over nothing answers the no-value reads.
    const anira::SpecView none(nullptr);
    EXPECT_TRUE(none.name().empty());
    EXPECT_EQ(none.role(), ANIRA_ROLE_FORCE32);
    EXPECT_EQ(none.axis(0).extent, 0);
    EXPECT_EQ(none.window().max, 0);
    EXPECT_EQ(none.window_quantum(), 0);
    EXPECT_EQ(status_of([&] { spec.window_quantum(-1); }), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(view.window_quantum(), 128) << "a refused quantum leaves the stored one";
}

TEST(AbiReadBackCxx, ModelConfigGettersOverALoadedConfig) {
    const anira::ModelConfig model = anira::ModelConfig::from_json(anira_test::k_model_v3);
    ASSERT_EQ(model.input_count(), 2u);
    ASSERT_EQ(model.output_count(), 1u);
    const anira::SpecView audio_in = model.input_spec(0);
    EXPECT_EQ(audio_in.name(), "audio_in");
    EXPECT_EQ(audio_in.axis(1).tag, ANIRA_AXIS_CHANNEL);
    EXPECT_EQ(audio_in.axis(1).extent, 2);
    EXPECT_EQ(audio_in.axis(2).extent, ANIRA_DYNAMIC);
    EXPECT_EQ(audio_in.window().max, 8192);
    EXPECT_EQ(model.input_spec(1).role(), ANIRA_ROLE_STATIC);
    const anira::SpecView mask_out = model.output_spec(0);
    EXPECT_EQ(mask_out.latency(), 512);
    EXPECT_EQ(mask_out.time_ratio().num, 1);
    EXPECT_EQ(mask_out.time_ratio().den, 2);
    EXPECT_EQ(status_of([&] { (void)model.input_spec(2); }), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { (void)model.output_spec(1); }), ANIRA_ERROR_INVALID_ARGUMENT);

    EXPECT_EQ(model.default_engine().kind, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_TRUE(model.default_engine().id.empty());
    EXPECT_EQ(model.state(), ANIRA_MODEL_STATELESS);
    EXPECT_EQ(model.max_instances(), 4u);
    EXPECT_EQ(model.anchor(), "mask_out");
    EXPECT_EQ(model.tensor_name(0, "audio_in"), "input_0");
    EXPECT_EQ(model.tensor_name(1, "audio_in"), "x");
    EXPECT_TRUE(model.tensor_name(1, "gain").empty()) << "positional";
    EXPECT_EQ(model.tensor_layout(1, "gain"), (std::vector<uint32_t>{0, ANIRA_AXIS_INSERT}));
    EXPECT_TRUE(model.tensor_layout(0, "audio_in").empty()) << "the spec's order";
    const std::optional<anira::ext::Entry> entry = model.model_ext<anira::ext::Entry>(1);
    ASSERT_TRUE(entry.has_value());
    EXPECT_EQ(entry.value_or(anira::ext::Entry{}).name, "forward_streaming");
    EXPECT_FALSE(model.model_ext<anira::ext::Entry>(0).has_value());
    EXPECT_EQ(status_of([&] { (void)model.tensor_name(3, "audio_in"); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { (void)model.tensor_layout(3, "audio_in"); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { (void)model.model_ext<anira::ext::Entry>(3); }),
              ANIRA_ERROR_INVALID_ARGUMENT);

    // A config built in code answers the same; a custom default and a set entry point.
    anira::ModelConfig built;
    built.add_model_path("org.example.engine", "model.bin");
    built.default_engine("org.example.engine")
        .state(ANIRA_MODEL_STATEFUL)
        .model_ext(0, anira::ext::Entry{.name = "decode"});
    EXPECT_EQ(built.default_engine().kind, ANIRA_ENGINE_CUSTOM);
    EXPECT_EQ(built.default_engine().id, "org.example.engine");
    EXPECT_EQ(built.state(), ANIRA_MODEL_STATEFUL);
    EXPECT_EQ(built.max_instances(), ANIRA_INSTANCES_AUTO);
    EXPECT_TRUE(built.anchor().empty()) << "the default";
    const std::optional<anira::ext::Entry> built_entry = built.model_ext<anira::ext::Entry>(0);
    ASSERT_TRUE(built_entry.has_value());
    EXPECT_EQ(built_entry.value_or(anira::ext::Entry{}).name, "decode");
    EXPECT_EQ(built.input_count(), 0u);
    // The pin getters beside the engine getters: none, a custom name, one of the enum.
    EXPECT_EQ(built.model_provider(0).kind, ANIRA_PROVIDER_NONE);
    EXPECT_TRUE(built.model_provider(0).id.empty());
    built.model_provider(0, "com.example.npu");
    EXPECT_EQ(built.model_provider(0).kind, ANIRA_PROVIDER_CUSTOM);
    EXPECT_EQ(built.model_provider(0).id, "com.example.npu");
    built.model_provider(0, ANIRA_PROVIDER_COREML);
    EXPECT_EQ(built.model_provider(0).kind, ANIRA_PROVIDER_COREML);
    EXPECT_TRUE(built.model_provider(0).id.empty());
    EXPECT_EQ(built.model_provider(3).kind, ANIRA_PROVIDER_NONE) << "out of range";
    EXPECT_TRUE(built.model_provider(3).id.empty());
    // The default provider beside the default engine.
    EXPECT_EQ(built.default_provider().kind, ANIRA_PROVIDER_NONE);
    EXPECT_TRUE(built.default_provider().id.empty());
    built.default_provider("com.example.npu");
    EXPECT_EQ(built.default_provider().id, "com.example.npu");
    EXPECT_EQ(status_of([&] { built.default_provider(ANIRA_PROVIDER_CUSTOM); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
}

TEST(AbiReadBackCxx, HardRoundTripsFieldByField) {
    int user = 0;
    const anira::Hard hard{
        .host_block_min = 64,
        .host_block_max = 2048,
        .host_block_quantum = 64,
        .host_rate = 44100.0,
        .budget = std::chrono::microseconds{2500},
        .warmup = ANIRA_WARMUP_FIXED,
        .warmup_iterations = 7,
        .on_miss = ANIRA_MISS_CALLBACK,
        .miss_fn = &fill_miss,
        .miss_user_data = &user,
        .driver_ratio = 0.5,
        .ring_dtypes = {{"audio_in", ANIRA_DTYPE_I16}, {"mask_out", ANIRA_DTYPE_F32}},
        .latencies = {{"mask_out", 4096}},
        .variant_state = ANIRA_VARIANT_STATE_KEEP,
        .edge_cost = ANIRA_EDGE_ZERO_COPY,
        .scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 60},
    };
    const anira::Hard back = anira::ContractHandle(hard).hard();
    EXPECT_EQ(back.host_block_min, hard.host_block_min);
    EXPECT_EQ(back.host_block_max, hard.host_block_max);
    EXPECT_EQ(back.host_block_quantum, hard.host_block_quantum);
    EXPECT_EQ(back.host_rate, hard.host_rate);
    EXPECT_EQ(back.budget, hard.budget);
    EXPECT_EQ(back.warmup, hard.warmup);
    EXPECT_EQ(back.warmup_iterations, hard.warmup_iterations);
    EXPECT_EQ(back.on_miss, hard.on_miss);
    EXPECT_EQ(back.miss_fn, hard.miss_fn);
    EXPECT_EQ(back.miss_user_data, hard.miss_user_data);
    EXPECT_EQ(back.driver_ratio, hard.driver_ratio);
    EXPECT_EQ(back.ring_dtypes, hard.ring_dtypes);
    EXPECT_EQ(back.latencies, hard.latencies);
    EXPECT_EQ(back.variant_state, hard.variant_state);
    EXPECT_EQ(back.edge_cost, hard.edge_cost);
    EXPECT_EQ(back.scheduling, hard.scheduling);

    // The handle setters patch what hard() reads, a loaded contract's included.
    anira::ContractHandle loaded = anira::ContractHandle::from_json(anira_test::k_contract_hard_v3);
    EXPECT_EQ(loaded.hard().scheduling, anira::Scheduling{}) << "no key: AUTO and 0";
    loaded.hard_ring_dtype("audio_in", ANIRA_DTYPE_I16)
        .hard_latency("mask_out", 1024)
        .scheduling({.policy = ANIRA_SCHEDULING_REALTIME, .value = 90});
    const anira::Hard patched = loaded.hard();
    EXPECT_EQ(patched.scheduling,
              (anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 90}));
    // A Hard handler is always REALTIME; a refusal leaves the pair as it was.
    EXPECT_EQ(status_of([&] { loaded.scheduling({.policy = ANIRA_SCHEDULING_NORMAL}); }),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(status_of([&] {
                  (void)anira::ContractHandle(
                      anira::Hard{.budget = anira::Budget::measured(),
                                  .scheduling = {.policy = ANIRA_SCHEDULING_NORMAL, .value = 0}});
              }),
              ANIRA_ERROR_CONFIG)
        << "minting refuses it too";
    EXPECT_EQ(status_of([&] { loaded.scheduling({.policy = ANIRA_SCHEDULING_REALTIME}); }),
              ANIRA_ERROR_INVALID_ARGUMENT)
        << "a priority of 0";
    EXPECT_EQ(loaded.hard().scheduling,
              (anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 90}));
    EXPECT_EQ(patched.host_block_min, 512u);
    EXPECT_EQ(patched.host_rate, 48000.0);
    EXPECT_EQ(patched.budget.kind(), ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(patched.ring_dtypes,
              (std::map<std::string, anira::DType>{{"audio_in", ANIRA_DTYPE_I16}}));
    EXPECT_EQ(patched.latencies, (std::map<std::string, uint32_t>{{"mask_out", 1024}}));
    EXPECT_EQ(status_of([&] { loaded.hard_latency("mask_out", 0x80000000U); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([&] { loaded.hard_latency("", 1024); }), ANIRA_ERROR_INVALID_ARGUMENT);
}

// The handle stores the budget as double milliseconds. Reading it back through a duration_cast
// truncates whenever the product of the double and 1e6 falls just below the integer; round
// makes every value of this list exact, and the list holds values a cast would not.
TEST(AbiReadBackCxx, TheBudgetRoundTripsToTheNanosecond) {
    using std::chrono::nanoseconds;
    const std::array<nanoseconds, 6> values{nanoseconds{42660000},
                                            nanoseconds{4100000},
                                            nanoseconds{8200000},
                                            nanoseconds{16400000},
                                            nanoseconds{33300000},
                                            nanoseconds{1000001}};
    int truncated = 0;
    for (const nanoseconds value : values) {
        const anira::ContractHandle handle(
            anira::Hard{.budget = value, .warmup = ANIRA_WARMUP_NONE});
        EXPECT_EQ(handle.hard().budget.value(), value) << value.count() << " ns";
        anira_budget_kind kind = ANIRA_BUDGET_MEASURED;
        double ms = 0.0;
        ASSERT_EQ(anira_contract_hard_budget(handle.native(), &kind, &ms), ANIRA_OK);
        const auto cast =
            std::chrono::duration_cast<nanoseconds>(std::chrono::duration<double, std::milli>(ms));
        truncated += cast != value ? 1 : 0;
    }
    EXPECT_GT(truncated, 0) << "the list proves the rounding only if a cast would miss a value";
}

TEST(AbiReadBackCxx, HardOfAFileAsyncAndEmptyHandle) {
    static constexpr const char* k_typed = R"({ "hard": {
        "host_block_min": 256, "host_block_max": 1024, "host_rate": 44100,
        "budget": {"ms": 42.66}, "warmup": {"fixed": 3}, "on_miss": "zeros",
        "ring_dtypes": {"audio_in": "int16"}, "latencies": {"audio_out": 2048}
    } })";
    const anira::Hard typed = anira::ContractHandle::from_json(k_typed).hard();
    EXPECT_EQ(typed.host_block_min, 256u);
    EXPECT_EQ(typed.host_block_max, 1024u);
    EXPECT_EQ(typed.budget.value(), std::chrono::microseconds{42660}) << "42.66 ms, rounded";
    EXPECT_EQ(typed.warmup_iterations, 3u);
    EXPECT_EQ(typed.on_miss, ANIRA_MISS_ZEROS);
    EXPECT_EQ(typed.ring_dtypes.at("audio_in"), ANIRA_DTYPE_I16);
    EXPECT_EQ(typed.latencies.at("audio_out"), 2048u);
    // Re-minted, the aggregate is the same contract.
    const anira::Hard again = anira::ContractHandle(typed).hard();
    EXPECT_EQ(again.budget, typed.budget);
    EXPECT_EQ(again.ring_dtypes, typed.ring_dtypes);
    EXPECT_EQ(again.latencies, typed.latencies);

    const anira::ContractHandle async_contract(anira::Async{});
    EXPECT_EQ(status_of([&] { (void)async_contract.hard(); }), ANIRA_ERROR_WRONG_CONTRACT);
    anira::ContractHandle moved(anira::Hard{.budget = anira::Budget::measured()});
    const anira::ContractHandle taker(std::move(moved));
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the empty handle
    EXPECT_EQ(status_of([&] { (void)moved.hard(); }), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(taker.empty());
}

namespace {

// Every field of two Async aggregates (the aggregate has no operator==, as Hard has none).
void expect_same_async(const anira::Async& back, const anira::Async& async) {
    EXPECT_EQ(back.deadline, async.deadline);
    EXPECT_EQ(back.on_late, async.on_late);
    EXPECT_EQ(back.parallel, async.parallel);
    EXPECT_EQ(back.max_tickets, async.max_tickets);
    EXPECT_EQ(back.window_max, async.window_max);
    EXPECT_EQ(back.host_block_max, async.host_block_max);
    EXPECT_EQ(back.edge_cost, async.edge_cost);
    EXPECT_EQ(back.scheduling, async.scheduling);
}

}  // namespace

// Minting what async() reads back gives an equal contract: from an aggregate, from the
// defaults, and after the handle's setters patched it.
TEST(AbiReadBackCxx, AsyncRoundTripsFieldByField) {
    const anira::Async async{
        .deadline = std::chrono::microseconds{16600},
        .on_late = ANIRA_LATE_DROP,
        .parallel = 3,
        .max_tickets = 8,
        .window_max = 48000,
        .host_block_max = 1024,
        .edge_cost = ANIRA_EDGE_ZERO_COPY,
        .scheduling = {.policy = ANIRA_SCHEDULING_NORMAL, .value = 5},
    };
    const anira::Async back = anira::ContractHandle(async).async();
    expect_same_async(back, async);
    expect_same_async(anira::ContractHandle(back).async(), async);

    const anira::Async defaults = anira::ContractHandle(anira::Async{}).async();
    expect_same_async(defaults, anira::Async{});
    EXPECT_FALSE(defaults.deadline.has_value()) << "none: the offline posture";
    EXPECT_EQ(defaults.on_late, ANIRA_LATE_FINISH);
    EXPECT_EQ(defaults.parallel, 0u) << "auto";
    EXPECT_EQ(defaults.max_tickets, 0u) << "auto";
    EXPECT_FALSE(defaults.window_max.has_value()) << "no limit";
    EXPECT_FALSE(defaults.host_block_max.has_value()) << "none";
    EXPECT_FALSE(defaults.edge_cost.has_value()) << "no limit";

    anira::ContractHandle patched(anira::Async{});
    patched.async_deadline(std::chrono::milliseconds{40})
        .async_policy(ANIRA_LATE_DROP, 1, 2)
        .async_window_max(4096)
        .edge_cost(ANIRA_EDGE_COPY);
    const anira::Async read = patched.async();
    EXPECT_EQ(read.deadline, std::chrono::nanoseconds{std::chrono::milliseconds{40}});
    EXPECT_EQ(read.on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(read.parallel, 1u);
    EXPECT_EQ(read.max_tickets, 2u);
    EXPECT_EQ(read.window_max, std::optional<int64_t>(4096));
    EXPECT_EQ(read.edge_cost, std::optional<anira_edge_class>(ANIRA_EDGE_COPY));
    patched.async_deadline(std::nullopt);
    EXPECT_FALSE(patched.async().deadline.has_value()) << "none again";
    patched.async_window_max(std::nullopt);
    EXPECT_FALSE(patched.async().window_max.has_value()) << "no limit again";
    // A limit not above 0 is refused, minted or set, and a refused set leaves the stored one.
    EXPECT_EQ(status_of([] { const anira::ContractHandle refused(anira::Async{.window_max = 0}); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    patched.async_window_max(512);
    EXPECT_EQ(status_of([&] { patched.async_window_max(-3); }), ANIRA_ERROR_INVALID_ARGUMENT);
    // No limit has one spelling, std::nullopt: ANIRA_UNBOUNDED as a value is refused like 0.
    EXPECT_EQ(status_of([&] { patched.async_window_max(ANIRA_UNBOUNDED); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(status_of([] {
                  const anira::ContractHandle refused(anira::Async{.window_max = ANIRA_UNBOUNDED});
              }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    // The bound, 2^53 - 1, is taken and reads back; past it the limit is refused.
    EXPECT_EQ(status_of([&] { patched.async_window_max(int64_t{1} << 53); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(patched.async().window_max, std::optional<int64_t>(512));
    patched.async_window_max((int64_t{1} << 53) - 1);
    EXPECT_EQ(patched.async().window_max, std::optional<int64_t>((int64_t{1} << 53) - 1));
    patched.async_window_max(512);
    anira::ContractHandle hard(anira::Hard{.budget = anira::Budget::measured()});
    EXPECT_EQ(status_of([&] { hard.async_window_max(512); }), ANIRA_ERROR_WRONG_CONTRACT);
    // A negative deadline the C setter stored is none, and mints as none.
    ASSERT_EQ(anira_contract_async_set_deadline(patched.native(), -5.0), ANIRA_OK);
    EXPECT_FALSE(patched.async().deadline.has_value());
    // The host's block maximum: set, read back, none again; std::nullopt is its one spelling of
    // none (a value not above 0 is refused, minted or set).
    patched.async_host_block_max(1024);
    EXPECT_EQ(patched.async().host_block_max, std::optional<int64_t>(1024));
    EXPECT_EQ(status_of([&] { patched.async_host_block_max(0); }), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(
        status_of([] { const anira::ContractHandle refused(anira::Async{.host_block_max = 0}); }),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(patched.async().host_block_max, std::optional<int64_t>(1024)) << "left as it was";
    patched.async_host_block_max(std::nullopt);
    EXPECT_FALSE(patched.async().host_block_max.has_value());
    EXPECT_EQ(status_of([&] { hard.async_host_block_max(1024); }), ANIRA_ERROR_WRONG_CONTRACT);
}

// The handle stores the deadline as double milliseconds, read back rounded to the nanosecond,
// as the budget (TheBudgetRoundTripsToTheNanosecond, whose list proves the rounding).
TEST(AbiReadBackCxx, TheDeadlineRoundTripsToTheNanosecond) {
    using std::chrono::nanoseconds;
    for (const nanoseconds value : {nanoseconds{42660000},
                                    nanoseconds{8200000},
                                    nanoseconds{33300000},
                                    nanoseconds{1000001},
                                    nanoseconds{0}}) {
        const anira::ContractHandle handle(anira::Async{.deadline = value});
        EXPECT_EQ(handle.async().deadline, std::optional<nanoseconds>(value)) << value.count();
    }
    // A deadline past the bound (std::chrono::nanoseconds::max() is 9223372036854.775807 ms) is
    // refused by the handle, minted or set.
    EXPECT_EQ(status_of([] {
                  const anira::ContractHandle refused(anira::Async{.deadline = nanoseconds::max()});
              }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    anira::ContractHandle set(anira::Async{});
    EXPECT_EQ(status_of([&] { set.async_deadline(nanoseconds::max()); }),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(set.async().deadline.has_value()) << "the refusal left none";
    // The largest deadline the setter takes reads back within the duration's range: positive, and
    // within the double's spacing there (2048 ns) of the figure.
    anira::ContractHandle largest(anira::Async{});
    ASSERT_EQ(anira_contract_async_set_deadline(largest.native(), 9223372036854.0), ANIRA_OK);
    const std::optional<nanoseconds> back = largest.async().deadline;
    ASSERT_TRUE(back.has_value());
    EXPECT_NEAR(static_cast<double>(back.value_or(nanoseconds{}).count()),
                9.223372036854e18,
                2048.0);
}

// A contract file reads back into the aggregate, and minting that gives an equal contract; a
// Hard handle is WRONG_CONTRACT, an empty one INVALID_ARGUMENT.
TEST(AbiReadBackCxx, AsyncOfAFileHardAndEmptyHandle) {
    const anira::Async loaded =
        anira::ContractHandle::from_json(anira_test::k_contract_async_v3).async();
    EXPECT_EQ(loaded.deadline,
              std::optional<std::chrono::nanoseconds>(std::chrono::microseconds{33300}))
        << "33.3 ms, rounded";
    EXPECT_EQ(loaded.on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(loaded.parallel, 2u);
    EXPECT_EQ(loaded.max_tickets, 3u);
    EXPECT_EQ(loaded.window_max, std::optional<int64_t>(48000));
    EXPECT_EQ(loaded.edge_cost, std::optional<anira_edge_class>(ANIRA_EDGE_ZERO_COPY));
    expect_same_async(anira::ContractHandle(loaded).async(), loaded);
    const anira::Async offline = anira::ContractHandle::from_json(R"({"async": {}})").async();
    expect_same_async(offline, anira::Async{});

    const anira::ContractHandle hard(anira::Hard{.budget = anira::Budget::measured()});
    EXPECT_EQ(status_of([&] { (void)hard.async(); }), ANIRA_ERROR_WRONG_CONTRACT);
    anira::ContractHandle moved(anira::Async{});
    const anira::ContractHandle taker(std::move(moved));
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the empty handle
    EXPECT_EQ(status_of([&] { (void)moved.async(); }), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_FALSE(taker.empty());
}
