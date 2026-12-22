// The built-in adapters at a call's own Time extent (#323): ONNX Runtime and LibTorch set
// ANIRA_ENGINE_FLAG_DYNAMIC_TIME on the CPU path, and a loaded model whose record lets a call's
// Time extent vary (engine::TensorInfo::m_time below the template) runs every call at the extents
// its descriptors carry, through anira's engine room as the inference thread drives it: the
// loaded model, a session's prepared handle with an executor of its own, run_own. The record is
// the bundled VariantGainNetwork "double" (processed_data = 2 * data, its Time axis dynamic in
// every format) with its template at the largest extent and its smallest legal one below it.
// Every input is bound in place (no copy in); ONNX Runtime binds every output in place too, and
// LibTorch copies each output once, its stated mover (a module returns its own tensors). The
// engine-room helper call_extents, which every adapter reads a call's extents through, is checked
// on its own, a layout's inserted axis included.

#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine_test_support.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "gtest/gtest.h"
#include "utils/Logger.h"

namespace {

using anira::engine::Model;
using anira::engine::TensorInfo;

constexpr int64_t k_min = 37;
constexpr int64_t k_max = 4096;
constexpr float k_weight = 2.0F;

/// The extents the calls run at: the three of the record (the smallest, one in the middle, the
/// template's), then lengths between them in no order.
constexpr std::array<int64_t, 7> k_call_extents{k_min, 512, k_max, 100, 4095, 38, 1000};

std::string gain_path(const char* extension) {
    return std::string(ANIRA_EXTRAS_MODELS_DIR) +
           "/model-pool/example-models/VariantGainNetwork/models/"
           "variant_gain_network_double_mono." +
           extension;
}

/// The record of the variant gain model for `engine`, its Time axis (axis 2 of [1, 1, N] on both
/// sides) from `smallest` to the template's k_max.
Model gain_record(anira_engine engine, const char* extension, int64_t smallest) {
    Model model =
        anira_test::model_record(engine, gain_path(extension), {{1, 1, k_max}}, {{1, 1, k_max}});
    for (TensorInfo* tensor : {&model.m_inputs[0], &model.m_outputs[0]}) {
        tensor->m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = smallest};
    }
    return model;
}

/// A loaded model of the record and one session over it with an executor of its own.
struct Rig {
    std::shared_ptr<anira::engine::Loaded> m_loaded;
    std::unique_ptr<anira::engine::Prepared> m_session;
    const anira::engine::Executor* m_own = nullptr;

    explicit Rig(const Model& model) {
        m_loaded =
            anira::engine::make_builtin_loaded(anira::engine::make_builtin_engine(model.m_engine));
        if (m_loaded == nullptr) { return; }
        anira_init_info info = ANIRA_INIT_INFO_INIT;
        info.log_level = static_cast<uint32_t>(anira::get_log_level());
        m_loaded->init(info);
        m_loaded->load(model);
        m_session = m_loaded->prepare(anira::engine::PrepareRequest{.m_exclusive = false,
                                                                    .m_own_executor = true,
                                                                    .m_info = nullptr});
        const auto* prepared =
            dynamic_cast<const anira::engine::ExecutorPrepared*>(m_session.get());
        m_own = prepared != nullptr ? prepared->own() : nullptr;
    }

    /// One call at `extent` over the input ramp; the output's elements past the extent hold a
    /// guard value. Returns the call's status; `correct` says whether the output doubled the input
    /// and left the guard alone.
    anira_status call(int64_t extent, bool& correct) const {
        std::vector<float> input(static_cast<size_t>(extent));
        for (size_t n = 0; n < input.size(); ++n) {
            input[n] = static_cast<float>(static_cast<int64_t>(n % 64) - 32) * 0.5F;
        }
        constexpr float k_guard = -1234.5F;
        std::vector<float> output(static_cast<size_t>(extent) + 16, k_guard);
        const std::array<int64_t, 3> dims{1, 1, extent};
        std::vector<anira_tensor> inputs(1);
        std::vector<anira_tensor> outputs(1);
        anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, dims.data());
        anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, dims.data());
        const anira_status status =
            m_session->run_own(anira_test::context_of(inputs, outputs), false);
        correct = true;
        for (size_t n = 0; n < input.size(); ++n) {
            correct = correct && output[n] == k_weight * input[n];
        }
        for (size_t n = input.size(); n < output.size(); ++n) {
            correct = correct && output[n] == k_guard;
        }
        return status;
    }
};

/// Every call of k_call_extents runs at its own extent and doubles its input; no input is copied,
/// and each output is copied `output_copies_per_call` times (the engine's stated mover); a call
/// above the template or below the smallest extent is refused, the executor untouched.
void expect_runs_every_extent(anira_engine engine,
                              const char* extension,
                              uint64_t output_copies_per_call) {
    const Rig rig(gain_record(engine, extension, k_min));
    ASSERT_NE(rig.m_loaded, nullptr)
        << "engine " << static_cast<int>(engine) << " is not in the build";
    ASSERT_NE(rig.m_own, nullptr);
    EXPECT_NE(rig.m_loaded->flags() & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_DYNAMIC_TIME), 0U);
    const uint64_t copies_in = rig.m_own->copies_in();
    const uint64_t copies_out = rig.m_own->copies_out();
    for (const int64_t extent : k_call_extents) {
        bool correct = false;
        EXPECT_EQ(rig.call(extent, correct), ANIRA_OK) << "extent " << extent;
        EXPECT_TRUE(correct) << "extent " << extent;
    }
    EXPECT_EQ(rig.m_own->copies_in(), copies_in) << "an input was copied";
    EXPECT_EQ(rig.m_own->copies_out() - copies_out, output_copies_per_call * k_call_extents.size());
    for (const int64_t extent : {k_max + 1, k_min - 1}) {
        bool correct = false;
        EXPECT_EQ(rig.call(extent, correct), ANIRA_ERROR_INVALID_ARGUMENT) << "extent " << extent;
    }
}

/// A record whose Time axis does not vary (the template's extent its smallest, as a Hard prepare
/// hands every record today) refuses a call below the template.
void expect_a_fixed_record_refuses_a_shorter_call(anira_engine engine, const char* extension) {
    const Rig rig(gain_record(engine, extension, k_max));
    ASSERT_NE(rig.m_loaded, nullptr);
    bool correct = false;
    EXPECT_EQ(rig.call(k_max, correct), ANIRA_OK);
    EXPECT_TRUE(correct);
    EXPECT_EQ(rig.call(512, correct), ANIRA_ERROR_INVALID_ARGUMENT);
}

// call_extents: a call of the template's element count gets the template's extents; one of
// another count gets the template's with its Time extent where the slot's axis takes it; anything
// else fits nothing. The call's own shape is the spec's (here [1, T], a layout inserting the
// engine's unit axis), never read for more than its element count.
TEST(AdapterExtents, CallExtentsReadTheCallsTimeExtent) {
    TensorInfo slot;
    slot.m_dims = {1, 1, k_max};
    slot.m_num_elements = k_max;
    slot.m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = k_min};
    std::array<int64_t, ANIRA_MAX_RANK> dims{};
    const auto call_of = [](int64_t extent) {
        const std::array<int64_t, 2> shape{1, extent};
        anira_tensor tensor{};
        anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    };
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), dims), static_cast<size_t>(k_max));
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, k_max}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(500), dims), 500U);
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, 500}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min), dims), static_cast<size_t>(k_min));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min - 1), dims), 0U)
        << "below the smallest";
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max + 1), dims), 0U)
        << "above the template";
    EXPECT_TRUE(anira::engine::time_varies(slot));

    // Two channels: a count the other extents do not divide fits nothing.
    TensorInfo stereo = slot;
    stereo.m_dims = {1, 2, k_max};
    stereo.m_num_elements = 2 * k_max;
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(501), dims), 0U);
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(1000), dims), 1000U);
    EXPECT_EQ(dims[2], 500);

    // No Time axis, or one that never varies: the template's count alone.
    TensorInfo fixed = slot;
    fixed.m_time.reset();
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);
    EXPECT_FALSE(anira::engine::time_varies(fixed));
    fixed.m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = k_max};
    EXPECT_FALSE(anira::engine::time_varies(fixed));
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);

    // Storage too short for the template's rank: nothing written, nothing fits.
    std::array<int64_t, 2> short_dims{};
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), short_dims), 0U);
}

#ifdef USE_ONNXRUNTIME
TEST(AdapterExtents, OnnxRuntimeRunsEachCallAtItsExtentInPlace) {
    expect_runs_every_extent(ANIRA_ENGINE_ONNXRUNTIME, "onnx", 0);
}

TEST(AdapterExtents, OnnxRuntimeRefusesAShorterCallOnAFixedRecord) {
    expect_a_fixed_record_refuses_a_shorter_call(ANIRA_ENGINE_ONNXRUNTIME, "onnx");
}
#endif

#ifdef USE_LIBTORCH
TEST(AdapterExtents, LibTorchRunsEachCallAtItsExtentWithOneOutputCopy) {
    expect_runs_every_extent(ANIRA_ENGINE_LIBTORCH, "pt", 1);
}

TEST(AdapterExtents, LibTorchRefusesAShorterCallOnAFixedRecord) {
    expect_a_fixed_record_refuses_a_shorter_call(ANIRA_ENGINE_LIBTORCH, "pt");
}
#endif

// The flags as built: ONNX Runtime and LibTorch promise per-call extents on the CPU path alone,
// no other engine does, and no provider beyond the CPU earns it before a probe runs it.
TEST(AdapterExtents, TheFlagIsONNXRuntimesAndLibTorchsOnTheCpuPath) {
    for (const anira_engine engine : {ANIRA_ENGINE_ONNXRUNTIME,
                                      ANIRA_ENGINE_LIBTORCH,
                                      ANIRA_ENGINE_TFLITE,
                                      ANIRA_ENGINE_LITERT,
                                      ANIRA_ENGINE_EXECUTORCH}) {
        const bool dynamic = engine == ANIRA_ENGINE_ONNXRUNTIME || engine == ANIRA_ENGINE_LIBTORCH;
        EXPECT_EQ(anira::engine::builtin_flags(engine, ANIRA_PROVIDER_CPU),
                  dynamic ? static_cast<uint32_t>(ANIRA_ENGINE_FLAG_DYNAMIC_TIME) : 0U)
            << "engine " << static_cast<int>(engine);
        EXPECT_EQ(anira::engine::builtin_flags(engine, ANIRA_PROVIDER_CUDA), 0U);
    }
}

}  // namespace
