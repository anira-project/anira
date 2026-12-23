// The adapter over a registered engine's descriptor (src/engines/DescriptorAdapter.h), driven
// directly through the engine room's interface: no pipeline, no handler. The engine's view of a
// call over a record whose Time axis varies (#323). A handler's registered engines, their
// lifecycle and their records are test/abi/test_Engine.cpp's.

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "capi/engine.h"
#include "engines/Adapter.h"
#include "engines/DescriptorAdapter.h"
#include "gtest/gtest.h"
#include "utils/StatusError.h"

namespace {

/// What a registered engine's process saw of its first input and its first output, per call.
struct SeenExtents {
    std::vector<std::vector<int64_t>> m_inputs;
    std::vector<std::vector<int64_t>> m_outputs;
};

/// Records the extents of the call's first input and output, and copies the input into the
/// output (both packed float32 blocks of one count).
anira_status ANIRA_CALL seen_extents_process(const anira_engine_ctx* ctx,
                                             void* /*prepared*/,
                                             void* user_data) {
    auto& seen = *static_cast<SeenExtents*>(user_data);
    const anira_tensor& input = ctx->inputs[0];
    const anira_tensor& output = ctx->outputs[0];
    seen.m_inputs.emplace_back(input.shape, input.shape + input.ndim);
    seen.m_outputs.emplace_back(output.shape, output.shape + output.ndim);
    const size_t count = anira_tensor_num_elements(&input);
    if (count != anira_tensor_num_elements(&output)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    std::memcpy(anira_tensor_data_f32(&output),
                anira_tensor_data_f32(&input),
                count * sizeof(float));
    return ANIRA_OK;
}

}  // namespace

// A registered engine's view of a call over a record whose Time axis varies (none a Hard handler
// makes today; M3's per-call windows will): the record's engine extents, a layout's unit axis
// included, with the Time extent of the call, which the chunk's descriptor carries in the spec's
// shape; a call the record fits on no extent keeps the caller's shape.
TEST(DescriptorAdapter, ARegisteredEngineSeesEachCallsTimeExtentInTheEnginesShape) {
    SeenExtents seen;
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.user_data = &seen;
    desc.process = seen_extents_process;
    desc.flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
    const auto carrier =
        std::make_shared<const anira::capi::EngineCarrier>("org.example.extents", desc);
    // No load slot: the loaded model hands the engine no load record, so it needs no variant.
    const auto loaded = std::make_shared<anira::engine::DescriptorLoaded>(carrier, 0U, nullptr);
    const anira_init_info info = ANIRA_INIT_INFO_INIT;
    loaded->init(info);

    // The engine's [1, 1, 1, T] (a unit axis inserted before the spec's [1, 1, T]), T from 8 to 64.
    constexpr int64_t k_largest = 64;
    constexpr int64_t k_smallest = 8;
    anira::engine::Model record;
    record.m_engine = ANIRA_ENGINE_CUSTOM;
    for (const char* name : {"in", "out"}) {
        anira::engine::TensorInfo tensor;
        tensor.m_name = name;
        tensor.m_dims = {1, 1, 1, k_largest};
        tensor.m_num_elements = static_cast<size_t>(k_largest);
        tensor.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 3, .m_min = k_smallest};
        (std::string_view(name) == "in" ? record.m_inputs : record.m_outputs).push_back(tensor);
    }
    loaded->load(record);
    const anira_prepare_info prepare = ANIRA_PREPARE_INFO_INIT;
    const std::unique_ptr<anira::engine::Prepared> session =
        loaded->prepare(anira::engine::PrepareRequest{.m_exclusive = false,
                                                      .m_own_executor = true,
                                                      .m_info = &prepare});

    for (const int64_t extent : {k_largest, k_smallest, int64_t{20}, int64_t{7}}) {
        std::vector<float> input(static_cast<size_t>(extent), 0.5F);
        std::vector<float> output(static_cast<size_t>(extent), 0.F);
        const std::array<int64_t, 3> spec_shape{1, 1, extent};
        std::vector<anira_tensor> inputs(1);
        std::vector<anira_tensor> outputs(1);
        anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, spec_shape.data());
        anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, spec_shape.data());
        anira_engine_ctx ctx{};
        ctx.num_inputs = 1;
        ctx.num_outputs = 1;
        ctx.ticket = ANIRA_TICKET_INVALID;
        ctx.inputs = inputs.data();
        ctx.outputs = outputs.data();
        ASSERT_EQ(session->run_own(ctx, false), ANIRA_OK) << "extent " << extent;
        const std::vector<int64_t> expected = extent >= k_smallest
                                                  ? std::vector<int64_t>{1, 1, 1, extent}
                                                  : std::vector<int64_t>{1, 1, extent};
        EXPECT_EQ(seen.m_inputs.back(), expected) << "extent " << extent;
        EXPECT_EQ(seen.m_outputs.back(), expected) << "extent " << extent;
        EXPECT_EQ(output, input) << "extent " << extent;
    }
}

// A registered engine returns no output whose extent the model decides (the engine ABI states no
// produced extent yet; D4 names ONNX Runtime and LibTorch): its load refuses the marker, naming the
// engine's id.
TEST(DescriptorAdapter, ARegisteredEngineRefusesADataDependentOutputAtLoad) {
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.process = seen_extents_process;
    const auto carrier =
        std::make_shared<const anira::capi::EngineCarrier>("org.example.boxes", desc);
    const auto loaded = std::make_shared<anira::engine::DescriptorLoaded>(carrier, 0U, nullptr);
    const anira_init_info info = ANIRA_INIT_INFO_INIT;
    loaded->init(info);
    anira::engine::Model record;
    record.m_engine = ANIRA_ENGINE_CUSTOM;
    anira::engine::TensorInfo input;
    input.m_name = "image";
    input.m_dims = {1, 3, 8, 8};
    input.m_num_elements = 192;
    record.m_inputs.push_back(input);
    anira::engine::TensorInfo boxes;
    boxes.m_name = "boxes";
    boxes.m_dims = {1, ANIRA_DATA_DEPENDENT, 6};
    record.m_outputs.push_back(boxes);
    try {
        loaded->load(record);
        ADD_FAILURE() << "a data-dependent output loaded";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_NOT_SUPPORTED) << message;
        EXPECT_NE(
            message.find("org.example.boxes: output slot 0 'boxes': axis 1 is data-dependent"),
            std::string::npos)
            << message;
    }
}
