// The ONNX Runtime and LibTorch adapters at a call's own Time extent, counted (#323; the runtimes
// themselves are test_ExtentsOnnxRuntime.cpp's and test_ExtentsLibTorch.cpp's). Through anira's
// engine room as the inference thread drives it (a loaded model of a record whose Time axis varies
// per call, a session's prepared handle with an executor of its own, run_own), after a warm-up at
// both ends of the range, no change of length and no length no call ran before asks for more
// allocations than a call at a steady length: the adapter's per-call path adds nothing per length
// (its call extents live in storage made at bind). For ONNX Runtime that is the record's doing too:
// a load whose calls vary in length runs without memory patterns, with which the first call at
// each new length allocates more. Every call still allocates inside the runtime (#273, #274).

#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine_test_support.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "extent_probe.h"
#include "gtest/gtest.h"
#include "utils/Logger.h"

namespace {

using anira::engine::Model;
using anira::engine::TensorInfo;
using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;
using anira_test::extents::k_max;
using anira_test::extents::k_min;

/// The variant gain model's record for `engine`, its Time axis (axis 2 of [1, 1, N] on both
/// sides) from k_min to the template's k_max.
Model flexible_gain(anira_engine engine, const char* extension) {
    Model model = anira_test::model_record(engine,
                                           anira_test::extents::model_path(extension),
                                           {{1, 1, k_max}},
                                           {{1, 1, k_max}});
    for (TensorInfo* tensor : {&model.m_inputs[0], &model.m_outputs[0]}) {
        tensor->m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = k_min};
    }
    return model;
}

/// A call through the adapter: the loaded model of the record, a session with an executor of its
/// own, run_own over descriptors made in storage kept here (a call allocates nothing of its own).
class AdapterRunner final : public ExtentRunner {
public:
    explicit AdapterRunner(const Model& model)
        : m_loaded(anira::engine::make_builtin_loaded(
              anira::engine::make_builtin_engine(model.m_engine))) {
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

    bool ready() const noexcept { return m_own != nullptr; }

    bool run(int64_t extent, const float* input, float* output) override {
        const std::array<int64_t, 3> dims{1, 1, extent};
        anira_tensor_init_host(&m_inputs[0],
                               const_cast<float*>(input),
                               ANIRA_DTYPE_F32,
                               3,
                               dims.data());
        anira_tensor_init_host(&m_outputs[0], output, ANIRA_DTYPE_F32, 3, dims.data());
        const uint64_t copies = m_own->copies_out();
        if (m_session->run_own(anira_test::context_of(m_inputs, m_outputs), false) != ANIRA_OK) {
            throw std::runtime_error("the adapter refused a call at " + std::to_string(extent));
        }
        // In place where the adapter counted no copy of the output.
        return m_own->copies_out() == copies;
    }

private:
    std::shared_ptr<anira::engine::Loaded> m_loaded;
    std::unique_ptr<anira::engine::Prepared> m_session;
    const anira::engine::Executor* m_own = nullptr;
    std::vector<anira_tensor> m_inputs = std::vector<anira_tensor>(1);
    std::vector<anira_tensor> m_outputs = std::vector<anira_tensor>(1);
};

void expect_no_length_allocates_more(anira_engine engine,
                                     const char* extension,
                                     bool in_place,
                                     const char* label) {
    AdapterRunner runner(flexible_gain(engine, extension));
    ASSERT_TRUE(runner.ready()) << label;
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded(label, "adapter, flexible record", record);
    anira_test::extents::expect_every_extent(record, in_place);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

#ifdef USE_ONNXRUNTIME
TEST(ExtentsAdapters, OnnxRuntimesAdapterAllocatesNoMoreAtAnyLength) {
    expect_no_length_allocates_more(ANIRA_ENGINE_ONNXRUNTIME, "onnx", true, "onnxruntime");
}
#endif

#ifdef USE_LIBTORCH
TEST(ExtentsAdapters, LibTorchsAdapterAllocatesNoMoreAtAnyLength) {
    expect_no_length_allocates_more(ANIRA_ENGINE_LIBTORCH, "pt", false, "libtorch");
}
#endif

}  // namespace
