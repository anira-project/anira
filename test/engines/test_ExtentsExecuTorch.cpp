// What ExecuTorch does with a Time extent that changes per call (#322; extent_probe.h says how the
// probes run). Asked of the runtime through its C++ API, as the adapter calls it: a Module with its
// method loaded at construction, one input tensor kept per slot (TensorPtr over a block at the
// template's dims) whose data is re-pointed at the caller's memory per call
// (TensorImpl::set_data) and resized to the call's extent (resize_tensor_ptr), Module::execute
// under NoThreadPoolGuard, and the planned output copied out of the plan's memory.
//
// The answers, ExecuTorch 1.3.1, pinned below (M3-B's ticket 3 rests on them):
// - a dynamic axis of an export is bounded: the method meta reports the memory plan's upper bound
//   (65536 samples for the bundled files) and nothing else, no minimum and no quantum, and an
//   extent above the bound is refused by the runtime: the export's bound is the engine's, whatever
//   the template says;
// - every extent up to the bound runs, the planned input copied by set_input (the runtime's copy)
//   and the planned output by the caller (the adapter's);
// - neither a change of length nor a length no call ran before allocates more than a call at a
//   steady length, warmed or not (the plan holds the bound from the load on).
// Every call allocates (Module::execute's output vector, #277): what a length adds is the question
// here. #322's record ran three exports no bundled model has, outside the suite:
// - inputs and outputs left out of the memory plan (alloc_graph_input/output False) with a dynamic
//   axis: the input is aliased at the call's extent, and the output binds in place once the
//   method's output tensor is resized to the call's extent before set_output_data_ptr (which
//   refuses a buffer smaller than the output's current size, the bound before any run), or with a
//   buffer of the bound's size; an unbound unplanned output makes the execute write through a null
//   pointer (no check);
// - an axis exported as 64 k, k in [2, 64]: the meta reports 4096 alone, and 1, 37 and 100 run;
// - torch.nonzero: the output is planned at the input's bound ([4096, 2]) and resized to the
//   produced extent ([4, 2]) in the plan's memory.

#ifdef USE_EXECUTORCH

#include <anira/abi/enums.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "extent_probe.h"
#include "gtest/gtest.h"

// IWYU pragma: begin_keep — the ExecuTorch headers are compiled as SYSTEM includes.
#include "executorch/extension/module/module.h"
#include "executorch/extension/tensor/tensor_ptr.h"
#include "executorch/extension/tensor/tensor_ptr_maker.h"
#include "executorch/extension/threadpool/threadpool_guard.h"
#include "executorch/runtime/core/error.h"
#include "executorch/runtime/core/evalue.h"
#include "executorch/runtime/core/exec_aten/exec_aten.h"
#include "executorch/runtime/platform/runtime.h"
// IWYU pragma: end_keep

namespace {

using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;

/// The largest extent the bundled exports' memory plan holds.
constexpr int64_t k_export_bound = 65536;

void executorch_check(executorch::runtime::Error error, const char* what) {
    if (error != executorch::runtime::Error::Ok) {
        throw std::runtime_error(std::string("executorch: ") + what + " failed (error " +
                                 std::to_string(static_cast<int>(error)) + ")");
    }
}

/// The model's path, the runtime initialised first (the adapter's engine init does it once).
std::string initialised_model_path() {
    executorch::runtime::runtime_init();
    return anira_test::extents::model_path("pte");
}

/// The variant gain method, its input kept at `capacity` (the template's maximum) elements.
class ExecuTorchRunner final : public ExtentRunner {
public:
    explicit ExecuTorchRunner(int64_t capacity)
        : m_module(initialised_model_path()), m_block(static_cast<size_t>(capacity), 0.F) {
        const executorch::extension::threadpool::NoThreadPoolGuard no_threadpool;
        executorch_check(m_module.load_method("forward"), "Module::load_method");
        m_input = executorch::extension::from_blob(
            m_block.data(),
            {1, 1, static_cast<executorch::aten::SizesType>(capacity)});
        m_values.emplace_back(*m_input);
    }

    /// The Time extent of the method's input as its meta reports it.
    int64_t meta_time_extent() {
        const auto meta = m_module.method_meta("forward");
        executorch_check(meta.error(), "Module::method_meta");
        const auto input = meta->input_tensor_meta(0);
        executorch_check(input.error(), "MethodMeta::input_tensor_meta");
        const auto sizes = input->sizes();
        return sizes.size() == 3 ? sizes[2] : 0;
    }

    bool run(int64_t extent, const float* input, float* output) override {
        point_input_at(extent, input);
        const executorch::extension::threadpool::NoThreadPoolGuard no_threadpool;
        const auto result = m_module.execute("forward", m_values);
        executorch_check(result.error(), "Module::execute");
        const executorch::aten::Tensor& tensor = result.get().at(0).toTensor();
        if (tensor.numel() != extent) {
            throw std::runtime_error("executorch: the method returned " +
                                     std::to_string(tensor.numel()) + " elements for " +
                                     std::to_string(extent));
        }
        // In place only where the result is the caller's memory; else the plan's memory, one copy
        // into the caller's, the adapter's.
        if (tensor.const_data_ptr() == output) { return true; }
        std::memcpy(output, tensor.const_data_ptr(), static_cast<size_t>(extent) * sizeof(float));
        return false;
    }

    /// The execute of one call at `extent` over `input`, its outputs dropped: the runtime's answer.
    executorch::runtime::Error execute(int64_t extent, const float* input) {
        point_input_at(extent, input);
        const executorch::extension::threadpool::NoThreadPoolGuard no_threadpool;
        return m_module.execute("forward", m_values).error();
    }

private:
    /// The kept input re-pointed at `input` and resized to `extent` (within the block's capacity).
    void point_input_at(int64_t extent, const float* input) {
        m_input->unsafeGetTensorImpl()->set_data(const_cast<float*>(input));
        executorch_check(executorch::extension::resize_tensor_ptr(
                             m_input,
                             {1, 1, static_cast<executorch::aten::SizesType>(extent)}),
                         "resize_tensor_ptr");
    }

    executorch::extension::Module m_module;
    std::vector<float> m_block;
    executorch::extension::TensorPtr m_input;
    std::vector<executorch::runtime::EValue> m_values;
};

// The export's own word on its Time axis: the memory plan's upper bound, nothing else.
TEST(ExtentsExecuTorch, TheTimeAxisIsTheExportsBoundInTheMeta) {
    ExecuTorchRunner runner(anira_test::extents::k_max);
    EXPECT_EQ(runner.meta_time_extent(), k_export_bound);
}

// Per-call extents, bounded: the kept input at the template's maximum, warmed at both ends; every
// legal length runs, the output copied (a planned output lives in the plan's memory), and no
// length allocates more than a steady call.
TEST(ExtentsExecuTorch, ABoundedTemplateRunsEveryExtent) {
    ExecuTorchRunner runner(anira_test::extents::k_max);
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("executorch", "planned export", record);
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// anira's adapter over the runtime (#324), a record whose Time axis varies (k_min to k_max, below
// the export's bound), counted from the first call after the executor's own warm-up: every length
// runs, its planned output copied once, and none asks for more allocations than a call at a
// steady length.
TEST(ExtentsExecuTorch, TheAdapterRunsEveryLengthAndNoneAllocatesMore) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_EXECUTORCH, "pte");
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_after_creation(runner);
    anira_test::extents::print_bounded("executorch", "adapter after creation", record);
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    anira_test::extents::expect_no_length_allocates_more(record);
}

// Per-call extents, unbounded: the kept input at the export's own bound (the template has none),
// every extent below it runs all the same, the first call at each as a steady one.
TEST(ExtentsExecuTorch, AnUnboundedTemplateRunsEveryExtentBelowTheExportsBound) {
    ExecuTorchRunner runner(k_export_bound);
    const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
    anira_test::extents::print_unbounded("executorch", "planned export", record);
    anira_test::extents::expect_every_extent(record, false);
    EXPECT_GT(record.m_again.m_requests, 0U) << "the counting malloc saw no request of the runtime";
    for (const anira_test::extents::CallCost& first : record.m_first) {
        EXPECT_LE(first.m_requests, record.m_again.m_requests);
    }
}

// The export's bound is the engine's: Module::execute refuses an extent above it (NotSupported:
// set_input cannot resize the planned input past its capacity), so a template above it (or none)
// cannot be served. The kept input holds the extent; the refusal is the runtime's.
TEST(ExtentsExecuTorch, AnExtentAboveTheExportsBoundIsRefused) {
    ExecuTorchRunner runner(k_export_bound + 1);
    const std::vector<float> input(static_cast<size_t>(k_export_bound + 1), 1.F);
    const executorch::runtime::Error refusal = runner.execute(k_export_bound + 1, input.data());
    std::printf("[extents] executorch above the export's bound (%lld): Module::execute error %d\n",
                static_cast<long long>(k_export_bound) + 1,
                static_cast<int>(refusal));
    EXPECT_EQ(refusal, executorch::runtime::Error::NotSupported);
    EXPECT_EQ(runner.execute(k_export_bound, input.data()), executorch::runtime::Error::Ok)
        << "the bound itself runs";
}

}  // namespace

#endif  // USE_EXECUTORCH
