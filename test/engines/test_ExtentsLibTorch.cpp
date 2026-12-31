// What LibTorch does with a Time extent that changes per call and with an output whose extent the
// model decides (#322; extent_probe.h says how the probes run). Asked of the runtime through its
// own C++ API, as the adapter calls it: the input a torch::from_blob view over the caller's memory
// at the call's dims, the module's forward under NoGradGuard on one intra-op thread, the result
// (the module's own tensor) copied into the caller's memory.
//
// The answers, LibTorch 2.12.0, pinned below (M3-B's tickets 2 and 4 rest on them):
// - a TorchScript module states no shape: nothing at load knows a bound or a quantum, and nothing
//   depends on a template;
// - every extent runs, the input in place; the output is the module's own tensor at any extent, so
//   the adapter copies it, as it does at a fixed extent;
// - once the warm-up ran both ends, neither a change of length nor a length no call ran before
//   allocates more than a call at a steady length: on the bundled one-Conv model and on a chained
//   module whose two intermediate tensors are the runtime's own (LibTorch allocates every
//   intermediate in every call, at the call's extent); the first two calls of a module are the
//   graph executor's (it profiles the first and optimises at the second, thousands of requests
//   each), whatever their extents, so a warm-up makes at least two calls;
// - a data-dependent output (torch.nonzero) is the module's own tensor at the produced shape,
//   which the caller reads back and copies (D4's capacity rule).
// Every call allocates (the view, the result, the executor's frames; #274): what a length adds is
// the question here.
//
// anira's adapter over it (#323, ANIRA_ENGINE_FLAG_DYNAMIC_TIME): every executor warms up with the
// graph executor's two calls, and at both ends of the range for a record whose Time axis varies,
// when it is made; from its first call on, every length runs (the output copied once) and none
// asks for more allocations than a call at a steady length.

#ifdef USE_LIBTORCH

#include <anira/abi/enums.h>

// LibTorch headers trigger many warnings; disabled for them alone, as the adapter does.
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#endif
#include <ATen/core/TensorBody.h>
#include <ATen/core/ivalue.h>
#include <c10/util/ArrayRef.h>
#include <torch/csrc/autograd/generated/variable_factories.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/types.h>
#include <torch/utils.h>
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "extent_probe.h"
#include "gtest/gtest.h"

namespace {

using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;

/// The bundled variant gain module (one Conv1d: data [1, 1, N] to 2 * data).
torch::jit::Module gain_module() {
    return torch::jit::load(anira_test::extents::model_path("pt"));
}

/// A chained module compiled in memory from TorchScript source (no file): twice = data + data,
/// once = twice - data, returns once + data. Its two intermediate tensors are the runtime's own,
/// at the call's extent; every value is exact in float32.
torch::jit::Module chained_module() {
    torch::jit::Module module("ChainedGain");
    module.define(
        "def forward(self, data):\n"
        "    twice = data + data\n"
        "    once = twice - data\n"
        "    return once + data\n");
    return module;
}

/// A module whose forward takes data [1, 1, N] and returns 2 * data, run as the adapter runs it
/// (one intra-op thread: the engine's init).
class LibTorchRunner final : public ExtentRunner {
public:
    explicit LibTorchRunner(torch::jit::Module module) : m_module(std::move(module)) {
        torch::set_num_threads(1);
        m_module.eval();
        m_arguments.resize(1);
    }

    bool run(int64_t extent, const float* input, float* output) override {
        const torch::NoGradGuard no_grad;
        m_arguments[0] = torch::from_blob(const_cast<float*>(input),
                                          c10::IntArrayRef({1, 1, extent}),
                                          torch::TensorOptions().dtype(torch::kFloat32));
        const at::Tensor result = m_module.forward(m_arguments).toTensor();
        if (result.numel() != extent || !result.is_contiguous()) {
            throw std::runtime_error("libtorch: the module returned " +
                                     std::to_string(result.numel()) + " elements for " +
                                     std::to_string(extent));
        }
        // In place only where the result is the caller's memory; else the module's own tensor, one
        // copy into the caller's memory, the adapter's.
        if (result.const_data_ptr() == output) { return true; }
        std::memcpy(output, result.const_data_ptr(), static_cast<size_t>(extent) * sizeof(float));
        return false;
    }

private:
    torch::jit::Module m_module;
    std::vector<c10::IValue> m_arguments;
};

// Per-call extents, bounded: warmed at both ends, every legal length runs, the output copied (a
// module returns its own tensors), and no length allocates more than a steady call.
TEST(ExtentsLibTorch, ABoundedTemplateRunsEveryExtent) {
    LibTorchRunner runner(gain_module());
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("libtorch", "forward", record);
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// anira's adapter over the runtime, a record whose Time axis varies (k_min to k_max), counted from
// the first call after the executor's own warm-up: every length runs, its output copied once, and
// none asks for more allocations than a call at a steady length (so the first call is past the
// graph executor's two).
TEST(ExtentsLibTorch, TheAdapterRunsEveryLengthAndNoneAllocatesMore) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_LIBTORCH, "pt");
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_after_creation(runner);
    anira_test::extents::print_bounded("libtorch", "adapter after creation", record);
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    anira_test::extents::expect_no_length_allocates_more(record);
}

// A record whose calls do not vary (every record a Hard prepare makes today): the executor's
// warm-up runs the graph executor's two calls at the template when it is made, so its first call
// asks for no more allocations than a steady one.
TEST(ExtentsLibTorch, TheAdaptersFirstCallOnAFixedRecordIsPastTheGraphExecutors) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_LIBTORCH,
                                              "pt",
                                              anira_test::extents::k_max);
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_first_call(runner);
    std::printf(
        "[extents] libtorch adapter, fixed record: the first call after creation %llu "
        "allocation requests, a steady call %llu\n",
        static_cast<unsigned long long>(record.m_first_call.m_requests),
        static_cast<unsigned long long>(record.m_steady.m_requests));
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_first_call.m_requests, record.m_steady.m_requests);
}

// The same with a chained module, whose intermediates the runtime allocates at the call's extent.
TEST(ExtentsLibTorch, AChainedModuleRunsEveryExtent) {
    LibTorchRunner runner(chained_module());
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("libtorch", "chained", record);
    anira_test::extents::expect_every_extent(record, false);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// Per-call extents, unbounded: no template at load, every extent runs all the same; after the
// graph executor's two calls, a call at a new, larger extent allocates as a steady one.
TEST(ExtentsLibTorch, AnUnboundedTemplateRunsEveryExtent) {
    LibTorchRunner runner(gain_module());
    const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
    anira_test::extents::print_unbounded("libtorch", "forward", record);
    anira_test::extents::expect_every_extent(record, false);
    EXPECT_GT(record.m_again.m_requests, 0U) << "the counting malloc saw no request of the runtime";
    EXPECT_LE(record.m_first[2].m_requests, record.m_again.m_requests);
}
// A data-dependent output: a module compiled in memory from TorchScript source (no file) returns
// torch.nonzero of its input, [N, 2] int64 for a [1, T] input, N the data's. The result is the
// module's own tensor at the produced shape.
TEST(ExtentsLibTorch, ADataDependentOutputIsTheModulesOwnTensor) {
    torch::set_num_threads(1);
    torch::jit::Module module("NonZeroProbe");
    module.define("def forward(self, data):\n    return torch.nonzero(data)\n");
    module.eval();
    std::vector<float> data{0.F, 1.F, 0.F, 2.F, 3.F, 0.F, 0.F, 4.F};  // 4 nonzero
    const torch::NoGradGuard no_grad;
    const std::vector<c10::IValue> arguments{
        torch::from_blob(data.data(),
                         c10::IntArrayRef({1, 8}),
                         torch::TensorOptions().dtype(torch::kFloat32))};
    const at::Tensor result = module.forward(arguments).toTensor();
    ASSERT_EQ(result.scalar_type(), torch::kInt64);
    ASSERT_EQ(result.sizes().vec(), (std::vector<int64_t>{4, 2}));
    const std::vector<int64_t> expected{0, 1, 0, 3, 0, 4, 0, 7};  // (row, column) per element
    const at::Tensor contiguous = result.contiguous();
    const auto* indices = contiguous.const_data_ptr<int64_t>();
    for (size_t n = 0; n < expected.size(); ++n) {
        EXPECT_EQ(indices[n], expected[n]) << "element " << n;
    }
    std::printf("[extents] libtorch data-dependent: the module's own tensor {4, 2}\n");
}

}  // namespace

#endif  // USE_LIBTORCH
