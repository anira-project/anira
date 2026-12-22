// What ONNX Runtime does with a Time extent that changes per call and with an output whose extent
// the model decides (#322; extent_probe.h says how the probes run). Asked of the runtime through
// its own C++ API, over the caller's memory, as the adapter binds a chunk: an Ort::Value per call
// over each buffer at the call's dims, the outputs pre-created and handed to Session::Run.
//
// The answers, ONNX Runtime 1.26.0, pinned below (M3-B's tickets 2 and 4 rest on them):
// - the model's Time axis is symbolic (-1): the session knows no bound and no quantum, and nothing
//   at load depends on a template;
// - every extent runs, in place on both sides, bounded or unbounded;
// - with memory patterns off (SessionOptions::DisableMemPattern), a call at a length no call ran
//   before allocates no more than a call at a steady length, once the warm-up ran both ends; with
//   them on (the runtime's default), the first call at each new length allocates more and the
//   second at it does not: the pattern is kept per shape, so it seems one entry stays for each
//   distinct length a stream runs (read from the counts; the retained memory is not measured);
// - a data-dependent output (NonZero) cannot be bound to a destination larger than the produced
//   extent ("shape verification failed"): left unbound, the runtime allocates it at the produced
//   shape, which the caller reads back and copies (D4's capacity rule).
// Every call allocates (#273): what a length adds is the question here.

#ifdef USE_ONNXRUNTIME

#include <onnxruntime_c_api.h>
#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "extent_probe.h"
#include "gtest/gtest.h"

namespace {

using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;

/// The process's environment (ONNX Runtime keeps one per process behind every handle).
const Ort::Env& environment() {
    static const Ort::Env k_env(ORT_LOGGING_LEVEL_WARNING, "anira-extent-probe");
    return k_env;
}

/// The session options of every probe: one intra-op thread (the adapter's), memory patterns on
/// (the runtime's default) or off.
Ort::SessionOptions session_options(bool memory_patterns) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    if (!memory_patterns) { options.DisableMemPattern(); }
    return options;
}

/// One session of the variant gain model.
class OnnxRuntimeRunner final : public ExtentRunner {
public:
    explicit OnnxRuntimeRunner(bool memory_patterns)
        : m_memory(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU))
        , m_session(environment(),
                    anira_test::extents::model_path("onnx").c_str(),
                    session_options(memory_patterns)) {}

    bool run(int64_t extent, const float* input, float* output) override {
        const std::array<int64_t, 3> dims{1, 1, extent};
        // The adapter's per-call values: Ort::Value over the caller's memory, at the call's dims.
        m_input = Ort::Value::CreateTensor<float>(m_memory,
                                                  const_cast<float*>(input),
                                                  static_cast<size_t>(extent),
                                                  dims.data(),
                                                  dims.size());
        m_output = Ort::Value::CreateTensor<float>(m_memory,
                                                   output,
                                                   static_cast<size_t>(extent),
                                                   dims.data(),
                                                   dims.size());
        m_session.Run(Ort::RunOptions{nullptr}, &k_input, &m_input, 1, &k_output, &m_output, 1);
        // In place where the output value the run left still holds the caller's memory.
        return m_output.GetTensorData<float>() == output;
    }

private:
    static constexpr const char* k_input = "data";
    static constexpr const char* k_output = "processed_data";
    Ort::MemoryInfo m_memory;
    Ort::Session m_session;
    Ort::Value m_input{nullptr};
    Ort::Value m_output{nullptr};
};

// The model's own word on its Time axis: symbolic, no bound, no quantum.
TEST(ExtentsOnnxRuntime, TheTimeAxisIsSymbolicInTheModel) {
    const Ort::Session session(environment(),
                               anira_test::extents::model_path("onnx").c_str(),
                               session_options(true));
    const std::vector<int64_t> shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    EXPECT_EQ(shape, (std::vector<int64_t>{1, 1, -1}));
}

// Per-call extents, bounded, memory patterns off: warmed at both ends, every legal length runs in
// place, and neither a change of length nor a length no call ran before allocates more than a
// call at a steady length.
TEST(ExtentsOnnxRuntime, ABoundedTemplateRunsEveryExtentInPlaceWithoutMemoryPatterns) {
    OnnxRuntimeRunner runner(false);
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("onnxruntime", "memory patterns off", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// Memory patterns on (the runtime's default): the first call at each new length allocates more
// than a steady call (the shape's pattern), the second does not (cached per shape).
TEST(ExtentsOnnxRuntime, MemoryPatternsAllocateAtEachNewExtent) {
    OnnxRuntimeRunner runner(true);
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("onnxruntime", "memory patterns on", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_GT(record.m_unseen.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

// Per-call extents, unbounded: no template at load, every extent runs in place all the same.
TEST(ExtentsOnnxRuntime, AnUnboundedTemplateRunsEveryExtentInPlace) {
    for (const bool memory_patterns : {true, false}) {
        OnnxRuntimeRunner runner(memory_patterns);
        const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
        anira_test::extents::print_unbounded(
            "onnxruntime",
            memory_patterns ? "memory patterns on" : "memory patterns off",
            record);
        anira_test::extents::expect_every_extent(record, true);
    }
}

// The model editor came with API 22 (ONNX Runtime 1.22); the static package's headers are API 16's
// (the library is 1.26), so the static trees build without the data-dependent case: the shared
// trees (Linux, macOS, Windows legs) run it.
#if ORT_API_VERSION >= 22

/// A NonZero model, built in memory with the runtime's model editor (no file): data [1, T] float32
/// in, indices [2, N] int64 out, N the count of nonzero elements, decided by the data.
Ort::Session nonzero_session() {
    const std::vector<std::string> data_axes{"", "T"};
    const Ort::TensorTypeAndShapeInfo data_shape(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                 {1, -1},
                                                 &data_axes);
    const Ort::TypeInfo data_type = Ort::TypeInfo::CreateTensorInfo(data_shape.GetConst());
    const std::vector<std::string> indices_axes{"", "N"};
    const Ort::TensorTypeAndShapeInfo indices_shape(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                                                    {2, -1},
                                                    &indices_axes);
    const Ort::TypeInfo indices_type = Ort::TypeInfo::CreateTensorInfo(indices_shape.GetConst());

    std::vector<Ort::ValueInfo> inputs;
    inputs.emplace_back("data", data_type.GetConst());
    std::vector<Ort::ValueInfo> outputs;
    outputs.emplace_back("indices", indices_type.GetConst());
    Ort::Graph graph;
    graph.SetInputs(inputs);
    graph.SetOutputs(outputs);
    Ort::Node node("NonZero", "", "nonzero", {"data"}, {"indices"});
    graph.AddNode(node);
    Ort::Model model({{"", 17}});
    model.AddGraph(graph);

    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    return {environment(), model, options};
}

// A data-dependent output: the produced extent is the data's. P3 (the digest's probe in Python),
// in C++: a destination of capacity 8 for 4 produced elements is refused; the output left unbound
// is the runtime's allocation at the produced shape. D4's capacity rule rests on both.
TEST(ExtentsOnnxRuntime, ADataDependentOutputIsTheRuntimesAllocation) {
    Ort::Session session = nonzero_session();
    const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    std::array<float, 8> data{0.F, 1.F, 0.F, 2.F, 3.F, 0.F, 0.F, 4.F};  // 4 nonzero
    const std::array<int64_t, 2> data_dims{1, 8};
    const char* const input_name = "data";
    const char* const output_name = "indices";
    const Ort::Value input = Ort::Value::CreateTensor<float>(memory,
                                                             data.data(),
                                                             data.size(),
                                                             data_dims.data(),
                                                             data_dims.size());

    // Left unbound: the runtime allocates the output at the produced shape.
    Ort::Value produced{nullptr};
    session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, &produced, 1);
    ASSERT_TRUE(produced.IsTensor());
    const std::vector<int64_t> shape = produced.GetTensorTypeAndShapeInfo().GetShape();
    ASSERT_EQ(shape, (std::vector<int64_t>{2, 4}));
    const auto* indices = produced.GetTensorData<int64_t>();
    const std::array<int64_t, 8> expected{0, 0, 0, 0, 1, 3, 4, 7};  // rows, then columns
    for (size_t n = 0; n < expected.size(); ++n) {
        EXPECT_EQ(indices[n], expected[n]) << "element " << n;
    }

    // Bound to a destination of the capacity a host would pass (8 columns): refused.
    std::array<int64_t, 16> capacity{};
    const std::array<int64_t, 2> capacity_dims{2, 8};
    Ort::Value bound = Ort::Value::CreateTensor<int64_t>(memory,
                                                         capacity.data(),
                                                         capacity.size(),
                                                         capacity_dims.data(),
                                                         capacity_dims.size());
    std::string refusal;
    try {
        session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, &bound, 1);
    } catch (const Ort::Exception& e) { refusal = e.what(); }
    const size_t reason = refusal.find("OrtValue shape verification failed");
    ASSERT_NE(reason, std::string::npos) << refusal;
    std::printf(
        "[extents] onnxruntime data-dependent: unbound -> the runtime's allocation {2, 4}; bound "
        "to {2, 8} -> \"%s\"\n",
        refusal.substr(reason).c_str());

    // Bound at exactly the produced shape it runs, in place: a host cannot know that shape
    // before the call.
    std::array<int64_t, 8> exact{};
    const std::array<int64_t, 2> exact_dims{2, 4};
    Ort::Value exact_value = Ort::Value::CreateTensor<int64_t>(memory,
                                                               exact.data(),
                                                               exact.size(),
                                                               exact_dims.data(),
                                                               exact_dims.size());
    session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, &exact_value, 1);
    EXPECT_EQ(exact, expected);
}

#endif  // ORT_API_VERSION >= 22

}  // namespace

#endif  // USE_ONNXRUNTIME
