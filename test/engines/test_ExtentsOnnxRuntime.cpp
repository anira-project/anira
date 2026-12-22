// What ONNX Runtime does with a Time extent that changes per call and with an output whose extent
// the model decides (#322; extent_probe.h says how the probes run). Asked of the runtime through
// its own C++ API, over the caller's memory, as the adapter binds a chunk: an Ort::Value per call
// over each buffer at the call's dims, the outputs pre-created and handed to Session::Run.
//
// The answers, ONNX Runtime 1.26.0, pinned below (M3-B's tickets 2 and 4 rest on them):
// - the model's Time axis is symbolic (-1): the session knows no bound and no quantum, and nothing
//   at load depends on a template;
// - every extent runs, its result in the caller's memory, bounded or unbounded;
// - with memory patterns off (SessionOptions::DisableMemPattern), a call at a length no call ran
//   before allocates no more than a call at a steady length, once the warm-up ran both ends: on
//   the bundled one-Conv model, whose only Time-sized tensors are the caller's, on a chained graph
//   whose two intermediates are the runtime's own (in its arena's first region at every extent),
//   and on a wide graph whose widest intermediate (2 MiB at the largest extent) grows the arena:
//   the warm-up at the largest extent grows it, and no later length grows it again;
//   with memory patterns on (the runtime's default), the first call at each new length allocates
//   more and the second at it does not: the pattern is kept per shape, so it seems one entry stays
//   for each distinct length a stream runs (read from the counts; the retained memory is not
//   measured);
// - a data-dependent output (NonZero) cannot be bound to a destination larger than the produced
//   extent ("shape verification failed"): left unbound, the runtime allocates it at the produced
//   shape, which the caller reads back and copies (D4's capacity rule).
// Every call allocates (#273): what a length adds is the question here. "In place": the runner
// hands the runtime an output value over the caller's memory and copies nothing; check_call
// (extent_probe.h) proves the result arrived there.
//
// anira's adapter over it (#323, ANIRA_ENGINE_FLAG_DYNAMIC_TIME): a record whose Time axis varies
// loads without memory patterns, and every executor warms up at both ends of the range when it is
// made; from its first call on, every length runs in place and none asks for more allocations than
// a call at a steady length.

#ifdef USE_ONNXRUNTIME

#include <anira/abi/enums.h>
#include <onnxruntime_c_api.h>
#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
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

/// A session of the bundled variant gain model (one Conv: data [1, 1, N] to processed_data).
Ort::Session gain_session(bool memory_patterns) {
    return {environment(),
            anira_test::extents::model_path("onnx").c_str(),
            session_options(memory_patterns)};
}

/// One session whose graph takes data [1, 1, N] and returns processed_data = 2 * data.
class OnnxRuntimeRunner final : public ExtentRunner {
public:
    explicit OnnxRuntimeRunner(Ort::Session session)
        : m_memory(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU))
        , m_session(std::move(session)) {}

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
        // The output value the runner made over the caller's memory: nothing is copied after.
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
    const Ort::Session session = gain_session(true);
    const std::vector<int64_t> shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    EXPECT_EQ(shape, (std::vector<int64_t>{1, 1, -1}));
}

// Per-call extents, bounded, memory patterns off: warmed at both ends, every legal length runs
// into the caller's memory, and neither a change of length nor a length no call ran before
// allocates more than a call at a steady length.
TEST(ExtentsOnnxRuntime, ABoundedTemplateRunsEveryExtentInPlaceWithoutMemoryPatterns) {
    OnnxRuntimeRunner runner(gain_session(false));
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("onnxruntime", "memory patterns off", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// anira's adapter over the runtime, a record whose Time axis varies (k_min to k_max), counted from
// the first call after the executor's own warm-up: every length runs in place, and none asks for
// more allocations than a call at a steady length (the load runs without memory patterns).
TEST(ExtentsOnnxRuntime, TheAdapterRunsEveryLengthInPlaceAndNoneAllocatesMore) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_ONNXRUNTIME, "onnx");
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_after_creation(runner);
    anira_test::extents::print_bounded("onnxruntime", "adapter after creation", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    anira_test::extents::expect_no_length_allocates_more(record);
}

// Memory patterns on (the runtime's default): the first call at each new length allocates more
// than a steady call (the shape's pattern), the second does not.
TEST(ExtentsOnnxRuntime, MemoryPatternsAllocateAtEachNewExtent) {
    OnnxRuntimeRunner runner(gain_session(true));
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
        OnnxRuntimeRunner runner(gain_session(memory_patterns));
        const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
        anira_test::extents::print_unbounded(
            "onnxruntime",
            memory_patterns ? "memory patterns on" : "memory patterns off",
            record);
        anira_test::extents::expect_every_extent(record, true);
    }
}
// The model editor came with API 22 (ONNX Runtime 1.22); the static package's headers are API 16's
// (the library is 1.26), so the static trees build without the cases below, whose models (chained,
// wide, NonZero) it builds in memory: the shared Linux trees run them (the binary is Linux-only).
#if ORT_API_VERSION >= 22

/// A float32 tensor type of shape [1, 1, N], N symbolic.
Ort::TypeInfo stream_type() {
    const std::vector<std::string> axes{"", "", "N"};
    const Ort::TensorTypeAndShapeInfo shape(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1}, &axes);
    return Ort::TypeInfo::CreateTensorInfo(shape.GetConst());
}

/// A chained graph, built in memory with the runtime's model editor (no file): data [1, 1, N] in,
/// twice = data + data, once = twice - data, processed_data = once + data out. The two
/// intermediate tensors (twice, once) are the runtime's own, at the call's extent, in its arena,
/// which the one-Conv bundled model never fills; every value is exact in float32.
Ort::Session chained_session(bool memory_patterns) {
    const Ort::TypeInfo type = stream_type();
    std::vector<Ort::ValueInfo> inputs;
    inputs.emplace_back("data", type.GetConst());
    std::vector<Ort::ValueInfo> outputs;
    outputs.emplace_back("processed_data", type.GetConst());
    Ort::Graph graph;
    graph.SetInputs(inputs);
    graph.SetOutputs(outputs);
    Ort::Node twice("Add", "", "twice", {"data", "data"}, {"twice"});
    graph.AddNode(twice);
    Ort::Node once("Sub", "", "once", {"twice", "data"}, {"once"});
    graph.AddNode(once);
    Ort::Node result("Add", "", "result", {"once", "data"}, {"processed_data"});
    graph.AddNode(result);
    Ort::Model model({{"", 17}});
    model.AddGraph(graph);
    return {environment(), model, session_options(memory_patterns)};
}

/// The channels of the wide graph: its widest intermediate is k_wide_channels times the call's
/// extent, 2 MiB at k_max, past the 1 MiB first region of the runtime's CPU arena.
constexpr int64_t k_wide_channels = 128;

/// The bytes of the wide graph's widest intermediate at `extent`.
constexpr uint64_t wide_bytes(int64_t extent) {
    return static_cast<uint64_t>(k_wide_channels * extent) * sizeof(float);
}

/// A wide graph, built in memory with the runtime's model editor: data [1, 1, N] in, wide =
/// Concat of k_wide_channels copies of data on axis 1 ([1, 128, N]), back = ReduceMax of wide over
/// axis 1 (keepdims: data again), processed_data = back + data out. Its widest intermediate grows
/// the runtime's arena past its first region at the largest extents; every value is exact.
Ort::Session wide_session(bool memory_patterns) {
    const Ort::TypeInfo type = stream_type();
    std::vector<Ort::ValueInfo> inputs;
    inputs.emplace_back("data", type.GetConst());
    std::vector<Ort::ValueInfo> outputs;
    outputs.emplace_back("processed_data", type.GetConst());
    Ort::Graph graph;
    graph.SetInputs(inputs);
    graph.SetOutputs(outputs);
    const int64_t channel_axis = 1;
    std::vector<Ort::OpAttr> concat_attributes;
    concat_attributes.emplace_back("axis", &channel_axis, 1, ORT_OP_ATTR_INT);
    Ort::Node wide("Concat",
                   "",
                   "wide",
                   std::vector<std::string>(static_cast<size_t>(k_wide_channels), "data"),
                   {"wide"},
                   concat_attributes);
    graph.AddNode(wide);
    const std::array<int64_t, 1> axes{channel_axis};
    const int64_t keep_dims = 1;
    std::vector<Ort::OpAttr> reduce_attributes;
    reduce_attributes.emplace_back("axes", axes.data(), 1, ORT_OP_ATTR_INTS);
    reduce_attributes.emplace_back("keepdims", &keep_dims, 1, ORT_OP_ATTR_INT);
    Ort::Node back("ReduceMax", "", "back", {"wide"}, {"back"}, reduce_attributes);
    graph.AddNode(back);
    Ort::Node result("Add", "", "result", {"back", "data"}, {"processed_data"});
    graph.AddNode(result);
    Ort::Model model({{"", 17}});
    model.AddGraph(graph);
    return {environment(), model, session_options(memory_patterns)};
}

// A graph whose widest intermediate outgrows the arena's first region, memory patterns off. The
// warm-up at both ends grows the arena; after it, no change of length and no length no call ran
// before allocates more than a steady call, and none asks for as much as one wide intermediate
// (the arena grew no more). Unbounded, the first call at k_max asks for at least its wide
// intermediate (the arena grows then), and the calls again ask for less than the smallest one:
// the intermediates live in the arena, never in a call's own allocation.
TEST(ExtentsOnnxRuntime, AWideGraphGrowsItsArenaAtTheWarmUpAndNotAfter) {
    using anira_test::extents::k_max;
    using anira_test::extents::k_min;
    {
        OnnxRuntimeRunner runner(wide_session(false));
        const ExtentRecord record = anira_test::extents::probe_bounded(runner);
        anira_test::extents::print_bounded("onnxruntime", "wide, memory patterns off", record);
        anira_test::extents::expect_every_extent(record, true);
        anira_test::extents::expect_the_counter_sees_the_runtime(record);
        EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
        EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
        EXPECT_LT(record.m_unseen.m_bytes, wide_bytes(anira_test::extents::k_unseen_extents[0]));
    }
    {
        OnnxRuntimeRunner runner(wide_session(false));
        const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
        anira_test::extents::print_unbounded("onnxruntime", "wide, memory patterns off", record);
        anira_test::extents::expect_every_extent(record, true);
        EXPECT_GE(record.m_first[2].m_bytes, wide_bytes(k_max));
        EXPECT_LT(record.m_again.m_bytes, wide_bytes(k_min));
    }
    {
        OnnxRuntimeRunner runner(wide_session(true));
        const ExtentRecord record = anira_test::extents::probe_bounded(runner);
        anira_test::extents::print_bounded("onnxruntime", "wide, memory patterns on", record);
        anira_test::extents::expect_every_extent(record, true);
    }
}

// A graph with intermediate tensors, memory patterns off: every legal length runs into the
// caller's memory, and neither a change of length nor a length no call ran before allocates more
// than a call at a steady length once the warm-up ran both ends. Both intermediates fit the
// arena's first region at every extent: the wide graph above is the one that grows it.
TEST(ExtentsOnnxRuntime, AChainedGraphRunsEveryExtentWithoutMemoryPatterns) {
    OnnxRuntimeRunner runner(chained_session(false));
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("onnxruntime", "chained, memory patterns off", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
}

// The chained graph with memory patterns on, and unbounded: printed beside the one-Conv model's.
TEST(ExtentsOnnxRuntime, AChainedGraphWithMemoryPatternsOrUnbounded) {
    {
        OnnxRuntimeRunner runner(chained_session(true));
        const ExtentRecord record = anira_test::extents::probe_bounded(runner);
        anira_test::extents::print_bounded("onnxruntime", "chained, memory patterns on", record);
        anira_test::extents::expect_every_extent(record, true);
        anira_test::extents::expect_the_counter_sees_the_runtime(record);
    }
    for (const bool memory_patterns : {true, false}) {
        OnnxRuntimeRunner runner(chained_session(memory_patterns));
        const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
        anira_test::extents::print_unbounded(
            "onnxruntime",
            memory_patterns ? "chained, memory patterns on" : "chained, memory patterns off",
            record);
        anira_test::extents::expect_every_extent(record, true);
    }
}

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
