// What TensorFlow Lite does with a Time extent that changes per call (#322; extent_probe.h says
// how the probes run). Asked of the runtime through its C API, as the adapter calls it: one
// interpreter with one thread, the caller's memory every call's custom allocation of the input and
// the output tensor (TfLiteInterpreterSetCustomAllocationForTensor), then AllocateTensors and the
// invoke; a call at another extent than the last resizes the input first
// (TfLiteInterpreterResizeInputTensor), and AllocateTensors then plans the interpreter again. With
// a bounded template the interpreter is resized to the maximum at load.
//
// The answers, TensorFlow Lite 2.17.0, pinned below (M3-B's ticket 3 rests on them):
// - the input's Time axis is dynamic in the file (dims_signature -1): the interpreter knows no
//   bound and no quantum;
// - every extent runs in place (the custom allocations hold through the re-plan), bounded or
//   unbounded;
// - a call at a steady length allocates nothing with this model's kernels (others allocate in
//   every invoke, #276), and every change of extent allocates, between lengths already run too:
//   the resize makes the new dims and AllocateTensors prepares every operator again.
// A data-dependent output needs a model with one, which no bundled file has: #322's record ran one
// (WHERE) outside the suite: the output is a dynamic tensor, refused as a custom allocation and
// allocated by the interpreter at the produced shape in every invoke.
//
// anira's adapter over it (#324, ANIRA_ENGINE_FLAG_DYNAMIC_TIME on worker execution alone: D33
// pairs per-call lengths with the real-time promise only where no length allocates): every length
// runs in place, and every change of length allocates, as the runtime's own calls do.

#ifdef USE_TFLITE

#include <anira/abi/enums.h>
#include <tensorflow/lite/core/c/c_api.h>
#include <tensorflow/lite/core/c/c_api_types.h>
#include <tensorflow/lite/core/c/common.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "extent_probe.h"
#include "gtest/gtest.h"

// The experimental entries the adapter declares by hand (src/engines/TFLiteAdapter.cpp says why:
// their header includes a path the pinned include tree does not carry), as that header declares
// them.
// NOLINTBEGIN(readability-identifier-naming) TFLite's C API spells the names
extern "C" TFL_CAPI_EXPORT int32_t
    TfLiteInterpreterGetInputTensorIndex(const TfLiteInterpreter* interpreter, int32_t input_index);
extern "C" TFL_CAPI_EXPORT int32_t
    TfLiteInterpreterGetOutputTensorIndex(const TfLiteInterpreter* interpreter,
                                          int32_t output_index);
extern "C" TFL_CAPI_EXPORT TfLiteStatus
    TfLiteInterpreterSetCustomAllocationForTensor(TfLiteInterpreter* interpreter,
                                                  int tensor_index,
                                                  const TfLiteCustomAllocation* allocation,
                                                  int64_t flags);
// NOLINTEND(readability-identifier-naming)

namespace {

using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;

void tflite_check(TfLiteStatus status, const char* what) {
    if (status != kTfLiteOk) {
        throw std::runtime_error(std::string("tflite: ") + what + " failed (status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

/// One interpreter of the variant gain model, bound in place per call; with `bounded`, resized
/// to the template's maximum and allocated at load.
class TFLiteRunner final : public ExtentRunner {
public:
    explicit TFLiteRunner(bool bounded) {
        m_model = TfLiteModelCreateFromFile(anira_test::extents::model_path("tflite").c_str());
        m_options = TfLiteInterpreterOptionsCreate();
        if (m_model == nullptr || m_options == nullptr) {
            release();
            throw std::runtime_error("tflite: the model or its options could not be created");
        }
        TfLiteInterpreterOptionsSetNumThreads(m_options, 1);
        m_interpreter = TfLiteInterpreterCreate(m_model, m_options);
        if (m_interpreter == nullptr) {
            release();
            throw std::runtime_error("tflite: the interpreter could not be created");
        }
        m_input_index = TfLiteInterpreterGetInputTensorIndex(m_interpreter, 0);
        m_output_index = TfLiteInterpreterGetOutputTensorIndex(m_interpreter, 0);
        try {
            if (bounded) { resize(anira_test::extents::k_max); }
            tflite_check(TfLiteInterpreterAllocateTensors(m_interpreter), "AllocateTensors (load)");
        } catch (...) {
            release();  // no destructor runs for a throw from here
            throw;
        }
    }
    ~TFLiteRunner() override { release(); }
    TFLiteRunner(const TFLiteRunner&) = delete;
    TFLiteRunner& operator=(const TFLiteRunner&) = delete;
    TFLiteRunner(TFLiteRunner&&) = delete;
    TFLiteRunner& operator=(TFLiteRunner&&) = delete;

    /// The Time extent of the input as the file states it (dims_signature; -1: dynamic).
    int32_t signature_time_extent() const {
        const TfLiteTensor* tensor = TfLiteInterpreterGetInputTensor(m_interpreter, 0);
        const TfLiteIntArray* signature = tensor->dims_signature;
        return signature != nullptr && signature->size == 3 ? signature->data[2] : 0;
    }

    bool run(int64_t extent, const float* input, float* output) override {
        const size_t bytes = static_cast<size_t>(extent) * sizeof(float);
        resize(extent);
        const TfLiteCustomAllocation in{.data = const_cast<float*>(input), .bytes = bytes};
        const TfLiteCustomAllocation out{.data = output, .bytes = bytes};
        tflite_check(
            TfLiteInterpreterSetCustomAllocationForTensor(m_interpreter,
                                                          m_input_index,
                                                          &in,
                                                          kTfLiteCustomAllocationFlagsNone),
            "SetCustomAllocationForTensor (input)");
        tflite_check(
            TfLiteInterpreterSetCustomAllocationForTensor(m_interpreter,
                                                          m_output_index,
                                                          &out,
                                                          kTfLiteCustomAllocationFlagsNone),
            "SetCustomAllocationForTensor (output)");
        tflite_check(TfLiteInterpreterAllocateTensors(m_interpreter), "AllocateTensors");
        tflite_check(TfLiteInterpreterInvoke(m_interpreter), "Invoke");
        // In place where the output tensor's data is still the caller's memory after the invoke.
        return TfLiteTensorData(TfLiteInterpreterGetOutputTensor(m_interpreter, 0)) == output;
    }

private:
    void resize(int64_t extent) {
        if (extent == m_resized_to) { return; }
        const std::array<int, 3> dims{1, 1, static_cast<int>(extent)};
        tflite_check(TfLiteInterpreterResizeInputTensor(m_interpreter,
                                                        0,
                                                        dims.data(),
                                                        static_cast<int32_t>(dims.size())),
                     "ResizeInputTensor");
        m_resized_to = extent;
    }

    void release() noexcept {
        if (m_interpreter != nullptr) { TfLiteInterpreterDelete(m_interpreter); }
        if (m_options != nullptr) { TfLiteInterpreterOptionsDelete(m_options); }
        if (m_model != nullptr) { TfLiteModelDelete(m_model); }
        m_interpreter = nullptr;
        m_options = nullptr;
        m_model = nullptr;
    }

    TfLiteModel* m_model = nullptr;
    TfLiteInterpreterOptions* m_options = nullptr;
    TfLiteInterpreter* m_interpreter = nullptr;
    int32_t m_input_index = -1;
    int32_t m_output_index = -1;
    int64_t m_resized_to = 0;
};

// The model's own word on its Time axis: dynamic, no bound, no quantum.
TEST(ExtentsTFLite, TheTimeAxisIsDynamicInTheFile) {
    const TFLiteRunner runner(false);
    EXPECT_EQ(runner.signature_time_extent(), -1);
}

// Per-call extents, bounded: resized to the maximum at load, warmed at both ends, every legal
// length runs in place; every change of extent, to a length already run or not, allocates more
// than a call at a steady length (the operators prepared again).
TEST(ExtentsTFLite, ABoundedTemplateRunsEveryExtentInPlace) {
    TFLiteRunner runner(true);
    const ExtentRecord record = anira_test::extents::probe_bounded(runner);
    anira_test::extents::print_bounded("tflite", "resize + custom allocations", record);
    anira_test::extents::expect_every_extent(record, true);
    EXPECT_GT(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_GT(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

// anira's adapter over the runtime, a record whose Time axis varies (k_min to k_max), counted from
// the first call after the executor's own warm-up: every length runs in place, and every change
// of length allocates more than a call at a steady length (the resize and AllocateTensors).
TEST(ExtentsTFLite, TheAdapterRunsEveryLengthInPlaceAndEveryChangeAllocates) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_TFLITE, "tflite");
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_after_creation(runner);
    anira_test::extents::print_bounded("tflite", "adapter after creation", record);
    anira_test::extents::expect_every_extent(record, true);
    EXPECT_GT(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_GT(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

// The executor's warm-up ends with a call at the template, so the first call there after
// creation plans nothing anew: a record whose calls vary asks for no more on that call than a
// fixed record's first call (both after the executor's own warm-up; the first call's own buffer
// counted on both).
TEST(ExtentsTFLite, TheAdaptersFirstCallAtTheTemplatePlansNothingAnew) {
    anira_test::extents::AdapterRunner varying(ANIRA_ENGINE_TFLITE, "tflite");
    anira_test::extents::AdapterRunner fixed(ANIRA_ENGINE_TFLITE,
                                             "tflite",
                                             anira_test::extents::k_max);
    ASSERT_TRUE(varying.ready());
    ASSERT_TRUE(fixed.ready());
    const ExtentRecord varying_record = anira_test::extents::probe_first_call(varying);
    const ExtentRecord fixed_record = anira_test::extents::probe_first_call(fixed);
    std::printf(
        "[extents] tflite adapter: the first call at the template after creation %llu "
        "allocation requests for a record whose calls vary, %llu for a fixed one\n",
        static_cast<unsigned long long>(varying_record.m_first_call.m_requests),
        static_cast<unsigned long long>(fixed_record.m_first_call.m_requests));
    EXPECT_LE(varying_record.m_first_call.m_requests, fixed_record.m_first_call.m_requests);
}

// Per-call extents, unbounded: allocated at the file's own shape, every extent runs in place.
TEST(ExtentsTFLite, AnUnboundedTemplateRunsEveryExtentInPlace) {
    TFLiteRunner runner(false);
    const ExtentRecord record = anira_test::extents::probe_unbounded(runner);
    anira_test::extents::print_unbounded("tflite", "resize + custom allocations", record);
    anira_test::extents::expect_every_extent(record, true);
}

}  // namespace

#endif  // USE_TFLITE
