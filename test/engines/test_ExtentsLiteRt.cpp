// What LiteRT does with a Time extent that changes per call (#322; extent_probe.h says how the
// probes run). Asked of the runtime through its C API, as the adapter calls it: a compiled model on
// the CPU with one thread, every call's buffers LiteRT tensor buffers over the caller's memory
// (LiteRtCreateTensorBufferFromHostMemory), run with LiteRtRunCompiledModel. Three ways of telling
// the compiled model a call's extent are probed:
// - PerCallBuffers: a buffer per call at the call's dims, nothing else (the runtime resizes the
//   signature's input to the buffer's layout itself);
// - ResizeThenBuffers: LiteRtCompiledModelResizeInputTensor to the call's dims, then a buffer per
//   call at those dims;
// - ResizeWithKeptBuffers: the resize, with the buffers kept per memory at the largest dims (as
//   the adapter keeps one per chunk memory today).
//
// The answers, LiteRT 2.1.5, pinned below (M3-B's ticket 3 rests on them):
// - the signature's Time axis is dynamic (-1): the compiled model knows no bound and no quantum;
// - every extent runs in place with a buffer per call at the call's dims, with or without the
//   explicit resize, bounded (resized to the maximum at load) or unbounded;
// - a buffer's dims are the extent the runtime runs: a buffer kept at the largest dims makes a
//   call resized to a smaller extent run the largest one, so a buffer carries the call's dims;
// - every change of extent allocates more than a call at a steady length, between lengths already
//   run too (the compiled model plans the new shape again), after the warm-up at both ends.
// Every call allocates (#275): what a length adds is the question here. A data-dependent output
// needs a model with one, which no bundled file has: #322's record ran one (WHERE) outside the
// suite: the run succeeds and writes nothing into the caller's buffer, whatever its size, though
// the output layout read after the run has the produced extent.

#ifdef USE_LITERT

#include <anira/abi/enums.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "extent_probe.h"
#include "gtest/gtest.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

namespace {

using anira_test::extents::ExtentRecord;
using anira_test::extents::ExtentRunner;

void litert_check(LiteRtStatus status, const char* what) {
    if (status != kLiteRtStatusOk) {
        // The prebuilt runtime does not export LiteRtGetStatusString: the status's number.
        throw std::runtime_error(std::string("litert: ") + what + " failed (status " +
                                 std::to_string(static_cast<int>(status)) + ")");
    }
}

LiteRtRankedTensorType float_type(int64_t extent) {
    LiteRtRankedTensorType type{};
    type.element_type = kLiteRtElementTypeFloat32;
    type.layout.rank = 3;
    type.layout.has_strides = false;
    type.layout.dimensions[0] = 1;
    type.layout.dimensions[1] = 1;
    type.layout.dimensions[2] = static_cast<int32_t>(extent);
    return type;
}

enum class Binding : uint8_t { PerCallBuffers, ResizeThenBuffers, ResizeWithKeptBuffers };

const char* binding_word(Binding binding) {
    switch (binding) {
        case Binding::PerCallBuffers: return "a buffer per call";
        case Binding::ResizeThenBuffers: return "resize, then a buffer per call";
        case Binding::ResizeWithKeptBuffers: return "resize, buffers kept at the largest dims";
    }
    return "";
}

/// An environment, the variant gain model and its compiled model on the CPU (one thread, the
/// adapter's opaque XNNPACK options), bound by `binding`; with `bounded`, resized to the
/// template's maximum at load.
class LiteRtRunner final : public ExtentRunner {
public:
    LiteRtRunner(Binding binding, bool bounded) : m_binding(binding) {
        try {
            create(bounded);
        } catch (...) {
            release();  // no destructor runs for a throw from here
            throw;
        }
    }

    ~LiteRtRunner() override { release(); }
    LiteRtRunner(const LiteRtRunner&) = delete;
    LiteRtRunner& operator=(const LiteRtRunner&) = delete;
    LiteRtRunner(LiteRtRunner&&) = delete;
    LiteRtRunner& operator=(LiteRtRunner&&) = delete;

    /// The Time extent of the signature's input as the model states it (negative: dynamic).
    int32_t signature_time_extent() const {
        LiteRtSignature signature = nullptr;
        litert_check(LiteRtGetModelSignature(m_model, 0, &signature), "LiteRtGetModelSignature");
        const char* name = nullptr;
        litert_check(LiteRtGetSignatureInputName(signature, 0, &name),
                     "LiteRtGetSignatureInputName");
        LiteRtTensor tensor = nullptr;
        litert_check(LiteRtGetSignatureInputTensor(signature, name, &tensor),
                     "LiteRtGetSignatureInputTensor");
        LiteRtRankedTensorType type{};
        litert_check(LiteRtGetRankedTensorType(tensor, &type), "LiteRtGetRankedTensorType");
        return type.layout.rank == 3 ? type.layout.dimensions[2] : 0;
    }

    bool run(int64_t extent, const float* input, float* output) override {
        const size_t bytes = static_cast<size_t>(extent) * sizeof(float);
        if (m_binding != Binding::PerCallBuffers) { resize(extent); }
        if (m_binding == Binding::ResizeWithKeptBuffers) {
            keep(m_kept_input, m_kept_input_memory, const_cast<float*>(input));
            keep(m_kept_output, m_kept_output_memory, output);
            std::array<LiteRtTensorBuffer, 1> inputs{m_kept_input};
            std::array<LiteRtTensorBuffer, 1> outputs{m_kept_output};
            litert_check(LiteRtRunCompiledModel(m_compiled, 0, 1, inputs.data(), 1, outputs.data()),
                         "LiteRtRunCompiledModel (kept buffers)");
            return holds(m_kept_output, output);
        }
        const LiteRtRankedTensorType type = float_type(extent);
        std::array<LiteRtTensorBuffer, 1> inputs{};
        std::array<LiteRtTensorBuffer, 1> outputs{};
        litert_check(LiteRtCreateTensorBufferFromHostMemory(&type,
                                                            const_cast<float*>(input),
                                                            bytes,
                                                            nullptr,
                                                            inputs.data()),
                     "LiteRtCreateTensorBufferFromHostMemory (input)");
        const LiteRtStatus made =
            LiteRtCreateTensorBufferFromHostMemory(&type, output, bytes, nullptr, outputs.data());
        if (made != kLiteRtStatusOk) { LiteRtDestroyTensorBuffer(inputs[0]); }
        litert_check(made, "LiteRtCreateTensorBufferFromHostMemory (output)");
        const LiteRtStatus ran =
            LiteRtRunCompiledModel(m_compiled, 0, 1, inputs.data(), 1, outputs.data());
        const bool in_place = ran == kLiteRtStatusOk && holds(outputs[0], output);
        LiteRtDestroyTensorBuffer(inputs[0]);
        LiteRtDestroyTensorBuffer(outputs[0]);
        litert_check(ran, "LiteRtRunCompiledModel");
        return in_place;
    }

private:
    void create(bool bounded) {
        const std::array<LiteRtEnvOption, 1> env_options{
            {{.tag = kLiteRtEnvOptionTagMinLoggerSeverity,
              .value = {.type = kLiteRtAnyTypeInt, .int_value = 2}}}};
        litert_check(LiteRtCreateEnvironment(static_cast<int>(env_options.size()),
                                             env_options.data(),
                                             &m_env),
                     "LiteRtCreateEnvironment");
        litert_check(LiteRtCreateModelFromFile(m_env,
                                               anira_test::extents::model_path("tflite").c_str(),
                                               &m_model),
                     "LiteRtCreateModelFromFile");
        litert_check(LiteRtCreateOptions(&m_options), "LiteRtCreateOptions");
        litert_check(LiteRtSetOptionsHardwareAccelerators(m_options, kLiteRtHwAcceleratorCpu),
                     "LiteRtSetOptionsHardwareAccelerators");
        // One thread, as the adapter asks: the XNNPACK options' payload (TOML), owned by the
        // opaque options once they are created, by the compilation options once added.
        const char* const cpu_toml = "num_threads = 1\n";
        const size_t cpu_bytes = std::strlen(cpu_toml) + 1;
        char* payload = static_cast<char*>(std::malloc(cpu_bytes));
        if (payload == nullptr) { throw std::bad_alloc(); }
        std::memcpy(payload, cpu_toml, cpu_bytes);
        LiteRtOpaqueOptions cpu = nullptr;
        if (LiteRtCreateOpaqueOptions(
                "xnnpack",
                payload,
                [](void* data) { std::free(data); },
                &cpu) != kLiteRtStatusOk) {
            std::free(payload);
            throw std::runtime_error("litert: LiteRtCreateOpaqueOptions failed");
        }
        if (LiteRtAddOpaqueOptions(m_options, cpu) != kLiteRtStatusOk) {
            LiteRtDestroyOpaqueOptions(cpu);
            throw std::runtime_error("litert: LiteRtAddOpaqueOptions failed");
        }
        litert_check(LiteRtCreateCompiledModel(m_env, m_model, m_options, &m_compiled),
                     "LiteRtCreateCompiledModel");
        if (bounded) { resize(anira_test::extents::k_max); }
    }

    void release() noexcept {
        for (LiteRtTensorBuffer buffer : {m_kept_input, m_kept_output}) {
            if (buffer != nullptr) { LiteRtDestroyTensorBuffer(buffer); }
        }
        if (m_compiled != nullptr) { LiteRtDestroyCompiledModel(m_compiled); }
        if (m_options != nullptr) { LiteRtDestroyOptions(m_options); }
        if (m_model != nullptr) { LiteRtDestroyModel(m_model); }
        if (m_env != nullptr) { LiteRtDestroyEnvironment(m_env); }
        m_kept_input = nullptr;
        m_kept_output = nullptr;
        m_compiled = nullptr;
        m_options = nullptr;
        m_model = nullptr;
        m_env = nullptr;
    }

    /// Whether the buffer the run wrote is the caller's memory: in place, nothing copied after.
    static bool holds(LiteRtTensorBuffer buffer, const float* memory) {
        void* host = nullptr;
        litert_check(LiteRtGetTensorBufferHostMemory(buffer, &host),
                     "LiteRtGetTensorBufferHostMemory");
        return host == memory;
    }

    void resize(int64_t extent) {
        if (extent == m_resized_to) { return; }
        const std::array<int, 3> dims{1, 1, static_cast<int>(extent)};
        litert_check(
            LiteRtCompiledModelResizeInputTensor(m_compiled, 0, 0, dims.data(), dims.size()),
            "LiteRtCompiledModelResizeInputTensor");
        m_resized_to = extent;
    }

    /// The buffer kept for `memory`, at the largest dims (made on the first call over it).
    void keep(LiteRtTensorBuffer& buffer, void*& kept_memory, float* memory) {
        if (buffer != nullptr && kept_memory == memory) { return; }
        if (buffer != nullptr) { LiteRtDestroyTensorBuffer(buffer); }
        buffer = nullptr;
        const LiteRtRankedTensorType type = float_type(anira_test::extents::k_max);
        litert_check(LiteRtCreateTensorBufferFromHostMemory(
                         &type,
                         memory,
                         static_cast<size_t>(anira_test::extents::k_max) * sizeof(float),
                         nullptr,
                         &buffer),
                     "LiteRtCreateTensorBufferFromHostMemory (kept)");
        kept_memory = memory;
    }

    Binding m_binding;
    LiteRtEnvironment m_env = nullptr;
    LiteRtModel m_model = nullptr;
    LiteRtOptions m_options = nullptr;
    LiteRtCompiledModel m_compiled = nullptr;
    int64_t m_resized_to = 0;
    LiteRtTensorBuffer m_kept_input = nullptr;
    LiteRtTensorBuffer m_kept_output = nullptr;
    void* m_kept_input_memory = nullptr;
    void* m_kept_output_memory = nullptr;
};

/// Runs the bounded or the unbounded procedure on a runner of `binding` into `record` and prints
/// it; a runtime error is returned as its text (empty: none).
std::string probe(Binding binding, bool bounded, ExtentRecord& record) {
    try {
        LiteRtRunner runner(binding, bounded);
        record = bounded ? anira_test::extents::probe_bounded(runner)
                         : anira_test::extents::probe_unbounded(runner);
    } catch (const std::exception& e) { return e.what(); }
    if (bounded) {
        anira_test::extents::print_bounded("litert", binding_word(binding), record);
    } else {
        anira_test::extents::print_unbounded("litert", binding_word(binding), record);
    }
    return {};
}

// The model's own word on its Time axis: dynamic, no bound, no quantum.
TEST(ExtentsLiteRt, TheTimeAxisIsDynamicInTheSignature) {
    const LiteRtRunner runner(Binding::PerCallBuffers, false);
    EXPECT_LT(runner.signature_time_extent(), 0);
}

// Per-call extents, bounded: a buffer per call at the call's dims runs every extent in place,
// with or without the explicit resize; every change of extent, to a length already run or not,
// allocates more than a call at a steady length (the shape planned again).
TEST(ExtentsLiteRt, ABoundedTemplateRunsEveryExtentInPlaceWithABufferPerCall) {
    for (const Binding binding : {Binding::PerCallBuffers, Binding::ResizeThenBuffers}) {
        ExtentRecord record;
        const std::string failure = probe(binding, true, record);
        ASSERT_TRUE(failure.empty()) << binding_word(binding) << ": " << failure;
        SCOPED_TRACE(binding_word(binding));
        anira_test::extents::expect_every_extent(record, true);
        anira_test::extents::expect_the_counter_sees_the_runtime(record);
        EXPECT_GT(record.m_change.m_requests, record.m_steady.m_requests) << binding_word(binding);
        EXPECT_GT(record.m_unseen_again.m_requests, record.m_steady.m_requests)
            << binding_word(binding);
    }
}

// anira's adapter over the runtime (#324), a record whose Time axis varies (k_min to k_max),
// counted from the first call after the executor's own warm-up: every length runs in place over a
// tensor buffer typed at the call's extents, and every change of length allocates more than a call
// at a steady length (a buffer at the new extents, the shape planned again).
TEST(ExtentsLiteRt, TheAdapterRunsEveryLengthInPlaceAndEveryChangeAllocates) {
    anira_test::extents::AdapterRunner runner(ANIRA_ENGINE_LITERT, "tflite");
    ASSERT_TRUE(runner.ready());
    const ExtentRecord record = anira_test::extents::probe_after_creation(runner);
    anira_test::extents::print_bounded("litert", "adapter after creation", record);
    anira_test::extents::expect_every_extent(record, true);
    anira_test::extents::expect_the_counter_sees_the_runtime(record);
    EXPECT_GT(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_GT(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

// The executor's warm-up ends with a call at the template, so the first call there after
// creation plans nothing anew: a record whose calls vary asks for no more on that call than a
// fixed record's first call (both after the executor's own warm-up; the first call's own buffer
// counted on both).
TEST(ExtentsLiteRt, TheAdaptersFirstCallAtTheTemplatePlansNothingAnew) {
    anira_test::extents::AdapterRunner varying(ANIRA_ENGINE_LITERT, "tflite");
    anira_test::extents::AdapterRunner fixed(ANIRA_ENGINE_LITERT,
                                             "tflite",
                                             anira_test::extents::k_max);
    ASSERT_TRUE(varying.ready());
    ASSERT_TRUE(fixed.ready());
    const ExtentRecord varying_record = anira_test::extents::probe_first_call(varying);
    const ExtentRecord fixed_record = anira_test::extents::probe_first_call(fixed);
    std::printf(
        "[extents] litert adapter: the first call at the template after creation %llu "
        "allocation requests for a record whose calls vary, %llu for a fixed one\n",
        static_cast<unsigned long long>(varying_record.m_first_call.m_requests),
        static_cast<unsigned long long>(fixed_record.m_first_call.m_requests));
    EXPECT_LE(varying_record.m_first_call.m_requests, fixed_record.m_first_call.m_requests);
}

// Per-call extents, unbounded: likewise, with nothing sized at load.
TEST(ExtentsLiteRt, AnUnboundedTemplateRunsEveryExtentInPlaceWithABufferPerCall) {
    for (const Binding binding : {Binding::PerCallBuffers, Binding::ResizeThenBuffers}) {
        ExtentRecord record;
        const std::string failure = probe(binding, false, record);
        ASSERT_TRUE(failure.empty()) << binding_word(binding) << ": " << failure;
        SCOPED_TRACE(binding_word(binding));
        anira_test::extents::expect_every_extent(record, true);
    }
}

// A buffer's dims are the extent the runtime runs: kept at the largest dims over the same memory
// (one buffer per chunk memory, as the adapter keeps them for fixed dims), it makes a call resized
// to a smaller extent run the largest one all the same, writing past the call's extent. A buffer
// has to carry the call's dims: one per memory and extent, or one per call.
TEST(ExtentsLiteRt, ABuffersDimsAreTheExtentTheRuntimeRuns) {
    using anira_test::extents::k_guard_value;
    using anira_test::extents::k_max;
    using anira_test::extents::k_min;
    LiteRtRunner runner(Binding::ResizeWithKeptBuffers, true);
    anira_test::extents::ProbeBuffer input;
    anira_test::extents::ProbeBuffer output;
    anira_test::extents::fill_input(input, k_max);
    anira_test::extents::fill_guard(output);
    runner.run(k_max, input.data(), output.data());  // keeps the buffers at k_max
    anira_test::extents::fill_guard(output);
    runner.run(k_min, input.data(), output.data());  // resized to k_min, the buffers kept
    size_t written_past = 0;
    for (auto n = static_cast<size_t>(k_min); n < static_cast<size_t>(k_max); ++n) {
        if (output[n] != k_guard_value) { ++written_past; }
    }
    std::printf(
        "[extents] litert resize to %lld with buffers kept at %lld: %zu elements written "
        "past the call's extent\n",
        static_cast<long long>(k_min),
        static_cast<long long>(k_max),
        written_past);
    EXPECT_EQ(written_past, static_cast<size_t>(k_max - k_min))
        << "the runtime ran another extent than the buffer's dims";
}

}  // namespace

#endif  // USE_LITERT
