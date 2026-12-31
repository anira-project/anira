#ifndef ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H
#define ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H

// Shared helpers for the tests that drive a built-in adapter directly through the engine
// room's interface (no Context, no threads): the record of a model as a session's prepare
// hands it over, the buffers of a chunk, the descriptors over them and the context of one
// call an adapter's run takes, checking the buffers, reading a model file into memory for
// the "model as bytes" paths, the check of a session's own executor beside the shared
// slots that every built-in engine of the build runs, and the per-call Time extent cases of the
// engines that set ANIRA_ENGINE_FLAG_DYNAMIC_TIME (a record of the bundled VariantGainNetwork
// whose Time axis varies, run through a session's own executor).

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "../support/log_record_collector.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "gtest/gtest.h"
#include "utils/Logger.h"
#include "utils/StatusError.h"

namespace anira_test {

/// The buffers of one side of a chunk, one mono run per slot.
using Buffers = std::vector<std::vector<float>>;

/// One buffer per entry of @p sizes, each filled with @p value.
inline Buffers filled_buffers(std::initializer_list<size_t> sizes, float value) {
    Buffers buffers;
    buffers.reserve(sizes.size());
    for (const size_t size : sizes) { buffers.emplace_back(size, value); }
    return buffers;
}

inline bool any_sample_nonzero(const std::vector<float>& buffer) {
    for (const float sample : buffer) {
        if (sample != 0.F) { return true; }
    }
    return false;
}

/// The record of a model file for one engine, as a session's prepare hands it to the engine
/// room: float32 tensors of the given engine extents, unnamed (the slots bind by position),
/// `instances` shared slots (none: an exclusive session's model, whose calls run on an executor
/// of the session's own) and the entry point `entry` (empty: the file's default). Every executor
/// the load makes runs ExecutorLoaded::k_creation_warm_up inferences.
inline anira::engine::Model model_record(anira_engine engine,
                                         std::string path,
                                         const std::vector<std::vector<int64_t>>& inputs,
                                         const std::vector<std::vector<int64_t>>& outputs,
                                         std::string entry = {},
                                         uint32_t instances = 0) {
    const auto side = [](const std::vector<std::vector<int64_t>>& shapes) {
        std::vector<anira::engine::TensorInfo> tensors;
        tensors.reserve(shapes.size());
        for (const std::vector<int64_t>& dims : shapes) {
            anira::engine::TensorInfo tensor;
            tensor.m_dims = dims;
            tensor.m_num_elements = 1;
            for (const int64_t extent : dims) {
                tensor.m_num_elements *= static_cast<size_t>(extent);
            }
            tensors.push_back(std::move(tensor));
        }
        return tensors;
    };
    anira::engine::Model model;
    model.m_engine = engine;
    model.m_path = std::move(path);
    model.m_entry = std::move(entry);
    model.m_inputs = side(inputs);
    model.m_outputs = side(outputs);
    model.m_instances = instances;
    return model;
}

/// @p model over @p bytes instead of its path: the caller keeps the bytes alive.
inline anira::engine::Model with_bytes(anira::engine::Model model, const std::vector<char>& bytes) {
    model.m_path.clear();
    model.m_bytes = bytes.data();
    model.m_num_bytes = bytes.size();
    return model;
}

/// One descriptor per buffer of @p buffers over its memory, in the shape of the record's
/// tensor at the same slot (the engine dims; rank 0 for a slot the record does not have):
/// what the inference thread hands an adapter for one side of a chunk.
inline std::vector<anira_tensor> descriptors_of(
    Buffers& buffers,
    const std::vector<anira::engine::TensorInfo>& tensors) {
    std::vector<anira_tensor> descriptors(buffers.size());
    for (size_t slot = 0; slot < buffers.size(); ++slot) {
        const bool has_shape = slot < tensors.size();
        anira_tensor_init_host(&descriptors[slot],
                               buffers[slot].data(),
                               ANIRA_DTYPE_F32,
                               has_shape ? static_cast<uint32_t>(tensors[slot].m_dims.size()) : 0U,
                               has_shape ? tensors[slot].m_dims.data() : nullptr);
    }
    return descriptors;
}

/// The context of one call over @p inputs and @p outputs: instance 0, entry 0, no ticket,
/// no flags. What the adapter's run takes.
inline anira_engine_ctx context_of(const std::vector<anira_tensor>& inputs,
                                   std::vector<anira_tensor>& outputs) {
    anira_engine_ctx ctx{};
    ctx.num_inputs = static_cast<uint32_t>(inputs.size());
    ctx.num_outputs = static_cast<uint32_t>(outputs.size());
    ctx.ticket = ANIRA_TICKET_INVALID;
    ctx.inputs = inputs.data();
    ctx.outputs = outputs.data();
    return ctx;
}

/// Reads a model file whole, so it can be handed to ModelData as bytes. Empty
/// when the file is missing, which the callers assert on.
inline std::vector<char> read_model_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { return {}; }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> bytes(static_cast<size_t>(size));
    file.read(bytes.data(), size);
    return bytes;
}

/// A session with an executor of its own beside the shared slots of a built-in engine's loaded
/// model (engine::PrepareRequest::m_own_executor without m_exclusive: what
/// ANIRA_PREPARE_OWN_EXECUTOR asks of a stateless handler's engine). `model` is the
/// engine's record of the bundled gain model (the stream and the gain in, the stream first
/// out); it is loaded with two shared slots on a fresh loaded model of `engine`, and one
/// session is prepared on it with an executor of its own. The checks:
/// - the session's executor is none of the shared slots' (those are made at load, it at the
///   prepare);
/// - with every shared slot claimed by the caller, run_own claims nothing and runs on the own
///   executor, the copies the executors count landing on it alone, and run_shared gives up at
///   once (the stop signal says stop) instead of falling back on the own executor;
/// - a call on a claimed slot (run_claimed) runs on that slot's executor, its copies landing
///   there and none on the own one;
/// - every call writes the stream times the gain.
inline void expect_own_executor_beside_shared_slots(anira_engine engine,
                                                    anira::engine::Model model) {
    model.m_instances = 2;
    const std::shared_ptr<anira::engine::Loaded> loaded =
        anira::engine::make_builtin_loaded(anira::engine::make_builtin_engine(engine));
    ASSERT_NE(loaded, nullptr) << "engine " << static_cast<int>(engine) << " is not in the build";
    anira_init_info info = ANIRA_INIT_INFO_INIT;
    info.log_level = static_cast<uint32_t>(anira::get_log_level());
    loaded->init(info);
    loaded->load(model);
    const auto& slots = dynamic_cast<const anira::engine::ExecutorLoaded&>(*loaded);
    ASSERT_EQ(loaded->num_instances(), 2U);

    const std::unique_ptr<anira::engine::Prepared> session =
        loaded->prepare(anira::engine::PrepareRequest{.m_exclusive = false,
                                                      .m_own_executor = true,
                                                      .m_info = nullptr});
    EXPECT_TRUE(session->own_executor());
    EXPECT_FALSE(session->exclusive());
    EXPECT_TRUE(session->claims_instance()) << "the shared slots stay the session's too";
    const auto* prepared = dynamic_cast<const anira::engine::ExecutorPrepared*>(session.get());
    ASSERT_NE(prepared, nullptr);
    const anira::engine::Executor* own = prepared->own();
    ASSERT_NE(own, nullptr);
    EXPECT_NE(own, &slots.executor(0));
    EXPECT_NE(own, &slots.executor(1));

    // The stream a ramp, the gain 0.5; the outputs start at -1.
    Buffers inputs;
    inputs.emplace_back(loaded->model().m_inputs.at(0).m_num_elements);
    for (size_t n = 0; n < inputs[0].size(); ++n) {
        inputs[0][n] = static_cast<float>(n) / static_cast<float>(inputs[0].size());
    }
    inputs.emplace_back(loaded->model().m_inputs.at(1).m_num_elements, 0.5F);
    Buffers outputs;
    for (const anira::engine::TensorInfo& tensor : loaded->model().m_outputs) {
        outputs.emplace_back(tensor.m_num_elements, -1.F);
    }
    const std::vector<anira_tensor> input_tensors =
        descriptors_of(inputs, loaded->model().m_inputs);
    std::vector<anira_tensor> output_tensors = descriptors_of(outputs, loaded->model().m_outputs);
    const auto expect_the_gain = [&inputs, &outputs](const char* call) {
        for (size_t n = 0; n < inputs[0].size(); ++n) {
            ASSERT_EQ(outputs[0][n], 0.5F * inputs[0][n]) << call << ", sample " << n;
        }
        for (std::vector<float>& output : outputs) { output.assign(output.size(), -1.F); }
    };
    const auto copies_of = [](const anira::engine::Executor& executor) {
        return executor.copies_in() + executor.copies_out();
    };

    uint32_t first = 0;
    uint32_t second = 0;
    uint32_t third = 0;
    ASSERT_TRUE(loaded->try_claim(first));
    ASSERT_TRUE(loaded->try_claim(second));
    EXPECT_FALSE(loaded->try_claim(third)) << "two shared slots";
    const anira::engine::StopSignal stop{.m_stopping = [](const void*) noexcept { return true; },
                                         .m_context = nullptr};
    const uint64_t slot_copies = copies_of(slots.executor(0)) + copies_of(slots.executor(1));
    for (int call = 0; call < 2; ++call) {
        ASSERT_EQ(session->run_own(context_of(input_tensors, output_tensors), false), ANIRA_OK);
        ASSERT_NO_FATAL_FAILURE(expect_the_gain("own executor"));
    }
    EXPECT_EQ(copies_of(slots.executor(0)) + copies_of(slots.executor(1)), slot_copies)
        << "a call of the session ran on a shared slot";
    const uint64_t own_before = copies_of(*own);
    EXPECT_EQ(session->run_shared(context_of(input_tensors, output_tensors), stop),
              ANIRA_ERROR_INVALID_STATE)
        << "every shared slot is held and the thread is told to stop";
    EXPECT_EQ(copies_of(*own), own_before) << "the shared call ran on the own executor";

    const uint64_t own_copies = copies_of(*own);
    ASSERT_EQ(session->run_claimed(context_of(input_tensors, output_tensors), second), ANIRA_OK);
    ASSERT_NO_FATAL_FAILURE(expect_the_gain("claimed slot"));
    EXPECT_EQ(copies_of(*own), own_copies) << "the claimed call ran on the own executor";
    loaded->release(second);
    loaded->release(first);
}

/// The bundled VariantGainNetwork's "double" variant (processed_data = 2 * data, one input and
/// one output [1, 1, N], float32, its Time axis N dynamic in every format; the ExecuTorch export
/// bounds it at 65536) in the format of `extension`. Every product is exact in float32.
inline std::string variant_gain_double_path(const char* extension) {
    return std::string(ANIRA_EXTRAS_MODELS_DIR) +
           "/model-pool/example-models/VariantGainNetwork/models/"
           "variant_gain_network_double_mono." +
           extension;
}

/// The record of the double variant for `engine`: its template [1, 1, largest] on both sides
/// and its Time axis (axis 2) taking any extent from `smallest` to `largest` per call. Equal,
/// they make a record whose calls do not vary in length, as a Hard prepare hands every record
/// today.
inline anira::engine::Model variant_gain_double_record(anira_engine engine,
                                                       const char* extension,
                                                       int64_t smallest,
                                                       int64_t largest) {
    anira::engine::Model model = model_record(engine,
                                              variant_gain_double_path(extension),
                                              {{1, 1, largest}},
                                              {{1, 1, largest}});
    for (anira::engine::TensorInfo* tensor : {&model.m_inputs[0], &model.m_outputs[0]}) {
        tensor->m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = smallest};
    }
    return model;
}

/// A built-in engine's loaded model of a record, initialised and loaded, and one session over it
/// with an executor of its own: run() is the call an inference thread, or the driver thread
/// under inline execution, makes on it (Prepared::run_own). loaded() is null for an engine the
/// build lacks.
class OwnExecutorSession {
public:
    explicit OwnExecutorSession(const anira::engine::Model& model)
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

    const std::shared_ptr<anira::engine::Loaded>& loaded() const noexcept { return m_loaded; }
    /// The session's own executor, whose copy counters every call of run() moves.
    const anira::engine::Executor* own() const noexcept { return m_own; }

    /// One call over `inputs` and `outputs` on the session's own executor.
    anira_status run(const std::vector<anira_tensor>& inputs,
                     std::vector<anira_tensor>& outputs) const {
        return m_session->run_own(context_of(inputs, outputs), false);
    }

private:
    std::shared_ptr<anira::engine::Loaded> m_loaded;
    std::unique_ptr<anira::engine::Prepared> m_session;
    const anira::engine::Executor* m_own = nullptr;
};

/// The smallest and the largest Time extent of the per-call cases, and the extents their calls
/// run at: the record's three (the smallest, one in the middle, the template's), then lengths
/// between them in no order.
inline constexpr int64_t k_call_min = 37;
inline constexpr int64_t k_call_max = 4096;
inline constexpr std::array<int64_t, 7>
    k_call_extents{k_call_min, 512, k_call_max, 100, 4095, 38, 1000};

/// `count` floats on anira's chunk alignment (Loaded::k_default_buffer_alignment), as a chunk's
/// buffer is: memory every built-in adapter binds in place where its runtime takes it.
class AlignedFloats {
public:
    explicit AlignedFloats(size_t count)
        : m_count(count)
        , m_data(static_cast<float*>(
              ::operator new(count * sizeof(float), std::align_val_t{k_alignment}))) {}
    float* data() noexcept { return m_data.get(); }
    const float* data() const noexcept { return m_data.get(); }
    size_t size() const noexcept { return m_count; }
    float& operator[](size_t index) noexcept { return m_data.get()[index]; }
    float operator[](size_t index) const noexcept { return m_data.get()[index]; }

private:
    static constexpr size_t k_alignment = anira::engine::Loaded::k_default_buffer_alignment;
    // The aligned operator new and delete, every platform's (MSVC's CRT has no aligned_alloc).
    struct Delete {
        void operator()(float* data) const noexcept {
            ::operator delete(data, std::align_val_t{k_alignment});
        }
    };
    size_t m_count;
    std::unique_ptr<float, Delete> m_data;
};

/// One call of `session` (a record of the double variant) at Time extent `extent` over a ramp,
/// on buffers of anira's chunk alignment, the output buffer longer than the call with a guard
/// value past its extent. Returns the call's status; `doubled` says whether the output is twice
/// the input and the guard untouched.
inline anira_status run_double_at(const OwnExecutorSession& session,
                                  int64_t extent,
                                  bool& doubled) {
    const auto count = static_cast<size_t>(extent);
    AlignedFloats input(count);
    for (size_t n = 0; n < count; ++n) {
        input[n] = static_cast<float>(static_cast<int64_t>(n % 64) - 32) * 0.5F;
    }
    constexpr float k_guard = -1234.5F;
    AlignedFloats output(count + 16);
    for (size_t n = 0; n < output.size(); ++n) { output[n] = k_guard; }
    const std::array<int64_t, 3> dims{1, 1, extent};
    std::vector<anira_tensor> inputs(1);
    std::vector<anira_tensor> outputs(1);
    anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, dims.data());
    anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, dims.data());
    const anira_status status = session.run(inputs, outputs);
    doubled = true;
    for (size_t n = 0; n < count; ++n) { doubled = doubled && output[n] == 2.0F * input[n]; }
    for (size_t n = count; n < output.size(); ++n) { doubled = doubled && output[n] == k_guard; }
    return status;
}

/// A record of the double variant whose Time axis varies (k_call_min to k_call_max) on
/// `engine`: the loaded model promises ANIRA_ENGINE_FLAG_DYNAMIC_TIME, every call of
/// k_call_extents runs at its own extent and doubles its input, no input is copied, each output
/// is copied `copies_out_per_call` times (the engine's stated mover), and a call above the
/// template or below the smallest extent is refused (ANIRA_ERROR_INVALID_ARGUMENT).
inline void expect_each_call_runs_at_its_time_extent(anira_engine engine,
                                                     const char* extension,
                                                     uint64_t copies_out_per_call) {
    const OwnExecutorSession session(
        variant_gain_double_record(engine, extension, k_call_min, k_call_max));
    ASSERT_NE(session.loaded(), nullptr)
        << "engine " << static_cast<int>(engine) << " is not in the build";
    ASSERT_NE(session.own(), nullptr);
    EXPECT_NE(session.loaded()->flags() & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_DYNAMIC_TIME),
              0U);
    const uint64_t copies_in = session.own()->copies_in();
    const uint64_t copies_out = session.own()->copies_out();
    for (const int64_t extent : k_call_extents) {
        bool doubled = false;
        EXPECT_EQ(run_double_at(session, extent, doubled), ANIRA_OK) << "extent " << extent;
        EXPECT_TRUE(doubled) << "extent " << extent;
    }
    EXPECT_EQ(session.own()->copies_in(), copies_in) << "an input was copied";
    EXPECT_EQ(session.own()->copies_out() - copies_out,
              copies_out_per_call * k_call_extents.size());
    for (const int64_t extent : {k_call_max + 1, k_call_min - 1}) {
        bool doubled = false;
        EXPECT_EQ(run_double_at(session, extent, doubled), ANIRA_ERROR_INVALID_ARGUMENT)
            << "extent " << extent;
    }
}

/// A record of the double variant whose Time axis does not vary (its smallest extent the
/// template's) refuses a call below the template on `engine`.
inline void expect_a_fixed_record_refuses_a_shorter_call(anira_engine engine,
                                                         const char* extension) {
    const OwnExecutorSession session(
        variant_gain_double_record(engine, extension, k_call_max, k_call_max));
    ASSERT_NE(session.loaded(), nullptr);
    bool doubled = false;
    EXPECT_EQ(run_double_at(session, k_call_max, doubled), ANIRA_OK);
    EXPECT_TRUE(doubled);
    EXPECT_EQ(run_double_at(session, 512, doubled), ANIRA_ERROR_INVALID_ARGUMENT);
}

/// A record of the double variant whose Time axis varies (k_call_min to k_call_max) on `engine`,
/// a call with its input at 512 and its output descriptor at another legal extent, shorter or
/// longer: the model makes 512 samples, which that output does not hold or does not fill, so the
/// call fails with ANIRA_ERROR_ENGINE and writes nothing past the output's memory.
inline void expect_an_output_at_another_extent_is_refused(anira_engine engine,
                                                          const char* extension) {
    const OwnExecutorSession session(
        variant_gain_double_record(engine, extension, k_call_min, k_call_max));
    ASSERT_NE(session.loaded(), nullptr);
    constexpr int64_t k_input_extent = 512;
    constexpr float k_guard = -1234.5F;
    AlignedFloats input(static_cast<size_t>(k_input_extent));
    for (size_t n = 0; n < input.size(); ++n) { input[n] = 0.25F; }
    for (const int64_t extent : {int64_t{100}, int64_t{1000}}) {
        AlignedFloats output(static_cast<size_t>(extent) + 16);
        for (size_t n = 0; n < output.size(); ++n) { output[n] = k_guard; }
        const std::array<int64_t, 3> input_dims{1, 1, k_input_extent};
        const std::array<int64_t, 3> output_dims{1, 1, extent};
        std::vector<anira_tensor> inputs(1);
        std::vector<anira_tensor> outputs(1);
        anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, input_dims.data());
        anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, output_dims.data());
        EXPECT_EQ(session.run(inputs, outputs), ANIRA_ERROR_ENGINE) << "output extent " << extent;
        for (size_t n = static_cast<size_t>(extent); n < output.size(); ++n) {
            ASSERT_EQ(output[n], k_guard) << "output extent " << extent << ", written at " << n;
        }
    }
}

/// A record of the double variant on `engine` whose template has no bound on its Time axis (-1,
/// as an unbounded window makes it), on the input side or on the output side alone, is refused
/// at load: ANIRA_ERROR_NOT_SUPPORTED naming `word` (the engine's), the side, slot 0 and axis 2.
inline void expect_an_unbounded_template_is_refused_at_load(anira_engine engine,
                                                            const char* extension,
                                                            const char* word) {
    for (const bool input_side : {true, false}) {
        anira::engine::Model model =
            variant_gain_double_record(engine, extension, k_call_min, k_call_max);
        anira::engine::TensorInfo& tensor = input_side ? model.m_inputs[0] : model.m_outputs[0];
        tensor.m_dims[2] = -1;
        tensor.m_num_elements = 0;
        const std::string expected =
            std::string(word) + ": " + (input_side ? "input" : "output") + " slot 0";
        try {
            const OwnExecutorSession session(model);
            ADD_FAILURE() << expected << ": an unbounded template loaded";
        } catch (const anira::StatusError& error) {
            const std::string message = error.what();
            EXPECT_EQ(error.status(), ANIRA_ERROR_NOT_SUPPORTED) << message;
            EXPECT_NE(message.find(expected), std::string::npos) << message;
            EXPECT_NE(message.find("no positive extent on axis 2 (-1)"), std::string::npos)
                << message;
        }
    }
}

/// The bundled RAVE encoder (RaveDjembe) in the format of `extension`, an export whose every
/// extent is fixed (audio [1, 1, 1024] in, the latent [1, 2, 8] out, the stream's state
/// [1, 7136] on both sides), under a record whose audio and latent Time axes vary per call (down
/// to 512 and 4): the executor's warm-up at the smallest extents is a call the export cannot
/// run, so the load fails rather than the first short call, as the configuration's error
/// (ANIRA_ERROR_CONFIG: the template ran, so the model runs one length alone, which a flexible
/// window does not admit, D31), the message naming `refusal` (the engine's own refusal of the
/// shorter call), the warm-up's pass, the Time axes that vary and the remedy.
inline void expect_a_static_export_refuses_a_varying_record_at_load(anira_engine engine,
                                                                    const char* extension,
                                                                    const char* refusal) {
    anira::engine::Model model =
        model_record(engine,
                     std::string(ANIRA_EXTRAS_MODELS_DIR) +
                         "/model-pool/example-models/third-party/ircam-acids/RAVE/RaveDjembe/"
                         "models/rave_encoder." +
                         extension,
                     {{1, 1, 1024}, {1, 7136}},
                     {{1, 2, 8}, {1, 7136}});
    model.m_inputs[0].m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = 512};
    model.m_outputs[0].m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = 4};
    try {
        const OwnExecutorSession session(model);
        ADD_FAILURE() << "a varying record over a static export loaded";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG) << message;
        EXPECT_NE(message.find(refusal), std::string::npos) << message;
        EXPECT_NE(message.find("the warm-up at the smallest extents"), std::string::npos)
            << message;
        EXPECT_NE(message.find("input slot 0 '' (Time axis 2, 512 to 1024), output slot 0 '' "
                               "(Time axis 2, 4 to 8)"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("declare a fixed window (window_min = window_max)"),
                  std::string::npos)
            << message;
    }
}

/// The bundled stateful LSTM (stateful-rnn, [1, T, 1] in and out, its state in resource
/// variables, its output sized only in the run: a WHILE loop) on `engine`, its Time axis (axis 1)
/// taking any extent from `smallest` to 12 per call.
inline anira::engine::Model stateful_lstm_record(anira_engine engine, int64_t smallest) {
    anira::engine::Model model =
        model_record(engine,
                     std::string(ANIRA_EXTRAS_MODELS_DIR) +
                         "/stateful-rnn/stateful-lstm/models/model_0/stateful-lstm-dynamic.tflite",
                     {{1, 12, 1}},
                     {{1, 12, 1}});
    for (anira::engine::TensorInfo* tensor : {&model.m_inputs[0], &model.m_outputs[0]}) {
        tensor->m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 1, .m_min = smallest};
    }
    return model;
}

/// One call of `session` (a record of the stateful LSTM) over samples [first, first + extent) of
/// one input stream; returns the output.
inline std::vector<float> stateful_lstm_call(const OwnExecutorSession& session,
                                             int64_t first,
                                             int64_t extent) {
    AlignedFloats input(static_cast<size_t>(extent));
    AlignedFloats output(static_cast<size_t>(extent));
    for (size_t n = 0; n < input.size(); ++n) {
        input[n] = 0.25F * static_cast<float>((static_cast<size_t>(first) + n) % 5) - 0.5F;
    }
    const std::array<int64_t, 3> dims{1, extent, 1};
    std::vector<anira_tensor> inputs(1);
    std::vector<anira_tensor> outputs(1);
    anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, dims.data());
    anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, dims.data());
    EXPECT_EQ(session.run(inputs, outputs), ANIRA_OK) << "extent " << extent;
    return std::vector<float>(output.data(), output.data() + output.size());
}

/// The stateful LSTM on `engine`, a record whose calls vary from 4 to 12: a call of 8 samples
/// and then one of 4 on one executor answer as the last 4 samples of one call of 12 on another
/// (both warmed up alike), so the state the first call left carries across the change of length
/// (the plan made again for it), and the record loads (no variable tensors).
inline void expect_a_stateful_export_keeps_its_state_across_a_change_of_length(
    anira_engine engine) {
    const OwnExecutorSession split(stateful_lstm_record(engine, 4));
    const OwnExecutorSession whole(stateful_lstm_record(engine, 4));
    ASSERT_NE(split.own(), nullptr);
    ASSERT_NE(whole.own(), nullptr);
    static_cast<void>(stateful_lstm_call(split, 0, 8));
    const std::vector<float> after_change = stateful_lstm_call(split, 8, 4);
    const std::vector<float> one_call = stateful_lstm_call(whole, 0, 12);
    for (size_t n = 0; n < after_change.size(); ++n) {
        EXPECT_NEAR(after_change[n], one_call[8 + n], 1e-6F) << "sample " << n;
    }
}

/// The stateful LSTM's output, sized only in the run, on `engine`: under a record whose calls
/// vary, its plan row says `varying_edge` and a call below the template counts
/// `copies_below_template` copies out (in place where the engine binds it so, TensorFlow Lite's
/// custom allocation verified again in the invoke; copied out of the template's buffer where it
/// cannot, LiteRT); under a fixed record it is bound in place (ZERO_COPY).
inline void expect_a_run_sized_outputs_row_and_copies(anira_engine engine,
                                                      anira_edge_class varying_edge,
                                                      uint64_t copies_below_template) {
    const OwnExecutorSession varying(stateful_lstm_record(engine, 4));
    ASSERT_NE(varying.own(), nullptr);
    EXPECT_EQ(varying.loaded()->slot_edge(false, 0).m_class, varying_edge);
    const uint64_t copies = varying.own()->copies_out();
    static_cast<void>(stateful_lstm_call(varying, 0, 4));
    EXPECT_EQ(varying.own()->copies_out() - copies, copies_below_template);
    const OwnExecutorSession fixed(stateful_lstm_record(engine, 12));
    ASSERT_NE(fixed.own(), nullptr);
    EXPECT_EQ(fixed.loaded()->slot_edge(false, 0).m_class, ANIRA_EDGE_ZERO_COPY);
}

/// The stateful LSTM's output, sized only in the run, on `engine`, a record whose calls vary: a
/// call after one at 8/8 whose output descriptor carries the last run's count (8) for an input
/// at another (4) fails (ANIRA_ERROR_ENGINE: the model makes 4) and writes nothing past the
/// output's memory.
inline void expect_a_run_sized_output_is_checked_after_a_change_of_length(anira_engine engine) {
    const OwnExecutorSession session(stateful_lstm_record(engine, 4));
    ASSERT_NE(session.own(), nullptr);
    constexpr float k_guard = -1234.5F;
    AlignedFloats input(4);
    AlignedFloats output(8 + 16);
    for (size_t n = 0; n < input.size(); ++n) { input[n] = 0.25F; }
    for (size_t n = 0; n < output.size(); ++n) { output[n] = k_guard; }
    const std::array<int64_t, 3> input_dims{1, 4, 1};
    const std::array<int64_t, 3> output_dims{1, 8, 1};
    std::vector<anira_tensor> inputs(1);
    std::vector<anira_tensor> outputs(1);
    anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 3, input_dims.data());
    anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 3, output_dims.data());
    static_cast<void>(stateful_lstm_call(session, 0, 8));
    EXPECT_EQ(session.run(inputs, outputs), ANIRA_ERROR_ENGINE);
    for (size_t n = 8; n < output.size(); ++n) {
        ASSERT_EQ(output[n], k_guard) << "written at " << n;
    }
}

/// A context of the default config for as long as it lives: a core, whose real-time log queue a
/// failing call's record goes through (an engine test holds no handler). Made through the C
/// entries: an engine test's translation unit may include a runtime's headers beside this one,
/// and anira.hpp's anira::Tensor would meet LibTorch's forward-declared at::Tensor there
/// (clang-tidy's bugprone-forward-declaration-namespace).
struct ScopedContext {
    ScopedContext() {
        anira_error error = ANIRA_ERROR_INIT;
        anira_context_config* config = nullptr;
        EXPECT_EQ(anira_context_config_create(&config, &error), ANIRA_OK) << error.message;
        EXPECT_EQ(anira_context_create(config, &m_context, &error), ANIRA_OK) << error.message;
        anira_context_config_destroy(config);
    }
    ~ScopedContext() { anira_context_destroy(m_context); }
    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;
    ScopedContext(ScopedContext&&) = delete;
    ScopedContext& operator=(ScopedContext&&) = delete;

    anira_context* m_context = nullptr;
};

/// The zero-position model's record on `engine` from `bytes` (data_dependent_models.h): input
/// "data" float32 [16], output "indices" int64 [1, ANIRA_DATA_DEPENDENT], the positions of the
/// input's zero elements (D4).
inline anira::engine::Model zero_positions_record(anira_engine engine,
                                                  const unsigned char* bytes,
                                                  size_t size) {
    anira::engine::Model model = model_record(engine, "", {{16}}, {{1, 1}});
    model.m_inputs[0].m_name = "data";
    model.m_outputs[0].m_name = "indices";
    model.m_outputs[0].m_dtype = ANIRA_DTYPE_I64;
    model.m_outputs[0].m_dims = {1, ANIRA_DATA_DEPENDENT};
    model.m_outputs[0].m_num_elements = 0;
    // The bytes are static (data_dependent_models.h): the record points at them.
    model.m_path.clear();
    model.m_bytes = bytes;
    model.m_num_bytes = size;
    return model;
}

/// One call of the zero-position model on `session`: the input 0.5 but 0 at `zeros` (and
/// `first` at element 0 where it is not a zero position), the output's destination
/// `output` int64 [1, k_capacity] filled with `k_guard` first, a guard past it. Returns the
/// call's status; `extent` takes the descriptor's extent on the data-dependent axis afterwards.
struct ZeroPositionsCall {
    static constexpr int64_t k_capacity = 8;
    static constexpr int64_t k_guard = -7;
    std::array<int64_t, k_capacity + 4> output{};
    int64_t extent = 0;

    anira_status operator()(const OwnExecutorSession& session,
                            const std::vector<int64_t>& zeros,
                            float first = 0.5F) {
        std::array<float, 16> input{};
        input.fill(0.5F);
        input[0] = first;
        for (const int64_t position : zeros) { input[static_cast<size_t>(position)] = 0.0F; }
        output.fill(k_guard);
        const std::array<int64_t, 1> input_dims{16};
        const std::array<int64_t, 2> output_dims{1, k_capacity};
        std::vector<anira_tensor> inputs(1);
        std::vector<anira_tensor> outputs(1);
        anira_tensor_init_host(&inputs[0], input.data(), ANIRA_DTYPE_F32, 1, input_dims.data());
        anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_I64, 2, output_dims.data());
        const anira_status status = session.run(inputs, outputs);
        extent = outputs[0].shape[1];
        return status;
    }

    /// Whether the destination holds `front` at its front and the guard everywhere else.
    void expect_front(const std::vector<int64_t>& front) const {
        for (size_t n = 0; n < output.size(); ++n) {
            EXPECT_EQ(output[n], n < front.size() ? front[n] : k_guard) << "element " << n;
        }
    }
};

/// The zero-position model through `engine` (from `bytes`). Its load warms up on a zero input,
/// whose 16 positions the warm-up drops (its scratch has a capacity of 1). Its output's
/// destination has a capacity of 8 (int64 [1, 8], a guard past it): an input with 4 zeros fills
/// the front 4 with their positions, leaves the rest untouched, writes 4 into the descriptor's
/// extent and counts one copy out; one without a zero writes 0 there and nothing else; 8 fill
/// the capacity; 9 fail with ANIRA_ERROR_CAPACITY, nothing copied, the descriptor's extent the 9 it
/// needs, and the record the failing call logs names the extent it needs. The plan row says the
/// adapter copies (COPY, ANIRA_MOVER_ANIRA, the reason naming the model's decision).
inline void expect_a_data_dependent_output_fills_the_front_of_its_capacity(
    anira_engine engine,
    const unsigned char* bytes,
    size_t size) {
    // A context: the core's real-time log queue, which the failing call's record goes through.
    const ScopedContext context;
    RecordCollector collector;
    const OwnExecutorSession session(zero_positions_record(engine, bytes, size));
    ASSERT_NE(session.own(), nullptr);
    const anira::engine::Loaded::SlotEdge edge = session.loaded()->slot_edge(false, 0);
    EXPECT_EQ(edge.m_class, ANIRA_EDGE_COPY);
    EXPECT_NE(edge.m_moved_by & static_cast<uint32_t>(ANIRA_MOVER_ANIRA), 0U);
    ASSERT_NE(edge.m_reason, nullptr);
    EXPECT_NE(std::string(edge.m_reason).find("the model decides"), std::string::npos)
        << edge.m_reason;

    ZeroPositionsCall call;
    uint64_t copies = session.own()->copies_out();
    EXPECT_EQ(call(session, {1, 4, 9, 15}), ANIRA_OK);
    EXPECT_EQ(call.extent, 4);
    EXPECT_EQ(session.own()->copies_out() - copies, 1U);
    call.expect_front({1, 4, 9, 15});

    EXPECT_EQ(call(session, {}), ANIRA_OK) << "no zero: an empty result";
    EXPECT_EQ(call.extent, 0);
    call.expect_front({});

    EXPECT_EQ(call(session, {0, 1, 2, 3, 4, 5, 6, 7}), ANIRA_OK);
    EXPECT_EQ(call.extent, ZeroPositionsCall::k_capacity);
    call.expect_front({0, 1, 2, 3, 4, 5, 6, 7});

    copies = session.own()->copies_out();
    EXPECT_EQ(call(session, {0, 1, 2, 3, 4, 5, 6, 7, 8}), ANIRA_ERROR_CAPACITY);
    EXPECT_EQ(call.extent, ZeroPositionsCall::k_capacity + 1)
        << "the descriptor carries the extent the model needs";
    EXPECT_EQ(session.own()->copies_out(), copies) << "nothing copied";
    call.expect_front({});
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(collector.wait_for("past the destination's capacity of 8 (it needs 9)"));
#endif
}

/// A record of the double variant on `engine` whose output is data-dependent on its Time axis
/// (ANIRA_DATA_DEPENDENT, D4) is refused at load: ANIRA_ERROR_NOT_SUPPORTED naming `word` (the
/// engine's), the output's slot and the marker.
inline void expect_a_data_dependent_output_is_refused_at_load(anira_engine engine,
                                                              const char* extension,
                                                              const char* word) {
    anira::engine::Model model =
        variant_gain_double_record(engine, extension, k_call_max, k_call_max);
    model.m_outputs[0].m_dims[2] = ANIRA_DATA_DEPENDENT;
    model.m_outputs[0].m_num_elements = 0;
    model.m_outputs[0].m_time.reset();
    try {
        const OwnExecutorSession session(model);
        ADD_FAILURE() << word << ": a data-dependent output loaded";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_NOT_SUPPORTED) << message;
        EXPECT_NE(message.find(std::string(word) + ": output slot 0"), std::string::npos)
            << message;
        EXPECT_NE(message.find("data-dependent (ANIRA_DATA_DEPENDENT)"), std::string::npos)
            << message;
    }
}

}  // namespace anira_test

#endif  // ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H
