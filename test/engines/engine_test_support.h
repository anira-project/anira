#ifndef ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H
#define ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H

// Shared helpers for the tests that drive a built-in adapter directly through the engine
// room's interface (no Context, no threads): the record of a model as a session's prepare
// hands it over, the buffers of a chunk, the descriptors over them and the context of one
// call an adapter's run takes, checking the buffers, reading a model file into memory for
// the "model as bytes" paths, and the check of a session's own executor beside the shared
// slots that every built-in engine of the build runs.

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "gtest/gtest.h"
#include "utils/Logger.h"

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
/// anira_prepare_info.own_executors 1 asks of a stateless handler's engine). `model` is the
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

}  // namespace anira_test

#endif  // ANIRA_TEST_ENGINES_ENGINE_TEST_SUPPORT_H
