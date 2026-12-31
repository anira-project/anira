// The C++20 face of the configuration ABI (anira/anira.hpp): the RAII handles, the
// builders and the aggregates, each a thin wrapper over one C entry of anira/abi/config.h;
// the custom processor (anira::Processor) and the custom engine (anira::Engine) as classes, run end
// to end through a C-created handler. What lands in the C handles is read through
// src/capi/handles.h, as test_Handles does.

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <ios>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "../support/log_record_collector.h"
#include "capi/ext_registry.h"
#include "capi/handles.h"
#include "dlpack_producer.h"
#include "fixtures.h"
#include "handler_support.h"
#include "memory_support.h"
#include "platform/memory_probe.h"
#include "scheduler/HardStream.h"
#include "scheduler/SessionElement.h"
#include "utils/RingBuffer.h"

namespace {

using anira::ContextConfig;
using anira::ContractHandle;
using anira::JobOptionsHandle;
using anira::ModelConfig;
using anira::SyncToken;
using anira::Tensor;
using anira::TensorSpec;

/// What a body threw: the status and the text of the anira::Error, or m_thrown == false.
struct Thrown {
    bool m_thrown = false;
    anira_status m_status = ANIRA_OK;
    std::string m_what;
};

template <class Body>
Thrown thrown_by(Body&& body) {
    try {
        body();
    } catch (const anira::Error& error) {
        return Thrown{.m_thrown = true, .m_status = error.status, .m_what = error.what()};
    }
    return Thrown{};
}

/// A streamed float32 spec with [batch 1, channel 1, time <time>] axes and a fixed window.
TensorSpec streamed(std::string_view name, int64_t time = 512) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 1).axis(2, ANIRA_AXIS_TIME, time);
    spec.window(time, time, 0);
    return spec;
}

/// The two-entry, three-tensor model the builder tests share.
ModelConfig build_model() {
    ModelConfig model;
    const uint32_t torch = model.add_model_path(ANIRA_ENGINE_LIBTORCH, "model.pt");
    model.model_ext(torch, anira::ext::Entry{"decode"});
    const uint32_t tflite = model.add_model_path(ANIRA_ENGINE_TFLITE, "model.tflite");
    model.tensor_name(tflite, "audio_in", "args_0");
    model.tensor_layout(tflite, "audio_in", std::array{0u, 2u, 1u});
    model.input(streamed("audio_in"));
    model.input(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC).axis(0, ANIRA_AXIS_ANY, 1));
    model.output(streamed("audio_out").latency(8));
    model.default_engine(ANIRA_ENGINE_LIBTORCH)
        .state(ANIRA_MODEL_STATEFUL)
        .max_instances(2)
        .anchor("audio_out");
    return model;
}

/// Moves a handle twice, by construction and by assignment over a live handle: the native
/// pointer travels, the sources are emptied.
template <class Handle>
void expect_move_semantics(Handle first, Handle second) {
    static_assert(!std::is_copy_constructible_v<Handle>);
    static_assert(!std::is_copy_assignable_v<Handle>);
    static_assert(std::is_nothrow_move_constructible_v<Handle>);
    static_assert(std::is_nothrow_move_assignable_v<Handle>);
    const auto* native = first.native();
    ASSERT_NE(native, nullptr);
    ASSERT_NE(second.native(), nullptr);
    Handle moved(std::move(first));
    EXPECT_EQ(moved.native(), native) << "the destination owns the handle";
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) under test
    EXPECT_EQ(first.native(), nullptr) << "the source is empty";
    second = std::move(moved);  // the handle second held is destroyed here
    EXPECT_EQ(second.native(), native) << "move-assignment adopts the handle";
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) under test
    EXPECT_EQ(moved.native(), nullptr);
}

/// A directory under <temp>/anira-hpp-test/<name>, removed on destruction. One per test, so
/// the tests stay independent under ctest -j.
struct ScratchDir {
    explicit ScratchDir(const char* name)
        : m_dir(std::filesystem::temp_directory_path() / "anira-hpp-test" / name) {
        std::filesystem::create_directories(m_dir);
    }
    ~ScratchDir() {
        std::error_code ignored;
        std::filesystem::remove_all(m_dir, ignored);
    }
    ScratchDir(const ScratchDir&) = delete;
    ScratchDir& operator=(const ScratchDir&) = delete;

    std::filesystem::path write(const char* name, std::string_view text) const {
        const std::filesystem::path file = m_dir / name;
        std::ofstream out(file, std::ios::binary);
        out << text;
        return file;
    }

    std::filesystem::path m_dir;
};

}  // namespace

// ---- RAII and move ---------------------------------------------------------------------------

TEST(AbiCxx, HandlesAreMoveOnlyAndMoveTheNativePointer) {
    expect_move_semantics(TensorSpec("a", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED),
                          TensorSpec("b", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC));
    expect_move_semantics(ModelConfig(), ModelConfig());
    expect_move_semantics(ContextConfig(), ContextConfig());
    expect_move_semantics(ContractHandle(anira::Hard{.budget = anira::Budget::measured()}),
                          ContractHandle(anira::Async{}));
    expect_move_semantics(JobOptionsHandle(), JobOptionsHandle());
}

TEST(AbiCxx, MoveCarriesTheUpgradedFlagAndTheHandleContents) {
    ModelConfig source = ModelConfig::from_json(anira_test::k_simple_gain_v2);
    ASSERT_TRUE(source.upgraded());
    const ModelConfig moved(std::move(source));
    EXPECT_TRUE(moved.upgraded());
    EXPECT_EQ(moved.model_count(), 5u);
    ContextConfig target;
    target = ContextConfig::from_json(anira_test::k_rave_v2);
    EXPECT_TRUE(target.upgraded());
    EXPECT_EQ(target.native()->m_realtime_threads, 2u);
    ContractHandle contract = ContractHandle::from_json(anira_test::k_simple_gain_v2);
    EXPECT_TRUE(contract.upgraded());
    contract = ContractHandle(anira::Async{});
    EXPECT_FALSE(contract.upgraded()) << "assignment takes the source's flag";
    EXPECT_EQ(contract.kind(), ANIRA_CONTRACT_ASYNC);
}

TEST(AbiCxx, ReleaseHandsTheContractOutAndEmptiesTheHandle) {
    ContractHandle handle(anira::Hard{.host_block_min = 64,
                                      .host_block_max = 64,
                                      .host_rate = 48000.0,
                                      .budget = anira::Budget::measured()});
    anira_contract* raw = handle.release();
    ASSERT_NE(raw, nullptr);
    EXPECT_EQ(handle.native(), nullptr);
    EXPECT_EQ(anira_contract_get_kind(raw), ANIRA_CONTRACT_HARD);
    const ContractHandle adopted(raw);
    EXPECT_EQ(adopted.native(), raw) << "the adopting constructor takes ownership back";
}

// ---- error mapping ---------------------------------------------------------------------------

TEST(AbiCxx, SetterFailuresThrowErrorNamingTheEntry) {
    TensorSpec spec("x", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    const Thrown axis = thrown_by([&] { spec.axis(ANIRA_MAX_RANK, ANIRA_AXIS_TIME, 1); });
    EXPECT_TRUE(axis.m_thrown);
    EXPECT_EQ(axis.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(axis.m_what.find("anira_tensor_spec_set_axis"), std::string::npos) << axis.m_what;
    EXPECT_NE(axis.m_what.find(anira_status_string(ANIRA_ERROR_INVALID_ARGUMENT)),
              std::string::npos)
        << axis.m_what;
    EXPECT_EQ(spec.native()->m_ndim, 0u) << "a rejected call leaves the spec as it was";

    const Thrown ratio = thrown_by([&] { spec.time_ratio(1, 0); });
    EXPECT_TRUE(ratio.m_thrown);
    EXPECT_EQ(ratio.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(ratio.m_what.find("anira_tensor_spec_set_time_ratio"), std::string::npos)
        << ratio.m_what;
    EXPECT_THROW(spec.latency(-1), std::runtime_error) << "an Error is a runtime_error";
    EXPECT_NO_THROW(spec.time_ratio(0, 0)) << "(0, 0) = derive";
}

TEST(AbiCxx, LoaderFailuresCarryTheParsersMessage) {
    const Thrown malformed = thrown_by([] { ModelConfig::from_json("{not json"); });
    EXPECT_TRUE(malformed.m_thrown);
    EXPECT_EQ(malformed.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(malformed.m_what.find("malformed"), std::string::npos) << malformed.m_what;

    const Thrown key_path = thrown_by(
        [] { ModelConfig::from_json(R"({"models": [{"engine": "foo", "path": "x"}]})"); });
    EXPECT_EQ(key_path.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(key_path.m_what.find("models[0].engine"), std::string::npos) << key_path.m_what;

    const Thrown context =
        thrown_by([] { ContextConfig::from_json(R"({"realtime_idle_wait": "nap"})"); });
    EXPECT_EQ(context.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(context.m_what.find("realtime_idle_wait"), std::string::npos) << context.m_what;

    const Thrown contract =
        thrown_by([] { ContractHandle::from_json(R"({"hard": {}, "async": {}})"); });
    EXPECT_EQ(contract.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(contract.m_what.find("exactly one root"), std::string::npos) << contract.m_what;
}

TEST(AbiCxx, ModelPathDistinguishesABytesEntryFromABadIndex) {
    ModelConfig model;
    const std::array<std::byte, 4> blob{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
    const uint32_t bytes_index = model.add_model_bytes(ANIRA_ENGINE_LIBTORCH, blob);
    const uint32_t path_index = model.add_model_path(ANIRA_ENGINE_ONNXRUNTIME, "model.onnx");
    EXPECT_EQ(bytes_index, 0u);
    EXPECT_EQ(path_index, 1u);
    EXPECT_EQ(model.model_path(path_index), "model.onnx");
    EXPECT_EQ(model.model_bytes(bytes_index).size(), blob.size());
    EXPECT_NE(model.model_bytes(bytes_index).data(), blob.data()) << "COPY holds its own bytes";

    const Thrown bytes = thrown_by([&] { static_cast<void>(model.model_path(bytes_index)); });
    EXPECT_TRUE(bytes.m_thrown);
    EXPECT_EQ(bytes.m_status, ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(bytes.m_what.find("anira_model_config_model_path"), std::string::npos)
        << bytes.m_what;
    const Thrown range = thrown_by([&] { static_cast<void>(model.model_path(999)); });
    EXPECT_TRUE(range.m_thrown);
    EXPECT_EQ(range.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    const Thrown path_bytes = thrown_by([&] { static_cast<void>(model.model_bytes(path_index)); });
    EXPECT_EQ(path_bytes.m_status, ANIRA_ERROR_INVALID_STATE) << "the mirror image";
    EXPECT_NE(path_bytes.m_what.find("anira_model_config_model_bytes"), std::string::npos)
        << path_bytes.m_what;
}

// ---- builders and JSON -----------------------------------------------------------------------

TEST(AbiCxx, BuildersLandInTheHandle) {
    const ModelConfig model = build_model();
    const anira_model_config& cfg = *model.native();
    ASSERT_EQ(cfg.m_models.size(), 2u);
    EXPECT_EQ(cfg.m_models[0].m_engine, ANIRA_ENGINE_LIBTORCH);
    const auto* entry = cfg.m_models[0].m_ext.payload<anira::capi::EntryPayload>("entry");
    ASSERT_NE(entry, nullptr) << "model_ext deep-copied the entry record";
    EXPECT_EQ(entry->m_name, "decode");
    EXPECT_EQ(cfg.m_models[1].m_engine, ANIRA_ENGINE_TFLITE);
    ASSERT_EQ(cfg.m_models[1].m_tensors.count("audio_in"), 1u);
    EXPECT_EQ(cfg.m_models[1].m_tensors.at("audio_in").m_name, "args_0");
    EXPECT_EQ(cfg.m_models[1].m_tensors.at("audio_in").m_layout, (std::vector<uint32_t>{0, 2, 1}));
    ASSERT_EQ(cfg.m_inputs.size(), 2u);
    EXPECT_EQ(cfg.m_inputs[0].m_name, "audio_in");
    EXPECT_EQ(cfg.m_inputs[0].m_ndim, 3u);
    EXPECT_EQ(cfg.m_inputs[0].m_axes[2].m_tag, ANIRA_AXIS_TIME);
    EXPECT_EQ(cfg.m_inputs[0].m_axes[2].m_extent, 512);
    EXPECT_EQ(cfg.m_inputs[0].m_window_min, 512);
    EXPECT_EQ(cfg.m_inputs[0].m_window_max, 512);
    EXPECT_EQ(cfg.m_inputs[1].m_role, ANIRA_ROLE_STATIC);
    ASSERT_EQ(cfg.m_outputs.size(), 1u);
    EXPECT_EQ(cfg.m_outputs[0].m_latency, 8);
    EXPECT_EQ(cfg.m_default_engine, ANIRA_ENGINE_LIBTORCH);
    EXPECT_EQ(cfg.m_state, ANIRA_MODEL_STATEFUL);
    EXPECT_EQ(cfg.m_max_instances, 2u);
    EXPECT_EQ(cfg.m_anchor, "audio_out");
    EXPECT_EQ(model.model_count(), 2u);
    EXPECT_EQ(model.model_engine(0).kind, ANIRA_ENGINE_LIBTORCH);
    EXPECT_TRUE(model.model_engine(0).id.empty()) << "a built-in engine has no id";
    EXPECT_EQ(model.model_path(1), "model.tflite");
}

TEST(AbiCxx, BuildersRoundTripThroughToJsonByteStably) {
    const ModelConfig model = build_model();
    const std::string text = model.to_json();
    constexpr std::array<std::string_view, 11> k_fragments = {
        R"("entry": {)",
        R"("name": "decode")",
        R"("tensors": {)",
        R"("audio_in": {)",
        R"("name": "args_0")",
        R"("layout": [)",
        R"("anchor": "audio_out")",
        R"("max_instances": 2)",
        R"("state": "stateful")",
        R"("default_engine": "libtorch")",
        R"("latency": 8)",
    };
    for (const std::string_view fragment : k_fragments) {
        EXPECT_NE(text.find(fragment), std::string::npos) << fragment << " missing in:\n" << text;
    }
    EXPECT_EQ(text.find("\"tensors\""), text.rfind("\"tensors\""))
        << "only the tflite entry carries a tensor record";
    const ModelConfig again = ModelConfig::from_json(text);
    EXPECT_FALSE(again.upgraded());
    EXPECT_EQ(again.to_json(), text) << "a written file reads back to the same text";
    EXPECT_EQ(again.model_count(), 2u);
    EXPECT_EQ(again.model_path(0), "model.pt") << "no base_dir: paths stay as written";
    EXPECT_EQ(again.native()->m_models[1].m_tensors.at("audio_in").m_layout,
              (std::vector<uint32_t>{0, 2, 1}));
}

TEST(AbiCxx, ToJsonGrowsPastTheErrorMessageCapacity) {
    ModelConfig model;
    model.add_model_path(ANIRA_ENGINE_ONNXRUNTIME, "m.onnx");
    constexpr int k_inputs = 24;
    for (int i = 0; i < k_inputs; ++i) { model.input(streamed("input_" + std::to_string(i))); }
    const std::string text = model.to_json();
    EXPECT_GT(text.size(), 4096u) << "well past ANIRA_ERROR_MESSAGE_CAPACITY (512)";
    EXPECT_EQ(text.find('\0'), std::string::npos) << "the NUL is not part of the text";
    EXPECT_EQ(text.back(), '}');
    const ModelConfig again = ModelConfig::from_json(text);
    EXPECT_EQ(again.native()->m_inputs.size(), static_cast<size_t>(k_inputs));
    EXPECT_EQ(again.to_json(), text);
}

// ---- the 2.x upgrade -------------------------------------------------------------------------

TEST(AbiCxx, TheVersionTwoUpgradeHoldsBackTheLegacyContractOnce) {
    ModelConfig gain = ModelConfig::from_json(anira_test::k_simple_gain_v2);
    EXPECT_TRUE(gain.upgraded());
    EXPECT_EQ(gain.model_count(), 5u);
    EXPECT_EQ(gain.model_engine(0).kind, ANIRA_ENGINE_LIBTORCH);
    EXPECT_EQ(gain.model_engine(4).kind, ANIRA_ENGINE_EXECUTORCH);
    std::optional<ContractHandle> legacy = gain.take_legacy_contract();
    ASSERT_TRUE(legacy.has_value());
    // The handle, or an empty one; has_value() was asserted above.
    const ContractHandle contract = std::move(legacy).value_or(ContractHandle{nullptr});
    ASSERT_NE(contract.native(), nullptr);
    EXPECT_EQ(contract.kind(), ANIRA_CONTRACT_HARD);
    EXPECT_TRUE(contract.upgraded()) << "the product of a 2.x document, like from_json of one";
    EXPECT_TRUE(contract.native()->m_legacy);
    const anira::capi::HardContract* hard = contract.native()->hard();
    ASSERT_NE(hard, nullptr);
    EXPECT_EQ(hard->m_budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_DOUBLE_EQ(hard->m_budget_ms, 5.0);
    EXPECT_EQ(hard->m_warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(hard->m_warmup_iterations, 1u);
    EXPECT_FALSE(gain.take_legacy_contract().has_value()) << "a second take yields nothing";
}

TEST(AbiCxx, AVersionThreeDocumentIsNotUpgradedAndCarriesNoLegacyContract) {
    ModelConfig model = ModelConfig::from_json(anira_test::k_model_v3, "/base");
    EXPECT_FALSE(model.upgraded());
    EXPECT_EQ(model.model_count(), 3u);
    EXPECT_EQ(model.model_path(0), "/base/model.onnx") << "relative paths resolve against base_dir";
    EXPECT_EQ(model.model_path(2), "/abs/model.mlpackage") << "absolute paths stay";
    EXPECT_EQ(model.model_engine(2).id, "de.tu-berlin.coreml");
    EXPECT_FALSE(model.take_legacy_contract().has_value());
}

// ---- contracts -------------------------------------------------------------------------------

TEST(AbiCxx, ContractHandleMintsAHardAggregate) {
    const anira::Hard hard{
        .host_block_min = 256,
        .host_block_max = 512,
        .host_rate = 44100.0,
        .budget = std::chrono::milliseconds{42} + std::chrono::microseconds{660},
        .warmup = ANIRA_WARMUP_FIXED,
        .warmup_iterations = 3,
        .on_miss = ANIRA_MISS_ZEROS,
        .driver_ratio = 0.25,
        .ring_dtypes = {{"audio_in", ANIRA_DTYPE_I16}},
        .latencies = {{"audio_out", 1024}},
        .edge_cost = ANIRA_EDGE_ZERO_COPY,
    };
    ContractHandle handle(hard);
    EXPECT_EQ(handle.kind(), ANIRA_CONTRACT_HARD);
    EXPECT_FALSE(handle.upgraded());
    const anira::Hard minted = handle.hard();
    EXPECT_EQ(minted.host_block_min, 256u);
    EXPECT_EQ(minted.host_block_max, 512u);
    EXPECT_DOUBLE_EQ(minted.host_rate, 44100.0);
    EXPECT_EQ(minted.budget.kind(), ANIRA_BUDGET_EXPLICIT);
    EXPECT_EQ(minted.budget.value(), std::chrono::microseconds{42660}) << "42 ms 660 us";
    EXPECT_EQ(minted.warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(minted.warmup_iterations, 3u);
    EXPECT_EQ(minted.on_miss, ANIRA_MISS_ZEROS);
    EXPECT_DOUBLE_EQ(minted.driver_ratio, 0.25);
    EXPECT_EQ(minted.ring_dtypes, hard.ring_dtypes);
    EXPECT_EQ(minted.latencies, hard.latencies);
    EXPECT_EQ(minted.edge_cost, ANIRA_EDGE_ZERO_COPY);

    handle.hard_host_blocks(1, 512, 48000.0);
    const anira::Hard patched = handle.hard();
    EXPECT_EQ(patched.host_block_min, 1u);
    EXPECT_EQ(patched.host_block_max, 512u);
    EXPECT_DOUBLE_EQ(patched.host_rate, 48000.0);
    EXPECT_EQ(patched.budget.value(), std::chrono::microseconds{42660})
        << "the host-block patch leaves the rest";
    EXPECT_EQ(patched.ring_dtypes, hard.ring_dtypes);

    const anira::Hard plain{};
    EXPECT_EQ(plain.budget.kind(), ANIRA_BUDGET_MEASURED) << "the C contract's default";
    EXPECT_EQ(plain.budget, anira::Budget::measured());
    EXPECT_EQ(anira::Budget{}.value(), std::chrono::nanoseconds{});
    const ContractHandle defaults{plain};
    const anira::Hard zero = defaults.hard();
    EXPECT_EQ(zero.budget.kind(), ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(zero.warmup, ANIRA_WARMUP_UNTIL_STABLE);
    EXPECT_EQ(zero.on_miss, ANIRA_MISS_BYPASS);
    EXPECT_DOUBLE_EQ(zero.driver_ratio, ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_TRUE(zero.ring_dtypes.empty());
    EXPECT_TRUE(zero.latencies.empty());
    EXPECT_FALSE(zero.edge_cost.has_value()) << "no limit, the C ANIRA_EDGE_UNKNOWN";

    // The state of a variant switch: fresh by default, kept by the aggregate's field or the
    // handle's setter, read back by hard().
    EXPECT_EQ(plain.variant_state, ANIRA_VARIANT_STATE_FRESH);
    EXPECT_EQ(zero.variant_state, ANIRA_VARIANT_STATE_FRESH);
    EXPECT_EQ(minted.variant_state, ANIRA_VARIANT_STATE_FRESH);
    anira::Hard keeping{};
    keeping.variant_state = ANIRA_VARIANT_STATE_KEEP;
    ContractHandle kept(keeping);
    EXPECT_EQ(kept.hard().variant_state, ANIRA_VARIANT_STATE_KEEP);
    EXPECT_EQ(kept.native()->hard()->m_variant_state, ANIRA_VARIANT_STATE_KEEP);
    EXPECT_EQ(&kept.hard_variant_state(ANIRA_VARIANT_STATE_FRESH), &kept) << "the setter chains";
    EXPECT_EQ(kept.hard().variant_state, ANIRA_VARIANT_STATE_FRESH);
    const Thrown out_of_range = thrown_by([&] {
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
        kept.hard_variant_state(static_cast<anira_variant_state>(2));
    });
    EXPECT_TRUE(out_of_range.m_thrown);
    EXPECT_EQ(out_of_range.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    const ContractHandle from_file =
        ContractHandle::from_json(R"({"hard": {"budget": {"ms": 5}, "variant_state": "keep"}})");
    EXPECT_EQ(from_file.hard().variant_state, ANIRA_VARIANT_STATE_KEEP);
}

// The quantum of the range: 0 (none) on the aggregate and read back so; the aggregate's field, the
// four-argument hard_host_blocks and hard_host_block_quantum set it, and hard() reads it back as
// stored, a quantum wider than the range included; one that is not finite or below 0 throws
// INVALID_ARGUMENT and leaves the stored one.
TEST(AbiCxx, TheHostBlockQuantumRoundTrips) {
    const double sample = 1.0 / 2048.0;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(anira::Hard{}.host_block_quantum, 0.0);
    EXPECT_EQ(ContractHandle(anira::Hard{}).hard().host_block_quantum, 0.0) << "none declared";
    const anira::Hard control{.host_block_min = sample,
                              .host_block_max = 512 * sample,
                              .host_block_quantum = sample,
                              .host_rate = 48000.0 / 2048.0};
    ContractHandle handle(control);
    EXPECT_EQ(handle.hard().host_block_quantum, sample);
    EXPECT_EQ(&handle.hard_host_blocks(64 * sample, 256 * sample, 48000.0 / 2048.0, 2 * sample),
              &handle)
        << "the four-argument form chains";
    const anira::Hard patched = handle.hard();
    EXPECT_EQ(patched.host_block_min, 64 * sample);
    EXPECT_EQ(patched.host_block_max, 256 * sample);
    EXPECT_EQ(patched.host_block_quantum, 2 * sample);
    const Thrown negative = thrown_by([&] { handle.hard_host_block_quantum(-0.5); });
    EXPECT_TRUE(negative.m_thrown);
    EXPECT_EQ(negative.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(handle.hard().host_block_quantum, 2 * sample)
        << "the refused quantum left the stored one";
    EXPECT_EQ(handle.hard_host_block_quantum(0.5).hard().host_block_quantum, 0.5)
        << "above the largest block: its two ends";
    // The four-argument form is atomic: a refused quantum leaves the blocks and the quantum as
    // they were, as a refused patch of the blocks does.
    const Thrown nan_patch = thrown_by([&] { handle.hard_host_blocks(1, 2, 44100.0, nan); });
    EXPECT_TRUE(nan_patch.m_thrown);
    EXPECT_EQ(nan_patch.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    const anira::Hard kept = handle.hard();
    EXPECT_EQ(kept.host_block_min, 64 * sample);
    EXPECT_EQ(kept.host_block_max, 256 * sample);
    EXPECT_EQ(kept.host_rate, 48000.0 / 2048.0);
    EXPECT_EQ(kept.host_block_quantum, 0.5);
    const Thrown bad_blocks = thrown_by([&] { handle.hard_host_blocks(2, 1, 44100.0, 0.25); });
    EXPECT_EQ(bad_blocks.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(handle.hard().host_block_min, 64 * sample) << "refused blocks change nothing";
    EXPECT_EQ(handle.hard().host_block_quantum, 0.5);
    EXPECT_EQ(handle.hard_host_block_quantum(0.0).hard().host_block_quantum, 0.0) << "none again";
    const Thrown minted_negative = thrown_by([&] {
        const ContractHandle refused(anira::Hard{.host_block_min = 1,
                                                 .host_block_max = 2,
                                                 .host_block_quantum = -4,
                                                 .host_rate = 48000});
    });
    EXPECT_TRUE(minted_negative.m_thrown);
    EXPECT_EQ(minted_negative.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ContractHandle(anira::Hard{.host_block_min = 1,
                                         .host_block_max = 2,
                                         .host_block_quantum = 4,
                                         .host_rate = 48000})
                  .hard()
                  .host_block_quantum,
              4.0)
        << "a quantum wider than the minted range";
    EXPECT_EQ(ContractHandle::from_json(R"({"hard": {"host_block_quantum": 0.25}})")
                  .hard()
                  .host_block_quantum,
              0.25);
}

// The edge cost of anira.hpp is an optional: std::nullopt, the aggregates' default, is no limit
// (ANIRA_EDGE_UNKNOWN to the C entries, every edge admitted), a class of the scale a limit. A
// limit round-trips through the handle and reads back; ContractHandle::edge_cost(std::nullopt)
// restores no limit, as the C setter's ANIRA_EDGE_UNKNOWN does, and reads back std::nullopt.
TEST(AbiCxx, TheEdgeCostIsALimitOrNone) {
    const anira::Hard none{.budget = anira::Budget::measured()};
    EXPECT_FALSE(none.edge_cost.has_value());
    ContractHandle handle{none};
    EXPECT_EQ(anira_contract_edge_cost(handle.native()), ANIRA_EDGE_UNKNOWN);
    EXPECT_FALSE(handle.hard().edge_cost.has_value());
    for (const anira_edge_class limit : {ANIRA_EDGE_ZERO_COPY,
                                         ANIRA_EDGE_COPY,
                                         ANIRA_EDGE_UNIFIED_TRANSFER,
                                         ANIRA_EDGE_DEDICATED_TRANSFER}) {
        SCOPED_TRACE(limit);
        handle.edge_cost(limit);
        EXPECT_EQ(anira_contract_edge_cost(handle.native()), limit);
        EXPECT_EQ(handle.hard().edge_cost, std::optional<anira_edge_class>(limit));
    }
    handle.edge_cost(std::nullopt);
    EXPECT_EQ(anira_contract_edge_cost(handle.native()), ANIRA_EDGE_UNKNOWN);
    EXPECT_FALSE(handle.hard().edge_cost.has_value());
    ASSERT_EQ(anira_contract_set_edge_cost(handle.native(), ANIRA_EDGE_COPY), ANIRA_OK);
    ASSERT_EQ(anira_contract_set_edge_cost(handle.native(), ANIRA_EDGE_UNKNOWN), ANIRA_OK);
    EXPECT_FALSE(handle.hard().edge_cost.has_value()) << "ANIRA_EDGE_UNKNOWN is no limit";
    const ContractHandle limited{
        anira::Hard{.budget = anira::Budget::measured(), .edge_cost = ANIRA_EDGE_UNIFIED_TRANSFER}};
    EXPECT_EQ(anira_contract_edge_cost(limited.native()), ANIRA_EDGE_UNIFIED_TRANSFER);
    const ContractHandle async_none{anira::Async{}};
    EXPECT_EQ(anira_contract_edge_cost(async_none.native()), ANIRA_EDGE_UNKNOWN);
}

TEST(AbiCxx, ContractHandleMintsAnAsyncAggregate) {
    const anira::Async with_deadline{
        .deadline = std::chrono::milliseconds{5},
        .on_late = ANIRA_LATE_DROP,
        .parallel = 2,
        .max_tickets = 4,
        .edge_cost = ANIRA_EDGE_ZERO_COPY,
    };
    const ContractHandle handle(with_deadline);
    EXPECT_EQ(handle.kind(), ANIRA_CONTRACT_ASYNC);
    const anira::capi::AsyncContract* fields = handle.native()->asynchronous();
    ASSERT_NE(fields, nullptr);
    EXPECT_DOUBLE_EQ(fields->m_deadline_ms, 5.0);
    EXPECT_EQ(fields->m_on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(fields->m_parallel, 2u);
    EXPECT_EQ(fields->m_max_tickets, 4u);
    EXPECT_EQ(handle.native()->m_edge_cost, ANIRA_EDGE_ZERO_COPY);

    const ContractHandle offline{anira::Async{}};
    EXPECT_EQ(offline.kind(), ANIRA_CONTRACT_ASYNC);
    const anira::capi::AsyncContract* none = offline.native()->asynchronous();
    ASSERT_NE(none, nullptr);
    EXPECT_DOUBLE_EQ(none->m_deadline_ms, -1.0) << "no deadline: the offline posture";
    EXPECT_EQ(none->m_on_late, ANIRA_LATE_FINISH);
    EXPECT_EQ(none->m_parallel, 0u) << "auto";
    EXPECT_EQ(none->m_max_tickets, 0u) << "auto";

    const ContractHandle variant{
        anira::Contract{anira::Async{.deadline = std::chrono::microseconds{33300}}}};
    EXPECT_EQ(variant.kind(), ANIRA_CONTRACT_ASYNC);
    ASSERT_NE(variant.native()->asynchronous(), nullptr);
    EXPECT_DOUBLE_EQ(variant.native()->asynchronous()->m_deadline_ms, 33.3);

    const Thrown wrong =
        thrown_by([&] { ContractHandle(anira::Async{}).hard_host_blocks(1, 1, 1.0); });
    EXPECT_TRUE(wrong.m_thrown);
    EXPECT_EQ(wrong.m_status, ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_NE(wrong.m_what.find("anira_contract_hard_set_host_blocks"), std::string::npos)
        << wrong.m_what;
}

TEST(AbiCxx, ContractHandleFromJsonReportsAnUpgrade) {
    const ContractHandle hard = ContractHandle::from_json(anira_test::k_contract_hard_v3);
    EXPECT_EQ(hard.kind(), ANIRA_CONTRACT_HARD);
    EXPECT_FALSE(hard.upgraded());
    ASSERT_NE(hard.native()->hard(), nullptr);
    EXPECT_EQ(hard.native()->hard()->m_host_block_max, 512u);
    EXPECT_FALSE(hard.native()->m_legacy);

    const ContractHandle asynchronous = ContractHandle::from_json(anira_test::k_contract_async_v3);
    EXPECT_EQ(asynchronous.kind(), ANIRA_CONTRACT_ASYNC);
    EXPECT_FALSE(asynchronous.upgraded());
    ASSERT_NE(asynchronous.native()->asynchronous(), nullptr);
    EXPECT_DOUBLE_EQ(asynchronous.native()->asynchronous()->m_deadline_ms, 33.3);
    EXPECT_EQ(asynchronous.native()->m_edge_cost, ANIRA_EDGE_ZERO_COPY);

    const ContractHandle legacy = ContractHandle::from_json(anira_test::k_simple_gain_v2);
    EXPECT_EQ(legacy.kind(), ANIRA_CONTRACT_HARD);
    EXPECT_TRUE(legacy.upgraded()) << "a 2.x document yields the legacy Hard directly";
    EXPECT_TRUE(legacy.native()->m_legacy);
    ASSERT_NE(legacy.native()->hard(), nullptr);
    EXPECT_DOUBLE_EQ(legacy.native()->hard()->m_budget_ms, 5.0);
}

// ---- context config --------------------------------------------------------------------------

// anira::ThreadPolicy lands in the handle field by field, the nice's empty optional as
// ANIRA_NICE_AUTO; a default ThreadPolicy is every field AUTO; and the Context refuses what
// anira_context_create refuses, as anira::Error with ANIRA_ERROR_CONFIG.
TEST(AbiCxx, ContextConfigThreadPoliciesLandInTheHandle) {
    ContextConfig context;
    context
        .realtime_thread_policy({.priority = ANIRA_THREAD_PRIORITY_REALTIME,
                                 .linux_fifo_priority = 6,
                                 .linux_nice = -8,
                                 .apple_computation_ms = 3.0,
                                 .apple_constraint_ms = 6.0,
                                 .apple_period_ms = 2.0})
        .normal_thread_policy(
            {.priority = ANIRA_THREAD_PRIORITY_LOW, .apple_relative_priority = -4});
    const std::optional<anira_thread_policy>& realtime_set =
        context.native()->m_realtime_thread_policy;
    const std::optional<anira_thread_policy>& normal_set = context.native()->m_normal_thread_policy;
    if (!realtime_set.has_value() || !normal_set.has_value()) { FAIL() << "both policies are set"; }
    const anira_thread_policy& realtime = *realtime_set;
    EXPECT_EQ(realtime.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_REALTIME));
    EXPECT_EQ(realtime.linux_fifo_priority, 6);
    EXPECT_EQ(realtime.linux_nice, -8);
    EXPECT_EQ(realtime.apple_computation_ms, 3.0);
    EXPECT_EQ(realtime.apple_constraint_ms, 6.0);
    EXPECT_EQ(realtime.apple_period_ms, 2.0);
    const anira_thread_policy& normal = *normal_set;
    EXPECT_EQ(normal.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_LOW));
    EXPECT_EQ(normal.linux_nice, ANIRA_NICE_AUTO) << "an empty optional";
    EXPECT_EQ(normal.apple_relative_priority, -4);
    const anira::Context accepted(context);
    EXPECT_NE(accepted.native(), nullptr);

    context.realtime_thread_policy({});
    const std::optional<anira_thread_policy>& reset_set =
        context.native()->m_realtime_thread_policy;
    if (!reset_set.has_value()) { FAIL() << "set, every field AUTO"; }
    const anira_thread_policy& reset = *reset_set;
    EXPECT_EQ(reset.priority, static_cast<uint32_t>(ANIRA_THREAD_PRIORITY_AUTO));
    EXPECT_EQ(reset.linux_fifo_priority, 0);
    EXPECT_EQ(reset.linux_nice, ANIRA_NICE_AUTO);
    EXPECT_EQ(reset.apple_computation_ms, 0.0);
    EXPECT_EQ(reset.apple_constraint_ms, 0.0);
    EXPECT_EQ(reset.apple_period_ms, 0.0);
    EXPECT_EQ(reset.apple_relative_priority, 0);

    context.realtime_thread_policy({.priority = ANIRA_THREAD_PRIORITY_HIGH})
        .normal_thread_policy({.priority = ANIRA_THREAD_PRIORITY_VERY_HIGH});
    const Thrown refused = thrown_by([&context] { const anira::Context created(context); });
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_CONFIG) << refused.m_what;
    EXPECT_NE(refused.m_what.find("realtime_thread_policy.priority high is not above"),
              std::string::npos)
        << refused.m_what;
}

TEST(AbiCxx, ContextConfigSettersLandInTheHandle) {
    ContextConfig context;
    const anira_context_config& defaults = *context.native();
    EXPECT_EQ(defaults.m_realtime_threads, ANIRA_THREADS_AUTO);
    EXPECT_EQ(defaults.m_normal_threads, ANIRA_THREADS_AUTO);
    EXPECT_FALSE(defaults.m_realtime_idle_wait.has_value()) << "the platform's default";
    EXPECT_FALSE(defaults.m_normal_idle_wait.has_value()) << "the platform's default";
    EXPECT_EQ(defaults.m_log_level, ANIRA_LOG_WARNING);
    EXPECT_FALSE(context.upgraded());

    // A setter per fact: a count alone leaves the idle wait as it was.
    context.realtime_threads(4).realtime_idle_wait(ANIRA_WAIT_SPIN_BACKOFF);
    EXPECT_EQ(context.native()->m_realtime_idle_wait, ANIRA_WAIT_SPIN_BACKOFF);
    context.realtime_threads(3);
    EXPECT_EQ(context.native()->m_realtime_threads, 3u);
    EXPECT_EQ(context.native()->m_realtime_idle_wait, ANIRA_WAIT_SPIN_BACKOFF) << "kept";
    context.normal_threads(ANIRA_THREADS_SHARED).normal_idle_wait(ANIRA_WAIT_BLOCKING);
    EXPECT_EQ(context.native()->m_normal_threads, ANIRA_THREADS_SHARED);
    EXPECT_EQ(context.native()->m_normal_idle_wait, ANIRA_WAIT_BLOCKING);
    context.normal_threads(1);

    context.realtime_threads(2)
        .realtime_idle_wait(ANIRA_WAIT_SPIN_BACKOFF)
        .log_level(ANIRA_LOG_ERROR)
        .log_drain(ANIRA_LOG_DRAIN_MANUAL, 25)
        .log_queue_capacity(1024);
    const anira_context_config& fields = *context.native();
    EXPECT_EQ(fields.m_realtime_threads, 2u);
    EXPECT_EQ(fields.m_realtime_idle_wait, ANIRA_WAIT_SPIN_BACKOFF);
    EXPECT_EQ(fields.m_log_level, ANIRA_LOG_ERROR);
    EXPECT_EQ(fields.m_log_drain, ANIRA_LOG_DRAIN_MANUAL);
    EXPECT_EQ(fields.m_drain_interval_ms, 25u);
    EXPECT_EQ(fields.m_queue_capacity, 1024u);
    const std::string text = context.to_json();
    EXPECT_NE(text.find("\"realtime_threads\": 2"), std::string::npos) << text;
    EXPECT_NE(text.find("\"realtime_idle_wait\": \"spin_backoff\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"normal_threads\": 1"), std::string::npos) << text;
    EXPECT_NE(text.find("\"normal_idle_wait\": \"blocking\""), std::string::npos) << text;
    EXPECT_NE(text.find("\"drain\": \"manual\""), std::string::npos) << text;
}

TEST(AbiCxx, ContextConfigFromJsonRoundTripsByteStably) {
    const ContextConfig context = ContextConfig::from_json(anira_test::k_context_v3);
    EXPECT_FALSE(context.upgraded());
    EXPECT_EQ(context.native()->m_realtime_threads, 0u) << "0 = bring your own threads";
    EXPECT_EQ(context.native()->m_queue_capacity, 512u);
    EXPECT_TRUE(context.native()->m_cuda.has_value());
    EXPECT_TRUE(context.native()->m_vulkan.has_value());
    EXPECT_FALSE(context.native()->m_d3d12.has_value());
    const std::string once = context.to_json();
    EXPECT_EQ(ContextConfig::from_json(once).to_json(), once);

    const ContextConfig legacy = ContextConfig::from_json(anira_test::k_rave_v2);
    EXPECT_TRUE(legacy.upgraded()) << "a 2.x context_config upgrades";
    EXPECT_EQ(legacy.native()->m_log_level, ANIRA_LOG_ERROR);
}

// ---- job options -----------------------------------------------------------------------------

TEST(AbiCxx, JobOptionsHandleLandsTheAggregate) {
    const JobOptionsHandle defaults;
    EXPECT_TRUE(defaults.native()->m_head_trim.empty());
    EXPECT_FALSE(defaults.native()->m_tail_flush.has_value()) << "left to the job's stream";
    EXPECT_EQ(defaults.native()->m_pad, ANIRA_PAD_REJECT);

    const JobOptionsHandle options(
        anira::JobOptions{.head_trim = {1, 2}, .tail_flush = false, .pad = ANIRA_PAD_ZEROS});
    const anira_job_options& fields = *options.native();
    EXPECT_EQ(fields.m_head_trim, (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(fields.m_tail_flush, std::optional<bool>(false));
    EXPECT_EQ(fields.m_pad, ANIRA_PAD_ZEROS);
    EXPECT_TRUE(fields.m_borrowed_ext.empty());

    const Thrown below = thrown_by([] { JobOptionsHandle(anira::JobOptions{.head_trim = {-2}}); });
    EXPECT_TRUE(below.m_thrown) << "a trim below -1 is refused";
    EXPECT_EQ(below.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(below.m_what.find("anira_job_options_set_head_trim"), std::string::npos)
        << below.m_what;
}

TEST(AbiCxx, JobOptionsHandleKeepsTheExtensionRecordAlive) {
    JobOptionsHandle options;
    options.ext(anira::ext::Entry{"x"});
    const anira_job_options& fields = *options.native();
    ASSERT_EQ(fields.m_borrowed_ext.size(), 1u);
    // The C entry borrows the record; the handle owns it, so it is still readable here.
    const anira_ext_header* borrowed = fields.m_borrowed_ext[0].m_header;
    ASSERT_NE(borrowed, nullptr);
    EXPECT_EQ(std::string_view(borrowed->kind), "entry");
    EXPECT_EQ(borrowed->version, 1u);
    EXPECT_EQ(borrowed->struct_size, sizeof(anira_ext_entry));
    options.ext(anira::ext::Entry{"y"});
    EXPECT_EQ(fields.m_borrowed_ext.size(), 1u) << "a second set of the kind replaces the slot";
    EXPECT_NE(fields.m_borrowed_ext[0].m_header, borrowed) << "with the new record";

    JobOptionsHandle moved(std::move(options));
    EXPECT_EQ(moved.native()->m_borrowed_ext.size(), 1u) << "the kept records move along";
    EXPECT_EQ(std::string_view(moved.native()->m_borrowed_ext[0].m_header->kind), "entry");
}

// ---- files -----------------------------------------------------------------------------------

TEST(AbiCxx, ModelConfigFromFileResolvesPathsAgainstTheFilesDirectory) {
    const ScratchDir scratch("model");
    const std::filesystem::path file =
        scratch.write("model.json",
                      R"({"models": [{"engine": "onnxruntime", "path": "sub/m.onnx"},
                       {"engine": "libtorch", "path": "/abs/m.pt"}],
            "inputs": [{"name": "audio_in", "axes": [["time", "dynamic"]],
                        "window": {"min": 64, "max": 64}}]})");
    const ModelConfig model = ModelConfig::from_file(file);
    EXPECT_FALSE(model.upgraded());
    ASSERT_EQ(model.model_count(), 2u);
    // Resolved paths are joined in generic form: forward slashes on every platform.
    EXPECT_EQ(model.model_path(0),
              (scratch.m_dir / "sub" / "m.onnx").lexically_normal().generic_string());
    EXPECT_EQ(model.model_path(1), "/abs/m.pt") << "a rooted path stays as written";
    EXPECT_EQ(model.native()->m_inputs[0].m_window_min, 64);
}

TEST(AbiCxx, ContextAndContractFromFileReadTheFixtures) {
    const ScratchDir scratch("context-contract");
    const ContextConfig context =
        ContextConfig::from_file(scratch.write("context.json", anira_test::k_context_v3));
    EXPECT_FALSE(context.upgraded());
    EXPECT_EQ(context.to_json(), ContextConfig::from_json(anira_test::k_context_v3).to_json());

    const ContractHandle hard =
        ContractHandle::from_file(scratch.write("hard.json", anira_test::k_contract_hard_v3));
    EXPECT_EQ(hard.kind(), ANIRA_CONTRACT_HARD);
    EXPECT_FALSE(hard.upgraded());
    ASSERT_NE(hard.native()->hard(), nullptr);
    EXPECT_DOUBLE_EQ(hard.native()->hard()->m_host_rate, 48000.0);

    const ContractHandle asynchronous =
        ContractHandle::from_file(scratch.write("async.json", anira_test::k_contract_async_v3));
    EXPECT_EQ(asynchronous.kind(), ANIRA_CONTRACT_ASYNC);

    const ContractHandle legacy =
        ContractHandle::from_file(scratch.write("v2.json", anira_test::k_rave_v2));
    EXPECT_TRUE(legacy.upgraded());
    ASSERT_NE(legacy.native()->hard(), nullptr);
    EXPECT_DOUBLE_EQ(legacy.native()->hard()->m_budget_ms, 42.66);
}

TEST(AbiCxx, FromFileOnAMissingFileThrowsNoSuchFile) {
    const std::filesystem::path missing =
        std::filesystem::temp_directory_path() / "anira-hpp-test" / "missing" / "nope.json";
    const Thrown model = thrown_by([&] { ModelConfig::from_file(missing); });
    EXPECT_TRUE(model.m_thrown);
    EXPECT_EQ(model.m_status, ANIRA_ERROR_NO_SUCH_FILE);
    EXPECT_NE(model.m_what.find("nope.json"), std::string::npos) << model.m_what;
    const Thrown context = thrown_by([&] { ContextConfig::from_file(missing); });
    EXPECT_TRUE(context.m_thrown);
    EXPECT_EQ(context.m_status, ANIRA_ERROR_NO_SUCH_FILE);
    EXPECT_NE(context.m_what.find("nope.json"), std::string::npos) << context.m_what;
    const Thrown contract = thrown_by([&] { ContractHandle::from_file(missing); });
    EXPECT_TRUE(contract.m_thrown);
    EXPECT_EQ(contract.m_status, ANIRA_ERROR_NO_SUCH_FILE);
    EXPECT_NE(contract.m_what.find("nope.json"), std::string::npos) << contract.m_what;
}

// ext::ProviderOptions mints a record that stands on its own (its sets, arrays and strings
// in its own storage), which the context config copies: the JSON form carries the sets.
TEST(AbiCxx, ProviderOptionsExtensionMintsASelfContainedRecord) {
    anira::ext::ProviderOptions value;
    value.sets.push_back({.engine = ANIRA_ENGINE_ONNXRUNTIME,
                          .engine_id = "",
                          .provider = ANIRA_PROVIDER_CUDA,
                          .provider_id = "",
                          .options = {{"device_id", "0"}}});
    value.sets.push_back({.engine = ANIRA_ENGINE_CUSTOM,
                          .engine_id = "org.example.engine",
                          .provider = ANIRA_PROVIDER_CUSTOM,
                          .provider_id = "fast",
                          .options = {}});
    const auto native = anira::detail::ExtTraits<anira::ext::ProviderOptions>::mint(value);
    ASSERT_EQ(native.num_sets, 2u);
    ASSERT_NE(native.sets, nullptr);
    EXPECT_EQ(native.sets[0].engine, static_cast<uint32_t>(ANIRA_ENGINE_ONNXRUNTIME));
    EXPECT_EQ(native.sets[0].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CUDA));
    EXPECT_EQ(native.sets[0].engine_id, nullptr);
    ASSERT_EQ(native.sets[0].num_options, 1u);
    EXPECT_STREQ(native.sets[0].keys[0], "device_id");
    EXPECT_STREQ(native.sets[0].values[0], "0");
    EXPECT_STREQ(native.sets[1].engine_id, "org.example.engine");
    EXPECT_STREQ(native.sets[1].provider_id, "fast");
    EXPECT_EQ(native.sets[1].keys, nullptr);
    EXPECT_EQ(native.header.struct_size, sizeof(anira_ext_provider_options));
    EXPECT_STREQ(native.header.kind, "provider_options");

    anira::ContextConfig config;
    config.ext(value);
    const std::string json = config.to_json();
    EXPECT_NE(json.find("\"provider_options\""), std::string::npos) << json;
    EXPECT_NE(json.find("\"cuda\""), std::string::npos) << json;
    EXPECT_NE(json.find("\"org.example.engine\""), std::string::npos) << json;
    EXPECT_NE(json.find("\"fast\""), std::string::npos) << json;
}

// ---- after the header review ------------------------------------------------------------------

TEST(AbiCxx, JobOptionsExtensionKeepsTheValueItPointsInto) {
    JobOptionsHandle options;
    options.ext(anira::ext::Entry{"decode"});  // a temporary: the handle copies the value
    const anira_job_options& fields = *options.native();
    ASSERT_EQ(fields.m_borrowed_ext.size(), 1u);
    // The borrowed record's name pointer must point into storage the handle owns.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the record starts with its header
    const auto* entry = reinterpret_cast<const anira_ext_entry*>(fields.m_borrowed_ext[0].m_header);
    EXPECT_STREQ(entry->name, "decode");
    const JobOptionsHandle moved(std::move(options));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    const auto* after =
        reinterpret_cast<const anira_ext_entry*>(moved.native()->m_borrowed_ext[0].m_header);
    EXPECT_STREQ(after->name, "decode") << "the kept value moves with the handle";
}

TEST(AbiCxx, EmptyContractHandleThrowsOnKind) {
    ContractHandle source(anira::Hard{.budget = anira::Budget::measured()});
    const ContractHandle destination(std::move(source));
    EXPECT_FALSE(destination.empty());
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) the point of the test
    EXPECT_TRUE(source.empty());
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    const Thrown kind = thrown_by([&] { static_cast<void>(source.kind()); });
    EXPECT_TRUE(kind.m_thrown);
    EXPECT_EQ(kind.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(destination.kind(), ANIRA_CONTRACT_HARD);
}

TEST(AbiCxx, LegacyContractReportsUpgraded) {
    ModelConfig model = ModelConfig::from_json(anira_test::k_simple_gain_v2);
    std::optional<ContractHandle> legacy = model.take_legacy_contract();
    ASSERT_TRUE(legacy.has_value());
    const ContractHandle contract = std::move(legacy).value_or(ContractHandle{nullptr});
    EXPECT_TRUE(contract.upgraded()) << "the product of a 2.x document";
    EXPECT_EQ(contract.kind(), ANIRA_CONTRACT_HARD);
}

namespace {
// A backup function of ANIRA_MISS_CALLBACK; declared ANIRA_NONBLOCKING, as clang asks of a
// function converted to anira_miss_fn. Never called here.
anira_status ANIRA_CALL cxx_decline_miss(anira_handler* /*handler*/,
                                         const anira_tensor* /*inputs*/,
                                         uint32_t /*num_inputs*/,
                                         const anira_tensor* /*outputs*/,
                                         uint32_t /*num_outputs*/,
                                         void* /*user_data*/) ANIRA_NONBLOCKING {
    return ANIRA_ERROR_NOT_SUPPORTED;
}
}  // namespace

TEST(AbiCxx, TheMissFunctionTravelsThroughTheAggregateAndTheSetter) {
    int user = 0;
    const anira::Hard hard{
        .host_block_min = 64,
        .host_block_max = 64,
        .host_rate = 48000.0,
        .budget = anira::Budget::measured(),
        .on_miss = ANIRA_MISS_CALLBACK,
        .miss_fn = &cxx_decline_miss,
        .miss_user_data = &user,
    };
    const ContractHandle minted(hard);
    const anira::capi::HardContract* fields = minted.native()->hard();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->m_on_miss, ANIRA_MISS_CALLBACK);
    EXPECT_EQ(fields->m_miss_fn, &cxx_decline_miss);
    EXPECT_EQ(fields->m_miss_user_data, &user);

    const ContractHandle plain{anira::Hard{.budget = anira::Budget::measured()}};
    EXPECT_EQ(plain.native()->hard()->m_miss_fn, nullptr);

    ContractHandle loaded = ContractHandle::from_json(anira_test::k_contract_hard_v3);
    loaded.hard_on_miss(ANIRA_MISS_CALLBACK).hard_miss_fn(&cxx_decline_miss, &user);
    EXPECT_EQ(loaded.native()->hard()->m_miss_fn, &cxx_decline_miss);
    EXPECT_EQ(loaded.native()->hard()->m_miss_user_data, &user);
    loaded.hard_miss_fn(nullptr, nullptr);
    EXPECT_EQ(loaded.native()->hard()->m_miss_fn, nullptr);

    ContractHandle async_contract{anira::Async{}};
    EXPECT_THROW(async_contract.hard_miss_fn(&cxx_decline_miss, nullptr), anira::Error);
}

TEST(AbiCxx, ContractSettersPatchALoadedContract) {
    ContractHandle hard = ContractHandle::from_json(anira_test::k_contract_hard_v3);
    hard.hard_budget(ANIRA_BUDGET_EXPLICIT, std::chrono::milliseconds(7))
        .hard_warmup(ANIRA_WARMUP_FIXED, 4)
        .hard_on_miss(ANIRA_MISS_ZEROS)
        .hard_driver_ratio(0.5)
        .edge_cost(ANIRA_EDGE_ZERO_COPY);
    const anira::capi::HardContract* fields = hard.native()->hard();
    ASSERT_NE(fields, nullptr);
    EXPECT_EQ(fields->m_budget, ANIRA_BUDGET_EXPLICIT);
    EXPECT_DOUBLE_EQ(fields->m_budget_ms, 7.0);
    EXPECT_EQ(fields->m_warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(fields->m_warmup_iterations, 4u);
    EXPECT_EQ(fields->m_on_miss, ANIRA_MISS_ZEROS);
    EXPECT_DOUBLE_EQ(fields->m_driver_ratio, 0.5);
    EXPECT_EQ(hard.native()->m_edge_cost, ANIRA_EDGE_ZERO_COPY);
    hard.hard_budget(ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(fields->m_budget, ANIRA_BUDGET_MEASURED);

    ContractHandle async(anira::Async{});
    async.async_deadline(std::chrono::milliseconds(3)).async_policy(ANIRA_LATE_DROP, 2, 4);
    const anira::capi::AsyncContract* async_fields = async.native()->asynchronous();
    ASSERT_NE(async_fields, nullptr);
    EXPECT_DOUBLE_EQ(async_fields->m_deadline_ms, 3.0);
    EXPECT_EQ(async_fields->m_on_late, ANIRA_LATE_DROP);
    EXPECT_EQ(async_fields->m_parallel, 2u);
    EXPECT_EQ(async_fields->m_max_tickets, 4u);
    async.async_deadline(std::nullopt);
    EXPECT_DOUBLE_EQ(async_fields->m_deadline_ms, -1.0);
    // An on_late the enum does not name is INVALID_ARGUMENT and leaves the policy.
    const Thrown unnamed = thrown_by([&] {
        // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange): the value past the last
        async.async_policy(static_cast<anira_late_policy>(2), 1, 1);
    });
    EXPECT_TRUE(unnamed.m_thrown);
    EXPECT_EQ(unnamed.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(async_fields->m_parallel, 2u) << "the refusal left the policy";
    const Thrown wrong = thrown_by([&] { async.hard_warmup(ANIRA_WARMUP_NONE); });
    EXPECT_TRUE(wrong.m_thrown);
    EXPECT_EQ(wrong.m_status, ANIRA_ERROR_WRONG_CONTRACT);
    // The Async setters on a Hard handle are the reverse.
    const Thrown wrong_policy = thrown_by([&] { hard.async_policy(ANIRA_LATE_FINISH, 0, 0); });
    EXPECT_TRUE(wrong_policy.m_thrown);
    EXPECT_EQ(wrong_policy.m_status, ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_NE(wrong_policy.m_what.find("anira_contract_async_set_policy"), std::string::npos)
        << wrong_policy.m_what;
    const Thrown wrong_deadline =
        thrown_by([&] { hard.async_deadline(std::chrono::milliseconds(3)); });
    EXPECT_EQ(wrong_deadline.m_status, ANIRA_ERROR_WRONG_CONTRACT);
}

TEST(AbiCxx, HardRingDtypeLandsInTheHandle) {
    ContractHandle contract{anira::Hard{.budget = anira::Budget::measured()}};
    contract.hard_ring_dtype("audio_in", ANIRA_DTYPE_I16);
    EXPECT_EQ(contract.native()->hard()->m_ring_dtypes.at("audio_in"), ANIRA_DTYPE_I16);
    const Thrown empty = thrown_by([&] { contract.hard_ring_dtype("", ANIRA_DTYPE_F32); });
    ASSERT_TRUE(empty.m_thrown);
    EXPECT_EQ(empty.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    ContractHandle async_contract{anira::Async{}};
    const Thrown wrong =
        thrown_by([&] { async_contract.hard_ring_dtype("audio_in", ANIRA_DTYPE_F32); });
    ASSERT_TRUE(wrong.m_thrown);
    EXPECT_EQ(wrong.m_status, ANIRA_ERROR_WRONG_CONTRACT);
}

// The host-end domain is common to both kinds: it lands in the handle of either, by name; an
// empty name and a domain that is no anira_domain value are refused.
TEST(AbiCxx, HostDomainLandsInTheHandleOfEitherKind) {
    ContractHandle hard{anira::Hard{.budget = anira::Budget::measured()}};
    hard.host_domain("audio_in", ANIRA_DOMAIN_HOST).host_domain("state_in", ANIRA_DOMAIN_CUDA);
    EXPECT_EQ(hard.native()->m_host_domains.at("audio_in"), ANIRA_DOMAIN_HOST);
    EXPECT_EQ(hard.native()->m_host_domains.at("state_in"), ANIRA_DOMAIN_CUDA);
    ContractHandle async_contract{anira::Async{}};
    async_contract.host_domain("audio_in", ANIRA_DOMAIN_HOST_PINNED);
    EXPECT_EQ(async_contract.native()->m_host_domains.at("audio_in"), ANIRA_DOMAIN_HOST_PINNED);
    const Thrown empty = thrown_by([&] { hard.host_domain("", ANIRA_DOMAIN_HOST); });
    ASSERT_TRUE(empty.m_thrown);
    EXPECT_EQ(empty.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    const Thrown unknown = thrown_by([&] { hard.host_domain("audio_in", ANIRA_DOMAIN_FORCE32); });
    ASSERT_TRUE(unknown.m_thrown);
    EXPECT_EQ(unknown.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(hard.native()->m_host_domains.at("audio_in"), ANIRA_DOMAIN_HOST) << "untouched";
}

TEST(AbiCxx, TensorLayoutEmptySpanClears) {
    ModelConfig model;
    const uint32_t tflite = model.add_model_path(ANIRA_ENGINE_TFLITE, "m.tflite");
    model.tensor_layout(tflite, "audio_in", std::array<uint32_t, 3>{0u, 2u, 1u});
    ASSERT_EQ(model.native()->m_models[0].m_tensors.count("audio_in"), 1u);
    model.tensor_layout(tflite, "audio_in", {});
    EXPECT_EQ(model.native()->m_models[0].m_tensors.count("audio_in"), 0u)
        << "an empty span clears the layout, and a record without a name disappears";
}

TEST(AbiCxx, DeviceBlockClearsWithNull) {
    ContextConfig context;
    const anira_cuda_desc cuda = ANIRA_CUDA_DESC_INIT;
    context.cuda(cuda);
    EXPECT_TRUE(context.native()->m_cuda.has_value());
    context.cuda(nullptr);
    EXPECT_FALSE(context.native()->m_cuda.has_value());
}

TEST(AbiCxx, RegisteredExtKindsListsEntry) {
    const std::vector<std::string_view> kinds = anira::registered_ext_kinds();
    EXPECT_NE(std::ranges::find(kinds, "entry"), kinds.end());
}

// InferenceHandler::set_variant and set_backend over two variants of the bundled gain model plus
// the custom row: each returns the C status, moves one axis of the selection and keeps the
// other; a pair without a plan is ANIRA_ERROR_NOT_FOUND with the selection as it was.
TEST(AbiCxx, SetModelAndSetBackendMoveOneAxisOfTheSelection) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = anira_test::gain_with_custom(false);
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference({std::cref(model), std::cref(model)}, {});
    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.set_variant(1), ANIRA_ERROR_NOT_PREPARED);
    const anira::PlanReport report = handler.prepare(anira_test::explicit_contract());
    const std::vector<anira_plan_info> plans = report.plans();
    ASSERT_GE(plans.size(), 2U);
    ASSERT_EQ(plans.size() % 2, 0U) << "the same plans per variant";
    const auto per_variant = static_cast<uint32_t>(plans.size() / 2);
    // The custom row is the last entry of the model: the last plan of either variant.
    const anira::PlanQuery::Backend custom{.engine = ANIRA_ENGINE_CUSTOM,
                                           .engine_id = anira_test::k_custom};
    EXPECT_EQ(report.find({.variant = 1, .backend = custom}), plans.size() - 1);

    EXPECT_EQ(handler.get_plan(), 0U);
    EXPECT_EQ(handler.set_variant(1), ANIRA_OK);
    EXPECT_EQ(handler.get_plan(), per_variant) << "variant 1, on the backend that ran";
    EXPECT_EQ(handler.set_backend(custom), ANIRA_OK);
    EXPECT_EQ(handler.get_plan(), plans.size() - 1) << "variant 1 still, on the custom engine";
    EXPECT_EQ(handler.set_variant(0), ANIRA_OK);
    EXPECT_EQ(handler.get_plan(), per_variant - 1) << "variant 0, on the custom engine still";
    EXPECT_EQ(handler.set_backend({}), ANIRA_OK) << "any backend: the variant's first plan";
    EXPECT_EQ(handler.get_plan(), 0U);

    EXPECT_EQ(handler.set_variant(2), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(handler.set_backend({.engine = ANIRA_ENGINE_CUSTOM, .engine_id = "org.example.none"}),
              ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(handler.get_plan(), 0U) << "a refusal leaves the selection";
    EXPECT_EQ(handler.rt_error(), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(handler.set_backend({.engine = ANIRA_ENGINE_CUSTOM}), ANIRA_ERROR_INVALID_ARGUMENT)
        << "the pair rule";
}

// InferenceHandler::add_variant and remove_variant over the bundled gain model plus the custom
// row: add_variant returns the variant's index (the next of the stage, never one given out
// before), on an unprepared handler and on a prepared one; a prepared handler publishes a new
// report at each call, which plan_report() returns, while a PlanReport taken earlier keeps its
// rows; a removed variant's rows stay at their indices with anira_plan_info.state
// ANIRA_PLAN_REMOVED, and find and the selection entries pass over them; a refusal is an
// anira::Error with the C status and its message, and changes nothing.
TEST(AbiCxx, AddVariantAndRemoveVariantChangeTheVariantsOfAHandler) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = anira_test::gain_with_custom(false);
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model);
    anira::InferenceHandler handler(context, pipe);
    const auto states_of = [](const anira::PlanReport& report) {
        std::vector<uint32_t> states;
        for (const anira_plan_info& plan : report.plans()) { states.push_back(plan.state); }
        return states;
    };
    const auto variants_of = [](const anira::PlanReport& report) {
        std::vector<uint32_t> variants;
        for (const anira_plan_info& plan : report.plans()) { variants.push_back(plan.variant); }
        return variants;
    };
    // `count` rows of each value in `values`, in that order: the rows of a report by variant.
    const auto rows = [](uint32_t count, std::initializer_list<uint32_t> values) {
        std::vector<uint32_t> out;
        for (const uint32_t value : values) { out.insert(out.end(), count, value); }
        return out;
    };

    // Unprepared: the variant joins the handler's copy of the pipeline, the prepare builds it.
    EXPECT_EQ(handler.add_variant(model), 1U);
    const anira::PlanReport prepared = handler.prepare(anira_test::explicit_contract());
    ASSERT_GE(prepared.num_plans(), 2U);
    ASSERT_EQ(prepared.num_plans() % 2, 0U) << "the same plans per variant";
    const uint32_t per_variant = prepared.num_plans() / 2;
    EXPECT_EQ(variants_of(prepared), rows(per_variant, {0U, 1U}));
    EXPECT_EQ(handler.plan_report().native(), prepared.native());

    // Prepared: the plans are appended behind the existing ones in a new report.
    const uint32_t entries = handler.num_entries();
    const uint32_t latency = handler.get_latency();
    EXPECT_EQ(handler.add_variant(model), 2U);
    const anira::PlanReport added = handler.plan_report();
    EXPECT_NE(added.native(), prepared.native()) << "an add publishes a new report";
    EXPECT_EQ(prepared.num_plans(), 2 * per_variant) << "the earlier view keeps its rows";
    EXPECT_EQ(variants_of(added), rows(per_variant, {0U, 1U, 2U}));
    EXPECT_EQ(states_of(added), rows(3 * per_variant, {ANIRA_PLAN_READY}));
    EXPECT_EQ(added.find({.variant = 2}), 2 * per_variant);
    EXPECT_EQ(handler.get_plan(), 0U) << "an add leaves the selection";
    EXPECT_EQ(handler.num_entries(), entries);
    EXPECT_EQ(handler.get_latency(), latency);

    // A model of another form is refused, with the reason, and nothing is published.
    const anira::ModelConfig other = anira_test::mono_stream_model();
    const Thrown form = thrown_by([&] { handler.add_variant(other); });
    EXPECT_TRUE(form.m_thrown);
    EXPECT_EQ(form.m_status, ANIRA_ERROR_CONFIG);
    EXPECT_NE(form.m_what.find("variants[3]: the number of input tensors is 1, but 2 in"),
              std::string::npos)
        << form.m_what;
    EXPECT_EQ(handler.plan_report().native(), added.native());

    // The refusals of a removal: no such variant, the variant of the selected plan.
    const Thrown unknown = thrown_by([&] { handler.remove_variant(3); });
    EXPECT_TRUE(unknown.m_thrown);
    EXPECT_EQ(unknown.m_status, ANIRA_ERROR_NOT_FOUND) << unknown.m_what;
    const Thrown selected = thrown_by([&] { handler.remove_variant(0); });
    EXPECT_TRUE(selected.m_thrown);
    EXPECT_EQ(selected.m_status, ANIRA_ERROR_INVALID_STATE) << selected.m_what;
    EXPECT_EQ(handler.plan_report().native(), added.native())
        << "a refused removal changes nothing";

    // A removal: the rows stay, marked, in a new report; nothing selects them any more.
    EXPECT_EQ(handler.set_variant(2), ANIRA_OK);
    EXPECT_EQ(handler.get_plan(), 2 * per_variant);
    handler.remove_variant(0);
    const anira::PlanReport removed = handler.plan_report();
    EXPECT_NE(removed.native(), added.native()) << "a removal publishes a new report";
    EXPECT_EQ(variants_of(removed), rows(per_variant, {0U, 1U, 2U}));
    std::vector<uint32_t> marked = rows(per_variant, {ANIRA_PLAN_REMOVED});
    marked.insert(marked.end(), size_t{2} * per_variant, ANIRA_PLAN_READY);
    EXPECT_EQ(states_of(removed), marked);
    EXPECT_EQ(states_of(added), rows(3 * per_variant, {ANIRA_PLAN_READY}))
        << "the earlier view keeps its rows";
    EXPECT_EQ(removed.find({.variant = 0}), std::nullopt);
    EXPECT_EQ(removed.find({}), per_variant) << "the first ready plan";
    EXPECT_EQ(handler.get_plan(), 2 * per_variant) << "a removal leaves the selection";
    EXPECT_EQ(handler.set_plan(0), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(handler.set_variant(0), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(handler.get_plan(), 2 * per_variant);
    const Thrown again = thrown_by([&] { handler.remove_variant(0); });
    EXPECT_TRUE(again.m_thrown);
    EXPECT_EQ(again.m_status, ANIRA_ERROR_NOT_FOUND) << again.m_what;

    // The last variant stays; an index is never given out again.
    handler.remove_variant(1);
    const Thrown last = thrown_by([&] { handler.remove_variant(2); });
    EXPECT_TRUE(last.m_thrown);
    EXPECT_EQ(last.m_status, ANIRA_ERROR_INVALID_STATE) << last.m_what;
    EXPECT_EQ(handler.add_variant(model), 3U);
    EXPECT_EQ(variants_of(handler.plan_report()), rows(per_variant, {0U, 1U, 2U, 3U}));

    // A prepare keeps the indices of the variants that remain and numbers the plans anew.
    const anira::PlanReport again_prepared = handler.prepare(anira_test::explicit_contract());
    EXPECT_EQ(variants_of(again_prepared), rows(per_variant, {2U, 3U}));
    EXPECT_EQ(states_of(again_prepared), rows(2 * per_variant, {ANIRA_PLAN_READY}));
}

TEST(AbiCxx, EmptyTextIsAJsonErrorNotANullPointer) {
    const Thrown empty = thrown_by([] { ModelConfig::from_json(std::string_view{}); });
    EXPECT_TRUE(empty.m_thrown);
    EXPECT_EQ(empty.m_status, ANIRA_ERROR_JSON) << empty.m_what;
}

TEST(AbiCxx, ReadingADirectoryIsNoSuchFile) {
    const Thrown directory =
        thrown_by([] { ContextConfig::from_file(std::filesystem::temp_directory_path()); });
    EXPECT_TRUE(directory.m_thrown);
    EXPECT_EQ(directory.m_status, ANIRA_ERROR_NO_SUCH_FILE);
}

// ---- pipeline and plan report ----------------------------------------------------------------

TEST(AbiCxx, PipelineIsMoveOnlyAndHoldsOneInferenceStage) {
    expect_move_semantics(anira::Pipeline(), anira::Pipeline());

    anira::ModelConfig model = anira_test::gain_with_custom();
    anira::Pipeline pipe;
    pipe.add_inference(model);
    EXPECT_NE(pipe.native(), nullptr);
    const Thrown second = thrown_by([&] { pipe.add_inference(model); });
    EXPECT_TRUE(second.m_thrown);
    EXPECT_EQ(second.m_status, ANIRA_ERROR_CONFIG);
    EXPECT_NE(second.m_what.find("a second inference stage"), std::string::npos) << second.m_what;

    // Several variants are one inference stage; that they have one form is the handler's
    // question at create (ANIRA_ERROR_CONFIG naming the variant and the property).
    {
        anira::Context context(
            anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
        anira::Pipeline two;
        anira_test::add_passthrough(two.native());
        two.add_inference({std::cref(model), std::cref(model)}, {});
        const anira::InferenceHandler alike(context, two);
        EXPECT_NE(alike.native(), nullptr);
        const anira::ModelConfig other = anira_test::mono_stream_model();
        anira::Pipeline unlike;
        anira_test::add_passthrough(unlike.native());
        unlike.add_inference({std::cref(model), std::cref(other)}, {});
        const Thrown form = thrown_by([&] { const anira::InferenceHandler h(context, unlike); });
        EXPECT_TRUE(form.m_thrown);
        EXPECT_EQ(form.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(form.m_what.find("variants[1]: the number of input tensors is 1, but 2 in"),
                  std::string::npos)
            << form.m_what;
    }

    // A candidate's provider is checked for its syntax here (the pair rule: a provider of the
    // enum and a provider_id at once); whether an engine serves it is the handler's question at
    // create.
    const Thrown provider = thrown_by([&] {
        anira::Pipeline gpu;
        gpu.add_inference(model,
                          {anira::BackendId{.struct_size = sizeof(anira::BackendId),
                                            .engine = ANIRA_ENGINE_ONNXRUNTIME,
                                            .provider = ANIRA_PROVIDER_CUDA,
                                            .engine_id = nullptr,
                                            .provider_id = "com.example.npu"}});
    });
    EXPECT_TRUE(provider.m_thrown);
    EXPECT_EQ(provider.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(provider.m_what.find("the provider_id is set if and only if"), std::string::npos)
        << provider.m_what;
}

TEST(AbiCxx, PlanReportRoundTripsOverAPreparedHandler) {
    static_assert(std::is_copy_constructible_v<anira::PlanReport>);
    const anira_test::Context context;
    const anira::ModelConfig model = anira_test::gain_with_custom();
    // The custom row alone: one plan on every leg, the engine-less ones included.
    anira::Pipeline pipe;
    pipe.add_inference(model,
                       {anira::BackendId{.struct_size = sizeof(anira::BackendId),
                                         .engine = ANIRA_ENGINE_CUSTOM,
                                         .provider = ANIRA_PROVIDER_CPU,
                                         .engine_id = anira_test::k_custom}});
    anira_handler* h = nullptr;
    anira_error err{};
    anira_test::add_passthrough(pipe.native());
    ASSERT_EQ(anira_handler_create(context.m_context, pipe.native(), &h, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_handler_prepare(h, anira_test::explicit_contract().native(), &err), ANIRA_OK)
        << err.message;

    const anira::PlanReport report(anira_handler_plan_report(h));
    EXPECT_EQ(report.num_plans(), 1u);
    const std::vector<anira_plan_info> plans = report.plans();
    ASSERT_EQ(plans.size(), 1u);
    EXPECT_EQ(plans[0].engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    ASSERT_NE(plans[0].engine_id, nullptr);
    EXPECT_EQ(std::string_view(plans[0].engine_id), "anira.v2.custom");
    EXPECT_DOUBLE_EQ(plans[0].budget_ms, 5.0);
    EXPECT_EQ(plans[0].variant, 0u);
    EXPECT_EQ(plans[0].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU));

    const std::vector<anira_plan_slot> inputs = report.slots(0, true);
    ASSERT_EQ(inputs.size(), 2u);
    EXPECT_EQ(inputs[0].slot, 0u);
    EXPECT_EQ(inputs[1].slot, 1u);
    for (const anira_plan_slot& slot : inputs) {
        EXPECT_EQ(slot.is_input, 1u);
        ASSERT_NE(slot.recipe, nullptr);
        EXPECT_EQ(std::string_view(slot.recipe), "host");
    }
    EXPECT_EQ(report.slots(0, false).size(), 2u);
    EXPECT_TRUE(report.extensions(0).empty());

    const Thrown range = thrown_by([&] { report.slots(report.num_plans(), true); });
    EXPECT_TRUE(range.m_thrown);
    EXPECT_EQ(range.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(range.m_what.find("anira_plan_report_slots"), std::string::npos) << range.m_what;

    EXPECT_EQ(anira::PlanReport(nullptr).num_plans(), 0u);
    const Thrown null_report = thrown_by([] { anira::PlanReport(nullptr).plans(); });
    EXPECT_TRUE(null_report.m_thrown);
    EXPECT_EQ(null_report.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(null_report.m_what.find("anira_plan_report_plans"), std::string::npos)
        << null_report.m_what;

    anira_handler_destroy(h);
}

// PlanReport::find over the default candidate set of the bundled gain model plus the custom
// row: for every engine of the build, and for the custom engine by its id, the first row of the
// report on it (nullopt for an engine without a row); a provider alone; the variant; a query
// that breaks the pair rule is nullopt; a null report finds nothing.
TEST(AbiCxx, PlanReportFindIsTheFirstRowWithTheQuerysProperties) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = anira_test::gain_with_custom(false);
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model);
    anira::InferenceHandler handler(context, pipe);
    const anira::PlanReport report = handler.prepare(anira_test::explicit_contract());
    const std::vector<anira_plan_info> plans = report.plans();
    ASSERT_FALSE(plans.empty());
    const auto first_on = [&](uint32_t engine, const char* engine_id) -> std::optional<uint32_t> {
        for (uint32_t i = 0; i < plans.size(); ++i) {
            const bool same_id = engine_id == nullptr
                                     ? plans[i].engine_id == nullptr
                                     : plans[i].engine_id != nullptr &&
                                           std::string_view(plans[i].engine_id) == engine_id;
            if (plans[i].engine == engine && same_id) { return i; }
        }
        return std::nullopt;
    };
    for (const anira::EngineKind engine : {ANIRA_ENGINE_LIBTORCH,
                                           ANIRA_ENGINE_ONNXRUNTIME,
                                           ANIRA_ENGINE_TFLITE,
                                           ANIRA_ENGINE_LITERT,
                                           ANIRA_ENGINE_EXECUTORCH}) {
        EXPECT_EQ(report.find({.backend = {engine}}),
                  first_on(static_cast<uint32_t>(engine), nullptr))
            << "engine " << static_cast<int>(engine);
    }
    const std::optional<uint32_t> custom = first_on(ANIRA_ENGINE_CUSTOM, anira_test::k_custom);
    ASSERT_TRUE(custom.has_value());
    EXPECT_EQ(report.find(
                  {.backend = {.engine = ANIRA_ENGINE_CUSTOM, .engine_id = anira_test::k_custom}}),
              custom);
    EXPECT_EQ(
        report.find({.backend = {.engine = ANIRA_ENGINE_CUSTOM, .engine_id = "org.example.none"}}),
        std::nullopt);
    // Every plan of this report runs on the CPU path: the provider alone finds the first.
    EXPECT_EQ(report.find({.backend = {.provider = ANIRA_PROVIDER_CPU}}), 0U);
    EXPECT_EQ(report.find({.backend = {.provider = ANIRA_PROVIDER_COREML}}), std::nullopt);
    EXPECT_EQ(report.find({}), 0U) << "the empty query matches every plan";
    EXPECT_EQ(report.find({.variant = 0}), 0U);
    EXPECT_EQ(report.find({.variant = 1}), std::nullopt);
    EXPECT_EQ(report.find({.backend = {.engine = ANIRA_ENGINE_CUSTOM}}), std::nullopt)
        << "a custom engine without its id breaks the pair rule";
    // What the examples do: the plan of a backend choice, applied with set_plan.
    const std::optional<uint32_t> plan = handler.plan_report().find(
        {.backend = {.engine = ANIRA_ENGINE_CUSTOM, .engine_id = anira_test::k_custom}});
    ASSERT_TRUE(plan.has_value());
    const uint32_t index = plan.value_or(0U);
    EXPECT_EQ(handler.set_plan(index), ANIRA_OK);
    EXPECT_EQ(handler.get_plan(), index);
    EXPECT_EQ(anira::PlanReport(nullptr).find({}), std::nullopt);
}

// ---- processors
// ------------------------------------------------------------------------------------
//
// A phase function of a Processor runs inside an ANIRA_NONBLOCKING entry or on an inference thread:
// the test processors hold no gtest assertion there (a failing EXPECT allocates, which under
// RealtimeSanitizer aborts the process), allocate nothing and write atomics the test reads once
// the block's inference was collected. The streams run in lockstep, one block and then the wait.

namespace {

constexpr size_t k_hop = anira_test::k_block;

/// A mono stream through the custom row, one hop in and one hop out: the pass-through engine a
/// test adds for the row is an exact copy, so the output stream is the input behind the latency.
ModelConfig processor_stream_model() {
    ModelConfig model;
    model.add_model_path(anira_test::k_custom, "custom-processor");
    model.input(streamed("in", static_cast<int64_t>(k_hop)));
    model.output(streamed("out", static_cast<int64_t>(k_hop)));
    return model;
}

anira::BackendId custom_row() {
    return anira::BackendId{.struct_size = sizeof(anira::BackendId),
                            .engine = ANIRA_ENGINE_CUSTOM,
                            .provider = ANIRA_PROVIDER_CPU,
                            .engine_id = anira_test::k_custom};
}

/// What prepare of a CountingProcessor does.
enum class PrepareMode : uint8_t {
    Ok,
    ThrowError,
    ThrowRuntimeError,
    ThrowInt,
    ThrowBadAlloc,
    ThrowDeadline,
    ReturnNull
};

/// What one CountingPrepared saw and did, kept by the registration beyond the object's life
/// (anira deletes the Prepared at unprepare; the test reads the counts afterwards).
struct PreparedCounts {
    anira_handler* m_handler = nullptr;    ///< the record's handler
    uint32_t m_num_entries = 0;            ///< the record's count; every entry seen is below it
    uint32_t m_num_entries_by_getter = 0;  ///< anira_handler_num_entries during prepare
    uint32_t m_num_inputs = 0;
    uint32_t m_num_outputs = 0;
    uint32_t m_plans = 0;
    std::vector<std::string> m_consumers;
    std::vector<std::string> m_input_names;
    std::atomic<int> m_pre{0};
    std::atomic<int> m_before{0};
    std::atomic<int> m_after{0};
    std::atomic<int> m_post{0};
    std::atomic<int> m_resets{0};
    std::atomic<int> m_broken{0};
    std::atomic<bool> m_deleted{false};
    /// One float per entry, this handler's own: the first sample pre_process saw there last.
    std::vector<float> m_scratch;
    /// What ProcessorContext::continuity() answered: in the first pre_process calls, by their
    /// order (the driver thread's), and in the latest reset.
    std::array<anira::Continuity, 8> m_pre_continuity{};
    anira::Continuity m_reset_continuity{.sequence = 7, .discontinuity = true};
};

/// The Prepared of one handler: every phase counts itself and notes whether the context answered
/// as its phase promises, asking the legal questions of its phase only (a refused one would be
/// recorded, and the tests read anira_handler_rt_error as ANIRA_OK behind this processor);
/// pre_process and post_process then call the base class, anira's default body; post_process
/// scales the model output first. The scratch is its own, sized by the record's entry count.
class CountingPrepared final : public anira::Processor::Prepared {
public:
    CountingPrepared(std::shared_ptr<PreparedCounts> counts, float scale)
        : m_counts(std::move(counts)), m_scale(scale) {}
    ~CountingPrepared() override { m_counts->m_deleted.store(true); }
    CountingPrepared(const CountingPrepared&) = delete;
    CountingPrepared& operator=(const CountingPrepared&) = delete;
    CountingPrepared(CountingPrepared&&) = delete;
    CountingPrepared& operator=(CountingPrepared&&) = delete;

    anira_status pre_process(anira::ProcessorContext& ctx) noexcept override {
        const auto call = static_cast<size_t>(m_counts->m_pre.fetch_add(1));
        if (call < m_counts->m_pre_continuity.size()) {
            m_counts->m_pre_continuity.at(call) = ctx.continuity();
        }
        anira::Role in_role = ANIRA_ROLE_FORCE32;
        anira::Role out_role = ANIRA_ROLE_FORCE32;
        anira::RingView ring;
        anira::Tensor tensor{};
        const bool as_promised =
            ctx.phase() == ANIRA_PHASE_PRE_PROCESS && ctx.engine().kind == ANIRA_ENGINE_CUSTOM &&
            ctx.provider().kind == ANIRA_PROVIDER_CPU && ctx.variant() == 0 &&
            ctx.num_inputs() == 1 && ctx.num_outputs() == 1 &&
            ctx.ticket() == ANIRA_TICKET_INVALID && ctx.entry() < m_counts->m_num_entries &&
            ctx.input_role(0, in_role) == ANIRA_OK && in_role == ANIRA_ROLE_STREAMED &&
            ctx.output_role(0, out_role) == ANIRA_OK && out_role == ANIRA_ROLE_STREAMED &&
            ctx.input_ring(0, ring) == ANIRA_OK && ring && ring.dtype() == ANIRA_DTYPE_F32 &&
            ring.num_channels() == 1 && ring.available(0) >= k_hop &&
            ctx.input_tensor(0, tensor) == ANIRA_OK && tensor.num_elements() == k_hop &&
            ctx.native() != nullptr;
        if (!as_promised) { m_counts->m_broken.fetch_add(1); }
        const anira_status status = anira::Processor::Prepared::pre_process(ctx);
        // The chunk's first sample into this handler's scratch, at the chunk's entry.
        anira::Tensor filled{};
        if (status == ANIRA_OK && ctx.entry() < m_counts->m_scratch.size() &&
            ctx.input_tensor(0, filled) == ANIRA_OK && filled.data_f32() != nullptr) {
            m_counts->m_scratch[ctx.entry()] = filled.data_f32()[0];
        }
        return status;
    }
    anira_status before_inference(anira::ProcessorContext& ctx) noexcept override {
        m_counts->m_before.fetch_add(1);
        anira::Tensor tensor{};
        const bool as_promised = ctx.phase() == ANIRA_PHASE_BEFORE_INFERENCE &&
                                 ctx.input_tensor(0, tensor) == ANIRA_OK &&
                                 tensor.data_f32() != nullptr;
        if (!as_promised) { m_counts->m_broken.fetch_add(1); }
        return ANIRA_OK;
    }
    anira_status after_inference(anira::ProcessorContext& ctx) noexcept override {
        m_counts->m_after.fetch_add(1);
        anira::Tensor tensor{};
        const bool as_promised = ctx.phase() == ANIRA_PHASE_AFTER_INFERENCE &&
                                 ctx.output_tensor(0, tensor) == ANIRA_OK &&
                                 tensor.data_f32() != nullptr;
        if (!as_promised) { m_counts->m_broken.fetch_add(1); }
        return ANIRA_OK;
    }
    anira_status post_process(anira::ProcessorContext& ctx) noexcept override {
        m_counts->m_post.fetch_add(1);
        anira::RingView ring;
        anira::Tensor tensor{};
        const bool as_promised =
            ctx.phase() == ANIRA_PHASE_POST_PROCESS && ctx.output_ring(0, ring) == ANIRA_OK &&
            ring && ctx.output_tensor(0, tensor) == ANIRA_OK && tensor.num_elements() == k_hop;
        if (!as_promised) {
            m_counts->m_broken.fetch_add(1);
            return ANIRA_ERROR_INTERNAL;
        }
        float* const samples = tensor.data_f32();
        for (size_t n = 0; n < k_hop; ++n) { samples[n] *= m_scale; }
        return anira::Processor::Prepared::post_process(ctx);
    }
    void reset(anira::ProcessorContext& ctx) noexcept override {
        m_counts->m_resets.fetch_add(1);
        m_counts->m_reset_continuity = ctx.continuity();
        // The role answers in RESET; a ring or a tensor would be refused, and recorded.
        anira::Role role = ANIRA_ROLE_FORCE32;
        const bool as_promised =
            ctx.phase() == ANIRA_PHASE_RESET && ctx.input_role(0, role) == ANIRA_OK &&
            role == ANIRA_ROLE_STREAMED && ctx.entry() < m_counts->m_num_entries;
        if (!as_promised) { m_counts->m_broken.fetch_add(1); }
    }

private:
    std::shared_ptr<PreparedCounts> m_counts;
    float m_scale;
};

/// The registration: the mask, the promise, the kinds, what init and prepare do, and the
/// counts of every Prepared it made, in prepare order.
class CountingProcessor : public anira::Processor {
public:
    explicit CountingProcessor(uint32_t mask) : m_mask(mask) {}

    uint32_t phases() const noexcept override { return m_mask; }
    /// Every phase by default: every body here allocates nothing and blocks on nothing, and a
    /// Hard contract takes a filled pre_process, post_process or reset only with its bit.
    uint32_t realtime_phases() const noexcept override { return m_realtime_phases; }

    void init(const anira::InitInfo& info) override {
        ++m_inited;
        m_init_log_level = info.log_level();
        m_init_realtime_threads = info.realtime_threads();
        m_init_context = info.context();
        if (m_init_throws) {
            throw anira::Error(ANIRA_ERROR_NOT_SUPPORTED, "the processor refuses");
        }
    }

    std::unique_ptr<anira::Processor::Prepared> prepare(const anira::PrepareInfo& info) override {
        ++m_prepared;
        auto counts = std::make_shared<PreparedCounts>();
        counts->m_handler = info.handler();
        counts->m_num_entries = info.num_entries();
        // The handler counts as prepared while its processor prepares: the getter answers.
        counts->m_num_entries_by_getter = anira_handler_num_entries(info.handler());
        counts->m_num_inputs = static_cast<uint32_t>(info.inputs().size());
        counts->m_num_outputs = static_cast<uint32_t>(info.outputs().size());
        counts->m_plans = info.report().num_plans();
        for (const anira_plan_ext& row : info.report().extensions(0)) {
            counts->m_consumers.emplace_back(row.consumer);
        }
        for (const char* name : info.input_names()) { counts->m_input_names.emplace_back(name); }
        counts->m_scratch.assign(info.num_entries(), -1.0F);
        m_counts.push_back(counts);
        switch (m_mode) {
            case PrepareMode::ThrowError:
                throw anira::Error(ANIRA_ERROR_CONFIG, "the processor refuses this plan");
            case PrepareMode::ThrowRuntimeError:
                throw std::runtime_error("the processor ran out of luck");
            case PrepareMode::ThrowInt:
                throw 7;  // no std::exception: what the trampoline must survive too
            case PrepareMode::ThrowBadAlloc: throw std::bad_alloc();
            case PrepareMode::ThrowDeadline:
                throw anira::Error(ANIRA_ERROR_DEADLINE, "past the deadline");
            case PrepareMode::ReturnNull: return nullptr;
            case PrepareMode::Ok: break;
        }
        return std::make_unique<CountingPrepared>(counts, m_scale);
    }
    void release() noexcept override { m_released.fetch_add(1); }
    std::span<const char* const> consumed_kinds() const noexcept override {
        return m_consumes_entry ? std::span<const char* const>(k_kinds)
                                : std::span<const char* const>{};
    }

    /// The counts of the latest prepare.
    PreparedCounts& last() const { return *m_counts.back(); }
    std::shared_ptr<PreparedCounts> last_shared() const { return m_counts.back(); }

    static constexpr std::array<const char*, 1> k_kinds{"model:entry"};

    uint32_t m_mask;
    uint32_t m_realtime_phases = anira::Processor::k_all_phases;
    float m_scale = 1.0F;
    bool m_consumes_entry = false;
    bool m_init_throws = false;
    PrepareMode m_mode = PrepareMode::Ok;
    std::atomic<int> m_released{0};
    int m_inited = 0;
    int m_prepared = 0;
    anira_log_level m_init_log_level = ANIRA_LOG_DEBUG;
    uint32_t m_init_realtime_threads = 0;
    const anira_context* m_init_context = nullptr;
    std::vector<std::shared_ptr<PreparedCounts>> m_counts;  ///< one per prepare, in order
};

/// A handler created through the C entry over a C++ pipeline, destroyed with the scope.
struct CHandler {
    CHandler(const anira_test::Context& context, const anira::Pipeline& pipe) {
        m_status = anira_handler_create(context.m_context, pipe.native(), &m_handler, &m_err);
    }
    ~CHandler() { anira_handler_destroy(m_handler); }
    CHandler(const CHandler&) = delete;
    CHandler& operator=(const CHandler&) = delete;
    CHandler(CHandler&&) = delete;
    CHandler& operator=(CHandler&&) = delete;

    anira_status prepare(const anira::ContractHandle& contract) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), &m_err);
    }
    void destroy() {
        anira_handler_destroy(m_handler);
        m_handler = nullptr;
    }

    anira_handler* m_handler = nullptr;
    anira_status m_status = ANIRA_OK;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// Drives `blocks` blocks of the ramp through a prepared mono float handler in lockstep and
/// appends both streams.
void drive(anira_handler* h, size_t blocks, std::vector<float>& in, std::vector<float>& out) {
    const std::array<int64_t, 2> extents{1, static_cast<int64_t>(k_hop)};
    for (size_t k = 0; k < blocks; ++k) {
        std::vector<float> block = anira_test::ramp(k + 1, k_hop);
        std::vector<float> result(k_hop, -1.0F);
        in.insert(in.end(), block.begin(), block.end());
        const Tensor source = Tensor::from_host(block.data(), ANIRA_DTYPE_F32, extents);
        const Tensor sink = Tensor::from_host(result.data(), ANIRA_DTYPE_F32, extents);
        const size_t prev = anira_test::available(h);
        size_t delivered = 0;
        ASSERT_EQ(anira_handler_process(h, &source, 0, &sink, 0, &delivered), ANIRA_OK);
        ASSERT_EQ(delivered, k_hop);
        anira_test::wait_for_block(h, prev);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        out.insert(out.end(), result.begin(), result.end());
    }
}

/// The output stream is the input behind the latency, times `scale`.
void expect_scaled_passthrough(anira_handler* h,
                               const std::vector<float>& in,
                               const std::vector<float>& out,
                               float scale) {
    const size_t latency = anira_handler_get_latency(h, 0);
    ASSERT_EQ(in.size(), out.size());
    for (size_t n = 0; n < out.size(); ++n) {
        const float wanted = n < latency ? 0.0F : scale * in[n - latency];
        ASSERT_EQ(out[n], wanted) << "sample " << n;
    }
}

}  // namespace

// A Processor subclass end to end through a C-created handler: every phase of the mask runs once
// per chunk on the handler's Prepared with the context its phase promises, "call super" is
// anira's default body, prepare sees the record (the handler, the report, the entry count, the
// templates and the names), consumed_kinds joins the walk as the consumer "processor", the Prepared
// dies with the handler, and the shared_ptr the pipeline took is given back exactly once, when
// the last carrier dies.
TEST(AbiCxx, AProcessorSubclassRunsItsPhasesThroughACHandler) {
    const anira_test::Context context;
    ModelConfig model = processor_stream_model();
    model.model_ext(0, anira::ext::Entry{"forward"});  // consumed by the processor alone
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_all_phases);
    processor->m_consumes_entry = true;
    processor->m_scale = 0.5F;
    EXPECT_EQ(processor.use_count(), 1);

    std::optional<anira::Pipeline> pipe;
    pipe.emplace();
    anira_test::add_passthrough(pipe->native());
    pipe->add_inference(model, {custom_row()});
    pipe->add_processor(processor);
    EXPECT_EQ(processor.use_count(), 2) << "the pipeline's carrier holds its own copy";

    CHandler handler(context, *pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(processor.use_count(), 2) << "the handler shares the pipeline's carrier";
    // realtime_phases() reached the descriptor, in the bits of the C phases.
    ASSERT_NE(handler.m_handler->m_pipeline.m_processor, nullptr);
    EXPECT_EQ(handler.m_handler->m_pipeline.m_processor->desc().realtime_phases,
              ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) |
                  ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
                  ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE) |
                  ANIRA_PHASE_BIT(ANIRA_PHASE_RESET));
    pipe.reset();  // the handler carries the processor alone now
    EXPECT_EQ(processor.use_count(), 2);
    EXPECT_EQ(processor->m_released.load(), 0);

    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(processor->m_prepared, 1);
    ASSERT_EQ(processor->m_counts.size(), 1U);
    const std::shared_ptr<PreparedCounts> counts = processor->last_shared();
    EXPECT_EQ(counts->m_handler, handler.m_handler);
    EXPECT_EQ(counts->m_num_entries, anira_handler_num_entries(handler.m_handler));
    EXPECT_EQ(counts->m_num_entries_by_getter, counts->m_num_entries);
    EXPECT_GT(counts->m_num_entries, 0U);
    EXPECT_EQ(counts->m_num_inputs, 1U);
    EXPECT_EQ(counts->m_num_outputs, 1U);
    ASSERT_EQ(counts->m_input_names.size(), 1U);
    EXPECT_EQ(counts->m_input_names[0], "in");
    EXPECT_EQ(counts->m_plans, 1U);
    ASSERT_EQ(counts->m_consumers.size(), 1U);
    EXPECT_EQ(counts->m_consumers[0], "processor");
    EXPECT_EQ(handler.m_handler->m_processor_prepared != nullptr, true)
        << "the Prepared is the C pointer";

    std::vector<float> in;
    std::vector<float> out;
    drive(handler.m_handler, 3, in, out);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    EXPECT_EQ(counts->m_pre.load(), 3);
    EXPECT_EQ(counts->m_before.load(), 3);
    EXPECT_EQ(counts->m_after.load(), 3);
    EXPECT_EQ(counts->m_post.load(), 3);
    EXPECT_EQ(counts->m_resets.load(), 1) << "the first chunk of the stream";
    EXPECT_EQ(counts->m_broken.load(), 0) << "a phase saw another context than its phase promises";
    // ProcessorContext::continuity(): the chunks count from 0 without a break; the reset, on no
    // chunk, reads 0 and none.
    for (uint32_t k = 0; k < 3; ++k) {
        EXPECT_EQ(counts->m_pre_continuity.at(k).sequence, k);
        EXPECT_FALSE(counts->m_pre_continuity.at(k).discontinuity) << "chunk " << k;
    }
    EXPECT_EQ(counts->m_reset_continuity.sequence, 0U);
    EXPECT_FALSE(counts->m_reset_continuity.discontinuity);
    expect_scaled_passthrough(handler.m_handler, in, out, 0.5F);
    EXPECT_FALSE(counts->m_deleted.load());

    handler.destroy();
    EXPECT_TRUE(counts->m_deleted.load()) << "the Prepared died with its handler";
    EXPECT_EQ(processor->m_released.load(), 1);
    EXPECT_EQ(processor.use_count(), 1) << "release deleted the carrier's copy";
}

// The mask decides, not the overrides: a processor of post_process alone leaves pre_process NULL
// in the descriptor, so anira's default pre_process keeps running (the stream arrives) and the
// processor's own pre_process, before_inference and after_inference are never called.
TEST(AbiCxx, APostOnlyProcessorLeavesTheDefaultPreProcessRunning) {
    const anira_test::Context context;
    const ModelConfig model = processor_stream_model();
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_post_process);
    processor->m_scale = 2.0F;
    anira::Pipeline pipe;
    pipe.add_inference(model, {custom_row()});
    pipe.add_processor(processor);
    anira_test::add_passthrough(pipe.native());
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;

    std::vector<float> in;
    std::vector<float> out;
    drive(handler.m_handler, 3, in, out);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    EXPECT_EQ(processor->last().m_pre.load(), 0);
    EXPECT_EQ(processor->last().m_before.load(), 0);
    EXPECT_EQ(processor->last().m_after.load(), 0);
    EXPECT_EQ(processor->last().m_post.load(), 3);
    EXPECT_EQ(processor->last().m_broken.load(), 0);
    expect_scaled_passthrough(handler.m_handler, in, out, 2.0F);

    // A processor of no phase at all is one of prepare and release: both defaults keep running.
    auto silent = std::make_shared<CountingProcessor>(0U);
    anira::Pipeline quiet;
    quiet.add_inference(model, {custom_row()});
    quiet.add_processor(silent);
    anira_test::add_passthrough(quiet.native());
    CHandler plain(context, quiet);
    ASSERT_EQ(plain.m_status, ANIRA_OK) << plain.m_err.message;
    ASSERT_EQ(plain.prepare(anira_test::explicit_contract()), ANIRA_OK) << plain.m_err.message;
    EXPECT_EQ(silent->m_prepared, 1);
    std::vector<float> plain_in;
    std::vector<float> plain_out;
    drive(plain.m_handler, 2, plain_in, plain_out);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(silent->last().m_pre.load() + silent->last().m_post.load(), 0);
    EXPECT_EQ(silent->last().m_resets.load(), 0) << "no k_reset, no pre or post: no reset slot";
    expect_scaled_passthrough(plain.m_handler, plain_in, plain_out, 1.0F);
}

// Under a Hard contract a processor of inference hooks alone runs nothing on the driver thread:
// it prepares without promising anything and its reset slot stays empty. One that names k_reset
// fills reset, which runs on the driver thread: refused without k_reset in realtime_phases (the
// hooks' bits do not cover it), with it its reset runs for the first chunk. A Prepared that
// overrides reset without k_reset in phases() is never reset, beside pre_process too: the slot
// stays NULL.
TEST(AbiCxx, AProcessorOfInferenceHooksAloneNeedsNoPromise) {
    const anira_test::Context context;
    const ModelConfig model = processor_stream_model();
    const auto prepared = [&](uint32_t mask, uint32_t realtime_phases) {
        auto processor = std::make_shared<CountingProcessor>(mask);
        processor->m_realtime_phases = realtime_phases;
        anira::Pipeline pipe;
        pipe.add_inference(model, {custom_row()});
        pipe.add_processor(processor);
        anira_test::add_passthrough(pipe.native());
        auto handler = std::make_unique<CHandler>(context, pipe);
        EXPECT_EQ(handler->m_status, ANIRA_OK) << handler->m_err.message;
        const anira_status status = handler->prepare(anira_test::explicit_contract());
        return std::make_pair(std::move(handler), std::make_pair(status, processor));
    };
    constexpr uint32_t k_hooks =
        anira::Processor::k_before_inference | anira::Processor::k_after_inference;
    {
        auto [handler, result] = prepared(k_hooks, 0U);
        ASSERT_EQ(result.first, ANIRA_OK) << handler->m_err.message;
        std::vector<float> in;
        std::vector<float> out;
        drive(handler->m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(result.second->last().m_before.load(), 2);
        EXPECT_EQ(result.second->last().m_resets.load(), 0) << "no reset slot";
    }
    {
        auto [handler, result] =
            prepared(anira::Processor::k_before_inference | anira::Processor::k_reset, k_hooks);
        EXPECT_EQ(result.first, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string_view(handler->m_err.message).find("the processor: reset is filled"),
                  std::string_view::npos)
            << handler->m_err.message;
        EXPECT_NE(std::string_view(handler->m_err.message).find("realtime_phases"),
                  std::string_view::npos)
            << handler->m_err.message;
    }
    {
        auto [handler, result] =
            prepared(anira::Processor::k_before_inference | anira::Processor::k_reset,
                     anira::Processor::k_before_inference | anira::Processor::k_reset);
        ASSERT_EQ(result.first, ANIRA_OK) << handler->m_err.message;
        std::vector<float> in;
        std::vector<float> out;
        drive(handler->m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(result.second->last().m_resets.load(), 1) << "k_reset: the first chunk";
    }
    {
        // CountingPrepared overrides reset, but the mask does not name it: the slot stays NULL
        // beside pre_process, and the promise of pre_process alone suffices.
        auto [handler, result] =
            prepared(anira::Processor::k_pre_process, anira::Processor::k_pre_process);
        ASSERT_EQ(result.first, ANIRA_OK) << handler->m_err.message;
        ASSERT_NE(handler->m_handler->m_pipeline.m_processor, nullptr);
        EXPECT_EQ(handler->m_handler->m_pipeline.m_processor->desc().reset, nullptr);
        std::vector<float> in;
        std::vector<float> out;
        drive(handler->m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(result.second->last().m_pre.load(), 2);
        EXPECT_EQ(result.second->last().m_resets.load(), 0) << "no k_reset: no reset slot";
    }
}

// Pipeline::add_processor refuses what it cannot describe, and a refused add keeps no copy of
// the processor.
TEST(AbiCxx, AddProcessorRefusesANullProcessorAndAnUnknownPhaseBit) {
    anira::Pipeline pipe;
    const Thrown null_processor =
        thrown_by([&] { pipe.add_processor(std::shared_ptr<anira::Processor>()); });
    EXPECT_TRUE(null_processor.m_thrown);
    EXPECT_EQ(null_processor.m_status, ANIRA_ERROR_INVALID_ARGUMENT);

    auto processor =
        std::make_shared<CountingProcessor>(anira::Processor::phase_bit(ANIRA_PHASE_INFERENCE));
    const Thrown bit = thrown_by([&] { pipe.add_processor(processor); });
    EXPECT_TRUE(bit.m_thrown);
    EXPECT_EQ(bit.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(bit.m_what.find("phases"), std::string::npos) << bit.m_what;
    EXPECT_EQ(processor.use_count(), 1);
    EXPECT_EQ(processor->m_released.load(), 0);

    // The C entry's own refusal: the copy made for the carrier dies with the throw, and
    // release is not called for an add that never happened.
    anira::Pipeline moved_from;
    const anira::Pipeline taken = std::move(moved_from);
    processor->m_mask = anira::Processor::k_pre_process;
    // A moved-from pipeline is a NULL anira_pipeline: the C entry refuses it.
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move) the point of the test
    const Thrown refused = thrown_by([&] { moved_from.add_processor(processor); });
    EXPECT_TRUE(refused.m_thrown);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(refused.m_what.find("NULL pipeline"), std::string::npos) << refused.m_what;
    EXPECT_EQ(processor.use_count(), 1);
    EXPECT_EQ(processor->m_released.load(), 0);
    EXPECT_NE(taken.native(), nullptr);
}

// A throw never crosses the C boundary: prepare of the handler fails with the status of an
// anira::Error, with ANIRA_ERROR_INTERNAL for anything else, the message names the processor, and
// what() reaches the log. A null Prepared is ANIRA_ERROR_INTERNAL too: nothing could run the
// phases. A refused prepare deletes nothing that was not returned, and unprepares nothing.
TEST(AbiCxx, AThrowingProcessorPrepareFailsTheHandlersPrepare) {
    const anira_test::Context context;
    anira_test::RecordCollector collector;
    const ModelConfig model = processor_stream_model();
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_post_process);
    anira::Pipeline pipe;
    pipe.add_inference(model, {custom_row()});
    pipe.add_processor(processor);
    anira_test::add_passthrough(pipe.native());
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    const anira::ContractHandle contract = anira_test::explicit_contract();

    processor->m_mode = PrepareMode::ThrowError;
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string_view(handler.m_err.message).find("the processor refused prepare"),
              std::string_view::npos)
        << handler.m_err.message;
    EXPECT_EQ(anira_handler_plan_report(handler.m_handler), nullptr) << "left unprepared";

    processor->m_mode = PrepareMode::ThrowRuntimeError;
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
    processor->m_mode = PrepareMode::ThrowInt;
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
    processor->m_mode = PrepareMode::ThrowDeadline;
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_DEADLINE);
    processor->m_mode = PrepareMode::ReturnNull;
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
    EXPECT_NE(std::string_view(handler.m_err.message).find("the processor refused prepare"),
              std::string_view::npos)
        << handler.m_err.message;
#ifdef ENABLE_LOGGING
    EXPECT_TRUE(
        collector.has("the processor's prepare threw: the processor refuses this plan", "native"));
    EXPECT_TRUE(collector.has("prepare threw: the processor ran out of luck", "native"));
    EXPECT_TRUE(collector.has("an exception that is no std::exception", "native"));
    EXPECT_TRUE(collector.has("the processor's prepare returned no Prepared", "native"));
#endif
    // Five refusals: nothing was returned, so nothing was deleted or unprepared.
    ASSERT_EQ(processor->m_counts.size(), 5U);
    for (const std::shared_ptr<PreparedCounts>& counts : processor->m_counts) {
        EXPECT_FALSE(counts->m_deleted.load());
    }

    processor->m_mode = PrepareMode::Ok;
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(processor->m_prepared, 6);
    std::vector<float> in;
    std::vector<float> out;
    drive(handler.m_handler, 2, in, out);
    ASSERT_FALSE(HasFatalFailure());
    expect_scaled_passthrough(handler.m_handler, in, out, 1.0F);
}

// Two pipelines that take one processor: a copy and a release per add.
TEST(AbiCxx, OneProcessorInTwoPipelinesIsReleasedOncePerAdd) {
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_after_inference);
    {
        anira::Pipeline first;
        anira::Pipeline second;
        first.add_processor(processor);
        second.add_processor(processor);
        EXPECT_EQ(processor.use_count(), 3);
        EXPECT_EQ(processor->m_released.load(), 0);
    }
    EXPECT_EQ(processor->m_released.load(), 2);
    EXPECT_EQ(processor.use_count(), 1);
}

// A pipeline holds one custom processor: the second add throws ANIRA_ERROR_INVALID_STATE, keeps no
// copy of the refused processor and never calls its release; the first processor is untouched.
TEST(AbiCxx, ASecondCustomProcessorIsRefused) {
    auto first = std::make_shared<CountingProcessor>(anira::Processor::k_post_process);
    auto second = std::make_shared<CountingProcessor>(anira::Processor::k_after_inference);
    anira::Pipeline pipe;
    pipe.add_processor(first);
    EXPECT_EQ(first.use_count(), 2);
    const Thrown refused = thrown_by([&] { pipe.add_processor(second); });
    EXPECT_TRUE(refused.m_thrown);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(refused.m_what.find("already has a processor"), std::string::npos) << refused.m_what;
    EXPECT_EQ(second.use_count(), 1);
    EXPECT_EQ(second->m_released.load(), 0);
    EXPECT_EQ(first.use_count(), 2);
    EXPECT_EQ(first->m_released.load(), 0);
}

// realtime_phases() is the processor's promise, per phase: without k_pre_process a processor
// that fills pre_process is refused at prepare under a Hard contract, naming the phase; a bit of
// no per-chunk phase is refused at add; with the promise the same processor runs.
TEST(AbiCxx, TheRealTimePromiseOfAProcessorIsCheckedAtPrepare) {
    const anira_test::Context context;
    const ModelConfig model = processor_stream_model();
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_pre_process);
    processor->m_realtime_phases = anira::Processor::k_post_process | anira::Processor::k_reset;
    {
        anira::Pipeline pipe;
        pipe.add_inference(model, {custom_row()});
        pipe.add_processor(processor);
        anira_test::add_passthrough(pipe.native());
        CHandler handler(context, pipe);
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_ERROR_CONFIG);
        EXPECT_NE(
            std::string_view(handler.m_err.message).find("the processor: pre_process is filled"),
            std::string_view::npos)
            << handler.m_err.message;
        EXPECT_NE(std::string_view(handler.m_err.message).find("realtime_phases"),
                  std::string_view::npos)
            << handler.m_err.message;
        EXPECT_TRUE(processor->m_counts.empty()) << "refused ahead of the processor's prepare";
    }
    // A bit of no per-chunk phase, beside a legal one: the engine call's, a lifecycle phase's.
    for (const anira_phase illegal : {ANIRA_PHASE_INFERENCE, ANIRA_PHASE_PREPARE}) {
        processor->m_realtime_phases =
            anira::Processor::k_pre_process | anira::Processor::phase_bit(illegal);
        anira::Pipeline pipe;
        const Thrown bit = thrown_by([&] { pipe.add_processor(processor); });
        EXPECT_TRUE(bit.m_thrown);
        EXPECT_EQ(bit.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_NE(bit.m_what.find("realtime_phases"), std::string::npos) << bit.m_what;
        EXPECT_EQ(processor.use_count(), 1);
    }
    processor->m_realtime_phases = processor->phases();  // read again by the next add
    {
        anira::Pipeline pipe;
        pipe.add_inference(model, {custom_row()});
        pipe.add_processor(processor);
        anira_test::add_passthrough(pipe.native());
        CHandler handler(context, pipe);
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        std::vector<float> in;
        std::vector<float> out;
        drive(handler.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(processor->last().m_pre.load(), 2);
        EXPECT_EQ(processor->last().m_broken.load(), 0)
            << "the entry is below the count prepare read";
        expect_scaled_passthrough(handler.m_handler, in, out, 1.0F);
    }
}

// One registration, two handlers from one pipeline: prepare returns a Prepared per handler, each
// with its own scratch (the chunks of one handler never land in the other's), the phases and the
// reset of a handler run on its own Prepared, reset is seen at every new stream, and every
// Prepared is deleted exactly once, at the re-prepare or the destroy of its handler; release
// fires after all of them.
TEST(AbiCxx, APreparedPerHandlerOwnsItsScratchAndDiesWithItsPrepare) {
    const anira_test::Context context;
    const ModelConfig model = processor_stream_model();
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_all_phases);
    std::optional<anira::Pipeline> pipe;
    pipe.emplace();
    anira_test::add_passthrough(pipe->native());
    pipe->add_inference(model, {custom_row()});
    pipe->add_processor(processor);
    CHandler first(context, *pipe);
    CHandler second(context, *pipe);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
    pipe.reset();
    const anira::ContractHandle contract = anira_test::explicit_contract();
    ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
    ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
    ASSERT_EQ(processor->m_counts.size(), 2U);
    const std::shared_ptr<PreparedCounts> of_first = processor->m_counts[0];
    const std::shared_ptr<PreparedCounts> of_second = processor->m_counts[1];
    EXPECT_EQ(of_first->m_handler, first.m_handler);
    EXPECT_EQ(of_second->m_handler, second.m_handler);
    EXPECT_NE(first.m_handler->m_processor_prepared, nullptr);
    EXPECT_NE(first.m_handler->m_processor_prepared, second.m_handler->m_processor_prepared);

    // Three chunks through the first handler, two through the second, on their own Prepared.
    std::vector<float> in_first;
    std::vector<float> out_first;
    std::vector<float> in_second;
    std::vector<float> out_second;
    drive(first.m_handler, 3, in_first, out_first);
    drive(second.m_handler, 2, in_second, out_second);
    ASSERT_FALSE(HasFatalFailure());
    expect_scaled_passthrough(first.m_handler, in_first, out_first, 1.0F);
    expect_scaled_passthrough(second.m_handler, in_second, out_second, 1.0F);
    EXPECT_EQ(of_first->m_pre.load(), 3);
    EXPECT_EQ(of_first->m_post.load(), 3);
    EXPECT_EQ(of_second->m_pre.load(), 2);
    EXPECT_EQ(of_second->m_post.load(), 2);
    EXPECT_EQ(of_first->m_broken.load() + of_second->m_broken.load(), 0);
    // Each scratch holds its own handler's chunks: the third block of the ramp went through the
    // first handler alone, so its first sample sits in the first scratch and in no other (one
    // shared scratch would hold it for both).
    const float third = anira_test::ramp(3, k_hop)[0];
    EXPECT_NE(std::ranges::find(of_first->m_scratch, third), of_first->m_scratch.end());
    EXPECT_EQ(std::ranges::find(of_second->m_scratch, third), of_second->m_scratch.end());
    // reset ran for the first chunk of each stream, and runs again after anira_handler_reset.
    EXPECT_EQ(of_first->m_resets.load(), 1);
    EXPECT_EQ(of_second->m_resets.load(), 1);
    anira_handler_reset(first.m_handler);
    std::vector<float> in_again;
    std::vector<float> out_again;
    drive(first.m_handler, 1, in_again, out_again);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(of_first->m_resets.load(), 2);
    EXPECT_EQ(of_second->m_resets.load(), 1);
    // A re-prepare of the first handler: its Prepared dies once and a new one takes over; the
    // second handler's lives on.
    ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
    ASSERT_EQ(processor->m_counts.size(), 3U);
    EXPECT_TRUE(of_first->m_deleted.load());
    EXPECT_FALSE(of_second->m_deleted.load());
    EXPECT_FALSE(processor->m_counts[2]->m_deleted.load());
    EXPECT_EQ(first.m_handler->m_processor_prepared != nullptr, true);
    EXPECT_EQ(processor->m_prepared, 3);
    // The destroy of each handler deletes its Prepared; release fires after the last.
    first.destroy();
    EXPECT_TRUE(processor->m_counts[2]->m_deleted.load());
    EXPECT_FALSE(of_second->m_deleted.load());
    EXPECT_EQ(processor->m_released.load(), 0);
    second.destroy();
    EXPECT_TRUE(of_second->m_deleted.load());
    EXPECT_EQ(processor->m_released.load(), 1);
    EXPECT_EQ(processor.use_count(), 1);
}

namespace {

/// pre_process over an int16 input ring, written with the typed RingView: one hop of int16 out
/// of the ring, float32 into the model tensor. Nothing in anira converts. The scratch is the
/// Prepared's, one per handler.
class Int16InputPrepared final : public anira::Processor::Prepared {
public:
    anira_status pre_process(anira::ProcessorContext& ctx) noexcept override {
        anira::Tensor tensor{};
        const anira_status exposed = ctx.input_tensor(0, tensor);
        if (exposed != ANIRA_OK) { return exposed; }
        anira::RingView ring;
        const anira_status has_ring = ctx.input_ring(0, ring);
        if (has_ring != ANIRA_OK) { return has_ring; }
        float* const samples = tensor.data_f32();
        if (samples == nullptr || ring.dtype() != ANIRA_DTYPE_I16) { return ANIRA_ERROR_CONFIG; }
        if (ring.pop_block(0, std::span<int16_t>(m_scratch)) != k_hop) {
            return ANIRA_ERROR_INTERNAL;
        }
        for (size_t n = 0; n < k_hop; ++n) {
            samples[n] = static_cast<float>(m_scratch[n]) / 32768.0F;
        }
        return ANIRA_OK;
    }

private:
    std::array<int16_t, k_hop> m_scratch{};
};

class Int16InputProcessor final : public anira::Processor {
public:
    uint32_t phases() const noexcept override { return k_pre_process; }
    uint32_t realtime_phases() const noexcept override { return phases(); }
    std::unique_ptr<anira::Processor::Prepared> prepare(
        const anira::PrepareInfo& /*info*/) override {
        return std::make_unique<Int16InputPrepared>();
    }
};

}  // namespace

// The typed RingView calls on an int16 ring: the element type is the dtype the C entry is told,
// so int16_t moves and float is refused (0, nothing moved); a span too short for the windows
// of pop_windows is refused by the view; a view of no ring answers 0 to everything.
TEST(AbiCxx, RingViewIsTypedByItsElement) {
    anira::RingBuffer words;
    ASSERT_TRUE(words.initialize_with_positions(1, 16, ANIRA_DTYPE_I16));
    anira::RingView ring(&words);
    ASSERT_TRUE(ring);
    EXPECT_EQ(ring.native(), &words);
    EXPECT_EQ(ring.dtype(), ANIRA_DTYPE_I16);
    EXPECT_EQ(ring.num_channels(), 1U);

    const std::array<int16_t, 4> in{-3, 7, 32767, -32768};
    EXPECT_EQ(ring.push_block(0, std::span<const int16_t>(in)), 4U);
    EXPECT_EQ(ring.available(0), 4U);
    std::array<int16_t, 4> out{};
    EXPECT_EQ(ring.pop_block(0, std::span<int16_t>(out).first(2)), 2U);
    EXPECT_EQ(out[0], -3);
    EXPECT_EQ(out[1], 7);
    EXPECT_EQ(ring.available_past(0), 2U);
    EXPECT_EQ(ring.peek_past_block(0, std::span<int16_t>(out).first(2)), 2U);
    EXPECT_EQ(out[1], 7) << "the element popped last is the last of the history";

    // Two windows of [1 old, 1 new] behind an offset of 1: {7, 32767} and {32767, -32768}.
    std::array<int16_t, 5> windows{};
    EXPECT_EQ(ring.pop_windows(0, std::span<int16_t>(windows).first(4), 1, 1, 1, 2), 0U)
        << "a span too short for offset + num_batches * (num_new + num_old)";
    EXPECT_EQ(ring.available(0), 2U) << "a refused pop pops nothing";
    EXPECT_EQ(ring.pop_windows(0, std::span<int16_t>(windows), 1, 1, 1, 2), 4U);
    EXPECT_EQ(windows, (std::array<int16_t, 5>{0, 7, 32767, 32767, -32768}));

    const int16_t fill = -5;
    EXPECT_EQ(ring.push_fill(0, fill, 3), 3U);
    EXPECT_EQ(ring.discard(0, 1), 1U);
    EXPECT_EQ(ring.pop_block(0, std::span<int16_t>(out).first(2)), 2U);
    EXPECT_EQ(out[0], -5);

    // Nothing converts: a float call on the int16 ring moves nothing, in either direction.
    std::array<float, 4> floats{-1.0F, -1.0F, -1.0F, -1.0F};
    EXPECT_EQ(ring.push_fill(0, fill, 4), 4U);
    EXPECT_EQ(ring.pop_block(0, std::span<float>(floats)), 0U);
    EXPECT_EQ(ring.peek_past_block(0, std::span<float>(floats)), 0U);
    EXPECT_EQ(ring.push_block(0, std::span<const float>(floats)), 0U);
    EXPECT_EQ(ring.push_fill(0, 1.0F, 4), 0U);
    EXPECT_EQ(floats[0], -1.0F);
    EXPECT_EQ(ring.available(0), 4U);

    anira::RingView none;
    EXPECT_FALSE(none);
    EXPECT_EQ(none.native(), nullptr);
    EXPECT_EQ(none.dtype(), 0U);
    EXPECT_EQ(none.num_channels(), 0U);
    EXPECT_EQ(none.available(0) + none.available_past(0) + none.discard(0, 1), 0U);
    EXPECT_EQ(none.pop_block(0, std::span<int16_t>(out)), 0U);
    EXPECT_EQ(none.push_block(0, std::span<const int16_t>(in)), 0U);
}

// The same view inside a processor, end to end: an int16 ring declared on the contract needs a
// processor that fills pre_process, and the C++ processor's mask is what satisfies prepare.
TEST(AbiCxx, AnInt16RingThroughAConvertingProcessor) {
    const anira_test::Context context;
    const ModelConfig model = processor_stream_model();
    // ZEROS: BYPASS would copy the int16 input ring into the float32 output ring.
    anira::ContractHandle contract =
        anira_test::explicit_contract(anira_test::k_block, anira_test::k_rate, ANIRA_MISS_ZEROS);
    contract.hard_ring_dtype("in", ANIRA_DTYPE_I16);

    anira::Pipeline pipe;
    pipe.add_inference(model, {custom_row()});
    pipe.add_processor(std::make_shared<Int16InputProcessor>());
    anira_test::add_passthrough(pipe.native());
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    anira_handler* h = handler.m_handler;
    const size_t latency = anira_handler_get_latency(h, 0);

    std::vector<int16_t> in_stream;
    std::vector<float> out_stream;
    const std::array<int64_t, 2> extents{1, static_cast<int64_t>(k_hop)};
    for (size_t k = 0; k < 3; ++k) {
        std::array<int16_t, k_hop> in{};
        for (size_t n = 0; n < k_hop; ++n) {
            in.at(n) = static_cast<int16_t>(static_cast<int>((k * k_hop) + n) - 700);
        }
        in_stream.insert(in_stream.end(), in.begin(), in.end());
        std::array<float, k_hop> out{};
        const Tensor source = Tensor::from_host(in.data(), ANIRA_DTYPE_I16, extents);
        const Tensor sink = Tensor::from_host(out.data(), ANIRA_DTYPE_F32, extents);
        const size_t prev = anira_test::available(h);
        size_t delivered = 0;
        ASSERT_EQ(anira_handler_process(h, &source, 0, &sink, 0, &delivered), ANIRA_OK);
        anira_test::wait_for_block(h, prev);
        ASSERT_FALSE(HasFatalFailure());
        out_stream.insert(out_stream.end(), out.begin(), out.end());
    }
    EXPECT_EQ(anira_handler_rt_error(h), ANIRA_OK);
    for (size_t n = 0; n < out_stream.size(); ++n) {
        const float wanted =
            n < latency ? 0.0F : static_cast<float>(in_stream.at(n - latency)) / 32768.0F;
        ASSERT_EQ(out_stream.at(n), wanted) << "sample " << n;
    }
}

// TensorSpec::state_source is the C setter: the pairing lands in the model's JSON on the input
// spec alone and survives the round trip byte for byte; the setter's refusals throw.
TEST(AbiCxx, StateSourceRoundTripsThroughToJson) {
    ModelConfig model;
    model.add_model_path(anira_test::k_custom, "custom-processor");
    model.input(streamed("in"));
    model.input(TensorSpec("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE)
                    .axis(0, ANIRA_AXIS_ANY, 2)
                    .state_source("state_out"));
    model.output(streamed("out"));
    model.output(
        TensorSpec("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE).axis(0, ANIRA_AXIS_ANY, 2));

    const std::string text = model.to_json();
    EXPECT_NE(text.find("\"state_source\": \"state_out\""), std::string::npos) << text;
    EXPECT_EQ(text.find("\"state_source\""), text.rfind("\"state_source\""))
        << "stated once, on the input";
    EXPECT_EQ(ModelConfig::from_json(text).to_json(), text);

    // A second call replaces the name.
    TensorSpec spec("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    spec.state_source("first").state_source("second");
    ModelConfig renamed;
    renamed.input(spec);
    EXPECT_NE(renamed.to_json().find("\"state_source\": \"second\""), std::string::npos);

    const Thrown empty = thrown_by([&] { spec.state_source(""); });
    EXPECT_TRUE(empty.m_thrown);
    EXPECT_EQ(empty.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(empty.m_what.find("anira_tensor_spec_set_state_source"), std::string::npos)
        << empty.m_what;
    const Thrown role = thrown_by([] { streamed("in").state_source("state_out"); });
    EXPECT_TRUE(role.m_thrown);
    EXPECT_EQ(role.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
}

// ---- engines -----------------------------------------------------------------------------------
//
// process and reset of an Engine::Prepared run on an inference thread: the test engines hold no
// gtest assertion there, allocate nothing and write atomics the test reads once the block's
// inference was collected. The stream runs in lockstep, one block and then the wait.

namespace {

/// The id the C++ engine is registered under, and the path of its row, which names no file:
/// anira never opens a registered row's path.
constexpr const char* k_cxx_engine_id = "org.example.cxx";
constexpr const char* k_cxx_never_opened = "never-opened.bin";

/// The mono stream of the processor tests, on one model entry the registered C++ engine serves.
ModelConfig engine_stream_model() {
    ModelConfig model;
    model.add_model_path(k_cxx_engine_id, k_cxx_never_opened);
    model.input(streamed("in", static_cast<int64_t>(k_hop)));
    model.output(streamed("out", static_cast<int64_t>(k_hop)));
    return model;
}

/// What one loaded model of a CountingEngine read at load, kept by the registration beyond the
/// Loaded's life (anira deletes the Loaded at unload; the test reads afterwards).
struct EngineLoadCounts {
    uint32_t m_row = 0;
    uint32_t m_model_count = 0;
    anira::EngineKind m_engine = ANIRA_ENGINE_FORCE32;
    std::string m_engine_id;
    std::string m_path;
    std::size_t m_num_bytes = 0;
    uint32_t m_instances = 0;
    anira::Provider m_provider = ANIRA_PROVIDER_CPU;
    std::string m_provider_id;
    std::vector<std::string> m_input_names;
    std::vector<std::string> m_output_names;
    std::vector<Tensor> m_inputs;   ///< the templates
    std::vector<Tensor> m_outputs;  ///< the templates
    std::atomic<bool> m_unloaded{false};
};

/// What one prepared handle of a CountingEngine saw at prepare and did on the inference
/// threads, kept by the registration beyond the Prepared's life (anira deletes the Prepared at
/// unprepare; the test reads afterwards).
struct EnginePreparedCounts {
    // The record, read at prepare: the processor's.
    anira_handler* m_handler = nullptr;
    uint32_t m_num_entries = 0;
    bool m_exclusive = false;
    bool m_own_executor = false;  ///< PrepareInfo::own_executor
    std::size_t m_num_inputs = 0;
    std::size_t m_num_outputs = 0;
    // What the inference threads saw.
    std::atomic<int> m_processed{0};
    std::atomic<int> m_resets{0};
    std::atomic<int> m_broken{0};  ///< a context unlike the records promise
    std::atomic<uint32_t> m_max_instance{0};
    std::atomic<bool> m_deleted{false};
    /// The context reset saw, cleared by the process that follows; whether that process ran on
    /// the same context.
    std::atomic<const anira_engine_ctx*> m_pending_reset{nullptr};
    std::atomic<int> m_process_after_reset_same_ctx{0};
    std::atomic<int> m_process_after_reset_other_ctx{0};
    /// What EngineContext::continuity() answered in the first calls, by the order they counted.
    std::array<anira::Continuity, 8> m_continuity{};
};

/// Whether `tensor` is `expected` in dtype, rank and extents.
bool same_shape(const anira_tensor& tensor, const anira_tensor& expected) {
    if (tensor.dtype != expected.dtype || tensor.ndim != expected.ndim) { return false; }
    for (uint32_t axis = 0; axis < expected.ndim && axis < ANIRA_MAX_RANK; ++axis) {
        if (tensor.shape[axis] != expected.shape[axis]) { return false; }
    }
    return true;
}

/// The Prepared of one handler: process multiplies the first input into the first output by
/// `gain`, checking every call against the records its load and its prepare kept (the loaded
/// pointer of the context is the Loaded, a call on the handle's own executor carries the flag
/// and instance 0 and only where own_executor asked for one, any other call an instance below
/// the count); reset counts itself and notes
/// its context, so that the process behind it can say whether it ran on the same one.
class GainPrepared final : public anira::Engine::Prepared {
public:
    GainPrepared(std::shared_ptr<EnginePreparedCounts> counts,
                 std::shared_ptr<EngineLoadCounts> load,
                 const anira::Engine::Loaded* loaded,
                 float gain)
        : m_counts(std::move(counts)), m_load(std::move(load)), m_loaded(loaded), m_gain(gain) {}
    ~GainPrepared() override { m_counts->m_deleted.store(true); }
    GainPrepared(const GainPrepared&) = delete;
    GainPrepared& operator=(const GainPrepared&) = delete;
    GainPrepared(GainPrepared&&) = delete;
    GainPrepared& operator=(GainPrepared&&) = delete;

    anira_status process(anira::EngineContext& ctx) noexcept override {
        const auto call = static_cast<size_t>(m_counts->m_processed.fetch_add(1));
        if (call < m_counts->m_continuity.size()) {
            m_counts->m_continuity.at(call) = ctx.continuity();
        }
        if (const anira_engine_ctx* reset_ctx = m_counts->m_pending_reset.exchange(nullptr)) {
            if (reset_ctx == ctx.native()) {
                m_counts->m_process_after_reset_same_ctx.fetch_add(1);
            } else {
                m_counts->m_process_after_reset_other_ctx.fetch_add(1);
            }
        }
        const std::span<const Tensor> inputs = ctx.inputs();
        const std::span<Tensor> outputs = ctx.outputs();
        // A call on the handle's own executor only where its prepare asked for one.
        const bool own = ctx.own_executor();
        const bool instance_as_promised =
            own ? ctx.instance() == 0 && ctx.flags() == ANIRA_ENGINE_CALL_OWN_EXECUTOR
                : ctx.instance() < m_load->m_instances && ctx.flags() == 0;
        bool as_promised = ctx.native() != nullptr && ctx.loaded() == m_loaded &&
                           (!own || m_counts->m_own_executor) && instance_as_promised &&
                           ctx.ticket() == ANIRA_TICKET_INVALID &&
                           inputs.size() == m_load->m_inputs.size() &&
                           outputs.size() == m_load->m_outputs.size();
        for (size_t i = 0; as_promised && i < inputs.size(); ++i) {
            as_promised = same_shape(inputs[i], m_load->m_inputs[i]);
        }
        for (size_t i = 0; as_promised && i < outputs.size(); ++i) {
            as_promised = same_shape(outputs[i], m_load->m_outputs[i]);
        }
        if (!as_promised) {
            m_counts->m_broken.fetch_add(1);
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        uint32_t seen = m_counts->m_max_instance.load();
        while (ctx.instance() > seen &&
               !m_counts->m_max_instance.compare_exchange_weak(seen, ctx.instance())) {}
        const float* const in = inputs[0].data_f32();
        float* const out = outputs[0].data_f32();
        if (in == nullptr || out == nullptr) {
            m_counts->m_broken.fetch_add(1);
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const size_t count = std::min(inputs[0].num_elements(), outputs[0].num_elements());
        for (size_t n = 0; n < count; ++n) { out[n] = in[n] * m_gain; }
        return ANIRA_OK;
    }
    void reset(anira::EngineContext& ctx) noexcept override {
        m_counts->m_resets.fetch_add(1);
        if (ctx.inputs().size() != m_load->m_inputs.size() || !m_counts->m_exclusive ||
            !ctx.own_executor()) {
            m_counts->m_broken.fetch_add(1);
        }
        m_counts->m_pending_reset.store(ctx.native());
    }

private:
    std::shared_ptr<EnginePreparedCounts> m_counts;
    std::shared_ptr<EngineLoadCounts> m_load;
    const anira::Engine::Loaded* m_loaded;
    float m_gain;
};

/// Where a CountingEngine applies its PrepareMode: at load (the registration's) or at prepare
/// (the Loaded's).
enum class ThrowAt : uint8_t { Load, Prepare };

class CountingEngine;

/// The Loaded of one loaded model: the record it read, and the Prepared it makes per handler.
class CountingLoaded final : public anira::Engine::Loaded {
public:
    CountingLoaded(CountingEngine& engine, std::shared_ptr<EngineLoadCounts> counts)
        : m_engine(&engine), m_counts(std::move(counts)) {}
    ~CountingLoaded() override { m_counts->m_unloaded.store(true); }
    CountingLoaded(const CountingLoaded&) = delete;
    CountingLoaded& operator=(const CountingLoaded&) = delete;
    CountingLoaded(CountingLoaded&&) = delete;
    CountingLoaded& operator=(CountingLoaded&&) = delete;

    std::unique_ptr<anira::Engine::Prepared> prepare(const anira::PrepareInfo& info) override;
    anira::EngineEdge edge(bool is_input,
                           uint32_t slot,
                           const anira::EngineEdge& provider_rule) const override;

private:
    CountingEngine* m_engine;
    std::shared_ptr<EngineLoadCounts> m_counts;
};

/// The registration: the promise, the kinds, what init, load and prepare do, and the counts of
/// every Loaded and every Prepared it made, in order.
class CountingEngine : public anira::Engine {
public:
    CountingEngine() : anira::Engine(k_cxx_engine_id) {}
    explicit CountingEngine(std::string id) : anira::Engine(std::move(id)) {}
    uint32_t flags() const noexcept override { return m_flags; }
    std::span<const char* const> consumed_kinds() const noexcept override {
        return m_consumes_entry ? std::span<const char* const>(k_kinds)
                                : std::span<const char* const>{};
    }
    std::span<const char* const> providers() const noexcept override { return m_providers; }
    std::uint64_t query(const anira::InitInfo& info) const override {
        ++m_queried;
        m_query_context = info.context();
        if (m_query_throws) { throw anira::Error(ANIRA_ERROR_DEVICE, "no device here"); }
        return m_available;
    }

    void init(const anira::InitInfo& info) override {
        ++m_inited;
        m_init_log_level = info.log_level();
        m_init_realtime_threads = info.realtime_threads();
        m_init_context = info.context();
        if (m_init_throws) { throw anira::Error(ANIRA_ERROR_NOT_SUPPORTED, "the engine refuses"); }
    }

    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& info) override {
        ++m_loaded;
        auto counts = std::make_shared<EngineLoadCounts>();
        counts->m_row = info.row();
        counts->m_model_count = info.model_count();
        counts->m_engine = info.model_engine(info.row()).kind;
        counts->m_engine_id = std::string(info.model_engine(info.row()).id);
        counts->m_path = std::string(info.model_path(info.row()));
        counts->m_num_bytes = info.model_bytes(info.row()).size();
        counts->m_instances = info.instances();
        counts->m_provider = info.provider().kind;
        counts->m_provider_id = std::string(info.provider().id);
        for (const char* name : info.input_names()) { counts->m_input_names.emplace_back(name); }
        for (const char* name : info.output_names()) { counts->m_output_names.emplace_back(name); }
        counts->m_inputs.assign(info.inputs().begin(), info.inputs().end());
        counts->m_outputs.assign(info.outputs().begin(), info.outputs().end());
        m_loads.push_back(counts);
        if (m_throw_at == ThrowAt::Load && refuse()) { return nullptr; }
        return std::make_unique<CountingLoaded>(*this, counts);
    }
    void release() noexcept override { m_released.fetch_add(1); }

    /// Applies m_mode: throws, or says whether to return null.
    bool refuse() const {
        switch (m_mode) {
            case PrepareMode::ThrowError:
                throw anira::Error(ANIRA_ERROR_CONFIG, "the engine refuses this model");
            case PrepareMode::ThrowRuntimeError:
                throw std::runtime_error("the engine ran out of luck");
            case PrepareMode::ThrowInt:
                throw 7;  // no std::exception: what the trampoline must survive too
            case PrepareMode::ThrowBadAlloc: throw std::bad_alloc();
            case PrepareMode::ThrowDeadline:
                throw anira::Error(ANIRA_ERROR_DEADLINE, "past the deadline");
            case PrepareMode::ReturnNull: return true;
            case PrepareMode::Ok: break;
        }
        return false;
    }

    /// The counts of the latest load, and of the latest prepare.
    std::shared_ptr<EngineLoadCounts> last_load() const { return m_loads.back(); }
    std::shared_ptr<EnginePreparedCounts> last() const { return m_counts.back(); }

    static constexpr std::array<const char*, 1> k_kinds{"model:entry"};

    uint32_t m_flags = 0;
    float m_gain = 1.0F;
    bool m_consumes_entry = false;
    std::vector<const char*> m_providers;           ///< what providers() answers
    std::uint64_t m_available = ~std::uint64_t{0};  ///< what available() answers
    bool m_query_throws = false;
    mutable int m_queried = 0;
    mutable const anira_context* m_query_context = nullptr;
    bool m_init_throws = false;
    /// What the Loaded states for its outputs (Engine::Loaded::edge); unset: the provider rule.
    std::optional<anira_edge_class> m_output_edge;
    /// The (is_input, slot) of every edge question, in order, and the provider rule each came
    /// with.
    mutable std::vector<std::pair<bool, uint32_t>> m_edges_asked;
    mutable std::vector<anira_edge_class> m_rules_seen;
    mutable std::vector<std::string> m_rule_reasons_seen;  ///< "" for no reason
    PrepareMode m_mode = PrepareMode::Ok;
    ThrowAt m_throw_at = ThrowAt::Prepare;
    std::atomic<int> m_released{0};
    int m_inited = 0;
    int m_loaded = 0;
    int m_prepared = 0;
    anira_log_level m_init_log_level = ANIRA_LOG_DEBUG;
    uint32_t m_init_realtime_threads = 0;
    const anira_context* m_init_context = nullptr;
    std::vector<std::shared_ptr<EngineLoadCounts>> m_loads;       ///< one per load, in order
    std::vector<std::shared_ptr<EnginePreparedCounts>> m_counts;  ///< one per prepare, in order
};

anira::EngineEdge CountingLoaded::edge(bool is_input,
                                       uint32_t slot,
                                       const anira::EngineEdge& provider_rule) const {
    m_engine->m_edges_asked.emplace_back(is_input, slot);
    m_engine->m_rules_seen.push_back(provider_rule.edge_class);
    m_engine->m_rule_reasons_seen.emplace_back(
        provider_rule.reason != nullptr ? provider_rule.reason : "");
    if (is_input || !m_engine->m_output_edge.has_value()) { return provider_rule; }
    return {.edge_class = *m_engine->m_output_edge,
            .reason = "org.example.cxx: copies its outputs"};
}

std::unique_ptr<anira::Engine::Prepared> CountingLoaded::prepare(const anira::PrepareInfo& info) {
    ++m_engine->m_prepared;
    auto counts = std::make_shared<EnginePreparedCounts>();
    counts->m_handler = info.handler();
    counts->m_num_entries = info.num_entries();
    counts->m_exclusive = info.exclusive();
    counts->m_own_executor = info.own_executor();
    counts->m_num_inputs = info.inputs().size();
    counts->m_num_outputs = info.outputs().size();
    m_engine->m_counts.push_back(counts);
    if (m_engine->m_throw_at == ThrowAt::Prepare && m_engine->refuse()) { return nullptr; }
    return std::make_unique<GainPrepared>(counts, m_counts, this, m_engine->m_gain);
}

}  // namespace

// An Engine's statement of its edges (Engine::Loaded::edge): asked once per slot right after
// load, inputs first, with the provider rule's edge (zero-copy on the CPU path), which the base
// keeps. A Loaded that copies its outputs says ANIRA_EDGE_COPY: the output row reads it,
// moved by the engine, with the reason; the input row keeps the rule. The contract's edge cost
// reads it as a built-in engine's: under ANIRA_EDGE_ZERO_COPY nothing is left.
TEST(AbiCxx, AnEngineStatesItsEdges) {
    const anira_test::Context context;
    auto engine = std::make_shared<CountingEngine>();
    engine->m_output_edge = ANIRA_EDGE_COPY;
    anira::Pipeline pipe;
    pipe.add_engine(engine);
    pipe.add_inference(engine_stream_model());
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(engine->m_edges_asked,
              (std::vector<std::pair<bool, uint32_t>>{{true, 0}, {false, 0}}));
    EXPECT_EQ(engine->m_rules_seen,
              (std::vector<anira_edge_class>{ANIRA_EDGE_ZERO_COPY, ANIRA_EDGE_ZERO_COPY}));
    const anira::PlanReport report(anira_handler_plan_report(handler.m_handler));
    const std::vector<anira_plan_slot> inputs = report.slots(0, true);
    const std::vector<anira_plan_slot> outputs = report.slots(0, false);
    ASSERT_EQ(inputs.size(), 1U);
    ASSERT_EQ(outputs.size(), 1U);
    EXPECT_EQ(inputs[0].edge_class, static_cast<uint32_t>(ANIRA_EDGE_ZERO_COPY));
    EXPECT_EQ(inputs[0].moved_by, static_cast<uint32_t>(ANIRA_MOVER_NONE));
    EXPECT_EQ(inputs[0].reason, nullptr);
    EXPECT_EQ(outputs[0].edge_class, static_cast<uint32_t>(ANIRA_EDGE_COPY));
    EXPECT_EQ(outputs[0].moved_by, static_cast<uint32_t>(ANIRA_MOVER_ENGINE));
    ASSERT_NE(outputs[0].reason, nullptr);
    EXPECT_STREQ(outputs[0].reason, "org.example.cxx: copies its outputs");

    anira::ContractHandle strict = anira_test::explicit_contract();
    strict.edge_cost(ANIRA_EDGE_ZERO_COPY);
    EXPECT_EQ(handler.prepare(strict), ANIRA_ERROR_EDGE_UNREACHABLE);
    EXPECT_NE(std::strstr(handler.m_err.message,
                          "output 0 'out': edge copy, moved by the engine "
                          "(org.example.cxx: copies its outputs)"),
              nullptr)
        << handler.m_err.message;
}

// On a device provider (CUDA of a fake machine, memory of its own) Engine::Loaded::edge is asked
// with the provider rule of each slot's direction: the same class and mover, the input's reason
// the upload, the output's the readback. The base keeps the rule, so the plan's slot rows read
// the same per direction.
TEST(AbiCxx, AnEngineIsAskedWithTheRuleOfEachSlotsDirection) {
    anira_test::FakeMachine machine;
    machine.set(
        anira::platform::DeviceApi::Cuda,
        anira_test::fake_devices({anira_test::fake_device("Fake RTX", ANIRA_MEMORY_DEDICATED)}));
    const anira_test::Context context;
    auto engine = std::make_shared<CountingEngine>();
    engine->m_providers = {"cuda"};
    anira::Pipeline pipe;
    pipe.add_engine(engine);
    pipe.add_inference(engine_stream_model(),
                       {anira::BackendId{.struct_size = sizeof(anira::BackendId),
                                         .engine = ANIRA_ENGINE_CUSTOM,
                                         .provider = ANIRA_PROVIDER_CUDA,
                                         .engine_id = k_cxx_engine_id,
                                         .provider_id = nullptr}});
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    const std::string device =
        "the provider's device computes in memory of its own (CUDA device "
        "0 'Fake RTX': fake): its runtime ";
    const std::string upload = device + "moves the slot across the bus to the device, per call";
    const std::string readback = device + "reads the results back across the bus, per call";
    EXPECT_EQ(engine->m_edges_asked,
              (std::vector<std::pair<bool, uint32_t>>{{true, 0}, {false, 0}}));
    EXPECT_EQ(engine->m_rules_seen,
              (std::vector<anira_edge_class>{ANIRA_EDGE_DEDICATED_TRANSFER,
                                             ANIRA_EDGE_DEDICATED_TRANSFER}));
    EXPECT_EQ(engine->m_rule_reasons_seen, (std::vector<std::string>{upload, readback}));
    const anira::PlanReport report(anira_handler_plan_report(handler.m_handler));
    const std::vector<anira_plan_slot> inputs = report.slots(0, true);
    const std::vector<anira_plan_slot> outputs = report.slots(0, false);
    ASSERT_EQ(inputs.size(), 1U);
    ASSERT_EQ(outputs.size(), 1U);
    for (const anira_plan_slot* row : {&inputs[0], &outputs[0]}) {
        EXPECT_EQ(row->edge_class, static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER));
        EXPECT_EQ(row->moved_by, static_cast<uint32_t>(ANIRA_MOVER_ENGINE));
        ASSERT_NE(row->reason, nullptr);
    }
    EXPECT_EQ(inputs[0].reason, upload);
    EXPECT_EQ(outputs[0].reason, readback);
}

// An Engine subclass end to end through a C-created handler: add_engine hands the
// object's C engine a copy of the shared_ptr, a handler created from the pipeline carries it
// on, init sees the facts of the core, load sees its record (the row, the variant's facts
// through the getters, the templates, the names, one instance), prepare sees the processor's
// record (the handler, its entry count, not exclusive), every block goes through process with
// the context the records promise, the flags and the consumed kinds reach the plan report under
// the engine's id, the Prepared and the Loaded die with the handler, and the shared_ptr is
// given back exactly once, when the last reference to the C engine dies.
TEST(AbiCxx, AnEngineSubclassRunsThroughACHandler) {
    const anira_test::Context context;
    ModelConfig model = engine_stream_model();
    model.model_ext(0, anira::ext::Entry{"forward"});  // consumed by the engine alone
    auto engine = std::make_shared<CountingEngine>();
    engine->m_gain = 0.5F;
    engine->m_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE;
    engine->m_consumes_entry = true;
    EXPECT_EQ(engine.use_count(), 1);

    std::optional<anira::Pipeline> pipe;
    pipe.emplace();
    pipe->add_engine(engine);
    EXPECT_EQ(engine.use_count(), 2) << "the object's C engine holds its own copy";
    pipe->add_inference(model);
    CHandler handler(context, *pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(engine.use_count(), 2) << "the handler shares the pipeline's C engine";
    pipe.reset();  // the handler carries the engine alone now
    EXPECT_EQ(engine.use_count(), 2);
    EXPECT_EQ(engine->m_released.load(), 0);

    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(engine->m_inited, 1);
    EXPECT_EQ(engine->m_loaded, 1);
    EXPECT_EQ(engine->m_prepared, 1);
    EXPECT_EQ(engine->m_init_realtime_threads, 2U) << "the pool of the context";
    EXPECT_EQ(engine->m_init_context, context.m_context);
    ASSERT_EQ(engine->m_loads.size(), 1U);
    ASSERT_EQ(engine->m_counts.size(), 1U);
    const std::shared_ptr<EngineLoadCounts> loaded = engine->last_load();
    const std::shared_ptr<EnginePreparedCounts> counts = engine->last();
    EXPECT_EQ(loaded->m_row, 0U);
    EXPECT_EQ(loaded->m_model_count, 1U);
    EXPECT_EQ(loaded->m_engine, ANIRA_ENGINE_CUSTOM);
    EXPECT_EQ(loaded->m_engine_id, k_cxx_engine_id);
    EXPECT_EQ(loaded->m_path, k_cxx_never_opened)
        << "the engine reads the row; anira never opens it";
    EXPECT_EQ(loaded->m_num_bytes, 0U) << "a path row has no bytes";
    EXPECT_EQ(loaded->m_instances, 2U) << "max_instances left to the pool: its two threads";
    EXPECT_EQ(loaded->m_input_names, (std::vector<std::string>{"in"}));
    EXPECT_EQ(loaded->m_output_names, (std::vector<std::string>{"out"}));
    ASSERT_EQ(loaded->m_inputs.size(), 1U);
    ASSERT_EQ(loaded->m_outputs.size(), 1U);
    EXPECT_EQ(counts->m_handler, handler.m_handler);
    EXPECT_EQ(counts->m_num_entries, anira_handler_num_entries(handler.m_handler));
    EXPECT_FALSE(counts->m_exclusive) << "a stateless model's handler";
    EXPECT_FALSE(counts->m_own_executor) << "its calls run on the shared instances";
    EXPECT_EQ(counts->m_num_inputs, 1U);
    EXPECT_EQ(counts->m_num_outputs, 1U);
    for (const Tensor* tensor : {&loaded->m_inputs[0], &loaded->m_outputs[0]}) {
        EXPECT_EQ(tensor->dtype, static_cast<anira_dtype>(ANIRA_DTYPE_F32));
        EXPECT_EQ(tensor->ndim, 3U);
        EXPECT_EQ(tensor->num_elements(), k_hop);
        EXPECT_EQ(tensor->domain, static_cast<uint32_t>(ANIRA_DOMAIN_HOST));
        EXPECT_EQ(tensor->data_f32(), nullptr) << "a template carries no memory";
    }
    // The plan: ANIRA_ENGINE_CUSTOM with the id, the flags, every slot bound by the engine, the
    // consumed extension under the engine's id.
    const anira::PlanReport report(anira_handler_plan_report(handler.m_handler));
    ASSERT_EQ(report.num_plans(), 1U);
    const std::vector<anira_plan_info> plans = report.plans();
    ASSERT_EQ(plans.size(), 1U);
    EXPECT_EQ(plans[0].engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    ASSERT_NE(plans[0].engine_id, nullptr);
    EXPECT_STREQ(plans[0].engine_id, k_cxx_engine_id);
    EXPECT_EQ(plans[0].engine_flags, static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE));
    for (const bool inputs : {true, false}) {
        const std::vector<anira_plan_slot> slots = report.slots(0, inputs);
        ASSERT_EQ(slots.size(), 1U);
        EXPECT_EQ(slots[0].binding, static_cast<uint32_t>(ANIRA_BINDING_ENGINE));
    }
    const std::vector<anira_plan_ext> exts = report.extensions(0);
    ASSERT_EQ(exts.size(), 1U);
    EXPECT_STREQ(exts[0].consumer, k_cxx_engine_id);

    std::vector<float> in;
    std::vector<float> out;
    drive(handler.m_handler, 3, in, out);
    ASSERT_FALSE(HasFatalFailure());
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    EXPECT_EQ(counts->m_processed.load(), 3);
    EXPECT_EQ(counts->m_resets.load(), 0) << "a shared handle is never reset";
    EXPECT_EQ(counts->m_broken.load(), 0) << "process saw another context than the records promise";
    EXPECT_EQ(counts->m_max_instance.load(), 0U);
    // EngineContext::continuity(): the calls, one per block in lockstep, count from 0 without a
    // break.
    for (uint32_t k = 0; k < 3; ++k) {
        EXPECT_EQ(counts->m_continuity.at(k).sequence, k);
        EXPECT_FALSE(counts->m_continuity.at(k).discontinuity) << "call " << k;
    }
    expect_scaled_passthrough(handler.m_handler, in, out, 0.5F);
    EXPECT_FALSE(counts->m_deleted.load());
    EXPECT_FALSE(loaded->m_unloaded.load());

    handler.destroy();
    EXPECT_TRUE(counts->m_deleted.load()) << "the Prepared died with its handler";
    EXPECT_TRUE(loaded->m_unloaded.load()) << "and the Loaded with the last handler on it";
    EXPECT_EQ(engine->m_released.load(), 1);
    EXPECT_EQ(engine.use_count(), 1) << "release deleted the carrier's copy";
}

// A throw never crosses the C boundary, at load or at prepare: prepare of the handler fails
// with the status of an anira::Error, with ANIRA_ERROR_OUT_OF_MEMORY for a std::bad_alloc and
// ANIRA_ERROR_INTERNAL for anything else, the message names the engine and the slot, and
// what() reaches the log. A null Loaded or Prepared is ANIRA_ERROR_INTERNAL too: nothing could
// run the inference. A refused load deletes nothing that was not returned and owes no unload;
// a refused prepare owes no unprepare, and the Loaded the failed prepare ran on goes back with
// the session the failure releases.
TEST(AbiCxx, AThrowingEngineLoadOrPrepareFailsTheHandlersPrepare) {
    const anira_test::Context context;
    anira_test::RecordCollector collector;
    const ModelConfig model = engine_stream_model();
    const anira::ContractHandle contract = anira_test::explicit_contract();
    for (const ThrowAt where : {ThrowAt::Load, ThrowAt::Prepare}) {
        const char* const slot = where == ThrowAt::Load ? "load" : "prepare";
        SCOPED_TRACE(slot);
        auto engine = std::make_shared<CountingEngine>();
        engine->m_throw_at = where;
        anira::Pipeline pipe;
        pipe.add_engine(engine).add_inference(model);
        CHandler handler(context, pipe);
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
        const std::string refused = std::string("the engine 'org.example.cxx' refused ") + slot;

        engine->m_mode = PrepareMode::ThrowError;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string_view(handler.m_err.message).find(refused), std::string_view::npos)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_plan_report(handler.m_handler), nullptr) << "left unprepared";

        engine->m_mode = PrepareMode::ThrowRuntimeError;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
        engine->m_mode = PrepareMode::ThrowInt;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
        engine->m_mode = PrepareMode::ThrowBadAlloc;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_OUT_OF_MEMORY);
        engine->m_mode = PrepareMode::ThrowDeadline;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_DEADLINE);
        engine->m_mode = PrepareMode::ReturnNull;
        EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_INTERNAL);
        EXPECT_NE(std::string_view(handler.m_err.message).find(refused), std::string_view::npos)
            << handler.m_err.message;
#ifdef ENABLE_LOGGING
        const std::string threw = std::string("the engine's ") + slot + " threw: ";
        EXPECT_TRUE(collector.has((threw + "the engine refuses this model").c_str(), "native"));
        EXPECT_TRUE(collector.has((threw + "the engine ran out of luck").c_str(), "native"));
        EXPECT_TRUE(collector.has("an exception that is no std::exception", "native"));
        if (where == ThrowAt::Load) {
            EXPECT_TRUE(collector.has("the engine's load returned no Loaded", "native"));
        } else {
            EXPECT_TRUE(collector.has("the engine's prepare returned no Prepared", "native"));
        }
#endif
        // Six refusals: nothing was returned at the refusing slot, so nothing was deleted there
        // or given back; six loads either way (a failed prepare releases its session, and with
        // it the Loaded the session had acquired, so the next prepare loads again).
        ASSERT_EQ(engine->m_loads.size(), 6U);
        if (where == ThrowAt::Load) {
            EXPECT_EQ(engine->m_prepared, 0) << "nothing prepared behind a refused load";
            for (const std::shared_ptr<EngineLoadCounts>& counts : engine->m_loads) {
                EXPECT_FALSE(counts->m_unloaded.load()) << "a refused load owes no unload";
            }
        } else {
            ASSERT_EQ(engine->m_counts.size(), 6U);
            for (const std::shared_ptr<EnginePreparedCounts>& counts : engine->m_counts) {
                EXPECT_FALSE(counts->m_deleted.load());
            }
            for (const std::shared_ptr<EngineLoadCounts>& counts : engine->m_loads) {
                EXPECT_TRUE(counts->m_unloaded.load()) << "given back with the failed session";
            }
        }

        engine->m_mode = PrepareMode::Ok;
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(engine->m_loaded, 7);
        EXPECT_EQ(engine->m_prepared, where == ThrowAt::Load ? 1 : 7);
        std::vector<float> in;
        std::vector<float> out;
        drive(handler.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        expect_scaled_passthrough(handler.m_handler, in, out, 1.0F);
    }
}

// init runs once per registration (the processor's per Pipeline::add_processor, the engine's per C
// engine), at the first prepare of a handler that reaches it, with the facts of the core in effect
// (the pool of the context, the context of that handler); a throw fails that prepare with its
// status, the message names the slot, nothing is loaded or prepared behind it, and the next
// prepare calls init again; release fires whether init ever ran or not.
TEST(AbiCxx, InitRunsOncePerRegistrationAndAThrowFailsThePrepare) {
    const anira_test::Context context(2);
    const anira::ContractHandle contract = anira_test::explicit_contract();
    const ModelConfig model = engine_stream_model();
    auto engine = std::make_shared<CountingEngine>();
    auto processor = std::make_shared<CountingProcessor>(anira::Processor::k_post_process);
    engine->m_init_throws = true;
    processor->m_init_throws = true;
    {
        anira::Pipeline pipe;
        pipe.add_engine(engine);
        pipe.add_inference(model);
        pipe.add_processor(processor);
        CHandler first(context, pipe);
        CHandler second(context, pipe);
        ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
        EXPECT_EQ(engine->m_inited + processor->m_inited, 0) << "init belongs to the first prepare";

        // The processor's init comes first, before any model loads (the outermost level in), so
        // the engine's is not reached while the processor refuses, and nothing is loaded behind a
        // refused init of either.
        EXPECT_EQ(first.prepare(contract), ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(std::string_view(first.m_err.message).find("the processor refused init"),
                  std::string_view::npos)
            << first.m_err.message;
        EXPECT_EQ(processor->m_inited, 1);
        EXPECT_EQ(processor->m_prepared, 0) << "the processor's prepare waits for its init";
        EXPECT_EQ(engine->m_inited, 0) << "the prepare failed before the engine";
        EXPECT_EQ(engine->m_loaded, 0) << "nothing loaded behind a refused init";
        processor->m_init_throws = false;
        EXPECT_EQ(first.prepare(contract), ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(
            std::string_view(first.m_err.message).find("the engine 'org.example.cxx' refused init"),
            std::string_view::npos)
            << first.m_err.message;
        EXPECT_EQ(processor->m_inited, 2) << "tried again";
        EXPECT_EQ(engine->m_inited, 1);
        EXPECT_EQ(engine->m_loaded, 0) << "nothing loaded behind a refused init";
        EXPECT_EQ(processor->m_prepared, 0) << "the processor's prepare follows the loads";
        EXPECT_EQ(anira_handler_plan_report(first.m_handler), nullptr);
        engine->m_init_throws = false;
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        EXPECT_EQ(processor->m_inited, 2) << "initialised: not again";
        EXPECT_EQ(engine->m_inited, 2) << "tried again";
        EXPECT_EQ(engine->m_loaded, 1);
        EXPECT_EQ(engine->m_prepared, 1);
        EXPECT_EQ(processor->m_prepared, 1);
        ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        EXPECT_EQ(engine->m_inited, 2) << "once per C engine";
        EXPECT_EQ(processor->m_inited, 2) << "once per add";
        // The facts: the pool of the context and the context of the handler whose prepare
        // reached the registrations.
        EXPECT_EQ(engine->m_init_realtime_threads, 2U);
        EXPECT_EQ(engine->m_init_context, context.m_context);
        EXPECT_EQ(engine->m_init_log_level, ANIRA_LOG_ERROR) << "the context's level";
        EXPECT_EQ(processor->m_init_realtime_threads, 2U);
        EXPECT_EQ(processor->m_init_context, context.m_context);
        EXPECT_EQ(processor->m_init_log_level, ANIRA_LOG_ERROR);
        std::vector<float> in;
        std::vector<float> out;
        drive(first.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        expect_scaled_passthrough(first.m_handler, in, out, 1.0F);
    }
    EXPECT_EQ(engine->m_released.load(), 1);
    EXPECT_EQ(processor->m_released.load(), 1);

    // Never prepared: released, never initialised.
    auto idle_engine = std::make_shared<CountingEngine>();
    auto idle_processor = std::make_shared<CountingProcessor>(anira::Processor::k_post_process);
    {
        anira::Pipeline unused;
        unused.add_engine(idle_engine);
        unused.add_inference(model);
        unused.add_processor(idle_processor);
    }
    EXPECT_EQ(idle_engine->m_inited + idle_processor->m_inited, 0);
    EXPECT_EQ(idle_engine->m_released.load(), 1) << "release owes nothing to init";
    EXPECT_EQ(idle_processor->m_released.load(), 1);
}

// An engine is the pipeline's: added with add_engine, it serves the model entry that names its
// id, and the handler runs on it; a second pipeline adding the same object while the first lives
// reuses its C engine (no second copy); a second addition of the object to one pipeline is
// ANIRA_ERROR_INVALID_STATE and keeps no copy; release fires once, for the one C engine, with its
// last reference.
TEST(AbiCxx, AnEngineAddedToTwoPipelinesIsOneCEngine) {
    const anira_test::Context context;
    const ModelConfig model = engine_stream_model();
    auto engine = std::make_shared<CountingEngine>();
    engine->m_gain = 2.0F;
    {
        anira::Pipeline listed;
        listed.add_engine(engine);
        listed.add_inference(model);
        EXPECT_EQ(engine.use_count(), 2) << "the object's C engine holds its copy";
        CHandler handler(context, listed);
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        std::vector<float> in;
        std::vector<float> out;
        drive(handler.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        expect_scaled_passthrough(handler.m_handler, in, out, 2.0F);
        EXPECT_EQ(engine->last()->m_processed.load(), 2);

        // A second pipeline reuses the C engine the first one holds, and a second addition of
        // the object to that pipeline is refused by the C entry.
        anira::Pipeline added;
        added.add_engine(engine);
        added.add_inference(model);
        EXPECT_EQ(engine->id(), k_cxx_engine_id);
        EXPECT_EQ(engine.use_count(), 2) << "the C engine's copy is the first pipeline's";
        const Thrown twice = thrown_by([&] { added.add_engine(engine); });
        EXPECT_TRUE(twice.m_thrown);
        EXPECT_EQ(twice.m_status, ANIRA_ERROR_INVALID_STATE);
        EXPECT_NE(twice.m_what.find("already added"), std::string::npos) << twice.m_what;
        EXPECT_EQ(engine.use_count(), 2) << "a refused addition keeps no copy";
        EXPECT_EQ(engine->m_released.load(), 0);
    }
    EXPECT_EQ(engine->m_released.load(), 1) << "once, for the one C engine";
    EXPECT_EQ(engine.use_count(), 1);
}

// add_engine refuses what it cannot describe, and a refused addition keeps no copy
// of the engine: a null engine before the C call; an id that is no reverse-URI name and a
// flags() bit the C header does not define by the C engine's create, before the C engine
// exists, so nothing is released; another object under an id the pipeline has by the C
// addition, after the call created that object's C engine, which is dropped again and answered
// by release().
TEST(AbiCxx, AddEngineRefusesANullEngineABadIdAndAnUnknownFlag) {
    anira::Pipeline pipe;
    const Thrown null_engine =
        thrown_by([&] { pipe.add_engine(std::shared_ptr<anira::Engine>()); });
    EXPECT_TRUE(null_engine.m_thrown);
    EXPECT_EQ(null_engine.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(null_engine.m_what.find("null engine"), std::string::npos) << null_engine.m_what;

    auto misnamed = std::make_shared<CountingEngine>("noreverseuri");
    EXPECT_EQ(misnamed->id(), "noreverseuri");
    const Thrown bad_id = thrown_by([&] { pipe.add_engine(misnamed); });
    EXPECT_TRUE(bad_id.m_thrown);
    EXPECT_EQ(bad_id.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(bad_id.m_what.find("reverse-URI"), std::string::npos) << bad_id.m_what;
    EXPECT_EQ(misnamed.use_count(), 1);
    EXPECT_EQ(misnamed->m_released.load(), 0) << "no C engine was created";

    auto engine = std::make_shared<CountingEngine>();
    engine->m_flags = 16U;  // the bit above the four the C header defines
    const Thrown bit = thrown_by([&] { pipe.add_engine(engine); });
    EXPECT_TRUE(bit.m_thrown);
    EXPECT_EQ(bit.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(bit.m_what.find("flags"), std::string::npos) << bit.m_what;
    EXPECT_EQ(engine.use_count(), 1);
    EXPECT_EQ(engine->m_released.load(), 0) << "no C engine was created";

    engine->m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;  // read again by the next registration
    pipe.add_engine(engine);
    EXPECT_EQ(engine.use_count(), 2);

    // Another object under the id the pipeline has: the registration creates its C engine, the
    // C addition refuses it, and that C engine goes again.
    auto twin = std::make_shared<CountingEngine>();
    const Thrown taken = thrown_by([&] { pipe.add_engine(twin); });
    EXPECT_TRUE(taken.m_thrown);
    EXPECT_EQ(taken.m_status, ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(taken.m_what.find("another object"), std::string::npos) << taken.m_what;
    EXPECT_EQ(twin.use_count(), 1);
    EXPECT_EQ(twin->m_released.load(), 1) << "the C engine the refused call created";
    EXPECT_EQ(engine->m_released.load(), 0);
}

// available() is the engine's query: the bitmask over providers() that says which are usable
// here. A Pipeline's capabilities on a context list the context's rows and then the engine's
// rows for the providers the mask keeps, in list order; an edge to or from a device provider
// (edge's two overloads) is a dedicated transfer on a device of its own memory (a fake
// machine's), to or from the CPU path zero-copy; a candidate on a declared provider the mask
// clears is refused at create, the message saying so; a throwing available() fails the entry
// with its status.
TEST(AbiCxx, AvailableIsTheEnginesQueryAndThePipelinesCapabilitiesListIt) {
    anira_test::FakeMachine machine;
    machine.set(
        anira::platform::DeviceApi::Metal,
        anira_test::fake_devices({anira_test::fake_device("Fake GPU", ANIRA_MEMORY_DEDICATED)}));
    const anira_test::Context context;
    auto engine = std::make_shared<CountingEngine>();
    engine->m_providers = {"coreml", "com.example.npu", "cpu"};
    engine->m_available = 0b101;  // coreml and cpu yes, the npu no
    anira::Pipeline pipe;
    pipe.add_engine(engine).add_inference(engine_stream_model());
    const anira::PipelineCapabilities caps = pipe.capabilities(context.m_context);
    const std::vector<anira::BackendId> rows = caps.backends();
    EXPECT_EQ(engine->m_queried, 2) << "the count call and the fill call each run the query";
    EXPECT_EQ(engine->m_query_context, context.m_context);
    const std::vector<anira::BackendId> context_rows =
        anira::Capabilities(anira_context_capabilities(context.m_context)).backends();
    ASSERT_EQ(rows.size(), context_rows.size() + 2U);
    const anira::BackendId& on_coreml = rows[context_rows.size()];
    const anira::BackendId& on_cpu = rows[context_rows.size() + 1];
    EXPECT_EQ(on_cpu.engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    EXPECT_STREQ(on_cpu.engine_id, k_cxx_engine_id);
    EXPECT_EQ(on_cpu.provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU));
    EXPECT_EQ(on_coreml.provider, static_cast<uint32_t>(ANIRA_PROVIDER_COREML));
    EXPECT_EQ(caps.edge(ANIRA_DOMAIN_HOST, on_cpu).edge_class,
              static_cast<uint32_t>(ANIRA_EDGE_ZERO_COPY));
    EXPECT_EQ(caps.edge(ANIRA_DOMAIN_HOST, on_coreml).edge_class,
              static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER));
    EXPECT_EQ(caps.edge(ANIRA_DOMAIN_HOST, on_coreml).moved_by,
              static_cast<uint32_t>(ANIRA_MOVER_ENGINE));
    EXPECT_EQ(caps.edge(ANIRA_DOMAIN_HOST, on_coreml).memory_kind,
              static_cast<uint32_t>(ANIRA_MEMORY_DEDICATED));
    // The way back, the other overload: from the engine to the host, the same facts.
    const anira_edge_info coreml_back = caps.edge(on_coreml, ANIRA_DOMAIN_HOST);
    EXPECT_EQ(coreml_back.from_engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    EXPECT_STREQ(coreml_back.from_engine_id, k_cxx_engine_id);
    EXPECT_EQ(coreml_back.from_provider, static_cast<uint32_t>(ANIRA_PROVIDER_COREML));
    EXPECT_EQ(coreml_back.to_domain, static_cast<uint32_t>(ANIRA_DOMAIN_HOST));
    EXPECT_EQ(coreml_back.to_engine, static_cast<uint32_t>(ANIRA_ENGINE_NONE));
    EXPECT_EQ(coreml_back.edge_class, static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER));
    EXPECT_EQ(coreml_back.moved_by, static_cast<uint32_t>(ANIRA_MOVER_ENGINE));
    ASSERT_NE(coreml_back.reason, nullptr);
    EXPECT_NE(std::strstr(coreml_back.reason, "reads the results back across the bus"), nullptr)
        << "the readback: " << coreml_back.reason;
    EXPECT_EQ(caps.edge(on_cpu, ANIRA_DOMAIN_HOST).edge_class,
              static_cast<uint32_t>(ANIRA_EDGE_ZERO_COPY));
    // A built-in backend through the context's Capabilities, both overloads.
    if (!context_rows.empty()) {
        const anira::Capabilities context_caps(anira_context_capabilities(context.m_context));
        const anira::BackendId& builtin = context_rows.front();
        const anira_edge_info input = context_caps.edge(ANIRA_DOMAIN_HOST, builtin);
        const anira_edge_info output = context_caps.edge(builtin, ANIRA_DOMAIN_HOST);
        EXPECT_EQ(input.from_domain, static_cast<uint32_t>(ANIRA_DOMAIN_HOST));
        EXPECT_EQ(input.to_engine, builtin.engine);
        EXPECT_EQ(output.from_engine, builtin.engine);
        EXPECT_EQ(output.to_domain, static_cast<uint32_t>(ANIRA_DOMAIN_HOST));
        EXPECT_EQ(output.edge_class, input.edge_class);
        EXPECT_EQ(output.moved_by, input.moved_by);
    }
    const anira::BackendId cleared{.struct_size = sizeof(anira::BackendId),
                                   .engine = ANIRA_ENGINE_CUSTOM,
                                   .provider = ANIRA_PROVIDER_CUSTOM,
                                   .engine_id = k_cxx_engine_id,
                                   .provider_id = "com.example.npu"};
    const Thrown unreachable =
        thrown_by([&] { static_cast<void>(caps.edge(ANIRA_DOMAIN_HOST, cleared)); });
    EXPECT_TRUE(unreachable.m_thrown);
    EXPECT_EQ(unreachable.m_status, ANIRA_ERROR_EDGE_UNREACHABLE);
    const Thrown unreachable_back =
        thrown_by([&] { static_cast<void>(caps.edge(cleared, ANIRA_DOMAIN_HOST)); });
    EXPECT_TRUE(unreachable_back.m_thrown);
    EXPECT_EQ(unreachable_back.m_status, ANIRA_ERROR_EDGE_UNREACHABLE);

    const anira::BackendId on_npu{.struct_size = sizeof(anira::BackendId),
                                  .engine = ANIRA_ENGINE_CUSTOM,
                                  .provider = ANIRA_PROVIDER_CUSTOM,
                                  .engine_id = k_cxx_engine_id,
                                  .provider_id = "com.example.npu"};
    anira::Pipeline other;
    other.add_engine(engine).add_inference(engine_stream_model(), {on_npu});
    const CHandler refused(context, other);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_NOT_SUPPORTED) << refused.m_err.message;
    EXPECT_NE(std::string(refused.m_err.message).find("unavailable here"), std::string::npos)
        << refused.m_err.message;
    EXPECT_EQ(engine->m_inited, 0) << "the query runs before init";

    engine->m_query_throws = true;
    const Thrown failed = thrown_by([&] { static_cast<void>(caps.backends()); });
    EXPECT_TRUE(failed.m_thrown);
    EXPECT_EQ(failed.m_status, ANIRA_ERROR_DEVICE);
}

// providers() fills the descriptor's list: a candidate per listed provider is a plan per
// provider, each load's EngineLoadInfo says which one it is for (the enum's value, or DEFAULT
// with the custom name), the report's rows carry both, and a candidate naming a provider the
// object does not list is refused at create.
TEST(AbiCxx, ProvidersAreTheEnginesTwins) {
    const anira_test::Context context;
    auto engine = std::make_shared<CountingEngine>();
    engine->m_providers = {"coreml", "com.example.npu"};
    const anira::BackendId on_coreml{.struct_size = sizeof(anira::BackendId),
                                     .engine = ANIRA_ENGINE_CUSTOM,
                                     .provider = ANIRA_PROVIDER_COREML,
                                     .engine_id = k_cxx_engine_id,
                                     .provider_id = nullptr};
    const anira::BackendId on_npu{.struct_size = sizeof(anira::BackendId),
                                  .engine = ANIRA_ENGINE_CUSTOM,
                                  .provider = ANIRA_PROVIDER_CUSTOM,
                                  .engine_id = k_cxx_engine_id,
                                  .provider_id = "com.example.npu"};
    anira::Pipeline pipe;
    pipe.add_engine(engine);
    pipe.add_inference(engine_stream_model(), {on_coreml, on_npu});
    CHandler handler(context, pipe);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(engine->m_inited, 1);
    EXPECT_EQ(engine->m_loaded, 2) << "a provider is part of the loaded model";
    ASSERT_EQ(engine->m_loads.size(), 2U);
    EXPECT_EQ(engine->m_loads[0]->m_provider, ANIRA_PROVIDER_COREML);
    EXPECT_EQ(engine->m_loads[0]->m_provider_id, "");
    EXPECT_EQ(engine->m_loads[1]->m_provider, ANIRA_PROVIDER_CUSTOM);
    EXPECT_EQ(engine->m_loads[1]->m_provider_id, "com.example.npu");
    const anira::PlanReport report(anira_handler_plan_report(handler.m_handler));
    const std::vector<anira_plan_info> plans = report.plans();
    ASSERT_EQ(plans.size(), 2U);
    EXPECT_EQ(plans[0].provider, static_cast<uint32_t>(ANIRA_PROVIDER_COREML));
    EXPECT_EQ(plans[0].provider_id, nullptr);
    EXPECT_EQ(plans[1].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM));
    ASSERT_NE(plans[1].provider_id, nullptr);
    EXPECT_STREQ(plans[1].provider_id, "com.example.npu");
    handler.destroy();

    const anira::BackendId on_cuda{.struct_size = sizeof(anira::BackendId),
                                   .engine = ANIRA_ENGINE_CUSTOM,
                                   .provider = ANIRA_PROVIDER_CUDA,
                                   .engine_id = k_cxx_engine_id,
                                   .provider_id = nullptr};
    anira::Pipeline other;
    other.add_engine(engine);
    other.add_inference(engine_stream_model(), {on_cuda});
    const CHandler refused(context, other);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_NOT_SUPPORTED) << refused.m_err.message;
    EXPECT_NE(std::string(refused.m_err.message).find("'cuda'"), std::string::npos)
        << refused.m_err.message;
    EXPECT_EQ(engine->m_loaded, 2) << "a refused create loads nothing";
}

// One registration, one loaded model, one Prepared per handler: a session-exclusive model is
// loaded once with no shared instance, prepare returns an exclusive Prepared per handler
// (whose calls carry the flag and instance 0), process and reset of a handler run on its own
// Prepared, reset is seen at every new stream (after prepare, after anira_handler_reset, after
// a re-prepare) on the context of the process that follows, every Prepared is deleted exactly
// once, at the re-prepare or the destroy of its handler, and the Loaded with the last of
// them; release fires after all of them. Two handlers of a stateless model share one Loaded
// too, each on a Prepared of its own that claims the shared instance.
TEST(AbiCxx, APreparedPerHandlerDiesWithItsUnprepareAndResetSeesEveryNewStream) {
    const anira_test::Context context;
    const anira::ContractHandle contract = anira_test::explicit_contract();
    {
        ModelConfig model = engine_stream_model();
        model.state(ANIRA_MODEL_STATEFUL);
        auto engine = std::make_shared<CountingEngine>();
        std::optional<anira::Pipeline> pipe;
        pipe.emplace();
        pipe->add_engine(engine).add_inference(model);
        CHandler first(context, *pipe);
        CHandler second(context, *pipe);
        ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
        pipe.reset();
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
        ASSERT_EQ(engine->m_loads.size(), 1U) << "a stateful model is loaded once too";
        ASSERT_EQ(engine->m_counts.size(), 2U) << "a Prepared per handler";
        const std::shared_ptr<EngineLoadCounts> loaded = engine->last_load();
        const std::shared_ptr<EnginePreparedCounts> of_first = engine->m_counts[0];
        const std::shared_ptr<EnginePreparedCounts> of_second = engine->m_counts[1];
        EXPECT_EQ(loaded->m_instances, 0U) << "no shared instance: each handler builds its own";
        EXPECT_TRUE(of_first->m_exclusive);
        EXPECT_TRUE(of_second->m_exclusive);
        EXPECT_TRUE(of_first->m_own_executor) << "PrepareInfo::own_executor";
        EXPECT_TRUE(of_second->m_own_executor);

        std::vector<float> in_first;
        std::vector<float> out_first;
        std::vector<float> in_second;
        std::vector<float> out_second;
        drive(first.m_handler, 3, in_first, out_first);
        drive(second.m_handler, 2, in_second, out_second);
        ASSERT_FALSE(HasFatalFailure());
        expect_scaled_passthrough(first.m_handler, in_first, out_first, 1.0F);
        expect_scaled_passthrough(second.m_handler, in_second, out_second, 1.0F);
        EXPECT_EQ(of_first->m_processed.load(), 3);
        EXPECT_EQ(of_second->m_processed.load(), 2);
        EXPECT_EQ(of_first->m_broken.load() + of_second->m_broken.load(), 0);
        // reset ran for the first inference of each stream, on the context of the process that
        // followed, and runs again after anira_handler_reset.
        EXPECT_EQ(of_first->m_resets.load(), 1);
        EXPECT_EQ(of_second->m_resets.load(), 1);
        EXPECT_EQ(of_first->m_process_after_reset_same_ctx.load(), 1);
        EXPECT_EQ(of_first->m_process_after_reset_other_ctx.load(), 0);
        anira_handler_reset(first.m_handler);
        std::vector<float> in_again;
        std::vector<float> out_again;
        drive(first.m_handler, 1, in_again, out_again);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(of_first->m_resets.load(), 2);
        EXPECT_EQ(of_first->m_process_after_reset_same_ctx.load(), 2);
        EXPECT_EQ(of_second->m_resets.load(), 1);
        // A re-prepare of the first handler: its Prepared dies once and a new one takes over,
        // with a reset of its own at its first inference; the second handler's lives on, and
        // with it the Loaded.
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(engine->m_loads.size(), 1U) << "the second handler held the Loaded";
        ASSERT_EQ(engine->m_counts.size(), 3U);
        EXPECT_TRUE(of_first->m_deleted.load());
        EXPECT_FALSE(of_second->m_deleted.load());
        EXPECT_FALSE(engine->m_counts[2]->m_deleted.load());
        EXPECT_FALSE(loaded->m_unloaded.load());
        drive(first.m_handler, 1, in_again, out_again);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(engine->m_counts[2]->m_resets.load(), 1);
        EXPECT_EQ(engine->m_prepared, 3);
        EXPECT_EQ(engine->m_loaded, 1);
        // The destroy of each handler deletes its Prepared, the last one the Loaded too;
        // release fires after the last.
        first.destroy();
        EXPECT_TRUE(engine->m_counts[2]->m_deleted.load());
        EXPECT_FALSE(of_second->m_deleted.load());
        EXPECT_FALSE(loaded->m_unloaded.load());
        EXPECT_EQ(engine->m_released.load(), 0);
        second.destroy();
        EXPECT_TRUE(of_second->m_deleted.load());
        EXPECT_TRUE(loaded->m_unloaded.load());
        EXPECT_EQ(engine->m_released.load(), 1);
        EXPECT_EQ(engine.use_count(), 1);
    }
    {
        // Stateless: two handlers of one pipeline share one loaded model (the pool), each on a
        // Prepared of its own that claims the shared instance; the Loaded dies with the last
        // handler sharing it.
        const ModelConfig model = engine_stream_model();
        auto engine = std::make_shared<CountingEngine>();
        anira::Pipeline pipe;
        pipe.add_engine(engine).add_inference(model);
        CHandler first(context, pipe);
        CHandler second(context, pipe);
        ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
        ASSERT_EQ(engine->m_loads.size(), 1U) << "one loaded model for two equal handlers";
        ASSERT_EQ(engine->m_counts.size(), 2U) << "a Prepared per handler";
        const std::shared_ptr<EngineLoadCounts> shared = engine->last_load();
        EXPECT_EQ(shared->m_instances, 2U) << "max_instances left to the pool: its two threads";
        EXPECT_FALSE(engine->m_counts[0]->m_exclusive);
        EXPECT_FALSE(engine->m_counts[1]->m_exclusive);
        EXPECT_FALSE(engine->m_counts[0]->m_own_executor);
        EXPECT_FALSE(engine->m_counts[1]->m_own_executor);
        std::vector<float> in;
        std::vector<float> out;
        drive(first.m_handler, 2, in, out);
        drive(second.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(engine->m_counts[0]->m_processed.load(), 2);
        EXPECT_EQ(engine->m_counts[1]->m_processed.load(), 2);
        EXPECT_EQ(engine->m_counts[0]->m_broken.load() + engine->m_counts[1]->m_broken.load(), 0);
        EXPECT_EQ(engine->m_counts[0]->m_resets.load() + engine->m_counts[1]->m_resets.load(), 0)
            << "a shared handle is never reset";
        first.destroy();
        EXPECT_TRUE(engine->m_counts[0]->m_deleted.load());
        EXPECT_FALSE(shared->m_unloaded.load()) << "the second handler still shares it";
        second.destroy();
        EXPECT_TRUE(engine->m_counts[1]->m_deleted.load());
        EXPECT_TRUE(shared->m_unloaded.load());
        EXPECT_EQ(engine->m_released.load(), 0) << "the pipeline still carries the engine";
    }
}

// The Engine object is the engine's identity: one object registered on two Pipelines (the
// plugin-instance idiom: one object per binary, one Pipeline per instance) gives one C engine,
// so two handlers of equal configurations share one loaded model; release fires once. After
// every Pipeline holding it is gone, a registration creates a fresh C engine, answered by a
// release of its own.
TEST(AbiCxx, OneEngineObjectOnTwoPipelinesSharesOneLoadedModel) {
    const anira_test::Context context;
    const anira::ContractHandle contract = anira_test::explicit_contract();
    const ModelConfig model = engine_stream_model();
    auto engine = std::make_shared<CountingEngine>();
    {
        std::optional<anira::Pipeline> first_pipe;
        std::optional<anira::Pipeline> second_pipe;
        first_pipe.emplace();
        second_pipe.emplace();
        first_pipe->add_engine(engine).add_inference(model);
        second_pipe->add_engine(engine).add_inference(model);
        EXPECT_EQ(engine.use_count(), 2) << "one C engine, one copy";
        CHandler first(context, *first_pipe);
        CHandler second(context, *second_pipe);
        ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
        first_pipe.reset();
        second_pipe.reset();
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
        EXPECT_EQ(engine->m_inited, 1) << "one C engine: one init";
        EXPECT_EQ(engine->m_loaded, 1) << "one loaded model across the two pipelines";
        EXPECT_EQ(engine->m_prepared, 2) << "a Prepared per handler";
        std::vector<float> in;
        std::vector<float> out;
        drive(first.m_handler, 2, in, out);
        drive(second.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        EXPECT_EQ(engine->m_counts[0]->m_processed.load() + engine->m_counts[1]->m_processed.load(),
                  4);
        first.destroy();
        EXPECT_FALSE(engine->last_load()->m_unloaded.load());
        second.destroy();
        EXPECT_TRUE(engine->last_load()->m_unloaded.load());
    }
    EXPECT_EQ(engine->m_released.load(), 1);
    EXPECT_EQ(engine.use_count(), 1);
    {
        anira::Pipeline again;
        again.add_engine(engine);
        EXPECT_EQ(engine.use_count(), 2) << "a fresh C engine";
    }
    EXPECT_EQ(engine->m_released.load(), 2);
    EXPECT_EQ(engine.use_count(), 1);
}

// A handler that outlives the Pipeline it was created from keeps the object's C engine, and a
// later registration of the object, on a new Pipeline, adds that same C engine (the object's
// detached handle names it while the handler holds it): one init, one loaded model shared
// across the two handlers, one release after the last of them.
TEST(AbiCxx, AHandlerOutlivingItsPipelineKeepsTheObjectsCEngine) {
    const anira_test::Context context;
    const anira::ContractHandle contract = anira_test::explicit_contract();
    const ModelConfig model = engine_stream_model();
    auto engine = std::make_shared<CountingEngine>();
    {
        std::optional<anira::Pipeline> first_pipe;
        first_pipe.emplace();
        first_pipe->add_engine(engine).add_inference(model);
        CHandler first(context, *first_pipe);
        ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_err.message;
        first_pipe.reset();  // the handler carries the C engine alone now
        EXPECT_EQ(engine.use_count(), 2) << "the C engine's copy";
        EXPECT_EQ(engine->m_released.load(), 0);

        anira::Pipeline second_pipe;
        second_pipe.add_engine(engine).add_inference(model);
        EXPECT_EQ(engine.use_count(), 2) << "the same C engine: no second copy";
        CHandler second(context, second_pipe);
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_err.message;
        ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
        ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
        EXPECT_EQ(engine->m_inited, 1) << "one C engine: one init";
        EXPECT_EQ(engine->m_loaded, 1) << "one loaded model across the two handlers";
        EXPECT_EQ(engine->m_prepared, 2);
        std::vector<float> in;
        std::vector<float> out;
        drive(first.m_handler, 2, in, out);
        drive(second.m_handler, 2, in, out);
        ASSERT_FALSE(HasFatalFailure());
        first.destroy();
        EXPECT_FALSE(engine->last_load()->m_unloaded.load());
        EXPECT_EQ(engine->m_released.load(), 0);
        second.destroy();
        EXPECT_TRUE(engine->last_load()->m_unloaded.load());
        EXPECT_EQ(engine->m_released.load(), 0) << "the second pipeline still carries it";
    }
    EXPECT_EQ(engine->m_released.load(), 1);
    EXPECT_EQ(engine.use_count(), 1);
}

// The enum alias is EngineKind: what a model config takes and answers for a built-in engine
// (ANIRA_ENGINE_CUSTOM for a custom one), and what the processor context reports; the name Engine
// is the class.
TEST(AbiCxx, EngineKindIsTheEnumAlias) {
    static_assert(std::is_same_v<anira::EngineKind, anira_engine>);
    ModelConfig model = engine_stream_model();
    const anira::EngineKind custom = model.model_engine(0).kind;
    EXPECT_EQ(custom, ANIRA_ENGINE_CUSTOM);
    const anira::EngineKind torch = ANIRA_ENGINE_LIBTORCH;
    const uint32_t index = model.add_model_path(torch, "model.pt");
    EXPECT_EQ(model.model_engine(index).kind, torch);
    model.default_engine(torch);
    EXPECT_EQ(model.model_engine(index).id, std::string_view{});
}
// ---- runtime tensors -------------------------------------------------------------------------

TEST(AbiCxx, TensorIsTheCStructWithFactoriesOnIt) {
    std::array<float, 6> data{};
    const std::array<int64_t, 2> shape{2, 3};
    const Tensor tensor = Tensor::from_host(data.data(), ANIRA_DTYPE_F32, shape);
    const anira_tensor* const record = &tensor;  // a Tensor* is an anira_tensor*
    EXPECT_EQ(static_cast<const void*>(record), static_cast<const void*>(&tensor));
    EXPECT_EQ(record->domain, static_cast<uint32_t>(ANIRA_DOMAIN_HOST));
    EXPECT_EQ(record->dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(record->ndim, 2U);
    EXPECT_EQ(record->shape[1], 3);
    EXPECT_EQ(record->release, nullptr);
    EXPECT_EQ(tensor.data_f32(), data.data());
    EXPECT_EQ(tensor.data(ANIRA_DTYPE_F32), data.data());
    EXPECT_EQ(tensor.data(ANIRA_DTYPE_I16), nullptr);
    EXPECT_EQ(tensor.num_elements(), 6U);
    EXPECT_EQ(tensor.extent(1), 3U);
    EXPECT_EQ(tensor.extent(2), 0U);
    EXPECT_EQ(anira_tensor_num_elements(&tensor), 6U) << "and the C entries take it as it is";

    const Tensor scalar = Tensor::from_host(data.data(), ANIRA_DTYPE_F32, {});
    EXPECT_EQ(scalar.ndim, 0U);
    EXPECT_EQ(scalar.num_elements(), 1U);

    // More extents than ANIRA_MAX_RANK: refused like the C entry (the all-zero record), never
    // truncated into a legal rank.
    const std::array<int64_t, 9> nine{1, 1, 1, 1, 1, 1, 1, 1, 1};
    const Tensor refused = Tensor::from_host(data.data(), ANIRA_DTYPE_F32, nine);
    EXPECT_EQ(refused.dtype, 0U);
    EXPECT_EQ(refused.ndim, 0U);
    EXPECT_EQ(refused.data_f32(), nullptr);
}

TEST(AbiCxx, TensorFactoriesNameTheirDomainAndFence) {
    std::array<float, 6> data{};
    const std::array<int64_t, 2> shape{2, 3};
    int event = 0;
    const auto domain_of = [](const Tensor& tensor) { return tensor.domain; };
    const auto domain = [](anira_domain value) { return static_cast<uint32_t>(value); };
    const auto kind = [](anira_sync_kind value) { return static_cast<uint32_t>(value); };
    EXPECT_EQ(domain_of(Tensor::from_pinned(data.data(), ANIRA_DTYPE_F32, shape)),
              domain(ANIRA_DOMAIN_HOST_PINNED));
    const Tensor cuda = Tensor::from_cuda(data.data(), 1, &event, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(cuda.domain, domain(ANIRA_DOMAIN_CUDA));
    EXPECT_EQ(cuda.handle.cuda.device, 1);
    EXPECT_EQ(cuda.acquire.kind, kind(ANIRA_SYNC_CUDA_EVENT));
    EXPECT_EQ(cuda.data_f32(), nullptr) << "a device tensor has no host pointer";
    EXPECT_EQ(cuda.num_elements(), 6U);
    const Tensor gl = Tensor::from_gl_buffer(7, 0x90D2, nullptr, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(gl.domain, domain(ANIRA_DOMAIN_GL_BUFFER));
    EXPECT_EQ(gl.handle.gl.id, 7U);
    EXPECT_EQ(gl.acquire.kind, kind(ANIRA_SYNC_NONE));
    const Tensor vulkan = Tensor::from_vulkan(1, 2, 3, 4, 5, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(vulkan.domain, domain(ANIRA_DOMAIN_VULKAN_BUFFER));
    EXPECT_EQ(vulkan.handle.vk.offset, 3U);
    EXPECT_EQ(vulkan.acquire.kind, kind(ANIRA_SYNC_VK_TIMELINE));
    EXPECT_EQ(vulkan.acquire.u.vk.value, 5U);
    const Tensor opaque = Tensor::from_opaque_fd(5, 4096, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(opaque.domain, domain(ANIRA_DOMAIN_OPAQUE_FD));
    EXPECT_EQ(opaque.handle.opaque.size, 4096U);
    SyncToken fence{};
    fence.kind = kind(ANIRA_SYNC_QUEUE_ORDERED);
    const Tensor wgpu = Tensor::from_wgpu_buffer(&event, 64, &fence, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(wgpu.domain, domain(ANIRA_DOMAIN_WGPU_BUFFER));
    EXPECT_EQ(wgpu.handle.wgpu.offset, 64U);
    EXPECT_EQ(wgpu.acquire.kind, kind(ANIRA_SYNC_QUEUE_ORDERED));
    const Tensor dmabuf = Tensor::from_dmabuf(5, 4096, 512, -1, ANIRA_DTYPE_F32, shape);
    EXPECT_EQ(dmabuf.domain, domain(ANIRA_DOMAIN_DMABUF));
    EXPECT_EQ(dmabuf.handle.dmabuf.offset, 512U);
    EXPECT_EQ(dmabuf.acquire.kind, kind(ANIRA_SYNC_NONE));
}

TEST(AbiCxx, TensorFromHostPlanarIsTypedByItsElement) {
    std::array<float, 3> left{};
    std::array<float, 3> right{};
    const std::array<int64_t, 2> shape{2, 3};
    std::array<float*, 2> channels{left.data(), right.data()};
    const Tensor planar = Tensor::from_host_planar<float>(channels, shape);
    EXPECT_EQ(planar.dtype, ANIRA_DTYPE_F32) << "the element type names the dtype";
    EXPECT_EQ(planar.flags, static_cast<uint32_t>(ANIRA_TENSOR_PLANAR));
    EXPECT_EQ(planar.handle.planes.count, 2U);
    EXPECT_EQ(planar.plane<float>(0), left.data());
    EXPECT_EQ(planar.plane<float>(1), right.data());
    EXPECT_EQ(planar.plane<float>(2), nullptr);
    EXPECT_EQ(planar.plane<int16_t>(0), nullptr) << "another dtype";
    EXPECT_EQ(planar.data_f32(), nullptr) << "a planar tensor is never one block";
    EXPECT_EQ(planar.num_elements(), 6U);

    // Read-only planes: a const element type sets ANIRA_TENSOR_READ_ONLY.
    const std::array<const float*, 2> read{left.data(), right.data()};
    const Tensor readable = Tensor::from_host_planar<const float>(read, shape);
    EXPECT_EQ(
        readable.flags,
        static_cast<uint32_t>(ANIRA_TENSOR_PLANAR) | static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY));
    EXPECT_EQ(readable.plane<const float>(1), right.data());

    // One pointer per plane: a span of another size than shape[0] is refused like the C entry.
    const std::array<int64_t, 2> three{3, 3};
    const Tensor refused = Tensor::from_host_planar<float>(channels, three);
    EXPECT_EQ(refused.dtype, 0U);
    EXPECT_EQ(refused.flags, 0U);
    EXPECT_EQ(refused.num_elements(), 0U);
}

TEST(AbiCxx, TensorFromDlpackThrowsErrorWithTheStatus) {
    anira_test::DlpackProducer producer;
    producer.m_managed.dl_tensor.device.device_type = anira_test::kDLCUDA;
    const Thrown device =
        thrown_by([&] { static_cast<void>(Tensor::from_dlpack(&producer.m_managed)); });
    EXPECT_TRUE(device.m_thrown);
    EXPECT_EQ(device.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    EXPECT_NE(device.m_what.find("dlpack: device type 2"), std::string::npos) << device.m_what;
    EXPECT_EQ(producer.m_deleted, 0) << "the caller keeps a managed tensor anira refused";

    const Thrown null = thrown_by([] { static_cast<void>(Tensor::from_dlpack(nullptr)); });
    EXPECT_TRUE(null.m_thrown);
    EXPECT_EQ(null.m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(null.m_what.find("dlpack: NULL managed tensor"), std::string::npos) << null.m_what;

    producer.m_managed.dl_tensor.device.device_type = anira_test::kDLCPU;
    Tensor tensor = Tensor::from_dlpack(&producer.m_managed);
    EXPECT_EQ(tensor.data_f32(), producer.m_data.data());
    EXPECT_EQ(tensor.num_elements(), 6U);
    EXPECT_EQ(tensor.strides[0], 3);
    ASSERT_NE(tensor.release, nullptr);
    EXPECT_EQ(producer.m_deleted, 0);
    tensor.release(&tensor);  // the holder of the record releases it: once
    EXPECT_EQ(producer.m_deleted, 1);
    EXPECT_EQ(tensor.release, nullptr);
}

TEST(AbiCxx, SyncTokenResetsAndDups) {
    int event = 0;
    SyncToken token{};
    EXPECT_EQ(token.kind, static_cast<uint32_t>(ANIRA_SYNC_NONE)) << "value-initialised: zero";
    token.kind = static_cast<uint32_t>(ANIRA_SYNC_CUDA_EVENT);
    token.u.cuda_event = &event;
    const SyncToken copy = token.dup();  // a non-owning kind: a plain copy
    EXPECT_EQ(copy.kind, static_cast<uint32_t>(ANIRA_SYNC_CUDA_EVENT));
    EXPECT_EQ(copy.u.cuda_event, &event);
    const anira_sync_token* const record = &token;  // a SyncToken* is an anira_sync_token*
    EXPECT_EQ(record->u.cuda_event, &event);
    token.reset();
    EXPECT_EQ(token.kind, static_cast<uint32_t>(ANIRA_SYNC_NONE));
    EXPECT_EQ(token.u.cuda_event, nullptr);

    // An owning kind whose fd cannot be duplicated: dup() throws with the entry's status. The
    // token is left alone afterwards (a reset would close a descriptor it never owned).
    SyncToken broken{};
    broken.kind = static_cast<uint32_t>(ANIRA_SYNC_SYNC_FILE_FD);
    broken.u.fd = std::numeric_limits<int32_t>::max();
    const Thrown refused = thrown_by([&] { static_cast<void>(broken.dup()); });
    EXPECT_TRUE(refused.m_thrown);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_INVALID_ARGUMENT) << "not an open descriptor";
    EXPECT_NE(refused.m_what.find("anira_sync_token_dup"), std::string::npos) << refused.m_what;
}

// ---- the handler half (section 6) ---------------------------------------------------------
//
// anira::InferenceHandler, anira::InferenceThread and anira::log_rt over the C entries of
// anira/abi/handler.h and anira/abi/thread.h, on the bundled stereo gain model run by the
// pass-through engine of the custom row: output 0 is the stereo input behind the latency,
// output 1 (Static) the latest gain the host set.

namespace {

/// An anira.hpp context: MANUAL drain, as anira_test::Context, and `threads` pool threads.
anira::ContextConfig hpp_context_config(uint32_t threads = 2) {
    anira::ContextConfig config;
    config.realtime_threads(threads)
        .realtime_idle_wait(ANIRA_WAIT_SPIN_BACKOFF)
        .log_level(ANIRA_LOG_ERROR)
        .log_drain(ANIRA_LOG_DRAIN_MANUAL);
    return config;
}

/// The stereo gain model on the custom row, with the pass-through engine object added.
anira::Pipeline stereo_pipeline() {
    anira::Pipeline pipe;
    pipe.add_inference(anira_test::stereo_gain_with_custom(), {custom_row()});
    anira_test::add_passthrough(pipe.native());
    return pipe;
}

/// One stereo block per side, as planar tensors built once over the two planes of each side,
/// and the whole streams of both sides, per channel.
struct StereoStream {
    StereoStream() {
        for (size_t c = 0; c < 2; ++c) {
            m_in[c].assign(k_hop, 0.0F);
            m_out[c].assign(k_hop, -1.0F);
            m_in_planes[c] = m_in[c].data();
            m_out_planes[c] = m_out[c].data();
        }
        const std::array<int64_t, 2> extents{2, static_cast<int64_t>(k_hop)};
        m_source = Tensor::from_host_planar<float>(std::span<float* const>(m_in_planes), extents);
        m_sink = Tensor::from_host_planar<float>(std::span<float* const>(m_out_planes), extents);
    }

    /// Fills block k of the ramp (channel 1 at twice channel 0) into the source.
    void fill(size_t k) {
        const std::vector<float> ramp = anira_test::ramp(k + 1, k_hop);
        for (size_t c = 0; c < 2; ++c) {
            for (size_t n = 0; n < k_hop; ++n) { m_in[c][n] = ramp[n] * static_cast<float>(c + 1); }
            m_out[c].assign(k_hop, -1.0F);
        }
    }
    /// Appends the source and the sink to the streams.
    void record() {
        for (size_t c = 0; c < 2; ++c) {
            m_in_stream[c].insert(m_in_stream[c].end(), m_in[c].begin(), m_in[c].end());
            m_out_stream[c].insert(m_out_stream[c].end(), m_out[c].begin(), m_out[c].end());
        }
    }
    /// Both output channels are their input channel behind the latency; clears the streams.
    void expect_delayed(size_t latency, const char* what) {
        for (size_t c = 0; c < 2; ++c) {
            ASSERT_EQ(m_in_stream[c].size(), m_out_stream[c].size()) << what;
            for (size_t n = 0; n < m_out_stream[c].size(); ++n) {
                const float wanted = n < latency ? 0.0F : m_in_stream[c][n - latency];
                ASSERT_EQ(m_out_stream[c][n], wanted)
                    << what << ": channel " << c << ", sample " << n;
            }
            m_in_stream[c].clear();
            m_out_stream[c].clear();
        }
    }

    std::array<std::vector<float>, 2> m_in;
    std::array<std::vector<float>, 2> m_out;
    std::array<float*, 2> m_in_planes{};
    std::array<float*, 2> m_out_planes{};
    Tensor m_source{};
    Tensor m_sink{};
    std::array<std::vector<float>, 2> m_in_stream;
    std::array<std::vector<float>, 2> m_out_stream;
};

constexpr size_t k_stream_blocks = 4;
constexpr double k_wait_ms = 20000.0;

}  // namespace

// The handler is a move-only RAII handle; it prepares from every contract form and reports
// the plans of its report, its entry count and its latencies; an Async contract and a
// pipeline whose engine is missing throw anira::Error with the C entry's status.
TEST(AbiCxx, TheHandlerIsMoveOnlyAndPreparesFromEveryContractForm) {
    anira::Context context(hpp_context_config());
    const anira::Pipeline pipe = stereo_pipeline();
    expect_move_semantics(anira::InferenceHandler(context, pipe),
                          anira::InferenceHandler(context, pipe));

    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.plan_report().num_plans(), 0U) << "no report before the first prepare";
    EXPECT_TRUE(handler.get_latencies().empty());

    const anira::Hard hard{.host_block_min = static_cast<double>(k_hop),
                           .host_block_max = static_cast<double>(k_hop),
                           .host_rate = anira_test::k_rate,
                           .budget = std::chrono::milliseconds(5),
                           .warmup = ANIRA_WARMUP_NONE};
    EXPECT_EQ(handler.prepare(hard).num_plans(), 1U) << "the Hard aggregate";
    EXPECT_EQ(handler.prepare(anira::Contract{hard}).num_plans(), 1U) << "the variant";
    EXPECT_EQ(handler.prepare(anira_test::explicit_contract()).num_plans(), 1U) << "a handle";
    EXPECT_EQ(handler.plan_report().num_plans(), 1U);
    EXPECT_EQ(handler.plan_report().native(), anira_handler_plan_report(handler.native()));
    EXPECT_EQ(handler.num_entries(), anira_handler_num_entries(handler.native()));
    EXPECT_GT(handler.num_entries(), 0U);
    const std::vector<uint32_t> latencies = handler.get_latencies();
    ASSERT_EQ(latencies.size(), 2U) << "one per output slot";
    EXPECT_EQ(latencies[0], handler.get_latency(0));
    EXPECT_EQ(latencies[0], handler.get_latency()) << "slot 0 is the default";
    EXPECT_EQ(latencies[1], 0U) << "the Static output has no latency";
    EXPECT_EQ(handler.get_plan(), 0U);

    // A window_max below the Streamed anchor's window leaves a job no window (#346).
    const Thrown async =
        thrown_by([&] { static_cast<void>(handler.prepare(anira::Async{.window_max = 1})); });
    EXPECT_TRUE(async.m_thrown);
    EXPECT_EQ(async.m_status, ANIRA_ERROR_CONFIG) << async.m_what;

    anira::Pipeline no_engine;
    no_engine.add_inference(anira_test::stereo_gain_with_custom(), {custom_row()});
    const Thrown missing =
        thrown_by([&] { const anira::InferenceHandler refused(context, no_engine); });
    EXPECT_TRUE(missing.m_thrown) << "the custom row's engine is not in the pipeline";
    EXPECT_NE(missing.m_status, ANIRA_OK);
}

// A Hard aggregate that names only its host blocks prepares with the library's defaults: the
// budget the warm-up pass measures (positive on every plan), UNTIL_STABLE's four inferences or
// more, the session sized for the slowest plan.
TEST(AbiCxx, AHardWithItsHostBlocksAlonePreparesWithTheDefaults) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira::Context context(hpp_context_config());
    anira::InferenceHandler handler(context, stereo_pipeline());
    const anira::PlanReport report =
        handler.prepare(anira::Hard{.host_block_min = static_cast<double>(k_hop),
                                    .host_block_max = static_cast<double>(k_hop),
                                    .host_rate = 48000.0});
    double slowest = 0.0;
    for (const anira_plan_info& plan : report.plans()) {
        EXPECT_GT(plan.budget_ms, 0.0);
        EXPECT_GE(plan.warmup_iterations, 4U);
        EXPECT_LE(plan.warmup_iterations, 32U);
        slowest = std::max(slowest, plan.budget_ms);
    }
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler.native());
    ASSERT_NE(session, nullptr);
    EXPECT_DOUBLE_EQ(session->hard_stream().m_budget.peak(), slowest);
}

// The Hard entries over one slot and over every slot, the push/pop pair and the _wait twins
// carry the stereo stream behind the latency, each form after a reset; the Static pair sets
// the gain input and reads the output the engine copied it to.
TEST(AbiCxx, TheHardFormsAndTheirTwinsCarryTheStereoStream) {
    anira::Context context(hpp_context_config());
    anira::InferenceHandler handler(context, stereo_pipeline());
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()).num_plans(), 1U);
    const size_t latency = handler.get_latency(0);
    StereoStream stream;

    float gain = 0.25F;
    float gain_out = -1.0F;
    const std::array<int64_t, 1> scalar{1};
    const Tensor gain_source = Tensor::from_host(&gain, ANIRA_DTYPE_F32, scalar);
    const Tensor gain_sink = Tensor::from_host(&gain_out, ANIRA_DTYPE_F32, scalar);
    EXPECT_EQ(handler.set_static_input(1, gain_source), ANIRA_OK);

    // process over one slot of each side, then the wait for the block's inference.
    for (size_t k = 0; k < k_stream_blocks; ++k) {
        stream.fill(k);
        const size_t prev = anira_test::available(handler.native());
        size_t delivered = 0;
        ASSERT_EQ(handler.process(stream.m_source, 0, stream.m_sink, 0, &delivered), ANIRA_OK);
        EXPECT_EQ(delivered, k_hop);
        anira_test::wait_for_block(handler.native(), prev);
        ASSERT_FALSE(HasFatalFailure());
        stream.record();
    }
    stream.expect_delayed(latency, "process");
    EXPECT_EQ(handler.get_static_output(1, gain_sink), ANIRA_OK);
    EXPECT_EQ(gain_out, 0.25F) << "the engine copied the Static input to the Static output";

    // process over every slot: the Static elements travel whole, the gain set and read
    // with the block.
    handler.reset();
    for (size_t k = 0; k < k_stream_blocks; ++k) {
        stream.fill(k);
        const size_t prev = anira_test::available(handler.native());
        const std::array<Tensor, 2> inputs{stream.m_source, gain_source};
        const std::array<Tensor, 2> outputs{stream.m_sink, gain_sink};
        std::array<size_t, 2> delivered{};
        ASSERT_EQ(handler.process(inputs, outputs, delivered.data()), ANIRA_OK);
        EXPECT_EQ(delivered[0], k_hop);
        anira_test::wait_for_block(handler.native(), prev);
        ASSERT_FALSE(HasFatalFailure());
        stream.record();
    }
    stream.expect_delayed(latency, "process over every slot");
    gain = 0.5F;
    gain_out = -1.0F;
    stream.fill(0);
    {
        const size_t prev = anira_test::available(handler.native());
        const std::array<Tensor, 2> inputs{stream.m_source, gain_source};
        const std::array<Tensor, 2> outputs{stream.m_sink, gain_sink};
        ASSERT_EQ(handler.process(inputs, outputs), ANIRA_OK);
        anira_test::wait_for_block(handler.native(), prev);
        ASSERT_FALSE(HasFatalFailure());
    }
    EXPECT_EQ(handler.get_static_output(1, gain_sink), ANIRA_OK);
    EXPECT_EQ(gain_out, 0.5F) << "the multi form's Static element is the gain of its block";

    // process_wait waits for the inference the call needs, in both forms.
    handler.reset();
    for (size_t k = 0; k < k_stream_blocks; ++k) {
        stream.fill(k);
        size_t delivered = 0;
        if (k % 2 == 0) {
            ASSERT_EQ(handler.process_wait(stream.m_source,
                                           0,
                                           stream.m_sink,
                                           0,
                                           ANIRA_WAIT_FOREVER,
                                           &delivered),
                      ANIRA_OK);
        } else {
            const std::array<Tensor, 2> inputs{stream.m_source, gain_source};
            const std::array<Tensor, 2> outputs{stream.m_sink, gain_sink};
            std::array<size_t, 2> multi{};
            ASSERT_EQ(handler.process_wait(inputs, outputs, k_wait_ms, multi.data()), ANIRA_OK);
            delivered = multi[0];
        }
        EXPECT_EQ(delivered, k_hop);
        stream.record();
    }
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
    stream.expect_delayed(latency, "process_wait");

    // push_data, then the pop that waits for the pushed block's inference, both forms.
    handler.reset();
    for (size_t k = 0; k < k_stream_blocks; ++k) {
        stream.fill(k);
        size_t delivered = 0;
        if (k % 2 == 0) {
            ASSERT_EQ(handler.push_data(stream.m_source, 0), ANIRA_OK);
            ASSERT_EQ(handler.pop_data_wait(stream.m_sink, 0, k_wait_ms, &delivered), ANIRA_OK);
        } else {
            const std::array<Tensor, 2> inputs{stream.m_source, gain_source};
            const std::array<Tensor, 2> outputs{stream.m_sink, gain_sink};
            std::array<size_t, 2> multi{};
            ASSERT_EQ(handler.push_data(inputs), ANIRA_OK);
            ASSERT_EQ(handler.pop_data_wait(outputs, k_wait_ms, multi.data()), ANIRA_OK);
            delivered = multi[0];
        }
        EXPECT_EQ(delivered, k_hop);
        stream.record();
    }
    stream.expect_delayed(latency, "push_data + pop_data_wait");

    // The plain pop delivers what the ring holds and never waits. The pop twin before it waited
    // for its own block alone, so the last pushed block's inference may still be in flight:
    // settle the stream first (every inference collected, the ring holding the latency), then the
    // pop has its block whenever the latency is a block or more.
    anira_test::wait_for_available(handler.native(), latency);
    ASSERT_FALSE(HasFatalFailure());
    size_t waiting = 0;
    ASSERT_EQ(handler.get_available_samples(0, 0, &waiting), ANIRA_OK);
    EXPECT_EQ(waiting, latency);
    size_t delivered = 0;
    EXPECT_EQ(handler.pop_data(stream.m_sink, 0, &delivered),
              latency >= k_hop ? ANIRA_OK : ANIRA_MISSED);
    EXPECT_EQ(delivered, latency >= k_hop ? k_hop : 0U);
    EXPECT_EQ(handler.rt_error(), ANIRA_OK);
}

// set_plan takes a dense index of the report: out of range it is a no-op recorded as
// ANIRA_ERROR_CONFIG in rt_error, which reset clears.
TEST(AbiCxx, TheHandlersSetPlanRefusesAnIndexOutOfRange) {
    anira::Context context(hpp_context_config());
    anira::InferenceHandler handler(context, stereo_pipeline());
    EXPECT_EQ(handler.set_plan(0), ANIRA_ERROR_NOT_PREPARED);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()).num_plans(), 1U);
    EXPECT_EQ(handler.set_plan(0), ANIRA_OK);
    EXPECT_EQ(handler.set_plan(1), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(handler.get_plan(), 0U) << "a no-op";
    EXPECT_EQ(handler.rt_error(), ANIRA_ERROR_CONFIG);
    handler.reset();
    EXPECT_EQ(handler.rt_error(), ANIRA_OK) << "reset clears rt_error";
}

// An InferenceThread of the host's on a context without pool threads: execute() runs the
// block's inference on the test's thread, start() runs the loop on a thread of anira's, stop()
// joins it; anira::shutdown is refused while the context and the handler live.
TEST(AbiCxx, AnInferenceThreadRunsTheHandlersInferences) {
    anira::Context context(hpp_context_config(0));
    anira::InferenceHandler handler(context, stereo_pipeline());
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()).num_plans(), 1U);
    const size_t latency = handler.get_latency(0);
    StereoStream stream;
    expect_move_semantics(anira::InferenceThread(context, ANIRA_THREAD_REALTIME),
                          anira::InferenceThread(context, ANIRA_THREAD_NORMAL));
    anira::InferenceThread thread(context, ANIRA_THREAD_REALTIME);
    EXPECT_FALSE(thread.is_running());
    EXPECT_FALSE(thread.has_exited());
    EXPECT_FALSE(thread.should_exit());

    // execute() on this thread until the block came back (when the process already has a
    // pool, from a test that ran before in this process, a pool thread may run it instead).
    for (size_t k = 0; k < 2; ++k) {
        stream.fill(k);
        const size_t prev = anira_test::available(handler.native());
        ASSERT_EQ(handler.process(stream.m_source, 0, stream.m_sink, 0), ANIRA_OK);
        const auto start = std::chrono::steady_clock::now();
        while (anira_test::available(handler.native()) != prev) {
            static_cast<void>(thread.execute());
            ASSERT_LT(std::chrono::steady_clock::now() - start,
                      std::chrono::seconds(anira_test::k_wait_s));
        }
        stream.record();
    }

    thread.start();
    EXPECT_TRUE(thread.is_running());
    for (size_t k = 2; k < k_stream_blocks; ++k) {
        stream.fill(k);
        const size_t prev = anira_test::available(handler.native());
        ASSERT_EQ(handler.process(stream.m_source, 0, stream.m_sink, 0), ANIRA_OK);
        anira_test::wait_for_block(handler.native(), prev);
        ASSERT_FALSE(HasFatalFailure());
        stream.record();
    }
    stream.expect_delayed(latency, "the host's inference thread");
    EXPECT_EQ(anira::shutdown(), ANIRA_ERROR_INVALID_STATE) << "a context and a handler live";

    thread.stop();
    EXPECT_FALSE(thread.is_running());
    EXPECT_TRUE(thread.has_exited()) << "stop joined the loop";
}

// log_rt queues one record from a real-time thread; the drain delivers it with source "rt".
TEST(AbiCxx, LogRtQueuesARecordTheDrainDelivers) {
    const anira::Context context(hpp_context_config());
    anira_test::RecordCollector collector;
    anira::log_rt(ANIRA_LOG_ERROR, "anira.test", "anira.hpp log_rt record", 7, 9);
    static_cast<void>(anira::drain_log());
    EXPECT_EQ(anira_test::count_records(collector, "anira.hpp log_rt record", "rt"), 1U);
}
