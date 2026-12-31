// The validator the C handler prepares its sessions with (src/capi/validate.h), white-box, under
// the classification of the C firewall (see classified() below): every section-2 rule is
// ANIRA_ERROR_CONFIG with a message naming the tensor or the entry, everything this pre-release
// cannot do is ANIRA_ERROR_NOT_SUPPORTED, and a valid configuration derives the facts the session
// reads by reference (capi::Derived: every tensor's extents, hop and channel count, the surviving
// rows, the anchor, the exclusivity).

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../support/v2_documents.h"
#include "capi/ext_registry.h"
#include "capi/handles.h"
#include "capi/validate.h"
#include "fixtures.h"
#include "scheduler/HardStream.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/SessionElement.h"
#include "utils/StatusError.h"

namespace {

using anira::ContractHandle;
using anira::Hard;
using anira::ModelConfig;
using anira::TensorSpec;

constexpr const char* k_custom = "anira.v2.custom";

/// A streamed float32 spec [batch 1, channel <channels>, time <time>] with a fixed window.
TensorSpec streamed(std::string_view name, int64_t time = 512, int64_t channels = 1) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_BATCH, 1)
        .axis(1, ANIRA_AXIS_CHANNEL, channels)
        .axis(2, ANIRA_AXIS_TIME, time)
        .window(time, time, 0);
    return spec;
}

/// A streamed float32 spec [time] with a flexible window over a dynamic Time extent.
TensorSpec flexible(std::string_view name,
                    int64_t window_min,
                    int64_t window_max = ANIRA_UNBOUNDED,
                    int64_t overlap = 0) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC).window(window_min, window_max, overlap);
    return spec;
}

/// A static float32 scalar.
TensorSpec scalar(std::string_view name) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC);
    spec.axis(0, ANIRA_AXIS_ANY, 1);
    return spec;
}

/// The smallest valid configuration: one custom entry, one streamed input and output.
ModelConfig minimal() {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in"));
    model.output(streamed("out"));
    return model;
}

/// The contract the 2.x runtime accepts: an explicit budget and a fixed warmup.
Hard explicit_hard() {
    Hard hard{.budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    return hard;
}

/// explicit_hard() at a fixed host block, in anchor elements, at 48 kHz.
Hard host_blocks(double block) {
    Hard hard = explicit_hard();
    hard.host_block_min = block;
    hard.host_block_max = block;
    hard.host_rate = 48000;
    return hard;
}

/// The validator's throw as the status the C entries return, the classification of the C
/// firewall (src/capi/error.cpp): an anira::StatusError is its status, a std::invalid_argument
/// ANIRA_ERROR_CONFIG; the message lands in err.
template <class Body>
anira_status classified(anira_error* err, Body&& body) {
    const auto fail = [err](anira_status status, const char* what) {
        if (err != nullptr) {
            err->status = status;
            std::snprintf(err->message, sizeof(err->message), "%s", what);
        }
        return status;
    };
    try {
        body();
        return ANIRA_OK;
    } catch (const anira::StatusError& e) {
        return fail(e.status(), e.what());
    } catch (const std::invalid_argument& e) { return fail(ANIRA_ERROR_CONFIG, e.what()); }
}

struct Outcome {
    anira_status m_status = ANIRA_OK;
    std::string m_message;
    anira::capi::Derived m_derived;
};

/// What the validator derives for a model under a Hard contract; the candidates name engines on
/// the CPU path, ANIRA_ENGINE_CUSTOM the custom rows of anira.v2.custom; none keeps every row.
Outcome derive(const ModelConfig& model,
               const ContractHandle& contract,
               const std::vector<anira_engine>* candidates = nullptr) {
    std::vector<anira_backend_id> ids;
    for (size_t i = 0; candidates != nullptr && i < candidates->size(); ++i) {
        const bool custom = (*candidates)[i] == ANIRA_ENGINE_CUSTOM;
        ids.push_back(anira_backend_id{.struct_size = sizeof(anira_backend_id),
                                       .engine = static_cast<uint32_t>((*candidates)[i]),
                                       .provider = ANIRA_PROVIDER_CPU,
                                       .engine_id = custom ? k_custom : nullptr});
    }
    Outcome outcome;
    anira_error err = ANIRA_ERROR_INIT;
    outcome.m_status = classified(&err, [&] {
        anira::capi::validate(*model.native(),
                              contract.native(),
                              candidates != nullptr ? ids.data() : nullptr,
                              static_cast<uint32_t>(ids.size()),
                              outcome.m_derived);
    });
    outcome.m_message = err.message;
    return outcome;
}

Outcome derive(const ModelConfig& model, const Hard& hard = explicit_hard()) {
    const ContractHandle contract(hard);
    return derive(model, contract);
}

/// What the validator derives without a contract: anira_handler_create's structural pass, whose
/// anchor rules are the Async contract's (a Buffer anchor, a model without an anchor).
Outcome derive_structural(const ModelConfig& model) {
    Outcome outcome;
    anira_error err = ANIRA_ERROR_INIT;
    outcome.m_status = classified(&err, [&] {
        anira::capi::validate(*model.native(), nullptr, nullptr, 0, outcome.m_derived);
    });
    outcome.m_message = err.message;
    return outcome;
}

/// The facts of one side of a derivation, per slot, in the shape of the expectations below.
using Shapes = std::vector<std::vector<int64_t>>;
Shapes dims(const std::vector<anira::capi::DerivedSpec>& side) {
    Shapes shapes;
    shapes.reserve(side.size());
    for (const anira::capi::DerivedSpec& spec : side) { shapes.push_back(spec.m_dims); }
    return shapes;
}
std::vector<size_t> hops(const std::vector<anira::capi::DerivedSpec>& side) {
    std::vector<size_t> result;
    result.reserve(side.size());
    for (const anira::capi::DerivedSpec& spec : side) {
        result.push_back(static_cast<size_t>(spec.m_hop));
    }
    return result;
}
std::vector<size_t> channels(const std::vector<anira::capi::DerivedSpec>& side) {
    std::vector<size_t> result;
    result.reserve(side.size());
    for (const anira::capi::DerivedSpec& spec : side) {
        result.push_back(static_cast<size_t>(spec.m_channels));
    }
    return result;
}
std::vector<size_t> elements(const std::vector<anira::capi::DerivedSpec>& side) {
    std::vector<size_t> result;
    result.reserve(side.size());
    for (const anira::capi::DerivedSpec& spec : side) {
        size_t count = 1;
        for (const int64_t extent : spec.m_dims) { count *= static_cast<size_t>(extent); }
        result.push_back(count);
    }
    return result;
}

/// The extents a row's engine is handed for one tensor: the derived extents under the row's
/// layout for it, if it has one.
std::vector<int64_t> engine_dims(const anira::capi::ModelEntry& row,
                                 const anira_tensor_spec& spec,
                                 const anira::capi::DerivedSpec& derived) {
    const auto binding = row.m_tensors.find(spec.m_name);
    return anira::capi::engine_dims_of(
        spec,
        derived,
        binding == row.m_tensors.end() ? std::vector<uint32_t>{} : binding->second.m_layout);
}

/// The index of a row's engine's Time axis for one tensor: the derived Time axis under the
/// row's layout for it, if it has one.
std::optional<size_t> engine_time_axis(const anira::capi::ModelEntry& row,
                                       const anira_tensor_spec& spec,
                                       const anira::capi::DerivedSpec& derived) {
    const auto binding = row.m_tensors.find(spec.m_name);
    return anira::capi::engine_time_axis(
        derived,
        binding == row.m_tensors.end() ? std::vector<uint32_t>{} : binding->second.m_layout);
}

void expect_contains(const std::string& message, std::string_view needle) {
    EXPECT_NE(message.find(needle), std::string::npos)
        << "expected \"" << needle << "\" in \"" << message << "\"";
}

/// An engine this build does not carry, if there is one.
std::optional<anira_engine> missing_engine() {
    const std::vector<anira_engine> enabled = anira::capi::enabled_engines();
    for (anira_engine engine : {ANIRA_ENGINE_ONNXRUNTIME,
                                ANIRA_ENGINE_LIBTORCH,
                                ANIRA_ENGINE_TFLITE,
                                ANIRA_ENGINE_LITERT,
                                ANIRA_ENGINE_EXECUTORCH}) {
        if (std::ranges::find(enabled, engine) == enabled.end()) { return engine; }
    }
    return std::nullopt;
}

}  // namespace

// ============================================================================
// The mapping of a valid configuration
// ============================================================================

// The smallest valid configuration: one custom row, one Streamed input and one output of
// [batch 1, channel 1, time 512] with a fixed window and no context.
TEST(AbiValidate, TheMinimalConfigDerivesOneStreamEachWay) {
    const Outcome outcome = derive(minimal());
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& d = outcome.m_derived;
    EXPECT_EQ(dims(d.m_inputs), (Shapes{{1, 1, 512}}));
    EXPECT_EQ(dims(d.m_outputs), (Shapes{{1, 1, 512}}));
    EXPECT_EQ(hops(d.m_inputs), (std::vector<size_t>{512}));
    EXPECT_EQ(hops(d.m_outputs), (std::vector<size_t>{512}));
    EXPECT_EQ(channels(d.m_inputs), (std::vector<size_t>{1}));
    EXPECT_EQ(channels(d.m_outputs), (std::vector<size_t>{1}));
    EXPECT_EQ(d.m_rows, (std::vector<size_t>{0}));
    EXPECT_FALSE(d.m_anchor_named);
    EXPECT_TRUE(d.m_anchor_is_input);
    EXPECT_EQ(d.m_anchor_index, 0U);
    EXPECT_FALSE(d.m_stateful);
}

// A stateful model runs one inference at a time, whatever its instance count says (the core
// takes one instance for an exclusive session); a stateless one without a State pair does not.
TEST(AbiValidate, AStatefulModelIsExclusive) {
    ModelConfig model = minimal();
    model.state(ANIRA_MODEL_STATEFUL).max_instances(3);
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_TRUE(outcome.m_derived.m_stateful);

    ModelConfig stateless = minimal();
    stateless.state(ANIRA_MODEL_STATELESS);
    const Outcome plain = derive(stateless);
    ASSERT_EQ(plain.m_status, ANIRA_OK) << plain.m_message;
    EXPECT_FALSE(plain.m_derived.m_stateful);
}

// The CNN shape: window 15380 with overlap 13332 is a hop of 2048 over a {1, 1, 15380} tensor.
TEST(AbiValidate, WindowMinusContextIsTheHop) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 1)
                    .axis(2, ANIRA_AXIS_TIME, 15380)
                    .window(15380, 15380, 13332));
    model.output(streamed("out", 2048));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& cfg = outcome.m_derived;
    EXPECT_EQ(dims(cfg.m_inputs), (Shapes{{1, 1, 15380}}));
    EXPECT_EQ(hops(cfg.m_inputs), (std::vector<size_t>{2048}));
    EXPECT_EQ(hops(cfg.m_outputs), (std::vector<size_t>{2048}));
    EXPECT_EQ(elements(cfg.m_inputs), (std::vector<size_t>{15380}));
}

// The upgraded HybridNN literal: {256, 1, 150} with size 256 is window 38400 / overlap 38144.
// The fixture names one ONNX Runtime row, so the case needs that engine in the build.
TEST(AbiValidate, UpgradedHybridNnLiteralKeepsTheV2Hop) {
#ifndef USE_ONNXRUNTIME
    GTEST_SKIP() << "the fixture's only model entry is an ONNX Runtime row";
#else
    ModelConfig model = ModelConfig::from_json(anira_test::k_hybrid_v2);
    ASSERT_TRUE(model.upgraded());
    const std::optional<ContractHandle> legacy = model.take_legacy_contract();
    if (!legacy.has_value()) { FAIL() << "the upgrade holds back a legacy contract"; }
    const std::vector<anira_engine> candidates = anira::capi::enabled_engines();
    const Outcome outcome = derive(model, *legacy, &candidates);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops(outcome.m_derived.m_inputs), (std::vector<size_t>{256}));
    EXPECT_EQ(dims(outcome.m_derived.m_inputs), (Shapes{{256, 1, 150}}));
#endif
}

TEST(AbiValidate, ChannelExtentAndHopLandInTheDerivedSpecs) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in", 2048, 2));
    model.input(scalar("gain"));
    model.output(streamed("out", 2048, 2).latency(2048));
    model.output(scalar("gain_out"));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& cfg = outcome.m_derived;
    EXPECT_EQ(channels(cfg.m_inputs), (std::vector<size_t>{2, 1}));
    EXPECT_EQ(channels(cfg.m_outputs), (std::vector<size_t>{2, 1}));
    EXPECT_EQ(hops(cfg.m_inputs), (std::vector<size_t>{2048, 0}));
    EXPECT_EQ(hops(cfg.m_outputs), (std::vector<size_t>{2048, 0}));
    // The model's own latency the session primes the ring with is the spec's.
    EXPECT_EQ(model.native()->m_outputs[0].m_latency, 2048);
    EXPECT_EQ(model.native()->m_outputs[1].m_latency, 0);
    EXPECT_EQ(dims(cfg.m_inputs), (Shapes{{1, 2, 2048}, {1}}));
}

// The Channel tag maps onto ring channels on a Streamed tensor only. A Static or a Buffer
// tensor has the spec's shape, a Channel axis of any extent included: it is one channel with
// the full extents, and it moves as the product of its extents.
TEST(AbiValidate, AChannelAxisOfAnyExtentOnANonStreamedSpec) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in", 512, 2));
    model.input(TensorSpec("cond", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 2)
                    .axis(2, ANIRA_AXIS_ANY, 3));
    model.input(TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 4)
                    .axis(2, ANIRA_AXIS_TIME, 64));
    model.output(streamed("out", 512, 2));
    model.output(TensorSpec("meter", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                     .axis(0, ANIRA_AXIS_CHANNEL, 2)
                     .axis(1, ANIRA_AXIS_FEATURE, 5));
    model.output(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                     .axis(0, ANIRA_AXIS_CHANNEL, 3)
                     .axis(1, ANIRA_AXIS_HEIGHT, 2)
                     .axis(2, ANIRA_AXIS_WIDTH, 2));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& cfg = outcome.m_derived;
    EXPECT_EQ(channels(cfg.m_inputs), (std::vector<size_t>{2, 1, 1}));
    EXPECT_EQ(channels(cfg.m_outputs), (std::vector<size_t>{2, 1, 1}));
    EXPECT_EQ(hops(cfg.m_inputs), (std::vector<size_t>{512, 0, 0}));
    EXPECT_EQ(hops(cfg.m_outputs), (std::vector<size_t>{512, 0, 0}));
    EXPECT_EQ(dims(cfg.m_inputs), (Shapes{{1, 2, 512}, {1, 2, 3}, {1, 4, 64}}));
    EXPECT_EQ(dims(cfg.m_outputs), (Shapes{{1, 2, 512}, {2, 5}, {3, 2, 2}}));
    EXPECT_EQ(elements(cfg.m_inputs), (std::vector<size_t>{1024, 6, 256}));
    EXPECT_EQ(elements(cfg.m_outputs), (std::vector<size_t>{1024, 10, 12}));
}

// Declared state, which the handler pairs its ports by: a State spec is derived like a Static
// one, at its own position of the list (hop 0, one channel, its extents, a Channel axis of any
// extent), and a pair makes the session exclusive.
TEST(AbiValidate, AStatePairKeepsItsListPositionsAndForcesStateful) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.state(ANIRA_MODEL_STATELESS);
    TensorSpec h_in("h_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    h_in.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 2).axis(2, ANIRA_AXIS_ANY, 2);
    ASSERT_EQ(anira_tensor_spec_set_state_source(h_in.native(), "h_out"), ANIRA_OK);
    TensorSpec h_out("h_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    h_out.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 2).axis(2, ANIRA_AXIS_ANY, 2);
    // The state first on the input side and last on the output side.
    model.input(h_in).input(streamed("in", 512, 2));
    model.output(streamed("out", 512, 2)).output(h_out);

    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& cfg = outcome.m_derived;
    EXPECT_EQ(hops(cfg.m_inputs), (std::vector<size_t>{0, 512}));
    EXPECT_EQ(hops(cfg.m_outputs), (std::vector<size_t>{512, 0}));
    EXPECT_EQ(channels(cfg.m_inputs), (std::vector<size_t>{1, 2}));
    EXPECT_EQ(channels(cfg.m_outputs), (std::vector<size_t>{2, 1}));
    EXPECT_EQ(dims(cfg.m_inputs), (Shapes{{1, 2, 2}, {1, 2, 512}}));
    EXPECT_EQ(dims(cfg.m_outputs), (Shapes{{1, 2, 512}, {1, 2, 2}}));
    EXPECT_TRUE(cfg.m_stateful) << "a pair forces Stateful";

    const std::vector<anira::capi::StateLink> links = anira::capi::state_links(*model.native());
    ASSERT_EQ(links.size(), 1U);
    EXPECT_EQ(links[0].m_input, 0U);
    EXPECT_EQ(links[0].m_output, 1U);

    // The same model without the pair keeps what it says.
    ModelConfig stateless = minimal();
    stateless.state(ANIRA_MODEL_STATELESS);
    const Outcome plain = derive(stateless);
    ASSERT_EQ(plain.m_status, ANIRA_OK) << plain.m_message;
    EXPECT_FALSE(plain.m_derived.m_stateful);
    EXPECT_TRUE(anira::capi::state_links(*minimal().native()).empty());
}

TEST(AbiValidate, ADynamicTimeExtentResolvesToTheWindow) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 1)
                    .axis(2, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                    .window(1024, 1024, 0));
    model.output(streamed("out", 1024));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(dims(outcome.m_derived.m_inputs), (Shapes{{1, 1, 1024}}));
}

// No host block pins a flexible window (D31): the anchor hops are the model's, every hop its
// windows and time ratios allow, and a flexible window's window_used is the one at the smallest of
// them, whatever the blocks: the smallest a call runs (each runs its largest legal windows, D22).
// A call runs at most the largest legal anchor hop at or below what it can hold: fewer elements
// than the smallest waiting beside one host block's (call_anchor_hops).
TEST(AbiValidate, AFlexibleWindowIsDerivedAtTheSmallestAnchorHopWhateverTheBlocks) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                    .window(256, ANIRA_UNBOUNDED, 64));
    model.output(TensorSpec("out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                     .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                     .window(1, ANIRA_UNBOUNDED, 0));
    const ContractHandle contract(host_blocks(512));
    const Outcome outcome = derive(model, contract);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    // The input's smallest window, 256, is a hop of 192 beside its overlap of 64; the output
    // (time ratio 1/1, a flexible window's default) follows that hop.
    EXPECT_EQ(outcome.m_derived.m_anchor_hops,
              (anira::capi::AnchorHops{.m_first = 192,
                                       .m_step = 1,
                                       .m_last = std::numeric_limits<int64_t>::max()}));
    EXPECT_EQ(dims(outcome.m_derived.m_inputs), (Shapes{{256}}));
    EXPECT_EQ(hops(outcome.m_derived.m_inputs), (std::vector<size_t>{192}));
    EXPECT_EQ(dims(outcome.m_derived.m_outputs), (Shapes{{192}}));
    // A call holds at most 191 waiting elements beside a block of 512.
    const anira::capi::CallAnchorHops calls =
        anira::capi::call_anchor_hops(outcome.m_derived, *contract.native()->hard());
    EXPECT_EQ(calls.m_smallest, 192);
    EXPECT_EQ(calls.m_step, 1);
    EXPECT_EQ(calls.m_largest, 703);
    EXPECT_EQ(anira::capi::window_at_anchor_hop(outcome.m_derived.m_inputs[0], calls.m_largest),
              767);

    // Without host blocks the same derivation.
    const Outcome structural = derive_structural(model);
    ASSERT_EQ(structural.m_status, ANIRA_OK) << structural.m_message;
    EXPECT_EQ(structural.m_derived.m_anchor_hops, outcome.m_derived.m_anchor_hops);
    EXPECT_EQ(dims(structural.m_derived.m_inputs), (Shapes{{256}}));

    // window_max caps the largest anchor hop, and with it the largest window a call runs.
    ModelConfig capped;
    capped.add_model_path(k_custom, "model.custom");
    capped.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                     .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                     .window(256, 300, 64));
    capped.output(flexible("out", 1));
    const Outcome clamped = derive(capped, contract);
    ASSERT_EQ(clamped.m_status, ANIRA_OK) << clamped.m_message;
    EXPECT_EQ(dims(clamped.m_derived.m_inputs), (Shapes{{256}}));
    const anira::capi::CallAnchorHops clamped_calls =
        anira::capi::call_anchor_hops(clamped.m_derived, *contract.native()->hard());
    EXPECT_EQ(clamped_calls.m_largest, 236);
    EXPECT_EQ(
        anira::capi::window_at_anchor_hop(clamped.m_derived.m_inputs[0], clamped_calls.m_largest),
        300);
}

// A flexible window follows the anchor hop scaled by its time ratio. The anchor's fixed window
// is the anchor hop whatever the block: under the block 1024 one inference runs every second
// call, and the output still gets its whole sample per inference.
TEST(AbiValidate, ATimeRatioScalesTheAnchorHopIntoTheFlexibleWindow) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in", 2048));
    model.output(flexible("out", 1).time_ratio(1, 2048));
    for (const double block : {2048.0, 1024.0, 4096.0}) {
        SCOPED_TRACE(block);
        const Outcome outcome = derive(model, host_blocks(block));
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        EXPECT_EQ(hops(outcome.m_derived.m_inputs), (std::vector<size_t>{2048}));
        EXPECT_EQ(hops(outcome.m_derived.m_outputs), (std::vector<size_t>{1}));
        EXPECT_FALSE(outcome.m_derived.m_anchor_hops.varies()) << "the fixed anchor fixes them";
    }
}

// The anchor hops are the joint grid of the time ratios (D31): a time ratio of 1/2048 makes every
// anchor hop a multiple of 2048. Every block derives the smallest, 2048; the largest a call runs
// is the largest multiple a call can hold (2047 waiting beside the block), so a block of 3000 runs
// up to 4096 per inference, one of 512 or a fractional one 2048 alone.
TEST(AbiValidate, TheAnchorHopsAreTheJointGridOfTheTimeRatios) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(flexible("audio", 1));
    model.output(flexible("latent", 1).time_ratio(1, 2048));
    struct Case {
        double m_block;
        int64_t m_largest;
    };
    for (const Case c : {Case{.m_block = 3000.0, .m_largest = 4096},
                         Case{.m_block = 4096.0, .m_largest = 4096},
                         Case{.m_block = 6000.0, .m_largest = 6144},
                         Case{.m_block = 512.0, .m_largest = 2048},
                         Case{.m_block = 0.25, .m_largest = 2048}}) {
        SCOPED_TRACE(c.m_block);
        const ContractHandle contract(host_blocks(c.m_block));
        const Outcome outcome = derive(model, contract);
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        EXPECT_EQ(outcome.m_derived.m_anchor_hops,
                  (anira::capi::AnchorHops{.m_first = 2048,
                                           .m_step = 2048,
                                           .m_last = std::numeric_limits<int64_t>::max()}));
        EXPECT_EQ(dims(outcome.m_derived.m_inputs), (Shapes{{2048}}));
        EXPECT_EQ(hops(outcome.m_derived.m_outputs), (std::vector<size_t>{1}));
        EXPECT_EQ(
            anira::capi::call_anchor_hops(outcome.m_derived, *contract.native()->hard()).m_largest,
            c.m_largest);
    }

    // window_max caps the anchor hops: the largest multiple within it.
    ModelConfig capped;
    capped.add_model_path(k_custom, "model.custom");
    capped.input(flexible("audio", 1, 5000));
    capped.output(flexible("latent", 1).time_ratio(1, 2048));
    const ContractHandle contract(host_blocks(8192.0));
    const Outcome clamped = derive(capped, contract);
    ASSERT_EQ(clamped.m_status, ANIRA_OK) << clamped.m_message;
    EXPECT_EQ(clamped.m_derived.m_anchor_hops,
              (anira::capi::AnchorHops{.m_first = 2048, .m_step = 2048, .m_last = 4096}));
    const anira::capi::CallAnchorHops calls =
        anira::capi::call_anchor_hops(clamped.m_derived, *contract.native()->hard());
    EXPECT_EQ(calls.m_largest, 4096);
    EXPECT_EQ(anira::capi::window_at_anchor_hop(clamped.m_derived.m_outputs[0], calls.m_largest),
              2);
}

// What a call can hold and the window it runs there stay inside int64_t: a window_min next to 2^63
// clamps what a call holds to INT64_MAX, and a time ratio whose window there passes 2^63 saturates
// (no load takes such a template).
TEST(AbiValidate, TheWindowsACallCanRunStayInsideInt64) {
    constexpr int64_t k_max = std::numeric_limits<int64_t>::max();
    ModelConfig near_max;
    near_max.add_model_path(k_custom, "model.custom");
    near_max.input(flexible("in", k_max - 10));
    near_max.output(flexible("out", 1));
    const ContractHandle blocks(host_blocks(512));
    Outcome outcome = derive_structural(near_max);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_anchor_hops.m_first, k_max - 10);
    EXPECT_EQ(anira::capi::call_anchor_hops(outcome.m_derived, *blocks.native()->hard()).m_largest,
              k_max);

    ModelConfig steep;
    steep.add_model_path(k_custom, "model.custom");
    steep.input(flexible("in", 1));
    steep.output(flexible("out", 1).time_ratio(int64_t{1} << 40, 1));
    const ContractHandle large(host_blocks(1073741824.0));  // 2^30 anchor elements
    outcome = derive(steep, large);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::CallAnchorHops calls =
        anira::capi::call_anchor_hops(outcome.m_derived, *large.native()->hard());
    EXPECT_EQ(calls.m_largest, int64_t{1} << 30);
    EXPECT_EQ(anira::capi::window_at_anchor_hop(outcome.m_derived.m_outputs[0], calls.m_largest),
              k_max)
        << "2^70 saturates";
    EXPECT_EQ(anira::capi::window_at_anchor_hop(outcome.m_derived.m_outputs[0], 2),
              int64_t{1} << 41);
}

// A fixed window without a declared time ratio keeps a hop of its own, its ratio derived from the
// anchor hop; beside anchor hops that vary per call it has none to derive, and a Hard contract
// refuses it, naming the tensor and the anchor hops. A fixed window on the anchor fixes them; the
// structural pass (no contract) derives the smallest.
TEST(AbiValidate, AFixedWindowOfItsOwnHopNeedsAFixedAnchorHop) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                    .window(256, 300, 64));
    model.output(streamed("out", 512));
    Outcome outcome = derive(model, host_blocks(512));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'out': window 512 without a time ratio keeps a hop of its own, but "
                    "each call runs an anchor hop of its own (192 to 236), which a hop of its own "
                    "does not follow: declare its time ratio, or a fixed window on the anchor");
    outcome = derive_structural(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops(outcome.m_derived.m_inputs), (std::vector<size_t>{192}));

    ModelConfig anchored;
    anchored.add_model_path(k_custom, "model.custom");
    anchored.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                       .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                       .window(300, 300, 64));
    anchored.output(streamed("out", 512));
    outcome = derive(anchored, host_blocks(512));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops(outcome.m_derived.m_outputs), (std::vector<size_t>{512}));
}

// A fixed anchor window is the anchor hop, and every flexible window follows it, the host block
// aside: an output without a declared ratio at 1/1, a declared one scaled by it.
TEST(AbiValidate, AFixedAnchorSetsTheHopOfEveryFlexibleWindow) {
    struct Case {
        int64_t m_anchor;
        int64_t m_num;
        int64_t m_den;
        double m_block;
        int64_t m_window;
    };
    for (const Case c :
         {Case{.m_anchor = 2048, .m_num = 0, .m_den = 0, .m_block = 512.0, .m_window = 2048},
          Case{.m_anchor = 1, .m_num = 4, .m_den = 1, .m_block = 0.25, .m_window = 4},
          Case{.m_anchor = 1, .m_num = 2048, .m_den = 1, .m_block = 0.25, .m_window = 2048}}) {
        SCOPED_TRACE(c.m_num);
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(streamed("in", c.m_anchor));
        model.output(flexible("out", 1).time_ratio(c.m_num, c.m_den));
        const Outcome outcome = derive(model, host_blocks(c.m_block));
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        EXPECT_EQ(dims(outcome.m_derived.m_outputs), (Shapes{{c.m_window}}));
    }
}

// What no anchor hop satisfies is refused, naming the tensor and what it needs against what the
// tensors before it allow.
TEST(AbiValidate, NoAnchorHopFitsEveryTensor) {
    const auto refused = [](const ModelConfig& model, std::string_view expected) {
        const Outcome outcome = derive(model, host_blocks(512.0));
        EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
        expect_contains(outcome.m_message, expected);
    };

    ModelConfig step;
    step.add_model_path(k_custom, "model.custom");
    step.input(streamed("in", 3));
    step.output(flexible("out", 1).time_ratio(1, 2));
    refused(step,
            "tensor 'out': time ratio 1/2 and window [1, unbounded] need an anchor hop that is a "
            "multiple of 2 in [2, unbounded], but tensor 'in' fixes the anchor hop at 3");

    ModelConfig range;
    range.add_model_path(k_custom, "model.custom");
    range.input(streamed("in", 2048));
    range.output(flexible("out", 4, 8));
    refused(range,
            "tensor 'out': time ratio 1/1 (a flexible window's default) and window [4, 8] need "
            "an anchor hop in [4, 8], but tensor 'in' fixes the anchor hop at 2048");

    ModelConfig several;
    several.add_model_path(k_custom, "model.custom");
    several.input(flexible("in", 1, 100));
    several.input(flexible("aux", 1).time_ratio(1, 64));
    several.output(flexible("out", 1).time_ratio(1, 128));
    refused(several,
            "tensor 'out': time ratio 1/128 and window [1, unbounded] need an anchor hop that is "
            "a multiple of 128 in [128, unbounded], but tensors 'in', 'aux' allow an anchor hop "
            "that is a multiple of 64 in [64, 100]");

    ModelConfig whole;
    whole.add_model_path(k_custom, "model.custom");
    whole.input(flexible("in", 1));
    whole.output(streamed("out", 3).time_ratio(2, 1));
    refused(whole, "tensor 'out': time ratio 2/1 and window 3 admit no whole anchor hop");

    ModelConfig zero;
    zero.add_model_path(k_custom, "model.custom");
    zero.input(streamed("in", 2048));
    zero.output(flexible("out", 1).time_ratio(0, 5));
    refused(zero, "tensor 'out': time ratio 0/5: a Streamed tensor advances with the anchor");
}

// A declared ratio must agree with the hops the fixed windows give (the RAVE encoder: 2048
// samples in, one latent frame out).
TEST(AbiValidate, ADeclaredRatioMustMatchTheFixedHops) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in", 2048));
    model.output(streamed("out", 1).time_ratio(1, 2048));
    EXPECT_EQ(derive(model).m_status, ANIRA_OK);

    ModelConfig wrong;
    wrong.add_model_path(k_custom, "model.custom");
    wrong.input(streamed("in", 2048));
    wrong.output(streamed("out", 1).time_ratio(1, 1024));
    const Outcome outcome = derive(wrong);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'out'");
    expect_contains(outcome.m_message, "time ratio 1/1024");
}

// The entry extension names the method the row's engine runs (what the engine record carries).
TEST(AbiValidate, TheEntryExtensionNamesTheEntryPoint) {
#ifdef USE_LIBTORCH
    ModelConfig model;
    const uint32_t torch = model.add_model_path(ANIRA_ENGINE_LIBTORCH, "model.pt");
    model.model_ext(torch, anira::ext::Entry{"encode"});
    model.input(streamed("in"));
    model.output(streamed("out"));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const auto* entry =
        model.native()->m_models[torch].m_ext.payload<anira::capi::EntryPayload>("entry");
    ASSERT_NE(entry, nullptr);
    EXPECT_EQ(entry->m_name, "encode");
#else
    GTEST_SKIP() << "needs the LibTorch adapter (the consumer of the entry extension)";
#endif
}

// Decision 11: a LibTorch entry row that is not a candidate is neither loaded nor walked, so
// a config carrying one validates on a build without LibTorch.
TEST(AbiValidate, AnEntryRowOutsideTheCandidatesIsSkippedNotRefused) {
    ModelConfig model;
    const uint32_t torch = model.add_model_path(ANIRA_ENGINE_LIBTORCH, "model.pt");
    model.model_ext(torch, anira::ext::Entry{"encode"});
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in"));
    model.output(streamed("out"));
    std::vector<anira_engine> candidates = anira::capi::enabled_engines();
    candidates.push_back(ANIRA_ENGINE_CUSTOM);  // keeps the custom row
    const ContractHandle contract(explicit_hard());
    const Outcome outcome = derive(model, contract, &candidates);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(model.native()->m_models[1].m_ext.payload<anira::capi::EntryPayload>("entry"),
              nullptr);
#ifdef USE_LIBTORCH
    EXPECT_EQ(outcome.m_derived.m_rows, (std::vector<size_t>{0, 1}));
#else
    EXPECT_EQ(outcome.m_derived.m_rows, (std::vector<size_t>{1})) << "the LibTorch row was skipped";
#endif
}

TEST(AbiValidate, BytesAreBorrowedNotCopied) {
    static constexpr std::array<std::byte, 4> k_bytes{std::byte{1},
                                                      std::byte{2},
                                                      std::byte{3},
                                                      std::byte{4}};
    ModelConfig model;
    model.add_model_bytes(k_custom, k_bytes, ANIRA_BYTES_BORROW);
    model.input(streamed("in"));
    model.output(streamed("out"));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_rows, (std::vector<size_t>{0}));
    const anira::capi::ModelEntry& row = model.native()->m_models[0];
    ASSERT_TRUE(row.has_bytes());
    EXPECT_EQ(static_cast<const void*>(row.m_bytes->data()),
              static_cast<const void*>(k_bytes.data()));
    EXPECT_EQ(row.m_bytes->size(), k_bytes.size());
}

// A layout on an entry reorders the extents its engine is handed, and its Time axis with them; the
// derived extents stay the spec's.
TEST(AbiValidate, ALayoutReordersTheEnginesExtents) {
    ModelConfig model;
    const uint32_t custom = model.add_model_path(k_custom, "model.custom");
    model.tensor_name(custom, "in", "args_0");
    model.tensor_layout(custom, "in", std::array{0U, 2U, 1U});
    model.input(streamed("in", 15380));
    model.output(streamed("out", 2048));
    const Outcome outcome = derive(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    const anira::capi::Derived& cfg = outcome.m_derived;
    EXPECT_EQ(dims(cfg.m_inputs), (Shapes{{1, 1, 15380}}));
    const anira_model_config& native = *model.native();
    const anira::capi::ModelEntry& row = native.m_models[custom];
    EXPECT_EQ(engine_dims(row, native.m_inputs[0], cfg.m_inputs[0]),
              (std::vector<int64_t>{1, 15380, 1}));
    EXPECT_EQ(engine_dims(row, native.m_outputs[0], cfg.m_outputs[0]),
              (std::vector<int64_t>{1, 1, 2048}));
    EXPECT_EQ(elements(cfg.m_inputs), (std::vector<size_t>{15380}));
    EXPECT_EQ(engine_time_axis(row, native.m_inputs[0], cfg.m_inputs[0]), std::optional<size_t>{1});
    EXPECT_EQ(engine_time_axis(row, native.m_outputs[0], cfg.m_outputs[0]),
              std::optional<size_t>{2});
}

// The engine's Time axis under a layout that inserts unit axes is where the layout takes the
// spec's; a spec without a Time axis has none.
TEST(AbiValidate, TheEnginesTimeAxisFollowsTheLayout) {
    anira::capi::DerivedSpec derived;
    derived.m_time_axis = 1;
    EXPECT_EQ(anira::capi::engine_time_axis(derived, {}), std::optional<size_t>{1});
    EXPECT_EQ(anira::capi::engine_time_axis(derived, {ANIRA_AXIS_INSERT, 0, ANIRA_AXIS_INSERT, 1}),
              std::optional<size_t>{3});
    EXPECT_EQ(anira::capi::engine_time_axis(derived, {1, 0}), std::optional<size_t>{0});
    // A layout that leaves the Time axis out (an axis of extent 1 may be dropped) names none.
    EXPECT_EQ(anira::capi::engine_time_axis(derived, {0}), std::nullopt);
    derived.m_time_axis.reset();
    EXPECT_EQ(anira::capi::engine_time_axis(derived, {1, 0}), std::nullopt);
}

#if !defined(__ANDROID__) && !defined(__APPLE__)
// The SimpleGain 2.x document (test/support/v2_documents.h), upgraded and validated, derives the
// figures of the 2.x fixture header of anira 2.x (SimpleGainConfig.h).
TEST(AbiValidate, UpgradedSimpleGainDerivesTheV2FixturesFigures) {
    ModelConfig model = ModelConfig::from_json(anira_test::gain_v2_document());
    ASSERT_TRUE(model.upgraded());
    const std::optional<ContractHandle> legacy = model.take_legacy_contract();
    if (!legacy.has_value()) { FAIL() << "the upgrade holds back a legacy contract"; }
    const std::vector<anira_engine> candidates = anira::capi::enabled_engines();
    if (candidates.empty()) { GTEST_SKIP() << "no engine in this build"; }
    const Outcome outcome = derive(model, *legacy, &candidates);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;

    const anira::capi::Derived& d = outcome.m_derived;
    EXPECT_EQ(dims(d.m_inputs), (Shapes{{1, 1, 512}, {1}}));
    EXPECT_EQ(dims(d.m_outputs), (Shapes{{1, 1, 512}, {1}}));
    EXPECT_EQ(hops(d.m_inputs), (std::vector<size_t>{512, 0}));
    EXPECT_EQ(hops(d.m_outputs), (std::vector<size_t>{512, 0}));
    EXPECT_EQ(channels(d.m_inputs), (std::vector<size_t>{1, 1}));
    EXPECT_EQ(channels(d.m_outputs), (std::vector<size_t>{1, 1}));
    EXPECT_FALSE(d.m_stateful);

    // One row per engine of the build, each on the fixture's file. The TensorFlow export holds
    // the static gain at rank 3: the two TensorFlow rows of the document say so, and the upgrade
    // carries them as a layout (the 2.x fixture header had [1] there, which the adapters' shape
    // check refuses since anira 3).
    const std::string dir =
        ANIRA_EXTRAS_MODELS_DIR "/model-pool/example-models/SimpleGainNetwork/models";
    const anira_model_config& native = *model.native();
    ASSERT_EQ(d.m_rows.size(), candidates.size());
    for (const size_t index : d.m_rows) {
        const anira::capi::ModelEntry& row = native.m_models[index];
        SCOPED_TRACE(row.m_path);
        EXPECT_EQ(row.m_path.rfind(dir + "/simple_gain_network_mono.", 0), 0U);
        const bool tensorflow =
            row.m_engine == ANIRA_ENGINE_TFLITE || row.m_engine == ANIRA_ENGINE_LITERT;
        EXPECT_EQ(engine_dims(row, native.m_inputs[1], d.m_inputs[1]),
                  tensorflow ? (std::vector<int64_t>{1, 1, 1}) : (std::vector<int64_t>{1}));
        EXPECT_EQ(engine_dims(row, native.m_inputs[0], d.m_inputs[0]),
                  (std::vector<int64_t>{1, 1, 512}));
    }

    // The 2.x max_inference_time and warm_up ride the legacy contract; the count the 2.x file
    // leaves out is the pool's (ANIRA_INSTANCES_AUTO, what 2.x's default of half the hardware
    // threads meant), which the core resolves.
    const anira::capi::HardContract* hard = legacy->native()->hard();
    ASSERT_NE(hard, nullptr);
    EXPECT_DOUBLE_EQ(hard->m_budget_ms, 5.0);
    EXPECT_EQ(hard->m_warmup, ANIRA_WARMUP_FIXED);
    EXPECT_EQ(hard->m_warmup_iterations, 1U);
    EXPECT_EQ(native.m_max_instances, ANIRA_INSTANCES_AUTO);
}
#endif

// ============================================================================
// The rules: each returns its status and names the tensor or the entry
// ============================================================================

TEST(AbiValidate, NoInputOrNoOutputIsConfig) {
    ModelConfig no_input;
    no_input.add_model_path(k_custom, "model.custom");
    no_input.output(streamed("out"));
    Outcome outcome = derive(no_input);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "no input tensor");

    ModelConfig no_output;
    no_output.add_model_path(k_custom, "model.custom");
    no_output.input(streamed("in"));
    outcome = derive(no_output);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "no output tensor");
}

TEST(AbiValidate, AxisRulesNameTheTensor) {
    // A slot below ndim never set.
    ModelConfig gap;
    gap.add_model_path(k_custom, "model.custom");
    gap.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                  .axis(2, ANIRA_AXIS_TIME, 512)
                  .window(512, 512, 0));
    gap.output(streamed("out"));
    Outcome outcome = derive(gap);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': axis 0 was never set");

    // No axis at all.
    ModelConfig none;
    none.add_model_path(k_custom, "model.custom");
    none.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED).window(512, 512, 0));
    none.output(streamed("out"));
    outcome = derive(none);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': no axis was set");

    // Two Time axes.
    ModelConfig two_time;
    two_time.add_model_path(k_custom, "model.custom");
    two_time.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                       .axis(0, ANIRA_AXIS_TIME, 1)
                       .axis(1, ANIRA_AXIS_TIME, 512)
                       .window(512, 512, 0));
    two_time.output(streamed("out"));
    outcome = derive(two_time);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': has 2 Time axes");

    // Two Channel axes.
    ModelConfig two_channel;
    two_channel.add_model_path(k_custom, "model.custom");
    two_channel.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                          .axis(0, ANIRA_AXIS_CHANNEL, 1)
                          .axis(1, ANIRA_AXIS_CHANNEL, 1)
                          .axis(2, ANIRA_AXIS_TIME, 512)
                          .window(512, 512, 0));
    two_channel.output(streamed("out"));
    outcome = derive(two_channel);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': has 2 Channel axes");

    // A Streamed tensor without a Time axis.
    ModelConfig no_time;
    no_time.add_model_path(k_custom, "model.custom");
    no_time.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                      .axis(0, ANIRA_AXIS_ANY, 512)
                      .window(512, 512, 0));
    no_time.output(streamed("out"));
    outcome = derive(no_time);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': a Streamed tensor needs a Time axis");

    // A Static tensor with a Time axis.
    ModelConfig static_time;
    static_time.add_model_path(k_custom, "model.custom");
    static_time.input(streamed("in"));
    static_time.input(
        TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC).axis(0, ANIRA_AXIS_TIME, 1));
    static_time.output(streamed("out"));
    outcome = derive(static_time);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'gain': a Static tensor has no Time axis");
}

TEST(AbiValidate, DynamicExtentRules) {
    // Dynamic off the Time axis.
    ModelConfig batch;
    batch.add_model_path(k_custom, "model.custom");
    batch.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_BATCH, ANIRA_DYNAMIC)
                    .axis(1, ANIRA_AXIS_TIME, 512)
                    .window(512, 512, 0));
    batch.output(streamed("out"));
    Outcome outcome = derive(batch);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'in': axis 0 is dynamic; only the Time axis of a Streamed or Buffer "
                    "tensor may be");

    // Dynamic Time on a Buffer tensor: the job sets it, within the window derived from it, [1,
    // unbounded]; the extent stays dynamic (a Buffer pins nothing) and the tensor never advances.
    // (A Hard prepare refuses the Buffer spec itself, before validate: check_buffer_specs.)
    ModelConfig buffer;
    buffer.add_model_path(k_custom, "model.custom");
    buffer.input(streamed("in"));
    buffer.input(TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                     .axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC));
    buffer.output(streamed("out"));
    for (const Outcome& derived : {derive(buffer), derive_structural(buffer)}) {
        ASSERT_EQ(derived.m_status, ANIRA_OK) << derived.m_message;
        const anira::capi::DerivedSpec& whole = derived.m_derived.m_inputs[1];
        EXPECT_EQ(whole.m_window_min, 1);
        EXPECT_EQ(whole.m_window_max, ANIRA_UNBOUNDED);
        EXPECT_TRUE(whole.m_window_derived);
        EXPECT_EQ(whole.m_hop, 0);
        EXPECT_EQ(whole.m_window_used, 0) << "nothing pinned";
        EXPECT_EQ(whole.m_dims, (std::vector<int64_t>{ANIRA_DYNAMIC}));
    }

    // Dynamic off the Time axis of a Buffer tensor: every axis but Time stays fixed.
    ModelConfig image;
    image.add_model_path(k_custom, "model.custom");
    image.input(streamed("in"));
    image.input(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                    .axis(0, ANIRA_AXIS_HEIGHT, ANIRA_DYNAMIC)
                    .axis(1, ANIRA_AXIS_WIDTH, 64));
    image.output(streamed("out"));
    outcome = derive_structural(image);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'frame': axis 0 is dynamic");
}

TEST(AbiValidate, WindowRules) {
    const auto with_window = [](int64_t window_min, int64_t window_max, int64_t context) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(TensorSpec("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                        .axis(0, ANIRA_AXIS_TIME, 512)
                        .window(window_min, window_max, context));
        model.output(streamed("out"));
        return derive(model);
    };
    // No window (0, 0) is derived; an overlap needs one; a declared window_min is positive.
    Outcome outcome = with_window(0, 0, 0);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    outcome = with_window(0, 0, 128);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'in': overlap 128 without a window: declare the window it belongs to "
                    "(window_min, window_max)");
    outcome = with_window(0, 512, 0);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': window_min must be positive (got 0)");
    outcome = with_window(512, 256, 0);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': window_max 256 is below window_min 512");
    outcome = with_window(512, 512, 512);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': overlap 512 must be below window_min 512");
    // A flexible window runs any legal length per call (D31), which needs a dynamic Time axis: on
    // the fixed extent 512 it is refused; on a dynamic axis an overlap of 511 below window_min 512
    // is legal.
    outcome = with_window(512, ANIRA_UNBOUNDED, 511);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(
        outcome.m_message,
        "tensor 'in': window [512, unbounded] is flexible on the fixed Time extent 512: "
        "a flexible window runs any legal length per call, which a dynamic Time axis "
        "(ANIRA_DYNAMIC) carries; declare one, or the fixed window");
    ModelConfig dynamic;
    dynamic.add_model_path(k_custom, "model.custom");
    dynamic.input(flexible("in", 512, ANIRA_UNBOUNDED, 511));
    dynamic.output(flexible("out", 1));
    outcome = derive(dynamic);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
}

namespace {
/// A streamed float32 spec [batch 1, channel 2, time <time>] that declares no window.
TensorSpec unwindowed(std::string_view name, int64_t time) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_CHANNEL, 2).axis(2, ANIRA_AXIS_TIME, time);
    return spec;
}

/// The window a derived spec runs at: {min, max, overlap, used, hop}, and whether it was derived.
struct Window {
    std::array<int64_t, 5> m_values{};
    bool m_derived = false;
    bool operator==(const Window&) const = default;
};
Window window_of(const anira::capi::DerivedSpec& spec) {
    return Window{.m_values = {spec.m_window_min,
                               spec.m_window_max,
                               spec.m_overlap,
                               spec.m_window_used,
                               spec.m_hop},
                  .m_derived = spec.m_window_derived};
}
}  // namespace

// A Streamed tensor's window is optional: one the spec does not declare is derived at
// validation, never refused. A fixed Time extent is the window, overlap 0; a dynamic Time axis
// makes it flexible, [1, unbounded], pinned with the anchor hop like a declared flexible window;
// a declared window wins. The spec is never written: it still has no window afterwards, so a
// model file written back declares none (AbiJsonModel.AWindowIsWrittenBackExactlyWhenDeclared).
TEST(AbiValidate, AnOmittedWindowIsDerivedFromTheTimeAxis) {
    // A fixed Time extent: the window of that extent, whatever the host blocks.
    ModelConfig fixed;
    fixed.add_model_path(k_custom, "model.custom");
    fixed.input(unwindowed("in", 512));
    fixed.output(unwindowed("out", 512));
    for (const double block : {128.0, 512.0, 3000.0}) {
        SCOPED_TRACE(block);
        const Outcome outcome = derive(fixed, host_blocks(block));
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        for (const anira::capi::DerivedSpec& spec :
             {outcome.m_derived.m_inputs[0], outcome.m_derived.m_outputs[0]}) {
            EXPECT_EQ(window_of(spec),
                      (Window{.m_values = {512, 512, 0, 512, 512}, .m_derived = true}));
            EXPECT_EQ(spec.m_dims, (std::vector<int64_t>{1, 2, 512}));
            EXPECT_EQ(spec.m_channels, 2);
        }
    }
    for (const anira_tensor_spec* spec :
         {&fixed.native()->m_inputs[0], &fixed.native()->m_outputs[0]}) {
        EXPECT_FALSE(spec->window_declared()) << "the derivation never writes into the spec";
        EXPECT_EQ(spec->m_window_min, 0);
        EXPECT_EQ(spec->m_window_max, 0);
    }

    // A dynamic Time axis: a flexible window, at the smallest anchor hop whatever the blocks.
    ModelConfig dynamic;
    dynamic.add_model_path(k_custom, "model.custom");
    dynamic.input(unwindowed("in", ANIRA_DYNAMIC));
    dynamic.output(unwindowed("out", ANIRA_DYNAMIC));
    for (const double block : {256.0, 2048.0}) {
        SCOPED_TRACE(block);
        const Outcome outcome = derive(dynamic, host_blocks(block));
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        for (const anira::capi::DerivedSpec& spec :
             {outcome.m_derived.m_inputs[0], outcome.m_derived.m_outputs[0]}) {
            EXPECT_EQ(window_of(spec),
                      (Window{.m_values = {1, ANIRA_UNBOUNDED, 0, 1, 1}, .m_derived = true}));
            EXPECT_EQ(spec.m_dims, (std::vector<int64_t>{1, 2, 1}));
        }
    }
    const Outcome smallest = derive(dynamic);
    ASSERT_EQ(smallest.m_status, ANIRA_OK) << smallest.m_message;
    EXPECT_EQ(hops(smallest.m_derived.m_inputs), (std::vector<size_t>{1}));

    // Beside a declared fixed anchor, a derived flexible output follows the anchor's hop, and a
    // derived fixed one keeps its own (its ratio derived from it).
    ModelConfig mixed;
    mixed.add_model_path(k_custom, "model.custom");
    mixed.input(streamed("in", 2048));
    mixed.output(unwindowed("follows", ANIRA_DYNAMIC));
    mixed.output(unwindowed("own", 1024));
    const Outcome anchored = derive(mixed, host_blocks(512));
    ASSERT_EQ(anchored.m_status, ANIRA_OK) << anchored.m_message;
    EXPECT_FALSE(anchored.m_derived.m_inputs[0].m_window_derived);
    EXPECT_EQ(window_of(anchored.m_derived.m_outputs[0]),
              (Window{.m_values = {1, ANIRA_UNBOUNDED, 0, 2048, 2048}, .m_derived = true}));
    EXPECT_EQ(window_of(anchored.m_derived.m_outputs[1]),
              (Window{.m_values = {1024, 1024, 0, 1024, 1024}, .m_derived = true}));

    // A declared window wins over the Time extent.
    ModelConfig declared;
    declared.add_model_path(k_custom, "model.custom");
    declared.input(unwindowed("in", 512).window(512, 512, 384));
    declared.output(unwindowed("out", 128));
    const Outcome kept = derive(declared, host_blocks(128));
    ASSERT_EQ(kept.m_status, ANIRA_OK) << kept.m_message;
    EXPECT_EQ(window_of(kept.m_derived.m_inputs[0]),
              (Window{.m_values = {512, 512, 384, 512, 128}, .m_derived = false}));
    EXPECT_EQ(window_of(kept.m_derived.m_outputs[0]),
              (Window{.m_values = {128, 128, 0, 128, 128}, .m_derived = true}));

    // What no anchor hop satisfies names the derived window.
    ModelConfig apart;
    apart.add_model_path(k_custom, "model.custom");
    apart.input(streamed("in", 512));
    apart.output(unwindowed("out", 100).time_ratio(1, 3));
    const Outcome refused = derive(apart, host_blocks(512));
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(refused.m_message, "window 100 (derived from the Time extent)");
}

TEST(AbiValidate, StaticAndBufferRules) {
    ModelConfig windowed;
    windowed.add_model_path(k_custom, "model.custom");
    windowed.input(streamed("in"));
    windowed.input(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                       .axis(0, ANIRA_AXIS_ANY, 1)
                       .window(1, 1, 0));
    windowed.output(streamed("out"));
    Outcome outcome = derive(windowed);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'gain': a Static tensor has no window");

    // A Buffer tensor with a Time axis states its Time against the anchor; one without a Time
    // axis has none to state.
    ModelConfig ratio;
    ratio.add_model_path(k_custom, "model.custom");
    ratio.input(streamed("in"));
    ratio.input(TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                    .axis(0, ANIRA_AXIS_TIME, 64)
                    .time_ratio(1, 2));
    ratio.output(streamed("out"));
    outcome = derive(ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    ModelConfig timeless_ratio;
    timeless_ratio.add_model_path(k_custom, "model.custom");
    timeless_ratio.input(streamed("in"));
    timeless_ratio.input(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                             .axis(0, ANIRA_AXIS_HEIGHT, 64)
                             .time_ratio(1, 2));
    timeless_ratio.output(streamed("out"));
    outcome = derive(timeless_ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'frame': a Buffer tensor without a Time axis has no time ratio");
    ModelConfig zero_ratio;
    zero_ratio.add_model_path(k_custom, "model.custom");
    zero_ratio.input(streamed("in"));
    zero_ratio.input(TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                         .axis(0, ANIRA_AXIS_TIME, 64)
                         .time_ratio(0, 3));
    zero_ratio.output(streamed("out"));
    outcome = derive(zero_ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'whole': time ratio 0/3: a Buffer tensor's Time extent follows the "
                    "anchor's");

    // Two Channel axes stay refused on a non-Streamed tensor too.
    ModelConfig channels;
    channels.add_model_path(k_custom, "model.custom");
    channels.input(streamed("in"));
    channels.input(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                       .axis(0, ANIRA_AXIS_CHANNEL, 2)
                       .axis(1, ANIRA_AXIS_CHANNEL, 3));
    channels.output(streamed("out"));
    outcome = derive(channels);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'gain': has 2 Channel axes");

    ModelConfig buffer_channels;
    buffer_channels.add_model_path(k_custom, "model.custom");
    buffer_channels.input(streamed("in"));
    buffer_channels.input(TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                              .axis(0, ANIRA_AXIS_CHANNEL, 2)
                              .axis(1, ANIRA_AXIS_CHANNEL, 2)
                              .axis(2, ANIRA_AXIS_TIME, 64));
    buffer_channels.output(streamed("out"));
    outcome = derive(buffer_channels);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'whole': has 2 Channel axes");

    // A Buffer tensor with a fixed Time extent is a non-streamed tensor of size 0.
    ModelConfig buffer;
    buffer.add_model_path(k_custom, "model.custom");
    buffer.input(streamed("in"));
    buffer.input(
        TensorSpec("whole", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER).axis(0, ANIRA_AXIS_TIME, 64));
    buffer.output(streamed("out"));
    outcome = derive(buffer);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops(outcome.m_derived.m_inputs), (std::vector<size_t>{512, 0}));
}

namespace {
/// A model of one Buffer input `whole` (the spec given) beside a Streamed pair.
ModelConfig beside_a_stream(const TensorSpec& whole) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in"));
    model.input(whole);
    model.output(streamed("out"));
    return model;
}

/// A Buffer float32 spec [batch 1, time <time>].
TensorSpec buffer_spec(std::string_view name, int64_t time) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_BATCH, 1).axis(1, ANIRA_AXIS_TIME, time);
    return spec;
}
}  // namespace

// The window of a Buffer tensor (D3): the Time extents one inference accepts, declared or derived
// as a Streamed tensor's (a fixed Time extent T gives [T, T], a dynamic one [1, unbounded]); its
// overlap is 0, naming the tensor; a Buffer without a Time axis has no window. A Buffer never
// advances: hop 0, and nothing is pinned.
TEST(AbiValidate, ABufferTensorHasAWindowWithoutOverlap) {
    // BERT: a dynamic token axis with the model's 512 positions.
    Outcome outcome =
        derive_structural(beside_a_stream(buffer_spec("tokens", ANIRA_DYNAMIC).window(1, 512, 0)));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(window_of(outcome.m_derived.m_inputs[1]),
              (Window{.m_values = {1, 512, 0, 0, 0}, .m_derived = false}));
    EXPECT_EQ(outcome.m_derived.m_inputs[1].m_dims, (std::vector<int64_t>{1, ANIRA_DYNAMIC}));

    // Derived from a fixed Time extent.
    outcome = derive_structural(beside_a_stream(buffer_spec("clip", 4096)));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(window_of(outcome.m_derived.m_inputs[1]),
              (Window{.m_values = {4096, 4096, 0, 0, 0}, .m_derived = true}));

    // An overlap, declared with a window or without one, names the tensor.
    TensorSpec declared = buffer_spec("clip", ANIRA_DYNAMIC);
    declared.window(64, 4096, 16);
    TensorSpec bare = buffer_spec("clip", 4096);
    bare.window(0, 0, 16);
    for (const TensorSpec* spec : {&declared, &bare}) {
        outcome = derive_structural(beside_a_stream(*spec));
        EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
        expect_contains(outcome.m_message,
                        "tensor 'clip': overlap 16 on a Buffer tensor, whose overlap is 0");
    }

    // The declared window's own rules, as a Streamed tensor's.
    outcome =
        derive_structural(beside_a_stream(buffer_spec("clip", ANIRA_DYNAMIC).window(512, 256, 0)));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'clip': window_max 256 is below window_min 512");

    // No Time axis, no window.
    outcome =
        derive_structural(beside_a_stream(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                                              .axis(0, ANIRA_AXIS_HEIGHT, 64)
                                              .window(64, 64, 0)));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'frame': a Buffer tensor without a Time axis has no window");
}

// The window quantum (D3): the legal windows are its multiples inside the window, declared or
// derived, whose ends need not be multiples; a window without a multiple is CONFIG, naming the
// tensor, its window and the quantum; 0 and 1 declare none; a tensor without a window has no
// quantum either.
TEST(AbiValidate, TheWindowQuantumNeedsAMultipleInsideTheWindow) {
    const auto with_input = [](const TensorSpec& spec) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(spec);
        model.output(streamed("out"));
        return derive_structural(model);
    };
    // [100, 1000] admits 128 to 896; an unbounded window has a multiple unless its first one
    // passes int64; 1 is no quantum.
    Outcome outcome = with_input(flexible("in", 100, 1000).window_quantum(128));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_inputs[0].m_window_quantum, 128);
    EXPECT_EQ(with_input(flexible("in", 100).window_quantum(1 << 20)).m_status, ANIRA_OK);
    EXPECT_EQ(with_input(flexible("in", 3, 5).window_quantum(1)).m_status, ANIRA_OK);
    EXPECT_EQ(with_input(streamed("in", 512).window_quantum(128)).m_status, ANIRA_OK);
    EXPECT_EQ(with_input(flexible("in", 1000, 1024).window_quantum(1024)).m_status, ANIRA_OK)
        << "the upper end itself is a multiple";

    outcome = with_input(flexible("in", INT64_MAX - 1).window_quantum(int64_t{1} << 62));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "holds no multiple of its window_quantum 4611686018427387904 "
                    "within int64");

    outcome = with_input(flexible("in", 100, 120).window_quantum(128));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'in': window [100, 120] holds no multiple of its window_quantum 128");
    outcome = with_input(streamed("in", 500).window_quantum(128));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'in': window 500 holds no multiple of its window_quantum 128");
    outcome = with_input(unwindowed("in", 500).window_quantum(128));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'in': window 500 (derived from the Time extent) holds no multiple of "
                    "its window_quantum 128");
    // A window near the top of int64_t forms no product past it.
    EXPECT_EQ(
        with_input(flexible("in", INT64_MAX - 1, INT64_MAX).window_quantum(INT64_MAX)).m_status,
        ANIRA_OK);
    outcome = with_input(flexible("in", INT64_MAX - 2, INT64_MAX - 1).window_quantum(INT64_MAX));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);

    // A Buffer tensor's quantum, as a Streamed one's.
    outcome = derive_structural(
        beside_a_stream(buffer_spec("clip", ANIRA_DYNAMIC).window(1, 1000, 0).window_quantum(128)));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_inputs[1].m_window_quantum, 128);

    // No window, no quantum.
    outcome =
        derive_structural(beside_a_stream(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                                              .axis(0, ANIRA_AXIS_ANY, 1)
                                              .window_quantum(64)));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'gain': a Static tensor has no window quantum (got 64)");
    // 0 and 1 declare none on every tensor, one without a window included.
    EXPECT_EQ(
        derive_structural(beside_a_stream(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                                              .axis(0, ANIRA_AXIS_ANY, 1)
                                              .window_quantum(1)))
            .m_status,
        ANIRA_OK);
    outcome =
        derive_structural(beside_a_stream(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                                              .axis(0, ANIRA_AXIS_HEIGHT, 64)
                                              .window_quantum(64)));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'frame': a Buffer tensor without a Time axis has no window quantum");
}

// The window quanta are part of the anchor hops (D31): the legal anchor hops are those whose
// window on every tensor that follows them is a legal one, a multiple of its quantum, whatever the
// host blocks (no block pins a window any more). A flexible window runs at the smallest of them;
// the structural pass (no contract) derives the same.
TEST(AbiValidate, TheWindowQuantaArePartOfTheAnchorHops) {
    const auto hops_of = [](const Outcome& outcome) { return outcome.m_derived.m_anchor_hops; };
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(flexible("in", 1).window_quantum(64));
    model.output(flexible("out", 1));
    for (const double block : {512.0, 500.0, 0.25}) {
        SCOPED_TRACE(block);
        const Outcome outcome = derive(model, host_blocks(block));
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        EXPECT_EQ(hops_of(outcome),
                  (anira::capi::AnchorHops{.m_first = 64,
                                           .m_step = 64,
                                           .m_last = std::numeric_limits<int64_t>::max()}));
        EXPECT_EQ(outcome.m_derived.m_inputs[0].m_window_used, 64);
        EXPECT_EQ(outcome.m_derived.m_outputs[0].m_window_used, 64);
    }
    Outcome outcome = derive_structural(model);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_inputs[0].m_window_used, 64) << "the same without a contract";

    // With an overlap the window is the hop plus the overlap: hops of 32 plus a multiple of 64
    // make the windows 64, 128, ...
    ModelConfig overlapped;
    overlapped.add_model_path(k_custom, "model.custom");
    overlapped.input(flexible("in", 64, ANIRA_UNBOUNDED, 32).window_quantum(64));
    overlapped.output(flexible("out", 1));
    outcome = derive(overlapped, host_blocks(512));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops_of(outcome),
              (anira::capi::AnchorHops{.m_first = 32,
                                       .m_step = 64,
                                       .m_last = std::numeric_limits<int64_t>::max()}));
    EXPECT_EQ(outcome.m_derived.m_inputs[0].m_window_used, 64);
    EXPECT_EQ(outcome.m_derived.m_inputs[0].m_hop, 32);

    // Two quanta meet on their least common multiple, an output's as an input's.
    ModelConfig both;
    both.add_model_path(k_custom, "model.custom");
    both.input(flexible("in", 1, 1000).window_quantum(64));
    both.output(flexible("out", 1).window_quantum(48));
    outcome = derive(both, host_blocks(500));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(hops_of(outcome),
              (anira::capi::AnchorHops{.m_first = 192, .m_step = 192, .m_last = 960}));

    // A fixed window off the grid the others make is refused, naming both.
    ModelConfig off_grid;
    off_grid.add_model_path(k_custom, "model.custom");
    off_grid.input(flexible("in", 1).window_quantum(64));
    off_grid.output(streamed("out", 100).time_ratio(1, 1));
    outcome = derive(off_grid, host_blocks(512));
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'out': time ratio 1/1 and window 100 need an anchor hop of 100, but "
                    "tensor 'in' allows an anchor hop that is a multiple of 64 in [1, unbounded]");

    // Two grids that never meet: the input's windows are even hops, the output's (an overlap of
    // 1 on a quantum of 2) odd ones.
    ModelConfig apart;
    apart.add_model_path(k_custom, "model.custom");
    apart.input(flexible("in", 1).window_quantum(2));
    apart.output(flexible("out", 2, ANIRA_UNBOUNDED, 1).window_quantum(2));
    outcome = derive_structural(apart);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'out': time ratio 1/1 (a flexible window's default) and window [2, "
                    "unbounded] on window_quantum 2 with overlap 1 need an anchor hop that is 1 "
                    "plus a multiple of 2 in [1, unbounded], but tensor 'in' allows an anchor hop "
                    "that is a multiple of 2 in [1, unbounded]");

    // A ratio, an overlap and a quantum that no hop satisfies: the windows 2 T + 1 are odd.
    ModelConfig odd;
    odd.add_model_path(k_custom, "model.custom");
    odd.input(flexible("in", 1));
    odd.output(flexible("out", 4, ANIRA_UNBOUNDED, 1).window_quantum(4).time_ratio(2, 1));
    outcome = derive_structural(odd);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'out': time ratio 2/1 and window [4, unbounded] on window_quantum 4 "
                    "with overlap 1 admit no whole anchor hop");
}

// ANIRA_DATA_DEPENDENT (D4): an extent the model decides, on one axis of a Buffer output, any
// tag; refused on an input, on another role, on a second axis, beside a time ratio, and on a Time
// axis beside a window or a quantum. A data-dependent Time axis has no window.
TEST(AbiValidate, ADataDependentAxisIsABufferOutputsAlone) {
    const auto with_output = [](const TensorSpec& spec) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(streamed("in"));
        model.output(streamed("out"));
        model.output(spec);
        return derive_structural(model);
    };
    // A detector's boxes [1, N, 6], and a sequence generated inside one call [1, T].
    const auto boxes = [] {
        TensorSpec spec("boxes", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        spec.axis(0, ANIRA_AXIS_BATCH, 1)
            .axis(1, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT)
            .axis(2, ANIRA_AXIS_FEATURE, 6);
        return spec;
    };
    Outcome outcome = with_output(boxes());
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_outputs[1].m_dims,
              (std::vector<int64_t>{1, ANIRA_DATA_DEPENDENT, 6}));
    EXPECT_EQ(outcome.m_derived.m_outputs[1].m_window_min, 0) << "no Time axis, no window";
    outcome = with_output(buffer_spec("sequence", ANIRA_DATA_DEPENDENT));
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(window_of(outcome.m_derived.m_outputs[1]),
              (Window{.m_values = {0, 0, 0, 0, 0}, .m_derived = false}))
        << "a data-dependent Time axis has no window";
    EXPECT_EQ(derive(beside_a_stream(boxes())).m_status, ANIRA_ERROR_CONFIG)
        << "an input is no output";

    const auto refused = [](const Outcome& result, std::string_view needle) {
        EXPECT_EQ(result.m_status, ANIRA_ERROR_CONFIG);
        expect_contains(result.m_message, needle);
    };
    // On an input, on a Streamed or Static output.
    refused(derive_structural(beside_a_stream(buffer_spec("whole", ANIRA_DATA_DEPENDENT))),
            "tensor 'whole': axis 1 is data-dependent (ANIRA_DATA_DEPENDENT), which only an axis "
            "of a Buffer output may be");
    refused(with_output(TensorSpec("tail", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                            .axis(0, ANIRA_AXIS_TIME, 512)
                            .axis(1, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT)),
            "tensor 'tail': axis 1 is data-dependent");
    refused(with_output(TensorSpec("score", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC)
                            .axis(0, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT)),
            "tensor 'score': axis 0 is data-dependent");
    // Two axes of one output.
    refused(with_output(TensorSpec("grid", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                            .axis(0, ANIRA_AXIS_HEIGHT, ANIRA_DATA_DEPENDENT)
                            .axis(1, ANIRA_AXIS_WIDTH, ANIRA_DATA_DEPENDENT)),
            "tensor 'grid': axes 0 and 1 are both data-dependent (ANIRA_DATA_DEPENDENT); an "
            "output has at most one");
    // A time ratio, on a Time axis or beside one.
    refused(with_output(buffer_spec("sequence", ANIRA_DATA_DEPENDENT).time_ratio(1, 2)),
            "tensor 'sequence': an output with a data-dependent axis (ANIRA_DATA_DEPENDENT) has "
            "no time ratio");
    refused(with_output(boxes().axis(3, ANIRA_AXIS_TIME, 64).time_ratio(1, 1)),
            "tensor 'boxes': an output with a data-dependent axis");
    // A window or a quantum on a data-dependent Time axis.
    refused(with_output(buffer_spec("sequence", ANIRA_DATA_DEPENDENT).window(1, 64, 0)),
            "tensor 'sequence': a Buffer output whose Time axis is data-dependent has no window");
    refused(with_output(buffer_spec("sequence", ANIRA_DATA_DEPENDENT).window_quantum(8)),
            "tensor 'sequence': a Buffer output whose Time axis is data-dependent has no window "
            "quantum");
}

// The anchor on a Buffer tensor (D3): without a contract (and under Async) the anchor may be a
// Buffer tensor whose Time axis the job sets, named or as the default of a model without a
// Streamed tensor; a model with neither (an image model) has no anchor. Under a Hard contract the
// anchor is a Streamed tensor, which the model must have.
TEST(AbiValidate, TheAnchorMayBeABufferTensorWithoutAHardContract) {
    // A whole-clip model: Buffer in, Buffer out, both on a dynamic Time axis.
    ModelConfig clip;
    clip.add_model_path(k_custom, "model.custom");
    clip.input(TensorSpec("gain", ANIRA_DTYPE_F32, ANIRA_ROLE_STATIC).axis(0, ANIRA_AXIS_ANY, 1));
    clip.input(buffer_spec("audio", ANIRA_DYNAMIC));
    clip.output(buffer_spec("stems", ANIRA_DYNAMIC));
    Outcome outcome = derive_structural(clip);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_TRUE(outcome.m_derived.m_has_anchor);
    EXPECT_FALSE(outcome.m_derived.m_anchor_named);
    EXPECT_TRUE(outcome.m_derived.m_anchor_is_input);
    EXPECT_EQ(outcome.m_derived.m_anchor_index, 1U) << "the first Buffer input with a Time axis";
    outcome = derive(clip);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "no Streamed tensor: a Hard contract's reference stream needs one on either "
                    "side (a model without one runs under an Async contract)");

    // An encoder-decoder anchors its target, a Buffer output.
    ModelConfig named = std::move(clip);
    named.anchor("stems");
    outcome = derive_structural(named);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_TRUE(outcome.m_derived.m_anchor_named);
    EXPECT_FALSE(outcome.m_derived.m_anchor_is_input);
    EXPECT_EQ(outcome.m_derived.m_anchor_index, 0U);

    // An image model has no Time axis and no anchor.
    ModelConfig image;
    image.add_model_path(k_custom, "model.custom");
    image.input(TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 3)
                    .axis(2, ANIRA_AXIS_HEIGHT, 224)
                    .axis(3, ANIRA_AXIS_WIDTH, 224));
    image.output(TensorSpec("classes", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER)
                     .axis(0, ANIRA_AXIS_BATCH, 1)
                     .axis(1, ANIRA_AXIS_FEATURE, 1000));
    outcome = derive_structural(image);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_FALSE(outcome.m_derived.m_has_anchor);
    // Without an anchor a time ratio has nothing to be stated against.
    ModelConfig unanchored_ratio;
    unanchored_ratio.add_model_path(k_custom, "model.custom");
    unanchored_ratio.input(
        TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER).axis(0, ANIRA_AXIS_HEIGHT, 8));
    unanchored_ratio.output(buffer_spec("sequence", ANIRA_DYNAMIC).time_ratio(2, 1));
    outcome = derive_structural(unanchored_ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "tensor 'sequence': a time ratio is stated against the anchor, and the model "
                    "has none");
    unanchored_ratio.anchor("sequence");
    outcome = derive_structural(unanchored_ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG)
        << "named, it is the anchor, whose ratio is 1:1";
    expect_contains(outcome.m_message, "the anchor's time ratio is 1:1 by definition");

    // A named Buffer anchor beside a stream: the structural pass takes it, a Hard contract does
    // not; a Buffer without a Time axis, or with a data-dependent one, is never the anchor.
    ModelConfig beside = beside_a_stream(buffer_spec("whole", 64));
    beside.anchor("whole");
    outcome = derive_structural(beside);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_anchor_index, 1U);
    EXPECT_EQ(outcome.m_derived.m_inputs[0].m_hop, 512) << "a fixed window keeps its hop";
    // A Buffer anchor pins nothing: a flexible Streamed tensor beside it stays unpinned (no
    // window used, no hop, its dynamic extent unresolved); what such a stream does under Async is
    // M3-C's.
    ModelConfig flexible_beside;
    flexible_beside.add_model_path(k_custom, "model.custom");
    flexible_beside.input(flexible("in", 64, 4096));
    flexible_beside.input(buffer_spec("whole", ANIRA_DYNAMIC));
    flexible_beside.output(flexible("out", 64, 4096));
    flexible_beside.anchor("whole");
    outcome = derive_structural(flexible_beside);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    for (const anira::capi::DerivedSpec& spec :
         {outcome.m_derived.m_inputs[0], outcome.m_derived.m_outputs[0]}) {
        EXPECT_EQ(window_of(spec), (Window{.m_values = {64, 4096, 0, 0, 0}, .m_derived = false}));
        EXPECT_EQ(spec.m_dims, (std::vector<int64_t>{ANIRA_DYNAMIC}));
    }
    // Nor does it check a Streamed tensor's time ratio against the Buffer: no anchor hop is
    // chosen, so a ratio no hop could satisfy is taken here (M3-C chooses the Async windows).
    ModelConfig ratio_beside;
    ratio_beside.add_model_path(k_custom, "model.custom");
    ratio_beside.input(buffer_spec("whole", 64));
    ratio_beside.output(flexible("out", 64, 64).time_ratio(1, 3));
    ratio_beside.anchor("whole");
    outcome = derive_structural(ratio_beside);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_outputs[0].m_hop, 64)
        << "a fixed window keeps its own hop; the ratio is not folded";
    outcome = derive(beside);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "anchor 'whole' is a Buffer tensor; under a Hard contract the anchor is a "
                    "Streamed tensor");
    ModelConfig timeless = beside_a_stream(
        TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER).axis(0, ANIRA_AXIS_HEIGHT, 64));
    timeless.anchor("frame");
    outcome = derive_structural(timeless);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "anchor 'frame' is a Buffer tensor without a Time axis; the anchor is a "
                    "Streamed tensor, or under an Async contract a Buffer tensor whose Time axis "
                    "the job sets");
    ModelConfig decided;
    decided.add_model_path(k_custom, "model.custom");
    decided.input(streamed("in"));
    decided.output(buffer_spec("sequence", ANIRA_DATA_DEPENDENT));
    decided.anchor("sequence");
    outcome = derive_structural(decided);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "anchor 'sequence' is a Buffer output whose Time axis is data-dependent");

    // A Static model has no anchor without a contract; a Hard contract refuses it.
    ModelConfig scalars;
    scalars.add_model_path(k_custom, "model.custom");
    scalars.input(scalar("gain"));
    scalars.output(scalar("gain_out"));
    outcome = derive_structural(scalars);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_FALSE(outcome.m_derived.m_has_anchor);
}

// The form rule compares the window quantum (0 and 1 alike) and whether there is an anchor.
// The windows start at 64, so that every quantum below leaves the smallest one where it is.
TEST(AbiValidate, TheFormRuleComparesTheQuantumAndTheAnchor) {
    const auto model_with = [](int64_t quantum) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(flexible("in", 64).window_quantum(quantum));
        model.output(flexible("out", 1));
        return model;
    };
    const ModelConfig none = model_with(0);
    const ModelConfig one = model_with(1);
    const ModelConfig grid = model_with(64);
    const Outcome first = derive_structural(none);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_message;
    const auto compare = [&](const ModelConfig& other) {
        const Outcome derived = derive_structural(other);
        Outcome outcome;
        anira_error err = ANIRA_ERROR_INIT;
        outcome.m_status = classified(&err, [&] {
            anira::capi::check_same_form(*none.native(),
                                         first.m_derived,
                                         *other.native(),
                                         derived.m_derived,
                                         1);
        });
        outcome.m_message = err.message;
        return outcome;
    };
    EXPECT_EQ(compare(one).m_status, ANIRA_OK) << "0 and 1 declare the same";
    const Outcome refused = compare(grid);
    EXPECT_EQ(refused.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(
        refused.m_message,
        "variants[1]: input slot 0 'in': the window quantum is 64, but 0 in variants[0]");

    // An image-to-sequence model has no anchor by default; one variant naming its Buffer output
    // the anchor is of another form than one that does not.
    const auto sequence_model = [](bool anchored) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(
            TensorSpec("frame", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER).axis(0, ANIRA_AXIS_HEIGHT, 8));
        model.output(buffer_spec("sequence", 64));
        if (anchored) { model.anchor("sequence"); }
        return model;
    };
    const ModelConfig unanchored = sequence_model(false);
    const ModelConfig anchored = sequence_model(true);
    const Outcome without = derive_structural(unanchored);
    const Outcome with = derive_structural(anchored);
    ASSERT_EQ(without.m_status, ANIRA_OK) << without.m_message;
    ASSERT_EQ(with.m_status, ANIRA_OK) << with.m_message;
    EXPECT_FALSE(without.m_derived.m_has_anchor);
    EXPECT_TRUE(with.m_derived.m_has_anchor);
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(classified(&err,
                         [&] {
                             anira::capi::check_same_form(*unanchored.native(),
                                                          without.m_derived,
                                                          *anchored.native(),
                                                          with.m_derived,
                                                          1);
                         }),
              ANIRA_ERROR_CONFIG);
    expect_contains(err.message,
                    "variants[1]: the anchor is output slot 0 'sequence', but none in variants[0]");
}

TEST(AbiValidate, LatencyIsAnOutputProperty) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in").latency(8));
    model.output(streamed("out"));
    const Outcome outcome = derive(model);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'in': latency is an output property");
}

// A model tensor of any dtype anira names derives (a Streamed int16 output beside a float32
// input; their rings stream each spec's dtype); a dtype anira does not name (four lanes, an
// unsigned 16-bit integer) has no ring and no word and is NOT_SUPPORTED, naming the tensor.
TEST(AbiValidate, ADtypeAniraDoesNotNameIsNotSupported) {
    const auto with_output = [](anira_dtype dtype) {
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(streamed("in"));
        model.output(TensorSpec("out", dtype, ANIRA_ROLE_STREAMED)
                         .axis(0, ANIRA_AXIS_TIME, 512)
                         .window(512, 512, 0));
        return model;
    };
    Outcome outcome = derive(with_output(ANIRA_DTYPE_I16));
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    for (const anira_dtype dtype :
         {ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 32, 4), ANIRA_MAKE_DTYPE(ANIRA_DTYPE_UINT, 16, 1)}) {
        outcome = derive(with_output(dtype));
        EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
        expect_contains(outcome.m_message, "tensor 'out': dtype 0x");
        expect_contains(outcome.m_message, "anira carries float32, float64, float16");
    }
}

// A tensor the contract names no ring dtype for streams its spec's dtype; a named one streams
// the dtype it is named with (ring_dtypes_of, which runs after validate).
TEST(AbiValidate, ARingDtypeDefaultsToTheSpecsDtype) {
    const auto int16_stream = [](std::string_view name) {
        TensorSpec spec(name, ANIRA_DTYPE_I16, ANIRA_ROLE_STREAMED);
        spec.axis(0, ANIRA_AXIS_TIME, 512).window(512, 512, 0);
        return spec;
    };
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in"));
    model.input(int16_stream("in16"));
    model.output(int16_stream("out16"));
    model.output(streamed("out"));
    ContractHandle contract(explicit_hard());
    contract.hard_ring_dtype("in", ANIRA_DTYPE_I16);
    const anira::RingDtypes dtypes =
        anira::capi::ring_dtypes_of(*contract.native(), *model.native());
    ASSERT_EQ(dtypes.m_inputs.size(), 2U);
    ASSERT_EQ(dtypes.m_outputs.size(), 2U);
    EXPECT_EQ(dtypes.m_inputs[0], ANIRA_DTYPE_I16) << "named in the contract";
    EXPECT_EQ(dtypes.m_inputs[1], ANIRA_DTYPE_I16) << "not named: its spec's dtype";
    EXPECT_EQ(dtypes.m_outputs[0], ANIRA_DTYPE_I16) << "not named: its spec's dtype";
    EXPECT_EQ(dtypes.m_outputs[1], ANIRA_DTYPE_F32) << "not named: its spec's dtype";
}

TEST(AbiValidate, NoStreamedTensorIsConfig) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(scalar("gain"));
    model.output(scalar("gain_out"));
    const Outcome outcome = derive(model);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "no Streamed tensor");
}

TEST(AbiValidate, AnchorRules) {
    ModelConfig unknown = minimal();
    unknown.anchor("nobody");
    Outcome outcome = derive(unknown);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "anchor 'nobody' names no tensor");

    ModelConfig not_streamed;
    not_streamed.add_model_path(k_custom, "model.custom");
    not_streamed.input(streamed("in"));
    not_streamed.input(scalar("gain"));
    not_streamed.output(streamed("out"));
    not_streamed.anchor("gain");
    outcome = derive(not_streamed);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "anchor 'gain' is a Static tensor");

    ModelConfig ratio;
    ratio.add_model_path(k_custom, "model.custom");
    ratio.input(streamed("in"));
    ratio.output(streamed("out").time_ratio(1, 2));
    ratio.anchor("out");
    outcome = derive(ratio);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "tensor 'out': the anchor's time ratio is 1:1");
}

TEST(AbiValidate, RowRules) {
    ModelConfig empty;
    empty.input(streamed("in"));
    empty.output(streamed("out"));
    Outcome outcome = derive(empty);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "no model entry");

    ModelConfig foreign;
    foreign.add_model_path("de.tu-berlin.coreml", "model.mlmodelc");
    foreign.input(streamed("in"));
    foreign.output(streamed("out"));
    outcome = derive(foreign);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(outcome.m_message,
                    "models[0]: custom engine 'de.tu-berlin.coreml' is not added to this "
                    "pipeline");

    ModelConfig twice;
    twice.add_model_path(k_custom, "a.custom");
    twice.add_model_path(k_custom, "b.custom");
    twice.input(streamed("in"));
    twice.output(streamed("out"));
    outcome = derive(twice);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message,
                    "models[0]: and models[1] both name engine 'anira.v2.custom'");

    ModelConfig no_default = minimal();
    no_default.default_engine(ANIRA_ENGINE_ONNXRUNTIME);
    outcome = derive(no_default);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "default_engine 'onnxruntime' names no model entry");

    // A candidate list that names nothing the config has.
    const std::vector<anira_engine> only_onnx{ANIRA_ENGINE_ONNXRUNTIME};
    const ContractHandle contract(explicit_hard());
    const ModelConfig custom_only = minimal();
    outcome = derive(custom_only, contract, &only_onnx);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "none of the 1 model entries runs on a candidate backend");
}

TEST(AbiValidate, AnEngineNotInThisBuildIsNotSupportedUnlessFilteredOut) {
    const std::optional<anira_engine> missing = missing_engine();
    if (!missing.has_value()) { GTEST_SKIP() << "every engine is in this build"; }
    ModelConfig model;
    model.add_model_path(*missing, "model.bin");
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("in"));
    model.output(streamed("out"));
    Outcome outcome = derive(model);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(outcome.m_message, "models[0]: engine '");
    expect_contains(outcome.m_message, "' is not in this build");

    std::vector<anira_engine> candidates = anira::capi::enabled_engines();
    candidates.push_back(ANIRA_ENGINE_CUSTOM);
    const ContractHandle contract(explicit_hard());
    outcome = derive(model, contract, &candidates);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(outcome.m_derived.m_rows, (std::vector<size_t>{1}));
}

TEST(AbiValidate, LayoutRules) {
    ModelConfig transpose;
    const uint32_t row = transpose.add_model_path(k_custom, "model.custom");
    transpose.tensor_layout(row, "in", std::array{2U, 1U, 0U});
    transpose.input(streamed("in", 512, 2));
    transpose.output(streamed("out"));
    Outcome outcome = derive(transpose);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(outcome.m_message, "models[0]: tensor 'in': the layout moves an axis");

    ModelConfig nobody;
    const uint32_t row2 = nobody.add_model_path(k_custom, "model.custom");
    nobody.tensor_name(row2, "ghost", "args_0");
    nobody.input(streamed("in"));
    nobody.output(streamed("out"));
    outcome = derive(nobody);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "models[0]: the tensor record names no tensor 'ghost'");

    // A layout that leaves the Time axis (extent 512) out does not fit the spec.
    ModelConfig short_layout;
    const uint32_t row3 = short_layout.add_model_path(k_custom, "model.custom");
    short_layout.tensor_layout(row3, "in", std::array{0U, 1U});
    short_layout.input(streamed("in"));
    short_layout.output(streamed("out"));
    outcome = derive(short_layout);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "models[0]: tensor 'in': layout");
}

// A name in a tensors record on a side its engine binds by position would bind nothing: it is
// refused at create rather than ignored. LibTorch binds its outputs by position (a method
// returns unnamed tensors) and its inputs by the method's argument names; ExecuTorch binds
// both sides by position. A layout on such a side stays legal.
#ifdef USE_LIBTORCH
TEST(AbiValidate, ANameOnALibTorchOutputIsNotSupportedOnAnInputItBinds) {
    ModelConfig output_named;
    const uint32_t row = output_named.add_model_path(ANIRA_ENGINE_LIBTORCH, "model.pt");
    output_named.tensor_name(row, "out", "y");
    output_named.input(streamed("in"));
    output_named.output(streamed("out"));
    Outcome outcome = derive(output_named);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(outcome.m_message,
                    "models[0]: tensor 'out': libtorch binds its outputs by position; drop the "
                    "name, keep the layout");

    ModelConfig input_named;
    const uint32_t row2 = input_named.add_model_path(ANIRA_ENGINE_LIBTORCH, "model.pt");
    input_named.tensor_name(row2, "in", "x");
    input_named.tensor_layout(row2, "out", std::array{0U, 1U, 2U});
    input_named.input(streamed("in"));
    input_named.output(streamed("out"));
    outcome = derive(input_named);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
}
#endif

#ifdef USE_EXECUTORCH
TEST(AbiValidate, ANameOnAnExecuTorchRowIsNotSupported) {
    ModelConfig named;
    const uint32_t row = named.add_model_path(ANIRA_ENGINE_EXECUTORCH, "model.pte");
    named.tensor_name(row, "in", "x");
    named.input(streamed("in"));
    named.output(streamed("out"));
    Outcome outcome = derive(named);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(outcome.m_message,
                    "models[0]: tensor 'in': executorch binds its inputs by position; drop the "
                    "name, keep the layout");

    ModelConfig laid_out;
    const uint32_t row2 = laid_out.add_model_path(ANIRA_ENGINE_EXECUTORCH, "model.pte");
    laid_out.tensor_layout(row2, "in", std::array{0U, 1U, 2U});
    laid_out.input(streamed("in"));
    laid_out.output(streamed("out"));
    outcome = derive(laid_out);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
}
#endif

TEST(AbiValidate, AnUnknownExtensionFailsByName) {
    ModelConfig model = minimal();
    model.ext_json("de.example.unknown", R"({"version": 1})");
    const Outcome outcome = derive(model);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_EXTENSION_UNKNOWN);
    expect_contains(outcome.m_message, "de.example.unknown");
}

TEST(AbiValidate, ContractRules) {
    const ModelConfig model = minimal();
    // A measured budget is what the warm-up pass measures: UNTIL_STABLE (the default) and FIXED n
    // pass, NONE and FIXED 0 run no inference and are CONFIG naming the warm-up.
    Outcome outcome = derive(model, Hard{.budget = anira::Budget::measured()});
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    Hard measured_fixed{.budget = anira::Budget::measured()};
    measured_fixed.warmup = ANIRA_WARMUP_FIXED;
    measured_fixed.warmup_iterations = 3;
    outcome = derive(model, measured_fixed);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    measured_fixed.warmup_iterations = 0;
    outcome = derive(model, measured_fixed);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "contract: a MEASURED budget needs at least one warm-up");
    Hard measured_none{.budget = anira::Budget::measured()};
    measured_none.warmup = ANIRA_WARMUP_NONE;
    outcome = derive(model, measured_none);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "contract: a MEASURED budget needs at least one warm-up");

    // An explicit budget takes every warm-up: its timings are only reported.
    Hard until_stable = explicit_hard();
    until_stable.warmup = ANIRA_WARMUP_UNTIL_STABLE;
    outcome = derive(model, until_stable);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;

    // Every miss policy passes the bridge: the policy is the scheduler's, not a 2.x limit.
    Hard zeros = explicit_hard();
    zeros.on_miss = ANIRA_MISS_ZEROS;
    outcome = derive(model, zeros);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;

    Hard hold_last = explicit_hard();
    hold_last.on_miss = ANIRA_MISS_HOLD_LAST;
    outcome = derive(model, hold_last);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;

    // An Async contract derives: its own rules (a Streamed tensor refused in this pre-release,
    // the effective window) are the prepare's.
    const ContractHandle async_contract{anira::Async{}};
    outcome = derive(model, async_contract);
    EXPECT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;

    ContractHandle dtype(explicit_hard());
    dtype.hard_ring_dtype("in", ANIRA_DTYPE_I16);
    outcome = derive(model, dtype);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "contract: the ring dtype of 'in'");
    expect_contains(outcome.m_message, "nothing converts");

    ContractHandle ghost(explicit_hard());
    ghost.hard_ring_dtype("ghost", ANIRA_DTYPE_F32);
    outcome = derive(model, ghost);
    EXPECT_EQ(outcome.m_status, ANIRA_ERROR_CONFIG);
    expect_contains(outcome.m_message, "contract: the ring dtype of 'ghost' names no tensor");

    ContractHandle f32(explicit_hard());
    f32.hard_ring_dtype("in", ANIRA_DTYPE_F32).hard_ring_dtype("out", ANIRA_DTYPE_F32);
    EXPECT_EQ(derive(model, f32).m_status, ANIRA_OK);
}

// ============================================================================
// The anchor and the host blocks
// ============================================================================

// The anchor is the first Streamed input, else the first Streamed output (a generator), unless
// the model config names one.
TEST(AbiValidate, TheAnchorIsTheFirstStreamedTensorUnlessNamed) {
    const Outcome first = derive(minimal());
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_message;
    EXPECT_FALSE(first.m_derived.m_anchor_named);
    EXPECT_TRUE(first.m_derived.m_anchor_is_input);
    EXPECT_EQ(first.m_derived.m_anchor_index, 0U);

    // A Static input ahead of the first Streamed one is no anchor.
    ModelConfig behind;
    behind.add_model_path(k_custom, "model.custom");
    behind.input(scalar("gain"));
    behind.input(streamed("in"));
    behind.output(streamed("out"));
    const Outcome second = derive(behind);
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_message;
    EXPECT_TRUE(second.m_derived.m_anchor_is_input);
    EXPECT_EQ(second.m_derived.m_anchor_index, 1U);

    ModelConfig generator;
    generator.add_model_path(k_custom, "model.custom");
    generator.input(scalar("gain"));
    generator.output(streamed("out"));
    generator.output(streamed("clock"));
    const Outcome unnamed = derive(generator);
    ASSERT_EQ(unnamed.m_status, ANIRA_OK) << unnamed.m_message;
    EXPECT_FALSE(unnamed.m_derived.m_anchor_named);
    EXPECT_FALSE(unnamed.m_derived.m_anchor_is_input);
    EXPECT_EQ(unnamed.m_derived.m_anchor_index, 0U);

    // A named output anchor is an explicit index.
    generator.anchor("clock");
    const Outcome named = derive(generator);
    ASSERT_EQ(named.m_status, ANIRA_OK) << named.m_message;
    EXPECT_TRUE(named.m_derived.m_anchor_named);
    EXPECT_FALSE(named.m_derived.m_anchor_is_input);
    EXPECT_EQ(named.m_derived.m_anchor_index, 1U);
}

// Fractional Hard host blocks reach the latency calculation as the double the host stated, and
// the calculation recovers from it exactly the rational the host meant: 1/3 and 1/4 of an anchor
// sample, and the same blocks on an anchor hop of 4 (1/12 and 1/16 of a hop).
TEST(AbiValidate, AFractionalHostBlockIsTheCalculatorsRational) {
    struct Case {
        double m_block;
        int64_t m_hop;
        anira::LatencyCalculator::Rational m_hops;
    };
    const auto fraction = [](double block, int64_t hop, int64_t denominator) {
        return Case{.m_block = block,
                    .m_hop = hop,
                    .m_hops = {.m_numerator = 1, .m_denominator = denominator}};
    };
    for (const Case& c : {fraction(1.0 / 3.0, 1, 3),
                          fraction(0.25, 1, 4),
                          fraction(1.0 / 3.0, 4, 12),
                          fraction(0.25, 4, 16),
                          fraction(2.0 / 3.0, 4, 6)}) {
        SCOPED_TRACE(c.m_block);
        SCOPED_TRACE(c.m_hop);
        ModelConfig model;
        model.add_model_path(k_custom, "model.custom");
        model.input(streamed("latent", c.m_hop));
        model.output(streamed("out", c.m_hop));
        Hard hard = explicit_hard();
        hard.host_block_min = c.m_block;
        hard.host_block_max = c.m_block;
        hard.host_rate = 100.0;
        const ContractHandle contract(hard);
        EXPECT_EQ(contract.hard().host_block_max, c.m_block) << "the double is stored as it is";
        const Outcome outcome = derive(model, contract);
        ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
        const anira::LatencyCalculator::Rational hops =
            anira::LatencyCalculator(outcome.m_derived,
                                     *contract.native()->hard(),
                                     1,
                                     /*budget_ms=*/0.0,
                                     /*pickup_ms=*/0.0)
                .get_block_hops();
        EXPECT_EQ(hops.m_numerator, c.m_hops.m_numerator);
        EXPECT_EQ(hops.m_denominator, c.m_hops.m_denominator);
    }
}

// A flexible window under a fractional host_block_max follows the anchor hop, the anchor's fixed
// window of 1, whatever the block (half an element of the output per call). The output at time
// ratio 2/1 gets a window of 2, one inference every fourth call, which the latency calculation
// counts as a quarter of a hop per block.
TEST(AbiValidate, AFlexibleWindowFollowsAFixedAnchorUnderAFractionalBlock) {
    ModelConfig model;
    model.add_model_path(k_custom, "model.custom");
    model.input(streamed("latent", 1));
    model.output(flexible("out", 1).time_ratio(2, 1));
    Hard hard = explicit_hard();
    hard.host_block_min = 0.25;
    hard.host_block_max = 0.25;
    hard.host_rate = 100.0;
    const ContractHandle contract(hard);
    const Outcome outcome = derive(model, contract);
    ASSERT_EQ(outcome.m_status, ANIRA_OK) << outcome.m_message;
    EXPECT_EQ(dims(outcome.m_derived.m_outputs), (Shapes{{2}}));
    EXPECT_EQ(hops(outcome.m_derived.m_outputs), (std::vector<size_t>{2}));

    const anira::LatencyCalculator::Rational hops =
        anira::LatencyCalculator(outcome.m_derived,
                                 *contract.native()->hard(),
                                 1,
                                 /*budget_ms=*/0.0,
                                 /*pickup_ms=*/0.0)
            .get_block_hops();
    EXPECT_EQ(hops.m_numerator, 1);
    EXPECT_EQ(hops.m_denominator, 4);
}

TEST(AbiValidate, EnabledEnginesMatchTheBuild) {
    const std::vector<anira_engine> engines = anira::capi::enabled_engines();
    const std::vector<anira_engine> expected = [] {
        std::vector<anira_engine> list;
#ifdef USE_ONNXRUNTIME
        list.push_back(ANIRA_ENGINE_ONNXRUNTIME);
#endif
#ifdef USE_EXECUTORCH
        list.push_back(ANIRA_ENGINE_EXECUTORCH);
#endif
#ifdef USE_LITERT
        list.push_back(ANIRA_ENGINE_LITERT);
#endif
#ifdef USE_LIBTORCH
        list.push_back(ANIRA_ENGINE_LIBTORCH);
#endif
#ifdef USE_TFLITE
        list.push_back(ANIRA_ENGINE_TFLITE);
#endif
        return list;
    }();
    EXPECT_EQ(engines, expected);
    for (const anira_engine engine : {ANIRA_ENGINE_ONNXRUNTIME,
                                      ANIRA_ENGINE_LIBTORCH,
                                      ANIRA_ENGINE_TFLITE,
                                      ANIRA_ENGINE_LITERT,
                                      ANIRA_ENGINE_EXECUTORCH}) {
        EXPECT_EQ(anira::capi::engine_enabled(engine),
                  std::ranges::find(expected, engine) != expected.end());
    }
    EXPECT_FALSE(anira::capi::engine_enabled(ANIRA_ENGINE_CUSTOM))
        << "a custom row is served by the pipeline's engines";
}

namespace {

/// The legal anchor hops m_first + i m_step up to m_last (0: unbounded), and the largest of them at
/// or below a count of elements found by walking down: independent of capi::CallAnchorHops.
struct WalkedHops {
    int64_t m_first = 1;
    int64_t m_step = 1;
    int64_t m_last = 0;

    int64_t largest_at_or_below(int64_t available) const {
        const int64_t top = m_last > 0 ? std::min(available, m_last) : available;
        for (int64_t hop = top; hop >= m_first; --hop) {
            if ((hop - m_first) % m_step == 0) { return hop; }
        }
        return 0;
    }
};

}  // namespace

// The windows of a call (D22): the elements accumulate until the smallest legal anchor hop, and
// every window is then the largest legal one at or below what has accumulated, one after the
// other, until fewer than the smallest are left. anira::capi::CallAnchorHops::next_hop gives the
// walk's hop at every count, and windows_over its count.
TEST(AbiValidate, TheNextHopIsTheLargestLegalOneAtOrBelowTheElements) {
    for (const WalkedHops& hops : {WalkedHops{.m_first = 64, .m_step = 1, .m_last = 256},
                                   WalkedHops{.m_first = 64, .m_step = 32, .m_last = 256},
                                   WalkedHops{.m_first = 10, .m_step = 100, .m_last = 410},
                                   WalkedHops{.m_first = 1, .m_step = 1, .m_last = 0}}) {
        const anira::capi::CallAnchorHops calls{.m_smallest = hops.m_first,
                                                .m_step = hops.m_step,
                                                .m_largest = hops.m_last > 0 ? hops.m_last : 4096};
        const WalkedHops capped{.m_first = hops.m_first,
                                .m_step = hops.m_step,
                                .m_last = calls.m_largest};
        for (int64_t available = 0; available <= 1000; ++available) {
            EXPECT_EQ(calls.next_hop(available), capped.largest_at_or_below(available))
                << "smallest " << hops.m_first << ", step " << hops.m_step << ", " << available;
        }
    }
    // Accumulate, run one, split: 32 waits, 100 runs at once, 600 runs 256, 256, 64 and leaves 24.
    const anira::capi::CallAnchorHops calls{.m_smallest = 64, .m_step = 1, .m_largest = 256};
    EXPECT_EQ(calls.windows_over(32, 8), 0);
    EXPECT_EQ(calls.windows_over(100, 8), 1);
    EXPECT_EQ(calls.windows_over(600, 8), 3);
    EXPECT_EQ(calls.windows_over(600, 2), 2) << "counted up to at_most";
}

// most_windows bounds every count windows_over gives a call: for every block and every leftover
// below the smallest anchor hop, the windows over them are at most most_windows(block).
TEST(AbiValidate, MostWindowsBoundsEveryCallsCount) {
    for (const WalkedHops& hops : {WalkedHops{.m_first = 64, .m_step = 1, .m_last = 256},
                                   WalkedHops{.m_first = 64, .m_step = 32, .m_last = 256},
                                   WalkedHops{.m_first = 10, .m_step = 100, .m_last = 410},
                                   WalkedHops{.m_first = 7, .m_step = 3, .m_last = 52},
                                   WalkedHops{.m_first = 1, .m_step = 1, .m_last = 512}}) {
        const anira::capi::CallAnchorHops calls{.m_smallest = hops.m_first,
                                                .m_step = hops.m_step,
                                                .m_largest = hops.m_last};
        for (int64_t brought = 1; brought <= 1200; ++brought) {
            int64_t most = 0;
            for (int64_t waiting = 0; waiting < hops.m_first; ++waiting) {
                most = std::max(most, calls.windows_over(waiting + brought, INT64_MAX));
            }
            EXPECT_GE(calls.most_windows(brought), most) << "smallest " << hops.m_first << ", step "
                                                         << hops.m_step << ", brought " << brought;
            if (hops.m_step == 1) {
                EXPECT_LE(calls.most_windows(brought), most + 1) << "tight to one window";
            }
        }
    }
    // A block of the largest window from an empty call: one window, the main plugin case.
    const anira::capi::CallAnchorHops plugin{.m_smallest = 1, .m_step = 1, .m_largest = 512};
    EXPECT_EQ(plugin.most_windows(512), 1);
    EXPECT_EQ(plugin.most_windows(1), 1);
}
