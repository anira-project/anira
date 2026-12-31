// The bundled configuration files, extras/models/**/*.model.json and *.contract.json: each one
// loads as a 3.x document, and what the validator derives for it under its contract equals what
// the 2.x fixture header of the model used to spell out by hand (the literals below are those
// headers: the tensor shapes, the TensorFlow layout, the channels, the hops, the latencies, the
// budget, the warm-up, whether the model is stateful); the three builders the benchmarks sweep
// with equal their file at the default size.

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "../../extras/models/cnn/CNNConfig.h"
#include "../../extras/models/hybrid-nn/HybridNNConfig.h"
#include "../../extras/models/model_files.h"
#include "../../extras/models/stateful-rnn/StatefulRNNConfig.h"
#include "../support/file_contracts.h"
#include "capi/ext_registry.h"
#include "capi/handles.h"
#include "capi/validate.h"
#include "capi/words.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/SessionElement.h"
#include "scheduler/ThreadGroup.h"

namespace {

using Shapes = std::vector<std::vector<int64_t>>;

constexpr std::array<anira_engine, 5> k_every_engine{ANIRA_ENGINE_LIBTORCH,
                                                     ANIRA_ENGINE_ONNXRUNTIME,
                                                     ANIRA_ENGINE_TFLITE,
                                                     ANIRA_ENGINE_LITERT,
                                                     ANIRA_ENGINE_EXECUTORCH};
constexpr std::array<anira_engine, 1> k_libtorch_only{ANIRA_ENGINE_LIBTORCH};

/// What the 2.x fixture header of a model said.
struct Oracle {
    Shapes m_in;  ///< the universal shapes (the PyTorch export's order)
    Shapes m_out;
    std::optional<std::pair<Shapes, Shapes>> m_tensorflow;  ///< when they differ
    std::vector<size_t> m_in_channels;
    std::vector<size_t> m_out_channels;
    std::vector<size_t> m_in_size;
    std::vector<size_t> m_out_size;
    std::vector<size_t> m_latency;
    float m_max_ms = 0.0F;
    unsigned m_warm_up = 0;
    bool m_stateful = false;
    std::string m_model_function;
    std::span<const anira_engine> m_engines;  ///< the engines the file names
};

/// One model entry of this build that survived the candidates: its engine, the engine's
/// extents of either side (its layout applied), its file, its entry point and whether it is
/// bytes.
struct RowFacts {
    anira_engine m_engine = ANIRA_ENGINE_NONE;
    Shapes m_in;
    Shapes m_out;
    std::string m_path;
    std::string m_entry;
    bool m_bytes = false;

    bool operator==(const RowFacts& other) const = default;
};

/// What the validator derives for a model under its contract, one candidate per engine of
/// this build on the CPU path.
struct Facts {
    Shapes m_in;
    Shapes m_out;
    std::vector<RowFacts> m_rows;
    std::vector<size_t> m_in_channels;
    std::vector<size_t> m_out_channels;
    std::vector<size_t> m_in_size;
    std::vector<size_t> m_out_size;
    std::vector<size_t> m_latency;
    double m_max_ms = 0.0;
    unsigned m_warm_up = 0;
    bool m_stateful = false;
    uint32_t m_instances = 0;

    bool operator==(const Facts& other) const = default;
};

Facts facts_of(const anira::ModelConfig& model, const anira::ContractHandle& contract) {
    std::vector<anira_backend_id> candidates;
    for (const anira_engine engine : anira::capi::enabled_engines()) {
        candidates.push_back({.struct_size = sizeof(anira_backend_id),
                              .engine = static_cast<uint32_t>(engine),
                              .provider = ANIRA_PROVIDER_CPU,
                              .engine_id = nullptr});
    }
    const anira_model_config& cfg = *model.native();
    const anira::capi::EngineFacts no_engines;
    anira::capi::Derived derived;
    anira::capi::validate(cfg,
                          contract.native(),
                          candidates.data(),
                          static_cast<uint32_t>(candidates.size()),
                          derived,
                          nullptr,
                          &no_engines);
    Facts facts;
    for (size_t i = 0; i < cfg.m_inputs.size(); ++i) {
        const anira::capi::DerivedSpec& spec = derived.m_inputs[i];
        facts.m_in.push_back(spec.m_dims);
        facts.m_in_channels.push_back(static_cast<size_t>(spec.m_channels));
        facts.m_in_size.push_back(static_cast<size_t>(spec.m_hop));
    }
    for (size_t i = 0; i < cfg.m_outputs.size(); ++i) {
        const anira::capi::DerivedSpec& spec = derived.m_outputs[i];
        facts.m_out.push_back(spec.m_dims);
        facts.m_out_channels.push_back(static_cast<size_t>(spec.m_channels));
        facts.m_out_size.push_back(static_cast<size_t>(spec.m_hop));
        facts.m_latency.push_back(static_cast<size_t>(cfg.m_outputs[i].m_latency));
    }
    for (const size_t index : derived.m_rows) {
        const anira::capi::ModelEntry& row = cfg.m_models[index];
        RowFacts row_facts{.m_engine = row.m_engine,
                           .m_path = row.m_path,
                           .m_bytes = row.has_bytes()};
        const auto dims_of = [&row](const std::vector<anira_tensor_spec>& specs,
                                    const std::vector<anira::capi::DerivedSpec>& derived_specs) {
            Shapes shapes;
            for (size_t i = 0; i < specs.size(); ++i) {
                const auto binding = row.m_tensors.find(specs[i].m_name);
                shapes.push_back(anira::capi::engine_dims_of(specs[i],
                                                             derived_specs[i],
                                                             binding == row.m_tensors.end()
                                                                 ? std::vector<uint32_t>{}
                                                                 : binding->second.m_layout));
            }
            return shapes;
        };
        row_facts.m_in = dims_of(cfg.m_inputs, derived.m_inputs);
        row_facts.m_out = dims_of(cfg.m_outputs, derived.m_outputs);
        if (const auto* entry = row.m_ext.payload<anira::capi::EntryPayload>("entry")) {
            row_facts.m_entry = entry->m_name;
        }
        facts.m_rows.push_back(std::move(row_facts));
    }
    const anira::capi::HardContract* hard = contract.native()->hard();
    if (hard != nullptr) {
        facts.m_max_ms = hard->m_budget_ms;
        facts.m_warm_up = hard->m_warmup == ANIRA_WARMUP_FIXED ? hard->m_warmup_iterations : 0U;
    }
    facts.m_stateful = cfg.m_state == ANIRA_MODEL_STATEFUL ||
                       std::ranges::any_of(cfg.m_inputs, [](const anira_tensor_spec& spec) {
                           return spec.m_role == ANIRA_ROLE_STATE;
                       });
    facts.m_instances = cfg.m_max_instances;
    return facts;
}

/// The engines of this build the file names; empty means the validator refuses the file here.
std::vector<anira_engine> usable(std::span<const anira_engine> named) {
    std::vector<anira_engine> out;
    for (const anira_engine engine : anira::capi::enabled_engines()) {
        if (std::ranges::find(named, engine) != named.end()) { out.push_back(engine); }
    }
    return out;
}

bool is_tensorflow(anira_engine engine) {
    return engine == ANIRA_ENGINE_TFLITE || engine == ANIRA_ENGINE_LITERT;
}

void expect_matches(const Facts& facts, const Oracle& oracle) {
    EXPECT_EQ(facts.m_in, oracle.m_in);
    EXPECT_EQ(facts.m_out, oracle.m_out);
    EXPECT_EQ(facts.m_rows.size(), usable(oracle.m_engines).size())
        << "one entry per engine of this build the file names";
    for (const RowFacts& row : facts.m_rows) {
        const bool tensorflow = is_tensorflow(row.m_engine) && oracle.m_tensorflow.has_value();
        EXPECT_EQ(row.m_in, tensorflow ? oracle.m_tensorflow->first : oracle.m_in)
            << "engine " << static_cast<int>(row.m_engine);
        EXPECT_EQ(row.m_out, tensorflow ? oracle.m_tensorflow->second : oracle.m_out)
            << "engine " << static_cast<int>(row.m_engine);
        EXPECT_FALSE(row.m_bytes);
        EXPECT_EQ(row.m_entry, oracle.m_model_function);
    }
    EXPECT_EQ(facts.m_in_channels, oracle.m_in_channels);
    EXPECT_EQ(facts.m_out_channels, oracle.m_out_channels);
    EXPECT_EQ(facts.m_in_size, oracle.m_in_size);
    EXPECT_EQ(facts.m_out_size, oracle.m_out_size);
    EXPECT_EQ(facts.m_latency, oracle.m_latency);
    EXPECT_FLOAT_EQ(static_cast<float>(facts.m_max_ms), oracle.m_max_ms);
    EXPECT_EQ(facts.m_warm_up, oracle.m_warm_up);
    EXPECT_EQ(facts.m_stateful, oracle.m_stateful);
    // The files set no instance ceiling: the pool's thread count, resolved by the core at
    // prepare, and 1 for a stateful model whatever the count says (the session's exclusive
    // dispatch). ThePrepareResolvesTheFilesInstanceCount pins both resolutions.
    EXPECT_EQ(facts.m_instances, ANIRA_INSTANCES_AUTO);
}

/// Loads and derives one model and checks it against its oracle; skips when this build has no
/// engine the file names (the validator refuses such a file, which test_Translate covers).
void check_files(const char* model_json, const char* contract_json, const Oracle& oracle) {
    if (usable(oracle.m_engines).empty()) {
        GTEST_SKIP() << "this build has no engine " << model_json << " names";
    }
    const anira::ModelConfig loaded = anira::ModelConfig::from_file(model_json);
    EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
    // The file runs the library's defaults; its 2.x figures, the explicit budget and the fixed
    // warm-up of the 2.x header, live in the tests' one table (k_file_figures), which the oracle
    // checks here.
    const anira::ContractHandle file = anira::ContractHandle::from_file(contract_json);
    ASSERT_NE(file.native()->hard(), nullptr);
    EXPECT_EQ(file.native()->hard()->m_budget, ANIRA_BUDGET_MEASURED);
    EXPECT_EQ(file.native()->hard()->m_warmup, ANIRA_WARMUP_UNTIL_STABLE);
    expect_matches(facts_of(loaded, anira_test::pinned_file_contract(contract_json)), oracle);
}

/// The builder at its default size equals the file, so the benchmarks sweep the same model.
void check_builder(const char* model_json,
                   const char* contract_json,
                   const anira::ModelConfig& built,
                   std::span<const anira_engine> engines) {
    if (usable(engines).empty()) {
        GTEST_SKIP() << "this build has no engine " << model_json << " names";
    }
    const anira::ContractHandle contract = anira::ContractHandle::from_file(contract_json);
    EXPECT_EQ(facts_of(anira::ModelConfig::from_file(model_json), contract),
              facts_of(built, contract));
}

Oracle cnn_oracle(int64_t window, unsigned warm_up) {
    return Oracle{.m_in = {{1, 1, window}},
                  .m_out = {{1, 1, 2048}},
                  .m_tensorflow = std::pair{Shapes{{1, window, 1}}, Shapes{{1, 2048, 1}}},
                  .m_in_channels = {1},
                  .m_out_channels = {1},
                  .m_in_size = {2048},
                  .m_out_size = {2048},
                  .m_latency = {0},
                  .m_max_ms = 42.66F,
                  .m_warm_up = warm_up,
                  .m_engines = k_every_engine};
}

// The TensorFlow export holds the static gain at rank 3 ([1, 1, 1]): the tflite and litert
// rows carry a layout for it, which the bridge turns into the backend-qualified shape.
Oracle gain_oracle(int64_t channels) {
    return Oracle{.m_in = {{1, channels, 512}, {1}},
                  .m_out = {{1, channels, 512}, {1}},
                  .m_tensorflow = std::pair{Shapes{{1, channels, 512}, {1, 1, 1}},
                                            Shapes{{1, channels, 512}, {1}}},
                  .m_in_channels = {static_cast<size_t>(channels), 1},
                  .m_out_channels = {static_cast<size_t>(channels), 1},
                  .m_in_size = {512, 0},
                  .m_out_size = {512, 0},
                  .m_latency = {0, 0},
                  .m_max_ms = 5.0F,
                  .m_warm_up = 1,
                  .m_engines = k_every_engine};
}

}  // namespace

TEST(ExtrasFixtures, Cnn) {
    check_files(k_cnn_model_json, k_cnn_contract_json, cnn_oracle(15380, 2));
}
TEST(ExtrasFixtures, MediumCnn) {
    check_files(k_medium_cnn_model_json, k_medium_cnn_contract_json, cnn_oracle(3380, 0));
}
TEST(ExtrasFixtures, SmallCnn) {
    check_files(k_small_cnn_model_json, k_small_cnn_contract_json, cnn_oracle(2180, 0));
}

TEST(ExtrasFixtures, HybridNn) {
    check_files(k_hybridnn_model_json,
                k_hybridnn_contract_json,
                Oracle{.m_in = {{256, 1, 150}},
                       .m_out = {{256, 1}},
                       .m_tensorflow = std::pair{Shapes{{256, 150, 1}}, Shapes{{256, 1}}},
                       .m_in_channels = {1},
                       .m_out_channels = {1},
                       .m_in_size = {256},
                       .m_out_size = {256},
                       .m_latency = {0},
                       .m_max_ms = 5.33F,
                       .m_warm_up = 3,
                       .m_engines = k_every_engine});
}

TEST(ExtrasFixtures, StatefulRnn) {
    check_files(k_rnn_model_json,
                k_rnn_contract_json,
                Oracle{.m_in = {{2048, 1, 1}},
                       .m_out = {{2048, 1, 1}},
                       .m_tensorflow = std::pair{Shapes{{1, 2048, 1}}, Shapes{{1, 2048, 1}}},
                       .m_in_channels = {1},
                       .m_out_channels = {1},
                       .m_in_size = {2048},
                       .m_out_size = {2048},
                       .m_latency = {0},
                       .m_max_ms = 42.66F,
                       .m_warm_up = 2,
                       .m_stateful = true,
                       .m_engines = k_every_engine});
}

// The instance count the files leave to anira (ANIRA_INSTANCES_AUTO, expect_matches), as a
// prepare resolves it on a pool of three threads: the stateful RNN's session is exclusive, one
// inference at a time on one instance; the stateless gain model's session runs as many
// instances as the pool has threads.
TEST(ExtrasFixtures, ThePrepareResolvesTheFilesInstanceCount) {
    if (usable(k_every_engine).empty()) { GTEST_SKIP() << "no engine of this build"; }
    ASSERT_EQ(anira::Core::get_num_sessions(), 0) << "a previous test left a session";
    static constexpr uint32_t k_threads = 3;
    const anira_test::Context context(k_threads);
    const auto resolved = [&context](const char* model_json,
                                     const char* contract_json,
                                     uint32_t block) {
        anira_test::Handler handler(context, anira::ModelConfig::from_file(model_json));
        EXPECT_EQ(handler.prepare(anira_test::file_contract(contract_json, block)), ANIRA_OK)
            << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        EXPECT_NE(session, nullptr) << model_json;
        EXPECT_EQ(anira::Core::get_group_size(anira::scheduler::ThreadGroup::Realtime), k_threads);
        return session == nullptr ? std::pair{false, 0U}
                                  : std::pair{session->stateful(), session->m_num_instances};
    };
    EXPECT_EQ(resolved(k_rnn_model_json, k_rnn_contract_json, 2048), std::pair(true, 1U))
        << "the stateful RNN: exclusive, one instance";
    EXPECT_EQ(resolved(k_gain_model_json, k_gain_contract_json, 512), std::pair(false, k_threads))
        << "the gain model: one instance per pool thread";
}

TEST(ExtrasFixtures, Gain) {
    check_files(k_gain_model_json, k_gain_contract_json, gain_oracle(1));
}
TEST(ExtrasFixtures, StereoGain) {
    check_files(k_stereo_gain_model_json, k_stereo_gain_contract_json, gain_oracle(2));
}

// The bundled StatefulAccumulatorNetwork is a 3.x-only file: the 2.x bridge refuses a State
// spec, so there is no 2.x oracle, and the file is checked field by field. A row for every
// engine: the TFLite export orders its outputs [state_out, processed_data] in the file while
// its signature keeps the declared mapping under the keys output_0 / output_1, so the tflite
// row binds by position through the signature runner's key order and the litert row names the
// two outputs (LiteRT lists them in the file's order); every row's file in the fetched tree,
// the State pair around the stereo stream, and the contract file's budget and warm-up.
TEST(ExtrasFixtures, StatefulAccumulator) {
    const anira::ModelConfig loaded =
        anira::ModelConfig::from_file(k_stateful_accumulator_model_json);
    EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
    const anira_model_config& cfg = *loaded.native();
    ASSERT_EQ(cfg.m_models.size(), 5U);
    EXPECT_EQ(cfg.m_models[0].m_engine, ANIRA_ENGINE_LIBTORCH);
    EXPECT_EQ(cfg.m_models[1].m_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_EQ(cfg.m_models[2].m_engine, ANIRA_ENGINE_EXECUTORCH);
    EXPECT_EQ(cfg.m_models[3].m_engine, ANIRA_ENGINE_TFLITE);
    EXPECT_EQ(cfg.m_models[4].m_engine, ANIRA_ENGINE_LITERT);
    EXPECT_TRUE(cfg.m_models[3].m_tensors.empty()) << "the runner's key order is the declared one";
    ASSERT_EQ(cfg.m_models[4].m_tensors.size(), 2U);
    EXPECT_EQ(cfg.m_models[4].m_tensors.at("processed_data").m_name, "output_0");
    EXPECT_EQ(cfg.m_models[4].m_tensors.at("state_out").m_name, "output_1");
    for (const anira::capi::ModelEntry& row : cfg.m_models) {
        EXPECT_NE(row.m_path.find("StatefulAccumulatorNetwork/models/"
                                  "stateful_accumulator_network_stereo."),
                  std::string::npos)
            << row.m_path;
        EXPECT_TRUE(std::filesystem::exists(row.m_path)) << row.m_path;
    }

    ASSERT_EQ(cfg.m_inputs.size(), 2U);
    ASSERT_EQ(cfg.m_outputs.size(), 2U);
    const auto expect_axes =
        [](const anira_tensor_spec& spec, anira_axis_tag last, int64_t extent) {
            ASSERT_EQ(spec.m_ndim, 3U);
            EXPECT_EQ(spec.m_axes[0].m_tag, ANIRA_AXIS_BATCH);
            EXPECT_EQ(spec.m_axes[0].m_extent, 1);
            EXPECT_EQ(spec.m_axes[1].m_tag, ANIRA_AXIS_CHANNEL);
            EXPECT_EQ(spec.m_axes[1].m_extent, 2);
            EXPECT_EQ(spec.m_axes[2].m_tag, last);
            EXPECT_EQ(spec.m_axes[2].m_extent, extent);
            EXPECT_EQ(spec.m_dtype, ANIRA_DTYPE_F32);
        };
    const auto expect_state =
        [&](const anira_tensor_spec& spec, const char* name, const char* source) {
            EXPECT_EQ(spec.m_name, name);
            EXPECT_EQ(spec.m_role, ANIRA_ROLE_STATE);
            expect_axes(spec, ANIRA_AXIS_ANY, 2);
            EXPECT_EQ(spec.m_window_max, 0) << "no window on a State spec";
            EXPECT_EQ(spec.m_state_source, source);
        };
    const auto expect_stream = [&](const anira_tensor_spec& spec, const char* name) {
        EXPECT_EQ(spec.m_name, name);
        EXPECT_EQ(spec.m_role, ANIRA_ROLE_STREAMED);
        expect_axes(spec, ANIRA_AXIS_TIME, 64);
        EXPECT_EQ(spec.m_window_min, 64);
        EXPECT_EQ(spec.m_window_max, 64);
        EXPECT_EQ(spec.m_overlap, 0);
        EXPECT_TRUE(spec.m_state_source.empty());
    };
    expect_state(cfg.m_inputs[0], "state_in", "state_out");
    expect_stream(cfg.m_inputs[1], "data");
    expect_stream(cfg.m_outputs[0], "processed_data");
    expect_state(cfg.m_outputs[1], "state_out", "");

    const anira::ContractHandle contract =
        anira::ContractHandle::from_file(k_stateful_accumulator_contract_json);
    EXPECT_FALSE(contract.upgraded());
    const anira::capi::HardContract* hard = contract.native()->hard();
    ASSERT_NE(hard, nullptr);
    EXPECT_EQ(hard->m_budget, ANIRA_BUDGET_MEASURED) << "the library's defaults";
    EXPECT_EQ(hard->m_warmup, ANIRA_WARMUP_UNTIL_STABLE) << "the library's defaults";
    const anira_test::FileFigures figures =
        anira_test::file_figures(k_stateful_accumulator_contract_json);
    EXPECT_EQ(figures.m_budget_ms, 5.0) << "its 2.x figures, pinned by the suites";
    EXPECT_EQ(figures.m_warm_up, 1U);
}

// The accumulator's two siblings (3.x-only files). The negated twin is the accumulator's file
// with the twin's exports: the rows, the LiteRT output keys and every tensor spec are the
// accumulator's, which is what makes the two the variants of one inference stage. The mono file
// names the accumulator's mono exports and has one channel where the stereo one has two, and
// nothing else differs: a model of another form. Every row's file is in the fetched tree.
TEST(ExtrasFixtures, StatefulAccumulatorSiblings) {
    const anira::ModelConfig accumulator =
        anira::ModelConfig::from_file(k_stateful_accumulator_model_json);
    const anira_model_config& base = *accumulator.native();
    const auto check = [&base](const char* model_json, const char* stem, int64_t channels) {
        SCOPED_TRACE(stem);
        const anira::ModelConfig loaded = anira::ModelConfig::from_file(model_json);
        EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
        const anira_model_config& cfg = *loaded.native();
        ASSERT_EQ(cfg.m_models.size(), base.m_models.size());
        for (size_t row = 0; row < cfg.m_models.size(); ++row) {
            const anira::capi::ModelEntry& entry = cfg.m_models[row];
            EXPECT_EQ(entry.m_engine, base.m_models[row].m_engine) << "row " << row;
            ASSERT_EQ(entry.m_tensors.size(), base.m_models[row].m_tensors.size()) << "row " << row;
            for (const auto& [canonical, record] : base.m_models[row].m_tensors) {
                ASSERT_EQ(entry.m_tensors.count(canonical), 1U) << canonical;
                EXPECT_EQ(entry.m_tensors.at(canonical).m_name, record.m_name) << canonical;
            }
            EXPECT_NE(entry.m_path.find(std::string("StatefulAccumulatorNetwork/models/") + stem),
                      std::string::npos)
                << entry.m_path;
            EXPECT_TRUE(std::filesystem::exists(entry.m_path)) << entry.m_path;
        }
        const auto same_specs = [channels](const std::vector<anira_tensor_spec>& specs,
                                           const std::vector<anira_tensor_spec>& base_specs) {
            ASSERT_EQ(specs.size(), base_specs.size());
            for (size_t i = 0; i < specs.size(); ++i) {
                const anira_tensor_spec& spec = specs[i];
                const anira_tensor_spec& other = base_specs[i];
                SCOPED_TRACE(other.m_name);
                EXPECT_EQ(spec.m_name, other.m_name);
                EXPECT_EQ(spec.m_dtype, other.m_dtype);
                EXPECT_EQ(spec.m_role, other.m_role);
                ASSERT_EQ(spec.m_ndim, other.m_ndim);
                for (uint32_t axis = 0; axis < spec.m_ndim; ++axis) {
                    EXPECT_EQ(spec.m_axes[axis].m_tag, other.m_axes[axis].m_tag) << "axis " << axis;
                    EXPECT_EQ(spec.m_axes[axis].m_extent,
                              other.m_axes[axis].m_tag == ANIRA_AXIS_CHANNEL
                                  ? channels
                                  : other.m_axes[axis].m_extent)
                        << "axis " << axis;
                }
                EXPECT_EQ(spec.m_window_min, other.m_window_min);
                EXPECT_EQ(spec.m_window_max, other.m_window_max);
                EXPECT_EQ(spec.m_overlap, other.m_overlap);
                EXPECT_EQ(spec.m_state_source, other.m_state_source);
            }
        };
        same_specs(cfg.m_inputs, base.m_inputs);
        same_specs(cfg.m_outputs, base.m_outputs);
    };
    check(k_stateful_accumulator_negated_model_json,
          "stateful_accumulator_network_negated_stereo.",
          2);
    check(k_stateful_accumulator_mono_model_json, "stateful_accumulator_network_mono.", 1);
}

// The bundled VariantGainNetwork files: three models of one form, a model file per variant
// (3.x-only, checked field by field). A row for every engine over the variant's export of that
// format and no tensors record (one tensor per side, which every engine binds by its name or
// by position), every row's file in the fetched tree, the two mono 512-sample streams, and one
// contract file for the three with the library's defaults.
TEST(ExtrasFixtures, VariantGain) {
    const std::array<std::pair<const char*, const char*>, 3> variants{{
        {"half", k_variant_gain_half_model_json},
        {"double", k_variant_gain_double_model_json},
        {"invert", k_variant_gain_invert_model_json},
    }};
    for (const auto& [word, model_json] : variants) {
        SCOPED_TRACE(word);
        const anira::ModelConfig loaded = anira::ModelConfig::from_file(model_json);
        EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
        const anira_model_config& cfg = *loaded.native();
        ASSERT_EQ(cfg.m_models.size(), k_every_engine.size());
        const std::string stem =
            std::string("VariantGainNetwork/models/variant_gain_network_") + word + "_mono.";
        for (size_t row = 0; row < cfg.m_models.size(); ++row) {
            const anira::capi::ModelEntry& entry = cfg.m_models[row];
            EXPECT_EQ(entry.m_engine, k_every_engine.at(row)) << "row " << row;
            EXPECT_TRUE(entry.m_tensors.empty()) << "row " << row;
            EXPECT_NE(entry.m_path.find(stem), std::string::npos) << entry.m_path;
            EXPECT_TRUE(std::filesystem::exists(entry.m_path)) << entry.m_path;
        }
        ASSERT_EQ(cfg.m_inputs.size(), 1U);
        ASSERT_EQ(cfg.m_outputs.size(), 1U);
        const auto expect_stream = [](const anira_tensor_spec& spec, const char* name) {
            EXPECT_EQ(spec.m_name, name);
            EXPECT_EQ(spec.m_dtype, ANIRA_DTYPE_F32);
            EXPECT_EQ(spec.m_role, ANIRA_ROLE_STREAMED);
            ASSERT_EQ(spec.m_ndim, 3U);
            EXPECT_EQ(spec.m_axes[0].m_tag, ANIRA_AXIS_BATCH);
            EXPECT_EQ(spec.m_axes[0].m_extent, 1);
            EXPECT_EQ(spec.m_axes[1].m_tag, ANIRA_AXIS_CHANNEL);
            EXPECT_EQ(spec.m_axes[1].m_extent, 1);
            EXPECT_EQ(spec.m_axes[2].m_tag, ANIRA_AXIS_TIME);
            EXPECT_EQ(spec.m_axes[2].m_extent, 512);
            EXPECT_EQ(spec.m_window_min, 512);
            EXPECT_EQ(spec.m_window_max, 512);
            EXPECT_EQ(spec.m_overlap, 0);
        };
        expect_stream(cfg.m_inputs[0], "data");
        expect_stream(cfg.m_outputs[0], "processed_data");
    }

    const anira::ContractHandle contract =
        anira::ContractHandle::from_file(k_variant_gain_contract_json);
    EXPECT_FALSE(contract.upgraded());
    const anira::capi::HardContract* hard = contract.native()->hard();
    ASSERT_NE(hard, nullptr);
    EXPECT_EQ(hard->m_budget, ANIRA_BUDGET_MEASURED) << "the library's defaults";
    EXPECT_EQ(hard->m_warmup, ANIRA_WARMUP_UNTIL_STABLE) << "the library's defaults";
    EXPECT_EQ(hard->m_variant_state, ANIRA_VARIANT_STATE_FRESH);
    const anira_test::FileFigures figures = anira_test::file_figures(k_variant_gain_contract_json);
    EXPECT_EQ(figures.m_budget_ms, 5.0) << "the gain file's figures, pinned by the suites";
    EXPECT_EQ(figures.m_warm_up, 1U);
}

// The bundled TypedGainNetwork files: the gain fixture's tensors at int16, int8 and float16,
// checked field by field (a 3.x-only file, no 2.x oracle). A row for every engine over the
// typed export of that format, the TFLite gain's layout and the LiteRT output keys as the gain
// fixture's, every row's file in the fetched tree, every tensor of the file's dtype; the
// _unplanned files one ExecuTorch row each; the ONNX dtype matrix (one file per dtype anira
// names) and the quantised TFLite model in the fetched tree.
TEST(ExtrasFixtures, TypedGain) {
    const auto check_tensors = [](const anira_model_config& cfg, anira_dtype dtype) {
        ASSERT_EQ(cfg.m_inputs.size(), 2U);
        ASSERT_EQ(cfg.m_outputs.size(), 2U);
        const std::array<const anira_tensor_spec*, 4> specs{&cfg.m_inputs[0],
                                                            &cfg.m_inputs[1],
                                                            &cfg.m_outputs[0],
                                                            &cfg.m_outputs[1]};
        const std::array<const char*, 4> names{"audio_in", "gain", "audio_out", "gain_out"};
        for (size_t i = 0; i < specs.size(); ++i) {
            const anira_tensor_spec& spec = *specs.at(i);
            EXPECT_EQ(spec.m_name, names.at(i));
            EXPECT_EQ(spec.m_dtype, dtype) << spec.m_name;
            const bool streamed = i % 2 == 0;
            EXPECT_EQ(spec.m_role, streamed ? ANIRA_ROLE_STREAMED : ANIRA_ROLE_STATIC);
            if (streamed) {
                ASSERT_EQ(spec.m_ndim, 3U);
                EXPECT_EQ(spec.m_axes[2].m_tag, ANIRA_AXIS_TIME);
                EXPECT_EQ(spec.m_axes[2].m_extent, 512);
                EXPECT_EQ(spec.m_window_min, 512);
            } else {
                ASSERT_EQ(spec.m_ndim, 1U);
                EXPECT_EQ(spec.m_axes[0].m_extent, 1);
            }
        }
    };
    const std::array<std::tuple<const char*, const char*, const char*, anira_dtype>, 3> sets{{
        {"int16",
         k_typed_gain_int16_model_json,
         k_typed_gain_int16_unplanned_model_json,
         ANIRA_DTYPE_I16},
        {"int8",
         k_typed_gain_int8_model_json,
         k_typed_gain_int8_unplanned_model_json,
         ANIRA_DTYPE_I8},
        {"float16",
         k_typed_gain_float16_model_json,
         k_typed_gain_float16_unplanned_model_json,
         ANIRA_DTYPE_F16},
    }};
    for (const auto& [word, model_json, unplanned_json, dtype] : sets) {
        SCOPED_TRACE(word);
        const anira::ModelConfig loaded = anira::ModelConfig::from_file(model_json);
        EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
        const anira_model_config& cfg = *loaded.native();
        ASSERT_EQ(cfg.m_models.size(), 5U);
        EXPECT_EQ(cfg.m_models[0].m_engine, ANIRA_ENGINE_LIBTORCH);
        EXPECT_EQ(cfg.m_models[1].m_engine, ANIRA_ENGINE_ONNXRUNTIME);
        EXPECT_EQ(cfg.m_models[2].m_engine, ANIRA_ENGINE_TFLITE);
        EXPECT_EQ(cfg.m_models[3].m_engine, ANIRA_ENGINE_LITERT);
        EXPECT_EQ(cfg.m_models[4].m_engine, ANIRA_ENGINE_EXECUTORCH);
        ASSERT_EQ(cfg.m_models[3].m_tensors.size(), 3U);
        EXPECT_EQ(cfg.m_models[3].m_tensors.at("audio_out").m_name, "output_0");
        EXPECT_EQ(cfg.m_models[3].m_tensors.at("gain_out").m_name, "output_1");
        const std::string stem =
            std::string("TypedGainNetwork/models/typed_gain_network_") + word + ".";
        for (const anira::capi::ModelEntry& row : cfg.m_models) {
            EXPECT_NE(row.m_path.find(stem), std::string::npos) << row.m_path;
            EXPECT_TRUE(std::filesystem::exists(row.m_path)) << row.m_path;
        }
        check_tensors(cfg, dtype);

        const anira::ModelConfig unplanned = anira::ModelConfig::from_file(unplanned_json);
        const anira_model_config& one = *unplanned.native();
        ASSERT_EQ(one.m_models.size(), 1U);
        EXPECT_EQ(one.m_models[0].m_engine, ANIRA_ENGINE_EXECUTORCH);
        EXPECT_NE(one.m_models[0].m_path.find(std::string("typed_gain_network_") + word +
                                              "_unplanned.pte"),
                  std::string::npos);
        EXPECT_TRUE(std::filesystem::exists(one.m_models[0].m_path)) << one.m_models[0].m_path;
        check_tensors(one, dtype);
    }
    for (const auto& [word, value] : anira::capi::k_dtype_words) {
        const std::string matrix = std::string(k_dtype_matrix_onnx_prefix) + word + ".onnx";
        EXPECT_TRUE(std::filesystem::exists(matrix)) << matrix;
    }
    EXPECT_TRUE(std::filesystem::exists(k_quantized_gain_int8_tflite))
        << k_quantized_gain_int8_tflite;
}

// The bundled TinyImageNetwork files, an image model for the Async contract (3.x-only, checked
// field by field): one ONNX Runtime row over the export in the fetched tree, a Buffer image
// [1, 3, 32, 32] in and a Buffer luma [1, 1, 16, 16] out, both float32 with fixed extents, and an
// Async contract file on the library's defaults.
TEST(ExtrasFixtures, TinyImage) {
    const anira::ModelConfig loaded = anira::ModelConfig::from_file(k_tiny_image_model_json);
    EXPECT_FALSE(loaded.upgraded()) << "a 3.x document";
    const anira_model_config& cfg = *loaded.native();
    ASSERT_EQ(cfg.m_models.size(), 1U);
    const anira::capi::ModelEntry& entry = cfg.m_models[0];
    EXPECT_EQ(entry.m_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_TRUE(entry.m_tensors.empty());
    EXPECT_NE(entry.m_path.find("TinyImageNetwork/models/tiny_image_network.onnx"),
              std::string::npos)
        << entry.m_path;
    EXPECT_TRUE(std::filesystem::exists(entry.m_path)) << entry.m_path;
    ASSERT_EQ(cfg.m_inputs.size(), 1U);
    ASSERT_EQ(cfg.m_outputs.size(), 1U);
    const auto expect_image =
        [](const anira_tensor_spec& spec, const char* name, int64_t channels, int64_t side) {
            EXPECT_EQ(spec.m_name, name);
            EXPECT_EQ(spec.m_dtype, ANIRA_DTYPE_F32);
            EXPECT_EQ(spec.m_role, ANIRA_ROLE_BUFFER);
            ASSERT_EQ(spec.m_ndim, 4U);
            const std::array<std::pair<anira_axis_tag, int64_t>, 4> axes{
                {{ANIRA_AXIS_BATCH, 1},
                 {ANIRA_AXIS_CHANNEL, channels},
                 {ANIRA_AXIS_HEIGHT, side},
                 {ANIRA_AXIS_WIDTH, side}}};
            for (size_t axis = 0; axis < axes.size(); ++axis) {
                EXPECT_EQ(spec.m_axes.at(axis).m_tag, axes.at(axis).first) << "axis " << axis;
                EXPECT_EQ(spec.m_axes.at(axis).m_extent, axes.at(axis).second) << "axis " << axis;
            }
        };
    expect_image(cfg.m_inputs[0], "image", 3, 32);
    expect_image(cfg.m_outputs[0], "luma", 1, 16);

    const anira::ContractHandle contract =
        anira::ContractHandle::from_file(k_tiny_image_contract_json);
    EXPECT_FALSE(contract.upgraded());
    const anira::capi::AsyncContract* async = contract.native()->asynchronous();
    ASSERT_NE(async, nullptr) << "an Async contract";
    EXPECT_LT(async->m_deadline_ms, 0.0) << "the library's defaults";
    EXPECT_EQ(async->m_parallel, 0U);
    EXPECT_EQ(async->m_max_tickets, 0U);
    EXPECT_EQ(async->m_window_max, ANIRA_UNBOUNDED);
    EXPECT_EQ(contract.native()->m_edge_cost, ANIRA_EDGE_UNKNOWN) << "no limit";
}

// The TinyImage files run: one 8-bit image as one Buffer job on ONNX Runtime, both tensors
// anira's (allocate_input, allocate_output, in the specs' shapes) and bound in place, so the
// ticket counts no staged copy, the output equal to the model's closed form exactly (every weight
// a power of two). The image job example runs the same job on CI's examples legs.
TEST(ExtrasFixtures, TinyImageRunsAsOneJobBoundInPlace) {
    if (usable(std::array{ANIRA_ENGINE_ONNXRUNTIME}).empty()) {
        GTEST_SKIP() << "no ONNX Runtime in this build";
    }
    anira::Context context{anira::ContextConfig{}.log_level(ANIRA_LOG_ERROR)};
    anira::Pipeline pipeline;
    pipeline.add_inference(anira::ModelConfig::from_file(k_tiny_image_model_json));
    anira::InferenceHandler handler(context, pipeline);
    const anira::PlanReport report =
        handler.prepare(anira::ContractHandle::from_file(k_tiny_image_contract_json));
    for (const bool inputs : {true, false}) {
        for (const anira_plan_slot& slot : report.slots(0, inputs)) {
            EXPECT_EQ(slot.edge_class, static_cast<uint32_t>(ANIRA_EDGE_ZERO_COPY))
                << (inputs ? "input " : "output ") << slot.slot;
        }
    }

    anira::Tensor image = handler.allocate_input(0);
    anira::Tensor luma = handler.allocate_output(0);
    ASSERT_EQ(image.ndim, 4U);
    ASSERT_EQ(luma.ndim, 4U);
    EXPECT_EQ((std::array{image.shape[0], image.shape[1], image.shape[2], image.shape[3]}),
              (std::array<int64_t, 4>{1, 3, 32, 32}));
    EXPECT_EQ((std::array{luma.shape[0], luma.shape[1], luma.shape[2], luma.shape[3]}),
              (std::array<int64_t, 4>{1, 1, 16, 16}));
    const auto pixel = [](int64_t c, int64_t y, int64_t x) {
        return static_cast<float>((c * 85 + y * 7 + x * 5) % 256);
    };
    const std::span<float> pixels(image.data_f32(), image.num_elements());
    ASSERT_EQ(pixels.size(), 3U * 32U * 32U);
    for (int64_t c = 0; c < 3; ++c) {
        for (int64_t y = 0; y < 32; ++y) {
            for (int64_t x = 0; x < 32; ++x) {
                pixels[static_cast<size_t>(((c * 32) + y) * 32 + x)] = pixel(c, y, x);
            }
        }
    }

    {
        const std::array inputs{image};
        const std::array outputs{luma};
        anira::Ticket ticket;
        ASSERT_EQ(handler.submit(inputs, outputs, ticket), ANIRA_OK);
        ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
        anira_ticket_info info{};
        ASSERT_EQ(ticket.info(info), ANIRA_OK);
        EXPECT_EQ(info.chunks, 1U) << "one Buffer job, one inference";
        EXPECT_EQ(info.input_copies, 0U) << "anira's tensor binds in place";
        EXPECT_EQ(info.output_copies, 0U) << "anira's tensor binds in place";
    }

    const std::span<const float> out(luma.data_f32(), luma.num_elements());
    ASSERT_EQ(out.size(), 16U * 16U);
    for (int64_t y = 0; y < 16; ++y) {
        for (int64_t x = 0; x < 16; ++x) {
            float sum = 0.0F;
            for (int64_t dy = 0; dy < 2; ++dy) {
                for (int64_t dx = 0; dx < 2; ++dx) {
                    sum += 0.25F * pixel(0, 2 * y + dy, 2 * x + dx) +
                           0.5F * pixel(1, 2 * y + dy, 2 * x + dx) +
                           0.25F * pixel(2, 2 * y + dy, 2 * x + dx);
                }
            }
            EXPECT_EQ(out[static_cast<size_t>(y * 16 + x)], 0.25F * sum) << y << ", " << x;
        }
    }
    EXPECT_EQ(handler.free_tensor(image), ANIRA_OK);
    EXPECT_EQ(handler.free_tensor(luma), ANIRA_OK);
}

TEST(ExtrasFixtures, RaveFunkDrum) {
    check_files(k_rave_funk_drum_model_json,
                k_rave_funk_drum_contract_json,
                Oracle{.m_in = {{1, 1, 2048}},
                       .m_out = {{1, 1, 2048}},
                       .m_in_channels = {1},
                       .m_out_channels = {1},
                       .m_in_size = {2048},
                       .m_out_size = {2048},
                       .m_latency = {2048},
                       .m_max_ms = 42.66F,
                       .m_warm_up = 5,
                       .m_stateful = true,
                       .m_engines = k_libtorch_only});
}

TEST(ExtrasFixtures, RaveFunkDrumEncoder) {
    check_files(k_rave_funk_drum_encoder_model_json,
                k_rave_funk_drum_encoder_contract_json,
                Oracle{.m_in = {{1, 1, 2048}},
                       .m_out = {{1, 4, 1}},
                       .m_in_channels = {1},
                       .m_out_channels = {4},
                       .m_in_size = {2048},
                       .m_out_size = {1},
                       .m_latency = {0},
                       .m_max_ms = 42.66F,
                       .m_warm_up = 5,
                       .m_stateful = true,
                       .m_model_function = "encode",
                       .m_engines = k_libtorch_only});
}

TEST(ExtrasFixtures, RaveFunkDrumDecoder) {
    check_files(k_rave_funk_drum_decoder_model_json,
                k_rave_funk_drum_decoder_contract_json,
                Oracle{.m_in = {{1, 4, 1}},
                       .m_out = {{1, 1, 2048}},
                       .m_in_channels = {4},
                       .m_out_channels = {1},
                       .m_in_size = {1},
                       .m_out_size = {2048},
                       .m_latency = {2048},
                       .m_max_ms = 42.66F,
                       .m_warm_up = 5,
                       .m_stateful = true,
                       .m_model_function = "decode",
                       .m_engines = k_libtorch_only});
}

// The builders the benchmarks sweep with, at their default size.
TEST(ExtrasFixtures, CnnBuildersEqualTheFiles) {
    check_builder(k_cnn_model_json, k_cnn_contract_json, cnn_model_config(), k_every_engine);
}
TEST(ExtrasFixtures, MediumCnnBuilderEqualsTheFile) {
    check_builder(k_medium_cnn_model_json,
                  k_medium_cnn_contract_json,
                  cnn_model_config(2048, CnnSize::Medium),
                  k_every_engine);
}
TEST(ExtrasFixtures, SmallCnnBuilderEqualsTheFile) {
    check_builder(k_small_cnn_model_json,
                  k_small_cnn_contract_json,
                  cnn_model_config(2048, CnnSize::Small),
                  k_every_engine);
}
TEST(ExtrasFixtures, HybridNnBuilderEqualsTheFile) {
    check_builder(k_hybridnn_model_json,
                  k_hybridnn_contract_json,
                  hybridnn_model_config(),
                  k_every_engine);
}
TEST(ExtrasFixtures, RnnBuilderEqualsTheFile) {
    check_builder(k_rnn_model_json, k_rnn_contract_json, rnn_model_config(), k_every_engine);
}

// A swept builder changes the hop and nothing else.
TEST(ExtrasFixtures, SweptBuildersFollowTheHop) {
    if (usable(k_every_engine).empty()) { GTEST_SKIP() << "no engine in this build"; }
    const anira::ContractHandle cnn_contract =
        anira::ContractHandle::from_file(k_cnn_contract_json);
    const Facts cnn = facts_of(cnn_model_config(512), cnn_contract);
    EXPECT_EQ(cnn.m_in, (Shapes{{1, 1, 512 + 13332}}));
    EXPECT_EQ(cnn.m_in_size, (std::vector<size_t>{512}));
    EXPECT_EQ(cnn.m_out_size, (std::vector<size_t>{512}));

    const anira::ContractHandle hybrid_contract =
        anira::ContractHandle::from_file(k_hybridnn_contract_json);
    const Facts hybrid = facts_of(hybridnn_model_config(1024), hybrid_contract);
    EXPECT_EQ(hybrid.m_in, (Shapes{{1024, 1, 150}}));
    EXPECT_EQ(hybrid.m_in_size, (std::vector<size_t>{1024}));

    const anira::ContractHandle rnn_contract =
        anira::ContractHandle::from_file(k_rnn_contract_json);
    const Facts rnn = facts_of(rnn_model_config(256), rnn_contract);
    EXPECT_EQ(rnn.m_in, (Shapes{{256, 1, 1}}));
    EXPECT_EQ(rnn.m_in_size, (std::vector<size_t>{256}));
}
