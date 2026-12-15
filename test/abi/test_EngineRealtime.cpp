// The real-time promise of the engines anira ships (ANIRA_ENGINE_FLAG_REALTIME_SAFE), measured.
// A handler is prepared from a bundled model file on one engine with a contract that forces
// inline execution, and a thread that never ran the engine before drives its stream as a host's
// audio thread does: anira_handler_process_multi block after block, each call running the
// inferences its block completes on the handler's own executor (Core::run_batch: the hooks, the
// declared State's feed and capture, the engine's call with ANIRA_ENGINE_CALL_OWN_EXECUTOR on
// instance 0, its reset at a stream's start), at host blocks of a quarter, one and four hops and
// across anira_handler_reset. The engine's calls are inside RealtimeSanitizer's scope (the rule's
// run treats the adapter as promising), so on the desktop-tests-rtsan tree an allocation, a lock or
// an intercepted system call aborts the process: an engine that carries the flag runs 10 000
// inferences of each bundled model it serves clean; a built-in engine without it is reported in
// its first calls, which pins the verdict until a runtime of another version changes it.
// Elsewhere the same calls run and are counted.

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <anira/compat/v2.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "../../examples/benchmark/advanced-benchmark/ClearEngine.h"
#include "../../extras/models/BypassEngine.h"
#include "../../extras/models/hybrid-nn/HybridNNProcessor.h"
#include "../../extras/models/model_files.h"
#include "capi/validate.h"
#include "engines/Adapters.h"
#include "handler_support.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::SessionElement;
using anira_test::built_in_engines;
using anira_test::engine_word;

/// The built-in engines whose adapter promises ANIRA_ENGINE_FLAG_REALTIME_SAFE on the CPU path:
/// those whose per-call code allocates and locks nothing and whose calls of every bundled model
/// run clean under RealtimeSanitizer. None, as measured (ONNX Runtime 1.26.0, LibTorch 2.12.0,
/// LiteRT 2.1.5, TensorFlow Lite 2.17.0, ExecuTorch 1.3.1): each one's call allocates inside the
/// runtime it wraps, and all but TensorFlow Lite's lock a mutex there on some bundled model
/// (docs/sphinx/custom_engines.rst, "Which engines promise real-time safety"). The flag itself
/// is engine::builtin_flags (src/engines/Adapters.cpp), which a loaded model answers and
/// ANIRA_EXECUTION_AUTO reads before anything loads: an engine added here gets it there.
constexpr std::array<anira_engine, 0> k_promising_built_in_engines{};

bool promises(anira_engine engine) {
    return std::ranges::find(k_promising_built_in_engines, engine) !=
           k_promising_built_in_engines.end();
}

/// A bundled model file, its contract file, the hop of its anchored stream (which PlanRig checks
/// against the one the handler derived, so that a model file whose window moves fails here rather
/// than moving the host blocks) and whether it runs behind HybridNNProcessor (the windows of the
/// HybridNN model).
struct BundledModel {
    const char* m_model_json;
    const char* m_contract_json;
    int64_t m_hop;
    bool m_hybridnn_processor = false;
};

/// The tensors of one anira_handler_process_multi call over every slot of a prepared handler, at
/// host blocks of `block` samples on the anchored stream: a Streamed slot carries the block on
/// its own stream (block times its hop over the anchor's) of its channels, in its spec's dtype
/// (the ring dtype, which no contract file changes), zeros in; every Static and State slot is an
/// empty tensor, left out. Built once, reused by every call.
class StreamCall {
public:
    /// False, and nothing built, when the block on some slot's stream is not a whole number of
    /// samples (a quarter hop of RAVE's audio is a quarter of a latent frame).
    bool build(const anira::capi::Derived& derived, int64_t block) {
        const anira::capi::DerivedSpec& anchor = derived.m_anchor_is_input
                                                     ? derived.m_inputs.at(derived.m_anchor_index)
                                                     : derived.m_outputs.at(derived.m_anchor_index);
        const auto side = [&anchor, block](const std::vector<anira::capi::DerivedSpec>& specs,
                                           std::vector<std::vector<std::byte>>& buffers,
                                           std::vector<std::array<int64_t, 2>>& shapes,
                                           std::vector<anira_tensor>& tensors) {
            buffers.assign(specs.size(), {});
            shapes.assign(specs.size(), {1, 0});
            tensors.assign(specs.size(), anira_tensor{});
            for (size_t slot = 0; slot < specs.size(); ++slot) {
                const anira::capi::DerivedSpec& spec = specs[slot];
                if (spec.m_hop > 0) {
                    if ((block * spec.m_hop) % anchor.m_hop != 0) { return false; }
                    shapes[slot] = {spec.m_channels, block * spec.m_hop / anchor.m_hop};
                    buffers[slot].assign(static_cast<size_t>(shapes[slot][0] * shapes[slot][1]) *
                                             ANIRA_DTYPE_BITS(spec.m_dtype) *
                                             ANIRA_DTYPE_LANES(spec.m_dtype) / 8,
                                         std::byte{0});
                }
                anira_tensor_init_host(&tensors[slot],
                                       buffers[slot].empty() ? nullptr : buffers[slot].data(),
                                       spec.m_dtype,
                                       2,
                                       shapes[slot].data());
            }
            return true;
        };
        return side(derived.m_inputs, m_input_buffers, m_input_shapes, m_inputs) &&
               side(derived.m_outputs, m_output_buffers, m_output_shapes, m_outputs);
    }

    /// One process call of the stream, on the calling thread; its status.
    anira_status process(anira_handler* handler) {
        return anira_handler_process_multi(handler,
                                           m_inputs.data(),
                                           static_cast<uint32_t>(m_inputs.size()),
                                           m_outputs.data(),
                                           static_cast<uint32_t>(m_outputs.size()),
                                           nullptr);
    }

private:
    std::vector<std::vector<std::byte>> m_input_buffers;
    std::vector<std::vector<std::byte>> m_output_buffers;
    std::vector<std::array<int64_t, 2>> m_input_shapes;
    std::vector<std::array<int64_t, 2>> m_output_shapes;
    std::vector<anira_tensor> m_inputs;
    std::vector<anira_tensor> m_outputs;
};

/// The process calls of one run of the test's driver thread: how many returned ANIRA_OK, and the
/// status of the first that did not.
struct CallTally {
    size_t m_ok = 0;
    anira_status m_first_failure = ANIRA_OK;
};

/// A handler prepared from a bundled model file on one backend (a built-in engine on its CPU
/// path, or a registered engine by its id) at fixed host blocks of `block` samples, under the
/// contract file with execution forced inline, over a context without inference threads; and,
/// white-box, its session and selected plan.
class PlanRig {
public:
    PlanRig(const anira::ModelConfig& model,
            const BundledModel& files,
            const anira::BackendId& backend,
            uint32_t block,
            const std::shared_ptr<anira::Engine>& engine = nullptr)
        : m_engine(engine), m_block(block) {
        if (files.m_hybridnn_processor) { m_processor = std::make_shared<HybridNNProcessor>(); }
        anira::Pipeline pipeline;
        if (engine != nullptr) { pipeline.add_engine(engine); }
        pipeline.add_inference(model, {backend});
        if (m_processor != nullptr) { pipeline.add_processor(m_processor); }
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_create(m_context.m_context, pipeline.native(), &m_handler, &err),
                  ANIRA_OK)
            << err.message;
        if (m_handler == nullptr) { return; }
        anira::ContractHandle contract = anira_test::file_contract(files.m_contract_json, block);
        contract.hard_execution(ANIRA_EXECUTION_INLINE);
        EXPECT_EQ(anira_handler_prepare(m_handler, contract.native(), &err), ANIRA_OK)
            << err.message;
        m_session = anira_test::session_of(m_handler);
    }
    ~PlanRig() { anira_handler_destroy(m_handler); }
    PlanRig(const PlanRig&) = delete;
    PlanRig& operator=(const PlanRig&) = delete;
    PlanRig(PlanRig&&) = delete;
    PlanRig& operator=(PlanRig&&) = delete;

    /// Prepared, inline: the session runs its inferences on the driver thread.
    bool ready() const {
        return m_session != nullptr && !m_session->m_plans.empty() &&
               m_session->on_driver_thread() &&
               anira_handler_get_execution(m_handler) == ANIRA_EXECUTION_INLINE;
    }
    SessionElement::PlanSlot& plan() const {
        return *m_session->m_plans.at(anira_handler_get_plan(m_handler));
    }
    /// The flag as the plan row reports it (the loaded model's flags) and as the plan slot keeps
    /// it for RealtimeSanitizer's scope (white-box), which agree.
    bool flagged() const {
        anira_plan_info row = ANIRA_PLAN_INFO_INIT;
        uint32_t count = 1;
        const bool reported =
            anira_plan_report_plans(anira_handler_plan_report(m_handler),
                                    sizeof(anira_plan_info),
                                    &count,
                                    &row) == ANIRA_OK &&
            count >= 1 &&
            (row.engine_flags & static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) != 0U;
        EXPECT_EQ(plan().m_realtime_safe, reported) << "the slot keeps the row's promise";
        return reported;
    }
    /// The hop of the anchored stream the prepare derived (white-box: the handler's form).
    int64_t anchor_hop() const {
        const anira::capi::Derived& derived = m_handler->m_derived;
        const std::vector<anira::capi::DerivedSpec>& side =
            derived.m_anchor_is_input ? derived.m_inputs : derived.m_outputs;
        return side.at(derived.m_anchor_index).m_hop;
    }
    /// The rule's run treats the adapter as promising (white-box): every plan's engine calls run
    /// inside RealtimeSanitizer's scope, which forced inline otherwise leaves an engine without
    /// the flag out of (Core::call_engine's exemption).
    void treat_as_promising() const {
        for (const auto& slot : m_session->m_plans) {
            if (slot != nullptr) { slot->m_realtime_safe = true; }
        }
    }

    /// `calls` process calls of the stream on a thread of their own, the driver thread, with
    /// anira_handler_reset halfway; no gtest assertion on that thread. Nothing runs, and the
    /// tally stays empty, when the block is no whole number of samples on some slot's stream.
    CallTally calls_on_a_fresh_thread(size_t calls) const {
        CallTally tally;
        StreamCall call;
        if (!call.build(m_handler->m_derived, m_block)) { return tally; }
        std::thread driver([this, calls, &call, &tally] {
            for (size_t index = 0; index < calls; ++index) {
                if (index == calls / 2) { anira_handler_reset(m_handler); }
                const anira_status status = call.process(m_handler);
                if (status == ANIRA_OK) {
                    ++tally.m_ok;
                } else if (tally.m_first_failure == ANIRA_OK) {
                    tally.m_first_failure = status;
                }
            }
        });
        driver.join();
        return tally;
    }
    /// Whether the block is a whole number of samples on every slot's stream.
    bool whole_blocks() const {
        StreamCall call;
        return call.build(m_handler->m_derived, m_block);
    }
    anira_status rt_error() const { return anira_handler_rt_error(m_handler); }

private:
    // The registrations outlive the handler (they are the test's objects).
    std::shared_ptr<anira::Engine> m_engine;
    std::shared_ptr<anira::Processor> m_processor;
    anira_test::Context m_context{0};
    anira_handler* m_handler = nullptr;
    std::shared_ptr<SessionElement> m_session;
    int64_t m_block;
};

constexpr BundledModel k_gain{.m_model_json = k_gain_model_json,
                              .m_contract_json = k_gain_contract_json,
                              .m_hop = 512};
constexpr BundledModel k_cnn{.m_model_json = k_cnn_model_json,
                             .m_contract_json = k_cnn_contract_json,
                             .m_hop = 2048};
constexpr BundledModel k_hybridnn{.m_model_json = k_hybridnn_model_json,
                                  .m_contract_json = k_hybridnn_contract_json,
                                  .m_hop = 256,
                                  .m_hybridnn_processor = true};
constexpr BundledModel k_rnn{.m_model_json = k_rnn_model_json,
                             .m_contract_json = k_rnn_contract_json,
                             .m_hop = 2048};

/// Every bundled model file (extras/models/model_files.h); a file serves the built-in engines it
/// has a row for (has_row). The ONNX dtype matrix and the quantised TFLite gain are model files
/// without a model config, not bundled models.
constexpr std::array<BundledModel, 22> k_bundled_models{{
    k_gain,
    {.m_model_json = k_stereo_gain_model_json,
     .m_contract_json = k_stereo_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_stateful_accumulator_model_json,
     .m_contract_json = k_stateful_accumulator_contract_json,
     .m_hop = 64},
    {.m_model_json = k_stateful_accumulator_negated_model_json,
     .m_contract_json = k_stateful_accumulator_contract_json,
     .m_hop = 64},
    {.m_model_json = k_stateful_accumulator_mono_model_json,
     .m_contract_json = k_stateful_accumulator_contract_json,
     .m_hop = 64},
    {.m_model_json = k_typed_gain_int16_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_typed_gain_int8_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_typed_gain_float16_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_typed_gain_int16_unplanned_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_typed_gain_int8_unplanned_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_typed_gain_float16_unplanned_model_json,
     .m_contract_json = k_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_variant_gain_half_model_json,
     .m_contract_json = k_variant_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_variant_gain_double_model_json,
     .m_contract_json = k_variant_gain_contract_json,
     .m_hop = 512},
    {.m_model_json = k_variant_gain_invert_model_json,
     .m_contract_json = k_variant_gain_contract_json,
     .m_hop = 512},
    k_cnn,
    {.m_model_json = k_medium_cnn_model_json,
     .m_contract_json = k_medium_cnn_contract_json,
     .m_hop = 2048},
    {.m_model_json = k_small_cnn_model_json,
     .m_contract_json = k_small_cnn_contract_json,
     .m_hop = 2048},
    k_hybridnn,
    k_rnn,
    {.m_model_json = k_rave_funk_drum_model_json,
     .m_contract_json = k_rave_funk_drum_contract_json,
     .m_hop = 2048},
    {.m_model_json = k_rave_funk_drum_encoder_model_json,
     .m_contract_json = k_rave_funk_drum_encoder_contract_json,
     .m_hop = 2048},
    {.m_model_json = k_rave_funk_drum_decoder_model_json,  // anchored on its audio output
     .m_contract_json = k_rave_funk_drum_decoder_contract_json,
     .m_hop = 2048},
}};

/// Whether the model file has an entry for `engine`.
bool has_row(const anira::ModelConfig& model, anira_engine engine) {
    for (uint32_t index = 0; index < model.model_count(); ++index) {
        if (model.model_engine(index).kind == engine) { return true; }
    }
    return false;
}

/// The inferences of a promising engine per bundled model and host block: the rule of the flag.
constexpr int64_t k_promised_inferences = 10000;

/// The rule of the flag on one model and backend: at host blocks of a quarter, one and four hops
/// of the model's anchored stream (a call running a chunk every fourth call, one per call, four
/// per call), an inline handler on the backend whose plan carries the flag runs
/// k_promised_inferences inferences, its stream reset halfway, every call ANIRA_OK and nothing in
/// rt_error. A quarter hop is skipped where it is no whole number of samples on some slot's stream
/// (RAVE's latent frames).
void expect_promised_calls_clean(const anira::ModelConfig& model,
                                 const BundledModel& files,
                                 const anira::BackendId& backend,
                                 const std::shared_ptr<anira::Engine>& engine = nullptr) {
    for (const int64_t block : {files.m_hop / 4, files.m_hop, files.m_hop * 4}) {
        SCOPED_TRACE(block);
        const PlanRig rig(model, files, backend, static_cast<uint32_t>(block), engine);
        ASSERT_TRUE(rig.ready());
        ASSERT_EQ(rig.anchor_hop(), files.m_hop) << "the model file's window moved";
        ASSERT_TRUE(rig.flagged());
        if (!rig.whole_blocks()) { continue; }
        const auto calls = static_cast<size_t>(k_promised_inferences * files.m_hop / block);
        const CallTally tally = rig.calls_on_a_fresh_thread(calls);
        EXPECT_EQ(tally.m_ok, calls) << "first failure: " << tally.m_first_failure;
        EXPECT_EQ(rig.rt_error(), ANIRA_OK);
    }
}

/// An inline handler on the bundled gain model, on a built-in engine's CPU path, at host blocks
/// of one hop.
std::unique_ptr<PlanRig> gain_rig(anira_engine engine) {
    return std::make_unique<PlanRig>(anira::ModelConfig::from_file(k_gain.m_model_json),
                                     k_gain,
                                     anira_test::cpu_backend(engine),
                                     static_cast<uint32_t>(k_gain.m_hop));
}

/// A registered engine anira ships that carries ANIRA_ENGINE_FLAG_REALTIME_SAFE, with the
/// bundled model files it runs on as their source-less row.
struct ShippedEngine {
    std::shared_ptr<anira::Engine> m_engine;
    std::vector<BundledModel> m_models;
};

std::vector<ShippedEngine> shipped_engines() {
    return {
        // The examples' bypass of the bundled audio models (extras/models/BypassEngine.h).
        {.m_engine = std::make_shared<BypassEngine>(), .m_models = {k_cnn, k_hybridnn, k_rnn}},
        // The advanced benchmark's baseline (ClearEngine.h) on the model it runs beside.
        {.m_engine = std::make_shared<ClearEngine>(), .m_models = {k_hybridnn}},
        // The 2.x pass-through a CUSTOM row of the compatibility layer runs.
        {.m_engine = std::make_shared<anira::v2::PassthroughEngine>(), .m_models = {k_gain}},
    };
}

}  // namespace

// The flag of a built-in engine on the CPU path (engine::builtin_flags, what ANIRA_EXECUTION_AUTO
// reads before it builds), of its loaded model and the engine_flags of its plan row, is the
// measured verdict: set exactly for the engines of k_promising_built_in_engines, on every engine of
// this build.
TEST(EngineRealtime, ABuiltInEngineCarriesTheFlagItEarned) {
    for (const anira_engine engine : built_in_engines()) {
        SCOPED_TRACE(engine_word(engine));
        EXPECT_EQ((anira::engine::builtin_flags(engine, ANIRA_PROVIDER_CPU) &
                   static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) != 0U,
                  promises(engine));
        const std::unique_ptr<PlanRig> rig = gain_rig(engine);
        ASSERT_TRUE(rig->ready());
        ASSERT_EQ(rig->plan().m_engine, engine);
        EXPECT_EQ(rig->flagged(), promises(engine));
    }
}

// A built-in engine with the flag runs 10 000 inferences of each bundled model it has a row in
// inline, at host blocks of a quarter, one and four hops, across a reset: clean under
// RealtimeSanitizer, every call ANIRA_OK.
TEST(EngineRealtime, APromisingBuiltInEngineRunsItsCallsClean) {
    size_t engines = 0;
    for (const anira_engine engine : built_in_engines()) {
        if (!promises(engine)) { continue; }
        ++engines;
        SCOPED_TRACE(engine_word(engine));
        for (const BundledModel& files : k_bundled_models) {
            const anira::ModelConfig model = anira::ModelConfig::from_file(files.m_model_json);
            if (!has_row(model, engine)) { continue; }
            SCOPED_TRACE(files.m_model_json);
            expect_promised_calls_clean(model, files, anira_test::cpu_backend(engine));
        }
    }
    if (engines == 0) { GTEST_SKIP() << "no built-in engine of this build promises real-time"; }
}

// The registered engines anira ships with the flag (the bypass of the examples, the benchmark's
// baseline, the 2.x pass-through) run 10 000 inferences of each bundled model they serve inline,
// at host blocks of a quarter, one and four hops, across a reset (the stateful LSTM's engine
// resets): the descriptor adapter's call, the C++ trampoline and the engine's body, clean under
// RealtimeSanitizer, every call ANIRA_OK. They are also the control of the death test below: the
// inline path around an engine's call runs clean on the gain model.
TEST(EngineRealtime, TheShippedRegisteredEnginesRunTheirCallsClean) {
    for (const ShippedEngine& shipped : shipped_engines()) {
        SCOPED_TRACE(shipped.m_engine->id());
        const anira::BackendId backend{.struct_size = sizeof(anira_backend_id),
                                       .engine = ANIRA_ENGINE_CUSTOM,
                                       .provider = ANIRA_PROVIDER_CPU,
                                       .engine_id = shipped.m_engine->id().c_str()};
        for (const BundledModel& files : shipped.m_models) {
            SCOPED_TRACE(files.m_model_json);
            anira::ModelConfig model = anira::ModelConfig::from_file(files.m_model_json);
            model.add_model(shipped.m_engine->id());
            expect_promised_calls_clean(model, files, backend, shipped.m_engine);
        }
    }
}

#ifdef ANIRA_WITH_RTSAN
// A built-in engine without the flag is one RealtimeSanitizer reports: its first inline calls on
// the bundled gain model, on a thread that never ran the engine, with the engine treated as
// promising (inside the scope), abort with the sanitizer's report. A runtime of another version
// that runs them clean fails this case: the engine's verdict is then due again (the rule of the
// flag, docs/sphinx/custom_engines.rst).
TEST(EngineRealtimeDeathTest, AnUnflaggedBuiltInEngineIsReportedInItsFirstCalls) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    size_t engines = 0;
    for (const anira_engine engine : built_in_engines()) {
        if (promises(engine)) { continue; }
        ++engines;
        SCOPED_TRACE(engine_word(engine));
        const std::unique_ptr<PlanRig> rig = gain_rig(engine);
        ASSERT_TRUE(rig->ready());
        rig->treat_as_promising();
        EXPECT_DEATH(static_cast<void>(rig->calls_on_a_fresh_thread(4)), "RealtimeSanitizer");
    }
    if (engines == 0) { GTEST_SKIP() << "every built-in engine of this build promises real-time"; }
}
#endif
