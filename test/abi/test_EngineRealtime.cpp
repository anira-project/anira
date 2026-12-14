// The real-time promise of the engines anira ships (ANIRA_ENGINE_FLAG_REALTIME_SAFE), measured.
// A handler is prepared from a bundled model file on one engine, and its selected plan runs the
// inferences an inference thread runs (InferenceThread::do_inference without the clock: the
// declared State fed in, the plan's prepared handle over the descriptors of one chunk of the
// session's pool after the other, the State captured, the reset boundary of a stateful session),
// from a thread that never ran the engine before, inside a nonblocking function. Under
// RealtimeSanitizer (the desktop-tests-rtsan tree) an allocation, a lock or an intercepted system
// call inside that extent aborts the process: an engine that carries the flag runs 10 000 calls
// of each bundled model it serves clean, at host blocks of a quarter, one and four hops and across
// a reset; a built-in engine without it is reported in its first calls, which pins the verdict
// until a runtime of another version changes it. Elsewhere the same calls run and are counted.

#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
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
#include "engines/Adapter.h"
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
/// (docs/sphinx/custom_engines.rst, "Which engines promise real-time safety").
constexpr std::array<anira_engine, 0> k_promising_built_in_engines{};

bool promises(anira_engine engine) {
    return std::ranges::find(k_promising_built_in_engines, engine) !=
           k_promising_built_in_engines.end();
}

/// The inferences of one run of the test's driver thread: how many returned ANIRA_OK, and the
/// status of the first that did not.
struct CallTally {
    size_t m_ok = 0;
    anira_status m_first_failure = ANIRA_OK;
};

#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfunction-effects"
#endif
/// `count` inferences of the plan as an inference thread runs them (InferenceThread::do_inference
/// and inference, without the clock): one chunk of the session's pool after the other, in the
/// pool's order; the processor runner's before_inference (the declared State fed into the
/// chunk), the plan's prepared handle over the context of the chunk's descriptors, and
/// after_inference (the State captured); for a stateful session the engine's reset boundary at
/// the first call (a stream's start) and halfway (a reset). Inside a nonblocking function: under
/// RealtimeSanitizer an allocation, a lock or an intercepted system call aborts. No gtest
/// assertion in here: a failing one allocates.
// TODO(#261, #266): run the one inference body (#261) and the inline call (#266) here instead.
CallTally drive_engine_calls(SessionElement& session,
                             SessionElement::PlanSlot& slot,
                             size_t count) noexcept ANIRA_NONBLOCKING {
    const std::vector<std::shared_ptr<SessionElement::ThreadSafeStruct>>& pool =
        session.m_struct_pool;
    const bool stateful = session.exclusive();
    CallTally tally;
    for (size_t call = 0; call < count; ++call) {
        SessionElement::ThreadSafeStruct& chunk = *pool[call % pool.size()];
        anira_status status = session.m_processor.before_inference(chunk);
        if (status == ANIRA_OK) {
            anira_engine_ctx ctx{};
            ctx.instance = 0;
            ctx.entry = chunk.m_entry;
            ctx.num_inputs = static_cast<uint32_t>(chunk.m_input_tensors.size());
            ctx.num_outputs = static_cast<uint32_t>(chunk.m_output_tensors.size());
            ctx.ticket = ANIRA_TICKET_INVALID;
            ctx.flags = 0;
            ctx.inputs = chunk.m_input_tensors.data();
            ctx.outputs = chunk.m_output_tensors.data();
            const bool reset_first = stateful && (call == 0 || call == count / 2);
            status = slot.m_prepared->run(ctx, reset_first);
        }
        if (status == ANIRA_OK) { status = session.m_processor.after_inference(chunk); }
        if (status == ANIRA_OK) {
            ++tally.m_ok;
        } else if (tally.m_first_failure == ANIRA_OK) {
            tally.m_first_failure = status;
        }
    }
    return tally;
}
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic pop
#endif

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

/// A handler prepared from a bundled model file on one backend (a built-in engine on its CPU
/// path, or a registered engine by its id) at fixed host blocks of `block` samples, and,
/// white-box, its session and selected plan. The context has one inference thread, which never
/// runs a chunk: the test submits nothing.
class PlanRig {
public:
    PlanRig(const anira::ModelConfig& model,
            const BundledModel& files,
            const anira::BackendId& backend,
            uint32_t block,
            const std::shared_ptr<anira::Engine>& engine = nullptr)
        : m_engine(engine) {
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
        EXPECT_EQ(
            anira_handler_prepare(m_handler,
                                  anira_test::file_contract(files.m_contract_json, block).native(),
                                  &err),
            ANIRA_OK)
            << err.message;
        m_session = anira_test::session_of(m_handler);
    }
    ~PlanRig() { anira_handler_destroy(m_handler); }
    PlanRig(const PlanRig&) = delete;
    PlanRig& operator=(const PlanRig&) = delete;
    PlanRig(PlanRig&&) = delete;
    PlanRig& operator=(PlanRig&&) = delete;

    bool ready() const { return m_session != nullptr && !m_session->m_plans.empty(); }
    SessionElement::PlanSlot& plan() const {
        return *m_session->m_plans.at(anira_handler_get_plan(m_handler));
    }
    bool flagged() const {
        return (plan().m_loaded->flags() &
                static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)) != 0U;
    }
    /// The hop of the anchored stream the prepare derived (white-box: the handler's form).
    int64_t anchor_hop() const {
        const anira::capi::Derived& derived = m_handler->m_derived;
        const std::vector<anira::capi::DerivedSpec>& side =
            derived.m_anchor_is_input ? derived.m_inputs : derived.m_outputs;
        return side.at(derived.m_anchor_index).m_hop;
    }

    /// `count` inferences on a thread of their own (drive_engine_calls).
    CallTally calls_on_a_fresh_thread(size_t count) const {
        CallTally tally;
        std::thread driver(
            [this, count, &tally] { tally = drive_engine_calls(*m_session, plan(), count); });
        driver.join();
        return tally;
    }

private:
    // The registrations outlive the handler (they are the test's objects).
    std::shared_ptr<anira::Engine> m_engine;
    std::shared_ptr<anira::Processor> m_processor;
    anira_test::Context m_context{1};
    anira_handler* m_handler = nullptr;
    std::shared_ptr<SessionElement> m_session;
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

/// The calls of a promising engine per bundled model and host block: the rule of the flag.
constexpr size_t k_promised_calls = 10000;

/// The rule of the flag on one model and backend: at host blocks of a quarter, one and four hops
/// of the model's anchored stream, a handler on the backend whose plan carries the flag runs
/// k_promised_calls inferences inside the nonblocking extent, every one ANIRA_OK.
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
        const CallTally tally = rig.calls_on_a_fresh_thread(k_promised_calls);
        EXPECT_EQ(tally.m_ok, k_promised_calls) << "first failure: " << tally.m_first_failure;
    }
}

/// A handler on the bundled gain model, on a built-in engine's CPU path, at host blocks of one
/// hop.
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

// The flag of a built-in engine's loaded model is the measured verdict: set exactly for the
// engines of k_promising_built_in_engines, on every engine of this build.
TEST(EngineRealtime, ABuiltInEngineCarriesTheFlagItEarned) {
    for (const anira_engine engine : built_in_engines()) {
        SCOPED_TRACE(engine_word(engine));
        const std::unique_ptr<PlanRig> rig = gain_rig(engine);
        ASSERT_TRUE(rig->ready());
        ASSERT_EQ(rig->plan().m_engine, engine);
        EXPECT_EQ(rig->flagged(), promises(engine));
    }
}

// A built-in engine with the flag runs 10 000 calls of each bundled model it has a row in, at
// host blocks of a quarter, one and four hops, across a reset where the model is stateful, inside
// the nonblocking extent: clean under RealtimeSanitizer, every call ANIRA_OK.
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
// baseline, the 2.x pass-through) run 10 000 calls of each bundled model they serve at host
// blocks of a quarter, one and four hops, across a reset where the model is stateful (the
// stateful LSTM), inside the nonblocking extent: the descriptor adapter's call, the C++
// trampoline and the engine's body, clean under RealtimeSanitizer, every call ANIRA_OK.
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
// A built-in engine without the flag is one RealtimeSanitizer reports: its first calls on the
// bundled gain model, on a thread that never ran the engine, abort with the sanitizer's report.
// A runtime of another version that runs them clean fails this case: the engine's verdict is
// then due again (the rule of the flag, docs/sphinx/custom_engines.rst).
TEST(EngineRealtimeDeathTest, AnUnflaggedBuiltInEngineIsReportedInItsFirstCalls) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    size_t engines = 0;
    for (const anira_engine engine : built_in_engines()) {
        if (promises(engine)) { continue; }
        ++engines;
        SCOPED_TRACE(engine_word(engine));
        const std::unique_ptr<PlanRig> rig = gain_rig(engine);
        ASSERT_TRUE(rig->ready());
        EXPECT_DEATH(static_cast<void>(rig->calls_on_a_fresh_thread(4)), "RealtimeSanitizer");
    }
    if (engines == 0) { GTEST_SKIP() << "every built-in engine of this build promises real-time"; }
}
#endif
