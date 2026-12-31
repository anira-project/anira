// The variants of a handler's inference stage, changed at run time: anira_handler_add_variant
// builds and measures the plans of one more model of the stage's form beside the playing stream
// and appends them to the plan table, and anira_handler_remove_variant takes a variant's plans
// out and frees its models (src/capi/control.cpp, "the variants of a handler"). What the suite
// pins:
//
//   the add             the stream stays ordered and complete while a variant is added; the new
//                       plans carry figures; a switch to the new variant runs it from the next
//                       chunk on; a report pointer taken before the add stays readable with the
//                       rows it had, and anira_handler_plan_report answers the new one; the
//                       latency, the entry count and the selection do not move;
//   beside the stream   the warm-up of an add runs in a session of its own: no job of it goes
//                       through the playing session, no phase of the processor runs for it, and
//                       the declared state of a playing exclusive handler is what it is on a twin
//                       that never adds;
//   a failed add        a form difference, a model that does not load, a plan whose alignment the
//                       playing stream's chunks lack: the report, the counts, the latency, the
//                       entry count and rt_error are as before, and every load has its unload;
//   the instances       an added variant declares the max_instances of a shared handler's
//                       variants, compared as declared, and any value on an exclusive handler;
//   an unprepared one   the variant joins the pipeline copy, and the next prepare builds it;
//   the warnings        an internal latency other than the reported one, and a plan slower than
//                       the budget the stream is sized for, are one Warning each;
//   the hook times      an added plan's figure is its own pass, the engine alone, plus what the
//                       processor's two inference hooks took at the last prepare, marked as an
//                       estimate; the model's figure in the core stays the engine's; a figure
//                       measured with the hooks is reused unestimated; nothing is estimated
//                       where no ready row has hook times, and a removed row gives none;
//   the control lock    a control entry called from an engine's prepare, of a plain prepare
//                       and of a live add, is ANIRA_ERROR_INVALID_STATE; the two Static entries
//                       work from either (they are legal on any thread, beside the stream too);
//   the removal         its refusals (an unknown or removed variant, the last one, the selected
//                       plan's); the rows of a removed variant stay at their indices, marked,
//                       no lookup finds them and no entry selects them; the engine's unprepare
//                       and unload run once, and a model another handler or another variant
//                       still runs stays loaded; a chunk in flight on the variant is delivered,
//                       and the call waits for it and for a _wait twin inside its wait; a
//                       driver thread that never calls again holds nothing back; a selection
//                       that races a removal ends on a ready plan; a prepare behind removals
//                       keeps the variant indices and numbers the plans anew, and an add
//                       behind one gets a new index;
//   the loop            add, select, remove, fifty times beside a free-running stream;
//   beside inline       the same beside a stream that runs its inferences on the driver thread
//                       (ANIRA_EXECUTION_INLINE): an add needs no inference thread (its pass runs
//                       on the calling thread, on an executor of the plan's own, over a load
//                       without shared slots), keeps the handler's execution in its rows with
//                       the hooks' estimate, and, where auto chose inline, names in one record
//                       every plan auto would not have chosen (none under a forced inline);
//                       selections apply from the next block; a removal waits for the one call
//                       that runs; a stateful stream's state is left alone through a live call;
//                       a control entry from inside a call is refused; the stream never misses;
//   real models         the bundled variant gain models on every built-in engine of the build:
//                       one joins a playing handler, is switched to, and the first one leaves.
//
// Engine-free but for the last case: every plan runs on one registered engine whose loaded model
// is a gain, the factor the number its entry's path spells, so a block of the stream says which
// variant ran it. The driver thread is anira_test::BackgroundDriver, which feeds a ramp and
// checks every block against the delayed input times one factor.

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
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
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <ratio>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../../extras/models/model_files.h"
#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "engines/Adapter.h"  // IWYU pragma: keep (the complete engine::Loaded)
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::SessionElement;
using anira_test::BackgroundDriver;
using anira_test::RecordCollector;

constexpr size_t k_hop = 64;       // the window of the stream, and the contract's block
constexpr double k_rate = 6400.0;  // a hop lasts 10 ms, the explicit budget below is 1 ms
constexpr double k_budget_ms = 1.0;
constexpr uint32_t k_warmup = 2;  // the inferences of a plan's pass (ANIRA_WARMUP_FIXED)
constexpr const char* k_engine = "org.example.variant_set";
/// A second engine id, which no pipeline of the suite adds: an entry no build can run.
constexpr const char* k_absent_engine = "org.example.variant_set_absent";
/// A second engine of every pipeline of the suite, which only the entries that name it run on.
constexpr const char* k_second_engine = "org.example.variant_set_second";
constexpr const char* k_fail_path = "fail";
/// The factors of the suite are whole numbers below this.
constexpr size_t k_max_factor = 128;

// ---- the engine ------------------------------------------------------------------------------

/// A registered C engine whose loaded model is a gain: output 0 is input 0 times a factor, the
/// number the entry's path spells ("2" is 2), read at load through the load record's variant.
/// The path k_fail_path does not load (ANIRA_ERROR_MODEL_LOAD). Every slot of the lifecycle is
/// filled and counted, and a call is counted under its model's factor, so a test reads which
/// loaded model ran how often. A closed gate of a factor holds the calls of that model inside
/// process (m_held counts them); a sleep of a factor makes that model slow, at least as slow as
/// the sleep (it may end much later: a timer's period, a loaded machine), and a busy wait of a
/// factor makes it as slow as the wait on the steady clock, ending as soon as the clock
/// passes.
///
/// m_stateful: the model has one declared State pair (input slot 1 fed from output slot 1). An
/// inference adds the model's factor to the state it reads, writes the sum as the new state and
/// multiplies the stream by it, so the factor of a block is the state after its inference.
/// m_reads_static: input slot 1 is a Static tensor, whose first element every call notes.
struct SetEngine {
    struct Loaded {
        float m_factor = 1.0F;
    };
    struct Prepared {
        float m_factor = 1.0F;
    };

    bool m_stateful = false;
    bool m_reads_static = false;
    std::atomic<int> m_loads{0};
    std::atomic<int> m_unloads{0};
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_unprepares{0};
    /// The shared call slots the last load's record carried (anira_engine_load_info.instances).
    std::atomic<uint32_t> m_load_instances{0};
    std::array<std::atomic<int>, k_max_factor> m_calls{};
    /// The thread that made the engine (the test's own), and per factor the calls made on it.
    std::thread::id m_home = std::this_thread::get_id();
    std::array<std::atomic<int>, k_max_factor> m_home_calls{};
    /// The resets of an exclusive handler's engine, under the factor of the plan that was reset.
    std::array<std::atomic<int>, k_max_factor> m_resets{};
    std::array<std::atomic<bool>, k_max_factor> m_closed{};
    std::array<std::atomic<int>, k_max_factor> m_held{};
    std::array<std::atomic<int>, k_max_factor> m_sleep_us{};
    std::array<std::atomic<int>, k_max_factor> m_busy_us{};
    /// Per factor: every inference of that model fails (ANIRA_ERROR_ENGINE).
    std::array<std::atomic<bool>, k_max_factor> m_failing{};
    /// The record of the prepare that ran last: its flags (ANIRA_PREPARE_OWN_EXECUTOR among
    /// them), its entry count, the rows of its report.
    std::atomic<uint32_t> m_prepare_flags{0};
    std::atomic<uint32_t> m_prepare_entries{0};
    std::atomic<uint32_t> m_prepare_rows{0};
    std::atomic<float> m_static_seen{0.0F};
    /// What a prepare runs with its record, on the thread of the control entry, when set.
    std::function<void(const anira_prepare_info&)> m_on_prepare;
    /// What an unprepare runs, on the thread of the control entry, when set.
    std::function<void()> m_on_unprepare;
    /// What every process runs first, on the thread that runs it, when set. Set while no call
    /// runs.
    std::function<void()> m_on_process;

    static size_t index_of(float factor) {
        return std::min(static_cast<size_t>(factor), k_max_factor - 1);
    }
    int calls_of(float factor) const { return m_calls.at(index_of(factor)).load(); }
    int home_calls_of(float factor) const { return m_home_calls.at(index_of(factor)).load(); }
    int resets_of(float factor) const { return m_resets.at(index_of(factor)).load(); }
    int held_of(float factor) const { return m_held.at(index_of(factor)).load(); }
    void close(float factor) { m_closed.at(index_of(factor)).store(true); }
    void open(float factor) { m_closed.at(index_of(factor)).store(false); }
    void open_all() {
        for (std::atomic<bool>& closed : m_closed) { closed.store(false); }
    }
};

anira_status ANIRA_CALL set_load(const anira_engine_load_info* info,
                                 void* user_data,
                                 void** out_loaded) {
    auto* engine = static_cast<SetEngine*>(user_data);
    const char* path = anira_model_config_model_path(info->model, info->row);
    if (path == nullptr) { return ANIRA_ERROR_CONFIG; }
    if (std::string_view(path) == k_fail_path) { return ANIRA_ERROR_MODEL_LOAD; }
    auto loaded = std::make_unique<SetEngine::Loaded>();
    loaded->m_factor = static_cast<float>(std::atof(path));
    engine->m_load_instances.store(info->instances);
    engine->m_loads.fetch_add(1);
    *out_loaded = loaded.release();
    return ANIRA_OK;
}

void ANIRA_CALL set_unload(void* loaded, void* user_data) {
    static_cast<SetEngine*>(user_data)->m_unloads.fetch_add(1);
    delete static_cast<SetEngine::Loaded*>(loaded);
}

anira_status ANIRA_CALL set_prepare(const anira_prepare_info* info,
                                    void* loaded,
                                    void* user_data,
                                    void** out_prepared) {
    auto* engine = static_cast<SetEngine*>(user_data);
    if (loaded == nullptr) { return ANIRA_ERROR_INTERNAL; }
    engine->m_prepare_flags.store(info->flags);
    engine->m_prepare_entries.store(info->num_entries);
    engine->m_prepare_rows.store(anira_plan_report_num_plans(info->report));
    if (engine->m_on_prepare) { engine->m_on_prepare(*info); }
    auto prepared = std::make_unique<SetEngine::Prepared>();
    prepared->m_factor = static_cast<const SetEngine::Loaded*>(loaded)->m_factor;
    engine->m_prepares.fetch_add(1);
    *out_prepared = prepared.release();
    return ANIRA_OK;
}

void ANIRA_CALL set_unprepare(void* prepared, void* user_data) {
    auto* engine = static_cast<SetEngine*>(user_data);
    if (engine->m_on_unprepare) { engine->m_on_unprepare(); }
    engine->m_unprepares.fetch_add(1);
    delete static_cast<SetEngine::Prepared*>(prepared);
}

void ANIRA_CALL set_reset(const anira_engine_ctx* /*ctx*/, void* prepared, void* user_data) {
    auto* engine = static_cast<SetEngine*>(user_data);
    const auto* own = static_cast<const SetEngine::Prepared*>(prepared);
    if (own != nullptr) { engine->m_resets.at(SetEngine::index_of(own->m_factor)).fetch_add(1); }
}

anira_status ANIRA_CALL set_process(const anira_engine_ctx* ctx, void* prepared, void* user_data) {
    auto* engine = static_cast<SetEngine*>(user_data);
    const auto* own = static_cast<const SetEngine::Prepared*>(prepared);
    if (own == nullptr) { return ANIRA_ERROR_INTERNAL; }
    if (engine->m_on_process) { engine->m_on_process(); }
    const size_t index = SetEngine::index_of(own->m_factor);
    engine->m_held.at(index).fetch_add(1);
    while (engine->m_closed.at(index).load()) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    engine->m_held.at(index).fetch_sub(1);
    if (const int sleep_us = engine->m_sleep_us.at(index).load(); sleep_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
    }
    if (const int busy_us = engine->m_busy_us.at(index).load(); busy_us > 0) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::microseconds(busy_us);
        while (std::chrono::steady_clock::now() < until) {
            // The clock alone: no sleep, no yield, so the call ends when the clock passes.
        }
    }
    if (engine->m_failing.at(index).load()) { return ANIRA_ERROR_ENGINE; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    float gain = own->m_factor;
    if (engine->m_stateful) {
        if (ctx->num_inputs < 2 || ctx->num_outputs < 2) { return ANIRA_ERROR_INTERNAL; }
        const float* state_in = anira_tensor_data_f32(&ctx->inputs[1]);
        float* state_out = anira_tensor_data_f32(&ctx->outputs[1]);
        if (state_in == nullptr || state_out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        gain = state_in[0] + own->m_factor;
        state_out[0] = gain;
    } else if (engine->m_reads_static && ctx->num_inputs > 1) {
        if (const float* value = anira_tensor_data_f32(&ctx->inputs[1])) {
            engine->m_static_seen.store(value[0]);
        }
    }
    for (size_t i = 0; i < anira_test::elements_of(ctx->outputs[0]); ++i) { out[i] = in[i] * gain; }
    engine->m_calls.at(index).fetch_add(1);
    if (std::this_thread::get_id() == engine->m_home) {
        engine->m_home_calls.at(index).fetch_add(1);
    }
    return ANIRA_OK;
}

// ---- the models ------------------------------------------------------------------------------

/// A mono stream of `hop` samples per inference on either side ("in", "out") over one entry of
/// `engine` whose path spells the model's factor.
anira::ModelConfig gain_model(const char* factor,
                              int64_t hop = static_cast<int64_t>(k_hop),
                              const char* engine = k_engine) {
    anira::ModelConfig model;
    model.add_model_path(engine, factor);
    model.input(anira_test::stream_tensor("in", 1, hop, hop));
    model.output(anira_test::stream_tensor("out", 1, hop, hop));
    model.max_instances(2);
    return model;
}

/// gain_model() with one declared State pair ("state_in" fed from "state_out"), which makes
/// the handler exclusive: the model of an engine with m_stateful.
anira::ModelConfig state_model(const char* factor) {
    const auto state = [](std::string_view name) {
        anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
        spec.axis(0, ANIRA_AXIS_ANY, 4);
        return spec;
    };
    const auto hop = static_cast<int64_t>(k_hop);
    anira::ModelConfig model;
    model.add_model_path(k_engine, factor);
    model.input(anira_test::stream_tensor("in", 1, hop, hop));
    model.input(state("state_in").state_source("state_out"));
    model.output(anira_test::stream_tensor("out", 1, hop, hop));
    model.output(state("state_out"));
    return model;
}

/// gain_model() with a Static tensor of one element on either side ("gain", "peak"): the model
/// the two Static entries have a slot in.
anira::ModelConfig static_model(const char* factor) {
    anira::ModelConfig model = gain_model(factor);
    model.input(anira_test::static_tensor("gain", {1}));
    model.output(anira_test::static_tensor("peak", {1}));
    return model;
}

/// An explicit budget of k_budget_ms and a pass of `warmup` inferences per plan (0: no pass, the
/// rows stay unmeasured), at the sample rate `rate` (k_rate: a hop of 10 ms).
anira::ContractHandle set_contract(uint32_t warmup = k_warmup, double rate = k_rate) {
    return anira_test::explicit_contract(static_cast<uint32_t>(k_hop),
                                         rate,
                                         ANIRA_MISS_ZEROS,
                                         0.0,
                                         k_budget_ms,
                                         warmup);
}

/// set_contract() under inline execution (ANIRA_EXECUTION_INLINE), the driver ratio left to the
/// execution (0.5): the handler's inferences run on the driver thread, and the pass of a prepare
/// or an add on the thread that calls it.
anira::ContractHandle inline_contract(uint32_t warmup = k_warmup) {
    anira::ContractHandle contract = set_contract(warmup);
    contract.hard_execution(ANIRA_EXECUTION_INLINE);
    contract.hard_driver_ratio(ANIRA_DRIVER_RATIO_AUTO);
    return contract;
}

/// Waits until `done` answers true; false after anira_test::k_wait_s.
template <typename Predicate>
bool wait_for(Predicate done) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// The held calls of a case (a closed gate of `engine`, or a read lease the case holds itself)
/// and the control call it runs beside them on a thread of its own: when the case ends, an
/// assertion's early return included, every gate opens and that thread is joined. A failed wait
/// then reports a failure, where a driver thread joined on a call still held, or a handler
/// destroyed under one, would hang the binary and a joinable std::thread would abort it. Declared
/// after the rig, the driver thread and what the control call writes, so it ends before them.
class HeldCallScope {
public:
    explicit HeldCallScope(SetEngine& engine) : m_engine(&engine) {}
    ~HeldCallScope() {
        m_engine->open_all();
        if (m_control.joinable()) { m_control.join(); }
    }
    HeldCallScope(const HeldCallScope&) = delete;
    HeldCallScope& operator=(const HeldCallScope&) = delete;
    HeldCallScope(HeldCallScope&&) = delete;
    HeldCallScope& operator=(HeldCallScope&&) = delete;

    /// Runs `call` on the case's control thread.
    void run_control(const std::function<void()>& call) { m_control = std::thread(call); }
    /// Waits until the control thread's call has returned.
    void join_control() { m_control.join(); }

private:
    SetEngine* m_engine;
    std::thread m_control;
};

// ---- the rig ---------------------------------------------------------------------------------

/// What a rig is made of beyond the defaults: the inference threads of its context (0: none,
/// which an inline handler streams, warms up and adds variants without), and the descriptor
/// flags of the engine under k_engine (the one under k_second_engine has none).
struct RigOptions {
    uint32_t m_threads = 2;
    uint32_t m_engine_flags = 0;
};

/// A context, a pipeline with the engine and an inference stage over `variants` under the
/// default candidate set (or `candidates`), an optional processor, and the handler over it.
class SetRig {
public:
    explicit SetRig(const std::vector<const anira::ModelConfig*>& variants,
                    const anira_processor_desc* processor = nullptr,
                    anira_log_level level = ANIRA_LOG_ERROR,
                    const std::vector<anira_backend_id>& candidates = {},
                    const RigOptions& options = {})
        : m_context(options.m_threads, ANIRA_WAIT_SPIN_BACKOFF, level) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        add_engine(m_engine, k_engine, options.m_engine_flags);
        add_engine(m_second, k_second_engine, 0);
        std::vector<const anira_model_config*> natives;
        natives.reserve(variants.size());
        for (const anira::ModelConfig* variant : variants) { natives.push_back(variant->native()); }
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               natives.data(),
                                               static_cast<uint32_t>(natives.size()),
                                               candidates.empty() ? nullptr : candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &err),
                  ANIRA_OK)
            << err.message;
        if (processor != nullptr) {
            EXPECT_EQ(anira_pipeline_add_processor(m_pipeline, processor, &err), ANIRA_OK)
                << err.message;
        }
        EXPECT_EQ(anira_handler_create(m_context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
    }
    ~SetRig() {
        m_engine.open_all();
        m_second.open_all();
        anira_handler_destroy(m_second_handler);
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    SetRig(const SetRig&) = delete;
    SetRig& operator=(const SetRig&) = delete;
    SetRig(SetRig&&) = delete;
    SetRig& operator=(SetRig&&) = delete;

    anira_handler* h() const { return m_handler; }
    anira_context* context() const { return m_context.m_context; }

    anira_status prepare(const anira::ContractHandle& contract) {
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status = anira_handler_prepare(m_handler, contract.native(), &err);
        m_message = err.message;
        return status;
    }

    /// anira_handler_add_variant: the status, the index through `variant`, the message kept.
    anira_status add(const anira::ModelConfig& model, uint32_t* variant) {
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status =
            anira_handler_add_variant(m_handler, model.native(), variant, &err);
        m_message = err.message;
        return status;
    }

    /// anira_handler_remove_variant: the status, the message kept.
    anira_status remove(uint32_t variant) {
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status = anira_handler_remove_variant(m_handler, variant, &err);
        m_message = err.message;
        return status;
    }

    /// A second handler over the same pipeline, and so over the same engine objects: a model
    /// both handlers run is one loaded model of the pool. The rig owns it.
    anira_handler* second_handler() {
        if (m_second_handler == nullptr) {
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(
                anira_handler_create(m_context.m_context, m_pipeline, &m_second_handler, &err),
                ANIRA_OK)
                << err.message;
        }
        return m_second_handler;
    }

    SetEngine m_engine;  ///< before the handler, which dies first
    SetEngine m_second;  ///< the engine under k_second_engine
    std::string m_message;

private:
    /// An engine object over `engine` under `id` with the descriptor `flags`, added to the
    /// pipeline, which holds it.
    void add_engine(SetEngine& engine, const char* id, uint32_t flags) const {
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.user_data = &engine;
        desc.flags = flags;
        desc.load = set_load;
        desc.unload = set_unload;
        desc.prepare = set_prepare;
        desc.unprepare = set_unprepare;
        desc.reset = set_reset;
        desc.process = set_process;
        anira_custom_engine* object = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_custom_engine_create(id, &desc, &object, &err), ANIRA_OK) << err.message;
        anira_test::add_engine(m_pipeline, object);
        anira_custom_engine_destroy(object);
    }

    anira_test::Context m_context;
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
    anira_handler* m_second_handler = nullptr;
};

/// The rows of a plan report.
std::vector<anira_plan_info> rows_of(const anira_plan_report* report) {
    uint32_t count = anira_plan_report_num_plans(report);
    std::vector<anira_plan_info> rows(count);
    if (count == 0) { return rows; }
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    return rows;
}

/// What a failed add must leave as it was: what a host reads of the handler, and what the
/// handler holds behind it.
struct HandlerState {
    explicit HandlerState(const SetRig& rig)
        : m_report(anira_handler_plan_report(rig.h()))
        , m_num_plans(anira_plan_report_num_plans(m_report))
        , m_latency(anira_handler_get_latency(rig.h(), 0))
        , m_entries(anira_handler_num_entries(rig.h()))
        , m_rt_error(anira_handler_rt_error(rig.h()))
        , m_selected(anira_handler_get_plan(rig.h()))
        , m_variants(rig.h()->m_pipeline.m_variants.size())
        , m_removed(rig.h()->m_pipeline.m_removed.size())
        , m_candidates(rig.h()->m_pipeline.m_candidates.size())
        , m_table(rig.h()->m_plans.size())
        , m_reports(rig.h()->m_reports.size())
        , m_strings(rig.h()->m_plan_strings.size())
        , m_session_plans(
              rig.h()->m_manager != nullptr ? anira_test::session_of(rig.h())->m_plans.size() : 0)
        , m_loaded(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load())
        , m_prepared(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load()) {}

    const anira_plan_report* m_report;
    uint32_t m_num_plans;
    uint32_t m_latency;
    uint32_t m_entries;
    anira_status m_rt_error;
    uint32_t m_selected;
    size_t m_variants;
    size_t m_removed;
    size_t m_candidates;
    size_t m_table;
    size_t m_reports;
    size_t m_strings;
    size_t m_session_plans;
    int m_loaded;    ///< the engine's loaded models: its loads less its unloads
    int m_prepared;  ///< and its prepared handles
};

void expect_unchanged(const SetRig& rig, const HandlerState& before) {
    const HandlerState now(rig);
    EXPECT_EQ(now.m_report, before.m_report) << "a failed call published a report";
    EXPECT_EQ(now.m_num_plans, before.m_num_plans);
    EXPECT_EQ(now.m_latency, before.m_latency);
    EXPECT_EQ(now.m_entries, before.m_entries);
    EXPECT_EQ(now.m_rt_error, before.m_rt_error);
    EXPECT_EQ(now.m_selected, before.m_selected);
    EXPECT_EQ(now.m_variants, before.m_variants) << "the pipeline copy kept the variant";
    EXPECT_EQ(now.m_removed, before.m_removed) << "a refused removal removed";
    EXPECT_EQ(now.m_candidates, before.m_candidates) << "the candidate set kept its growth";
    EXPECT_EQ(now.m_table, before.m_table);
    EXPECT_EQ(now.m_reports, before.m_reports);
    EXPECT_EQ(now.m_strings, before.m_strings);
    EXPECT_EQ(now.m_session_plans, before.m_session_plans) << "the session's list kept a slot";
    EXPECT_EQ(now.m_loaded, before.m_loaded) << "a load of the failed call has no unload";
    EXPECT_EQ(now.m_prepared, before.m_prepared) << "a prepare of it has no unprepare";
}

/// The stream of a parked driver against the factor every chunk ran with: block c + latency
/// carries `factor_of_chunk(c)`, and the blocks of the latency are silence.
template <typename FactorOfChunk>
void expect_stream(const BackgroundDriver& driver, FactorOfChunk factor_of_chunk) {
    driver.expect_continuous();
    const std::vector<float>& factors = driver.factors();
    const size_t latency = driver.latency_blocks();
    for (size_t block = 0; block < factors.size() && block < latency; ++block) {
        ASSERT_EQ(factors[block], 0.0F) << "the latency's silence, block " << block;
    }
    for (size_t chunk = 0; chunk + latency < factors.size(); ++chunk) {
        ASSERT_EQ(factors[chunk + latency], factor_of_chunk(chunk)) << "chunk " << chunk;
    }
}

void expect_contains(const std::string& text, const std::string& fragment) {
    EXPECT_NE(text.find(fragment), std::string::npos)
        << "'" << fragment << "' is not in '" << text << "'";
}

// ---- a processor that counts what it is called for ---------------------------------------------

/// The calls of a processor's prepare and of its before_inference hook. The hook has an id, so
/// the model's figure is keyed by it (the pass of a prepare runs the hook; an add's does not).
struct HookCounter {
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_before{0};
};

anira_status ANIRA_CALL count_prepare(const anira_prepare_info* /*info*/,
                                      void* user_data,
                                      void** out_prepared) {
    static_cast<HookCounter*>(user_data)->m_prepares.fetch_add(1);
    *out_prepared = nullptr;
    return ANIRA_OK;
}

anira_status ANIRA_CALL count_before(const anira_processor_ctx* /*ctx*/,
                                     void* /*prepared*/,
                                     void* user_data) noexcept {
    static_cast<HookCounter*>(user_data)->m_before.fetch_add(1);
    return ANIRA_OK;
}

/// What pre_process was told of every chunk of a stream, in the order the chunks were formed:
/// the variant, and whether the engine the context names is the custom one under k_engine or
/// under k_second_engine (0: neither). The phase runs inside the real-time process call, so the
/// room is fixed; the driver thread's own data, read while it is parked.
struct StampRecorder {
    static constexpr size_t k_capacity = size_t{1} << 16;
    std::vector<uint32_t> m_variant = std::vector<uint32_t>(k_capacity, 0);
    std::vector<uint8_t> m_engine = std::vector<uint8_t>(k_capacity, 0);
    size_t m_count = 0;
};

anira_status ANIRA_CALL record_stamp(const anira_processor_ctx* ctx,
                                     void* /*prepared*/,
                                     void* user_data) noexcept {
    auto& recorder = *static_cast<StampRecorder*>(user_data);
    anira_engine engine = ANIRA_ENGINE_NONE;
    const char* id = nullptr;
    uint8_t named = 0;
    if (anira_processor_engine(ctx, &engine, &id) == ANIRA_OK && id != nullptr) {
        if (std::strcmp(id, k_engine) == 0) { named = 1; }
        if (std::strcmp(id, k_second_engine) == 0) { named = 2; }
    }
    if (recorder.m_count < StampRecorder::k_capacity) {
        recorder.m_variant[recorder.m_count] = ctx->variant;
        recorder.m_engine[recorder.m_count] = named;
        ++recorder.m_count;
    }
    return anira_processor_default_pre_process(ctx);
}

anira_processor_desc stamp_processor(StampRecorder& recorder) {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.user_data = &recorder;
    desc.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS);
    desc.pre_process = record_stamp;
    return desc;
}

anira_processor_desc counting_processor(HookCounter& counter) {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.user_data = &counter;
    desc.id = "org.example.variant_set_hook";
    desc.prepare = count_prepare;
    desc.before_inference = count_before;
    return desc;
}

/// The id of the processor whose two inference hooks spin for a known time
/// (anira_test::spinning_processor) in this suite: two rigs that each add one share the figure
/// a prepare measures with those hooks.
constexpr const char* k_spinning_hooks = "org.example.variant_set_spinning_hooks";
constexpr auto k_spin_before_ms = static_cast<double>(anira_test::k_spin_before_ms);
constexpr auto k_spin_after_ms = static_cast<double>(anira_test::k_spin_after_ms);

constexpr auto k_hooks_none = static_cast<uint32_t>(ANIRA_HOOK_SOURCE_NONE);
constexpr auto k_hooks_measured = static_cast<uint32_t>(ANIRA_HOOK_SOURCE_MEASURED);
constexpr auto k_hooks_reused = static_cast<uint32_t>(ANIRA_HOOK_SOURCE_REUSED);
constexpr auto k_hooks_estimated = static_cast<uint32_t>(ANIRA_HOOK_SOURCE_ESTIMATED);

}  // namespace

// ==== the add =================================================================================

// A variant added while a free-running driver thread plays joins the plan table behind the
// plans the handler has: the stream stays ordered and complete through the call, the new row
// carries the figure of its own pass, and a switch to the variant runs its model from the next
// chunk on. A report pointer a host took before the add still reads the rows it had; the
// handler's getter answers the new report. The latency, the entry count and the selection are
// what they were.
TEST(VariantSet, AVariantAddedBesideAPlayingStreamJoinsThePlanTable) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const HandlerState before(rig);
    ASSERT_EQ(before.m_num_plans, 1U);

    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 8; }));

    uint32_t variant = 99;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U) << "the next index of the stage";
    const size_t done_at_add = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done_at_add + 8; }))
        << "the stream stopped behind the add";

    // The report of the add is a new one; the one of the prepare is as it was.
    const anira_plan_report* const report = anira_handler_plan_report(rig.h());
    EXPECT_NE(report, before.m_report);
    EXPECT_EQ(anira_plan_report_num_plans(before.m_report), 1U);
    const std::vector<anira_plan_info> old_rows = rows_of(before.m_report);
    const std::vector<anira_plan_info> rows = rows_of(report);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].variant, 0U);
    EXPECT_EQ(rows[0].measured_ms, old_rows.at(0).measured_ms) << "the first plan's row moved";
    EXPECT_EQ(rows[1].variant, 1U);
    EXPECT_EQ(rows[1].engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    ASSERT_NE(rows[1].engine_id, nullptr);
    EXPECT_STREQ(rows[1].engine_id, k_engine);
    EXPECT_EQ(rows[1].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU));
    // The figure of the plan's own pass, beside the stream.
    EXPECT_EQ(rows[1].warmup_iterations, k_warmup);
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_GT(rows[1].measured_ms, 0.0);
    EXPECT_NE(rows[1].rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(rows[1].budget_ms, k_budget_ms) << "an explicit budget is every plan's";
    uint32_t slots = 0;
    EXPECT_EQ(anira_plan_report_slots(report, 1, 1, sizeof(anira_plan_slot), &slots, nullptr),
              ANIRA_OK);
    EXPECT_EQ(slots, 1U);

    // What does not move.
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), before.m_latency);
    EXPECT_EQ(anira_handler_num_entries(rig.h()), before.m_entries);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), before.m_selected);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);

    // The engine's side: one more loaded model and one more handle, prepared for the playing
    // stream's entries under the live flag, with the new report in the record.
    EXPECT_EQ(rig.m_engine.m_loads.load(), 2);
    EXPECT_EQ(rig.m_engine.m_prepares.load(), 2);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 0);
    EXPECT_NE(rig.m_engine.m_prepare_flags.load() & ANIRA_PREPARE_LIVE, 0U);
    EXPECT_EQ(rig.m_engine.m_prepare_flags.load() & ANIRA_PREPARE_OWN_EXECUTOR, 0U)
        << "a stateless worker handler's";
    EXPECT_EQ(rig.m_engine.m_prepare_entries.load(), before.m_entries);
    EXPECT_EQ(rig.m_engine.m_prepare_rows.load(), 2U);

    // The dense index is the position in the handler's table, the session's list and the
    // published rows.
    const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
    ASSERT_EQ(session->m_plans.size(), 2U);
    ASSERT_NE(session->m_plans[1], nullptr);
    EXPECT_EQ(session->m_plans[1]->m_variant, 1U);
    EXPECT_EQ(rig.h()->m_plans.size(), 2U);
    EXPECT_EQ(anira::Core::get_sessions().size(), 1U) << "the build's session is gone";

    // The switch: every chunk formed behind it runs the new variant.
    driver.stop();
    ASSERT_TRUE(driver.wait());
    const size_t switched_at = driver.done();
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 1U);
    driver.step(8);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver,
                  [switched_at](size_t chunk) { return chunk < switched_at ? 1.0F : 2.0F; });
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// The warm-up of an add runs beside the stream and never through it: the playing model is
// called once per chunk of the stream and for nothing else, the new model for its own pass
// alone, and the processor, whose hook is part of every inference of the stream, is neither
// prepared again nor called for the build.
TEST(VariantSet, TheWarmUpOfAnAddNeverRunsThroughThePlayingSession) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    HookCounter counter;
    const anira_processor_desc processor = counting_processor(counter);
    SetRig rig({&one}, &processor);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    // The pass of the prepare: its inferences on the one plan, each through the hook.
    ASSERT_EQ(rig.m_engine.calls_of(1.0F), static_cast<int>(k_warmup));
    ASSERT_EQ(counter.m_before.load(), static_cast<int>(k_warmup));
    ASSERT_EQ(counter.m_prepares.load(), 1);

    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 4; }));
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    const size_t done_at_add = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done_at_add + 4; }));
    driver.stop();
    ASSERT_TRUE(driver.wait());

    const int chunks = static_cast<int>(driver.done());
    EXPECT_EQ(rig.m_engine.calls_of(1.0F), static_cast<int>(k_warmup) + chunks)
        << "an inference of the playing model that is no chunk of the stream";
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), static_cast<int>(k_warmup))
        << "the new model ran its own pass and nothing else";
    EXPECT_EQ(counter.m_before.load(), static_cast<int>(k_warmup) + chunks)
        << "the processor's hook ran for the build";
    EXPECT_EQ(counter.m_prepares.load(), 1) << "the processor was prepared again";
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });

    // The row says what was measured, the pass of the build, which ran without the hook, and
    // what the hook takes by the last prepare, as an estimate.
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].warmup_iterations, k_warmup);
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(rows[0].hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_MEASURED));
    EXPECT_EQ(rows[1].hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_ESTIMATED));
    EXPECT_EQ(rows[1].before_inference_ms, rows[0].before_inference_ms);

    // A second handler of the same pipeline shape prepares the same two models with the
    // hook: its pass measures the second model itself (the figure the add stored is the
    // engine's alone, without the hook, and is not its answer), and reuses the first one's.
    HookCounter second_counter;
    const anira_processor_desc second_processor = counting_processor(second_counter);
    SetRig second({&one, &two}, &second_processor);
    ASSERT_EQ(second.prepare(set_contract()), ANIRA_OK) << second.m_message;
    const std::vector<anira_plan_info> second_rows = rows_of(anira_handler_plan_report(second.h()));
    ASSERT_EQ(second_rows.size(), 2U);
    EXPECT_EQ(second_rows[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(second_rows[0].hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_REUSED));
    EXPECT_EQ(second_rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(second_rows[1].hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_MEASURED));
    EXPECT_EQ(second_counter.m_before.load(), static_cast<int>(k_warmup));
}

// A contract without a warm-up measures nothing at an add either: the model loads, its handle
// is prepared, no inference runs, and the row is unmeasured like the others.
TEST(VariantSet, AnAddUnderAContractWithoutAWarmUpRunsNoInference) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(rig.m_engine.calls_of(1.0F), 0);
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), 0);
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));

    BackgroundDriver driver(rig.h(), k_hop);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(6);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 2.0F; });
}

// Several variants added one behind the other beside a free-running stream, each selected as
// soon as it is there: the indices count up, the table grows by one plan per call, and the
// stream runs through every switch without a broken block, on factors that only grow. (The
// factors are powers of two, so a block times its factor is exact however long the ramp has
// run.)
TEST(VariantSet, VariantsAddedOneBehindTheOtherBesideAFreeRunningStream) {
    constexpr uint32_t k_added = 6;
    const anira::ModelConfig one = gain_model("1");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    for (uint32_t round = 0; round < k_added; ++round) {
        const std::string factor = std::to_string(2U << round);
        const anira::ModelConfig model = gain_model(factor.c_str());
        uint32_t variant = 0;
        ASSERT_EQ(rig.add(model, &variant), ANIRA_OK) << rig.m_message;
        ASSERT_EQ(variant, round + 1);
        ASSERT_EQ(anira_handler_set_variant(rig.h(), variant), ANIRA_OK);
        const size_t done = driver.done();
        ASSERT_TRUE(wait_for([&] { return driver.done() >= done + 3; }));
    }
    driver.stop();
    ASSERT_TRUE(driver.wait());
    driver.expect_continuous();
    EXPECT_EQ(anira_plan_report_num_plans(anira_handler_plan_report(rig.h())), k_added + 1);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    // The factors of the stream never fall: a chunk runs the variant selected when it was
    // formed, and the selection only moved to later variants.
    float last = 0.0F;
    for (const float factor : driver.factors()) {
        if (factor == 0.0F) { continue; }  // the latency's silence
        ASSERT_GE(factor, last);
        last = factor;
    }
    EXPECT_EQ(last, static_cast<float>(1U << k_added)) << "the stream ends on the last variant";
    EXPECT_EQ(rig.m_engine.m_loads.load(), static_cast<int>(k_added) + 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
}

// A chunk of an added plan reports what a chunk of any plan reports: its variant, and its
// engine by the id the handler's session holds for its life (the build's session, where the
// plan was made, is gone by then). Under the default candidate set the set grows by the new
// variant's entries: a variant whose entry names another engine of the pipeline, which no
// variant named before, gets its plan as it would have with the pipeline's own variants.
TEST(VariantSet, AChunkOfAnAddedPlanReportsItsVariantAndItsEngine) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4", static_cast<int64_t>(k_hop), k_second_engine);
    StampRecorder recorder;
    const anira_processor_desc processor = stamp_processor(recorder);
    SetRig rig({&one}, &processor);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const size_t candidates = rig.h()->m_pipeline.m_candidates.size();

    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(variant, 1U);
    EXPECT_EQ(rig.h()->m_pipeline.m_candidates.size(), candidates)
        << "an entry of an engine the set names added a candidate";
    ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(variant, 2U);
    EXPECT_EQ(rig.h()->m_pipeline.m_candidates.size(), candidates + 1)
        << "the default set did not grow by the new variant's engine";
    EXPECT_EQ(rig.m_second.m_loads.load(), 1);

    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 3U);
    ASSERT_NE(rows[2].engine_id, nullptr);
    EXPECT_STREQ(rows[2].engine_id, k_second_engine);

    // The same variant on the same backend, then the plan on the other engine by its index
    // (anira_handler_set_variant keeps the backend, and the third variant has none on it).
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(anira_handler_set_variant(rig.h(), 2), ANIRA_ERROR_NOT_FOUND);
    ASSERT_EQ(anira_handler_set_plan(rig.h(), 2), ANIRA_OK);
    driver.step(3);
    ASSERT_TRUE(driver.wait());

    ASSERT_EQ(recorder.m_count, 9U);
    const std::array<uint32_t, 9> variants{0, 0, 0, 1, 1, 1, 2, 2, 2};
    const std::array<uint8_t, 9> engines{1, 1, 1, 1, 1, 1, 2, 2, 2};
    for (size_t chunk = 0; chunk < recorder.m_count; ++chunk) {
        EXPECT_EQ(recorder.m_variant[chunk], variants.at(chunk)) << "chunk " << chunk;
        EXPECT_EQ(recorder.m_engine[chunk], engines.at(chunk)) << "chunk " << chunk;
    }
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), static_cast<int>(k_warmup) + 3);
    EXPECT_EQ(rig.m_second.calls_of(4.0F), static_cast<int>(k_warmup) + 3);
}

// A prepare behind an add builds the handler from its pipeline copy, which has the variant now:
// one session over every variant, the report of the prepare the handler's only one again, at
// the address the prepare's report always had.
TEST(VariantSet, APrepareBehindAnAddBuildsEveryVariant) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const anira_plan_report* const first = anira_handler_plan_report(rig.h());
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(rig.h()->m_reports.size(), 2U);
    EXPECT_NE(anira_handler_plan_report(rig.h()), first);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);

    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.h()->m_reports.size(), 1U) << "a prepare keeps a report of an earlier add";
    EXPECT_EQ(anira_handler_plan_report(rig.h()), first);
    const std::vector<anira_plan_info> rows = rows_of(first);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].variant, 0U);
    EXPECT_EQ(rows[1].variant, 1U);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "a prepare selects the first variant's plan";
    EXPECT_EQ(anira_test::session_of(rig.h())->m_plans.size(), 2U);
    EXPECT_EQ(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load(), 2);
    EXPECT_EQ(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load(), 2);

    BackgroundDriver driver(rig.h(), k_hop);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 2.0F; });
}

// ==== a failed add ============================================================================

// An add that fails leaves the handler as it was, whatever step refused: a model of another
// form (before anything loads), a model that does not load, a variant no candidate runs, and a
// plan whose engine binds on a coarser boundary than the playing stream's chunks have. Nothing
// is published, the pipeline copy and the candidate set are as before, what the call loaded is
// unloaded and what it prepared unprepared, and the stream plays through all of it.
TEST(VariantSet, AFailedAddLeavesTheHandlerAsItWas) {
    const anira::ModelConfig one = gain_model("1");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 4; }));
    const HandlerState before(rig);
    uint32_t variant = 99;

    // Another form: the hop.
    const anira::ModelConfig other_hop = gain_model("2", static_cast<int64_t>(k_hop) / 2);
    EXPECT_EQ(rig.add(other_hop, &variant), ANIRA_ERROR_CONFIG);
    expect_contains(rig.m_message, "variants[1]: input slot 0 'in'");
    expect_contains(rig.m_message, "every variant of an inference stage has the form of the");
    expect_unchanged(rig, before);

    // A model its engine does not load: the engine's own status, and no unload is owed.
    const anira::ModelConfig failing = gain_model(k_fail_path);
    EXPECT_EQ(rig.add(failing, &variant), ANIRA_ERROR_MODEL_LOAD);
    expect_unchanged(rig, before);

    // An entry of an engine the pipeline does not have.
    const anira::ModelConfig absent = gain_model("2", static_cast<int64_t>(k_hop), k_absent_engine);
    EXPECT_EQ(rig.add(absent, &variant), ANIRA_ERROR_NOT_SUPPORTED);
    expect_contains(rig.m_message, "is not added to this pipeline");
    expect_unchanged(rig, before);

    // A plan whose alignment the chunks of the playing stream do not have. Every engine of
    // this build binds on the default boundary, so the test lowers what the session says its
    // chunks were built with (white-box; the pool itself is untouched): the model loads, the
    // add is refused naming both figures, and the model is unloaded again.
    const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
    const size_t alignment = session->m_chunk_alignment;
    ASSERT_GE(alignment, 64U);
    session->m_chunk_alignment = 32;
    const anira::ModelConfig two = gain_model("2");
    const int loads = rig.m_engine.m_loads.load();
    EXPECT_EQ(rig.add(two, &variant), ANIRA_ERROR_CONFIG);
    expect_contains(rig.m_message, "variants[1]: models[0] on");
    expect_contains(rig.m_message, std::to_string(alignment) + "-byte boundary");
    expect_contains(rig.m_message, "32-byte one");
    expect_contains(rig.m_message, "prepare");
    EXPECT_EQ(rig.m_engine.m_loads.load(), loads + 1) << "the model loaded before the refusal";
    session->m_chunk_alignment = alignment;
    expect_unchanged(rig, before);

    // A model whose inference fails: its pass, the last step that can refuse, fails the add
    // behind the load and the engine's prepare, which are taken back; the failure is the
    // build's session's, not the playing stream's (rt_error stays what it was).
    const anira::ModelConfig broken = gain_model("7");
    rig.m_engine.m_failing.at(7).store(true);
    const int prepares = rig.m_engine.m_prepares.load();
    EXPECT_EQ(rig.add(broken, &variant), ANIRA_ERROR_ENGINE);
    expect_contains(rig.m_message, "variants[1]: models[0] on ");
    expect_contains(rig.m_message, "the warm-up inference of plan 0 failed");
    EXPECT_EQ(rig.m_engine.m_prepares.load(), prepares + 1) << "the engine was prepared first";
    expect_unchanged(rig, before);

    EXPECT_EQ(variant, 99U) << "a failed add wrote the index";
    const size_t done = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done + 4; }));
    driver.stop();
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });

    // The same model is added behind the refusals, at the index they did not take.
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
}

// An added variant declares the max_instances of the handler's variants, on an unprepared
// handler as on a prepared one: another count, and ANIRA_INSTANCES_AUTO beside the count this
// pool resolves it to, are ANIRA_ERROR_CONFIG naming both values before anything loads, and the
// handler is as it was. A variant of the handler's value is added, and its plan runs as many
// inferences at once as the plan the handler had.
TEST(VariantSet, AnAddedVariantDeclaresTheInstancesOfTheStage) {
    const anira::ModelConfig one = gain_model("1");  // max_instances 2, on a pool of two threads
    anira::ModelConfig fewer = gain_model("2");
    fewer.max_instances(1);
    anira::ModelConfig left_to_pool = gain_model("3");
    left_to_pool.max_instances(ANIRA_INSTANCES_AUTO);
    const anira::ModelConfig alike = gain_model("4");

    for (const bool prepared : {false, true}) {
        SCOPED_TRACE(prepared ? "a prepared handler" : "an unprepared handler");
        SetRig rig({&one});
        if (prepared) { ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message; }
        const HandlerState before(rig);
        const int loads = rig.m_engine.m_loads.load();
        uint32_t variant = 99;

        EXPECT_EQ(rig.add(fewer, &variant), ANIRA_ERROR_CONFIG);
        expect_contains(rig.m_message,
                        "variants[1]: the max_instances is 1, but 2 in variants[0]; every variant "
                        "of an inference stage has the form of the first one");
        expect_unchanged(rig, before);

        EXPECT_EQ(rig.add(left_to_pool, &variant), ANIRA_ERROR_CONFIG);
        expect_contains(rig.m_message,
                        "variants[1]: the max_instances is ANIRA_INSTANCES_AUTO, but 2 in "
                        "variants[0]; every variant of an inference stage has the form of the "
                        "first one");
        expect_unchanged(rig, before);
        EXPECT_EQ(variant, 99U) << "a refused add wrote the index";
        EXPECT_EQ(rig.m_engine.m_loads.load(), loads) << "a refused add loaded a model";

        ASSERT_EQ(rig.add(alike, &variant), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(variant, 1U);
        if (!prepared) { ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message; }
        const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
        ASSERT_EQ(rows.size(), 2U);
        EXPECT_EQ(rows[0].rt_parallel, 2U);
        EXPECT_EQ(rows[1].rt_parallel, rows[0].rt_parallel);
        const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
        ASSERT_NE(session, nullptr);
        EXPECT_EQ(session->m_num_instances, 2U);
        EXPECT_EQ(session->m_plans.at(1)->m_loaded->model().m_instances, 2U);
    }
}

// An exclusive handler (a declared State pair) runs one inference at a time whatever its
// variants declare, so an added variant may declare any max_instances, on an unprepared handler
// as on a prepared one: its plan runs one inference at a time, like the handler's.
TEST(VariantSet, AnAddToAnExclusiveHandlerIgnoresMaxInstances) {
    const anira::ModelConfig one = state_model("1");  // ANIRA_INSTANCES_AUTO
    anira::ModelConfig single = state_model("2");
    single.max_instances(1);
    anira::ModelConfig three = state_model("3");
    three.max_instances(3);

    for (const bool prepared : {false, true}) {
        SCOPED_TRACE(prepared ? "a prepared handler" : "an unprepared handler");
        SetRig rig({&one});
        rig.m_engine.m_stateful = true;
        if (prepared) { ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message; }
        uint32_t variant = 0;
        ASSERT_EQ(rig.add(single, &variant), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(variant, 1U);
        ASSERT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(variant, 2U);
        if (!prepared) { ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message; }
        const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
        ASSERT_EQ(rows.size(), 3U);
        for (uint32_t plan = 0; plan < rows.size(); ++plan) {
            EXPECT_EQ(rows[plan].variant, plan);
            EXPECT_EQ(rows[plan].rt_parallel, 1U) << "plan " << plan;
        }
        const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
        ASSERT_NE(session, nullptr);
        EXPECT_TRUE(session->stateful());
        EXPECT_EQ(session->m_num_instances, 1U);
    }
}

// Under named candidates the set is the pipeline's and does not grow: a variant whose entries
// run on none of them has no plan and is refused, and one that runs on a candidate is added.
TEST(VariantSet, AVariantNoNamedCandidateRunsIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig elsewhere =
        gain_model("2", static_cast<int64_t>(k_hop), k_second_engine);
    const anira::ModelConfig two = gain_model("2");
    const std::vector<anira_backend_id> named{{.struct_size = sizeof(anira_backend_id),
                                               .engine = ANIRA_ENGINE_CUSTOM,
                                               .provider = ANIRA_PROVIDER_CPU,
                                               .engine_id = k_engine,
                                               .provider_id = nullptr}};
    SetRig rig({&one}, nullptr, ANIRA_LOG_ERROR, named);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const HandlerState before(rig);
    uint32_t variant = 99;
    EXPECT_EQ(rig.add(elsewhere, &variant), ANIRA_ERROR_CONFIG);
    expect_contains(rig.m_message, "variants[1]: none of the 1 model entries runs on a candidate");
    expect_unchanged(rig, before);
    EXPECT_EQ(rig.m_second.m_loads.load(), 0);
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(rig.h()->m_pipeline.m_candidates.size(), before.m_candidates);
}

// The arguments: a NULL handler, model or index is ANIRA_ERROR_INVALID_ARGUMENT.
TEST(VariantSet, AnAddChecksItsArguments) {
    const anira::ModelConfig one = gain_model("1");
    const SetRig rig({&one});
    uint32_t variant = 0;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_add_variant(nullptr, one.native(), &variant, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_add_variant(rig.h(), nullptr, &variant, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_add_variant(rig.h(), one.native(), nullptr, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_add_variant(rig.h(), one.native(), &variant, nullptr), ANIRA_OK)
        << "a NULL err is legal";
    EXPECT_EQ(variant, 1U);
}

// ==== an unprepared handler ===================================================================

// On an unprepared handler an add validates the model as the create did and appends it to the
// pipeline copy: nothing loads, a model of another form is refused and leaves the copy alone,
// and the next prepare builds the variant like one the pipeline brought.
TEST(VariantSet, AVariantAddedToAnUnpreparedHandlerIsBuiltByTheNextPrepare) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one});
    const HandlerState before(rig);

    uint32_t variant = 99;
    const anira::ModelConfig other_hop = gain_model("3", static_cast<int64_t>(k_hop) / 2);
    EXPECT_EQ(rig.add(other_hop, &variant), ANIRA_ERROR_CONFIG);
    expect_contains(rig.m_message, "variants[1]: input slot 0 'in'");
    expect_unchanged(rig, before);
    EXPECT_EQ(variant, 99U);

    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(rig.m_engine.m_loads.load(), 0) << "an unprepared handler loads nothing";
    EXPECT_EQ(anira_handler_plan_report(rig.h()), nullptr);
    EXPECT_EQ(rig.h()->m_pipeline.m_variants.size(), 2U);

    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].variant, 0U);
    EXPECT_EQ(rows[1].variant, 1U);
    EXPECT_EQ(rig.m_engine.m_loads.load(), 2);
    EXPECT_EQ(rig.m_engine.m_prepare_flags.load() & ANIRA_PREPARE_LIVE, 0U)
        << "a plain prepare is no live build";

    BackgroundDriver driver(rig.h(), k_hop);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(6);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 2.0F; });
}

// ==== the state of a playing exclusive handler ================================================

// An exclusive handler (a declared State pair) keeps the model's state between its inferences
// in buffers of its own, and its inferences run one at a time. An add while it plays builds
// and measures its variant on other buffers: the state stream of the playing variant is, block
// by block, the one of a twin handler that never adds, and the closed form (the state grows by
// the model's factor per inference). The new variant then starts from its initial state, as
// the contract's default says.
TEST(VariantSet, AnAddBesideAPlayingExclusiveHandlerLeavesItsStateAlone) {
    // The state grows by one per block, and a block times its state must stay exact: a
    // bounded run, not a free one.
    constexpr size_t k_blocks = 200;
    const anira::ModelConfig one = state_model("1");
    const anira::ModelConfig three = state_model("3");

    SetRig rig({&one});
    rig.m_engine.m_stateful = true;
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    SetRig twin({&one});
    twin.m_engine.m_stateful = true;
    ASSERT_EQ(twin.prepare(set_contract()), ANIRA_OK) << twin.m_message;

    BackgroundDriver driver(rig.h(), k_hop);
    BackgroundDriver twin_driver(twin.h(), k_hop);
    twin_driver.step(k_blocks);
    driver.step(k_blocks);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 8; }));
    // The add, while the handler's driver thread runs the rest of its blocks. The engine's
    // prepare of the build is a live one of an exclusive handler, with an executor of its own.
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(rig.m_engine.m_prepare_flags.load(),
              ANIRA_PREPARE_EXCLUSIVE | ANIRA_PREPARE_OWN_EXECUTOR | ANIRA_PREPARE_LIVE);
    ASSERT_TRUE(driver.wait());
    ASSERT_TRUE(twin_driver.wait());

    // Chunk c is inference c + 1 of the playing variant: the state after it is c + 1.
    expect_stream(driver, [](size_t chunk) { return static_cast<float>(chunk + 1); });
    expect_stream(twin_driver, [](size_t chunk) { return static_cast<float>(chunk + 1); });
    EXPECT_EQ(driver.factors(), twin_driver.factors());

    // The new variant starts fresh (ANIRA_VARIANT_STATE_FRESH): its first inference reads
    // zeros, whatever its pass left in the build's own buffers.
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t chunk) {
        return chunk < k_blocks ? static_cast<float>(chunk + 1)
                                : 3.0F * static_cast<float>(chunk - k_blocks + 1);
    });
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// The engine of an added plan starts its life in the stream as the engine of a plan does after
// a prepare: its first inference there is the first of a new stream, so an exclusive handler's
// engine is reset ahead of it, whatever its pass in the build's session left in it, also when
// the contract keeps the declared state across a variant switch (ANIRA_VARIANT_STATE_KEEP: the
// pair continues from what the variant before left, the engine's own state starts over). The
// first handler's prepare leaves the playing model's figure in the core, so the second
// handler's prepare sizes its session once, as the build's session of the add is sized once:
// the two count the same generations, and only the reset rule tells them apart.
TEST(VariantSet, TheEngineOfAnAddedPlanIsResetAtItsFirstInferenceInTheStream) {
    ASSERT_TRUE(anira_test::fresh_core());
    constexpr size_t k_blocks = 6;
    const anira::ModelConfig one = state_model("1");
    const anira::ModelConfig three = state_model("3");
    anira::Hard hard{.host_block_min = static_cast<double>(k_hop),
                     .host_block_max = static_cast<double>(k_hop),
                     .host_rate = k_rate,
                     .budget = std::chrono::duration<double, std::milli>(k_budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = k_warmup;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.variant_state = ANIRA_VARIANT_STATE_KEEP;
    const anira::ContractHandle contract(hard);

    SetRig measured({&one});
    measured.m_engine.m_stateful = true;
    ASSERT_EQ(measured.prepare(contract), ANIRA_OK) << measured.m_message;

    SetRig rig({&one});
    rig.m_engine.m_stateful = true;
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(rows_of(anira_handler_plan_report(rig.h())).at(0).warmup_outcome,
              static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    ASSERT_EQ(rig.m_engine.resets_of(1.0F), 0) << "a prepare without a pass runs no inference";

    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(k_blocks);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(rig.m_engine.resets_of(1.0F), 1) << "the stream's first inference";

    uint32_t variant = 0;
    ASSERT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(3.0F), static_cast<int>(k_warmup));
    EXPECT_EQ(rig.m_engine.resets_of(3.0F), 1) << "the first inference of the build's pass";

    ASSERT_EQ(anira_handler_set_variant(rig.h(), variant), ANIRA_OK);
    driver.step(k_blocks);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(rig.m_engine.resets_of(3.0F), 2)
        << "the added plan's engine carried its pass into the stream";
    EXPECT_EQ(rig.m_engine.resets_of(1.0F), 1);
    // The declared state is kept across the switch: the new variant adds its factor to the
    // state the first one left.
    expect_stream(driver, [](size_t chunk) {
        return chunk < k_blocks ? static_cast<float>(chunk + 1)
                                : static_cast<float>(k_blocks) +
                                      (3.0F * static_cast<float>(chunk - k_blocks + 1));
    });
}

// ==== the warnings ============================================================================

// Two differences of an added variant are no refusal: an internal latency other than the one
// the handler reports (the latency does not move; the Warning says which way the variant plays
// against it), and an inference time above the budget the stream is sized for.
TEST(VariantSet, AnAddedVariantThatDiffersInItsLatencyOrItsSpeedOnlyWarns) {
    ASSERT_TRUE(anira_test::fresh_core());
    constexpr int64_t k_internal = 16;
    const anira::ModelConfig one = gain_model("1");
    anira::ModelConfig late;
    late.add_model_path(k_engine, "2");
    late.input(anira_test::stream_tensor("in", 1, k_hop, k_hop));
    late.output(anira_test::stream_tensor("out", 1, k_hop, k_hop).latency(k_internal));
    late.max_instances(2);  // what gain_model() declares: the form has one max_instances
    const anira::ModelConfig slow = gain_model("3");

    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one}, nullptr, ANIRA_LOG_WARNING);
    // The third model takes five times the budget the stream is sized for.
    rig.m_engine.m_sleep_us.at(3).store(static_cast<int>(k_budget_ms * 5000.0));
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const uint32_t latency = anira_handler_get_latency(rig.h(), 0);

    uint32_t variant = 0;
    ASSERT_EQ(rig.add(late, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    ASSERT_EQ(rig.add(slow, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 2U);
    anira_drain_log();
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), latency) << "an add moved the latency";
#ifdef ENABLE_LOGGING
    const char* latency_warning =
        "anira_handler_add_variant: variants[1] differs from the handler in its internal latency "
        "(output slot 0 'out': 16 samples, the handler reports 0, so the variant plays 16 samples "
        "late against the reported latency); the latency does not change in this call";
    EXPECT_EQ(anira_test::count_records(collector, latency_warning, "native"), 1U);
    EXPECT_EQ(anira_test::find_record(collector, latency_warning, "native").m_level,
              static_cast<uint32_t>(ANIRA_LOG_WARNING));
    const char* speed_warning = "ms per inference, the stream is sized for 1.000 ms; expect misses";
    EXPECT_EQ(anira_test::count_records(collector, speed_warning, "native"), 1U);
    expect_contains(anira_test::find_record(collector, speed_warning, "native").m_message,
                    "anira_handler_add_variant: variants[2]: plan 2 (models[0] on ");
    EXPECT_EQ(anira_test::count_records(collector, "differs from the handler", "native"), 1U)
        << "a variant of the reported latency warned";
#endif
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_GE(rows[2].measured_ms, k_budget_ms * 5.0);
}

// An added plan's measurement is the record a prepare writes for a plan, under the add's own
// subject (the variant, the plan's index and its entry): a pass with its mode and its
// inferences, which ran beside the playing stream; the model's figure where the index has one
// (the same model added again); and no warm-up under a contract without one.
TEST(VariantSet, AnAddWritesThePreparesMeasurementRecordForEachOfItsPlans) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");

    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one}, nullptr, ANIRA_LOG_INFO);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 2U);
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 3U);
    anira_drain_log();
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 4U);
    EXPECT_EQ(rows[3].rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
#ifdef ENABLE_LOGGING
    // A pass: one text behind the two subjects, and where each pass ran.
    const std::string pass =
        "): warm-up fixed, " + std::to_string(k_warmup) + " inferences; measured ";
    const char* at_prepare = " on the inference threads; real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, at_prepare, "native"), 1U);
    const std::string prepared = anira_test::find_record(collector, at_prepare, "native").m_message;
    expect_contains(prepared, "anira_handler_prepare: plan 0 (");
    expect_contains(prepared, pass);
    const char* at_add = " on the inference threads, beside the playing stream; real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, at_add, "native"), 1U);
    const std::string added = anira_test::find_record(collector, at_add, "native").m_message;
    expect_contains(added, "anira_handler_add_variant: variants[1]: plan 1 (models[0] on ");
    expect_contains(added, pass);
    expect_contains(added, " parallel inference");
    expect_contains(added, "(load ");

    // The same model again: its figure, with the pass that measured it and its age.
    const char* figure = "the model's figure from an earlier prepare (";
    ASSERT_EQ(anira_test::count_records(collector, figure, "native"), 1U);
    const std::string reused = anira_test::find_record(collector, figure, "native").m_message;
    expect_contains(reused, "anira_handler_add_variant: variants[2]: plan 2 (models[0] on ");
    expect_contains(reused, "(" + std::to_string(k_warmup) + " inferences, ");
    expect_contains(reused, " s ago): ");

    // Without a warm-up: the factor of the explicit budget (1 ms of a hop of 10 ms).
    const char* unmeasured = "anira_handler_add_variant: variants[3]: plan 3 (models[0] on ";
    ASSERT_EQ(anira_test::count_records(collector, unmeasured, "native"), 1U);
    const anira_test::RecordCollector::Record record =
        anira_test::find_record(collector, unmeasured, "native");
    expect_contains(record.m_message, "): no warm-up; real-time factor 0.10 of ");
    expect_contains(record.m_message, " from the explicit budget 1.000 ms: unmeasured");
    EXPECT_EQ(record.m_level, static_cast<uint32_t>(ANIRA_LOG_INFO));
#endif

    // Under a processor that fills an inference hook, a second handler: the prepare's record
    // names the two hook times its pass took, and the record of an added plan names the two it
    // added and says that they are an estimate, behind a reused figure (the second model's,
    // which the add above measured, the engine alone) and behind a pass of its own (the third
    // model's, which no pass has measured yet).
    const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    SetRig hooked({&one}, &processor, ANIRA_LOG_INFO);
    ASSERT_EQ(hooked.prepare(set_contract()), ANIRA_OK) << hooked.m_message;
    ASSERT_EQ(hooked.add(two, &variant), ANIRA_OK) << hooked.m_message;
    EXPECT_EQ(variant, 1U);
    ASSERT_EQ(hooked.add(four, &variant), ANIRA_OK) << hooked.m_message;
    EXPECT_EQ(variant, 2U);
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, " ms; before_inference ", "native"), 3U);
    const char* hooks_at_prepare = " ms) on the inference threads; real-time factor ";
    const std::string hooks_prepared =
        anira_test::find_record(collector, " ms; before_inference ", "native").m_message;
    expect_contains(hooks_prepared, "anira_handler_prepare: plan 0 (");
    expect_contains(hooks_prepared, " ms, after_inference ");
    expect_contains(hooks_prepared, hooks_at_prepare);

    const char* estimated_figure = ", estimated from the last prepare); real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, estimated_figure, "native"), 1U);
    const std::string estimated_reused =
        anira_test::find_record(collector, estimated_figure, "native").m_message;
    expect_contains(estimated_reused,
                    "anira_handler_add_variant: variants[1]: plan 1 (models[0] on ");
    expect_contains(estimated_reused, figure);
    expect_contains(estimated_reused, " ms; before_inference ");
    expect_contains(estimated_reused, " ms, after_inference ");

    const char* estimated_pass =
        ", estimated from the last prepare) on the inference threads, beside the playing "
        "stream; real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, estimated_pass, "native"), 1U);
    const std::string estimated_measured =
        anira_test::find_record(collector, estimated_pass, "native").m_message;
    expect_contains(estimated_measured,
                    "anira_handler_add_variant: variants[2]: plan 2 (models[0] on ");
    expect_contains(estimated_measured, pass);
    expect_contains(estimated_measured, " ms; before_inference ");
    expect_contains(estimated_measured, " ms, after_inference ");
#endif
}

// ==== the control lock ========================================================================

// What an engine's prepare may call on the handler it is prepared for, inside a plain prepare
// (no stream runs) and inside a live build (the stream plays beside it): the getters answer and
// the two Static entries work, which are legal on any thread, and a control entry is refused (it
// would run inside the entry that called it). A destroy from either callback does nothing.
TEST(VariantSet, ACallbackOfAPrepareOrALiveBuildMayCallTheStaticEntriesAndNoControlEntry) {
    const anira::ModelConfig one = static_model("1");
    const anira::ModelConfig two = static_model("2");
    SetRig rig({&one});
    rig.m_engine.m_reads_static = true;
    const anira::ContractHandle contract = set_contract();

    struct Seen {
        anira_status m_prepare = ANIRA_OK;
        anira_status m_add = ANIRA_OK;
        anira_status m_set_static = ANIRA_OK;
        anira_status m_get_static = ANIRA_OK;
        uint32_t m_entries = 0;
        uint32_t m_report_rows = 0;
        float m_peak = -1.0F;
        int m_calls = 0;
    };
    Seen seen;
    float written = 0.0F;
    const std::array<int64_t, 1> shape{1};
    rig.m_engine.m_on_prepare = [&](const anira_prepare_info& info) {
        ++seen.m_calls;
        anira_handler* const handler = info.handler;
        seen.m_prepare = anira_handler_prepare(handler, contract.native(), nullptr);
        uint32_t index = 0;
        seen.m_add = anira_handler_add_variant(handler, two.native(), &index, nullptr);
        anira_handler_destroy(handler);
        const anira_tensor gain = anira_test::whole_f32(&written, shape);
        seen.m_set_static = anira_handler_set_static_input(handler, 1, &gain);
        const anira_tensor peak = anira_test::whole_f32(&seen.m_peak, shape);
        seen.m_get_static = anira_handler_get_static_output(handler, 1, &peak);
        seen.m_entries = anira_handler_num_entries(handler);
        seen.m_report_rows = anira_plan_report_num_plans(anira_handler_plan_report(handler));
    };

    // A plain prepare: the control entries are refused, the Static entries work.
    written = 5.0F;
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(seen.m_calls, 1);
    EXPECT_EQ(seen.m_prepare, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_add, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_set_static, ANIRA_OK);
    EXPECT_EQ(seen.m_get_static, ANIRA_OK);
    EXPECT_EQ(seen.m_peak, 0.0F) << "the store's value: zeros before the first capture";
    EXPECT_GT(seen.m_entries, 0U);
    EXPECT_EQ(seen.m_report_rows, 1U);
    EXPECT_EQ(rig.h()->m_pipeline.m_variants.size(), 1U) << "the refused add left a variant";

    // The stream sees the value the prepare's callback stored.
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(rig.m_engine.m_static_seen.load(), 5.0F);
    driver.run_free(1U << 20);

    // A live build: the control entries are refused, the getters answer for the playing handler
    // (the report it had: the build's is not published yet), and the Static entries work beside
    // the stream as they do on any thread.
    seen = Seen{};
    written = 9.0F;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(seen.m_calls, 1);
    EXPECT_EQ(seen.m_prepare, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_add, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_set_static, ANIRA_OK);
    EXPECT_EQ(seen.m_get_static, ANIRA_OK);
    EXPECT_EQ(seen.m_peak, 0.0F) << "the store's value: this model captures nothing";
    EXPECT_EQ(seen.m_entries, anira_handler_num_entries(rig.h()));
    EXPECT_EQ(seen.m_report_rows, 1U);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK)
        << "the refusal of a callback is not the stream's failure";
    EXPECT_EQ(rig.h()->m_pipeline.m_variants.size(), 2U);

    // The stream takes the value the live build's callback stored, from its next chunk on.
    ASSERT_TRUE(wait_for([&] { return rig.m_engine.m_static_seen.load() == 9.0F; }));
    driver.stop();
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });

    // Behind the build: the Static entries work from this thread as before.
    rig.m_engine.m_on_prepare = nullptr;
    const anira_tensor gain = anira_test::whole_f32(&written, shape);
    EXPECT_EQ(anira_handler_set_static_input(rig.h(), 1, &gain), ANIRA_OK);
}

// A live build holds the handler's control lock like a prepare: a second control entry on
// another thread waits for it, and both land. Two threads add a variant each to one playing
// handler; the indices are the two next ones, each given out once.
TEST(VariantSet, TwoAddsOfOneHandlerTakeTurns) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);

    std::array<uint32_t, 2> variants{0, 0};
    std::array<anira_status, 2> statuses{ANIRA_ERROR_INTERNAL, ANIRA_ERROR_INTERNAL};
    std::thread first([&] {
        statuses[0] = anira_handler_add_variant(rig.h(), two.native(), &variants[0], nullptr);
    });
    std::thread second([&] {
        statuses[1] = anira_handler_add_variant(rig.h(), three.native(), &variants[1], nullptr);
    });
    first.join();
    second.join();
    EXPECT_EQ(statuses[0], ANIRA_OK);
    EXPECT_EQ(statuses[1], ANIRA_OK);
    EXPECT_EQ(std::min(variants[0], variants[1]), 1U);
    EXPECT_EQ(std::max(variants[0], variants[1]), 2U);
    EXPECT_EQ(anira_plan_report_num_plans(anira_handler_plan_report(rig.h())), 3U);

    // Each index names the model its call added.
    driver.stop();
    ASSERT_TRUE(driver.wait());
    const size_t first_switch = driver.done();
    ASSERT_EQ(anira_handler_set_variant(rig.h(), variants[0]), ANIRA_OK);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    const size_t second_switch = driver.done();
    ASSERT_EQ(anira_handler_set_variant(rig.h(), variants[1]), ANIRA_OK);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [=](size_t chunk) {
        if (chunk < first_switch) { return 1.0F; }
        return chunk < second_switch ? 2.0F : 3.0F;
    });
}

// ==== the removal =============================================================================

namespace {

/// anira_plan_report_find for the plans of one variant: the status, the index through `plan`.
anira_status find_variant(const anira_plan_report* report, uint32_t variant, uint32_t* plan) {
    anira_plan_query query = ANIRA_PLAN_QUERY_INIT;
    query.variant = variant;
    return anira_plan_report_find(report, &query, plan);
}

/// The states of a report's rows, in dense-index order.
std::vector<uint32_t> states_of(const anira_plan_report* report) {
    std::vector<uint32_t> states;
    for (const anira_plan_info& row : rows_of(report)) { states.push_back(row.state); }
    return states;
}

constexpr uint32_t k_ready = static_cast<uint32_t>(ANIRA_PLAN_READY);
constexpr uint32_t k_removed = static_cast<uint32_t>(ANIRA_PLAN_REMOVED);

/// One hop of the ramp's block `index` into the input ring (anira_handler_push_data): its chunk
/// is formed and submitted, nothing is popped.
anira_status push_hop(anira_handler* handler, size_t index) {
    const std::vector<float> block = anira_test::ramp(index, k_hop);
    const std::array<const float*, 1> planes{block.data()};
    const anira_tensor in = anira_test::planar_f32(planes.data(), 1, k_hop);
    return anira_handler_push_data(handler, &in, 0);
}

/// One hop out of the output ring (anira_handler_pop_data), which holds it.
std::vector<float> pop_hop(anira_handler* handler) {
    std::vector<float> block(k_hop, -1.0F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor out = anira_test::planar_f32(planes.data(), 1, k_hop);
    size_t delivered = 0;
    EXPECT_EQ(anira_handler_pop_data(handler, &out, 0, &delivered), ANIRA_OK);
    EXPECT_EQ(delivered, k_hop);
    return block;
}

/// The hops of the latency out of the output ring: silence, every sample of them.
void pop_latency(anira_handler* handler) {
    const size_t latency = anira_handler_get_latency(handler, 0);
    ASSERT_EQ(latency % k_hop, 0U) << "the latency is no whole number of hops";
    for (size_t hop = 0; hop < latency / k_hop; ++hop) {
        for (const float sample : pop_hop(handler)) { ASSERT_EQ(sample, 0.0F); }
    }
}

}  // namespace

// What a removal refuses, and that a refused one changes nothing: an index that names no
// variant, the variant of the selected plan, a variant that was removed before, and the last
// variant the handler has. A NULL handler is an argument error.
TEST(VariantSet, ARemovalRefusesWhatItMustAndChangesNothing) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one, &two});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(anira_handler_remove_variant(nullptr, 1, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);

    const HandlerState prepared(rig);
    EXPECT_EQ(rig.remove(2), ANIRA_ERROR_NOT_FOUND);
    expect_contains(rig.m_message, "variants[2] is no variant of the handler");
    expect_unchanged(rig, prepared);
    EXPECT_EQ(rig.remove(0), ANIRA_ERROR_INVALID_STATE) << "the selected plan's variant";
    expect_contains(rig.m_message, "variants[0] runs the selected plan 0");
    expect_unchanged(rig, prepared);

    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    EXPECT_EQ(rig.remove(1), ANIRA_ERROR_INVALID_STATE);
    ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    const HandlerState one_left(rig);
    EXPECT_EQ(rig.remove(0), ANIRA_ERROR_NOT_FOUND);
    expect_contains(rig.m_message, "variants[0] was removed from the handler before");
    expect_unchanged(rig, one_left);
    EXPECT_EQ(rig.remove(1), ANIRA_ERROR_INVALID_STATE);
    expect_contains(rig.m_message, "variants[1] is the last variant of the handler");
    expect_unchanged(rig, one_left);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_removed, k_ready}));

    // The stream of the variant that is left.
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 2.0F; });
}

// On an unprepared handler a removal has the same refusals, less the selection's (nothing is
// selected), and the variant leaves the pipeline copy: the next prepare builds the handler
// without it, the variants that remain under their own indices, the plans numbered from 0.
TEST(VariantSet, AVariantRemovedFromAnUnpreparedHandlerIsNotBuilt) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    SetRig rig({&one, &two, &four});
    EXPECT_EQ(rig.remove(3), ANIRA_ERROR_NOT_FOUND);
    ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.remove(0), ANIRA_ERROR_NOT_FOUND);
    ASSERT_EQ(rig.remove(2), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.remove(1), ANIRA_ERROR_INVALID_STATE) << "the last variant";
    EXPECT_EQ(rig.m_engine.m_loads.load(), 0);
    EXPECT_EQ(rig.h()->m_pipeline.m_variants.size(), 3U) << "an index left the stage";
    EXPECT_EQ(rig.h()->m_pipeline.num_variants(), 1U);

    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].variant, 1U) << "the variant keeps its index";
    EXPECT_EQ(rows[0].state, k_ready);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U);
    EXPECT_EQ(rig.m_engine.m_loads.load(), 1) << "a removed variant's model was loaded";

    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 2.0F; });

    // An add behind the removals continues behind the highest index the stage has had.
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(one, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 3U);
}

// The rows of a removed variant stay where they were, marked: the report of the removal is a
// new one with every index it had, the report a host took before still reads its own rows, no
// lookup finds the removed plans and no entry selects them. The engine gives the plan's handle
// back and unloads its model, once each, and the pool holds one loaded model fewer. The stream
// of another variant plays through the call; the latency and the entry count do not move. An
// add behind the removal gets a new index, and a prepare behind both builds the variants the
// handler has: their indices kept, the plans numbered anew.
TEST(VariantSet, ARemovedVariantKeepsItsRowsAndGivesItsModelBack) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    const anira::ModelConfig eight = gain_model("8");
    SetRig rig({&one, &two, &four});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira::Core::get_num_loaded_models(), 3U);
    const HandlerState before(rig);
    const std::vector<anira_plan_info> rows_before = rows_of(before.m_report);

    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 4; }));
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;

    // The engine's side, and the pool's.
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 2U) << "the pool kept the removed model";

    // The reports: the old one as it was, the new one with the row marked.
    const anira_plan_report* const report = anira_handler_plan_report(rig.h());
    EXPECT_NE(report, before.m_report);
    EXPECT_EQ(states_of(before.m_report), (std::vector<uint32_t>{k_ready, k_ready, k_ready}));
    EXPECT_EQ(states_of(report), (std::vector<uint32_t>{k_ready, k_removed, k_ready}));
    const std::vector<anira_plan_info> rows = rows_of(report);
    EXPECT_EQ(rows[1].variant, 1U);
    EXPECT_STREQ(rows[1].engine_id, k_engine);
    EXPECT_EQ(rows[1].measured_ms, rows_before.at(1).measured_ms)
        << "a removed row says what it was";
    uint32_t slots = 0;
    EXPECT_EQ(anira_plan_report_slots(report, 1, 1, sizeof(anira_plan_slot), &slots, nullptr),
              ANIRA_OK);
    EXPECT_EQ(slots, 1U);
    // A caller whose header ends before the state field gets its rows without it: the bytes
    // behind its record are not written (room for one row here, so the call says there are
    // more).
    anira_plan_info short_row = ANIRA_PLAN_INFO_INIT;
    short_row.variant = 99;
    short_row.state = 77;
    uint32_t count = 1;
    EXPECT_EQ(anira_plan_report_plans(report,
                                      static_cast<uint32_t>(offsetof(anira_plan_info, state)),
                                      &count,
                                      &short_row),
              ANIRA_INCOMPLETE);
    EXPECT_EQ(count, 3U);
    EXPECT_EQ(short_row.variant, 0U);
    EXPECT_EQ(short_row.state, 77U) << "a field behind the caller's header was written";
    // So does a caller whose header ends before the hook times: it reads the state, and the
    // three fields behind its record keep what they held.
    anira_plan_info shorter_row = ANIRA_PLAN_INFO_INIT;
    shorter_row.state = 77;
    shorter_row.before_inference_ms = 7.0;
    shorter_row.after_inference_ms = 8.0;
    shorter_row.hook_source = 99;
    shorter_row.execution = 66;
    count = 1;
    EXPECT_EQ(anira_plan_report_plans(
                  report,
                  static_cast<uint32_t>(offsetof(anira_plan_info, before_inference_ms)),
                  &count,
                  &shorter_row),
              ANIRA_INCOMPLETE);
    EXPECT_EQ(count, 3U);
    EXPECT_EQ(shorter_row.state, k_ready);
    EXPECT_EQ(shorter_row.before_inference_ms, 7.0) << "a field behind the header was written";
    EXPECT_EQ(shorter_row.after_inference_ms, 8.0) << "a field behind the header was written";
    EXPECT_EQ(shorter_row.hook_source, 99U) << "a field behind the header was written";
    EXPECT_EQ(shorter_row.execution, 66U) << "a field behind the header was written";

    // No lookup finds a removed plan and no entry selects one; the others are found as ever.
    uint32_t plan = 99;
    EXPECT_EQ(find_variant(report, 1, &plan), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(plan, 99U);
    EXPECT_EQ(find_variant(report, 2, &plan), ANIRA_OK);
    EXPECT_EQ(plan, 2U);
    EXPECT_EQ(find_variant(before.m_report, 1, &plan), ANIRA_OK)
        << "the earlier report is as it was";
    EXPECT_EQ(anira_handler_set_plan(rig.h(), 1), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "a refused selection moved the plan";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_ERROR_NOT_FOUND) << "the refusal is recorded";
    EXPECT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U);

    // What does not move, and the two tables' one index space.
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), before.m_latency);
    EXPECT_EQ(anira_handler_num_entries(rig.h()), before.m_entries);
    {
        // The session is not held beyond these lines: a prepare below replaces it, and a
        // reference here would keep its loaded models alive.
        const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
        ASSERT_EQ(session->m_plans.size(), 3U);
        EXPECT_EQ(session->m_plans[1], nullptr);
    }
    EXPECT_EQ(rig.h()->m_plans.size(), 3U);
    EXPECT_FALSE(rig.h()->m_pipeline.has_variant(1));
    EXPECT_TRUE(rig.h()->m_pipeline.m_variants.at(1).m_models.empty())
        << "the removed variant's config is still held";

    // The stream played through the removal, and switches to the third variant by its index.
    driver.stop();
    ASSERT_TRUE(driver.wait());
    const size_t switched_at = driver.done();
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 2), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 2U);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver,
                  [switched_at](size_t chunk) { return chunk < switched_at ? 1.0F : 4.0F; });

    // An add behind the removal: a new index, the rows appended behind the marked one.
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(eight, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 3U) << "a removed variant's index was given out again";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_removed, k_ready, k_ready}));
    EXPECT_EQ(anira_test::session_of(rig.h())->m_plans.size(), 4U);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 3U);

    // A prepare behind both: three variants under their indices, three plans from 0.
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> prepared = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(prepared.size(), 3U);
    EXPECT_EQ(prepared[0].variant, 0U);
    EXPECT_EQ(prepared[1].variant, 2U);
    EXPECT_EQ(prepared[2].variant, 3U);
    for (const anira_plan_info& row : prepared) { EXPECT_EQ(row.state, k_ready); }
    EXPECT_EQ(anira_test::session_of(rig.h())->m_plans.size(), 3U);
    EXPECT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_ERROR_NOT_FOUND);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 3), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 2U);
    EXPECT_EQ(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load(), 3);
    EXPECT_EQ(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load(), 3);
}

// A removal of the first variant leaves the handler on the variants behind it: the stream's
// form is the handler's own (the slot signature, the ports), an add is compared with the first
// variant the handler still has and named after it in a refusal, and a prepare takes that
// variant's defaults for its initial plan.
TEST(VariantSet, TheFirstVariantCanBeRemoved) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    SetRig rig({&one, &two});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t chunk) { return chunk < 3 ? 1.0F : 2.0F; });

    uint32_t variant = 99;
    const anira::ModelConfig other_hop = gain_model("4", static_cast<int64_t>(k_hop) / 2);
    EXPECT_EQ(rig.add(other_hop, &variant), ANIRA_ERROR_CONFIG);
    expect_contains(rig.m_message, "variants[2]: input slot 0 'in'");
    expect_contains(rig.m_message, "in variants[1]; every variant");
    ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 2U);

    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].variant, 1U);
    EXPECT_EQ(rows[1].variant, 2U);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U);
    BackgroundDriver again(rig.h(), k_hop);
    again.step(3);
    ASSERT_TRUE(again.wait());
    expect_stream(again, [](size_t /*chunk*/) { return 2.0F; });
}

// A model that another handler still runs stays loaded when a removal lets it go, and so does
// one another variant of the same handler runs: the engine's unprepare runs for the removed
// plan's handle, its unload only with the model's last plan.
TEST(VariantSet, ARemovalLeavesAModelThatAnotherPlanStillRuns) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one, &two, &two});
    anira_handler* const second = rig.second_handler();
    ASSERT_NE(second, nullptr);
    const anira::ContractHandle contract = set_contract();
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_prepare(second, contract.native(), &err), ANIRA_OK) << err.message;
    // Two models for six plans: the two handlers, and the two variants of one model, share.
    ASSERT_EQ(rig.m_engine.m_loads.load(), 2);
    ASSERT_EQ(rig.m_engine.m_prepares.load(), 6);
    ASSERT_EQ(anira::Core::get_num_loaded_models(), 2U);

    // The second variant's model is the third variant's too, and the second handler's.
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
    // The last plan of the model in this handler: the second handler still runs it.
    ASSERT_EQ(rig.remove(2), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 2);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 2U);

    // The second handler lets its two plans of the model go: with the last one it unloads.
    ASSERT_EQ(anira_handler_remove_variant(second, 2, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
    ASSERT_EQ(anira_handler_remove_variant(second, 1, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 4);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 1U);

    // Both handlers still play the model they kept.
    BackgroundDriver driver(rig.h(), k_hop);
    BackgroundDriver second_driver(second, k_hop);
    driver.step(3);
    second_driver.step(3);
    ASSERT_TRUE(driver.wait());
    ASSERT_TRUE(second_driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
    expect_stream(second_driver, [](size_t /*chunk*/) { return 1.0F; });
}

// A chunk in flight on a removed variant is delivered, and the removal waits for it: with one
// inference of the variant held inside its engine, the call marks the rows, takes the plan out
// of the table and then stays where it is, the plan's handle and model untouched, until the
// inference returns. Then the engine's unprepare and unload run, once each, the call returns,
// and the held chunk comes out of the stream as its model computed it.
TEST(VariantSet, AChunkInFlightOnARemovedVariantIsDeliveredAndWaitedFor) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one, &two});
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    const size_t latency = anira_handler_get_latency(rig.h(), 0);

    // One chunk on the second variant, held inside its engine; the selection back on the
    // first, so the variant may go.
    std::atomic<bool> returned{false};
    anira_status status = ANIRA_ERROR_INTERNAL;
    HeldCallScope held(rig.m_engine);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    rig.m_engine.close(2.0F);
    ASSERT_EQ(push_hop(rig.h(), 1), ANIRA_OK);
    ASSERT_TRUE(wait_for([&rig] { return rig.m_engine.held_of(2.0F) == 1; }));
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 0), ANIRA_OK);

    held.run_control([&] {
        status = anira_handler_remove_variant(rig.h(), 1, nullptr);
        returned.store(true, std::memory_order_release);
    });
    // The rows are marked ahead of the wait: the report says so while the call is inside.
    ASSERT_TRUE(wait_for([&rig] {
        return states_of(anira_handler_plan_report(rig.h())) ==
               std::vector<uint32_t>{k_ready, k_removed};
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(returned.load(std::memory_order_acquire))
        << "the removal returned while an inference of the variant runs";
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 0) << "the handle went back under a running call";
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 0);
    EXPECT_EQ(anira_handler_set_plan(rig.h(), 1), ANIRA_ERROR_NOT_FOUND);

    rig.m_engine.open(2.0F);
    held.join_control();
    EXPECT_EQ(status, ANIRA_OK);
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), 1);

    // The held chunk is in the stream: the latency's silence, then the hop times its factor.
    ASSERT_TRUE(wait_for([&] { return anira_test::available(rig.h()) >= latency + k_hop; }));
    pop_latency(rig.h());
    const std::vector<float> out = pop_hop(rig.h());
    const std::vector<float> in = anira_test::ramp(1, k_hop);
    for (size_t i = 0; i < k_hop; ++i) { ASSERT_EQ(out[i], in[i] * 2.0F) << "sample " << i; }
}

// A _wait twin that is inside its wait holds its read lease on the plan table, and a removal
// waits for the lease, whatever the twin waits for: an entry inside its call may still stamp a
// chunk from the table it read. With the driver thread parked inside
// anira_handler_process_wait on a block of the OTHER variant (no chunk of the removed one is
// in flight), the removal stays inside until the twin returns.
TEST(VariantSet, ARemovalWaitsForAWaitTwinInsideItsCall) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one, &two});
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop, BackgroundDriver::Entry::ProcessWait);
    driver.step(3);
    ASSERT_TRUE(driver.wait());

    std::atomic<bool> returned{false};
    anira_status status = ANIRA_ERROR_INTERNAL;
    HeldCallScope held(rig.m_engine);
    rig.m_engine.close(1.0F);
    driver.step(1);
    ASSERT_TRUE(wait_for([&] { return rig.m_engine.held_of(1.0F) == 1 && driver.inside_call(); }));

    held.run_control([&] {
        status = anira_handler_remove_variant(rig.h(), 1, nullptr);
        returned.store(true, std::memory_order_release);
    });
    ASSERT_TRUE(wait_for([&rig] {
        return states_of(anira_handler_plan_report(rig.h())) ==
               std::vector<uint32_t>{k_ready, k_removed};
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(returned.load(std::memory_order_acquire))
        << "the removal did not wait for an entry of the driver thread inside its call";
    EXPECT_TRUE(driver.inside_call());
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 0);
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), 0) << "no chunk of the removed variant was in flight";

    rig.m_engine.open(1.0F);
    held.join_control();
    EXPECT_EQ(status, ANIRA_OK);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
}

// A driver thread that never calls again holds no removal back. An exclusive handler runs its
// chunks one at a time, each dispatched when the one before it is done, and a chunk whose turn
// has come is otherwise sent off by the driver thread's next call: the removal keeps that
// chain moving itself. Three chunks of the variant are pushed and the driver thread stops;
// the removal returns once the three ran, and they are delivered when the stream is read.
TEST(VariantSet, ADriverThreadThatNeverRunsDoesNotPinARemoval) {
    const anira::ModelConfig one = state_model("1");
    const anira::ModelConfig three = state_model("3");
    SetRig rig({&one, &three});
    rig.m_engine.m_stateful = true;
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    const size_t latency = anira_handler_get_latency(rig.h(), 0);

    std::atomic<bool> returned{false};
    anira_status status = ANIRA_ERROR_INTERNAL;
    HeldCallScope held(rig.m_engine);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    rig.m_engine.close(3.0F);
    for (size_t hop = 1; hop <= 3; ++hop) { ASSERT_EQ(push_hop(rig.h(), hop), ANIRA_OK); }
    ASSERT_TRUE(wait_for([&rig] { return rig.m_engine.held_of(3.0F) == 1; }));
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 0), ANIRA_OK);

    held.run_control([&] {
        status = anira_handler_remove_variant(rig.h(), 1, nullptr);
        returned.store(true, std::memory_order_release);
    });
    ASSERT_TRUE(wait_for([&rig] {
        return states_of(anira_handler_plan_report(rig.h())) ==
               std::vector<uint32_t>{k_ready, k_removed};
    }));
    // No entry of the handler is called from here until the removal has returned.
    rig.m_engine.open(3.0F);
    ASSERT_TRUE(wait_for([&returned] { return returned.load(std::memory_order_acquire); }))
        << "the removal waits for a call of the driver thread";
    held.join_control();
    EXPECT_EQ(status, ANIRA_OK);
    EXPECT_EQ(rig.m_engine.calls_of(3.0F), 3) << "a chunk in flight was not run";
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);

    // The three chunks are in the stream: the state grew by the variant's factor per chunk.
    ASSERT_TRUE(wait_for([&] { return anira_test::available(rig.h()) >= latency + (3 * k_hop); }));
    pop_latency(rig.h());
    for (size_t hop = 0; hop < 3; ++hop) {
        const std::vector<float> out = pop_hop(rig.h());
        const std::vector<float> in = anira_test::ramp(hop + 1, k_hop);
        const float state = 3.0F * static_cast<float>(hop + 1);
        for (size_t i = 0; i < k_hop; ++i) { ASSERT_EQ(out[i], in[i] * state) << "hop " << hop; }
    }
}

// The callbacks of a removal (an engine's unprepare, its unload) run beside the playing stream
// on the calling thread: a control entry called from one is refused, a Static entry works (it
// is legal on any thread), and the removal completes.
TEST(VariantSet, ARemovalRefusesControlEntriesFromItsCallbacks) {
    const anira::ModelConfig one = static_model("1");
    const anira::ModelConfig two = static_model("2");
    SetRig rig({&one, &two});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);

    struct Seen {
        anira_status m_remove = ANIRA_OK;
        anira_status m_add = ANIRA_OK;
        anira_status m_prepare = ANIRA_OK;
        anira_status m_set_static = ANIRA_OK;
        uint32_t m_entries = 0;
        int m_calls = 0;
    };
    Seen seen;
    float written = 9.0F;
    const std::array<int64_t, 1> shape{1};
    const anira::ContractHandle contract = set_contract();
    rig.m_engine.m_on_unprepare = [&] {
        ++seen.m_calls;
        seen.m_remove = anira_handler_remove_variant(rig.h(), 0, nullptr);
        uint32_t index = 0;
        seen.m_add = anira_handler_add_variant(rig.h(), two.native(), &index, nullptr);
        seen.m_prepare = anira_handler_prepare(rig.h(), contract.native(), nullptr);
        const anira_tensor gain = anira_test::whole_f32(&written, shape);
        seen.m_set_static = anira_handler_set_static_input(rig.h(), 1, &gain);
        seen.m_entries = anira_handler_num_entries(rig.h());
    };
    const uint32_t entries = anira_handler_num_entries(rig.h());
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    rig.m_engine.m_on_unprepare = nullptr;
    EXPECT_EQ(seen.m_calls, 1);
    EXPECT_EQ(seen.m_remove, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_add, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_prepare, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(seen.m_set_static, ANIRA_OK);
    EXPECT_EQ(seen.m_entries, entries) << "the getters answer inside a removal's callback";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    EXPECT_EQ(rig.h()->m_pipeline.num_variants(), 1U);

    const size_t done = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done + 3; }));
    driver.stop();
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
}

// A selection entry that read the plan rows while a variant's plans were ready may store one
// of them when the removal is past its refusal: the removal waits for every such entry (its
// read lease on the rows) and then moves a selection it finds on a removed plan to the first
// ready one, with one Warning. The racing entry is played by the test: it holds a read lease on
// the rows, lets the removal publish the marked rows and wait, stores the removed plan as the
// selection the way anira_handler_set_plan stores inside its lease, and gives the lease back.
TEST(VariantSet, ASelectionThatRacedARemovalIsMovedToTheFirstReadyPlan) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two, &four}, nullptr, ANIRA_LOG_WARNING);
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_set_plan(rig.h(), 2), ANIRA_OK);

    std::atomic<bool> returned{false};
    anira_status status = ANIRA_ERROR_INTERNAL;
    HeldCallScope held(rig.m_engine);
    {
        const auto lease = rig.h()->m_plan_row_reader.claim();
        if (!lease.has_value()) {
            FAIL() << "no free reader slot on an idle handler";
            return;
        }
        held.run_control([&] {
            status = anira_handler_remove_variant(rig.h(), 1, nullptr);
            returned.store(true, std::memory_order_release);
        });
        ASSERT_TRUE(wait_for([&rig] {
            return states_of(anira_handler_plan_report(rig.h())) ==
                   std::vector<uint32_t>{k_ready, k_removed, k_ready};
        }));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        EXPECT_FALSE(returned.load(std::memory_order_acquire))
            << "the removal did not wait for a selection entry inside its call";
        EXPECT_EQ(rig.m_engine.m_unprepares.load(), 0);
        // The store of the entry that raced: plan 1 was ready in the rows this lease holds.
        EXPECT_EQ(lease->data().m_rows.at(1).state, k_ready);
        rig.h()->m_selected_plan.store(1, std::memory_order_relaxed);
    }
    held.join_control();
    EXPECT_EQ(status, ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the first ready plan";
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    anira_drain_log();
#ifdef ENABLE_LOGGING
    const char* warning =
        "anira_handler_remove_variant: plan 1 of variants[1] was selected while the variant was "
        "being removed; the selection moves to plan 0, the first ready plan";
    EXPECT_EQ(anira_test::count_records(collector, warning, "native"), 1U);
#endif

    // The stream runs the plan the selection was moved to.
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A selection that races a removal ends on a ready plan. Two threads hammer the selection
// entries with every index and every variant the handler has had while this one adds a variant
// and removes it again, round after round, beside a free-running stream. A removal that finds
// its variant selected is refused and tried again; one that goes through leaves the selection
// on a plan that is ready, whatever the hammers stored in between; the stream never breaks.
TEST(VariantSet, ASelectionHammerAgainstRemovalsEndsOnAReadyPlan) {
    constexpr uint32_t k_rounds = 20;
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract(0)), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);

    std::atomic<bool> stop{false};
    std::atomic<uint32_t> num_rows{1};
    std::atomic<int> unexpected{0};
    const auto hammer = [&](uint32_t seed) {
        uint32_t next = seed;
        while (!stop.load(std::memory_order_acquire)) {
            const uint32_t rows = num_rows.load(std::memory_order_acquire);
            const uint32_t index = next++ % (rows + 1);
            const anira_status status = (next % 3 == 0) ? anira_handler_set_variant(rig.h(), index)
                                                        : anira_handler_set_plan(rig.h(), index);
            // A ready plan, a removed one, an index the table does not have, another selection
            // entry inside the handler.
            if (status != ANIRA_OK && status != ANIRA_ERROR_NOT_FOUND &&
                status != ANIRA_ERROR_CONFIG && status != ANIRA_ERROR_CONCURRENT_CALL) {
                unexpected.fetch_add(1);
            }
        }
    };
    std::thread first(hammer, 0U);
    std::thread second(hammer, 7U);

    const auto selection_is_ready = [&rig] {
        const std::vector<uint32_t> states = states_of(anira_handler_plan_report(rig.h()));
        const uint32_t selected = anira_handler_get_plan(rig.h());
        return selected < states.size() && states[selected] == k_ready;
    };
    int not_ready = 0;
    // The rounds in a function of their own: a failed assertion ends them alone, and the hammers
    // are stopped and joined behind them (a joinable std::thread would abort the binary).
    const auto rounds = [&] {
        for (uint32_t round = 0; round < k_rounds; ++round) {
            uint32_t variant = 0;
            ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
            ASSERT_EQ(variant, round + 1);
            num_rows.store(variant + 1, std::memory_order_release);
            // The hammers select the new plan now and then: the removal is refused while they do.
            anira_status status = ANIRA_ERROR_INVALID_STATE;
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (status == ANIRA_ERROR_INVALID_STATE &&
                   std::chrono::steady_clock::now() < deadline) {
                status = rig.remove(variant);
            }
            ASSERT_EQ(status, ANIRA_OK) << rig.m_message;
            // Behind a removal that returned, every plan a hammer can still store is a ready one.
            if (!selection_is_ready()) { ++not_ready; }
        }
    };
    rounds();
    stop.store(true, std::memory_order_release);
    first.join();
    second.join();
    if (::testing::Test::HasFatalFailure()) { return; }
    EXPECT_EQ(not_ready, 0) << "a selection was left on a removed plan";
    EXPECT_EQ(unexpected.load(), 0);
    EXPECT_TRUE(selection_is_ready());
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the one ready plan";

    driver.stop();
    ASSERT_TRUE(driver.wait());
    driver.expect_continuous();
    for (const float factor : driver.factors()) {
        ASSERT_TRUE(factor == 0.0F || factor == 1.0F || factor == 2.0F) << factor;
    }
    EXPECT_EQ(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 1U);
}

// ==== the hook times of an added plan =========================================================

// The pass of an add does not call the processor, so it measures the engine alone; the row of
// the added plan reports that time plus what the processor's two inference hooks took at the
// last prepare, the two times as the handler's own rows have them, marked as an estimate. The
// figure the core keeps for the added model is the engine's alone: a handler without the
// processor reuses it and reports no hook time, and the added row is that figure plus both
// estimates, in its measured time, its median and its real-time factor.
TEST(VariantSet, AnAddedPlansFigureIsItsPassPlusTheHookTimesOfTheLastPrepare) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    SetRig rig({&one}, &processor);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const anira_plan_info prepared = rows_of(anira_handler_plan_report(rig.h())).at(0);
    ASSERT_EQ(prepared.hook_source, k_hooks_measured);
    ASSERT_GE(prepared.before_inference_ms, k_spin_before_ms);
    ASSERT_GE(prepared.after_inference_ms, k_spin_after_ms);

    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), static_cast<int>(k_warmup)) << "the add's own pass";
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[0].hook_source, k_hooks_measured) << "the prepared plan's row moved";
    EXPECT_EQ(rows[0].measured_ms, prepared.measured_ms);
    const anira_plan_info& added = rows[1];
    EXPECT_EQ(added.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(added.warmup_iterations, k_warmup);
    EXPECT_EQ(added.hook_source, k_hooks_estimated);
    EXPECT_EQ(added.before_inference_ms, prepared.before_inference_ms);
    EXPECT_EQ(added.after_inference_ms, prepared.after_inference_ms);
    EXPECT_EQ(added.execution, static_cast<uint32_t>(ANIRA_EXECUTION_WORKER));
    EXPECT_EQ(added.budget_ms, k_budget_ms) << "an explicit budget is every plan's";

    SetRig plain({&two});
    ASSERT_EQ(plain.prepare(set_contract()), ANIRA_OK) << plain.m_message;
    EXPECT_EQ(plain.m_engine.calls_of(2.0F), 0) << "the figure of the add's pass is not reused";
    const anira_plan_info engine_alone = rows_of(anira_handler_plan_report(plain.h())).at(0);
    EXPECT_EQ(engine_alone.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(engine_alone.hook_source, k_hooks_none) << "the estimate reached the index";
    EXPECT_EQ(engine_alone.before_inference_ms, 0.0);
    EXPECT_EQ(engine_alone.after_inference_ms, 0.0);
    const double hooks_ms = prepared.before_inference_ms + prepared.after_inference_ms;
    EXPECT_DOUBLE_EQ(added.measured_ms, engine_alone.measured_ms + hooks_ms);
    EXPECT_DOUBLE_EQ(added.median_ms, engine_alone.median_ms + hooks_ms);
    EXPECT_GE(added.measured_ms, k_spin_before_ms + k_spin_after_ms);
    EXPECT_DOUBLE_EQ(added.rt_factor,
                     added.measured_ms * k_rate / (1000.0 * static_cast<double>(k_hop)))
        << "the real-time factor follows the sum";
    EXPECT_GT(added.rt_factor, engine_alone.rt_factor);
}

// Under a measured budget the added plan's budget is its figure, the hooks' estimate included.
TEST(VariantSet, UnderAMeasuredBudgetAnAddedPlansBudgetHoldsTheHooksEstimate) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    SetRig rig({&one}, &processor);
    anira::ContractHandle measured(anira::Hard{.host_block_min = static_cast<double>(k_hop),
                                               .host_block_max = static_cast<double>(k_hop),
                                               .host_rate = k_rate,
                                               .budget = anira::Budget::measured()});
    measured.hard_warmup(ANIRA_WARMUP_FIXED, k_warmup);
    ASSERT_EQ(rig.prepare(measured), ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].hook_source, k_hooks_estimated);
    EXPECT_GE(rows[1].measured_ms, k_spin_before_ms + k_spin_after_ms);
    EXPECT_DOUBLE_EQ(rows[1].budget_ms, rows[1].measured_ms);
    EXPECT_DOUBLE_EQ(rows[0].budget_ms, rows[0].measured_ms);
}

// A model whose figure an earlier prepare measured with the same hooks needs no estimate: the
// add reuses that figure as it is, hook times included, and runs no pass.
TEST(VariantSet, AnAddUnderAFigureMeasuredWithTheHooksReusesItUnestimated) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    SetRig first({&one, &two}, &processor);
    ASSERT_EQ(first.prepare(set_contract()), ANIRA_OK) << first.m_message;
    const std::vector<anira_plan_info> measured = rows_of(anira_handler_plan_report(first.h()));
    ASSERT_EQ(measured.size(), 2U);
    ASSERT_EQ(measured[1].hook_source, k_hooks_measured);

    SetRig rig({&one}, &processor);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), 0) << "the add ran a pass";
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(rows[1].hook_source, k_hooks_reused);
    EXPECT_EQ(rows[1].measured_ms, measured[1].measured_ms) << "an estimate was added";
    EXPECT_EQ(rows[1].median_ms, measured[1].median_ms);
    EXPECT_EQ(rows[1].before_inference_ms, measured[1].before_inference_ms);
    EXPECT_EQ(rows[1].after_inference_ms, measured[1].after_inference_ms);
}

// Nothing is estimated where no ready row of the handler has hook times: without a processor,
// under a processor that fills a phase of the driver thread alone, and under a contract
// without a warm-up, whose rows are unmeasured whatever the processor fills.
TEST(VariantSet, AnAddWithoutHookTimesToTakeEstimatesNothing) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const auto added_row = [&](SetRig& rig, const anira::ContractHandle& contract) {
        EXPECT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
        uint32_t variant = 0;
        EXPECT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
        const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
        return rows.size() == 2 ? rows[1] : anira_plan_info{};
    };
    {
        ASSERT_TRUE(anira_test::fresh_core());
        SetRig rig({&one});
        const anira_plan_info added = added_row(rig, set_contract());
        EXPECT_GT(added.measured_ms, 0.0);
        EXPECT_EQ(added.hook_source, k_hooks_none) << "no processor";
        EXPECT_EQ(added.before_inference_ms, 0.0);
        EXPECT_EQ(added.after_inference_ms, 0.0);
    }
    {
        ASSERT_TRUE(anira_test::fresh_core());
        StampRecorder recorder;
        const anira_processor_desc processor = stamp_processor(recorder);
        SetRig rig({&one}, &processor);
        const anira_plan_info added = added_row(rig, set_contract());
        EXPECT_GT(added.measured_ms, 0.0);
        EXPECT_EQ(added.hook_source, k_hooks_none) << "pre_process alone";
        EXPECT_EQ(added.before_inference_ms, 0.0);
        EXPECT_EQ(added.after_inference_ms, 0.0);
    }
    {
        ASSERT_TRUE(anira_test::fresh_core());
        const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
        SetRig rig({&one}, &processor);
        const anira_plan_info added = added_row(rig, set_contract(0));
        EXPECT_EQ(rig.m_engine.calls_of(2.0F), 0);
        EXPECT_EQ(added.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
        EXPECT_EQ(added.hook_source, k_hooks_none) << "no warm-up";
        EXPECT_EQ(added.measured_ms, 0.0);
        EXPECT_EQ(added.before_inference_ms, 0.0);
        EXPECT_EQ(added.after_inference_ms, 0.0);
    }
}

// The estimate is taken from the rows that are ready, whatever their hook times come from: once
// the variant the prepare measured is removed, the next add takes the times of the added row
// that is left (an estimate of the same prepare), and never those of the removed row. White
// box: the removed row's times are made the largest by far in the handler's own table, which a
// host never sees (a report's rows are copies), so an estimate that read it would show.
TEST(VariantSet, AnAddBehindARemovalTakesItsEstimateFromTheReadyRows) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    const anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    SetRig rig({&one}, &processor);
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(variant, 1U);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    const std::vector<anira_plan_info> before = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(before.size(), 2U);
    ASSERT_EQ(before[0].state, k_removed);
    ASSERT_EQ(before[1].hook_source, k_hooks_estimated);
    ASSERT_EQ(rig.h()->m_plans.size(), 2U);
    rig.h()->m_plans[0].m_info.before_inference_ms = 1000.0;
    rig.h()->m_plans[0].m_info.after_inference_ms = 1000.0;

    ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(variant, 2U);
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(rows[2].hook_source, k_hooks_estimated);
    EXPECT_EQ(rows[2].before_inference_ms, before[1].before_inference_ms);
    EXPECT_EQ(rows[2].after_inference_ms, before[1].after_inference_ms);
    EXPECT_GE(rows[2].before_inference_ms, k_spin_before_ms);
    EXPECT_GE(rows[2].after_inference_ms, k_spin_after_ms);
}

// ==== the loop ================================================================================

// Add, select, remove, fifty times beside a free-running stream: every round adds a variant,
// moves the stream to it and removes the one the stream ran before, whose chunks may still be
// in flight. The stream never breaks and ends on the last variant; every load has its unload
// and every prepare its unprepare but the playing plan's; the two tables keep one index space,
// fifty entries of it empty. (The factors are powers of two: exact however long the ramp runs.)
TEST(VariantSet, VariantsAddedSelectedAndRemovedBesideAFreeRunningStream) {
    constexpr uint32_t k_rounds = 50;
    constexpr std::array<float, 7> k_factors{1.0F, 2.0F, 4.0F, 8.0F, 16.0F, 32.0F, 64.0F};
    const anira::ModelConfig one = gain_model("1");
    SetRig rig({&one});
    ASSERT_EQ(rig.prepare(set_contract()), ANIRA_OK) << rig.m_message;
    const uint32_t latency = anira_handler_get_latency(rig.h(), 0);
    const uint32_t entries = anira_handler_num_entries(rig.h());
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);

    float last_factor = 1.0F;
    for (uint32_t round = 0; round < k_rounds; ++round) {
        last_factor = static_cast<float>(2U << (round % 6));
        const std::string factor = std::to_string(2U << (round % 6));
        const anira::ModelConfig model = gain_model(factor.c_str());
        uint32_t variant = 0;
        ASSERT_EQ(rig.add(model, &variant), ANIRA_OK) << "round " << round << ": " << rig.m_message;
        ASSERT_EQ(variant, round + 1);
        ASSERT_EQ(anira_handler_set_variant(rig.h(), variant), ANIRA_OK) << "round " << round;
        ASSERT_EQ(rig.remove(round), ANIRA_OK) << "round " << round << ": " << rig.m_message;
        // The block running now may have formed its chunk before the switch (the removal waits
        // for that chunk's inference, not for the driver to collect it): the next block's chunk
        // is the first of the new variant, and its output comes the latency later.
        const size_t until = driver.done() + 2 + driver.latency_blocks();
        ASSERT_TRUE(wait_for([&] { return driver.done() >= until; })) << "round " << round;
    }
    driver.stop();
    ASSERT_TRUE(driver.wait());
    driver.expect_continuous();
    float last = 0.0F;
    for (const float factor : driver.factors()) {
        if (factor == 0.0F) { continue; }  // the latency's silence
        ASSERT_TRUE(std::ranges::find(k_factors, factor) != k_factors.end()) << factor;
        last = factor;
    }
    EXPECT_EQ(last, last_factor) << "the stream ends on the last variant";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), k_rounds);
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), latency);
    EXPECT_EQ(anira_handler_num_entries(rig.h()), entries);

    const std::vector<uint32_t> states = states_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(states.size(), k_rounds + 1);
    for (uint32_t plan = 0; plan < k_rounds; ++plan) { ASSERT_EQ(states[plan], k_removed) << plan; }
    EXPECT_EQ(states[k_rounds], k_ready);
    const std::shared_ptr<SessionElement> session = anira_test::session_of(rig.h());
    ASSERT_EQ(session->m_plans.size(), k_rounds + 1);
    for (uint32_t plan = 0; plan < k_rounds; ++plan) { ASSERT_EQ(session->m_plans[plan], nullptr); }
    EXPECT_NE(session->m_plans[k_rounds], nullptr);
    EXPECT_EQ(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_loads.load(), static_cast<int>(k_rounds) + 1);
    EXPECT_EQ(anira::Core::get_num_loaded_models(), 1U);
    EXPECT_EQ(rig.h()->m_reports.size(), (2U * k_rounds) + 1) << "a report per control call";
}

// ==== beside an inline stream =================================================================

namespace {

/// The verdict of an inline plan whose host block is one hop (its inline load is its real-time
/// factor) at the driver ratio inline resolves an unset one to, 0.5.
uint32_t inline_verdict_of(double rt_factor) {
    if (rt_factor >= 1.0) { return static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME); }
    if (rt_factor < 0.5) { return static_cast<uint32_t>(ANIRA_RT_COMFORTABLE); }
    return static_cast<uint32_t>(ANIRA_RT_MARGINAL);
}

/// gain_model(factor) with a second entry, `second_factor` on k_second_engine: two backends of
/// one variant.
anira::ModelConfig two_backend_model(const char* factor, const char* second_factor) {
    anira::ModelConfig model = gain_model(factor);
    model.add_model_path(k_second_engine, second_factor);
    return model;
}

/// What the add of a handler whose inline execution auto chose warns about a plan auto would not
/// have chosen inline for.
constexpr const char* k_auto_would_not =
    "runs inline, the execution ANIRA_EXECUTION_AUTO chose at the last prepare, which it would not "
    "choose for its plan";

/// set_contract() under ANIRA_EXECUTION_AUTO with the driver ratio `driver_ratio` (unset: 0.5
/// once auto takes inline), at the sample rate `rate`.
anira::ContractHandle auto_contract(double driver_ratio = ANIRA_DRIVER_RATIO_AUTO,
                                    double rate = k_rate) {
    anira::ContractHandle contract = set_contract(k_warmup, rate);
    contract.hard_execution(ANIRA_EXECUTION_AUTO);
    contract.hard_driver_ratio(driver_ratio);
    return contract;
}

/// The Warning records of one add, read behind it: the add's record of the plans auto would not
/// have chosen inline for (empty when there is none), and how many records about engines without
/// ANIRA_ENGINE_FLAG_REALTIME_SAFE it wrote.
struct AddRecords {
    std::string m_auto;
    size_t m_unpromised = 0;
};

AddRecords add_records(SetRig& rig, RecordCollector& collector, const anira::ModelConfig& model) {
    const size_t auto_before = anira_test::count_records(collector, k_auto_would_not, "native");
    const char* unpromised = "anira_handler_add_variant: execution inline on ";
    const size_t unpromised_before = anira_test::count_records(collector, unpromised, "native");
    uint32_t variant = 0;
    EXPECT_EQ(rig.add(model, &variant), ANIRA_OK) << rig.m_message;
    anira_drain_log();
    AddRecords records;
    records.m_unpromised =
        anira_test::count_records(collector, unpromised, "native") - unpromised_before;
    const size_t auto_now = anira_test::count_records(collector, k_auto_would_not, "native");
    EXPECT_LE(auto_now - auto_before, 1U) << "one record per add";
    if (auto_now > auto_before) {
        const std::string head = "anira_handler_add_variant: variants[" + std::to_string(variant) +
                                 "] " + k_auto_would_not;
        records.m_auto = anira_test::find_record(collector, head.c_str(), "native").m_message;
    }
    return records;
}

/// What reentering_control_calls() calls on its handler from inside a driver-thread entry, or
/// from inside a chunk on an inference thread, once it is armed, and what it got back.
struct ControlReentry {
    anira_handler* m_handler = nullptr;
    const anira::ModelConfig* m_model = nullptr;
    const anira::ContractHandle* m_contract = nullptr;
    std::atomic<bool> m_armed{false};
    std::atomic<bool> m_done{false};
    /// Select variants[0] first (anira_handler_set_variant, legal from a hook), so that the
    /// removed variants[1] is the running chunk's own and no longer the selected one: #307's case.
    bool m_unselect_removed = false;
    std::thread::id m_thread;  ///< the thread the armed call ran on
    anira_status m_remove = ANIRA_OK;
    anira_status m_add = ANIRA_OK;
    anira_status m_prepare = ANIRA_OK;
    std::string m_message;  ///< of the removal
};

/// A processor's inference hook (before_inference or after_inference) that, armed, calls the four
/// control entries of its handler once: anira_handler_remove_variant (variants[1]; under
/// m_unselect_removed behind a selection of variants[0]), anira_handler_add_variant,
/// anira_handler_prepare and anira_handler_destroy, on the thread that runs the inference. An
/// engine's process calls it too (SetEngine::m_on_process).
anira_status ANIRA_CALL reentering_control_calls(const anira_processor_ctx* /*ctx*/,
                                                 void* /*prepared*/,
                                                 void* user_data) noexcept {
    auto& reentry = *static_cast<ControlReentry*>(user_data);
    if (!reentry.m_armed.exchange(false)) { return ANIRA_OK; }
    // Unsafe on purpose: the refusals make their messages on this thread.
    const anira_test::RtsanDisabled unchecked;
    reentry.m_thread = std::this_thread::get_id();
    if (reentry.m_unselect_removed) {
        EXPECT_EQ(anira_handler_set_variant(reentry.m_handler, 0), ANIRA_OK);
    }
    anira_error err = ANIRA_ERROR_INIT;
    reentry.m_remove = anira_handler_remove_variant(reentry.m_handler, 1, &err);
    reentry.m_message = err.message;
    uint32_t variant = 0;
    reentry.m_add =
        anira_handler_add_variant(reentry.m_handler, reentry.m_model->native(), &variant, nullptr);
    reentry.m_prepare =
        anira_handler_prepare(reentry.m_handler, reentry.m_contract->native(), nullptr);
    anira_handler_destroy(reentry.m_handler);
    reentry.m_done.store(true);
    return ANIRA_OK;
}

}  // namespace

// A variant joins a stream that runs its inferences on the driver thread, and the first one
// leaves it, while the stream plays, on a context without an inference thread: the add's pass
// runs inside the call on the calling thread, on an executor of the plan's own (a live prepare
// with ANIRA_PREPARE_OWN_EXECUTOR) over a load without shared slots, and the new row says the
// handler's execution, one inference at a time, and the inline verdict of its figure. The stream
// never misses through the add, the switch and the removal; every inference of the stream ran on
// the driver thread, the passes on this one; the latency and the entry count do not move.
TEST(VariantSet, AVariantJoinsAnInlineStreamAndTheFirstLeavesIt) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&one}, nullptr, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    ASSERT_EQ(rig.prepare(inline_contract()), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(rig.m_engine.home_calls_of(1.0F), static_cast<int>(k_warmup))
        << "the prepare's pass on the preparing thread";
    const HandlerState before(rig);

    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 8; }));

    uint32_t variant = 99;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), static_cast<int>(k_warmup)) << "the add's own pass";
    EXPECT_EQ(rig.m_engine.home_calls_of(2.0F), static_cast<int>(k_warmup))
        << "a pass inference off the calling thread";
    EXPECT_EQ(anira::scheduler::InferenceThread::get_num_loop_active(), 0U)
        << "an inference thread was started for the add";
    EXPECT_EQ(rig.m_engine.m_load_instances.load(), 0U) << "a shared slot nobody would use";
    EXPECT_EQ(rig.m_engine.m_prepare_flags.load(), ANIRA_PREPARE_OWN_EXECUTOR | ANIRA_PREPARE_LIVE)
        << "a stateless handler's live prepare, on an executor of its own";
    EXPECT_EQ(rig.m_engine.m_prepare_entries.load(), before.m_entries);

    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    for (const anira_plan_info& row : rows) {
        EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
        EXPECT_EQ(row.rt_parallel, 1U);
        EXPECT_EQ(row.state, static_cast<uint32_t>(ANIRA_PLAN_READY));
    }
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(rows[1].warmup_iterations, k_warmup);
    EXPECT_GT(rows[1].measured_ms, 0.0);
    EXPECT_EQ(rows[1].rt_verdict, inline_verdict_of(rows[1].rt_factor));
    EXPECT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), before.m_latency);
    EXPECT_EQ(anira_handler_num_entries(rig.h()), before.m_entries);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), before.m_selected);
    const size_t done_at_add = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done_at_add + 8; }))
        << "the stream stopped behind the add";

    // The switch between two calls: the chunk it lands on is known.
    driver.stop();
    ASSERT_TRUE(driver.wait());
    const size_t switched_at = driver.done();
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&] { return driver.done() >= switched_at + 8; }));

    // The first variant leaves while the stream plays, and its model with it.
    ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_removed, k_ready}));
    const size_t done_at_removal = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done_at_removal + 8; }))
        << "the stream stopped behind the removal";
    driver.stop();
    ASSERT_TRUE(driver.wait());

    expect_stream(driver,
                  [switched_at](size_t chunk) { return chunk < switched_at ? 1.0F : 2.0F; });
    const auto chunks = static_cast<int>(driver.done());
    const auto before_switch = static_cast<int>(switched_at);
    EXPECT_EQ(rig.m_engine.calls_of(1.0F), static_cast<int>(k_warmup) + before_switch);
    EXPECT_EQ(rig.m_engine.calls_of(2.0F), static_cast<int>(k_warmup) + chunks - before_switch);
    EXPECT_EQ(rig.m_engine.home_calls_of(1.0F) + rig.m_engine.home_calls_of(2.0F),
              2 * static_cast<int>(k_warmup))
        << "an inference of the stream off the driver thread";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), before.m_latency);
    EXPECT_EQ(anira_handler_num_entries(rig.h()), before.m_entries);
    EXPECT_EQ(anira::scheduler::InferenceThread::get_num_loop_active(), 0U);
}

// The three selection entries beside an inline stream: between two calls each applies from the
// next block (set_backend to the second engine, set_plan to another variant's plan, set_variant
// back on the backend that runs); and a thread that selects without pause while the stream
// plays free never makes a block miss or break, every block the factor of one plan.
TEST(VariantSet, SelectionsBesideAnInlineStreamApplyFromTheNextBlock) {
    const anira::ModelConfig dual = two_backend_model("1", "3");
    const anira::ModelConfig two = gain_model("2");
    SetRig rig({&dual, &two}, nullptr, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    ASSERT_EQ(rig.prepare(inline_contract(0)), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_plan_report_num_plans(anira_handler_plan_report(rig.h())), 3U);
    anira_backend_id second = ANIRA_BACKEND_ID_INIT;
    second.engine = static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM);
    second.engine_id = k_second_engine;

    constexpr size_t k_some = 4;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(k_some);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(anira_handler_set_backend(rig.h(), &second), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 1U);
    driver.step(k_some);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(anira_handler_set_plan(rig.h(), 2), ANIRA_OK);
    driver.step(k_some);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 0), ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the backend that runs: the first engine";
    driver.step(k_some);
    ASSERT_TRUE(driver.wait());
    constexpr std::array<float, 4> k_order{1.0F, 3.0F, 2.0F, 1.0F};
    expect_stream(driver, [&k_order](size_t chunk) { return k_order.at(chunk / k_some); });

    std::atomic<bool> stop{false};
    std::atomic<int> selections{0};
    // Plan 0, the second engine (plan 1), the other variant (plan 2), the first variant on the
    // backend that runs (plan 0): every selection names a ready plan, so every one succeeds.
    std::thread selector([&] {
        for (uint32_t round = 0; !stop.load(std::memory_order_acquire); ++round) {
            anira_status status = ANIRA_OK;
            switch (round % 4) {
                case 0: status = anira_handler_set_plan(rig.h(), 0); break;
                case 1: status = anira_handler_set_backend(rig.h(), &second); break;
                case 2: status = anira_handler_set_plan(rig.h(), 2); break;
                default: status = anira_handler_set_variant(rig.h(), 0); break;
            }
            EXPECT_EQ(status, ANIRA_OK) << "round " << round;
            selections.fetch_add(1, std::memory_order_relaxed);
        }
    });
    const size_t done = driver.done();
    driver.run_free(1U << 20);
    // The selector is stopped and joined before the verdict: a joinable std::thread would abort.
    const bool ran =
        wait_for([&] { return driver.done() >= done + 64 && selections.load() >= 64; });
    stop.store(true, std::memory_order_release);
    selector.join();
    ASSERT_TRUE(ran);
    driver.stop();
    ASSERT_TRUE(driver.wait());
    driver.expect_continuous();
    for (const float factor : driver.factors()) {
        ASSERT_TRUE(factor == 1.0F || factor == 2.0F || factor == 3.0F) << factor;
    }
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    EXPECT_EQ(rig.m_engine.home_calls_of(1.0F) + rig.m_engine.home_calls_of(2.0F) +
                  rig.m_second.home_calls_of(3.0F),
              0)
        << "an inference of the stream off the driver thread";
}

// An add beside an inline stream takes the hooks' estimate as beside a worker stream: the
// prepare's pass ran the processor's hooks on the preparing thread and timed them, the add's pass
// does not call the processor and measures the engine alone on the calling thread, and the new
// row reports that plus the two hook times of the prepare (ANIRA_HOOK_SOURCE_ESTIMATED), its
// inline verdict following the sum. The record says where the pass ran.
TEST(VariantSet, AnInlineAddTakesTheHookTimesOfTheLastPrepare) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    anira_processor_desc processor = anira_test::spinning_processor(k_spinning_hooks);
    processor.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
                                ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE);
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one}, &processor, ANIRA_LOG_INFO, {}, {.m_threads = 0});
    ASSERT_EQ(rig.prepare(inline_contract()), ANIRA_OK) << rig.m_message;
    const anira_plan_info prepared = rows_of(anira_handler_plan_report(rig.h())).at(0);
    ASSERT_EQ(prepared.hook_source, k_hooks_measured);
    ASSERT_GE(prepared.before_inference_ms, k_spin_before_ms);
    ASSERT_GE(prepared.after_inference_ms, k_spin_after_ms);

    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);
    ASSERT_TRUE(wait_for([&driver] { return driver.done() >= 4; }));
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.home_calls_of(2.0F), static_cast<int>(k_warmup));
    const size_t done_at_add = driver.done();
    ASSERT_TRUE(wait_for([&] { return driver.done() >= done_at_add + 4; }));
    driver.stop();
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });

    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    const anira_plan_info& added = rows[1];
    EXPECT_EQ(added.execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
    EXPECT_EQ(added.rt_parallel, 1U);
    EXPECT_EQ(added.hook_source, k_hooks_estimated);
    EXPECT_EQ(added.before_inference_ms, prepared.before_inference_ms);
    EXPECT_EQ(added.after_inference_ms, prepared.after_inference_ms);
    EXPECT_GE(added.measured_ms, k_spin_before_ms + k_spin_after_ms) << "the estimate is missing";
    EXPECT_DOUBLE_EQ(added.rt_factor,
                     added.measured_ms * k_rate / (1000.0 * static_cast<double>(k_hop)));
    EXPECT_EQ(added.rt_verdict, inline_verdict_of(added.rt_factor));
    anira_drain_log();
#ifdef ENABLE_LOGGING
    const char* at_add =
        ", estimated from the last prepare) on the calling thread, beside the playing stream; "
        "real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, at_add, "native"), 1U);
    const std::string record = anira_test::find_record(collector, at_add, "native").m_message;
    expect_contains(record, "anira_handler_add_variant: variants[1]: plan 1 (models[0] on ");
    expect_contains(record, "execution inline (inline load ");
#endif
}

// A stateful handler's add beside its inline stream, while a call of the stream is live: the
// driver thread is held inside an inference of the playing variant (inside its call, holding the
// plan table's slot) through the whole add, pass and commit included. The build's own buffers
// carry the pass's state, so the playing variant's state grows by its factor per inference
// through the call, as the closed form says; the build's prepare is a live one of a stateful
// handler with an executor of its own. The new variant starts from its initial state, and its
// engine is reset ahead of its first inference of the stream, on the driver thread.
TEST(VariantSet, AnAddBesideAStatefulInlineStreamLeavesItsStateAlone) {
    // No figure of an earlier case: both passes run, which the reset counts below count.
    ASSERT_TRUE(anira_test::fresh_core());
    constexpr size_t k_blocks = 200;
    const anira::ModelConfig one = state_model("1");
    const anira::ModelConfig three = state_model("3");
    SetRig rig({&one}, nullptr, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    rig.m_engine.m_stateful = true;
    ASSERT_EQ(rig.prepare(inline_contract()), ANIRA_OK) << rig.m_message;

    // The gate closes while the driver thread is parked between two calls, so the next block's
    // call is the one held: a gate closed while the blocks run may come after the last of them.
    constexpr size_t k_before_hold = 8;
    BackgroundDriver driver(rig.h(), k_hop);
    const HeldCallScope held(rig.m_engine);
    driver.step(k_before_hold);
    ASSERT_TRUE(driver.wait());
    rig.m_engine.close(1.0F);
    driver.step(k_blocks - k_before_hold);
    ASSERT_TRUE(wait_for([&] { return rig.m_engine.held_of(1.0F) == 1 && driver.inside_call(); }));
    const size_t held_at = driver.done();
    ASSERT_EQ(held_at, k_before_hold);
    uint32_t variant = 0;
    ASSERT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.held_of(1.0F), 1) << "the stream's call ended during the add";
    EXPECT_TRUE(driver.inside_call());
    EXPECT_EQ(driver.done(), held_at) << "a call of the stream ran during the add";
    EXPECT_EQ(rig.m_engine.m_prepare_flags.load(),
              ANIRA_PREPARE_EXCLUSIVE | ANIRA_PREPARE_OWN_EXECUTOR | ANIRA_PREPARE_LIVE);
    EXPECT_EQ(rig.m_engine.resets_of(3.0F), 1) << "the first inference of the build's pass";
    rig.m_engine.open(1.0F);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t chunk) { return static_cast<float>(chunk + 1); });

    ASSERT_EQ(anira_handler_set_variant(rig.h(), variant), ANIRA_OK);
    driver.step(4);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t chunk) {
        return chunk < k_blocks ? static_cast<float>(chunk + 1)
                                : 3.0F * static_cast<float>(chunk - k_blocks + 1);
    });
    EXPECT_EQ(rig.m_engine.resets_of(3.0F), 2) << "the stream's first inference of the variant";
    EXPECT_EQ(rig.m_engine.resets_of(1.0F), 2) << "the prepare's pass and the stream's start";
    EXPECT_EQ(rig.m_engine.home_calls_of(3.0F), static_cast<int>(k_warmup));
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A removal beside an inline stream waits for the call of the driver thread that runs (the read
// lease it holds on the plan table) and for nothing else: with that call held inside its engine
// on the driver thread, the removal marks the rows and stays inside until the call returns. A
// stream whose transport stopped holds nothing back: an inline call leaves no inference in
// flight behind it, so a removal of the variant that ran last returns at once.
TEST(VariantSet, ARemovalBesideAnInlineStreamWaitsForTheRunningCallAlone) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    SetRig rig({&one, &two, &four}, nullptr, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    ASSERT_EQ(rig.prepare(inline_contract(0)), ANIRA_OK) << rig.m_message;
    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(3);
    ASSERT_TRUE(driver.wait());

    std::atomic<bool> returned{false};
    anira_status status = ANIRA_ERROR_INTERNAL;
    HeldCallScope held(rig.m_engine);
    rig.m_engine.close(1.0F);
    driver.step(1);
    ASSERT_TRUE(wait_for([&] { return rig.m_engine.held_of(1.0F) == 1 && driver.inside_call(); }));
    held.run_control([&] {
        status = anira_handler_remove_variant(rig.h(), 2, nullptr);
        returned.store(true, std::memory_order_release);
    });
    ASSERT_TRUE(wait_for([&rig] {
        return states_of(anira_handler_plan_report(rig.h())) ==
               std::vector<uint32_t>{k_ready, k_ready, k_removed};
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_FALSE(returned.load(std::memory_order_acquire))
        << "the removal did not wait for the call of the driver thread";
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 0);
    rig.m_engine.open(1.0F);
    held.join_control();
    EXPECT_EQ(status, ANIRA_OK);
    ASSERT_TRUE(driver.wait());
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);

    // The second variant plays, the transport stops, the selection moves back: the removal of the
    // variant that ran last finds nothing of it in flight.
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 0), ANIRA_OK);
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 2);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 2);
    driver.step(3);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t chunk) { return chunk >= 4 && chunk < 7 ? 2.0F : 1.0F; });
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

namespace {

/// The case of AnAddBesideAnAutoInlineStreamNamesThePlansAutoWouldNotChoose, with the calls of
/// the second engine's two plans (plan 2 and plan 6, the ones named for their engine alone)
/// busy-waiting `unpromised_busy_us` first: 0 there, 0.6 hop periods in
/// AnAutoInlineAddNamesAPlansMissingPromiseWhateverItsLoad.
void expect_auto_inline_add_records(int unpromised_busy_us) {
    ASSERT_TRUE(anira_test::fresh_core());
    const auto hop = static_cast<int64_t>(k_hop);
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig fast = gain_model("2");
    const anira::ModelConfig unpromised = gain_model("4", hop, k_second_engine);
    const anira::ModelConfig slow = gain_model("8");
    const anira::ModelConfig both = gain_model("16", hop, k_second_engine);
    const anira::ModelConfig two_plans = two_backend_model("32", "64");
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one},
               nullptr,
               ANIRA_LOG_WARNING,
               {},
               {.m_threads = 0, .m_engine_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE});
    rig.m_engine.m_sleep_us.at(8).store(12'000);
    rig.m_second.m_sleep_us.at(16).store(12'000);
    rig.m_engine.m_sleep_us.at(32).store(12'000);
    rig.m_second.m_busy_us.at(4).store(unpromised_busy_us);
    rig.m_second.m_busy_us.at(64).store(unpromised_busy_us);
    ASSERT_EQ(rig.prepare(auto_contract()), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE) << "auto chose worker";
    EXPECT_EQ(anira_handler_get_driver_ratio(rig.h()), 0.5);
    BackgroundDriver driver(rig.h(), k_hop);
    driver.run_free(1U << 20);

    const AddRecords fits = add_records(rig, collector, fast);
    EXPECT_EQ(fits.m_auto, "") << "a promised plan that fits";
    EXPECT_EQ(fits.m_unpromised, 0U);

    // A plan on the second engine is named for the promise its engine lacks, whatever its own
    // inline load: what the warm-up measured may name it for its load too (a fast plan's pass on
    // a loaded machine, or the busy wait), so the promise clause is matched alone, and the
    // record's end on its own.
    const std::string second(k_second_engine);
    const std::string first(k_engine);
    const std::string promise_clause =
        "): runs on an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE";
    const std::string load_clause =
        "): runs on an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE, and an inline load of ";
    const AddRecords promise = add_records(rig, collector, unpromised);
    expect_contains(promise.m_auto, "for its plan: plan 2 (" + second + promise_clause);
    expect_contains(promise.m_auto, "; the next prepare resolves the execution again");
    if (unpromised_busy_us > 0) {
        expect_contains(promise.m_auto, "for its plan: plan 2 (" + second + load_clause);
    }
    EXPECT_EQ(promise.m_unpromised, 1U) << "where its calls run, #266's record";

    const AddRecords load = add_records(rig, collector, slow);
    expect_contains(load.m_auto, "for its plan: plan 3 (" + first + "): an inline load of ");
    expect_contains(load.m_auto, ", not below the driver ratio 0.50; the next prepare resolves");
    EXPECT_EQ(load.m_auto.find("ANIRA_ENGINE_FLAG_REALTIME_SAFE"), std::string::npos)
        << load.m_auto;
    EXPECT_EQ(load.m_unpromised, 0U);

    const AddRecords combined = add_records(rig, collector, both);
    expect_contains(combined.m_auto, "for its plan: plan 4 (" + second + load_clause);
    EXPECT_EQ(combined.m_unpromised, 1U);

    const AddRecords two = add_records(rig, collector, two_plans);
    expect_contains(two.m_auto, "for its plans: plan 5 (" + first + "): an inline load of ");
    expect_contains(two.m_auto, "; plan 6 (" + second + promise_clause);
    expect_contains(two.m_auto, "; the next prepare resolves the execution again");
    if (unpromised_busy_us > 0) {
        expect_contains(two.m_auto, "; plan 6 (" + second + load_clause);
    }
    EXPECT_EQ(two.m_unpromised, 1U);

    driver.stop();
    ASSERT_TRUE(driver.wait());
    driver.expect_continuous();
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK)
        << "a hop of the stream was dropped or an inference failed";
    EXPECT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE);
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 7U);
    for (const anira_plan_info& row : rows) {
        EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
    }
    EXPECT_EQ(rows[3].rt_verdict, static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME));
}

}  // namespace

// An add beside a stream whose inline execution ANIRA_EXECUTION_AUTO chose keeps the execution,
// and names in one record per add every plan it brings that auto would not have chosen inline
// for, with what it lacks: the real-time promise of its engine (the second engine sets no flag;
// the add also writes #266's record of where such a plan's calls run), an inline load not below
// the driver ratio (a model that sleeps 1.2 hop periods: above 1 whatever the machine), both at
// once, and two plans of one variant in one record. A promised plan that fits is named nowhere.
// The stream plays through every add.
TEST(VariantSet, AnAddBesideAnAutoInlineStreamNamesThePlansAutoWouldNotChoose) {
    expect_auto_inline_add_records(0);
}

// A plan named for the promise its engine lacks is named for it whatever its load: with the
// second engine's calls busy-waiting 0.6 hop periods (an inline load above the driver ratio 0.5
// whatever the machine), plans 2 and 6 are named for their engine and their load at once, and
// the case above holds as it is. A fast plan's warm-up on a loaded machine does the same (plan 6
// measured an inline load of 0.52 once), which a record matched up to its end failed on.
TEST(VariantSet, AnAutoInlineAddNamesAPlansMissingPromiseWhateverItsLoad) {
    expect_auto_inline_add_records(6'000);
}

// Under an explicit driver ratio auto's rule reads that ratio: a plan whose inline load is not
// below it (a model whose calls busy-wait 0.25 hop periods against a ratio of 0.2) is named
// against 0.20, and its verdict is the inline load's against that ratio: marginal below 1,
// never comfortable (against the default ratio of 0.5 a load below 0.5 would be). A busy wait on
// the steady clock, not a sleep: a sleep ends late by a timer's whim (Windows rounds it up to its
// 15.6 ms period; on the macOS CI machine 30 ms measured 88 to 110 ms), a busy wait when the
// clock passes, so the load is at least 0.25 for certain. Its upper end is the machine's: the
// hop lasts 100 ms (k_hop at 640 Hz), and the iOS simulator's CI runner, preempting the wait,
// measured an inline load of 3.07 once, a verdict of not real-time. So the case asserts the
// verdict the measured load gives, and the load's lower bound, not a value a slow machine moves
// (#319).
TEST(VariantSet, AnAutoInlineAddReadsAnExplicitDriverRatio) {
    constexpr double k_long_hop_rate = 640.0;
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig slower = gain_model("8");
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one},
               nullptr,
               ANIRA_LOG_WARNING,
               {},
               {.m_threads = 0, .m_engine_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE});
    rig.m_engine.m_busy_us.at(8).store(25'000);
    ASSERT_EQ(rig.prepare(auto_contract(0.2, k_long_hop_rate)), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE) << "auto chose worker";
    EXPECT_EQ(anira_handler_get_driver_ratio(rig.h()), 0.2);
    const AddRecords between = add_records(rig, collector, slower);
    expect_contains(between.m_auto,
                    "for its plan: plan 1 (" + std::string(k_engine) + "): an inline load of ");
    expect_contains(between.m_auto, ", not below the driver ratio 0.20; the next prepare");
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U);
    // The inline load the verdict reads, as the record prints it (two decimals).
    const std::string marker = "an inline load of ";
    const size_t at = between.m_auto.find(marker);
    ASSERT_NE(at, std::string::npos) << between.m_auto;
    const double load = std::stod(between.m_auto.substr(at + marker.size()));
    EXPECT_GE(load, 0.25) << "the busy wait alone is a quarter of the hop";
    EXPECT_NE(rows[1].rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE))
        << "the explicit ratio was read: comfortable is below 0.2 alone";
    if (load != 1.0) {  // 1.00 printed: the two decimals hide which side of 1 it lies on
        const auto verdict = load < 1.0 ? ANIRA_RT_MARGINAL : ANIRA_RT_NOT_REALTIME;
        EXPECT_EQ(rows[1].rt_verdict, static_cast<uint32_t>(verdict))
            << "the inline load " << load << " against the driver ratio 0.2 and 1";
    }
    EXPECT_EQ(rows[1].execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
}

// Where nothing would resolve otherwise there is no such record: beside a forced inline stream the
// same adds (an engine without the promise, a model slower than a hop) write #266's record for
// the first and the measurement's not-real-time Warning for the second, and keep the execution;
// beside a stream auto ran on the inference threads (an engine without the promise), an add
// writes neither record.
TEST(VariantSet, AnAddBesideAForcedInlineOrAWorkerStreamNamesNoPlanForAuto) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig unpromised =
        gain_model("4", static_cast<int64_t>(k_hop), k_second_engine);
    const anira::ModelConfig slow = gain_model("8");
    anira_drain_log();
    RecordCollector collector;
    const char* not_realtime = "NOT real-time on this machine; the host's callback will overrun";
    {
        SetRig rig({&one},
                   nullptr,
                   ANIRA_LOG_WARNING,
                   {},
                   {.m_threads = 0, .m_engine_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE});
        rig.m_engine.m_sleep_us.at(8).store(12'000);
        ASSERT_EQ(rig.prepare(inline_contract()), ANIRA_OK) << rig.m_message;
        const AddRecords promise = add_records(rig, collector, unpromised);
        EXPECT_EQ(promise.m_auto, "") << "forced inline: nothing resolves otherwise";
        EXPECT_EQ(promise.m_unpromised, 1U);
        const size_t verdicts = anira_test::count_records(collector, not_realtime, "native");
        const AddRecords load = add_records(rig, collector, slow);
        EXPECT_EQ(load.m_auto, "");
        EXPECT_EQ(anira_test::count_records(collector, not_realtime, "native"), verdicts + 1)
            << "the measurement's own Warning names the slow plan";
        EXPECT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE);
    }
    {
        // The core's pool follows the first context of a generation: a rig of its own, after the
        // one above is gone.
        SetRig worker({&one}, nullptr, ANIRA_LOG_WARNING);
        ASSERT_EQ(worker.prepare(auto_contract()), ANIRA_OK) << worker.m_message;
        ASSERT_EQ(anira_handler_get_execution(worker.h()), ANIRA_EXECUTION_WORKER)
            << "auto without the engine's promise";
        const AddRecords none = add_records(worker, collector, unpromised);
        EXPECT_EQ(none.m_auto, "");
        EXPECT_EQ(none.m_unpromised, 0U);
    }
}

// A control entry called from inside a driver-thread entry of the same handler is refused with
// ANIRA_ERROR_INVALID_STATE, and a destroy from there does nothing: here a before_inference that
// runs inside an inline process call (on the driver thread) calls anira_handler_remove_variant,
// anira_handler_add_variant, anira_handler_prepare and anira_handler_destroy, once. The removal
// would wait for the plan table's slot that call holds, and the others would tear down what it
// runs on. The stream goes on, and the same removal from the test's thread goes through.
TEST(VariantSet, AControlEntryFromInsideAnInlineCallIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &reentry;
    processor.before_inference = reentering_control_calls;
    processor.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE);
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two}, &processor, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    const anira::ContractHandle contract = inline_contract(0);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;

    BackgroundDriver driver(rig.h(), k_hop);
    driver.step(2);
    ASSERT_TRUE(driver.wait());
    reentry.m_armed.store(true);
    driver.step(4);
    ASSERT_TRUE(driver.wait()) << "the driver thread hangs inside its call";
    ASSERT_TRUE(reentry.m_done.load());
    EXPECT_EQ(reentry.m_remove, ANIRA_ERROR_INVALID_STATE);
    expect_contains(reentry.m_message,
                    "called from inside a driver-thread entry of the same handler");
    EXPECT_EQ(reentry.m_add, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(reentry.m_prepare, ANIRA_ERROR_INVALID_STATE);
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "anira_handler_destroy: called from inside a driver-thread "
                                        "entry of the same handler",
                                        "native"),
              1U);
#endif
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}))
        << "a refused removal removed";
    EXPECT_EQ(rig.m_engine.calls_of(4.0F), 0) << "a refused add ran its pass";
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    driver.step(2);
    ASSERT_TRUE(driver.wait());
    expect_stream(driver, [](size_t /*chunk*/) { return 1.0F; });
}

namespace {

/// The refusal of a control entry called on an inference thread inside a chunk of the handler's
/// session (#307), as its message and the destroy's Error record say it.
constexpr const char* k_inside_chunk =
    "called on an inference thread inside a chunk of the same handler's session";

/// The first hop the test pushed (the ramp's block 1), delivered: the latency's silence out of the
/// output ring, then the hop times `factor`, the gain of the variant its chunk ran on.
void expect_first_hop(anira_handler* handler, size_t latency, float factor) {
    ASSERT_TRUE(wait_for([&] { return anira_test::available(handler) >= latency + k_hop; }));
    pop_latency(handler);
    const std::vector<float> out = pop_hop(handler);
    const std::vector<float> in = anira_test::ramp(1, k_hop);
    for (size_t i = 0; i < k_hop; ++i) { ASSERT_EQ(out[i], in[i] * factor) << "sample " << i; }
}

/// The refusals reentering_control_calls() got back: the three statuses and the removal's
/// message, and the destroy's one Error record (in a build that logs).
void expect_refused_inside_chunk(const ControlReentry& reentry, RecordCollector& collector) {
    EXPECT_EQ(reentry.m_remove, ANIRA_ERROR_INVALID_STATE);
    expect_contains(reentry.m_message, k_inside_chunk);
    EXPECT_EQ(reentry.m_add, ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(reentry.m_prepare, ANIRA_ERROR_INVALID_STATE);
    anira_drain_log();
#ifdef ENABLE_LOGGING
    const std::string destroyed = std::string("anira_handler_destroy: ") + k_inside_chunk;
    EXPECT_EQ(anira_test::count_records(collector, destroyed.c_str(), "native"), 1U);
#else
    static_cast<void>(collector);
#endif
}

}  // namespace

// #307: a control entry called on an inference thread while that thread runs a chunk of the same
// handler's session is refused as one from inside a driver-thread entry, and a destroy from there
// does nothing: here a before_inference under worker execution, which runs on an inference thread
// inside a chunk of variants[1], selects variants[0] and then calls anira_handler_remove_variant
// (variants[1], the chunk's own), anira_handler_add_variant, anira_handler_prepare and
// anira_handler_destroy, once. The removal would wait for the chunk's count on its plan slot, the
// prepare and the destroy for the session's drain, each for the very chunk that called it. The
// chunk is delivered on variants[1], and the same removal from the test's thread goes through.
TEST(VariantSet, AControlEntryFromAHookOnAnInferenceThreadIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &reentry;
    processor.before_inference = reentering_control_calls;
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two}, &processor);
    const anira::ContractHandle contract = set_contract(0);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_WORKER);
    const size_t latency = anira_handler_get_latency(rig.h(), 0);
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;
    reentry.m_unselect_removed = true;

    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    reentry.m_armed.store(true);
    ASSERT_EQ(push_hop(rig.h(), 1), ANIRA_OK);
    ASSERT_TRUE(wait_for([&reentry] { return reentry.m_done.load(); }))
        << "the inference thread hangs inside its chunk";
    EXPECT_NE(reentry.m_thread, std::this_thread::get_id()) << "the hook ran off the pool";
    expect_refused_inside_chunk(reentry, collector);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}))
        << "a refused removal removed";
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the hook's selection";
    EXPECT_EQ(rig.m_engine.calls_of(4.0F), 0) << "a refused add ran its pass";

    expect_first_hop(rig.h(), latency, 2.0F);
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
}

// #307 in a prepare's warm-up pass: under worker execution the pass runs the processor's inference
// hooks on the inference threads, inside chunks of the session being prepared, while the preparing
// thread holds the handler's control lock and waits for them. A control entry from such a hook (an
// after_inference here, the hook behind the engine call) is refused as from a playing stream's
// chunk: it would wait for the lock, and the prepare for the hook. The prepare completes and
// measured the plan.
TEST(VariantSet, AControlEntryFromAHookOfAWarmUpPassIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &reentry;
    processor.after_inference = reentering_control_calls;
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two}, &processor);
    const anira::ContractHandle contract = set_contract();
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;

    reentry.m_armed.store(true);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    ASSERT_TRUE(reentry.m_done.load()) << "the pass ran no hook";
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_WORKER);
    EXPECT_NE(reentry.m_thread, std::this_thread::get_id()) << "the hook ran off the pool";
    expect_refused_inside_chunk(reentry, collector);
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 2U) << "a refused removal removed";
    EXPECT_EQ(rows[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(rows[0].warmup_iterations, k_warmup);
    EXPECT_EQ(rig.m_engine.calls_of(4.0F), 0) << "a refused add ran its pass";
}

// The refusal follows the thread, not the hook: an engine's process on an inference thread is
// inside the chunk too. Under worker execution the engine's process of a chunk of variants[1]
// selects variants[0] and calls the four control entries, as the hook of
// AControlEntryFromAHookOnAnInferenceThreadIsRefused does: each is refused, and the chunk is
// delivered on variants[1].
TEST(VariantSet, AControlEntryFromAnEnginesProcessOnAnInferenceThreadIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two});
    const anira::ContractHandle contract = set_contract(0);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_WORKER);
    const size_t latency = anira_handler_get_latency(rig.h(), 0);
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;
    reentry.m_unselect_removed = true;
    rig.m_engine.m_on_process = [&reentry] {
        static_cast<void>(reentering_control_calls(nullptr, nullptr, &reentry));
    };

    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    reentry.m_armed.store(true);
    ASSERT_EQ(push_hop(rig.h(), 1), ANIRA_OK);
    ASSERT_TRUE(wait_for([&reentry] { return reentry.m_done.load(); }))
        << "the inference thread hangs inside its chunk";
    EXPECT_NE(reentry.m_thread, std::this_thread::get_id()) << "the engine ran off the pool";
    expect_refused_inside_chunk(reentry, collector);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}))
        << "a refused removal removed";
    expect_first_hop(rig.h(), latency, 2.0F);
}

// The session an add builds for its variant is the handler's too: under worker execution the
// add's warm-up pass runs the new plan's engine on the inference threads, inside chunks of that
// session, while the add holds the handler's control lock and waits for them. A control entry the
// engine's process calls there is refused as from the playing session's chunk (it would wait for
// the lock, and the add for the engine), and the add completes with its plan measured. A fresh
// core: a figure an earlier case measured for the model in this process would spare the add its
// pass.
TEST(VariantSet, AControlEntryFromAnEngineInsideAnAddsWarmUpIsRefused) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two});
    const anira::ContractHandle contract = set_contract();
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_WORKER);
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;
    rig.m_engine.m_on_process = [&reentry] {
        static_cast<void>(reentering_control_calls(nullptr, nullptr, &reentry));
    };

    reentry.m_armed.store(true);
    uint32_t variant = 99;
    ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 2U);
    ASSERT_TRUE(reentry.m_done.load()) << "the add's pass ran no inference";
    EXPECT_NE(reentry.m_thread, std::this_thread::get_id()) << "the pass ran off the pool";
    expect_refused_inside_chunk(reentry, collector);
    const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
    ASSERT_EQ(rows.size(), 3U);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready, k_ready}))
        << "a refused removal removed";
    EXPECT_EQ(rows[2].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(rig.m_engine.calls_of(4.0F), static_cast<int>(k_warmup))
        << "the add's own pass, and no pass of the refused add";
}

// A host thread that pumps the queue itself (anira_inference_thread_execute on an inference
// thread object that never runs the loop) runs a job inside the same mark as an inference thread
// of the pool: on a context without a pool the test's own thread takes the worker chunk of
// variants[1], and the control entries its before_inference calls are refused.
TEST(VariantSet, AControlEntryFromAHookOnAThreadThatPumpsTheQueueIsRefused) {
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig four = gain_model("4");
    ControlReentry reentry;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &reentry;
    processor.before_inference = reentering_control_calls;
    anira_drain_log();
    RecordCollector collector;
    SetRig rig({&one, &two}, &processor, ANIRA_LOG_ERROR, {}, {.m_threads = 0});
    anira::ContractHandle contract = set_contract(0);
    contract.hard_execution(ANIRA_EXECUTION_WORKER);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_message;
    const size_t latency = anira_handler_get_latency(rig.h(), 0);
    reentry.m_handler = rig.h();
    reentry.m_model = &four;
    reentry.m_contract = &contract;
    reentry.m_unselect_removed = true;

    ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
    reentry.m_armed.store(true);
    ASSERT_EQ(push_hop(rig.h(), 1), ANIRA_OK);
    anira_inference_thread* pump = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(rig.context(), ANIRA_THREAD_REALTIME, &pump, &err),
              ANIRA_OK)
        << err.message;
    while (!reentry.m_done.load() && anira_inference_thread_execute(pump) != 0U) {}
    anira_inference_thread_destroy(pump);
    ASSERT_TRUE(reentry.m_done.load()) << "the pump ran no chunk of the handler";
    EXPECT_EQ(reentry.m_thread, std::this_thread::get_id()) << "the hook ran on the pump";
    expect_refused_inside_chunk(reentry, collector);
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}))
        << "a refused removal removed";
    expect_first_hop(rig.h(), latency, 2.0F);
}

// ==== real models =============================================================================

// The bundled VariantGainNetwork files (y = 0.5 x, 2 x and -x) on every built-in engine of the
// build. A handler prepared with half and double plays under a free-running driver thread while
// invert joins it: the model loads and its plan is prepared and measured beside the stream. The
// stream moves to it, and the first variant leaves, its model unloaded, while the thread goes on
// playing; the two that remain switch as before. Every block of the stream is the delayed input
// times the weight of the variant its chunk was formed on, and no block is missing. The handler
// is a shared one (the models keep no state), so the added plan runs on the instances of its
// loaded model, which no session made.
TEST(VariantSet, ABundledModelJoinsAPlayingStreamAndTheFirstLeavesItOnEveryEngine) {
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const anira::ModelConfig half = anira::ModelConfig::from_file(k_variant_gain_half_model_json);
    const anira::ModelConfig twice =
        anira::ModelConfig::from_file(k_variant_gain_double_model_json);
    const anira::ModelConfig invert =
        anira::ModelConfig::from_file(k_variant_gain_invert_model_json);
    constexpr size_t k_some = 4;  // blocks the thread plays between two steps of the case
    for (const anira_engine engine : engines) {
        SCOPED_TRACE(anira_test::engine_word(engine));
        SetRig rig({&half, &twice}, nullptr, ANIRA_LOG_ERROR, {anira_test::cpu_backend(engine)});
        ASSERT_EQ(rig.prepare(
                      anira_test::file_contract(k_variant_gain_contract_json, anira_test::k_block)),
                  ANIRA_OK)
            << rig.m_message;
        EXPECT_FALSE(anira_test::session_of(rig.h())->stateful());
        const uint32_t latency = anira_handler_get_latency(rig.h(), 0);
        const uint32_t entries = anira_handler_num_entries(rig.h());
        const size_t loaded = anira::Core::get_num_loaded_models();

        BackgroundDriver driver(rig.h(), anira_test::k_block);
        driver.run_free(1U << 20);
        ASSERT_TRUE(wait_for([&driver] { return driver.done() >= k_some; }));

        // invert joins while the thread plays.
        uint32_t variant = 99;
        ASSERT_EQ(rig.add(invert, &variant), ANIRA_OK) << rig.m_message;
        ASSERT_EQ(variant, 2U);
        EXPECT_EQ(anira::Core::get_num_loaded_models(), loaded + 1);
        const std::vector<anira_plan_info> rows = rows_of(anira_handler_plan_report(rig.h()));
        ASSERT_EQ(rows.size(), 3U);
        EXPECT_EQ(rows[2].variant, 2U);
        EXPECT_EQ(rows[2].engine, static_cast<uint32_t>(engine));
        EXPECT_EQ(rows[2].state, k_ready);
        EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "an add selects nothing";
        size_t done = driver.done();
        ASSERT_TRUE(wait_for([&] { return driver.done() >= done + k_some; }))
            << "the stream stopped behind the add";

        // The switch, between two calls of the thread: the chunk it lands on is known.
        driver.stop();
        ASSERT_TRUE(driver.wait());
        const size_t to_invert = driver.done();
        ASSERT_EQ(anira_handler_set_variant(rig.h(), 2), ANIRA_OK);
        ASSERT_EQ(anira_handler_get_plan(rig.h()), 2U);
        driver.run_free(1U << 20);
        ASSERT_TRUE(wait_for([&] { return driver.done() >= to_invert + k_some; }));

        // The first variant leaves while the thread plays, and its model with it.
        ASSERT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(anira::Core::get_num_loaded_models(), loaded);
        EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
                  (std::vector<uint32_t>{k_removed, k_ready, k_ready}));
        EXPECT_EQ(anira_handler_get_plan(rig.h()), 2U);
        done = driver.done();
        ASSERT_TRUE(wait_for([&] { return driver.done() >= done + k_some; }))
            << "the stream stopped behind the removal";

        // The two that remain switch as before.
        driver.stop();
        ASSERT_TRUE(driver.wait());
        const size_t to_double = driver.done();
        ASSERT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
        driver.step(k_some + driver.latency_blocks());
        ASSERT_TRUE(driver.wait());

        expect_stream(driver, [&](size_t chunk) {
            if (chunk < to_invert) { return 0.5F; }
            return chunk < to_double ? -1.0F : 2.0F;
        });
        EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
        EXPECT_EQ(anira_handler_get_latency(rig.h(), 0), latency);
        EXPECT_EQ(anira_handler_num_entries(rig.h()), entries);
    }
}
