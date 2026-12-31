// What anira_handler_add_variant and anira_handler_remove_variant ask the allocator for, and
// what an allocation that fails does to them (src/capi/control.cpp, "the variants of a
// handler"). Either entry does everything that can fail first, the allocations of its two
// publications included (thl::RCU::stage_replace), and ends in a part that cannot fail and
// allocates nothing (commit_added_plans, finish_removal). What the suite pins:
//
//   the last part     asks for no memory, counted between the two calls of the handler's probe
//                     (anira_handler::m_allocation_probe): for an add, also with a read lease
//                     out on either published table, and for a removal, also when it finds its
//                     variant selected by an entry that raced it, and on an Async handler with
//                     jobs of the variant queued (the withdrawal of #359);
//   an Async handler  an add and a removal beside its jobs (#359), each allocation failing in
//                     turn, as for a Hard handler; a job runs before and after;
//   a failed call     with each allocation of the call failing in turn, the entry returns
//                     ANIRA_ERROR_OUT_OF_MEMORY and its last part never started; what a host and
//                     the handler's other threads read is as before the call (the report object,
//                     the published rows and the published table by their addresses, the counts,
//                     the latency, the selection, rt_error); what the call built is released
//                     (every load has its unload, every prepare its unprepare, the pool has the
//                     models it had); the stream goes on; the same call then succeeds; and once
//                     everything is torn down, as many blocks are alive in the process as before
//                     the handler existed;
//   the hooks         an add under a processor that fills the inference hooks also takes the
//                     hooks' estimate from the handler's rows and adds it to the figures of its
//                     plans: both of the above hold for it too, and its rows carry the estimate;
//   the driver thread the driver thread of an inline handler, which runs every inference inside
//                     its calls, asks for no memory while adds, removals and switches run beside
//                     it.
//
// One part of an add is left out of "each allocation": the JSON record of the variant, which a
// registered engine's plans are pooled by (anira::capi::model_config_json). It is made with
// nlohmann::json, whose destructor allocates when it destroys a non-empty array or object and
// is noexcept, so a request that fails there terminates the process, whatever anira does
// around it. The handler's probe names that part too, and no request made in it is failed.
//
// The allocator is the allocation suites' (test/support/allocation_probe.h, the executable
// test_allocation): every request a thread makes is counted for that thread, the n-th can be
// made to fail, and the blocks alive in the process are counted. The requests are per thread
// because the control thread is not the only one that runs during an add: the inference
// threads run its warm-up beside it.
//
// Engine-free: every plan runs on one registered engine whose loaded model is a gain, the
// factor the number its entry's path spells, and which allocates nothing itself, so every
// request of a call is the library's.

#include <anira/abi/config.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../support/allocation_probe.h"
#include "capi/handler.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::live_blocks;
using anira_test::t_probe;

// ---- the parts of a call the handler names ---------------------------------------------------

/// What the calling thread asked for inside the part of a control entry that cannot fail
/// (anira::capi::AllocationScope::Commit).
struct CommitCount {
    uint64_t m_commits = 0;   ///< the parts that ran to their end
    uint64_t m_requests = 0;  ///< the calls of operator new inside them
    uint64_t m_entered_at = 0;
};

constinit thread_local CommitCount t_commit;

/// The handler's probe (anira_handler::m_allocation_probe), which is told on the thread of the
/// entry when a part starts and when it is done. The last part of an add or a removal: its
/// requests are counted. The JSON record of the variant: its requests are not failed, since a
/// request that fails inside nlohmann::json's destructor terminates the process (the library's
/// one known place of an add where an allocation that fails is no status; AllocationScope says
/// why).
void probe(anira::capi::AllocationScope scope, bool entered) noexcept {
    if (scope == anira::capi::AllocationScope::ModelRecord) {
        t_probe.m_exempt = entered;
        return;
    }
    if (entered) {
        t_commit.m_entered_at = t_probe.m_requests;
        return;
    }
    t_commit.m_requests += t_probe.m_requests - t_commit.m_entered_at;
    ++t_commit.m_commits;
}

// ---- the engine and the models ---------------------------------------------------------------

constexpr size_t k_hop = 64;       // the window of the stream, and the contract's block
constexpr double k_rate = 6400.0;  // a hop lasts 10 ms, the explicit budget below is 1 ms
constexpr double k_budget_ms = 1.0;
constexpr uint32_t k_warmup = 2;  // the inferences of a plan's pass (ANIRA_WARMUP_FIXED)
constexpr const char* k_engine = "org.example.variant_set_allocation";
/// The same engine under a second id whose descriptor never sets
/// ANIRA_ENGINE_FLAG_REALTIME_SAFE: a plan on it is one auto would not run inline.
constexpr const char* k_unpromised_engine = "org.example.variant_set_allocation_unpromised";

/// The gains a model of the suite can be: the factor is the index, which an entry's path spells.
constexpr std::array<float, 8> k_factors{0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F};

/// A registered C engine whose loaded model is a gain: output 0 is input 0 times the factor its
/// entry's path spells ("2" is 2). It allocates nothing: its loaded model and its prepared
/// handle are the address of the factor in k_factors. Every slot of the lifecycle is counted.
struct GainEngine {
    std::atomic<int> m_loads{0};
    std::atomic<int> m_unloads{0};
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_unprepares{0};
    /// While set, an inference counts itself in m_held and waits (a job held in the engine).
    std::atomic<bool> m_hold{false};
    std::atomic<int> m_held{0};
};

anira_status ANIRA_CALL gain_load(const anira_engine_load_info* info,
                                  void* user_data,
                                  void** out_loaded) {
    const char* path = anira_model_config_model_path(info->model, info->row);
    if (path == nullptr) { return ANIRA_ERROR_CONFIG; }
    const auto factor = static_cast<size_t>(std::atoi(path));
    if (factor == 0 || factor >= k_factors.size()) { return ANIRA_ERROR_MODEL_LOAD; }
    static_cast<GainEngine*>(user_data)->m_loads.fetch_add(1);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast) the handle is never written through
    *out_loaded = const_cast<float*>(&k_factors.at(factor));
    return ANIRA_OK;
}

void ANIRA_CALL gain_unload(void* /*loaded*/, void* user_data) {
    static_cast<GainEngine*>(user_data)->m_unloads.fetch_add(1);
}

anira_status ANIRA_CALL gain_prepare(const anira_prepare_info* /*info*/,
                                     void* loaded,
                                     void* user_data,
                                     void** out_prepared) {
    if (loaded == nullptr) { return ANIRA_ERROR_INTERNAL; }
    static_cast<GainEngine*>(user_data)->m_prepares.fetch_add(1);
    *out_prepared = loaded;
    return ANIRA_OK;
}

void ANIRA_CALL gain_unprepare(void* /*prepared*/, void* user_data) {
    static_cast<GainEngine*>(user_data)->m_unprepares.fetch_add(1);
}

anira_status ANIRA_CALL gain_process(const anira_engine_ctx* ctx, void* prepared, void* user_data) {
    if (prepared == nullptr) { return ANIRA_ERROR_INTERNAL; }
    GainEngine& engine = *static_cast<GainEngine*>(user_data);
    if (engine.m_hold.load()) {
        engine.m_held.fetch_add(1);
        while (engine.m_hold.load()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    const float gain = *static_cast<const float*>(prepared);
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    for (size_t i = 0; i < anira_test::elements_of(ctx->outputs[0]); ++i) { out[i] = in[i] * gain; }
    return ANIRA_OK;
}

/// An inference hook that does nothing: it asks for no memory either.
anira_status ANIRA_CALL quiet_hook(const anira_processor_ctx* /*ctx*/,
                                   void* /*prepared*/,
                                   void* /*user_data*/) noexcept {
    return ANIRA_OK;
}

/// A processor that fills both inference hooks, under an id. The rows of a handler prepared
/// over it have hook times, so an add on it takes the hooks' estimate from them and adds it to
/// the figures of its own plans (control.cpp, add_hook_estimate): the part of an add that a
/// pipeline without such a processor never runs.
anira_processor_desc hooked_processor() {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    desc.id = "org.example.variant_set_allocation_hooks";
    desc.before_inference = quiet_hook;
    desc.after_inference = quiet_hook;
    return desc;
}

/// A mono stream of k_hop samples per inference on either side ("in", "out") over one entry of
/// `engine` whose path spells the model's factor.
anira::ModelConfig gain_model(const char* factor, const char* engine = k_engine) {
    const auto hop = static_cast<int64_t>(k_hop);
    anira::ModelConfig model;
    model.add_model_path(engine, factor);
    model.input(anira_test::stream_tensor("in", 1, hop, hop));
    model.output(anira_test::stream_tensor("out", 1, hop, hop));
    model.max_instances(2);
    return model;
}

/// An Async job's model over one entry of k_engine whose path spells its factor: a Buffer
/// tensor [1, k_hop] on either side ("in", "out"), each a fixed window of k_hop samples (the engine
/// has no per-call lengths).
anira::ModelConfig gain_job_model(const char* factor) {
    const auto hop = static_cast<int64_t>(k_hop);
    const auto buffer = [hop](const char* name) {
        anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC).window(hop, hop, 0);
        return spec;
    };
    anira::ModelConfig model;
    model.add_model_path(k_engine, factor);
    model.input(buffer("in"));
    model.output(buffer("out"));
    model.max_instances(2);
    return model;
}

// ---- the rig ---------------------------------------------------------------------------------

/// What a rig's contract and engines are beyond the defaults: the contract's execution and
/// driver ratio, and the descriptor flags of the engine under k_engine (the one under
/// k_unpromised_engine has none).
struct RigOptions {
    anira_execution m_execution = ANIRA_EXECUTION_WORKER;
    double m_driver_ratio = 0.0;
    uint32_t m_engine_flags = 0;
    /// An Async contract instead (REALTIME 50, parallel 1, max_tickets 16), over job models
    /// (gain_job_model).
    bool m_async = false;
    /// The Async contract's deadline in milliseconds (an add's warm-up pass runs under one);
    /// negative for none.
    double m_deadline_ms = -1.0;
};

/// A context, a pipeline with the engine (under k_engine and k_unpromised_engine) and an
/// inference stage over `variants` under the default candidate set, with `processor` when one is
/// given, and the handler over it, prepared as `options` say under an explicit budget with a
/// warm-up pass of k_warmup inferences per plan (an add then runs a pass of its own, on the
/// inference threads under worker execution and on the calling thread under inline) and with the
/// probe of this file on its last parts.
class Rig {
public:
    Rig(std::initializer_list<const anira::ModelConfig*> variants,
        anira_log_level level = ANIRA_LOG_ERROR,
        const anira_processor_desc* processor = nullptr,
        const RigOptions& options = {})
        : m_context(2, ANIRA_WAIT_SPIN_BACKOFF, level) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        for (const auto& [id, flags] : {std::pair{k_engine, options.m_engine_flags},
                                        std::pair{k_unpromised_engine, uint32_t{0}}}) {
            anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
            desc.user_data = &m_engine;
            desc.flags = flags;
            desc.load = gain_load;
            desc.unload = gain_unload;
            desc.prepare = gain_prepare;
            desc.unprepare = gain_unprepare;
            desc.process = gain_process;
            anira_custom_engine* object = nullptr;
            EXPECT_EQ(anira_custom_engine_create(id, &desc, &object, &err), ANIRA_OK)
                << err.message;
            anira_test::add_engine(m_pipeline, object);
            anira_custom_engine_destroy(object);
        }
        std::vector<const anira_model_config*> natives;
        natives.reserve(variants.size());
        for (const anira::ModelConfig* variant : variants) { natives.push_back(variant->native()); }
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               natives.data(),
                                               static_cast<uint32_t>(natives.size()),
                                               nullptr,
                                               0,
                                               &err),
                  ANIRA_OK)
            << err.message;
        if (processor != nullptr) {
            EXPECT_EQ(anira_pipeline_add_processor(m_pipeline, processor, &err), ANIRA_OK)
                << err.message;
        }
        EXPECT_EQ(anira_handler_create(m_context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
        if (options.m_async) {
            anira::Async async;
            async.parallel = 1;
            async.max_tickets = 16;
            async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
            if (options.m_deadline_ms >= 0.0) {
                async.deadline =
                    std::chrono::milliseconds(static_cast<int64_t>(options.m_deadline_ms));
            }
            const anira::ContractHandle contract(async);
            EXPECT_EQ(anira_handler_prepare(m_handler, contract.native(), &err), ANIRA_OK)
                << err.message;
        } else {
            anira::ContractHandle contract =
                anira_test::explicit_contract(static_cast<uint32_t>(k_hop),
                                              k_rate,
                                              ANIRA_MISS_ZEROS,
                                              options.m_driver_ratio,
                                              k_budget_ms,
                                              k_warmup);
            contract.hard_execution(options.m_execution);
            EXPECT_EQ(anira_handler_prepare(m_handler, contract.native(), &err), ANIRA_OK)
                << err.message;
        }
        if (m_handler != nullptr) { m_handler->m_allocation_probe = probe; }
        t_commit = CommitCount{};
    }
    ~Rig() {
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_handler* h() const { return m_handler; }
    anira::SessionElement& session() const {
        return m_handler->m_manager != nullptr ? m_handler->m_manager->session()
                                               : m_handler->m_jobs->session();
    }

    /// anira_handler_add_variant with the calling thread's `fail_in`-th request from now
    /// failing (0: none does). The status, the message kept, and whether that request was
    /// reached, which is whether it failed.
    anira_status add(const anira::ModelConfig& model, uint32_t* variant, uint64_t fail_in = 0) {
        anira_error err = ANIRA_ERROR_INIT;
        t_probe.m_fail_in = fail_in;
        const anira_status status =
            anira_handler_add_variant(m_handler, model.native(), variant, &err);
        note_failure(fail_in);
        m_message = err.message;
        return status;
    }

    /// anira_handler_remove_variant, likewise.
    anira_status remove(uint32_t variant, uint64_t fail_in = 0) {
        anira_error err = ANIRA_ERROR_INIT;
        t_probe.m_fail_in = fail_in;
        const anira_status status = anira_handler_remove_variant(m_handler, variant, &err);
        note_failure(fail_in);
        m_message = err.message;
        return status;
    }

    GainEngine m_engine;  ///< before the handler, which dies first
    std::string m_message;
    bool m_failed = false;  ///< the last call reached the request that was to fail

private:
    void note_failure(uint64_t fail_in) {
        m_failed = fail_in != 0 && t_probe.m_fail_in == 0;
        t_probe.m_fail_in = 0;
    }

    anira_test::Context m_context;
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
};

/// The rows of a plan report, in order.
std::vector<anira_plan_info> rows_of(const anira_plan_report* report) {
    uint32_t count = anira_plan_report_num_plans(report);
    std::vector<anira_plan_info> rows(count);
    if (count != 0) {
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
                  ANIRA_OK);
    }
    return rows;
}

/// The states of the rows of a plan report, in order.
std::vector<uint32_t> states_of(const anira_plan_report* report) {
    const std::vector<anira_plan_info> rows = rows_of(report);
    std::vector<uint32_t> states;
    states.reserve(rows.size());
    for (const anira_plan_info& row : rows) { states.push_back(row.state); }
    return states;
}

constexpr auto k_ready = static_cast<uint32_t>(ANIRA_PLAN_READY);
constexpr auto k_removed = static_cast<uint32_t>(ANIRA_PLAN_REMOVED);

/// Where the hook times of the plans an add brought come from, the rows behind the one plan a
/// rig is prepared with: under hooked_processor() they are the estimate (the part of the add
/// this suite runs with that processor), without a processor a row has none.
void expect_hook_sources_of_added_plans(const anira_plan_report* report, bool hooked) {
    const std::vector<anira_plan_info> rows = rows_of(report);
    const auto expected =
        static_cast<uint32_t>(hooked ? ANIRA_HOOK_SOURCE_ESTIMATED : ANIRA_HOOK_SOURCE_NONE);
    for (size_t row = 1; row < rows.size(); ++row) {
        EXPECT_EQ(rows[row].hook_source, expected) << "row " << row;
    }
}

/// What a call that failed must leave as it was: what a host reads of the handler, what its
/// other threads read (the two published versions, by their addresses: a publication makes a
/// new object), what the handler and its session hold behind that, and what the call's build
/// must have given back (the engine's loaded models and prepared handles, the pool's models).
struct Snapshot {
    explicit Snapshot(const Rig& rig)
        : m_report(anira_handler_plan_report(rig.h()))
        , m_states(states_of(m_report))
        , m_latency(anira_handler_get_latency(rig.h(), 0))
        , m_entries(anira_handler_num_entries(rig.h()))
        , m_rt_error(anira_handler_rt_error(rig.h()))
        , m_selected(anira_handler_get_plan(rig.h()))
        , m_rows(published_rows(rig))
        , m_table(published_table(rig))
        , m_variants(rig.h()->m_pipeline.m_variants.size())
        , m_removed(rig.h()->m_pipeline.m_removed.size())
        , m_candidates(rig.h()->m_pipeline.m_candidates.size())
        , m_derived(rig.h()->m_variant_derived.size())
        , m_plans(rig.h()->m_plans.size())
        , m_reports(rig.h()->m_reports.size())
        , m_strings(rig.h()->m_plan_strings.size())
        , m_session_plans(rig.session().m_plans.size())
        , m_session_slots(static_cast<size_t>(std::ranges::count_if(
              rig.session().m_plans,
              [](const std::shared_ptr<anira::SessionElement::PlanSlot>& slot) {
                  return slot != nullptr;
              })))
        , m_pool(anira::Core::get_num_loaded_models())
        , m_loaded(rig.m_engine.m_loads.load() - rig.m_engine.m_unloads.load())
        , m_prepared(rig.m_engine.m_prepares.load() - rig.m_engine.m_unprepares.load()) {}

    /// The version of the handler's plan rows a selection entry would read now.
    static const void* published_rows(const Rig& rig) {
        const auto lease = rig.h()->m_plan_row_reader.claim();
        return lease.has_value() ? &lease->data() : nullptr;
    }
    /// The version of the session's plan table the driver thread would stamp from now.
    static const void* published_table(const Rig& rig) {
        const auto lease = rig.session().claim_plans();
        return lease.has_value() ? &lease->data() : nullptr;
    }

    const anira_plan_report* m_report;
    std::vector<uint32_t> m_states;
    uint32_t m_latency;
    uint32_t m_entries;
    anira_status m_rt_error;
    uint32_t m_selected;
    const void* m_rows;
    const void* m_table;
    size_t m_variants;
    size_t m_removed;
    size_t m_candidates;
    size_t m_derived;
    size_t m_plans;
    size_t m_reports;
    size_t m_strings;
    size_t m_session_plans;
    size_t m_session_slots;
    size_t m_pool;
    int m_loaded;
    int m_prepared;
};

void expect_unchanged(const Rig& rig, const Snapshot& before) {
    const Snapshot now(rig);
    EXPECT_EQ(now.m_report, before.m_report) << "a failed call published a report";
    EXPECT_EQ(now.m_states, before.m_states);
    EXPECT_EQ(now.m_latency, before.m_latency);
    EXPECT_EQ(now.m_entries, before.m_entries);
    EXPECT_EQ(now.m_rt_error, before.m_rt_error);
    EXPECT_EQ(now.m_selected, before.m_selected);
    EXPECT_EQ(now.m_rows, before.m_rows) << "a failed call published the handler's plan rows";
    EXPECT_EQ(now.m_table, before.m_table) << "a failed call published the session's plan table";
    EXPECT_EQ(now.m_variants, before.m_variants) << "the pipeline copy kept or lost a variant";
    EXPECT_EQ(now.m_removed, before.m_removed);
    EXPECT_EQ(now.m_candidates, before.m_candidates) << "the candidate set kept its growth";
    EXPECT_EQ(now.m_derived, before.m_derived);
    EXPECT_EQ(now.m_plans, before.m_plans);
    EXPECT_EQ(now.m_reports, before.m_reports);
    EXPECT_EQ(now.m_strings, before.m_strings);
    EXPECT_EQ(now.m_session_plans, before.m_session_plans) << "the session's list kept a slot";
    EXPECT_EQ(now.m_session_slots, before.m_session_slots) << "the session's list lost a slot";
    EXPECT_EQ(now.m_pool, before.m_pool) << "the pool kept or lost a loaded model";
    EXPECT_EQ(now.m_loaded, before.m_loaded) << "a load of the failed call has no unload";
    EXPECT_EQ(now.m_prepared, before.m_prepared) << "a prepare of it has no unprepare";
}

// ---- the stream ------------------------------------------------------------------------------

/// The driver thread of a rig, played by the test's own thread between two control calls: one
/// block of a ramp per call of anira_handler_process, in place, each block's inference waited
/// for, so the stream is complete and block k of the output is the chunk of call k minus the
/// latency. Every block is checked against it: the ramp of that call times the factor of the
/// variant that was selected then, silence for the blocks of the latency.
class Stream {
public:
    explicit Stream(anira_handler* handler)
        : m_handler(handler), m_latency(anira_handler_get_latency(handler, 0) / k_hop) {
        EXPECT_EQ(anira_handler_get_latency(handler, 0) % k_hop, 0U)
            << "the latency is no whole number of blocks";
        m_factors.reserve(64);
    }

    /// The blocks until a chunk formed now comes out: the latency and the block itself.
    size_t round_trip() const { return m_latency + 1; }

    /// `count` blocks while the variant of `factor` is selected.
    void run(size_t count, float factor) {
        for (size_t i = 0; i < count; ++i) { one_block(factor); }
    }

    /// The factor the last block of the output carried (0 for silence).
    float last_factor() const { return m_last_factor; }

private:
    static float sample(size_t block, size_t i) {
        // Block 0 of the ramp starts at sample 0, which no factor shows on: it starts at block 1.
        return static_cast<float>((block + 1) * k_hop + i) / 65536.0F;
    }

    void one_block(float factor) {
        const size_t index = m_factors.size();
        std::array<float, k_hop> block{};
        for (size_t i = 0; i < k_hop; ++i) { block.at(i) = sample(index, i); }
        const std::array<float*, 1> planes{block.data()};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(k_hop)};
        anira_tensor io{};
        anira_tensor_init_host_planar(&io,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        const size_t before = anira_test::available(m_handler);
        size_t delivered = 0;
        ASSERT_EQ(anira_handler_process(m_handler, &io, 0, &io, 0, &delivered), ANIRA_OK)
            << "block " << index;
        m_factors.push_back(factor);
        // The block's inference, collected, before the next call.
        anira_test::wait_for_available(m_handler, before);
        const bool silence = index < m_latency;
        m_last_factor = silence ? 0.0F : m_factors.at(index - m_latency);
        for (size_t i = 0; i < k_hop; ++i) {
            const float expected = silence ? 0.0F : sample(index - m_latency, i) * m_last_factor;
            ASSERT_EQ(block.at(i), expected) << "block " << index << ", sample " << i;
        }
    }

    anira_handler* m_handler;
    size_t m_latency;              ///< in blocks
    std::vector<float> m_factors;  ///< per call: the factor of the variant selected then
    float m_last_factor = 0.0F;
};

// ---- the last part allocates nothing ---------------------------------------------------------

// The part of an add that makes the new plans visible asks for no memory: with nothing out,
// and with a read lease out on the session's plan table and on the handler's plan rows, which
// keeps the versions the commit replaces from being freed (they go into the room the stage
// made for them). `processor`: the pipeline's, or none.
void commit_of_an_add_allocates_nothing(const anira_processor_desc* processor) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    const anira::ModelConfig four = gain_model("4");
    Rig rig({&two}, ANIRA_LOG_ERROR, processor);
    Stream stream(rig.h());
    stream.run(stream.round_trip(), 2.0F);

    uint32_t variant = 0;
    const uint64_t requests = t_probe.m_requests;
    ASSERT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_GT(t_probe.m_requests, requests) << "the operators of this file do not see the call";
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the commit of an add asked for memory";

    {
        const auto table = rig.session().claim_plans();
        const auto rows = rig.h()->m_plan_row_reader.claim();
        if (!table.has_value() || !rows.has_value()) {
            FAIL() << "no free reader slot on an idle handler";
            return;
        }
        ASSERT_EQ(rig.add(four, &variant), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(table->data().m_slots.size(), 2U) << "a lease keeps the version of its claim";
        EXPECT_EQ(rows->data().m_rows.size(), 2U);
    }
    EXPECT_EQ(variant, 2U);
    EXPECT_EQ(t_commit.m_commits, 2U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the commit of an add asked for memory, a lease out";

    // What was committed is what the stream runs.
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready, k_ready}));
    expect_hook_sources_of_added_plans(anira_handler_plan_report(rig.h()), processor != nullptr);
    ASSERT_EQ(anira_handler_set_variant(rig.h(), 2), ANIRA_OK);
    stream.run(stream.round_trip(), 4.0F);
    EXPECT_EQ(stream.last_factor(), 4.0F);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

TEST(VariantSetAllocation, TheCommitOfAnAddAllocatesNothing) {
    commit_of_an_add_allocates_nothing(nullptr);
}

// Nor under a processor that fills the inference hooks, where the add takes the hooks' estimate
// from the handler's rows and adds it to the figures of its plans ahead of the commit.
TEST(VariantSetAllocation, TheCommitOfAnAddThatEstimatesTheHooksAllocatesNothing) {
    const anira_processor_desc processor = hooked_processor();
    commit_of_an_add_allocates_nothing(&processor);
}

// The part of a removal behind its first publication asks for no memory.
TEST(VariantSetAllocation, TheTailOfARemovalAllocatesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    Rig rig({&two, &three});
    Stream stream(rig.h());
    stream.run(stream.round_trip(), 2.0F);

    const uint64_t requests = t_probe.m_requests;
    ASSERT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    EXPECT_GT(t_probe.m_requests, requests) << "the operators of this file do not see the call";
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the tail of a removal asked for memory";

    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_removed}));
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_ERROR_NOT_FOUND);
    stream.run(stream.round_trip(), 2.0F);
    EXPECT_EQ(stream.last_factor(), 2.0F);
}

// Nor does it when it finds its variant selected: a selection entry that read the plan rows
// while the variant's plan was ready may store it when the removal is past its refusal, and the
// removal moves that selection to the first ready plan and says so in one Warning, which is
// logged behind the tail (a log record allocates). The racing entry is played by this thread:
// it holds a read lease on the rows, lets the removal publish the marked rows and wait, stores
// the removed plan the way anira_handler_set_plan stores inside its lease, and gives the lease
// back. The removal runs on a thread of its own, whose requests are the ones counted.
TEST(VariantSetAllocation, TheTailOfARemovalThatMovesASelectionAllocatesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    Rig rig({&two, &three}, ANIRA_LOG_WARNING);

    anira_status status = ANIRA_ERROR_INTERNAL;
    CommitCount counted;
    std::thread remover;
    {
        const auto lease = rig.h()->m_plan_row_reader.claim();
        if (!lease.has_value()) {
            FAIL() << "no free reader slot on an idle handler";
            return;
        }
        remover = std::thread([&] {
            t_commit = CommitCount{};
            status = anira_handler_remove_variant(rig.h(), 1, nullptr);
            counted = t_commit;
        });
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (states_of(anira_handler_plan_report(rig.h())) !=
               std::vector<uint32_t>{k_ready, k_removed}) {
            if (std::chrono::steady_clock::now() > deadline) { break; }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        // The store of the entry that raced: plan 1 was ready in the rows this lease holds.
        EXPECT_EQ(lease->data().m_rows.at(1).state, k_ready);
        rig.h()->m_selected_plan.store(1, std::memory_order_relaxed);
    }
    remover.join();
    EXPECT_EQ(status, ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the first ready plan";
    EXPECT_EQ(counted.m_commits, 1U);
    EXPECT_EQ(counted.m_requests, 0U) << "the tail of a removal that moved a selection asked "
                                         "for memory";
}

// Nor does it on an Async handler with jobs of the variant in flight (#359): one held in the
// engine, three queued behind it, which the tail ends CANCELLED and takes off the run list (the
// session set aside for a grace period, the ring compacted, the session back with its unit) while
// it waits for the held one. The removal runs on a thread of its own, whose requests are the ones
// counted.
TEST(VariantSetAllocation, TheTailOfAnAsyncRemovalWithJobsQueuedAllocatesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig two = gain_job_model("2");
    const anira::ModelConfig three = gain_job_model("3");
    Rig rig({&two, &three}, ANIRA_LOG_ERROR, nullptr, RigOptions{.m_async = true});

    anira_ext_job_variant choice = ANIRA_EXT_JOB_VARIANT_INIT;
    choice.variant = 1;
    anira_job_options* options = nullptr;
    ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_ext(options, &choice.header), ANIRA_OK);
    struct Job {
        std::array<float, k_hop> m_in{};
        std::array<float, k_hop> m_out{};
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
    };
    std::array<Job, 4> jobs{};
    rig.m_engine.m_hold.store(true);
    for (Job& job : jobs) {
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(k_hop)};
        anira_tensor in{};
        anira_tensor out{};
        anira_tensor_init_host(&in, job.m_in.data(), ANIRA_DTYPE_F32, 2, shape.data());
        anira_tensor_init_host(&out, job.m_out.data(), ANIRA_DTYPE_F32, 2, shape.data());
        ASSERT_EQ(
            anira_handler_submit(rig.h(), &in, 1, &out, 1, options, -1.0, nullptr, &job.m_ticket),
            ANIRA_OK);
        if (&job == jobs.data()) {
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (rig.m_engine.m_held.load() == 0 && std::chrono::steady_clock::now() < until) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            ASSERT_EQ(rig.m_engine.m_held.load(), 1) << "the first job never reached the engine";
        }
    }

    anira_status status = ANIRA_ERROR_INTERNAL;
    CommitCount counted;
    std::thread remover([&] {
        t_commit = CommitCount{};
        status = anira_handler_remove_variant(rig.h(), 1, nullptr);
        counted = t_commit;
    });
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (anira_handler_ticket_status(rig.h(), jobs.back().m_ticket) == ANIRA_TICKET_PENDING &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    rig.m_engine.m_hold.store(false);
    remover.join();
    EXPECT_EQ(status, ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_wait(rig.h(), jobs.front().m_ticket, ANIRA_WAIT_FOREVER),
              ANIRA_TICKET_DONE);
    for (size_t i = 1; i < jobs.size(); ++i) {
        EXPECT_EQ(anira_handler_ticket_status(rig.h(), jobs.at(i).m_ticket),
                  ANIRA_TICKET_CANCELLED);
    }
    EXPECT_EQ(counted.m_commits, 1U);
    EXPECT_EQ(counted.m_requests, 0U) << "the tail of an Async removal asked for memory";
    anira_job_options_destroy(options);
}

// ---- the driver thread beside the calls ------------------------------------------------------

// The driver thread of an inline handler asks for no memory while the control thread changes
// the variant set beside it: an add (its pass on the control thread), a switch to the new
// variant, the removal of the first one, a second add and a switch by plan index. Each of its
// calls forms its chunk, runs the inference on the driver thread inside the call over the plan
// table published last, and collects it; every call is ANIRA_OK and none of them asks for memory,
// counted from the thread's first call on.
TEST(VariantSetAllocation, AnInlineDriverThreadAllocatesNothingBesideTheVariantSet) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira::ModelConfig one = gain_model("1");
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    Rig rig({&one}, ANIRA_LOG_ERROR, nullptr, {.m_execution = ANIRA_EXECUTION_INLINE});
    ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> not_ok{0};
    std::atomic<uint64_t> requests{0};
    std::thread driver([&] {
        std::array<float, k_hop> block{};
        const std::array<float*, 1> planes{block.data()};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(k_hop)};
        anira_tensor io{};
        anira_tensor_init_host_planar(&io,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        const uint64_t at_start = t_probe.m_requests;
        while (!stop.load(std::memory_order_acquire)) {
            block.fill(0.5F);
            size_t delivered = 0;
            if (anira_handler_process(rig.h(), &io, 0, &io, 0, &delivered) != ANIRA_OK ||
                delivered != k_hop) {
                not_ok.fetch_add(1, std::memory_order_relaxed);
            }
            calls.fetch_add(1, std::memory_order_release);
        }
        requests.store(t_probe.m_requests - at_start, std::memory_order_release);
    });
    const auto play = [&calls](uint64_t blocks) {
        const uint64_t until = calls.load(std::memory_order_acquire) + blocks;
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (calls.load(std::memory_order_acquire) < until &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return calls.load(std::memory_order_acquire) >= until;
    };

    EXPECT_TRUE(play(16));
    uint32_t variant = 0;
    EXPECT_EQ(rig.add(two, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_TRUE(play(16));
    EXPECT_EQ(anira_handler_set_variant(rig.h(), variant), ANIRA_OK);
    EXPECT_TRUE(play(16));
    EXPECT_EQ(rig.remove(0), ANIRA_OK) << rig.m_message;
    EXPECT_TRUE(play(16));
    EXPECT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(anira_handler_set_plan(rig.h(), 2), ANIRA_OK);
    EXPECT_TRUE(play(16));
    stop.store(true, std::memory_order_release);
    driver.join();

    EXPECT_GE(calls.load(), 80U);
    EXPECT_EQ(not_ok.load(), 0U) << "a call missed or failed";
    EXPECT_EQ(requests.load(), 0U) << "the driver thread asked for memory";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_removed, k_ready, k_ready}));
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// ---- a call that cannot allocate changes nothing ---------------------------------------------

/// What one run of a call with a failing request showed.
struct Run {
    bool m_failed = false;             ///< the request that was to fail was reached
    anira_status m_status = ANIRA_OK;  ///< of the call with the failing request
    uint64_t m_requests = 0;           ///< the calling thread's requests during that call
    uint64_t m_exempted = 0;           ///< those of them that are not failed (the model's record)
};

/// The calling thread's requests during one call, for a Run.
class RequestCount {
public:
    void into(Run& run) const {
        run.m_requests = t_probe.m_requests - m_requests;
        run.m_exempted = t_probe.m_exempted - m_exempted;
    }

private:
    uint64_t m_requests = t_probe.m_requests;
    uint64_t m_exempted = t_probe.m_exempted;
};

// One add on a rig of its own (over `processor`, or none, prepared as `options` say), with the
// calling thread's `fail_in`-th request of the call failing (0: none); the added model runs on
// `engine`. A call that reports the failure must have changed nothing, and the same call then
// goes through; a call that went through must have added the variant.
Run add_with_failing_request(uint64_t fail_in,
                             const anira_processor_desc* processor,
                             const RigOptions& options = {},
                             const char* engine = k_engine) {
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3", engine);
    Rig rig({&two}, ANIRA_LOG_ERROR, processor, options);
    Stream stream(rig.h());
    stream.run(stream.round_trip(), 2.0F);
    const Snapshot before(rig);

    Run run;
    uint32_t variant = 99;
    const RequestCount requests;
    run.m_status = rig.add(three, &variant, fail_in);
    requests.into(run);
    run.m_failed = rig.m_failed;
    if (run.m_status != ANIRA_OK) {
        EXPECT_TRUE(run.m_failed) << "the call failed for another reason: " << rig.m_message;
        EXPECT_EQ(run.m_status, ANIRA_ERROR_OUT_OF_MEMORY) << rig.m_message;
        EXPECT_EQ(variant, 99U) << "a failed add wrote the index";
        EXPECT_EQ(t_commit.m_commits, 0U) << "the commit ran in a call that failed";
        expect_unchanged(rig, before);
        stream.run(stream.round_trip(), 2.0F);
        EXPECT_EQ(stream.last_factor(), 2.0F);
        // The same call, with memory.
        EXPECT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    }
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the commit of an add asked for memory";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}));
    expect_hook_sources_of_added_plans(anira_handler_plan_report(rig.h()), processor != nullptr);
    EXPECT_EQ(anira_handler_set_plan(rig.h(), 1), ANIRA_OK);
    stream.run(stream.round_trip(), 3.0F);
    EXPECT_EQ(stream.last_factor(), 3.0F);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
    return run;
}

// One removal on a rig of its own, likewise. A call that reports the failure must have changed
// nothing: the variant is still there and still runs, and the same call then goes through.
Run remove_with_failing_request(uint64_t fail_in) {
    const anira::ModelConfig two = gain_model("2");
    const anira::ModelConfig three = gain_model("3");
    Rig rig({&two, &three});
    Stream stream(rig.h());
    stream.run(stream.round_trip(), 2.0F);
    const Snapshot before(rig);

    Run run;
    const RequestCount requests;
    run.m_status = rig.remove(1, fail_in);
    requests.into(run);
    run.m_failed = rig.m_failed;
    if (run.m_status != ANIRA_OK) {
        EXPECT_TRUE(run.m_failed) << "the call failed for another reason: " << rig.m_message;
        EXPECT_EQ(run.m_status, ANIRA_ERROR_OUT_OF_MEMORY) << rig.m_message;
        EXPECT_EQ(t_commit.m_commits, 0U) << "the tail ran in a call that failed";
        expect_unchanged(rig, before);
        // The variant the call did not remove runs.
        EXPECT_EQ(anira_handler_set_variant(rig.h(), 1), ANIRA_OK);
        stream.run(stream.round_trip(), 3.0F);
        EXPECT_EQ(stream.last_factor(), 3.0F);
        EXPECT_EQ(anira_handler_set_variant(rig.h(), 0), ANIRA_OK);
        // The same call, with memory.
        EXPECT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    }
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the tail of a removal asked for memory";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_removed}));
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    stream.run(stream.round_trip(), 2.0F);
    EXPECT_EQ(stream.last_factor(), 2.0F);
    return run;
}

/// One job of a rig prepared under an Async contract (gain_job_model's form), on `variant` (none:
/// the selected plan): its output's factor, -1 when the job did not end DONE.
float job_factor(const Rig& rig, std::optional<uint32_t> variant = std::nullopt) {
    anira_ext_job_variant choice = ANIRA_EXT_JOB_VARIANT_INIT;
    anira_job_options* options = nullptr;
    EXPECT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    if (variant.has_value()) {
        choice.variant = *variant;
        EXPECT_EQ(anira_job_options_set_ext(options, &choice.header), ANIRA_OK);
    }
    std::array<float, k_hop> in{};
    std::array<float, k_hop> out{};
    in.fill(1.0F);
    out.fill(-1.0F);
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(k_hop)};
    anira_tensor input{};
    anira_tensor output{};
    anira_tensor_init_host(&input, in.data(), ANIRA_DTYPE_F32, 2, shape.data());
    anira_tensor_init_host(&output, out.data(), ANIRA_DTYPE_F32, 2, shape.data());
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    float factor = -1.0F;
    if (anira_handler_submit(rig.h(), &input, 1, &output, 1, options, -1.0, nullptr, &ticket) ==
        ANIRA_OK) {
        if (anira_handler_ticket_wait(rig.h(), ticket, ANIRA_WAIT_FOREVER) == ANIRA_TICKET_DONE) {
            factor = out[0];
        }
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
    }
    anira_job_options_destroy(options);
    return factor;
}

// anira_handler_add_variant on a prepared Async handler (#359), likewise: a job of the handler
// runs before the call and after a failed one, the failed call changed nothing, the same call
// then goes through, and a job that chooses the new variant runs on it. With `deadline_ms` (a
// contract deadline, #356) the add's warm-up pass runs on the build's own session.
Run async_add_with_failing_request(uint64_t fail_in, double deadline_ms = -1.0) {
    const anira::ModelConfig two = gain_job_model("2");
    const anira::ModelConfig three = gain_job_model("3");
    Rig rig({&two},
            ANIRA_LOG_ERROR,
            nullptr,
            RigOptions{.m_async = true, .m_deadline_ms = deadline_ms});
    EXPECT_EQ(job_factor(rig), 2.0F);
    const Snapshot before(rig);

    Run run;
    uint32_t variant = 99;
    const RequestCount requests;
    run.m_status = rig.add(three, &variant, fail_in);
    requests.into(run);
    run.m_failed = rig.m_failed;
    if (run.m_status != ANIRA_OK) {
        EXPECT_TRUE(run.m_failed) << "the call failed for another reason: " << rig.m_message;
        EXPECT_EQ(run.m_status, ANIRA_ERROR_OUT_OF_MEMORY) << rig.m_message;
        EXPECT_EQ(variant, 99U) << "a failed add wrote the index";
        EXPECT_EQ(t_commit.m_commits, 0U) << "the commit ran in a call that failed";
        expect_unchanged(rig, before);
        EXPECT_EQ(job_factor(rig), 2.0F);
        // The same call, with memory.
        EXPECT_EQ(rig.add(three, &variant), ANIRA_OK) << rig.m_message;
    }
    EXPECT_EQ(variant, 1U);
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the commit of an Async add asked for memory";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_ready}));
    if (deadline_ms >= 0.0) {
        const anira_plan_info added = rows_of(anira_handler_plan_report(rig.h())).at(1);
        EXPECT_NE(added.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED))
            << "the new plan has a figure";
        // A call that went through at once ran its own pass (the sweep's core is fresh); a
        // call behind a failed one may reuse the figure that one's pass published.
        if (!run.m_failed) {
            EXPECT_TRUE(added.warmup_outcome ==
                            static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_STABLE) ||
                        added.warmup_outcome == static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_CAPPED))
                << "the add's own pass ran: " << added.warmup_outcome;
        }
    }
    EXPECT_EQ(job_factor(rig, 1U), 3.0F);
    EXPECT_EQ(job_factor(rig), 2.0F);
    return run;
}

// anira_handler_remove_variant on a prepared Async handler (#359), likewise: the variant the
// failed call did not remove still runs a job, and the same call then goes through.
Run async_remove_with_failing_request(uint64_t fail_in) {
    const anira::ModelConfig two = gain_job_model("2");
    const anira::ModelConfig three = gain_job_model("3");
    Rig rig({&two, &three}, ANIRA_LOG_ERROR, nullptr, RigOptions{.m_async = true});
    EXPECT_EQ(job_factor(rig, 1U), 3.0F);
    const Snapshot before(rig);

    Run run;
    const RequestCount requests;
    run.m_status = rig.remove(1, fail_in);
    requests.into(run);
    run.m_failed = rig.m_failed;
    if (run.m_status != ANIRA_OK) {
        EXPECT_TRUE(run.m_failed) << "the call failed for another reason: " << rig.m_message;
        EXPECT_EQ(run.m_status, ANIRA_ERROR_OUT_OF_MEMORY) << rig.m_message;
        EXPECT_EQ(t_commit.m_commits, 0U) << "the tail ran in a call that failed";
        expect_unchanged(rig, before);
        EXPECT_EQ(job_factor(rig, 1U), 3.0F) << "the variant the call did not remove runs";
        // The same call, with memory.
        EXPECT_EQ(rig.remove(1), ANIRA_OK) << rig.m_message;
    }
    EXPECT_EQ(t_commit.m_commits, 1U);
    EXPECT_EQ(t_commit.m_requests, 0U) << "the tail of an Async removal asked for memory";
    EXPECT_EQ(states_of(anira_handler_plan_report(rig.h())),
              (std::vector<uint32_t>{k_ready, k_removed}));
    EXPECT_EQ(rig.m_engine.m_unprepares.load(), 1);
    EXPECT_EQ(rig.m_engine.m_unloads.load(), 1);
    EXPECT_EQ(job_factor(rig), 2.0F);
    return run;
}

/// What fail_each_request() found.
struct Sweep {
    uint64_t m_failed = 0;  ///< the requests that were failed, one per run
    Run m_last;             ///< the run that no longer reached the request that was to fail
};

// Runs `call` (one of the two above) with its first request failing, then with its second, and
// so on until a run no longer reaches the request that was to fail: by then every request of
// the call that can be failed has failed once. Behind every run the core must go (nothing of
// the run is alive) and the process must hold as many blocks as before the first one. A log
// record would count as a block left behind: the logger keeps the first records of a process
// for a sink that is set later (tanh-lib's early buffers, 64 records each), so a run logs
// nothing, at the rig's level, and asks no entry for a status that is recorded and logged.
template <typename Call>
Sweep fail_each_request(Call&& call) {
    const auto traced = [&call](uint64_t nth) {
        SCOPED_TRACE("request " + std::to_string(nth) + " of the call fails");
        return call(nth);
    };
    // Once without a failure and once with one: what the process allocates once and keeps (the
    // first use of a status text, of the log, of this thread's trace) exists before the blocks
    // are counted.
    traced(0);
    traced(1);
    EXPECT_TRUE(anira_test::fresh_core());
    const int64_t before = live_blocks();
    Sweep sweep;
    while (!::testing::Test::HasFailure()) {
        const uint64_t nth = sweep.m_failed + 1;
        sweep.m_last = traced(nth);
        EXPECT_TRUE(anira_test::fresh_core()) << "request " << nth;
        EXPECT_EQ(live_blocks(), before) << "request " << nth << " failed: blocks left behind";
        if (!sweep.m_last.m_failed) {
            EXPECT_EQ(sweep.m_last.m_status, ANIRA_OK);
            break;
        }
        EXPECT_EQ(sweep.m_last.m_status, ANIRA_ERROR_OUT_OF_MEMORY)
            << "request " << nth << " failed and the call went on";
        sweep.m_failed = nth;
    }
    return sweep;
}

// anira_handler_add_variant on a playing handler, each of its allocations failing in turn: the
// model's validation, the build's session with its load, its prepare and its warm-up pass, the
// rows, the report, and what its commit publishes. Every one but those of the model's JSON
// record, which nlohmann::json makes (see the head of this file).
TEST(VariantSetAllocation, AnAddThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Sweep sweep =
        fail_each_request([](uint64_t nth) { return add_with_failing_request(nth, nullptr); });
    ASSERT_FALSE(HasFailure());
    // The two published versions, the report and the build's session alone are more than this.
    EXPECT_GE(sweep.m_failed, 32U) << "the operators of this file do not see the call";
    // The call asks for the same memory every time, so every request it makes was failed once
    // or is one of the record's.
    EXPECT_EQ(sweep.m_failed + sweep.m_last.m_exempted, sweep.m_last.m_requests);
    EXPECT_GT(sweep.m_last.m_exempted, 0U)
        << "the model's record makes no request any more: fail them like every other";
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
    RecordProperty("requests_failed", std::to_string(sweep.m_failed));
    RecordProperty("requests_of_the_model_record", std::to_string(sweep.m_last.m_exempted));
}

// The same sweep under a processor that fills the inference hooks: the add then also takes the
// hooks' estimate from the handler's rows and adds it to the figures of its plans. That part
// writes into the call's own measurements alone, so a request that fails on either side of it
// leaves the handler's rows, its report and the core's figures as they were, and the same call
// then adds the variant with the estimate in its row.
TEST(VariantSetAllocation, AnAddThatEstimatesTheHooksAndCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_processor_desc processor = hooked_processor();
    const Sweep sweep = fail_each_request(
        [&processor](uint64_t nth) { return add_with_failing_request(nth, &processor); });
    ASSERT_FALSE(HasFailure());
    EXPECT_GE(sweep.m_failed, 32U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed + sweep.m_last.m_exempted, sweep.m_last.m_requests);
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
    RecordProperty("requests_failed", std::to_string(sweep.m_failed));
}

// The same sweep beside an inline stream that ANIRA_EXECUTION_AUTO chose (an engine with
// ANIRA_ENGINE_FLAG_REALTIME_SAFE, figures far below the driver ratio), adding a plan on the
// engine without the flag: the add's pass runs on this thread, and the call also makes the two
// Warnings of such a plan (the engine without the promise, and the plan auto would not have
// chosen inline for), whose texts it builds whatever the log level lets through. A request that
// fails there, as anywhere else, leaves the handler as it was.
TEST(VariantSetAllocation, AnInlineAddThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const RigOptions options{.m_execution = ANIRA_EXECUTION_AUTO,
                             .m_driver_ratio = ANIRA_DRIVER_RATIO_AUTO,
                             .m_engine_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE};
    {
        const anira::ModelConfig two = gain_model("2");
        const Rig rig({&two}, ANIRA_LOG_ERROR, nullptr, options);
        ASSERT_EQ(anira_handler_get_execution(rig.h()), ANIRA_EXECUTION_INLINE)
            << "auto chose worker: the sweep would not run beside an inline stream";
    }
    const Sweep sweep = fail_each_request([&options](uint64_t nth) {
        return add_with_failing_request(nth, nullptr, options, k_unpromised_engine);
    });
    ASSERT_FALSE(HasFailure());
    EXPECT_GE(sweep.m_failed, 32U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed + sweep.m_last.m_exempted, sweep.m_last.m_requests);
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
    RecordProperty("requests_failed", std::to_string(sweep.m_failed));
}

// anira_handler_remove_variant on a playing handler, each of its allocations failing in turn:
// the plan list, the report, and what its tail publishes.
TEST(VariantSetAllocation, ARemovalThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Sweep sweep = fail_each_request(remove_with_failing_request);
    ASSERT_FALSE(HasFailure());
    // The plan list, the report, the two published versions and the room of the lists.
    EXPECT_GE(sweep.m_failed, 8U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed, sweep.m_last.m_requests) << "a request of the call was not failed";
    EXPECT_EQ(sweep.m_last.m_exempted, 0U);
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
}

// The add beside an Async handler's jobs (#359), each of its allocations failing in turn: the
// model's validation, the build's session with its loads and its prepares, the jobs' bindings,
// the rows, the report and what its commit publishes; the model's JSON record excepted.
TEST(VariantSetAllocation, AnAsyncAddThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Sweep sweep =
        fail_each_request([](uint64_t nth) { return async_add_with_failing_request(nth); });
    ASSERT_FALSE(HasFailure());
    EXPECT_GE(sweep.m_failed, 8U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed + sweep.m_last.m_exempted, sweep.m_last.m_requests)
        << "a request of the call was not failed";
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
}

// The add beside an Async handler's jobs under a contract deadline (#356), likewise: its
// allocations include the build session's ticket table, its pool and its warm-up pass.
TEST(VariantSetAllocation, AnAsyncAddUnderADeadlineThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Sweep sweep = fail_each_request(
        [](uint64_t nth) { return async_add_with_failing_request(nth, /*deadline_ms=*/60000.0); });
    ASSERT_FALSE(HasFailure());
    EXPECT_GE(sweep.m_failed, 8U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed + sweep.m_last.m_exempted, sweep.m_last.m_requests)
        << "a request of the call was not failed";
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
}

// The removal beside an Async handler's jobs (#359), likewise.
TEST(VariantSetAllocation, AnAsyncRemovalThatCannotAllocateChangesNothing) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Sweep sweep = fail_each_request(async_remove_with_failing_request);
    ASSERT_FALSE(HasFailure());
    EXPECT_GE(sweep.m_failed, 8U) << "the operators of this file do not see the call";
    EXPECT_EQ(sweep.m_failed, sweep.m_last.m_requests) << "a request of the call was not failed";
    EXPECT_EQ(sweep.m_last.m_exempted, 0U);
    RecordProperty("requests", std::to_string(sweep.m_last.m_requests));
}

}  // namespace
