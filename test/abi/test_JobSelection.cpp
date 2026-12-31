// A job's own variant or backend (#358, D13): the extension kinds "job_variant" and
// "job_backend" on a job's options, resolved at anira_handler_submit to a plan as the selection
// entries resolve the handler's (anira_handler_set_variant, _set_backend); a pair without a plan
// refused at submit with no ticket; the submitters' reader slots of the plan table.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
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
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../support/rtsan_disabled.h"
#include "capi/backend_id.h"
#include "capi/handler.h"
#include "capi/selection.h"
#include "handler_support.h"
#include "scheduler/JobTable.h"
#include "scheduler/SessionElement.h"

namespace {

/// The engine of most rows: it serves the CPU path and a custom provider.
constexpr const char* k_engine = "org.example.job_factors";
/// A second engine, on the CPU path alone, whose entry the second variant has and the first not.
constexpr const char* k_other_engine = "org.example.job_factors_b";
constexpr const char* k_npu = "com.example.npu";
constexpr std::array<const char*, 2> k_served{"cpu", k_npu};
/// What a loaded model on k_npu multiplies its path's factor by.
constexpr float k_npu_factor = 16.0F;
constexpr int64_t k_window_max = 4096;

// ---- the engine ------------------------------------------------------------------------------

/// A registered C engine whose loaded model is a gain: output 0 is input 0 times a factor, the
/// number the entry's path spells ("2" is 2) times k_npu_factor on the provider k_npu, so every
/// plan of the table writes a factor of its own. Per-call lengths (a Buffer job's extent).
struct FactorEngine {
    struct Loaded {
        float m_factor = 1.0F;
    };
    std::atomic<int> m_calls{0};
};

anira_status ANIRA_CALL factor_load(const anira_engine_load_info* info,
                                    void* /*user_data*/,
                                    void** out_loaded) {
    const char* path = anira_model_config_model_path(info->model, info->row);
    if (path == nullptr) { return ANIRA_ERROR_CONFIG; }
    auto loaded = std::make_unique<FactorEngine::Loaded>();
    loaded->m_factor = static_cast<float>(std::atof(path));
    if (info->provider_id != nullptr && std::string_view(info->provider_id) == k_npu) {
        loaded->m_factor *= k_npu_factor;
    }
    *out_loaded = loaded.release();
    return ANIRA_OK;
}

void ANIRA_CALL factor_unload(void* loaded, void* /*user_data*/) {
    delete static_cast<FactorEngine::Loaded*>(loaded);
}

anira_status ANIRA_CALL factor_process(const anira_engine_ctx* ctx,
                                       void* /*prepared*/,
                                       void* user_data) {
    const auto* loaded = static_cast<const FactorEngine::Loaded*>(ctx->loaded);
    if (loaded == nullptr) { return ANIRA_ERROR_INTERNAL; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const size_t count =
        std::min(anira_test::elements_of(ctx->inputs[0]), anira_test::elements_of(ctx->outputs[0]));
    for (size_t i = 0; i < count; ++i) { out[i] = in[i] * loaded->m_factor; }
    static_cast<FactorEngine*>(user_data)->m_calls.fetch_add(1);
    return ANIRA_OK;
}

/// The engine's edge statement: the provider rule's on the CPU path (zero-copy), a device of its
/// own memory on k_npu (where no probe established which), so that every plan has a known edge
/// and an edge cost can keep them all.
anira_status ANIRA_CALL factor_edge(void* /*loaded*/,
                                    uint32_t /*is_input*/,
                                    uint32_t /*slot*/,
                                    anira_engine_edge* out,
                                    void* /*user_data*/) noexcept {
    if (out->edge_class == static_cast<uint32_t>(ANIRA_EDGE_UNKNOWN)) {
        out->edge_class = static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER);
    }
    return ANIRA_OK;
}

anira_custom_engine* make_factor_engine(FactorEngine& engine,
                                        const char* id,
                                        std::span<const char* const> providers = {}) {
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.user_data = &engine;
    desc.flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
    desc.load = factor_load;
    desc.unload = factor_unload;
    desc.process = factor_process;
    desc.edge = factor_edge;
    desc.providers = providers.empty() ? nullptr : providers.data();
    desc.num_providers = static_cast<uint32_t>(providers.size());
    anira_custom_engine* object = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_custom_engine_create(id, &desc, &object, &err), ANIRA_OK) << err.message;
    return object;
}

// ---- the models and the rig --------------------------------------------------------------------

/// A Buffer tensor [1, T] of float32 whose Time extent the job sets (a window of [1,
/// k_window_max] on an input).
anira::TensorSpec buffer_tensor(const char* name, bool window) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    if (window) { spec.window(1, k_window_max, 0); }
    return spec;
}

/// A Buffer job's model ("in" to "out", [1, T]) over an entry of k_engine whose path spells its
/// factor, and, with `other`, an entry of k_other_engine whose path spells that one's.
anira::ModelConfig factor_model(const char* factor, const char* other = nullptr) {
    anira::ModelConfig model;
    model.add_model_path(k_engine, factor);
    if (other != nullptr) { model.add_model_path(k_other_engine, other); }
    model.input(buffer_tensor("in", true));
    model.output(buffer_tensor("out", false));
    model.max_instances(2);
    return model;
}

anira_backend_id candidate(const char* engine_id, const char* provider_id = nullptr) {
    return {.struct_size = sizeof(anira_backend_id),
            .engine = ANIRA_ENGINE_CUSTOM,
            .provider = static_cast<uint32_t>(provider_id != nullptr ? ANIRA_PROVIDER_CUSTOM
                                                                     : ANIRA_PROVIDER_CPU),
            .engine_id = engine_id,
            .provider_id = provider_id};
}

/// A handler prepared under an Async contract over two variants of one form: variant 0 is a gain
/// of 2 on k_engine, variant 1 a gain of 4 on k_engine and of 8 on k_other_engine; each entry of
/// k_engine runs on the CPU path and on k_npu (16 times its factor). Five plans: variant 0 on
/// k_engine/cpu (2) and k_engine/npu (32), variant 1 on k_engine/cpu (4), k_engine/npu (64) and
/// k_other_engine/cpu (8). The selection starts at plan 0. With `remove_second` variant 1 is
/// removed before the prepare: two plans, both of variant 0. With `edge_cost` the contract has
/// that edge cost.
class Rig {
public:
    explicit Rig(uint32_t parallel = 0,
                 uint32_t max_tickets = 0,
                 uint32_t threads = 2,
                 bool remove_second = false,
                 std::optional<anira_edge_class> edge_cost = std::nullopt)
        : m_context(threads) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        anira_custom_engine* const first = make_factor_engine(m_engine, k_engine, k_served);
        anira_custom_engine* const second = make_factor_engine(m_other, k_other_engine);
        anira_test::add_engine(m_pipeline, first);
        anira_test::add_engine(m_pipeline, second);
        anira_custom_engine_destroy(first);
        anira_custom_engine_destroy(second);
        const anira::ModelConfig variant0 = factor_model("2");
        const anira::ModelConfig variant1 = factor_model("4", "8");
        const std::array<const anira_model_config*, 2> variants{variant0.native(),
                                                                variant1.native()};
        const std::array<anira_backend_id, 3> candidates{candidate(k_engine),
                                                         candidate(k_engine, k_npu),
                                                         candidate(k_other_engine)};
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               variants.data(),
                                               static_cast<uint32_t>(variants.size()),
                                               candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &err),
                  ANIRA_OK)
            << err.message;
        EXPECT_EQ(anira_handler_create(m_context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
        if (remove_second) {
            EXPECT_EQ(anira_handler_remove_variant(m_handler, 1, &err), ANIRA_OK) << err.message;
        }
        anira::Async async;
        async.parallel = parallel;
        async.max_tickets = max_tickets;
        async.edge_cost = edge_cost;
        async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
        const anira::ContractHandle contract(async);
        m_status = anira_handler_prepare(m_handler, contract.native(), &err);
        m_message = err.message;
    }
    ~Rig() {
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_handler* h() const noexcept { return m_handler; }

    /// The dense index of the plan of `variant` on `engine_id` and `provider_id` (NULL: the CPU
    /// path), as anira_plan_report_find finds it; -1 for none.
    int plan_of(uint32_t variant, const char* engine_id, const char* provider_id = nullptr) const {
        anira_plan_query query = ANIRA_PLAN_QUERY_INIT;
        query.variant = variant;
        query.backend = candidate(engine_id, provider_id);
        uint32_t plan = 0;
        const anira_status status =
            anira_plan_report_find(anira_handler_plan_report(m_handler), &query, &plan);
        return status == ANIRA_OK ? static_cast<int>(plan) : -1;
    }

    FactorEngine m_engine;  ///< before the handler, which dies first
    FactorEngine m_other;
    anira_status m_status = ANIRA_OK;
    std::string m_message;

private:
    anira_test::Context m_context;
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
};

/// A job's options, destroyed with the object.
class Options {
public:
    Options() { EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK); }
    ~Options() { anira_job_options_destroy(m_options); }
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
    Options(Options&&) = delete;
    Options& operator=(Options&&) = delete;

    anira_job_options* get() const noexcept { return m_options; }

private:
    anira_job_options* m_options = nullptr;
};

anira_ext_job_variant job_variant(uint32_t variant) {
    anira_ext_job_variant record = ANIRA_EXT_JOB_VARIANT_INIT;
    record.variant = variant;
    return record;
}

anira_ext_job_backend job_backend(anira_backend_id backend) {
    anira_ext_job_backend record = ANIRA_EXT_JOB_BACKEND_INIT;
    record.backend = backend;
    return record;
}

/// A packed host tensor [1, n] over `data`.
anira_tensor row(float* data, int64_t n) {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, n};
    anira_tensor_init_host(&tensor, data, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// Waits for a ticket's job to end; its status (ANIRA_TICKET_PENDING at the timeout).
/// Waits for a ticket's job to end; its status. A job still pending after 10 s (a test that
/// failed) is cancelled and waited for without a bound before ANIRA_TICKET_PENDING is answered, so
/// the caller's buffers outlive it.
anira_ticket_status wait_ended(anira_handler* handler, anira_ticket ticket) {
    const anira_ticket_status status = anira_handler_ticket_wait(handler, ticket, 10000.0);
    if (status != ANIRA_TICKET_PENDING) { return status; }
    static_cast<void>(anira_handler_ticket_cancel(handler, ticket));
    static_cast<void>(anira_handler_ticket_wait(handler, ticket, ANIRA_WAIT_FOREVER));
    return ANIRA_TICKET_PENDING;
}

constexpr int64_t k_n = 16;

/// One job of ones through `options`: what it ran. The factor its output holds (NaN where the
/// job did not end DONE or wrote nothing), its plan, the submit's status.
struct Ran {
    anira_status m_status = ANIRA_OK;
    anira_ticket m_ticket = ANIRA_TICKET_INVALID;
    float m_factor = -1.0F;
    int m_plan = -1;
    anira_ticket_status m_ended = ANIRA_TICKET_PENDING;
};

Ran run_job(anira_handler* handler, const anira_job_options* options) {
    std::vector<float> in(k_n, 1.0F);
    std::vector<float> out(k_n, -1.0F);
    const anira_tensor input = row(in.data(), k_n);
    const anira_tensor output = row(out.data(), k_n);
    Ran ran;
    ran.m_status =
        anira_handler_submit(handler, &input, 1, &output, 1, options, -1.0, nullptr, &ran.m_ticket);
    if (ran.m_status != ANIRA_OK) {
        EXPECT_EQ(ran.m_ticket, ANIRA_TICKET_INVALID) << "a refused submit leaves no ticket";
        EXPECT_EQ(out[0], -1.0F) << "a refused job writes nothing";
        return ran;
    }
    ran.m_ended = wait_ended(handler, ran.m_ticket);
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    EXPECT_EQ(anira_handler_ticket_info(handler, ran.m_ticket, &info), ANIRA_OK);
    ran.m_plan = static_cast<int>(info.plan);
    ran.m_factor = out[0];
    for (int64_t i = 1; i < k_n; ++i) { EXPECT_EQ(out[static_cast<size_t>(i)], out[0]) << i; }
    EXPECT_EQ(anira_handler_ticket_close(handler, ran.m_ticket), ANIRA_OK);
    return ran;
}

anira_job_counts counts_of(const anira_handler* handler) {
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(handler, &counts), ANIRA_OK);
    return counts;
}

}  // namespace

// ============================================================================================
// The plans of a flexible window on a custom provider
// ============================================================================================

// Every plan on a custom provider keeps the provider's name under a flexible window (the jobs'
// Buffer of [1, 4096]): its row names it (the pair rule: ANIRA_PROVIDER_CUSTOM with its name), and
// the engine's load sees it. The check of per-call lengths, which runs over such a window, once
// moved every kept plan's name out when it dropped none.
TEST(AbiJobSelection, APlanOnACustomProviderKeepsItsNameUnderAFlexibleWindow) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const anira_plan_report* report = anira_handler_plan_report(rig.h());
    uint32_t count = anira_plan_report_num_plans(report);
    ASSERT_EQ(count, 5U);
    std::vector<anira_plan_info> rows(count);
    ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    int on_npu = 0;
    for (const anira_plan_info& row : rows) {
        if (row.provider != static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM)) {
            EXPECT_EQ(row.provider_id, nullptr);
            continue;
        }
        ++on_npu;
        ASSERT_NE(row.provider_id, nullptr) << "plan of variant " << row.variant;
        EXPECT_STREQ(row.provider_id, k_npu);
    }
    EXPECT_EQ(on_npu, 2);
    const int variant0_npu = rig.plan_of(0, k_engine, k_npu);
    ASSERT_GE(variant0_npu, 0);
    ASSERT_EQ(anira_handler_set_plan(rig.h(), static_cast<uint32_t>(variant0_npu)), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), nullptr).m_factor, 32.0F) << "the load saw the provider's name";
}

// The same under an edge cost that drops no plan: its check (drop_plans_over_edge_cost) moved
// every plan it kept out of the list too, and kept that list when it dropped none, so the rows of
// the plans on the custom provider lost its name and no lookup found them.
TEST(AbiJobSelection, APlanOnACustomProviderKeepsItsNameUnderAnEdgeCost) {
    const Rig rig(0, 0, 2, false, ANIRA_EDGE_DEDICATED_TRANSFER);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_plan_report_num_plans(anira_handler_plan_report(rig.h())), 5U)
        << "every plan is within the edge cost";
    const int variant0_npu = rig.plan_of(0, k_engine, k_npu);
    const int variant1_npu = rig.plan_of(1, k_engine, k_npu);
    ASSERT_GE(variant0_npu, 0);
    ASSERT_GE(variant1_npu, 0);
    ASSERT_EQ(anira_handler_set_plan(rig.h(), static_cast<uint32_t>(variant1_npu)), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), nullptr).m_factor, 64.0F);
}

// A session's plan table read as rows (white-box): a slot as a ready row of its variant and
// backend, an entry a removal emptied (NULL) as a removed row, which no query matches, so the
// resolver passes it over. A prepared Async handler meets no such entry in this pre-release (its
// variants change while it is unprepared alone); a live removal (#359) leaves one.
TEST(AbiJobSelection, AnEmptiedEntryOfThePlanTableReadsAsARemovedRow) {
    const anira_plan_info removed = anira::capi::plan_row(nullptr);
    EXPECT_EQ(removed.state, static_cast<uint32_t>(ANIRA_PLAN_REMOVED));
    const anira_plan_query every = ANIRA_PLAN_QUERY_INIT;
    EXPECT_FALSE(anira::capi::matches(removed, every));
    anira::SessionElement::PlanSlot slot;
    slot.m_variant = 3;
    slot.m_engine = ANIRA_ENGINE_CUSTOM;
    slot.m_engine_id = k_engine;
    slot.m_provider = ANIRA_PROVIDER_CUSTOM;
    slot.m_provider_id = k_npu;
    const anira_plan_info row = anira::capi::plan_row(&slot);
    EXPECT_EQ(row.state, static_cast<uint32_t>(ANIRA_PLAN_READY));
    EXPECT_EQ(row.variant, 3U);
    EXPECT_EQ(row.engine, static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM));
    EXPECT_STREQ(row.engine_id, k_engine);
    EXPECT_EQ(row.provider, static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM));
    EXPECT_STREQ(row.provider_id, k_npu);
    const std::vector<anira::SessionElement::PlanSlot*> table{nullptr, &slot};
    anira_plan_query query = ANIRA_PLAN_QUERY_INIT;
    query.variant = 3;
    query.backend = candidate(k_engine, k_npu);
    uint32_t plan = 0;
    ASSERT_TRUE(anira::capi::resolve_plan(table, query, plan));
    EXPECT_EQ(plan, 1U) << "the emptied entry is passed over";
    query.variant = 2;
    EXPECT_FALSE(anira::capi::resolve_plan(table, query, plan));
}

// ============================================================================================
// The job's own variant and backend
// ============================================================================================

// The acceptance of #358: a job runs on the variant its extension names while the selection names
// another; the selection stays where it was, and a job without the extension runs the selected
// plan. The struct form, the JSON twin and the C++ value alike.
TEST(AbiJobSelection, AJobRunsOnTheVariantItsExtensionNamesWhileTheSelectionNamesAnother) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_handler_get_plan(rig.h()), 0U);
    ASSERT_EQ(rig.plan_of(0, k_engine), 0);
    const int variant1_cpu = rig.plan_of(1, k_engine);
    ASSERT_GE(variant1_cpu, 0);

    const Ran plain = run_job(rig.h(), nullptr);
    ASSERT_EQ(plain.m_status, ANIRA_OK);
    EXPECT_EQ(plain.m_ended, ANIRA_TICKET_DONE);
    EXPECT_EQ(plain.m_factor, 2.0F) << "the selected plan: variant 0 on the CPU path";
    EXPECT_EQ(plain.m_plan, 0);

    const Options borrowed;
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(borrowed.get(), &second.header), ANIRA_OK);
    const Ran chosen = run_job(rig.h(), borrowed.get());
    ASSERT_EQ(chosen.m_status, ANIRA_OK);
    EXPECT_EQ(chosen.m_ended, ANIRA_TICKET_DONE);
    EXPECT_EQ(chosen.m_factor, 4.0F) << "variant 1 on the backend selected (the CPU path)";
    EXPECT_EQ(chosen.m_plan, variant1_cpu);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the job's choice moves no selection";

    const Options parsed;
    const std::string_view text = R"({"version": 1, "variant": 1})";
    ASSERT_EQ(anira_job_options_set_ext_json(parsed.get(), "job_variant", text.data(), text.size()),
              ANIRA_OK);
    const Ran from_json = run_job(rig.h(), parsed.get());
    EXPECT_EQ(from_json.m_factor, 4.0F);
    EXPECT_EQ(from_json.m_plan, variant1_cpu);

    anira::JobOptionsHandle wrapped;
    wrapped.ext(anira::ext::JobVariant{.variant = 1});
    const Ran from_cxx = run_job(rig.h(), wrapped.native());
    EXPECT_EQ(from_cxx.m_factor, 4.0F);
    EXPECT_EQ(from_cxx.m_plan, variant1_cpu);

    // A job after them runs the selection again.
    EXPECT_EQ(run_job(rig.h(), nullptr).m_factor, 2.0F);
}

// A job's backend: the first plan of the selected variant on the engine and the provider it names,
// each exact or left open; beside a variant, the pair of both. What the job keeps of the
// selection is the selection at its submit: after set_plan moved it, the kept axis follows.
TEST(AbiJobSelection, AJobRunsOnTheBackendItsExtensionNamesAndKeepsTheOtherAxisOfTheSelection) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const int variant0_npu = rig.plan_of(0, k_engine, k_npu);
    const int variant1_cpu = rig.plan_of(1, k_engine);
    const int variant1_npu = rig.plan_of(1, k_engine, k_npu);
    const int variant1_other = rig.plan_of(1, k_other_engine);
    ASSERT_GE(variant0_npu, 0);
    ASSERT_GE(variant1_cpu, 0);
    ASSERT_GE(variant1_npu, 0);
    ASSERT_GE(variant1_other, 0);

    const Options npu;
    const anira_ext_job_backend on_npu = job_backend(candidate(k_engine, k_npu));
    ASSERT_EQ(anira_job_options_set_ext(npu.get(), &on_npu.header), ANIRA_OK);
    Ran ran = run_job(rig.h(), npu.get());
    ASSERT_EQ(ran.m_status, ANIRA_OK);
    EXPECT_EQ(ran.m_factor, 32.0F) << "variant 0 (selected) on k_npu";
    EXPECT_EQ(ran.m_plan, variant0_npu);

    // The provider alone: any engine on k_npu.
    const Options provider_only;
    anira_backend_id any_engine = ANIRA_BACKEND_ID_INIT;
    any_engine.provider = ANIRA_PROVIDER_CUSTOM;
    any_engine.provider_id = k_npu;
    const anira_ext_job_backend on_any_engine = job_backend(any_engine);
    ASSERT_EQ(anira_job_options_set_ext(provider_only.get(), &on_any_engine.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), provider_only.get()).m_plan, variant0_npu);

    // Both axes: the pair the job names, whatever is selected.
    const Options both;
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(both.get(), &second.header), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_ext(both.get(), &on_npu.header), ANIRA_OK);
    ran = run_job(rig.h(), both.get());
    EXPECT_EQ(ran.m_factor, 64.0F);
    EXPECT_EQ(ran.m_plan, variant1_npu);

    // The JSON twin and the C++ value of a backend.
    const Options parsed;
    const std::string_view text = R"({"engine": "org.example.job_factors_b", "provider": "cpu"})";
    const anira_ext_job_variant first_json = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(parsed.get(), &first_json.header), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_ext_json(parsed.get(), "job_backend", text.data(), text.size()),
              ANIRA_OK);
    ran = run_job(rig.h(), parsed.get());
    EXPECT_EQ(ran.m_factor, 8.0F);
    EXPECT_EQ(ran.m_plan, variant1_other);
    // The handle copies the ids: the caller's strings may die behind the ext() call.
    std::string engine_id = k_engine;
    std::string provider_id = k_npu;
    anira::JobOptionsHandle wrapped;
    wrapped.ext(anira::ext::JobBackend{.backend = {.engine = ANIRA_ENGINE_CUSTOM,
                                                   .provider = ANIRA_PROVIDER_CUSTOM,
                                                   .engine_id = engine_id.c_str(),
                                                   .provider_id = provider_id.c_str()}});
    engine_id.assign("org.example.gone");
    provider_id.assign("gone");
    EXPECT_EQ(run_job(rig.h(), wrapped.native()).m_plan, variant0_npu);

    // The selection moved to variant 1 on k_npu: a job's variant keeps that backend, a job's
    // backend that variant.
    ASSERT_EQ(anira_handler_set_plan(rig.h(), static_cast<uint32_t>(variant1_npu)), ANIRA_OK);
    const Options first;
    const anira_ext_job_variant zero = job_variant(0);
    ASSERT_EQ(anira_job_options_set_ext(first.get(), &zero.header), ANIRA_OK);
    ran = run_job(rig.h(), first.get());
    EXPECT_EQ(ran.m_factor, 32.0F) << "variant 0 on the selected k_npu";
    EXPECT_EQ(ran.m_plan, variant0_npu);
    const Options cpu;
    const anira_ext_job_backend on_cpu = job_backend(candidate(k_engine));
    ASSERT_EQ(anira_job_options_set_ext(cpu.get(), &on_cpu.header), ANIRA_OK);
    ran = run_job(rig.h(), cpu.get());
    EXPECT_EQ(ran.m_factor, 4.0F) << "the selected variant 1 on the CPU path";
    EXPECT_EQ(ran.m_plan, variant1_cpu);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), static_cast<uint32_t>(variant1_npu));
}

// The acceptance of #358: a pair without a plan refuses the submit with ANIRA_ERROR_NOT_FOUND and
// makes no ticket (nothing submitted, nothing counted, nothing written), recorded in rt_error;
// a variant past the list and ANIRA_VARIANT_ANY are no plan's variant, an engine no plan runs no
// plan's backend. The pair of the same two axes that has a plan runs.
TEST(AbiJobSelection, APairWithoutAPlanIsRefusedAtSubmitWithNoTicket) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const auto refused = [&rig](const anira_job_options* options, const char* what) {
        const anira_job_counts before = counts_of(rig.h());
        const int calls = rig.m_engine.m_calls.load() + rig.m_other.m_calls.load();
        const Ran ran = run_job(rig.h(), options);
        EXPECT_EQ(ran.m_status, ANIRA_ERROR_NOT_FOUND) << what;
        EXPECT_EQ(ran.m_ticket, ANIRA_TICKET_INVALID) << what;
        EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_ERROR_NOT_FOUND) << what;
        const anira_job_counts after = counts_of(rig.h());
        EXPECT_EQ(after.submitted, before.submitted) << what;
        EXPECT_EQ(after.refused, before.refused) << what << ": no back-pressure";
        EXPECT_EQ(after.open, 0U) << what;
        EXPECT_EQ(rig.m_engine.m_calls.load() + rig.m_other.m_calls.load(), calls) << what;
    };

    // k_other_engine runs variant 1 alone: the selected variant 0 has no plan on it.
    const Options other;
    const anira_ext_job_backend on_other = job_backend(candidate(k_other_engine));
    ASSERT_EQ(anira_job_options_set_ext(other.get(), &on_other.header), ANIRA_OK);
    refused(other.get(), "variant 0 on k_other_engine");

    const Options past;
    const anira_ext_job_variant third = job_variant(2);
    ASSERT_EQ(anira_job_options_set_ext(past.get(), &third.header), ANIRA_OK);
    refused(past.get(), "variant 2 of two");

    const Options any;
    const anira_ext_job_variant every = job_variant(ANIRA_VARIANT_ANY);
    ASSERT_EQ(anira_job_options_set_ext(any.get(), &every.header), ANIRA_OK);
    refused(any.get(), "ANIRA_VARIANT_ANY");

    const Options elsewhere;
    anira_backend_id onnxruntime = ANIRA_BACKEND_ID_INIT;
    onnxruntime.engine = ANIRA_ENGINE_ONNXRUNTIME;
    const anira_ext_job_backend on_onnxruntime = job_backend(onnxruntime);
    ASSERT_EQ(anira_job_options_set_ext(elsewhere.get(), &on_onnxruntime.header), ANIRA_OK);
    refused(elsewhere.get(), "an engine without a plan");

    const Options parsed;
    const std::string_view text = R"({"variant": 7})";
    ASSERT_EQ(anira_job_options_set_ext_json(parsed.get(), "job_variant", text.data(), text.size()),
              ANIRA_OK);
    refused(parsed.get(), "variant 7, JSON");

    // The same backend beside variant 1 is a pair with a plan.
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(other.get(), &second.header), ANIRA_OK);
    const Ran ran = run_job(rig.h(), other.get());
    ASSERT_EQ(ran.m_status, ANIRA_OK);
    EXPECT_EQ(ran.m_factor, 8.0F);
    EXPECT_EQ(ran.m_plan, rig.plan_of(1, k_other_engine));
    EXPECT_EQ(counts_of(rig.h()).submitted, 1U);
}

// A record of the two kinds that cannot be read refuses the submit with
// ANIRA_ERROR_INVALID_ARGUMENT and no ticket: a job_variant that ends before its variant, a
// job_backend that ends before the backend's engine and provider, a backend against the pair
// rule. The records are borrowed and read at every submit, so a record mended between two submits
// runs.
TEST(AbiJobSelection, AChoiceThatCannotBeReadIsRefusedAtSubmit) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options options;
    anira_ext_job_variant variant = job_variant(1);
    variant.header.struct_size = sizeof(anira_ext_header);
    ASSERT_EQ(anira_job_options_set_ext(options.get(), &variant.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_ERROR_INVALID_ARGUMENT);
    variant.header.struct_size = sizeof(anira_ext_job_variant);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_factor, 4.0F) << "mended between two submits";

    const Options unpaired;
    anira_backend_id custom_without_id = ANIRA_BACKEND_ID_INIT;
    custom_without_id.engine = ANIRA_ENGINE_CUSTOM;
    anira_ext_job_backend backend = job_backend(custom_without_id);
    ASSERT_EQ(anira_job_options_set_ext(unpaired.get(), &backend.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), unpaired.get()).m_status, ANIRA_ERROR_INVALID_ARGUMENT);
    backend.backend = candidate(k_engine, k_npu);
    backend.header.struct_size = offsetof(anira_ext_job_backend, backend) + sizeof(uint32_t);
    EXPECT_EQ(run_job(rig.h(), unpaired.get()).m_status, ANIRA_ERROR_INVALID_ARGUMENT)
        << "a record that ends inside the backend's head";
    backend.header.struct_size = sizeof(anira_ext_job_backend);
    EXPECT_EQ(run_job(rig.h(), unpaired.get()).m_factor, 32.0F);
    // The backend's own struct_size bounds what is read of it, as a plan query's: a backend that
    // ends before its ids names a custom provider without its name (the pair rule refuses it),
    // and the CPU path with no id at all (any engine on it: the selected variant's first plan).
    backend.backend.struct_size = anira::capi::k_backend_id_head;
    EXPECT_EQ(run_job(rig.h(), unpaired.get()).m_status, ANIRA_ERROR_INVALID_ARGUMENT)
        << "the provider's name lies past the backend's struct_size";
    backend.backend.engine = ANIRA_ENGINE_NONE;
    backend.backend.provider = ANIRA_PROVIDER_CPU;
    EXPECT_EQ(run_job(rig.h(), unpaired.get()).m_factor, 2.0F);
    EXPECT_EQ(counts_of(rig.h()).submitted, 3U);
}

// The submit consumes the two kinds itself, so a job with them alone runs; any other extension on
// its options is still consumed by nothing and fails the job at its start (the ticket handed out,
// the job FAILED with ANIRA_ERROR_EXTENSION_UNCONSUMED), and so does a record of the two kinds at
// a version this build does not register.
TEST(AbiJobSelection, TheTwoKindsAreConsumedAndAnyOtherStillFailsTheJobAtItsStart) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const auto failed = [&rig](const anira_job_options* options, const char* what) {
        const Ran ran = run_job(rig.h(), options);
        ASSERT_EQ(ran.m_status, ANIRA_OK) << what << ": no refusal of the submit";
        EXPECT_EQ(ran.m_ended, ANIRA_TICKET_FAILED) << what;
        EXPECT_EQ(ran.m_factor, -1.0F) << what << ": no inference";
    };
    const Options consumed;
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(consumed.get(), &second.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), consumed.get()).m_ended, ANIRA_TICKET_DONE);

    const Options beside;
    ASSERT_EQ(anira_job_options_set_ext(beside.get(), &second.header), ANIRA_OK);
    anira_ext_entry entry = ANIRA_EXT_ENTRY_INIT;
    entry.name = "forward";
    ASSERT_EQ(anira_job_options_set_ext(beside.get(), &entry.header), ANIRA_OK);
    failed(beside.get(), "an entry beside a job_variant");

    const Options later;
    anira_ext_job_variant version2 = job_variant(1);
    version2.header.version = 2;
    ASSERT_EQ(anira_job_options_set_ext(later.get(), &version2.header), ANIRA_OK);
    failed(later.get(), "a job_variant of version 2");
    const Ran ran = run_job(rig.h(), later.get());
    anira_error error = ANIRA_ERROR_INIT;
    ASSERT_EQ(ran.m_status, ANIRA_OK);
    // run_job closed the ticket; one more job, read before it is closed.
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    std::vector<float> in(k_n, 1.0F);
    std::vector<float> out(k_n, -1.0F);
    const anira_tensor input = row(in.data(), k_n);
    const anira_tensor output = row(out.data(), k_n);
    ASSERT_EQ(
        anira_handler_submit(rig.h(), &input, 1, &output, 1, later.get(), -1.0, nullptr, &ticket),
        ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.h(), ticket), ANIRA_TICKET_FAILED);
    ASSERT_EQ(anira_handler_ticket_error(rig.h(), ticket, &error), ANIRA_OK);
    EXPECT_EQ(error.status, ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_NE(std::string_view(error.message).find("job_variant and job_backend, version 1"),
              std::string_view::npos)
        << error.message;
    EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);

    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.done, 1U);
    EXPECT_EQ(counts.failed, 4U);
}

// One slot per kind across the two forms of a job's options: a set of a kind replaces the kind's
// other form, whichever came first.
TEST(AbiJobSelection, TheStructAndTheJsonFormOfAKindAreOneSlot) {
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options options;
    const std::string_view text = R"({"variant": 1})";
    ASSERT_EQ(
        anira_job_options_set_ext_json(options.get(), "job_variant", text.data(), text.size()),
        ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_factor, 4.0F);
    const anira_ext_job_variant first = job_variant(0);
    ASSERT_EQ(anira_job_options_set_ext(options.get(), &first.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_factor, 2.0F) << "the struct replaced the JSON";
    ASSERT_EQ(
        anira_job_options_set_ext_json(options.get(), "job_variant", text.data(), text.size()),
        ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_factor, 4.0F) << "the JSON replaced the struct";
    // A set that fails replaces nothing: the struct set again stays beside a refused JSON.
    ASSERT_EQ(anira_job_options_set_ext(options.get(), &first.header), ANIRA_OK);
    const std::string_view broken = R"({"variant": "one"})";
    EXPECT_EQ(
        anira_job_options_set_ext_json(options.get(), "job_variant", broken.data(), broken.size()),
        ANIRA_ERROR_JSON);
    EXPECT_EQ(run_job(rig.h(), options.get()).m_factor, 2.0F) << "the struct stayed";
}

// A variant removed before the prepare keeps its index and has no plan: a job that names it, alone
// or beside a backend only it ran on, is refused with ANIRA_ERROR_NOT_FOUND and no ticket.
TEST(AbiJobSelection, ARemovedVariantIsNoPlanToChoose) {
    const Rig rig(0, 0, 2, /*remove_second=*/true);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    ASSERT_EQ(anira_plan_report_num_plans(anira_handler_plan_report(rig.h())), 2U);
    const Options removed;
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(removed.get(), &second.header), ANIRA_OK);
    Ran ran = run_job(rig.h(), removed.get());
    EXPECT_EQ(ran.m_status, ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(ran.m_ticket, ANIRA_TICKET_INVALID);
    const anira_ext_job_backend on_other = job_backend(candidate(k_other_engine));
    ASSERT_EQ(anira_job_options_set_ext(removed.get(), &on_other.header), ANIRA_OK);
    EXPECT_EQ(run_job(rig.h(), removed.get()).m_status, ANIRA_ERROR_NOT_FOUND);
    const Options kept;
    const anira_ext_job_variant first = job_variant(0);
    ASSERT_EQ(anira_job_options_set_ext(kept.get(), &first.header), ANIRA_OK);
    ran = run_job(rig.h(), kept.get());
    EXPECT_EQ(ran.m_status, ANIRA_OK);
    EXPECT_EQ(ran.m_factor, 2.0F);
    EXPECT_EQ(counts_of(rig.h()).submitted, 1U);
}

// ============================================================================================
// Concurrent submitters and the reader slots
// ============================================================================================

// The acceptance of #358: eight submitters at once, each with a choice of its own (both axes, one
// of them, or none) while a ninth thread moves the selection between variant 0 and variant 1 on
// the CPU path: every job ends DONE on the plan its choice resolves to against the selection of
// its submit, which is one of the two the mover set. A submit that finds every reader slot or
// every ticket held answers ANIRA_ERROR_CAPACITY and is submitted again. Under ThreadSanitizer the
// reader slots' claims, the plan table's reads and the job records.
TEST(AbiJobSelection, EightConcurrentSubmittersEachGetThePlanOfTheirOwnChoice) {
    const Rig rig(/*parallel=*/2, /*max_tickets=*/64, /*threads=*/2);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const int variant0_cpu = rig.plan_of(0, k_engine);
    const int variant1_cpu = rig.plan_of(1, k_engine);
    const int variant0_npu = rig.plan_of(0, k_engine, k_npu);
    const int variant1_npu = rig.plan_of(1, k_engine, k_npu);
    ASSERT_GE(variant1_cpu, 0);

    // Per submitter: its options and the factors its jobs may run (two where the axis it leaves
    // to the selection is the variant, which the mover flips).
    struct Choice {
        std::vector<float> m_factors;
        std::vector<int> m_plans;
    };
    const anira_ext_job_variant first = job_variant(0);
    const anira_ext_job_variant second = job_variant(1);
    const anira_ext_job_backend on_npu = job_backend(candidate(k_engine, k_npu));
    const anira_ext_job_backend on_cpu = job_backend(candidate(k_engine));
    constexpr int k_submitters = 8;
    std::array<Options, k_submitters> options;
    std::array<Choice, k_submitters> choices;
    for (int t = 0; t < k_submitters; ++t) {
        anira_job_options* mine = options.at(static_cast<size_t>(t)).get();
        Choice& choice = choices.at(static_cast<size_t>(t));
        switch (t % 4) {
            case 0:  // both axes: the pair, whatever the selection
                ASSERT_EQ(anira_job_options_set_ext(mine, &(t < 4 ? first : second).header),
                          ANIRA_OK);
                ASSERT_EQ(anira_job_options_set_ext(mine, &on_npu.header), ANIRA_OK);
                choice.m_factors = {t < 4 ? 32.0F : 64.0F};
                choice.m_plans = {t < 4 ? variant0_npu : variant1_npu};
                break;
            case 1:  // a variant: on the selected backend, the CPU path
                ASSERT_EQ(anira_job_options_set_ext(mine, &(t < 4 ? first : second).header),
                          ANIRA_OK);
                choice.m_factors = {t < 4 ? 2.0F : 4.0F};
                choice.m_plans = {t < 4 ? variant0_cpu : variant1_cpu};
                break;
            case 2:  // a backend: the selected variant on it
                ASSERT_EQ(anira_job_options_set_ext(mine, &(t < 4 ? on_npu : on_cpu).header),
                          ANIRA_OK);
                choice.m_factors =
                    t < 4 ? std::vector<float>{32.0F, 64.0F} : std::vector<float>{2.0F, 4.0F};
                choice.m_plans = t < 4 ? std::vector<int>{variant0_npu, variant1_npu}
                                       : std::vector<int>{variant0_cpu, variant1_cpu};
                break;
            default:  // none: the selection
                choice.m_factors = {2.0F, 4.0F};
                choice.m_plans = {variant0_cpu, variant1_cpu};
                break;
        }
    }

    constexpr int k_jobs = 60;
    std::atomic<bool> stop{false};
    std::atomic<int> started{0};
    std::atomic<int> done{0};
    std::atomic<int> refused{0};
    std::thread mover([&] {
        uint32_t next = 0;
        while (!stop.load()) {
            const auto plan = static_cast<uint32_t>(next % 2 == 0 ? variant0_cpu : variant1_cpu);
            const anira_status status = anira_handler_set_plan(rig.h(), plan);
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_ERROR_CONCURRENT_CALL) << status;
            ++next;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    std::vector<std::thread> submitters;
    submitters.reserve(k_submitters);
    for (int t = 0; t < k_submitters; ++t) {
        submitters.emplace_back([&, t] {
            const anira_job_options* mine = options.at(static_cast<size_t>(t)).get();
            const Choice& choice = choices.at(static_cast<size_t>(t));
            std::vector<float> in(k_n, 1.0F);
            std::vector<float> out(k_n);
            const anira_tensor input = row(in.data(), k_n);
            const anira_tensor output = row(out.data(), k_n);
            started.fetch_add(1);
            while (started.load() < k_submitters) { std::this_thread::yield(); }
            for (int job = 0; job < k_jobs; ++job) {
                std::ranges::fill(out, -1.0F);
                anira_ticket ticket = ANIRA_TICKET_INVALID;
                const anira_status status = anira_handler_submit(rig.h(),
                                                                 &input,
                                                                 1,
                                                                 &output,
                                                                 1,
                                                                 mine,
                                                                 -1.0,
                                                                 nullptr,
                                                                 &ticket);
                if (status == ANIRA_ERROR_CAPACITY) {
                    refused.fetch_add(1);
                    --job;
                    std::this_thread::yield();
                    continue;
                }
                ASSERT_EQ(status, ANIRA_OK);
                // A job that did not end has ended once wait_ended returns: its output is
                // this thread's.
                const anira_ticket_status ended = wait_ended(rig.h(), ticket);
                EXPECT_EQ(ended, ANIRA_TICKET_DONE);
                if (ended == ANIRA_TICKET_PENDING) { return; }
                anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
                EXPECT_EQ(anira_handler_ticket_info(rig.h(), ticket, &info), ANIRA_OK);
                const auto at = std::ranges::find(choice.m_plans, static_cast<int>(info.plan));
                EXPECT_NE(at, choice.m_plans.end()) << "submitter " << t << ": plan " << info.plan;
                if (at != choice.m_plans.end()) {
                    const float factor =
                        choice.m_factors.at(static_cast<size_t>(at - choice.m_plans.begin()));
                    EXPECT_EQ(out[0], factor) << "submitter " << t << ": the plan's own output";
                }
                EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
                done.fetch_add(1);
            }
        });
    }
    for (std::thread& submitter : submitters) { submitter.join(); }
    stop.store(true);
    mover.join();
    EXPECT_EQ(done.load(), k_submitters * k_jobs);
    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.submitted, static_cast<uint32_t>(k_submitters * k_jobs));
    EXPECT_EQ(counts.done, static_cast<uint32_t>(k_submitters * k_jobs));
    EXPECT_EQ(counts.refused, static_cast<uint32_t>(refused.load()));
    EXPECT_EQ(counts.open, 0U);
}

namespace {

/// `count` threads that each hold one of the submitters' reader slots of the plan table (a read
/// lease, JobTable::with_plans) until the object is destroyed: what as many submits inside the
/// handler at one instant hold.
class HeldReaders {
public:
    HeldReaders(const anira::scheduler::JobTable& table, size_t count) {
        m_holders.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            m_holders.emplace_back([this, &table] {
                const bool leased =
                    table.with_plans([this](const anira::SessionElement::PlanTable& /*plans*/) {
                        m_held.fetch_add(1);
                        // The holder waits inside the lease on purpose, which no submit does.
                        const anira_test::RtsanDisabled waiting_on_purpose;
                        while (!m_release.load()) { std::this_thread::yield(); }
                    });
                if (!leased) { m_refused.fetch_add(1); }
            });
        }
        while (m_held.load() + m_refused.load() < static_cast<int>(count)) {
            std::this_thread::yield();
        }
        EXPECT_EQ(m_refused.load(), 0) << "a reader slot was free for every holder";
    }
    ~HeldReaders() {
        m_release.store(true);
        for (std::thread& holder : m_holders) { holder.join(); }
    }
    HeldReaders(const HeldReaders&) = delete;
    HeldReaders& operator=(const HeldReaders&) = delete;
    HeldReaders(HeldReaders&&) = delete;
    HeldReaders& operator=(HeldReaders&&) = delete;

private:
    std::atomic<int> m_held{0};
    std::atomic<int> m_refused{0};
    std::atomic<bool> m_release{false};
    std::vector<std::thread> m_holders;
};

}  // namespace

// When all eight of the submitters' reader slots are held, a submit answers ANIRA_ERROR_CAPACITY,
// counted as refused, not recorded, with no ticket; with one of them free it is accepted.
// White-box: eight threads of the test hold the leases, as eight submits inside at once would.
TEST(AbiJobSelection, AllEightReaderSlotsHeldAnswerCapacity) {
    // The buffers before the rig: the handler's destroy ends every job before they go.
    std::vector<float> in(k_n, 1.0F);
    std::vector<float> out(k_n, -1.0F);
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const anira::scheduler::JobTable& table = rig.h()->m_jobs->session().jobs();
    ASSERT_EQ(anira::scheduler::JobTable::k_plan_readers, 8U);
    const anira_tensor input = row(in.data(), k_n);
    const anira_tensor output = row(out.data(), k_n);
    const Options options;
    const anira_ext_job_variant second = job_variant(1);
    ASSERT_EQ(anira_job_options_set_ext(options.get(), &second.header), ANIRA_OK);
    anira_ticket ticket = 1;
    {
        const HeldReaders eight(table, anira::scheduler::JobTable::k_plan_readers);
        EXPECT_EQ(anira_handler_submit(rig.h(),
                                       &input,
                                       1,
                                       &output,
                                       1,
                                       options.get(),
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_ERROR_CAPACITY);
        EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
        EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK) << "back-pressure is not recorded";
    }
    {
        const HeldReaders seven(table, anira::scheduler::JobTable::k_plan_readers - 1);
        ASSERT_EQ(anira_handler_submit(rig.h(),
                                       &input,
                                       1,
                                       &output,
                                       1,
                                       options.get(),
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_OK)
            << "the eighth slot was free";
    }
    ASSERT_EQ(wait_ended(rig.h(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(out[0], 4.0F);
    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.refused, 1U);
    EXPECT_EQ(counts.submitted, 1U);
}

namespace {

/// Submits with a choice in either form, and one whose pair has no plan, inside a nonblocking
/// scope: under RealtimeSanitizer (the desktop-tests-rtsan leg) an allocation, a lock or a system
/// call in the choice's read, its resolution or the refusal aborts the test (the wake of a
/// sleeping inference thread is outside the scope for that call alone). The two tickets in
/// `tickets`, one per output of the first two; the two refusals (a pair without a plan, a record
/// that cannot be read) write into the third output, which no job holds. Whether every status was
/// the one expected.
bool submit_choices(anira_handler* handler,
                    const anira_tensor* in,
                    const std::array<anira_tensor, 3>& outs,
                    const std::array<const anira_job_options*, 4>& options,
                    std::array<anira_ticket, 2>& tickets) ANIRA_NONBLOCKING {
    bool expected =
        anira_handler_submit(handler, in, 1, &outs[0], 1, options[0], -1.0, nullptr, &tickets[0]) ==
        ANIRA_OK;
    expected =
        expected &&
        anira_handler_submit(handler, in, 1, &outs[1], 1, options[1], -1.0, nullptr, &tickets[1]) ==
            ANIRA_OK;
    anira_ticket none = ANIRA_TICKET_INVALID;
    expected =
        expected &&
        anira_handler_submit(handler, in, 1, &outs[2], 1, options[2], -1.0, nullptr, &none) ==
            ANIRA_ERROR_NOT_FOUND;
    return expected &&
           anira_handler_submit(handler, in, 1, &outs[2], 1, options[3], -1.0, nullptr, &none) ==
               ANIRA_ERROR_INVALID_ARGUMENT;
}

}  // namespace

TEST(AbiJobSelection, ASubmitWithAChoiceRunsInsideANonblockingScope) {
    // The buffers before the rig: the handler's destroy ends every job before they go.
    std::vector<float> in(k_n, 1.0F);
    std::array<std::vector<float>, 3> outs{std::vector<float>(k_n),
                                           std::vector<float>(k_n),
                                           std::vector<float>(k_n, -1.0F)};
    const Rig rig;
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const anira_tensor input = row(in.data(), k_n);
    const std::array<anira_tensor, 3> outputs{row(outs[0].data(), k_n),
                                              row(outs[1].data(), k_n),
                                              row(outs[2].data(), k_n)};
    const Options borrowed;
    const anira_ext_job_variant second = job_variant(1);
    const anira_ext_job_backend on_npu = job_backend(candidate(k_engine, k_npu));
    ASSERT_EQ(anira_job_options_set_ext(borrowed.get(), &second.header), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_ext(borrowed.get(), &on_npu.header), ANIRA_OK);
    const Options parsed;
    const std::string_view text = R"({"engine": "org.example.job_factors", "provider": "cpu"})";
    ASSERT_EQ(anira_job_options_set_ext_json(parsed.get(), "job_backend", text.data(), text.size()),
              ANIRA_OK);
    const Options without_plan;
    const anira_ext_job_backend on_other = job_backend(candidate(k_other_engine));
    ASSERT_EQ(anira_job_options_set_ext(without_plan.get(), &on_other.header), ANIRA_OK);
    const Options unreadable;
    anira_ext_job_variant cut = job_variant(1);
    cut.header.struct_size = sizeof(anira_ext_header);
    ASSERT_EQ(anira_job_options_set_ext(unreadable.get(), &cut.header), ANIRA_OK);
    const std::array<const anira_job_options*, 4> options{borrowed.get(),
                                                          parsed.get(),
                                                          without_plan.get(),
                                                          unreadable.get()};
    for (int round = 0; round < 20; ++round) {
        std::array<anira_ticket, 2> tickets{};
        EXPECT_TRUE(submit_choices(rig.h(), &input, outputs, options, tickets));
        for (const anira_ticket ticket : tickets) {
            EXPECT_EQ(wait_ended(rig.h(), ticket), ANIRA_TICKET_DONE);
            EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
        }
        EXPECT_EQ(outs[0][0], 64.0F) << "variant 1 on k_npu";
        EXPECT_EQ(outs[1][0], 2.0F) << "the selected variant 0 on the CPU path";
        EXPECT_EQ(outs[2][0], -1.0F) << "a refused job writes nothing";
    }
}
