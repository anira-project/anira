// Plans on a custom provider under a flexible window (#358): a plan keeps its provider's name
// through the check of per-call lengths.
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
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "capi/handler.h"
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

anira_custom_engine* make_factor_engine(FactorEngine& engine,
                                        const char* id,
                                        std::span<const char* const> providers = {}) {
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.user_data = &engine;
    desc.flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
    desc.load = factor_load;
    desc.unload = factor_unload;
    desc.process = factor_process;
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
/// k_other_engine/cpu (8). The selection starts at plan 0.
class Rig {
public:
    explicit Rig(uint32_t parallel = 0, uint32_t max_tickets = 0, uint32_t threads = 2)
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
        anira::Async async;
        async.parallel = parallel;
        async.max_tickets = max_tickets;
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

/// A packed host tensor [1, n] over `data`.
anira_tensor row(float* data, int64_t n) {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, n};
    anira_tensor_init_host(&tensor, data, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// Waits for a ticket's job to end; its status (ANIRA_TICKET_PENDING at the timeout).
anira_ticket_status wait_ended(const anira_handler* handler, anira_ticket ticket) {
    return anira_handler_ticket_wait(handler, ticket, 10000.0);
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
