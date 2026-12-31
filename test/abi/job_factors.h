#ifndef ANIRA_TEST_ABI_JOB_FACTORS_H
#define ANIRA_TEST_ABI_JOB_FACTORS_H
// A rig for a job's own variant or backend (#358), shared by the C cases (test_JobSelection.cpp,
// test_JobVariantChange.cpp) and the C++ ones (test_anira_hpp_jobs.cpp): a registered C engine
// whose every plan writes a factor of its own (the number its entry's path spells, 16 times that
// on a custom provider), with a gate on one factor's calls and a count of each factor's, a Buffer
// job's model over it, and its candidates.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string_view>
#include <thread>

#include "handler_support.h"

namespace anira_test::job_factors {

/// The engine of most rows: it serves the CPU path and a custom provider.
inline constexpr const char* k_engine = "org.example.job_factors";
/// A second engine, on the CPU path alone, whose entry the second variant has and the first not.
inline constexpr const char* k_other_engine = "org.example.job_factors_b";
inline constexpr const char* k_npu = "com.example.npu";
inline constexpr std::array<const char*, 2> k_served{"cpu", k_npu};
/// What a loaded model on k_npu multiplies its path's factor by.
inline constexpr float k_npu_factor = 16.0F;
inline constexpr int64_t k_window_max = 4096;

// ---- the engine ------------------------------------------------------------------------------

/// A registered C engine whose loaded model is a gain: output 0 is input 0 times a factor, the
/// number the entry's path spells ("2" is 2) times k_npu_factor on the provider k_npu, so every
/// plan of the table writes a factor of its own. Per-call lengths (a Buffer job's extent). A call
/// of the gated factor counts itself at the gate and waits while the gate is closed (a test that
/// closes it knows when a job of that factor's plans is running), or until it takes one of the
/// passes a test hands out (one call through per pass); a call of the failing factor fails;
/// every call that runs counts its factor.
struct FactorEngine {
    struct Loaded {
        float m_factor = 1.0F;
    };
    std::atomic<int> m_calls{0};
    /// The factor whose calls wait at the gate; 0 for none.
    std::atomic<int> m_gated_factor{0};
    /// The factor whose calls fail (ANIRA_ERROR_ENGINE, counted, nothing written); 0 for none.
    std::atomic<int> m_failing_factor{0};
    std::atomic<bool> m_gate_open{true};
    std::atomic<int> m_gate_passes{0};
    std::atomic<int> m_at_gate{0};
    /// The calls per factor, for the factors below the array's size.
    std::array<std::atomic<int>, 128> m_calls_of{};
    /// The prepares of a plan's handle, and those of a live build (ANIRA_PREPARE_LIVE: an
    /// anira_handler_add_variant beside the playing handler).
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_live_prepares{0};

    /// The calls of `factor`'s plans so far.
    int calls_of(int factor) const { return m_calls_of.at(static_cast<size_t>(factor)).load(); }
};

inline anira_status ANIRA_CALL factor_load(const anira_engine_load_info* info,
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

inline void ANIRA_CALL factor_unload(void* loaded, void* /*user_data*/) {
    delete static_cast<FactorEngine::Loaded*>(loaded);
}

inline anira_status ANIRA_CALL factor_process(const anira_engine_ctx* ctx,
                                              void* /*prepared*/,
                                              void* user_data) {
    const auto* loaded = static_cast<const FactorEngine::Loaded*>(ctx->loaded);
    if (loaded == nullptr) { return ANIRA_ERROR_INTERNAL; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    FactorEngine& engine = *static_cast<FactorEngine*>(user_data);
    const auto factor = static_cast<int>(loaded->m_factor);
    if (factor != 0 && factor == engine.m_gated_factor.load()) {
        engine.m_at_gate.fetch_add(1);
        while (!engine.m_gate_open.load()) {
            int passes = engine.m_gate_passes.load();
            if (passes > 0 && engine.m_gate_passes.compare_exchange_strong(passes, passes - 1)) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    if (factor != 0 && factor == engine.m_failing_factor.load()) {
        engine.m_calls.fetch_add(1);
        return ANIRA_ERROR_ENGINE;
    }
    const size_t count =
        std::min(anira_test::elements_of(ctx->inputs[0]), anira_test::elements_of(ctx->outputs[0]));
    for (size_t i = 0; i < count; ++i) { out[i] = in[i] * loaded->m_factor; }
    if (factor >= 0 && static_cast<size_t>(factor) < engine.m_calls_of.size()) {
        engine.m_calls_of.at(static_cast<size_t>(factor)).fetch_add(1);
    }
    engine.m_calls.fetch_add(1);
    return ANIRA_OK;
}

/// The engine's prepare: counts itself; nothing to prepare.
inline anira_status ANIRA_CALL factor_prepare(const anira_prepare_info* info,
                                              void* /*loaded*/,
                                              void* user_data,
                                              void** out_prepared) {
    FactorEngine& engine = *static_cast<FactorEngine*>(user_data);
    engine.m_prepares.fetch_add(1);
    if ((info->flags & ANIRA_PREPARE_LIVE) != 0U) { engine.m_live_prepares.fetch_add(1); }
    *out_prepared = nullptr;
    return ANIRA_OK;
}

/// The engine's edge statement: the provider rule's on the CPU path (zero-copy), a device of its
/// own memory on k_npu (where no probe established which), so that every plan has a known edge
/// and an edge cost can keep them all.
inline anira_status ANIRA_CALL factor_edge(void* /*loaded*/,
                                           uint32_t /*is_input*/,
                                           uint32_t /*slot*/,
                                           anira_engine_edge* out,
                                           void* /*user_data*/) noexcept {
    if (out->edge_class == static_cast<uint32_t>(ANIRA_EDGE_UNKNOWN)) {
        out->edge_class = static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER);
    }
    return ANIRA_OK;
}

/// The engine under `id`, serving `providers` beside the CPU path, with the descriptor's `flags`
/// (per-call lengths by default, which a Buffer job's flexible window needs).
inline anira_custom_engine* make_factor_engine(FactorEngine& engine,
                                               const char* id,
                                               std::span<const char* const> providers = {},
                                               uint32_t flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME) {
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.user_data = &engine;
    desc.flags = flags;
    desc.load = factor_load;
    desc.unload = factor_unload;
    desc.process = factor_process;
    desc.prepare = factor_prepare;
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
inline anira::TensorSpec buffer_tensor(const char* name, bool window) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    if (window) { spec.window(1, k_window_max, 0); }
    return spec;
}

/// A Buffer job's model ("in" to "out", [1, T]) over an entry of k_engine whose path spells its
/// factor, and, with `other`, an entry of k_other_engine whose path spells that one's.
inline anira::ModelConfig factor_model(const char* factor, const char* other = nullptr) {
    anira::ModelConfig model;
    model.add_model_path(k_engine, factor);
    if (other != nullptr) { model.add_model_path(k_other_engine, other); }
    model.input(buffer_tensor("in", true));
    model.output(buffer_tensor("out", false));
    model.max_instances(2);
    return model;
}

/// A Streamed job's model ("in" to "out", mono [1, T] streams in windows of `hop` elements, no
/// overlap, #346) over an entry of k_engine whose path spells its factor: a job of n hops is n
/// windows, one inference each.
inline anira::ModelConfig streamed_factor_model(const char* factor, int64_t hop) {
    const auto stream = [hop](const char* name) {
        anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
        spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, hop).window(hop, hop, 0);
        return spec;
    };
    anira::ModelConfig model;
    model.add_model_path(k_engine, factor);
    model.input(stream("in"));
    model.output(stream("out"));
    model.max_instances(2);
    return model;
}

inline anira_backend_id candidate(const char* engine_id, const char* provider_id = nullptr) {
    return {.struct_size = sizeof(anira_backend_id),
            .engine = ANIRA_ENGINE_CUSTOM,
            .provider = static_cast<uint32_t>(provider_id != nullptr ? ANIRA_PROVIDER_CUSTOM
                                                                     : ANIRA_PROVIDER_CPU),
            .engine_id = engine_id,
            .provider_id = provider_id};
}

}  // namespace anira_test::job_factors

#endif  // ANIRA_TEST_ABI_JOB_FACTORS_H
