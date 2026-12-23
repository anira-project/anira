// D34's estimate through a handler (#329): the warm-up of a flexible window measures the largest
// window a call runs, the smallest legal one and the legal one nearest their middle; every
// window's time is the line through the two ends, or the curve through all three where the middle
// lies above that line beyond the warm-up's tolerance; the plan row reports the three points, the
// prepare's log names the estimate, and the inline load, the real-time factor and auto's choice
// read it. Synthetic engines whose time per call is a known function of the call's Time extent
// (spun on steady_clock: preemption and a sanitizer only lengthen it): linear, sublinear and
// parabola-shaped, convex. The exactness of the estimate itself is test/scheduler/
// test_TimeEstimate.cpp's; here the points are measured, so the comparisons leave room for what a
// call costs beside the engine.

#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ratio>
#include <span>
#include <string>
#include <vector>

#include "../support/log_record_collector.h"
#include "handler_support.h"
#include "scheduler/TimeEstimate.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;

// ---- the synthetic engines ---------------------------------------------------------------------

/// A synthetic engine's time per call, a + b L + c L^2 ms over the call's Time extent L.
struct EngineTime {
    double m_a = 0.0;
    double m_b = 0.0;
    double m_c = 0.0;

    double at(int64_t window) const noexcept {
        const auto l = static_cast<double>(window);
        return m_a + (m_b * l) + (m_c * l * l);
    }
};

/// The windows of the flexible model: [64, unbounded] on the quantum 32, so under blocks up to 4096
/// a call runs windows of 64 to 4128 in steps of 32, the middle 2080.
constexpr int64_t k_low = 64;
constexpr int64_t k_mid = 2080;
constexpr int64_t k_high = 4128;
constexpr int64_t k_quantum = 32;
constexpr double k_rate = 48000.0;

/// An overhead plus a cost per element: 0.2 ms and 0.4 us per element.
constexpr EngineTime k_linear{.m_a = 0.2, .m_b = 0.0004};
/// Concave and rising to a flat top at the largest window (2 ms there, 0.11 ms at the smallest):
/// the middle lies about a third of its time above the line.
constexpr double k_bow = 1.95 / (4128.0 * 4128.0);
constexpr EngineTime k_sublinear{.m_a = 0.05, .m_b = 2.0 * 4128.0 * k_bow, .m_c = -k_bow};
/// Convex: its middle lies well below the line.
constexpr EngineTime k_convex{.m_a = 0.1, .m_b = 0.0001, .m_c = 8e-8};
/// The plugin case: 0.05 ms and 2 us per element, on windows from 32.
constexpr EngineTime k_plugin{.m_a = 0.05, .m_b = 0.002};

constexpr const char* k_linear_id = "test.estimate_linear";
constexpr const char* k_sublinear_id = "test.estimate_sublinear";
constexpr const char* k_convex_id = "test.estimate_convex";
constexpr const char* k_plugin_id = "test.estimate_plugin";

/// The timed engine: the call's time by its EngineTime (user_data), spun, then the pass-through.
anira_status ANIRA_CALL timed_process(const anira_engine_ctx* ctx,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
    const auto& time = *static_cast<const EngineTime*>(user_data);
    const auto window = static_cast<int64_t>(anira_test::elements_of(ctx->inputs[0]));
    const auto until = std::chrono::steady_clock::now() +
                       std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::duration<double, std::milli>(time.at(window)));
    while (std::chrono::steady_clock::now() < until) {}
    return anira_test::passthrough(*ctx);
}

/// A timed engine's descriptor: per-call lengths and the real-time promise (it allocates nothing).
anira_engine_desc timed_desc(const EngineTime& time) noexcept {
    anira_engine_desc desc = anira_test::passthrough_desc(ANIRA_ENGINE_FLAG_DYNAMIC_TIME |
                                                          ANIRA_ENGINE_FLAG_REALTIME_SAFE);
    desc.process = &timed_process;
    desc.user_data =
        const_cast<EngineTime*>(&time);  // NOLINT(cppcoreguidelines-pro-type-const-cast)
    return desc;
}

/// The candidates naming the custom engines of `ids` on the CPU path.
std::vector<anira_backend_id> candidates_of(std::span<const char* const> ids) {
    std::vector<anira_backend_id> candidates;
    for (const char* id : ids) {
        candidates.push_back(anira_backend_id{.struct_size = sizeof(anira_backend_id),
                                              .engine = ANIRA_ENGINE_CUSTOM,
                                              .provider = ANIRA_PROVIDER_CPU,
                                              .engine_id = id});
    }
    return candidates;
}

// ---- the model, the handler, the contract ------------------------------------------------------

/// A mono pass-through model, one custom row per id of `ids`: "in" and "out", [Channel 1, Time]
/// on a dynamic Time axis with the flexible window [`window_min`, unbounded] on `quantum` (0:
/// none), or with `fixed` the fixed window of that extent.
ModelConfig model_of(std::span<const char* const> ids,
                     int64_t window_min,
                     int64_t quantum,
                     int64_t fixed = 0) {
    ModelConfig model;
    for (const char* id : ids) { model.add_model_path(id, "custom-processor"); }
    for (const bool input : {true, false}) {
        TensorSpec spec(input ? "in" : "out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
        spec.axis(0, ANIRA_AXIS_CHANNEL, 1)
            .axis(1, ANIRA_AXIS_TIME, fixed > 0 ? fixed : ANIRA_DYNAMIC);
        if (fixed > 0) {
            spec.window(fixed, fixed, 0);
        } else {
            spec.window(window_min, ANIRA_UNBOUNDED, 0);
            if (quantum > 0) { spec.window_quantum(quantum); }
        }
        if (input) {
            model.input(spec);
        } else {
            model.output(spec);
        }
    }
    return model;
}

/// A pipeline over the timed engines of `ids` (their times `times`, in that order) and `model`,
/// and a handler over it on `context`.
struct Rig {
    Rig(const anira_test::Context& context,
        std::span<const char* const> ids,
        std::span<const EngineTime* const> times,
        const ModelConfig& model) {
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &m_err), ANIRA_OK) << m_err.message;
        for (size_t engine = 0; engine < ids.size(); ++engine) {
            const anira_engine_desc desc = timed_desc(*times[engine]);
            anira_custom_engine* handle = nullptr;
            EXPECT_EQ(anira_custom_engine_create(ids[engine], &desc, &handle, &m_err), ANIRA_OK)
                << m_err.message;
            EXPECT_EQ(anira_pipeline_add_engine(m_pipeline, handle, &m_err), ANIRA_OK)
                << m_err.message;
            anira_custom_engine_destroy(handle);
        }
        const std::vector<anira_backend_id> candidates = candidates_of(ids);
        const std::array<const anira_model_config*, 1> variants{model.native()};
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               variants.data(),
                                               1,
                                               candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &m_err),
                  ANIRA_OK)
            << m_err.message;
        EXPECT_EQ(anira_handler_create(context.m_context, m_pipeline, &m_handler, &m_err), ANIRA_OK)
            << m_err.message;
    }
    ~Rig() {
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_status prepare(const ContractHandle& contract) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), &m_err);
    }

    /// The prepared handler's plan rows, through the C entry.
    std::vector<anira_plan_info> rows() const {
        const anira_plan_report* report = anira_handler_plan_report(m_handler);
        uint32_t count = 0;
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, nullptr),
                  ANIRA_OK);
        std::vector<anira_plan_info> rows(count, ANIRA_PLAN_INFO_INIT);
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
                  ANIRA_OK);
        return rows;
    }

    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A Hard contract over the host blocks [`smallest`, `largest`] (quantum `quantum`, 0: the
/// default) at 48 kHz, a MEASURED budget with the default warm-up (UNTIL_STABLE), in `execution`.
ContractHandle measured_contract(double smallest,
                                 double largest,
                                 double quantum,
                                 anira_execution execution) {
    anira::Hard hard{.host_block_min = smallest,
                     .host_block_max = largest,
                     .host_rate = k_rate,
                     .budget = anira::Budget::measured()};
    if (quantum > 0.0) { hard.host_block_quantum = quantum; }
    hard.execution = execution;
    return ContractHandle(hard);
}

/// The estimate a row states, as the prepare reads it: through its six measured points.
anira::TimeEstimate estimate_of(const anira_plan_info& row) {
    return anira::TimeEstimate::through(
        {.m_low = {.m_window = row.measured_low_window, .m_ms = row.measured_low_ms},
         .m_mid = {.m_window = row.measured_mid_window, .m_ms = row.measured_mid_ms},
         .m_high = {.m_window = row.measured_high_window, .m_ms = row.measured_high_ms}});
}

/// Expects a row's estimate never below the engine's time at every legal window (64 to 4128 in
/// steps of 32), but for what a call costs beside the engine call, which the measured points carry
/// and a curve through three points may spread unevenly: 2 % and 0.01 ms.
void expect_never_below(const anira_plan_info& row, const EngineTime& time) {
    const anira::TimeEstimate estimate = estimate_of(row);
    for (int64_t window = k_low; window <= k_high; window += k_quantum) {
        EXPECT_GE(estimate.at(window), (time.at(window) * 0.98) - 0.01) << "window " << window;
    }
}

constexpr std::array<const char*, 3> k_shapes{k_linear_id, k_sublinear_id, k_convex_id};
constexpr std::array<const EngineTime*, 3> k_shape_times{&k_linear, &k_sublinear, &k_convex};

}  // namespace

// A flexible window's warm-up measures three lengths per plan, and the row reports them: the
// smallest legal window 64, the legal one nearest the middle 2080 and the largest a call runs
// 4128, each at least the engine's time there. A linear engine gets the line, a sublinear,
// parabola-shaped one the curve (its estimate never below its time at the legal windows), a
// convex one keeps the line; the prepare's log names each estimate. budget_ms and measured_ms are
// the largest window's figure, the warm-up's inferences those of all three passes, and rt_factor
// the worst window's time per hop period.
TEST(AbiEstimate, EachShapeGetsItsEstimateAndTheRowReportsItsPoints) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    Rig rig(context, k_shapes, k_shape_times, model_of(k_shapes, k_low, k_quantum));
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 3U);
    for (size_t plan = 0; plan < rows.size(); ++plan) {
        const anira_plan_info& row = rows[plan];
        const EngineTime& time = *k_shape_times[plan];
        SCOPED_TRACE(k_shapes[plan]);
        EXPECT_EQ(row.measured_low_window, k_low);
        EXPECT_EQ(row.measured_mid_window, k_mid);
        EXPECT_EQ(row.measured_high_window, k_high);
        EXPECT_GE(row.measured_low_ms, time.at(k_low));
        EXPECT_GE(row.measured_mid_ms, time.at(k_mid));
        EXPECT_GE(row.measured_high_ms, time.at(k_high));
        EXPECT_EQ(row.measured_ms, row.measured_high_ms) << "the largest window's pass";
        EXPECT_EQ(row.budget_ms, row.measured_high_ms) << "the estimate at the largest window";
        EXPECT_GE(row.warmup_iterations, 12U) << "three passes of four inferences at least";
        const anira::TimeEstimate estimate = estimate_of(row);
        EXPECT_DOUBLE_EQ(row.rt_factor,
                         estimate.largest_per_hop(k_low, k_quantum, k_high, 0) * k_rate / 1000.0)
            << "the worst window's time per hop period";
        expect_never_below(row, time);
    }
    EXPECT_FALSE(estimate_of(rows[0]).is_curve()) << "linear: the line";
    EXPECT_TRUE(estimate_of(rows[1]).is_curve()) << "sublinear: the curve";
    EXPECT_FALSE(estimate_of(rows[2]).is_curve()) << "convex: the line";
    EXPECT_LT(estimate_of(rows[2]).middle_above_line(), 0.0) << "the convex middle lies below";
    // The line's worst window is the smallest, where the overhead weighs most.
    EXPECT_DOUBLE_EQ(rows[0].rt_factor, rows[0].measured_low_ms * k_rate / (1000.0 * k_low));
#ifdef ENABLE_LOGGING
    const auto records = [&collector](const std::string& text) {
        return anira_test::count_records(collector, text.c_str(), "native");
    };
    const std::string line = ", cpu): estimate: line through the windows 64 and 4128";
    EXPECT_EQ(records("plan 0 (" + std::string(k_linear_id) + line), 1U);
    EXPECT_EQ(records("plan 1 (" + std::string(k_sublinear_id) +
                      ", cpu): estimate: curve, the middle point lay"),
              1U);
    EXPECT_EQ(records("plan 2 (" + std::string(k_convex_id) + line), 1U);
    EXPECT_EQ(records("(window 2080, "), 2U) << "both lines name the middle point";
    const anira_test::RecordCollector::Record convex = anira_test::find_record(
        collector,
        ("plan 2 (" + std::string(k_convex_id) + ", cpu): estimate:").c_str(),
        "native");
    EXPECT_NE(convex.m_message.find("on or below it"), std::string::npos) << convex.m_message;
#endif
}

// The row's points round-trip: anira.hpp's PlanReport reads the C rows' six fields as they are; a
// caller whose header ends before them gets its rows without them (the stride rule); the INIT row
// has none. A variant added at run time reuses the model's figure, its points with it; a removed
// row keeps what it said.
TEST(AbiEstimate, ThePointsRoundTripThroughCAndCpp) {
    const anira_plan_info init = ANIRA_PLAN_INFO_INIT;
    EXPECT_EQ(init.measured_low_window, 0);
    EXPECT_EQ(init.measured_mid_window, 0);
    EXPECT_EQ(init.measured_high_window, 0);
    EXPECT_EQ(init.measured_low_ms, 0.0);
    EXPECT_EQ(init.measured_mid_ms, 0.0);
    EXPECT_EQ(init.measured_high_ms, 0.0);

    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 1> k_ids{k_linear_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_linear};
    const ModelConfig model = model_of(k_ids, k_low, k_quantum);
    Rig rig(context, k_ids, k_times, model);
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    const anira_plan_info& row = rows[0];
    ASSERT_EQ(row.measured_mid_window, k_mid);

    const std::vector<anira_plan_info> cpp =
        anira::PlanReport(anira_handler_plan_report(rig.m_handler)).plans();
    ASSERT_EQ(cpp.size(), 1U);
    EXPECT_EQ(cpp[0].measured_low_window, row.measured_low_window);
    EXPECT_EQ(cpp[0].measured_mid_window, row.measured_mid_window);
    EXPECT_EQ(cpp[0].measured_high_window, row.measured_high_window);
    EXPECT_EQ(cpp[0].measured_low_ms, row.measured_low_ms);
    EXPECT_EQ(cpp[0].measured_mid_ms, row.measured_mid_ms);
    EXPECT_EQ(cpp[0].measured_high_ms, row.measured_high_ms);

    // A caller whose header ends before the points: the margin in front of them is written, the
    // points behind its record keep what they held.
    anira_plan_info short_row = ANIRA_PLAN_INFO_INIT;
    short_row.measured_low_window = -7;
    short_row.measured_high_ms = 7.0;
    uint32_t count = 1;
    EXPECT_EQ(anira_plan_report_plans(
                  anira_handler_plan_report(rig.m_handler),
                  static_cast<uint32_t>(offsetof(anira_plan_info, measured_low_window)),
                  &count,
                  &short_row),
              ANIRA_OK);
    EXPECT_EQ(short_row.pickup_margin_ms, row.pickup_margin_ms);
    EXPECT_EQ(short_row.measured_low_window, -7) << "a field behind the header was written";
    EXPECT_EQ(short_row.measured_high_ms, 7.0) << "a field behind the header was written";

    // An added variant of the same model reuses the figure, its points included.
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, model.native(), &index, &err), ANIRA_OK)
        << err.message;
    std::vector<anira_plan_info> added = rig.rows();
    ASSERT_EQ(added.size(), 2U);
    EXPECT_EQ(added[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(added[1].measured_low_window, row.measured_low_window);
    EXPECT_EQ(added[1].measured_mid_window, row.measured_mid_window);
    EXPECT_EQ(added[1].measured_high_window, row.measured_high_window);
    EXPECT_EQ(added[1].measured_low_ms, row.measured_low_ms);
    EXPECT_EQ(added[1].measured_mid_ms, row.measured_mid_ms);
    EXPECT_EQ(added[1].measured_high_ms, row.measured_high_ms);
    ASSERT_EQ(anira_handler_remove_variant(rig.m_handler, index, &err), ANIRA_OK) << err.message;
    added = rig.rows();
    ASSERT_EQ(added.size(), 2U);
    EXPECT_EQ(added[1].state, static_cast<uint32_t>(ANIRA_PLAN_REMOVED));
    EXPECT_EQ(added[1].measured_mid_ms, row.measured_mid_ms) << "a removed row keeps its points";
}

// A fixed window's row reports as before, with one point: its one window as both ends, no middle,
// the figure at each end; one pass (no more inferences than its warm-up's own), no estimate record.
// Without a measurement the points are all 0.
TEST(AbiEstimate, AFixedWindowReportsOnePoint) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 1> k_ids{k_linear_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_linear};
    Rig rig(context, k_ids, k_times, model_of(k_ids, 0, 0, /*fixed=*/512));
    ContractHandle fixed = measured_contract(512.0, 512.0, 0.0, ANIRA_EXECUTION_WORKER);
    fixed.hard_warmup(ANIRA_WARMUP_FIXED, 5);
    ASSERT_EQ(rig.prepare(fixed), ANIRA_OK) << rig.m_err.message;
    std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].warmup_iterations, 5U) << "one pass";
    EXPECT_EQ(rows[0].measured_low_window, 512);
    EXPECT_EQ(rows[0].measured_mid_window, 0);
    EXPECT_EQ(rows[0].measured_high_window, 512);
    EXPECT_EQ(rows[0].measured_low_ms, rows[0].measured_ms);
    EXPECT_EQ(rows[0].measured_mid_ms, 0.0);
    EXPECT_EQ(rows[0].measured_high_ms, rows[0].measured_ms);
    EXPECT_GE(rows[0].measured_ms, k_linear.at(512));
    EXPECT_DOUBLE_EQ(rows[0].rt_factor, rows[0].measured_ms * k_rate / (1000.0 * 512.0))
        << "the one window's time per hop period, as before";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "estimate:", "native"), 0U);
#endif

    // Without a warm-up (an explicit budget and ANIRA_WARMUP_NONE) there is no point.
    anira::Hard unmeasured{.host_block_min = 512.0,
                           .host_block_max = 512.0,
                           .host_rate = k_rate,
                           .budget = std::chrono::duration<double, std::milli>(5.0)};
    unmeasured.warmup = ANIRA_WARMUP_NONE;
    ASSERT_EQ(rig.prepare(ContractHandle(unmeasured)), ANIRA_OK) << rig.m_err.message;
    rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(rows[0].measured_low_window, 0);
    EXPECT_EQ(rows[0].measured_high_window, 0);
    EXPECT_EQ(rows[0].measured_high_ms, 0.0);
}

// Inline feasibility per block of the grid reads each window's estimate: host blocks of 32 to 512
// samples at 48 kHz on a window [32, unbounded], an engine of 0.05 ms and 2 us per element. A call
// of a block of 32 runs one window of at most 63 elements, 0.18 ms of its 0.67 ms, and the largest
// window a call runs, 543 elements (1.14 ms), only comes with a block of 512 (10.7 ms): a forced
// inline prepare stands, comfortable below the driver ratio. The largest window's time counted for
// every window (an explicit budget of 1.2 ms without a warm-up) does not fit the block of 32, and
// that prepare is refused naming it. Auto, reading the model's figure of the first prepare before
// it builds anything, chooses inline.
TEST(AbiEstimate, InlineFitsEachBlockByItsWindowsEstimates) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 1> k_ids{k_plugin_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_plugin};
    const ModelConfig model = model_of(k_ids, 32, 0);
    {
        Rig rig(context, k_ids, k_times, model);
        ASSERT_EQ(rig.prepare(measured_contract(32.0, 512.0, 32.0, ANIRA_EXECUTION_INLINE)),
                  ANIRA_OK)
            << rig.m_err.message;
        const std::vector<anira_plan_info> rows = rig.rows();
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].measured_low_window, 32);
        EXPECT_EQ(rows[0].measured_mid_window, 32 + 255);
        EXPECT_EQ(rows[0].measured_high_window, 543);
        EXPECT_GT(rows[0].measured_high_ms * k_rate / (1000.0 * 32.0), 1.0)
            << "the largest window's time does not fit the period of a block of 32";
        EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE));
    }
    {
        Rig rig(context, k_ids, k_times, model);
        anira::Hard hard{.host_block_min = 32.0,
                         .host_block_max = 512.0,
                         .host_rate = k_rate,
                         .budget = std::chrono::duration<double, std::milli>(1.2)};
        hard.host_block_quantum = 32.0;
        hard.warmup = ANIRA_WARMUP_NONE;
        hard.execution = ANIRA_EXECUTION_INLINE;
        EXPECT_EQ(rig.prepare(ContractHandle(hard)), ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(std::string(rig.m_err.message)
                      .find("a call of the host block of 32 samples of the anchor runs up to 1 "
                            "inferences, estimated at 1.200 ms in all"),
                  std::string::npos)
            << rig.m_err.message;
    }
    {
        Rig rig(context, k_ids, k_times, model);
        ASSERT_EQ(rig.prepare(measured_contract(32.0, 512.0, 32.0, ANIRA_EXECUTION_AUTO)), ANIRA_OK)
            << rig.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(rig.m_handler), ANIRA_EXECUTION_INLINE);
        EXPECT_EQ(rig.rows()[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    }
}
