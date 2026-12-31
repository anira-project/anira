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
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <ratio>
#include <span>
#include <string>
#include <vector>

#include "../support/log_record_collector.h"
#include "capi/validate.h"  // IWYU pragma: keep (capi::CallAnchorHops, which largest_per_hop takes)
#include "handler_support.h"
#include "scheduler/HardStream.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/SessionElement.h"
#include "scheduler/TimeEstimate.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;

// ---- the synthetic engines ---------------------------------------------------------------------

/// A synthetic engine's time per call, a + b L + c L^2 ms over the call's Time extent L; at the
/// window `m_erratic_window` (0: none) every second call takes ten times as long, so that no
/// pass at that window settles.
struct EngineTime {
    double m_a = 0.0;
    double m_b = 0.0;
    double m_c = 0.0;
    int64_t m_erratic_window = 0;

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
/// Concave, its time per element falling as the window grows: 0.05 ms + c (2 t L - L^2), its top
/// of 2 ms at t, four fifths into the range (0.13 ms at the smallest window, 1.88 ms at the
/// largest): the middle lies two fifths of its time above the line, twice the tolerance.
constexpr EngineTime parabola_topped_at(double top) noexcept {
    const double bow = 1.95 / (top * top);
    return {.m_a = 0.05, .m_b = 2.0 * top * bow, .m_c = -bow};
}
constexpr EngineTime k_sublinear = parabola_topped_at(0.8 * 4128.0);
/// The same shape topped three fifths into the range, well above the largest window's time: the
/// curve's peak lies between the ends.
constexpr EngineTime k_humped = parabola_topped_at(0.6 * 4128.0);
/// Convex: its middle lies well below the line.
constexpr EngineTime k_convex{.m_a = 0.1, .m_b = 0.0001, .m_c = 8e-8};
/// The plugin case: 0.05 ms and 2 us per element, on windows from 32; and one with an overhead of
/// 0.5 ms, which no block of 32 (0.67 ms) carries below the driver ratio.
constexpr EngineTime k_plugin{.m_a = 0.05, .m_b = 0.002};
constexpr EngineTime k_slow_plugin{.m_a = 0.5, .m_b = 0.002};
/// The line, erratic at the smallest window.
constexpr EngineTime k_erratic{.m_a = 0.2, .m_b = 0.0004, .m_erratic_window = 64};
/// Level: a large overhead and little per element (0.51 ms at the smallest window, 0.91 ms at the
/// largest), above the convex engine at the small windows and far below it at the large ones.
constexpr EngineTime k_level{.m_a = 0.5, .m_b = 0.0001};
/// Its overhead heavier (0.76 ms at the smallest window, 0.80 ms at a window of 512): above the
/// plugin engine at the small windows, below it at 512 by a quarter, more than the 20 % spread a
/// stable warm-up accepts.
constexpr EngineTime k_heavy_level{.m_a = 0.75, .m_b = 0.0001};
/// Half the linear engine's time at every window (0.11 ms at the smallest, 0.93 ms at the largest).
constexpr EngineTime k_light{.m_a = 0.1, .m_b = 0.0002};

constexpr const char* k_linear_id = "test.estimate_linear";
constexpr const char* k_sublinear_id = "test.estimate_sublinear";
constexpr const char* k_convex_id = "test.estimate_convex";
constexpr const char* k_plugin_id = "test.estimate_plugin";
constexpr const char* k_slow_plugin_id = "test.estimate_slow_plugin";
constexpr const char* k_humped_id = "test.estimate_humped";
constexpr const char* k_erratic_id = "test.estimate_erratic";
constexpr const char* k_level_id = "test.estimate_level";
constexpr const char* k_heavy_level_id = "test.estimate_heavy_level";
constexpr const char* k_light_id = "test.estimate_light";

/// The calls of the erratic engine at its erratic window.
std::atomic<uint64_t> g_erratic_calls{0};

/// The timed engine: the call's time by its EngineTime (user_data), spun, then the pass-through.
anira_status ANIRA_CALL timed_process(const anira_engine_ctx* ctx,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
    const auto& time = *static_cast<const EngineTime*>(user_data);
    const auto window = static_cast<int64_t>(anira_test::elements_of(ctx->inputs[0]));
    double ms = time.at(window);
    if (window == time.m_erratic_window &&
        g_erratic_calls.fetch_add(1, std::memory_order_relaxed) % 2 == 1) {
        ms *= 10.0;
    }
    const auto until =
        std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::duration<double, std::milli>(ms));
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
/// on a dynamic Time axis with the flexible window [`window_min`, `window_max`] on `quantum` (0:
/// none), or with `fixed` the fixed window of that extent.
ModelConfig model_of(std::span<const char* const> ids,
                     int64_t window_min,
                     int64_t quantum,
                     int64_t fixed = 0,
                     int64_t window_max = ANIRA_UNBOUNDED) {
    ModelConfig model;
    for (const char* id : ids) { model.add_model_path(id, "custom-processor"); }
    for (const bool input : {true, false}) {
        TensorSpec spec(input ? "in" : "out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
        spec.axis(0, ANIRA_AXIS_CHANNEL, 1)
            .axis(1, ANIRA_AXIS_TIME, fixed > 0 ? fixed : ANIRA_DYNAMIC);
        if (fixed > 0) {
            spec.window(fixed, fixed, 0);
        } else {
            spec.window(window_min, window_max, 0);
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

/// A pipeline over the timed engines of `ids` (their times `times`, in that order), `model` and
/// the processors of `processors`, and a handler over it on `context`.
struct Rig {
    Rig(const anira_test::Context& context,
        std::span<const char* const> ids,
        std::span<const EngineTime* const> times,
        const ModelConfig& model,
        std::span<const anira_processor_desc> processors = {}) {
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
        for (const anira_processor_desc& processor : processors) {
            EXPECT_EQ(anira_pipeline_add_processor(m_pipeline, &processor, &m_err), ANIRA_OK)
                << m_err.message;
        }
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

/// How far below the engine's time `time` a row's estimate may lie at `window` for what its
/// measured points carry beside the engine call. Each point is measured at or above the engine's
/// time there (what a call costs beside it, and whatever the machine adds: a shared arm64 runner's
/// high point once 0.28 ms, 15 %, above). The line weighs its two ends by shares from 0 to 1, but
/// the curve through three points weighs each by its Lagrange basis, negative between the other two
/// (down to -1/8 at these windows), so a point's excess there lowers the curve by that share. Every
/// engine here is a polynomial of degree two at most, which the curve through exact points
/// reproduces: the estimate is the engine's time plus each point's excess times its weight,
/// exactly, and the allowance is the excesses times the negative weights.
double curve_allowance(const anira_plan_info& row, const EngineTime& time, int64_t window) {
    if (!estimate_of(row).is_curve()) { return 0.0; }
    const std::array<int64_t, 3> windows{row.measured_low_window,
                                         row.measured_mid_window,
                                         row.measured_high_window};
    const std::array<double, 3> measured{row.measured_low_ms,
                                         row.measured_mid_ms,
                                         row.measured_high_ms};
    double allowance = 0.0;
    for (size_t i = 0; i < windows.size(); ++i) {
        double weight = 1.0;
        for (size_t j = 0; j < windows.size(); ++j) {
            if (j == i) { continue; }
            weight *= static_cast<double>(window - windows[j]) /
                      static_cast<double>(windows[i] - windows[j]);
        }
        const double excess = std::max(0.0, measured[i] - time.at(windows[i]));
        allowance += excess * std::max(0.0, -weight);
    }
    return allowance;
}

/// Expects a row's estimate never below the engine's time at every legal window (64 to 4128 in
/// steps of 32) but for what its measured points carry (curve_allowance()) and 1e-9 ms of
/// arithmetic.
void expect_never_below(const anira_plan_info& row, const EngineTime& time) {
    const anira::TimeEstimate estimate = estimate_of(row);
    for (int64_t window = k_low; window <= k_high; window += k_quantum) {
        const double allowance = curve_allowance(row, time, window);
        EXPECT_GE(estimate.at(window), time.at(window) - allowance - 1e-9)
            << "window " << window << ", allowance " << allowance;
    }
}

constexpr std::array<const char*, 3> k_shapes{k_linear_id, k_sublinear_id, k_convex_id};
constexpr std::array<const EngineTime*, 3> k_shape_times{&k_linear, &k_sublinear, &k_convex};

/// Whether a row's points lie within a tenth and 0.05 ms of the engine's times there: a machine
/// quiet enough that the estimate's shape is the engine's. The warm-up takes the curve where the
/// middle lies above the line by more than a fifth of its time; within this, a line engine's middle
/// rises at most 0.15 ms of the 0.21 ms that takes, the convex one's stays 0.2 ms below its line,
/// and the sublinear one's 0.78 ms above it loses at most 0.15 ms.
bool measured_quietly(const anira_plan_info& row, const EngineTime& time) {
    return row.measured_low_ms <= (time.at(row.measured_low_window) * 1.1) + 0.05 &&
           row.measured_mid_ms <= (time.at(row.measured_mid_window) * 1.1) + 0.05 &&
           row.measured_high_ms <= (time.at(row.measured_high_window) * 1.1) + 0.05;
}

}  // namespace

// A flexible window's warm-up measures three lengths per plan, and the row reports them: the
// smallest legal window 64, the legal one nearest the middle 2080 and the largest a call runs
// 4128, each at least the engine's time there, and every estimate stays above its engine's time at
// the legal windows but for what the points carry (expect_never_below()). Where the machine
// measured quietly (measured_quietly(); else the test skips that part) a linear engine gets the
// line, a sublinear, parabola-shaped one the curve, a convex one keeps the line, and the prepare's
// log names each estimate. budget_ms and measured_ms are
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
    const bool quiet = std::ranges::all_of(std::array<size_t, 3>{0, 1, 2}, [&](size_t plan) {
        return measured_quietly(rows[plan], *k_shape_times[plan]);
    });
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
                         estimate.largest_per_hop(
                             {.m_smallest = k_low, .m_step = k_quantum, .m_largest = k_high},
                             0) *
                             k_rate / 1000.0)
            << "the worst window's time per hop period";
        // A concave engine measured noisily enough to get the line (its largest window's pass
        // twice the engine's time, under a machine fully loaded): that estimate is the noise's,
        // below the engine's curve between the ends, and the test skips it (below).
        if (quiet || estimate.is_curve() || time.m_c >= 0.0) { expect_never_below(row, time); }
    }
    // The session is sized for every plan at each window (#330): its estimate covers each row's,
    // and its peak is at least the slowest plan's slowest window.
    const anira::TimeEstimate& session_budget =
        anira_test::session_of(rig.m_handler)->hard_stream().m_budget;
    double slowest_ms = 0.0;
    for (size_t plan = 0; plan < rows.size(); ++plan) {
        slowest_ms = std::max(slowest_ms, estimate_of(rows[plan]).peak());
        EXPECT_TRUE(session_budget.covers(estimate_of(rows[plan]))) << k_shapes[plan];
    }
    EXPECT_GE(session_budget.peak(), slowest_ms);
    // Each estimate's shape, where the machine measured quietly enough to fix it.
#ifdef ENABLE_LOGGING
    const auto records = [&collector](const std::string& text) {
        return anira_test::count_records(collector, text.c_str(), "native");
    };
#endif
    if (quiet) {
        EXPECT_FALSE(estimate_of(rows[0]).is_curve()) << "linear: the line";
        EXPECT_TRUE(estimate_of(rows[1]).is_curve()) << "sublinear: the curve";
        EXPECT_FALSE(estimate_of(rows[2]).is_curve()) << "convex: the line";
        EXPECT_LT(estimate_of(rows[2]).middle_above_line(), 0.0) << "the convex middle lies below";
        // The line's worst window is the smallest, where the overhead weighs most.
        EXPECT_DOUBLE_EQ(rows[0].rt_factor, rows[0].measured_low_ms * k_rate / (1000.0 * k_low));
#ifdef ENABLE_LOGGING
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
#ifdef ENABLE_LOGGING
    // The session's record names the estimate it is sized for, whose peak may lie above every
    // plan's own figure, not the slowest plan's.
    EXPECT_EQ(records("measured (the peak of an estimate covering 3 plans at each window)"), 1U);
    EXPECT_EQ(records("measured (the slowest of"), 0U);
#endif
    if (!quiet) {
        GTEST_SKIP() << "the warm-up measured a point more than a tenth and 0.05 ms above its "
                        "engine's time: the shapes, and a concave engine given the line, go "
                        "unchecked";
    }
}

// expect_never_below()'s allowance is the curve's own arithmetic, not a margin (#329). The arm64
// runner's points of the sublinear engine (its high point 0.28 ms above the engine, the others on
// it) give a curve below the engine's time between the smallest window and the middle by exactly
// the high point's excess times its negative weight: 0.022 ms at a window of 480, more than the 2 %
// and 0.01 ms the check allowed before. A middle point measured below the engine's time, which no
// excess explains, leaves the curve below the engine's time less its allowance.
TEST(AbiEstimate, TheCurveLowersAPointsExcessBetweenTheOtherTwo) {
    anira_plan_info row = ANIRA_PLAN_INFO_INIT;
    row.measured_low_window = k_low;
    row.measured_mid_window = k_mid;
    row.measured_high_window = k_high;
    row.measured_low_ms = k_sublinear.at(k_low);
    row.measured_mid_ms = k_sublinear.at(k_mid);
    row.measured_high_ms = k_sublinear.at(k_high) + 0.28;
    const anira::TimeEstimate estimate = estimate_of(row);
    ASSERT_TRUE(estimate.is_curve());
    for (int64_t window = k_low; window <= k_mid; window += k_quantum) {
        EXPECT_NEAR(estimate.at(window),
                    k_sublinear.at(window) - curve_allowance(row, k_sublinear, window),
                    1e-9)
            << "window " << window;
    }
    EXPECT_LT(estimate.at(480), (k_sublinear.at(480) * 0.98) - 0.01) << "the old margin";
    expect_never_below(row, k_sublinear);

    row.measured_mid_ms = k_sublinear.at(k_mid) - 0.1;
    const anira::TimeEstimate low_middle = estimate_of(row);
    ASSERT_TRUE(low_middle.is_curve());
    EXPECT_LT(low_middle.at(1072),
              k_sublinear.at(1072) - curve_allowance(row, k_sublinear, 1072) - 1e-9)
        << "no excess explains a point below the engine's time";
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
// it builds anything, chooses inline. The verdict and auto's choice need a machine that measured
// the plan quietly (measured_quietly()); a loaded one (a sanitizer's) measures the windows slower,
// and the test then checks the rest.
TEST(AbiEstimate, InlineFitsEachBlockByItsWindowsEstimates) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 1> k_ids{k_plugin_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_plugin};
    const ModelConfig model = model_of(k_ids, 32, 0);
    bool quiet = false;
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
        quiet = measured_quietly(rows[0], k_plugin);
        if (quiet) { EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE)); }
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
        if (quiet) {
            EXPECT_EQ(anira_handler_get_execution(rig.m_handler), ANIRA_EXECUTION_INLINE);
            EXPECT_EQ(rig.rows()[0].warmup_outcome,
                      static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
        }
    }
}

// A FIXED n figure of a flexible window ran n inferences per length (3n in all) and answers a later
// FIXED m by that n: a FIXED 5 prepare measures again where a FIXED 3 one stored the model's
// figure (its 9 inferences notwithstanding), and a FIXED 2 one reuses the FIXED 5 figure.
TEST(AbiEstimate, AFixedFigureAnswersByThePassesOwnCount) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 1> k_ids{k_linear_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_linear};
    const ModelConfig model = model_of(k_ids, k_low, k_quantum);
    const auto prepare_fixed = [&](uint32_t iterations) {
        Rig rig(context, k_ids, k_times, model);
        ContractHandle contract = measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER);
        contract.hard_warmup(ANIRA_WARMUP_FIXED, iterations);
        EXPECT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_err.message;
        const std::vector<anira_plan_info> rows = rig.rows();
        EXPECT_EQ(rows.size(), 1U);
        const anira_plan_info none = ANIRA_PLAN_INFO_INIT;
        return rows.empty() ? none : rows[0];
    };
    const anira_plan_info three = prepare_fixed(3);
    EXPECT_EQ(three.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    EXPECT_EQ(three.warmup_iterations, 9U) << "three passes of 3";
    const anira_plan_info five = prepare_fixed(5);
    EXPECT_EQ(five.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED))
        << "a FIXED 3 figure does not answer FIXED 5";
    EXPECT_EQ(five.warmup_iterations, 15U);
    const anira_plan_info two = prepare_fixed(2);
    EXPECT_EQ(two.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(two.warmup_iterations, 15U) << "the stored measurement's inferences";
}

// A pass that does not settle makes the figure CAPPED, whichever length it measured: an engine
// erratic at the smallest window alone (every second call ten times as long) caps that pass at 32
// inferences while the other two settle; the row counts every pass, and the Warning says the
// inferences are those of the measured lengths and the times the largest window's.
TEST(AbiEstimate, OneUnsettledLengthCapsTheFigure) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 1> k_ids{k_erratic_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_erratic};
    Rig rig(context, k_ids, k_times, model_of(k_ids, k_low, k_quantum));
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_CAPPED));
    EXPECT_GE(rows[0].warmup_iterations, 32U + 4U + 4U);
    EXPECT_GE(rows[0].measured_low_ms, 10.0 * k_erratic.at(k_low)) << "the slow calls' maximum";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "over the measured window lengths; the largest window's",
                                        "native"),
              1U);
#endif
}

// A plan anira_handler_add_variant brings measures the engine alone (its pass calls no
// processor) and adds the hooks' estimate of the last prepare to every measured point, as to
// measured_ms: each point is at least the engine's time there plus the two hooks' times the row
// reports, and the largest window's is measured_ms. The added variant runs on another engine, the
// convex one, whose model has no figure yet (one with the hooks would be reused as it is).
TEST(AbiEstimate, AnAddedPlansPointsCarryTheHooksEstimate) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 2> k_ids{k_linear_id, k_convex_id};
    constexpr std::array<const EngineTime*, 2> k_times{&k_linear, &k_convex};
    constexpr std::array<const char*, 1> k_first{k_linear_id};
    constexpr std::array<const char*, 1> k_added{k_convex_id};
    const std::array<anira_processor_desc, 1> processor{anira_test::spinning_processor()};
    Rig rig(context, k_ids, k_times, model_of(k_first, k_low, k_quantum), processor);
    ContractHandle contract = measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER);
    contract.hard_warmup(ANIRA_WARMUP_FIXED, 4);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_err.message;
    const ModelConfig added_model = model_of(k_added, k_low, k_quantum);
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, added_model.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 2U);
    const anira_plan_info& added = rows[1];
    ASSERT_EQ(added.hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_ESTIMATED));
    const double hooks_ms = added.before_inference_ms + added.after_inference_ms;
    EXPECT_GE(hooks_ms,
              static_cast<double>(anira_test::k_spin_before_ms + anira_test::k_spin_after_ms));
    EXPECT_EQ(added.measured_mid_window, k_mid);
    EXPECT_GE(added.measured_low_ms, k_convex.at(k_low) + hooks_ms);
    EXPECT_GE(added.measured_mid_ms, k_convex.at(k_mid) + hooks_ms);
    EXPECT_GE(added.measured_high_ms, k_convex.at(k_high) + hooks_ms);
    EXPECT_EQ(added.measured_high_ms, added.measured_ms);
}

// Where the curve peaks between the ends, the session is sized for that peak, above the largest
// window's figure (budget_ms); an explicit budget between the two is below what the plan needs, so
// the prepare warns, naming the peak, and so does a variant added beside that stream. The humped
// engine gives that curve where the machine measured it quietly (measured_quietly()); a loaded one
// (a sanitizer's) may measure points that give the line or a curve topped at an end, and the test
// then has nothing to show and skips.
TEST(AbiEstimate, TheCurvesPeakBetweenTheEndsSizesTheSessionAndTheWarnings) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 1> k_ids{k_humped_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_humped};
    const ModelConfig model = model_of(k_ids, k_low, k_quantum);
    Rig rig(context, k_ids, k_times, model);
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const anira_plan_info measured = rig.rows()[0];
    const anira::TimeEstimate estimate = estimate_of(measured);
    if (!measured_quietly(measured, k_humped) &&
        (!estimate.is_curve() || estimate.peak() <= measured.measured_high_ms * 1.05)) {
        GTEST_SKIP() << "measured too noisily for the curve's shape: " << measured.measured_low_ms
                     << ", " << measured.measured_mid_ms << " and " << measured.measured_high_ms
                     << " ms";
    }
    ASSERT_TRUE(estimate.is_curve());
    const double peak_ms = estimate.peak();
    ASSERT_GT(peak_ms, measured.measured_high_ms * 1.05) << "the curve peaks between the ends";
    EXPECT_EQ(measured.budget_ms, measured.measured_high_ms);
    EXPECT_EQ(anira_test::session_of(rig.m_handler)->hard_stream().m_budget.peak(), peak_ms);

    // An explicit budget between the largest window's figure and the peak (the figure is
    // reused): the plan's slowest window is above it.
    const double between_ms = (measured.measured_high_ms + peak_ms) / 2.0;
    anira::Hard hard{.host_block_min = 32.0,
                     .host_block_max = 4096.0,
                     .host_rate = k_rate,
                     .budget = std::chrono::duration<double, std::milli>(between_ms)};
    hard.execution = ANIRA_EXECUTION_WORKER;
    ASSERT_EQ(rig.prepare(ContractHandle(hard)), ANIRA_OK) << rig.m_err.message;
    ASSERT_EQ(rig.rows()[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, model.native(), &index, &err), ANIRA_OK)
        << err.message;
#ifdef ENABLE_LOGGING
    std::array<char, 32> peak{};
    static_cast<void>(std::snprintf(peak.data(), peak.size(), "%.3f", peak_ms));
    EXPECT_EQ(anira_test::count_records(collector,
                                        ("measured " + std::string(peak.data()) +
                                         " ms per inference, above the explicit budget")
                                            .c_str(),
                                        "native"),
              1U);
    // The stream is sized at each window (#330): the add compares the estimates window by window.
    EXPECT_EQ(anira_test::count_records(collector,
                                        ("needs more per inference than the stream is sized for "
                                         "at some window (up to " +
                                         std::string(peak.data()) + " ms")
                                            .c_str(),
                                        "native"),
              1U);
#endif
}

// The stream is sized at each window (#330), and an add compares the estimates window by window:
// beside a worker stream measured on the convex engine, a variant on the level engine, whose peak
// lies far below the stream's but whose small windows take longer, warns (a comparison of the
// peaks would not).
TEST(AbiEstimate, AnAddedVariantSlowerAtSomeWindowsWarnsThoughItsPeakIsLower) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 2> k_ids{k_convex_id, k_level_id};
    constexpr std::array<const EngineTime*, 2> k_times{&k_convex, &k_level};
    constexpr std::array<const char*, 1> k_stream_ids{k_convex_id};
    constexpr std::array<const char*, 1> k_added_ids{k_level_id};
    Rig rig(context, k_ids, k_times, model_of(k_stream_ids, k_low, k_quantum));
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const anira::TimeEstimate stream =
        anira_test::session_of(rig.m_handler)->hard_stream().m_budget;
    const ModelConfig added_model = model_of(k_added_ids, k_low, k_quantum);
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, added_model.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 2U);
    const anira::TimeEstimate added = estimate_of(rows[1]);
    EXPECT_LT(added.peak(), stream.peak() * 0.75) << "the added plan's peak is far below";
    EXPECT_GT(added.at(k_low), stream.at(k_low) * 2.0) << "its smallest window takes longer";
    EXPECT_FALSE(stream.covers(added));
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "needs more per inference than the stream is sized for "
                                        "at some window",
                                        "native"),
              1U);
#endif
}

// The comparison's other side: beside a worker stream measured on the linear engine, a variant on
// the light engine, below the stream's estimate at every window, is covered, and the add is silent.
// That needs both plans measured quietly (measured_quietly(), as the shapes' test): a loaded
// machine measured the stream's plan low and the added one high once (Linux-arm64 CI), and the
// add warned, rightly, for what it measured. On any measured points the add warns exactly when the
// stream's estimate does not cover the added plan's (#330).
TEST(AbiEstimate, AnAddedVariantBelowTheStreamAtEveryWindowDoesNotWarn) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 2> k_ids{k_linear_id, k_light_id};
    constexpr std::array<const EngineTime*, 2> k_times{&k_linear, &k_light};
    constexpr std::array<const char*, 1> k_stream_ids{k_linear_id};
    constexpr std::array<const char*, 1> k_added_ids{k_light_id};
    Rig rig(context, k_ids, k_times, model_of(k_stream_ids, k_low, k_quantum));
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 4096.0, 0.0, ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << rig.m_err.message;
    const anira::TimeEstimate stream =
        anira_test::session_of(rig.m_handler)->hard_stream().m_budget;
    const ModelConfig added_model = model_of(k_added_ids, k_low, k_quantum);
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, added_model.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 2U);
    const bool covered = stream.covers(estimate_of(rows[1]));
    if (measured_quietly(rows[0], k_linear) && measured_quietly(rows[1], k_light)) {
        EXPECT_TRUE(covered) << "the light engine lies below the linear one at every window";
    }
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "needs more per inference than the stream is sized for",
                                        "native"),
              covered ? 0U : 1U)
        << "the add warns exactly when the stream's estimate does not cover the added plan's";
#endif
}

// A hybrid stream's batches read the estimates window by window too. On windows of 64 to 512 (a
// call of 4096 runs eight) and host blocks from 64, a stream measured on the plugin engine (0.18 ms
// at the smallest window, 1.07 ms at the largest) collects every batch in its own call. A variant
// added on the heavy level engine (0.76 ms and 0.80 ms), whose peak is the lower, takes more than
// the driver's share of a block of 64 at the smallest window: its batches need a call more than
// the stream's delay, and the add warns. Those figures need a machine that measured both plans
// quietly (measured_quietly(), as the shapes' test): a loaded one (a sanitizer's, whose warm-up
// does not settle and measures the largest window at three times the engine's time) gives other
// delays, and the test then checks what holds for any measured points: a delay read window by
// window is never more than the peak's alone, and the add warns exactly when the added plan's
// delay exceeds the stream's.
TEST(AbiEstimate, AHybridAddReadsTheStreamsEstimateAtEachWindow) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 2> k_ids{k_plugin_id, k_heavy_level_id};
    constexpr std::array<const EngineTime*, 2> k_times{&k_plugin, &k_heavy_level};
    constexpr std::array<const char*, 1> k_stream_ids{k_plugin_id};
    constexpr std::array<const char*, 1> k_added_ids{k_heavy_level_id};
    constexpr int64_t k_largest = 512;
    Rig rig(context, k_ids, k_times, model_of(k_stream_ids, k_low, k_quantum, 0, k_largest));
    ASSERT_EQ(rig.prepare(measured_contract(64.0, 4096.0, 0.0, ANIRA_EXECUTION_HYBRID)), ANIRA_OK)
        << rig.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(rig.m_handler), ANIRA_EXECUTION_HYBRID);
    const anira::TimeEstimate stream =
        anira_test::session_of(rig.m_handler)->hard_stream().m_budget;
    const ModelConfig added_model = model_of(k_added_ids, k_low, k_quantum, 0, k_largest);
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.m_handler, added_model.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    const std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 2U);
    const anira::TimeEstimate added = estimate_of(rows[1]);
    const bool quiet =
        measured_quietly(rows[0], k_plugin) && measured_quietly(rows[1], k_heavy_level);
    if (quiet) {
        EXPECT_LT(added.peak(), stream.peak()) << "the added plan's peak is the lower";
        EXPECT_GT(added.at(k_low), stream.at(k_low) * 2.0) << "its smallest window takes longer";
    }
    // The two delays the add compares, each window at its estimate: the stream collects every
    // batch in its own call, the added plan a call later at a block of 64. Compared by their peaks
    // alone (one time for every window) the stream's delay would be a call too, and no add warns.
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(rig.m_handler);
    ASSERT_NE(session, nullptr);
    const auto delay = [&](const anira::TimeEstimate& times) {
        return anira::LatencyCalculator::hybrid_delay(session->m_derived,
                                                      session->hard_stream().m_contract,
                                                      session->m_num_instances,
                                                      times,
                                                      session->hard_stream().m_pickup_margin_ms);
    };
    // On any measured points: a delay read window by window is never more than the peak's alone,
    // and the add warns exactly when its plan's delay exceeds the stream's.
    EXPECT_LE(delay(stream), delay(anira::TimeEstimate::flat(stream.peak())));
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "the hybrid stream is sized for", "native"),
              delay(added) > delay(stream) ? 1U : 0U);
#endif
    if (!quiet) { return; }
    EXPECT_EQ(delay(stream), 0) << "the stream's batches";
    EXPECT_EQ(delay(added), 1) << "the added plan's batches";
    EXPECT_EQ(delay(anira::TimeEstimate::flat(stream.peak())), 1) << "the stream's peak alone";
}

// Auto's inline build reads each window's estimate too, and where it does not fit, its record
// names the estimate at the two ends: an overhead of 0.5 ms leaves a block of 32 (0.67 ms) above
// the driver ratio, and the handler runs worker.
TEST(AbiEstimate, AutosRecordNamesTheEstimateAtTheTwoEnds) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 1> k_ids{k_slow_plugin_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_slow_plugin};
    Rig rig(context, k_ids, k_times, model_of(k_ids, 32, 0));
    ASSERT_EQ(rig.prepare(measured_contract(32.0, 512.0, 32.0, ANIRA_EXECUTION_AUTO)), ANIRA_OK)
        << rig.m_err.message;
    EXPECT_EQ(anira_handler_get_execution(rig.m_handler), ANIRA_EXECUTION_WORKER);
#ifdef ENABLE_LOGGING
    const anira_test::RecordCollector::Record record =
        anira_test::find_record(collector, "execution auto resolves to worker", "native");
    EXPECT_NE(record.m_message.find("ms per inference at the smallest window to "),
              std::string::npos)
        << record.m_message;
    EXPECT_NE(record.m_message.find(" ms at the largest)"), std::string::npos) << record.m_message;
#endif
}

// A figure's points are the windows of the record it is stored under: where a host prepares again
// with a larger block, the largest window a call runs grows with it, and so does the record's
// template, so the model's figure of the first prepare is not reused and the warm-up measures the
// new range; prepared again with the first blocks, it reuses the first figure, with its points.
TEST(AbiEstimate, AnotherBlockRangeMeasuresItsOwnWindows) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2);
    constexpr std::array<const char*, 1> k_ids{k_linear_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_linear};
    Rig rig(context, k_ids, k_times, model_of(k_ids, k_low, k_quantum));
    const auto prepare = [&rig](double largest_block) {
        EXPECT_EQ(rig.prepare(measured_contract(32.0, largest_block, 0.0, ANIRA_EXECUTION_WORKER)),
                  ANIRA_OK)
            << rig.m_err.message;
        const std::vector<anira_plan_info> rows = rig.rows();
        EXPECT_EQ(rows.size(), 1U);
        const anira_plan_info none = ANIRA_PLAN_INFO_INIT;
        return rows.empty() ? none : rows[0];
    };
    // Blocks up to 512: windows of 64 to 544 (63 waiting beside 512, on the quantum 32), the
    // middle 288.
    const anira_plan_info small = prepare(512.0);
    EXPECT_NE(small.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(small.measured_low_window, k_low);
    EXPECT_EQ(small.measured_mid_window, 288);
    EXPECT_EQ(small.measured_high_window, 544);
    // Blocks up to 4096: the windows to 4128, measured anew.
    const anira_plan_info large = prepare(4096.0);
    EXPECT_NE(large.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED))
        << "the first range's figure answers no other range";
    EXPECT_EQ(large.measured_mid_window, k_mid);
    EXPECT_EQ(large.measured_high_window, k_high);
    EXPECT_GE(large.measured_high_ms, k_linear.at(k_high));
    // The first blocks again: their figure, with its points.
    const anira_plan_info again = prepare(512.0);
    EXPECT_EQ(again.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(again.measured_high_window, 544);
    EXPECT_EQ(again.measured_high_ms, small.measured_high_ms);
}

// A flexible window of two legal lengths has no middle: [64, 96] on the quantum 32 measures 64
// and 96 alone, two passes, the row's middle 0, and the estimate is the line through the two,
// whose record says no legal window lies between them. Without a warm-up (an explicit budget and
// ANIRA_WARMUP_NONE) a flexible window's record names the budget for every window, and the row
// has no point.
TEST(AbiEstimate, TwoLengthsHaveNoMiddleAndNoWarmUpHasNoPoint) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_test::Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    constexpr std::array<const char*, 1> k_ids{k_linear_id};
    constexpr std::array<const EngineTime*, 1> k_times{&k_linear};
    ModelConfig model;
    model.add_model_path(k_linear_id, "custom-processor");
    for (const bool input : {true, false}) {
        TensorSpec spec(input ? "in" : "out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
        spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        spec.window(64, 96, 0).window_quantum(32);
        if (input) {
            model.input(spec);
        } else {
            model.output(spec);
        }
    }
    Rig rig(context, k_ids, k_times, model);
    ContractHandle contract = measured_contract(32.0, 512.0, 0.0, ANIRA_EXECUTION_WORKER);
    contract.hard_warmup(ANIRA_WARMUP_FIXED, 3);
    ASSERT_EQ(rig.prepare(contract), ANIRA_OK) << rig.m_err.message;
    std::vector<anira_plan_info> rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].warmup_iterations, 6U) << "two passes of 3";
    EXPECT_EQ(rows[0].measured_low_window, 64);
    EXPECT_EQ(rows[0].measured_mid_window, 0);
    EXPECT_EQ(rows[0].measured_mid_ms, 0.0);
    EXPECT_EQ(rows[0].measured_high_window, 96);
    EXPECT_FALSE(estimate_of(rows[0]).is_curve());
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "estimate: line through the windows 64 and 96 (",
                                        "native"),
              1U);
    EXPECT_EQ(anira_test::count_records(collector, "), no legal window between them", "native"),
              1U);
#endif

    anira::Hard unmeasured{.host_block_min = 32.0,
                           .host_block_max = 512.0,
                           .host_rate = k_rate,
                           .budget = std::chrono::duration<double, std::milli>(0.5)};
    unmeasured.warmup = ANIRA_WARMUP_NONE;
    unmeasured.execution = ANIRA_EXECUTION_WORKER;
    ASSERT_EQ(rig.prepare(ContractHandle(unmeasured)), ANIRA_OK) << rig.m_err.message;
    rows = rig.rows();
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(rows[0].measured_low_window, 0);
    EXPECT_EQ(rows[0].measured_high_window, 0);
    // The budget for every window: the worst window per hop period is the smallest's.
    EXPECT_DOUBLE_EQ(rows[0].rt_factor, 0.5 * k_rate / (1000.0 * 64.0));
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "estimate: the explicit budget 0.500 ms for every window, "
                                        "without a measurement",
                                        "native"),
              1U);
#endif
}
