// D34's estimate of a window's inference time (src/scheduler/TimeEstimate.h): the line through the
// two measured ends, the curve through the three points where the middle lies above the line
// beyond the warm-up's tolerance, evaluated only inside the measured range. Synthetic engines whose
// time is linear, sublinear and parabola-shaped, and convex, measured at the points Core's warm-up
// measures (the smallest legal window, the largest a call runs, the legal window nearest their
// middle). Plain arithmetic over dyadic times, which every step represents exactly.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "capi/validate.h"  // IWYU pragma: keep (capi::CallAnchorHops, which largest_per_hop takes)
#include "gtest/gtest.h"
#include "scheduler/TimeEstimate.h"
#include "scheduler/Warmup.h"

using anira::MeasuredPoint;
using anira::MeasuredPoints;
using anira::TimeEstimate;

namespace {

/// The legal windows of the cases: 64 to 4160 in steps of 32, the range 4096 wide, its middle 2112.
constexpr int64_t k_low = 64;
constexpr int64_t k_step = 32;
constexpr int64_t k_high = 4160;
constexpr int64_t k_mid = 2112;

/// A synthetic engine's time per window, in ms.
using EngineTime = std::function<double(int64_t)>;

/// What Core's warm-up measures of an engine: its time at the three windows.
MeasuredPoints measured(const EngineTime& time) {
    return {.m_low = {.m_window = k_low, .m_ms = time(k_low)},
            .m_mid = {.m_window = k_mid, .m_ms = time(k_mid)},
            .m_high = {.m_window = k_high, .m_ms = time(k_high)}};
}

/// The legal windows: what the grid's blocks run at most one of per call.
std::vector<int64_t> legal_windows() {
    std::vector<int64_t> windows;
    for (int64_t window = k_low; window <= k_high; window += k_step) { windows.push_back(window); }
    return windows;
}

/// An overhead plus a constant cost per element: 1/4 ms and 1/2048 ms per element.
double linear(int64_t window) {
    return 0.25 + (static_cast<double>(window) / 2048.0);
}

/// Concave, rising to a flat top at the largest window: 1/16 + 4160 L / 2^23 - L^2 / 2^24 ms.
double sublinear(int64_t window) {
    const auto l = static_cast<double>(window);
    return 0.0625 + (4160.0 * l / 8388608.0) - (l * l / 16777216.0);
}

/// Convex: 1/8 + L / 4096 + L^2 / 2^24 ms.
double convex(int64_t window) {
    const auto l = static_cast<double>(window);
    return 0.125 + (l / 4096.0) + (l * l / 16777216.0);
}

/// The line through the two ends, for the cases that keep it.
double line_through_ends(const EngineTime& time, int64_t window) {
    const double rise = (time(k_high) - time(k_low)) / static_cast<double>(k_high - k_low);
    return time(k_low) + (rise * static_cast<double>(window - k_low));
}

}  // namespace

// A linear engine gets the line, exactly: the middle lies on it, and every legal window's estimate
// is the engine's time.
TEST(TimeEstimate, ALinearEngineGetsTheLineExactly) {
    const TimeEstimate estimate = TimeEstimate::through(measured(linear));
    EXPECT_FALSE(estimate.is_curve());
    EXPECT_EQ(estimate.middle_above_line(), 0.0);
    for (const int64_t window : legal_windows()) {
        EXPECT_EQ(estimate.at(window), linear(window)) << "window " << window;
    }
    EXPECT_EQ(estimate.peak(), linear(k_high));
}

// A sublinear, parabola-shaped engine gets the curve: its middle lies 1/4 ms above the line, beyond
// the tolerance (20 % of its 0.844 ms), and the estimate is never below its time at the grid's
// windows (here it is that time: the parabola through three points of a parabola). The line alone
// would be below it everywhere between the ends.
TEST(TimeEstimate, ASublinearEngineGetsTheCurveNeverBelowItsTime) {
    const TimeEstimate estimate = TimeEstimate::through(measured(sublinear));
    ASSERT_TRUE(estimate.is_curve());
    EXPECT_EQ(estimate.middle_above_line(), 0.25);
    for (const int64_t window : legal_windows()) {
        EXPECT_GE(estimate.at(window), sublinear(window)) << "window " << window;
        EXPECT_EQ(estimate.at(window), sublinear(window)) << "window " << window;
        if (window > k_low && window < k_high) {
            EXPECT_LT(line_through_ends(sublinear, window), sublinear(window))
                << "the line underestimates window " << window;
        }
    }
    EXPECT_EQ(estimate.peak(), sublinear(k_high)) << "the curve's top is the largest window";
}

// A convex engine keeps the line: its middle lies below it, and the line through the ends lies
// above the engine's time everywhere between them.
TEST(TimeEstimate, AConvexEngineKeepsTheLine) {
    const TimeEstimate estimate = TimeEstimate::through(measured(convex));
    EXPECT_FALSE(estimate.is_curve());
    EXPECT_LT(estimate.middle_above_line(), 0.0);
    for (const int64_t window : legal_windows()) {
        EXPECT_DOUBLE_EQ(estimate.at(window), line_through_ends(convex, window))
            << "window " << window;
        EXPECT_GE(estimate.at(window), convex(window)) << "window " << window;
    }
}

// A middle above the line within the warm-up's tolerance (a tenth of its figure) keeps the line:
// the stability criterion cannot tell it from noise.
TEST(TimeEstimate, AMiddleWithinTheToleranceKeepsTheLine) {
    MeasuredPoints points = measured(linear);
    points.m_mid.m_ms *= 1.1;
    const TimeEstimate estimate = TimeEstimate::through(points);
    EXPECT_FALSE(estimate.is_curve());
    EXPECT_GT(estimate.middle_above_line(), 0.0);
    EXPECT_EQ(estimate.at(k_mid), linear(k_mid)) << "the line, not the middle's figure";
    // Beyond it (a third above) the curve, exact at all three points.
    points.m_mid.m_ms = linear(k_mid) * 1.34;
    const TimeEstimate curve = TimeEstimate::through(points);
    ASSERT_TRUE(curve.is_curve());
    EXPECT_DOUBLE_EQ(curve.at(k_low), points.m_low.m_ms);
    EXPECT_DOUBLE_EQ(curve.at(k_mid), points.m_mid.m_ms);
    EXPECT_DOUBLE_EQ(curve.at(k_high), points.m_high.m_ms);
}

// Only inside the measured range: a window outside it reads the nearer end, never an
// extrapolation of the line or the curve.
TEST(TimeEstimate, AWindowOutsideTheRangeReadsTheNearerEnd) {
    for (const EngineTime& time : {EngineTime(linear), EngineTime(sublinear)}) {
        const TimeEstimate estimate = TimeEstimate::through(measured(time));
        EXPECT_EQ(estimate.at(1), time(k_low));
        EXPECT_EQ(estimate.at(k_high * 4), time(k_high));
        EXPECT_EQ(estimate.peak(1, k_high * 4), estimate.peak());
    }
}

// One point (a fixed window, whose row reports it as both ends and no middle), a flat estimate (an
// explicit budget without a measurement) and points without a range are one figure everywhere.
TEST(TimeEstimate, OnePointIsOneFigureForEveryWindow) {
    const MeasuredPoint fixed{.m_window = 512, .m_ms = 1.5};
    const TimeEstimate one = TimeEstimate::through({.m_low = fixed, .m_high = fixed});
    const TimeEstimate flat = TimeEstimate::flat(1.5);
    for (const TimeEstimate& estimate : {one, flat}) {
        EXPECT_FALSE(estimate.is_curve());
        EXPECT_EQ(estimate.at(1), 1.5);
        EXPECT_EQ(estimate.at(512), 1.5);
        EXPECT_EQ(estimate.at(100000), 1.5);
        EXPECT_EQ(estimate.peak(), 1.5);
        EXPECT_EQ(estimate.largest_per_hop({.m_smallest = 512, .m_largest = 512}, 0), 1.5 / 512.0);
    }
    EXPECT_EQ(TimeEstimate().at(64), 0.0) << "no measurement: nothing";
    // A middle outside the range is no middle.
    const TimeEstimate outside =
        TimeEstimate::through({.m_low = {.m_window = k_low, .m_ms = 1.0},
                               .m_mid = {.m_window = k_high + k_step, .m_ms = 50.0},
                               .m_high = {.m_window = k_high, .m_ms = 2.0}});
    EXPECT_FALSE(outside.is_curve());
    EXPECT_EQ(outside.middle_above_line(), 0.0);
}

// The peak over part of the range: the larger end of a line, and a curve's top where it lies
// inside (a middle far above both ends), checked against every window.
TEST(TimeEstimate, ThePeakIsAnEndOrTheCurvesTop) {
    const TimeEstimate humped =
        TimeEstimate::through({.m_low = {.m_window = k_low, .m_ms = 1.0},
                               .m_mid = {.m_window = k_mid, .m_ms = 4.0},
                               .m_high = {.m_window = k_high, .m_ms = 1.5}});
    ASSERT_TRUE(humped.is_curve());
    const TimeEstimate line = TimeEstimate::through(measured(linear));
    for (const auto& [from, to] : {std::pair<int64_t, int64_t>{k_low, k_high},
                                   std::pair<int64_t, int64_t>{k_low, 1000},
                                   std::pair<int64_t, int64_t>{3000, k_high},
                                   std::pair<int64_t, int64_t>{2000, 2300}}) {
        for (const TimeEstimate* estimate : {&humped, &line}) {
            double brute = 0.0;
            for (int64_t window = from; window <= to; ++window) {
                brute = std::max(brute, estimate->at(window));
            }
            EXPECT_GE(estimate->peak(from, to), brute) << from << " to " << to;
            EXPECT_LE(estimate->peak(from, to), brute * (1.0 + 1e-6)) << from << " to " << to;
        }
    }
}

// The largest time per anchor element over the legal hops (the worst real-time factor of a
// flexible window, times host_rate / 1000) equals the brute force over every legal hop: a line
// with an overhead (the smallest hop), the curves of the cases above, a curve steep from a tiny
// smallest figure (the quotient peaks between the ends), with and without an overlap.
TEST(TimeEstimate, TheLargestTimePerHopIsTheBruteForcesOverTheLegalHops) {
    const MeasuredPoints steep{.m_low = {.m_window = k_low, .m_ms = 0.01},
                               .m_mid = {.m_window = k_mid, .m_ms = 3.0},
                               .m_high = {.m_window = k_high, .m_ms = 3.2}};
    const std::vector<std::pair<std::string, MeasuredPoints>> cases{
        {"linear", measured(linear)},
        {"sublinear", measured(sublinear)},
        {"convex", measured(convex)},
        {"steep", steep}};
    for (const auto& [name, points] : cases) {
        for (const int64_t overlap : {int64_t{0}, int64_t{16}}) {
            // The points are the anchor's windows, the hops what they advance: the window minus
            // the overlap.
            MeasuredPoints shifted = points;
            shifted.m_low.m_window += overlap;
            shifted.m_mid.m_window += overlap;
            shifted.m_high.m_window += overlap;
            const TimeEstimate estimate = TimeEstimate::through(shifted);
            for (const int64_t step : {int64_t{1}, int64_t{8}, k_step}) {
                double brute = 0.0;
                int64_t at = 0;
                for (int64_t hop = k_low; hop <= k_high; hop += step) {
                    const double quotient = estimate.at(hop + overlap) / static_cast<double>(hop);
                    if (quotient > brute) {
                        brute = quotient;
                        at = hop;
                    }
                }
                EXPECT_DOUBLE_EQ(estimate.largest_per_hop(
                                     {.m_smallest = k_low, .m_step = step, .m_largest = k_high},
                                     overlap),
                                 brute)
                    << name << ", overlap " << overlap << ", step " << step << ", at hop " << at;
                if (name == "steep") {
                    EXPECT_GT(at, k_low) << "the quotient peaks between the ends";
                    EXPECT_LT(at, k_high) << "the quotient peaks between the ends";
                }
            }
        }
    }
}

// How far a window's time exceeds a time per anchor element (#330: a queue of windows ahead of
// the needed one, each adding its time beyond the stream's time of its elements) equals the brute
// force over every legal hop: the line (an end decides), the curves (the top between two legal
// hops decides where it lies inside), a flat figure (the smallest hop), with and without an
// overlap, at per-element times that put the top at each end and inside.
TEST(TimeEstimate, TheLargestExcessOverATimePerElementIsTheBruteForcesOverTheLegalHops) {
    const MeasuredPoints steep{.m_low = {.m_window = k_low, .m_ms = 0.01},
                               .m_mid = {.m_window = k_mid, .m_ms = 3.0},
                               .m_high = {.m_window = k_high, .m_ms = 3.2}};
    const std::vector<std::pair<std::string, MeasuredPoints>> cases{
        {"linear", measured(linear)},
        {"sublinear", measured(sublinear)},
        {"convex", measured(convex)},
        {"steep", steep}};
    size_t inside = 0;
    for (const auto& [name, points] : cases) {
        for (const int64_t overlap : {int64_t{0}, int64_t{16}}) {
            MeasuredPoints shifted = points;
            shifted.m_low.m_window += overlap;
            shifted.m_mid.m_window += overlap;
            shifted.m_high.m_window += overlap;
            const TimeEstimate estimate = TimeEstimate::through(shifted);
            for (const double per_element : {0.0, 0.0001, 0.0005, 0.001, 0.01}) {
                for (const int64_t step : {int64_t{1}, int64_t{8}, k_step}) {
                    double brute = -1e300;
                    int64_t at = 0;
                    for (int64_t hop = k_low; hop <= k_high; hop += step) {
                        const double above =
                            estimate.at(hop + overlap) - (per_element * static_cast<double>(hop));
                        if (above > brute) {
                            brute = above;
                            at = hop;
                        }
                    }
                    EXPECT_NEAR(estimate.largest_above(
                                    {.m_smallest = k_low, .m_step = step, .m_largest = k_high},
                                    overlap,
                                    per_element),
                                brute,
                                1e-12)
                        << name << ", overlap " << overlap << ", " << per_element
                        << " ms per element, step " << step << ", at hop " << at;
                    if (at > k_low && at + step <= k_high) { ++inside; }
                }
            }
        }
    }
    EXPECT_GT(inside, 4U) << "the cases must include a top between the ends";
    // A flat figure: the smallest hop decides, one legal hop alone its own.
    EXPECT_DOUBLE_EQ(
        TimeEstimate::flat(2.0).largest_above({.m_smallest = 64, .m_step = 1, .m_largest = 128},
                                              0,
                                              0.01),
        2.0 - 0.64);
    EXPECT_DOUBLE_EQ(
        TimeEstimate::flat(2.0).largest_above({.m_smallest = 64, .m_step = 0, .m_largest = 64},
                                              0,
                                              0.01),
        2.0 - 0.64);
}

// Scaled into another unit (hop periods) the estimate keeps its shape: every figure times the
// factor, the curve still the curve.
TEST(TimeEstimate, ScaledKeepsTheShape) {
    const TimeEstimate estimate = TimeEstimate::through(measured(sublinear));
    const TimeEstimate periods = estimate.scaled(48000.0, 1000.0 * 64.0);
    EXPECT_TRUE(periods.is_curve());
    for (const int64_t window : legal_windows()) {
        EXPECT_DOUBLE_EQ(periods.at(window), estimate.at(window) * 48000.0 / 64000.0);
    }
    EXPECT_EQ(TimeEstimate::flat(2.5).scaled(48000.0, 64000.0).at(1), 2.5 * 48000.0 / 64000.0);
}

// What a session of several plans is sized for (#330): one estimate at or above each plan's at
// every legal window, whichever plan is slower where. The linear, the sublinear (a curve) and the
// convex engines cross: each is the slowest somewhere, and the covering estimate lies at or above
// all three everywhere, and covers each. A flat figure raises the ends; two flat figures are the
// larger; an estimate over other windows (never one session's plans) is the larger peak.
TEST(TimeEstimate, TheCoveringEstimateLiesAboveEveryPlansAtEveryWindow) {
    const std::vector<TimeEstimate> plans{TimeEstimate::through(measured(linear)),
                                          TimeEstimate::through(measured(sublinear)),
                                          TimeEstimate::through(measured(convex))};
    TimeEstimate covering;
    for (const TimeEstimate& plan : plans) { covering = TimeEstimate::covering(covering, plan); }
    EXPECT_TRUE(covering.is_curve()) << "the sublinear plan's bow";
    for (const int64_t window : legal_windows()) {
        for (const TimeEstimate& plan : plans) {
            EXPECT_GE(covering.at(window), plan.at(window)) << "window " << window;
        }
    }
    for (const TimeEstimate& plan : plans) {
        EXPECT_TRUE(covering.covers(plan));
        EXPECT_GE(covering.peak(), plan.peak());
    }
    EXPECT_FALSE(plans[2].covers(plans[0])) << "the linear plan is slower at the small windows";
    EXPECT_TRUE(covering.covers(covering));
    // One plan alone is its own estimate.
    const TimeEstimate alone = TimeEstimate::covering(TimeEstimate{}, plans[1]);
    for (const int64_t window : legal_windows()) {
        EXPECT_EQ(alone.at(window), plans[1].at(window)) << "window " << window;
    }
    // A flat figure raises the ends: at or above the figure and the plan everywhere.
    const TimeEstimate raised = TimeEstimate::covering(TimeEstimate::flat(1.0), plans[0]);
    for (const int64_t window : legal_windows()) {
        EXPECT_GE(raised.at(window), 1.0);
        EXPECT_GE(raised.at(window), plans[0].at(window));
    }
    EXPECT_TRUE(raised.covers(TimeEstimate::flat(1.0)));
    EXPECT_EQ(TimeEstimate::covering(TimeEstimate::flat(2.0), TimeEstimate::flat(3.0)).at(7), 3.0);
    EXPECT_TRUE(TimeEstimate::flat(3.0).covers(TimeEstimate::flat(2.0)));
    EXPECT_FALSE(TimeEstimate::flat(2.0).covers(TimeEstimate::flat(3.0)));
    EXPECT_FALSE(TimeEstimate::flat(2.0).covers(plans[0])) << "its large windows take longer";
    // Other windows: the larger peak, for every window.
    const TimeEstimate other = TimeEstimate::through(
        {.m_low = {.m_window = 32, .m_ms = 0.5}, .m_high = {.m_window = 128, .m_ms = 0.75}});
    const TimeEstimate apart = TimeEstimate::covering(other, plans[0]);
    EXPECT_EQ(apart.at(1), plans[0].peak());
    EXPECT_FALSE(apart.spans_windows());
    // Estimates measured over other windows are not judged to cover each other.
    const TimeEstimate above = TimeEstimate::through(
        {.m_low = {.m_window = 32, .m_ms = 5.0}, .m_high = {.m_window = 128, .m_ms = 6.0}});
    EXPECT_FALSE(above.covers(plans[0]))
        << "above it everywhere both are defined, but over other windows";
    // The covering states its middle against its own line, as through() does.
    EXPECT_DOUBLE_EQ(
        covering.middle_above_line(),
        covering.points().m_mid.m_ms -
            (covering.points().m_low.m_ms +
             ((covering.points().m_high.m_ms - covering.points().m_low.m_ms) *
              static_cast<double>(k_mid - k_low) / static_cast<double>(k_high - k_low))));
    EXPECT_GT(covering.middle_above_line(), 0.0) << "the sublinear plan's middle lifts it";
}

// The covering estimate covers each plan whatever the figures' last bits: three plans near a
// measured session's (a line slowest at the smallest window, a curve slowest at the largest, a
// line just below it there), each figure within 2 % of its value, 20000 times. Read through the
// line, low + slope (high - low) can round an ulp below high, which refused about 3.5 % of these.
TEST(TimeEstimate, TheCoveringEstimateCoversEachPlanToTheLastBit) {
    std::mt19937 generator(7);
    std::uniform_real_distribution<double> within(0.98, 1.02);
    const auto points = [&](double low, double mid, double high) {
        return MeasuredPoints{.m_low = {.m_window = k_low, .m_ms = low * within(generator)},
                              .m_mid = {.m_window = k_mid, .m_ms = mid * within(generator)},
                              .m_high = {.m_window = k_high, .m_ms = high * within(generator)}};
    };
    size_t refused = 0;
    for (int run = 0; run < 20000; ++run) {
        const std::array<TimeEstimate, 3> plans{TimeEstimate::through(points(0.226, 1.033, 1.855)),
                                                TimeEstimate::through(points(0.126, 1.74, 1.879)),
                                                TimeEstimate::through(points(0.107, 0.655, 1.878))};
        TimeEstimate covering;
        for (const TimeEstimate& plan : plans) {
            covering = TimeEstimate::covering(covering, plan);
        }
        for (const TimeEstimate& plan : plans) {
            if (!covering.covers(plan)) { ++refused; }
        }
        if (!covering.covers(
                TimeEstimate::flat(std::min(plans[2].at(k_low), plans[2].at(k_high))))) {
            ++refused;
        }
    }
    EXPECT_EQ(refused, 0U);
}
