#ifndef ANIRA_SCHEDULER_TIMEESTIMATE_H
#define ANIRA_SCHEDULER_TIMEESTIMATE_H
/*
 * D34's estimate of one inference's time at each window a call of a Hard session can run, from
 * the window lengths the warm-up measured (MeasuredPoints, Core::warm_up_plan): the smallest legal
 * window, the largest window a call runs and the legal window nearest their middle.
 *
 * - The line through the two ends: exact where the time is an overhead plus a constant cost per
 *   element.
 * - The curve where the middle point lies above that line by more than the warm-up's stability
 *   tolerance (max(20 % of the middle's figure, one clock step): WarmupEstimator::k_spread,
 *   clock_step_ns()): the parabola through the three points, exact at each of them. It is concave
 *   then, so over the whole range it lies on or above the line and on or above the two lines
 *   through the middle: more conservative, and closer to a time that grows sublinearly. Where the
 *   middle lies on or below the line, or above it within the tolerance, the line stays (the
 *   parabola would lie below it).
 * - One formula covers both: T_est(L) = max(line(L), parabola(L)) = line(L) + bow * (L - low) *
 *   (high - L), the bow 0 for the line.
 * - Evaluated only inside [the smallest window, the largest]: a window outside the range reads
 *   the nearer end, never an extrapolation.
 *
 * What it still cannot catch: a time that bends more sharply than a parabola between the points (a
 * cliff, such as a cache size crossed) is underestimated; it shows at run time as a miss under the
 * overload contract, and measured budgets never refuse for slowness.
 *
 * A session whose calls run one window, an explicit budget without a measurement and a test's
 * figure are one figure for every window (flat()). The figures are in ms as measured; scaled()
 * gives them in another unit (hop periods, LatencyCalculator), which leaves the decision for the
 * curve as it was. Plain arithmetic: nothing here allocates or reads a clock (the clock step is
 * the process's one measurement, clock_step_ns()).
 */
#include <cstdint>

#include "Warmup.h"

namespace anira {

namespace capi {
struct CallAnchorHops;  // src/capi/validate.h
}  // namespace capi

class TimeEstimate {
public:
    /// 0 for every window.
    TimeEstimate() noexcept = default;

    /**
     * @brief One figure for every window: a session whose calls run one window, an explicit
     * budget without a measurement
     *
     * @param figure The time of every window
     */
    static TimeEstimate flat(double figure) noexcept;

    /**
     * @brief D34's estimate through the measured points
     *
     * The line through m_low and m_high, and the curve where m_mid lies above it beyond the
     * tolerance (the file comment). One point (m_low's window equal to m_high's, or either
     * missing) is m_high's figure for every window. A middle outside the range is ignored.
     *
     * @param points What the warm-up measured (WarmupFigure::m_points, or a plan row's six tail
     * fields)
     */
    static TimeEstimate through(const MeasuredPoints& points) noexcept;

    /// The estimated time of one inference at the anchor's window `window` (anchor elements),
    /// which is clamped into the measured range.
    double at(int64_t window) const noexcept;

    /// The largest estimated time over the windows [from, to] (each clamped into the measured
    /// range): an end, or the curve's top where it lies between them.
    double peak(int64_t from, int64_t to) const noexcept;

    /// The largest estimated time over the whole measured range (peak() of its two ends).
    double peak() const noexcept;

    /**
     * @brief The largest time per anchor element a window takes, over the legal anchor hops
     *
     * max over the legal anchor hops h a call runs (the smallest of `calls`, and every step up to
     * its largest) of at(h + overlap) / h: an inference's time over the anchor elements its window
     * advances the stream by, the anchor's window at h being h plus its overlap (the anchor follows
     * its own hop, capi::window_at_anchor_hop). The worst real-time factor of a session whose calls
     * vary in length is this times host_rate / 1000. Exact over the legal hops: the quotient is
     * monotone, convex or concave in h, so the ends and the two legal hops around a concave
     * quotient's top decide it.
     *
     * @param calls The anchor hops the calls run (capi::call_anchor_hops); its smallest at least 1
     * @param overlap What the anchor's window holds beyond its hop
     * @return The largest quotient; 0 for a smallest hop below 1
     */
    double largest_per_hop(const capi::CallAnchorHops& calls, int64_t overlap) const noexcept;

    /**
     * @brief The largest amount by which a window's time exceeds a time per anchor element, over
     * the legal anchor hops
     *
     * max over the legal anchor hops h a call runs (as largest_per_hop()) of at(h + overlap) -
     * `per_element` h: how far one inference outlasts the stream's time of the elements its window
     * advances, at `per_element` per element (LatencyCalculator's queue of windows behind one
     * another). Exact over the legal hops: the difference is linear in h, or concave on the curve
     * (its top between two legal hops, both evaluated).
     *
     * @param calls The anchor hops the calls run; its smallest at least 1
     * @param overlap What the anchor's window holds beyond its hop
     * @param per_element The time per anchor element subtracted, in the estimate's unit
     * @return The largest difference; the lowest double for a smallest hop below 1
     */
    double largest_above(const capi::CallAnchorHops& calls,
                         int64_t overlap,
                         double per_element) const noexcept;

    /**
     * @brief One estimate at or above two at every window: what a session whose plans have these
     * estimates is sized for (any plan may run any call)
     *
     * Over the windows both span: the line through the larger figure at each end and the larger
     * bow, which lies on or above each estimate's line and curve; a flat estimate raises the ends
     * to its figure. Two estimates over different windows (never one session's plans: their
     * warm-ups measure the same windows) are the larger peak for every window.
     *
     * @param first One estimate
     * @param second The other, in the same unit
     * @return The estimate at or above both
     */
    static TimeEstimate covering(const TimeEstimate& first, const TimeEstimate& second) noexcept;

    /**
     * @brief Whether this estimate lies at or above `other` at every window, judged
     * conservatively: what a stream sized for this one can take (a plan added beside it)
     *
     * True where `other` is flat and at or below this one's least figure, where this one is flat
     * and at or above `other`'s peak, and over the same windows where `other`'s ends and bow are at
     * or below this one's; false otherwise, also where it would hold between differently measured
     * windows.
     */
    bool covers(const TimeEstimate& other) const noexcept;

    /// The same estimate with every figure times `multiplier` over `divisor`, in that order (as
    /// LatencyCalculator::hop_periods forms kappa, so that a flat figure scales to the same
    /// double).
    TimeEstimate scaled(double multiplier, double divisor) const noexcept;

    /// Whether the estimate is the curve: the middle lay above the line beyond the tolerance.
    bool is_curve() const noexcept { return m_bow > 0.0; }

    /// Whether the points span a range of windows (two windows, the smaller above 0); else the
    /// estimate is one figure for every window, m_high's.
    bool spans_windows() const noexcept;

    /// The warm-up's stability tolerance a middle point measured at `middle_ms` must lie above the
    /// line by for the curve: max(20 % of it, one clock step), in ms.
    static double tolerance(double middle_ms) noexcept;

    /// How far the middle point lay above the line (negative below it; 0 without a middle), in
    /// the estimate's unit.
    double middle_above_line() const noexcept { return m_middle_above_line; }

    /// The points it was made from (a flat estimate: one point, window 0).
    const MeasuredPoints& points() const noexcept { return m_points; }

private:
    /// The estimate at a real window `window` inside the range (no clamp).
    double value(double window) const noexcept;

    MeasuredPoints m_points;           ///< m_low and m_high are the line's ends
    double m_slope = 0.0;              ///< the line's rise per anchor element
    double m_bow = 0.0;                ///< the curve's bow; 0 for the line
    double m_middle_above_line = 0.0;  ///< the middle's height above the line
};

}  // namespace anira

#endif  // ANIRA_SCHEDULER_TIMEESTIMATE_H
