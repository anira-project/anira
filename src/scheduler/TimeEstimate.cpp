#include "TimeEstimate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "../capi/validate.h"
#include "Warmup.h"

namespace anira {

namespace {

constexpr double k_ns_per_ms = 1e6;

}  // namespace

TimeEstimate TimeEstimate::flat(double figure) noexcept {
    TimeEstimate estimate;
    estimate.m_points.m_low.m_ms = figure;
    estimate.m_points.m_high.m_ms = figure;
    return estimate;
}

TimeEstimate TimeEstimate::through(const MeasuredPoints& points) noexcept {
    TimeEstimate estimate;
    estimate.m_points = points;
    if (!estimate.spans_windows()) { return estimate; }
    const MeasuredPoint& low = points.m_low;
    const MeasuredPoint& high = points.m_high;
    estimate.m_slope = (high.m_ms - low.m_ms) / static_cast<double>(high.m_window - low.m_window);
    const MeasuredPoint& middle = points.m_mid;
    if (middle.m_window <= low.m_window || middle.m_window >= high.m_window) { return estimate; }
    // The middle against the line (the bow is still 0 here): above it beyond the warm-up's
    // stability tolerance, the curve through the three points.
    const double above = middle.m_ms - estimate.value(static_cast<double>(middle.m_window));
    estimate.m_middle_above_line = above;
    if (above > tolerance(middle.m_ms)) {
        estimate.m_bow = above / (static_cast<double>(middle.m_window - low.m_window) *
                                  static_cast<double>(high.m_window - middle.m_window));
    }
    return estimate;
}

bool TimeEstimate::spans_windows() const noexcept {
    return m_points.m_low.m_window > 0 && m_points.m_high.m_window > m_points.m_low.m_window;
}

double TimeEstimate::tolerance(double middle_ms) noexcept {
    return std::max(WarmupEstimator::k_spread * middle_ms,
                    static_cast<double>(clock_step_ns()) / k_ns_per_ms);
}

double TimeEstimate::value(double window) const noexcept {
    const auto low = static_cast<double>(m_points.m_low.m_window);
    const auto high = static_cast<double>(m_points.m_high.m_window);
    const double from_low = window - low;
    return m_points.m_low.m_ms + (m_slope * from_low) + (m_bow * from_low * (high - window));
}

double TimeEstimate::at(int64_t window) const noexcept {
    if (!spans_windows()) { return m_points.m_high.m_ms; }
    const int64_t inside = std::clamp(window, m_points.m_low.m_window, m_points.m_high.m_window);
    return value(static_cast<double>(inside));
}

double TimeEstimate::peak(int64_t from, int64_t to) const noexcept {
    if (!spans_windows()) { return m_points.m_high.m_ms; }
    if (from > to) { std::swap(from, to); }
    from = std::clamp(from, m_points.m_low.m_window, m_points.m_high.m_window);
    to = std::clamp(to, m_points.m_low.m_window, m_points.m_high.m_window);
    double largest = std::max(at(from), at(to));
    if (m_bow > 0.0) {
        // The curve's top: d/dL [slope u + bow u (D - u)] = 0 at u = (slope + bow D) / (2 bow),
        // u the distance from the smallest window, D the range.
        const auto span = static_cast<double>(m_points.m_high.m_window - m_points.m_low.m_window);
        const double top = static_cast<double>(m_points.m_low.m_window) +
                           ((m_slope + (m_bow * span)) / (2.0 * m_bow));
        if (top > static_cast<double>(from) && top < static_cast<double>(to)) {
            largest = std::max(largest, value(top));
        }
    }
    return largest;
}

double TimeEstimate::peak() const noexcept {
    return peak(m_points.m_low.m_window, m_points.m_high.m_window);
}

double TimeEstimate::largest_per_hop(const capi::CallAnchorHops& calls,
                                     int64_t overlap) const noexcept {
    const int64_t first_hop = calls.m_smallest;
    const int64_t step = calls.varies() ? calls.m_step : 0;
    const int64_t last_hop = calls.m_largest;
    if (first_hop < 1) { return 0.0; }
    const auto quotient = [this, overlap](int64_t hop) {
        const int64_t window = hop > std::numeric_limits<int64_t>::max() - overlap
                                   ? std::numeric_limits<int64_t>::max()
                                   : hop + overlap;
        return at(window) / static_cast<double>(hop);
    };
    double largest = quotient(first_hop);
    if (step <= 0 || last_hop <= first_hop) { return largest; }
    const int64_t last_legal = first_hop + ((last_hop - first_hop) / step * step);
    largest = std::max(largest, quotient(last_legal));
    if (!(m_bow > 0.0) || !spans_windows()) { return largest; }
    // In the hop h, with u = h + overlap - low the distance of its window from the smallest:
    // T = low_ms + (slope + bow D) u - bow u^2 = A + B h - bow h^2, so T / h = A / h + B - bow h,
    // concave where A < 0 with its top at h = sqrt(-A / bow), else convex (the ends decide).
    const auto span = static_cast<double>(m_points.m_high.m_window - m_points.m_low.m_window);
    const auto shift = static_cast<double>(overlap - m_points.m_low.m_window);
    const double rise = m_slope + (m_bow * span);
    const double constant = m_points.m_low.m_ms + (rise * shift) - (m_bow * shift * shift);
    if (!(constant < 0.0)) { return largest; }
    const double top = std::sqrt(-constant / m_bow);
    if (!(top > static_cast<double>(first_hop) && top < static_cast<double>(last_legal))) {
        return largest;
    }
    const int64_t below =
        first_hop +
        (static_cast<int64_t>((top - static_cast<double>(first_hop)) / static_cast<double>(step)) *
         step);
    largest = std::max(largest, quotient(below));
    if (below <= last_legal - step) { largest = std::max(largest, quotient(below + step)); }
    return largest;
}

double TimeEstimate::largest_above(const capi::CallAnchorHops& calls,
                                   int64_t overlap,
                                   double per_element) const noexcept {
    const int64_t first_hop = calls.m_smallest;
    const int64_t step = calls.varies() ? calls.m_step : 0;
    if (first_hop < 1) { return std::numeric_limits<double>::lowest(); }
    const auto above = [this, overlap, per_element](int64_t hop) {
        const int64_t window = hop > std::numeric_limits<int64_t>::max() - overlap
                                   ? std::numeric_limits<int64_t>::max()
                                   : hop + overlap;
        return at(window) - (per_element * static_cast<double>(hop));
    };
    double largest = above(first_hop);
    if (step <= 0 || calls.m_largest <= first_hop) { return largest; }
    const int64_t last_legal = first_hop + ((calls.m_largest - first_hop) / step * step);
    largest = std::max(largest, above(last_legal));
    if (!(m_bow > 0.0) || !spans_windows()) { return largest; }
    // In the hop h (largest_per_hop): T = A + B h - bow h^2, so T - p h is concave with its top at
    // h = (B - p) / (2 bow); the two legal hops around it decide between the ends.
    const auto span = static_cast<double>(m_points.m_high.m_window - m_points.m_low.m_window);
    const auto shift = static_cast<double>(overlap - m_points.m_low.m_window);
    const double rise = m_slope + (m_bow * span);
    const double top = (rise - (2.0 * m_bow * shift) - per_element) / (2.0 * m_bow);
    if (!(top > static_cast<double>(first_hop) && top < static_cast<double>(last_legal))) {
        return largest;
    }
    const int64_t below =
        first_hop +
        (static_cast<int64_t>((top - static_cast<double>(first_hop)) / static_cast<double>(step)) *
         step);
    largest = std::max(largest, above(below));
    if (below <= last_legal - step) { largest = std::max(largest, above(below + step)); }
    return largest;
}

TimeEstimate TimeEstimate::covering(const TimeEstimate& first,
                                    const TimeEstimate& second) noexcept {
    const bool first_spans = first.spans_windows();
    const bool second_spans = second.spans_windows();
    if (!first_spans && !second_spans) {
        return flat(std::max(first.m_points.m_high.m_ms, second.m_points.m_high.m_ms));
    }
    if (first_spans && second_spans &&
        (first.m_points.m_low.m_window != second.m_points.m_low.m_window ||
         first.m_points.m_high.m_window != second.m_points.m_high.m_window)) {
        return flat(std::max(first.peak(), second.peak()));
    }
    // The windows of the one that spans them (both, where both do): the larger figure at each end,
    // the line through them, and the larger bow. A flat estimate's figure is its value at both
    // ends and its bow 0. The ends are the measured points themselves, not the line read there:
    // low + slope (high - low) can round an ulp below high, and the covering would not cover.
    const auto end = [](const TimeEstimate& estimate, bool high) {
        if (!estimate.spans_windows()) { return estimate.m_points.m_high.m_ms; }
        return high ? estimate.m_points.m_high.m_ms : estimate.m_points.m_low.m_ms;
    };
    const TimeEstimate& spanning = first_spans ? first : second;
    TimeEstimate covered = spanning;
    MeasuredPoints& points = covered.m_points;
    points.m_low.m_ms = std::max(end(first, false), end(second, false));
    points.m_high.m_ms = std::max(end(first, true), end(second, true));
    points.m_mid.m_ms = std::max(first.at(points.m_mid.m_window), second.at(points.m_mid.m_window));
    covered.m_slope = (points.m_high.m_ms - points.m_low.m_ms) /
                      static_cast<double>(points.m_high.m_window - points.m_low.m_window);
    covered.m_bow = std::max(first.m_bow, second.m_bow);
    // The middle point (the larger estimate there) against the covering line, as through() states
    // it; 0 without a middle.
    covered.m_middle_above_line =
        points.m_mid.m_window != 0
            ? points.m_mid.m_ms - (points.m_low.m_ms +
                                   (covered.m_slope * static_cast<double>(points.m_mid.m_window -
                                                                          points.m_low.m_window)))
            : 0.0;
    return covered;
}

bool TimeEstimate::covers(const TimeEstimate& other) const noexcept {
    // A flat figure: at or below this estimate's least, an end (the bow is never below 0), read
    // from the measured points as covering() takes them.
    if (!other.spans_windows()) {
        const double least = spans_windows() ? std::min(m_points.m_low.m_ms, m_points.m_high.m_ms)
                                             : m_points.m_high.m_ms;
        return other.m_points.m_high.m_ms <= least;
    }
    if (!spans_windows()) { return other.peak() <= m_points.m_high.m_ms; }
    if (other.m_points.m_low.m_window != m_points.m_low.m_window ||
        other.m_points.m_high.m_window != m_points.m_high.m_window) {
        return false;
    }
    return other.m_points.m_low.m_ms <= m_points.m_low.m_ms &&
           other.m_points.m_high.m_ms <= m_points.m_high.m_ms && other.m_bow <= m_bow;
}

TimeEstimate TimeEstimate::scaled(double multiplier, double divisor) const noexcept {
    const auto scale = [multiplier, divisor](double figure) {
        return figure * multiplier / divisor;
    };
    TimeEstimate estimate = *this;
    estimate.m_points.m_low.m_ms = scale(m_points.m_low.m_ms);
    estimate.m_points.m_mid.m_ms = scale(m_points.m_mid.m_ms);
    estimate.m_points.m_high.m_ms = scale(m_points.m_high.m_ms);
    estimate.m_slope = scale(m_slope);
    estimate.m_bow = scale(m_bow);
    estimate.m_middle_above_line = scale(m_middle_above_line);
    return estimate;
}

}  // namespace anira
