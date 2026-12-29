#include "ChunkDeadline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

#include "../capi/handles.h"
#include "../capi/validate.h"
#include "LatencyCalculator.h"

namespace anira {

ChunkDeadline ChunkDeadline::of(const capi::Derived& derived,
                                const capi::HardContract& hard,
                                double lead) {
    // The grid of every latency figure (D28): its two ends and its lattice, the greatest common
    // divisor of its blocks, in units of 1/G anchor hops.
    const LatencyCalculator::BlockGrid grid = LatencyCalculator::block_grid(derived, hard);
    const capi::DerivedSpec* anchor = capi::anchor_spec(derived);
    const int64_t hop = anchor != nullptr ? anchor->m_hop : 1;
    const int64_t step = grid.has_multiples() ? grid.m_quantum : grid.m_last;
    const int64_t lattice_units = LatencyCalculator::greatest_common_divisor(
        LatencyCalculator::greatest_common_divisor(grid.m_first, step),
        grid.m_last);
    const auto elements = [&grid, hop](int64_t units) {
        return static_cast<double>(units) * static_cast<double>(hop) /
               static_cast<double>(grid.m_hop);
    };
    // The lattice in elements, lattice_units * hop / G, reduced: its denominator d is what a
    // position may hold of an element beyond the whole ones, at most 1 - 1/d.
    const int64_t over_hop =
        grid.m_hop / LatencyCalculator::greatest_common_divisor(grid.m_hop, hop);
    const int64_t denominator =
        over_hop / LatencyCalculator::greatest_common_divisor(over_hop, lattice_units);
    return ChunkDeadline(Facts{
        .m_lead = lead,
        .m_smallest_block = elements(grid.m_first),
        .m_largest_block = elements(grid.m_last),
        .m_lattice = elements(lattice_units),
        .m_fraction = denominator > 1 ? 1.0 - (1.0 / static_cast<double>(denominator)) : 0.0,
        .m_driver_ratio = hard.m_driver_ratio > 0.0 ? hard.m_driver_ratio : 0.0,
        .m_host_rate = hard.m_host_rate,
    });
}

double ChunkDeadline::after_call(double waiting, double block) const noexcept {
    const Facts& facts = m_facts;
    if (!(facts.m_host_rate > 0.0)) { return 0.0; }
    const double beta = facts.m_driver_ratio;
    const double smallest = facts.m_smallest_block;
    const double largest = facts.m_largest_block;
    // How far past this call's end the block of the call that needs the window ends at least.
    const double gap = facts.m_lead - waiting;
    double elements = 0.0;
    if (gap <= 0.0) {
        // The forming call needs it itself: its own collection.
        elements = beta * block;
    } else if (block + std::max(gap, smallest) <= largest) {
        // A later call of this call's device period may need it, right after this call returns.
        elements = beta * smallest;
    } else {
        // A later period, which starts no earlier than this call's block has passed, nor earlier
        // than its needing call's end less one period, on the lattice. The ratio is rounded up
        // after a relative tolerance, so that rounding noise above a whole multiple never adds a
        // lattice step (which would make the deadline late).
        double later = 0.0;
        if (gap > largest && facts.m_lattice > 0.0) {
            const double steps = (gap - largest) / facts.m_lattice;
            later = std::ceil(steps - (1e-9 * std::max(1.0, steps))) * facts.m_lattice;
        }
        elements = block + later + (beta * smallest);
    }
    return elements / facts.m_host_rate;
}

double ChunkDeadline::block_of(double carried) const noexcept {
    return std::min(m_facts.m_largest_block,
                    std::max(m_facts.m_smallest_block, carried - m_facts.m_fraction));
}

namespace {

// Seconds as a duration, saturated at a year: a lead of 2^48 elements at a rate of one element a
// second would pass nanoseconds' range.
std::chrono::nanoseconds saturated(double seconds) noexcept {
    constexpr double k_year = 365.0 * 24.0 * 3600.0;
    const double bounded = std::clamp(seconds, 0.0, k_year);
    return std::chrono::nanoseconds(static_cast<int64_t>(bounded * 1e9));
}

}  // namespace

std::chrono::nanoseconds ChunkDeadline::after_call_of_elements(double waiting,
                                                               double carried) const noexcept {
    return saturated(after_call(waiting + m_facts.m_fraction, block_of(carried)));
}

std::chrono::nanoseconds ChunkDeadline::call_share_of_elements(double carried) const noexcept {
    if (!(m_facts.m_host_rate > 0.0)) { return std::chrono::nanoseconds{0}; }
    return saturated(m_facts.m_driver_ratio * block_of(carried) / m_facts.m_host_rate);
}

}  // namespace anira
