#include "ChunkDeadline.h"

#include <anira/abi/export.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>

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
    const int64_t lattice = grid.lattice();
    const auto elements = [&grid, hop](int64_t units) {
        return static_cast<double>(units) * static_cast<double>(hop) /
               static_cast<double>(grid.m_hop);
    };
    // The lattice in elements, lattice * hop / G, reduced (hop / gcd(G, hop) shares no factor with
    // G / gcd(G, hop), and the lattice's own common factor with the latter is taken out).
    const int64_t common_hop = std::gcd(grid.m_hop, hop);
    const int64_t over_hop = grid.m_hop / common_hop;
    const int64_t common_lattice = std::gcd(over_hop, lattice);
    // A numerator past int64 (no contract anira validates reaches it) leaves no lattice, which
    // every reading takes at its widest.
    const int64_t lattice_factor = lattice / common_lattice;
    const int64_t hop_factor = hop / common_hop;
    const int64_t lattice_numerator = hop_factor > 0 && lattice_factor <= INT64_MAX / hop_factor
                                          ? lattice_factor * hop_factor
                                          : 0;
    const int64_t denominator = over_hop / common_lattice;
    return ChunkDeadline(Facts{
        .m_lead = lead,
        .m_smallest_block = elements(grid.m_first),
        .m_largest_block = elements(grid.m_last),
        .m_lattice_numerator = lattice_numerator,
        .m_lattice_denominator = denominator,
        .m_driver_ratio = hard.m_driver_ratio > 0.0 ? hard.m_driver_ratio : 0.0,
        .m_host_rate = hard.m_host_rate,
    });
}

double ChunkDeadline::after_call(double waiting, double block) const noexcept ANIRA_NONBLOCKING {
    // How far past this call's end the block of the call that needs the window ends at least.
    return after_gap(m_facts.m_lead - waiting, block);
}

double ChunkDeadline::after_gap(double gap, double block) const noexcept ANIRA_NONBLOCKING {
    const Facts& facts = m_facts;
    if (!(facts.m_host_rate > 0.0)) { return 0.0; }
    const double beta = facts.m_driver_ratio;
    const double smallest = facts.m_smallest_block;
    const double largest = facts.m_largest_block;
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
        const double lattice = facts.m_lattice_numerator > 0 && facts.m_lattice_denominator > 0
                                   ? static_cast<double>(facts.m_lattice_numerator) /
                                         static_cast<double>(facts.m_lattice_denominator)
                                   : 0.0;
        if (gap > largest && lattice > 0.0) {
            const double steps = (gap - largest) / lattice;
            later = std::ceil(steps - (1e-9 * std::max(1.0, steps))) * lattice;
        }
        elements = block + later + (beta * smallest);
    }
    return elements / facts.m_host_rate;
}

double ChunkDeadline::block_of(double call_block) const noexcept ANIRA_NONBLOCKING {
    return std::min(m_facts.m_largest_block, std::max(m_facts.m_smallest_block, call_block));
}

namespace {

// The least gap past 0: a later call's collection of the forming call's period (beta M where
// b + M <= X), or of the next period, where the rule is constant up to M.
constexpr double k_just_past_zero = std::numeric_limits<double>::min();

// Seconds as a duration from 0 to a year: a lead of 2^48 elements at a rate of one element a
// second would pass nanoseconds' range, and NaN (no figure a validated contract gives) is 0.
std::chrono::nanoseconds saturated(double seconds) noexcept ANIRA_NONBLOCKING {
    constexpr double k_year = 365.0 * 24.0 * 3600.0;
    if (!(seconds > 0.0)) { return std::chrono::nanoseconds{0}; }
    return std::chrono::nanoseconds(static_cast<int64_t>(std::min(seconds, k_year) * 1e9));
}

}  // namespace

std::chrono::nanoseconds ChunkDeadline::after_call_of_elements(const ElementRange& waiting,
                                                               double call_block) const noexcept
    ANIRA_NONBLOCKING {
    const double block = block_of(call_block);
    // The gaps the range allows: the least at its most elements.
    const double least_gap = m_facts.m_lead - waiting.m_most;
    const double most_gap = m_facts.m_lead - waiting.m_least;
    double seconds = after_gap(least_gap, block);
    // The rule falls from the forming call's own collection at g <= 0 to a later call's of its
    // period just past 0, and rises with g from there: where the range holds both, the later
    // call's is the earliest too.
    if (least_gap <= 0.0 && most_gap > 0.0) {
        seconds = std::min(seconds, after_gap(k_just_past_zero, block));
    }
    return saturated(seconds);
}

double ChunkDeadline::floor_shortfall(int64_t elements,
                                      int64_t anchor_elements) const noexcept ANIRA_NONBLOCKING {
    if (elements <= 0 || anchor_elements <= 0) { return 0.0; }
    const double per_element = static_cast<double>(anchor_elements) / static_cast<double>(elements);
    const int64_t lattice_numerator = m_facts.m_lattice_numerator;
    const int64_t lattice_denominator = m_facts.m_lattice_denominator;
    // No lattice: a position may lie anywhere within one element of the stream.
    if (lattice_numerator <= 0 || lattice_denominator <= 0) { return per_element; }
    // q r = (q's numerator * elements) / (q's denominator * anchor_elements), reduced; a product
    // past int64 gives the one element no lattice gives either.
    if (lattice_numerator > INT64_MAX / elements ||
        lattice_denominator > INT64_MAX / anchor_elements) {
        return per_element;
    }
    const int64_t numerator = lattice_numerator * elements;
    const int64_t denominator = lattice_denominator * anchor_elements;
    const int64_t reduced = denominator / std::gcd(numerator, denominator);
    return reduced > 1 ? per_element * (1.0 - (1.0 / static_cast<double>(reduced))) : 0.0;
}

std::chrono::nanoseconds ChunkDeadline::call_share_of_elements(double call_block) const noexcept
    ANIRA_NONBLOCKING {
    if (!(m_facts.m_host_rate > 0.0)) { return std::chrono::nanoseconds{0}; }
    return saturated(m_facts.m_driver_ratio * block_of(call_block) / m_facts.m_host_rate);
}

}  // namespace anira
