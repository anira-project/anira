#include "LatencyCalculator.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "../capi/handles.h"
#include "../capi/validate.h"
#include "Warmup.h"

namespace anira {

namespace {

/// The reference stream's hop: the anchor's samples per inference, as the validator resolved
/// it; 0 for an anchor without a stream.
double anchor_hop(const capi::Derived& derived) noexcept {
    const std::vector<capi::DerivedSpec>& anchor_side =
        derived.m_anchor_is_input ? derived.m_inputs : derived.m_outputs;
    return derived.m_anchor_index < anchor_side.size()
               ? static_cast<double>(anchor_side[derived.m_anchor_index].m_hop)
               : 0.0;
}

/// The largest hop of the streams, the stream whose samples are the finest grid of time (every
/// stream covers one inference's time per hop): the grid a range's smaller blocks lie on, as the
/// worker's latency counts them (smaller_buffers_worst_case); 0 without a stream.
double finest_hop(const capi::Derived& derived) noexcept {
    double hop = 0.0;
    for (const capi::DerivedSpec& spec : derived.m_inputs) {
        hop = std::max(hop, static_cast<double>(spec.m_hop));
    }
    for (const capi::DerivedSpec& spec : derived.m_outputs) {
        hop = std::max(hop, static_cast<double>(spec.m_hop));
    }
    return hop;
}

// Absolute tolerance for the ceilings of times measured in host blocks or hops. The
// inputs are float milliseconds and sample rates, so anything closer to an integer than
// this is that integer; it also keeps a value that is exactly one host block from being
// rounded up to two by the last bit of a division.
constexpr double k_ceil_epsilon = 1e-6;

// Hard stop for the batch search of a configuration at the very edge of feasibility
// (kappa just below n), where the bound closes slowly. Far above any real config.
constexpr int64_t k_max_batches = int64_t{1} << 16;

int64_t ceil_div(int64_t numerator, int64_t denominator) {
    return (numerator + denominator - 1) / denominator;
}

int64_t ceil_with_epsilon(double value) {
    return static_cast<int64_t>(std::ceil(value - k_ceil_epsilon));
}

// The most units per hop a declared quantum's grid may take (LatencyCalculator::block_grid), 2^31
// included: the figures the worst case forms over it (a block times its batch delay, the latency
// numerator times an output's hop) stay far inside int64.
constexpr int64_t k_max_grid_hop = int64_t{1} << 31;

/// `grid` on the least common denominator of the blocks it holds: where one multiple of the quantum
/// or none lies between the ends, the quantum becomes that multiple or the largest block (the same
/// blocks: the next multiple of a lone one is at least twice it, past the largest block), and
/// every figure is divided by the greatest common divisor of the units per hop and the blocks. Sums
/// of the blocks then reach every position one unit apart within a hop, so the adaptation (G - 1)
/// / G is exact. With two multiples or more the divisor is 1 already: the quantum's denominator is
/// one of two consecutive multiples'.
LatencyCalculator::BlockGrid exact_units(LatencyCalculator::BlockGrid grid) {
    if (const int64_t first = grid.first_multiple(), last = grid.last_multiple(); first > last) {
        grid.m_quantum = grid.m_last;
    } else if (first == last) {
        grid.m_quantum = first;
    }
    const auto gcd = [](int64_t a, int64_t b) {
        return LatencyCalculator::greatest_common_divisor(a, b);
    };
    const int64_t common = gcd(gcd(gcd(grid.m_hop, grid.m_first), grid.m_last), grid.m_quantum);
    grid.m_first /= common;
    grid.m_quantum /= common;
    grid.m_last /= common;
    grid.m_hop /= common;
    return grid;
}

/// The hops a call of `block` samples completes at most (hop `hop`): its samples on top of a
/// leftover of at most hop - 1, ceil(block / hop).
int64_t hops_of_call(double block, double hop) {
    return static_cast<int64_t>(std::ceil(block / hop - k_ceil_epsilon));
}

// The blocks whose figures the walks over a range evaluated in the process, largest_share()'s and
// hybrid's (LatencyCalculator::walk_visits), a test seam that counts only in a build with tests
// (ANIRA_TEST_SEAMS). Of static storage duration and defined here, as CompletionWord's poll count
// is.
std::atomic<uint64_t> s_walk_visits{0};

/// Counts one block whose figures a walk over a range evaluates, in a build with tests.
void count_walk_visit() noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_walk_visits.fetch_add(1, std::memory_order::relaxed);
#endif
}

/// The largest share of a progression's blocks and the block that has it.
struct LargestShare {
    double m_share = 0.0;
    int64_t m_block = 0;
};

/// The largest share (ceil(b / edge) * per_stretch + per_call) * hop / b over the blocks b = first
/// + k * step up to `last` (`last` on the progression), every figure in units of 1 / hop hops of
/// the reference stream: with `edge` = hop, a weight of 1 per stretch and nothing per call the
/// inline load's ceil(b) / b per hop; with `edge` = k * hop, the inference time kappa per stretch
/// and the pickup kappa_mu per call hybrid's driver share, its ceil(ceil(b) / k) inferences and one
/// pickup over the block (ceil(ceil(x) / k) = ceil(x / k)). On each stretch of blocks between two
/// multiples of `edge` the share falls as the block grows, so only the first block of a stretch can
/// be the largest: `first`, then the first block past each multiple of `edge`. That block lies at
/// least r past its multiple, r the smallest positive distance the progression keeps from the
/// multiples of `edge` (first mod gcd(step, edge), or the gcd), so every stretch after the c-th has
/// a share of at most ((c + 1) per_stretch + per_call) hop / (c edge + r), which falls as c grows;
/// the walk stops once the largest share found, or `known` (a share found elsewhere, the range's
/// ends), reaches that bound, which is no later than one period of the distances: about min(step,
/// edge) / gcd(step, edge) visited blocks, never more than the range has stretches. At a weight of
/// 1 and nothing per call every share is a quotient of exact integers.
LargestShare largest_share(int64_t first,
                           int64_t step,
                           int64_t last,
                           int64_t hop,
                           int64_t edge,
                           double known,
                           double per_stretch,
                           double per_call) {
    // The term every block carries once, whatever its stretches: the per-call weight over a hop.
    const double call_term = per_call * static_cast<double>(hop);
    const auto share_of = [hop, edge, per_stretch, call_term](int64_t block) {
        count_walk_visit();
        return ((static_cast<double>(ceil_div(block, edge) * hop) * per_stretch) + call_term) /
               static_cast<double>(block);
    };
    LargestShare found{.m_share = share_of(first), .m_block = first};
    const int64_t common =
        std::max<int64_t>(LatencyCalculator::greatest_common_divisor(step, edge), 1);
    const int64_t nearest = first % common != 0 ? first % common : common;
    // The stretch of the block visited last, counted in multiples of `edge`.
    int64_t stretch = ceil_div(first, edge);
    while (stretch * edge < last) {
        const double bound =
            ((static_cast<double>((stretch + 1) * hop) * per_stretch) + call_term) /
            static_cast<double>((stretch * edge) + nearest);
        if (std::max(found.m_share, known) >= bound) { break; }
        const int64_t block = first + ((((stretch * edge) - first) / step + 1) * step);
        if (const double share = share_of(block); share > found.m_share) {
            found = {.m_share = share, .m_block = block};
        }
        stretch = ceil_div(block, edge);
    }
    return found;
}

/// The largest share of a call's period the driver thread's figure takes over the blocks of a
/// hybrid contract, (ceil(c / k) kappa + kappa_mu) / b: `c` the hops a call of the block completes
/// at most, `b` the block in hops of the reference stream, `kappa` the inference time and `pickup`
/// (kappa_mu) an idle inference thread's pickup, both in hop periods, k `parallel`. A range's
/// blocks are those the inline load and the worker's latency count: its two ends as the blocks
/// they are, and between them every multiple of the declared quantum (LatencyCalculator::
/// block_grid) or, without one, every whole sample of the finest stream (the largest hop
/// `finest`, 1 / finest hops). The share falls as the block grows at a fixed ceil(c / k), so of the
/// blocks between the ends only the one largest_share() finds can decide, over stretches of k hops
/// with kappa per stretch and kappa_mu per call. In integers of the grid (a rationalised double
/// would lose the step once c * finest nears 1e6). A fixed contract is its one block. What hybrid
/// execution's two figures read (LatencyCalculator::hybrid_driver_share, LatencyCalculator::
/// hybrid_delay).
double largest_hybrid_share(const capi::Derived& derived,
                            const capi::HardContract& hard,
                            double hop,
                            double finest,
                            int64_t parallel,
                            double kappa,
                            double pickup) {
    double largest = 0.0;
    // Every block whose share is evaluated counts as a visit of the walk (walk_visits).
    const auto visit = [&](int64_t chunks, double block_hops) {
        count_walk_visit();
        const auto batches = static_cast<double>(ceil_div(chunks, parallel));
        largest = std::max(largest, ((batches * kappa) + pickup) / block_hops);
    };
    if (const std::optional<LatencyCalculator::BlockGrid> grid =
            LatencyCalculator::block_grid(derived, hard)) {
        const auto per_hop = static_cast<double>(grid->m_hop);
        const auto visit_units = [&](int64_t block) {
            visit(ceil_div(block, grid->m_hop), static_cast<double>(block) / per_hop);
        };
        visit_units(grid->m_first);
        visit_units(grid->m_last);
        if (grid->has_multiples()) {
            visit_units(largest_share(grid->first_multiple(),
                                      grid->m_quantum,
                                      grid->last_multiple(),
                                      grid->m_hop,
                                      parallel * grid->m_hop,
                                      0.0,
                                      kappa,
                                      pickup)
                            .m_block);
        }
        return largest;
    }
    if (hard.m_host_block_quantum > 0.0 && hard.m_host_block_min > 0.0 &&
        hard.m_host_block_min < hard.m_host_block_max) {
        // A declared quantum over ends block_grid reads as one block (a relative 1e-6 apart): the
        // fixed contract's block, as the worker's latency takes it.
        const LatencyCalculator::Rational one =
            LatencyCalculator::rationalize(hard.m_host_block_max / hop);
        if (one.m_numerator > 0) {
            visit(ceil_div(one.m_numerator, one.m_denominator),
                  static_cast<double>(one.m_numerator) / static_cast<double>(one.m_denominator));
        }
        return largest;
    }
    const double block_max = hard.m_host_block_max;
    const double block_min = hard.m_host_block_min > 0.0 && hard.m_host_block_min < block_max
                                 ? hard.m_host_block_min
                                 : block_max;
    const auto visit_end = [&](double block) {
        const int64_t chunks = hops_of_call(block, hop);
        if (chunks > 0) { visit(chunks, block / hop); }
    };
    visit_end(block_min);
    visit_end(block_max);
    // The grid's blocks j / grid hops, from the first at or above the smallest block to the last
    // at or below the largest.
    const auto grid = std::max<int64_t>(std::llround(std::max(finest, hop)), 1);
    const auto per_hop = static_cast<double>(grid);
    const auto first = std::max<int64_t>(
        static_cast<int64_t>(std::ceil((block_min / hop * per_hop) - (k_ceil_epsilon * per_hop))),
        1);
    const auto last =
        static_cast<int64_t>(std::floor((block_max / hop * per_hop) + (k_ceil_epsilon * per_hop)));
    if (first > last) { return largest; }
    const int64_t block =
        largest_share(first, 1, last, grid, parallel * grid, 0.0, kappa, pickup).m_block;
    visit(ceil_div(block, grid), static_cast<double>(block) / per_hop);
    return largest;
}

}  // namespace

int64_t LatencyCalculator::greatest_common_divisor(int64_t a, int64_t b) {
    while (b != 0) {
        int64_t const t = b;
        b = a % b;
        a = t;
    }
    return a;
}

int64_t LatencyCalculator::least_common_multiple(int64_t a, int64_t b) {
    if (a == 0 || b == 0) { return 0; }
    return a / greatest_common_divisor(a, b) * b;
}

int64_t LatencyCalculator::buffer_adaptation(int64_t host_block_size, int64_t stream_size) {
    return stream_size - greatest_common_divisor(host_block_size, stream_size);
}

int64_t LatencyCalculator::buffer_adaptation_flexible(int64_t stream_size) {
    return std::max<int64_t>(stream_size - 1, 0);
}

LatencyCalculator::Rational LatencyCalculator::rationalize(double value, int64_t max_denominator) {
    if (!(value > 0.0) || !std::isfinite(value)) {
        return Rational{.m_numerator = 0, .m_denominator = 1};
    }
    // Continued-fraction convergents h/k; every convergent is in lowest terms.
    double const tolerance = value * 1e-6;
    int64_t h_prev = 1;
    int64_t k_prev = 0;
    auto h = static_cast<int64_t>(std::floor(value));
    int64_t k = 1;
    double fraction = value - std::floor(value);
    while (std::abs(value - static_cast<double>(h) / static_cast<double>(k)) > tolerance) {
        if (fraction < 1e-12) { break; }
        double const inverse = 1.0 / fraction;
        auto const a = static_cast<int64_t>(std::floor(inverse));
        fraction = inverse - std::floor(inverse);
        int64_t const h_next = a * h + h_prev;
        int64_t const k_next = a * k + k_prev;
        if (k_next > max_denominator) { break; }
        h_prev = h;
        k_prev = k;
        h = h_next;
        k = k_next;
    }
    return Rational{.m_numerator = h, .m_denominator = k};
}

std::vector<unsigned int> LatencyCalculator::sync_latencies(
    const std::vector<unsigned int>& latencies,
    const std::vector<size_t>& output_sizes) {
    // Only streamed outputs have anything to align: a non-streamed one (a Static value, the
    // output half of a State pair) never reaches a stream and reports 0. The delays every
    // streamed output can share are the multiples of 1/g hops, g the gcd of their hops: k/g
    // hops are P_i k / g whole samples of every output i, and by Bezout no other fraction of a
    // hop is. The least such delay at or above every L_i is k = max_i ceil(g L_i / P_i). With a
    // single streamed output g = P and k = L: it keeps its figure.
    int64_t grid = 0;  // g, the delays run on a grid of 1/g hops
    for (size_t const output_size : output_sizes) {
        if (output_size > 0) {
            grid = greatest_common_divisor(grid, static_cast<int64_t>(output_size));
        }
    }
    if (grid == 0) { return std::vector<unsigned int>(output_sizes.size(), 0U); }  // no stream
    int64_t steps = 0;  // k, the common delay in 1/g hops
    for (size_t i = 0; i < latencies.size(); ++i) {
        if (output_sizes[i] > 0) {
            steps = std::max(steps,
                             ceil_div(grid * static_cast<int64_t>(latencies[i]),
                                      static_cast<int64_t>(output_sizes[i])));
        }
    }
    std::vector<unsigned int> result;
    result.reserve(output_sizes.size());
    for (size_t const output_size : output_sizes) {
        result.push_back(output_size > 0 ? static_cast<unsigned int>(
                                               static_cast<int64_t>(output_size) / grid * steps)
                                         : 0U);
    }
    return result;
}

int64_t LatencyCalculator::batch_delay(double host_blocks, double beta) {
    double const remaining = host_blocks - beta;
    if (remaining <= k_ceil_epsilon) { return 0; }
    return ceil_with_epsilon(remaining);
}

int64_t LatencyCalculator::burst_batches(const Timing& timing) {
    // One host block triggers at most ceil(rho) inferences, processed n at a time.
    return std::max<int64_t>(ceil_div(ceil_div(timing.m_p, timing.m_q), timing.m_n), 1);
}

int64_t LatencyCalculator::inference_latency_numerator(const Timing& timing) {
    // tau: inference time in host blocks. p * (m+1) * tau == (m+1) * kappa * q. The pickup
    // tau_mu delays every batch's end once (Timing::batch_end).
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int64_t m = 0; m < k_max_batches; ++m) {
        int64_t const d = batch_delay(timing.batch_end(m), timing.m_beta);
        best = std::max(best, timing.m_p * d - m * timing.m_n * timing.m_q);
        if (timing.m_batch_cap > 0) {
            if (m + 1 >= timing.m_batch_cap) { break; }
            continue;
        }
        // Every later batch m' >= m + 1 satisfies rho d_m' - m' n <= rho max(0, (m'+1) tau +
        // tau_mu - beta + 1) - m' n, a bound that decreases in m' while kappa < n.
        auto const next = static_cast<double>(m + 1);
        double const bound = static_cast<double>(timing.m_p) *
                                 std::max(0.0, timing.batch_end(m + 1) - timing.m_beta + 1.0) -
                             next * static_cast<double>(timing.m_n * timing.m_q);
        if (bound <= static_cast<double>(best)) { break; }
    }
    return best;
}

int64_t LatencyCalculator::num_structs(const Timing& timing) {
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int64_t m = 0; m < k_max_batches; ++m) {
        int64_t const d = batch_delay(timing.batch_end(m), timing.m_beta);
        best = std::max(best, ceil_div((d + 1) * timing.m_p, timing.m_q) - m * timing.m_n);
        if (timing.m_batch_cap > 0) {
            if (m + 1 >= timing.m_batch_cap) { break; }
            continue;
        }
        // (d_m' + 1) rho <= rho max(1, (m'+1) tau + tau_mu - beta + 2) for every later batch.
        auto const next = static_cast<double>(m + 1);
        double const rho = static_cast<double>(timing.m_p) / static_cast<double>(timing.m_q);
        double const bound =
            std::ceil(rho * std::max(1.0, timing.batch_end(m + 1) - timing.m_beta + 2.0) -
                      k_ceil_epsilon) -
            next * static_cast<double>(timing.m_n);
        if (bound <= static_cast<double>(best)) { break; }
    }
    return best;
}

void LatencyCalculator::smaller_buffers_worst_case(int64_t first_block,
                                                   int64_t block_step,
                                                   int64_t max_block,
                                                   int64_t grid_hop,
                                                   double kappa,
                                                   double pickup,
                                                   double beta,
                                                   int64_t n,
                                                   int64_t batch_cap,
                                                   int64_t& latency_numerator,
                                                   int64_t& structs) {
    // Block j of the grid is rho' = j / H hops and takes (m+1) kappa H / j host blocks per
    // batch, its end delayed by the pickup's kappa_mu H / j once: ((m+1) kappa + kappa_mu) H / j
    // host blocks from the submission. Values are kept as numerators over H (latency) and as
    // counts (structs).
    auto const grid = static_cast<double>(grid_hop);
    auto const max_block_d = static_cast<double>(max_block);
    // The largest block of the progression at or below `limit`; below first_block where none is.
    auto const at_or_below = [&](int64_t limit) {
        return limit < first_block
                   ? first_block - 1
                   : first_block + ((limit - first_block) / block_step * block_step);
    };

    latency_numerator = std::numeric_limits<int64_t>::min();
    structs = std::numeric_limits<int64_t>::min();

    auto evaluate = [&](int64_t m, int64_t j) -> int64_t {
        double const blocks =
            ((static_cast<double>(m + 1) * kappa) + pickup) * grid / static_cast<double>(j);
        int64_t const d = batch_delay(blocks, beta);
        latency_numerator = std::max(latency_numerator, j * d - m * n * grid_hop);
        structs = std::max(structs, ceil_div((d + 1) * j, grid_hop) - m * n);
        return d;
    };

    for (int64_t m = 0; m < k_max_batches; ++m) {
        // ((m+1) kappa + kappa_mu) H
        double const work = ((static_cast<double>(m + 1) * kappa) + pickup) * grid;
        int64_t j = max_block;
        while (j >= first_block) {
            // The top of the current piece, plus its neighbour so that a last-bit rounding
            // error in the breakpoint below can never skip the true maximum.
            int64_t const c = evaluate(m, j);
            if (j - block_step >= first_block) { evaluate(m, j - block_step); }
            // The next piece has ceiling >= c + 1; its last grid point is the largest j
            // with work / j - beta > c, i.e. j < work / (c + beta).
            int64_t next = j - block_step;
            double const edge = static_cast<double>(c) + beta;
            if (edge > 0.0) {
                next = std::min(next, at_or_below(ceil_with_epsilon(work / edge) - 1));
            }
            if (next < first_block) { break; }
            // Bound for every remaining piece: j d < work d / (d - 1 + beta), which is
            // non-increasing in d for beta <= 1 and below work otherwise.
            double const ratio =
                beta <= 1.0 ? (static_cast<double>(c) + 1.0) / (static_cast<double>(c) + beta)
                            : 1.0;
            double const latency_bound = work * ratio - static_cast<double>(m * n * grid_hop);
            double const structs_bound =
                std::ceil((work * ratio + static_cast<double>(next)) / grid - k_ceil_epsilon) -
                static_cast<double>(m * n);
            if (latency_bound <= static_cast<double>(latency_numerator) &&
                structs_bound <= static_cast<double>(structs)) {
                break;
            }
            j = next;
        }
        if (batch_cap > 0) {
            if (m + 1 >= batch_cap) { break; }
            continue;
        }
        // Bound over every block for the later batches: j d <= work' + j (1 - beta).
        auto const next_m = static_cast<double>(m + 1);
        double const next_work = (((next_m + 1.0) * kappa) + pickup) * grid;
        double const spread = max_block_d * std::max(1.0 - beta, 0.0);
        double const latency_bound =
            next_work + spread - next_m * static_cast<double>(n * grid_hop);
        double const structs_bound =
            std::ceil((next_work + spread + max_block_d) / grid - k_ceil_epsilon) -
            next_m * static_cast<double>(n);
        if (latency_bound <= static_cast<double>(latency_numerator) &&
            structs_bound <= static_cast<double>(structs)) {
            break;
        }
    }
}

LatencyCalculator::LatencyCalculator(const capi::Derived& derived,
                                     const capi::HardContract& hard,
                                     uint32_t num_instances,
                                     double budget_ms,
                                     double pickup_ms)
    : m_allow_smaller_buffers(hard.m_host_block_min < hard.m_host_block_max) {
    // The hop of every tensor: its samples per inference, 0 for a tensor without a stream.
    m_input_sizes.reserve(derived.m_inputs.size());
    for (const capi::DerivedSpec& spec : derived.m_inputs) {
        m_input_sizes.push_back(static_cast<size_t>(spec.m_hop));
    }
    m_output_sizes.reserve(derived.m_outputs.size());
    for (const capi::DerivedSpec& spec : derived.m_outputs) {
        m_output_sizes.push_back(static_cast<size_t>(spec.m_hop));
    }
    // The reference stream: the model config's anchor, as the validator resolved it.
    auto const reference_size = anchor_hop(derived);
    if (!(reference_size > 0.0)) {
        throw std::invalid_argument(
            "LatencyCalculator: the anchor has no stream; the reference stream needs a "
            "Streamed tensor.");
    }
    if (!(hard.m_host_block_max > 0.0) || !(hard.m_host_rate > 0.0)) {
        throw std::invalid_argument(
            "contract: host_block_max and host_rate must be positive to calculate a latency.");
    }

    // History a receptive-field model peeks at: the input tensor beyond one hop.
    m_input_history.reserve(m_input_sizes.size());
    for (size_t i = 0; i < m_input_sizes.size(); ++i) {
        const capi::DerivedSpec& spec = derived.m_inputs[i];
        size_t elements = 1;
        for (const int64_t extent : spec.m_dims) {
            elements *= extent > 0 ? static_cast<size_t>(extent) : 0U;
        }
        size_t const per_channel =
            elements / std::max<size_t>(static_cast<size_t>(spec.m_channels), 1);
        m_input_history.push_back(per_channel > m_input_sizes[i] ? per_channel - m_input_sizes[i]
                                                                 : 0);
    }

    for (size_t const size : m_input_sizes) {
        m_max_hop = std::max(m_max_hop, static_cast<int64_t>(size));
    }
    for (size_t const size : m_output_sizes) {
        m_max_hop = std::max(m_max_hop, static_cast<int64_t>(size));
    }

    m_rho = rationalize(hard.m_host_block_max / reference_size);
    if (m_rho.m_numerator <= 0) {
        throw std::invalid_argument("contract: host_block_max is too small to represent.");
    }
    m_kappa = hop_periods(derived, hard, budget_ms);
    // The pickup delays a job's start, not its inference: it enters every batch's delay once and
    // leaves kappa, and with it the feasibility below, as the budget alone makes them.
    const double pickup = hop_periods(derived, hard, pickup_ms);
    // The resolved driver ratio of the handler's snapshot; a contract no prepare resolved (a
    // scheduler test's) may still say ANIRA_DRIVER_RATIO_AUTO, worker's 0.
    m_beta = std::max(hard.m_driver_ratio, 0.0);
    m_n = std::max<int64_t>(num_instances, 1);
    // An infeasible configuration is sized for one host block's burst below; the handler's
    // prepare says so (the session's record and the plans' real-time verdicts).
    m_feasible = m_kappa < static_cast<double>(m_n);

    Timing const timing{.m_p = m_rho.m_numerator,
                        .m_q = m_rho.m_denominator,
                        .m_kappa = m_kappa,
                        .m_pickup = pickup,
                        .m_beta = m_beta,
                        .m_n = m_n,
                        .m_batch_cap = 0};
    Timing capped = timing;
    if (!m_feasible) { capped.m_batch_cap = burst_batches(timing); }

    m_latency_numerator = (m_rho.m_denominator - 1) + inference_latency_numerator(capped);
    int64_t const fixed_structs = num_structs(capped);
    m_num_structs = static_cast<size_t>(std::max<int64_t>(fixed_structs, 1));

    // The blocks a range counts, in units of 1/G hops: a declared quantum's (block_grid), or
    // without one every whole sample of the finest stream from one up to floor(rho H), the
    // progression M = S = 1 on G = H. Ends a declared quantum rationalises to one block are the
    // fixed contract's.
    std::optional<BlockGrid> grid;
    if (m_allow_smaller_buffers) {
        if (hard.m_host_block_quantum > 0.0) {
            grid = block_grid(derived, hard);
        } else if (int64_t const max_block = m_rho.m_numerator * m_max_hop / m_rho.m_denominator;
                   max_block >= 1) {
            grid = BlockGrid{.m_first = 1, .m_quantum = 1, .m_last = max_block, .m_hop = m_max_hop};
        }
        m_allow_smaller_buffers = grid.has_value();  // else no smaller block exists
    }
    if (grid) {
        // Sums of the grid's blocks reach every position 1/G apart within a hop (G is their least
        // common denominator), so the adaptation is (G - 1)/G. An infeasible configuration is
        // capped at the batches of the largest block's burst.
        int64_t const cap =
            m_feasible ? 0
                       : std::max<int64_t>(ceil_div(ceil_div(grid->m_last, grid->m_hop), m_n), 1);
        int64_t grid_latency = std::numeric_limits<int64_t>::min();
        int64_t grid_structs = std::numeric_limits<int64_t>::min();
        // The worst case over the progression from `first` by the quantum up to `last`.
        const auto worst_over = [&](int64_t first, int64_t last) {
            int64_t latency = 0;
            int64_t structs = 0;
            smaller_buffers_worst_case(first,
                                       grid->m_quantum,
                                       last,
                                       grid->m_hop,
                                       m_kappa,
                                       pickup,
                                       m_beta,
                                       m_n,
                                       cap,
                                       latency,
                                       structs);
            grid_latency = std::max(grid_latency, latency);
            grid_structs = std::max(grid_structs, structs);
        };
        // The two ends, each the block it is, and the multiples between them.
        worst_over(grid->m_first, grid->m_first);
        worst_over(grid->m_last, grid->m_last);
        if (grid->has_multiples()) { worst_over(grid->first_multiple(), grid->last_multiple()); }
        m_grid_hop = grid->m_hop;
        m_smaller_numerator = (grid->m_hop - 1) + grid_latency;
        m_num_structs = static_cast<size_t>(
            std::max<int64_t>(static_cast<int64_t>(m_num_structs), grid_structs));
    }

    // Send rings: one host block plus the largest leftover the adaptation can leave.
    m_send_buffer_sizes.reserve(m_input_sizes.size());
    for (size_t i = 0; i < m_input_sizes.size(); ++i) {
        auto const hop = static_cast<int64_t>(m_input_sizes[i]);
        if (hop == 0) {
            m_send_buffer_sizes.push_back(0);
            continue;
        }
        int64_t const block_numerator = m_rho.m_numerator * hop;
        bool const integer_block = block_numerator % m_rho.m_denominator == 0;
        int64_t const block = ceil_div(block_numerator, m_rho.m_denominator);
        int64_t const leftover = (integer_block && !m_allow_smaller_buffers)
                                     ? buffer_adaptation(block, hop)
                                     : buffer_adaptation_flexible(hop);
        m_send_buffer_sizes.push_back(
            static_cast<size_t>(block + leftover + static_cast<int64_t>(m_input_history[i])));
    }
}

double LatencyCalculator::get_latency_hops() const {
    return static_cast<double>(m_latency_numerator) / static_cast<double>(m_rho.m_denominator);
}

double LatencyCalculator::get_latency_hops_smaller_buffers() const {
    double const fixed = get_latency_hops();
    if (!m_allow_smaller_buffers) { return fixed; }
    return std::max(fixed,
                    static_cast<double>(m_smaller_numerator) / static_cast<double>(m_grid_hop));
}

std::vector<float> LatencyCalculator::get_output_latencies() const {
    double const hops = get_latency_hops_smaller_buffers();
    std::vector<float> result;
    result.reserve(m_output_sizes.size());
    for (size_t const output_size : m_output_sizes) {
        result.push_back(
            output_size > 0 ? static_cast<float>(static_cast<double>(output_size) * hops) : 0.f);
    }
    return result;
}

std::vector<unsigned int> LatencyCalculator::get_synced_output_latencies() const {
    // floor(P_i Lambda) in exact integer arithmetic, for the fixed block and for the grid,
    // each synchronized across the outputs; the larger of the two per output.
    auto per_output = [&](int64_t numerator, int64_t denominator) {
        std::vector<unsigned int> latencies;
        latencies.reserve(m_output_sizes.size());
        for (size_t const output_size : m_output_sizes) {
            latencies.push_back(output_size > 0
                                    ? static_cast<unsigned int>(static_cast<int64_t>(output_size) *
                                                                numerator / denominator)
                                    : 0U);
        }
        return sync_latencies(latencies, m_output_sizes);
    };
    std::vector<unsigned int> result = per_output(m_latency_numerator, m_rho.m_denominator);
    if (m_allow_smaller_buffers) {
        std::vector<unsigned int> const grid = per_output(m_smaller_numerator, m_grid_hop);
        for (size_t i = 0; i < result.size(); ++i) { result[i] = std::max(result[i], grid[i]); }
    }
    return result;
}

size_t LatencyCalculator::get_num_structs() const {
    return m_num_structs;
}

std::vector<size_t> LatencyCalculator::get_send_buffer_sizes() const {
    return m_send_buffer_sizes;
}

double LatencyCalculator::hop_periods(const capi::Derived& derived,
                                      const capi::HardContract& hard,
                                      double time_ms) noexcept {
    const double hop = anchor_hop(derived);
    if (!(hop > 0.0)) { return 0.0; }
    return time_ms * hard.m_host_rate / (1000.0 * hop);
}

double LatencyCalculator::pass_sizing_ms(const capi::HardContract& hard) {
    const double clock_step_ms = static_cast<double>(clock_step_ns()) / 1e6;
    if (!(hard.m_host_rate > 0.0)) { return clock_step_ms; }
    const double instant_ms = k_ceil_epsilon * 1000.0 * hard.m_host_block_max / hard.m_host_rate;
    return std::max(clock_step_ms, 2.0 * instant_ms);
}

std::optional<LatencyCalculator::BlockGrid> LatencyCalculator::block_grid(
    const capi::Derived& derived,
    const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_quantum > 0.0) || !(hard.m_host_block_min > 0.0) ||
        !(hard.m_host_block_min < hard.m_host_block_max)) {
        return std::nullopt;
    }
    // The three in hops, each the rational the latency recovers from a block (rationalize), on
    // their least common denominator, at most k_max_grid_hop. Two ends a relative 1e-6 apart are
    // one block: the fixed contract's, whatever the quantum.
    const Rational first = rationalize(hard.m_host_block_min / hop);
    const Rational last = rationalize(hard.m_host_block_max / hop);
    if (first.m_numerator > 0 && first.m_numerator == last.m_numerator &&
        first.m_denominator == last.m_denominator) {
        return std::nullopt;
    }
    const Rational quantum = rationalize(hard.m_host_block_quantum / hop);
    if (first.m_numerator <= 0 || quantum.m_numerator <= 0 || last.m_numerator <= 0) {
        throw std::invalid_argument(
            "contract: host_block_min, host_block_quantum or host_block_max is too small to "
            "represent.");
    }
    int64_t units = 1;
    for (const int64_t denominator :
         {first.m_denominator, quantum.m_denominator, last.m_denominator}) {
        // A rational's denominator is at least 1, and so is `units`.
        const int64_t common = std::max<int64_t>(greatest_common_divisor(units, denominator), 1);
        const int64_t factor = denominator / common;
        if (factor > k_max_grid_hop / std::max<int64_t>(units, 1)) {
            throw std::invalid_argument(
                "contract: host_block_min, host_block_quantum and host_block_max share no grid of "
                "at most 2^31 steps per hop; declare blocks and a quantum of smaller "
                "denominators.");
        }
        units *= factor;
    }
    const auto in_units = [units](const Rational& value) {
        return value.m_numerator * (units / value.m_denominator);
    };
    const BlockGrid grid{.m_first = in_units(first),
                         .m_quantum = in_units(quantum),
                         .m_last = in_units(last),
                         .m_hop = units};
    // Ends that rationalise out of order are one block as well.
    if (grid.m_last <= grid.m_first) { return std::nullopt; }
    return exact_units(grid);
}

double LatencyCalculator::inline_load_factor(const capi::Derived& derived,
                                             const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 1.0; }
    // A declared quantum names the range's blocks.
    if (const std::optional<BlockGrid> grid = block_grid(derived, hard)) {
        return inline_load_factor(*grid);
    }
    // A range from host_block_min; a fixed block (or an unset minimum) is its largest block alone.
    const double block_min =
        hard.m_host_block_min > 0.0 && hard.m_host_block_min < hard.m_host_block_max
            ? hard.m_host_block_min
            : hard.m_host_block_max;
    // Without a quantum the blocks of a range are whole samples of the finest stream, as the
    // worker's latency counts them; the reference stream's own where every stream has the anchor's
    // hop.
    return inline_load_factor(hop,
                              block_min,
                              hard.m_host_block_max,
                              std::max(finest_hop(derived), hop));
}

double LatencyCalculator::inline_load_factor(const BlockGrid& grid) {
    // The two ends count as the blocks they are; the walk over the multiples between them finds
    // the rest.
    const int64_t hop = grid.m_hop;
    const auto share_of = [hop](int64_t block) {
        count_walk_visit();
        return static_cast<double>(ceil_div(block, hop) * hop) / static_cast<double>(block);
    };
    const double ends = std::max(share_of(grid.m_first), share_of(grid.m_last));
    if (!grid.has_multiples()) { return ends; }
    return std::max(ends,
                    largest_share(grid.first_multiple(),
                                  grid.m_quantum,
                                  grid.last_multiple(),
                                  hop,
                                  hop,
                                  ends,
                                  /*per_stretch=*/1.0,
                                  /*per_call=*/0.0)
                        .m_share);
}

double LatencyCalculator::inline_load_factor(double hop,
                                             double block_min,
                                             double block_max,
                                             double finest_hop) {
    if (!(hop >= 1.0) || !(block_min > 0.0)) { return 1.0; }
    block_max = std::max(block_max, block_min);
    // The share of one block: the hops it completes over the block in hops, ceil(rho) / rho, in
    // exact integers over the rational the block in hops is (a fractional block included).
    const auto share_of = [](const Rational& rho) {
        if (rho.m_numerator <= 0) { return 1.0; }
        return static_cast<double>(ceil_div(rho.m_numerator, rho.m_denominator) *
                                   rho.m_denominator) /
               static_cast<double>(rho.m_numerator);
    };
    // The two ends count as the blocks they are, a fractional one included.
    const Rational rho_min = rationalize(block_min / hop);
    const Rational rho_max = rationalize(block_max / hop);
    double factor = share_of(rho_min);
    // The hops the smallest block completes: every block of the range up to c hops completes as
    // many, and its share falls as it grows.
    const int64_t hops_min = ceil_div(rho_min.m_numerator, rho_min.m_denominator);
    if (rho_max.m_numerator <= hops_min * rho_max.m_denominator) { return factor; }
    // Past that edge: the largest block, and the first block of the grid, c hops and one sample of
    // the finest stream (hop H), c + 1/H hops, whose share (c + 1) H / (c H + 1) is computed in
    // integers (a rationalised double would lose the 1/H step once c H nears 1e6). It lies in the
    // range when c + 1/H is at most the largest block; every later block of the grid has a smaller
    // share, from one stretch of blocks that complete as many hops to the next.
    factor = std::max(factor, share_of(rho_max));
    // The grid's blocks from the first past that edge to the last at or below the largest block, in
    // units of 1/H hops: largest_share's walk, which stops at its first block here.
    const auto finest = std::max<int64_t>(std::llround(finest_hop), 1);
    const int64_t first = (hops_min * finest) + 1;
    const int64_t last = rho_max.m_numerator * finest / rho_max.m_denominator;
    if (first <= last) {
        factor = std::max(factor,
                          largest_share(first,
                                        1,
                                        last,
                                        finest,
                                        finest,
                                        factor,
                                        /*per_stretch=*/1.0,
                                        /*per_call=*/0.0)
                              .m_share);
    }
    return factor;
}

int64_t LatencyCalculator::most_hops_per_call(const capi::Derived& derived,
                                              const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 0; }
    const auto samples = static_cast<int64_t>(std::ceil(hard.m_host_block_max - k_ceil_epsilon));
    return ceil_div(samples, static_cast<int64_t>(hop));
}

double LatencyCalculator::hybrid_driver_share(const capi::Derived& derived,
                                              const capi::HardContract& hard,
                                              uint32_t parallel,
                                              double time_ms,
                                              double pickup_ms) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 0.0; }
    // A call of c hops over a block of b hops: its last batch ends ceil(c / k) inference times and
    // one pickup after the call, a share of its own block's period.
    return largest_hybrid_share(derived,
                                hard,
                                hop,
                                finest_hop(derived),
                                static_cast<int64_t>(std::max<uint32_t>(parallel, 1)),
                                hop_periods(derived, hard, time_ms),
                                hop_periods(derived, hard, pickup_ms));
}

int64_t LatencyCalculator::hybrid_delay(const capi::Derived& derived,
                                        const capi::HardContract& hard,
                                        uint32_t parallel,
                                        double time_ms,
                                        double pickup_ms) {
    // The calls after its own that a call's last batch is collected, the worst block's: the batch
    // delay is non-decreasing in the share.
    return batch_delay(hybrid_driver_share(derived, hard, parallel, time_ms, pickup_ms),
                       std::max(hard.m_driver_ratio, 0.0));
}

uint64_t LatencyCalculator::walk_visits() noexcept {
    return s_walk_visits.load(std::memory_order::relaxed);
}

bool LatencyCalculator::is_feasible() const {
    return m_feasible;
}

LatencyCalculator::Rational LatencyCalculator::get_block_hops() const {
    return m_rho;
}

double LatencyCalculator::get_inference_hop_periods() const {
    return m_kappa;
}

size_t LatencyCalculator::block_samples(const Rational& block_hops, size_t stream_size) {
    return static_cast<size_t>(ceil_div(block_hops.m_numerator * static_cast<int64_t>(stream_size),
                                        block_hops.m_denominator));
}

}  // namespace anira
