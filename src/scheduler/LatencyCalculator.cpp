#include "LatencyCalculator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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

/// The hops a call of `block` samples completes at most (hop `hop`): its samples on top of a
/// leftover of at most hop - 1, ceil(block / hop).
int64_t hops_of_call(double block, double hop) {
    return static_cast<int64_t>(std::ceil(block / hop - k_ceil_epsilon));
}

/// Calls `visit(c, b)` for the blocks of a hybrid contract that can decide its two figures, `c`
/// the hops a call of the block completes at most and `b` the block in hops of the reference
/// stream (hop `hop`). A range's blocks are those the inline load and the worker's latency count:
/// its two ends as the blocks they are, and between them every whole sample of the finest stream
/// (the largest hop, `finest`: a step of 1 / finest hops). Both figures fall as the block grows at
/// a fixed c, so of the grid's blocks only the smallest that completes each c can decide: the
/// first block past c - 1 hops, (c - 1) + 1 / finest hops, or the grid's first block where that
/// lies below the range. In integers of the grid (a rationalised double would lose the step once
/// c * finest nears 1e6). A fixed contract is its one block. What hybrid execution's two figures
/// take the worst of (LatencyCalculator::hybrid_delay, LatencyCalculator::hybrid_load_factor).
template <typename Visit>
void for_each_hybrid_block(const capi::HardContract& hard, double hop, double finest, Visit visit) {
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
    if (first > last) { return; }
    for (int64_t chunks = ceil_div(first, grid);; ++chunks) {
        const int64_t step = std::max(first, ((chunks - 1) * grid) + 1);
        if (step > last) { break; }
        visit(chunks, static_cast<double>(step) / per_hop);
    }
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
    // tau: inference time in host blocks. p * (m+1) * tau == (m+1) * kappa * q.
    double const tau =
        timing.m_kappa * static_cast<double>(timing.m_q) / static_cast<double>(timing.m_p);
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int64_t m = 0; m < k_max_batches; ++m) {
        int64_t const d = batch_delay(static_cast<double>(m + 1) * tau, timing.m_beta);
        best = std::max(best, timing.m_p * d - m * timing.m_n * timing.m_q);
        if (timing.m_batch_cap > 0) {
            if (m + 1 >= timing.m_batch_cap) { break; }
            continue;
        }
        // Every later batch m' >= m + 1 satisfies rho d_m' - m' n <= rho max(0, (m'+1) tau -
        // beta + 1) - m' n, a bound that decreases in m' while kappa < n.
        auto const next = static_cast<double>(m + 1);
        double const bound = static_cast<double>(timing.m_p) *
                                 std::max(0.0, (next + 1.0) * tau - timing.m_beta + 1.0) -
                             next * static_cast<double>(timing.m_n * timing.m_q);
        if (bound <= static_cast<double>(best)) { break; }
    }
    return best;
}

int64_t LatencyCalculator::num_structs(const Timing& timing) {
    double const tau =
        timing.m_kappa * static_cast<double>(timing.m_q) / static_cast<double>(timing.m_p);
    int64_t best = std::numeric_limits<int64_t>::min();
    for (int64_t m = 0; m < k_max_batches; ++m) {
        int64_t const d = batch_delay(static_cast<double>(m + 1) * tau, timing.m_beta);
        best = std::max(best, ceil_div((d + 1) * timing.m_p, timing.m_q) - m * timing.m_n);
        if (timing.m_batch_cap > 0) {
            if (m + 1 >= timing.m_batch_cap) { break; }
            continue;
        }
        // (d_m' + 1) rho <= rho max(1, (m'+1) tau - beta + 2) for every later batch.
        auto const next = static_cast<double>(m + 1);
        double const rho = static_cast<double>(timing.m_p) / static_cast<double>(timing.m_q);
        double const bound =
            std::ceil(rho * std::max(1.0, (next + 1.0) * tau - timing.m_beta + 2.0) -
                      k_ceil_epsilon) -
            next * static_cast<double>(timing.m_n);
        if (bound <= static_cast<double>(best)) { break; }
    }
    return best;
}

void LatencyCalculator::smaller_buffers_worst_case(int64_t max_block,
                                                   int64_t grid_hop,
                                                   double kappa,
                                                   double beta,
                                                   int64_t n,
                                                   bool feasible,
                                                   int64_t& latency_numerator,
                                                   int64_t& structs) {
    // Block j of the grid is rho' = j / H hops and takes (m+1) kappa H / j host blocks per
    // batch. Values are kept as numerators over H (latency) and as counts (structs).
    auto const grid = static_cast<double>(grid_hop);
    auto const max_block_d = static_cast<double>(max_block);
    int64_t const batch_cap =
        feasible ? 0 : std::max<int64_t>(ceil_div(ceil_div(max_block, grid_hop), n), 1);

    latency_numerator = std::numeric_limits<int64_t>::min();
    structs = std::numeric_limits<int64_t>::min();

    auto evaluate = [&](int64_t m, int64_t j) -> int64_t {
        double const blocks = static_cast<double>(m + 1) * kappa * grid / static_cast<double>(j);
        int64_t const d = batch_delay(blocks, beta);
        latency_numerator = std::max(latency_numerator, j * d - m * n * grid_hop);
        structs = std::max(structs, ceil_div((d + 1) * j, grid_hop) - m * n);
        return d;
    };

    for (int64_t m = 0; m < k_max_batches; ++m) {
        double const work = static_cast<double>(m + 1) * kappa * grid;  // (m+1) kappa H
        int64_t j = max_block;
        while (j >= 1) {
            // The top of the current piece, plus its neighbour so that a last-bit rounding
            // error in the breakpoint below can never skip the true maximum.
            int64_t const c = evaluate(m, j);
            if (j > 1) { evaluate(m, j - 1); }
            // The next piece has ceiling >= c + 1; its last grid point is the largest j
            // with work / j - beta > c, i.e. j < work / (c + beta).
            int64_t next = j - 1;
            double const edge = static_cast<double>(c) + beta;
            if (edge > 0.0) { next = std::min(next, ceil_with_epsilon(work / edge) - 1); }
            if (next < 1) { break; }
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
        double const next_work = (next_m + 1.0) * kappa * grid;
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
                                     uint32_t num_instances)
    : LatencyCalculator(derived, hard, num_instances, hard.m_budget_ms) {}

LatencyCalculator::LatencyCalculator(const capi::Derived& derived,
                                     const capi::HardContract& hard,
                                     uint32_t num_instances,
                                     double budget_ms)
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
                        .m_beta = m_beta,
                        .m_n = m_n,
                        .m_batch_cap = 0};
    Timing capped = timing;
    if (!m_feasible) { capped.m_batch_cap = burst_batches(timing); }

    m_latency_numerator = (m_rho.m_denominator - 1) + inference_latency_numerator(capped);
    int64_t const fixed_structs = num_structs(capped);
    m_num_structs = static_cast<size_t>(std::max<int64_t>(fixed_structs, 1));

    if (m_allow_smaller_buffers) {
        // Largest block on the grid of the finest stream, floor(rho H).
        int64_t const max_block = m_rho.m_numerator * m_max_hop / m_rho.m_denominator;
        if (max_block >= 1) {
            int64_t grid_latency = 0;
            int64_t grid_structs = 0;
            smaller_buffers_worst_case(max_block,
                                       m_max_hop,
                                       m_kappa,
                                       m_beta,
                                       m_n,
                                       m_feasible,
                                       grid_latency,
                                       grid_structs);
            m_smaller_numerator = (m_max_hop - 1) + grid_latency;
            m_num_structs = static_cast<size_t>(
                std::max<int64_t>(static_cast<int64_t>(m_num_structs), grid_structs));
        } else {
            m_allow_smaller_buffers = false;  // no smaller whole-sample block exists
        }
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
                    static_cast<double>(m_smaller_numerator) / static_cast<double>(m_max_hop));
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
        std::vector<unsigned int> const grid = per_output(m_smaller_numerator, m_max_hop);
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

double LatencyCalculator::inline_load_factor(const capi::Derived& derived,
                                             const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 1.0; }
    // A range from host_block_min; a fixed block (or an unset minimum) is its largest block alone.
    const double block_min =
        hard.m_host_block_min > 0.0 && hard.m_host_block_min < hard.m_host_block_max
            ? hard.m_host_block_min
            : hard.m_host_block_max;
    // The blocks of a range are whole samples of the finest stream, as the worker's latency
    // counts them; the reference stream's own where every stream has the anchor's hop.
    return inline_load_factor(hop,
                              block_min,
                              hard.m_host_block_max,
                              std::max(finest_hop(derived), hop));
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
    const auto finest = std::max<int64_t>(std::llround(finest_hop), 1);
    const int64_t first_numerator = (hops_min * finest) + 1;  // over the denominator `finest`
    if (first_numerator * rho_max.m_denominator <= rho_max.m_numerator * finest) {
        factor = std::max(
            factor,
            static_cast<double>((hops_min + 1) * finest) / static_cast<double>(first_numerator));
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

int64_t LatencyCalculator::hybrid_delay(const capi::Derived& derived,
                                        const capi::HardContract& hard,
                                        uint32_t parallel,
                                        double time_ms) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 0; }
    const double kappa = hop_periods(derived, hard, time_ms);
    const double beta = std::max(hard.m_driver_ratio, 0.0);
    const auto k = static_cast<int64_t>(std::max<uint32_t>(parallel, 1));
    // The delay of a call of c hops over a block of b hops: its last batch, ceil(c / k) inference
    // times after the call, in blocks of its own size.
    int64_t delay = 0;
    for_each_hybrid_block(hard, hop, finest_hop(derived), [&](int64_t chunks, double block_hops) {
        const auto batches = static_cast<double>(ceil_div(chunks, k));
        delay = std::max(delay, batch_delay(batches * kappa / block_hops, beta));
    });
    return delay;
}

double LatencyCalculator::hybrid_load_factor(const capi::Derived& derived,
                                             const capi::HardContract& hard,
                                             uint32_t parallel) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 1.0; }
    const auto k = static_cast<int64_t>(std::max<uint32_t>(parallel, 1));
    // The driver thread's share of a call of c hops over a block of b hops: its ceil(c / k)
    // inferences over the block.
    double factor = 0.0;
    for_each_hybrid_block(hard, hop, finest_hop(derived), [&](int64_t chunks, double block_hops) {
        factor = std::max(factor, static_cast<double>(ceil_div(chunks, k)) / block_hops);
    });
    return factor > 0.0 ? factor : 1.0;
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
