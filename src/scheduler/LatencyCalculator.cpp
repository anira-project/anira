#include "LatencyCalculator.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../capi/handles.h"
#include "../capi/validate.h"
#include "TimeEstimate.h"
#include "Warmup.h"

namespace anira {

namespace {

/// The reference stream's hop: the anchor's samples per inference, as the validator resolved
/// it; 0 for an anchor without a stream.
double anchor_hop(const capi::Derived& derived) noexcept {
    const capi::DerivedSpec* anchor = capi::anchor_spec(derived);
    return anchor != nullptr ? static_cast<double>(anchor->m_hop) : 0.0;
}

/// The largest `times` gives an anchor window between the anchor hops `from` and `to` (D34): its
/// peak over the anchor's windows there (capi::anchor_window_at).
double peak_between_hops(const TimeEstimate& times,
                         const capi::Derived& derived,
                         int64_t from,
                         int64_t to) noexcept {
    return times.peak(capi::anchor_window_at(derived, from), capi::anchor_window_at(derived, to));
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

// The most units per hop a grid may take (LatencyCalculator::block_grid), 2^31 included: the
// figures the worst case forms over it (a block times its batch delay, the latency numerator times
// an output's hop) stay far inside int64.
constexpr int64_t k_max_grid_hop = int64_t{1} << 31;

// The largest block a grid may hold in its units (LatencyCalculator::block_grid), 2^48: a block,
// the multiples' walk past it (first_multiple() up to twice it) and a block's own term in the
// worst case's figures stay inside int64. Far above any host: 512 frames on a grid of 2^31 steps
// per hop is 2^40.
constexpr int64_t k_max_grid_units = int64_t{1} << 48;

/// `grid` on the least common denominator of the blocks it holds: where one multiple of the quantum
/// or none lies between the ends, the quantum becomes that multiple or the largest block (the same
/// blocks: the next multiple of a lone one is at least twice it, past the largest block), and
/// every figure is divided by the greatest common divisor of the units per hop and the blocks. Sums
/// of the blocks then reach every position one unit apart within a hop, so the adaptation (G - 1)
/// / G is exact. With two multiples or more the divisor is 1 already: the quantum's denominator is
/// one of two consecutive multiples'.
LatencyCalculator::BlockGrid reduced_to_present_blocks(LatencyCalculator::BlockGrid grid) {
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
/// (kappa_mu) an idle inference thread's pickup, both in hop periods, k `parallel`, over the blocks
/// of `grid` (LatencyCalculator::block_grid), which the inline load and the worker's latency count:
/// its two ends as the blocks they are and every multiple of the quantum between them. The share
/// falls as the block grows at a fixed ceil(c / k), so of the multiples only the one
/// largest_share() finds can decide, over stretches of k hops with kappa per stretch and kappa_mu
/// per call. In integers of the grid. A fixed contract is its one block. What hybrid execution's
/// two figures read (LatencyCalculator::hybrid_driver_share, LatencyCalculator::hybrid_delay).
double largest_hybrid_share(const LatencyCalculator::BlockGrid& grid,
                            int64_t parallel,
                            double kappa,
                            double pickup) {
    double largest = 0.0;
    // Every block whose share is evaluated counts as a visit of the walk (walk_visits).
    const auto visit = [&](int64_t block) {
        count_walk_visit();
        const auto batches = static_cast<double>(ceil_div(ceil_div(block, grid.m_hop), parallel));
        const double block_hops = static_cast<double>(block) / static_cast<double>(grid.m_hop);
        largest = std::max(largest, ((batches * kappa) + pickup) / block_hops);
    };
    visit(grid.m_first);
    visit(grid.m_last);
    if (grid.has_multiples()) {
        visit(largest_share(grid.first_multiple(),
                            grid.m_quantum,
                            grid.last_multiple(),
                            grid.m_hop,
                            parallel * grid.m_hop,
                            0.0,
                            kappa,
                            pickup)
                  .m_block);
    }
    return largest;
}

/// The largest share G ceil(b / G) / b of the blocks of `grid` and the block that has it
/// (LatencyCalculator::inline_load_factor, LatencyCalculator::worst_inline_block): the two ends
/// count as the blocks they are, the walk over the multiples between them finds the rest; of
/// equal shares the first found, the smaller end before the larger.
LargestShare largest_inline_share(const LatencyCalculator::BlockGrid& grid) {
    const int64_t hop = grid.m_hop;
    const auto share_of = [hop](int64_t block) {
        count_walk_visit();
        return LargestShare{
            .m_share = static_cast<double>(ceil_div(block, hop) * hop) / static_cast<double>(block),
            .m_block = block};
    };
    LargestShare found = share_of(grid.m_first);
    if (const LargestShare last = share_of(grid.m_last); last.m_share > found.m_share) {
        found = last;
    }
    if (!grid.has_multiples()) { return found; }
    const LargestShare between = largest_share(grid.first_multiple(),
                                               grid.m_quantum,
                                               grid.last_multiple(),
                                               hop,
                                               hop,
                                               found.m_share,
                                               /*per_stretch=*/1.0,
                                               /*per_call=*/0.0);
    return between.m_share > found.m_share ? between : found;
}

// The anchor elements a call of a block of `block` units of 1 / `grid_hop` hops brings at most,
// `hop` the hop in anchor elements: the ceiling of block * hop / grid_hop (the host moves whole
// elements), in two parts so that nothing passes int64 (the block in elements is below 2^48).
int64_t elements_brought(int64_t block, int64_t grid_hop, int64_t hop) {
    const int64_t whole = block / grid_hop * hop;
    const int64_t part = block % grid_hop;  // below grid_hop, at most 2^31
    if (hop <= (int64_t{1} << 31)) { return whole + ceil_div(part * hop, grid_hop); }
    return whole + static_cast<int64_t>(
                       std::ceil(static_cast<long double>(part) * static_cast<long double>(hop) /
                                 static_cast<long double>(grid_hop)));
}

// Blocks per band of the walk over a grid's multiples where the calls vary in length: a band of
// multiples k to k + k / k_band_ratio, so that its blocks differ by less than one part in
// k_band_ratio and a band of the first k_band_ratio multiples is one block.
constexpr int64_t k_band_ratio = 4096;

/// Calls `visit(low, high)` for the bands of a grid's blocks where the calls vary in length: its
/// two ends, each a band of one block, and its multiples, k to k + k / k_band_ratio.
template <typename Visit>
void for_each_band(const LatencyCalculator::BlockGrid& grid, Visit&& visit) {
    visit(grid.m_first, grid.m_first);
    visit(grid.m_last, grid.m_last);
    if (!grid.has_multiples()) { return; }
    const int64_t last = grid.last_multiple() / grid.m_quantum;
    for (int64_t k = grid.first_multiple() / grid.m_quantum; k <= last;) {
        const int64_t end = std::min(last, k + (k / k_band_ratio));
        visit(k * grid.m_quantum, end * grid.m_quantum);
        k = end + 1;
    }
}

/// The most blocks of a grid grid_leaves_nothing_waiting() walks; a grid of more is taken as one
/// whose calls may leave elements waiting (the adaptation stays, which is safe).
constexpr int64_t k_most_blocks_walked = int64_t{1} << 20;

/// Whether no call of any sequence of the grid's blocks leaves an anchor element waiting, where the
/// calls vary in length (D22's plugin case, every host block a legal window or a whole number of
/// them): every block of the grid brings whole anchor elements (block * R / G, R the smallest
/// anchor hop), and from nothing waiting the windows a call forms of them one after the other
/// (CallAnchorHops::next_hop: the largest window a call holds while that many remain, then the
/// largest legal one at or below the rest, then windows of the smallest over what that leaves)
/// consume them exactly. Then every call starts with nothing waiting, by induction over the calls,
/// whatever the order of the blocks, and each window is formed by the call that brings its first
/// element. Each of the grid's blocks is checked: its two ends and its multiples, at most
/// k_most_blocks_walked of them (false beyond).
bool grid_leaves_nothing_waiting(const capi::CallAnchorHops& calls,
                                 const LatencyCalculator::BlockGrid& grid) {
    const int64_t hop = calls.m_smallest;
    if (hop <= 0 || calls.m_largest < hop) { return false; }
    // A block of `block` units brings whole elements where block * R is a multiple of G: the part
    // below a hop, (block mod G) * (R mod G), both below 2^31, within int64.
    const int64_t hop_mod = hop % grid.m_hop;
    const auto consumed_exactly = [&](int64_t block) {
        if ((block % grid.m_hop) * hop_mod % grid.m_hop != 0) { return false; }
        // The windows over the block's elements, in closed form: the largest a call holds (a legal
        // one) while that many remain, then the largest legal one at or below the rest, which
        // leaves less than the step, where only windows of the smallest fit (the next legal one
        // is the smallest plus the step): exact where that remainder is a multiple of R.
        const int64_t left = elements_brought(block, grid.m_hop, hop) % calls.m_largest;
        return (left - calls.next_hop(left)) % hop == 0;
    };
    if (!consumed_exactly(grid.m_first) || !consumed_exactly(grid.m_last)) { return false; }
    if (!grid.has_multiples()) { return true; }
    const int64_t first = grid.first_multiple() / grid.m_quantum;
    const int64_t last = grid.last_multiple() / grid.m_quantum;
    if (last - first >= k_most_blocks_walked) { return false; }
    for (int64_t k = first; k <= last; ++k) {
        if (!consumed_exactly(k * grid.m_quantum)) { return false; }
    }
    return true;
}

/// What the windows of one call take on one executor, at most, and how many they are.
struct CallWindows {
    double m_time = 0.0;
    int64_t m_windows = 0;
};

/// The largest sum of `times` (D34's estimate, at the anchor's window of `derived`,
/// capi::anchor_window_at) over the windows the calls form one after the other from at most `held`
/// anchor elements (capi::CallAnchorHops::next_hop), and that call's windows. Over a elements the
/// windows are floor(a / X) of the largest X, then over the rest r < X the largest legal hop h at
/// or below r, then floor((r - h) / S) of the smallest S (the rest below the step after h: none
/// while the step is at most the smallest). Over every a up to `held`: the rests of floor(held / X)
/// largest windows run to held's own rest, those of one largest window fewer to X - 1 (the windows
/// of fewer largest ones take no more, every time at least 0); over the rests up to r, the legal
/// hop h_I at or below r with what r leaves for the smallest, or any legal hop below it (each
/// bounded by the estimate's peak between the smallest and h_I minus one step) with the most
/// smallest windows a rest below the step holds. Exact where the step is at most the smallest (the
/// peak of the hops below h_I never passes what an estimate that rises gives h_I). Arithmetic
/// alone.
CallWindows most_call_time(const capi::CallAnchorHops& calls,
                           int64_t held,
                           const TimeEstimate& times,
                           const capi::Derived& derived) {
    const int64_t smallest = calls.m_smallest;
    const int64_t largest = calls.m_largest;
    const int64_t step = std::max<int64_t>(calls.m_step, 1);
    const auto time_at = [&times, &derived](int64_t hop) {
        return times.at(capi::anchor_window_at(derived, hop));
    };
    const double smallest_time = time_at(smallest);
    const auto over_rest = [&](int64_t rest) {
        if (rest < smallest) { return CallWindows{}; }
        const int64_t steps = (rest - smallest) / step;
        const int64_t last = smallest + (steps * step);
        const int64_t last_tail = (rest - last) / smallest;
        CallWindows found{
            .m_time = time_at(last) + (static_cast<double>(last_tail) * smallest_time),
            .m_windows = 1 + last_tail};
        if (steps >= 1) {
            const int64_t tail = (step - 1) / smallest;
            const double before = peak_between_hops(times, derived, smallest, last - step) +
                                  (static_cast<double>(tail) * smallest_time);
            if (before > found.m_time) { found = {.m_time = before, .m_windows = 1 + tail}; }
        }
        return found;
    };
    const int64_t full = held / largest;
    const double largest_time = time_at(largest);
    CallWindows found = over_rest(held % largest);
    found.m_time += static_cast<double>(full) * largest_time;
    found.m_windows += full;
    if (full >= 1) {
        CallWindows fewer = over_rest(largest - 1);
        fewer.m_time += static_cast<double>(full - 1) * largest_time;
        fewer.m_windows += full - 1;
        if (fewer.m_time > found.m_time) { found = fewer; }
    }
    return found;
}

/// The largest share of its period the windows of a call take where the calls vary in length,
/// over every block of the grid, `periods` the estimate in hop periods of the smallest anchor hop
/// R. At one executor (the inline load) a call of a block of b runs its windows at their own
/// lengths' estimates, most_call_time() over the elements it holds, (time) R / b; at `parallel`
/// k of them (hybrid's driver share) the driver thread runs one window of each of ceil(r / k)
/// batches, r the call's windows (capi::CallAnchorHops::most_windows), each at most the estimate's
/// peak from the smallest window to the largest the call can hold (an upper bound of every legal
/// window it runs), the last ending `pickup` later, (ceil(r / k) peak +
/// pickup) R / b, in hop periods. A band of blocks (for_each_band) is bounded by its largest
/// block's elements over its smallest block. The block that has it, in units of the grid, and its
/// windows.
struct LargestWindowsShare {
    double m_share = 0.0;
    int64_t m_block = 0;
    int64_t m_windows = 0;
};
LargestWindowsShare largest_windows_share(const capi::CallAnchorHops& calls,
                                          const LatencyCalculator::BlockGrid& grid,
                                          int64_t parallel,
                                          const TimeEstimate& periods,
                                          const capi::Derived& derived,
                                          double pickup) {
    LargestWindowsShare found;
    for_each_band(grid, [&](int64_t low, int64_t high) {
        const int64_t brought = elements_brought(high, grid.m_hop, calls.m_smallest);
        const int64_t held = calls.held(brought);
        CallWindows call;
        if (parallel <= 1) {
            call = most_call_time(calls, held, periods, derived);
        } else {
            const int64_t windows = calls.most_windows(brought);
            const double peak = peak_between_hops(periods,
                                                  derived,
                                                  calls.m_smallest,
                                                  std::min(held, calls.m_largest));
            call = {.m_time = static_cast<double>(ceil_div(windows, parallel)) * peak,
                    .m_windows = windows};
        }
        const double share =
            (call.m_time + pickup) * static_cast<double>(grid.m_hop) / static_cast<double>(low);
        if (share > found.m_share) {
            found = {.m_share = share, .m_block = low, .m_windows = call.m_windows};
        }
    });
    return found;
}

/// worst_inline_block() with the estimate in hop periods of the reference stream (`periods`):
/// the one walk behind a plan's inline load (its estimate in ms, scaled as hop_periods() scales a
/// time) and inline_load_factor() (one hop period per inference).
LatencyCalculator::InlineBlock inline_block_in_periods(const capi::Derived& derived,
                                                       const capi::HardContract& hard,
                                                       const TimeEstimate& periods) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return {.m_load = periods.peak()}; }
    const LatencyCalculator::BlockGrid grid = LatencyCalculator::block_grid(derived, hard);
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    // Calls that vary in length (D22): a call's windows, each at its own length's estimate (D34).
    if (calls.varies()) {
        const LargestWindowsShare found =
            largest_windows_share(calls, grid, /*parallel=*/1, periods, derived, /*pickup=*/0.0);
        return {
            .m_load = found.m_share,
            .m_block = static_cast<double>(found.m_block) * hop / static_cast<double>(grid.m_hop),
            .m_inferences = found.m_windows};
    }
    const LargestShare found = largest_inline_share(grid);
    return {.m_load = periods.at(capi::anchor_window_at(derived, calls.m_smallest)) * found.m_share,
            .m_block = static_cast<double>(found.m_block) * hop / static_cast<double>(grid.m_hop),
            .m_inferences = ceil_div(found.m_block, grid.m_hop)};
}

/// What every model of the pool reads of a burst host
/// (LatencyCalculator::size_for_block_sequences), in units of 1/U hops and of the hop's period: the
/// largest block X, the pickup, the parallel inferences n, and U itself.
struct BurstHost {
    double m_largest = 0.0;
    double m_pickup = 0.0;
    double m_parallel = 1.0;
    double m_unit = 1.0;
};

/// What one model of the pool bounds over a burst host's sequences against one wait (the needing
/// call's wait beside its start: beta M for a call of the window's own device period, M + beta M
/// for a later period's): whether the pool keeps up in it; whether a queue of windows ends past the
/// wait and not within one period of the needed window's start, and then the largest such queue's
/// time beyond the stream's time of the windows ahead of the needed one (m_queue); and the longest
/// a window takes from its submission to its end (m_delay), which bounds the slots.
struct QueueBound {
    bool m_keeps_up = false;
    bool m_passes = false;
    double m_queue = 0.0;
    double m_delay = 0.0;
};

/// The smallest whole x >= `first` with base + x step > wait; infinity where none lies below 2^52
/// (every later x lowers the figure that reads it, so none that large decides).
double first_passing(double base, double step, double wait, double first) {
    if (base + (first * step) > wait) { return first; }
    if (!(step > 0.0)) { return std::numeric_limits<double>::infinity(); }
    double x = std::max(std::floor((wait - base) / step), first);
    if (!(x < 0x1p52)) { return std::numeric_limits<double>::infinity(); }
    while (!(base + (x * step) > wait)) { x += 1.0; }
    return x;
}

/// Counts `queue` into `bound` where it does not end within one period of the needed window's
/// start (queue - wait > 1 - X: the windows ahead were submitted at most that much before it): the
/// larger of the two.
void count_queue(QueueBound& bound, const BurstHost& host, double wait, double queue) {
    if (!(queue > wait - host.m_largest + 1.0)) { return; }
    bound.m_queue = bound.m_passes ? std::max(bound.m_queue, queue) : queue;
    bound.m_passes = true;
}

/// Windows of one time `time` each, each at least `window` long, on the lanes of n: exact where
/// every window takes that time (the needed window's lane holds the m before it, which end (m + 1)
/// time after the first's start, m n windows ahead), and a bound of shorter times (a queue of
/// equal windows takes no less). Keeps up while time < n window; of the queues that pass the wait,
/// the first decides (each later window lowers the figure).
QueueBound lanes_of_equal_windows(const BurstHost& host, double wait, double time, double window) {
    QueueBound bound;
    const double n = host.m_parallel;
    bound.m_keeps_up = time < n * window;
    if (!bound.m_keeps_up) { return bound; }
    const double before = first_passing(host.m_pickup + time, time, wait, 0.0);
    if (!std::isinf(before)) {
        count_queue(bound,
                    host,
                    wait,
                    host.m_pickup + ((before + 1.0) * time) - (before * n * window));
    }
    // A window's delay from its submission: m windows before it on its lane, submitted at most as
    // much earlier as their m n windows arrive beyond one period (X - 1); the largest at the m that
    // ends the period or the next.
    const double most = std::max(std::floor((host.m_largest - 1.0) / (n * window)), 0.0);
    double delay = 0.0;
    for (const double ahead : {0.0, most, most + 1.0}) {
        delay = std::max(
            delay,
            ((ahead + 1.0) * time) - std::max(0.0, (ahead * n * window) - host.m_largest + 1.0));
    }
    bound.m_delay = host.m_pickup + delay;
    return bound;
}

/// Windows of their own times (D34) on n executors in submission order, each at most `peak`: a
/// window starts once the windows ahead of it since the pool was last idle, beside at most n - 1
/// that were running then (the peak each), took their time over n (list scheduling), and each
/// window ahead adds at most `excess` beyond the stream's time of its elements, at most `ratio`
/// of them (its time over n per element: below 1 to keep up). The needed window alone, or behind
/// the fewest windows whose queue passes the wait.
QueueBound windows_in_order(const BurstHost& host,
                            double wait,
                            double peak,
                            double ratio,
                            double excess) {
    QueueBound bound;
    bound.m_keeps_up = ratio < 1.0;
    if (!bound.m_keeps_up) { return bound; }
    const double n = host.m_parallel;
    const double behind = (n - 1.0) * peak / n;
    if (host.m_pickup + peak > wait) { count_queue(bound, host, wait, host.m_pickup + peak); }
    const double ahead = first_passing(host.m_pickup + peak + behind, peak / n, wait, 1.0);
    if (!std::isinf(ahead)) {
        count_queue(bound, host, wait, host.m_pickup + peak + behind + (ahead * excess));
    }
    bound.m_delay = host.m_pickup + peak + behind + (ratio * std::max(host.m_largest - 1.0, 0.0));
    return bound;
}

/// Each call's windows at their sum, at most `share` of the call's block period on one executor
/// (largest_windows_share()): the windows ahead of the needed one since the pool was last idle
/// came from calls that brought their elements and at most two blocks more (the first call's
/// windows before them, the last call's block), so they take at most share (Delta + 2 X) / n
/// beside n - 1 that were running, Delta their elements; keeps up while share < n. The bound
/// where windows of their own times do not keep up one by one (a short window's overhead, which
/// only a long one in the same call can form).
QueueBound calls_in_order(const BurstHost& host, double wait, double peak, double share) {
    QueueBound bound;
    const double n = host.m_parallel;
    bound.m_keeps_up = share < n;
    if (!bound.m_keeps_up) { return bound; }
    const double behind = (n - 1.0) * peak / n;
    const double rate = share / n;
    if (host.m_pickup + peak > wait) { count_queue(bound, host, wait, host.m_pickup + peak); }
    // Behind at least one window (Delta >= U), the queue falls as Delta grows: the smallest Delta
    // whose queue passes the wait decides.
    const double base = host.m_pickup + peak + behind + (rate * 2.0 * host.m_largest);
    double ahead = host.m_unit;
    if (!(base + (rate * ahead) > wait)) {
        ahead = rate > 0.0 ? std::max((wait - base) / rate, host.m_unit)
                           : std::numeric_limits<double>::infinity();
    }
    if (!std::isinf(ahead)) { count_queue(bound, host, wait, base + (rate * ahead) - ahead); }
    bound.m_delay = host.m_pickup + peak + behind + (rate * ((3.0 * host.m_largest) + host.m_unit));
    return bound;
}

}  // namespace

LatencyCalculator::WindowsWorstCase LatencyCalculator::windows_worst_case(
    const capi::CallAnchorHops& calls,
    int64_t low,
    int64_t high,
    int64_t grid_hop,
    double kappa,
    double pickup,
    double beta,
    int64_t n) {
    // Every block j of the band brings at most as many elements as `high`, so a call forms at most
    // r windows (CallAnchorHops::most_windows bounds every count up to what it holds), and w calls
    // at most min(w r, ceil(w j / G)) (each window at least the smallest anchor hop, one hop).
    const int64_t windows =
        std::max<int64_t>(calls.most_windows(elements_brought(high, grid_hop, calls.m_smallest)),
                          1);
    const auto grid = static_cast<double>(grid_hop);
    // The inference time and the pickup in blocks of the band's smallest block, the longest.
    const double tau = kappa * grid / static_cast<double>(low);
    const double tau_pickup = pickup * grid / static_cast<double>(low);
    // Windows per call in the long run, at most: the pool keeps up while tau times it is below n.
    const double rate = std::min(static_cast<double>(windows), static_cast<double>(high) / grid);
    WindowsWorstCase result;
    result.m_feasible = tau * rate < static_cast<double>(n);
    // The fewest calls between the first and the last of x windows, x - 1 calls after the first:
    // w calls form x only where w r >= x and ceil(w j / G) >= x, w > (x - 1) G / j.
    const auto calls_spanning = [windows, grid_hop, high](int64_t x) {
        return std::max(ceil_div(x, windows), ((x - 1) * grid_hop / high) + 1) - 1;
    };
    // A window's chunk is done at most delay blocks after its call: the window m n before it, on
    // its lane, started a pickup after its own call, and the m + 1 windows of the lane since then
    // took tau each (every window's time the session's budget, under a MEASURED budget the largest
    // the estimate gives a window the band's calls can hold, D34). An infeasible band is capped at
    // one call's burst, as burst_batches().
    const int64_t cap = result.m_feasible ? 0 : std::max<int64_t>(ceil_div(windows, n), 1);
    double delay = std::numeric_limits<double>::lowest();
    for (int64_t m = 0; m < k_max_batches; ++m) {
        delay = std::max(delay,
                         (static_cast<double>(m + 1) * tau) + tau_pickup -
                             static_cast<double>(calls_spanning((m * n) + 1)));
        if (cap > 0) {
            if (m + 1 >= cap) { break; }
            continue;
        }
        // calls_spanning(m' n + 1) >= m' n / rate - 1, so every later m' has at most
        // tau + tau_mu + 1 + m' (tau - n / rate), which falls while the pool keeps up.
        const auto next = static_cast<double>(m + 1);
        const double bound =
            tau + tau_pickup + 1.0 + (next * (tau - (static_cast<double>(n) / rate)));
        if (bound <= delay) { break; }
    }
    const int64_t calls_late = batch_delay(delay, beta);
    // Past 2^48 units the latency cannot be represented, and size_for_varying_windows() refuses
    // it: saturated there, before any product passes int64.
    if (calls_late >= k_max_grid_units / high) {
        result.m_delay = k_max_grid_units;
        result.m_structs = std::numeric_limits<int64_t>::max();
        return result;
    }
    result.m_delay = calls_late * high;
    result.m_structs =
        std::min((calls_late + 1) * windows, ceil_div((calls_late + 1) * high, grid_hop));
    return result;
}

void LatencyCalculator::windows_over_band(const capi::CallAnchorHops& calls,
                                          const BlockGrid& grid,
                                          int64_t low,
                                          int64_t high,
                                          const TimeEstimate& periods,
                                          const capi::Derived& derived,
                                          double pickup,
                                          WindowsWorstCase& worst) const {
    // The bands still to bound: a band whose bound does not keep up while its blocks might is
    // split in two, so that no block that keeps up is sized for a burst alone.
    std::vector<std::pair<int64_t, int64_t>> bands{{low, high}};
    while (!bands.empty()) {
        const auto [first, last] = bands.back();
        bands.pop_back();
        // Every window a call of the band runs lies between the smallest and the largest its
        // largest block's call can hold: the estimate's peak there bounds each one's time (D34).
        const int64_t held = calls.held(elements_brought(last, grid.m_hop, calls.m_smallest));
        const double kappa =
            peak_between_hops(periods, derived, calls.m_smallest, std::min(held, calls.m_largest));
        const WindowsWorstCase band =
            windows_worst_case(calls, first, last, grid.m_hop, kappa, pickup, m_beta, m_n);
        if (!band.m_feasible && first < last) {
            const int64_t middle = ((first / grid.m_quantum) + (last / grid.m_quantum)) / 2;
            bands.emplace_back(first, middle * grid.m_quantum);
            bands.emplace_back((middle + 1) * grid.m_quantum, last);
            continue;
        }
        worst.m_delay = std::max(worst.m_delay, band.m_delay);
        worst.m_structs = std::max(worst.m_structs, band.m_structs);
        worst.m_feasible = worst.m_feasible && band.m_feasible;
    }
}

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
            // ceil(g L_i / P_i) as ceil(L_i / (P_i / g)): g divides P_i, and no product forms.
            steps = std::max(steps,
                             ceil_div(static_cast<int64_t>(latencies[i]),
                                      static_cast<int64_t>(output_sizes[i]) / grid));
        }
    }
    std::vector<unsigned int> result;
    result.reserve(output_sizes.size());
    for (size_t const output_size : output_sizes) {
        if (output_size == 0) {
            result.push_back(0U);
            continue;
        }
        const int64_t per_step = static_cast<int64_t>(output_size) / grid;
        // Raised to the common delay, a latency may pass what a ring counts: checked before the
        // product forms, which a caller's latencies could take past int64.
        if (steps > static_cast<int64_t>(std::numeric_limits<unsigned int>::max()) / per_step) {
            throw std::invalid_argument(
                "contract: the latency of the host blocks under this inference time passes the "
                "largest a ring counts (2^32 - 1 samples).");
        }
        result.push_back(static_cast<unsigned int>(per_step * steps));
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

void LatencyCalculator::grid_worst_case(int64_t first_block,
                                        int64_t quantum,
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
        return limit < first_block ? first_block - 1
                                   : first_block + ((limit - first_block) / quantum * quantum);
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
            if (j - quantum >= first_block) { evaluate(m, j - quantum); }
            // The next piece has ceiling >= c + 1; its last grid point is the largest j
            // with work / j - beta > c, i.e. j < work / (c + beta).
            int64_t next = j - quantum;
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
    : LatencyCalculator(derived, hard, num_instances, TimeEstimate::flat(budget_ms), pickup_ms) {}

LatencyCalculator::LatencyCalculator(const capi::Derived& derived,
                                     const capi::HardContract& hard,
                                     uint32_t num_instances,
                                     const TimeEstimate& times,
                                     double pickup_ms) {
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

    m_rho = rationalize(hard.m_host_block_max / reference_size);
    if (m_rho.m_numerator <= 0) {
        throw std::invalid_argument("contract: host_block_max is too small to represent.");
    }
    // The estimate in hop periods, every figure scaled as hop_periods() scales a time, and the
    // anchor hops the calls run (D22): kappa is the one window's time where the calls run one, else
    // the largest the estimate gives any window a call runs (D34).
    const TimeEstimate periods = times.scaled(hard.m_host_rate, 1000.0 * reference_size);
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    m_calls_vary = calls.varies();
    m_kappa = m_calls_vary ? peak_between_hops(periods, derived, calls.m_smallest, calls.m_largest)
                           : periods.at(capi::anchor_window_at(derived, calls.m_smallest));
    // The pickup delays a job's start, not its inference: it enters every batch's delay once and
    // leaves kappa, and with it the feasibility below, as the budget alone makes them.
    const double pickup = hop_periods(derived, hard, pickup_ms);
    // The resolved driver ratio of the handler's snapshot; a contract no prepare resolved (a
    // scheduler test's) may still say ANIRA_DRIVER_RATIO_AUTO, worker's 0.
    m_beta = std::max(hard.m_driver_ratio, 0.0);
    m_n = std::max<int64_t>(num_instances, 1);
    // The blocks the contract counts, in units of 1/G hops (block_grid): a range's two ends and the
    // multiples of its quantum between them, the declared quantum's or the default's; a fixed
    // contract's one block.
    const BlockGrid grid = block_grid(derived, hard);
    m_is_range = grid.m_first < grid.m_last;
    // Where the calls vary in length and every block of the grid is consumed exactly by its call's
    // windows, nothing ever waits: no adaptation (D22's plugin case).
    m_nothing_waits = m_calls_vary && grid_leaves_nothing_waiting(calls, grid);

    // Calls that vary in length (D22): each runs the largest legal windows its elements allow,
    // sized by the bound of size_for_varying_windows() instead of the closed forms below, which
    // count one inference per hop.
    if (m_calls_vary) {
        size_for_varying_windows(calls, grid, periods, derived, pickup);
    } else {
        size_for_one_hop(grid, pickup);
    }
    // Over a range, every sequence of its blocks as well (#228): a block of the grid may follow
    // any other, and a burst host calls the blocks of one device period at once.
    if (m_is_range) { size_for_block_sequences(calls, grid, periods, derived, pickup); }
    // A fixed contract's calls that return before the windows they do not need are done.
    if (!m_is_range && !m_calls_vary && m_feasible) { size_for_early_returns(); }

    // Send rings: one host block plus the largest leftover the adaptation can leave: fewer than
    // one hop of the smallest anchor hop where the calls vary, whatever the block.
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
        int64_t const leftover = (integer_block && !m_is_range && !m_calls_vary)
                                     ? buffer_adaptation(block, hop)
                                     : buffer_adaptation_flexible(hop);
        m_send_buffer_sizes.push_back(
            static_cast<size_t>(block + leftover + static_cast<int64_t>(m_input_history[i])));
    }
}

void LatencyCalculator::size_for_varying_windows(const capi::CallAnchorHops& calls,
                                                 const BlockGrid& grid,
                                                 const TimeEstimate& periods,
                                                 const capi::Derived& derived,
                                                 double pickup) {
    // A block of j units brings ceil(j R / G) anchor elements (R the smallest anchor hop, the
    // reference stream's hop), so the leftover a call keeps (fewer than R) is counted on the units
    // of U = lcm(G, R) per hop, which count whole elements: the adaptation (U - 1) / U.
    const int64_t hop = calls.m_smallest;
    // Calls vary only over anchor hops from 1 up (CallAnchorHops::varies), so the factor is at
    // least 1.
    const int64_t factor = std::max<int64_t>(hop / greatest_common_divisor(grid.m_hop, hop), 1);
    if (factor > k_max_grid_units / grid.m_hop) {
        throw std::invalid_argument(
            "contract: the host blocks and the model's smallest anchor hop share no grid of at "
            "most "
            "2^48 steps per hop; declare blocks of smaller denominators.");
    }
    m_varying_units = grid.m_hop * factor;
    // The worst block: the two ends, each the block it is, and the multiples between them, band by
    // band.
    WindowsWorstCase worst;
    for_each_band(grid, [&](int64_t low, int64_t high) {
        windows_over_band(calls, grid, low, high, periods, derived, pickup, worst);
    });
    if (worst.m_delay > (k_max_grid_units - m_varying_units) / factor) {
        throw std::invalid_argument(
            "contract: the latency of the host blocks under this inference time is too large to "
            "represent.");
    }
    // Lambda = (U - 1) / U + D j / G hops at the worst block, without the adaptation where nothing
    // ever waits: each window is then formed by the call that brings its first element.
    m_varying_numerator = (m_nothing_waits ? 0 : m_varying_units - 1) + (worst.m_delay * factor);
    m_num_structs = static_cast<size_t>(std::max<int64_t>(worst.m_structs, 1));
    m_feasible = worst.m_feasible;
}

void LatencyCalculator::size_for_early_returns() {
    // A latency no ring can count is refused where the stream sizes its rings
    // (get_synced_output_latencies()); nothing to add before that.
    const double hops = get_latency_hops_over_sequences();
    for (const size_t size : m_output_sizes) {
        if (hops * static_cast<double>(size) > 4.0e9) { return; }
    }
    // ceil(p / q + (s + 1) / P) - 1 in whole numbers: the whole hops of each term, then the two
    // remainders, r / q + t / P, which add 0 (both 0), 1 (at most one hop) or 2 (more).
    const std::vector<unsigned int> latencies = get_synced_output_latencies();
    const int64_t p = m_rho.m_numerator;
    const int64_t q = m_rho.m_denominator;
    int64_t least = std::numeric_limits<int64_t>::max();
    for (size_t i = 0; i < m_output_sizes.size(); ++i) {
        const auto size = static_cast<int64_t>(m_output_sizes[i]);
        // A size whose remainders' sum may not fit (twice its product with q) is no bound: the
        // closed form's S stands.
        if (size <= 0 || size > std::numeric_limits<int64_t>::max() / (2 * q)) { continue; }
        const int64_t past = static_cast<int64_t>(latencies[i]) + 1;
        const int64_t r = p % q;
        const int64_t t = past % size;
        int64_t remainders = 0;
        if (r != 0 || t != 0) { remainders = (r * size) + (t * q) > q * size ? 2 : 1; }
        least = std::min(least, (p / q) + (past / size) + remainders - 1);
    }
    if (least == std::numeric_limits<int64_t>::max()) { return; }
    m_early_return_structs = static_cast<size_t>(std::max<int64_t>(least, 1));
}

void LatencyCalculator::size_for_one_hop(const BlockGrid& grid, double pickup) {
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

    // Over a range, its grid's blocks beside the fixed timing above.
    if (m_is_range) {
        // Sums of the grid's blocks reach every position 1/G apart within a hop (G is their least
        // common denominator), so the adaptation is (G - 1)/G. An infeasible configuration is
        // capped at the batches of the largest block's burst.
        int64_t const cap =
            m_feasible ? 0 : std::max<int64_t>(ceil_div(ceil_div(grid.m_last, grid.m_hop), m_n), 1);
        int64_t grid_latency = std::numeric_limits<int64_t>::min();
        int64_t grid_structs = std::numeric_limits<int64_t>::min();
        // The worst case over the progression from `first` by the quantum up to `last`.
        const auto worst_over = [&](int64_t first, int64_t last) {
            int64_t latency = 0;
            int64_t structs = 0;
            grid_worst_case(first,
                            grid.m_quantum,
                            last,
                            grid.m_hop,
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
        worst_over(grid.m_first, grid.m_first);
        worst_over(grid.m_last, grid.m_last);
        if (grid.has_multiples()) { worst_over(grid.first_multiple(), grid.last_multiple()); }
        m_grid_hop = grid.m_hop;
        m_grid_numerator = (grid.m_hop - 1) + grid_latency;
        m_num_structs = static_cast<size_t>(
            std::max<int64_t>(static_cast<int64_t>(m_num_structs), grid_structs));
    }
}

void LatencyCalculator::size_for_block_sequences(const capi::CallAnchorHops& calls,
                                                 const BlockGrid& grid,
                                                 const TimeEstimate& periods,
                                                 const capi::Derived& derived,
                                                 double pickup) {
    // Every call's windows from an idle pool end within the call's own wait, at every block of the
    // grid: where each call collects what it formed before it returns, the next call (of the same
    // device period or a later one) finds the pool idle again, and the chunking's latency and slots
    // hold every sequence (inline execution, sized for no inference time, always). A call of such a
    // session waits for that (calls_collect_what_they_form(), InferenceManager::wait_for_block),
    // also where its block is deliverable sooner: one that returned then would leave windows in
    // flight that the next call of a burst host's period may need within its own, shorter wait. The
    // windows of a call run in ceil(c / n) batches of the slowest it holds, or one after the other
    // at their own estimates on one executor, the share hybrid's driver share forms
    // (largest_windows_share(), largest_hybrid_share()).
    const double own_share =
        m_calls_vary ? largest_windows_share(calls, grid, m_n, periods, derived, pickup).m_share
                     : largest_hybrid_share(grid, m_n, m_kappa, pickup);
    if (batch_delay(own_share, m_beta) == 0) {
        m_calls_collect_what_they_form = true;
        return;
    }

    // Else a burst host's sequences decide, in units of 1/U hops (U = G, or lcm(G, R) where the
    // calls vary: the units of size_for_varying_windows()), every time in the same units of the
    // hop's period. A window j is formed by a call that starts at most when the elements before it
    // arrived (fewer than R had waited), a_j <= O_j + W, W = U - 1, at the start of its device
    // period or after the calls before it in the period returned, and must be done when the first
    // call that needs it, A > Lambda U + O_j, has waited its own block's share b beta. Where
    // nothing ever waits (m_nothing_waits) W = 0: each window is formed by the call that brings its
    // first element, which starts at or before that element. The first call that needs the window
    // is one of the window's own period, which holds at most X: the latency must then hold the
    // period, Lambda U >= W + X (or, where a period holds one block, 2 M > X, the largest block
    // whose wait the window outlasts); or one of a later period, which starts at least the smallest
    // block M after the window's call and no earlier than X before the samples it brings: the time
    // between the two is at least Lambda U + 1 - W - Omega, Omega the most a period's blocks s up
    // to the call less its wait b beta can be, X - beta M where two blocks fit in a period (2 M <=
    // X), else (1 - beta) X. The window must be done by then: its own time and the pickup after its
    // start, or a queue of windows formed before it (a QueueBound, against beta M for its own
    // period and M + beta M for a later one).
    const int64_t units = m_calls_vary ? m_varying_units : grid.m_hop;
    const auto unit = static_cast<double>(units);
    const int64_t waiting_units = m_nothing_waits ? 0 : units - 1;
    const auto waiting = static_cast<double>(waiting_units);
    // U is a multiple of G: each unit of the grid is a whole number of these units.
    const int64_t units_per_grid_unit = units / grid.m_hop;
    const auto per_grid_unit = static_cast<double>(units_per_grid_unit);
    const BurstHost host{.m_largest = static_cast<double>(grid.m_last) * per_grid_unit,
                         .m_pickup = pickup * unit,
                         .m_parallel = static_cast<double>(m_n),
                         .m_unit = unit};
    const double smallest = static_cast<double>(grid.m_first) * per_grid_unit;
    const double own_wait = m_beta * smallest;
    const double later_wait = smallest + own_wait;
    const bool two_blocks_fit = grid.m_first <= grid.m_last - grid.m_first;
    const double burst =
        two_blocks_fit ? host.m_largest - own_wait : (1.0 - m_beta) * host.m_largest;
    // Each model of the pool that keeps up bounds the latency and the slots; the least of each is
    // taken. One window per hop: the lanes of equal windows, exact. Calls that vary in length
    // (D34): the windows a sequence can form, from the smallest a call forms (fewer than R wait,
    // a block brings at least floor(M) elements, a call forms one window unless it holds more
    // than the largest or the step passes the smallest) to the largest; equal windows at their
    // peak (a queue of shorter ones takes no longer), each window at its own estimate, and each
    // call's windows at their sum.
    double latency = std::numeric_limits<double>::infinity();
    double delay = std::numeric_limits<double>::infinity();
    // One model of the pool, evaluated against the wait of a call of the window's own period and of
    // a later one: the latency it needs and the delay it bounds, where it keeps up.
    const auto bound_by = [&](const auto& model) {
        const QueueBound own = model(own_wait);
        if (!own.m_keeps_up) { return; }
        double needed = waiting;
        // A queue that outlasts the smallest block's wait: a call of the window's own period may
        // need it, which the latency then holds (where a period holds one block, the largest whose
        // wait the window's delay outlasts).
        if (own.m_passes) {
            needed = std::max(needed,
                              waiting + (two_blocks_fit || !(m_beta > 0.0)
                                             ? host.m_largest
                                             : std::min(host.m_largest, own.m_delay / m_beta)));
        }
        // One that outlasts a smallest block and its wait: a call of a later period may.
        if (const QueueBound later = model(later_wait); later.m_passes) {
            needed = std::max(needed, waiting - 1.0 + burst + later.m_queue);
        }
        latency = std::min(latency, needed);
        delay = std::min(delay, own.m_delay);
    };
    if (!m_calls_vary) {
        const double time = m_kappa * unit;
        bound_by([&](double wait) { return lanes_of_equal_windows(host, wait, time, unit); });
    } else {
        const int64_t hop = calls.m_smallest;
        const auto fewest = static_cast<int64_t>(
            std::floor(static_cast<double>(grid.m_first) * static_cast<double>(hop) /
                       static_cast<double>(grid.m_hop)));
        const bool splits =
            calls.held(elements_brought(grid.m_last, grid.m_hop, hop)) > calls.m_largest ||
            calls.m_step > hop;
        const capi::CallAnchorHops formed{
            .m_smallest = splits ? hop : calls.next_hop(std::max(hop, fewest)),
            .m_step = calls.m_step,
            .m_largest = calls.m_largest};
        const capi::DerivedSpec* const anchor = capi::anchor_spec(derived);
        const int64_t overlap = anchor != nullptr ? anchor->m_overlap : 0;
        const double peak =
            unit * peak_between_hops(periods, derived, formed.m_smallest, formed.m_largest);
        const double shortest =
            unit * static_cast<double>(formed.m_smallest) / static_cast<double>(hop);
        const double ratio =
            periods.largest_per_hop(formed, overlap) * static_cast<double>(hop) / host.m_parallel;
        const double excess =
            unit / host.m_parallel *
            periods.largest_above(formed, overlap, host.m_parallel / static_cast<double>(hop));
        const double share = largest_windows_share(calls, grid, 1, periods, derived, 0.0).m_share;
        bound_by([&](double wait) { return lanes_of_equal_windows(host, wait, peak, shortest); });
        bound_by([&](double wait) { return windows_in_order(host, wait, peak, ratio, excess); });
        bound_by([&](double wait) { return calls_in_order(host, wait, peak, share); });
    }
    // No model keeps up: the pool falls behind the blocks themselves, which the closed forms flag
    // first (one window per hop keeps up on the lanes exactly where they do; where the calls vary,
    // a call's windows at their sum keep up wherever their batches on n lanes do, calls_in_order),
    // so no session is known to reach this return alone. The flag is set again all the same, the
    // burst the closed forms sized stands, and an unbounded latency must not reach the refusal
    // below.
    if (std::isinf(latency)) {
        m_feasible = false;
        return;
    }
    if (!(latency < static_cast<double>(k_max_grid_units))) {
        throw std::invalid_argument(
            "contract: the latency of the host blocks under this inference time is too large to "
            "represent.");
    }
    if (latency > waiting) {
        m_sequence_units = units;
        m_sequence_numerator = std::max(waiting_units, ceil_with_epsilon(latency));
    }
    // The windows formed and not yet collected: those formed after the first not done when the
    // last call collected, which started at most its delay before, a period and fewer than R
    // elements before that call's block: fewer than (2 X + delay + U - 1) / U windows of R. A
    // delay of at most the smallest block ends before the next period starts, so that only the
    // last call's period and the call's own block hold them: at most (2 X + U - 1) / U. Where
    // nothing ever waits the count keeps the U - 1 all the same: at most one slot more, memory
    // only.
    if (delay > 0.0) {
        const int64_t slots =
            delay <= smallest
                ? static_cast<int64_t>(std::floor(((2.0 * host.m_largest) + unit - 1.0) / unit))
                : ceil_with_epsilon(((2.0 * host.m_largest) + delay + unit - 1.0) / unit) - 1;
        m_sequence_structs = static_cast<size_t>(std::max<int64_t>(slots, 1));
    }
}

double LatencyCalculator::get_latency_hops() const {
    if (m_calls_vary) {
        return static_cast<double>(m_varying_numerator) / static_cast<double>(m_varying_units);
    }
    return static_cast<double>(m_latency_numerator) / static_cast<double>(m_rho.m_denominator);
}

double LatencyCalculator::get_latency_hops_over_grid() const {
    double const fixed = get_latency_hops();
    if (!m_is_range || m_calls_vary) { return fixed; }
    return std::max(fixed, static_cast<double>(m_grid_numerator) / static_cast<double>(m_grid_hop));
}

double LatencyCalculator::get_latency_hops_over_sequences() const {
    double const grid = get_latency_hops_over_grid();
    if (m_sequence_units == 0) { return grid; }
    return std::max(
        grid,
        static_cast<double>(m_sequence_numerator) / static_cast<double>(m_sequence_units));
}

std::vector<float> LatencyCalculator::get_output_latencies() const {
    double const hops = get_latency_hops_over_sequences();
    std::vector<float> result;
    result.reserve(m_output_sizes.size());
    for (size_t const output_size : m_output_sizes) {
        result.push_back(
            output_size > 0 ? static_cast<float>(static_cast<double>(output_size) * hops) : 0.f);
    }
    return result;
}

unsigned int LatencyCalculator::latency_samples(int64_t size,
                                                int64_t numerator,
                                                int64_t denominator) {
    if (denominator <= 0) { return 0; }  // no units: never one of the calculator's figures
    const int64_t common =
        std::max<int64_t>(LatencyCalculator::greatest_common_divisor(size, denominator), 1);
    const int64_t reduced_size = size / common;
    const int64_t reduced_denominator = denominator / common;
    long double samples = 0.0L;
    if (numerator == 0 || reduced_size <= INT64_MAX / numerator) {
        const int64_t exact = reduced_size * numerator / reduced_denominator;  // the floor
        samples = static_cast<long double>(exact);
    } else {
        samples =
            std::ceil(static_cast<long double>(reduced_size) * static_cast<long double>(numerator) /
                      static_cast<long double>(reduced_denominator));
    }
    if (samples > static_cast<long double>(std::numeric_limits<unsigned int>::max())) {
        throw std::invalid_argument(
            "contract: the latency of the host blocks under this inference time passes the "
            "largest a ring counts (2^32 - 1 samples).");
    }
    return static_cast<unsigned int>(samples);
}

std::vector<unsigned int> LatencyCalculator::get_synced_output_latencies() const {
    // floor(P_i Lambda) in exact integer arithmetic, for the fixed block, for the grid and for the
    // sequences of its blocks, each synchronized across the outputs; the largest per output.
    auto per_output = [&](int64_t numerator, int64_t denominator) {
        std::vector<unsigned int> latencies;
        latencies.reserve(m_output_sizes.size());
        for (size_t const output_size : m_output_sizes) {
            latencies.push_back(
                output_size > 0
                    ? latency_samples(static_cast<int64_t>(output_size), numerator, denominator)
                    : 0U);
        }
        return sync_latencies(latencies, m_output_sizes);
    };
    const auto raise_to = [](std::vector<unsigned int>& result,
                             const std::vector<unsigned int>& other) {
        for (size_t i = 0; i < result.size(); ++i) { result[i] = std::max(result[i], other[i]); }
    };
    // Calls that vary in length: the one bound over every block (size_for_varying_windows()).
    std::vector<unsigned int> result = m_calls_vary
                                           ? per_output(m_varying_numerator, m_varying_units)
                                           : per_output(m_latency_numerator, m_rho.m_denominator);
    if (m_is_range && !m_calls_vary) { raise_to(result, per_output(m_grid_numerator, m_grid_hop)); }
    if (m_sequence_units > 0) {
        raise_to(result, per_output(m_sequence_numerator, m_sequence_units));
    }
    return result;
}

size_t LatencyCalculator::get_num_structs() const {
    return std::max({m_num_structs, m_sequence_structs, m_early_return_structs});
}

size_t LatencyCalculator::get_num_structs_over_grid() const {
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

LatencyCalculator::BlockGrid LatencyCalculator::block_grid(const capi::Derived& derived,
                                                           const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0)) {
        throw std::invalid_argument(
            "LatencyCalculator: the anchor has no stream; the reference stream needs a "
            "Streamed tensor.");
    }
    if (!(hard.m_host_block_max > 0.0)) {
        throw std::invalid_argument("contract: host_block_max must be positive to count blocks.");
    }
    // The ends in hops, each the rational the latency recovers from a block (rationalize). A fixed
    // contract, an unset minimum and two ends a relative 1e-6 apart are one block, the largest,
    // whatever the quantum.
    const Rational last = rationalize(hard.m_host_block_max / hop);
    if (last.m_numerator <= 0) {
        throw std::invalid_argument("contract: host_block_max is too small to represent.");
    }
    const BlockGrid one_block{.m_first = last.m_numerator,
                              .m_quantum = last.m_numerator,
                              .m_last = last.m_numerator,
                              .m_hop = last.m_denominator};
    if (!(hard.m_host_block_min > 0.0 && hard.m_host_block_min < hard.m_host_block_max)) {
        return one_block;
    }
    const Rational first = rationalize(hard.m_host_block_min / hop);
    if (first.m_numerator == last.m_numerator && first.m_denominator == last.m_denominator) {
        return one_block;
    }
    // The quantum in hops: the declared one; else one anchor element, or host_block_min where that
    // is smaller (a control-rate range's fractional blocks), the multiples of its smallest block.
    // A declared quantum at or above the largest block has no multiple strictly between the ends:
    // the largest block stands for it (the same two blocks), so that no quantum of any finite size
    // is rationalised or scaled out of int64's range.
    const Rational element{.m_numerator = 1, .m_denominator = std::llround(hop)};
    Rational quantum = default_quantum_is_host_block_min(hard) ? first : element;
    if (hard.m_host_block_quantum >= hard.m_host_block_max) {
        quantum = last;
    } else if (hard.m_host_block_quantum > 0.0) {
        quantum = rationalize(hard.m_host_block_quantum / hop);
    }
    // The three on their least common denominator, at most k_max_grid_hop.
    if (first.m_numerator <= 0 || quantum.m_numerator <= 0) {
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
    // Every block and quantum lies at or below the largest block, so its bound bounds them all.
    if (last.m_numerator > k_max_grid_units / (units / last.m_denominator)) {
        throw std::invalid_argument(
            "contract: host_block_max is too large to count its blocks on their grid (above 2^48 "
            "steps); declare smaller blocks, or blocks and a quantum of smaller denominators.");
    }
    const auto in_units = [units](const Rational& value) {
        return value.m_numerator * (units / value.m_denominator);
    };
    const BlockGrid grid{.m_first = in_units(first),
                         .m_quantum = in_units(quantum),
                         .m_last = in_units(last),
                         .m_hop = units};
    // Ends that rationalise out of order are one block as well.
    if (grid.m_last <= grid.m_first) { return one_block; }
    return reduced_to_present_blocks(grid);
}

bool LatencyCalculator::default_quantum_is_host_block_min(const capi::HardContract& hard) noexcept {
    return !(hard.m_host_block_quantum > 0.0) && hard.m_host_block_min > 0.0 &&
           hard.m_host_block_min < 1.0;
}

double LatencyCalculator::inline_load_factor(const capi::Derived& derived,
                                             const capi::HardContract& hard) {
    return worst_inline_block(derived, hard).m_load;
}

double LatencyCalculator::inline_load_factor(const BlockGrid& grid) {
    return largest_inline_share(grid).m_share;
}

LatencyCalculator::InlineBlock LatencyCalculator::worst_inline_block(const capi::Derived& derived,
                                                                     const capi::HardContract& hard,
                                                                     const TimeEstimate& times) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0)) { return {.m_load = 0.0}; }
    // The estimate in hop periods, every figure scaled as hop_periods() scales a time.
    return inline_block_in_periods(derived, hard, times.scaled(hard.m_host_rate, 1000.0 * hop));
}

LatencyCalculator::InlineBlock LatencyCalculator::worst_inline_block(
    const capi::Derived& derived,
    const capi::HardContract& hard) {
    return inline_block_in_periods(derived, hard, TimeEstimate::flat(1.0));
}

double LatencyCalculator::real_time_factor(const capi::Derived& derived,
                                           const capi::HardContract& hard,
                                           const TimeEstimate& times) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0)) { return 0.0; }
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    if (!calls.varies()) {
        return hop_periods(derived,
                           hard,
                           times.at(capi::anchor_window_at(derived, calls.m_smallest)));
    }
    // The largest time per anchor element over the legal anchor hops a call runs, in hop periods:
    // the anchor's window at a hop is the hop and its overlap (capi::anchor_window_at, the anchor
    // following its own hop), which the closed form of largest_per_hop needs as one constant.
    const capi::DerivedSpec* const anchor = capi::anchor_spec(derived);
    return times.largest_per_hop(calls, anchor != nullptr ? anchor->m_overlap : 0) *
           hard.m_host_rate / 1000.0;
}

int64_t LatencyCalculator::most_inferences_per_call(const capi::Derived& derived,
                                                    const capi::HardContract& hard) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 0; }
    const auto samples = static_cast<int64_t>(std::ceil(hard.m_host_block_max - k_ceil_epsilon));
    // Calls that vary in length: the most windows a call of host_block_max forms.
    if (const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard); calls.varies()) {
        return calls.most_windows(samples);
    }
    return ceil_div(samples, static_cast<int64_t>(hop));
}

double LatencyCalculator::hybrid_driver_share(const capi::Derived& derived,
                                              const capi::HardContract& hard,
                                              uint32_t parallel,
                                              const TimeEstimate& times,
                                              double pickup_ms) {
    const double hop = anchor_hop(derived);
    if (!(hop >= 1.0) || !(hard.m_host_block_max > 0.0)) { return 0.0; }
    // A call of c hops over a block of b hops: its last batch ends ceil(c / k) inference times and
    // one pickup after the call, a share of its own block's period; where the calls vary in length
    // (D22) c is the call's windows, each at most the estimate's largest over them (D34). The
    // estimate in hop periods, every figure scaled as hop_periods() scales a time.
    const BlockGrid grid = block_grid(derived, hard);
    const auto k = static_cast<int64_t>(std::max<uint32_t>(parallel, 1));
    const TimeEstimate periods = times.scaled(hard.m_host_rate, 1000.0 * hop);
    const double pickup = hop_periods(derived, hard, pickup_ms);
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    if (calls.varies()) {
        return largest_windows_share(calls, grid, k, periods, derived, pickup).m_share;
    }
    return largest_hybrid_share(grid,
                                k,
                                periods.at(capi::anchor_window_at(derived, calls.m_smallest)),
                                pickup);
}

double LatencyCalculator::hybrid_driver_share(const capi::Derived& derived,
                                              const capi::HardContract& hard,
                                              uint32_t parallel,
                                              double time_ms,
                                              double pickup_ms) {
    return hybrid_driver_share(derived, hard, parallel, TimeEstimate::flat(time_ms), pickup_ms);
}

int64_t LatencyCalculator::hybrid_delay(const capi::Derived& derived,
                                        const capi::HardContract& hard,
                                        uint32_t parallel,
                                        const TimeEstimate& times,
                                        double pickup_ms) {
    // The calls after its own that a call's last batch is collected, the worst block's: the batch
    // delay is non-decreasing in the share.
    return batch_delay(hybrid_driver_share(derived, hard, parallel, times, pickup_ms),
                       std::max(hard.m_driver_ratio, 0.0));
}

int64_t LatencyCalculator::hybrid_delay(const capi::Derived& derived,
                                        const capi::HardContract& hard,
                                        uint32_t parallel,
                                        double time_ms,
                                        double pickup_ms) {
    return hybrid_delay(derived, hard, parallel, TimeEstimate::flat(time_ms), pickup_ms);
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
