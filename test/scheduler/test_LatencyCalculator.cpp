#include <anira/abi/enums.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "capi/handles.h"
#include "capi/validate.h"
#include "gtest/gtest.h"
#include "scheduler/LatencyCalculator.h"

using namespace anira;

// =============================================================================
// Building blocks: Rath & Geier, "Minimum required delay for realtime block size
// adaptation in digital audio signal processing", LAC 2026.
// =============================================================================

namespace {
// The PortAudio-style brute force the paper analyses (CalculateFrameShift): the largest
// remainder of any host block start below lcm(b, P) modulo the stream block.
int64_t brute_force_frame_shift(int64_t host_block, int64_t stream_block) {
    int64_t const lcm = LatencyCalculator::least_common_multiple(host_block, stream_block);
    int64_t result = 0;
    for (int64_t i = host_block; i < lcm; i += host_block) {
        result = std::max(result, i % stream_block);
    }
    return result;
}
}  // namespace

TEST(LatencyCalculatorAdaptation, MatchesThePapersTable) {
    // Table 1 of the paper, plus the exercise left to the reader (48, 128).
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(128, 128), 0);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(256, 64), 0);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(64, 256), 192);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(54, 90), 72);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(48, 128), 112);
}

TEST(LatencyCalculatorAdaptation, EqualsTheBruteForceLoopForEveryPair) {
    for (int64_t host_block = 1; host_block <= 96; ++host_block) {
        for (int64_t stream_block = 1; stream_block <= 96; ++stream_block) {
            EXPECT_EQ(LatencyCalculator::buffer_adaptation(host_block, stream_block),
                      brute_force_frame_shift(host_block, stream_block))
                << "host block " << host_block << ", stream block " << stream_block;
        }
    }
}

TEST(LatencyCalculatorAdaptation, FlexibleHostBlocksNeedOneSampleLessThanTheBlock) {
    EXPECT_EQ(LatencyCalculator::buffer_adaptation_flexible(1), 0);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation_flexible(90), 89);
    EXPECT_EQ(LatencyCalculator::buffer_adaptation_flexible(2048), 2047);
    // Coprime block sizes are the worst case of the fixed formula and reach the bound.
    EXPECT_EQ(LatencyCalculator::buffer_adaptation(55, 2048),
              LatencyCalculator::buffer_adaptation_flexible(2048));
}

TEST(LatencyCalculatorArithmetic, LcmDividesBeforeMultiplying) {
    // Issue M0.5 of the v3 architecture notes: a * b / gcd overflowed int once the product
    // passed 2^31. These products are far beyond that.
    EXPECT_EQ(LatencyCalculator::least_common_multiple(2'000'000, 2'000'001),
              int64_t{4'000'002'000'000});
    EXPECT_EQ(LatencyCalculator::least_common_multiple(int64_t{1} << 20, (int64_t{1} << 20) + 1),
              (int64_t{1} << 40) + (int64_t{1} << 20));
    EXPECT_EQ(LatencyCalculator::least_common_multiple(3'000'000, 6'000'000), 6'000'000);
    EXPECT_EQ(LatencyCalculator::least_common_multiple(0, 7), 0);
    EXPECT_EQ(LatencyCalculator::greatest_common_divisor(0, 7), 7);
    EXPECT_EQ(LatencyCalculator::greatest_common_divisor(1'000'000'007, 1'000'000'009), 1);
}

TEST(LatencyCalculatorArithmetic, BlockSamplesIsTheCeilingOfTheBlockOnTheStream) {
    const LatencyCalculator::Rational third{.m_numerator = 1, .m_denominator = 3};
    EXPECT_EQ(LatencyCalculator::block_samples(third, 3), 1U);
    EXPECT_EQ(LatencyCalculator::block_samples(third, 4), 2U);
    EXPECT_EQ(LatencyCalculator::block_samples(third, 0), 0U);
    const LatencyCalculator::Rational whole{.m_numerator = 75, .m_denominator = 32};
    EXPECT_EQ(LatencyCalculator::block_samples(whole, 256), 600U);
    EXPECT_EQ(LatencyCalculator::block_samples(whole, 3), 8U);
}

namespace {
// What the validator derives for a model of Streamed tensors without context: one input per
// entry of `inputs`, one output per entry of `outputs`, each of extents {1, max(hop, 1)} with
// one channel and the entry as its hop; the anchor is the first input.
capi::Derived streams(const std::vector<int64_t>& inputs, const std::vector<int64_t>& outputs) {
    const auto spec = [](int64_t hop) {
        capi::DerivedSpec derived;
        derived.m_dims = {1, std::max<int64_t>(hop, 1)};
        derived.m_window_used = hop;
        derived.m_hop = hop;
        derived.m_time_axis = 1;
        return derived;
    };
    capi::Derived derived;
    for (const int64_t hop : inputs) { derived.m_inputs.push_back(spec(hop)); }
    for (const int64_t hop : outputs) { derived.m_outputs.push_back(spec(hop)); }
    derived.m_anchor_is_input = true;
    derived.m_anchor_index = 0;
    return derived;
}

// The Hard half of a contract: blocks of `block` samples of the anchor's stream at `host_rate`
// (host_block_min half of it when `smaller`), a budget in ms and a driver ratio.
capi::HardContract hard_contract(double block,
                                 double host_rate,
                                 double budget_ms,
                                 double driver_ratio,
                                 bool smaller = false) {
    capi::HardContract hard;
    hard.m_host_block_max = block;
    hard.m_host_block_min = smaller ? block / 2.0 : block;
    hard.m_host_rate = host_rate;
    hard.m_budget = ANIRA_BUDGET_EXPLICIT;
    hard.m_budget_ms = budget_ms;
    hard.m_driver_ratio = driver_ratio;
    return hard;
}
}  // namespace

TEST(LatencyCalculatorArithmetic, RationalizeRecoversSmallDenominators) {
    auto const tenth = LatencyCalculator::rationalize(static_cast<double>(0.1f));
    EXPECT_EQ(tenth.m_numerator, 1);
    EXPECT_EQ(tenth.m_denominator, 10);
    auto const fine = LatencyCalculator::rationalize(25.0 / 512.0);
    EXPECT_EQ(fine.m_numerator, 25);
    EXPECT_EQ(fine.m_denominator, 512);
    auto const mixed = LatencyCalculator::rationalize(375.0 / 32.0);
    EXPECT_EQ(mixed.m_numerator, 375);
    EXPECT_EQ(mixed.m_denominator, 32);
    auto const control = LatencyCalculator::rationalize(1.0 / 256.0);
    EXPECT_EQ(control.m_numerator, 1);
    EXPECT_EQ(control.m_denominator, 256);
    auto const whole = LatencyCalculator::rationalize(2048.0);
    EXPECT_EQ(whole.m_numerator, 2048);
    EXPECT_EQ(whole.m_denominator, 1);
    auto const thirds = LatencyCalculator::rationalize(static_cast<double>(1706.6667f) / 1024.0);
    EXPECT_EQ(thirds.m_numerator, 5);
    EXPECT_EQ(thirds.m_denominator, 3);
}

// =============================================================================
// The closed forms against an exact event simulation of the scheduler
// =============================================================================

namespace {
// Everything in integer time units so the oracle has no rounding: sample rate 8000 Hz and
// max_inference_time = inference_samples / 8 ms make the inference time an integer number
// of reference samples, and so the pickup; the host block is p/q hops; the blocking wait is a
// quarter multiple of a block. Time unit: 1 / (4 R p) host blocks.
struct OracleCase {
    int64_t m_p;                  // host block in hops, numerator
    int64_t m_q;                  // host block in hops, denominator (power of two, or q | p R)
    int64_t m_reference;          // reference (input) hop R
    int64_t m_inference_samples;  // inference time in reference samples
    int64_t m_beta_quarters;      // blocking ratio * 4
    unsigned int m_n;             // parallel processors
    std::vector<size_t> m_output_sizes;
    int64_t m_pickup_samples;  // an idle processor's pickup in reference samples
};

struct OracleResult {
    std::vector<unsigned int> m_latency;
    size_t m_num_structs = 0;
};

OracleResult simulate(const OracleCase& c) {
    int64_t const unit = 4 * c.m_reference * c.m_p;               // one host block in time units
    int64_t const inference = 4 * c.m_inference_samples * c.m_q;  // tau in time units
    int64_t const pickup = 4 * c.m_pickup_samples * c.m_q;        // tau_mu in time units
    int64_t const wait = c.m_reference * c.m_p * c.m_beta_quarters;
    int64_t const blocks = 60 * c.m_q + 40 * (inference / unit + 1) + (pickup / unit) + 41;

    std::vector<int64_t> departures;
    size_t collected = 0;
    size_t structs = 0;
    std::vector<int64_t> latency(c.m_output_sizes.size(), 0);
    for (int64_t k = 0; k < blocks; ++k) {
        // Submissions of callback k: every hop completed by the input pushed so far. A job that
        // finds a processor idle starts a pickup after its submission, one that waits for a busy
        // processor starts when that one is done.
        auto const arrived = static_cast<size_t>((k + 1) * c.m_p / c.m_q);
        while (departures.size() < arrived) {
            size_t const j = departures.size();
            int64_t start = (k * unit) + pickup;
            if (j >= c.m_n) { start = std::max(start, departures[j - c.m_n]); }
            departures.push_back(start + inference);
        }
        structs = std::max(structs, arrived - collected);
        // Collection at k + beta, in submission order.
        while (collected < departures.size() && departures[collected] <= k * unit + wait) {
            ++collected;
        }
        // The host pops whole samples once accumulated (floor), the ring must cover them.
        for (size_t i = 0; i < c.m_output_sizes.size(); ++i) {
            auto const size = static_cast<int64_t>(c.m_output_sizes[i]);
            if (size == 0) { continue; }
            int64_t const pops = (k + 1) * c.m_p * size / c.m_q;
            latency[i] = std::max(latency[i], pops - size * static_cast<int64_t>(collected));
        }
    }
    OracleResult result;
    for (int64_t const value : latency) {
        result.m_latency.push_back(static_cast<unsigned int>(value));
    }
    result.m_num_structs = structs;
    return result;
}

capi::Derived make_derived(const OracleCase& c) {
    std::vector<int64_t> outputs;
    outputs.reserve(c.m_output_sizes.size());
    for (size_t const size : c.m_output_sizes) { outputs.push_back(static_cast<int64_t>(size)); }
    return streams({c.m_reference}, outputs);
}

capi::HardContract make_hard(const OracleCase& c, bool smaller = false) {
    // p R / q reference samples per host block, the inference time in ms at 8000 Hz.
    return hard_contract(static_cast<double>(c.m_p * c.m_reference) / static_cast<double>(c.m_q),
                         8000.0,
                         static_cast<double>(c.m_inference_samples) / 8.0,
                         static_cast<double>(c.m_beta_quarters) / 4.0,
                         smaller);
}

// The pickup in ms at 8000 Hz.
double pickup_ms_of(const OracleCase& c) {
    return static_cast<double>(c.m_pickup_samples) / 8.0;
}

// The calculator of a case over `hard`: its instances, the contract's budget and the case's
// pickup.
LatencyCalculator calculator_of(const capi::Derived& derived,
                                const capi::HardContract& hard,
                                const OracleCase& c) {
    return {derived, hard, c.m_n, hard.m_budget_ms, pickup_ms_of(c)};
}

// The calculator at the contract's own budget and no pickup.
LatencyCalculator at_contract(const capi::Derived& derived,
                              const capi::HardContract& hard,
                              uint32_t num_instances) {
    return {derived, hard, num_instances, hard.m_budget_ms, 0.0};
}

// The timings of the oracle (block, reference hop, inference time, driver ratio, instances,
// pickup), each without outputs. The pickups: none, one sample, and 27, which lifts an inference
// of 37 samples to a whole hop of 64 (an edge) and 777 past 12 hops of 64.
std::vector<OracleCase> oracle_timings() {
    std::vector<OracleCase> timings;
    std::vector<std::pair<int64_t, int64_t>> const blocks{{1, 1},
                                                          {2, 1},
                                                          {3, 1},
                                                          {5, 2},
                                                          {1, 2},
                                                          {1, 8},
                                                          {7, 4},
                                                          {13, 1},
                                                          {75, 32},
                                                          {25, 512}};
    for (auto const& [p, q] : blocks) {
        for (int64_t const reference : {int64_t{1}, int64_t{64}, int64_t{512}}) {
            if ((p * reference) % q != 0 && (q & (q - 1)) != 0) { continue; }
            for (int64_t const inference_samples :
                 {int64_t{1}, int64_t{37}, int64_t{64}, int64_t{200}, int64_t{777}}) {
                for (int64_t const beta_quarters :
                     {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{4}}) {
                    for (unsigned int const n : {1U, 2U, 3U}) {
                        for (int64_t const pickup_samples : {int64_t{0}, int64_t{1}, int64_t{27}}) {
                            timings.push_back(OracleCase{.m_p = p,
                                                         .m_q = q,
                                                         .m_reference = reference,
                                                         .m_inference_samples = inference_samples,
                                                         .m_beta_quarters = beta_quarters,
                                                         .m_n = n,
                                                         .m_output_sizes = {},
                                                         .m_pickup_samples = pickup_samples});
                        }
                    }
                }
            }
        }
    }
    return timings;
}

// Every timing with one Streamed output of hop 1, R or 3 R.
std::vector<OracleCase> oracle_cases() {
    std::vector<OracleCase> cases;
    for (OracleCase const& timing : oracle_timings()) {
        auto const reference = static_cast<size_t>(timing.m_reference);
        for (std::vector<size_t> const& outputs : {std::vector<size_t>{1},
                                                   std::vector<size_t>{reference},
                                                   std::vector<size_t>{3 * reference}}) {
            OracleCase c = timing;
            c.m_output_sizes = outputs;
            cases.push_back(c);
        }
    }
    return cases;
}

// Output sets of several Streamed outputs for a reference hop R: equal hops, hops whose gcd is R
// (R and 3 R, 2 R and 3 R), coprime hops (2 R and 2 R + 1), hops whose gcd is neither (4 R + 4
// and 6 R: 2, 4 and 12 for R = 1, 64 and 512), three outputs, and a Static output between two
// streams.
std::vector<std::vector<size_t>> several_streamed_outputs(int64_t reference) {
    auto const r = static_cast<size_t>(reference);
    return {{r, r},
            {r, 3 * r},
            {2 * r, 3 * r},
            {2 * r, 2 * r + 1},
            {4 * r + 4, 6 * r},
            {1, r, 3 * r},
            {3 * r, 0, 2 * r}};
}

// The least coherent latencies at or above `floors`, by search and without a gcd: coherent means
// every Streamed output is delayed by the same time, x / P_first hops for the first Streamed
// output's figure x. x counts up from that output's floor until every Streamed output's figure
// P_i x / P_first is a whole number of samples at or above its own floor. 0 for an output of hop
// 0.
std::vector<unsigned int> least_coherent(const std::vector<unsigned int>& floors,
                                         const std::vector<size_t>& hops) {
    std::vector<unsigned int> result(hops.size(), 0U);
    auto const first = static_cast<size_t>(
        std::ranges::find_if(hops, [](size_t hop) { return hop > 0; }) - hops.begin());
    if (first == hops.size()) { return result; }
    auto const first_hop = static_cast<int64_t>(hops[first]);
    for (int64_t x = floors[first];; ++x) {
        bool coherent = true;
        for (size_t i = 0; i < hops.size() && coherent; ++i) {
            if (hops[i] == 0) { continue; }
            int64_t const scaled = static_cast<int64_t>(hops[i]) * x;
            coherent = scaled % first_hop == 0 && scaled / first_hop >= floors[i];
        }
        if (!coherent) { continue; }
        for (size_t i = 0; i < hops.size(); ++i) {
            result[i] = static_cast<unsigned int>(static_cast<int64_t>(hops[i]) * x / first_hop);
        }
        return result;
    }
}

std::string describe(const OracleCase& c) {
    std::ostringstream text;
    text << "block " << c.m_p << "/" << c.m_q << " hops, R " << c.m_reference << ", inference "
         << c.m_inference_samples << " samples, pickup " << c.m_pickup_samples << " samples, beta "
         << c.m_beta_quarters << "/4, n " << c.m_n << ", outputs "
         << ::testing::PrintToString(c.m_output_sizes);
    return text.str();
}

// floor(P_i Lambda) per output in exact integer arithmetic: Lambda as its numerator over q.
std::vector<unsigned int> floors_of(const LatencyCalculator& calculator,
                                    const std::vector<size_t>& hops) {
    int64_t const q = calculator.get_block_hops().m_denominator;
    auto const numerator =
        static_cast<int64_t>(std::llround(calculator.get_latency_hops() * static_cast<double>(q)));
    std::vector<unsigned int> floors;
    floors.reserve(hops.size());
    for (size_t const hop : hops) {
        floors.push_back(static_cast<unsigned int>(static_cast<int64_t>(hop) * numerator / q));
    }
    return floors;
}
}  // namespace

TEST(LatencyCalculatorClosedForm, EqualsTheEventSimulationForFixedBlocks) {
    size_t checked = 0;
    size_t moved_by_pickup = 0;
    for (OracleCase const& c : oracle_cases()) {
        capi::Derived const derived = make_derived(c);
        LatencyCalculator const calculator = calculator_of(derived, make_hard(c), c);
        // kappa = inference_samples / R hop periods; the queue is unbounded from n on, whatever
        // the pickup, which costs no throughput.
        if (!calculator.is_feasible()) {
            EXPECT_GE(
                static_cast<double>(c.m_inference_samples) / static_cast<double>(c.m_reference),
                static_cast<double>(c.m_n));
            continue;
        }
        EXPECT_LT(static_cast<double>(c.m_inference_samples) / static_cast<double>(c.m_reference),
                  static_cast<double>(c.m_n))
            << describe(c);
        OracleResult const oracle = simulate(c);
        EXPECT_EQ(calculator.get_synced_output_latencies(), oracle.m_latency) << describe(c);
        EXPECT_EQ(calculator.get_num_structs(), oracle.m_num_structs) << describe(c);
        if (c.m_pickup_samples > 0) {
            OracleCase without = c;
            without.m_pickup_samples = 0;
            if (simulate(without).m_latency != oracle.m_latency) { ++moved_by_pickup; }
        }
        ++checked;
    }
    EXPECT_GT(checked, 500u);
    EXPECT_GT(moved_by_pickup, 100u) << "the cases must include latencies the pickup moves";
}

// Several Streamed outputs, of equal and of unequal hops. The simulation sizes every output on its
// own, so it checks the premise of the synchronization: every output, whatever its hop, is safe at
// its own floor(P_i Lambda), and needs no more. The synchronized figures must be the least
// coherent ones at or above those (found by search, not by the gcd), never below any of them.
TEST(LatencyCalculatorClosedForm, EqualsTheEventSimulationForSeveralStreamedOutputs) {
    size_t checked = 0;
    size_t raised = 0;
    size_t off_whole_hops = 0;
    for (OracleCase const& timing : oracle_timings()) {
        for (std::vector<size_t> const& outputs : several_streamed_outputs(timing.m_reference)) {
            OracleCase c = timing;
            c.m_output_sizes = outputs;
            capi::Derived const derived = make_derived(c);
            LatencyCalculator const calculator = calculator_of(derived, make_hard(c), c);
            if (!calculator.is_feasible()) { continue; }
            OracleResult const oracle = simulate(c);
            EXPECT_EQ(floors_of(calculator, outputs), oracle.m_latency) << describe(c);
            std::vector<unsigned int> const synced = calculator.get_synced_output_latencies();
            EXPECT_EQ(synced, least_coherent(oracle.m_latency, outputs)) << describe(c);
            ASSERT_EQ(synced.size(), outputs.size());
            bool whole_hops = true;
            for (size_t i = 0; i < outputs.size(); ++i) {
                EXPECT_GE(synced[i], oracle.m_latency[i]) << describe(c) << ", output " << i;
                if (outputs[i] > 0 && synced[i] % outputs[i] != 0) { whole_hops = false; }
            }
            if (synced != oracle.m_latency) { ++raised; }
            if (!whole_hops) { ++off_whole_hops; }
            ++checked;
        }
    }
    EXPECT_GT(checked, 1000u);
    EXPECT_GT(raised, 100u) << "the cases must include outputs the synchronization raises";
    EXPECT_GT(off_whole_hops, 100u) << "and coherent figures below a whole number of hops";
}

TEST(LatencyCalculatorClosedForm, InfeasibleConfigIsFlagged) {
    // 2 hops of work per hop on 2 processors: the pool cannot keep up.
    OracleCase const c{.m_p = 1,
                       .m_q = 1,
                       .m_reference = 64,
                       .m_inference_samples = 128,
                       .m_beta_quarters = 0,
                       .m_n = 2,
                       .m_output_sizes = {64},
                       .m_pickup_samples = 0};
    capi::Derived const derived = make_derived(c);
    EXPECT_FALSE(at_contract(derived, make_hard(c), c.m_n).is_feasible());
    OracleCase fine = c;
    fine.m_inference_samples = 127;
    capi::Derived const fine_derived = make_derived(fine);
    EXPECT_TRUE(at_contract(fine_derived, make_hard(fine), fine.m_n).is_feasible());
    // The pickup delays a job's start and takes no processor time: any pickup leaves the
    // feasibility to the inference time.
    EXPECT_TRUE(LatencyCalculator(fine_derived, make_hard(fine), fine.m_n, 127.0 / 8.0, 1000.0)
                    .is_feasible());
}

namespace {
// The brute force of the smaller-block grid: every block of j = 1 .. floor(rho H) samples of the
// finest stream (hop H) as a fixed host block, at the case's pickup; the largest inference term
// (latency minus its own adaptation (q_j - 1) / q_j, as a numerator over H) and the largest slot
// count.
struct GridWorstCase {
    int64_t m_inference_numerator = 0;
    size_t m_num_structs = 0;
};

GridWorstCase brute_force_grid(const capi::Derived& derived,
                               const OracleCase& c,
                               int64_t grid_hop) {
    GridWorstCase worst;
    int64_t const max_block = c.m_p * grid_hop / c.m_q;
    EXPECT_GE(max_block, 1);
    for (int64_t j = 1; j <= max_block; ++j) {
        capi::HardContract const host =
            hard_contract(static_cast<double>(j * c.m_reference) / static_cast<double>(grid_hop),
                          8000.0,
                          static_cast<double>(c.m_inference_samples) / 8.0,
                          static_cast<double>(c.m_beta_quarters) / 4.0);
        LatencyCalculator const fixed = calculator_of(derived, host, c);
        auto const rho = fixed.get_block_hops();
        EXPECT_EQ(grid_hop % rho.m_denominator, 0);
        auto const numerator = static_cast<int64_t>(
            std::llround(fixed.get_latency_hops() * static_cast<double>(rho.m_denominator)));
        worst.m_inference_numerator =
            std::max(worst.m_inference_numerator,
                     (numerator - (rho.m_denominator - 1)) * (grid_hop / rho.m_denominator));
        worst.m_num_structs = std::max(worst.m_num_structs, fixed.get_num_structs());
    }
    return worst;
}
}  // namespace

TEST(LatencyCalculatorClosedForm, SmallerBuffersEqualTheMaximumOverEveryBlockSize) {
    // The breakpoint evaluation against a brute force over the whole block grid j / H.
    size_t checked = 0;
    for (OracleCase const& c : oracle_cases()) {
        if (c.m_reference != 64 || c.m_output_sizes[0] > 64) { continue; }
        // The brute force sweeps whole-sample blocks of the finest stream, so the largest
        // host block must itself be one of them.
        if ((c.m_p * 64) % c.m_q != 0) { continue; }
        capi::Derived const derived = make_derived(c);
        LatencyCalculator const smaller = calculator_of(derived, make_hard(c, true), c);
        if (!smaller.is_feasible()) { continue; }

        auto const grid_hop = static_cast<int64_t>(std::max<size_t>(c.m_output_sizes[0], 64));
        GridWorstCase const worst = brute_force_grid(derived, c, grid_hop);
        int64_t const expected_numerator = (grid_hop - 1) + worst.m_inference_numerator;
        auto const size = static_cast<int64_t>(c.m_output_sizes[0]);
        auto const expected = static_cast<unsigned int>(size * expected_numerator / grid_hop);
        EXPECT_EQ(smaller.get_synced_output_latencies()[0], expected) << describe(c);
        EXPECT_EQ(smaller.get_num_structs(), worst.m_num_structs) << describe(c);
        EXPECT_NEAR(smaller.get_latency_hops_smaller_buffers(),
                    static_cast<double>(expected_numerator) / static_cast<double>(grid_hop),
                    1e-9);
        ++checked;
    }
    EXPECT_GT(checked, 100u);
}

// Several Streamed outputs under smaller blocks: every output's own figure is the larger of the
// fixed block's floor(P_i Lambda) and the grid's floor(P_i Lambda'), the grid's hop H the largest
// of every stream; the synchronized figures are the least coherent ones at or above those.
TEST(LatencyCalculatorClosedForm, SmallerBuffersSynchronizeSeveralStreamedOutputs) {
    size_t checked = 0;
    for (OracleCase const& timing : oracle_timings()) {
        if (timing.m_reference != 64 || (timing.m_p * 64) % timing.m_q != 0) { continue; }
        for (std::vector<size_t> const& outputs : {std::vector<size_t>{64, 64},
                                                   std::vector<size_t>{64, 16},
                                                   std::vector<size_t>{48, 64},
                                                   std::vector<size_t>{1, 64, 40},
                                                   std::vector<size_t>{64, 0, 24}}) {
            OracleCase c = timing;
            c.m_output_sizes = outputs;
            capi::Derived const derived = make_derived(c);
            LatencyCalculator const smaller = calculator_of(derived, make_hard(c, true), c);
            if (!smaller.is_feasible()) { continue; }
            LatencyCalculator const fixed = calculator_of(derived, make_hard(c), c);

            int64_t const grid_hop = 64;
            int64_t const grid_numerator =
                (grid_hop - 1) + brute_force_grid(derived, c, grid_hop).m_inference_numerator;
            std::vector<unsigned int> floors = floors_of(fixed, outputs);
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto const grid_floor = static_cast<unsigned int>(static_cast<int64_t>(outputs[i]) *
                                                                  grid_numerator / grid_hop);
                floors[i] = std::max(floors[i], grid_floor);
            }
            EXPECT_EQ(smaller.get_synced_output_latencies(), least_coherent(floors, outputs))
                << describe(c);
            ++checked;
        }
    }
    EXPECT_GT(checked, 100u);
}

TEST(LatencyCalculatorClosedForm, LargeSmallerBufferSweepIsImmediate) {
    // Issue M0.5 of the v3 architecture notes: the former countdown on_quantum a float from the
    // greatest relative block size down to 1 and stalled above 2^24. This block is 2^25
    // samples of a 1-sample control input; the closed form evaluates a handful of
    // breakpoints instead.
    capi::Derived const derived = streams({1}, {1});
    capi::HardContract const host =
        hard_contract(static_cast<double>(int64_t{1} << 25), 8000.0, 1.0, 0.0, true);
    LatencyCalculator const calculator = at_contract(derived, host, 2);
    EXPECT_EQ(calculator.get_block_hops().m_numerator, int64_t{1} << 25);
    EXPECT_EQ(calculator.get_block_hops().m_denominator, 1);
    EXPECT_TRUE(std::isfinite(calculator.get_latency_hops_smaller_buffers()));
    EXPECT_GE(calculator.get_latency_hops_smaller_buffers(), calculator.get_latency_hops());
}

TEST(LatencyCalculatorClosedForm, LatencyIsUniformInHopsAcrossOutputs) {
    // Two outputs of different hop: the float latency is P_i * Lambda for both.
    capi::Derived const derived = streams({256}, {2048, 3});
    LatencyCalculator const calculator =
        at_contract(derived, hard_contract(600.0, 8000.0, 7.0, 0.0), 2);
    std::vector<float> const latencies = calculator.get_output_latencies();
    ASSERT_EQ(latencies.size(), 2u);
    double const hops = calculator.get_latency_hops();
    EXPECT_NEAR(latencies[0], 2048.0 * hops, 1e-3);
    EXPECT_NEAR(latencies[1], 3.0 * hops, 1e-3);
    // Buffer adaptation of the first output: 600/256 = 75/32 hops, so 31/32 of a hop.
    EXPECT_GE(hops, 31.0 / 32.0);
}

// Issue #235: only Streamed outputs are synchronized. A non-streamed output (a Static value, the
// output half of a State pair: hop 0) has nothing to align, so beside one Streamed output it must
// not round that output's latency up to whole hops; the result keeps one entry per output.
TEST(LatencyCalculatorSync, OnlyStreamedOutputsAreSynchronized) {
    using Latencies = std::vector<unsigned int>;
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560, 0}, {2048, 0}), (Latencies{2560, 0}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({0, 2560}, {0, 2048}), (Latencies{0, 2560}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({0, 2560, 0}, {0, 2048, 0}),
              (Latencies{0, 2560, 0}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560}, {2048}), (Latencies{2560}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({0, 0}, {0, 0}), (Latencies{0, 0}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({}, {}), Latencies{});
    // Two Streamed outputs of coprime hops (2048 and 3: g = 1) meet at a whole number of hops,
    // a State output beside them at 0: k = max(ceil(2560 / 2048), ceil(3 / 3)) = 2 hops.
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560, 3, 0}, {2048, 3, 0}),
              (Latencies{4096, 6, 0}));
}

// Several Streamed outputs meet on the grid of 1/g hops, g the gcd of their hops: k/g hops are a
// whole number of samples of every output, and k = max_i ceil(g L_i / P_i) is the least such
// delay at or above every output's own figure. The former rule raised them to a whole number of
// hops (in brackets), up to a hop more.
TEST(LatencyCalculatorSync, StreamedOutputsMeetOnTheGcdGrid) {
    using Latencies = std::vector<unsigned int>;
    // Equal hops at Lambda = 1.25: g = 2048, already coherent [4096, 4096].
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560, 2560}, {2048, 2048}),
              (Latencies{2560, 2560}));
    // Hops 2048 and 512 at Lambda = 1.3: g = 512, k = max(ceil(665.5), 665) = 666 [4096, 1024].
    EXPECT_EQ(LatencyCalculator::sync_latencies({2662, 665}, {2048, 512}), (Latencies{2664, 666}));
    // Coprime hops 3 and 2 at Lambda = 1.5: g = 1 is the whole hop, k = 2 [6, 4].
    EXPECT_EQ(LatencyCalculator::sync_latencies({4, 3}, {3, 2}), (Latencies{6, 4}));
    // A Static output between the streams aligns nothing and reports 0 [4096, 0, 1024].
    EXPECT_EQ(LatencyCalculator::sync_latencies({2662, 0, 665}, {2048, 0, 512}),
              (Latencies{2664, 0, 666}));
}

// The same formula covers the edge cases, with no branch of its own: one Streamed output has
// g = P and k = L, so its floor passes unchanged, also off a whole hop and beside non-streamed
// outputs; without a Streamed output every entry is 0, whatever figure it was given.
TEST(LatencyCalculatorSync, OneStreamedOutputKeepsItsFloorAndNoneReportsZero) {
    using Latencies = std::vector<unsigned int>;
    // Hop 2048 at Lambda = 1.25.
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560}, {2048}), (Latencies{2560}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({2560, 0}, {2048, 0}), (Latencies{2560, 0}));
    // Hop 3 at Lambda = 1.5 (floor 4), after a Static output and before a State output.
    EXPECT_EQ(LatencyCalculator::sync_latencies({0, 4, 0}, {0, 3, 0}), (Latencies{0, 4, 0}));
    // Hop 1 and a figure of zero.
    EXPECT_EQ(LatencyCalculator::sync_latencies({0}, {1}), (Latencies{0}));
    // No Streamed output: g = 0 never divides, every entry is 0.
    EXPECT_EQ(LatencyCalculator::sync_latencies({5, 7}, {0, 0}), (Latencies{0, 0}));
    EXPECT_EQ(LatencyCalculator::sync_latencies({}, {}), Latencies{});
}

// Over random hop sets (with Static outputs among them) and random Lambda, and over arbitrary
// per-output figures: the result is coherent (result_i P_j == result_j P_i), at or above every
// figure, and the least such vector (least_coherent searches for it without a gcd).
TEST(LatencyCalculatorSync, TheResultIsTheLeastCoherentFigure) {
    std::mt19937 random(235);
    std::uniform_int_distribution<size_t> hop_of(1, 2048);
    std::uniform_int_distribution<int> count_of(1, 4);
    std::uniform_int_distribution<int> percent(0, 99);
    std::uniform_int_distribution<int64_t> denominator_of(1, 600);
    size_t raised = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<size_t> hops;
        int const count = count_of(random);
        while (std::ranges::count_if(hops, [](size_t hop) { return hop > 0; }) < count) {
            hops.push_back(percent(random) < 15 ? 0 : hop_of(random));
        }
        // Even trials: one Lambda = numerator / denominator for every output, floor(P_i Lambda).
        // Odd trials: an arbitrary figure per output, up to four of its hops.
        int64_t const denominator = denominator_of(random);
        int64_t const numerator =
            std::uniform_int_distribution<int64_t>(0, 4 * denominator)(random);
        std::vector<unsigned int> latencies;
        for (size_t const hop : hops) {
            auto const p = static_cast<int64_t>(hop);
            int64_t const figure = trial % 2 == 0
                                       ? p * numerator / denominator
                                       : std::uniform_int_distribution<int64_t>(0, 4 * p)(random);
            latencies.push_back(static_cast<unsigned int>(figure));
        }
        std::vector<unsigned int> const result = LatencyCalculator::sync_latencies(latencies, hops);
        ASSERT_EQ(result.size(), hops.size());
        for (size_t i = 0; i < hops.size(); ++i) {
            if (hops[i] == 0) {
                EXPECT_EQ(result[i], 0u);
                continue;
            }
            EXPECT_GE(result[i], latencies[i]) << "trial " << trial << ", output " << i;
            for (size_t j = 0; j < hops.size(); ++j) {
                EXPECT_EQ(static_cast<int64_t>(result[i]) * static_cast<int64_t>(hops[j]),
                          static_cast<int64_t>(result[j]) * static_cast<int64_t>(hops[i]))
                    << "trial " << trial << ", outputs " << i << " and " << j;
            }
        }
        EXPECT_EQ(result, least_coherent(latencies, hops))
            << "trial " << trial << ", hops " << ::testing::PrintToString(hops) << ", latencies "
            << ::testing::PrintToString(latencies);
        if (result != latencies) { ++raised; }
    }
    EXPECT_GT(raised, 500u) << "the trials must include figures the synchronization raises";
}

// The workshop's stateful model (#235): hop 2048 under host blocks of 512 at 44.1 kHz with a
// 20 ms budget is Lambda = 3/4 + 2/4 = 1.25 hops = 2560 samples; its State output must not
// round that to 2 hops (4096). The internal latency of 2224 makes the reported 4784, not 6320
// (test_SessionElement's AStateOutputBesideOneStreamedOutputKeepsItsLatency).
TEST(LatencyCalculatorClosedForm, AStateOutputDoesNotRoundTheStreamedLatency) {
    capi::HardContract const host = hard_contract(512.0, 44100.0, 20.0, 0.0);
    LatencyCalculator const stateful = at_contract(streams({2048}, {2048, 0}), host, 1);
    EXPECT_DOUBLE_EQ(stateful.get_latency_hops(), 1.25);
    EXPECT_EQ(stateful.get_synced_output_latencies(), (std::vector<unsigned int>{2560, 0}));
    LatencyCalculator const state_first = at_contract(streams({2048}, {0, 2048}), host, 1);
    EXPECT_EQ(state_first.get_synced_output_latencies(), (std::vector<unsigned int>{0, 2560}));
    // Two Streamed outputs of the same hop are coherent at 1.25 hops already: the
    // synchronization keeps 2560 (whole hops raised both to 4096).
    LatencyCalculator const two_streams = at_contract(streams({2048}, {2048, 2048, 0}), host, 1);
    EXPECT_EQ(two_streams.get_synced_output_latencies(),
              (std::vector<unsigned int>{2560, 2560, 0}));
}

// The closed form against the event simulation with a non-streamed output beside the Streamed
// one: the simulation never aligns anything, so wherever Lambda is not a whole number of hops
// a synchronization triggered by the second output would show here.
TEST(LatencyCalculatorClosedForm, EqualsTheEventSimulationBesideAStateOutput) {
    size_t checked = 0;
    size_t fractional = 0;
    for (OracleCase c : oracle_cases()) {
        c.m_output_sizes.push_back(0);
        capi::Derived const derived = make_derived(c);
        LatencyCalculator const calculator = calculator_of(derived, make_hard(c), c);
        if (!calculator.is_feasible()) { continue; }
        OracleResult const oracle = simulate(c);
        ASSERT_EQ(oracle.m_latency.size(), 2u);
        EXPECT_EQ(oracle.m_latency[1], 0u);
        EXPECT_EQ(calculator.get_synced_output_latencies(), oracle.m_latency) << describe(c);
        if (oracle.m_latency[0] % c.m_output_sizes[0] != 0) { ++fractional; }
        ++checked;
    }
    EXPECT_GT(checked, 500u);
    EXPECT_GT(fractional, 100u) << "the cases must include latencies of a fractional hop count";
}

TEST(LatencyCalculatorClosedForm, RejectsEmptyHostBlocks) {
    capi::Derived const derived = streams({2048}, {2048});
    EXPECT_THROW(at_contract(derived, capi::HardContract{}, 2), std::invalid_argument);
    EXPECT_THROW(at_contract(derived, hard_contract(2048.0, 0.0, 40.0, 0.0), 2),
                 std::invalid_argument);
}

TEST(LatencyCalculatorClosedForm, RejectsAnAnchorWithoutAStream) {
    capi::Derived derived = streams({2048}, {2048});
    derived.m_inputs[0].m_hop = 0;  // the anchor as a Static tensor
    EXPECT_THROW(at_contract(derived, hard_contract(2048.0, 48000.0, 40.0, 0.0), 2),
                 std::invalid_argument);
}

// The budget a MEASURED prepare sizes the session for before its pass lies above the sizing's
// tolerance for an instant inference, whatever the clock's step: it sizes the session as a figure
// of a microsecond does (a pass never measures less), where a budget below the tolerance sizes it
// as no inference time does. Sized at one clock step, a clock stepping finer than the tolerance
// (10.7 ns at 512 samples of 48 kHz) moved the entry count of every pass and prepared the user
// code twice.
TEST(LatencyCalculatorClosedForm, ThePassSizingLiesAboveTheInstantTolerance) {
    capi::Derived const derived = streams({512}, {512});
    capi::HardContract const hard = hard_contract(512.0, 48000.0, 0.0, 0.0);
    double const tolerance_ms = 1e-6 * 1000.0 * 512.0 / 48000.0;
    double const sizing_ms = LatencyCalculator::pass_sizing_ms(hard);
    EXPECT_GT(sizing_ms, tolerance_ms);
    LatencyCalculator const at_sizing(derived, hard, 4, sizing_ms, 0.0);
    LatencyCalculator const at_microsecond(derived, hard, 4, 1e-3, 0.0);
    LatencyCalculator const below_tolerance(derived, hard, 4, tolerance_ms / 2.0, 0.0);
    EXPECT_EQ(at_sizing.get_num_structs(), at_microsecond.get_num_structs());
    EXPECT_NE(below_tolerance.get_num_structs(), at_microsecond.get_num_structs())
        << "the edge the pass sizing steps over is gone";
}

// The inline load factor over a block range (the inline execution's lambda over its real-time
// factor) equals the brute-force maximum over every whole block of the range of
// P * ceil(b / P) / b, for hops 1 to 64 and a few audio hops, over every range up to four hops,
// the reference stream the finest: the closed form's evaluations are the maximum.
TEST(LatencyCalculatorInline, TheLoadFactorIsTheMaximumOverEveryBlockOfTheRange) {
    std::vector<int64_t> hops;
    for (int64_t hop = 1; hop <= 64; ++hop) { hops.push_back(hop); }
    for (const int64_t hop : {128, 441, 512}) { hops.push_back(hop); }
    for (const int64_t hop : hops) {
        const int64_t limit = 4 * hop;
        // Every range for a small hop; for the audio hops every smallest block with a few largest.
        const int64_t step = hop <= 64 ? 1 : 7;
        for (int64_t block_min = 1; block_min <= limit; block_min += step) {
            for (int64_t block_max = block_min; block_max <= limit;
                 block_max += hop <= 64 ? 1 : hop / 2 + 1) {
                double brute = 0.0;
                for (int64_t block = block_min; block <= block_max; ++block) {
                    const int64_t completed = (block + hop - 1) / hop;
                    brute =
                        std::max(brute,
                                 static_cast<double>(hop * completed) / static_cast<double>(block));
                }
                ASSERT_DOUBLE_EQ(
                    LatencyCalculator::inline_load_factor(static_cast<double>(hop),
                                                          static_cast<double>(block_min),
                                                          static_cast<double>(block_max),
                                                          static_cast<double>(hop)),
                    brute)
                    << "hop " << hop << ", blocks " << block_min << " to " << block_max;
            }
        }
    }
}

namespace {

/// The brute force of the inline load factor over a range of a reference stream of hop `hop`
/// beside a finest stream of hop `finest`, every block counted in units of 1 / (2 `finest`) hops
/// (exact integers): the two ends, `min_units` and `max_units`, as they are, and every whole sample
/// of the finest stream (an even count of units) between them: the largest share ceil(b) / b of
/// those blocks of b hops.
double brute_inline_load_factor(int64_t finest, int64_t min_units, int64_t max_units) {
    const int64_t per_hop = 2 * finest;  // units per hop
    const auto share = [per_hop](int64_t units) {
        const int64_t completed = (units + per_hop - 1) / per_hop;
        return static_cast<double>(completed * per_hop) / static_cast<double>(units);
    };
    double brute = std::max(share(min_units), share(max_units));
    for (int64_t units = min_units + 1; units < max_units; ++units) {
        if (units % 2 == 0) { brute = std::max(brute, share(units)); }
    }
    return brute;
}

}  // namespace

// A range's blocks lie on the grid the worker's latency counts them on: whole samples of the
// finest stream (the largest hop), and its two ends count as the blocks they are. The brute force
// over every block of that grid between the ends and the ends themselves equals the factor: for
// reference hops 1, 2, 3 and 5 beside finest hops from the reference's own to 16 (3 beside 7
// among them), with ends on the grid and between two of its blocks (half a finest sample off),
// over ranges up to five hops (c up to 5). The older form missed a largest block off the grid past
// a later hop edge (1 to 2.5 samples over hop 1: 1.0, where the 2.5 block completes three hops,
// 1.2).
TEST(LatencyCalculatorInline, ARangesBlocksAreWholeSamplesOfTheFinestStream) {
    for (const int64_t hop : {1, 2, 3, 5}) {
        for (int64_t finest = hop; finest <= 16; ++finest) {
            const int64_t per_hop = 2 * finest;
            for (int64_t min_units = 1; min_units <= 5 * per_hop; ++min_units) {
                for (int64_t max_units = min_units; max_units <= 5 * per_hop; ++max_units) {
                    // Units of 1 / (2 finest) hops, in samples of the reference stream.
                    const double unit = static_cast<double>(hop) / static_cast<double>(per_hop);
                    ASSERT_DOUBLE_EQ(
                        LatencyCalculator::inline_load_factor(static_cast<double>(hop),
                                                              static_cast<double>(min_units) * unit,
                                                              static_cast<double>(max_units) * unit,
                                                              static_cast<double>(finest)),
                        brute_inline_load_factor(finest, min_units, max_units))
                        << "hop " << hop << ", finest hop " << finest << ", blocks of " << min_units
                        << " to " << max_units << " half samples of the finest";
                }
            }
        }
    }
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(1.0, 1.0, 2.5, 1.0), 1.2)
        << "the largest block, off the grid past a later hop edge";
    // A finest stream of 48 kHz audio beside a reference of one sample per hop, c = 25: the first
    // block past 25 hops is 25 + 1/48000 hops, completing 26 (a rationalised double would read it
    // as 25 hops).
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(1.0, 25.0, 26.0, 48000.0),
                     26.0 * 48000.0 / (25.0 * 48000.0 + 1.0));
    // Through the contract: a latent input of hop 1 beside an audio output of hop 2048, a range
    // from 3/4 to 3/2 of a latent sample. The first block past one hop is one audio sample more
    // (2049/2048 hops, two inferences), not a whole latent sample more.
    const capi::Derived derived = streams({1}, {2048});
    capi::HardContract hard = hard_contract(1.5, 48000.0 / 2048.0, 5.0, 0.5);
    hard.m_host_block_min = 0.75;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard), 4096.0 / 2049.0);
    const capi::Derived reference_finest = streams({512}, {256});
    capi::HardContract range = hard_contract(1024.0, 48000.0, 5.0, 0.5);
    range.m_host_block_min = 400.0;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(reference_finest, range), 1024.0 / 513.0)
        << "the reference stream is the finest: one sample of it";
}

namespace {
/// Hybrid execution's two figures over a range by brute force, for a reference stream beside a
/// finest stream of hop `finest`, every block counted in units of 1 / (2 finest) hops (an end may
/// lie half a finest sample off the grid): the two ends and every whole sample of the finest stream
/// (an even count of units) between them. A block of b hops completes c = ceil(b) hops in
/// ceil(c / k) batches: the driver thread's share (ceil(c / k) kappa + kappa_mu) / b, the pickup
/// kappa_mu once per call, and the delay max(0, ceil(share - beta)) calls (batch_delay's tolerance
/// of 1e-6).
struct HybridBrute {
    double m_share = 0.0;
    int64_t m_delay = 0;
};

HybridBrute brute_hybrid(int64_t finest,
                         int64_t min_units,
                         int64_t max_units,
                         int64_t parallel,
                         double kappa,
                         double pickup,
                         double beta) {
    const int64_t per_hop = 2 * finest;
    HybridBrute brute;
    const auto visit = [&](int64_t units) {
        const int64_t chunks = (units + per_hop - 1) / per_hop;
        const int64_t batches = (chunks + parallel - 1) / parallel;  // ceil(c / k)
        const double block_hops = static_cast<double>(units) / static_cast<double>(per_hop);
        const double share = ((static_cast<double>(batches) * kappa) + pickup) / block_hops;
        brute.m_share = std::max(brute.m_share, share);
        const double remaining = share - beta;
        const int64_t delay =
            remaining <= 1e-6 ? 0 : static_cast<int64_t>(std::ceil(remaining - 1e-6));
        brute.m_delay = std::max(brute.m_delay, delay);
    };
    visit(min_units);
    visit(max_units);
    for (int64_t units = min_units; units <= max_units; ++units) {
        if (units % 2 == 0) { visit(units); }
    }
    return brute;
}
}  // namespace

// Hybrid's block walk counts a range's blocks as the inline load does: the two ends as they are
// and every whole sample of the finest stream between them (the largest hop), so a reference
// stream of few samples per hop beside a finest one of many is not undercounted. The share
// (hybrid_driver_share) and the delay (hybrid_delay) equal the brute force over that grid for
// reference hops 1, 2 and 3 beside finest hops from the reference's own to 9, ends on the grid and
// half a finest sample off it, ranges up to four hops, k = 2 and 4, two inference times, and
// pickups of none, 0.3 and 1.4 hop periods, once per call: a pickup weighs more in a smaller
// block, so the worst block moves towards the smallest one of its stretch's first blocks. Through
// the contract: a latent input of hop 1 beside an audio output of hop 2048, a range from 2 to 3
// latent samples, k = 2. The first block past two hops is one audio sample more, 2 + 1/2048 hops,
// three hops in two batches: a share of 2 * 2048 / 4097 per hop period of inference time, and at
// an inference time of 0.7 hop periods a delay of one call. Whole latent samples alone (2 and 3)
// give 2/3 and none.
TEST(LatencyCalculatorHybrid, ARangesBlocksAreWholeSamplesOfTheFinestStream) {
    constexpr double k_rate = 1000.0;  // a time of kappa * hop ms is kappa hop periods
    constexpr double k_beta = 0.5;
    for (const int64_t hop : {1, 2, 3}) {
        for (int64_t finest = hop; finest <= 9; ++finest) {
            const capi::Derived derived = streams({hop}, {finest});
            const int64_t per_hop = 2 * finest;
            const double unit = static_cast<double>(hop) / static_cast<double>(per_hop);
            for (int64_t min_units = 1; min_units <= 4 * per_hop; ++min_units) {
                for (int64_t max_units = min_units; max_units <= 4 * per_hop; ++max_units) {
                    capi::HardContract hard =
                        hard_contract(static_cast<double>(max_units) * unit, k_rate, 5.0, k_beta);
                    hard.m_host_block_min = static_cast<double>(min_units) * unit;
                    for (const uint32_t parallel : {2U, 4U}) {
                        for (const double kappa : {0.7, 1.9}) {
                            for (const double pickup : {0.0, 0.3, 1.4}) {
                                const HybridBrute brute = brute_hybrid(finest,
                                                                       min_units,
                                                                       max_units,
                                                                       parallel,
                                                                       kappa,
                                                                       pickup,
                                                                       k_beta);
                                const double time_ms = kappa * static_cast<double>(hop);
                                const double pickup_ms = pickup * static_cast<double>(hop);
                                ASSERT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                                        hard,
                                                                                        parallel,
                                                                                        time_ms,
                                                                                        pickup_ms),
                                                 brute.m_share)
                                    << "hop " << hop << ", finest " << finest << ", " << min_units
                                    << " to " << max_units << " half samples, k " << parallel
                                    << ", kappa " << kappa << ", pickup " << pickup;
                                ASSERT_EQ(LatencyCalculator::hybrid_delay(derived,
                                                                          hard,
                                                                          parallel,
                                                                          time_ms,
                                                                          pickup_ms),
                                          brute.m_delay)
                                    << "hop " << hop << ", finest " << finest << ", " << min_units
                                    << " to " << max_units << " half samples, k " << parallel
                                    << ", kappa " << kappa << ", pickup " << pickup;
                            }
                        }
                    }
                }
            }
        }
    }
    const capi::Derived latent_audio = streams({1}, {2048});
    const double latent_rate = 48000.0 / 2048.0;
    capi::HardContract hard = hard_contract(3.0, latent_rate, 5.0, k_beta);
    hard.m_host_block_min = 2.0;
    const double hop_period_ms = 1000.0 / latent_rate;
    EXPECT_DOUBLE_EQ(
        LatencyCalculator::hybrid_driver_share(latent_audio, hard, 2, hop_period_ms, 0.0),
        2.0 * 2048.0 / 4097.0)
        << "the block one audio sample past two hops, not 2/3 from whole latent samples";
    const double kappa_ms = 0.7 * hop_period_ms;
    EXPECT_EQ(LatencyCalculator::hybrid_delay(latent_audio, hard, 2, kappa_ms, 0.0), 1)
        << "0.70 * 2048 / 4097 * 2 - 0.5 above 0; whole latent samples give none";
}

// The contract's forms: a fixed block of rho hops gives ceil(rho) / rho, a fractional one
// included; a range counts its every block, a fractional smallest or largest one as the block it
// is, so a range from a fractional block is never below that block fixed; a range from one sample
// gives the hop itself (lambda = the inference time over one sample's period).
TEST(LatencyCalculatorInline, TheContractsBlocksGiveTheFactor) {
    const capi::Derived derived = streams({512}, {512});
    const auto factor = [&derived](double block_min, double block_max) {
        capi::HardContract hard = hard_contract(block_max, 48000.0, 5.0, 0.5);
        hard.m_host_block_min = block_min;
        return LatencyCalculator::inline_load_factor(derived, hard);
    };
    EXPECT_DOUBLE_EQ(factor(512.0, 512.0), 1.0);
    EXPECT_DOUBLE_EQ(factor(2048.0, 2048.0), 1.0);
    EXPECT_DOUBLE_EQ(factor(128.0, 128.0), 4.0) << "a quarter hop: one inference in its period";
    EXPECT_DOUBLE_EQ(factor(768.0, 768.0), 4.0 / 3.0) << "3/2 hops: two inferences at most";
    EXPECT_DOUBLE_EQ(factor(256.0, 512.0), 2.0);
    EXPECT_DOUBLE_EQ(factor(400.0, 1024.0), 1024.0 / 513.0);
    EXPECT_DOUBLE_EQ(factor(1.0, 512.0), 512.0) << "a range from one sample";
    const capi::Derived control = streams({1}, {1});
    const capi::HardContract quarter = hard_contract(0.25, 48000.0 / 2048.0, 5.0, 0.5);
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(control, quarter), 4.0)
        << "a block of a quarter sample completes its one hop every fourth call";
    capi::HardContract quarter_to_half = quarter;
    quarter_to_half.m_host_block_max = 0.5;
    quarter_to_half.m_host_block_min = 0.25;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(control, quarter_to_half), 4.0)
        << "a range from a quarter sample: its smallest block, as the quarter fixed";
    capi::HardContract quarter_to_three_halves = quarter_to_half;
    quarter_to_three_halves.m_host_block_max = 1.5;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(control, quarter_to_three_halves), 4.0);
    EXPECT_DOUBLE_EQ(factor(256.0, 512.5), 2.0) << "the smallest block is the worst";
    EXPECT_DOUBLE_EQ(factor(400.0, 512.5), 1024.0 / 512.5)
        << "a fractional largest block of one hop and a half sample completes two hops";
}

// =============================================================================
// A declared host_block_quantum: the blocks of a range are its two ends and every multiple of the
// quantum between them (#294, D28)
// =============================================================================

namespace {

/// A range from `block_min` to `block_max` (samples of the anchor's stream) with the quantum
/// `quantum` (0: none declared) at `host_rate`, a budget in ms and a driver ratio.
capi::HardContract quantum_contract(double block_min,
                                    double block_max,
                                    double quantum,
                                    double host_rate,
                                    double budget_ms,
                                    double driver_ratio) {
    capi::HardContract hard = hard_contract(block_max, host_rate, budget_ms, driver_ratio);
    hard.m_host_block_min = block_min;
    hard.m_host_block_quantum = quantum;
    return hard;
}

/// A range in exact integers: every figure in units of 1/`m_units` samples of the anchor's stream
/// (hop `m_hop` samples), the blocks `m_first`, `m_last` and every multiple of `m_quantum` between
/// them.
struct QuantumRange {
    int64_t m_hop = 1;
    int64_t m_units = 1;
    int64_t m_first = 1;
    int64_t m_quantum = 1;
    int64_t m_last = 1;

    double samples(int64_t units) const {
        return static_cast<double>(units) / static_cast<double>(m_units);
    }
    int64_t units_per_hop() const { return m_hop * m_units; }
    std::vector<int64_t> blocks() const {
        std::vector<int64_t> blocks{m_first};
        for (int64_t block = (m_first / m_quantum + 1) * m_quantum; block < m_last;
             block += m_quantum) {
            blocks.push_back(block);
        }
        blocks.push_back(m_last);
        return blocks;
    }
    capi::HardContract contract(double host_rate, double budget_ms, double driver_ratio) const {
        return quantum_contract(samples(m_first),
                                samples(m_last),
                                samples(m_quantum),
                                host_rate,
                                budget_ms,
                                driver_ratio);
    }
    std::string describe() const {
        std::ostringstream text;
        text << "hop " << m_hop << ", blocks " << m_first << " to " << m_last
             << " on the multiples of " << m_quantum << " of 1/" << m_units << " sample";
        return text.str();
    }
};

/// The share of a block's period its inferences take, ceil(b / G) G / b, of a block of `units`.
double brute_share(int64_t units, int64_t units_per_hop) {
    const int64_t completed = (units + units_per_hop - 1) / units_per_hop;
    return static_cast<double>(completed * units_per_hop) / static_cast<double>(units);
}

}  // namespace

// Quantum 1 where the anchor is the finest stream (one stream, every tensor of its hop) and the
// range starts at one sample: the quantum's blocks are the whole samples the grid without a
// quantum counts, so every figure is that grid's, bit for bit: the worker's latency,
// latency in hops and struct count over the oracle's timings, feasible or not, and the inline
// load and hybrid's delay and load over every range with whole ends of a few hops.
TEST(LatencyCalculatorQuantum, QuantumOneIsTheGridWithoutAQuantumWhereTheAnchorIsTheFinestStream) {
    size_t checked = 0;
    for (const OracleCase& timing : oracle_timings()) {
        if ((timing.m_p * timing.m_reference) % timing.m_q != 0) { continue; }
        const int64_t block_max = timing.m_p * timing.m_reference / timing.m_q;
        if (block_max < 2) { continue; }
        const capi::Derived derived = streams({timing.m_reference}, {timing.m_reference});
        const auto contract = [&](double quantum) {
            return quantum_contract(1.0,
                                    static_cast<double>(block_max),
                                    quantum,
                                    8000.0,
                                    static_cast<double>(timing.m_inference_samples) / 8.0,
                                    static_cast<double>(timing.m_beta_quarters) / 4.0);
        };
        const LatencyCalculator unset = calculator_of(derived, contract(0.0), timing);
        const LatencyCalculator quantum_one = calculator_of(derived, contract(1.0), timing);
        EXPECT_EQ(quantum_one.get_synced_output_latencies(), unset.get_synced_output_latencies())
            << describe(timing);
        EXPECT_EQ(quantum_one.get_num_structs(), unset.get_num_structs()) << describe(timing);
        EXPECT_EQ(quantum_one.get_latency_hops_smaller_buffers(),
                  unset.get_latency_hops_smaller_buffers())
            << describe(timing);
        EXPECT_EQ(quantum_one.get_send_buffer_sizes(), unset.get_send_buffer_sizes());
        ++checked;
    }
    EXPECT_GT(checked, 200u);

    size_t ranges = 0;
    for (const int64_t hop : {1, 2, 3, 5, 8, 16, 64}) {
        const capi::Derived derived = streams({hop}, {hop});
        const int64_t limit = std::min<int64_t>(3 * hop, 48);
        for (int64_t block_min = 1; block_min <= limit; ++block_min) {
            for (int64_t block_max = block_min + 1; block_max <= limit; ++block_max) {
                const auto contract = [&](double quantum) {
                    return quantum_contract(static_cast<double>(block_min),
                                            static_cast<double>(block_max),
                                            quantum,
                                            48000.0,
                                            5.0,
                                            0.5);
                };
                const capi::HardContract unset = contract(0.0);
                const capi::HardContract quantum_one = contract(1.0);
                ASSERT_EQ(LatencyCalculator::inline_load_factor(derived, quantum_one),
                          LatencyCalculator::inline_load_factor(derived, unset))
                    << "hop " << hop << ", blocks " << block_min << " to " << block_max;
                for (const uint32_t parallel : {1U, 2U, 4U}) {
                    for (const double time_ms : {0.01, 1.0, 7.5, 30.0}) {
                        for (const double pickup_ms : {0.0, 0.1}) {
                            ASSERT_EQ(LatencyCalculator::hybrid_delay(derived,
                                                                      quantum_one,
                                                                      parallel,
                                                                      time_ms,
                                                                      pickup_ms),
                                      LatencyCalculator::hybrid_delay(derived,
                                                                      unset,
                                                                      parallel,
                                                                      time_ms,
                                                                      pickup_ms))
                                << "hop " << hop << ", blocks " << block_min << " to " << block_max
                                << ", k " << parallel << ", " << time_ms << " ms, " << pickup_ms
                                << " ms pickup";
                            ASSERT_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                             quantum_one,
                                                                             parallel,
                                                                             time_ms,
                                                                             pickup_ms),
                                      LatencyCalculator::hybrid_driver_share(derived,
                                                                             unset,
                                                                             parallel,
                                                                             time_ms,
                                                                             pickup_ms));
                        }
                    }
                }
                ++ranges;
            }
        }
    }
    EXPECT_GT(ranges, 1000u);
}

// A range that starts above one sample: without a quantum the worker counts every whole sample of
// the finest stream from one on (a smaller block than the range's own may come), under a quantum
// only the range's blocks, so a quantum never asks more and, for a model whose smaller blocks
// need more, asks less (#228's "make block_min count", for a host that declares the quantum).
TEST(LatencyCalculatorQuantum, UnderAQuantumTheWorkerCountsFromTheSmallestBlock) {
    size_t lower = 0;
    for (const OracleCase& timing : oracle_timings()) {
        if (timing.m_reference != 64 || (timing.m_p * 64) % timing.m_q != 0) { continue; }
        const int64_t block_max = timing.m_p * 64 / timing.m_q;
        if (block_max < 64) { continue; }
        const capi::Derived derived = streams({64}, {64});
        const auto contract = [&](double quantum) {
            return quantum_contract(32.0,
                                    static_cast<double>(block_max),
                                    quantum,
                                    8000.0,
                                    static_cast<double>(timing.m_inference_samples) / 8.0,
                                    static_cast<double>(timing.m_beta_quarters) / 4.0);
        };
        const LatencyCalculator unset = calculator_of(derived, contract(0.0), timing);
        const LatencyCalculator quantum_one = calculator_of(derived, contract(1.0), timing);
        if (!unset.is_feasible()) { continue; }
        EXPECT_LE(quantum_one.get_synced_output_latencies()[0],
                  unset.get_synced_output_latencies()[0])
            << describe(timing);
        if (quantum_one.get_synced_output_latencies()[0] < unset.get_synced_output_latencies()[0]) {
            ++lower;
        }
    }
    EXPECT_GT(lower, 0u) << "a range from 32 samples must spare some timing a smaller block's cost";
}

// The worker's figures under a quantum against the brute force over every block of the quantum:
// each block (the two ends and the multiples between them) as a fixed host block, its inference
// term (its latency less its own adaptation) on the common grid of 1/G hops, the largest plus the
// adaptation (G - g) / G, g the finest position a sum of the blocks reaches within a hop; and the
// largest struct count. Control-rate ranges (audio blocks over 2048 and 256, a quantum of one
// audio sample and of three), fractional quanta over hop 1, whole quanta over hops 3 and 64, ends
// on and off the multiples, quanta as wide as the range and wider (the two ends alone, and one
// multiple between them), outputs of the anchor's hop and of others, without a pickup and with one
// of 5/16 hop periods.
TEST(LatencyCalculatorQuantum, TheWorkerCountsEveryBlockOfTheQuantum) {
    const std::vector<QuantumRange> ranges{
        {.m_hop = 1, .m_units = 2048, .m_first = 1, .m_quantum = 1, .m_last = 512},
        {.m_hop = 1, .m_units = 256, .m_first = 1, .m_quantum = 1, .m_last = 64},
        {.m_hop = 1, .m_units = 256, .m_first = 8, .m_quantum = 3, .m_last = 64},
        {.m_hop = 4, .m_units = 256, .m_first = 1, .m_quantum = 1, .m_last = 64},
        {.m_hop = 1, .m_units = 4, .m_first = 1, .m_quantum = 3, .m_last = 9},
        {.m_hop = 1, .m_units = 4, .m_first = 4, .m_quantum = 3, .m_last = 14},
        {.m_hop = 1, .m_units = 3, .m_first = 2, .m_quantum = 1, .m_last = 11},
        {.m_hop = 3, .m_units = 1, .m_first = 2, .m_quantum = 2, .m_last = 9},
        {.m_hop = 3, .m_units = 1, .m_first = 1, .m_quantum = 5, .m_last = 12},
        {.m_hop = 64, .m_units = 1, .m_first = 16, .m_quantum = 16, .m_last = 256},
        {.m_hop = 64, .m_units = 1, .m_first = 33, .m_quantum = 7, .m_last = 200},
        {.m_hop = 64, .m_units = 2, .m_first = 1, .m_quantum = 3, .m_last = 129},
        // As wide as the range (test_Prepare's 32 to 64 by 64), wider, and one multiple between
        // the ends, whose units the grid reduces to the blocks' own (3/4, 1, 5/4 of a sample by
        // 1/3: quarters, not twelfths).
        {.m_hop = 64, .m_units = 1, .m_first = 32, .m_quantum = 64, .m_last = 64},
        {.m_hop = 3, .m_units = 1, .m_first = 2, .m_quantum = 10, .m_last = 7},
        {.m_hop = 64, .m_units = 1, .m_first = 20, .m_quantum = 50, .m_last = 70},
        {.m_hop = 1, .m_units = 12, .m_first = 9, .m_quantum = 4, .m_last = 15}};
    size_t checked = 0;
    size_t short_without_quantum = 0;
    for (const QuantumRange& range : ranges) {
        const int64_t units_per_hop = range.units_per_hop();
        const std::vector<int64_t> blocks = range.blocks();
        // The finest position sums of the blocks reach: the blocks alone decide, not the quantum.
        int64_t finest = units_per_hop;
        for (const int64_t block : blocks) {
            finest = LatencyCalculator::greatest_common_divisor(finest, block);
        }
        const capi::Derived anchor_only = streams({range.m_hop}, {});
        // kappa = sixteenths / 16 hop periods: the budget in ms at 8000 samples per second, and
        // the pickup likewise.
        const auto ms_of = [&range](int64_t sixteenths) {
            return static_cast<double>(sixteenths * range.m_hop) / 16.0 * 1000.0 / 8000.0;
        };
        for (const auto [sixteenths, pickup_sixteenths] : {std::pair<int64_t, int64_t>{1, 0},
                                                           {3, 0},
                                                           {7, 0},
                                                           {12, 0},
                                                           {20, 0},
                                                           {31, 0},
                                                           {40, 0},
                                                           {1, 5},
                                                           {7, 5},
                                                           {12, 5},
                                                           {31, 5}}) {
            const double budget_ms = ms_of(sixteenths);
            const double pickup_ms = ms_of(pickup_sixteenths);
            for (const int64_t beta_quarters : {0, 1, 2, 4}) {
                for (const uint32_t n : {1U, 2U, 3U}) {
                    if (sixteenths >= 16 * static_cast<int64_t>(n)) { continue; }
                    const double beta = static_cast<double>(beta_quarters) / 4.0;
                    // The brute force: the largest inference term over units_per_hop, the
                    // largest struct count.
                    int64_t inference = std::numeric_limits<int64_t>::min();
                    size_t structs = 0;
                    for (const int64_t block : blocks) {
                        const LatencyCalculator fixed(
                            anchor_only,
                            hard_contract(range.samples(block), 8000.0, budget_ms, beta),
                            n,
                            budget_ms,
                            pickup_ms);
                        const LatencyCalculator::Rational rho = fixed.get_block_hops();
                        ASSERT_EQ(units_per_hop % rho.m_denominator, 0) << range.describe();
                        const auto numerator = static_cast<int64_t>(std::llround(
                            fixed.get_latency_hops() * static_cast<double>(rho.m_denominator)));
                        inference = std::max(inference,
                                             (numerator - (rho.m_denominator - 1)) *
                                                 (units_per_hop / rho.m_denominator));
                        structs = std::max(structs, fixed.get_num_structs());
                    }
                    const int64_t latency_numerator = (units_per_hop - finest) + inference;
                    capi::HardContract unset = range.contract(8000.0, budget_ms, beta);
                    unset.m_host_block_quantum = 0.0;
                    for (const int64_t output_hop :
                         {range.m_hop, int64_t{1}, 2 * range.m_hop, int64_t{3}}) {
                        const capi::Derived derived = streams({range.m_hop}, {output_hop});
                        const LatencyCalculator on_quantum(derived,
                                                           range.contract(8000.0, budget_ms, beta),
                                                           n,
                                                           budget_ms,
                                                           pickup_ms);
                        ASSERT_TRUE(on_quantum.is_feasible());
                        const auto expected = static_cast<unsigned int>(
                            output_hop * latency_numerator / units_per_hop);
                        // Without the quantum the range counts its whole samples of the finest
                        // stream alone: short where a block of the quantum needs more.
                        if (LatencyCalculator(derived, unset, n, budget_ms, pickup_ms)
                                .get_synced_output_latencies()[0] < expected) {
                            ++short_without_quantum;
                        }
                        EXPECT_EQ(on_quantum.get_synced_output_latencies()[0], expected)
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n
                            << ", output hop " << output_hop;
                        EXPECT_EQ(on_quantum.get_num_structs(), structs)
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n;
                        EXPECT_NEAR(on_quantum.get_latency_hops_smaller_buffers(),
                                    static_cast<double>(latency_numerator) /
                                        static_cast<double>(units_per_hop),
                                    1e-9)
                            << range.describe();
                        ++checked;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 2000u);
    EXPECT_GT(short_without_quantum, 100u) << "a range of fractional blocks without its quantum "
                                              "undercounts the blocks between its ends";
}

namespace {

/// The capped worst case of an infeasible configuration, straight from its definition: every block
/// j of the quantum (units of 1 / `units_per_hop` hops) and every batch m below the cap, the
/// batches of the largest block's burst, ceil(ceil(X / U) / n): the largest j d_m - m n U (d_m the
/// batch delay, ((m + 1) kappa + kappa_mu) U / j host blocks less the ratio, ceiled past a 1e-6
/// tolerance, kappa_mu the pickup) and the largest ceil((d_m + 1) j / U) - m n.
struct CappedWorstCase {
    int64_t m_inference_numerator = std::numeric_limits<int64_t>::min();
    int64_t m_structs = std::numeric_limits<int64_t>::min();
};

CappedWorstCase brute_capped(const std::vector<int64_t>& blocks,
                             int64_t units_per_hop,
                             double kappa,
                             double pickup,
                             double beta,
                             int64_t n) {
    const int64_t largest = *std::ranges::max_element(blocks);
    const int64_t hops = (largest + units_per_hop - 1) / units_per_hop;
    const int64_t cap = std::max<int64_t>((hops + n - 1) / n, 1);
    CappedWorstCase worst;
    for (const int64_t j : blocks) {
        for (int64_t m = 0; m < cap; ++m) {
            const double remaining = ((static_cast<double>(m + 1) * kappa) + pickup) *
                                         static_cast<double>(units_per_hop) /
                                         static_cast<double>(j) -
                                     beta;
            const int64_t d =
                remaining <= 1e-6 ? 0 : static_cast<int64_t>(std::ceil(remaining - 1e-6));
            worst.m_inference_numerator =
                std::max(worst.m_inference_numerator, (j * d) - (m * n * units_per_hop));
            worst.m_structs =
                std::max(worst.m_structs,
                         (((d + 1) * j) + units_per_hop - 1) / units_per_hop - (m * n));
        }
    }
    return worst;
}

}  // namespace

// An infeasible configuration (the inference time at or above n hop periods) under a quantum: the
// calculator caps every block of the quantum at the batches of the largest block's burst, which the
// definition's brute force over every block and batch below that cap reproduces, without a pickup
// and with one of 5/16 hop periods.
TEST(LatencyCalculatorQuantum, AnInfeasibleQuantumIsCappedAtTheLargestBlocksBurst) {
    const std::vector<QuantumRange> ranges{
        {.m_hop = 1, .m_units = 256, .m_first = 1, .m_quantum = 1, .m_last = 64},
        {.m_hop = 1, .m_units = 256, .m_first = 8, .m_quantum = 3, .m_last = 300},
        {.m_hop = 1, .m_units = 4, .m_first = 4, .m_quantum = 3, .m_last = 14},
        {.m_hop = 3, .m_units = 1, .m_first = 1, .m_quantum = 5, .m_last = 12},
        {.m_hop = 64, .m_units = 1, .m_first = 33, .m_quantum = 7, .m_last = 200},
        {.m_hop = 64, .m_units = 2, .m_first = 1, .m_quantum = 3, .m_last = 600},
        // The largest block a hop past the last multiple: 9 quarter samples (3 hops' burst) beside
        // 8 (2 hops), and 129 samples beside 120 over hop 64, so a cap taken from the last
        // multiple instead of the largest block is short.
        {.m_hop = 1, .m_units = 4, .m_first = 2, .m_quantum = 4, .m_last = 9},
        {.m_hop = 64, .m_units = 1, .m_first = 10, .m_quantum = 60, .m_last = 129}};
    size_t checked = 0;
    for (const QuantumRange& range : ranges) {
        const int64_t units_per_hop = range.units_per_hop();
        const std::vector<int64_t> blocks = range.blocks();
        for (const uint32_t n : {1U, 2U}) {
            for (const int64_t sixteenths : {16, 20, 31, 40, 48}) {
                if (sixteenths < 16 * static_cast<int64_t>(n)) { continue; }
                const double budget_ms =
                    static_cast<double>(sixteenths * range.m_hop) / 16.0 * 1000.0 / 8000.0;
                for (const auto [beta_quarters, pickup_sixteenths] :
                     {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {2, 0}, {4, 0}, {0, 5}, {2, 5}}) {
                    const double beta = static_cast<double>(beta_quarters) / 4.0;
                    const double pickup_ms = static_cast<double>(pickup_sixteenths * range.m_hop) /
                                             16.0 * 1000.0 / 8000.0;
                    for (const int64_t output_hop : {range.m_hop, int64_t{3}}) {
                        const capi::Derived derived = streams({range.m_hop}, {output_hop});
                        const capi::HardContract hard = range.contract(8000.0, budget_ms, beta);
                        const LatencyCalculator on_quantum(derived, hard, n, budget_ms, pickup_ms);
                        ASSERT_FALSE(on_quantum.is_feasible()) << range.describe();
                        const CappedWorstCase worst =
                            brute_capped(blocks,
                                         units_per_hop,
                                         on_quantum.get_inference_hop_periods(),
                                         LatencyCalculator::hop_periods(derived, hard, pickup_ms),
                                         beta,
                                         static_cast<int64_t>(n));
                        const int64_t latency_numerator =
                            (units_per_hop - 1) + worst.m_inference_numerator;
                        EXPECT_EQ(on_quantum.get_synced_output_latencies()[0],
                                  static_cast<unsigned int>(output_hop * latency_numerator /
                                                            units_per_hop))
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n
                            << ", output hop " << output_hop;
                        EXPECT_EQ(on_quantum.get_num_structs(),
                                  static_cast<size_t>(std::max<int64_t>(worst.m_structs, 1)))
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n;
                        ++checked;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 150u);
}

// Ends that rationalise to one block (a relative 1e-6 apart) are the fixed contract's, whatever the
// quantum: no grid (block_grid answers none, before the quantum is rationalised), and the worker's
// figures, the inline load and hybrid's figures are the fixed block's.
TEST(LatencyCalculatorQuantum, EndsOfOneBlockAreTheFixedContract) {
    const capi::Derived derived = streams({1}, {4});
    const capi::HardContract fixed = quantum_contract(0.25, 0.25, 0.0, 93.75, 1.0, 0.5);
    for (const double quantum : {1e-9, 1e-12}) {
        const capi::HardContract close =
            quantum_contract(0.25, 0.25 * (1.0 + 1e-8), quantum, 93.75, 1.0, 0.5);
        EXPECT_FALSE(LatencyCalculator::block_grid(derived, close).has_value());
        for (const uint32_t n : {1U, 2U}) {
            const LatencyCalculator a = at_contract(derived, fixed, n);
            const LatencyCalculator b = at_contract(derived, close, n);
            EXPECT_EQ(b.get_synced_output_latencies(), a.get_synced_output_latencies());
            EXPECT_EQ(b.get_num_structs(), a.get_num_structs());
            EXPECT_EQ(b.get_latency_hops_smaller_buffers(), a.get_latency_hops_smaller_buffers());
            EXPECT_EQ(LatencyCalculator::hybrid_delay(derived, close, n + 1, 30.0, 0.1),
                      LatencyCalculator::hybrid_delay(derived, fixed, n + 1, 30.0, 0.1));
            EXPECT_EQ(LatencyCalculator::hybrid_driver_share(derived, close, n + 1, 30.0, 0.1),
                      LatencyCalculator::hybrid_driver_share(derived, fixed, n + 1, 30.0, 0.1));
        }
        EXPECT_EQ(LatencyCalculator::inline_load_factor(derived, close),
                  LatencyCalculator::inline_load_factor(derived, fixed));
    }
    // Ends about 1000 hops out, a relative 5e-7 apart, with the quantum their width (1/2000 hop,
    // a legal quantum): one block, 1000 hops, where the whole-sample grid from one hop up (blocks
    // of a quarter hop to 1000 hops beside the output of hop 4) would ask more of the worker at an
    // inference of 0.9 hop periods and a driver ratio of 0.5.
    const capi::HardContract fixed_far = quantum_contract(1000.0, 1000.0, 0.0, 93.75, 9.6, 0.5);
    const capi::HardContract close_far =
        quantum_contract(1000.0, 1000.0005, 0.0005, 93.75, 9.6, 0.5);
    EXPECT_FALSE(LatencyCalculator::block_grid(derived, close_far).has_value());
    capi::HardContract whole_samples = close_far;
    whole_samples.m_host_block_quantum = 0.0;
    for (const uint32_t n : {1U, 2U}) {
        const LatencyCalculator a = at_contract(derived, fixed_far, n);
        const LatencyCalculator b = at_contract(derived, close_far, n);
        EXPECT_EQ(b.get_synced_output_latencies(), a.get_synced_output_latencies());
        EXPECT_EQ(b.get_num_structs(), a.get_num_structs());
        EXPECT_EQ(b.get_latency_hops_smaller_buffers(), a.get_latency_hops_smaller_buffers());
        EXPECT_GT(at_contract(derived, whole_samples, n).get_synced_output_latencies()[0],
                  a.get_synced_output_latencies()[0])
            << "the whole-sample grid asks more here: the case tells the two apart";
        EXPECT_EQ(LatencyCalculator::hybrid_delay(derived, close_far, n + 1, 30.0, 0.1),
                  LatencyCalculator::hybrid_delay(derived, fixed_far, n + 1, 30.0, 0.1));
        EXPECT_EQ(LatencyCalculator::hybrid_driver_share(derived, close_far, n + 1, 30.0, 0.1),
                  LatencyCalculator::hybrid_driver_share(derived, fixed_far, n + 1, 30.0, 0.1));
    }
    EXPECT_EQ(LatencyCalculator::inline_load_factor(derived, close_far),
              LatencyCalculator::inline_load_factor(derived, fixed_far));
}

// The walk's cost over the widest grid a quantum allows: blocks from 1/2047 to 512 frames by 2^-20
// of a frame (2^20 * 2047 units per hop, about 5.4e8 blocks an enumeration would visit). The
// inline load and hybrid's two figures for k = 1 to 4, with and without a pickup, take a handful
// of the walk's visits (the test seam LatencyCalculator::walk_visits), and the smallest block
// decides: 2047 hops of work per hop of time, a load of 2047, and a share of 2047 inference times
// and pickups.
TEST(LatencyCalculatorQuantum, TheWalkOverTheWidestGridTakesAFewVisits) {
    const capi::Derived derived = streams({1}, {1});
    const capi::HardContract widest =
        quantum_contract(1.0 / 2047.0, 512.0, 1.0 / 1048576.0, 48000.0 / 2048.0, 0.01, 0.5);
    const std::optional<LatencyCalculator::BlockGrid> grid =
        LatencyCalculator::block_grid(derived, widest);
    EXPECT_EQ(grid.value_or(LatencyCalculator::BlockGrid{}).m_hop, int64_t{1048576} * 2047);
    const uint64_t before = LatencyCalculator::walk_visits();
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, widest), 2047.0);
    const double hop_period_ms = 1000.0 * 2048.0 / 48000.0;
    for (const uint32_t k : {1U, 2U, 3U, 4U}) {
        EXPECT_DOUBLE_EQ(
            LatencyCalculator::hybrid_driver_share(derived, widest, k, hop_period_ms, 0.0),
            2047.0)
            << k;
        for (const double pickup_ms : {0.0, 0.004}) {
            const double kappa = LatencyCalculator::hop_periods(derived, widest, 0.01);
            const double pickup = LatencyCalculator::hop_periods(derived, widest, pickup_ms);
            EXPECT_DOUBLE_EQ(
                LatencyCalculator::hybrid_driver_share(derived, widest, k, 0.01, pickup_ms),
                2047.0 * (kappa + pickup))
                << k;
            const auto delay =
                static_cast<int64_t>(std::ceil((2047.0 * (kappa + pickup)) - 0.5 - 1e-6));
            EXPECT_EQ(LatencyCalculator::hybrid_delay(derived, widest, k, 0.01, pickup_ms),
                      std::max<int64_t>(delay, 0))
                << k << ", " << pickup_ms << " ms pickup";
        }
    }
    // A build with tests counts (the library gets ANIRA_TEST_SEAMS with them): every figure's ends
    // and walk, a few blocks a call.
    const uint64_t visits = LatencyCalculator::walk_visits() - before;
    EXPECT_GT(visits, 0U) << "the seam counts";
    EXPECT_LT(visits, 100U) << "an enumeration of the quantum's blocks would visit about 5.4e8";
}

// The grid of a quantum's blocks has at most 2^31 units per hop, and every figure must be
// representable: a common denominator above it, or a block or quantum rationalize() reads as 0, is
// refused (the validator turns it into ANIRA_ERROR_CONFIG at prepare). 2^20 * 2047 units per hop
// still pass, 2^20 * 2049 do not.
TEST(LatencyCalculatorQuantum, AGridItCannotRepresentIsRefused) {
    const capi::Derived derived = streams({1}, {1});
    const auto refusal = [&derived](double block_min, double quantum) {
        try {
            static_cast<void>(LatencyCalculator::block_grid(
                derived,
                quantum_contract(block_min, 1.0, quantum, 93.75, 1.0, 0.5)));
        } catch (const std::invalid_argument& error) { return std::string(error.what()); }
        return std::string();
    };
    const double sample = 1.0 / 1048576.0;  // 2^-20
    const std::optional<LatencyCalculator::BlockGrid> widest =
        LatencyCalculator::block_grid(derived,
                                      quantum_contract(sample, 1.0, 1.0 / 2047.0, 93.75, 1.0, 0.5));
    EXPECT_TRUE(widest.has_value());
    EXPECT_EQ(widest.value_or(LatencyCalculator::BlockGrid{}).m_hop, int64_t{1048576} * 2047);
    EXPECT_NE(refusal(sample, 1.0 / 2049.0).find("at most 2^31 steps per hop"), std::string::npos);
    EXPECT_NE(refusal(1.0 / 1048573.0, 1.0 / 1048571.0).find("at most 2^31 steps per hop"),
              std::string::npos);
    EXPECT_NE(refusal(1e-7, 1e-7).find("too small to represent"), std::string::npos);
    EXPECT_NE(refusal(0.5, 1e-9).find("too small to represent"), std::string::npos);
    EXPECT_THROW(at_contract(derived, quantum_contract(1e-7, 1.0, 1e-7, 93.75, 1.0, 0.5), 1),
                 std::invalid_argument);
}

// Hybrid's walk over the first block past each multiple of k hops against the enumeration of every
// block between the ends: a declared quantum's multiples (quanta below, at and beyond k hops, ends
// on and off them, quanta wider than the range) and, without a quantum, the finest stream's whole
// samples beside a reference stream of fewer per hop; k from 1 to 4, a few inference times and
// pickups. The share of an inference time of one hop period without a pickup is the integers'
// ceil(c / k) R / b; a pickup, once per call, weighs more in a smaller block, so an earlier
// stretch's first block than the integers' may decide, and the walk finds it.
TEST(LatencyCalculatorQuantum, HybridsWalkIsTheEnumerationOfEveryBlock) {
    size_t checked = 0;
    for (const int64_t hop : {1, 2, 3}) {
        for (const int64_t units : {1, 3, 4}) {
            const int64_t per_hop = hop * units;
            const capi::Derived derived = streams({hop}, {hop});
            for (int64_t first = 1; first <= 2 * per_hop; first += 1) {
                for (const int64_t quantum :
                     {int64_t{1}, int64_t{2}, per_hop - 1, per_hop + 1, 3 * per_hop + 2}) {
                    if (quantum < 1) { continue; }
                    for (const int64_t last :
                         {first + 1, first + quantum, first + (5 * quantum) + 1, 9 * per_hop}) {
                        if (last <= first) { continue; }
                        const QuantumRange range{.m_hop = hop,
                                                 .m_units = units,
                                                 .m_first = first,
                                                 .m_quantum = quantum,
                                                 .m_last = last};
                        for (const uint32_t k : {1U, 2U, 4U}) {
                            const auto ki = static_cast<int64_t>(k);
                            const capi::HardContract hard = range.contract(48000.0, 5.0, 0.5);
                            // The share of every block, (ceil(c / k) kappa + kappa_mu) R / b, the
                            // largest.
                            const auto enumerated = [&](double kappa, double pickup) {
                                double share = 0.0;
                                for (const int64_t block : range.blocks()) {
                                    const int64_t chunks = (block + per_hop - 1) / per_hop;
                                    const int64_t batches = (chunks + ki - 1) / ki;
                                    share =
                                        std::max(share,
                                                 ((static_cast<double>(batches) * kappa) + pickup) *
                                                     static_cast<double>(per_hop) /
                                                     static_cast<double>(block));
                                }
                                return share;
                            };
                            double load = 0.0;
                            for (const int64_t block : range.blocks()) {
                                const int64_t chunks = (block + per_hop - 1) / per_hop;
                                const int64_t batches = (chunks + ki - 1) / ki;
                                load = std::max(load,
                                                static_cast<double>(batches * per_hop) /
                                                    static_cast<double>(block));
                            }
                            ASSERT_DOUBLE_EQ(enumerated(1.0, 0.0), load)
                                << range.describe() << ", k " << k;
                            for (const double time_ms : {0.01, 0.3, 2.0}) {
                                for (const double pickup_ms : {0.0, 0.004, 0.05}) {
                                    const double kappa =
                                        LatencyCalculator::hop_periods(derived, hard, time_ms);
                                    const double pickup =
                                        LatencyCalculator::hop_periods(derived, hard, pickup_ms);
                                    const double share = enumerated(kappa, pickup);
                                    ASSERT_DOUBLE_EQ(
                                        LatencyCalculator::hybrid_driver_share(derived,
                                                                               hard,
                                                                               k,
                                                                               time_ms,
                                                                               pickup_ms),
                                        share)
                                        << range.describe() << ", k " << k << ", " << time_ms
                                        << " ms, " << pickup_ms << " ms pickup";
                                    // The delay is the batch delay of the largest share.
                                    const double remaining = share - 0.5;
                                    const int64_t delay =
                                        remaining <= 1e-6
                                            ? 0
                                            : static_cast<int64_t>(std::ceil(remaining - 1e-6));
                                    ASSERT_EQ(LatencyCalculator::hybrid_delay(derived,
                                                                              hard,
                                                                              k,
                                                                              time_ms,
                                                                              pickup_ms),
                                              delay)
                                        << range.describe() << ", k " << k << ", " << time_ms
                                        << " ms, " << pickup_ms << " ms pickup";
                                }
                            }
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 1000u);
    // Without a quantum: a latent reference of hop 1 beside audio of hop 2048, a range from 3/4 to
    // 7/2 frames, k = 2: the walk against every whole audio sample between the ends, at an
    // inference time of one hop period without a pickup and with one of 0.4 hop periods.
    const capi::Derived latent = streams({1}, {2048});
    const capi::HardContract range = quantum_contract(0.75, 3.5, 0.0, 48000.0 / 2048.0, 5.0, 0.5);
    const double hop_period_ms = 1000.0 * 2048.0 / 48000.0;
    for (const double pickup : {0.0, 0.4}) {
        double share = 0.0;
        for (const double end : {0.75, 3.5}) {
            const auto chunks = static_cast<int64_t>(std::ceil(end - 1e-9));
            const int64_t batches = (chunks + 1) / 2;
            share = std::max(share, (static_cast<double>(batches) + pickup) / end);
        }
        for (int64_t sample = 1536; sample <= 7168; ++sample) {
            const int64_t batches = ((sample + 2047) / 2048 + 1) / 2;
            share = std::max(
                share,
                (static_cast<double>(batches) + pickup) * 2048.0 / static_cast<double>(sample));
        }
        EXPECT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(latent,
                                                                range,
                                                                2,
                                                                hop_period_ms,
                                                                pickup * hop_period_ms),
                         share)
            << pickup;
    }
}

// The pickup, once per call, weighs more in a smaller block, so the block that decides hybrid's
// share with it is not always the one that decides without it: the walk counts each stretch's
// inference time and every block's pickup (largest_share's two weights). Against the enumeration of
// every block of a quantum's range over hop 1 in quarter samples, ranges that start at and around a
// multiple of k hops (whose later stretches come closer to their edges), k = 1, 2 and 4, three
// inference times and four pickups. The cases include ones the candidates of the walk without the
// pickup (the two ends and the block of the largest share without it) would undercount.
TEST(LatencyCalculatorQuantum, HybridsWalkCountsThePickupOncePerCall) {
    const capi::Derived derived = streams({1}, {1});
    constexpr int64_t k_units = 4;  // quarter samples, four units per hop
    size_t checked = 0;
    size_t undercounted_without = 0;
    for (int64_t first = 1; first <= 96; ++first) {
        for (const int64_t quantum : {3, 5, 7, 13}) {
            for (const int64_t width : {6, 12}) {
                const QuantumRange range{.m_hop = 1,
                                         .m_units = k_units,
                                         .m_first = first,
                                         .m_quantum = quantum,
                                         .m_last = first + (width * quantum) + 1};
                const std::vector<int64_t> blocks = range.blocks();
                for (const uint32_t k : {1U, 2U, 4U}) {
                    const auto ki = static_cast<int64_t>(k);
                    const auto batches_of = [ki](int64_t block) {
                        return (((block + k_units - 1) / k_units) + ki - 1) / ki;
                    };
                    // The block of the largest share without a pickup, the first of equal ones,
                    // in exact integers: batches * units / block.
                    int64_t plain = blocks.front();
                    for (const int64_t block : blocks) {
                        if (batches_of(block) * plain > batches_of(plain) * block) {
                            plain = block;
                        }
                    }
                    for (const int64_t kappa_sixteenths : {4, 10, 25}) {
                        for (const int64_t pickup_sixteenths : {1, 7, 28, 31}) {
                            // At 1000 samples per second over hop 1 a time of x ms is x hop
                            // periods.
                            const double kappa = static_cast<double>(kappa_sixteenths) / 16.0;
                            const double pickup = static_cast<double>(pickup_sixteenths) / 16.0;
                            const auto share_of = [&](int64_t block) {
                                return ((static_cast<double>(batches_of(block)) * kappa) + pickup) *
                                       static_cast<double>(k_units) / static_cast<double>(block);
                            };
                            double share = 0.0;
                            for (const int64_t block : blocks) {
                                share = std::max(share, share_of(block));
                            }
                            const double without = std::max({share_of(blocks.front()),
                                                             share_of(blocks.back()),
                                                             share_of(plain)});
                            if (without < share * (1.0 - 1e-12)) { ++undercounted_without; }
                            const capi::HardContract hard = range.contract(1000.0, kappa, 0.5);
                            ASSERT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                                    hard,
                                                                                    k,
                                                                                    kappa,
                                                                                    pickup),
                                             share)
                                << range.describe() << ", k " << k << ", kappa " << kappa
                                << ", pickup " << pickup;
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 10000u);
    EXPECT_GT(undercounted_without, 10u)
        << "the cases must include shares the walk without the pickup would undercount";
}

// The inline load under a quantum against the brute force over every block of the quantum, in exact
// integers: hops 1, 2, 3 and 5 in units of a whole, a half, a third and a quarter sample, every
// smallest block, quantum and largest block up to four hops, quanta beyond the hop and wider than
// the range included (where the first multiple past a hop edge comes closer to the edge only some
// stretches later: over hop 1, blocks from 2.75 on the multiples of 1.25 have their largest share
// 7 / 6.25 at the fourth block).
TEST(LatencyCalculatorQuantum, TheInlineLoadCountsEveryBlockOfTheQuantum) {
    size_t checked = 0;
    for (const int64_t hop : {1, 2, 3, 5}) {
        const capi::Derived derived = streams({hop}, {hop});
        for (const int64_t units : {1, 2, 3, 4}) {
            const int64_t per_hop = hop * units;
            const int64_t limit = 4 * per_hop;
            for (int64_t first = 1; first < limit; ++first) {
                for (int64_t quantum = 1; quantum <= limit; ++quantum) {
                    for (int64_t last = first + 1; last <= limit; ++last) {
                        const QuantumRange range{.m_hop = hop,
                                                 .m_units = units,
                                                 .m_first = first,
                                                 .m_quantum = quantum,
                                                 .m_last = last};
                        double brute = 0.0;
                        for (const int64_t block : range.blocks()) {
                            brute = std::max(brute, brute_share(block, per_hop));
                        }
                        ASSERT_EQ(LatencyCalculator::inline_load_factor(
                                      derived,
                                      range.contract(48000.0, 5.0, 0.5)),
                                  brute)
                            << range.describe();
                        ++checked;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 100000u);
    const capi::Derived one = streams({1}, {1});
    const QuantumRange late{.m_hop = 1, .m_units = 4, .m_first = 11, .m_quantum = 5, .m_last = 32};
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(one, late.contract(48000.0, 5.0, 0.5)),
                     28.0 / 25.0)
        << "the fourth block, 6.25 samples, past the edge of six hops by a quarter";
    // The issue's control-rate range: audio blocks 1 to 512 over 2048, the smallest the worst; and
    // a range from 3/4 to 3/2 of a frame, whose first block past one hop is one audio sample more
    // (the quantum's, where without a quantum only whole frames would lie between the ends).
    const QuantumRange audio{.m_hop = 1,
                             .m_units = 2048,
                             .m_first = 1,
                             .m_quantum = 1,
                             .m_last = 512};
    EXPECT_DOUBLE_EQ(
        LatencyCalculator::inline_load_factor(one, audio.contract(48000.0 / 2048.0, 5.0, 0.5)),
        2048.0);
    const QuantumRange past_one{.m_hop = 1,
                                .m_units = 2048,
                                .m_first = 1536,
                                .m_quantum = 1,
                                .m_last = 3072};
    capi::HardContract unset = past_one.contract(48000.0 / 2048.0, 5.0, 0.5);
    unset.m_host_block_quantum = 0.0;
    EXPECT_DOUBLE_EQ(
        LatencyCalculator::inline_load_factor(one, past_one.contract(48000.0 / 2048.0, 5.0, 0.5)),
        4096.0 / 2049.0);
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(one, unset), 4.0 / 3.0)
        << "without a quantum the range's blocks are whole frames: none lies past one hop";
}

// Hybrid execution's delay and the driver thread's share under a quantum against the brute force
// over every block of the quantum, each as a fixed contract's one block, without a pickup and with
// one.
TEST(LatencyCalculatorQuantum, HybridCountsEveryBlockOfTheQuantum) {
    const std::vector<QuantumRange> ranges{
        {.m_hop = 1, .m_units = 2048, .m_first = 1, .m_quantum = 1, .m_last = 4096},
        {.m_hop = 1, .m_units = 4, .m_first = 4, .m_quantum = 3, .m_last = 32},
        {.m_hop = 4, .m_units = 8, .m_first = 3, .m_quantum = 5, .m_last = 200},
        {.m_hop = 64, .m_units = 1, .m_first = 33, .m_quantum = 7, .m_last = 400},
        {.m_hop = 512, .m_units = 1, .m_first = 64, .m_quantum = 64, .m_last = 2048}};
    for (const QuantumRange& range : ranges) {
        const capi::Derived derived = streams({range.m_hop}, {range.m_hop});
        for (const double ratio : {0.0, 0.5, 1.0}) {
            for (const uint32_t parallel : {1U, 2U, 4U}) {
                for (const auto [time_ms, pickup_ms] : {std::pair<double, double>{0.05, 0.0},
                                                        {1.0, 0.0},
                                                        {5.0, 0.0},
                                                        {30.0, 0.0},
                                                        {0.05, 0.1},
                                                        {1.0, 0.1},
                                                        {5.0, 0.5}}) {
                    const double rate = 48000.0;
                    int64_t delay = 0;
                    double share = 0.0;
                    for (const int64_t block : range.blocks()) {
                        const capi::HardContract fixed =
                            hard_contract(range.samples(block), rate, time_ms, ratio);
                        delay = std::max(delay,
                                         LatencyCalculator::hybrid_delay(derived,
                                                                         fixed,
                                                                         parallel,
                                                                         time_ms,
                                                                         pickup_ms));
                        share = std::max(share,
                                         LatencyCalculator::hybrid_driver_share(derived,
                                                                                fixed,
                                                                                parallel,
                                                                                time_ms,
                                                                                pickup_ms));
                    }
                    const capi::HardContract on_quantum = range.contract(rate, time_ms, ratio);
                    EXPECT_EQ(LatencyCalculator::hybrid_delay(derived,
                                                              on_quantum,
                                                              parallel,
                                                              time_ms,
                                                              pickup_ms),
                              delay)
                        << range.describe() << ", k " << parallel << ", " << time_ms << " ms, "
                        << pickup_ms << " ms pickup";
                    EXPECT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                            on_quantum,
                                                                            parallel,
                                                                            time_ms,
                                                                            pickup_ms),
                                     share)
                        << range.describe() << ", k " << parallel << ", " << time_ms << " ms, "
                        << pickup_ms << " ms pickup";
                }
            }
        }
    }
}

namespace {

/// What a stream of hop `output_hop` needs behind a sequence of calls on a quantum's blocks when
/// every inference a call completes is collected in that call (inline execution, and the
/// adaptation part of every execution): by call k the host has moved floor(A_k) whole samples of
/// every stream (the accumulation rule, A_k the blocks so far in hops), the inferences the calls
/// completed cover floor(A_k / 1) hops, and the difference, in samples of the stream, is what the
/// latency must hold. Exact integers over `units_per_hop`.
int64_t brute_inline_need(const std::vector<int64_t>& sequence,
                          int64_t units_per_hop,
                          int64_t output_hop) {
    int64_t position = 0;
    int64_t need = 0;
    for (const int64_t block : sequence) {
        position += block;
        const int64_t moved = position * output_hop / units_per_hop;
        const int64_t produced = output_hop * (position / units_per_hop);
        need = std::max(need, moved - produced);
    }
    return need;
}

}  // namespace

// Random block sequences on a quantum's grid under the latency a session with no inference time is
// sized for (inline execution's): the latency holds every sequence, exactly, against the brute
// force of the accumulation rule (a sample moves once a whole one has accumulated, a varying block
// included). The issue's control-rate model: audio blocks of 1 to 512 samples over 2048 on anchors
// of hop 1 and 4 frames, with outputs of the anchor's hop and of others; and other quanta.
TEST(LatencyCalculatorQuantum, VaryingBlocksOnTheQuantumAreCoveredInline) {
    const std::vector<QuantumRange> ranges{
        {.m_hop = 1, .m_units = 2048, .m_first = 1, .m_quantum = 1, .m_last = 512},
        {.m_hop = 4, .m_units = 2048, .m_first = 1, .m_quantum = 1, .m_last = 512},
        {.m_hop = 4, .m_units = 2048, .m_first = 64, .m_quantum = 64, .m_last = 512},
        {.m_hop = 3, .m_units = 4, .m_first = 2, .m_quantum = 3, .m_last = 30},
        {.m_hop = 64, .m_units = 1, .m_first = 16, .m_quantum = 16, .m_last = 256}};
    std::mt19937 random(294);
    size_t reached = 0;
    size_t checked = 0;
    for (const QuantumRange& range : ranges) {
        const std::vector<int64_t> blocks = range.blocks();
        std::uniform_int_distribution<size_t> pick(0, blocks.size() - 1);
        for (const int64_t output_hop : {range.m_hop, int64_t{1}, 2 * range.m_hop, int64_t{5}}) {
            const capi::Derived derived = streams({range.m_hop}, {output_hop});
            const LatencyCalculator sized(derived, range.contract(48000.0, 0.0, 0.5), 1, 0.0, 0.0);
            const unsigned int latency = sized.get_synced_output_latencies()[0];
            int64_t worst = 0;
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<int64_t> sequence(4000);
                for (int64_t& block : sequence) { block = blocks[pick(random)]; }
                const int64_t need = brute_inline_need(sequence, range.units_per_hop(), output_hop);
                EXPECT_LE(need, static_cast<int64_t>(latency))
                    << range.describe() << ", output hop " << output_hop << ", trial " << trial;
                worst = std::max(worst, need);
            }
            if (std::cmp_equal(worst, latency)) { ++reached; }
            ++checked;
        }
    }
    EXPECT_EQ(reached, checked) << "random sequences reach the reported latency: it is no larger";
}
