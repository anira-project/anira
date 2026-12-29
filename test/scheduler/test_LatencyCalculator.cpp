#include <anira/abi/enums.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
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
#include "scheduler/ChunkDeadline.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/TimeEstimate.h"
#include "scheduler/Warmup.h"

using namespace anira;

namespace {
/// A uniform integer in [low, high] from the engine's raw output. std::mt19937's sequence is the
/// standard's, while every std:: distribution is its library's own (libstdc++, libc++ and the MSVC
/// STL draw differently from one engine), so the randomized cases of this file, and the counts that
/// check what they cover, are the same on every platform.
int64_t draw(std::mt19937& random, int64_t low, int64_t high) {
    const auto span = static_cast<uint64_t>(high - low) + 1U;
    return low + static_cast<int64_t>(static_cast<uint64_t>(random()) % span);
}

/// A uniform double in [0, 1) from the engine's raw output (draw()).
double draw_unit(std::mt19937& random) {
    return static_cast<double>(random()) / 4294967296.0;
}
}  // namespace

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

// An output's latency in its samples, floor(P n / d): reduced by gcd(P, d) first, so that a hop of
// 2^32 over 2^32 units forms no product past int64; exact in int64 where the reduced product fits,
// else rounded up in long double (at most one long: (2^33 + 1) 2^31 / (2^33 + 3) is just below
// 2^31 - 1/2); refused past 2^32 - 1 samples, in either branch. A latency that synchronising raises
// past that is refused too: outputs of hops 1 and 2^20 at 0 and 2^32 - 1 samples share a delay of
// 4096 hops of the first, 2^32 samples of the second.
TEST(LatencyCalculatorArithmetic, ALatencyInSamplesReducesBeforeItMultiplies) {
    EXPECT_EQ(LatencyCalculator::latency_samples(int64_t{1} << 32, 4095, int64_t{1} << 32), 4095U);
    EXPECT_EQ(LatencyCalculator::latency_samples(512, 3, 4), 384U);
    EXPECT_EQ(LatencyCalculator::latency_samples(7, 10, 4), 17U) << "the floor of 70 / 4";
    const unsigned int rounded = LatencyCalculator::latency_samples((int64_t{1} << 33) + 1,
                                                                    int64_t{1} << 31,
                                                                    (int64_t{1} << 33) + 3);
    EXPECT_GE(rounded, (1U << 31) - 1U);
    EXPECT_LE(rounded, 1U << 31);
    EXPECT_EQ(LatencyCalculator::latency_samples(std::numeric_limits<unsigned int>::max(), 1, 1),
              std::numeric_limits<unsigned int>::max());
    EXPECT_THROW(static_cast<void>(LatencyCalculator::latency_samples(int64_t{1} << 32, 1, 1)),
                 std::invalid_argument);
    EXPECT_THROW(
        static_cast<void>(
            LatencyCalculator::latency_samples((int64_t{1} << 40) + 1, int64_t{1} << 40, 3)),
        std::invalid_argument);
    EXPECT_THROW(static_cast<void>(LatencyCalculator::sync_latencies(
                     {0U, std::numeric_limits<unsigned int>::max()},
                     {1, size_t{1} << 20})),
                 std::invalid_argument);
    // Refused before the product forms: 2^32 - 1 steps of hops 1 and 2^40 would pass int64.
    if constexpr (sizeof(size_t) > 4) {
        EXPECT_THROW(static_cast<void>(LatencyCalculator::sync_latencies(
                         {std::numeric_limits<unsigned int>::max(), 0U},
                         {1, static_cast<size_t>(uint64_t{1} << 40)})),
                     std::invalid_argument);
    }
    // The largest a ring counts is still taken, alone and as a product: hops 3 and 1 at 2^32 - 1
    // and 0 samples meet at (2^32 - 1) / 3 steps, 2^32 - 1 samples of the first.
    constexpr unsigned int k_most = std::numeric_limits<unsigned int>::max();
    EXPECT_EQ(LatencyCalculator::sync_latencies({k_most}, {1}), std::vector<unsigned int>{k_most});
    EXPECT_EQ(LatencyCalculator::sync_latencies({k_most, 0U}, {3, 1}),
              (std::vector<unsigned int>{k_most, k_most / 3}));
}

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
        // The closed form's S; the slots also count a call that returns early (the time-based
        // oracle, ConstantBlocksStillEqualTheClosedForms).
        EXPECT_EQ(calculator.get_num_structs_over_grid(), oracle.m_num_structs) << describe(c);
        EXPECT_GE(calculator.get_num_structs(), oracle.m_num_structs) << describe(c);
        // Where every Streamed output has at least q samples per hop (a whole block: q = 1) a call
        // returning early leaves no more than S counts.
        const auto q = static_cast<size_t>(calculator.get_block_hops().m_denominator);
        if (std::ranges::all_of(c.m_output_sizes,
                                [q](size_t size) { return size == 0 || size >= q; })) {
            EXPECT_EQ(calculator.get_num_structs(), oracle.m_num_structs) << describe(c);
        }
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
    size_t more_slots = 0;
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
            // Where the synchronization raised no latency and every output has at least q samples
            // per hop, a call returning early leaves no more than S counts; a raised latency lets
            // it leave more.
            const auto q = static_cast<size_t>(calculator.get_block_hops().m_denominator);
            if (synced == oracle.m_latency &&
                std::ranges::all_of(outputs, [q](size_t size) { return size == 0 || size >= q; })) {
                EXPECT_EQ(calculator.get_num_structs(), oracle.m_num_structs) << describe(c);
            }
            if (calculator.get_num_structs() > oracle.m_num_structs) { ++more_slots; }
            ++checked;
        }
    }
    EXPECT_GT(checked, 1000u);
    EXPECT_GT(raised, 100u) << "the cases must include outputs the synchronization raises";
    EXPECT_GT(off_whole_hops, 100u) << "and coherent figures below a whole number of hops";
    EXPECT_GT(more_slots, 0u) << "and slots a call returning early raises";
}

TEST(LatencyCalculatorClosedForm, InfeasibleConfigIsFlagged) {
    // 2 hops of work per hop on 2 processors: the inference threads cannot keep up.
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
// The brute force of a range's grid without a quantum (the default, one anchor element): every
// block of j = first .. floor(rho H) samples of the anchor's stream (hop H) as a fixed host block,
// at the case's pickup, `first` the range's smallest block (host_block_min, half the largest under
// make_hard's range); the largest inference term (latency minus its own adaptation (q_j - 1) /
// q_j, as a numerator over H) and the largest slot count.
struct GridWorstCase {
    int64_t m_inference_numerator = 0;
    size_t m_num_structs = 0;
};

GridWorstCase brute_force_grid(const capi::Derived& derived,
                               const OracleCase& c,
                               int64_t grid_hop,
                               int64_t first) {
    GridWorstCase worst;
    int64_t const max_block = c.m_p * grid_hop / c.m_q;
    EXPECT_GE(max_block, first);
    for (int64_t j = first; j <= max_block; ++j) {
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
        worst.m_num_structs = std::max(worst.m_num_structs, fixed.get_num_structs_over_grid());
    }
    return worst;
}
}  // namespace

// The breakpoint evaluation against a brute force over the whole grid of a range without a
// quantum: every whole sample of the anchor's stream (hop 64) from the range's smallest block, half
// the largest, up to the largest (D28: from host_block_min, no longer from one sample). Outputs of
// hops up to the anchor's: the grid is the anchor's samples whatever the outputs' hops.
TEST(LatencyCalculatorClosedForm, ARangeEqualsTheMaximumOverEveryBlockOfItsGrid) {
    size_t checked = 0;
    size_t raised = 0;
    for (OracleCase const& c : oracle_cases()) {
        if (c.m_reference != 64 || c.m_output_sizes[0] > 64) { continue; }
        // The brute force sweeps whole samples of the anchor, so the largest host block, and
        // the smallest (half of it), must be whole ones.
        if ((c.m_p * 32) % c.m_q != 0) { continue; }
        capi::Derived const derived = make_derived(c);
        LatencyCalculator const range = calculator_of(derived, make_hard(c, true), c);
        if (!range.is_feasible()) { continue; }

        int64_t const grid_hop = 64;
        GridWorstCase const worst = brute_force_grid(derived, c, grid_hop, c.m_p * 32 / c.m_q);
        int64_t const expected_numerator = (grid_hop - 1) + worst.m_inference_numerator;
        auto const size = static_cast<int64_t>(c.m_output_sizes[0]);
        auto const expected = static_cast<unsigned int>(size * expected_numerator / grid_hop);
        EXPECT_EQ(range.get_num_structs_over_grid(), worst.m_num_structs) << describe(c);
        EXPECT_NEAR(range.get_latency_hops_over_grid(),
                    static_cast<double>(expected_numerator) / static_cast<double>(grid_hop),
                    1e-9);
        // What the session reports: the grid's figures, raised where a sequence of its blocks
        // needs more (#228; on the grid's units, 1/64 hops).
        const int64_t reported_numerator =
            std::llround(range.get_latency_hops_over_sequences() * static_cast<double>(grid_hop));
        EXPECT_GE(reported_numerator, expected_numerator) << describe(c);
        EXPECT_EQ(range.get_synced_output_latencies()[0],
                  static_cast<unsigned int>(size * reported_numerator / grid_hop))
            << describe(c);
        EXPECT_GE(range.get_synced_output_latencies()[0], expected) << describe(c);
        EXPECT_GE(range.get_num_structs(), worst.m_num_structs) << describe(c);
        if (reported_numerator > expected_numerator) { ++raised; }
        ++checked;
    }
    EXPECT_GT(checked, 100u);
    EXPECT_GT(raised, 10u) << "the cases must include ranges a sequence of blocks raises";
}

// Several Streamed outputs over a range: every output's own figure is the larger of the fixed
// block's floor(P_i Lambda) and the grid's floor(P_i Lambda'), the grid the anchor's whole samples
// from the smallest block (hop 64, whatever the other streams' hops); the synchronized figures are
// the least coherent ones at or above those.
TEST(LatencyCalculatorClosedForm, ARangeSynchronizesSeveralStreamedOutputs) {
    size_t checked = 0;
    for (OracleCase const& timing : oracle_timings()) {
        if (timing.m_reference != 64 || (timing.m_p * 32) % timing.m_q != 0) { continue; }
        for (std::vector<size_t> const& outputs : {std::vector<size_t>{64, 64},
                                                   std::vector<size_t>{64, 16},
                                                   std::vector<size_t>{48, 64},
                                                   std::vector<size_t>{1, 64, 40},
                                                   std::vector<size_t>{64, 0, 24},
                                                   std::vector<size_t>{64, 256}}) {
            OracleCase c = timing;
            c.m_output_sizes = outputs;
            capi::Derived const derived = make_derived(c);
            LatencyCalculator const range = calculator_of(derived, make_hard(c, true), c);
            if (!range.is_feasible()) { continue; }
            LatencyCalculator const fixed = calculator_of(derived, make_hard(c), c);

            int64_t const grid_hop = 64;
            int64_t const grid_numerator =
                (grid_hop - 1) +
                brute_force_grid(derived, c, grid_hop, c.m_p * 32 / c.m_q).m_inference_numerator;
            // A sequence of the grid's blocks may need more than every block held (#228): its
            // figure on the grid's units where it does.
            int64_t sequence_numerator = 0;
            if (range.get_latency_hops_over_sequences() > range.get_latency_hops_over_grid()) {
                sequence_numerator = std::llround(range.get_latency_hops_over_sequences() *
                                                  static_cast<double>(grid_hop));
            }
            std::vector<unsigned int> floors = floors_of(fixed, outputs);
            for (size_t i = 0; i < outputs.size(); ++i) {
                auto const grid_floor = static_cast<unsigned int>(
                    static_cast<int64_t>(outputs[i]) *
                    std::max(grid_numerator, sequence_numerator) / grid_hop);
                floors[i] = std::max(floors[i], grid_floor);
            }
            EXPECT_EQ(range.get_synced_output_latencies(), least_coherent(floors, outputs))
                << describe(c);
            ++checked;
        }
    }
    EXPECT_GT(checked, 100u);
}

TEST(LatencyCalculatorClosedForm, ALargeRangeIsImmediate) {
    // Issue M0.5 of the v3 architecture notes: the former countdown stepped a float from the
    // greatest relative block size down to 1 and stalled above 2^24. This block is 2^25
    // samples of a 1-sample control input; the closed form evaluates a handful of
    // breakpoints instead, over the range from 2^24 samples.
    capi::Derived const derived = streams({1}, {1});
    capi::HardContract const host =
        hard_contract(static_cast<double>(int64_t{1} << 25), 8000.0, 1.0, 0.0, true);
    LatencyCalculator const calculator = at_contract(derived, host, 2);
    EXPECT_EQ(calculator.get_block_hops().m_numerator, int64_t{1} << 25);
    EXPECT_EQ(calculator.get_block_hops().m_denominator, 1);
    EXPECT_TRUE(std::isfinite(calculator.get_latency_hops_over_grid()));
    EXPECT_GE(calculator.get_latency_hops_over_grid(), calculator.get_latency_hops());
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
    size_t raised = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<size_t> hops;
        const int64_t count = draw(random, 1, 4);
        while (std::ranges::count_if(hops, [](size_t hop) { return hop > 0; }) < count) {
            hops.push_back(draw(random, 0, 99) < 15 ? 0
                                                    : static_cast<size_t>(draw(random, 1, 2048)));
        }
        // Even trials: one Lambda = numerator / denominator for every output, floor(P_i Lambda).
        // Odd trials: an arbitrary figure per output, up to four of its hops.
        int64_t const denominator = draw(random, 1, 600);
        int64_t const numerator = draw(random, 0, 4 * denominator);
        std::vector<unsigned int> latencies;
        for (size_t const hop : hops) {
            auto const p = static_cast<int64_t>(hop);
            int64_t const figure =
                trial % 2 == 0 ? p * numerator / denominator : draw(random, 0, 4 * p);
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
// P * ceil(b / P) / b, for hops 1 to 64 and a few audio hops, over every range up to four hops
// without a quantum (the default: one anchor element from host_block_min): the walk's evaluations
// are the maximum.
TEST(LatencyCalculatorInline, TheLoadFactorIsTheMaximumOverEveryBlockOfTheRange) {
    std::vector<int64_t> hops;
    for (int64_t hop = 1; hop <= 64; ++hop) { hops.push_back(hop); }
    for (const int64_t hop : {128, 441, 512}) { hops.push_back(hop); }
    for (const int64_t hop : hops) {
        const capi::Derived derived = streams({hop}, {hop});
        const int64_t limit = 4 * hop;
        // Every range for a small hop; for the audio hops every smallest block with a few largest.
        const int64_t stride = hop <= 64 ? 1 : 7;
        for (int64_t block_min = 1; block_min <= limit; block_min += stride) {
            for (int64_t block_max = block_min; block_max <= limit;
                 block_max += hop <= 64 ? 1 : hop / 2 + 1) {
                double brute = 0.0;
                for (int64_t block = block_min; block <= block_max; ++block) {
                    const int64_t completed = (block + hop - 1) / hop;
                    brute =
                        std::max(brute,
                                 static_cast<double>(hop * completed) / static_cast<double>(block));
                }
                capi::HardContract hard =
                    hard_contract(static_cast<double>(block_max), 48000.0, 5.0, 0.5);
                hard.m_host_block_min = static_cast<double>(block_min);
                ASSERT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard), brute)
                    << "hop " << hop << ", blocks " << block_min << " to " << block_max;
            }
        }
    }
}

namespace {

/// The blocks of a range without a quantum, by its definition (D28), in units of 1/`per_sample`
/// samples of the anchor's stream: the two ends, `min_units` and `max_units`, as they are, and
/// every multiple of the default quantum strictly between them, one anchor element (`per_sample`
/// units), or the smallest block where that is smaller.
std::vector<int64_t> default_grid_blocks(int64_t min_units, int64_t max_units, int64_t per_sample) {
    const int64_t quantum = std::min(min_units, per_sample);
    std::vector<int64_t> blocks{min_units};
    for (int64_t block = (min_units / quantum + 1) * quantum; block < max_units; block += quantum) {
        blocks.push_back(block);
    }
    if (max_units != min_units) { blocks.push_back(max_units); }
    return blocks;
}

/// The share ceil(b / P) P / b of a block of `units`, `per_hop` units per hop.
double block_share(int64_t units, int64_t per_hop) {
    const int64_t completed = (units + per_hop - 1) / per_hop;
    return static_cast<double>(completed * per_hop) / static_cast<double>(units);
}

}  // namespace

// A range without a quantum counts the multiples of its default quantum, one anchor element, or
// host_block_min where that is smaller, from host_block_min, whatever the other streams' hops: a
// stream faster than the anchor no longer adds its samples as blocks (D28, one grid for every
// figure; the worker's latency counts the same blocks). The brute force over those blocks equals
// the factor: for anchor hops 1, 2, 3 and 5 beside outputs of the anchor's hop, of 7 and of 16,
// ends on whole samples and between them (units of a half and a quarter sample), smallest blocks
// below one sample included, over ranges up to five hops.
TEST(LatencyCalculatorInline, ARangesBlocksAreTheDefaultQuantumsMultiples) {
    size_t checked = 0;
    for (const int64_t hop : {1, 2, 3, 5}) {
        for (const int64_t other : {hop, int64_t{7}, int64_t{16}}) {
            const capi::Derived derived = streams({hop}, {other});
            for (const int64_t per_sample : {1, 2, 4}) {
                const int64_t per_hop = hop * per_sample;
                for (int64_t min_units = 1; min_units <= 5 * per_hop; ++min_units) {
                    for (int64_t max_units = min_units; max_units <= 5 * per_hop; ++max_units) {
                        double brute = 0.0;
                        for (const int64_t block :
                             default_grid_blocks(min_units, max_units, per_sample)) {
                            brute = std::max(brute, block_share(block, per_hop));
                        }
                        const double unit = 1.0 / static_cast<double>(per_sample);
                        capi::HardContract hard =
                            hard_contract(static_cast<double>(max_units) * unit, 48000.0, 5.0, 0.5);
                        hard.m_host_block_min = static_cast<double>(min_units) * unit;
                        ASSERT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard),
                                         brute)
                            << "hop " << hop << ", output hop " << other << ", blocks of "
                            << min_units << " to " << max_units << " of 1/" << per_sample
                            << " sample";
                        ++checked;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 30000u);
    const capi::Derived one = streams({1}, {1});
    capi::HardContract to_two_and_a_half = hard_contract(2.5, 48000.0, 5.0, 0.5);
    to_two_and_a_half.m_host_block_min = 1.0;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(one, to_two_and_a_half), 1.2)
        << "the largest block, off the grid past a later hop edge";
    // A stream of 48 kHz audio beside a reference of one sample per hop, a range from 25 to 26
    // latent samples: its blocks are whole latent samples, 25 and 26, one inference each; the audio
    // stream's samples (25 + 1/48000 hops, completing 26) are no blocks of it.
    const capi::Derived latent_audio = streams({1}, {48000});
    capi::HardContract latent_range = hard_contract(26.0, 1.0, 5.0, 0.5);
    latent_range.m_host_block_min = 25.0;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(latent_audio, latent_range), 1.0);
    // A latent input of hop 1 beside an audio output of hop 2048, a range from 3/4 to 3/2 of a
    // latent sample: without a quantum the multiples of its smallest block, 3/4 and 3/2 (4/3);
    // with the audio sample declared as the quantum, the first block past one hop is one audio
    // sample more (2049/2048 hops, two inferences).
    const capi::Derived derived = streams({1}, {2048});
    capi::HardContract hard = hard_contract(1.5, 48000.0 / 2048.0, 5.0, 0.5);
    hard.m_host_block_min = 0.75;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard), 4.0 / 3.0);
    hard.m_host_block_quantum = 1.0 / 2048.0;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard), 4096.0 / 2049.0);
    const capi::Derived reference_finest = streams({512}, {256});
    capi::HardContract range = hard_contract(1024.0, 48000.0, 5.0, 0.5);
    range.m_host_block_min = 400.0;
    EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(reference_finest, range), 1024.0 / 513.0)
        << "one sample of the anchor past one hop";
}

// The block the inline load factor is reached at (worst_inline_block, which a refusal of an
// inline call names): the factor is inline_load_factor's, the block in samples of the anchor, and
// the hops a call of it completes. A range of an anchor of hop 512 from 400 to 1024 samples peaks
// one sample past the hop edge (513, two hops); a fractional range on the audio sample's quantum
// at 2049/2048 of a latent sample; a fixed block is its own; no host block is no block.
TEST(LatencyCalculatorInline, TheWorstInlineBlockIsTheOneTheFactorIsReachedAt) {
    const capi::Derived reference = streams({512}, {256});
    capi::HardContract range = hard_contract(1024.0, 48000.0, 5.0, 0.5);
    range.m_host_block_min = 400.0;
    LatencyCalculator::InlineBlock worst = LatencyCalculator::worst_inline_block(reference, range);
    EXPECT_DOUBLE_EQ(worst.m_load, LatencyCalculator::inline_load_factor(reference, range));
    EXPECT_DOUBLE_EQ(worst.m_load, 1024.0 / 513.0);
    EXPECT_DOUBLE_EQ(worst.m_block, 513.0);
    EXPECT_EQ(worst.m_inferences, 2);

    const capi::Derived latent = streams({1}, {2048});
    capi::HardContract fractional = hard_contract(1.5, 48000.0 / 2048.0, 5.0, 0.5);
    fractional.m_host_block_min = 0.75;
    fractional.m_host_block_quantum = 1.0 / 2048.0;
    worst = LatencyCalculator::worst_inline_block(latent, fractional);
    EXPECT_DOUBLE_EQ(worst.m_load, 4096.0 / 2049.0);
    EXPECT_DOUBLE_EQ(worst.m_block, 2049.0 / 2048.0);
    EXPECT_EQ(worst.m_inferences, 2);

    capi::HardContract fixed = hard_contract(128.0, 48000.0, 5.0, 0.5);
    fixed.m_host_block_min = 128.0;
    worst = LatencyCalculator::worst_inline_block(reference, fixed);
    EXPECT_DOUBLE_EQ(worst.m_load, 4.0) << "a quarter of a hop completes a whole one";
    EXPECT_DOUBLE_EQ(worst.m_block, 128.0);
    EXPECT_EQ(worst.m_inferences, 1);

    capi::HardContract none = hard_contract(128.0, 48000.0, 5.0, 0.5);
    none.m_host_block_max = 0.0;
    worst = LatencyCalculator::worst_inline_block(reference, none);
    EXPECT_DOUBLE_EQ(worst.m_load, 1.0);
    EXPECT_DOUBLE_EQ(worst.m_block, 0.0);
    EXPECT_EQ(worst.m_inferences, 0);
}

namespace {
/// Hybrid execution's two figures over the blocks `blocks` (units of 1/`per_hop` hops) by brute
/// force: a block of b hops completes c = ceil(b) hops in ceil(c / k) batches, the driver thread's
/// share (ceil(c / k) kappa + kappa_mu) / b, the pickup kappa_mu once per call, and the delay
/// max(0, ceil(share - beta)) calls (batch_delay's tolerance of 1e-6).
struct HybridBrute {
    double m_share = 0.0;
    int64_t m_delay = 0;
};

HybridBrute brute_hybrid(const std::vector<int64_t>& blocks,
                         int64_t per_hop,
                         int64_t parallel,
                         double kappa,
                         double pickup,
                         double beta) {
    HybridBrute brute;
    for (const int64_t units : blocks) {
        const int64_t chunks = (units + per_hop - 1) / per_hop;
        const int64_t batches = (chunks + parallel - 1) / parallel;  // ceil(c / k)
        const double block_hops = static_cast<double>(units) / static_cast<double>(per_hop);
        const double share = ((static_cast<double>(batches) * kappa) + pickup) / block_hops;
        brute.m_share = std::max(brute.m_share, share);
        const double remaining = share - beta;
        const int64_t delay =
            remaining <= 1e-6 ? 0 : static_cast<int64_t>(std::ceil(remaining - 1e-6));
        brute.m_delay = std::max(brute.m_delay, delay);
    }
    return brute;
}
}  // namespace

// Hybrid's block walk counts a range's blocks as the inline load and the worker's latency do: the
// two ends as they are and every multiple of the default quantum between them, one anchor element
// or the smallest block where that is smaller, whatever the other streams' hops. The share
// (hybrid_driver_share) and the delay (hybrid_delay) equal the brute force over those blocks for
// anchor hops 1, 2 and 3 beside outputs of the anchor's hop and of 9, ends on whole samples and
// half a sample off, ranges up to four hops, k = 2 and 4, two inference times, and pickups of
// none, 0.3 and 1.4 hop periods, once per call: a pickup weighs more in a smaller block, so the
// worst block moves towards the smallest one of its stretch's first blocks. Through the contract: a
// latent input of hop 1 beside an audio output of hop 2048, a range from 2 to 3 latent samples,
// k = 2: whole latent samples, 2 and 3, give 2/3 per hop period of inference time and at 0.7 hop
// periods no delay (the audio sample past two hops, 2 + 1/2048 hops in two batches, is no block of
// it; with the audio sample declared as the quantum it is: 2 * 2048 / 4097 and a delay of one).
TEST(LatencyCalculatorHybrid, ARangesBlocksAreTheDefaultQuantumsMultiples) {
    constexpr double k_rate = 1000.0;  // a time of kappa * hop ms is kappa hop periods
    constexpr double k_beta = 0.5;
    for (const int64_t hop : {1, 2, 3}) {
        for (const int64_t other : {hop, int64_t{9}}) {
            const capi::Derived derived = streams({hop}, {other});
            constexpr int64_t k_per_sample = 2;  // half samples
            const int64_t per_hop = hop * k_per_sample;
            for (int64_t min_units = 1; min_units <= 4 * per_hop; ++min_units) {
                for (int64_t max_units = min_units; max_units <= 4 * per_hop; ++max_units) {
                    capi::HardContract hard =
                        hard_contract(static_cast<double>(max_units) / k_per_sample,
                                      k_rate,
                                      5.0,
                                      k_beta);
                    hard.m_host_block_min = static_cast<double>(min_units) / k_per_sample;
                    const std::vector<int64_t> blocks =
                        default_grid_blocks(min_units, max_units, k_per_sample);
                    for (const uint32_t parallel : {2U, 4U}) {
                        for (const double kappa : {0.7, 1.9}) {
                            for (const double pickup : {0.0, 0.3, 1.4}) {
                                const HybridBrute brute =
                                    brute_hybrid(blocks, per_hop, parallel, kappa, pickup, k_beta);
                                const double time_ms = kappa * static_cast<double>(hop);
                                const double pickup_ms = pickup * static_cast<double>(hop);
                                ASSERT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                                        hard,
                                                                                        parallel,
                                                                                        time_ms,
                                                                                        pickup_ms),
                                                 brute.m_share)
                                    << "hop " << hop << ", output hop " << other << ", "
                                    << min_units << " to " << max_units << " half samples, k "
                                    << parallel << ", kappa " << kappa << ", pickup " << pickup;
                                ASSERT_EQ(LatencyCalculator::hybrid_delay(derived,
                                                                          hard,
                                                                          parallel,
                                                                          time_ms,
                                                                          pickup_ms),
                                          brute.m_delay)
                                    << "hop " << hop << ", output hop " << other << ", "
                                    << min_units << " to " << max_units << " half samples, k "
                                    << parallel << ", kappa " << kappa << ", pickup " << pickup;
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
        2.0 / 3.0)
        << "whole latent samples, 2 and 3: the block of 3 in two batches";
    const double kappa_ms = 0.7 * hop_period_ms;
    EXPECT_EQ(LatencyCalculator::hybrid_delay(latent_audio, hard, 2, kappa_ms, 0.0), 0)
        << "0.7 * 2 / 3 - 0.5 below 0";
    hard.m_host_block_quantum = 1.0 / 2048.0;
    EXPECT_DOUBLE_EQ(
        LatencyCalculator::hybrid_driver_share(latent_audio, hard, 2, hop_period_ms, 0.0),
        2.0 * 2048.0 / 4097.0)
        << "the declared audio sample: the block one audio sample past two hops";
    EXPECT_EQ(LatencyCalculator::hybrid_delay(latent_audio, hard, 2, kappa_ms, 0.0), 1)
        << "0.70 * 2048 / 4097 * 2 - 0.5 above 0";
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

// A declared quantum of one sample over a range from a whole sample is the default quantum (one
// anchor element), so every figure is the grid's without a quantum, bit for bit: the worker's
// latency, latency in hops and struct count over the oracle's timings, feasible or not, and the
// inline load and hybrid's delay and load over every range with whole ends of a few hops.
TEST(LatencyCalculatorQuantum, QuantumOneIsTheDefaultOverWholeSamples) {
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
        EXPECT_EQ(quantum_one.get_latency_hops_over_grid(), unset.get_latency_hops_over_grid())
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

// A range that starts above one sample: with a quantum or without, the worker counts the range's
// blocks from host_block_min (D28; #228's "make block_min count"), where 2.x's walk and the range
// without a quantum before D28 counted every whole sample from one on. So the default is a quantum
// of one sample, and a range from 32 samples never asks more than the same range from one and,
// for a model whose smaller blocks need more, asks less.
TEST(LatencyCalculatorQuantum, WithOrWithoutAQuantumTheWorkerCountsFromTheSmallestBlock) {
    size_t lower = 0;
    for (const OracleCase& timing : oracle_timings()) {
        if (timing.m_reference != 64 || (timing.m_p * 64) % timing.m_q != 0) { continue; }
        const int64_t block_max = timing.m_p * 64 / timing.m_q;
        if (block_max < 64) { continue; }
        const capi::Derived derived = streams({64}, {64});
        const auto contract = [&](double block_min, double quantum) {
            return quantum_contract(block_min,
                                    static_cast<double>(block_max),
                                    quantum,
                                    8000.0,
                                    static_cast<double>(timing.m_inference_samples) / 8.0,
                                    static_cast<double>(timing.m_beta_quarters) / 4.0);
        };
        const LatencyCalculator unset = calculator_of(derived, contract(32.0, 0.0), timing);
        const LatencyCalculator quantum_one = calculator_of(derived, contract(32.0, 1.0), timing);
        const LatencyCalculator from_one = calculator_of(derived, contract(1.0, 0.0), timing);
        if (!unset.is_feasible()) { continue; }
        EXPECT_EQ(unset.get_synced_output_latencies(), quantum_one.get_synced_output_latencies())
            << describe(timing);
        EXPECT_EQ(unset.get_num_structs(), quantum_one.get_num_structs()) << describe(timing);
        EXPECT_LE(unset.get_synced_output_latencies()[0], from_one.get_synced_output_latencies()[0])
            << describe(timing);
        if (unset.get_synced_output_latencies()[0] < from_one.get_synced_output_latencies()[0]) {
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
                        structs = std::max(structs, fixed.get_num_structs_over_grid());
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
                        // Without the quantum the range counts the multiples of the default,
                        // short where a block of the declared quantum needs more.
                        if (LatencyCalculator(derived, unset, n, budget_ms, pickup_ms)
                                .get_latency_hops_over_grid() <
                            (static_cast<double>(latency_numerator) /
                             static_cast<double>(units_per_hop)) -
                                1e-9) {
                            ++short_without_quantum;
                        }
                        // The session reports the grid's figure, raised where a sequence of its
                        // blocks needs more (#228), on the grid's units.
                        const int64_t reported =
                            std::llround(on_quantum.get_latency_hops_over_sequences() *
                                         static_cast<double>(units_per_hop));
                        EXPECT_GE(reported, latency_numerator) << range.describe();
                        EXPECT_EQ(on_quantum.get_synced_output_latencies()[0],
                                  static_cast<unsigned int>(output_hop * reported / units_per_hop))
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n
                            << ", output hop " << output_hop;
                        EXPECT_GE(on_quantum.get_synced_output_latencies()[0], expected)
                            << range.describe();
                        EXPECT_EQ(on_quantum.get_num_structs_over_grid(), structs)
                            << range.describe() << ", kappa " << sixteenths << "/16, pickup "
                            << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n;
                        EXPECT_GE(on_quantum.get_num_structs(), structs) << range.describe();
                        EXPECT_NEAR(on_quantum.get_latency_hops_over_grid(),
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
// quantum: a grid of that one block (block_grid answers it before the quantum is rationalised),
// and the worker's figures, the inline load and hybrid's figures are the fixed block's.
TEST(LatencyCalculatorQuantum, EndsOfOneBlockAreTheFixedContract) {
    const capi::Derived derived = streams({1}, {4});
    const capi::HardContract fixed = quantum_contract(0.25, 0.25, 0.0, 93.75, 1.0, 0.5);
    const auto one_block = [&derived](const capi::HardContract& hard) {
        const LatencyCalculator::BlockGrid grid = LatencyCalculator::block_grid(derived, hard);
        return grid.m_first == grid.m_last && grid.m_quantum == grid.m_last;
    };
    EXPECT_TRUE(one_block(fixed));
    for (const double quantum : {1e-9, 1e-12}) {
        const capi::HardContract close =
            quantum_contract(0.25, 0.25 * (1.0 + 1e-8), quantum, 93.75, 1.0, 0.5);
        EXPECT_TRUE(one_block(close));
        for (const uint32_t n : {1U, 2U}) {
            const LatencyCalculator a = at_contract(derived, fixed, n);
            const LatencyCalculator b = at_contract(derived, close, n);
            EXPECT_EQ(b.get_synced_output_latencies(), a.get_synced_output_latencies());
            EXPECT_EQ(b.get_num_structs(), a.get_num_structs());
            EXPECT_EQ(b.get_latency_hops_over_grid(), a.get_latency_hops_over_grid());
            EXPECT_EQ(LatencyCalculator::hybrid_delay(derived, close, n + 1, 30.0, 0.1),
                      LatencyCalculator::hybrid_delay(derived, fixed, n + 1, 30.0, 0.1));
            EXPECT_EQ(LatencyCalculator::hybrid_driver_share(derived, close, n + 1, 30.0, 0.1),
                      LatencyCalculator::hybrid_driver_share(derived, fixed, n + 1, 30.0, 0.1));
        }
        EXPECT_EQ(LatencyCalculator::inline_load_factor(derived, close),
                  LatencyCalculator::inline_load_factor(derived, fixed));
    }
    // Ends about 1000 hops out, a relative 5e-7 apart, with the quantum their width (1/2000 hop,
    // a legal quantum) and without one: one block, 1000 hops, where a range from a quarter hop
    // (blocks of a quarter hop to 1000 hops beside the output of hop 4) asks more of the worker at
    // an inference of 0.9 hop periods and a driver ratio of 0.5.
    const capi::HardContract fixed_far = quantum_contract(1000.0, 1000.0, 0.0, 93.75, 9.6, 0.5);
    const capi::HardContract close_far =
        quantum_contract(1000.0, 1000.0005, 0.0005, 93.75, 9.6, 0.5);
    EXPECT_TRUE(one_block(close_far));
    capi::HardContract without_quantum = close_far;
    without_quantum.m_host_block_quantum = 0.0;
    EXPECT_TRUE(one_block(without_quantum));
    const capi::HardContract from_a_quarter =
        quantum_contract(0.25, 1000.0005, 0.0, 93.75, 9.6, 0.5);
    for (const uint32_t n : {1U, 2U}) {
        const LatencyCalculator a = at_contract(derived, fixed_far, n);
        const LatencyCalculator b = at_contract(derived, close_far, n);
        EXPECT_EQ(b.get_synced_output_latencies(), a.get_synced_output_latencies());
        EXPECT_EQ(b.get_num_structs(), a.get_num_structs());
        EXPECT_EQ(b.get_latency_hops_over_grid(), a.get_latency_hops_over_grid());
        EXPECT_EQ(at_contract(derived, without_quantum, n).get_synced_output_latencies(),
                  a.get_synced_output_latencies());
        EXPECT_GT(at_contract(derived, from_a_quarter, n).get_synced_output_latencies()[0],
                  a.get_synced_output_latencies()[0])
            << "a range from a quarter hop asks more here: the case tells the two apart";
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
    EXPECT_EQ(LatencyCalculator::block_grid(derived, widest).m_hop, int64_t{1048576} * 2047);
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
// still pass, 2^20 * 2049 do not. The default quantum is held to the same rules: a smallest block
// below the anchor element is the quantum then, and its ends' denominators make the grid.
TEST(LatencyCalculatorQuantum, AGridItCannotRepresentIsRefused) {
    const capi::Derived derived = streams({1}, {1});
    const auto refusal = [&derived](double block_min, double block_max, double quantum) {
        try {
            static_cast<void>(LatencyCalculator::block_grid(
                derived,
                quantum_contract(block_min, block_max, quantum, 93.75, 1.0, 0.5)));
        } catch (const std::invalid_argument& error) { return std::string(error.what()); }
        return std::string();
    };
    const double sample = 1.0 / 1048576.0;  // 2^-20
    EXPECT_EQ(
        LatencyCalculator::block_grid(derived,
                                      quantum_contract(sample, 1.0, 1.0 / 2047.0, 93.75, 1.0, 0.5))
            .m_hop,
        int64_t{1048576} * 2047);
    EXPECT_NE(refusal(sample, 1.0, 1.0 / 2049.0).find("at most 2^31 steps per hop"),
              std::string::npos);
    EXPECT_NE(refusal(1.0 / 1048573.0, 1.0, 1.0 / 1048571.0).find("at most 2^31 steps per hop"),
              std::string::npos);
    EXPECT_NE(refusal(1e-7, 1.0, 1e-7).find("too small to represent"), std::string::npos);
    EXPECT_NE(refusal(0.5, 1.0, 1e-9).find("too small to represent"), std::string::npos);
    EXPECT_THROW(at_contract(derived, quantum_contract(1e-7, 1.0, 1e-7, 93.75, 1.0, 0.5), 1),
                 std::invalid_argument);
    // Without a quantum: the smallest block too small to represent, and ends whose denominators
    // share no grid of 2^31 steps.
    EXPECT_NE(refusal(1e-7, 1.0, 0.0).find("too small to represent"), std::string::npos);
    EXPECT_NE(refusal(1.0 / 1048573.0, 3.0 / 1048571.0, 0.0).find("at most 2^31 steps per hop"),
              std::string::npos);
    EXPECT_EQ(refusal(1.0 / 1048573.0, 1.0, 0.0), "") << "a whole largest block keeps the grid";
    // A largest block of more than 2^48 units of its grid: 2^44 frames on a grid of 2^-20, without
    // a quantum and with one, which would wrap a block, or the quantum to 0, in int64.
    const double huge = 17592186044416.0;  // 2^44
    EXPECT_NE(refusal(1.0 / 1048576.0, huge, 0.0).find("too large to count its blocks"),
              std::string::npos);
    EXPECT_NE(refusal(1.0 / 1048576.0, huge + (huge / 4.0), huge).find("too large"),
              std::string::npos);
    EXPECT_EQ(refusal(1.0 / 1048576.0, 268435456.0, 0.0), "") << "2^28 frames on 2^-20: 2^48";
}

// A quantum at or above the largest block has no multiple between the ends: the range is its two
// ends, whatever the quantum's size, the largest finite double included (it is legal at the
// setter, and was rationalised and scaled into int64 before). Over hop 64 the range from 32 to 64
// on 64, 65, 1e13, 1e300 and DBL_MAX: the same grid and the same figures.
TEST(LatencyCalculatorQuantum, AQuantumOfAnySizeAboveTheRangeIsItsTwoEnds) {
    const capi::Derived derived = streams({64}, {64});
    const auto contract = [](double quantum) {
        return quantum_contract(32.0, 64.0, quantum, 8000.0, 3.0, 0.5);
    };
    const capi::HardContract reference = contract(64.0);
    const LatencyCalculator::BlockGrid two_ends = LatencyCalculator::block_grid(derived, reference);
    EXPECT_EQ(two_ends.m_first, 1);
    EXPECT_EQ(two_ends.m_last, 2);
    EXPECT_EQ(two_ends.m_hop, 2);
    EXPECT_FALSE(two_ends.has_multiples());
    for (const double quantum : {65.0, 1e13, 1e300, std::numeric_limits<double>::max()}) {
        SCOPED_TRACE(quantum);
        const capi::HardContract hard = contract(quantum);
        const LatencyCalculator::BlockGrid grid = LatencyCalculator::block_grid(derived, hard);
        EXPECT_EQ(grid.m_first, two_ends.m_first);
        EXPECT_EQ(grid.m_last, two_ends.m_last);
        EXPECT_EQ(grid.m_hop, two_ends.m_hop);
        EXPECT_FALSE(grid.has_multiples());
        EXPECT_EQ(LatencyCalculator::inline_load_factor(derived, hard),
                  LatencyCalculator::inline_load_factor(derived, reference));
        EXPECT_EQ(LatencyCalculator::hybrid_driver_share(derived, hard, 2, 3.0, 0.1),
                  LatencyCalculator::hybrid_driver_share(derived, reference, 2, 3.0, 0.1));
        for (const uint32_t n : {1U, 2U}) {
            const LatencyCalculator a(derived, reference, n, 3.0, 0.1);
            const LatencyCalculator b(derived, hard, n, 3.0, 0.1);
            EXPECT_EQ(b.get_synced_output_latencies(), a.get_synced_output_latencies());
            EXPECT_EQ(b.get_num_structs(), a.get_num_structs());
        }
    }
}

// Hybrid's walk over the first block past each multiple of k hops against the enumeration of every
// block between the ends: a declared quantum's multiples (quanta below, at and beyond k hops, ends
// on and off them, quanta wider than the range) and, without a quantum, the multiples of a
// fractional smallest block beside a stream of more samples per hop, whose samples are no blocks;
// k from 1 to 4, a few inference times and pickups. The share of an inference time of one hop
// period without a pickup is the integers' ceil(c / k) R / b; a pickup, once per call, weighs more
// in a smaller block, so an earlier stretch's first block than the integers' may decide, and the
// walk finds it.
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
    // 7/2 frames, k = 2: the walk against the multiples of its smallest block between the ends
    // (the default quantum, 3/4 of a frame: 3/4, 3/2, 9/4, 3 and 7/2), at an inference time of one
    // hop period without a pickup and with one of 0.4 hop periods; the audio stream's samples are
    // no blocks of it.
    const capi::Derived latent = streams({1}, {2048});
    const capi::HardContract range = quantum_contract(0.75, 3.5, 0.0, 48000.0 / 2048.0, 5.0, 0.5);
    const double hop_period_ms = 1000.0 * 2048.0 / 48000.0;
    for (const double pickup : {0.0, 0.4}) {
        double share = 0.0;
        for (const int64_t quarters : {3, 6, 9, 12, 14}) {
            const int64_t batches = ((quarters + 3) / 4 + 1) / 2;
            share = std::max(
                share,
                (static_cast<double>(batches) + pickup) * 4.0 / static_cast<double>(quarters));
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
    // (the quantum's, where without a quantum only multiples of the smallest block would).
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
        << "without a quantum the range's blocks are 3/4 and 3/2 frames: none lies just past one "
           "hop";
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
        const auto last = static_cast<int64_t>(blocks.size()) - 1;
        for (const int64_t output_hop : {range.m_hop, int64_t{1}, 2 * range.m_hop, int64_t{5}}) {
            const capi::Derived derived = streams({range.m_hop}, {output_hop});
            const LatencyCalculator sized(derived, range.contract(48000.0, 0.0, 0.5), 1, 0.0, 0.0);
            const unsigned int latency = sized.get_synced_output_latencies()[0];
            int64_t worst = 0;
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<int64_t> sequence(4000);
                for (int64_t& block : sequence) {
                    block = blocks[static_cast<size_t>(draw(random, 0, last))];
                }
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

// =============================================================================
// One grid for every figure (D28): block_grid is the only source of blocks
// =============================================================================

namespace {

/// The blocks of `grid`, in its units of 1/G hops: the two ends and every multiple of the quantum
/// between them, each once.
std::vector<int64_t> grid_blocks(const LatencyCalculator::BlockGrid& grid) {
    std::vector<int64_t> blocks{grid.m_first};
    if (grid.has_multiples()) {
        for (int64_t block = grid.first_multiple(); block <= grid.last_multiple();
             block += grid.m_quantum) {
            blocks.push_back(block);
        }
    }
    if (grid.m_last != grid.m_first) { blocks.push_back(grid.m_last); }
    return blocks;
}

/// A contract of one case in exact integers: blocks in units of 1/`m_units` samples of the anchor's
/// stream (hop `m_hop`), the smallest `m_first`, the largest `m_last`, the declared quantum
/// `m_quantum` (0: none), and an output of hop `m_output`.
struct GridCase {
    int64_t m_hop = 1;
    int64_t m_units = 1;
    int64_t m_first = 1;
    int64_t m_last = 1;
    int64_t m_quantum = 0;
    int64_t m_output = 1;

    double samples(int64_t units) const {
        return static_cast<double>(units) / static_cast<double>(m_units);
    }
    /// The blocks D28 defines, in the case's units: the two ends and every multiple of the quantum
    /// between them, the declared one or, without one, one anchor element (`m_units`), or the
    /// smallest block where that is smaller.
    std::vector<int64_t> defined_blocks() const {
        const int64_t quantum = m_quantum > 0 ? m_quantum : std::min(m_first, m_units);
        std::vector<int64_t> blocks{m_first};
        for (int64_t block = (m_first / quantum + 1) * quantum; block < m_last; block += quantum) {
            blocks.push_back(block);
        }
        if (m_last != m_first) { blocks.push_back(m_last); }
        return blocks;
    }
    std::string describe() const {
        std::ostringstream text;
        text << "hop " << m_hop << ", blocks " << m_first << " to " << m_last << " of 1/" << m_units
             << " sample, quantum " << m_quantum << ", output hop " << m_output;
        return text.str();
    }
};

}  // namespace

// Every latency figure counts exactly block_grid's blocks, and those are D28's: the two ends and
// every multiple of the quantum between them, the declared one or the default (one anchor element,
// or host_block_min where that is smaller), a fixed contract's one block. For each case the grid's
// blocks equal the definition's (a stream faster than the anchor adds none), and against the brute
// force over exactly those blocks: the inline load, hybrid's share and delay, and the worker's
// latency and slot count (each block as a fixed contract, its inference term on the grid's 1/G
// hops, plus the adaptation (G - 1) / G), over a few timings.
TEST(LatencyCalculatorGrid, EveryFigureCountsExactlyTheGridsBlocks) {
    const std::vector<GridCase> cases{
        // test_Prepare's range: 32 to 64 by 64, its two ends.
        {.m_hop = 64, .m_units = 1, .m_first = 32, .m_last = 64, .m_quantum = 64, .m_output = 64},
        // Without a quantum, whole anchor samples from 33 beside an output twice as fast.
        {.m_hop = 64, .m_units = 1, .m_first = 33, .m_last = 200, .m_quantum = 0, .m_output = 128},
        // A control-rate range without a quantum: its smallest block, 1/2048, is the quantum.
        {.m_hop = 1,
         .m_units = 2048,
         .m_first = 1,
         .m_last = 512,
         .m_quantum = 0,
         .m_output = 2048},
        {.m_hop = 1, .m_units = 32, .m_first = 2, .m_last = 16, .m_quantum = 0, .m_output = 2048},
        // 3/4 to 5/4 without a quantum: 3/2 lies past the largest, the two ends alone.
        {.m_hop = 1, .m_units = 4, .m_first = 3, .m_last = 5, .m_quantum = 0, .m_output = 1},
        // Declared quanta off the ends, above the largest block, and one multiple between them.
        {.m_hop = 4, .m_units = 4, .m_first = 3, .m_last = 29, .m_quantum = 5, .m_output = 4},
        {.m_hop = 3, .m_units = 1, .m_first = 2, .m_last = 7, .m_quantum = 10, .m_output = 3},
        {.m_hop = 1, .m_units = 12, .m_first = 9, .m_last = 15, .m_quantum = 4, .m_output = 5},
        // A fixed contract: one block.
        {.m_hop = 512,
         .m_units = 1,
         .m_first = 512,
         .m_last = 512,
         .m_quantum = 0,
         .m_output = 512},
        {.m_hop = 1, .m_units = 4, .m_first = 1, .m_last = 1, .m_quantum = 0, .m_output = 4}};
    size_t checked = 0;
    for (const GridCase& c : cases) {
        const capi::Derived derived = streams({c.m_hop}, {c.m_output});
        const auto contract = [&c](double budget_ms, double driver_ratio) {
            return quantum_contract(c.samples(c.m_first),
                                    c.samples(c.m_last),
                                    c.samples(c.m_quantum),
                                    8000.0,
                                    budget_ms,
                                    driver_ratio);
        };
        const LatencyCalculator::BlockGrid grid =
            LatencyCalculator::block_grid(derived, contract(1.0, 0.5));
        const std::vector<int64_t> blocks = grid_blocks(grid);
        // The blocks themselves: the grid's (units of 1/G hops) are the definition's (units of
        // 1/(R U) hops).
        const std::vector<int64_t> defined = c.defined_blocks();
        ASSERT_EQ(blocks.size(), defined.size()) << c.describe();
        for (size_t i = 0; i < blocks.size(); ++i) {
            EXPECT_EQ(blocks[i] * c.m_hop * c.m_units, defined[i] * grid.m_hop)
                << c.describe() << ", block " << i;
        }
        const int64_t units = grid.m_hop;
        const auto hops_of = [units](int64_t block) {
            return static_cast<double>(block) / static_cast<double>(units);
        };
        // The inline load.
        double load = 0.0;
        for (const int64_t block : blocks) {
            const int64_t completed = (block + units - 1) / units;
            load =
                std::max(load, static_cast<double>(completed * units) / static_cast<double>(block));
        }
        EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, contract(1.0, 0.5)), load)
            << c.describe();
        // kappa = sixteenths / 16 hop periods at 8000 samples per second, the pickup likewise.
        const auto ms_of = [&c](int64_t sixteenths) {
            return static_cast<double>(sixteenths * c.m_hop) / 16.0 * 1000.0 / 8000.0;
        };
        for (const auto [sixteenths, pickup_sixteenths] :
             {std::pair<int64_t, int64_t>{7, 0}, {12, 0}, {31, 0}, {7, 5}, {12, 5}}) {
            const double budget_ms = ms_of(sixteenths);
            const double pickup_ms = ms_of(pickup_sixteenths);
            const double kappa = static_cast<double>(sixteenths) / 16.0;
            const double pickup = static_cast<double>(pickup_sixteenths) / 16.0;
            for (const int64_t beta_quarters : {0, 2}) {
                const double beta = static_cast<double>(beta_quarters) / 4.0;
                const capi::HardContract hard = contract(budget_ms, beta);
                // Hybrid's share and delay.
                for (const uint32_t k : {1U, 2U}) {
                    double share = 0.0;
                    for (const int64_t block : blocks) {
                        const int64_t chunks = (block + units - 1) / units;
                        const auto ki = static_cast<int64_t>(k);
                        const int64_t batches = (chunks + ki - 1) / ki;
                        share = std::max(
                            share,
                            ((static_cast<double>(batches) * kappa) + pickup) / hops_of(block));
                    }
                    EXPECT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(derived,
                                                                            hard,
                                                                            k,
                                                                            budget_ms,
                                                                            pickup_ms),
                                     share)
                        << c.describe() << ", k " << k;
                    const double remaining = share - beta;
                    EXPECT_EQ(
                        LatencyCalculator::hybrid_delay(derived, hard, k, budget_ms, pickup_ms),
                        remaining <= 1e-6 ? 0 : static_cast<int64_t>(std::ceil(remaining - 1e-6)))
                        << c.describe() << ", k " << k;
                }
                // The worker's latency and slots.
                for (const uint32_t n : {1U, 2U}) {
                    if (sixteenths >= 16 * static_cast<int64_t>(n)) { continue; }
                    int64_t inference = std::numeric_limits<int64_t>::min();
                    size_t structs = 0;
                    for (const int64_t block : blocks) {
                        const LatencyCalculator fixed(
                            streams({c.m_hop}, {}),
                            hard_contract(hops_of(block) * static_cast<double>(c.m_hop),
                                          8000.0,
                                          budget_ms,
                                          beta),
                            n,
                            budget_ms,
                            pickup_ms);
                        const LatencyCalculator::Rational rho = fixed.get_block_hops();
                        ASSERT_EQ(units % rho.m_denominator, 0) << c.describe();
                        const auto numerator = static_cast<int64_t>(std::llround(
                            fixed.get_latency_hops() * static_cast<double>(rho.m_denominator)));
                        inference = std::max(
                            inference,
                            (numerator - (rho.m_denominator - 1)) * (units / rho.m_denominator));
                        structs = std::max(structs, fixed.get_num_structs_over_grid());
                    }
                    const LatencyCalculator calculator(derived, hard, n, budget_ms, pickup_ms);
                    ASSERT_TRUE(calculator.is_feasible());
                    const int64_t latency_numerator = (units - 1) + inference;
                    EXPECT_NEAR(calculator.get_latency_hops_over_grid(),
                                static_cast<double>(latency_numerator) / static_cast<double>(units),
                                1e-9)
                        << c.describe() << ", kappa " << sixteenths << "/16, pickup "
                        << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n;
                    EXPECT_EQ(calculator.get_num_structs_over_grid(), structs)
                        << c.describe() << ", kappa " << sixteenths << "/16, n " << n;
                    // The session's figures: the grid's, raised where a sequence of its blocks
                    // needs more (#228), on the grid's units; a fixed contract is its one block.
                    const int64_t reported = std::llround(
                        calculator.get_latency_hops_over_sequences() * static_cast<double>(units));
                    EXPECT_GE(reported, latency_numerator) << c.describe();
                    if (blocks.size() == 1) { EXPECT_EQ(reported, latency_numerator); }
                    EXPECT_EQ(calculator.get_synced_output_latencies()[0],
                              static_cast<unsigned int>(c.m_output * reported / units))
                        << c.describe() << ", kappa " << sixteenths << "/16, pickup "
                        << pickup_sixteenths << "/16, beta " << beta_quarters << "/4, n " << n;
                    EXPECT_GE(calculator.get_num_structs(), structs) << c.describe();
                    ++checked;
                }
            }
        }
    }
    EXPECT_GT(checked, 100u);
}

// =============================================================================
// Calls that vary in length (D22): each runs the largest legal windows its elements allow
// =============================================================================

namespace {

/// The legal anchor hops of a case: `m_first` + i `m_step` up to `m_last` (0: unbounded).
struct LegalHops {
    int64_t m_first = 1;
    int64_t m_step = 1;
    int64_t m_last = 0;

    /// The largest legal hop at or below `available`, found by walking down (independent of
    /// capi::CallAnchorHops); 0 below the smallest.
    int64_t largest_at_or_below(int64_t available) const {
        const int64_t top = m_last > 0 ? std::min(available, m_last) : available;
        for (int64_t hop = top; hop >= m_first; --hop) {
            if ((hop - m_first) % m_step == 0) { return hop; }
        }
        return 0;
    }
};

/// A model of one mono Streamed input and output, both following the anchor hop 1/1 with a
/// flexible window over `hops` (no overlap), as the validator derives it: the hop and the window
/// the smallest legal ones, the anchor hops `hops`.
capi::Derived varying_streams(const LegalHops& hops) {
    const auto spec = [&hops] {
        capi::DerivedSpec derived;
        derived.m_dims = {1, hops.m_first};
        derived.m_window_min = hops.m_first;
        derived.m_window_max = hops.m_last > 0 ? hops.m_last : ANIRA_UNBOUNDED;
        derived.m_window_used = hops.m_first;
        derived.m_hop = hops.m_first;
        derived.m_follow_num = 1;
        derived.m_follow_den = 1;
        derived.m_time_axis = 1;
        return derived;
    };
    capi::Derived derived;
    derived.m_inputs.push_back(spec());
    derived.m_outputs.push_back(spec());
    derived.m_anchor_hops = capi::AnchorHops{.m_first = hops.m_first,
                                             .m_step = hops.m_step,
                                             .m_last = hops.m_last > 0 ? hops.m_last : INT64_MAX};
    return derived;
}

/// One varying case of the oracle in whole samples at 8000 Hz: constant blocks of `m_block`,
/// the inference `m_inference` samples long whatever its window (the session's budget for every
/// window), an idle lane's pickup `m_pickup` samples, the driver ratio a quarter multiple.
struct VaryingCase {
    LegalHops m_hops;
    int64_t m_block = 1;
    int64_t m_inference = 0;
    int64_t m_pickup = 0;
    int64_t m_beta_quarters = 0;
    int64_t m_n = 1;

    std::string describe() const {
        std::ostringstream text;
        text << "hops " << m_hops.m_first << " + i " << m_hops.m_step << " to " << m_hops.m_last
             << ", block " << m_block << ", inference " << m_inference << ", pickup " << m_pickup
             << ", beta " << m_beta_quarters << "/4, n " << m_n;
        return text.str();
    }
};

struct VaryingResult {
    int64_t m_latency = 0;           // the largest deficit of the output, in samples
    size_t m_num_structs = 0;        // the most windows formed and not yet collected
    std::vector<int64_t> m_windows;  // every window formed, in order (the first calls')
};

/// The exact event simulation of a session whose calls vary in length, in quarter samples: each
/// call brings a block, forms the largest legal windows the elements waiting allow, one after the
/// other, each a job on the lane of n it falls to (a pickup after its call when the lane is idle,
/// the lane's previous end otherwise, the case's inference long); the call collects in order what
/// is done by its driver ratio's share of the block, and the host pops a block. The latency is
/// the most the pops ran ahead of what was collected.
VaryingResult simulate_varying(const VaryingCase& c, int64_t calls) {
    const int64_t block = 4 * c.m_block;
    const int64_t inference = 4 * c.m_inference;
    const int64_t pickup = 4 * c.m_pickup;
    const int64_t wait = c.m_beta_quarters * c.m_block;
    VaryingResult result;
    std::vector<int64_t> ends;
    std::vector<int64_t> windows;
    int64_t waiting = 0;
    size_t collected = 0;
    int64_t delivered = 0;
    for (int64_t k = 0; k < calls; ++k) {
        waiting += c.m_block;
        while (true) {
            const int64_t hop = c.m_hops.largest_at_or_below(waiting);
            if (hop == 0) { break; }
            waiting -= hop;
            const size_t j = ends.size();
            int64_t start = (k * block) + pickup;
            if (std::cmp_greater_equal(j, c.m_n)) {
                start = std::max(start, ends[j - static_cast<size_t>(c.m_n)]);
            }
            ends.push_back(start + inference);
            windows.push_back(hop);
        }
        result.m_num_structs = std::max(result.m_num_structs, ends.size() - collected);
        while (collected < ends.size() && ends[collected] <= (k * block) + wait) {
            delivered += windows[collected];
            ++collected;
        }
        result.m_latency = std::max(result.m_latency, ((k + 1) * c.m_block) - delivered);
    }
    result.m_windows = windows;
    return result;
}

/// The calculator of a varying case under a fixed contract of its block (or a range [1, `max`]).
LatencyCalculator varying_calculator(const VaryingCase& c,
                                     double host_block_min = 0.0,
                                     double host_block_max = 0.0) {
    capi::HardContract hard =
        hard_contract(host_block_max > 0.0 ? host_block_max : static_cast<double>(c.m_block),
                      8000.0,
                      static_cast<double>(c.m_inference) / 8.0,
                      static_cast<double>(c.m_beta_quarters) / 4.0);
    if (host_block_min > 0.0) { hard.m_host_block_min = host_block_min; }
    return {varying_streams(c.m_hops),
            hard,
            static_cast<uint32_t>(c.m_n),
            hard.m_budget_ms,
            static_cast<double>(c.m_pickup) / 8.0};
}

}  // namespace

// The calculator's bound for calls that vary in length covers the exact event simulation of the
// greedy windows: for every case that keeps up, the synced latency of the output is at least the
// simulation's largest deficit and the slot count at least the most windows in flight, over
// constant blocks, legal hops with and without a step and an upper end, every inference time up
// to the pool's limit, pickups and driver ratios.
TEST(LatencyCalculatorVarying, TheBoundCoversTheSimulatedWindows) {
    std::mt19937 random(20261223);
    const auto pick = [&random](int64_t low, int64_t high) { return draw(random, low, high); };
    size_t checked = 0;
    for (int i = 0; i < 3000; ++i) {
        VaryingCase c;
        c.m_hops.m_first = pick(1, 96);
        constexpr std::array<int64_t, 7> k_steps{1, 1, 2, 3, 7, 16, 97};
        constexpr std::array<int64_t, 4> k_pickups{0, 0, 1, 27};
        c.m_hops.m_step = k_steps.at(static_cast<size_t>(pick(0, 6)));
        c.m_hops.m_last = pick(0, 3) == 0 ? 0 : c.m_hops.m_first + (c.m_hops.m_step * pick(1, 20));
        c.m_block = pick(1, 600);
        c.m_n = pick(1, 3);
        c.m_inference = pick(0, 4) == 0 ? 0 : pick(0, 1200);
        c.m_pickup = k_pickups.at(static_cast<size_t>(pick(0, 3)));
        c.m_beta_quarters = pick(0, 4);
        const LatencyCalculator calculator = varying_calculator(c);
        if (!calculator.is_feasible()) { continue; }
        const int64_t calls =
            200 + (4 * c.m_hops.m_first / c.m_block) + (8 * c.m_inference / c.m_block) + 8;
        const VaryingResult simulated = simulate_varying(c, calls);
        EXPECT_GE(static_cast<int64_t>(calculator.get_synced_output_latencies()[0]),
                  simulated.m_latency)
            << c.describe();
        EXPECT_GE(calculator.get_num_structs(), simulated.m_num_structs) << c.describe();
        ++checked;
    }
    EXPECT_GT(checked, 1000u);
}

// Over a range the bound covers every block of its grid, each simulated as a constant block.
TEST(LatencyCalculatorVarying, TheBoundOfARangeCoversEachOfItsBlocks) {
    // The smallest block of each range: the plugin-like one from 4, where a block of 3 would run
    // windows of 3 samples faster than an inference of 3 can keep up with.
    for (const auto& [base, smallest] :
         {std::pair{
              VaryingCase{.m_hops = {.m_first = 64, .m_step = 1, .m_last = 256}, .m_inference = 40},
              int64_t{1}},
          std::pair{VaryingCase{.m_hops = {.m_first = 16, .m_step = 8, .m_last = 0},
                                .m_inference = 25,
                                .m_pickup = 1,
                                .m_n = 2},
                    int64_t{1}},
          std::pair{VaryingCase{.m_hops = {.m_first = 1, .m_step = 1, .m_last = 4096},
                                .m_inference = 3,
                                .m_beta_quarters = 2},
                    int64_t{4}}}) {
        const LatencyCalculator range =
            varying_calculator(base, static_cast<double>(smallest), 300.0);
        ASSERT_TRUE(range.is_feasible()) << base.describe();
        for (int64_t block = smallest; block <= 300; ++block) {
            VaryingCase c = base;
            c.m_block = block;
            const VaryingResult simulated = simulate_varying(
                c,
                300 + (8 * c.m_inference / block) + (4 * c.m_hops.m_first / block));
            EXPECT_GE(static_cast<int64_t>(range.get_synced_output_latencies()[0]),
                      simulated.m_latency)
                << c.describe();
            EXPECT_GE(range.get_num_structs(), simulated.m_num_structs) << c.describe();
        }
    }
}

// A range of more multiples than one band per block (4096) is walked in bands of less than one
// part in 4096, each bounded by its largest block's elements and its smallest block's time: the
// bound still covers each block, sampled across the range.
TEST(LatencyCalculatorVarying, TheBandsOfAWideRangeCoverEachOfTheirBlocks) {
    const VaryingCase base{.m_hops = {.m_first = 64, .m_step = 1, .m_last = 4096},
                           .m_inference = 30,
                           .m_pickup = 1};
    const LatencyCalculator range = varying_calculator(base, 1.0, 100000.0);
    ASSERT_TRUE(range.is_feasible());
    for (int64_t block = 1; block <= 100000; block += 997) {
        VaryingCase c = base;
        c.m_block = block;
        const VaryingResult simulated = simulate_varying(c, 300);
        EXPECT_GE(static_cast<int64_t>(range.get_synced_output_latencies()[0]), simulated.m_latency)
            << c.describe();
        EXPECT_GE(range.get_num_structs(), simulated.m_num_structs) << c.describe();
    }
}

// A range whose small blocks do not keep up (a block of 1 runs a window of 1, which an inference of
// 5000 samples outlasts) is not feasible, and its bound still covers every block that keeps up: a
// band that does not keep up is split until such a block is a band of its own (from 5001 on, past
// the 4096th multiple, where the bands hold several blocks), and only the blocks that do not keep
// up are sized for a call's burst.
TEST(LatencyCalculatorVarying, ARangeThatDoesNotKeepUpEverywhereCoversTheBlocksThatDo) {
    const VaryingCase base{.m_hops = {.m_first = 1, .m_step = 1, .m_last = 0}, .m_inference = 5000};
    const LatencyCalculator range = varying_calculator(base, 1.0, 200000.0);
    EXPECT_FALSE(range.is_feasible()) << "a window of 1 sample per call outlasted 5000 times";
    for (int64_t block = 5001; block <= 200000; block += 4999) {
        VaryingCase c = base;
        c.m_block = block;
        const VaryingResult simulated = simulate_varying(c, 200);
        EXPECT_GE(static_cast<int64_t>(range.get_synced_output_latencies()[0]), simulated.m_latency)
            << c.describe();
        EXPECT_GE(range.get_num_structs(), simulated.m_num_structs) << c.describe();
    }
}

// A smallest anchor hop above 2^31 counts a block's elements in long double (a block of 2^20 on a
// hop of 2^32: 4096 calls accumulate one window), and the bound covers it.
TEST(LatencyCalculatorVarying, AHopAbove2To31CountsItsElements) {
    const VaryingCase c{.m_hops = {.m_first = int64_t{1} << 32, .m_step = 1, .m_last = 0},
                        .m_block = int64_t{1} << 20};
    const LatencyCalculator calculator = varying_calculator(c);
    ASSERT_TRUE(calculator.is_feasible());
    const VaryingResult simulated = simulate_varying(c, 5000);
    ASSERT_EQ(simulated.m_windows.size(), 1U) << "the 4096th call runs the first window";
    EXPECT_GE(static_cast<int64_t>(calculator.get_synced_output_latencies()[0]),
              simulated.m_latency);
    EXPECT_EQ(calculator.get_synced_output_latencies()[0], (uint64_t{1} << 32) - 1)
        << "fewer than the smallest anchor hop wait, and nothing more";
}

// The units that count whole elements (U = lcm(G, R)) past 2^48 per hop, and a latency past them,
// are refused: blocks of 2^29 + 1 elements over a smallest anchor hop of that times the prime
// 1048573 (G = 1048573, U above 2^48), and an inference of 2^49 samples over blocks of 4.
TEST(LatencyCalculatorVarying, UnitsOrALatencyItCannotRepresentAreRefused) {
    constexpr int64_t k_block = (int64_t{1} << 29) + 1;
    const VaryingCase units{.m_hops = {.m_first = k_block * 1048573, .m_step = 1, .m_last = 0},
                            .m_block = k_block};
    EXPECT_THROW(static_cast<void>(varying_calculator(units)), std::invalid_argument);
    const VaryingCase late{.m_hops = {.m_first = 1, .m_step = 1, .m_last = 4},
                           .m_block = 4,
                           .m_inference = int64_t{1} << 49};
    EXPECT_THROW(static_cast<void>(varying_calculator(late)), std::invalid_argument);
}

// Inline (a session sized at an inference time of 0): the latency is the elements a call may
// leave waiting, fewer than the smallest anchor hop; with every block a legal window, as from a
// smallest anchor hop of 1, none at all.
TEST(LatencyCalculatorVarying, InlineWaitsOnlyForTheSmallestWindow) {
    const VaryingCase plugin{.m_hops = {.m_first = 1, .m_step = 1, .m_last = 0}};
    EXPECT_EQ(varying_calculator(plugin, 1.0, 512.0).get_synced_output_latencies()[0], 0U);
    const VaryingCase accumulating{.m_hops = {.m_first = 64, .m_step = 1, .m_last = 256}};
    EXPECT_EQ(varying_calculator(accumulating, 1.0, 512.0).get_synced_output_latencies()[0], 63U);
    // A call forms at most two windows (512 with up to 63 waiting: 256 and 256): two slots.
    EXPECT_EQ(varying_calculator(accumulating, 1.0, 512.0).get_num_structs(), 2U);
}

// D22's plugin case above a smallest anchor hop of 1: where every block of the grid is consumed
// exactly by its call's windows, nothing ever waits and an inline session adds no latency. Windows
// from 64 under blocks of 64 to 512 on the quantum 64: every block is a legal window (the event
// simulation of each block held leaves nothing waiting), and the inline latency is 0. Windows of 64
// to 256 split the larger blocks exactly (512 into two of 256, 320 into 256 and 64), still 0.
// Where one block of the grid is not consumed exactly the adaptation stays, one less than the
// smallest anchor hop: blocks from 32 (a block of 32 waits), and windows of 64 to 200 (256 runs
// 200 and leaves 56).
TEST(LatencyCalculatorVarying, NothingWaitsWhereEveryBlockOfTheGridIsConsumedExactly) {
    const auto inline_latency = [](const LegalHops& hops, double smallest) {
        capi::HardContract hard = hard_contract(512.0, 8000.0, 0.0, 0.0);
        hard.m_host_block_min = smallest;
        hard.m_host_block_quantum = 64.0;
        const LatencyCalculator calculator(varying_streams(hops), hard, 1, 0.0, 0.0);
        return std::pair{calculator.nothing_waits(), calculator.get_synced_output_latencies()[0]};
    };
    const LegalHops open{.m_first = 64, .m_step = 1, .m_last = 4096};
    for (int64_t block = 64; block <= 512; block += 64) {
        EXPECT_EQ(simulate_varying({.m_hops = open, .m_block = block}, 64).m_latency, 0)
            << "a block of " << block << " leaves nothing waiting";
    }
    EXPECT_EQ(inline_latency(open, 64.0), std::pair(true, 0U));
    EXPECT_EQ(inline_latency({.m_first = 64, .m_step = 1, .m_last = 256}, 64.0),
              std::pair(true, 0U));
    EXPECT_EQ(inline_latency(open, 32.0), std::pair(false, 63U)) << "a block of 32 waits";
    EXPECT_EQ(inline_latency({.m_first = 64, .m_step = 1, .m_last = 200}, 64.0),
              std::pair(false, 63U))
        << "256 runs 200 and leaves 56";
    // A step of 64 smallest windows: hops 2, 130, 258, ... under blocks of 128 and 256 elements.
    // A block of 128 runs 64 windows of 2 and 256 runs 130 and 63 of 2: nothing waits (1 sample
    // without the rule).
    capi::HardContract wide = hard_contract(256.0, 8000.0, 0.0, 0.0);
    wide.m_host_block_min = 128.0;
    wide.m_host_block_quantum = 128.0;
    const LatencyCalculator stepped(varying_streams({.m_first = 2, .m_step = 128, .m_last = 1026}),
                                    wide,
                                    1,
                                    0.0,
                                    0.0);
    EXPECT_TRUE(stepped.nothing_waits());
    EXPECT_EQ(stepped.get_synced_output_latencies()[0], 0U);
    // A grid of more than 2^20 multiples is not walked and keeps the adaptation, though every
    // block of it (2 to 2^22 elements on the quantum 2, every even length a legal window) would
    // be consumed exactly.
    capi::HardContract long_range = hard_contract(std::ldexp(1.0, 22), 8000.0, 0.0, 0.0);
    long_range.m_host_block_min = 2.0;
    long_range.m_host_block_quantum = 2.0;
    const LatencyCalculator unwalked(varying_streams({.m_first = 2, .m_step = 2, .m_last = 0}),
                                     long_range,
                                     1,
                                     0.0,
                                     0.0);
    EXPECT_FALSE(unwalked.nothing_waits());
    EXPECT_EQ(unwalked.get_synced_output_latencies()[0], 1U);
    // Fractional blocks: half an element never runs as a window of its own.
    capi::HardContract half = hard_contract(512.0, 8000.0, 0.0, 0.0);
    half.m_host_block_min = 64.0;
    half.m_host_block_quantum = 0.5;
    EXPECT_FALSE(LatencyCalculator(varying_streams(open), half, 1, 0.0, 0.0).nothing_waits());
    // A fixed window keeps the closed forms' adaptation (0 where every block is a whole number of
    // hops), the flag is the varying calls' alone.
    capi::HardContract whole = hard_contract(512.0, 8000.0, 0.0, 0.0);
    whole.m_host_block_min = 64.0;
    whole.m_host_block_quantum = 64.0;
    const LatencyCalculator fixed(streams({64}, {64}), whole, 1, 0.0, 0.0);
    EXPECT_FALSE(fixed.nothing_waits());
    EXPECT_EQ(fixed.get_synced_output_latencies()[0], 0U);
}

namespace {

/// The most windows a call of `block` elements forms by the rule over every leftover an earlier
/// call may leave (fewer than the smallest anchor hop), walked independently.
int64_t most_windows_walked(const LegalHops& hops, int64_t block) {
    int64_t most = 0;
    for (int64_t leftover = 0; leftover < hops.m_first; ++leftover) {
        int64_t waiting = leftover + block;
        int64_t windows = 0;
        for (int64_t hop = hops.largest_at_or_below(waiting); hop > 0;
             hop = hops.largest_at_or_below(waiting)) {
            waiting -= hop;
            ++windows;
        }
        most = std::max(most, windows);
    }
    return most;
}

/// The legal hops of the load cases: accumulating and splitting, every block a window, mostly
/// splitting, a step, a step above the smallest (a tail of small windows).
constexpr std::array<LegalHops, 5> k_load_hops{{{.m_first = 64, .m_step = 1, .m_last = 256},
                                                {.m_first = 1, .m_step = 1, .m_last = 4096},
                                                {.m_first = 16, .m_step = 1, .m_last = 64},
                                                {.m_first = 16, .m_step = 8, .m_last = 0},
                                                {.m_first = 5, .m_step = 7, .m_last = 40}}};

/// The host ranges of the load cases, in samples at 8000 Hz.
constexpr std::array<std::pair<int64_t, int64_t>, 3> k_load_ranges{
    {{1, 300}, {50, 300}, {128, 128}}};

}  // namespace

// The inline load where the calls vary in length counts a call's windows (D22): over every block of
// a range the factor covers the most windows a call of it forms over any leftover, as a share of
// its period (r R / b, which may be below 1: a call of many hops runs few windows); with a step of
// 1 it is that share exactly. The block it names reaches it with its windows, and the most
// inferences one call runs (what resolves a forced hybrid) is the most windows of host_block_max.
TEST(LatencyCalculatorVarying, TheInlineLoadCountsEachBlocksWindows) {
    for (const LegalHops& hops : k_load_hops) {
        const capi::Derived derived = varying_streams(hops);
        for (const auto& [block_min, block_max] : k_load_ranges) {
            SCOPED_TRACE("hops " + std::to_string(hops.m_first) + " + i " +
                         std::to_string(hops.m_step) + " to " + std::to_string(hops.m_last) +
                         ", blocks " + std::to_string(block_min) + " to " +
                         std::to_string(block_max));
            capi::HardContract hard =
                hard_contract(static_cast<double>(block_max), 8000.0, 1.0, 0.5);
            hard.m_host_block_min = static_cast<double>(block_min);
            double brute = 0.0;
            for (int64_t block = block_min; block <= block_max; ++block) {
                brute =
                    std::max(brute,
                             static_cast<double>(most_windows_walked(hops, block) * hops.m_first) /
                                 static_cast<double>(block));
            }
            const LatencyCalculator::InlineBlock worst =
                LatencyCalculator::worst_inline_block(derived, hard);
            EXPECT_GE(worst.m_load, brute * (1.0 - 1e-12));
            if (hops.m_step == 1) { EXPECT_NEAR(worst.m_load, brute, brute * 1e-12); }
            EXPECT_DOUBLE_EQ(LatencyCalculator::inline_load_factor(derived, hard), worst.m_load);
            EXPECT_NEAR(worst.m_load,
                        static_cast<double>(worst.m_inferences * hops.m_first) / worst.m_block,
                        worst.m_load * 1e-12);
            const int64_t most = LatencyCalculator::most_inferences_per_call(derived, hard);
            EXPECT_GE(most, most_windows_walked(hops, block_max));
            if (hops.m_step == 1) { EXPECT_EQ(most, most_windows_walked(hops, block_max)); }
        }
    }
}

// Hybrid's driver share where the calls vary in length counts a call's windows as well: they run
// in ceil(r / k) batches of the inference time, one pickup after the call, a share of its period.
// A block of 512 under a window [1, 256] at 48 kHz, k = 2, 1 ms per window: two windows of 256,
// one batch, 48 / 512 of the period and no delay (not 512 hops in 256 batches); at 20 ms per
// window 1.875 periods, collected two calls later under a driver ratio of 0.5. Over every block of
// a range the share covers the windows walked, and with a step of 1 it is their share exactly.
TEST(LatencyCalculatorVarying, HybridsShareCountsEachBlocksWindows) {
    const capi::Derived split = varying_streams({.m_first = 1, .m_step = 1, .m_last = 256});
    const capi::HardContract fixed = hard_contract(512.0, 48000.0, 1.0, 0.5);
    EXPECT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(split, fixed, 2, 1.0, 0.0),
                     48.0 / 512.0);
    EXPECT_EQ(LatencyCalculator::hybrid_delay(split, fixed, 2, 1.0, 0.0), 0);
    EXPECT_DOUBLE_EQ(LatencyCalculator::hybrid_driver_share(split, fixed, 2, 20.0, 0.0),
                     960.0 / 512.0);
    EXPECT_EQ(LatencyCalculator::hybrid_delay(split, fixed, 2, 20.0, 0.0), 2);

    // 2 ms per window and a pickup of 0.25 ms at 8000 Hz: 16 and 2 samples.
    for (const LegalHops& hops : k_load_hops) {
        const capi::Derived derived = varying_streams(hops);
        for (const auto& [block_min, block_max] : k_load_ranges) {
            capi::HardContract hard =
                hard_contract(static_cast<double>(block_max), 8000.0, 2.0, 0.5);
            hard.m_host_block_min = static_cast<double>(block_min);
            for (const int64_t k : {1, 2, 3}) {
                SCOPED_TRACE("hops " + std::to_string(hops.m_first) + " + i " +
                             std::to_string(hops.m_step) + " to " + std::to_string(hops.m_last) +
                             ", blocks " + std::to_string(block_min) + " to " +
                             std::to_string(block_max) + ", k " + std::to_string(k));
                double brute = 0.0;
                for (int64_t block = block_min; block <= block_max; ++block) {
                    const int64_t batches = (most_windows_walked(hops, block) + k - 1) / k;
                    brute = std::max(
                        brute,
                        static_cast<double>((batches * 16) + 2) / static_cast<double>(block));
                }
                const double share =
                    LatencyCalculator::hybrid_driver_share(derived,
                                                           hard,
                                                           static_cast<uint32_t>(k),
                                                           2.0,
                                                           0.25);
                EXPECT_GE(share, brute * (1.0 - 1e-12));
                if (hops.m_step == 1) { EXPECT_NEAR(share, brute, brute * 1e-12); }
            }
        }
    }
}

// Over a range of more multiples than one band per block (4096), the inline load and hybrid's
// share walk bands of several blocks, each bounded by its largest block's windows over its
// smallest block: both still cover every block's windows walked, each block of ranges from the
// 4097th multiple on, where a band holds up to several blocks and a call's windows step up inside
// one.
TEST(LatencyCalculatorVarying, TheBandsOfTheLoadsCoverEachOfTheirBlocks) {
    for (const auto& [hops, largest_block] :
         {std::pair{LegalHops{.m_first = 64, .m_step = 1, .m_last = 4096}, int64_t{40000}},
          std::pair{LegalHops{.m_first = 64, .m_step = 1, .m_last = 300}, int64_t{12000}},
          std::pair{LegalHops{.m_first = 16, .m_step = 8, .m_last = 1000}, int64_t{12000}}}) {
        SCOPED_TRACE("hops " + std::to_string(hops.m_first) + " + i " +
                     std::to_string(hops.m_step) + " to " + std::to_string(hops.m_last));
        const capi::Derived derived = varying_streams(hops);
        capi::HardContract hard =
            hard_contract(static_cast<double>(largest_block), 8000.0, 2.0, 0.5);
        hard.m_host_block_min = 4097.0;
        double load = 0.0;
        double share = 0.0;
        for (int64_t block = 4097; block <= largest_block; ++block) {
            const int64_t windows = most_windows_walked(hops, block);
            load =
                std::max(load,
                         static_cast<double>(windows * hops.m_first) / static_cast<double>(block));
            // 2 ms and a pickup of 0.25 ms at 8000 Hz: 16 and 2 samples, k = 2.
            const int64_t batches = (windows + 1) / 2;
            share = std::max(share,
                             static_cast<double>((batches * 16) + 2) / static_cast<double>(block));
        }
        EXPECT_GE(LatencyCalculator::inline_load_factor(derived, hard), load * (1.0 - 1e-12));
        EXPECT_GE(LatencyCalculator::hybrid_driver_share(derived, hard, 2, 2.0, 0.25),
                  share * (1.0 - 1e-12));
    }
}

namespace {

/// D34's estimate of a load case over the windows a call of `hard` runs (the anchor's window is
/// its hop here: no overlap): the line 0.25 ms + 0.002 ms per element through the smallest and the
/// largest, its middle on it; or with `curve` the middle at twice the line, the curve.
TimeEstimate load_estimate(const capi::Derived& derived,
                           const capi::HardContract& hard,
                           bool curve) {
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    const auto line = [](int64_t window) { return 0.25 + (0.002 * static_cast<double>(window)); };
    MeasuredPoints points{.m_low = {.m_window = calls.m_smallest, .m_ms = line(calls.m_smallest)},
                          .m_high = {.m_window = calls.m_largest, .m_ms = line(calls.m_largest)}};
    if (const int64_t middle = calls.middle_hop(); middle != 0) {
        points.m_mid = {.m_window = middle, .m_ms = line(middle) * (curve ? 2.0 : 1.0)};
    }
    return TimeEstimate::through(points);
}

/// The most the windows of a call of `block` elements take by the rule, each at its window's
/// estimate, over every leftover an earlier call may leave (fewer than the smallest anchor hop),
/// walked independently.
double most_call_time_walked(const LegalHops& hops, int64_t block, const TimeEstimate& times) {
    double most = 0.0;
    for (int64_t leftover = 0; leftover < hops.m_first; ++leftover) {
        int64_t waiting = leftover + block;
        double time = 0.0;
        for (int64_t hop = hops.largest_at_or_below(waiting); hop > 0;
             hop = hops.largest_at_or_below(waiting)) {
            waiting -= hop;
            time += times.at(hop);
        }
        most = std::max(most, time);
    }
    return most;
}

}  // namespace

// The inline load where the calls vary in length sums each window's estimate (D34): over every
// block of a range the load covers the most a call of it takes, its windows at their own lengths'
// times over any leftover, as a share of its period; with a step of 1 and an estimate that rises
// (the line) it is that share exactly. It never passes the load of the largest window's time for
// every window, and the block it names reaches it.
TEST(LatencyCalculatorVarying, TheInlineLoadSumsEachWindowsEstimate) {
    for (const LegalHops& hops : k_load_hops) {
        const capi::Derived derived = varying_streams(hops);
        for (const auto& [block_min, block_max] : k_load_ranges) {
            capi::HardContract hard =
                hard_contract(static_cast<double>(block_max), 8000.0, 1.0, 0.5);
            hard.m_host_block_min = static_cast<double>(block_min);
            for (const bool curve : {false, true}) {
                SCOPED_TRACE("hops " + std::to_string(hops.m_first) + " + i " +
                             std::to_string(hops.m_step) + " to " + std::to_string(hops.m_last) +
                             ", blocks " + std::to_string(block_min) + " to " +
                             std::to_string(block_max) + (curve ? ", the curve" : ", the line"));
                const TimeEstimate times = load_estimate(derived, hard, curve);
                double brute = 0.0;
                for (int64_t block = block_min; block <= block_max; ++block) {
                    // A block of b samples at 8000 Hz lasts b / 8 ms.
                    brute = std::max(brute,
                                     most_call_time_walked(hops, block, times) * 8.0 /
                                         static_cast<double>(block));
                }
                const LatencyCalculator::InlineBlock worst =
                    LatencyCalculator::worst_inline_block(derived, hard, times);
                EXPECT_GE(worst.m_load, brute * (1.0 - 1e-12));
                if (hops.m_step == 1 && !curve) { EXPECT_NEAR(worst.m_load, brute, brute * 1e-12); }
                EXPECT_LE(worst.m_load,
                          LatencyCalculator::worst_inline_block(derived,
                                                                hard,
                                                                TimeEstimate::flat(times.peak()))
                                  .m_load *
                              (1.0 + 1e-12))
                    << "no more than the slowest window's time for every window";
                EXPECT_GE(worst.m_block, static_cast<double>(block_min));
                EXPECT_LE(worst.m_block, static_cast<double>(block_max));
                EXPECT_GE(worst.m_inferences, 1);
            }
        }
    }
}

// The plugin case D34 is for: host blocks of 32 to 512 samples at 48 kHz on a window [32,
// unbounded], an inference of 0.05 ms and 0.002 ms per element. A call of a block of 32 runs one
// window of at most 63 elements (0.176 ms of its 0.667 ms); the largest window a call runs, 543
// elements (1.136 ms), counted for every window would not fit that block's period.
TEST(LatencyCalculatorVarying, ShortCallsFitWhereTheLargestWindowsTimeWouldNot) {
    const capi::Derived derived = varying_streams({.m_first = 32, .m_step = 1, .m_last = 0});
    capi::HardContract hard = hard_contract(512.0, 48000.0, 1.0, 0.5);
    hard.m_host_block_min = 32.0;
    const auto time = [](int64_t window) { return 0.05 + (0.002 * static_cast<double>(window)); };
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    ASSERT_EQ(calls.m_largest, 543);
    const TimeEstimate times = TimeEstimate::through(
        {.m_low = {.m_window = 32, .m_ms = time(32)},
         .m_mid = {.m_window = calls.middle_hop(), .m_ms = time(calls.middle_hop())},
         .m_high = {.m_window = 543, .m_ms = time(543)}});
    const LatencyCalculator::InlineBlock worst =
        LatencyCalculator::worst_inline_block(derived, hard, times);
    EXPECT_NEAR(worst.m_load, time(63) / (32.0 / 48.0), 1e-12) << "a block of 32, one window of 63";
    EXPECT_DOUBLE_EQ(worst.m_block, 32.0);
    EXPECT_EQ(worst.m_inferences, 1);
    EXPECT_GT(
        LatencyCalculator::worst_inline_block(derived, hard, TimeEstimate::flat(time(543))).m_load,
        1.0);
}

// The real-time factor where the calls vary in length is the worst window's: the largest time
// per anchor element over the legal anchor hops a call runs, in hop periods (an overhead weighs
// most in the smallest window); where the calls run one window, that window's hop periods.
TEST(LatencyCalculatorVarying, TheRealTimeFactorIsTheWorstWindows) {
    for (const LegalHops& hops : k_load_hops) {
        const capi::Derived derived = varying_streams(hops);
        capi::HardContract hard = hard_contract(300.0, 8000.0, 1.0, 0.5);
        hard.m_host_block_min = 1.0;
        const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
        for (const bool curve : {false, true}) {
            const TimeEstimate times = load_estimate(derived, hard, curve);
            double brute = 0.0;
            for (int64_t hop = calls.m_smallest; hop <= calls.m_largest; hop += calls.m_step) {
                brute =
                    std::max(brute, times.at(hop) * 8000.0 / (1000.0 * static_cast<double>(hop)));
            }
            EXPECT_NEAR(LatencyCalculator::real_time_factor(derived, hard, times),
                        brute,
                        brute * 1e-12)
                << "hops " << hops.m_first << " + i " << hops.m_step << (curve ? ", curve" : "");
        }
    }
    const capi::Derived fixed = streams({512}, {512});
    const capi::HardContract hard = hard_contract(512.0, 48000.0, 1.0, 0.5);
    EXPECT_EQ(LatencyCalculator::real_time_factor(fixed, hard, TimeEstimate::flat(5.0)),
              LatencyCalculator::hop_periods(fixed, hard, 5.0));
}

// Hybrid's driver share reads each window's estimate (D34): the driver thread runs one window of
// each of a call's ceil(r / k) batches, which one unknown, so the share covers the ceil(r / k)
// slowest of the call's windows at their estimates over any leftover (walked independently, over
// every block of a range); at k = 1, the driver thread running every window, it is the inline
// load.
TEST(LatencyCalculatorVarying, HybridsShareReadsEachWindowsEstimate) {
    for (const LegalHops& hops : k_load_hops) {
        const capi::Derived derived = varying_streams(hops);
        for (const auto& [block_min, block_max] : k_load_ranges) {
            capi::HardContract hard =
                hard_contract(static_cast<double>(block_max), 8000.0, 2.0, 0.5);
            hard.m_host_block_min = static_cast<double>(block_min);
            for (const bool curve : {false, true}) {
                const TimeEstimate times = load_estimate(derived, hard, curve);
                for (const int64_t k : {1, 2, 3}) {
                    SCOPED_TRACE("hops " + std::to_string(hops.m_first) + " + i " +
                                 std::to_string(hops.m_step) + ", blocks " +
                                 std::to_string(block_min) + " to " + std::to_string(block_max) +
                                 (curve ? ", the curve" : ", the line") + ", k " +
                                 std::to_string(k));
                    double brute = 0.0;
                    // From above: ceil(r / k) windows of the slowest a call of the block runs, r
                    // the most windows of any leftover.
                    double bound = 0.0;
                    for (int64_t block = block_min; block <= block_max; ++block) {
                        size_t most_windows = 0;
                        double slowest = 0.0;
                        for (int64_t leftover = 0; leftover < hops.m_first; ++leftover) {
                            int64_t waiting = leftover + block;
                            std::vector<double> windows;
                            for (int64_t hop = hops.largest_at_or_below(waiting); hop > 0;
                                 hop = hops.largest_at_or_below(waiting)) {
                                waiting -= hop;
                                windows.push_back(times.at(hop));
                            }
                            std::ranges::sort(windows, std::greater<>());
                            most_windows = std::max(most_windows, windows.size());
                            if (!windows.empty()) { slowest = std::max(slowest, windows.front()); }
                            const auto batches = static_cast<size_t>(
                                (static_cast<int64_t>(windows.size()) + k - 1) / k);
                            double driver = 0.0;
                            for (size_t window = 0; window < batches; ++window) {
                                driver += windows[window];
                            }
                            // A block of b samples at 8000 Hz lasts b / 8 ms.
                            brute = std::max(brute, driver * 8.0 / static_cast<double>(block));
                        }
                        // The batches, ceil(r / k), counted in integers.
                        const int64_t batches = (static_cast<int64_t>(most_windows) + k - 1) / k;
                        bound = std::max(bound,
                                         static_cast<double>(batches) * slowest * 8.0 /
                                             static_cast<double>(block));
                    }
                    const double share =
                        LatencyCalculator::hybrid_driver_share(derived,
                                                               hard,
                                                               static_cast<uint32_t>(k),
                                                               times,
                                                               0.0);
                    EXPECT_GE(share, brute * (1.0 - 1e-12));
                    // With a step of 1 and an estimate that rises, the most windows and the slowest
                    // one each come with the largest leftover: the share is that bound exactly.
                    if (k > 1 && hops.m_step == 1 && !curve) {
                        EXPECT_NEAR(share, bound, bound * 1e-12);
                    }
                }
                EXPECT_DOUBLE_EQ(
                    LatencyCalculator::hybrid_driver_share(derived, hard, 1, times, 0.0),
                    LatencyCalculator::worst_inline_block(derived, hard, times).m_load);
            }
        }
    }
}

// The worker's latency where the calls vary in length reads each window's estimate (D34, #330):
// a band of blocks is sized for the peak over the windows its calls hold, not the largest window's
// time for every one. Windows of 64 to 4096 at 48 kHz on the line from 0.4 ms (64) to 40 ms
// (4096), blocks of 64 to 4096: every window keeps up, and so does the session sized per window;
// at the largest window's 40 ms for every window a call of 64 samples (one window of at most 127)
// would not.
TEST(LatencyCalculatorVarying, EachBandReadsTheWindowsItsCallsHold) {
    const capi::Derived derived = varying_streams({.m_first = 64, .m_step = 1, .m_last = 4096});
    capi::HardContract hard = hard_contract(4096.0, 48000.0, 1.0, 0.0);
    hard.m_host_block_min = 64.0;
    const capi::CallAnchorHops calls = capi::call_anchor_hops(derived, hard);
    ASSERT_EQ(calls.m_largest, 4096);
    const auto line = [](int64_t window) {
        return 0.4 + (39.6 * static_cast<double>(window - 64) / 4032.0);
    };
    const TimeEstimate times = TimeEstimate::through(
        {.m_low = {.m_window = calls.m_smallest, .m_ms = line(calls.m_smallest)},
         .m_high = {.m_window = calls.m_largest, .m_ms = line(calls.m_largest)}});
    const LatencyCalculator per_window(derived, hard, 1, times, 0.0);
    const LatencyCalculator at_peak(derived, hard, 1, times.peak(), 0.0);
    EXPECT_TRUE(per_window.is_feasible());
    EXPECT_FALSE(at_peak.is_feasible()) << "a window of 64 at the largest window's 40 ms";
    // (An infeasible session's figures are one block's burst, no bound to compare with.)
    // A flat estimate is its one figure for every window, as the figure itself.
    const LatencyCalculator flat(derived, hard, 1, TimeEstimate::flat(1.0), 0.0);
    const LatencyCalculator figure(derived, hard, 1, 1.0, 0.0);
    EXPECT_EQ(flat.get_synced_output_latencies(), figure.get_synced_output_latencies());
    EXPECT_EQ(flat.get_num_structs(), figure.get_num_structs());
}

// =============================================================================
// Sequences of host blocks (#228): a time-based event simulation of a burst and a paced host
// =============================================================================

namespace {

/// One session of the time-based oracle, in exact integers. Positions in units of 1/`m_units`
/// anchor elements (blocks of `m_first`, `m_last` and every multiple of `m_quantum` between them),
/// times in `m_time_scale` units per position unit (a block's period is its units times that). The
/// windows are the legal anchor hops `m_hops` (a fixed window: one hop), and an inference of w
/// elements takes `m_overhead` + `m_per_element` w time units (D34's line), plus `m_bow` (w - lo)
/// (hi - w) between the smallest and the largest window a call runs (D34's curve, its parabola
/// through the three points exact); an idle inference thread picks a job up `m_pickup` time units
/// after its call; n parallel inferences; the driver ratio `m_beta_num` /
/// `m_beta_den` (m_time_scale a multiple of the denominator: every wait whole). The output follows
/// the anchor, one sample per element.
struct TimedCase {
    LegalHops m_hops;
    bool m_varying = false;
    int64_t m_units = 1;
    int64_t m_first = 1;
    int64_t m_quantum = 1;
    int64_t m_last = 1;
    int64_t m_time_scale = 4;
    int64_t m_overhead = 0;
    int64_t m_per_element = 0;
    int64_t m_pickup = 0;
    int64_t m_n = 1;
    int64_t m_beta_num = 0;
    int64_t m_beta_den = 4;
    double m_host_rate = 8000.0;
    int64_t m_bow = 0;
    int64_t m_curve_high = 0;  // the largest window a call runs, where m_bow is above 0

    int64_t time_of(int64_t window) const {
        const int64_t bow =
            m_bow > 0 ? m_bow * (window - m_hops.m_first) * (m_curve_high - window) : 0;
        return m_overhead + (m_per_element * window) + bow;
    }
    /// A time in ms at the host rate.
    double ms(int64_t time) const {
        return static_cast<double>(time) / static_cast<double>(m_time_scale * m_units) /
               m_host_rate * 1000.0;
    }
    capi::Derived derived() const {
        return m_varying ? varying_streams(m_hops) : streams({m_hops.m_first}, {m_hops.m_first});
    }
    capi::HardContract contract() const {
        const auto samples = [this](int64_t units) {
            return static_cast<double>(units) / static_cast<double>(m_units);
        };
        return quantum_contract(samples(m_first),
                                samples(m_last),
                                samples(m_quantum),
                                m_host_rate,
                                ms(time_of(m_hops.m_first)),
                                static_cast<double>(m_beta_num) / static_cast<double>(m_beta_den));
    }
    /// D34's estimate of the session: through the smallest and the largest window a call runs (and
    /// the middle one, which the curve's bow lifts), or the one window's figure.
    TimeEstimate estimate() const {
        if (!m_varying) { return TimeEstimate::flat(ms(time_of(m_hops.m_first))); }
        const capi::CallAnchorHops calls = capi::call_anchor_hops(derived(), contract());
        MeasuredPoints points{
            .m_low = {.m_window = calls.m_smallest, .m_ms = ms(time_of(calls.m_smallest))},
            .m_high = {.m_window = calls.m_largest, .m_ms = ms(time_of(calls.m_largest))}};
        if (const int64_t middle = calls.middle_hop(); middle != 0) {
            points.m_mid = {.m_window = middle, .m_ms = ms(time_of(middle))};
        }
        return TimeEstimate::through(points);
    }
    LatencyCalculator calculator() const {
        return {derived(), contract(), static_cast<uint32_t>(m_n), estimate(), ms(m_pickup)};
    }
    /// The blocks, in units: the two ends and every multiple of the quantum between them.
    std::vector<int64_t> blocks() const {
        std::vector<int64_t> blocks{m_first};
        for (int64_t block = (m_first / m_quantum + 1) * m_quantum; block < m_last;
             block += m_quantum) {
            blocks.push_back(block);
        }
        if (m_last != m_first) { blocks.push_back(m_last); }
        return blocks;
    }
    std::string describe() const {
        std::ostringstream text;
        text << (m_varying ? "windows " : "window ") << m_hops.m_first;
        if (m_varying) { text << " + i " << m_hops.m_step << " to " << m_hops.m_last; }
        text << ", blocks " << m_first << " to " << m_last << " by " << m_quantum << " of 1/"
             << m_units << ", inference " << m_overhead << " + " << m_per_element << " w + "
             << m_bow << " (w - lo)(" << m_curve_high << " - w), pickup " << m_pickup
             << " (units of 1/" << m_time_scale << "), n " << m_n << ", beta " << m_beta_num << "/"
             << m_beta_den;
        return text.str();
    }
};

/// The device periods of a host, each the blocks it calls in one period, in units.
using Periods = std::vector<std::vector<int64_t>>;

struct TimedRun {
    bool m_missed = false;   // a block was not deliverable at its deadline
    size_t m_in_flight = 0;  // the most windows formed and not yet collected at a call
};

/// One window of a run, as the call that formed it saw it and as the first call that needed it
/// collected it: ChunkDeadline's oracle (#336). Positions in the case's units, times in its time
/// units.
struct WindowNeed {
    int64_t m_start = 0;       // the window's first element
    int64_t m_formed_at = 0;   // the forming call's start
    int64_t m_block = 0;       // the forming call's block
    int64_t m_position = 0;    // the forming call's end
    int64_t m_needed_at = -1;  // the deadline of the first call that needs it; -1: none in the run
};

/// What a call waits for (InferenceManager::wait_for_block): its block alone, or, where the
/// calculator counts on every call collecting what it formed
/// (LatencyCalculator::calls_collect_what_they_form), also every window in flight, the call's own
/// among them.
enum class CallWait { Block, Formed };

/// The wait of a session's calls: the calculator's.
CallWait call_wait_of(const LatencyCalculator& calculator) {
    return calculator.calls_collect_what_they_form() ? CallWait::Formed : CallWait::Block;
}

/// The exact time-based event simulation of a session under a host whose device periods are
/// `periods`. A burst host calls the blocks of a period at the period's start, each when the one
/// before returned; a paced host (`burst` false) each block at its own start. A call brings its
/// block (the host moves whole elements), forms the largest legal windows its waiting elements
/// allow, each a job on the first of n executors to be free (a pickup after the call where one is
/// idle; at once on the driver thread under `inline_execution`), and waits up to its block's share
/// of the driver ratio for the outputs it pops at `latency` samples: it returns once the jobs
/// those need are done (under CallWait::Formed once every window in flight is done, at most at
/// the deadline), collecting in order what is done then; a block not deliverable at that deadline
/// is a miss. With `needs`, every window formed, the call that formed it and the deadline of the
/// first call that needed it (WindowNeed), in the order they formed.
TimedRun simulate_timed(const TimedCase& c,
                        const Periods& periods,
                        int64_t latency,
                        bool burst,
                        bool inline_execution = false,
                        CallWait wait = CallWait::Block,
                        std::vector<WindowNeed>* needs = nullptr) {
    TimedRun run;
    int64_t position = 0;
    int64_t formed = 0;
    std::vector<int64_t> windows;
    std::vector<int64_t> ends;
    std::vector<int64_t> free(static_cast<size_t>(c.m_n), std::numeric_limits<int64_t>::min());
    size_t collected = 0;
    int64_t delivered = 0;
    size_t marked = 0;  // the windows whose first needing call is known (WindowNeed)
    for (const std::vector<int64_t>& period : periods) {
        int64_t time = position * c.m_time_scale;
        for (const int64_t block : period) {
            if (!burst) { time = position * c.m_time_scale; }
            position += block;
            const int64_t elements = position / c.m_units;
            for (int64_t hop = c.m_hops.largest_at_or_below(elements - formed); hop > 0;
                 hop = c.m_hops.largest_at_or_below(elements - formed)) {
                int64_t end = time;
                if (!inline_execution) {
                    auto lane = std::ranges::min_element(free);
                    end = std::max(time + c.m_pickup, *lane) + c.time_of(hop);
                    *lane = end;
                }
                windows.push_back(hop);
                ends.push_back(end);
                if (needs != nullptr) {
                    needs->push_back(WindowNeed{.m_start = formed,
                                                .m_formed_at = time,
                                                .m_block = block,
                                                .m_position = position});
                }
                formed += hop;
            }
            run.m_in_flight = std::max(run.m_in_flight, windows.size() - collected);
            const int64_t deadline = time + (block * c.m_time_scale * c.m_beta_num / c.m_beta_den);
            // Every window this call pops a sample of is needed by it, collected or not: the first
            // call to do so is the one whose deadline the window has.
            if (needs != nullptr) {
                while (marked < needs->size() && (*needs)[marked].m_start < elements - latency) {
                    (*needs)[marked].m_needed_at = deadline;
                    ++marked;
                }
            }
            size_t needed = collected;
            int64_t covered = delivered;
            int64_t done = time;
            bool deliverable = true;
            while (covered < elements - latency) {
                if (needed == windows.size()) {
                    deliverable = false;
                    break;
                }
                done = std::max(done, ends[needed]);
                covered += windows[needed];
                ++needed;
            }
            int64_t returned = deadline;
            if (deliverable && done <= deadline) {
                returned = std::max(time, done);
                // Samples come out in order: the windows a call formed are collected once every
                // window in flight is done.
                if (wait == CallWait::Formed) {
                    for (size_t j = collected; j < windows.size(); ++j) {
                        returned = std::max(returned, std::min(deadline, ends[j]));
                    }
                }
            } else {
                run.m_missed = true;
            }
            while (collected < windows.size() && ends[collected] <= returned) {
                delivered += windows[collected];
                ++collected;
            }
            if (burst) { time = returned; }
        }
    }
    return run;
}

/// The least latency at which `periods` never miss under a paced host, by bisection. A miss is
/// monotone in the latency there: each call starts at its own block's start whenever the one
/// before returned, so no return moves a job, and a larger latency needs a prefix of the same
/// jobs. (Under a burst host it is not in general: where a call returns once its block is
/// deliverable, a larger latency lets it return sooner, and the next call of the period starts,
/// and must be done, sooner; the sequences' checks probe latencies one by one instead.)
int64_t least_paced_latency(const TimedCase& c, const Periods& periods) {
    int64_t high = 1;
    while (simulate_timed(c, periods, high, false).m_missed) { high *= 2; }
    int64_t low = 0;
    while (low < high) {
        const int64_t middle = (low + high) / 2;
        if (simulate_timed(c, periods, middle, false).m_missed) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    return low;
}

/// The largest of `blocks` at or below `room`, 0 for none.
int64_t largest_block_within(const std::vector<int64_t>& blocks, int64_t room) {
    int64_t found = 0;
    for (const int64_t block : blocks) {
        if (block <= room) { found = std::max(found, block); }
    }
    return found;
}

/// Random periods of the case's blocks: a burst host's periods hold one block or several (up to
/// the largest block in all), mostly the smallest, the largest, or the block that reaches the next
/// window's end; a paced host's one each.
Periods random_periods(const TimedCase& c, std::mt19937& random, size_t count, bool burst) {
    const std::vector<int64_t> blocks = c.blocks();
    const int64_t window_units = c.m_hops.m_first * c.m_units;
    Periods periods;
    int64_t position = 0;
    for (size_t i = 0; i < count; ++i) {
        std::vector<int64_t> period;
        int64_t room = c.m_last;
        while (true) {
            std::vector<int64_t> fits;
            for (const int64_t block : blocks) {
                if (block <= room) { fits.push_back(block); }
            }
            if (fits.empty()) { break; }
            const double pick = draw_unit(random);
            int64_t block =
                fits[static_cast<size_t>(draw(random, 0, static_cast<int64_t>(fits.size()) - 1))];
            if (pick < 0.3) {
                block = fits.front();
            } else if (pick < 0.5) {
                block = fits.back();
            } else if (pick < 0.7) {
                const int64_t to_end = (window_units - (position % window_units)) % window_units;
                for (const int64_t fit : fits) {
                    if (fit >= to_end) {
                        block = fit;
                        break;
                    }
                }
            }
            period.push_back(block);
            position += block;
            room -= block;
            if (!burst || draw_unit(random) < 0.35) { break; }
        }
        periods.push_back(period);
    }
    return periods;
}

/// A host's worst pattern, `rounds` times: up to the smallest block before the next window ends
/// (the elements that wait reach the smallest legal window, tracked as the session forms its
/// windows), then a period of the smallest block alone that ends it, `tiny` periods of the smallest
/// block, and a full period (a burst host: the largest blocks that fit, closed by the smallest; a
/// paced one: the largest block).
Periods adversarial_periods(const TimedCase& c, int64_t tiny, bool burst, size_t rounds) {
    const std::vector<int64_t> blocks = c.blocks();
    Periods periods;
    int64_t position = 0;
    int64_t formed = 0;
    // A block brought as a call brings it: the windows its elements allow are formed, greedily.
    const auto bring = [&](int64_t block) {
        position += block;
        const int64_t elements = position / c.m_units;
        for (int64_t hop = c.m_hops.largest_at_or_below(elements - formed); hop > 0;
             hop = c.m_hops.largest_at_or_below(elements - formed)) {
            formed += hop;
        }
    };
    for (size_t round = 0; round < rounds; ++round) {
        const int64_t target = (formed + c.m_hops.m_first) * c.m_units;
        while (target - position > c.m_first) {
            const int64_t block =
                std::max(largest_block_within(blocks, target - c.m_first - position), c.m_first);
            periods.push_back({block});
            bring(block);
        }
        for (int64_t i = 0; i <= tiny; ++i) {
            periods.push_back({c.m_first});
            bring(c.m_first);
        }
        std::vector<int64_t> full;
        if (burst && 2 * c.m_first <= c.m_last) {
            for (int64_t room = c.m_last - c.m_first; room >= c.m_first;) {
                const int64_t block = largest_block_within(blocks, room);
                full.push_back(block);
                room -= block;
            }
            full.push_back(c.m_first);
        } else {
            full.push_back(c.m_last);
        }
        for (const int64_t block : full) { bring(block); }
        periods.push_back(full);
    }
    return periods;
}

/// What the oracle found over a case's sequences: whether one misses one sample below the reported
/// latency (the figure is reached), whether one misses at the grid's figure, every block held from
/// call to call (the sequences need more), and the most windows any held in flight (each run's
/// no-miss and slot checks are expectations of its own). Each latency is probed itself: under a
/// burst host a miss is not monotone in the latency where a call returns once its block is
/// deliverable (least_paced_latency()).
struct SequenceCheck {
    bool m_reached = false;
    bool m_needs_more_than_grid = false;
    size_t m_in_flight = 0;
};

/// Runs `periods` at the case's reported latency under the host, every call waiting as the
/// session's calls do (call_wait_of()): no miss and no more windows in flight than the slots; and
/// one sample below it and at the grid's figure.
void expect_covered(const TimedCase& c,
                    const LatencyCalculator& calculator,
                    const Periods& periods,
                    bool burst,
                    SequenceCheck& check,
                    const std::string& what) {
    const auto reported = static_cast<int64_t>(calculator.get_synced_output_latencies()[0]);
    const CallWait wait = call_wait_of(calculator);
    const TimedRun run = simulate_timed(c, periods, reported, burst, false, wait);
    EXPECT_FALSE(run.m_missed) << c.describe() << ", " << what << (burst ? ", burst" : ", paced")
                               << ", latency " << reported;
    EXPECT_LE(run.m_in_flight, calculator.get_num_structs())
        << c.describe() << ", " << what << (burst ? ", burst" : ", paced") << ": "
        << run.m_in_flight << " windows in flight";
    check.m_in_flight = std::max(check.m_in_flight, run.m_in_flight);
    if (reported > 0 && simulate_timed(c, periods, reported - 1, burst, false, wait).m_missed) {
        check.m_reached = true;
    }
    const auto grid = static_cast<int64_t>(std::floor(calculator.get_latency_hops_over_grid() *
                                                      static_cast<double>(c.m_hops.m_first)));
    if (grid < reported && simulate_timed(c, periods, grid, burst, false, wait).m_missed) {
        check.m_needs_more_than_grid = true;
    }
}

/// The sequences of the oracle under both hosts: random ones and the worst pattern with up to
/// `most_tiny` periods of the smallest block before the full one.
SequenceCheck check_sequences(const TimedCase& c, std::mt19937& random, int64_t most_tiny) {
    const LatencyCalculator calculator = c.calculator();
    SequenceCheck check;
    for (const bool burst : {true, false}) {
        for (int trial = 0; trial < 4; ++trial) {
            expect_covered(c,
                           calculator,
                           random_periods(c, random, 120, burst),
                           burst,
                           check,
                           "random");
        }
        for (int64_t tiny = 0; tiny <= most_tiny; ++tiny) {
            expect_covered(c,
                           calculator,
                           adversarial_periods(c, tiny, burst, 6),
                           burst,
                           check,
                           "worst pattern, " + std::to_string(tiny) + " small periods");
        }
        // The full period starting as the window ends (its pickup and inference after the call
        // that completed it, tiny + 1 smallest blocks), where a later period's call needs it
        // latest: the later-period term at its worst.
        const int64_t lead =
            (c.m_pickup + c.time_of(c.m_hops.m_first)) / (c.m_time_scale * c.m_first);
        for (const int64_t tiny : {lead - 2, lead - 1, lead}) {
            if (tiny <= most_tiny || tiny > 4096) { continue; }
            expect_covered(c,
                           calculator,
                           adversarial_periods(c, tiny, burst, 6),
                           burst,
                           check,
                           "worst pattern, the full period as the window ends, " +
                               std::to_string(tiny) + " small periods");
        }
    }
    return check;
}

}  // namespace

// #294's control-rate case under worker execution: an anchor of one frame per 2048 audio samples,
// audio blocks of 1 to 512 samples (anchor blocks of 1/2048 to 1/4 on a quantum of 1/2048), an
// inference of 0.85 hop periods, two parallel inferences and a driver ratio of 0.25. Every block
// held from call to call needs 1 sample, and the grid's figure says 1; a sequence of blocks needs
// 2, which the latency over sequences reports, and no random or worst-pattern sequence under a
// burst or a paced host misses at it.
TEST(LatencyCalculatorSequences, TheControlRateCaseNeedsTwoSamples) {
    const TimedCase c{.m_hops = {.m_first = 1, .m_step = 1, .m_last = 1},
                      .m_units = 2048,
                      .m_first = 1,
                      .m_quantum = 1,
                      .m_last = 512,
                      .m_time_scale = 20,
                      .m_overhead = 34816,  // 0.85 of one frame's 20 * 2048 units
                      .m_n = 2,
                      .m_beta_num = 1,
                      .m_beta_den = 4,
                      .m_host_rate = 48000.0 / 2048.0};
    const LatencyCalculator calculator = c.calculator();
    ASSERT_TRUE(calculator.is_feasible());
    EXPECT_EQ(calculator.get_synced_output_latencies()[0], 2U);
    EXPECT_EQ(std::floor(calculator.get_latency_hops_over_grid()), 1.0)
        << "every block held from call to call: 1 sample";
    std::mt19937 random(294);
    EXPECT_TRUE(check_sequences(c, random, 2).m_reached) << "a sequence misses at 1 sample";
}

// #228's pattern: blocks of 512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3 at 48 kHz under a
// range of 1 to 512 samples, called by a paced host and by a burst host that packs them into
// periods of at most 512 samples, over a fixed window of 512 (the issue's SimpleGainNetwork), of
// 128 and of 1, and a flexible window of 64 to 1024: none misses at the reported latency under
// worker execution, without and with a driver ratio, and one inference or two in parallel. Where
// a call's inference does not fit its smallest block's wait the reported latency is above every
// block held from call to call, which the pattern's worst order needs.
TEST(LatencyCalculatorSequences, TheIssuesPatternNeverMisses) {
    const std::vector<int64_t> pattern{512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3};
    Periods paced;
    Periods burst;
    for (int repeat = 0; repeat < 40; ++repeat) {
        for (const int64_t block : pattern) {
            paced.push_back({block});
            int64_t held = 0;
            for (const int64_t earlier : burst.empty() ? std::vector<int64_t>{} : burst.back()) {
                held += earlier;
            }
            if (burst.empty() || held + block > 512) {
                burst.push_back({block});
            } else {
                burst.back().push_back(block);
            }
        }
    }
    size_t raised = 0;
    size_t checked = 0;
    for (const auto& [hops, varying] :
         {std::pair{LegalHops{.m_first = 512, .m_last = 512}, false},
          std::pair{LegalHops{.m_first = 128, .m_last = 128}, false},
          std::pair{LegalHops{.m_first = 1, .m_last = 1}, false},
          std::pair{LegalHops{.m_first = 64, .m_last = 1024}, true}}) {
        // Times in sixteenths of a sample at 48 kHz: an eighth of the smallest window, and an
        // eighth of every window beside it; a pickup of 0.1 ms (4.8 samples).
        const int64_t eighth = 2 * hops.m_first;
        for (const auto [overhead, per_element] :
             {std::pair<int64_t, int64_t>{eighth, 0}, {eighth, 2}}) {
            for (const int64_t beta_quarters : {0, 2}) {
                for (const int64_t n : {1, 2}) {
                    const TimedCase c{.m_hops = hops,
                                      .m_varying = varying,
                                      .m_units = 1,
                                      .m_first = 1,
                                      .m_quantum = 1,
                                      .m_last = 512,
                                      .m_time_scale = 16,
                                      .m_overhead = overhead,
                                      .m_per_element = per_element,
                                      .m_pickup = 77,
                                      .m_n = n,
                                      .m_beta_num = beta_quarters,
                                      .m_beta_den = 4,
                                      .m_host_rate = 48000.0};
                    const LatencyCalculator calculator = c.calculator();
                    ASSERT_TRUE(calculator.is_feasible()) << c.describe();
                    SequenceCheck check;
                    expect_covered(c, calculator, paced, false, check, "the pattern");
                    expect_covered(c, calculator, burst, true, check, "the pattern");
                    if (calculator.get_latency_hops_over_sequences() >
                        calculator.get_latency_hops_over_grid()) {
                        ++raised;
                    }
                    ++checked;
                }
            }
        }
    }
    EXPECT_EQ(checked, 32U);
    EXPECT_GT(raised, 16U) << "the pattern's ranges report more than every block held";
}

// Random and worst-pattern sequences on random grids never miss at the reported latency under a
// burst or a paced host, and never hold more windows in flight than the reported slots: fixed
// windows and flexible ones (accumulating below the smallest legal window and splitting above the
// largest), with steps, whole and fractional blocks, quanta, driver ratios, pickups, one to three
// parallel inferences and D34's line from a pure overhead to a cost per element. The latency over
// sequences is at least every block held from call to call, and the worst sequences found reach
// it in some cases.
TEST(LatencyCalculatorSequences, RandomAndWorstSequencesNeverMiss) {
    std::mt19937 random(330);
    const auto pick = [&random](int64_t low, int64_t high) { return draw(random, low, high); };
    size_t checked = 0;
    size_t reached = 0;
    size_t raised = 0;
    size_t raised_reached = 0;
    size_t raised_needed = 0;
    size_t curves = 0;
    for (int i = 0; i < 160; ++i) {
        TimedCase c;
        c.m_varying = pick(0, 1) == 1;
        if (c.m_varying) {
            c.m_hops.m_first = std::array<int64_t, 5>{1, 2, 3, 8, 16}.at(pick(0, 4));
            c.m_hops.m_step = std::array<int64_t, 4>{1, 1, 2, 5}.at(pick(0, 3));
            c.m_hops.m_last = c.m_hops.m_first + (c.m_hops.m_step * pick(1, 8));
        } else {
            c.m_hops.m_first = std::array<int64_t, 4>{1, 4, 16, 64}.at(pick(0, 3));
            c.m_hops.m_last = c.m_hops.m_first;
        }
        c.m_units = std::array<int64_t, 3>{1, 2, 4}.at(pick(0, 2));
        const int64_t window_units = c.m_hops.m_first * c.m_units;
        c.m_first = pick(1, 2 * window_units);
        c.m_last = c.m_first + pick(1, 4 * window_units);
        c.m_quantum = pick(1, std::max<int64_t>(window_units, 1));
        c.m_n = pick(1, 3);
        c.m_beta_num = pick(0, 4);
        c.m_time_scale = 4;
        c.m_pickup = std::array<int64_t, 3>{0, 2, 12}.at(pick(0, 2));
        // The line per element of anchor time (4 units per unit, m_units units per element): an
        // overhead up to two smallest windows' time and a slope below one element's time.
        c.m_overhead = pick(0, 8 * window_units);
        c.m_per_element = pick(0, 3) * c.m_units;
        // A third of the flexible windows on D34's curve: a bow that lifts the middle well above
        // the line, beyond the warm-up's tolerance (20 % of the middle's figure).
        if (c.m_varying && pick(0, 2) == 0) {
            const capi::CallAnchorHops calls = capi::call_anchor_hops(c.derived(), c.contract());
            const int64_t middle = calls.middle_hop();
            if (middle != 0) {
                c.m_curve_high = calls.m_largest;
                const int64_t span = (middle - c.m_hops.m_first) * (calls.m_largest - middle);
                c.m_bow = std::max<int64_t>(1, c.time_of(middle) / std::max<int64_t>(span, 1));
                if (!c.estimate().is_curve()) { c.m_bow = 0; }
            }
        }
        // Keep up at every legal window with a margin: below 0.9 n of the window's time.
        bool keeps_up = true;
        const int64_t largest_run =
            c.m_varying ? capi::call_anchor_hops(c.derived(), c.contract()).m_largest
                        : c.m_hops.m_first;
        for (int64_t hop = c.m_hops.m_first; hop <= std::min(c.m_hops.m_last, largest_run);
             hop += c.m_hops.m_step) {
            if (10 * c.time_of(hop) >= 9 * c.m_n * hop * 4 * c.m_units) { keeps_up = false; }
            if (!c.m_varying) { break; }
        }
        if (!keeps_up) { continue; }
        const LatencyCalculator calculator = c.calculator();
        if (!calculator.is_feasible()) { continue; }
        // The calculator's grid is the case's blocks.
        const LatencyCalculator::BlockGrid grid =
            LatencyCalculator::block_grid(c.derived(), c.contract());
        const std::vector<int64_t> grid_units = grid_blocks(grid);
        const std::vector<int64_t> blocks = c.blocks();
        ASSERT_EQ(grid_units.size(), blocks.size()) << c.describe();
        for (size_t b = 0; b < blocks.size(); ++b) {
            EXPECT_EQ(grid_units[b] * c.m_hops.m_first * c.m_units, blocks[b] * grid.m_hop)
                << c.describe();
        }
        const SequenceCheck check = check_sequences(c, random, 3);
        EXPECT_GE(calculator.get_latency_hops_over_sequences(),
                  calculator.get_latency_hops_over_grid() - 1e-12);
        const bool sequence_raises = calculator.get_latency_hops_over_sequences() >
                                     calculator.get_latency_hops_over_grid() + 1e-12;
        if (check.m_reached) { ++reached; }
        if (sequence_raises) {
            ++raised;
            // How close the worst sequences found come to the figure the bound raised it to.
            if (check.m_reached) { ++raised_reached; }
            if (check.m_needs_more_than_grid) { ++raised_needed; }
        }
        if (c.m_bow > 0) { ++curves; }
        ++checked;
    }
    EXPECT_GT(checked, 80U);
    EXPECT_GT(raised, 10U) << "the cases must include ranges whose sequences need more";
    EXPECT_GT(reached, 10U) << "the worst sequences found reach the reported latency in some cases";
    EXPECT_GT(raised_needed, raised / 2)
        << "where the bound raises the figure, the worst sequences mostly need more than every "
           "block held";
    EXPECT_GT(raised_reached, 3U) << "and some reach the raised figure exactly";
    EXPECT_GT(curves, 5U) << "the cases must include D34's curve";
}

// The closed forms for constant blocks equal the time-based simulation: a fixed contract's one
// block, called by a paced host, needs exactly the latency it reports (the oracle timings of the
// closed forms, whole and fractional blocks, positions in units of 1/q elements), and holds no
// more windows in flight than its slots. A fractional block holds one more than the closed form's
// S where an inference takes one hop's period (R of 1, an inference of one sample): at blocks of
// half a sample, two parallel inferences and a driver ratio of 1, the window a call forms ends two
// calls later, the call between needs nothing and returns at once, and the next forms its window
// before it collects the one before; S counts that window collected by the call between, whose
// deadline its end meets. The slots count the windows a call returning early can leave
// (size_for_early_returns()).
TEST(LatencyCalculatorSequences, ConstantBlocksStillEqualTheClosedForms) {
    size_t checked = 0;
    for (const OracleCase& o : oracle_timings()) {
        if (o.m_reference == 512 || o.m_q > 32) { continue; }
        // A block of p R / q elements: p R units of 1/q elements.
        const int64_t block = o.m_p * o.m_reference;
        const TimedCase c{.m_hops = {.m_first = o.m_reference, .m_last = o.m_reference},
                          .m_units = o.m_q,
                          .m_first = block,
                          .m_quantum = block,
                          .m_last = block,
                          .m_time_scale = 4,
                          .m_overhead = 4 * o.m_q * o.m_inference_samples,
                          .m_pickup = 4 * o.m_q * o.m_pickup_samples,
                          .m_n = o.m_n,
                          .m_beta_num = o.m_beta_quarters,
                          .m_beta_den = 4};
        const LatencyCalculator calculator = c.calculator();
        if (!calculator.is_feasible()) { continue; }
        const Periods constant(static_cast<size_t>(60 * o.m_q) +
                                   static_cast<size_t>(8 * o.m_q * o.m_inference_samples / block) +
                                   200,
                               std::vector<int64_t>{block});
        EXPECT_EQ(least_paced_latency(c, constant),
                  static_cast<int64_t>(calculator.get_synced_output_latencies()[0]))
            << c.describe();
        EXPECT_LE(simulate_timed(c, constant, calculator.get_synced_output_latencies()[0], false)
                      .m_in_flight,
                  calculator.get_num_structs())
            << c.describe();
        ++checked;
    }
    EXPECT_GT(checked, 400U);
}

// #330's fractional case: a fixed contract of half a sample per block, a window of one sample, an
// inference of one sample's period, two inferences at a time and a driver ratio of 1. The window a
// call forms ends two calls later; the call between brings no sample, needs nothing and returns at
// once, so the next call forms its window before the one before is collected: two in flight, where
// the closed form's S, which collects that window by the call between, is one. The slots are two.
TEST(LatencyCalculatorSequences, AHalfSampleBlockHoldsTheWindowTheCallBetweenLeft) {
    const TimedCase c{.m_hops = {.m_first = 1, .m_last = 1},
                      .m_units = 2,
                      .m_first = 1,
                      .m_quantum = 1,
                      .m_last = 1,
                      .m_time_scale = 4,
                      .m_overhead = 8,
                      .m_n = 2,
                      .m_beta_num = 4,
                      .m_beta_den = 4};
    const LatencyCalculator calculator = c.calculator();
    ASSERT_TRUE(calculator.is_feasible());
    EXPECT_EQ(calculator.get_num_structs_over_grid(), 1U) << "the closed form's S";
    EXPECT_EQ(calculator.get_num_structs(), 2U);
    const Periods constant(64, std::vector<int64_t>{1});
    EXPECT_EQ(
        simulate_timed(c, constant, calculator.get_synced_output_latencies()[0], false).m_in_flight,
        2U);
}

// The windows a call returning early leaves are counted per Streamed output, and a call may pop one
// output alone (a multi form), so the slots are the most over them. Half a sample per block, an
// inference of one sample at 1000 Hz, two at a time and a driver ratio of 1: an output of one
// sample per hop needs two slots, one of four samples per hop one (the closed form's S), and both
// outputs together two.
TEST(LatencyCalculatorSequences, TheEarlyReturnSlotsAreTheMostOverTheOutputs) {
    const auto slots = [](const std::vector<int64_t>& outputs) {
        const LatencyCalculator calculator(streams({1}, outputs),
                                           hard_contract(0.5, 1000.0, 1.0, 1.0),
                                           2,
                                           1.0,
                                           0.0);
        EXPECT_EQ(calculator.get_num_structs_over_grid(), 1U) << "the closed form's S";
        return calculator.get_num_structs();
    };
    EXPECT_EQ(slots({1}), 2U);
    EXPECT_EQ(slots({4}), 1U);
    EXPECT_EQ(slots({1, 4}), 2U);
}

// Inline execution, sized for no inference time: with every host block a legal window (a flexible
// window from one sample) every block is delivered with the latency of the chunking alone, none,
// under any sequence of blocks; a smallest window of 64 waits for at most 63 samples, which the
// worst sequence needs.
TEST(LatencyCalculatorSequences, InlineDeliversEveryBlockWithTheChunkingAlone) {
    std::mt19937 random(271);
    for (const auto& [hops, chunking] :
         {std::pair{LegalHops{.m_first = 1, .m_step = 1, .m_last = 4096}, int64_t{0}},
          std::pair{LegalHops{.m_first = 64, .m_step = 1, .m_last = 4096}, int64_t{63}}}) {
        const TimedCase c{.m_hops = hops,
                          .m_varying = true,
                          .m_first = 1,
                          .m_quantum = 1,
                          .m_last = 512,
                          .m_beta_num = 2,
                          .m_host_rate = 48000.0};
        const LatencyCalculator calculator(c.derived(), c.contract(), 1, 0.0, 0.0);
        EXPECT_EQ(calculator.get_synced_output_latencies()[0], static_cast<unsigned int>(chunking));
        int64_t needed = 0;
        for (const bool burst : {true, false}) {
            for (int trial = 0; trial < 6; ++trial) {
                const Periods periods = random_periods(c, random, 400, burst);
                EXPECT_FALSE(simulate_timed(c, periods, chunking, burst, true).m_missed);
                if (chunking > 0) {
                    needed = std::max(needed,
                                      simulate_timed(c, periods, chunking - 1, burst, true).m_missed
                                          ? chunking
                                          : 0);
                }
            }
        }
        if (chunking > 0) { EXPECT_EQ(needed, chunking) << "the chunking needs all of it"; }
    }
}

// D22's plugin case under sequences of blocks: on random grids, nothing waits (the calculator's
// flag) exactly where an independent walk of the case's legal hops consumes every block of the grid
// whole from nothing waiting. There an inline session reports 0 and no random sequence misses at
// it under a burst or a paced host, and worker execution, sized without the adaptation, never
// misses at the lowered figure under random and worst-pattern sequences, nor holds more windows in
// flight than its slots. Grids where some block waits keep the adaptation, which inline sequences
// need in some cases.
TEST(LatencyCalculatorSequences, WhereNothingWaitsInlineAddsNothingAndWorkerNeverMisses) {
    std::mt19937 random(331);
    const auto pick = [&random](int64_t low, int64_t high) { return draw(random, low, high); };
    size_t exact_grids = 0;
    size_t workers = 0;
    size_t waiting_grids = 0;
    size_t waiting_needed = 0;
    size_t raised = 0;
    size_t raised_reached = 0;
    size_t wide_steps = 0;
    for (int i = 0; i < 400; ++i) {
        TimedCase c;
        c.m_varying = true;
        c.m_hops.m_first = std::array<int64_t, 5>{2, 3, 8, 16, 64}.at(pick(0, 4));
        // A step of 160 leaves room for more than 64 windows of a smallest of 2 in some cases.
        c.m_hops.m_step = std::array<int64_t, 5>{1, 1, 2, 4, 160}.at(pick(0, 4));
        c.m_hops.m_last = c.m_hops.m_first + (c.m_hops.m_step * pick(1, 16));
        c.m_units = std::array<int64_t, 3>{1, 1, 2}.at(pick(0, 2));
        // Grids that are often, not always, consumed exactly: a quantum of whole elements on the
        // smallest window or the step, blocks from one or two of it.
        const int64_t element = c.m_units;
        const int64_t base = pick(0, 1) == 0 ? c.m_hops.m_first : c.m_hops.m_step;
        c.m_quantum = element * base * pick(1, 2);
        c.m_first = c.m_quantum * pick(1, 2) + (pick(0, 5) == 0 ? element : 0);
        c.m_last = c.m_first + (c.m_quantum * pick(1, 8));
        // The independent walk: every block whole elements, its windows leaving nothing.
        bool exact = true;
        for (const int64_t block : c.blocks()) {
            if (block % c.m_units != 0) {
                exact = false;
                break;
            }
            int64_t left = block / c.m_units;
            for (int64_t hop = c.m_hops.largest_at_or_below(left); hop > 0;
                 hop = c.m_hops.largest_at_or_below(left)) {
                left -= hop;
            }
            if (left != 0) {
                exact = false;
                break;
            }
        }
        const LatencyCalculator inline_sized(c.derived(), c.contract(), 1, 0.0, 0.0);
        // Where the calls hold one legal window only (a step past the largest block), they do not
        // vary, and the closed forms' adaptation decides (0 where every block is whole hops).
        const bool varies = capi::call_anchor_hops(c.derived(), c.contract()).varies();
        ASSERT_EQ(inline_sized.nothing_waits(), varies && exact) << c.describe();
        const auto inline_latency =
            static_cast<int64_t>(inline_sized.get_synced_output_latencies()[0]);
        if (!exact) {
            EXPECT_GT(inline_latency, 0) << c.describe() << ": an element may wait";
            // The worst of a few random sequences needs some of the adaptation in some cases.
            for (const bool burst : {true, false}) {
                const Periods periods = random_periods(c, random, 200, burst);
                EXPECT_FALSE(simulate_timed(c, periods, inline_latency, burst, true).m_missed)
                    << c.describe();
                if (simulate_timed(c, periods, 0, burst, true).m_missed) { ++waiting_needed; }
            }
            ++waiting_grids;
            continue;
        }
        EXPECT_EQ(inline_latency, 0) << c.describe();
        for (const bool burst : {true, false}) {
            for (int trial = 0; trial < 3; ++trial) {
                EXPECT_FALSE(
                    simulate_timed(c, random_periods(c, random, 200, burst), 0, burst, true)
                        .m_missed)
                    << c.describe() << (burst ? ", burst" : ", paced");
            }
            for (int64_t tiny = 0; tiny <= 2; ++tiny) {
                EXPECT_FALSE(
                    simulate_timed(c, adversarial_periods(c, tiny, burst, 6), 0, burst, true)
                        .m_missed)
                    << c.describe() << (burst ? ", burst" : ", paced") << ", worst pattern";
            }
        }
        if (varies && c.m_hops.m_step > 64 * c.m_hops.m_first) { ++wide_steps; }
        ++exact_grids;
        // Worker execution: a line that keeps up at every legal window with a margin (below 0.9 n
        // of the window's time), a pickup and a driver ratio.
        c.m_n = pick(1, 3);
        c.m_beta_num = pick(0, 4);
        c.m_pickup = std::array<int64_t, 3>{0, 2, 12}.at(pick(0, 2));
        c.m_overhead = pick(0, 8 * c.m_hops.m_first * c.m_units);
        c.m_per_element = pick(0, 3) * c.m_units;
        bool keeps_up = true;
        const int64_t largest_run = capi::call_anchor_hops(c.derived(), c.contract()).m_largest;
        for (int64_t hop = c.m_hops.m_first; hop <= std::min(c.m_hops.m_last, largest_run);
             hop += c.m_hops.m_step) {
            if (10 * c.time_of(hop) >= 9 * c.m_n * hop * 4 * c.m_units) { keeps_up = false; }
        }
        if (!keeps_up || !c.calculator().is_feasible()) { continue; }
        const LatencyCalculator worker = c.calculator();
        ASSERT_EQ(worker.nothing_waits(), varies) << c.describe();
        const SequenceCheck check = check_sequences(c, random, 3);
        // The sequences' bound, without the adaptation, raises the figure above every block held.
        if (worker.get_latency_hops_over_sequences() >
            worker.get_latency_hops_over_grid() + 1e-12) {
            ++raised;
            if (check.m_reached) { ++raised_reached; }
        }
        ++workers;
    }
    EXPECT_GT(exact_grids, 40U) << "the grids must include many consumed exactly";
    EXPECT_GT(wide_steps, 2U) << "some with more than 64 windows of the smallest in a block";
    EXPECT_GT(workers, 25U);
    EXPECT_GT(raised, 5U) << "the sequences' bound must be at work on such grids";
    EXPECT_GT(raised_reached, 0U) << "and the worst sequences found reach it in some cases";
    EXPECT_GT(waiting_grids, 40U) << "and many where an element may wait";
    EXPECT_GT(waiting_needed, 5U) << "whose sequences need some of the adaptation";
}

namespace {

/// A range whose calls' windows, from an idle pool, end inside each call's own wait: the
/// calculator counts on every call collecting what it formed. On `periods` under a burst host a
/// call that waited for its block alone (CallWait::Block) misses at the reported latency
/// (`old_misses`) or holds more windows than the slots; one that also waits for the windows it
/// formed (CallWait::Formed, the session's) does neither, nor does any random or worst-pattern
/// sequence under a burst or a paced host.
void expect_collecting_covers(const TimedCase& c, const Periods& periods, bool old_misses) {
    const LatencyCalculator calculator = c.calculator();
    ASSERT_TRUE(calculator.is_feasible()) << c.describe();
    ASSERT_TRUE(calculator.calls_collect_what_they_form()) << c.describe();
    const auto reported = static_cast<int64_t>(calculator.get_synced_output_latencies()[0]);
    const TimedRun old_wait = simulate_timed(c, periods, reported, true, false, CallWait::Block);
    if (old_misses) {
        EXPECT_TRUE(old_wait.m_missed) << c.describe() << ": the old wait misses";
    } else {
        EXPECT_GT(old_wait.m_in_flight, calculator.get_num_structs())
            << c.describe() << ": the old wait holds more windows than the slots";
    }
    const TimedRun wait = simulate_timed(c, periods, reported, true, false, CallWait::Formed);
    EXPECT_FALSE(wait.m_missed) << c.describe();
    EXPECT_LE(wait.m_in_flight, calculator.get_num_structs()) << c.describe();
    std::mt19937 random(330);
    static_cast<void>(check_sequences(c, random, 3));
}

}  // namespace

// A burst host's period of 80 and 48 samples at the start of a stream, under windows of 8 + 3 i up
// to 38, blocks of 48 to 128 on the quantum 16, an inference of 3 + w / 4 sample periods (a pickup
// of 3), one inference at a time and a driver ratio of 1/2: the reported latency (87 samples) lets
// the first call need nothing. Had it returned at once, the second call, at once after it, would
// need the first call's two windows by its own wait of 24 sample periods, and they end at 28: a
// miss (at 4 samples, where the first call needs them, it would not miss). The first call waits for
// its windows instead.
TEST(LatencyCalculatorSequences, AFirstCallCollectsItsWindowsBeforeTheNextCallOfItsPeriod) {
    TimedCase c;
    c.m_varying = true;
    c.m_hops = {.m_first = 8, .m_step = 3, .m_last = 38};
    c.m_first = 48;
    c.m_quantum = 16;
    c.m_last = 128;
    c.m_overhead = 12;
    c.m_per_element = 1;
    c.m_pickup = 12;
    c.m_beta_num = 2;
    expect_collecting_covers(c, {{80, 48}}, true);
    EXPECT_FALSE(simulate_timed(c, {{80, 48}}, 4, true, false, CallWait::Block).m_missed)
        << "a larger latency missed where a smaller one did not";
}

// The same with windows of 4 + 4 i, no largest, blocks of 12 to 52 on the quantum 4, an inference
// of w / 4 sample periods (a pickup of 3), one inference at a time and a driver ratio of 1/2: a
// period of 12 and 16 samples at the start of a stream, the first call needing nothing at the
// reported 12 samples.
TEST(LatencyCalculatorSequences, AFirstCallCollectsItsWindowEvenWhereItsBlockNeedsNone) {
    TimedCase c;
    c.m_varying = true;
    c.m_hops = {.m_first = 4, .m_step = 4, .m_last = 0};
    c.m_first = 12;
    c.m_quantum = 4;
    c.m_last = 52;
    c.m_per_element = 1;
    c.m_pickup = 12;
    c.m_beta_num = 2;
    expect_collecting_covers(c, {{12, 16}}, true);
}

// Windows of 32 + 8 i up to 120, blocks of 160 to 960 on the quantum 80, an inference of
// (11 + 2 w) / 4 sample periods, one at a time and a driver ratio of 3/4: 8 slots, the windows of a
// call of 960 samples (8 of 120). A call of 160 samples (120 and 40) at the start needs nothing at
// the reported 160 samples; had it returned at once, its two windows would still hold their slots
// when the next period's call of 960 formed its 8: 10 in flight. It collects them instead.
TEST(LatencyCalculatorSequences, AFirstCallCollectsItsWindowsBeforeALargeBlockFormsItsOwn) {
    TimedCase c;
    c.m_varying = true;
    c.m_hops = {.m_first = 32, .m_step = 8, .m_last = 120};
    c.m_first = 160;
    c.m_quantum = 80;
    c.m_last = 960;
    c.m_overhead = 11;
    c.m_per_element = 2;
    c.m_beta_num = 3;
    expect_collecting_covers(c, {{160}, {960}}, false);
    EXPECT_EQ(c.calculator().get_num_structs(), 8U);
}

// Random grids whose calls' windows often end inside each call's own wait (the calculator then
// counts on every call collecting what it formed): flexible windows from 1 to 64 elements on steps
// of 1 to 8, some without a largest, quanta on the windows or the step, blocks up to 4096 elements,
// driver ratios, pickups, one to three inferences in parallel and a line that keeps up. Under the
// session's wait no random or worst-pattern sequence misses or holds more windows in flight than
// the slots, under a burst or a paced host.
TEST(LatencyCalculatorSequences, RangesWhoseCallsCollectWhatTheyFormNeverMissNorOverrun) {
    std::mt19937 random(392);
    const auto pick = [&random](int64_t low, int64_t high) { return draw(random, low, high); };
    size_t collecting = 0;
    size_t checked = 0;
    for (int i = 0; i < 800; ++i) {
        TimedCase c;
        c.m_varying = true;
        c.m_hops.m_first = std::array<int64_t, 9>{1, 2, 3, 4, 5, 8, 16, 32, 64}.at(pick(0, 8));
        c.m_hops.m_step = std::array<int64_t, 6>{1, 1, 2, 3, 4, 8}.at(pick(0, 5));
        c.m_hops.m_last = pick(0, 3) == 0 ? 0 : c.m_hops.m_first + (c.m_hops.m_step * pick(1, 16));
        c.m_units = std::array<int64_t, 4>{1, 1, 2, 3}.at(pick(0, 3));
        const std::array<int64_t, 3> bases{c.m_hops.m_first,
                                           c.m_hops.m_step,
                                           c.m_hops.m_first + c.m_hops.m_step};
        c.m_quantum = c.m_units * bases.at(pick(0, 2)) * pick(1, 2);
        c.m_first = c.m_quantum * pick(1, 3);
        c.m_last = c.m_first + (c.m_quantum * pick(1, 10));
        if (c.m_last > 4096 || !capi::call_anchor_hops(c.derived(), c.contract()).varies()) {
            continue;
        }
        c.m_n = pick(1, 3);
        c.m_beta_num = pick(0, 4);
        c.m_pickup = std::array<int64_t, 4>{0, 2, 12, 30}.at(pick(0, 3));
        c.m_overhead = pick(0, 10 * c.m_hops.m_first * c.m_units);
        c.m_per_element = pick(0, 3) * c.m_units;
        // Keep up at every legal window a call runs with a margin: below 0.97 n of its time.
        bool keeps_up = true;
        const int64_t largest_run = capi::call_anchor_hops(c.derived(), c.contract()).m_largest;
        const int64_t top =
            c.m_hops.m_last > 0 ? std::min(c.m_hops.m_last, largest_run) : largest_run;
        for (int64_t hop = c.m_hops.m_first; hop <= top; hop += c.m_hops.m_step) {
            if (100 * c.time_of(hop) >= 97 * c.m_n * hop * 4 * c.m_units) { keeps_up = false; }
        }
        if (!keeps_up) { continue; }
        const LatencyCalculator calculator = c.calculator();
        if (!calculator.is_feasible()) { continue; }
        static_cast<void>(check_sequences(c, random, 3));
        if (calculator.calls_collect_what_they_form()) { ++collecting; }
        ++checked;
    }
    EXPECT_GT(checked, 300U);
    EXPECT_GT(collecting, 80U) << "many of the grids must count on it";
}

// The paths where no sequence bound stands: a range whose windows keep up neither one by one nor
// call by call (windows of 64 to 4096, 100 ms each at 8000 Hz) stays flagged and sized for the
// closed forms' burst, its sequences adding nothing and refusing nothing (an unbounded latency); a
// range whose sequences need a latency past what the units count (2^48: a pickup margin of 2^48 - 1
// ms on blocks of 1 and 2 samples at 1000 Hz) is refused, where 1 ms less, or the one block of 1
// sample (no sequences), is sized.
TEST(LatencyCalculatorSequences, ARangeNoPoolKeepsUpWithIsFlaggedAndOnePastTheUnitsRefused) {
    const capi::Derived flexible = varying_streams({.m_first = 64, .m_step = 1, .m_last = 4096});
    capi::HardContract slow = hard_contract(4096.0, 8000.0, 100.0, 0.0);
    slow.m_host_block_min = 64.0;
    const LatencyCalculator flagged(flexible, slow, 2, 100.0, 0.0);
    EXPECT_FALSE(flagged.is_feasible());
    EXPECT_EQ(flagged.get_latency_hops_over_sequences(), flagged.get_latency_hops_over_grid());
    EXPECT_EQ(flagged.get_num_structs(), flagged.get_num_structs_over_grid());
    EXPECT_NO_THROW(static_cast<void>(flagged.get_synced_output_latencies()));

    const double past = std::ldexp(1.0, 48) - 1.0;
    capi::HardContract range = hard_contract(2.0, 1000.0, 0.5, 0.0);
    range.m_host_block_min = 1.0;
    const LatencyCalculator sized(streams({1}, {1}), range, 1, 0.5, past - 1.0);
    EXPECT_DOUBLE_EQ(sized.get_latency_hops_over_sequences(), std::ldexp(1.0, 48));
    try {
        const LatencyCalculator refused(streams({1}, {1}), range, 1, 0.5, past);
        ADD_FAILURE() << "a range whose sequences need 2^48 units and more is refused";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string(error.what()).find("too large to represent"), std::string::npos)
            << error.what();
    }
    EXPECT_NO_THROW(static_cast<void>(
        LatencyCalculator(streams({1}, {1}), hard_contract(1.0, 1000.0, 0.5, 0.0), 1, 0.5, past)))
        << "the one block has no sequences to refuse";
}

// =============================================================================
// A chunk's deadline (#336, D15): ChunkDeadline against the time-based simulation
// =============================================================================

namespace {

/// The session's rule at the simulation's latency: the oracle's one output follows the anchor, one
/// sample per element and no latency of its own, so its ring holds the whole latency and the lead
/// is the latency plus one element.
ChunkDeadline rule_of(const TimedCase& c, int64_t latency) {
    return ChunkDeadline::of(c.derived(), c.contract(), static_cast<double>(latency) + 1.0);
}

/// The rule's deadline of `need`'s window in the case's time units after its call's start, from the
/// exact positions the simulation knows, in elements: the window's start behind the call's end and
/// the call's block.
double rule_units(const TimedCase& c, const ChunkDeadline& rule, const WindowNeed& need) {
    const auto units = static_cast<double>(c.m_units);
    const double waiting =
        (static_cast<double>(need.m_position) / units) - static_cast<double>(need.m_start);
    const double block = static_cast<double>(need.m_block) / units;
    // Seconds at the host rate are elements; an element is m_units units of m_time_scale each.
    return rule.after_call(waiting, block) * c.m_host_rate * units *
           static_cast<double>(c.m_time_scale);
}

struct DeadlineCheck {
    size_t m_windows = 0;  // windows a call needed
    size_t m_exact = 0;    // whose deadline was the needing call's collection exactly
};

/// The windows of `periods` at the case's reported latency: the rule's deadline is never after the
/// collection of the first call that needs the window, and equal to it where the forming call needs
/// the window itself and, for a fixed contract, everywhere.
void expect_deadlines(const TimedCase& c,
                      const Periods& periods,
                      bool burst,
                      DeadlineCheck& check,
                      const std::string& what) {
    const auto latency = static_cast<int64_t>(c.calculator().get_synced_output_latencies()[0]);
    const ChunkDeadline rule = rule_of(c, latency);
    std::vector<WindowNeed> needs;
    static_cast<void>(
        simulate_timed(c, periods, latency, burst, false, call_wait_of(c.calculator()), &needs));
    const bool fixed = c.m_first == c.m_last;
    for (const WindowNeed& need : needs) {
        if (need.m_needed_at < 0) { continue; }
        const double deadline = static_cast<double>(need.m_formed_at) + rule_units(c, rule, need);
        const auto needed = static_cast<double>(need.m_needed_at);
        const double tolerance = 1e-6 * std::max(1.0, needed);
        // The forming call needs it itself where its block reaches the lead.
        const bool own =
            (need.m_position - (need.m_start * c.m_units)) >= (latency + 1) * c.m_units;
        ++check.m_windows;
        if (std::abs(deadline - needed) <= tolerance) { ++check.m_exact; }
        const std::string where = c.describe() + ", " + what + (burst ? ", burst" : ", paced") +
                                  ", window at " + std::to_string(need.m_start) + ", latency " +
                                  std::to_string(latency);
        EXPECT_LE(deadline, needed + tolerance) << where;
        if (own || fixed) { EXPECT_NEAR(deadline, needed, tolerance) << where; }
    }
}

}  // namespace

// The rule is a lower bound of every collection the simulation of #330 makes, under a burst and a
// paced host, random and worst-pattern sequences: fixed windows and windows that vary per call
// (D22), whole and fractional blocks, quanta, driver ratios, pickups, one to three parallel
// inferences. It is exact where the forming call needs its window itself and for every window of a
// fixed contract, whose calls are each one block's period apart (the hop-4096 session due 85 ms
// after its call at 48 kHz, the hop-64 one 1.3 ms after).
TEST(ChunkDeadlineOracle, NeverLaterThanTheSimulatedCollection) {
    std::mt19937 random(336);
    const auto pick = [&random](int64_t low, int64_t high) {
        return std::uniform_int_distribution<int64_t>(low, high)(random);
    };
    DeadlineCheck ranges;
    DeadlineCheck fixed;
    size_t cases = 0;
    for (int i = 0; i < 140; ++i) {
        TimedCase c;
        c.m_varying = pick(0, 2) == 0;
        if (c.m_varying) {
            c.m_hops.m_first = std::array<int64_t, 4>{1, 2, 8, 16}.at(pick(0, 3));
            c.m_hops.m_step = std::array<int64_t, 3>{1, 2, 5}.at(pick(0, 2));
            c.m_hops.m_last = c.m_hops.m_first + (c.m_hops.m_step * pick(1, 6));
        } else {
            c.m_hops.m_first = std::array<int64_t, 4>{1, 4, 16, 64}.at(pick(0, 3));
            c.m_hops.m_last = c.m_hops.m_first;
        }
        c.m_units = std::array<int64_t, 3>{1, 2, 4}.at(pick(0, 2));
        const int64_t window_units = c.m_hops.m_first * c.m_units;
        c.m_first = pick(1, 2 * window_units);
        // A fifth of the cases a fixed contract.
        c.m_last = pick(0, 4) == 0 ? c.m_first : c.m_first + pick(1, 4 * window_units);
        c.m_quantum =
            c.m_first == c.m_last ? c.m_first : pick(1, std::max<int64_t>(window_units, 1));
        c.m_n = pick(1, 3);
        c.m_beta_num = pick(0, 4);
        c.m_time_scale = 4;
        c.m_pickup = std::array<int64_t, 3>{0, 2, 12}.at(pick(0, 2));
        c.m_overhead = pick(0, 8 * window_units);
        c.m_per_element = pick(0, 3) * c.m_units;
        // Keep up at every legal window with a margin, as the sequences' oracle does.
        bool keeps_up = true;
        for (int64_t hop = c.m_hops.m_first; hop <= c.m_hops.m_last; hop += c.m_hops.m_step) {
            if (10 * c.time_of(hop) >= 9 * c.m_n * hop * 4 * c.m_units) { keeps_up = false; }
            if (!c.m_varying) { break; }
        }
        if (!keeps_up || !c.calculator().is_feasible()) { continue; }
        DeadlineCheck& check = c.m_first == c.m_last ? fixed : ranges;
        for (const bool burst : {true, false}) {
            for (int trial = 0; trial < 3; ++trial) {
                expect_deadlines(c, random_periods(c, random, 120, burst), burst, check, "random");
            }
            for (int64_t tiny = 0; tiny <= 2; ++tiny) {
                expect_deadlines(c,
                                 adversarial_periods(c, tiny, burst, 6),
                                 burst,
                                 check,
                                 "worst pattern, " + std::to_string(tiny) + " small periods");
            }
        }
        ++cases;
    }
    EXPECT_GT(cases, 70U);
    EXPECT_GT(fixed.m_windows, 1000U);
    EXPECT_EQ(fixed.m_exact, fixed.m_windows) << "a fixed contract's rule is exact";
    EXPECT_GT(ranges.m_windows, 10000U);
    EXPECT_GT(ranges.m_exact, 0U);

    // The digest's two sessions at 48 kHz, worker execution without a driver ratio: hop and block
    // 4096 and 64, an inference of a fifth of the hop, one inference at a time. A window is due one
    // block's period after its call, when the next call collects it: 85.3 ms and 1.33 ms.
    for (const int64_t hop : {int64_t{4096}, int64_t{64}}) {
        const TimedCase c{.m_hops = {.m_first = hop, .m_last = hop},
                          .m_first = hop,
                          .m_quantum = hop,
                          .m_last = hop,
                          .m_overhead = 4 * hop / 5,
                          .m_host_rate = 48000.0};
        const auto latency = static_cast<int64_t>(c.calculator().get_synced_output_latencies()[0]);
        EXPECT_EQ(latency, hop) << "one block: the next call collects the window";
        EXPECT_NEAR(
            rule_of(c, latency).after_call(static_cast<double>(hop), static_cast<double>(hop)),
            static_cast<double>(hop) / 48000.0,
            1e-12);
        DeadlineCheck check;
        expect_deadlines(c, Periods(40, std::vector<int64_t>{hop}), false, check, "constant");
        EXPECT_EQ(check.m_exact, check.m_windows);
        EXPECT_GT(check.m_windows, 30U);
    }
}

// The rule is the earliest any host of a range's grid may need a window: for a window formed by a
// call that starts its device period, the host that needs it earliest (the needing call right
// behind the forming one in its period where the period has room, else the first period that can
// end past the window's lead, its needing call of the smallest block behind a block that brings it
// there) collects it exactly at the rule's deadline. Inferences take no time, so no call before the
// needing one waits; ranges whose every block of the grid is legal (a quantum of one unit), whole
// and fractional elements, with and without a driver ratio, fixed windows and windows that vary
// per call.
TEST(ChunkDeadlineOracle, TheEarliestHostOfARangeNeedsTheWindowAtItsDeadline) {
    std::mt19937 random(3360);
    const auto pick = [&random](int64_t low, int64_t high) {
        return std::uniform_int_distribution<int64_t>(low, high)(random);
    };
    size_t own = 0;
    size_t same_period = 0;
    size_t later_period = 0;
    for (int i = 0; i < 800; ++i) {
        TimedCase c;
        c.m_varying = pick(0, 1) == 1;
        c.m_hops = c.m_varying ? LegalHops{.m_first = 4, .m_step = 2, .m_last = 16}
                               : LegalHops{.m_first = 8, .m_last = 8};
        c.m_units = pick(1, 2);
        c.m_first = 1;
        c.m_quantum = 1;
        c.m_last = c.m_units * pick(8, 40);
        c.m_beta_num = pick(0, 4);
        c.m_time_scale = 4;
        // Every call before the needing one returns at once: without a driver ratio at any latency
        // (a call that misses returns at its deadline, its start), with one at least the latency
        // the chunking needs, so that no call misses; more moves the needing call later.
        const auto chunking = static_cast<int64_t>(c.calculator().get_synced_output_latencies()[0]);
        const int64_t latency = c.m_beta_num == 0 ? pick(0, chunking + (3 * c.m_last / c.m_units))
                                                  : chunking + (pick(0, 3) * c.m_last / c.m_units);
        const ChunkDeadline rule = rule_of(c, latency);
        // A prefix of random periods, then the forming call alone at the start of its period.
        Periods periods = random_periods(c, random, static_cast<size_t>(pick(0, 6)), true);
        // Half of them small, which leaves room for later calls in the forming call's period.
        const int64_t forming = pick(0, 1) == 0 ? pick(1, (c.m_last / 4) + 1) : pick(1, c.m_last);
        int64_t before = 0;
        for (const std::vector<int64_t>& period : periods) {
            for (const int64_t block : period) { before += block; }
        }
        periods.push_back({forming});
        std::vector<WindowNeed> needs;
        static_cast<void>(
            simulate_timed(c, periods, latency, true, false, call_wait_of(c.calculator()), &needs));
        const auto first = std::ranges::find_if(needs, [before](const WindowNeed& need) {
            return need.m_position > before;
        });
        if (first == needs.end()) { continue; }
        const size_t window = static_cast<size_t>(first - needs.begin());
        const WindowNeed formed = *first;
        // Where the needing call's block must end, in units, and how far past the forming call's.
        const int64_t lead_end = (formed.m_start + latency + 1) * c.m_units;
        const int64_t gap = lead_end - formed.m_position;
        if (gap <= 0) {
            ++own;
        } else if (forming + std::max(gap, c.m_first) <= c.m_last) {
            // Behind it in its period: a block that brings the stream just short of the lead, then
            // the smallest block, which ends at the lead.
            if (gap > c.m_first && gap < 2 * c.m_first) { continue; }
            if (gap >= 2 * c.m_first) { periods.back().push_back(gap - c.m_first); }
            periods.back().push_back(c.m_first);
            ++same_period;
        } else {
            // Full periods up to one period short of the lead, then a period that ends there.
            int64_t position = formed.m_position;
            const int64_t start = position + std::max<int64_t>(0, gap - c.m_last);
            while (position < start) {
                const int64_t block = std::min(c.m_last, start - position);
                periods.push_back({block});
                position += block;
            }
            const int64_t rest = lead_end - position;
            std::vector<int64_t> needing;
            if (rest >= 2 * c.m_first) { needing.push_back(rest - c.m_first); }
            needing.push_back(rest >= 2 * c.m_first ? c.m_first : rest);
            if (rest > c.m_first && rest < 2 * c.m_first && c.m_beta_num > 0) { continue; }
            periods.push_back(needing);
            ++later_period;
        }
        needs.clear();
        static_cast<void>(
            simulate_timed(c, periods, latency, true, false, call_wait_of(c.calculator()), &needs));
        ASSERT_GT(needs.size(), window);
        const WindowNeed& need = needs[window];
        ASSERT_EQ(need.m_start, formed.m_start);
        ASSERT_GE(need.m_needed_at, 0)
            << c.describe() << ", latency " << latency << ", forming block " << forming << ", gap "
            << gap << ", window at " << formed.m_start << ", position " << formed.m_position
            << ", periods after it " << periods.size();
        EXPECT_NEAR(static_cast<double>(need.m_formed_at) + rule_units(c, rule, need),
                    static_cast<double>(need.m_needed_at),
                    1e-6 * std::max(1.0, static_cast<double>(need.m_needed_at)))
            << c.describe() << ", latency " << latency << ", forming block " << forming << ", gap "
            << gap;
    }
    EXPECT_GT(own, 10U);
    EXPECT_GT(same_period, 10U);
    EXPECT_GT(later_period, 10U);
}
