// The deadline of a Hard chunk (#336, D15): when the driver thread will collect it, counted from
// the start of the call that forms it. ChunkDeadline's three cases by hand, the facts a prepared
// session derives from its latency and its contract's grid, and the stamp the driver thread gives
// every chunk it forms for the inference threads: the rule's under worker execution, the call's own
// share under hybrid execution, none under inline execution. The rule's oracle against the
// time-based simulation of #330 is test_LatencyCalculator.cpp's ChunkDeadlineOracle.
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../abi/float_face.h"
#include "../abi/handler_support.h"
#include "capi/handles.h"
#include "capi/validate.h"
#include "gtest/gtest.h"
#include "scheduler/ChunkDeadline.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::ChunkDeadline;
using anira::ElementRange;

constexpr double k_rate = 48000.0;

// Seconds of `elements` anchor elements at 48 kHz.
constexpr double seconds(double elements) {
    return elements / k_rate;
}

// A deadline in seconds as the stamp holds it.
std::chrono::nanoseconds as_stamp(double after_call) {
    return std::chrono::nanoseconds(static_cast<int64_t>(after_call * 1e9));
}

// The deadline of `elements` anchor elements at 48 kHz, as the stamp holds it.
std::chrono::nanoseconds stamp_of(double elements) {
    return as_stamp(seconds(elements));
}

}  // namespace

// Each case of the rule by hand, in anchor elements at 48 kHz.
TEST(ChunkDeadline, TheThreeCasesByHand) {
    // A fixed block of 64 (hop 64) at a latency of 64: the window a call forms is due when the next
    // call collects it, one block's period later; at a latency of 128, two; the forming call needs
    // a window it formed itself once its block reaches the lead.
    const ChunkDeadline fixed(ChunkDeadline::Facts{.m_lead = 65.0,
                                                   .m_smallest_block = 64.0,
                                                   .m_largest_block = 64.0,
                                                   .m_lattice_numerator = 64,
                                                   .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(fixed.after_call(64.0, 64.0), seconds(64.0));
    const ChunkDeadline two_calls(ChunkDeadline::Facts{.m_lead = 129.0,
                                                       .m_smallest_block = 64.0,
                                                       .m_largest_block = 64.0,
                                                       .m_lattice_numerator = 64,
                                                       .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(two_calls.after_call(64.0, 64.0), seconds(128.0));
    // The digest's hop-4096 session: due one block's period, 85.3 ms, after its call.
    const ChunkDeadline long_hop(ChunkDeadline::Facts{.m_lead = 4097.0,
                                                      .m_smallest_block = 4096.0,
                                                      .m_largest_block = 4096.0,
                                                      .m_lattice_numerator = 4096,
                                                      .m_host_rate = k_rate});
    EXPECT_NEAR(long_hop.after_call(4096.0, 4096.0), 0.08533, 1e-5);

    // Blocks of 1 to 512 on a lattice of 1, a driver ratio of 0.5, a lead of 200.
    const ChunkDeadline range(ChunkDeadline::Facts{.m_lead = 200.0,
                                                   .m_smallest_block = 1.0,
                                                   .m_largest_block = 512.0,
                                                   .m_lattice_numerator = 1,
                                                   .m_driver_ratio = 0.5,
                                                   .m_host_rate = k_rate});
    // The forming call needs its own window (lead 200 behind 300 waiting): its own collection, at
    // half its block's period.
    EXPECT_DOUBLE_EQ(range.after_call(300.0, 64.0), seconds(32.0));
    // A gap of 100 after a block of 64: a later call of the same burst may need it right after this
    // one returns, the smallest block's half period later.
    EXPECT_DOUBLE_EQ(range.after_call(100.0, 64.0), seconds(0.5));
    // A gap of 199 after a block of 400 leaves no room in the period: the next period, which starts
    // as this block has passed.
    EXPECT_DOUBLE_EQ(range.after_call(1.0, 400.0), seconds(400.5));
    // A reading that is a range (an output reference read through inputs coarser than an anchor
    // element) takes the earliest over it. Wholly past the lead: the forming call's own collection;
    // wholly short of it: the rule at its most elements.
    EXPECT_EQ(range.after_call_of_elements(ElementRange{.m_least = 300.0, .m_most = 310.0}, 64.0),
              stamp_of(32.0));
    EXPECT_EQ(range.after_call_of_elements(ElementRange{.m_least = 0.0, .m_most = 1.0}, 400.0),
              stamp_of(400.5));
    // Across the lead the rule falls from the forming call's own collection to a later call's of
    // its period, the smallest block's half period: the earliest; unless the block leaves the
    // period no room, where the later call's comes a period later and the forming call's is it.
    EXPECT_EQ(range.after_call_of_elements(ElementRange{.m_least = 199.0, .m_most = 201.0}, 64.0),
              stamp_of(0.5));
    EXPECT_EQ(range.after_call_of_elements(ElementRange{.m_least = 199.0, .m_most = 201.0}, 512.0),
              stamp_of(256.0));
    // A control count (one value per 64) whose rounding kept its phase across a reset shows 320
    // where 290 wait, at a lead of 310 (the true gap 20: a later call's, at 16 for a block of 32):
    // read either way within 63, the range straddles the lead; read only upwards, it would not,
    // and the forming call's own collection at 127.5 would be late.
    const ChunkDeadline kept_phase(ChunkDeadline::Facts{.m_lead = 310.0,
                                                        .m_smallest_block = 32.0,
                                                        .m_largest_block = 512.0,
                                                        .m_lattice_numerator = 1,
                                                        .m_driver_ratio = 0.5,
                                                        .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(kept_phase.after_call(290.0, 255.0), seconds(16.0));
    EXPECT_EQ(kept_phase.after_call_of_elements(ElementRange::around(320.0, 63.0), 255.0),
              stamp_of(16.0));
    EXPECT_EQ(
        kept_phase.after_call_of_elements(ElementRange{.m_least = 320.0, .m_most = 383.0}, 255.0),
        stamp_of(127.5));
    // A lead of 2000: the needing call ends at least 1999 past a block of 64, so its period starts
    // no earlier than 1999 - 512 past this call's end.
    const ChunkDeadline far(ChunkDeadline::Facts{.m_lead = 2000.0,
                                                 .m_smallest_block = 1.0,
                                                 .m_largest_block = 512.0,
                                                 .m_lattice_numerator = 1,
                                                 .m_driver_ratio = 0.5,
                                                 .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(far.after_call(1.0, 64.0), seconds(64.0 + 1487.0 + 0.5));
    // On a lattice of 64 that start is the next multiple of 64: 1536.
    const ChunkDeadline lattice(ChunkDeadline::Facts{.m_lead = 2000.0,
                                                     .m_smallest_block = 64.0,
                                                     .m_largest_block = 512.0,
                                                     .m_lattice_numerator = 64,
                                                     .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(lattice.after_call(1.0, 64.0), seconds(64.0 + 1536.0));

    // The rule takes the reading as given: on a grid of half elements a ring's whole count of 4
    // reads [3.5, 4.5] and a call's whole 2 the least 1.5 (HardStream, InferenceManager), and the
    // rule adds nothing to either; the block is held to the grid's ends.
    const ChunkDeadline halves(ChunkDeadline::Facts{.m_lead = 10.0,
                                                    .m_smallest_block = 0.5,
                                                    .m_largest_block = 2.0,
                                                    .m_lattice_numerator = 1,
                                                    .m_lattice_denominator = 2,
                                                    .m_driver_ratio = 1.0,
                                                    .m_host_rate = k_rate});
    EXPECT_EQ(halves.after_call_of_elements(ElementRange::exactly(4.0), 2.0),
              as_stamp(halves.after_call(4.0, 2.0)));
    EXPECT_EQ(halves.after_call_of_elements(ElementRange{.m_least = 3.5, .m_most = 4.5}, 1.5),
              as_stamp(halves.after_call(4.5, 1.5)));
    EXPECT_EQ(halves.after_call_of_elements(ElementRange::exactly(4.0), 0.0),
              as_stamp(halves.after_call(4.0, 0.5)));
    EXPECT_EQ(halves.after_call_of_elements(ElementRange::exactly(4.0), 9.0),
              as_stamp(halves.after_call(4.0, 2.0)));
    // Gap 5.5 after a block of 1.5 leaves no room in a period of 2: the next one.
    EXPECT_DOUBLE_EQ(halves.after_call(4.5, 1.5), seconds(1.5 + 3.5 + 0.5));
    EXPECT_EQ(halves.call_share_of_elements(1.5), stamp_of(1.5));
    EXPECT_EQ(halves.call_share_of_elements(0.0), stamp_of(0.5));
    // The fraction can straddle the lead as well: 9 whole elements waiting read [8.5, 9.5], either
    // side of a lead of 9.25. The forming call's own collection at the most is a block of 1.5; a
    // later call of its period may need the window at once, the smallest block of 0.5: the
    // earliest.
    const ChunkDeadline straddled(ChunkDeadline::Facts{.m_lead = 9.25,
                                                       .m_smallest_block = 0.5,
                                                       .m_largest_block = 2.0,
                                                       .m_lattice_numerator = 1,
                                                       .m_lattice_denominator = 2,
                                                       .m_driver_ratio = 1.0,
                                                       .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(straddled.after_call(9.5, 1.5), seconds(1.5));
    EXPECT_EQ(straddled.after_call_of_elements(ElementRange{.m_least = 8.5, .m_most = 9.5}, 1.5),
              stamp_of(0.5));
    // No host rate, no time.
    EXPECT_EQ(ChunkDeadline{}.after_call(4.0, 2.0), 0.0);
    EXPECT_EQ(ChunkDeadline{}.call_share_of_elements(2.0), std::chrono::nanoseconds{0});
    // A stamp holds a year at most: a lead of 2^48 elements at one element a second would pass the
    // range of nanoseconds.
    const ChunkDeadline slow(ChunkDeadline::Facts{.m_lead = 0x1p48,
                                                  .m_smallest_block = 1.0,
                                                  .m_largest_block = 1.0,
                                                  .m_lattice_numerator = 1,
                                                  .m_host_rate = 1.0});
    EXPECT_EQ(slow.after_call_of_elements(ElementRange::exactly(1.0), 1.0),
              std::chrono::nanoseconds(static_cast<int64_t>(365.0 * 24.0 * 3600.0 * 1e9)));
    // A figure that is no number (a NaN ratio, which of() never derives) gives a chunk due at
    // once, never a NaN converted to an integer.
    const ChunkDeadline unknown(ChunkDeadline::Facts{.m_lead = 1.0,
                                                     .m_smallest_block = 4.0,
                                                     .m_largest_block = 4.0,
                                                     .m_lattice_numerator = 4,
                                                     .m_driver_ratio = std::nan(""),
                                                     .m_host_rate = 48000.0});
    EXPECT_TRUE(std::isnan(unknown.after_call(2.0, 4.0)));
    EXPECT_EQ(unknown.after_call_of_elements(ElementRange::exactly(2.0), 4.0),
              std::chrono::nanoseconds{0});
    EXPECT_EQ(unknown.call_share_of_elements(4.0), std::chrono::nanoseconds{0});
}

// of() keeps the lattice as an exact fraction of elements, lattice * hop / G reduced, and leaves
// none where its numerator would pass int64 (a fixed block of 2^23 hops of 2^40 elements): every
// reading then takes its widest range.
TEST(ChunkDeadline, OfKeepsTheLatticeExactOrNone) {
    const auto rule_of = [](int64_t hop, double block_min, double block_max) {
        anira::capi::DerivedSpec spec;
        spec.m_dims = {1, hop};
        spec.m_window_used = hop;
        spec.m_hop = hop;
        spec.m_time_axis = 1;
        anira::capi::Derived derived;
        derived.m_inputs.push_back(spec);
        derived.m_outputs.push_back(spec);
        derived.m_anchor_is_input = true;
        derived.m_anchor_index = 0;
        anira::capi::HardContract hard;
        hard.m_host_block_min = block_min;
        hard.m_host_block_max = block_max;
        hard.m_host_rate = k_rate;
        return ChunkDeadline::of(derived, hard, 1.0);
    };
    const ChunkDeadline::Facts thirds = rule_of(3, 1.0, 2.0).facts();
    EXPECT_EQ(thirds.m_lattice_numerator, 1);
    EXPECT_EQ(thirds.m_lattice_denominator, 1);
    const ChunkDeadline::Facts fixed = rule_of(128, 0.0, 512.0).facts();
    EXPECT_EQ(fixed.m_lattice_numerator, 512);
    EXPECT_EQ(fixed.m_lattice_denominator, 1);
    const ChunkDeadline::Facts halves = rule_of(512, 0.5, 2.0).facts();
    EXPECT_EQ(halves.m_lattice_numerator, 1);
    EXPECT_EQ(halves.m_lattice_denominator, 2);
    const int64_t huge_hop = int64_t{1} << 40;
    const ChunkDeadline huge = rule_of(huge_hop, 0.0, 0x1p63);
    EXPECT_EQ(huge.facts().m_lattice_numerator, 0);
    EXPECT_DOUBLE_EQ(huge.floor_shortfall(1, 1), 1.0) << "no lattice: one element";
}

// How far a position on the lattice may lie from what a floored count of a stream shows: a control
// stream of one value per 64 anchor elements on a lattice of 1, up to 63 elements; on a lattice of
// 512, whose positions are whole values of it, none; the reference stream itself on a lattice of
// half an element, half of one.
TEST(ChunkDeadline, WhatAFlooredCountFallsShort) {
    const ChunkDeadline ones(ChunkDeadline::Facts{.m_lattice_numerator = 1});
    EXPECT_DOUBLE_EQ(ones.floor_shortfall(2, 128), 63.0);
    EXPECT_DOUBLE_EQ(ones.floor_shortfall(128, 128), 0.0);
    EXPECT_DOUBLE_EQ(ones.floor_shortfall(256, 128), 0.0) << "two per anchor element";
    // Three per two anchor elements: a whole position holds a whole or a half element of the
    // stream, up to half of 2/3 of an anchor element short.
    EXPECT_DOUBLE_EQ(ones.floor_shortfall(3, 2), (2.0 / 3.0) * 0.5);
    const ChunkDeadline blocks(ChunkDeadline::Facts{.m_lattice_numerator = 512});
    EXPECT_DOUBLE_EQ(blocks.floor_shortfall(2, 128), 0.0);
    const ChunkDeadline halves(
        ChunkDeadline::Facts{.m_lattice_numerator = 1, .m_lattice_denominator = 2});
    EXPECT_DOUBLE_EQ(halves.floor_shortfall(1, 1), 0.5);
    EXPECT_DOUBLE_EQ(halves.floor_shortfall(2, 1), 0.0) << "two per element: half a one is one";
    // A lattice of 2^62 / 3 elements: the product passes int64, and the shortfall is one element
    // of the stream, as with no lattice.
    const ChunkDeadline huge(
        ChunkDeadline::Facts{.m_lattice_numerator = int64_t{1} << 62, .m_lattice_denominator = 3});
    EXPECT_DOUBLE_EQ(huge.floor_shortfall(4, 2), 0.5);
    EXPECT_DOUBLE_EQ(ChunkDeadline{}.floor_shortfall(2, 128), 64.0);
    // A denominator past what a double's reciprocal gives back exactly: the lattice is an exact
    // fraction, so the shortfall is too.
    // (100000010 comes back from 1 / (1 - (1 - 1/d)) as 100000009.)
    const ChunkDeadline fine(
        ChunkDeadline::Facts{.m_lattice_numerator = 1, .m_lattice_denominator = 100000010});
    EXPECT_DOUBLE_EQ(fine.floor_shortfall(1, 1), 1.0 - (1.0 / 100000010.0));
    EXPECT_DOUBLE_EQ(fine.floor_shortfall(100000010, 1), 0.0) << "q r whole";
    // The denominator's product past int64: one element of the stream.
    const ChunkDeadline deep(
        ChunkDeadline::Facts{.m_lattice_numerator = 1, .m_lattice_denominator = int64_t{1} << 62});
    EXPECT_DOUBLE_EQ(deep.floor_shortfall(1, 4), 4.0);
    // A reading within a shortfall: either way of the count, widened by the rounding of the
    // conversion; one figure where there is none.
    const ElementRange around = ElementRange::around(256.0, 63.0);
    EXPECT_LT(around.m_least, 193.0);
    EXPECT_GT(around.m_least, 193.0 - 1e-6);
    EXPECT_GT(around.m_most, 319.0);
    EXPECT_LT(around.m_most, 319.0 + 1e-6);
    EXPECT_DOUBLE_EQ(ElementRange::around(256.0, 0.0).m_least, 256.0);
    EXPECT_DOUBLE_EQ(ElementRange::around(256.0, 0.0).m_most, 256.0);
}

namespace {

// A gate engine whose descriptor carries `flags` (set before its engine object is created).
struct FlaggedGateEngine : anira_test::GateEngine {
    explicit FlaggedGateEngine(uint32_t flags) { m_flags = flags; }
};

// A handler over `model` (by default the mono pass-through of `hop`) behind a gate whose engine
// declares `engine_flags` (the gate declared first, so that it outlives the handler).
struct Rig {
    Rig(uint32_t threads, int64_t hop) : Rig(threads, anira_test::mono_stream_model(hop, 2)) {}
    Rig(uint32_t threads, anira::ModelConfig model, uint32_t engine_flags = 0)
        : m_context(threads)
        , m_model(std::move(model))
        , m_engine(engine_flags)
        , m_pass_overs(m_engine)
        , m_handler(m_context,
                    m_model,
                    std::span<const anira_backend_id>{},
                    std::span<const anira_processor_desc>{},
                    m_engine.engine()) {}

    anira_test::Context m_context;
    anira::ModelConfig m_model;
    FlaggedGateEngine m_engine;
    /// A chunk passed over while the gate is closed stays in flight, as one that runs would: the
    /// stamps the tests read do not depend on when a thread took it (#338).
    anira_test::PassOversAtTheGate m_pass_overs;
    anira_test::Handler m_handler;
};

// The deadlines of the chunks of the session's current generation still in flight, in the order
// they formed (the k-th formed carries the time stamp k), `count` of them; -1 ns where none is.
std::vector<std::chrono::nanoseconds> stamps_in_flight(const anira::SessionElement& session,
                                                       size_t count) {
    std::vector<std::chrono::nanoseconds> stamped(count, std::chrono::nanoseconds{-1});
    const uint64_t generation = session.m_generation.load();
    for (const auto& chunk : session.m_struct_pool) {
        if (chunk->m_free.load() || chunk->m_dispatch_generation != generation ||
            chunk->m_time_stamp >= count) {
            continue;
        }
        stamped[chunk->m_time_stamp] = chunk->m_deadline_after_call;
    }
    return stamped;
}

// One call of `block` samples through the handler's process entry (input and output slot 0).
void process_block(anira_handler* handler, std::vector<float>& buffer, int64_t block) {
    const std::array<float*, 1> channels{buffer.data()};
    const anira_tensor io = anira_test::planar_f32(channels.data(), 1, static_cast<size_t>(block));
    size_t delivered = 0;
    static_cast<void>(anira_handler_process(handler, &io, 0, &io, 0, &delivered));
}

// One pop of `block` samples from output slot 0.
void pop_block(anira_handler* handler, std::vector<float>& buffer, int64_t block) {
    const std::array<float*, 1> channels{buffer.data()};
    const anira_tensor out = anira_test::planar_f32(channels.data(), 1, static_cast<size_t>(block));
    size_t delivered = 0;
    static_cast<void>(anira_handler_pop_data(handler, &out, 0, &delivered));
}

// A mono Streamed tensor whose Time axis is dynamic, with the flexible window [low, high].
anira::TensorSpec flexible_tensor(const char* name, int64_t low, int64_t high) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    spec.window(low, high, 0);
    return spec;
}

// The contract of a rig: blocks of `block_min` to `block_max` at 48 kHz, an explicit budget of 1
// ms, no warm-up.
anira::ContractHandle contract_of(double block_min,
                                  double block_max,
                                  double quantum = 0.0,
                                  double driver_ratio = 0.0,
                                  anira_execution execution = ANIRA_EXECUTION_WORKER) {
    anira::Hard hard{.host_block_min = block_min,
                     .host_block_max = block_max,
                     .host_block_quantum = quantum,
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(1)};
    hard.warmup = ANIRA_WARMUP_NONE;
    hard.execution = execution;
    hard.driver_ratio = driver_ratio;
    return anira::ContractHandle(hard);
}

// A generator's contract: pops of 1 to 2048 samples of its output, a miss filled with zeros
// (BYPASS needs an anchored input).
anira::ContractHandle generator_contract() {
    anira::ContractHandle contract = contract_of(1, 2048);
    contract.hard_on_miss(ANIRA_MISS_ZEROS);
    return contract;
}

}  // namespace

// What a prepared session derives: the lead from the zeros its ring is primed with (the latency
// the handler reports, plus one sample), the grid's ends and lattice in anchor elements, the
// resolved driver ratio and the host rate.
TEST(ChunkDeadline, ThePreparedSessionDerivesItsFactsFromItsLatencyAndGrid) {
    struct Case {
        double m_min;
        double m_max;
        double m_quantum;
        double m_ratio;
        int64_t m_numerator;
        int64_t m_denominator = 1;
    };
    for (const Case& c :
         {Case{.m_min = 512, .m_max = 512, .m_numerator = 512},
          Case{.m_min = 100, .m_max = 512, .m_numerator = 1},
          Case{.m_min = 64, .m_max = 512, .m_quantum = 64, .m_numerator = 64},
          Case{.m_min = 96, .m_max = 512, .m_quantum = 64, .m_numerator = 32},
          Case{.m_min = 0.5, .m_max = 2, .m_ratio = 0.25, .m_numerator = 1, .m_denominator = 2}}) {
        Rig rig(2, 512);
        ASSERT_EQ(rig.m_handler.prepare(contract_of(c.m_min, c.m_max, c.m_quantum, c.m_ratio)),
                  ANIRA_OK)
            << rig.m_handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(rig.m_handler.m_handler);
        ASSERT_NE(session, nullptr);
        const ChunkDeadline::Facts& facts = session->hard_stream().m_deadline_rule.facts();
        const auto latency =
            static_cast<double>(anira_handler_get_latency(rig.m_handler.m_handler, 0));
        EXPECT_DOUBLE_EQ(facts.m_lead, latency + 1.0) << c.m_min << " to " << c.m_max;
        EXPECT_DOUBLE_EQ(facts.m_smallest_block, c.m_min);
        EXPECT_DOUBLE_EQ(facts.m_largest_block, c.m_max);
        EXPECT_EQ(facts.m_lattice_numerator, c.m_numerator) << c.m_min << " to " << c.m_max;
        EXPECT_EQ(facts.m_lattice_denominator, c.m_denominator) << c.m_min << " to " << c.m_max;
        EXPECT_DOUBLE_EQ(facts.m_driver_ratio, c.m_ratio);
        EXPECT_DOUBLE_EQ(facts.m_host_rate, k_rate);
    }
}

// The stamp of every chunk a worker call forms: the rule at the elements waiting as the chunk forms
// (its window's first among them) and the call's block, the stream tracked by the test beside it.
// The gate holds every inference, so every chunk the calls form stays in flight, stamped in the
// order the calls formed them.
TEST(ChunkDeadline, EveryChunkOfAWorkerCallCarriesItsDeadline) {
    constexpr int64_t k_hop = 128;
    Rig rig(1, k_hop);
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    // A latency above everything the calls below push: they deliver its zeros and miss no block,
    // so every chunk stays in flight (a missed block's chunk would be passed over, #338).
    ASSERT_EQ(rig.m_handler.prepare(contract_of(1, 512).hard_latency("out", 2048)), ANIRA_OK)
        << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
    rig.m_engine.m_open.store(false);

    // The windows the test expects, in the order the calls form them.
    std::vector<std::chrono::nanoseconds> expected;
    std::vector<float> buffer(512, 0.0F);
    int64_t waiting = 0;
    const size_t pool = session->m_struct_pool.size();
    for (const int64_t block : {100, 300, 7, 512, 1, 250, 64, 200}) {
        if (expected.size() + static_cast<size_t>((waiting + block) / k_hop) > pool) { break; }
        process_block(handler, buffer, block);
        waiting += block;
        for (; waiting >= k_hop; waiting -= k_hop) {
            expected.push_back(
                rule.after_call_of_elements(ElementRange::exactly(static_cast<double>(waiting)),
                                            static_cast<double>(block)));
        }
    }
    ASSERT_GE(expected.size(), 6U);
    // Every chunk formed is in flight; the k-th formed carries the time stamp k.
    EXPECT_EQ(stamps_in_flight(*session, expected.size()), expected);
    // The stamps follow the calls' blocks and the elements waiting: no two calls' alike.
    const std::set<std::chrono::nanoseconds> distinct(expected.begin(), expected.end());
    EXPECT_GE(distinct.size(), 3U);
}

// A hybrid call's offered chunks carry the call's own deadline, its block's share of the driver
// ratio (D15); an inline call's chunks carry none, since the call runs them itself, and nothing is
// read for them.
TEST(ChunkDeadline, AHybridCallsChunksCarryItsShareAndAnInlineCallsNone) {
    for (const anira_execution execution : {ANIRA_EXECUTION_HYBRID, ANIRA_EXECUTION_INLINE}) {
        Rig rig(2, 128);
        const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
        ASSERT_EQ(rig.m_handler.prepare(contract_of(512, 512, 0.0, 0.5, execution)), ANIRA_OK)
            << rig.m_handler.m_err.message;
        anira_handler* handler = rig.m_handler.m_handler;
        ASSERT_EQ(anira_handler_get_execution(handler), execution);
        const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
        ASSERT_NE(session, nullptr);
        std::vector<float> buffer(512, 0.0F);
        for (int call = 0; call < 4; ++call) {
            const std::array<float*, 1> channels{buffer.data()};
            const anira_tensor io = anira_test::planar_f32(channels.data(), 1, 512);
            size_t delivered = 0;
            static_cast<void>(anira_handler_process(handler, &io, 0, &io, 0, &delivered));
        }
        // Every struct a call formed a chunk in carries the call's share; one never used keeps 0.
        std::set<int64_t> stamps;
        for (const auto& chunk : session->m_struct_pool) {
            stamps.insert(chunk->m_deadline_after_call.count());
        }
        stamps.erase(0);
        if (execution == ANIRA_EXECUTION_HYBRID) {
            EXPECT_EQ(stamps, std::set<int64_t>{stamp_of(0.5 * 512.0).count()});
        } else {
            EXPECT_TRUE(stamps.empty()) << "an inline chunk carries none";
        }
    }
}

// A generator's chunks are formed from the demand its pops make: each carries the rule at the
// demand no chunk covered yet as it forms (its window's first sample among it) and the pop's
// request, the call's block of the anchor, the output.
TEST(ChunkDeadline, AGeneratorsChunksCarryTheirDeadlineFromTheDemand) {
    constexpr int64_t k_hop = 2048;
    Rig rig(1, anira_test::generator_model());
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    ASSERT_EQ(rig.m_handler.prepare(generator_contract()), ANIRA_OK) << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
    rig.m_engine.m_open.store(false);

    std::vector<std::chrono::nanoseconds> expected;
    std::vector<float> buffer(2048, 0.0F);
    int64_t demand = 0;
    const size_t pool = session->m_struct_pool.size();
    for (const int64_t request : {500, 1700, 100, 2048, 900, 1500, 2048}) {
        if (expected.size() + static_cast<size_t>((demand + request) / k_hop) > pool) { break; }
        pop_block(handler, buffer, request);
        demand += request;
        for (; demand >= k_hop; demand -= k_hop) {
            expected.push_back(
                rule.after_call_of_elements(ElementRange::exactly(static_cast<double>(demand)),
                                            static_cast<double>(request)));
        }
    }
    ASSERT_GE(expected.size(), 3U);
    EXPECT_EQ(stamps_in_flight(*session, expected.size()), expected);
}

// A sink (no Streamed output, no ring to pop) takes its latency in anchor elements plus one, the
// figure its slots are sized for: its pass-through twin under the same contract reports that
// latency rounded down to whole samples, so the sink's lead lies within one sample above the
// twin's.
TEST(ChunkDeadline, ASinksLeadIsItsLatencyInElementsPlusOne) {
    const auto sink = [] {
        anira::ModelConfig model = anira_test::custom_model(2);
        model.input(anira_test::stream_tensor("in", 1, 512, 512));
        model.output(anira_test::static_tensor("level", {1, 4}));
        return model;
    };
    for (const double block_min : {512.0, 1.0}) {
        Rig sink_rig(2, sink());
        Rig stream_rig(2, 512);
        ASSERT_EQ(sink_rig.m_handler.prepare(contract_of(block_min, 512)), ANIRA_OK)
            << sink_rig.m_handler.m_err.message;
        ASSERT_EQ(stream_rig.m_handler.prepare(contract_of(block_min, 512)), ANIRA_OK)
            << stream_rig.m_handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> sink_session =
            anira_test::session_of(sink_rig.m_handler.m_handler);
        const std::shared_ptr<anira::SessionElement> stream_session =
            anira_test::session_of(stream_rig.m_handler.m_handler);
        ASSERT_NE(sink_session, nullptr);
        ASSERT_NE(stream_session, nullptr);
        const double sink_lead = sink_session->hard_stream().m_deadline_rule.facts().m_lead;
        const double stream_lead = stream_session->hard_stream().m_deadline_rule.facts().m_lead;
        EXPECT_GE(sink_lead, stream_lead) << "blocks from " << block_min;
        EXPECT_LT(sink_lead, stream_lead + 1.0) << "blocks from " << block_min;
        EXPECT_GT(sink_lead, 1.0) << "a latency of more than nothing";
    }
}

// The lead is the least over the Streamed outputs, each output's primed zeros plus one sample over
// its samples per anchor element: an output at half the anchor's rate counts its samples twice. The
// synchronised latencies leave the full-rate output deciding; a declared latency that holds it
// longer leaves the half-rate one.
TEST(ChunkDeadline, TheLeadIsTheLeastOverTheStreamedOutputs) {
    const auto model = [] {
        anira::ModelConfig two_rates = anira_test::custom_model(2);
        two_rates.input(anira_test::stream_tensor("in", 1, 512, 512));
        two_rates.output(anira_test::stream_tensor("full", 1, 512, 512));
        two_rates.output(anira_test::stream_tensor("half", 1, 256, 256));
        return two_rates;
    };
    for (const bool declared : {false, true}) {
        Rig rig(2, model());
        anira::ContractHandle contract = contract_of(1, 512);
        if (declared) { contract.hard_latency("full", 8192); }
        ASSERT_EQ(rig.m_handler.prepare(contract), ANIRA_OK) << rig.m_handler.m_err.message;
        anira_handler* handler = rig.m_handler.m_handler;
        const auto full = static_cast<double>(anira_handler_get_latency(handler, 0));
        const auto half = static_cast<double>(anira_handler_get_latency(handler, 1));
        const double expected = std::min(full + 1.0, (half + 1.0) * 2.0);
        const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
        ASSERT_NE(session, nullptr);
        EXPECT_DOUBLE_EQ(session->hard_stream().m_deadline_rule.facts().m_lead, expected)
            << (declared ? "declared" : "computed") << ": full " << full << ", half " << half;
        if (declared) {
            EXPECT_DOUBLE_EQ(expected, (half + 1.0) * 2.0) << "the half-rate output decides";
        } else {
            EXPECT_DOUBLE_EQ(expected, full + 1.0) << "the full-rate output decides";
        }
    }
}

// The rule reads the reference stream alone: a second input the host feeds at its own rate (a
// control slot of one value per 64 samples of the anchor, its count floored on each call) holds
// fewer anchor elements than the reference on some calls and catches up on others, and moves no
// chunk's deadline. Each carries the rule at the reference's waiting elements and the call's
// reference block, which the test tracks beside it; the slot's own count would place several
// chunks elsewhere.
TEST(ChunkDeadline, ASlotFedAtItsOwnRateMovesNoDeadline) {
    constexpr int64_t k_hop = 128;
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("audio", 1, k_hop, k_hop));
    model.input(anira_test::stream_tensor("control", 1, 2, 2));
    model.output(anira_test::stream_tensor("out", 1, k_hop, k_hop));
    Rig rig(1, std::move(model));
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    // A latency above everything the calls below push: they deliver its zeros and miss no block,
    // so every chunk stays in flight (a missed block's chunk would be passed over, #338).
    ASSERT_EQ(rig.m_handler.prepare(contract_of(1, 512).hard_latency("out", 2048)), ANIRA_OK)
        << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
    rig.m_engine.m_open.store(false);

    std::vector<std::chrono::nanoseconds> expected;
    size_t placed_elsewhere = 0;
    std::vector<float> audio(512, 0.0F);
    std::vector<float> control(16, 0.0F);
    std::vector<float> out(512, 0.0F);
    int64_t pushed = 0;
    int64_t waiting = 0;
    int64_t control_waiting = 0;
    const size_t pool = session->m_struct_pool.size();
    for (const int64_t block : {100, 300, 7, 450, 1, 250, 100, 200}) {
        if (expected.size() + static_cast<size_t>((waiting + block) / k_hop) > pool) { break; }
        const int64_t controls = ((pushed + block) / 64) - (pushed / 64);
        const std::array<float*, 1> audio_channels{audio.data()};
        const std::array<float*, 1> control_channels{control.data()};
        const std::array<float*, 1> out_channels{out.data()};
        const std::array<anira_tensor, 2> inputs{
            anira_test::planar_f32(audio_channels.data(), 1, static_cast<size_t>(block)),
            anira_test::planar_f32(control_channels.data(), 1, static_cast<size_t>(controls))};
        const anira_tensor output =
            anira_test::planar_f32(out_channels.data(), 1, static_cast<size_t>(block));
        std::array<size_t, 1> delivered{};
        static_cast<void>(
            anira_handler_process_multi(handler, inputs.data(), 2, &output, 1, delivered.data()));
        pushed += block;
        waiting += block;
        control_waiting += controls;
        for (; waiting >= k_hop; waiting -= k_hop, control_waiting -= 2) {
            const std::chrono::nanoseconds due =
                rule.after_call_of_elements(ElementRange::exactly(static_cast<double>(waiting)),
                                            static_cast<double>(block));
            expected.push_back(due);
            // Where the slot holds fewer anchor elements than the reference (64 per value).
            const std::chrono::nanoseconds by_slot = rule.after_call_of_elements(
                ElementRange::exactly(static_cast<double>(control_waiting * 64)),
                static_cast<double>(controls * 64));
            if (by_slot != due) { ++placed_elsewhere; }
        }
    }
    ASSERT_GE(expected.size(), 6U);
    EXPECT_GT(placed_elsewhere, 0U) << "the slot's own count would move some deadline";
    EXPECT_EQ(stamps_in_flight(*session, expected.size()), expected);
}

// Where the calls vary in length (D22) each window is placed by the elements waiting as it forms:
// a flexible window of 64 to 256 runs each call's largest legal windows, and every chunk carries
// the rule at its own waiting elements and its call's block.
TEST(ChunkDeadline, EveryWindowOfAFlexibleSessionIsPlacedByItsOwnWaitingElements) {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(flexible_tensor("in", 64, 256));
    model.output(flexible_tensor("out", 64, 256));
    Rig rig(1, std::move(model), ANIRA_ENGINE_FLAG_DYNAMIC_TIME);
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    // A latency above everything the calls below push: they deliver its zeros and miss no block,
    // so every chunk stays in flight (a missed block's chunk would be passed over, #338).
    ASSERT_EQ(rig.m_handler.prepare(contract_of(1, 512).hard_latency("out", 2048)), ANIRA_OK)
        << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
    rig.m_engine.m_open.store(false);

    std::vector<std::chrono::nanoseconds> expected;
    std::set<int64_t> windows;
    std::vector<float> buffer(512, 0.0F);
    int64_t waiting = 0;
    const size_t pool = session->m_struct_pool.size();
    for (const int64_t block : {100, 300, 7, 512, 1, 250, 64, 200, 31}) {
        // The windows this call forms: the largest legal one at a time, while 64 wait.
        std::vector<std::chrono::nanoseconds> formed;
        int64_t left = waiting + block;
        for (; left >= 64; left -= std::min<int64_t>(left, 256)) {
            formed.push_back(
                rule.after_call_of_elements(ElementRange::exactly(static_cast<double>(left)),
                                            static_cast<double>(block)));
            windows.insert(std::min<int64_t>(left, 256));
        }
        if (expected.size() + formed.size() > pool) { break; }
        process_block(handler, buffer, block);
        expected.insert(expected.end(), formed.begin(), formed.end());
        waiting = left;
    }
    ASSERT_GE(expected.size(), 4U);
    EXPECT_GE(windows.size(), 3U) << "windows of several extents";
    EXPECT_EQ(stamps_in_flight(*session, expected.size()), expected);
}

// A call whose submission is skipped (the plan table's reader slot held: nothing is stamped, and
// what it brought stays waiting) changes nothing of the next call's block: the next call's chunk
// carries the rule at its own request, not at both calls' together.
TEST(ChunkDeadline, ACallThatSkipsItsSubmissionLeavesTheNextCallItsOwnBlock) {
    Rig rig(1, anira_test::generator_model());
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    ASSERT_EQ(rig.m_handler.prepare(generator_contract()), ANIRA_OK) << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    rig.m_engine.m_open.store(false);
    std::vector<float> buffer(2048, 0.0F);
    {
        // The manager's own pop without a lease of its caller's, while the test holds the reader
        // slot: the request joins the demand, and nothing is submitted.
        const std::optional<anira::SessionElement::PlanLease> lease = session->claim_plans();
        ASSERT_TRUE(lease.has_value());
        const std::array<float*, 1> channels{buffer.data()};
        const anira_tensor out = anira_test::planar_f32(channels.data(), 1, 1500);
        static_cast<void>(handler->m_manager->pop_data(&out));
    }
    const ElementRange waiting = session->hard_stream().waiting_anchor_elements();
    EXPECT_DOUBLE_EQ(waiting.m_least, 1500.0) << "the skipped call's demand waits";
    EXPECT_DOUBLE_EQ(waiting.m_most, 1500.0);
    pop_block(handler, buffer, 1000);
    const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
    const std::chrono::nanoseconds expected =
        rule.after_call_of_elements(ElementRange::exactly(2500.0), 1000.0);
    ASSERT_NE(expected, rule.after_call_of_elements(ElementRange::exactly(2500.0), 2500.0))
        << "the test tells them apart";
    EXPECT_EQ(stamps_in_flight(*session, 1), std::vector<std::chrono::nanoseconds>{expected});
}

// An input-driven session whose reference is an output (anchor "out", hop 128) has no ring of its
// own: it reads its position through its inputs. A control input of hop 2 carries one value per 64
// anchor elements, and the host passes the count its position has passed (floored), so the ring
// shows up to 63 elements fewer than wait on a lattice of 1. Every chunk is stamped no later than
// the rule at its true position and block, by process and by a push and a pop, through calls of
// 255 and 512 among others (where reading the ring as it stands is late); exactly the rule at it
// where an input moves with the anchor (audio, hop 128) and where the lattice's positions are
// whole values of the control (a fixed block of 512). A host whose control count keeps its phase
// (40 of 64 passed before the stream, as across a reset) is read no later either.
TEST(ChunkDeadline, AnOutputReferenceIsNeverLaterThanItsTruePosition) {
    constexpr int64_t k_hop = 128;
    constexpr int64_t k_per_control = 64;
    struct Case {
        bool m_with_audio;
        bool m_fixed;
        int64_t m_phase = 0;  ///< what the host's control count had passed before the stream
    };
    for (const Case shape : {Case{.m_with_audio = false, .m_fixed = false},
                             Case{.m_with_audio = true, .m_fixed = false},
                             Case{.m_with_audio = false, .m_fixed = true},
                             Case{.m_with_audio = false, .m_fixed = false, .m_phase = 40}}) {
        const bool with_audio = shape.m_with_audio;
        const bool exact_reading = shape.m_with_audio || shape.m_fixed;
        for (const bool pushes : {false, true}) {
            SCOPED_TRACE(std::string(with_audio ? "audio and control" : "control only") +
                         (shape.m_fixed ? ", fixed 512" : ", 32 to 512") +
                         (shape.m_phase != 0 ? ", the control's phase kept at 40" : "") +
                         (pushes ? ", push and pop" : ", process"));
            anira::ModelConfig model = anira_test::custom_model(2);
            if (with_audio) { model.input(anira_test::stream_tensor("audio", 1, k_hop, k_hop)); }
            model.input(anira_test::stream_tensor("control", 1, 2, 2));
            model.output(anira_test::stream_tensor("out", 1, k_hop, k_hop));
            model.anchor("out");
            Rig rig(1, std::move(model));
            const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
            anira::ContractHandle contract = contract_of(shape.m_fixed ? 512 : 32, 512, 0.0, 0.5);
            contract.hard_on_miss(ANIRA_MISS_ZEROS);
            ASSERT_EQ(rig.m_handler.prepare(contract), ANIRA_OK) << rig.m_handler.m_err.message;
            anira_handler* handler = rig.m_handler.m_handler;
            const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
            ASSERT_NE(session, nullptr);
            ASSERT_FALSE(session->reference_is_input());
            const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
            rig.m_engine.m_open.store(false);

            // Per chunk: the rule at its true position and block, and at the ring as it stands.
            std::vector<std::chrono::nanoseconds> exact;
            size_t ring_late = 0;
            size_t one_sided_late = 0;
            std::vector<float> audio(512, 0.0F);
            std::vector<float> control(16, 0.0F);
            std::vector<float> out(512, 0.0F);
            int64_t position = 0;  // the anchor elements the host has passed
            int64_t covered = 0;   // the anchor elements the windows formed so far cover
            int64_t control_waiting = 0;
            const size_t pool = session->m_struct_pool.size();
            const std::vector<int64_t> blocks =
                shape.m_fixed ? std::vector<int64_t>(8, 512)
                              : std::vector<int64_t>{255, 512, 100, 100, 37, 512, 64, 300};
            for (const int64_t block : blocks) {
                const int64_t phase = shape.m_phase;
                const int64_t controls = ((position + block + phase) / k_per_control) -
                                         ((position + phase) / k_per_control);
                std::vector<std::chrono::nanoseconds> formed;
                int64_t control_left = control_waiting + controls;
                int64_t start = covered;
                const int64_t end = position + block;
                while (control_left >= 2 && (!with_audio || end - start >= k_hop)) {
                    const auto due = rule.after_call_of_elements(
                        ElementRange::exactly(static_cast<double>(end - start)),
                        static_cast<double>(block));
                    formed.push_back(due);
                    const auto by_ring = rule.after_call_of_elements(
                        ElementRange::exactly(static_cast<double>(control_left * k_per_control)),
                        static_cast<double>(block));
                    if (by_ring > due) { ++ring_late; }
                    // What a push's carried count read one-sided, x, would stamp beside the ring
                    // read as the session reads it.
                    const auto held = static_cast<double>(control_left * k_per_control);
                    const double carried = pushes ? static_cast<double>(controls * k_per_control)
                                                  : static_cast<double>(block);
                    const auto one_sided = rule.after_call_of_elements(
                        ElementRange::around(held, rule.floor_shortfall(2, k_hop)),
                        carried);
                    if (one_sided > due) { ++one_sided_late; }
                    control_left -= 2;
                    start += k_hop;
                }
                if (exact.size() + formed.size() > pool) { break; }
                const std::array<float*, 1> audio_channels{audio.data()};
                const std::array<float*, 1> control_channels{control.data()};
                const std::array<float*, 1> out_channels{out.data()};
                std::vector<anira_tensor> inputs;
                if (with_audio) {
                    inputs.push_back(anira_test::planar_f32(audio_channels.data(),
                                                            1,
                                                            static_cast<size_t>(block)));
                }
                inputs.push_back(anira_test::planar_f32(control_channels.data(),
                                                        1,
                                                        static_cast<size_t>(controls)));
                const anira_tensor output =
                    anira_test::planar_f32(out_channels.data(), 1, static_cast<size_t>(block));
                const auto num_inputs = static_cast<uint32_t>(inputs.size());
                std::array<size_t, 1> delivered{};
                if (pushes) {
                    static_cast<void>(
                        anira_handler_push_data_multi(handler, inputs.data(), num_inputs));
                    static_cast<void>(
                        anira_handler_pop_data_multi(handler, &output, 1, delivered.data()));
                } else {
                    static_cast<void>(anira_handler_process_multi(handler,
                                                                  inputs.data(),
                                                                  num_inputs,
                                                                  &output,
                                                                  1,
                                                                  delivered.data()));
                }
                position = end;
                covered = start;
                control_waiting = control_left;
                exact.insert(exact.end(), formed.begin(), formed.end());
            }
            ASSERT_GE(exact.size(), 4U);
            const std::vector<std::chrono::nanoseconds> stamped =
                stamps_in_flight(*session, exact.size());
            for (size_t chunk = 0; chunk < exact.size(); ++chunk) {
                EXPECT_GE(stamped[chunk], std::chrono::nanoseconds{0}) << "chunk " << chunk;
                if (exact_reading) {
                    EXPECT_EQ(stamped[chunk], exact[chunk]) << "chunk " << chunk;
                } else {
                    EXPECT_LE(stamped[chunk], exact[chunk]) << "chunk " << chunk;
                }
            }
            // A floored count shows less than the position, so the ring as it stands reads it late;
            // a count whose phase runs ahead shows more.
            if (!exact_reading && shape.m_phase == 0) {
                EXPECT_GT(ring_late, 0U) << "the ring as it stands would stamp some chunk late";
            }
            // The kept phase is what a one-sided reading misses: a push's would stamp some chunk
            // late (the ring's side by hand: TheThreeCasesByHand).
            if (shape.m_phase != 0 && pushes) {
                EXPECT_GT(one_sided_late, 0U) << "a one-sided reading would stamp some chunk late";
            }
        }
    }
}

// On a grid of half elements (blocks of 0.5 to 8 on a lattice of 0.5) the host moves the floor of
// its position on every stream, so a ring's whole count shows a position within half an element
// either way and a call's whole count a block at least half an element smaller. Every chunk is
// stamped no later than the rule at its true position and block, and exactly the earliest over that
// reading, counted once: for an input reference and for an output reference read through an input
// at its rate.
TEST(ChunkDeadline, AFractionalGridReadsHalfAnElementEitherWayOnce) {
    constexpr int64_t k_hop = 4;
    for (const bool output_reference : {false, true}) {
        SCOPED_TRACE(output_reference ? "output reference" : "input reference");
        anira::ModelConfig model = anira_test::custom_model(2);
        model.input(anira_test::stream_tensor("in", 1, k_hop, k_hop));
        model.output(anira_test::stream_tensor("out", 1, k_hop, k_hop));
        if (output_reference) { model.anchor("out"); }
        Rig rig(1, std::move(model));
        const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
        anira::ContractHandle contract = contract_of(0.5, 8.0, 0.5, 0.5);
        contract.hard_on_miss(ANIRA_MISS_ZEROS);
        ASSERT_EQ(rig.m_handler.prepare(contract), ANIRA_OK) << rig.m_handler.m_err.message;
        anira_handler* handler = rig.m_handler.m_handler;
        const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
        ASSERT_NE(session, nullptr);
        ASSERT_EQ(session->reference_is_input(), !output_reference);
        const ChunkDeadline& rule = session->hard_stream().m_deadline_rule;
        ASSERT_EQ(rule.facts().m_lattice_denominator, 2);
        rig.m_engine.m_open.store(false);

        std::vector<std::chrono::nanoseconds> read;
        std::vector<std::chrono::nanoseconds> truth;
        std::vector<float> buffer(16, 0.0F);
        double position = 0.0;  // the host's position, in elements of the anchor
        int64_t covered = 0;    // the elements the windows formed so far cover
        int64_t held = 0;       // the input ring's count
        const size_t pool = session->m_struct_pool.size();
        for (const double block : {2.5, 1.5, 4.0, 0.5, 3.5, 6.0, 1.0, 2.5, 7.5, 3.0}) {
            const double end = position + block;
            const auto count =
                static_cast<int64_t>(std::floor(end)) - static_cast<int64_t>(std::floor(position));
            const double least_block =
                ElementRange::around(static_cast<double>(count), 0.5).m_least;
            std::vector<std::chrono::nanoseconds> formed_read;
            std::vector<std::chrono::nanoseconds> formed_truth;
            int64_t left = held + count;
            int64_t start = covered;
            for (; left >= k_hop; left -= k_hop, start += k_hop) {
                formed_read.push_back(rule.after_call_of_elements(
                    ElementRange::around(static_cast<double>(left), 0.5),
                    least_block));
                formed_truth.push_back(rule.after_call_of_elements(
                    ElementRange::exactly(end - static_cast<double>(start)),
                    block));
            }
            if (read.size() + formed_read.size() > pool) { break; }
            process_block(handler, buffer, count);
            position = end;
            covered = start;
            held = left;
            read.insert(read.end(), formed_read.begin(), formed_read.end());
            truth.insert(truth.end(), formed_truth.begin(), formed_truth.end());
        }
        ASSERT_GE(read.size(), 4U);
        const std::vector<std::chrono::nanoseconds> stamped =
            stamps_in_flight(*session, read.size());
        EXPECT_EQ(stamped, read);
        for (size_t chunk = 0; chunk < truth.size(); ++chunk) {
            EXPECT_LE(stamped[chunk], truth[chunk]) << "chunk " << chunk;
        }
    }
}

// The inputs of an output reference agree in the latency's model (every one at the call's
// position): their ranges meet, and an input at the anchor's rate pins the reading. Where they do
// not meet, the host has fed one ahead of the others, and the reading is every position any of them
// allows. A count of the control (one value per 64 anchor elements on a lattice of 1) shows the
// position within 63 elements either way.
TEST(ChunkDeadline, TheInputsOfAnOutputReferenceMeetOrSpanTheirRanges) {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("audio", 1, 128, 128));
    model.input(anira_test::stream_tensor("control", 1, 2, 2));
    model.output(anira_test::stream_tensor("out", 1, 128, 128));
    model.anchor("out");
    Rig rig(1, std::move(model));
    anira::ContractHandle contract = contract_of(32, 512);
    contract.hard_on_miss(ANIRA_MISS_ZEROS);
    ASSERT_EQ(rig.m_handler.prepare(contract), ANIRA_OK) << rig.m_handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(rig.m_handler.m_handler);
    ASSERT_NE(session, nullptr);
    const anira::HardStream& stream = session->hard_stream();
    const auto read = [&stream](size_t audio, size_t controls) {
        return stream.inputs_anchor_range(
            [audio, controls](size_t slot) { return slot == 0 ? audio : controls; });
    };
    constexpr double k_rounding = 1e-6;
    // The audio pins the control's range, within it or at its edge.
    for (const size_t audio : {size_t{300}, size_t{256}, size_t{194}}) {
        const ElementRange met = read(audio, 4);
        EXPECT_DOUBLE_EQ(met.m_least, static_cast<double>(audio));
        EXPECT_DOUBLE_EQ(met.m_most, static_cast<double>(audio));
    }
    // The control alone of the two shows a position within 63 of 4 values' 256.
    const ElementRange control = stream.input_anchor_range(1, 4.0).value_or(ElementRange{});
    EXPECT_NEAR(control.m_least, 193.0, k_rounding);
    EXPECT_NEAR(control.m_most, 319.0, k_rounding);
    // The audio fed ahead of the control: the ranges do not meet, and the reading spans both.
    const ElementRange spanned = read(300, 1);
    EXPECT_NEAR(spanned.m_least, 1.0, k_rounding);
    EXPECT_DOUBLE_EQ(spanned.m_most, 300.0);
}

// A warm-up pass's chunk is collected by no call: it is due at once, whatever deadline its struct
// carried from the stream before.
TEST(ChunkDeadline, AWarmUpChunkIsDueAtOnce) {
    Rig rig(2, 512);
    const anira_test::DestroyFirst guard(rig.m_handler, &rig.m_engine);
    ASSERT_EQ(rig.m_handler.prepare(contract_of(512, 512)), ANIRA_OK)
        << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    // No stream drives the session: every struct is free and carries a deadline left behind.
    constexpr std::chrono::nanoseconds k_left_behind{12345};
    for (const auto& chunk : session->m_struct_pool) {
        ASSERT_TRUE(chunk->m_free.load());
        chunk->m_deadline_after_call = k_left_behind;
    }
    static_cast<void>(handler->m_manager->warm_up_plan(0));
    size_t due_at_once = 0;
    for (const auto& chunk : session->m_struct_pool) {
        if (chunk->m_deadline_after_call == std::chrono::nanoseconds{0}) {
            ++due_at_once;
        } else {
            EXPECT_EQ(chunk->m_deadline_after_call, k_left_behind);
        }
    }
    EXPECT_GE(due_at_once, 1U) << "the pass's struct is stamped due at once";
}
