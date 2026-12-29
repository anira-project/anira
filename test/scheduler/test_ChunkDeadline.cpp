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

#include <anira/anira.hpp>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <vector>

#include "../abi/float_face.h"
#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "scheduler/ChunkDeadline.h"
#include "scheduler/HardStream.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::ChunkDeadline;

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
                                                   .m_lattice = 64.0,
                                                   .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(fixed.after_call(64.0, 64.0), seconds(64.0));
    const ChunkDeadline two_calls(ChunkDeadline::Facts{.m_lead = 129.0,
                                                       .m_smallest_block = 64.0,
                                                       .m_largest_block = 64.0,
                                                       .m_lattice = 64.0,
                                                       .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(two_calls.after_call(64.0, 64.0), seconds(128.0));
    // The digest's hop-4096 session: due one block's period, 85.3 ms, after its call.
    const ChunkDeadline long_hop(ChunkDeadline::Facts{.m_lead = 4097.0,
                                                      .m_smallest_block = 4096.0,
                                                      .m_largest_block = 4096.0,
                                                      .m_lattice = 4096.0,
                                                      .m_host_rate = k_rate});
    EXPECT_NEAR(long_hop.after_call(4096.0, 4096.0), 0.08533, 1e-5);

    // Blocks of 1 to 512 on a lattice of 1, a driver ratio of 0.5, a lead of 200.
    const ChunkDeadline range(ChunkDeadline::Facts{.m_lead = 200.0,
                                                   .m_smallest_block = 1.0,
                                                   .m_largest_block = 512.0,
                                                   .m_lattice = 1.0,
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
    // A lead of 2000: the needing call ends at least 1999 past a block of 64, so its period starts
    // no earlier than 1999 - 512 past this call's end.
    const ChunkDeadline far(ChunkDeadline::Facts{.m_lead = 2000.0,
                                                 .m_smallest_block = 1.0,
                                                 .m_largest_block = 512.0,
                                                 .m_lattice = 1.0,
                                                 .m_driver_ratio = 0.5,
                                                 .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(far.after_call(1.0, 64.0), seconds(64.0 + 1487.0 + 0.5));
    // On a lattice of 64 that start is the next multiple of 64: 1536.
    const ChunkDeadline lattice(ChunkDeadline::Facts{.m_lead = 2000.0,
                                                     .m_smallest_block = 64.0,
                                                     .m_largest_block = 512.0,
                                                     .m_lattice = 64.0,
                                                     .m_host_rate = k_rate});
    EXPECT_DOUBLE_EQ(lattice.after_call(1.0, 64.0), seconds(64.0 + 1536.0));

    // The driver thread's whole elements: where a position may hold half an element more than the
    // rings show, the window is taken half an element further behind and the block half an element
    // smaller (at least the smallest, at most the largest); a call's own share likewise.
    const ChunkDeadline halves(ChunkDeadline::Facts{.m_lead = 10.0,
                                                    .m_smallest_block = 0.5,
                                                    .m_largest_block = 2.0,
                                                    .m_lattice = 0.5,
                                                    .m_fraction = 0.5,
                                                    .m_driver_ratio = 1.0,
                                                    .m_host_rate = k_rate});
    EXPECT_EQ(halves.after_call_of_elements(4.0, 2.0), as_stamp(halves.after_call(4.5, 1.5)));
    EXPECT_EQ(halves.after_call_of_elements(4.0, 0.0), as_stamp(halves.after_call(4.5, 0.5)));
    EXPECT_EQ(halves.after_call_of_elements(4.0, 9.0), as_stamp(halves.after_call(4.5, 2.0)));
    // Gap 5.5 after a block of 1.5 leaves no room in a period of 2: the next one.
    EXPECT_DOUBLE_EQ(halves.after_call(4.5, 1.5), seconds(1.5 + 3.5 + 0.5));
    EXPECT_EQ(halves.call_share_of_elements(2.0), stamp_of(1.5));
    // No host rate, no time.
    EXPECT_EQ(ChunkDeadline{}.after_call(4.0, 2.0), 0.0);
    EXPECT_EQ(ChunkDeadline{}.call_share_of_elements(2.0), std::chrono::nanoseconds{0});
}

namespace {

// A handler over the mono pass-through of `hop` behind a gate (the gate declared first, so that it
// outlives the handler).
struct Rig {
    Rig(uint32_t threads, int64_t hop)
        : m_context(threads)
        , m_model(anira_test::mono_stream_model(hop, 2))
        , m_handler(m_context,
                    m_model,
                    std::span<const anira_backend_id>{},
                    std::span<const anira_processor_desc>{},
                    m_engine.engine()) {}

    anira_test::Context m_context;
    anira::ModelConfig m_model;
    anira_test::GateEngine m_engine;
    anira_test::Handler m_handler;
};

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
        double m_lattice;
        double m_fraction;
    };
    for (const Case& c :
         {Case{.m_min = 512, .m_max = 512, .m_lattice = 512},
          Case{.m_min = 100, .m_max = 512, .m_lattice = 1},
          Case{.m_min = 64, .m_max = 512, .m_quantum = 64, .m_lattice = 64},
          Case{.m_min = 96, .m_max = 512, .m_quantum = 64, .m_lattice = 32},
          Case{.m_min = 0.5, .m_max = 2, .m_ratio = 0.25, .m_lattice = 0.5, .m_fraction = 0.5}}) {
        Rig rig(2, 512);
        ASSERT_EQ(rig.m_handler.prepare(contract_of(c.m_min, c.m_max, c.m_quantum, c.m_ratio)),
                  ANIRA_OK)
            << rig.m_handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(rig.m_handler.m_handler);
        ASSERT_NE(session, nullptr);
        const ChunkDeadline::Facts& facts = session->hard_stream().m_deadline.facts();
        const auto latency =
            static_cast<double>(anira_handler_get_latency(rig.m_handler.m_handler, 0));
        EXPECT_DOUBLE_EQ(facts.m_lead, latency + 1.0) << c.m_min << " to " << c.m_max;
        EXPECT_DOUBLE_EQ(facts.m_smallest_block, c.m_min);
        EXPECT_DOUBLE_EQ(facts.m_largest_block, c.m_max);
        EXPECT_DOUBLE_EQ(facts.m_lattice, c.m_lattice);
        EXPECT_DOUBLE_EQ(facts.m_fraction, c.m_fraction);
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
    ASSERT_EQ(rig.m_handler.prepare(contract_of(1, 512)), ANIRA_OK) << rig.m_handler.m_err.message;
    anira_handler* handler = rig.m_handler.m_handler;
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(handler);
    ASSERT_NE(session, nullptr);
    const ChunkDeadline& rule = session->hard_stream().m_deadline;
    rig.m_engine.m_open.store(false);

    // The windows the test expects, in the order the calls form them.
    std::vector<std::chrono::nanoseconds> expected;
    std::vector<float> buffer(512, 0.0F);
    int64_t waiting = 0;
    const size_t pool = session->m_struct_pool.size();
    for (const int64_t block : {100, 300, 7, 512, 1, 250, 64, 200}) {
        if (expected.size() + static_cast<size_t>((waiting + block) / k_hop) > pool) { break; }
        const std::array<float*, 1> channels{buffer.data()};
        const anira_tensor io =
            anira_test::planar_f32(channels.data(), 1, static_cast<size_t>(block));
        size_t delivered = 0;
        static_cast<void>(anira_handler_process(handler, &io, 0, &io, 0, &delivered));
        waiting += block;
        for (; waiting >= k_hop; waiting -= k_hop) {
            expected.push_back(rule.after_call_of_elements(static_cast<double>(waiting),
                                                           static_cast<double>(block)));
        }
    }
    ASSERT_GE(expected.size(), 6U);
    // Every chunk formed is in flight; the k-th formed carries the time stamp k.
    std::vector<std::chrono::nanoseconds> stamped(expected.size(), std::chrono::nanoseconds{-1});
    for (const auto& chunk : session->m_struct_pool) {
        if (chunk->m_free.load() || chunk->m_time_stamp >= stamped.size()) { continue; }
        stamped[chunk->m_time_stamp] = chunk->m_deadline_after_call;
    }
    EXPECT_EQ(stamped, expected);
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
