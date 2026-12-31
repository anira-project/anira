#include <anira/abi/config.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../abi/handler_support.h"
#include "../support/log_record_collector.h"
#include "gtest/gtest.h"
#include "run_list_support.h"
#include "scheduler/Actor.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"
#include "scheduler/ThreadGroup.h"
#include "utils/RtLatch.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2  // GetProcessMemoryInfo is kernel32's K32GetProcessMemoryInfo
#endif
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#elif defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <unistd.h>

#include <fstream>
#endif

// The sessions on the run list (src/scheduler/RunList.h, #337): what the core and its sessions
// take in memory; a stateless session that fills its whole struct pool with nobody taking its
// chunks, every chunk run afterwards; a stateful session that holds every chunk of a large call on
// its ring, run one at a time; a chunk its ring has no room for, a dropped hop; the order on one
// thread (a short hop's chunks due first before a long hop's, a higher priority first under
// overload); and many sessions at once with resets and destroys mid-flight.

using namespace anira;

namespace {

constexpr double k_mib = 1024.0 * 1024.0;

/// The process's resident memory in bytes, or -1 where this test cannot read it.
long long resident_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)) == 0) { return -1; }
    return static_cast<long long>(counters.WorkingSetSize);
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(),
                  MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info),  // NOLINT(*-reinterpret-cast) the API's
                  &count) != KERN_SUCCESS) {
        return -1;
    }
    return static_cast<long long>(info.resident_size);
#elif defined(__linux__)
    std::ifstream statm("/proc/self/statm");
    long long pages = 0;
    long long resident = 0;
    if (!(statm >> pages >> resident)) { return -1; }
    return resident * static_cast<long long>(sysconf(_SC_PAGESIZE));
#else
    return -1;
#endif
}

/// The process's virtual size in bytes (Linux: VmSize), or -1 elsewhere.
long long virtual_bytes() {
#if defined(__linux__)
    std::ifstream statm("/proc/self/statm");
    long long pages = 0;
    if (!(statm >> pages)) { return -1; }
    return pages * static_cast<long long>(sysconf(_SC_PAGESIZE));
#else
    return -1;
#endif
}

/// A core nobody uses, freed, so that the next user creates it anew; false when another test's
/// objects still hold it (a binary run in one launch).
bool fresh_core() {
    Core::shutdown();
    return Core::release_core_if_idle() || !Core::has_core();
}

/// One mono Streamed tensor of `window` samples on either side, hop = window, on the custom row
/// with `instances` shared instances; stateful when asked (its session is exclusive).
anira::ModelConfig hop_model(int64_t window, uint32_t instances, bool stateful = false) {
    anira::ModelConfig model = anira_test::custom_model(instances);
    model.input(anira_test::stream_tensor("in", 1, window, window));
    model.output(anira_test::stream_tensor("out", 1, window, window));
    if (stateful) { model.state(ANIRA_MODEL_STATEFUL); }
    return model;
}

/// One call of `block` samples of 0.25 through the handler (its output, which is not looked at,
/// goes to the same buffer).
anira_status process_block(anira_handler* handler, size_t block) {
    std::vector<float> samples(block, 0.25F);
    const std::array<float*, 1> channels{samples.data()};
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(block)};
    anira_tensor io{};
    anira_tensor_init_host_planar(&io,
                                  static_cast<const void*>(channels.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    size_t delivered = 0;
    return anira_handler_process(handler, &io, 0, &io, 0, &delivered);
}

/// A gate engine that counts the inferences inside its process at once.
class InsideGate : public anira_test::GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        m_inside.fetch_add(1);
        const anira_status status = GateEngine::process(ctx);
        m_inside.fetch_sub(1);
        return status;
    }

    /// Waits until `count` inferences are inside, at most 10 s; false at the bound.
    bool wait_inside(int count) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (m_inside.load() < count) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    }

    std::atomic<int> m_inside{0};
};

/// The order the inference threads ran the chunks of several handlers in: one tag per inference.
class RunOrder {
public:
    void note(char tag) {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_tags.push_back(tag);
    }

    std::string tags() const {
        const std::lock_guard<std::mutex> lock(m_mutex);
        return m_tags;
    }

    /// Waits until `count` inferences are noted, at most 20 s; false at the bound.
    bool wait_for(size_t count) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (tags().size() < count) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return true;
    }

private:
    mutable std::mutex m_mutex;
    std::string m_tags;
};

/// A pass-through engine that notes its tag in a RunOrder for every inference it runs.
class TaggedEngine : public anira_test::GateEngine {
public:
    TaggedEngine(RunOrder& order, char tag) : m_order(&order), m_tag(tag) {}

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        m_order->note(m_tag);
        return anira_test::passthrough(ctx);
    }

private:
    RunOrder* m_order;
    char m_tag;
};

/// A Hard contract of `block` samples a call at the test rate, at ratio 0, under `priority` (a
/// REALTIME scheduling value).
anira::ContractHandle contract_at(uint32_t block, double budget_ms, int32_t priority = 80) {
    anira::ContractHandle contract =
        anira_test::explicit_contract(block, anira_test::k_rate, ANIRA_MISS_ZEROS, 0.0, budget_ms);
    contract.scheduling(anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = priority});
    return contract;
}

/// Waits until the engine ran `count` inferences, at most 20 s.
void wait_for_calls(const anira_test::GateEngine& engine, int count) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (engine.m_calls.load() < count && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

}  // namespace

// ---- memory -------------------------------------------------------------------------------------

// The core takes little resident memory: a context's registration alone (no engine is probed, so
// the engines of the build do not count). The bound leaves room for Debug and the sanitizer trees.
TEST(RunListSessions, TheCoreTakesLittleResidentMemory) {
    if (!fresh_core()) { GTEST_SKIP() << "another test's objects hold the core"; }
    const long long before = resident_bytes();
    if (before < 0) { GTEST_SKIP() << "no resident-memory reading on this platform"; }
    anira_context_config* config = nullptr;
    ASSERT_EQ(anira_context_config_create(&config, nullptr), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10), ANIRA_OK);
    const scheduler::GroupSizes counts = Core::register_context(*config);
    const long long after = resident_bytes();
    Core::unregister_context(counts);
    anira_context_config_destroy(config);
    const double taken = static_cast<double>(after - before) / k_mib;
    std::printf("the core takes %.2f MiB resident\n", taken);
    EXPECT_LT(taken, 16.0);
}

// A session's ring holds its struct pool's references and nothing more: 64 sessions beside a
// running one cost less than 64 MiB of address space. Linux: VmSize.
TEST(RunListSessions, SixtyFourSessionsTakeLittleVirtualMemory) {
    if (virtual_bytes() < 0) { GTEST_SKIP() << "no virtual-size reading on this platform"; }
    const anira_test::Context context(2);
    anira_test::Handler first(context, hop_model(512, 2));
    ASSERT_EQ(first.prepare(anira_test::explicit_contract()), ANIRA_OK) << first.m_err.message;
    const long long before = virtual_bytes();
    std::vector<std::unique_ptr<anira_test::Handler>> handlers;
    for (int i = 0; i < 64; ++i) {
        handlers.push_back(std::make_unique<anira_test::Handler>(context, hop_model(512, 2)));
        ASSERT_EQ(handlers.back()->prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handlers.back()->m_err.message;
    }
    const long long after = virtual_bytes();
    for (int block = 0; block < 8; ++block) {
        for (const auto& handler : handlers) {
            const anira_status status = process_block(handler->m_handler, anira_test::k_block);
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << status;
        }
    }
    handlers.clear();
    const double taken = static_cast<double>(after - before) / k_mib;
    std::printf("64 sessions take %.1f MiB of address space\n", taken);
    EXPECT_LT(taken, 64.0);
}

// ---- capacity ----------------------------------------------------------------------------------

// A stateless session with a struct pool in the hundreds fills every struct with nobody taking
// its chunks (the context has no threads of its own): every chunk is on its ring at once and none
// is dropped; the host's thread then takes every one of them. It runs each chunk whose block no
// call missed, and passes over the others (#338): every call after the first missed blocks, since
// nothing ran.
TEST(RunListSessions, AStatelessSessionFillsItsWholePoolWithoutADrop) {
    anira_test::RecordCollector collector;
    InsideGate engine;
    // Warnings too: the pass-over's site logs at Warning.
    const anira_test::Context context(0, anira_test::k_default_wait, ANIRA_LOG_WARNING);
    {
        anira_test::Handler handler(context, hop_model(64, 1), {}, {}, engine.engine());
        const anira_test::DestroyFirst destroy_first(handler, &engine);
        constexpr uint32_t k_host_block = 8192;
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract(k_host_block,
                                                                anira_test::k_rate,
                                                                ANIRA_MISS_ZEROS,
                                                                0.0,
                                                                /*budget_ms=*/0.5)),
                  ANIRA_OK)
            << handler.m_err.message;
        const uint32_t pool = anira_handler_num_entries(handler.m_handler);
        const uint32_t hops_per_call = k_host_block / 64;
        ASSERT_GE(pool, 4 * hops_per_call) << "the geometry no longer makes a large pool";
        const uint32_t calls = pool / hops_per_call;
        for (uint32_t call = 0; call < calls; ++call) {
            static_cast<void>(process_block(handler.m_handler, k_host_block));
        }
        EXPECT_EQ(engine.m_calls.load(), 0) << "nothing consumes before the host's thread runs";
        const anira::RtLatch& passed_over = anira::detail::rt_site(anira::RtSite::ChunkPassedOver);
        const anira_test::HostThread host(context);
        EXPECT_EQ(host.take_all(), static_cast<size_t>(calls) * hops_per_call)
            << "a chunk was dropped instead of pushed (pool " << pool << ")";
        const auto skipped = static_cast<int>(passed_over.m_latched.load() != 0) +
                             static_cast<int>(passed_over.m_suppressed.load());
        EXPECT_GT(skipped, 0) << "no chunk of a missed block was passed over";
        EXPECT_GE(engine.m_calls.load(), static_cast<int>(hops_per_call))
            << "the last call's own chunks, whose blocks no call missed, did not all run";
        EXPECT_EQ(engine.m_calls.load() + skipped, static_cast<int>(calls * hops_per_call))
            << "a chunk was neither run nor passed over";
    }
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "no room on its session's ring", "rt"), 0U);
    EXPECT_EQ(anira_test::count_records(collector, "was passed over: its block was missed", "rt"),
              1U)
        << "the pass-over's site logs one Warning per prepare";
#endif
}

// A stateful session holds every chunk of a call on its ring until the thread that holds the
// session lets it go, one at a time, in order. The ring holds the struct pool: the 128 chunks of a
// call of 8192 samples at hop 64, after a re-prepare mid-stream as well, and a whole file of 200
// hops of 2048 in one call: every chunk reaches the engine.
TEST(RunListSessions, AStatefulSessionHoldsEveryChunkOfALargeCall) {
    anira_test::RecordCollector collector;
    anira_test::GateEngine engine;
    const anira_test::Context context(2);
    {
        anira_test::Handler handler(context,
                                    hop_model(64, 1, /*stateful=*/true),
                                    {},
                                    {},
                                    engine.engine());
        const anira_test::DestroyFirst destroy_first(handler, &engine);
        constexpr uint32_t k_host_block = 8192;
        constexpr int k_hops_per_call = static_cast<int>(k_host_block / 64);
        for (int round = 0; round < 2; ++round) {
            ASSERT_EQ(handler.prepare(anira_test::explicit_contract(k_host_block,
                                                                    anira_test::k_rate,
                                                                    ANIRA_MISS_ZEROS,
                                                                    0.0,
                                                                    /*budget_ms=*/0.5)),
                      ANIRA_OK)
                << handler.m_err.message;
            const int before = engine.m_calls.load();
            for (int call = 0; call < 4; ++call) {
                static_cast<void>(process_block(handler.m_handler, k_host_block));
                const int expected = before + ((call + 1) * k_hops_per_call);
                wait_for_calls(engine, expected);
                ASSERT_EQ(engine.m_calls.load(), expected)
                    << "round " << round << ", call " << call << ": a held chunk was dropped";
            }
        }
    }
    {
        anira_test::GateEngine file_engine;
        anira_test::Handler handler(context,
                                    hop_model(2048, 1, /*stateful=*/true),
                                    {},
                                    {},
                                    file_engine.engine());
        const anira_test::DestroyFirst destroy_first(handler, &file_engine);
        constexpr uint32_t k_file = 200 * 2048;
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract(k_file, anira_test::k_rate)),
                  ANIRA_OK)
            << handler.m_err.message;
        static_cast<void>(process_block(handler.m_handler, k_file));
        wait_for_calls(file_engine, 200);
        EXPECT_EQ(file_engine.m_calls.load(), 200) << "a whole-file call dropped chunks";
    }
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "no room on its session's ring", "rt"), 0U);
#endif
}

// ---- a dropped chunk ---------------------------------------------------------------------------

// A chunk its ring has no room for completes as zeros at its stream position and is a dropped hop:
// rt_error says ANIRA_ERROR_CAPACITY, as for a hop with no free struct. The ring holds the struct
// pool, so nothing refuses a chunk but anira's own bug: forced white-box by sizing the ring of a
// prepared session for one chunk (nobody pops it: the context has no threads of its own) and
// letting one call form two.
TEST(RunListSessions, AChunkItsRingHasNoRoomForIsADroppedHop) {
    anira_test::RecordCollector collector;
    const anira_test::Context context(0);
    anira_test::Handler handler(context, hop_model(64, 1));
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract(128,
                                                            anira_test::k_rate,
                                                            ANIRA_MISS_ZEROS,
                                                            0.0,
                                                            /*budget_ms=*/0.5)),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    session->m_actor.prepare(1, session->m_priority, session->one_chunk_at_a_time());
    static_cast<void>(process_block(handler.m_handler, 128));
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_CAPACITY);
    EXPECT_FALSE(session->m_actor.empty()) << "the first chunk is on the ring";
    anira_drain_log();
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "no room on its session's ring", "rt"), 1U);
#endif
}

// ---- the order on one thread --------------------------------------------------------------------

// A hop-64 session's chunks go before a hop-4096 session's when they are due first: on the
// context's one realtime thread, at one priority, the order is the deadline (when the driver thread
// will collect the chunk: the next call, 1.3 ms out for the short hop, 85 ms for the long one),
// whichever went onto its ring first. Twice: the long hop's chunk pushed first (a first-in-first-
// out pick would run it first), then last (so would a last-in-first-out one); and a third time
// due first, pushed more than its deadline's distance before them, where it goes first (a pick by
// the deadline's offset after its call alone would run it last). A third handler's chunk holds the
// thread inside its engine while the two push, so that both are on the list when it looks.
TEST(RunListSessions, TheChunkDueFirstGoesFirstWhateverItsHop) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RunOrder order;
    InsideGate blocker;
    TaggedEngine long_engine(order, 'L');
    TaggedEngine short_engine(order, 'S');
    const anira_test::Context context(1);
    anira_test::Handler busy(context, hop_model(64, 1), {}, {}, blocker.engine());
    anira_test::Handler long_hop(context, hop_model(4096, 1), {}, {}, long_engine.engine());
    anira_test::Handler short_hop(context, hop_model(64, 1), {}, {}, short_engine.engine());
    const anira_test::DestroyFirst destroy_short(short_hop);
    const anira_test::DestroyFirst destroy_long(long_hop);
    const anira_test::DestroyFirst destroy_busy(busy, &blocker);
    ASSERT_EQ(busy.prepare(contract_at(64, 0.5)), ANIRA_OK) << busy.m_err.message;
    ASSERT_EQ(long_hop.prepare(contract_at(4096, 5.0)), ANIRA_OK) << long_hop.m_err.message;
    // Four blocks of latency: the short hop's calls below deliver its zeros and miss no block,
    // so every chunk runs (a missed block's chunk would be passed over, #338).
    ASSERT_EQ(short_hop.prepare(contract_at(64, 0.5).hard_latency("out", 4 * 64)), ANIRA_OK)
        << short_hop.m_err.message;
    ASSERT_EQ(anira_num_realtime_threads(), 1U);

    blocker.m_open.store(false);
    static_cast<void>(process_block(busy.m_handler, 64));
    ASSERT_TRUE(blocker.wait_inside(1));
    static_cast<void>(process_block(long_hop.m_handler, 4096));
    // Half the short hop's pool per round: the first round's chunks are not collected yet when
    // the second forms its own.
    const auto shorts =
        std::max<size_t>(1,
                         std::min<size_t>(4, anira_handler_num_entries(short_hop.m_handler) / 2));
    for (size_t call = 0; call < shorts; ++call) {
        static_cast<void>(process_block(short_hop.m_handler, 64));
    }
    blocker.m_open.store(true);
    ASSERT_TRUE(order.wait_for(1 + shorts));
    EXPECT_EQ(order.tags(), std::string(shorts, 'S') + "L")
        << "the long hop's chunk, pushed first, went before short-hop chunks due first";

    blocker.m_open.store(false);
    static_cast<void>(process_block(busy.m_handler, 64));
    ASSERT_TRUE(blocker.wait_inside(1));
    for (size_t call = 0; call < shorts; ++call) {
        static_cast<void>(process_block(short_hop.m_handler, 64));
    }
    static_cast<void>(process_block(long_hop.m_handler, 4096));
    blocker.m_open.store(true);
    ASSERT_TRUE(order.wait_for(2 * (1 + shorts))) << order.tags();
    EXPECT_EQ(order.tags().substr(1 + shorts), std::string(shorts, 'S') + "L")
        << "the long hop's chunk, pushed last, went before short-hop chunks due first";

    // A third time, the long hop's chunk due first: pushed well over its deadline's distance
    // before the short hop's, it goes first, though its offset after its call is the larger (a
    // pick that ordered by the offset alone, not the absolute deadline, would run it last).
    blocker.m_open.store(false);
    static_cast<void>(process_block(busy.m_handler, 64));
    ASSERT_TRUE(blocker.wait_inside(1));
    static_cast<void>(process_block(long_hop.m_handler, 4096));
    const auto long_latency_ms =
        static_cast<int64_t>(static_cast<double>(anira_handler_get_latency(long_hop.m_handler, 0)) *
                             1000.0 / anira_test::k_rate);
    std::this_thread::sleep_for(std::chrono::milliseconds(long_latency_ms + 100));
    for (size_t call = 0; call < shorts; ++call) {
        static_cast<void>(process_block(short_hop.m_handler, 64));
    }
    blocker.m_open.store(true);
    ASSERT_TRUE(order.wait_for(3 * (1 + shorts))) << order.tags();
    EXPECT_EQ(order.tags().substr(2 * (1 + shorts)), "L" + std::string(shorts, 'S'))
        << "the long hop's chunk, due first, went after short-hop chunks due later";
    EXPECT_EQ(anira_handler_rt_error(short_hop.m_handler), ANIRA_OK);
    EXPECT_EQ(anira_handler_rt_error(long_hop.m_handler), ANIRA_OK);
}

// Under overload a higher-priority Hard handler goes first: on the context's one realtime thread,
// held inside another handler's engine while both push, the chunks of the handler at priority 90
// run before those of the handler at priority 30. Twice: the lower priority's chunks pushed first
// and due first (a first-in-first-out or an earliest-deadline pick would run them first); then a
// hop-4096 handler at 90 pushed first and due last, a hop-64 handler at 30 behind it (a
// last-in-first-out or an earliest-deadline pick would run the latter first).
TEST(RunListSessions, AHigherPriorityHardHandlerGoesFirstUnderOverload) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RunOrder order;
    InsideGate blocker;
    TaggedEngine high_engine(order, 'H');
    TaggedEngine low_engine(order, 'L');
    TaggedEngine high_long_engine(order, 'h');
    TaggedEngine low_short_engine(order, 'l');
    const anira_test::Context context(1);
    anira_test::Handler busy(context, hop_model(256, 1), {}, {}, blocker.engine());
    anira_test::Handler low(context, hop_model(256, 1), {}, {}, low_engine.engine());
    anira_test::Handler high(context, hop_model(256, 1), {}, {}, high_engine.engine());
    anira_test::Handler high_long(context, hop_model(4096, 1), {}, {}, high_long_engine.engine());
    anira_test::Handler low_short(context, hop_model(64, 1), {}, {}, low_short_engine.engine());
    const anira_test::DestroyFirst destroy_low_short(low_short);
    const anira_test::DestroyFirst destroy_high_long(high_long);
    const anira_test::DestroyFirst destroy_high(high);
    const anira_test::DestroyFirst destroy_low(low);
    const anira_test::DestroyFirst destroy_busy(busy, &blocker);
    ASSERT_EQ(busy.prepare(contract_at(256, 2.0)), ANIRA_OK) << busy.m_err.message;
    // Three blocks of latency where a handler calls three times below: its calls deliver the
    // latency's zeros and miss no block, so every chunk runs (a missed block's chunk would be
    // passed over, #338).
    ASSERT_EQ(low.prepare(contract_at(256, 2.0, 30).hard_latency("out", 3 * 256)), ANIRA_OK)
        << low.m_err.message;
    ASSERT_EQ(high.prepare(contract_at(256, 2.0, 90).hard_latency("out", 3 * 256)), ANIRA_OK)
        << high.m_err.message;
    ASSERT_EQ(high_long.prepare(contract_at(4096, 5.0, 90)), ANIRA_OK) << high_long.m_err.message;
    ASSERT_EQ(low_short.prepare(contract_at(64, 0.5, 30).hard_latency("out", 3 * 64)), ANIRA_OK)
        << low_short.m_err.message;
    ASSERT_EQ(anira_num_realtime_threads(), 1U);
    anira_scheduling policy = ANIRA_SCHEDULING_AUTO;
    int32_t value = 0;
    ASSERT_EQ(anira_handler_get_scheduling(high.m_handler, &policy, &value), ANIRA_OK);
    EXPECT_EQ(policy, ANIRA_SCHEDULING_REALTIME);
    EXPECT_EQ(value, 90);

    blocker.m_open.store(false);
    static_cast<void>(process_block(busy.m_handler, 256));
    ASSERT_TRUE(blocker.wait_inside(1));
    const auto calls = std::min<size_t>(
        {3, anira_handler_num_entries(low.m_handler), anira_handler_num_entries(high.m_handler)});
    for (size_t call = 0; call < calls; ++call) {
        static_cast<void>(process_block(low.m_handler, 256));
    }
    for (size_t call = 0; call < calls; ++call) {
        static_cast<void>(process_block(high.m_handler, 256));
    }
    blocker.m_open.store(true);
    ASSERT_TRUE(order.wait_for(2 * calls));
    EXPECT_EQ(order.tags(), std::string(calls, 'H') + std::string(calls, 'L'))
        << "the lower priority, pushed first and due first, went first";

    blocker.m_open.store(false);
    static_cast<void>(process_block(busy.m_handler, 256));
    ASSERT_TRUE(blocker.wait_inside(1));
    static_cast<void>(process_block(high_long.m_handler, 4096));
    const auto shorts = std::min<size_t>(3, anira_handler_num_entries(low_short.m_handler));
    for (size_t call = 0; call < shorts; ++call) {
        static_cast<void>(process_block(low_short.m_handler, 64));
    }
    blocker.m_open.store(true);
    ASSERT_TRUE(order.wait_for(2 * calls + 1 + shorts));
    EXPECT_EQ(order.tags().substr(2 * calls), "h" + std::string(shorts, 'l'))
        << "the lower priority, pushed last and due first, went first";
    EXPECT_EQ(anira_handler_rt_error(high_long.m_handler), ANIRA_OK);
    EXPECT_EQ(anira_handler_rt_error(low_short.m_handler), ANIRA_OK);
    EXPECT_EQ(anira_handler_rt_error(low.m_handler), ANIRA_OK);
    EXPECT_EQ(anira_handler_rt_error(high.m_handler), ANIRA_OK);
}

// ---- overload ----------------------------------------------------------------------------------

// Under a sustained overload, equal sessions keep some blocks on time (#338): four sessions at one
// priority, a call of one hop each per period, and a host thread that runs three inferences a
// period, a quarter short of the demand. The run list takes the chunk due first, so once behind,
// every chunk it ran would be late and every block of every session would miss. It passes over a
// chunk whose block its call already missed instead, so the three inferences go to chunks still in
// time: from the second period on, three of the four sessions deliver each period.
TEST(RunListSessions, AnOverloadedSetOfEqualSessionsKeepsSomeOnTime) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    constexpr int k_capacity = 3;
    constexpr size_t k_periods = 40;
    anira_test::GateEngine engine;
    const anira_test::Context context(0);
    anira_test::Handler first(context, hop_model(64, 4), {}, {}, engine.engine());
    anira_test::Handler second(context, hop_model(64, 4), {}, {}, engine.engine());
    anira_test::Handler third(context, hop_model(64, 4), {}, {}, engine.engine());
    anira_test::Handler fourth(context, hop_model(64, 4), {}, {}, engine.engine());
    const anira_test::DestroyFirst destroy_fourth(fourth);
    const anira_test::DestroyFirst destroy_third(third);
    const anira_test::DestroyFirst destroy_second(second);
    const anira_test::DestroyFirst destroy_first(first, &engine);
    const std::array<anira_test::Handler*, 4> sessions{&first, &second, &third, &fourth};
    for (anira_test::Handler* handler : sessions) {
        ASSERT_EQ(handler->prepare(contract_at(64, 0.5)), ANIRA_OK) << handler->m_err.message;
    }
    const anira_test::HostThread host(context);
    std::array<int, k_periods> on_time{};
    for (size_t period = 0; period < k_periods; ++period) {
        for (anira_test::Handler* handler : sessions) {
            if (process_block(handler->m_handler, 64) == ANIRA_OK) { ++on_time.at(period); }
        }
        // The host thread's capacity: three inferences a period (a pass-over runs none).
        const int target = engine.m_calls.load() + k_capacity;
        while (engine.m_calls.load() < target &&
               anira_inference_thread_execute(host.m_thread) != 0U) {}
    }
    for (size_t period = 1; period < k_periods; ++period) {
        EXPECT_EQ(on_time.at(period), k_capacity) << "period " << period;
    }
}

#if !defined(__EMSCRIPTEN__)
// A session whose chunks run one at a time posts a unit for its head chunk only: a call of four
// chunks wakes one of the three threads asleep, which runs them in turn on the units its let-gos
// add; the other two sleep on, so the call costs one new wait (the woken thread's, after its last
// chunk). A unit per chunk would wake all three, two of them to find the session held.
//
// The call starts from idle threads with no unit posted. The prepare posts one when the group's
// threads join the lists (the place the Hard reserve gains, spurious here) and wakes a sleeper,
// which stays registered among the sleepers until it runs: under load that took milliseconds, and
// the thread then took its unit beside the call's own, an empty pick and a wait of its own, or a
// second thread that took the holder's units in turn, a counted wait each. So the test waits for
// no unit posted as well, and for the threads to stay so a few milliseconds (a thread between its
// take of such a unit and its leaving the waiters counts as a sleeper too).
//
// A sleeper also wakes on its own, at the end of its exit-check slice (5 ms, to see a stop), and a
// unit posted then is its to take: the holder's own-look unit between two chunks (a second thread
// that takes them in turn, as above), or the head's before the call's wake, which then drains the
// ring between the driver's pushes (each push then posts for a head that may start, and the thread
// waits between them). Both are the protocol's: a thread holding a unit picks, and a push posts for
// a head that may start. They are rare: a call takes microseconds against a 5 ms slice, more under
// load, where a call stretches. A unit per chunk costs every call its extra waits, so the test
// measures up to three calls and counts the best.
TEST(RunListSessions, AOneAtATimeSessionWakesOneThreadForACallOfSeveralChunks) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    anira_test::GateEngine engine;
    const anira_test::Context context(3, ANIRA_WAIT_BLOCKING);
    anira_test::Handler handler(context,
                                hop_model(64, 1, /*stateful=*/true),
                                {},
                                {},
                                engine.engine());
    const anira_test::DestroyFirst destroy_first(handler, &engine);
    ASSERT_EQ(handler.prepare(contract_at(256, 2.0)), ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(anira_num_realtime_threads(), 3U);
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    ASSERT_TRUE(session->one_chunk_at_a_time());
    const auto until = [](const auto& condition) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!condition()) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return true;
    };
    const auto idle = [] {
        return Core::num_realtime_units() == 0 && Core::num_realtime_sleepers() == 3;
    };
    uint64_t best = UINT64_MAX;
    for (int attempt = 0; attempt < 3 && best > 1; ++attempt) {
        uint64_t waits = 0;
        ASSERT_TRUE(until([&idle, &waits] {
            if (!idle()) { return false; }
            waits = scheduler::InferenceThread::num_blocking_waits();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            return idle() && scheduler::InferenceThread::num_blocking_waits() == waits;
        }));
        const int calls = engine.m_calls.load();
        static_cast<void>(process_block(handler.m_handler, 256));
        ASSERT_TRUE(until([&engine, calls] { return engine.m_calls.load() == calls + 4; }));
        ASSERT_TRUE(until([] { return Core::num_realtime_sleepers() == 3; }));
        best = std::min(best, scheduler::InferenceThread::num_blocking_waits() - waits);
    }
    EXPECT_LE(best, 1U) << "more than the one thread woke for the session's head, on every call";
}
#endif

// ---- many sessions at once
// ------------------------------------------------------------------------

// Many Hard sessions on few realtime threads at once, of mixed hops, priorities and kinds
// (stateless on two shared instances, stateful one chunk at a time), each driven by a thread of its
// own as fast as it goes (ratio 0: the inference threads fall behind, structs run out, hops drop),
// with a reset every 37 calls and each handler destroyed with its chunks in flight and made again:
// every call returns without a failure, every release returns, and nothing hangs. Under
// ThreadSanitizer the race check of the run list's sections, picks, holds, instance claims and
// units together, with sessions coming and going.
TEST(RunListSessions, ManySessionsWithResetsAndDestroysMidFlightRunCleanly) {
    constexpr size_t k_sessions = 8;
    constexpr int k_lives = 2;
    constexpr int k_calls = 150;
    constexpr std::array<int32_t, 4> k_priorities{90, 30, 80, 60};
    const anira_test::Context context(3);
    std::atomic<int> failures{0};
    std::atomic<int> stalls{0};
    std::atomic<int> inferences{0};
    std::vector<std::thread> drivers;
    drivers.reserve(k_sessions);
    for (size_t index = 0; index < k_sessions; ++index) {
        drivers.emplace_back([&context, &failures, &stalls, &inferences, &k_priorities, index] {
            const int64_t hop = int64_t{64} << (index % 4);
            const bool stateful = (index / 4) == 1;
            anira_test::GateEngine engine;
            for (int life = 0; life < k_lives; ++life) {
                anira_test::Handler handler(context,
                                            hop_model(hop, 2, stateful),
                                            {},
                                            {},
                                            engine.engine());
                if (handler.prepare(contract_at(static_cast<uint32_t>(hop),
                                                2.0,
                                                k_priorities[index % k_priorities.size()])) !=
                    ANIRA_OK) {
                    failures.fetch_add(1);
                    return;
                }
                for (int call = 0; call < k_calls; ++call) {
                    if (ANIRA_FAILED(process_block(handler.m_handler, static_cast<size_t>(hop)))) {
                        failures.fetch_add(1);
                    }
                    if (call % 37 == 36) { anira_handler_reset(handler.m_handler); }
                }
                if (life == k_lives - 1) {
                    // The last life settles first: every chunk on the ring is taken and run, so
                    // a chunk left without a unit while the threads sleep would stall here.
                    const std::shared_ptr<SessionElement> session =
                        anira_test::session_of(handler.m_handler);
                    const auto deadline =
                        std::chrono::steady_clock::now() + std::chrono::seconds(20);
                    while (
                        (!session->m_actor.empty() || session->m_active_inferences->load() != 0) &&
                        std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                    if (!session->m_actor.empty()) { stalls.fetch_add(1); }
                }
                // Destroyed with chunks in flight (the first life) or settled (the last): its
                // release takes it off the run list and waits for what is in flight.
                handler.destroy();
            }
            inferences.fetch_add(engine.m_calls.load());
        });
    }
    for (std::thread& driver : drivers) { driver.join(); }
    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(stalls.load(), 0) << "a chunk stayed on its ring with every thread asleep";
    EXPECT_GT(inferences.load(), 0) << "no chunk ran";
}

// ---- a release's quiesce ------------------------------------------------------------------------

// A release's or a prepare's quiesce completes what is left on the session's ring: a chunk as
// zeros, an offer counted as dropped (every offer is counted once, served or dropped). A call takes
// its offers back before it returns, so an offer here would be anira's own slip.
TEST(RunListSessions, AQuiesceCompletesAChunkAndCountsAnOfferAsDropped) {
    const anira_test::StandIn session(80, 2);
    ASSERT_TRUE(
        session.actor().push(scheduler::ChunkRef{.m_entry = 0,
                                                 .m_offer = scheduler::ChunkRef::k_offer | 3U,
                                                 .m_deadline_ns = 100}));
    ASSERT_TRUE(session.push(1, 200));
    const uint64_t dropped = scheduler::RunList::num_offers_dropped();
    Core::quiesce_session(session.shared());
    EXPECT_EQ(scheduler::RunList::num_offers_dropped() - dropped, 1U);
    EXPECT_TRUE(session.actor().empty());
    EXPECT_TRUE(session.session().m_struct_pool[1]->m_completion.done())
        << "the chunk completed as zeros";
}
