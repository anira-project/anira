// Hybrid execution (#260): ANIRA_EXECUTION_HYBRID runs a handler's inferences on the driver thread
// as inline does, and shares a call that completes several hops with the inference threads: every
// chunk but the first goes to them as a ticket, which an inference thread serves on a shared slot
// of the plan's pooled model when one is free at once, and the driver thread runs, on the
// handler's own executor, every chunk no inference thread took. The latency is sized as a
// worker's with the driver thread as one more parallel inference (k = 1 + the model's shared
// slots, at most the pool's threads) and the driver ratio as its wait share; a call whose block
// is not deliverable waits for the oldest chunk in flight until its start plus the ratio's share
// of its block's period, and a chunk not done by then is a miss.
//
// What is checked: the surface and the resolution (a stateful model, a range in which no call
// completes two hops, a context without a pool: inline, with an Info record); the pooled model
// and the own executor; the stream (worker's and inline's samples), the latency against the
// calculator's worker term at n = k; parallel calls by order (the driver thread's on its own
// executor, the helpers' on shared slots); the wait that follows the block, a varying sequence
// that needs an earlier call's helper chunk; a busy pool, which degrades to inline's work and
// drops the tickets; a late helper chunk, which is a miss and not a stall; the twins by the
// host's timeout; the verdict, the rows and the records; an added variant beside the stream.
// Counts, orders and exact streams; a wait that must end early has a deadline of seconds that
// a passing run never reaches (host rate 50 Hz: a hop of 512 samples lasts 10.24 s), and a time
// is only ever waited past, never raced.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/InstanceWaitList.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::Context;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_custom;
using anira_test::k_rate;
using Clock = std::chrono::steady_clock;
using anira::scheduler::InferenceThread;

/// A host block of four hops: a call forms four chunks.
constexpr uint32_t k_call = 4 * k_block;
/// The pool of the hybrid tests' contexts and the shared slots of their model: k = 1 + 3.
constexpr uint32_t k_pool = 3;
constexpr uint32_t k_slots = 3;
constexpr uint32_t k_parallel = 1 + std::min(k_slots, k_pool);
/// A hop of 512 samples at 50 Hz lasts 10.24 s: a ratio's deadline a passing run never reaches.
constexpr double k_slow_rate = 50.0;
/// A finite timeout a passing run never reaches.
constexpr double k_long_ms = 1000.0 * anira_test::k_wait_s;

/// Waits until `condition` holds, at most k_wait_s; whether it held.
template <typename Condition>
bool wait_until(Condition condition) {
    const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!condition()) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// A C engine under anira.v2.custom: the pass-through that tells the driver thread's calls (on
/// the handler's own executor, ANIRA_ENGINE_CALL_OWN_EXECUTOR) from the helpers' (on a shared
/// slot), records the load's shared slots and the prepares' own_executors, and holds calls on
/// request: the next own call until a shared call has entered (arm_own_wait), and the next shared
/// call, or every one, while the shared gate is closed. Every hold is bounded by k_wait_s
/// (m_timeouts counts the ones that ran out). ANIRA_ENGINE_FLAG_REALTIME_SAFE by default.
/// Declared before the Handler that runs it.
class HybridEngine {
public:
    explicit HybridEngine(uint32_t flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE) : m_flags(flags) {}
    ~HybridEngine() {
        m_shared_open.store(true);
        anira_custom_engine_destroy(m_engine);
    }
    HybridEngine(const HybridEngine&) = delete;
    HybridEngine& operator=(const HybridEngine&) = delete;
    HybridEngine(HybridEngine&&) = delete;
    HybridEngine& operator=(HybridEngine&&) = delete;

    /// The engine object, created under anira.v2.custom on the first call.
    anira_custom_engine* engine() {
        if (m_engine == nullptr) {
            anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
            desc.user_data = this;
            desc.flags = m_flags;
            desc.process = process_slot;
            desc.load = load_slot;
            desc.prepare = prepare_slot;
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(anira_custom_engine_create(k_custom, &desc, &m_engine, &err), ANIRA_OK)
                << err.message;
        }
        return m_engine;
    }

    /// The thread the test drives from: the own calls run there, the shared calls elsewhere.
    void expect_driver(std::thread::id driver) noexcept { m_driver = driver; }

    /// The next own call waits until one more shared call has entered than have now.
    void arm_own_wait() noexcept {
        m_shared_target.store(m_shared_entered.load() + 1);
        m_own_waits.store(true);
    }

    std::atomic<bool> m_shared_open{true};        ///< a held shared call waits while false
    std::atomic<bool> m_hold_next_shared{false};  ///< the next shared call is held
    std::atomic<bool> m_hold_shared{false};       ///< every shared call is held

    std::mutex m_book;                           ///< the control thread's records below
    std::vector<uint32_t> m_instances_seen;      ///< anira_engine_load_info.instances per load
    std::vector<uint32_t> m_own_executors_seen;  ///< anira_prepare_info.own_executors per prepare

    std::atomic<int> m_calls{0};
    std::atomic<int> m_own_calls{0};
    std::atomic<int> m_shared_calls{0};
    std::atomic<int> m_shared_entered{0};
    std::atomic<int> m_own_off_driver{0};    ///< own calls on another thread than the driver
    std::atomic<int> m_shared_on_driver{0};  ///< shared calls on the driver thread
    std::atomic<int> m_timeouts{0};          ///< holds that ran out at k_wait_s

private:
    /// A hold sleeps between its looks: the engine promises real-time safety, so its call on the
    /// driver thread is inside RealtimeSanitizer's scope, and the test's own hold is taken out of
    /// it (an RTSan build; nothing otherwise).
    template <typename Condition>
    void hold_until(Condition condition) noexcept {
        const anira_test::RtsanDisabled holding_on_purpose;
        if (!wait_until(condition)) { m_timeouts.fetch_add(1); }
    }

    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const bool on_driver = std::this_thread::get_id() == self->m_driver;
        if ((ctx->flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U) {
            self->m_own_calls.fetch_add(1);
            if (!on_driver) { self->m_own_off_driver.fetch_add(1); }
            if (self->m_own_waits.exchange(false)) {
                const int target = self->m_shared_target.load();
                self->hold_until(
                    [self, target] { return self->m_shared_entered.load() >= target; });
            }
        } else {
            self->m_shared_calls.fetch_add(1);
            self->m_shared_entered.fetch_add(1);
            if (on_driver) { self->m_shared_on_driver.fetch_add(1); }
            if (self->m_hold_shared.load() || self->m_hold_next_shared.exchange(false)) {
                self->hold_until([self] { return self->m_shared_open.load(); });
            }
        }
        const anira_status status = anira_test::passthrough(*ctx);
        self->m_calls.fetch_add(1);
        return status;
    }

    static anira_status ANIRA_CALL load_slot(const anira_engine_load_info* info,
                                             void* user_data,
                                             void** /*out_loaded*/) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_instances_seen.push_back(info->instances);
        return ANIRA_OK;
    }

    static anira_status ANIRA_CALL prepare_slot(const anira_prepare_info* info,
                                                void* /*loaded*/,
                                                void* user_data,
                                                void** /*out_prepared*/) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_own_executors_seen.push_back(info->own_executors);
        return ANIRA_OK;
    }

    uint32_t m_flags;
    std::thread::id m_driver = std::this_thread::get_id();
    std::atomic<bool> m_own_waits{false};
    std::atomic<int> m_shared_target{0};
    anira_custom_engine* m_engine = nullptr;
};

/// The mono stream of one hop on the engine, k_slots shared slots.
anira::ModelConfig hybrid_model() {
    return anira_test::mono_stream_model(k_block, k_slots);
}

/// A Hard contract over host blocks from `block_min` to `block_max` samples at `rate`, an explicit
/// budget of `budget_ms` without a warm-up, blocks a miss fills with zeros, in `execution`.
anira::ContractHandle contract_of(anira_execution execution,
                                  double rate,
                                  double budget_ms,
                                  uint32_t block_max = k_call,
                                  uint32_t block_min = 0,
                                  double driver_ratio = ANIRA_DRIVER_RATIO_AUTO) {
    anira::ContractHandle contract = anira_test::explicit_contract(block_max,
                                                                   rate,
                                                                   ANIRA_MISS_ZEROS,
                                                                   driver_ratio,
                                                                   budget_ms,
                                                                   /*warmup_iterations=*/0);
    if (block_min != 0) { contract.hard_host_blocks(block_min, block_max, rate); }
    contract.hard_execution(execution);
    return contract;
}

/// The plan rows of a prepared handler.
std::vector<anira_plan_info> rows_of(const anira_handler* handler) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    EXPECT_NE(report, nullptr);
    uint32_t count = anira_plan_report_num_plans(report);
    std::vector<anira_plan_info> rows(count);
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    return rows;
}

/// The samples `count` after `first` of a ramp that never repeats a value in a test's length.
std::vector<float> ramp_from(size_t first, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) { out[i] = static_cast<float>(first + i + 1) / 65536.0F; }
    return out;
}

/// One call over a mono block: the ordinary process, or its twin with `timeout_ms`.
struct Call {
    anira_status m_status = ANIRA_OK;
    std::vector<float> m_out;
};

Call process(anira_handler* handler,
             const std::vector<float>& in,
             std::optional<double> timeout_ms = std::nullopt) {
    Call call;
    call.m_out.assign(in.size(), -1.0F);
    const std::array<const float*, 1> in_planes{in.data()};
    const std::array<float*, 1> out_planes{call.m_out.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, in.size());
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, in.size());
    size_t delivered = 0;
    call.m_status = timeout_ms
                        ? anira_handler_process_wait(handler,
                                                     &in_tensor,
                                                     0,
                                                     &out_tensor,
                                                     0,
                                                     &delivered,
                                                     *timeout_ms)
                        : anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered);
    return call;
}

/// Streams `blocks` (sample counts, in order) of a ramp through `handler`, each call the
/// ordinary process or the twin with `timeout_ms`, and checks every call: ANIRA_OK and every
/// sample the input delayed by the handler's reported latency. Returns the whole output.
std::vector<float> stream(anira_handler* handler,
                          std::span<const size_t> blocks,
                          std::optional<double> timeout_ms = std::nullopt) {
    anira_test::DelayLine line(anira_handler_get_latency(handler, 0));
    std::vector<float> output;
    size_t position = 0;
    for (size_t index = 0; index < blocks.size(); ++index) {
        const std::vector<float> block = ramp_from(position, blocks[index]);
        position += blocks[index];
        const std::vector<float> expected = line.next(block);
        const Call call = process(handler, block, timeout_ms);
        EXPECT_EQ(call.m_status, ANIRA_OK) << "call " << index;
        if (call.m_out != expected) {
            ADD_FAILURE() << "call " << index << " of " << blocks.size()
                          << ": the block is not the input at the latency";
            return output;
        }
        output.insert(output.end(), call.m_out.begin(), call.m_out.end());
    }
    return output;
}

/// The semaphore waits of every struct of a session so far.
uint32_t semaphore_waits(const anira::SessionElement& session) {
    uint32_t waits = 0;
    for (const auto& chunk : session.m_struct_pool) {
        waits += chunk->m_completion.semaphore().waits();
    }
    return waits;
}

/// Whether the driver thread is inside a wait for a chunk of `session`: asleep on a semaphore
/// (BLOCKING, the native default: a struct's WAITER bit) or polling a word since `polls`.
bool driver_waits(const anira::SessionElement& session, uint32_t polls) {
    if (anira::CompletionWord::polls() != polls) { return true; }
    return std::ranges::any_of(session.m_struct_pool,
                               [](const auto& chunk) { return chunk->m_completion.has_waiter(); });
}

/// Opens the engine's shared gate from a thread of its own once the driver thread waits for a
/// chunk of `session` (driver_waits), then, when `after` is above 0, that much later. After
/// k_wait_s it opens the gate anyway, and in_time() says false.
class Opener {
public:
    Opener(HybridEngine& engine,
           const anira::SessionElement& session,
           std::chrono::milliseconds after = std::chrono::milliseconds(0))
        : m_polls(anira::CompletionWord::polls()), m_thread([this, &engine, &session, after] {
            m_in_time.store(wait_until([&] { return driver_waits(session, m_polls); }));
            if (after.count() > 0) { std::this_thread::sleep_for(after); }
            engine.m_shared_open.store(true);
        }) {}
    ~Opener() { join(); }
    Opener(const Opener&) = delete;
    Opener& operator=(const Opener&) = delete;
    Opener(Opener&&) = delete;
    Opener& operator=(Opener&&) = delete;

    /// Whether the gate opened because the driver thread waited, not at k_wait_s (joins).
    bool in_time() {
        join();
        return m_in_time.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_in_time{false};
    uint32_t m_polls;
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// The custom row alone: the engine is every handler's only plan.
std::vector<anira_backend_id> custom_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = k_custom}};
}

}  // namespace

// ---- the surface and the resolution ------------------------------------------------------------

// ANIRA_EXECUTION_HYBRID round-trips through the C setter and getter and anira::Hard (the
// contract file's "hybrid": AbiExecution.AContractFileSpellsItAsAWord); a prepared handler
// answers it (anira_handler_get_execution, every row's execution, rt_parallel k) and resolves the
// driver ratio left to the execution to 0.5.
TEST(AbiHybrid, TheContractCarriesHybrid) {
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(k_block, k_block, k_rate, &contract, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_HYBRID), ANIRA_OK);
    anira_execution execution = ANIRA_EXECUTION_FORCE32;
    ASSERT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
    EXPECT_EQ(execution, ANIRA_EXECUTION_HYBRID);
    anira_contract_destroy(contract);

    anira::Hard hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate};
    hard.execution = ANIRA_EXECUTION_HYBRID;
    EXPECT_EQ(anira::ContractHandle(hard).hard().execution, ANIRA_EXECUTION_HYBRID);

    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
    for (const anira_plan_info& row : rows_of(handler.m_handler)) {
        EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
        EXPECT_EQ(row.rt_parallel, k_parallel) << "k = 1 + min(shared slots, pool threads)";
    }
}

// A forced hybrid that can gain nothing over inline resolves to inline, with one Info record that
// says why: a stateful model, a host block range in which no call completes two hops, a context
// without a pool. Where it gains something it stays hybrid and writes no such record.
TEST(AbiHybrid, AHybridThatCanGainNothingResolvesToInline) {
    struct Case {
        const char* m_name;
        uint32_t m_threads;
        bool m_stateful;
        uint32_t m_block;
        anira_execution m_resolved;
        const char* m_why;
    };
    const std::array<Case, 4> cases{{
        {.m_name = "stateful",
         .m_threads = k_pool,
         .m_stateful = true,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "stateful"},
        {.m_name = "one hop a call",
         .m_threads = k_pool,
         .m_stateful = false,
         .m_block = k_block,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "two hops"},
        {.m_name = "no pool",
         .m_threads = 0,
         .m_stateful = false,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "no inference threads"},
        {.m_name = "hybrid",
         .m_threads = k_pool,
         .m_stateful = false,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_HYBRID,
         .m_why = nullptr},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.m_name);
        const Context context(c.m_threads, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
        HybridEngine engine;
        anira::ModelConfig model = hybrid_model();
        if (c.m_stateful) { model.state(ANIRA_MODEL_STATEFUL); }
        Handler handler(context, model, custom_only(), {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0, c.m_block)),
                  ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), c.m_resolved);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
#ifdef ENABLE_LOGGING
        const size_t records =
            anira_test::count_records(collector, "execution hybrid resolves to inline", "native");
        if (c.m_why == nullptr) {
            EXPECT_EQ(records, 0U);
        } else {
            EXPECT_EQ(records, 1U);
            const anira_test::RecordCollector::Record record =
                anira_test::find_record(collector, "execution hybrid resolves to inline", "native");
            EXPECT_NE(record.m_message.find(c.m_why), std::string::npos) << record.m_message;
            EXPECT_EQ(record.m_level, static_cast<uint32_t>(ANIRA_LOG_INFO));
        }
#endif
    }
}

// A hybrid handler runs on the model's ordinary pooled load, the worker's record with its shared
// slots: a worker and a hybrid handler of one stateless model load it once, and the hybrid
// handler's prepare builds one executor of its own beside the slots (own_executors 1), the
// worker's none.
TEST(AbiHybrid, AHybridHandlerSharesTheWorkersPooledModel) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler worker(context, hybrid_model(), custom_only(), {}, engine.engine());
    Handler hybrid(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(worker.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0)), ANIRA_OK)
        << worker.m_err.message;
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    const std::scoped_lock lock(engine.m_book);
    EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{k_slots})) << "one load, pooled";
    EXPECT_EQ(engine.m_own_executors_seen, (std::vector<uint32_t>{0, 1}));
}

// ---- the stream --------------------------------------------------------------------------------

// The same input through a worker handler (its twin waiting forever, so no block misses), a
// forced inline one and a hybrid one gives the same samples, each at its own latency; hybrid's is
// inline's where its batch fits the driver ratio's share of a call (an explicit budget of 5 ms at
// 50 Hz), and every hybrid call delivers its block (ANIRA_OK).
TEST(AbiHybrid, TheStreamIsWorkersAndInlines) {
    const std::vector<size_t> blocks(24, k_call);
    const auto run = [&blocks](anira_execution execution, size_t& latency) {
        const Context context(execution == ANIRA_EXECUTION_INLINE ? 0 : k_pool);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(execution, k_slow_rate, 5.0)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), execution);
        latency = anira_handler_get_latency(handler.m_handler, 0);
        return stream(
            handler.m_handler,
            blocks,
            execution == ANIRA_EXECUTION_WORKER ? std::optional(ANIRA_WAIT_FOREVER) : std::nullopt);
    };
    size_t worker_latency = 0;
    size_t inline_latency = 0;
    size_t hybrid_latency = 0;
    const std::vector<float> by_worker = run(ANIRA_EXECUTION_WORKER, worker_latency);
    const std::vector<float> by_inline = run(ANIRA_EXECUTION_INLINE, inline_latency);
    const std::vector<float> by_hybrid = run(ANIRA_EXECUTION_HYBRID, hybrid_latency);
    EXPECT_EQ(hybrid_latency, inline_latency) << "the batch fits: inline's latency";
    EXPECT_EQ(by_worker.size(), by_hybrid.size());
    EXPECT_EQ(by_inline, by_hybrid) << "the same latency, the same samples";
}

// A call's inferences run in parallel, by order and not by time: the driver thread's first chunk
// is held until a helper's has started, every call ran its four inferences, the driver thread's on
// the handler's own executor on the driver thread, the helpers' on shared slots elsewhere.
TEST(AbiHybrid, ACallsInferencesRunOnTheDriverAndTheInferenceThreadsAtOnce) {
    const Context context(k_pool);
    HybridEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const uint64_t served = InferenceThread::num_tickets_served();
    constexpr size_t k_calls = 16;
    std::vector<size_t> blocks(k_calls, k_call);
    engine.arm_own_wait();
    stream(handler.m_handler, std::span(blocks).first(1));
    EXPECT_GE(engine.m_shared_calls.load(), 1) << "a helper took a chunk of the first call";
    stream(handler.m_handler, std::span(blocks).subspan(1));
    EXPECT_EQ(engine.m_calls.load(), static_cast<int>(4 * k_calls)) << "every call ran four";
    EXPECT_EQ(engine.m_own_calls.load() + engine.m_shared_calls.load(),
              static_cast<int>(4 * k_calls));
    EXPECT_GE(engine.m_own_calls.load(), static_cast<int>(k_calls)) << "each call's first";
    EXPECT_EQ(engine.m_own_off_driver.load(), 0) << "the own executor's calls on the driver";
    EXPECT_EQ(engine.m_shared_on_driver.load(), 0) << "the shared slots' calls on the helpers";
    EXPECT_EQ(InferenceThread::num_tickets_served() - served,
              static_cast<uint64_t>(engine.m_shared_calls.load()))
        << "a helper's call is a served ticket";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- the latency -------------------------------------------------------------------------------

// The latency is the calculator's worker term with the driver thread as one more parallel
// inference (n = k) and the driver ratio as its wait (beta = 0.5), checked against
// anira::LatencyCalculator at those values, entries included (twice the slot count): inline's
// where a call's batch fits half a call (5 ms of a 42.7 ms block of four hops), one host block
// more where it does not (30 ms: the batch is done 0.70 of a block after the call, collected one
// call later), and the calculator's infeasible case (kappa >= k) NOT_REALTIME. The verdict is a
// worker's of k parallel inferences: rt_factor / k against 0.75 and 1.
TEST(AbiHybrid, TheLatencyIsTheWorkerTermWithTheDriverThreadAsOneMoreInference) {
    const Context context(k_pool);
    struct Case {
        double m_budget_ms;
        uint32_t m_latency;
        anira_rt_verdict m_verdict;
    };
    const std::array<Case, 3> cases{{
        {.m_budget_ms = 5.0, .m_latency = 0, .m_verdict = ANIRA_RT_UNMEASURED},
        {.m_budget_ms = 30.0, .m_latency = k_call, .m_verdict = ANIRA_RT_UNMEASURED},
        {.m_budget_ms = 50.0, .m_latency = 0, .m_verdict = ANIRA_RT_UNMEASURED},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.m_budget_ms);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, c.m_budget_ms)),
                  ANIRA_OK)
            << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        EXPECT_EQ(session->m_num_instances, k_parallel);
        const anira::LatencyCalculator calculator(session->m_derived,
                                                  session->m_hard,
                                                  k_parallel,
                                                  c.m_budget_ms);
        EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0),
                  calculator.get_synced_output_latencies()[0]);
        EXPECT_EQ(anira_handler_num_entries(handler.m_handler), 2 * calculator.get_num_structs());
        if (c.m_budget_ms < 40.0) {
            EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), c.m_latency);
            EXPECT_TRUE(calculator.is_feasible());
        } else {
            EXPECT_FALSE(calculator.is_feasible()) << "kappa 4.69 against k = 4";
        }
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].rt_parallel, k_parallel);
        EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(c.m_verdict)) << "no warm-up";
    }
    // Measured verdicts, at host rates that make them certain whatever the machine: at 1e12 every
    // figure is far above k hop periods (NOT_REALTIME: any figure above 2 ns), at 1e-3 far below
    // (COMFORTABLE). The session is sized for an explicit budget of 1 ns, which keeps it as
    // small as the other cases' (1.95 hop periods at 1e12), and the warm-up's figure is reported
    // (the pass on the preparing thread).
    for (const double rate : {1e12, 1e-3}) {
        SCOPED_TRACE(rate);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                       rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       ANIRA_DRIVER_RATIO_AUTO,
                                                                       1e-6,
                                                                       /*warmup_iterations=*/2);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
        EXPECT_EQ(rows[0].rt_verdict,
                  static_cast<uint32_t>(rate > 1.0 ? ANIRA_RT_NOT_REALTIME : ANIRA_RT_COMFORTABLE));
    }
}

// ---- the wait ----------------------------------------------------------------------------------

// The wait follows the block: with an explicit budget whose batch is collected one call later
// (d = 1: 28.8 s at 50 Hz, a batch done 0.70 of a block after its call), a call's helper chunk is
// not waited for in its own call, whose block the latency's earlier samples make deliverable, but
// in the next call, whose block needs it. A helper chunk held until the driver thread waits proves
// the wait; the stream stays exact.
TEST(AbiHybrid, TheWaitFollowsTheBlock) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 28800.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), k_call) << "one call later";
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    anira_test::DelayLine line(k_call);
    const std::vector<float> first = ramp_from(0, k_call);
    const std::vector<float> second = ramp_from(k_call, k_call);
    // The first call: its first chunk waits for a helper, which holds the chunk it took.
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const uint32_t waits = semaphore_waits(*session);
    const uint32_t polls = anira::CompletionWord::polls();
    const Call one = process(handler.m_handler, first);
    EXPECT_EQ(one.m_status, ANIRA_OK);
    EXPECT_EQ(one.m_out, line.next(first));
    EXPECT_EQ(semaphore_waits(*session), waits) << "the call did not wait for its own chunk";
    EXPECT_EQ(anira::CompletionWord::polls(), polls);
    EXPECT_FALSE(session->m_time_stamps.empty()) << "the held chunk is in flight";
    // The next call needs it: it waits, and the gate opens once it does.
    Opener opener(engine, *session);
    const Call two = process(handler.m_handler, second);
    EXPECT_TRUE(opener.in_time()) << "the second call waited for the first call's chunk";
    EXPECT_EQ(two.m_status, ANIRA_OK);
    EXPECT_EQ(two.m_out, line.next(second));
    EXPECT_GT(semaphore_waits(*session), waits) << "asleep on the held chunk's semaphore";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// A varying block sequence (#228's kind): hop 512, blocks up to 4096, an explicit budget of 3.5
// hop periods, the ratio 0.5, k = 4. A call of 1024 samples forms two chunks whose batch the
// calculator collects two calls later (d = 2 for that block), but a call of 4096 right after it
// needs the second of them at once. In the 1024 call the driver thread's chunk waits until a helper
// took the second, which is held until the driver thread waits; the 4096 call waits for it in its
// own call and delivers its block without a miss. The preconditions come from the handler and the
// calculator at run time.
TEST(AbiHybrid, ALongerCallWaitsForAnEarlierCallsHelperChunk) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    constexpr double k_hop_period_ms = 1000.0 * k_block / k_slow_rate;
    constexpr uint32_t k_short = 2 * k_block;
    constexpr uint32_t k_long = 8 * k_block;
    ASSERT_EQ(
        handler.prepare(
            contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 3.5 * k_hop_period_ms, k_long, 1)),
        ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const size_t latency = anira_handler_get_latency(handler.m_handler, 0);
    // The short call needs none of its own chunks; the long call after it needs the second.
    ASSERT_GE(latency, k_short);
    ASSERT_GT(k_short + k_long - latency, k_block);
    anira::capi::HardContract short_block = session->m_hard;
    short_block.m_host_block_min = k_short;
    short_block.m_host_block_max = k_short;
    ASSERT_EQ(anira::LatencyCalculator::hybrid_delay(session->m_derived,
                                                     short_block,
                                                     k_parallel,
                                                     3.5 * k_hop_period_ms),
              2)
        << "a stamp would name the call two later";
    anira_test::DelayLine line(latency);
    const std::vector<float> first = ramp_from(0, k_short);
    const std::vector<float> second = ramp_from(k_short, k_long);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const uint32_t waits = semaphore_waits(*session);
    const Call one = process(handler.m_handler, first);
    EXPECT_EQ(one.m_status, ANIRA_OK);
    EXPECT_EQ(one.m_out, line.next(first));
    EXPECT_EQ(semaphore_waits(*session), waits);
    Opener opener(engine, *session);
    const Call two = process(handler.m_handler, second);
    EXPECT_TRUE(opener.in_time()) << "the long call waited for the short call's helper chunk";
    EXPECT_EQ(two.m_status, ANIRA_OK) << "delivered without a miss";
    EXPECT_EQ(two.m_out, line.next(second));
    // The sequence goes on, varying inside the range, every block delivered: through twins of a
    // long timeout, which wait by the same block rule, since a call of one sample's period has a
    // deadline of 10 ms at this rate.
    const std::array<size_t, 10> more{1, 512, 4096, 1024, 37, 3584, 2048, 511, 4096, 1536};
    size_t position = k_short + k_long;
    for (const size_t samples : more) {
        const std::vector<float> block = ramp_from(position, samples);
        position += samples;
        const Call call = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(call.m_status, ANIRA_OK) << samples;
        EXPECT_EQ(call.m_out, line.next(block)) << samples;
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// The _wait twins wait by the host's timeout, not by the driver ratio (QH22): with a helper chunk
// held past the ratio's deadline (half a 42.7 ms block at 48 kHz) and released 100 ms after the
// driver thread began to wait, the ordinary entry misses and a twin with a 20 s timeout delivers
// its block. ANIRA_WAIT_FOREVER collects every chunk in flight, its own call's included.
TEST(AbiHybrid, TheTwinsWaitByTheHostsTimeout) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const auto held_call = [&](std::optional<double> timeout_ms, size_t first) {
        engine.arm_own_wait();
        engine.m_shared_open.store(false);
        engine.m_hold_next_shared.store(true);
        Opener opener(engine, *session, std::chrono::milliseconds(100));
        const Call call = process(handler.m_handler, ramp_from(first, k_call), timeout_ms);
        EXPECT_TRUE(opener.in_time());
        return call;
    };
    const Call ordinary = held_call(std::nullopt, 0);
    EXPECT_EQ(ordinary.m_status, ANIRA_MISSED) << "the ratio's deadline passed";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK) << "a miss is not recorded";
    // The late chunk's samples are caught up by the next call, which waits forever.
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    const Call caught_up =
        process(handler.m_handler, ramp_from(k_call, k_call), ANIRA_WAIT_FOREVER);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp_from(k_call, k_call)) << "the late block discarded";
    EXPECT_TRUE(session->m_time_stamps.empty()) << "forever: nothing left in flight";
    const Call twin = held_call(k_long_ms, size_t{2} * k_call);
    EXPECT_EQ(twin.m_status, ANIRA_OK) << "the twin's timeout, not the ratio's deadline";
    EXPECT_EQ(twin.m_out, ramp_from(size_t{2} * k_call, k_call));
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- contention --------------------------------------------------------------------------------

// A busy pool degrades a hybrid call to inline's work: another handler of the same pooled model
// holds every inference thread inside its engine, so no ticket is served; every chunk runs on the
// driver thread, every block is delivered, and the tickets that can find no room in the session's
// reservation are not enqueued. A prepare drains the queued tickets as placeholders (it would wait
// for them otherwise), and once the pool is free again the stale ones are dropped and their counts
// come back. No ticket ever reaches a wait list.
TEST(AbiHybrid, ABusyPoolDegradesToInlinesWork) {
    const Context context(k_pool);
    HybridEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    Handler worker(context, hybrid_model(), custom_only(), {}, engine.engine());
    Handler hybrid(context, hybrid_model(), custom_only(), {}, engine.engine());
    const anira_test::DestroyFirst destroy_worker{worker};
    ASSERT_EQ(worker.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0, k_block)),
              ANIRA_OK)
        << worker.m_err.message;
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    // The worker's three chunks take the three inference threads and the model's three slots.
    engine.m_shared_open.store(false);
    engine.m_hold_shared.store(true);
    for (size_t block = 0; block < k_pool; ++block) {
        // A miss is a success: the worker's blocks wait for nothing (its ratio resolves to 0).
        ASSERT_FALSE(
            ANIRA_FAILED(process(worker.m_handler, ramp_from(block * k_block, k_block)).m_status));
    }
    ASSERT_TRUE(wait_until([&] { return engine.m_shared_entered.load() == 3; }));
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(hybrid.m_handler);
    ASSERT_NE(session, nullptr);
    const int own_before = engine.m_own_calls.load();
    const std::vector<size_t> blocks(16, k_call);
    stream(hybrid.m_handler, blocks);
    EXPECT_EQ(engine.m_own_calls.load() - own_before, static_cast<int>(4 * blocks.size()))
        << "every chunk on the driver thread";
    EXPECT_EQ(engine.m_own_off_driver.load(), 0);
    EXPECT_EQ(engine.m_shared_on_driver.load(), 0);
    EXPECT_GT(session->m_active_inferences->load(), 0) << "tickets wait in the queue";
    // A prepare drains them as placeholders while the pool stays busy.
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    const std::shared_ptr<anira::SessionElement> prepared =
        anira_test::session_of(hybrid.m_handler);
    ASSERT_NE(prepared, nullptr);
    EXPECT_EQ(prepared->m_active_inferences->load(), 0) << "the drain took every ticket";
    // Tickets of the prepared session wait again; the pool frees, drops them and gives back.
    stream(hybrid.m_handler, std::span(blocks).first(4));
    const uint64_t dropped = InferenceThread::num_tickets_dropped();
    engine.m_hold_shared.store(false);
    engine.m_shared_open.store(true);
    EXPECT_TRUE(wait_until([&] { return prepared->m_active_inferences->load() == 0; }))
        << "every ticket's count came back";
    EXPECT_GT(InferenceThread::num_tickets_dropped(), dropped) << "the stale tickets dropped";
    for (const auto& slot : prepared->m_plans) {
        ASSERT_NE(slot, nullptr);
        const anira::InstanceWaitList& waiting = *slot->m_waiting;
        EXPECT_FALSE(waiting.has_waiting()) << "no ticket on a wait list";
        EXPECT_EQ(slot->active_chunks(), 0U);
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// A late helper chunk under contention is a miss, not a stall: a helper's chunk is held past the
// deadline of the call that needs it (half a block at 48 kHz). The call returns ANIRA_MISSED with
// its block filled under on_miss, nothing recorded in rt_error; once the chunk is done, the next
// call (a twin that waits forever) discards the late samples and is exact again, and so is the
// ordinary stream after it.
TEST(AbiHybrid, ALateHelperChunkIsAMissNotAStall) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const auto started = Clock::now();
    const Call missed = process(handler.m_handler, ramp_from(0, k_call));
    EXPECT_LT(Clock::now() - started, std::chrono::seconds(anira_test::k_wait_s / 2))
        << "the call returned at its deadline";
    EXPECT_EQ(missed.m_status, ANIRA_MISSED);
    EXPECT_EQ(missed.m_out, std::vector<float>(k_call, 0.0F)) << "ANIRA_MISS_ZEROS";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    engine.m_shared_open.store(true);
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    const Call caught_up =
        process(handler.m_handler, ramp_from(k_call, k_call), ANIRA_WAIT_FOREVER);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp_from(k_call, k_call));
    const std::vector<size_t> blocks(8, k_call);
    for (size_t call = 0; call < blocks.size(); ++call) {
        const Call next =
            process(handler.m_handler, ramp_from((2 + call) * k_call, k_call), k_long_ms);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, ramp_from((2 + call) * k_call, k_call)) << call;
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- the report, the records, an added variant -------------------------------------------------

// The measurement record of a hybrid plan prints the load of its k parallel inferences, the
// largest delay of a call's batch in calls and the inline load (the driver thread alone); the
// session's record names the execution, the ratio and k; the plan line says "execution hybrid".
TEST(AbiHybrid, TheRecordsSayHybrid) {
    const Context context(k_pool, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    anira_test::RecordCollector collector;
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 30.0)), ANIRA_OK)
        << handler.m_err.message;
#ifdef ENABLE_LOGGING
    const anira_test::RecordCollector::Record plan =
        anira_test::find_record(collector, "execution hybrid (load", "native");
    EXPECT_NE(plan.m_message.find("of 4 parallel inferences"), std::string::npos) << plan.m_message;
    EXPECT_NE(plan.m_message.find("collected up to 1 calls later"), std::string::npos)
        << plan.m_message;
    EXPECT_NE(plan.m_message.find("inline load"), std::string::npos) << plan.m_message;
    EXPECT_EQ(anira_test::count_records(collector,
                                        "anira_handler_prepare: execution hybrid, driver ratio "
                                        "0.50, 4 parallel inferences",
                                        "native"),
              1U);
    EXPECT_GE(anira_test::count_records(collector, "execution hybrid, budget", "native"), 1U)
        << "the plan line";
#endif
}

// An added variant keeps the handler's execution: its build is a hybrid session's (its pass on
// the calling thread, own_executors 1), its row says HYBRID with k parallel inferences, and the
// stream runs on across the add, every block exact.
TEST(AbiHybrid, AnAddedVariantRunsHybridBesideTheStream) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const std::vector<size_t> blocks(8, k_call);
    const std::vector<float> before = stream(handler.m_handler, blocks);
    anira::ModelConfig variant;
    variant.add_model_path(k_custom, "custom-processor-variant");
    variant.max_instances(k_slots);
    variant.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    variant.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(handler.m_handler, variant.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(index, 1U);
    const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
    EXPECT_EQ(rows[1].rt_parallel, k_parallel);
    {
        const std::scoped_lock lock(engine.m_book);
        EXPECT_EQ(engine.m_own_executors_seen.back(), 1U);
    }
    ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
    anira_test::DelayLine line(anira_handler_get_latency(handler.m_handler, 0));
    static_cast<void>(line.next(ramp_from(0, size_t{8} * k_call)));
    for (size_t call = 0; call < 8; ++call) {
        const std::vector<float> block = ramp_from((8 + call) * k_call, k_call);
        const Call next = process(handler.m_handler, block);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, line.next(block)) << call;
    }
}

// A reset with a helper's chunk in flight makes it stale: the call before the reset misses (the
// chunk held past its twin's 20 ms), the reset leaves the chunk to its inference thread, whose
// result is discarded and whose struct the next call's reclaim frees once it is done; the stream
// starts over and is exact, and no struct stays taken.
TEST(AbiHybrid, AResetMakesAHelpersChunkInFlightStale) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    EXPECT_EQ(process(handler.m_handler, ramp_from(0, k_call), 20.0).m_status, ANIRA_MISSED);
    anira_handler_reset(handler.m_handler);
    engine.m_shared_open.store(true);
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    for (size_t call = 0; call < 8; ++call) {
        const std::vector<float> block = ramp_from((1 + call) * k_call, k_call);
        const Call next = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, block) << call;
    }
    EXPECT_TRUE(session->m_time_stamps.empty());
    EXPECT_TRUE(std::ranges::all_of(session->m_struct_pool, [](const auto& chunk) {
        return chunk->m_free.load();
    })) << "the stale chunk's struct came back";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}
