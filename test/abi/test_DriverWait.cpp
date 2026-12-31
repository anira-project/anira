// The Hard contract's driver_wait (#265): how the driver thread waits for a result, apart from the
// context's strategy, which is the inference threads' wait for work alone. Its surface (the C
// setter and getter, the contract file's key, anira::Hard's std::optional), the platform's
// default a contract nobody set reads back (BLOCKING natively; the WebAssembly half is the node
// gate test/emscripten/em_driver_wait.cpp), the plan slots' wait_strategy, which reports the
// handler's driver_wait whatever the context's strategy, and the four combinations of the two
// strategies under worker execution: the driver thread's waits (the ordinary entry under a
// ratio, the twins, the non-real-time mode, the warm-up passes of a prepare and of an add) and
// the inference threads' waits for work; and under hybrid execution (#260): the driver thread's
// waits for the chunks the inference threads took from its calls and their pickup of the
// offers. Each counted (the semaphores' calls,
// CompletionWord::polls, InferenceThread::num_blocking_waits / num_spin_waits). The ratio's wait
// runs outside RealtimeSanitizer's scope, so these cases run under RTSan as well.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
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
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"
#include "utils/Logger.h"

namespace {

using anira_test::Context;
using anira_test::explicit_contract;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_rate;
using anira_test::mono_stream_model;

/// An out-of-range strategy on purpose: the setter must refuse what a newer header or a corrupt
/// caller may hand it.
anira_wait_strategy bad_wait(int value) {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    return static_cast<anira_wait_strategy>(value);
}

/// A Hard contract handle of the C surface, destroyed with the object.
struct HardContract {
    HardContract() {
        EXPECT_EQ(anira_contract_create_hard(k_block, k_block, k_rate, &m_contract, &m_err),
                  ANIRA_OK)
            << m_err.message;
    }
    ~HardContract() { anira_contract_destroy(m_contract); }
    HardContract(const HardContract&) = delete;
    HardContract& operator=(const HardContract&) = delete;
    HardContract(HardContract&&) = delete;
    HardContract& operator=(HardContract&&) = delete;

    anira_wait_strategy wait() const {
        anira_wait_strategy wait = ANIRA_WAIT_STRATEGY_FORCE32;
        EXPECT_EQ(anira_contract_hard_driver_wait(m_contract, &wait), ANIRA_OK);
        return wait;
    }

    anira_contract* m_contract = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A contract file's text parsed: the status, the message, the contract (NULL on a refusal).
struct Parsed {
    explicit Parsed(const std::string& text) {
        m_status = anira_contract_from_json(text.c_str(), text.size(), &m_contract, &m_err);
    }
    ~Parsed() { anira_contract_destroy(m_contract); }
    Parsed(const Parsed&) = delete;
    Parsed& operator=(const Parsed&) = delete;
    Parsed(Parsed&&) = delete;
    Parsed& operator=(Parsed&&) = delete;

    anira_status m_status = ANIRA_OK;
    anira_contract* m_contract = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A v3 Hard contract file whose hard object carries `entry` beside an explicit budget.
std::string hard_file(const std::string& entry) {
    std::string text = R"({"hard": {"budget": {"ms": 5}, "warmup": "none")";
    if (!entry.empty()) { text += ", " + entry; }
    return text + "}}";
}

/// The wait_strategy of every slot row of every plan of the handler's report.
std::vector<uint32_t> reported_waits(const anira_handler* handler) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    std::vector<uint32_t> waits;
    const uint32_t num_plans = anira_plan_report_num_plans(report);
    for (uint32_t plan = 0; plan < num_plans; ++plan) {
        for (const uint32_t is_input : {1U, 0U}) {
            std::array<anira_plan_slot, 4> slots{};
            slots.fill(ANIRA_PLAN_SLOT_INIT);
            auto count = static_cast<uint32_t>(slots.size());
            const anira_status status = anira_plan_report_slots(report,
                                                                plan,
                                                                is_input,
                                                                sizeof(anira_plan_slot),
                                                                &count,
                                                                slots.data());
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_INCOMPLETE)
                << anira_status_string(status);
            for (uint32_t i = 0; i < count && i < slots.size(); ++i) {
                waits.push_back(slots.at(i).wait_strategy);
            }
        }
    }
    return waits;
}

}  // namespace

// ---- the surface -------------------------------------------------------------------------------

// A contract nobody set reads back the platform's default (natively BLOCKING); the setter takes
// either strategy and refuses anything else, storing nothing.
TEST(AbiDriverWait, TheContractStoresThePlatformsDefaultAndEitherStrategy) {
    const HardContract hard;
    EXPECT_EQ(hard.wait(), ANIRA_WAIT_BLOCKING) << "never set: the native default, as stored";
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        EXPECT_EQ(anira_contract_hard_set_driver_wait(hard.m_contract, wait), ANIRA_OK) << wait;
        EXPECT_EQ(hard.wait(), wait) << "the getter returns what was stored";
    }
    ASSERT_EQ(anira_contract_hard_set_driver_wait(hard.m_contract, ANIRA_WAIT_SPIN_BACKOFF),
              ANIRA_OK);
    for (const anira_wait_strategy wait :
         {bad_wait(2), bad_wait(0x7ffffffe), ANIRA_WAIT_STRATEGY_FORCE32}) {
        EXPECT_EQ(anira_contract_hard_set_driver_wait(hard.m_contract, wait),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << wait;
        EXPECT_EQ(hard.wait(), ANIRA_WAIT_SPIN_BACKOFF) << "a refusal stores nothing";
    }
    anira_wait_strategy wait = ANIRA_WAIT_BLOCKING;
    EXPECT_EQ(anira_contract_hard_set_driver_wait(nullptr, ANIRA_WAIT_BLOCKING),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_driver_wait(nullptr, &wait), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_driver_wait(hard.m_contract, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract* async = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_async(&async, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(anira_contract_hard_set_driver_wait(async, ANIRA_WAIT_BLOCKING),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_driver_wait(async, &wait), ANIRA_ERROR_WRONG_CONTRACT);
    anira_contract_destroy(async);
}

// The contract file's "driver_wait" takes the words of the context's idle waits; without the key
// the contract keeps the platform's default.
TEST(AbiDriverWait, AContractFileSaysBlockingOrSpinBackoff) {
    const auto wait_of = [](const std::string& entry) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_OK) << entry << ": " << parsed.m_err.message;
        anira_wait_strategy wait = ANIRA_WAIT_STRATEGY_FORCE32;
        if (parsed.m_contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_driver_wait(parsed.m_contract, &wait), ANIRA_OK);
        }
        return wait;
    };
    EXPECT_EQ(wait_of(""), ANIRA_WAIT_BLOCKING) << "no key: the native default";
    EXPECT_EQ(wait_of(R"("driver_wait": "spin_backoff")"), ANIRA_WAIT_SPIN_BACKOFF);
    EXPECT_EQ(wait_of(R"("driver_wait": "blocking")"), ANIRA_WAIT_BLOCKING);
    for (const char* entry : {R"("driver_wait": "spin")", R"("driver_wait": 1)"}) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_ERROR_JSON) << entry;
        EXPECT_NE(std::strstr(parsed.m_err.message, "driver_wait"), nullptr)
            << entry << ": " << parsed.m_err.message;
    }
}

// anira::Hard leaves driver_wait unset (std::nullopt), so its contract keeps the platform's
// default; the read-back fills it with the stored strategy, and a set one round-trips.
TEST(AbiDriverWait, TheCxxHardLeavesItUnsetAndReadsTheStoredOneBack) {
    const anira::Hard plain{};
    EXPECT_EQ(plain.driver_wait, std::nullopt);
    EXPECT_EQ(anira::ContractHandle(plain).hard().driver_wait,
              std::optional<anira_wait_strategy>(ANIRA_WAIT_BLOCKING));
    anira::Hard spinning{.host_block_min = 512, .host_block_max = 512, .host_rate = k_rate};
    spinning.driver_wait = ANIRA_WAIT_SPIN_BACKOFF;
    anira::ContractHandle contract(spinning);
    EXPECT_EQ(contract.hard().driver_wait,
              std::optional<anira_wait_strategy>(ANIRA_WAIT_SPIN_BACKOFF));
    contract.hard_driver_wait(ANIRA_WAIT_BLOCKING);
    EXPECT_EQ(contract.hard().driver_wait, std::optional<anira_wait_strategy>(ANIRA_WAIT_BLOCKING));
    EXPECT_THROW(contract.hard_driver_wait(bad_wait(5)), anira::Error);
    // A read-back hard() builds a contract equal to the one it came from.
    EXPECT_EQ(anira::ContractHandle(contract.hard()).hard().driver_wait,
              std::optional<anira_wait_strategy>(ANIRA_WAIT_BLOCKING));
}

// ---- the resolution ----------------------------------------------------------------------------

// Every slot row of the plan report says the handler's driver_wait as the prepare resolved it,
// natively the contract's as it is, whatever the context asked its inference threads to do; a
// native prepare logs nothing about it.
TEST(AbiDriverWait, ThePlanSlotsReportTheHandlersDriverWait) {
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    Handler handler(context, mono_stream_model());
    const anira_log_level previous = anira::get_log_level();
    anira::set_log_level(ANIRA_LOG_INFO);
    anira_test::RecordCollector collector;
    for (const anira_wait_strategy wait : {ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}) {
        SCOPED_TRACE(wait);
        anira::ContractHandle contract = explicit_contract();
        contract.hard_driver_wait(wait);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::vector<uint32_t> waits = reported_waits(handler.m_handler);
        ASSERT_FALSE(waits.empty());
        for (const uint32_t reported : waits) { EXPECT_EQ(reported, static_cast<uint32_t>(wait)); }
    }
    // The contract nobody set: the native default.
    ASSERT_EQ(handler.prepare(explicit_contract()), ANIRA_OK) << handler.m_err.message;
    for (const uint32_t reported : reported_waits(handler.m_handler)) {
        EXPECT_EQ(reported, static_cast<uint32_t>(ANIRA_WAIT_BLOCKING));
    }
    anira::set_log_level(previous);
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "driver_wait", "native"), 0U)
        << "natively nothing is resolved";
#endif
}

// ---- the four combinations ---------------------------------------------------------------------
// The context's strategy (how an idle inference thread waits for work) and the contract's
// driver_wait (how the driver thread waits for a result) in all four combinations, under worker
// execution, each on a core of its own (fresh_core: the context's strategy is the one in
// effect). Counts and orders, never a time to the point: a gate engine holds the chunks, the
// semaphores' call counts (anira::Semaphore::waits, releases) say which primitive the driver
// thread used, and a wait that must end early has a deadline of seconds that a passing run never
// reaches. Each case sets the stream up so its latency is 0 (a driver ratio of 1 at a host rate
// whose hop lasts 10.24 s, a budget of 5 ms): every call's block is the inference of its own
// input, which the call waits for.

namespace {

using anira_test::GateEngine;
using anira_test::ramp;
using Clock = std::chrono::steady_clock;

/// A hop of 512 samples at 50 Hz lasts 10.24 s: a ratio's deadline a passing run never reaches.
constexpr double k_slow_rate = 50.0;

/// Whether every chunk the session formed is done: its completion word set, or the struct free
/// again. The gate's call count alone does not say so: GateEngine counts at the end of its own
/// body, before anira marks the chunk done, so a call made once the count is reached can find its
/// predecessor's chunk still unfinished (under ThreadSanitizer's slowdown, a miss).
bool chunks_done(const anira::SessionElement& session) {
    return std::ranges::all_of(session.m_struct_pool, [](const auto& chunk) {
        return chunk->m_free.load() || chunk->m_completion.done();
    });
}

/// One combination: the context's strategy, then the contract's driver_wait.
struct Combination {
    anira_wait_strategy m_context;
    anira_wait_strategy m_driver;
};

std::string name_of(anira_wait_strategy wait) {
    return wait == ANIRA_WAIT_BLOCKING ? "Blocking" : "SpinBackoff";
}

/// The custom row alone: the gate engine is every handler's only plan.
std::vector<anira_backend_id> custom_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = anira_test::k_custom}};
}

/// The gate engine that counts the inferences inside it, the held ones included.
class EnteringGate : public GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        m_entered.fetch_add(1);
        return GateEngine::process(ctx);
    }

    std::atomic<int> m_entered{0};
};

/// The mono stream on an entering gate, on a fresh core whose one context asks its inference
/// threads for `combination.m_context`, prepared with `combination.m_driver`, the driver ratio
/// `ratio` and a FIXED warm-up of `warmup` inferences (0: none).
struct WaitRig {
    explicit WaitRig(Combination combination, double ratio = 1.0, uint32_t warmup = 0)
        : m_fresh(anira_test::fresh_core())
        , m_context(2, combination.m_context)
        , m_handler(m_context, mono_stream_model(), m_none, {}, m_gate.engine()) {
        anira::ContractHandle contract =
            explicit_contract(k_block, k_slow_rate, ANIRA_MISS_ZEROS, ratio, 5.0, warmup);
        contract.hard_driver_wait(combination.m_driver);
        EXPECT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    anira_handler* h() const { return m_handler.m_handler; }

    /// The semaphore waits and releases of every struct of the session so far.
    uint32_t waits() const {
        uint32_t waits = 0;
        for (const auto& chunk : m_session->m_struct_pool) {
            waits += chunk->m_completion.semaphore().waits();
        }
        return waits;
    }
    uint32_t releases() const {
        uint32_t releases = 0;
        for (const auto& chunk : m_session->m_struct_pool) {
            releases += chunk->m_completion.semaphore().releases();
        }
        return releases;
    }

    ::testing::AssertionResult m_fresh;  ///< first: the core goes before the context is made
    std::vector<anira_backend_id> m_none = custom_only();
    Context m_context;
    EnteringGate m_gate;
    Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<anira::SessionElement> m_session;
};

/// Opens the gate from a thread of its own once the inference threads hold `entered` chunks on
/// it and the driver thread is in its wait: under a BLOCKING driver_wait once a chunk's WAITER
/// bit is set; under SPIN_BACKOFF once the driver thread polled a completion word since the
/// opener was made (CompletionWord::polls, counted). After k_wait_s it opens the gate anyway, and
/// in_time() says false.
class Opener {
public:
    Opener(EnteringGate& gate,
           const anira::SessionElement& session,
           anira_wait_strategy driver,
           int entered)
        : m_polls(anira::CompletionWord::polls())
        , m_thread([this, &gate, &session, driver, entered] {
            const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (Clock::now() < deadline && gate.m_entered.load() < entered) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            const auto waiting = [&] {
                if (driver == ANIRA_WAIT_SPIN_BACKOFF) {
                    return anira::CompletionWord::polls() != m_polls;
                }
                return std::ranges::any_of(session.m_struct_pool, [](const auto& chunk) {
                    return chunk->m_completion.has_waiter();
                });
            };
            while (Clock::now() < deadline && !waiting()) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            m_in_time.store(Clock::now() < deadline);
            gate.m_open.store(true);
        }) {}
    ~Opener() { join(); }
    Opener(const Opener&) = delete;
    Opener& operator=(const Opener&) = delete;
    Opener(Opener&&) = delete;
    Opener& operator=(Opener&&) = delete;

    /// Whether the gate opened for what it waited for, not at k_wait_s (joins the thread).
    bool in_time() {
        join();
        return m_in_time.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_in_time{false};
    uint32_t m_polls;      ///< the process's polls when the opener was made
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// One call over a mono block: the ordinary process, or its twin with `timeout_ms`.
struct Block {
    anira_status m_status = ANIRA_OK;
    size_t m_delivered = 0;
    std::vector<float> m_out;
};

Block process(anira_handler* handler, const std::vector<float>& in, std::optional<double> timeout) {
    Block result;
    result.m_out.assign(in.size(), -1.0F);
    const std::array<const float*, 1> in_planes{in.data()};
    const std::array<float*, 1> out_planes{result.m_out.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, in.size());
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, in.size());
    result.m_status =
        timeout
            ? anira_handler_process_wait(handler,
                                         &in_tensor,
                                         0,
                                         &out_tensor,
                                         0,
                                         &result.m_delivered,
                                         *timeout)
            : anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &result.m_delivered);
    return result;
}

/// A finite timeout a passing run never reaches.
constexpr double k_long_ms = 1000.0 * anira_test::k_wait_s;

class DriverWaitCombination : public ::testing::TestWithParam<Combination> {};

}  // namespace

// A wait that began before its inference completed ends at the completion, for the ordinary
// entry under the ratio and for a twin with a finite timeout alike: the call delivers its block.
// A BLOCKING driver slept on the chunk's semaphore, woken by the completion's one release (or
// by its next slice, for a completion between two slices); a SPIN_BACKOFF driver touched no
// semaphore. The stream then runs on, every block its own inference, which the inference threads
// pick up under the context's strategy (the engine's calls counted).
TEST_P(DriverWaitCombination, AWaitEndsAtTheCompletion) {
    const Combination combination = GetParam();
    WaitRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), 0U) << "the wait covers the inference";
    const bool blocking = combination.m_driver == ANIRA_WAIT_BLOCKING;
    int entered = 0;
    for (const std::optional<double> timeout :
         {std::optional<double>(), std::optional(k_long_ms)}) {
        SCOPED_TRACE(timeout ? "the finite twin" : "the ordinary entry");
        const uint32_t waits = rig.waits();
        const uint32_t releases = rig.releases();
        const uint32_t polls = anira::CompletionWord::polls();
        rig.m_gate.m_open.store(false);
        ++entered;
        Opener opener(rig.m_gate, *rig.m_session, combination.m_driver, entered);
        const Block block = process(rig.h(), ramp(static_cast<size_t>(entered)), timeout);
        EXPECT_TRUE(opener.in_time()) << "the driver thread was in its wait when the gate opened";
        EXPECT_EQ(block.m_status, ANIRA_OK);
        EXPECT_EQ(block.m_out, ramp(static_cast<size_t>(entered))) << "its own inference";
        if (blocking) {
            EXPECT_GT(rig.waits(), waits) << "asleep on the semaphore";
            // One release at most, not exactly one: the wait sleeps in slices (k_wait_slice),
            // and a completion between two of them, after the waiter withdrew its WAITER bit and
            // before it set it again, finds no waiter and releases nothing; the next slice's
            // registration reads DONE (on Windows both ends fall on one timer tick, so it is
            // common there).
            EXPECT_LE(rig.releases(), releases + 1) << "one release at most, for the waiter";
            EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polls nothing";
        } else {
            EXPECT_EQ(rig.waits(), waits) << "a spin touches no semaphore";
            EXPECT_EQ(rig.releases(), releases);
            EXPECT_NE(anira::CompletionWord::polls(), polls) << "the spin polled the word";
        }
    }
    for (size_t block = 3; block <= 16; ++block) {
        const Block result = process(rig.h(), ramp(block), std::nullopt);
        ASSERT_EQ(result.m_status, ANIRA_OK) << block;
        ASSERT_EQ(result.m_out, ramp(block)) << block;
    }
    EXPECT_EQ(rig.m_gate.m_calls.load(), 16) << "every block's inference ran, picked up once";
    if (!blocking) { EXPECT_EQ(rig.waits() + rig.releases(), 0U); }
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A deadline that passes with the inference held is a miss, not a failure: ANIRA_MISSED, nothing
// recorded, under either driver strategy (a BLOCKING one slept on the semaphore until its
// deadline, a SPIN_BACKOFF one touched none). The next call waits for the late inference and its
// own, discards the late samples and delivers its block exactly.
TEST_P(DriverWaitCombination, AMissedDeadlineIsAMissAndTheStreamCatchesUp) {
    const Combination combination = GetParam();
    WaitRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    const Block missed = process(rig.h(), ramp(1), 20.0);
    EXPECT_EQ(missed.m_status, ANIRA_MISSED);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK) << "a miss is not recorded";
    if (combination.m_driver == ANIRA_WAIT_BLOCKING) {
        EXPECT_GT(rig.waits(), 0U) << "asleep on the semaphore until the deadline";
    } else {
        EXPECT_EQ(rig.waits(), 0U) << "a spin touches no semaphore";
    }
    rig.m_gate.m_open.store(true);
    const Block caught_up = process(rig.h(), ramp(2), k_long_ms);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp(2)) << "the late block discarded, this one exact";
}

// ANIRA_WAIT_FOREVER returns with every inference in flight collected, its own included: a push
// formed a chunk the gate holds, and the twin of the next block waits for both (the stream's two
// structs at a latency of 0). Its block is the pushed one's inference.
TEST_P(DriverWaitCombination, ForeverCollectsEveryInference) {
    const Combination combination = GetParam();
    WaitRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    const std::vector<float> pushed = ramp(1);
    const std::array<const float*, 1> planes{pushed.data()};
    const anira_tensor tensor = anira_test::planar_f32(planes.data(), 1, pushed.size());
    ASSERT_EQ(anira_handler_push_data(rig.h(), &tensor, 0), ANIRA_OK);
    Opener opener(rig.m_gate, *rig.m_session, combination.m_driver, 1);
    const Block block = process(rig.h(), ramp(2), ANIRA_WAIT_FOREVER);
    EXPECT_TRUE(opener.in_time());
    EXPECT_EQ(block.m_status, ANIRA_OK);
    EXPECT_EQ(block.m_out, pushed);
    EXPECT_TRUE(rig.m_session->hard_stream().m_time_stamps.empty()) << "nothing left in flight";
    EXPECT_EQ(rig.m_gate.m_calls.load(), 2);
    if (combination.m_driver == ANIRA_WAIT_SPIN_BACKOFF) {
        EXPECT_EQ(rig.waits() + rig.releases(), 0U);
    }
}

// What does not wait calls no semaphore, in any combination: at a driver ratio of 0 a stream of
// ordinary calls, whose chunks complete with nobody waiting, and the nonblocking collection
// (anira_handler_get_available_samples) of chunks the gate holds.
TEST_P(DriverWaitCombination, TheNonWaitingPathCallsNoSemaphore) {
    const Combination combination = GetParam();
    WaitRig rig(combination, /*ratio=*/0.0);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block) << "one block at ratio 0";
    // Each call's inference is done before the next call (no hop is dropped for a struct): the
    // gate counted it, and anira marked its chunk done.
    const auto settled = [&rig](int calls) {
        const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (rig.m_gate.m_calls.load() < calls || !chunks_done(*rig.m_session)) {
            if (Clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    };
    for (size_t block = 1; block <= 16; ++block) {
        const Block result = process(rig.h(), ramp(block), std::nullopt);
        EXPECT_EQ(result.m_status, ANIRA_OK) << block;
        if (block > 1) { EXPECT_EQ(result.m_out, ramp(block - 1)) << block; }
        ASSERT_TRUE(settled(static_cast<int>(block)));
    }
    // The gate holds the next inference while the nonblocking collection looks at it.
    size_t available = 0;
    rig.m_gate.m_open.store(false);
    EXPECT_EQ(process(rig.h(), ramp(17), std::nullopt).m_status, ANIRA_OK);
    EXPECT_EQ(anira_handler_get_available_samples(rig.h(), 0, 0, &available), ANIRA_OK);
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(settled(17));
    EXPECT_EQ(anira_handler_get_available_samples(rig.h(), 0, 0, &available), ANIRA_OK);
    EXPECT_EQ(available, k_block) << "the collection took the held inference once it was done";
    EXPECT_EQ(rig.waits(), 0U);
    EXPECT_EQ(rig.releases(), 0U);
}

// A prepare's warm-up pass waits for its chunks on the preparing thread by the driver_wait and
// completes under every combination; a SPIN_BACKOFF pass touches no semaphore.
TEST_P(DriverWaitCombination, TheWarmUpPassCompletes) {
    const Combination combination = GetParam();
    const WaitRig rig(combination, /*ratio=*/0.0, /*warmup=*/3);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    EXPECT_EQ(rig.m_gate.m_calls.load(), 3) << "the pass ran its three inferences";
    if (combination.m_driver == ANIRA_WAIT_SPIN_BACKOFF) {
        EXPECT_EQ(rig.waits() + rig.releases(), 0U);
    }
}

// The inference threads wait for work by the context's strategy, whatever the driver's: under
// the context's BLOCKING every wait of an idle inference thread is on the run list's semaphore and
// none a backoff, under SPIN_BACKOFF the reverse (InferenceThread::num_blocking_waits,
// num_spin_waits). A pool that ignored the context would fail one of the two.
TEST_P(DriverWaitCombination, TheInferenceThreadsWaitForWorkByTheContextsStrategy) {
    const Combination combination = GetParam();
    const WaitRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    using anira::scheduler::InferenceThread;
    using anira::scheduler::RunList;
    const uint64_t blocking = InferenceThread::num_blocking_waits();
    const uint64_t spinning = InferenceThread::num_spin_waits();
    for (size_t block = 1; block <= 16; ++block) {
        ASSERT_EQ(process(rig.h(), ramp(block), std::nullopt).m_status, ANIRA_OK) << block;
    }
    EXPECT_EQ(rig.m_gate.m_calls.load(), 16) << "the pool ran every block's inference";
    // A wait for work is counted when an idle thread's look finds no job, and the thread that ran
    // the last inference makes that look after it: on a slow machine (the Android emulator) the
    // pool runs every queued inference back to back, each look finding the next one, so the first
    // empty look may come after the inferences are done. The counts are read once it came.
    const auto advanced = [](uint64_t (*count)() noexcept, uint64_t before) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (count() <= before && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        return count() > before;
    };
    if (combination.m_context == ANIRA_WAIT_BLOCKING) {
        EXPECT_TRUE(advanced(&InferenceThread::num_blocking_waits, blocking));
        EXPECT_EQ(InferenceThread::num_spin_waits(), spinning) << "no backoff in a BLOCKING pool";
    } else {
        EXPECT_TRUE(advanced(&InferenceThread::num_spin_waits, spinning));
        EXPECT_EQ(InferenceThread::num_blocking_waits(), blocking)
            << "no semaphore wait in a SPIN_BACKOFF pool";
    }
}

// The warm-up pass of anira_handler_add_variant waits for its chunks on the calling thread by
// the handler's driver_wait and completes under every combination: the new plan's row carries
// its figure. A BLOCKING driver polls no completion word on the way, prepare's pass included.
TEST_P(DriverWaitCombination, AnAddsMeasurementCompletes) {
    const Combination combination = GetParam();
    const uint32_t polls = anira::CompletionWord::polls();
    const WaitRig rig(combination, /*ratio=*/0.0, /*warmup=*/3);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(rig.m_gate.m_calls.load(), 3);
    // Another file of the engine: a model of its own, whose figure no earlier pass measured.
    anira::ModelConfig variant;
    variant.add_model_path(anira_test::k_custom, "custom-processor-variant");
    variant.max_instances(2);
    variant.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    variant.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.h(), variant.native(), &index, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(index, 1U);
    EXPECT_EQ(rig.m_gate.m_calls.load(), 6) << "the add's pass ran its three inferences";
    const anira_plan_report* report = anira_handler_plan_report(rig.h());
    ASSERT_EQ(anira_plan_report_num_plans(report), 2U);
    std::array<anira_plan_info, 2> rows{};
    uint32_t count = 2;
    ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    EXPECT_EQ(rows[1].variant, 1U);
    EXPECT_EQ(rows[1].warmup_iterations, 3U);
    EXPECT_EQ(rows[1].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_FIXED));
    if (combination.m_driver == ANIRA_WAIT_BLOCKING) {
        EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polls nothing";
    }
}

// The non-real-time mode (InferenceManager::set_non_realtime, the 2.x class's set_non_realtime)
// collects every inference without limit by the driver_wait: an ordinary call whose chunk the
// gate holds returns once it completed, with nothing left in flight. BLOCKING sleeps on the
// semaphore (polls nothing), SPIN_BACKOFF polls (touches no semaphore). The wait is not exempt
// from RealtimeSanitizer, inside a nonblocking entry: the call runs under RtsanDisabled.
TEST_P(DriverWaitCombination, TheNonRealTimeModeCollectsEveryInference) {
    const Combination combination = GetParam();
    WaitRig rig(combination, /*ratio=*/0.0);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_handler.m_handler->m_manager->set_non_realtime(true);
    const uint32_t polls = anira::CompletionWord::polls();
    rig.m_gate.m_open.store(false);
    Opener opener(rig.m_gate, *rig.m_session, combination.m_driver, 1);
    const Block block = [&] {
        const anira_test::RtsanDisabled waiting_without_limit;
        return process(rig.h(), ramp(1), std::nullopt);
    }();
    EXPECT_TRUE(opener.in_time()) << "the driver thread was in its wait when the gate opened";
    EXPECT_EQ(block.m_status, ANIRA_OK);
    EXPECT_TRUE(rig.m_session->hard_stream().m_time_stamps.empty()) << "nothing left in flight";
    EXPECT_EQ(rig.m_gate.m_calls.load(), 1);
    if (combination.m_driver == ANIRA_WAIT_BLOCKING) {
        EXPECT_GT(rig.waits(), 0U);
        EXPECT_EQ(anira::CompletionWord::polls(), polls);
    } else {
        EXPECT_EQ(rig.waits() + rig.releases(), 0U);
        EXPECT_NE(anira::CompletionWord::polls(), polls);
    }
    rig.m_handler.m_handler->m_manager->set_non_realtime(false);
}

INSTANTIATE_TEST_SUITE_P(
    ContextTimesDriver,
    DriverWaitCombination,
    ::testing::Values(Combination{ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_SPIN_BACKOFF},
                      Combination{ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING},
                      Combination{ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF},
                      Combination{ANIRA_WAIT_BLOCKING, ANIRA_WAIT_BLOCKING}),
    [](const ::testing::TestParamInfo<Combination>& info) {
        return "Context" + name_of(info.param.m_context) + "Driver" + name_of(info.param.m_driver);
    });

// ---- the four combinations under hybrid --------------------------------------------------------
// The same four combinations under hybrid execution (#260): a call of four hops on a pool of
// three, every chunk but the first offered to the inference threads, which those threads pick up by
// the context's strategy; the driver thread waits for the helpers' chunks its block needs by the
// contract's driver_wait, the ordinary entry by the ratio (0.5 of a 40.96 s block at 50 Hz), a twin
// by its timeout. A gate holds one helper's chunk (the driver thread's first chunk waits until a
// helper has entered, so that one does), and opens it once the driver thread waits for it.

namespace {

/// A call of four hops.
constexpr uint32_t k_hybrid_call = 4 * k_block;

/// The gate engine for a hybrid stream: the driver thread's own calls (on the handler's own
/// executor) are never held, but the first of an armed call waits until a helper's call has
/// entered; the next helper's call (on a shared slot) after arming is held while the gate is
/// closed. Every hold is bounded by k_wait_s. No real-time flag: the driver thread's calls run
/// outside RealtimeSanitizer's scope, so its bounded hold may sleep.
class HelperGate : public EnteringGate {
public:
    /// The next own call waits for one more helper's call, and the next helper's call is held.
    void arm() noexcept {
        m_target.store(m_entered.load() + 1);
        m_own_waits.store(true);
        m_hold_next.store(true);
        m_open.store(false);
    }

    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        const auto bounded = [](const auto& condition) {
            const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (!condition() && Clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        };
        if ((ctx.flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U) {
            if (m_own_waits.exchange(false)) {
                bounded([this] { return m_entered.load() >= m_target.load(); });
            }
        } else {
            m_entered.fetch_add(1);
            if (m_hold_next.exchange(false)) {
                bounded([this] { return m_open.load(); });
            }
        }
        const anira_status status = run(ctx);
        m_calls.fetch_add(1);
        return status;
    }

private:
    std::atomic<bool> m_own_waits{false};
    std::atomic<bool> m_hold_next{false};
    std::atomic<int> m_target{0};
};

/// The mono stream of three shared slots on a helper gate, on a fresh core whose one context of
/// three inference threads asks them for `combination.m_context`, prepared hybrid with
/// `combination.m_driver` and the driver ratio `ratio` over calls of four hops at 50 Hz (an
/// explicit 5 ms budget: every call's batch fits, the latency is 0).
struct HybridRig {
    explicit HybridRig(Combination combination, double ratio = 0.5)
        : m_fresh(anira_test::fresh_core())
        , m_context(3, combination.m_context)
        , m_handler(m_context, mono_stream_model(k_block, 3), m_none, {}, m_gate.engine()) {
        anira::ContractHandle contract =
            explicit_contract(k_hybrid_call, k_slow_rate, ANIRA_MISS_ZEROS, ratio, 5.0, 0);
        contract.hard_driver_wait(combination.m_driver);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        EXPECT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(m_handler.m_handler), ANIRA_EXECUTION_HYBRID);
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    anira_handler* h() const { return m_handler.m_handler; }

    uint32_t waits() const {
        uint32_t waits = 0;
        for (const auto& chunk : m_session->m_struct_pool) {
            waits += chunk->m_completion.semaphore().waits();
        }
        return waits;
    }
    uint32_t releases() const {
        uint32_t releases = 0;
        for (const auto& chunk : m_session->m_struct_pool) {
            releases += chunk->m_completion.semaphore().releases();
        }
        return releases;
    }

    ::testing::AssertionResult m_fresh;  ///< first: the core goes before the context is made
    std::vector<anira_backend_id> m_none = custom_only();
    Context m_context;
    HelperGate m_gate;
    Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<anira::SessionElement> m_session;
};

/// A hybrid call's block: k_hybrid_call samples of a ramp that starts at block `index`.
std::vector<float> hybrid_block(size_t index) {
    return anira_test::ramp(index, k_hybrid_call);
}

class HybridDriverWaitCombination : public ::testing::TestWithParam<Combination> {};

}  // namespace

// A wait for a helper's chunk ends at its completion, for the ordinary entry under the ratio and
// for a twin with a finite timeout alike: the call delivers its block. A BLOCKING driver slept on
// a chunk's semaphore, woken by a release; a SPIN_BACKOFF driver polled and touched no semaphore.
TEST_P(HybridDriverWaitCombination, AWaitEndsAtTheHelpersCompletion) {
    const Combination combination = GetParam();
    HybridRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), 0U) << "the batch fits half a call";
    const bool blocking = combination.m_driver == ANIRA_WAIT_BLOCKING;
    size_t index = 0;
    for (const std::optional<double> timeout :
         {std::optional<double>(), std::optional(k_long_ms)}) {
        SCOPED_TRACE(timeout ? "the finite twin" : "the ordinary entry");
        const uint32_t waits = rig.waits();
        const uint32_t releases = rig.releases();
        const uint32_t polls = anira::CompletionWord::polls();
        rig.m_gate.arm();
        Opener opener(rig.m_gate,
                      *rig.m_session,
                      combination.m_driver,
                      rig.m_gate.m_entered.load() + 1);
        const Block block = process(rig.h(), hybrid_block(++index), timeout);
        EXPECT_TRUE(opener.in_time()) << "the driver thread waited for the held helper chunk";
        EXPECT_EQ(block.m_status, ANIRA_OK);
        EXPECT_EQ(block.m_out, hybrid_block(index)) << "its own inferences";
        if (blocking) {
            EXPECT_GT(rig.waits(), waits) << "asleep on the semaphore";
            // A release only for a waiter that slept, and none at all for a completion between
            // two of the wait's slices (k_wait_slice), which finds no waiter registered; the next
            // slice's registration reads DONE.
            EXPECT_LE(rig.releases() - releases, rig.waits() - waits)
                << "a release without a sleeping waiter";
            EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polls nothing";
        } else {
            EXPECT_EQ(rig.waits(), waits) << "a spin touches no semaphore";
            EXPECT_EQ(rig.releases(), releases);
            EXPECT_NE(anira::CompletionWord::polls(), polls) << "the spin polled the word";
        }
    }
    EXPECT_GE(rig.m_gate.m_entered.load(), 2) << "helpers ran chunks of both calls";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// A twin's deadline that passes with a helper's chunk held is a miss, not a failure:
// ANIRA_MISSED, nothing recorded, under either driver strategy. The chunk is held until the call
// has returned. The twin's timeout, 1 s, lies past the point where the driver thread begins to
// wait: behind its own first chunk, which waits until a helper's has entered (a timer tick or two
// where a sleep ends on one, 15.6 ms on Windows; a timeout of 20 ms passed before it there). So it
// waits into the deadline: a BLOCKING driver asleep on the chunk's semaphore, a SPIN_BACKOFF one
// polling the word. Once the chunk is done, the next call discards the late samples and delivers
// its block exactly.
TEST_P(HybridDriverWaitCombination, AMissedDeadlineIsAMissAndTheStreamCatchesUp) {
    constexpr double k_miss_ms = 1000.0;
    const Combination combination = GetParam();
    HybridRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.arm();
    const uint32_t polls = anira::CompletionWord::polls();
    const Block missed = process(rig.h(), hybrid_block(1), k_miss_ms);
    EXPECT_EQ(missed.m_status, ANIRA_MISSED);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK) << "a miss is not recorded";
    if (combination.m_driver == ANIRA_WAIT_BLOCKING) {
        EXPECT_GT(rig.waits(), 0U) << "asleep on the semaphore until the deadline";
        EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polls nothing";
    } else {
        EXPECT_EQ(rig.waits(), 0U) << "a spin touches no semaphore";
        EXPECT_NE(anira::CompletionWord::polls(), polls) << "the spin polled until the deadline";
    }
    rig.m_gate.m_open.store(true);
    const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (rig.m_gate.m_calls.load() < 4 && Clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    const Block caught_up = process(rig.h(), hybrid_block(2), k_long_ms);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, hybrid_block(2)) << "the late block discarded, this one exact";
}

// ANIRA_WAIT_FOREVER waits for every chunk in flight, the held helper's chunk included, and
// returns with nothing left in flight.
TEST_P(HybridDriverWaitCombination, ForeverCollectsEveryChunk) {
    const Combination combination = GetParam();
    HybridRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.arm();
    Opener opener(rig.m_gate, *rig.m_session, combination.m_driver, 1);
    const Block block = process(rig.h(), hybrid_block(1), ANIRA_WAIT_FOREVER);
    EXPECT_TRUE(opener.in_time());
    EXPECT_EQ(block.m_status, ANIRA_OK);
    EXPECT_EQ(block.m_out, hybrid_block(1));
    EXPECT_TRUE(rig.m_session->hard_stream().m_time_stamps.empty()) << "nothing left in flight";
    EXPECT_EQ(rig.m_gate.m_calls.load(), 4);
    if (combination.m_driver == ANIRA_WAIT_SPIN_BACKOFF) {
        EXPECT_EQ(rig.waits() + rig.releases(), 0U);
    }
}

// What does not wait calls no semaphore, in any combination: at a driver ratio of 0 a hybrid call
// never waits (the latency holds one call more), and the chunks its helpers took are collected by
// a later call through the completion words alone.
TEST_P(HybridDriverWaitCombination, TheNonWaitingPathCallsNoSemaphore) {
    const Combination combination = GetParam();
    const HybridRig rig(combination, /*ratio=*/0.0);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_hybrid_call) << "one call at ratio 0";
    for (size_t index = 1; index <= 16; ++index) {
        const Block result = process(rig.h(), hybrid_block(index), std::nullopt);
        EXPECT_EQ(result.m_status, ANIRA_OK) << index;
        if (index > 1) { EXPECT_EQ(result.m_out, hybrid_block(index - 1)) << index; }
        // Each call's chunks are done before the next call (nothing races the next block): the
        // gate counted them, and anira marked them done.
        const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while ((rig.m_gate.m_calls.load() < static_cast<int>(4 * index) ||
                !chunks_done(*rig.m_session)) &&
               Clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    EXPECT_EQ(rig.waits(), 0U);
    EXPECT_EQ(rig.releases(), 0U);
}

// The inference threads pick a hybrid call's offers up by the context's strategy: under the
// context's BLOCKING every wait of an idle inference thread is on the run list's semaphore,
// under SPIN_BACKOFF a backoff, and offers are served either way.
TEST_P(HybridDriverWaitCombination, TheInferenceThreadsTakeOffersByTheContextsStrategy) {
    const Combination combination = GetParam();
    HybridRig rig(combination);
    ASSERT_TRUE(rig.m_fresh);
    ASSERT_NE(rig.m_session, nullptr);
    using anira::scheduler::InferenceThread;
    using anira::scheduler::RunList;
    const uint64_t blocking = InferenceThread::num_blocking_waits();
    const uint64_t spinning = InferenceThread::num_spin_waits();
    const uint64_t served = RunList::num_offers_served();
    for (size_t index = 1; index <= 16; ++index) {
        if (index == 1) {
            rig.m_gate.arm();
            rig.m_gate.m_open.store(true);  // the helper is not held: its call only enters
        }
        const Block result = process(rig.h(), hybrid_block(index), k_long_ms);
        ASSERT_EQ(result.m_status, ANIRA_OK) << index;
        ASSERT_EQ(result.m_out, hybrid_block(index)) << index;
    }
    EXPECT_EQ(rig.m_gate.m_calls.load(), 64) << "every chunk ran once";
    EXPECT_GT(RunList::num_offers_served(), served) << "a helper took a chunk";
    if (combination.m_context == ANIRA_WAIT_BLOCKING) {
        EXPECT_GT(InferenceThread::num_blocking_waits(), blocking);
        EXPECT_EQ(InferenceThread::num_spin_waits(), spinning) << "no backoff in a BLOCKING pool";
    } else {
        EXPECT_GT(InferenceThread::num_spin_waits(), spinning);
        EXPECT_EQ(InferenceThread::num_blocking_waits(), blocking)
            << "no semaphore wait in a SPIN_BACKOFF pool";
    }
}

INSTANTIATE_TEST_SUITE_P(
    ContextTimesDriver,
    HybridDriverWaitCombination,
    ::testing::Values(Combination{ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_SPIN_BACKOFF},
                      Combination{ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING},
                      Combination{ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF},
                      Combination{ANIRA_WAIT_BLOCKING, ANIRA_WAIT_BLOCKING}),
    [](const ::testing::TestParamInfo<Combination>& info) {
        return "Context" + name_of(info.param.m_context) + "Driver" + name_of(info.param.m_driver);
    });
