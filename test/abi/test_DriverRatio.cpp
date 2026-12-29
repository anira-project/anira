// The Hard contract's driver_ratio (#264): the share of each host block's period the driver thread
// may spend on inference, waiting for it. Its surface (the C setter and getter, the contract file's
// key, anira::Hard, ANIRA_DRIVER_RATIO_AUTO), what a prepare resolves it to
// (anira_handler_get_driver_ratio), the latency sized with the resolved value, the 2.x key
// blocking_ratio mapped onto it, the ordinary entries' wait under a ratio above 0, and the _wait
// twins' refusal of a negative timeout other than ANIRA_WAIT_FOREVER. The ordinary entries' wait
// runs outside RealtimeSanitizer's scope, so these cases run under RTSan as well.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../support/log_record_collector.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/SessionElement.h"
#include "utils/Logger.h"

namespace {

using anira_test::Context;
using anira_test::explicit_contract;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_rate;
using anira_test::mono_stream_model;

constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();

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

    double ratio() const {
        double ratio = 0.25;
        EXPECT_EQ(anira_contract_hard_driver_ratio(m_contract, &ratio), ANIRA_OK);
        return ratio;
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

/// A version 2 document of the custom row whose inference_config carries `entry`.
std::string v2_document(const std::string& entry) {
    std::string text = R"({ "inference_config": {
    "model_data": [ { "model_path": "placeholder", "inference_backend": "CUSTOM" } ],
    "tensor_shape": [ { "input_shape": [1, 1, 512], "output_shape": [1, 1, 512] } ],
    "processing_spec": { "preprocess_input_channels": [1], "postprocess_output_channels": [1],
                         "preprocess_input_size": [512], "postprocess_output_size": [512] },
    "max_inference_time": 5.0)";
    if (!entry.empty()) { text += ", " + entry; }
    return text + " } }";
}

}  // namespace

// ---- the surface -------------------------------------------------------------------------------

TEST(AbiDriverRatio, TheSetterTakesAutoOrAShareFromZeroToOne) {
    const HardContract hard;
    EXPECT_EQ(hard.ratio(), ANIRA_DRIVER_RATIO_AUTO) << "never set: the default, as stored";
    for (const double ratio : {0.0, 0.5, 1.0, ANIRA_DRIVER_RATIO_AUTO}) {
        EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, ratio), ANIRA_OK) << ratio;
        EXPECT_EQ(hard.ratio(), ratio) << "the getter returns what was stored";
    }
    ASSERT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, 0.5), ANIRA_OK);
    for (const double ratio : {-0.5, 1.5, -2.0, k_nan, std::numeric_limits<double>::infinity()}) {
        EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, ratio),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << ratio;
        EXPECT_EQ(hard.ratio(), 0.5) << "a refusal stores nothing";
    }
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(nullptr, 0.5), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract* async = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_async(&async, &err), ANIRA_OK) << err.message;
    double ratio = 0.0;
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(async, 0.5), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_driver_ratio(async, &ratio), ANIRA_ERROR_WRONG_CONTRACT);
    anira_contract_destroy(async);
}

TEST(AbiDriverRatio, AContractFileSaysAutoOrAShare) {
    const auto ratio_of = [](const std::string& entry) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_OK) << entry << ": " << parsed.m_err.message;
        double ratio = 0.25;
        if (parsed.m_contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_driver_ratio(parsed.m_contract, &ratio), ANIRA_OK);
        }
        return ratio;
    };
    EXPECT_EQ(ratio_of(""), ANIRA_DRIVER_RATIO_AUTO) << "no key: the default";
    EXPECT_EQ(ratio_of(R"("driver_ratio": "auto")"), ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 0)"), 0.0);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 0.25)"), 0.25);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 1)"), 1.0);

    for (const char* entry : {R"("driver_ratio": 1.5)",
                              R"("driver_ratio": -0.5)",
                              R"("driver_ratio": -1)",
                              R"("driver_ratio": "fast")",
                              R"("driver_ratio": true)"}) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_ERROR_JSON) << entry;
        EXPECT_NE(std::strstr(parsed.m_err.message, "driver_ratio"), nullptr)
            << entry << ": " << parsed.m_err.message;
    }
    // The alpha's key is refused, and the message names the one that replaced it.
    const Parsed renamed(hard_file(R"("wait_ratio": 0.5)"));
    EXPECT_EQ(renamed.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(renamed.m_err.message, "\"driver_ratio\""), nullptr)
        << renamed.m_err.message;
}

TEST(AbiDriverRatio, TheCxxHardDefaultsToAutoAndRoundTrips) {
    const anira::Hard plain{};
    EXPECT_EQ(plain.driver_ratio, ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(anira::ContractHandle(plain).hard().driver_ratio, ANIRA_DRIVER_RATIO_AUTO);
    anira::Hard half{.host_block_min = 512, .host_block_max = 512, .host_rate = k_rate};
    half.driver_ratio = 0.5;
    anira::ContractHandle contract(half);
    EXPECT_EQ(contract.hard().driver_ratio, 0.5);
    contract.hard_driver_ratio(1.0);
    EXPECT_EQ(contract.hard().driver_ratio, 1.0);
    EXPECT_THROW(contract.hard_driver_ratio(1.5), anira::Error);
    EXPECT_EQ(contract.hard().driver_ratio, 1.0);
}

// ---- the resolution ----------------------------------------------------------------------------

// The handler's getter answers what the last prepare resolved: an explicit share as it is, AUTO
// as 0 under worker execution, and ANIRA_DRIVER_RATIO_AUTO while unprepared.
TEST(AbiDriverRatio, PrepareResolvesAutoToZeroUnderWorker) {
    EXPECT_EQ(anira_handler_get_driver_ratio(nullptr), ANIRA_DRIVER_RATIO_AUTO);
    const Context context;
    Handler handler(context, mono_stream_model());
    anira_handler* h = handler.m_handler;
    EXPECT_EQ(anira_handler_get_driver_ratio(h), ANIRA_DRIVER_RATIO_AUTO) << "unprepared";

    ASSERT_EQ(handler.prepare(
                  explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ANIRA_DRIVER_RATIO_AUTO)),
              ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(anira_handler_get_driver_ratio(h), 0.0) << "AUTO under worker";
    for (const double ratio : {0.0, 0.25, 1.0}) {
        ASSERT_EQ(handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ratio)),
                  ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_driver_ratio(h), ratio) << "an explicit share as it is";
    }
    // A refused prepare (the host blocks left unset) leaves the handler unprepared: AUTO again.
    EXPECT_EQ(handler.prepare(anira::ContractHandle(anira::Hard{})), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(anira_handler_get_driver_ratio(h), ANIRA_DRIVER_RATIO_AUTO);
}

TEST(AbiDriverRatio, TheCxxHandlerAnswersTheResolvedRatio) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = mono_stream_model();
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model, {});
    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.get_driver_ratio(), ANIRA_DRIVER_RATIO_AUTO) << "unprepared";
    anira::Hard hard{.host_block_min = static_cast<double>(k_block),
                     .host_block_max = static_cast<double>(k_block),
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    static_cast<void>(handler.prepare(hard));
    EXPECT_EQ(handler.get_driver_ratio(), 0.0) << "AUTO under worker";
    hard.driver_ratio = 0.75;
    static_cast<void>(handler.prepare(hard));
    EXPECT_EQ(handler.get_driver_ratio(), 0.75);
}

// The latency calculation's beta is the resolved ratio: AUTO sizes as 0, and a share that covers
// the inference time takes the hop of waiting out of the latency. 5 ms and the pickup margin
// (0.1 ms; Windows: 4.6 ms and 0.5 ms) at 48 kHz are 0.48 of a 512-sample hop: at 0 the result
// is collected one callback later (one block of latency), at 0.5 or 1 in the callback that
// submitted it.
TEST(AbiDriverRatio, TheLatencyIsSizedWithTheResolvedRatio) {
    const Context context;
    const double budget_ms = anira_test::by_pickup(anira_test::k_default_wait, 5.0, 4.6);
    const auto latency_at = [&](double ratio) {
        Handler handler(context, mono_stream_model());
        EXPECT_EQ(
            handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ratio, budget_ms)),
            ANIRA_OK)
            << handler.m_err.message;
        return anira_handler_get_latency(handler.m_handler, 0);
    };
    EXPECT_EQ(latency_at(ANIRA_DRIVER_RATIO_AUTO), k_block);
    EXPECT_EQ(latency_at(0.0), k_block);
    EXPECT_EQ(latency_at(0.5), 0U);
    EXPECT_EQ(latency_at(1.0), 0U);
}

// ---- the 2.x blocking_ratio
// ----------------------------------------------------------------------

// A version 2 document's blocking_ratio is the legacy contract's driver_ratio one-to-one up to 1;
// a larger one is clamped to 1 with a Warning, and a document without the key keeps the default.
TEST(AbiDriverRatio, TheTwoXBlockingRatioMapsOneToOneUpToOne) {
    const auto legacy_ratio = [](const std::string& entry) {
        const Parsed parsed(v2_document(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_SUCCESS_UPGRADED) << entry << ": " << parsed.m_err.message;
        double ratio = 0.75;
        if (parsed.m_contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_driver_ratio(parsed.m_contract, &ratio), ANIRA_OK);
        }
        return ratio;
    };
    EXPECT_EQ(legacy_ratio(""), ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 0)"), 0.0);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 0.25)"), 0.25);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 1)"), 1.0);
    const anira_log_level previous = anira::get_log_level();
    anira::set_log_level(ANIRA_LOG_WARNING);
    {
        anira_test::RecordCollector collector;
        EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 1.5)"), 1.0) << "clamped";
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector, "clamped to 1", "native"), 1U);
#endif
    }
    anira::set_log_level(previous);
    const Parsed negative(v2_document(R"("blocking_ratio": -0.5)"));
    EXPECT_EQ(negative.m_status, ANIRA_ERROR_JSON);
}

// ---- the ordinary entry's wait -----------------------------------------------------------------
// Under a resolved driver ratio above 0 the ordinary process and pop entries wait for the call's
// block (the block rule) up to the ratio's share of the block's period, from the call's start; at
// 0 they never wait. Counts and orders: a gate engine holds the chunks, the semaphore's call
// counts (anira::Semaphore::waits) say whether a call slept (a ratio above 0 sleeps on the
// chunk's semaphore), and a chunk that must be waited for is released by a thread of its own once
// the driver thread registered as its waiter. A wait that must end early has a deadline of
// seconds, which a passing run never reaches.

namespace {

using anira_test::GateEngine;
using anira_test::ramp;
using Clock = std::chrono::steady_clock;

/// The custom row alone: the gate engine is every handler's only plan.
std::vector<anira_backend_id> custom_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = anira_test::k_custom}};
}

/// The semaphore waits of every struct of the session so far.
uint32_t semaphore_waits(const anira::SessionElement& session) {
    uint32_t waits = 0;
    for (const auto& chunk : session.m_struct_pool) {
        waits += chunk->m_completion.semaphore().waits();
    }
    return waits;
}

/// Waits until every chunk the session formed is done; false after k_wait_s.
bool settle(const anira::SessionElement& session) {
    const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!std::ranges::all_of(session.m_struct_pool, [](const auto& chunk) {
        return chunk->m_free.load() || chunk->m_completion.done();
    })) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// Opens the gate from a thread of its own once the driver thread registered as the waiter of a
/// chunk of the session; after k_wait_s it opens the gate anyway.
class OpenOnWaiter {
public:
    OpenOnWaiter(GateEngine& gate, const anira::SessionElement& session)
        : m_thread([this, &gate, &session] {
            const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
            while (Clock::now() < deadline) {
                for (const auto& chunk : session.m_struct_pool) {
                    if (chunk->m_completion.has_waiter()) {
                        m_saw_waiter.store(true);
                        gate.m_open.store(true);
                        return;
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            gate.m_open.store(true);
        }) {}
    ~OpenOnWaiter() { join(); }
    OpenOnWaiter(const OpenOnWaiter&) = delete;
    OpenOnWaiter& operator=(const OpenOnWaiter&) = delete;
    OpenOnWaiter(OpenOnWaiter&&) = delete;
    OpenOnWaiter& operator=(OpenOnWaiter&&) = delete;

    /// Whether the gate opened for a waiter (joins the thread).
    bool saw_waiter() {
        join();
        return m_saw_waiter.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_saw_waiter{false};
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// One ordinary process call over a mono block.
struct Block {
    anira_status m_status = ANIRA_OK;
    size_t m_delivered = 0;
    std::vector<float> m_out;
};

Block process(anira_handler* handler, const std::vector<float>& in) {
    Block result;
    result.m_out.assign(in.size(), -1.0F);
    const std::array<const float*, 1> in_planes{in.data()};
    const std::array<float*, 1> out_planes{result.m_out.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, in.size());
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, in.size());
    result.m_status =
        anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &result.m_delivered);
    return result;
}

/// The mono stream on a gate engine, prepared under an explicit contract of one hop's block at
/// `host_rate`, the budget `budget_ms` and the driver ratio `ratio`.
struct RatioRig {
    RatioRig(double host_rate, double budget_ms, double ratio, uint32_t threads = 2)
        : m_context(threads)
        , m_handler(m_context, mono_stream_model(), m_none, {}, m_gate.engine()) {
        EXPECT_EQ(m_handler.prepare(
                      explicit_contract(k_block, host_rate, ANIRA_MISS_ZEROS, ratio, budget_ms)),
                  ANIRA_OK)
            << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    anira_handler* h() const { return m_handler.m_handler; }
    /// The calls the ordinary entries sent to the driver ratio's wait (the manager's seam).
    uint64_t ratio_waits() const { return m_handler.m_handler->m_manager->ratio_waits(); }

    std::vector<anira_backend_id> m_none = custom_only();
    Context m_context;
    GateEngine m_gate;
    Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<anira::SessionElement> m_session;
};

/// A hop of 512 samples at 50 Hz lasts 10.24 s: a ratio's deadline a passing run never reaches,
/// and a 5 ms budget is 0.0005 of the hop, so the latency is one block at 0 and none above it.
constexpr double k_slow_rate = 50.0;

}  // namespace

// The latency at a ratio above 0 counts on the ordinary entry's wait: none at all here, so every
// block is the inference of the call's own input, and every call waits for it and delivers it
// exactly, never a miss. The same handler at 0 has a block of latency instead.
TEST(AbiDriverRatio, AtARatioTheOrdinaryEntryDeliversTheBlockItsLatencyCountsOn) {
    RatioRig rig(k_slow_rate, 5.0, 1.0);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), 0U) << "the wait covers the inference";
    for (size_t block = 0; block < 64; ++block) {
        const Block result = process(rig.h(), ramp(block + 1));
        ASSERT_EQ(result.m_status, ANIRA_OK) << "block " << block << ": no miss";
        ASSERT_EQ(result.m_out, ramp(block + 1)) << "block " << block << ": its own inference";
    }
    EXPECT_EQ(rig.ratio_waits(), 64U) << "every call took the ratio's wait";
    // A held chunk is the wait's: the call registers as its waiter and delivers once it is done.
    rig.m_gate.m_open.store(false);
    OpenOnWaiter opener(rig.m_gate, *rig.m_session);
    const Block held = process(rig.h(), ramp(65));
    EXPECT_TRUE(opener.saw_waiter()) << "the ordinary entry waited for its block";
    EXPECT_EQ(held.m_status, ANIRA_OK);
    EXPECT_EQ(held.m_out, ramp(65));
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);

    const RatioRig wait_free(k_slow_rate, 5.0, 0.0);
    EXPECT_EQ(anira_handler_get_latency(wait_free.h(), 0), k_block) << "one block at ratio 0";
}

// At ratio 0, and with the ratio left to AUTO (0 under worker), the ordinary entry never waits:
// a held chunk its block needs is a miss at once, no semaphore is called, and no call takes the
// ratio's wait (the counted seam: a gate that let a ratio of 0 through would count here, even
// where its wait ended at once).
TEST(AbiDriverRatio, AtZeroTheOrdinaryEntryNeverWaits) {
    for (const double ratio : {0.0, ANIRA_DRIVER_RATIO_AUTO}) {
        SCOPED_TRACE(ratio);
        RatioRig rig(k_slow_rate, 5.0, ratio);
        ASSERT_NE(rig.m_session, nullptr);
        const Block priming = process(rig.h(), ramp(1));
        EXPECT_EQ(priming.m_status, ANIRA_OK);
        anira_test::expect_all(priming.m_out, 0.0F, "the priming block");
        ASSERT_TRUE(settle(*rig.m_session));
        rig.m_gate.m_open.store(false);
        EXPECT_EQ(process(rig.h(), ramp(2)).m_status, ANIRA_OK) << "chunk 0, done";
        const auto start = Clock::now();
        EXPECT_EQ(process(rig.h(), ramp(3)).m_status, ANIRA_MISSED) << "chunk 1, held";
        EXPECT_LT(Clock::now() - start, std::chrono::seconds(5)) << "no wait for the held chunk";
        EXPECT_EQ(semaphore_waits(*rig.m_session), 0U);
        EXPECT_EQ(rig.ratio_waits(), 0U) << "no call took the ratio's wait";
        rig.m_gate.m_open.store(true);
    }
}

// A ratio's deadline counts from the call's start: a held chunk the block needs is waited for and
// missed at the deadline (ANIRA_MISSED, nothing recorded); the next call waits until the ring
// holds the late samples the catch-up discards and its own block, and delivers it exactly. The
// hop lasts 1 s at 512 Hz and the budget is 750 ms, 0.75 of it: at ratio 0.5 the latency is one
// block, and the deadline 0.5 s.
TEST(AbiDriverRatio, TheOrdinaryEntryMissesAtTheRatiosDeadlineAndCatchesUp) {
    RatioRig rig(512.0, 750.0, 0.5);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), k_block) << "the case needs one block";
    const anira::SessionElement& session = *rig.m_session;

    const Block priming = process(rig.h(), ramp(1));
    ASSERT_EQ(priming.m_status, ANIRA_OK);
    ASSERT_TRUE(settle(session));
    rig.m_gate.m_open.store(false);
    const uint32_t waits = semaphore_waits(session);
    const Block first = process(rig.h(), ramp(2));
    EXPECT_EQ(first.m_status, ANIRA_OK);
    EXPECT_EQ(first.m_out, ramp(1)) << "chunk 0, done before the call";
    EXPECT_EQ(semaphore_waits(session), waits) << "a deliverable block waits for nothing";

    const auto start = Clock::now();
    const Block missed = process(rig.h(), ramp(3));
    EXPECT_EQ(missed.m_status, ANIRA_MISSED) << "its block is the held chunk";
    EXPECT_GE(Clock::now() - start, std::chrono::milliseconds(400)) << "it waited to the deadline";
    EXPECT_GT(semaphore_waits(session), waits);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK) << "a miss is not recorded";

    OpenOnWaiter opener(rig.m_gate, session);
    const Block caught_up = process(rig.h(), ramp(4));
    EXPECT_TRUE(opener.saw_waiter()) << "the call waited for the late chunk";
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp(3)) << "the late block discarded, this one exact";
}

// A call that requests no Streamed output never waits in an ordinary entry, whatever the ratio
// (QH27): a push, a multi form that pops nothing and a pop of 0 samples return at once with the
// gate held, and no semaphore is called; a later call collects their chunks.
TEST(AbiDriverRatio, ACallThatRequestsNoStreamedOutputNeverWaits) {
    RatioRig rig(k_slow_rate, 5.0, 1.0);
    ASSERT_NE(rig.m_session, nullptr);
    const anira::SessionElement& session = *rig.m_session;
    rig.m_gate.m_open.store(false);
    const std::vector<float> pushed = ramp(1);
    const std::array<const float*, 1> planes{pushed.data()};
    const anira_tensor push_tensor = anira_test::planar_f32(planes.data(), 1, k_block);
    const anira_tensor nothing = anira_test::empty_planar_f32(1);
    const auto start = Clock::now();
    EXPECT_EQ(anira_handler_push_data(rig.h(), &push_tensor, 0), ANIRA_OK);
    std::array<size_t, 1> delivered{7};
    EXPECT_EQ(anira_handler_process_multi(rig.h(), &push_tensor, 1, &nothing, 1, delivered.data()),
              ANIRA_OK);
    EXPECT_EQ(delivered[0], 0U);
    EXPECT_EQ(anira_handler_pop_data_multi(rig.h(), &nothing, 1, delivered.data()), ANIRA_OK);
    EXPECT_LT(Clock::now() - start, std::chrono::seconds(5)) << "none of them waited";
    EXPECT_EQ(semaphore_waits(session), 0U);
    EXPECT_EQ(rig.ratio_waits(), 0U) << "none took the ratio's wait";
    EXPECT_EQ(session.hard_stream().m_time_stamps.size(), 2U) << "both chunks still in flight";
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(settle(session));
    // The pop that requests the stream collects them, in order: the latency is 0.
    std::vector<float> out(k_block, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor pop_tensor = anira_test::planar_f32(out_planes.data(), 1, k_block);
    size_t popped = 0;
    EXPECT_EQ(anira_handler_pop_data(rig.h(), &pop_tensor, 0, &popped), ANIRA_OK);
    EXPECT_EQ(out, pushed);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

namespace {

/// A handler of `model` on a gate engine of the custom row, prepared under a block range of
/// 64 to 1024 samples at 48 kHz, an explicit budget and driver_ratio 0.5: the host's small
/// callbacks under a large host_block_max.
struct RangeRig {
    explicit RangeRig(const anira::ModelConfig& model, double host_rate = k_rate)
        : m_handler(m_context, model, m_none, {}, m_gate.engine()) {
        anira::Hard hard{.host_block_min = 64.0,
                         .host_block_max = 1024.0,
                         .host_rate = host_rate,
                         .budget = std::chrono::milliseconds(5)};
        hard.warmup = ANIRA_WARMUP_NONE;
        hard.on_miss = ANIRA_MISS_ZEROS;  // a generator has no anchored input to bypass
        hard.driver_ratio = 0.5;
        EXPECT_EQ(m_handler.prepare(anira::ContractHandle(hard)), ANIRA_OK)
            << m_handler.m_err.message;
    }

    anira::InferenceManager& manager() const { return *m_handler.m_handler->m_manager; }
    /// The calls the ordinary entries sent to the driver ratio's wait (the manager's seam).
    uint64_t ratio_waits() const { return manager().ratio_waits(); }
    anira_handler* h() const { return m_handler.m_handler; }

    std::vector<anira_backend_id> m_none = custom_only();
    Context m_context;
    GateEngine m_gate;
    Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
};

/// The ratio's share of `block` samples at 48 kHz, as the manager truncates it.
std::chrono::microseconds half_of(size_t block) {
    return std::chrono::microseconds(
        static_cast<long>(static_cast<double>(block) / k_rate * 1e6 * 0.5));
}

/// Two Streamed inputs ("a", the anchor, and "b") and two outputs of one hop each.
anira::ModelConfig two_stream_model() {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(anira_test::stream_tensor("a", 1, k_block, k_block));
    model.input(anira_test::stream_tensor("b", 1, k_block, k_block));
    model.output(anira_test::stream_tensor("x", 1, k_block, k_block));
    model.output(anira_test::stream_tensor("y", 1, k_block, k_block));
    return model;
}

}  // namespace

// The deadline is the ratio's share of the call's own block (white-box): a host of 64-sample
// callbacks under a range up to 1024 waits a share of 64 samples, as the latency calculation's
// beta counts it, never of host_block_max. A process call measures the block it carries; a pop of
// an input-driven model carries none and takes the block the last push or process moved (none
// before the first: no wait).
TEST(AbiDriverRatio, TheDeadlineIsTheRatioOfTheCallsOwnBlock) {
    const RangeRig rig(mono_stream_model());
    const anira::InferenceManager& manager = rig.manager();
    std::vector<float> samples(1024, 1.0F);
    const std::array<float*, 1> planes{samples.data()};
    const anira_tensor block_64 = anira_test::planar_f32(planes.data(), 1, 64);
    const anira_tensor block_256 = anira_test::planar_f32(planes.data(), 1, 256);
    EXPECT_EQ(manager.ratio_budget(nullptr, &block_64), std::chrono::microseconds(0))
        << "no block carried yet";
    for (const size_t block : {64U, 256U, 1024U}) {
        const anira_tensor carried = anira_test::planar_f32(planes.data(), 1, block);
        EXPECT_EQ(manager.ratio_budget(&carried, &carried), half_of(block)) << block;
    }
    EXPECT_EQ(half_of(64), std::chrono::microseconds(666));
    ASSERT_EQ(anira_handler_push_data(rig.h(), &block_64, 0), ANIRA_OK);
    EXPECT_EQ(manager.ratio_budget(nullptr, &block_64), half_of(64)) << "the pushed block's share";
    ASSERT_EQ(anira_handler_push_data(rig.h(), &block_256, 0), ANIRA_OK);
    EXPECT_EQ(manager.ratio_budget(nullptr, &block_64), half_of(256)) << "the last one pushed";

    // A generator's anchor is its Streamed output: a pop carries its own block.
    const RangeRig generator(anira_test::generator_model());
    EXPECT_EQ(generator.manager().ratio_budget(nullptr, &block_64), half_of(64));
    EXPECT_EQ(generator.manager().ratio_budget(nullptr, &block_256), half_of(256));
}

// A multi form that leaves the anchored slot out measures its wait by the block the last call that
// carried the anchor moved (the empty element's shape[1] 0 is no block).
TEST(AbiDriverRatio, ACallWithoutTheAnchorTakesTheLastAnchoredBlock) {
    const RangeRig rig(two_stream_model());
    const anira::InferenceManager& manager = rig.manager();
    std::vector<float> samples(1024, 1.0F);
    const std::array<float*, 1> planes{samples.data()};
    const anira_tensor block_128 = anira_test::planar_f32(planes.data(), 1, 128);
    const anira_tensor empty = anira_test::empty_planar_f32(1);
    const std::array<anira_tensor, 2> without_anchor{empty, block_128};
    const std::array<anira_tensor, 2> outputs{block_128, block_128};
    EXPECT_EQ(manager.ratio_budget(without_anchor.data(), outputs.data()),
              std::chrono::microseconds(0))
        << "no anchored block yet";
    const std::array<anira_tensor, 2> both{block_128, block_128};
    ASSERT_EQ(anira_handler_push_data_multi(rig.h(), both.data(), 2), ANIRA_OK);
    EXPECT_EQ(manager.ratio_budget(without_anchor.data(), outputs.data()), half_of(128))
        << "the block the last anchored call moved";
    EXPECT_EQ(manager.ratio_budget(both.data(), outputs.data()), half_of(128));
}

// End to end: the ordinary pop of an input-driven model carries no block of the anchored input, and
// its wait is the ratio's share of the block the last push carried, not of host_block_max. At a
// host rate of 640 Hz a 64-sample push lasts 100 ms and host_block_max (1024) 1.6 s: at ratio 0.5
// the pop that needs a held chunk misses after 50 ms, long before the 800 ms a share of
// host_block_max would take. Every pop that requests the stream took the ratio's wait (counted).
TEST(AbiDriverRatio, AnInputDrivenPopWaitsTheShareOfTheLastPushedBlock) {
    constexpr double k_rate_640 = 640.0;
    RangeRig rig(mono_stream_model(), k_rate_640);
    std::vector<float> samples(64, 1.0F);
    const std::array<float*, 1> planes{samples.data()};
    const anira_tensor block_64 = anira_test::planar_f32(planes.data(), 1, 64);
    std::vector<float> out(64, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor pop_64 = anira_test::planar_f32(out_planes.data(), 1, 64);
    // One hop of pushes, its chunk held: the pops before it deliver the priming, the first pop
    // whose block needs the chunk waits for it.
    rig.m_gate.m_open.store(false);
    for (size_t push = 0; push < k_block / 64; ++push) {
        ASSERT_EQ(anira_handler_push_data(rig.h(), &block_64, 0), ANIRA_OK);
    }
    ASSERT_EQ(rig.ratio_waits(), 0U) << "a push never waits";
    EXPECT_EQ(rig.manager().ratio_budget(nullptr, &pop_64), std::chrono::microseconds(50000));
    uint64_t pops = 0;
    anira_status status = ANIRA_OK;
    std::chrono::steady_clock::duration missed_after{};
    while (status == ANIRA_OK && pops < 64) {
        size_t delivered = 0;
        const auto start = Clock::now();
        status = anira_handler_pop_data(rig.h(), &pop_64, 0, &delivered);
        missed_after = Clock::now() - start;
        ++pops;
    }
    rig.m_gate.m_open.store(true);
    ASSERT_EQ(status, ANIRA_MISSED) << "a pop's block needs the held chunk";
    EXPECT_GE(missed_after, std::chrono::milliseconds(45)) << "it waited the pushed block's share";
    EXPECT_LT(missed_after, std::chrono::milliseconds(400)) << "not a share of host_block_max";
    EXPECT_EQ(rig.ratio_waits(), pops) << "every pop took the ratio's wait";
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// Under a ratio above 0 the ordinary entry waits whether or not an inference thread is inside its
// loop, bounded by its deadline (the review of #286): on a context that starts no inference
// threads of its own, a host thread that lends itself through anira_inference_thread_execute runs
// the chunk during the wait, and every block is delivered at the latency the ratio sized (none).
// The wait is the ratio's (counted), and nothing is recorded.
TEST(AbiDriverRatio, TheOrdinaryEntryWaitsForAHostThreadLentThroughExecute) {
    const RatioRig rig(k_slow_rate, 5.0, 1.0, /*threads=*/0);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_num_realtime_threads(), 0U);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), 0U);
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(rig.m_context.m_context,
                                            ANIRA_THREAD_REALTIME,
                                            &thread,
                                            &err),
              ANIRA_OK)
        << err.message;
    std::atomic<bool> pumping{true};
    std::thread pump([&] {
        while (pumping.load()) {
            if (anira_inference_thread_execute(thread) == 0U) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    });
    for (size_t block = 0; block < 8; ++block) {
        const Block result = process(rig.h(), ramp(block + 1));
        EXPECT_EQ(result.m_status, ANIRA_OK) << "block " << block;
        EXPECT_EQ(result.m_out, ramp(block + 1)) << "block " << block;
    }
    pumping.store(false);
    pump.join();
    anira_inference_thread_destroy(thread);
    EXPECT_EQ(rig.ratio_waits(), 8U);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

// Without any inference thread, the context's own or a lent one, the ordinary entry's wait runs to
// its deadline and the block misses, a miss and no refusal (a _wait twin refuses with
// ANIRA_ERROR_INVALID_STATE instead). The deadline is 0.5 of a 512-sample block at 48 kHz, about
// 5.3 ms, which covers the budget and the pickup margin (5 ms and 0.1 ms; Windows: 4.6 ms and
// 0.5 ms): no latency.
TEST(AbiDriverRatio, WithoutAnyInferenceThreadTheOrdinaryEntryMissesAtItsDeadline) {
    const RatioRig rig(k_rate,
                       anira_test::by_pickup(anira_test::k_default_wait, 5.0, 4.6),
                       0.5,
                       /*threads=*/0);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_EQ(anira_num_realtime_threads(), 0U);
    ASSERT_EQ(anira_handler_get_latency(rig.h(), 0), 0U) << "the ratio covers the budget";
    const auto start = Clock::now();
    EXPECT_EQ(process(rig.h(), ramp(1)).m_status, ANIRA_MISSED) << "nothing runs the chunk";
    EXPECT_GE(Clock::now() - start, std::chrono::milliseconds(5)) << "it waited to its deadline";
    EXPECT_EQ(rig.ratio_waits(), 1U);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}

#ifdef ENABLE_LOGGING
// A prepare whose resolved ratio is above 0 on a context that starts no inference threads of its
// own logs one Warning: the ordinary entries' wait then relies on a host thread that lends itself.
// A ratio of 0 logs none.
TEST(AbiDriverRatio, PrepareWarnsOfARatioOnAContextWithoutItsOwnInferenceThreads) {
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    GateEngine gate;
    const std::vector<anira_backend_id> none = custom_only();
    Handler handler(context, mono_stream_model(), none, {}, gate.engine());
    const anira_test::DestroyFirst destroy_first(handler, &gate);
    const anira_log_level previous = anira::get_log_level();
    anira::set_log_level(ANIRA_LOG_WARNING);
    for (const double ratio : {0.0, 0.5}) {
        SCOPED_TRACE(ratio);
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ratio)),
                  ANIRA_OK)
            << handler.m_err.message;
        anira_drain_log();
        EXPECT_EQ(anira_test::count_records(collector,
                                            "the context starts no inference threads of its own",
                                            "native"),
                  ratio > 0.0 ? 1U : 0U);
    }
    anira::set_log_level(previous);
}
#endif

// ---- the _wait twins' timeout
// --------------------------------------------------------------------

// A twin takes 0 or more milliseconds or ANIRA_WAIT_FOREVER; any other negative value and NaN are
// ANIRA_ERROR_INVALID_ARGUMENT, recorded, before anything moves: the alpha's ANIRA_WAIT_CONTRACT
// (-2.0), which a binary built against it still passes, no longer waits without limit.
TEST(AbiDriverRatio, ATwinRefusesANegativeTimeoutOtherThanForever) {
    const RatioRig rig(k_rate, 5.0, 0.0);
    ASSERT_NE(rig.m_session, nullptr);
    std::vector<float> samples(k_block, 1.0F);
    const std::array<float*, 1> planes{samples.data()};
    const anira_tensor tensor = anira_test::planar_f32(planes.data(), 1, k_block);
    for (const double timeout_ms : {-2.0, -0.5, -1e13, k_nan}) {
        SCOPED_TRACE(timeout_ms);
        anira_handler_reset(rig.h());
        size_t delivered = 7;
        EXPECT_EQ(
            anira_handler_process_wait(rig.h(), &tensor, 0, &tensor, 0, &delivered, timeout_ms),
            ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(delivered, 0U);
        EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_ERROR_INVALID_ARGUMENT) << "recorded";
        EXPECT_EQ(anira_handler_process_multi_wait(rig.h(),
                                                   &tensor,
                                                   1,
                                                   &tensor,
                                                   1,
                                                   &delivered,
                                                   timeout_ms),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(anira_handler_pop_data_wait(rig.h(), &tensor, 0, &delivered, timeout_ms),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_EQ(anira_handler_pop_data_multi_wait(rig.h(), &tensor, 1, &delivered, timeout_ms),
                  ANIRA_ERROR_INVALID_ARGUMENT);
        EXPECT_TRUE(rig.m_session->hard_stream().m_time_stamps.empty()) << "nothing moved";
    }
    anira_handler_reset(rig.h());
    size_t delivered = 0;
    EXPECT_EQ(
        anira_handler_process_wait(rig.h(), &tensor, 0, &tensor, 0, &delivered, ANIRA_WAIT_FOREVER),
        ANIRA_OK);
    EXPECT_EQ(anira_handler_process_wait(rig.h(), &tensor, 0, &tensor, 0, &delivered, 0.0),
              ANIRA_OK);
    EXPECT_EQ(anira_handler_rt_error(rig.h()), ANIRA_OK);
}
