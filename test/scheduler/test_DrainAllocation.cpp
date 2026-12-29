// What a drain does when it has no memory to set another session's job aside
// (Core::drain_inference_queue, Core::drop_taken_job). A pass of the drain takes every job out of
// the inference queue, completes its own session's, and sets the other sessions' aside in a stack
// to requeue them once the queue is empty; that stack grows by allocation. A growth that fails
// used to throw out of the drain with jobs of other sessions in hand, which were then destroyed
// without completion: an exclusive session among them kept a busy gate for good, its chunk never
// got a done signal, and its next drain never returned. Now the job in hand is dropped as a
// requeue without memory is (silence at its stream position, a dropped hop in that handler's
// rt_error, the gate freed and the chain continued, the count given back after the job's
// references), and the pass goes on with the next one. A hybrid session's offer in hand is let
// go: its counts back, nothing recorded, since its chunk is its driver thread's.
//
// On the thread that drains, the first request of a pass to operator new is the stack's growth
// (the queue's blocks come from std::malloc, moodycamel's default), so the probe of the allocation
// suites (test/support/allocation_probe.h) fails exactly that one. The drain is called directly,
// on a session that has nothing of its own queued, while the other session's jobs wait in the
// queue of a context without a pool; a thread of the host's own runs them afterwards.

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "../abi/handler_support.h"
#include "../support/allocation_probe.h"
#include "../support/log_record_collector.h"
#include "scheduler/Core.h"
#include "scheduler/SessionElement.h"

using namespace anira;

namespace {

constexpr int64_t k_hop = 8;

/// One mono Streamed tensor of k_hop samples on either side, on the custom row with one
/// instance; stateful when asked (its session is exclusive).
anira::ModelConfig hop_model(bool stateful) {
    anira::ModelConfig model = anira_test::mono_stream_model(k_hop, 1);
    if (stateful) { model.state(ANIRA_MODEL_STATEFUL); }
    return model;
}

/// One call of `block` samples of 0.25 through the handler.
void process_block(anira_handler* handler, size_t block) {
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
    static_cast<void>(anira_handler_process(handler, &io, 0, &io, 0, &delivered));
}

/// A thread of the host's own (the context has no pool) that the test steps by hand.
struct HostThread {
    explicit HostThread(const anira_test::Context& context) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_inference_thread_create(context.m_context,
                                                ANIRA_THREAD_REALTIME,
                                                &m_thread,
                                                &err),
                  ANIRA_OK)
            << err.message;
    }
    ~HostThread() { anira_inference_thread_destroy(m_thread); }
    HostThread(const HostThread&) = delete;
    HostThread& operator=(const HostThread&) = delete;
    HostThread(HostThread&&) = delete;
    HostThread& operator=(HostThread&&) = delete;

    /// Runs every job the queue holds, those its jobs dispatch included; how many it ran.
    size_t run_queue() const {
        size_t ran = 0;
        while (anira_inference_thread_execute(m_thread) != 0U) { ++ran; }
        return ran;
    }

    anira_inference_thread* m_thread = nullptr;
};

/// Two handlers on a context without a pool: `busy`, whose jobs the test queues, and `drained`,
/// whose session the test drains. Both prepared for blocks of `block` samples.
struct Rig {
    explicit Rig(bool stateful, uint32_t block)
        : m_busy(m_context, hop_model(stateful), {}, {}, m_engine.engine())
        , m_drained(m_context, hop_model(false)) {
        EXPECT_EQ(m_busy.prepare(anira_test::explicit_contract(block,
                                                               anira_test::k_rate,
                                                               ANIRA_MISS_ZEROS,
                                                               0.0,
                                                               /*budget_ms=*/0.05)),
                  ANIRA_OK)
            << m_busy.m_err.message;
        EXPECT_EQ(m_drained.prepare(anira_test::explicit_contract(block)), ANIRA_OK)
            << m_drained.m_err.message;
        m_other = anira_test::session_of(m_busy.m_handler);
        m_session = anira_test::session_of(m_drained.m_handler);
        // The drain's precondition: the drained session does not run.
        if (m_session != nullptr) {
            m_session->m_initialized.store(false, std::memory_order::seq_cst);
        }
    }

    /// The other session's jobs, queued or in flight.
    int other_jobs() const { return m_other->m_active_inferences->load(); }

    /// Drains m_session on a thread of its own whose `fail_in`-th request to operator new from
    /// the drain's start fails; false when the drain threw.
    bool drain(uint64_t fail_in) {
        bool threw = false;
        std::thread drainer([this, fail_in, &threw] {
            anira_test::t_probe.m_fail_in = fail_in;
            try {
                Core::drain_inference_queue(m_session);
            } catch (...) { threw = true; }
            anira_test::t_probe.m_fail_in = 0;
        });
        drainer.join();
        return !threw;
    }

    anira_test::GateEngine m_engine;
    anira_test::Context m_context{0};
    anira_test::Handler m_busy;
    anira_test::Handler m_drained;
    std::shared_ptr<SessionElement> m_other;
    std::shared_ptr<SessionElement> m_session;
};

}  // namespace

// Two jobs of another session wait in the queue; the stack has no memory for the first. The
// first is dropped (a dropped hop in its handler's rt_error), the second set aside and requeued,
// and the drain returns; the host's thread then runs the second, and the count is back to zero.
TEST(DrainAllocation, AJobItHasNoMemoryToSetAsideIsDroppedAndThePassGoesOn) {
    Rig rig(/*stateful=*/false, 2 * k_hop);
    ASSERT_NE(rig.m_other, nullptr);
    ASSERT_NE(rig.m_session, nullptr);
    process_block(rig.m_busy.m_handler, 2 * k_hop);
    ASSERT_EQ(rig.other_jobs(), 2) << "one job per hop of the call";
    ASSERT_EQ(anira_handler_rt_error(rig.m_busy.m_handler), ANIRA_OK);

    EXPECT_TRUE(rig.drain(/*fail_in=*/1)) << "the stack's growth threw out of the drain";
    EXPECT_EQ(rig.other_jobs(), 1) << "the dropped job's count is back, the requeued one counts";
    EXPECT_EQ(anira_handler_rt_error(rig.m_busy.m_handler), ANIRA_ERROR_CAPACITY)
        << "the dropped job is a dropped hop of its handler";

    const HostThread host(rig.m_context);
    EXPECT_EQ(host.run_queue(), 1U);
    EXPECT_EQ(rig.m_engine.m_calls.load(), 1) << "the requeued job ran, the dropped one did not";
    EXPECT_EQ(rig.other_jobs(), 0);
}

// An exclusive session: its first chunk is in the queue and holds the dispatch gate, two more are
// parked behind it. The stack has no memory for the first: it is dropped, the gate freed, and
// the session's chain continued from the drain (the session runs), so its next chunk is
// dispatched at once, which the same pass takes and sets aside. Behind the drain the host's
// thread runs that chunk and the one its completion dispatches; the gate is free again, the
// count is back to zero, and the handler's own drain (its destroy) returns.
TEST(DrainAllocation, AnExclusiveSessionsChainGoesOnBehindItsDroppedJob) {
    Rig rig(/*stateful=*/true, 3 * k_hop);
    ASSERT_NE(rig.m_other, nullptr);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_TRUE(rig.m_other->has_dispatch_gate());
    process_block(rig.m_busy.m_handler, 3 * k_hop);
    ASSERT_EQ(rig.other_jobs(), 1) << "one chunk in the queue, two parked behind the gate";

    EXPECT_TRUE(rig.drain(/*fail_in=*/1)) << "the stack's growth threw out of the drain";
    EXPECT_EQ(rig.other_jobs(), 1) << "the dropped chunk's successor counts in its place";
    EXPECT_EQ(anira_handler_rt_error(rig.m_busy.m_handler), ANIRA_ERROR_CAPACITY);

    const HostThread host(rig.m_context);
    EXPECT_EQ(host.run_queue(), 2U) << "the successor and the chunk it dispatched";
    EXPECT_EQ(rig.m_engine.m_calls.load(), 2);
    ASSERT_EQ(rig.other_jobs(), 0) << "a chunk was lost: its session's drain would never return";
    rig.m_busy.destroy();
}

// The drained session counts one job that never ends, so the drain passes again and again (50 us
// apart) until the test gives it back. The other session's one job is dropped; once its count
// reads zero, the other session's own release may finish, and nothing of the drain may still
// hold that session then, or the session would die on the draining thread. So from that zero on,
// the other session is held exactly as often as before its job existed, however often it is read.
TEST(DrainAllocation, ADroppedJobLeavesTheDrainHoldingNothingOfItsSession) {
    Rig rig(/*stateful=*/false, k_hop);
    ASSERT_NE(rig.m_other, nullptr);
    ASSERT_NE(rig.m_session, nullptr);
    const long held = rig.m_other.use_count();
    process_block(rig.m_busy.m_handler, k_hop);
    ASSERT_EQ(rig.other_jobs(), 1);
    ASSERT_EQ(rig.m_other.use_count(), held + 1) << "the queued job holds its session once";

    rig.m_session->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
    bool threw = false;
    std::thread drainer([&rig, &threw] {
        anira_test::t_probe.m_fail_in = 1;
        try {
            Core::drain_inference_queue(rig.m_session);
        } catch (...) { threw = true; }
        anira_test::t_probe.m_fail_in = 0;
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (rig.other_jobs() != 0 && std::chrono::steady_clock::now() < deadline) {}
    long most = 0;
    long least = held + 1;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    while (std::chrono::steady_clock::now() < until) {
        const long now = rig.m_other.use_count();
        most = std::max(most, now);
        least = std::min(least, now);
    }
    const int left = rig.other_jobs();
    rig.m_session->m_active_inferences->fetch_sub(1, std::memory_order::seq_cst);
    drainer.join();
    EXPECT_FALSE(threw) << "the stack's growth threw out of the drain";
    EXPECT_EQ(left, 0) << "the dropped job's count did not come back";
    EXPECT_EQ(most, held) << "the drain held the other session past its last job";
    EXPECT_EQ(least, held);
}

// A hybrid session's offer that the drain has no memory to set aside is let go
// (Core::drop_taken_job): its counts come back at once and nothing is recorded or logged, since its
// chunk is the driver thread's, which ran it in its call; the pass goes on with the next offer,
// set aside and requeued. The hybrid handler's offers wait in the queue of a context whose three
// inference threads a gate holds, behind a worker handler of its own; the drained session is a
// third handler's.
TEST(DrainAllocation, AHybridOfferItHasNoMemoryToSetAsideIsLetGo) {
    // The gate the pool's threads wait in, counting them in.
    class EnteringGate : public anira_test::GateEngine {
    public:
        anira_status process(const anira_engine_ctx& ctx) noexcept override {
            m_entered.fetch_add(1);
            return GateEngine::process(ctx);
        }
        std::atomic<int> m_entered{0};
    };
    constexpr uint32_t k_pool = 3;
    const anira_test::Context context(k_pool);
    EnteringGate busy_gate;
    anira_test::GateEngine engine;
    anira_test::Handler busy(context,
                             anira_test::mono_stream_model(k_hop, k_pool),
                             {},
                             {},
                             busy_gate.engine());
    anira_test::Handler hybrid(context,
                               anira_test::mono_stream_model(k_hop, 3),
                               {},
                               {},
                               engine.engine());
    anira_test::Handler drained(context, hop_model(false));
    const anira_test::DestroyFirst destroy_busy(busy, &busy_gate);
    ASSERT_EQ(busy.prepare(anira_test::explicit_contract(k_hop,
                                                         anira_test::k_rate,
                                                         ANIRA_MISS_ZEROS,
                                                         0.0,
                                                         /*budget_ms=*/0.05)),
              ANIRA_OK)
        << busy.m_err.message;
    anira::ContractHandle contract =
        anira_test::explicit_contract(4 * k_hop, 50.0, ANIRA_MISS_ZEROS, ANIRA_DRIVER_RATIO_AUTO);
    contract.hard_execution(ANIRA_EXECUTION_HYBRID);
    ASSERT_EQ(hybrid.prepare(contract), ANIRA_OK) << hybrid.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(hybrid.m_handler), ANIRA_EXECUTION_HYBRID);
    ASSERT_EQ(drained.prepare(anira_test::explicit_contract(k_hop)), ANIRA_OK)
        << drained.m_err.message;
    const std::shared_ptr<SessionElement> hybrid_session = anira_test::session_of(hybrid.m_handler);
    const std::shared_ptr<SessionElement> session = anira_test::session_of(drained.m_handler);
    ASSERT_NE(hybrid_session, nullptr);
    ASSERT_NE(session, nullptr);

    busy_gate.m_open.store(false);
    for (uint32_t block = 0; block < k_pool; ++block) { process_block(busy.m_handler, k_hop); }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (busy_gate.m_entered.load() < static_cast<int>(k_pool) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_EQ(busy_gate.m_entered.load(), static_cast<int>(k_pool)) << "the pool is held";
    process_block(hybrid.m_handler, 4 * k_hop);
    ASSERT_EQ(hybrid_session->m_active_inferences->load(), 3)
        << "one offer per chunk but the first";

    session->m_initialized.store(false, std::memory_order::seq_cst);
    anira_test::RecordCollector collector;
    bool threw = false;
    std::thread drainer([&session, &threw] {
        anira_test::t_probe.m_fail_in = 1;
        try {
            Core::drain_inference_queue(session);
        } catch (...) { threw = true; }
        anira_test::t_probe.m_fail_in = 0;
    });
    drainer.join();
    EXPECT_FALSE(threw) << "the stack's growth threw out of the drain";
    EXPECT_EQ(hybrid_session->m_active_inferences->load(), 2)
        << "the dropped offer's count is back";
    EXPECT_EQ(anira_handler_rt_error(hybrid.m_handler), ANIRA_OK) << "an offer drops no hop";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "Could not set aside or requeue", "native"), 0U);
#endif
    busy_gate.m_open.store(true);
    const auto back = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (hybrid_session->m_active_inferences->load() != 0 &&
           std::chrono::steady_clock::now() < back) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    EXPECT_EQ(hybrid_session->m_active_inferences->load(), 0) << "the requeued offers were let go";
}
