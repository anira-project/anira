// The driver thread's wait for a chunk, white-box: Core::wait_for_chunk and Core::collect_next
// over a session, and a warm-up pass whose inference threads leave it. Counts and orders, never
// a time to the point: a wait that must end early is given a deadline of k_long that a passing
// run never reaches, and the semaphore's call counts (anira::Semaphore::releases, waits) say
// which path touched it.
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "../abi/float_face.h"
#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/Core.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/SessionElement.h"
#include "utils/Backoff.h"
#include "utils/StatusError.h"

#if defined(_WIN32)
#include "../support/timed_waits.h"
#include "utils/HighResolutionTimer.h"
#endif

namespace {

using anira::Core;
using anira::SessionElement;
using Clock = std::chrono::steady_clock;

/// The deadline of a wait that must end before it: a passing run never reaches it.
constexpr std::chrono::seconds k_long{10};

/// Spins until `condition` holds or k_long passed; whether it held.
template <typename Condition>
bool spin_until(Condition condition) {
    const auto deadline = Clock::now() + k_long;
    while (!condition()) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::yield();
    }
    return true;
}

/// An inference loop the test runs on a thread of its own (anira_inference_thread_run_loop):
/// the only inference thread of a context without a pool. stop() only asks the loop to return
/// (a loop the host runs is never joined by anira), so a test can take its thread away without
/// waiting for it.
class HostLoop {
public:
    explicit HostLoop(anira_context* context) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_inference_thread_create(context, ANIRA_THREAD_REALTIME, &m_thread, &err),
                  ANIRA_OK)
            << err.message;
        m_runner = std::thread([this] { anira_inference_thread_run_loop(m_thread); });
        EXPECT_TRUE(spin_until([] {
            return anira::scheduler::InferenceThread::get_num_loop_active() > 0;
        })) << "the loop never started";
    }
    ~HostLoop() {
        stop();
        m_runner.join();
        anira_inference_thread_destroy(m_thread);
    }
    HostLoop(const HostLoop&) = delete;
    HostLoop& operator=(const HostLoop&) = delete;
    HostLoop(HostLoop&&) = delete;
    HostLoop& operator=(HostLoop&&) = delete;

    /// Asks the loop to return: it does once the job in hand (if any) is done.
    void stop() noexcept { anira_inference_thread_stop(m_thread); }
    bool has_exited() const noexcept { return anira_inference_thread_has_exited(m_thread) != 0; }

private:
    anira_inference_thread* m_thread = nullptr;
    std::thread m_runner;
};

/// The gate engine that counts the inferences inside it, the held ones included: a case knows
/// when an inference thread has taken a chunk and is held on the gate with it.
class EnteringGate : public anira_test::GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        m_entered.fetch_add(1);
        return GateEngine::process(ctx);
    }

    std::atomic<int> m_entered{0};
};

/// A handler over the mono stream on a gate engine, prepared with the driver's wait
/// `driver_wait` (BLOCKING: its waits sleep on the chunks' semaphores; SPIN_BACKOFF: they poll
/// the words) and a driver ratio of 0.5, `hops` hops per block, on a context of `threads`
/// inference threads (0: none, a HostLoop may serve it).
struct WaitRig {
    explicit WaitRig(anira_wait_strategy driver_wait, uint32_t threads = 2, size_t hops = 1)
        : m_context(threads), m_block(hops * anira_test::k_block) {
        anira::ContractHandle contract =
            anira_test::explicit_contract(static_cast<uint32_t>(m_block),
                                          anira_test::k_rate,
                                          ANIRA_MISS_ZEROS,
                                          0.5,
                                          5.0);
        contract.hard_driver_wait(driver_wait);
        EXPECT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    /// One push of a block of ones: it forms the block's chunks and never waits (a process call
    /// under the driver ratio would wait for its block, #264).
    anira_status push() const {
        std::vector<float> block(m_block, 1.0F);
        const std::array<float*, 1> planes{block.data()};
        const anira_tensor in = anira_test::planar_f32(planes.data(), 1, m_block);
        return anira_handler_push_data(m_handler.m_handler, &in, 0);
    }

    /// The struct of the chunk `age` places behind the oldest in flight (0: the collection's
    /// next one), or none.
    SessionElement::ThreadSafeStruct* in_flight(size_t age = 0) const {
        const std::vector<unsigned long>& stamps = m_session->hard_stream().m_time_stamps;
        if (stamps.size() <= age) { return nullptr; }
        const unsigned long stamp = stamps[stamps.size() - 1 - age];
        for (const auto& chunk : m_session->m_struct_pool) {
            if (!chunk->m_free.load() && chunk->m_time_stamp == stamp) { return chunk.get(); }
        }
        return nullptr;
    }

    anira_test::Context m_context;
    size_t m_block;
    EnteringGate m_gate;
    anira_test::Handler m_handler{m_context,
                                  anira_test::mono_stream_model(),
                                  {},
                                  {},
                                  m_gate.engine()};
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<SessionElement> m_session;
};

class WaitForChunk : public ::testing::TestWithParam<anira_wait_strategy> {};

}  // namespace

// k_no_wait reads the word and nothing else, under either primitive: a chunk held on the gate is
// not done (Deadline) and no step collects it, then done once the gate opens; the semaphore is
// never called.
TEST_P(WaitForChunk, UnderNoWaitReadsTheWordAlone) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr) << "the call formed a chunk";
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Core::k_no_wait),
              Core::WaitOutcome::Deadline);
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Deadline);
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(spin_until([&] { return chunk->m_completion.done(); }));
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Core::k_no_wait),
              Core::WaitOutcome::Done);
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Collected);
    EXPECT_FALSE(chunk->m_completion.done()) << "the collection clears the word of a free struct";
    EXPECT_TRUE(chunk->m_free.load());
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Empty);
    EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U);
    EXPECT_EQ(chunk->m_completion.semaphore().releases(), 0U);
}

// A deadline that passed reads the word once more and gives up, without sleeping on the
// semaphore.
TEST_P(WaitForChunk, ADeadlineThatPassedGivesUpWithoutASemaphoreCall) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr);
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Clock::now() - std::chrono::seconds(1)),
              Core::WaitOutcome::Deadline);
    EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U);
    rig.m_gate.m_open.store(true);
}

// A wait that began before its chunk completed ends when the chunk completes: under the wait
// driver_wait BLOCKING the driver thread sleeps on the chunk's semaphore (its WAITER bit, one
// release at most), under SPIN_BACKOFF it polls the word (no semaphore call at all).
TEST_P(WaitForChunk, AWaitEndsWhenItsChunkCompletes) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    const bool sleeps = GetParam() == ANIRA_WAIT_BLOCKING;
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr);
    Core::WaitOutcome outcome = Core::WaitOutcome::Deadline;
    std::atomic<bool> returned{false};
    std::thread driver([&] {
        outcome = Core::wait_for_chunk(rig.m_session, *chunk, Clock::now() + k_long);
        returned.store(true, std::memory_order::release);
    });
    bool registered = true;
    if (sleeps) {
        registered = spin_until([&] { return chunk->m_completion.has_waiter(); });
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const bool returned_early = returned.load(std::memory_order::acquire);
    rig.m_gate.m_open.store(true);
    driver.join();
    EXPECT_TRUE(registered) << "the wait never registered as the chunk's waiter";
    EXPECT_FALSE(returned_early) << "the wait returned before its chunk completed";
    EXPECT_EQ(outcome, Core::WaitOutcome::Done);
    // One release at most under BLOCKING: the wait sleeps in slices (k_wait_slice), and a chunk
    // that completes between two of them, after the waiter withdrew its WAITER bit and before it
    // set it again, completes without a release; the next slice's registration sees DONE.
    EXPECT_LE(chunk->m_completion.semaphore().releases(), sleeps ? 1U : 0U);
    if (sleeps) { EXPECT_GE(chunk->m_completion.semaphore().waits(), 1U) << "it slept"; }
    if (!sleeps) { EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U); }
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Collected);
}

// With no inference thread inside its loop a wait could never end by its chunk: it ends with
// NoThread, under either primitive, long before its deadline (the semaphore after its first
// slice of k_wait_slice, the poll at its first retry).
TEST_P(WaitForChunk, WithoutAnInferenceThreadItEndsLongBeforeItsDeadline) {
    const WaitRig rig(GetParam(), /*threads=*/0);
    ASSERT_NE(rig.m_session, nullptr);
    ASSERT_FALSE(anira::scheduler::InferenceThread::any_loop_active());
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr) << "the chunk waits in the queue, which no thread serves";
    const auto start = Clock::now();
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, start + k_long),
              Core::WaitOutcome::NoThread);
    EXPECT_LT(Clock::now() - start, k_long / 2) << "it ran towards its deadline";
    EXPECT_FALSE(chunk->m_completion.done());
}

INSTANTIATE_TEST_SUITE_P(Primitives,
                         WaitForChunk,
                         ::testing::Values(ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING),
                         [](const ::testing::TestParamInfo<anira_wait_strategy>& info) {
                             return info.param == ANIRA_WAIT_BLOCKING ? std::string("Semaphore")
                                                                      : std::string("Backoff");
                         });

// A wait asleep on its chunk's semaphore notices an inference thread that left its loop at the
// end of the slice it sleeps in (k_wait_slice): the one thread runs the block's first chunk on a
// closed gate, the driver thread sleeps on the second one, and the thread is asked to stop and
// the gate opened. The thread finishes the first chunk and leaves without the second, and the
// wait ends with NoThread instead of sleeping to its deadline.
TEST(WaitForChunkSemaphore, ASleepingWaitNoticesAThreadThatLeftItsLoop) {
    WaitRig rig(ANIRA_WAIT_BLOCKING, /*threads=*/0, /*hops=*/2);
    ASSERT_NE(rig.m_session, nullptr);
    HostLoop loop(rig.m_context.m_context);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const second = rig.in_flight(1);
    ASSERT_NE(second, nullptr) << "the block formed two chunks";
    // The thread holds one chunk on the gate; the other waits in the queue, which nobody else
    // serves.
    if (!spin_until([&] { return rig.m_gate.m_entered.load() == 1; })) {
        rig.m_gate.m_open.store(true);
        FAIL() << "the thread never took a chunk";
    }
    std::thread leaver([&] {
        if (spin_until([&] { return second->m_completion.has_waiter(); })) { loop.stop(); }
        rig.m_gate.m_open.store(true);
    });
    const auto start = Clock::now();
    const Core::WaitOutcome outcome = Core::wait_for_chunk(rig.m_session, *second, start + k_long);
    const auto waited = Clock::now() - start;
    leaver.join();
    EXPECT_EQ(outcome, Core::WaitOutcome::NoThread);
    EXPECT_LT(waited, k_long / 2) << "it slept towards its deadline";
    EXPECT_TRUE(loop.has_exited());
    EXPECT_FALSE(second->m_completion.done()) << "the thread left without the second chunk";
    EXPECT_EQ(rig.m_gate.m_entered.load(), 1) << "the held chunk alone ran";
}

// A completion that comes within a BLOCKING wait's spin ends the wait there (#302): the wait
// returns Done and never registers on the chunk's semaphore, so neither side calls it. The case
// gives the wait a spin of immediate looks long enough to outlast the gate (the library's spin
// lasts microseconds), starts it on a chunk held on the gate and opens the gate meanwhile.
TEST(WaitForChunkSemaphore, ACompletionWithinTheSpinEndsTheWaitWithoutTheSemaphore) {
    WaitRig rig(ANIRA_WAIT_BLOCKING);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr);
    ASSERT_TRUE(spin_until([&] { return rig.m_gate.m_entered.load() == 1; }))
        << "no inference thread took the chunk";
    // A spin of looks at once, far longer than the case: no sleep, no semaphore, until the word.
    constexpr anira::detail::BackoffSchedule k_long_spin{
        .m_immediate = 1 << 30,
        .m_first_sleep = std::chrono::microseconds(10)};
    std::atomic<bool> started{false};
    Core::WaitOutcome outcome = Core::WaitOutcome::Deadline;
    std::thread driver([&] {
        started.store(true);
        outcome = Core::wait_for_chunk(rig.m_session,
                                       *chunk,
                                       Clock::now() + k_long,
                                       Core::Waiter::Explicit,
                                       k_long_spin);
    });
    while (!started.load()) { std::this_thread::yield(); }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));  // the wait spins meanwhile
    EXPECT_FALSE(chunk->m_completion.done()) << "the gate holds the chunk";
    rig.m_gate.m_open.store(true);
    driver.join();
    EXPECT_EQ(outcome, Core::WaitOutcome::Done);
    EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U) << "the wait reached the semaphore";
    EXPECT_EQ(chunk->m_completion.semaphore().releases(), 0U) << "a completion released it";
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Collected);
}

// A warm-up pass whose inference threads leave while it waits fails at once with
// ANIRA_ERROR_INVALID_STATE, not at its k_warm_up_timeout: the one thread runs another handler's
// chunk on a closed gate while the pass's chunk waits in the queue behind it; the thread is asked
// to stop and the gate opened, and it leaves without the pass's chunk.
TEST(WarmUpPass, APassWhoseInferenceThreadsLeaveFailsAtOnce) {
    WaitRig busy(ANIRA_WAIT_BLOCKING, /*threads=*/0);
    ASSERT_NE(busy.m_session, nullptr);
    HostLoop loop(busy.m_context.m_context);
    anira_test::GateEngine gate;
    anira_test::Handler measured(busy.m_context,
                                 anira_test::mono_stream_model(),
                                 {},
                                 {},
                                 gate.engine());
    const anira_test::DestroyFirst destroy_first(measured, &gate);
    // A pass of one inference (its prepare runs one on the loop as well).
    ASSERT_EQ(measured.prepare(anira_test::explicit_contract(anira_test::k_block,
                                                             anira_test::k_rate,
                                                             ANIRA_MISS_ZEROS,
                                                             0.5,
                                                             5.0,
                                                             /*warmup_iterations=*/1)),
              ANIRA_OK)
        << measured.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(measured.m_handler);
    ASSERT_NE(session, nullptr);
    const int prepared_calls = gate.m_calls.load();
    busy.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(busy.push())) << "the thread takes this chunk and is held";
    if (!spin_until([&] { return busy.m_gate.m_entered.load() == 1; })) {
        busy.m_gate.m_open.store(true);
        FAIL() << "the thread never took the chunk";
    }

    anira_status thrown = ANIRA_OK;
    std::string message;
    std::chrono::steady_clock::duration took{};
    std::thread pass([&] {
        const auto start = Clock::now();
        try {
            static_cast<void>(Core::warm_up_plan(session, 0));
        } catch (const anira::StatusError& error) {
            thrown = error.status();
            message = error.what();
        }
        took = Clock::now() - start;
    });
    const bool waiting = spin_until([&] {
        for (const auto& chunk : session->m_struct_pool) {
            if (chunk->m_completion.has_waiter()) { return true; }
        }
        return false;
    });
    if (waiting) { loop.stop(); }
    busy.m_gate.m_open.store(true);
    pass.join();
    ASSERT_TRUE(waiting) << "the pass never waited for its chunk";
    EXPECT_EQ(thrown, ANIRA_ERROR_INVALID_STATE) << message;
    EXPECT_NE(message.find("lost its inference threads"), std::string::npos) << message;
    EXPECT_LT(took, Core::k_warm_up_timeout / 2) << "it waited towards the pass's timeout";
    EXPECT_EQ(gate.m_calls.load(), prepared_calls) << "the pass's chunk never ran";
}

#if defined(_WIN32)
// Windows (#282): a SPIN_BACKOFF wait sleeps on its session's high-resolution timer, which it
// makes the waiting thread's for the wait alone. A wait for a chunk held on the closed gate runs
// to its deadline of 1 ms; the shortest of 11 such waits ends under 8 ms, which a wait whose
// sleeps end on the system's 15.6 ms tick never meets (loose, as a bound on a time must be on a
// shared machine; test/support/timed_waits.h says how the waits are timed), and after each wait
// the thread has no timer installed again. The session's timer counts the sleeps it took (its
// test seam): every wait reached the last phase of the backoff, so each slept on it at least
// once. Where Windows has no high-resolution timer (before Windows 10 1803) the bound is not
// asserted.
TEST(WaitForChunkWindows, ASpinWaitSleepsOnTheSessionsTimer) {
    constexpr int k_waits = 11;
    constexpr auto k_deadline = std::chrono::milliseconds(1);
    WaitRig rig(ANIRA_WAIT_SPIN_BACKOFF);
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.in_flight();
    ASSERT_NE(chunk, nullptr);
    const std::vector<std::chrono::nanoseconds> waited =
        anira_test::timed_waits(k_waits, [&](Clock::time_point start) {
            const uint32_t sleeps_before = rig.m_session->hard_stream().m_driver_timer.sleeps();
            EXPECT_EQ(Core::wait_for_chunk(rig.m_session,
                                           *chunk,
                                           start + k_deadline,
                                           Core::Waiter::DriverRatio),
                      Core::WaitOutcome::Deadline);
            EXPECT_GT(rig.m_session->hard_stream().m_driver_timer.sleeps(), sleeps_before)
                << "the wait's sleeps did not go through the session's timer";
            EXPECT_EQ(anira::detail::HighResolutionTimer::of_this_thread(), nullptr)
                << "the wait left the session's timer installed";
        });
    rig.m_gate.m_open.store(true);
    const std::chrono::nanoseconds median = waited[k_waits / 2];
    EXPECT_GE(median, k_deadline);
    if (rig.m_session->hard_stream().m_driver_timer.is_high_resolution()) {
        EXPECT_LT(waited.front(), std::chrono::milliseconds(8))
            << "the wait's sleeps ended on the system's timer tick, not on the session's timer";
    }
}
#endif
