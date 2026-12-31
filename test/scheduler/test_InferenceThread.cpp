#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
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
#include <thread>
#include <vector>

#include "../../extras/models/model_files.h"
#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "run_list_support.h"
#include "scheduler/Actor.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/RunList.h"
#include "scheduler/RunLists.h"
#include "scheduler/SessionElement.h"
#include "scheduler/ThreadGroup.h"
#include "scheduler/Warmup.h"

#if defined(_WIN32)
#include "utils/HighResolutionTimer.h"
#endif
#if defined(__APPLE__)
#include <tanh/core/threading/Thread.h>

#include <cmath>
#endif

// Generous hang-guard, not a performance bound: the loop below exits as soon as the
// block is processed, so a large timeout only affects the (failing) hang case. 2s was
// too tight and flaked on busy CI runners that starve the inference thread briefly.
constexpr int k_user_thread_timeout_s = 30;

using namespace anira;

// Drives a C handler on a context with no auto-pool threads — the caller creates
// and manages the scheduler's InferenceThread that actually runs inference. This is the
// same pattern the wasm build uses under the hood (one JS Worker per
// InferenceThread). The model is the bundled gain model's custom row on the
// pass-through: the case checks only that a user-driven thread runs one block.
TEST(UserManagedInferenceThread, ProcessesAudioWithoutAutoPool) {
    constexpr int k_buffer_size = 512;
    constexpr double k_sample_rate = 44100.0;

    // Zero auto-pool threads — the user owns the threading.
    const anira_test::Context context(0);
    const std::vector<anira_backend_id> candidates{{.struct_size = sizeof(anira_backend_id),
                                                    .engine = ANIRA_ENGINE_CUSTOM,
                                                    .provider = ANIRA_PROVIDER_CPU,
                                                    .engine_id = anira_test::k_custom}};
    anira_test::Handler handler(context, anira_test::gain_with_custom(), candidates);

    auto user_thread = Core::make_inference_thread(ANIRA_THREAD_REALTIME);
    ASSERT_NE(user_thread, nullptr);
    user_thread->start();

    ASSERT_EQ(handler.prepare(
                  anira_test::file_contract(k_gain_contract_json, k_buffer_size, k_sample_rate)),
              ANIRA_OK)
        << handler.m_err.message;

    std::vector<float> test_buffer(k_buffer_size);
    for (size_t i = 0; i < k_buffer_size; ++i) {
        test_buffer[i] = static_cast<float>(i) / k_buffer_size;
    }
    const std::array<float*, 1> channels{test_buffer.data()};
    const std::array<int64_t, 2> shape{1, k_buffer_size};
    anira_tensor block{};
    anira_tensor_init_host_planar(&block,
                                  static_cast<const void*>(channels.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());

    const size_t prev_samples = anira_test::available(handler.m_handler);
    // Submit-only: push_data() enqueues the inference but never pops from the
    // receive buffer, so the available samples are a monotone signal here — they
    // rise above prev_samples exactly when the user-managed thread has executed
    // the inference and its output was collected. process() must not be used for
    // this check: it pops one block of (latency) samples on the way out, so the
    // level returns to exactly prev_samples once the inference lands, and the
    // comparison races the inference thread (hangs when inference completes
    // within process(), exits early when it does not).
    ASSERT_EQ(anira_handler_push_data(handler.m_handler, &block, 0), ANIRA_OK);

    auto start = std::chrono::system_clock::now();
    while (anira_test::available(handler.m_handler) <= prev_samples) {
        if (std::chrono::system_clock::now() >
            start + std::chrono::duration<long int>(k_user_thread_timeout_s)) {
            FAIL() << "User-managed inference thread did not process the block";
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }

    // stop() joins the underlying std::thread on native builds, so by the
    // time it returns the run loop has fully exited.
    user_thread->stop();
    ASSERT_FALSE(user_thread->is_running());
}

namespace {

/// The pass-through that sleeps k_sleep_ms in every call: a job whose time on the inference
/// thread is known from below.
class SleepingEngine final : public anira_test::GateEngine {
public:
    static constexpr int k_sleep_ms = 3;
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        std::this_thread::sleep_for(std::chrono::milliseconds(k_sleep_ms));
        return anira_test::passthrough(ctx);
    }
};

constexpr int64_t k_ns_per_ms = int64_t{1000} * 1000;
/// What the two hooks of anira_test::spinning_processor() take at least, in ms.
constexpr int k_before_ms = anira_test::k_spin_before_ms;
constexpr int k_after_ms = anira_test::k_spin_after_ms;

/// anira_test::spinning_processor() without an id: `before` and `after` say which of the two
/// inference hooks it fills.
anira_processor_desc spinning_processor(bool before, bool after) {
    return anira_test::spinning_processor(nullptr, before, after);
}

/// Pushes one block of the mono stream into a handler nothing else drives and waits for its
/// job's done signal: the chunk that ran it (what the job wrote is read behind that signal), or
/// nothing when no job completed in time.
std::shared_ptr<SessionElement::ThreadSafeStruct> run_one_job(
    anira_handler* handler,
    const std::shared_ptr<SessionElement>& session) {
    std::vector<float> samples(anira_test::k_block, 0.25F);
    const std::array<float*, 1> channels{samples.data()};
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(anira_test::k_block)};
    anira_tensor block{};
    anira_tensor_init_host_planar(&block,
                                  static_cast<const void*>(channels.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    EXPECT_EQ(anira_handler_push_data(handler, &block, 0), ANIRA_OK);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(k_user_thread_timeout_s);
    while (std::chrono::steady_clock::now() < deadline) {
        for (const auto& chunk : session->m_struct_pool) {
            if (chunk->m_completion.done()) { return chunk; }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return nullptr;
}

/// The explicit contract with a warm-up of one inference (ANIRA_WARMUP_FIXED 1): what
/// Core::warm_up_plan() runs in run_one_timed_job().
anira::ContractHandle one_pass_contract() {
    return anira_test::explicit_contract(anira_test::k_block,
                                         anira_test::k_rate,
                                         ANIRA_MISS_BYPASS,
                                         0.0,
                                         5.0,
                                         1);
}

/// Runs a warm-up pass of one inference of plan 0 on the inference thread (the handler's
/// contract is one_pass_contract()) and returns the chunk the pass timed: the one struct of the
/// pool whose m_timed is set (the job's times are read behind its done signal, which the pass
/// waited for), or nothing.
std::shared_ptr<SessionElement::ThreadSafeStruct> run_one_timed_job(
    const std::shared_ptr<SessionElement>& session) {
    const WarmupFigure figure = Core::warm_up_plan(session, 0);
    EXPECT_EQ(figure.m_iterations, 1U);
    std::shared_ptr<SessionElement::ThreadSafeStruct> timed;
    for (const auto& chunk : session->m_struct_pool) {
        if (!chunk->m_timed) { continue; }
        EXPECT_EQ(timed, nullptr) << "a pass of one inference times one chunk";
        timed = chunk;
    }
    return timed;
}

}  // namespace

// The pickup margin of each wait strategy (#297), the values the guides and the CHANGELOG give: the
// backoff schedule's longest sleep under ANIRA_WAIT_SPIN_BACKOFF, 100 us (on WebAssembly too), on
// Windows 500 us, with the lateness of its timer's sleep; one wake from the queue's semaphore under
// ANIRA_WAIT_BLOCKING, 100 us on every platform; worst_pickup_ms gives them in milliseconds, what
// a session's sizing reads.
TEST(InferenceThreadTiming, EachWaitStrategyHasItsPickupMargin) {
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        EXPECT_EQ(scheduler::InferenceThread::worst_pickup(wait),
                  anira_test::by_pickup(wait,
                                        std::chrono::microseconds(100),
                                        std::chrono::microseconds(500)));
        EXPECT_DOUBLE_EQ(scheduler::InferenceThread::worst_pickup_ms(wait),
                         anira_test::by_pickup(wait, 0.1, 0.5));
    }
}

// A warm-up pass's job records its time on the inference thread in its chunk (the hooks and the
// engine call, the wait for an instance excluded): at least what the engine slept, never a
// figure asserted beyond that bound. A pipeline without a processor has no inference hook to
// time: the two hook times stay 0.
TEST(InferenceThreadTiming, AWarmUpJobRecordsItsTimeOnTheInferenceThread) {
    const anira_test::Context context(1);
    SleepingEngine engine;
    anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const int calls = engine.m_calls.load();

    const std::shared_ptr<SessionElement::ThreadSafeStruct> chunk = run_one_timed_job(session);
    ASSERT_NE(chunk, nullptr) << "the pass timed no chunk";
    EXPECT_GE(chunk->m_inference_ns, int64_t{SleepingEngine::k_sleep_ms} * k_ns_per_ms)
        << "the job's time includes the engine call";
    EXPECT_EQ(chunk->m_before_inference_ns, 0);
    EXPECT_EQ(chunk->m_after_inference_ns, 0);
    EXPECT_EQ(engine.m_calls.load(), calls + 1);
}

// Only a warm-up pass's chunk is timed: a stream's inference reads no clock, neither around the
// job nor around the processor's two hooks, so its chunk's three times stay as they were (here a
// value no clock reading gives). The stream's chunk is formed in the struct the pass timed just
// before (the first free one), whose flag the stream's pre_process clears.
TEST(InferenceThreadTiming, AStreamJobReadsNoClock) {
    constexpr int64_t k_untouched = -1;
    const anira_test::Context context(1);
    SleepingEngine engine;
    const std::array<anira_processor_desc, 1> processors{spinning_processor(true, true)};
    anira_test::Handler handler(context,
                                anira_test::mono_stream_model(),
                                {},
                                processors,
                                engine.engine());
    ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const std::shared_ptr<SessionElement::ThreadSafeStruct> timed = run_one_timed_job(session);
    ASSERT_NE(timed, nullptr) << "the pass timed no chunk";
    EXPECT_GT(timed->m_before_inference_ns, 0) << "the pass's chunk is timed, its hooks too";
    for (const auto& chunk : session->m_struct_pool) {
        chunk->m_inference_ns = k_untouched;
        chunk->m_before_inference_ns = k_untouched;
        chunk->m_after_inference_ns = k_untouched;
    }
    const int calls = engine.m_calls.load();

    const std::shared_ptr<SessionElement::ThreadSafeStruct> chunk =
        run_one_job(handler.m_handler, session);
    ASSERT_NE(chunk, nullptr) << "no job completed";
    EXPECT_EQ(chunk, timed) << "the stream's chunk is formed in the first free struct";
    EXPECT_EQ(engine.m_calls.load(), calls + 1) << "the stream's job ran its engine";
    EXPECT_FALSE(chunk->m_timed);
    EXPECT_EQ(chunk->m_inference_ns, k_untouched);
    EXPECT_EQ(chunk->m_before_inference_ns, k_untouched);
    EXPECT_EQ(chunk->m_after_inference_ns, k_untouched);
}

// The processor's own call of each inference hook is timed inside a warm-up job, each on its own:
// at least what the hook spun, and the engine's sleep, which lies between the two hooks, is in
// the job's time and in neither hook's.
TEST(InferenceThreadTiming, AFilledInferenceHookIsTimedOnItsOwn) {
    const anira_test::Context context(1);
    SleepingEngine engine;
    const std::array<anira_processor_desc, 1> processors{spinning_processor(true, true)};
    anira_test::Handler handler(context,
                                anira_test::mono_stream_model(),
                                {},
                                processors,
                                engine.engine());
    ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);

    const std::shared_ptr<SessionElement::ThreadSafeStruct> chunk = run_one_timed_job(session);
    ASSERT_NE(chunk, nullptr) << "the pass timed no chunk";
    EXPECT_GE(chunk->m_before_inference_ns, int64_t{k_before_ms} * k_ns_per_ms);
    EXPECT_GE(chunk->m_after_inference_ns, int64_t{k_after_ms} * k_ns_per_ms);
    EXPECT_GE(chunk->m_inference_ns - chunk->m_before_inference_ns - chunk->m_after_inference_ns,
              int64_t{SleepingEngine::k_sleep_ms} * k_ns_per_ms)
        << "a hook's time holds the engine call";
}

// A hook the processor does not fill is not timed: its field stays 0 beside the filled one's.
TEST(InferenceThreadTiming, AHookTheProcessorDoesNotFillStaysZero) {
    const anira_test::Context context(1);
    {
        const std::array<anira_processor_desc, 1> processors{spinning_processor(true, false)};
        anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, processors);
        ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
        const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const std::shared_ptr<SessionElement::ThreadSafeStruct> chunk = run_one_timed_job(session);
        ASSERT_NE(chunk, nullptr) << "the pass timed no chunk";
        EXPECT_GE(chunk->m_before_inference_ns, int64_t{k_before_ms} * k_ns_per_ms);
        EXPECT_EQ(chunk->m_after_inference_ns, 0);
    }
    {
        const std::array<anira_processor_desc, 1> processors{spinning_processor(false, true)};
        anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, processors);
        ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
        const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const std::shared_ptr<SessionElement::ThreadSafeStruct> chunk = run_one_timed_job(session);
        ASSERT_NE(chunk, nullptr) << "the pass timed no chunk";
        EXPECT_EQ(chunk->m_before_inference_ns, 0);
        EXPECT_GE(chunk->m_after_inference_ns, int64_t{k_after_ms} * k_ns_per_ms);
    }
}

// A warm-up pass's figure carries the two hook times beside the whole: each at least what its
// hook spun in every inference of the pass, the whole at least both together (every job holds
// its own two hooks). Without a processor both are 0.
TEST(InferenceThreadTiming, AWarmUpPassGivesTheHookTimesBesideTheWhole) {
    constexpr uint32_t k_pass = 2;  // the inferences of a pass (ANIRA_WARMUP_FIXED)
    const anira_test::Context context(1);
    const anira::ContractHandle contract = anira_test::explicit_contract(anira_test::k_block,
                                                                         anira_test::k_rate,
                                                                         ANIRA_MISS_BYPASS,
                                                                         0.0,
                                                                         5.0,
                                                                         k_pass);
    {
        const std::array<anira_processor_desc, 1> processors{spinning_processor(true, true)};
        anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, processors);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const WarmupFigure figure = Core::warm_up_plan(session, 0);
        EXPECT_EQ(figure.m_iterations, k_pass);
        EXPECT_GE(figure.m_before_inference_ms, static_cast<double>(k_before_ms));
        EXPECT_GE(figure.m_after_inference_ms, static_cast<double>(k_after_ms));
        EXPECT_GE(figure.m_measured_ms, static_cast<double>(k_before_ms + k_after_ms));
        EXPECT_GE(figure.m_measured_ms, figure.m_before_inference_ms);
        EXPECT_GE(figure.m_measured_ms, figure.m_after_inference_ms);
    }
    {
        anira_test::Handler handler(context, anira_test::mono_stream_model());
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const WarmupFigure figure = Core::warm_up_plan(session, 0);
        EXPECT_EQ(figure.m_iterations, k_pass);
        EXPECT_GT(figure.m_measured_ms, 0.0);
        EXPECT_EQ(figure.m_before_inference_ms, 0.0);
        EXPECT_EQ(figure.m_after_inference_ms, 0.0);
    }
}

#if defined(__APPLE__)
namespace {

/// The time-constraint policy of the realtime threads on Apple platforms while the context
/// leaves it AUTO (capi/thread_policy.cpp, #255), in milliseconds: no period, 7.5 ms of
/// computation within 15 ms.
constexpr double k_pool_period_ms = 0.0;
constexpr double k_pool_computation_ms = 7.5;
constexpr double k_pool_constraint_ms = 15.0;
/// How far a value read back may lie from the one asked for: rounding to Mach absolute time
/// alone (1 ns on Intel, 1/24 us on Apple silicon; both values convert exactly on either).
constexpr double k_read_back_ms = 1e-3;

/// Whether `state` is the pool's policy, in force: set with the pool's values, and the thread in
/// the real-time band now (not demoted by the kernel's fail-safe).
bool runs_the_pool_policy(const thl::core::AppleThreadState& state) {
    const thl::core::RealtimeConstraint& constraint = state.m_time_constraint;
    return state.m_time_constraint_set && state.m_running_realtime &&
           std::abs(constraint.m_period_ms - k_pool_period_ms) <= k_read_back_ms &&
           std::abs(constraint.m_computation_ms - k_pool_computation_ms) <= k_read_back_ms &&
           std::abs(constraint.m_constraint_ms - k_pool_constraint_ms) <= k_read_back_ms;
}

/// The pass-through that reads, on the thread of every call, what that thread is scheduled under
/// (thl::core::Thread::current_state().m_apple: Mach calls, no clock): the first call's
/// state, for the messages, and how many calls ran without the pool's policy.
class RealtimeStateEngine final : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const thl::core::AppleThreadState state = thl::core::Thread::current_state().m_apple;
        if (!m_first_taken.exchange(true)) {
            m_first = state;
            m_first_ready.store(true, std::memory_order::release);
        }
        if (!runs_the_pool_policy(state)) { m_without_policy.fetch_add(1); }
        return anira_test::passthrough(ctx);
    }

    std::atomic<bool> m_first_taken{false};
    std::atomic<bool> m_first_ready{false};
    thl::core::AppleThreadState m_first;  ///< written once, before m_first_ready
    std::atomic<int> m_without_policy{0};
};

/// Whether the system grants the pool's policy to a thread of this process: a thread of the
/// test's own asks for it and ends. A virtual machine may refuse it (CI's macOS runners).
bool system_grants_the_pool_policy() {
    bool granted = false;
    std::thread probe([&granted] {
        thl::core::ThreadPolicy policy{.m_priority = thl::core::ThreadPriority::RealTime};
        policy.m_apple.m_time_constraint = {.m_period_ms = k_pool_period_ms,
                                            .m_computation_ms = k_pool_computation_ms,
                                            .m_constraint_ms = k_pool_constraint_ms};
        granted = thl::core::Thread::set_current_policy(policy);
    });
    probe.join();
    return granted;
}

}  // namespace
#endif

// A pool thread runs its jobs under the Mach time-constraint policy on Apple platforms, with the
// pool's values (#255): the engine call of the warm-up's job and of a stream's reads them on its
// thread. Skipped where there is no such policy (Linux, Windows; no WebAssembly build runs this
// suite) and where the system refuses it to a thread of the test's own.
TEST(InferenceThreadRealtime, APoolThreadRunsItsJobsUnderThePoolsTimeConstraint) {
#if !defined(__APPLE__)
    GTEST_SKIP() << "no time-constraint policy on this platform";
#else
    if (!system_grants_the_pool_policy()) {
        GTEST_SKIP() << "the system refuses the time-constraint policy to a thread of this process";
    }
    const anira_test::Context context(1);
    RealtimeStateEngine engine;
    anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    ASSERT_NE(run_one_job(handler.m_handler, session), nullptr) << "no job completed";
    EXPECT_GE(engine.m_calls.load(), 2) << "the warm-up's job and the stream's";
    ASSERT_TRUE(engine.m_first_ready.load(std::memory_order::acquire));
    const thl::core::AppleThreadState& first = engine.m_first;
    EXPECT_TRUE(first.m_time_constraint_set);
    EXPECT_TRUE(first.m_running_realtime) << "the thread is out of the real-time band";
    EXPECT_NEAR(first.m_time_constraint.m_period_ms, k_pool_period_ms, k_read_back_ms);
    EXPECT_NEAR(first.m_time_constraint.m_computation_ms, k_pool_computation_ms, k_read_back_ms);
    EXPECT_NEAR(first.m_time_constraint.m_constraint_ms, k_pool_constraint_ms, k_read_back_ms);
    EXPECT_EQ(engine.m_without_policy.load(), 0) << "a call ran without the pool's policy";
#endif
}

#if defined(_WIN32)
namespace {

/// The pass-through that looks, on the thread of every call, whether that thread has a
/// high-resolution timer to sleep on (detail::HighResolutionTimer::of_this_thread(), #282), and
/// whether the call ran on the thread m_caller names.
class TimerSeamEngine final : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        if (detail::HighResolutionTimer::of_this_thread() == nullptr) {
            m_without_timer.fetch_add(1);
        }
        if (std::this_thread::get_id() == m_caller) { m_on_caller.fetch_add(1); }
        return anira_test::passthrough(ctx);
    }

    std::thread::id m_caller;  ///< set before the first call
    std::atomic<int> m_without_timer{0};
    std::atomic<int> m_on_caller{0};
};

}  // namespace

// A pool thread runs every job with its object's timer installed, a warm-up pass's and a stream's:
// the backoffs inside a job (the engine room's wait for a free instance) sleep on it.
TEST(InferenceThreadTimer, APoolThreadRunsItsJobsWithItsTimer) {
    const anira_test::Context context(1);
    TimerSeamEngine engine;
    anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(one_pass_contract()), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<SessionElement> session = anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    ASSERT_NE(run_one_job(handler.m_handler, session), nullptr) << "no job completed";
    EXPECT_GE(engine.m_calls.load(), 2) << "the warm-up's job and the stream's";
    EXPECT_EQ(engine.m_without_timer.load(), 0);
}

// A host thread lent to the pool through execute() (anira_inference_thread_execute) runs the jobs
// it takes with the object's timer installed, for the call alone: after the call the thread has
// none again. Without a pool thread in the process only the host thread can have run the job.
TEST(InferenceThreadTimer, AHostThreadRunsItsJobsWithTheTimerOfItsExecute) {
    const anira_test::Context context(0);
    TimerSeamEngine engine;
    engine.m_caller = std::this_thread::get_id();
    anira_test::Handler handler(context, anira_test::mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    const std::unique_ptr<scheduler::InferenceThread> lent =
        Core::make_inference_thread(ANIRA_THREAD_REALTIME);
    ASSERT_NE(lent, nullptr);
    const bool no_pool = scheduler::InferenceThread::get_num_active_threads() == 0;

    std::vector<float> samples(anira_test::k_block, 0.25F);
    const std::array<float*, 1> channels{samples.data()};
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(anira_test::k_block)};
    anira_tensor block{};
    anira_tensor_init_host_planar(&block,
                                  static_cast<const void*>(channels.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    ASSERT_EQ(anira_handler_push_data(handler.m_handler, &block, 0), ANIRA_OK);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(k_user_thread_timeout_s);
    while (engine.m_calls.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        static_cast<void>(lent->execute());
        EXPECT_EQ(detail::HighResolutionTimer::of_this_thread(), nullptr)
            << "execute() leaves the timer installed";
    }
    ASSERT_GE(engine.m_calls.load(), 1) << "no job ran";
    EXPECT_EQ(engine.m_without_timer.load(), 0);
    if (no_pool) { EXPECT_GE(engine.m_on_caller.load(), 1) << "execute() ran no job"; }
}
#endif

namespace {

/// What the pick seam of the test below does once the pick has claimed an instance for its job:
/// pops the job, as the winner of the race for it would, so that the pick gives the instance back.
struct PopAtClaim {
    const anira_test::JobStandIn* m_jobs = nullptr;
    bool m_done = false;
};

void pop_at_claim(void* context, scheduler::RunList::PickSeamPoint point) {
    auto& at = *static_cast<PopAtClaim*>(context);
    if (point != scheduler::RunList::PickSeamPoint::Claimed || at.m_done) { return; }
    at.m_done = true;
    uint64_t head = 0;
    scheduler::ChunkRef ref;
    ASSERT_TRUE(at.m_jobs->session().m_actor.peek(head, ref));
    ASSERT_TRUE(at.m_jobs->session().m_actor.pop(head));
}

}  // namespace

// A pick that gives back an instance of an Async load after a lost race owes a unit on both
// classes' semaphores: Async handlers of both classes share a load (D26), so the instance may let
// a REALTIME job start. A thread of NORMAL work alone, whose pick claims the model's instance and
// then loses the job to another popper, posts on the NORMAL semaphore it picked under and on the
// REALTIME one.
TEST(InferenceThreadLists, AnInstanceGivenBackAfterALostRaceIsOwedToBothClasses) {
    scheduler::RunLists lists;
    auto model = anira_test::slots_only(1);
    const anira_test::JobStandIn jobs(0, 1, 4);
    lists.m_normal.add(jobs.session());
    ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
    {
        scheduler::InferenceThread normal(lists,
                                          ANIRA_WAIT_BLOCKING,
                                          scheduler::ThreadGroup::Normal,
                                          ANIRA_THREAD_NORMAL);
        lists.m_normal.post(1);  // the job's unit
        PopAtClaim at{.m_jobs = &jobs};
        scheduler::RunList::set_pick_seam(&pop_at_claim, &at);
        EXPECT_FALSE(normal.execute()) << "the job went to the other popper";
        scheduler::RunList::set_pick_seam(nullptr, nullptr);
        EXPECT_EQ(model->free_instances(), 1U) << "the instance given back";
        EXPECT_TRUE(lists.m_realtime.try_take_unit()) << "the REALTIME side got no unit";
        EXPECT_TRUE(lists.m_normal.try_take_unit()) << "the NORMAL side got no unit";
    }
    lists.m_normal.remove(jobs.session());
}

// The same for a thread that serves REALTIME work while NORMAL work has a thread of its own: its
// pick that gives an Async load's instance back owes the REALTIME semaphore and the NORMAL one.
TEST(InferenceThreadLists, ARealtimeThreadsAcrossUnitReachesTheNormalRoute) {
    scheduler::RunLists lists;
    auto model = anira_test::slots_only(1);
    const anira_test::JobStandIn jobs(50, 1, 4);
    lists.m_realtime.add(jobs.session());
    ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
    {
        scheduler::InferenceThread normal(lists,
                                          ANIRA_WAIT_BLOCKING,
                                          scheduler::ThreadGroup::Normal,
                                          ANIRA_THREAD_NORMAL);
        normal.enter_lists();  // NORMAL units go to the NORMAL semaphore from here
        while (lists.m_normal.try_take_unit()) {}  // the join's own unit
        scheduler::InferenceThread realtime(lists,
                                            ANIRA_WAIT_BLOCKING,
                                            scheduler::ThreadGroup::Realtime,
                                            ANIRA_THREAD_REALTIME);
        realtime.enter_lists();
        while (lists.m_realtime.try_take_unit()) {}
        lists.m_realtime.post(1);  // the job's unit
        PopAtClaim at{.m_jobs = &jobs};
        scheduler::RunList::set_pick_seam(&pop_at_claim, &at);
        EXPECT_FALSE(realtime.execute()) << "the job went to the other popper";
        scheduler::RunList::set_pick_seam(nullptr, nullptr);
        EXPECT_TRUE(lists.m_normal.try_take_unit()) << "the NORMAL side got no unit";
        EXPECT_TRUE(lists.m_realtime.try_take_unit()) << "the REALTIME side got no unit";
    }
    lists.m_realtime.remove(jobs.session());
}

// A thread object is among the lists' users from its making to its destruction, and counted in
// their counts (the reserve's threads, the NORMAL takers) only from enter_lists(), once: an object
// made and never entered moves neither the reserve's limit nor the route of NORMAL units.
TEST(InferenceThreadLists, AnObjectCountsInOnceEnteredAndOutAtItsDestruction) {
    scheduler::RunLists lists;
    {
        scheduler::InferenceThread realtime(lists,
                                            ANIRA_WAIT_BLOCKING,
                                            scheduler::ThreadGroup::Realtime,
                                            ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL);
        scheduler::InferenceThread normal(lists,
                                          ANIRA_WAIT_BLOCKING,
                                          scheduler::ThreadGroup::Normal,
                                          ANIRA_THREAD_NORMAL);
        EXPECT_EQ(lists.m_objects.load(), 2U);
        EXPECT_EQ(lists.m_reserve.threads(), 0U) << "made, not entered";
        EXPECT_EQ(lists.normal_takers(), 0U);
        realtime.enter_lists();
        realtime.enter_lists();
        EXPECT_EQ(lists.m_reserve.threads(), 1U) << "counted once";
        EXPECT_TRUE(lists.normal_on_realtime());
        normal.enter_lists();
        EXPECT_FALSE(lists.normal_on_realtime());
        EXPECT_EQ(lists.normal_takers(), 2U);
    }
    EXPECT_EQ(lists.m_objects.load(), 0U);
    EXPECT_EQ(lists.m_reserve.threads(), 0U);
    EXPECT_EQ(lists.normal_takers(), 0U);
}

// The cap of an inference thread's post (InferenceThread::owe_unit) is the thread objects that take
// units on the semaphore, one at least: on the REALTIME list's those that serve REALTIME work, on
// the NORMAL list's those that serve NORMAL work alone. One at least: a unit stays for a thread
// counted in later.
TEST(InferenceThreadLists, ThePostsCapIsTheTakersOfTheSemaphoreOneAtLeast) {
    scheduler::RunLists lists;
    EXPECT_EQ(lists.takers_on(lists.m_realtime), 1U) << "none counted: one";
    EXPECT_EQ(lists.takers_on(lists.m_normal), 1U);
    scheduler::InferenceThread both(lists,
                                    ANIRA_WAIT_BLOCKING,
                                    scheduler::ThreadGroup::Realtime,
                                    ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL);
    scheduler::InferenceThread realtime(lists,
                                        ANIRA_WAIT_BLOCKING,
                                        scheduler::ThreadGroup::Realtime,
                                        ANIRA_THREAD_REALTIME);
    scheduler::InferenceThread first(lists,
                                     ANIRA_WAIT_BLOCKING,
                                     scheduler::ThreadGroup::Normal,
                                     ANIRA_THREAD_NORMAL);
    scheduler::InferenceThread second(lists,
                                      ANIRA_WAIT_BLOCKING,
                                      scheduler::ThreadGroup::Normal,
                                      ANIRA_THREAD_NORMAL);
    both.enter_lists();
    realtime.enter_lists();
    EXPECT_EQ(lists.takers_on(lists.m_realtime), 2U) << "both threads serve REALTIME work";
    EXPECT_EQ(lists.takers_on(lists.m_normal), 1U) << "none serves NORMAL work alone: one";
    first.enter_lists();
    second.enter_lists();
    EXPECT_EQ(lists.takers_on(lists.m_normal), 2U);
    EXPECT_EQ(lists.takers_on(lists.m_realtime), 2U);
}

#if !defined(__EMSCRIPTEN__)
// An inference thread under ANIRA_WAIT_BLOCKING sleeps on the run list's semaphore between
// chunks and sees its stop within a slice of its wait (5 ms, as late as the kernel's own timeout
// allows): a stop of a thread asleep there joins long before any chunk comes.
TEST(InferenceThreadWait, ABlockingThreadAsleepOnTheRunListStops) {
    scheduler::RunLists lists;
    const scheduler::RunList& list = lists.m_realtime;
    scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
    ASSERT_TRUE(thread.start());
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (list.sleepers() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_EQ(list.sleepers(), 1U) << "the idle thread sleeps on the run list's semaphore";
    const auto stop = std::chrono::steady_clock::now();
    thread.stop();
    EXPECT_LT(std::chrono::steady_clock::now() - stop, std::chrono::seconds(1));
    EXPECT_EQ(list.sleepers(), 0U);
}
#endif

// ---- the units a thread owes
// ----------------------------------------------------------------------

#if !defined(__EMSCRIPTEN__)
namespace {

/// Waits until `done` holds, at most 20 s; whether it held.
template <typename Done>
bool eventually(Done&& done) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

/// Waits until `sleepers` threads wait on the run list's semaphore, and then a little longer: a
/// waiter counts itself before it enters the kernel, and one between the two would take a unit
/// added without a wake. Whether they came.
bool asleep(const scheduler::RunList& list, uint32_t sleepers) {
    if (!eventually([&list, sleepers] { return list.sleepers() == sleepers; })) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    return true;
}

/// A thread of the test that waits on the run list's semaphore and picks nothing: asleep in the
/// kernel until a unit is posted with a wake (a unit added without one stays unseen) or 10 s pass,
/// when it counts as having taken nothing.
class Waiter {
public:
    explicit Waiter(scheduler::RunList& list)
        : m_thread([this, &list] {
            // A unit taken at the deadline does not count: a thread that adds units without a
            // wake leaves one in the count for the waiter's last look.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            m_took.store(list.take_unit_until(deadline) &&
                         std::chrono::steady_clock::now() < deadline);
        }) {}
    ~Waiter() { join(); }
    Waiter(const Waiter&) = delete;
    Waiter& operator=(const Waiter&) = delete;
    Waiter(Waiter&&) = delete;
    Waiter& operator=(Waiter&&) = delete;

    /// Whether a unit came: joins the thread first.
    bool took() {
        join();
        return m_took.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_took{false};
    std::thread m_thread;  ///< last: it starts in the constructor
};

}  // namespace

// A thread in its loop that gives an instance back takes the unit for the chunk behind it itself:
// two threads asleep, one woken for the first of two chunks of a model of one instance, and the
// second chunk runs without a second wake (the other thread sleeps on).
TEST(InferenceThreadUnits, AFinisherInItsLoopTakesItsOwnUnitWithoutAWake) {
    auto model = anira_test::slots_only(1);
    const anira_test::StandIn session(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread first(lists, ANIRA_WAIT_BLOCKING);
        scheduler::InferenceThread second(lists, ANIRA_WAIT_BLOCKING);
        ASSERT_TRUE(first.start());
        ASSERT_TRUE(second.start());
        ASSERT_TRUE(eventually([&list] { return list.sleepers() == 2; }));
        const uint32_t wakes = list.wake_calls();
        ASSERT_TRUE(session.push(0, 100, model.get()));
        ASSERT_TRUE(session.push(1, 200, model.get()));
        list.post(1);
        ASSERT_TRUE(eventually([&session] {
            return session.session().m_struct_pool[0]->m_completion.done() &&
                   session.session().m_struct_pool[1]->m_completion.done();
        }));
        EXPECT_LE(list.wake_calls() - wakes, 1U) << "the finisher woke a sleeper for its own unit";
        EXPECT_EQ(model->free_instances(), 1U);
    }
    list.remove(session.session());
}

// A loop that ends wakes one thread asleep on the run list, for a unit it added for itself and
// had no turn left to take: a thread in its loop and a waiter asleep, the thread stopped, and the
// waiter is woken. The waiter is the test's (one sleep in the kernel, registered throughout): a
// second inference thread sleeps in slices of 5 ms and is no waiter between two of them, and the
// two threads' slices, started together, end together, so the ending loop's wake (a system call
// only while a thread sleeps there) found none under load (7 of 200).
TEST(InferenceThreadUnits, ALoopThatEndsWakesAThreadAsleep) {
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
    ASSERT_TRUE(thread.start());
    Waiter waiter(list);
    ASSERT_TRUE(asleep(list, 2));
    const uint32_t wakes = list.wake_calls();
    thread.stop();
    EXPECT_GE(list.wake_calls() - wakes, 1U) << "the ending loop woke nobody";
    list.post(1);  // the waiter's end: the wake added no unit
    EXPECT_TRUE(waiter.took());
}

// A host's execute() that runs a chunk posts for the chunk behind its release with a wake: it
// looks no more. A model of one instance and its two chunks: the host runs the first, and a thread
// asleep on the semaphore is woken for the second, one system call.
TEST(InferenceThreadUnits, AHostsExecuteWakesASleeperForTheChunkBehindIt) {
    auto model = anira_test::slots_only(1);
    const anira_test::StandIn session(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread host(lists, ANIRA_WAIT_BLOCKING);
        Waiter waiter(list);
        ASSERT_TRUE(asleep(list, 1));
        ASSERT_TRUE(session.push(0, 100, model.get()));
        ASSERT_TRUE(session.push(1, 200, model.get()));
        list.add_units(1);
        const uint32_t wakes = list.wake_calls();
        EXPECT_TRUE(host.execute()) << "the first chunk";
        EXPECT_EQ(list.wake_calls() - wakes, 1U) << "the host's post woke nobody";
        EXPECT_TRUE(waiter.took());
    }
    list.remove(session.session());
}

// A host's pick that owes a unit posts it with a wake: it looks no more. Its pick takes a chunk
// without a model and leaves a head on a model with a free instance behind it (a unit owed, its
// push's having gone to the pick); a thread asleep on the semaphore is woken, a system call. The
// host's look behind its chunk may post a second unit for the same head (#337), which the
// waiter, running nothing, leaves on the ring: a spurious wake, never a lost one.
TEST(InferenceThreadUnits, AHostsPickThatOwesAUnitWakesASleeper) {
    auto model = anira_test::slots_only(1);
    const anira_test::StandIn session(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread host(lists, ANIRA_WAIT_BLOCKING);
        Waiter waiter(list);
        ASSERT_TRUE(asleep(list, 1));
        ASSERT_TRUE(session.push(0, 100));
        ASSERT_TRUE(session.push(1, 200, model.get()));
        list.add_units(1);
        const uint32_t wakes = list.wake_calls();
        EXPECT_TRUE(host.execute()) << "the chunk without a model";
        EXPECT_GE(list.wake_calls() - wakes, 1U) << "the owed unit woke nobody";
        EXPECT_TRUE(waiter.took());
    }
    list.remove(session.session());
}

// A unit owed behind a chunk and refused at the cap (the semaphore holds a unit for every thread
// that takes units there: units a driver added and wakes for only behind its call) still wakes a
// sleeper, which takes one of them; the thread's own next look wakes nobody. One realtime thread
// object, so the cap is one; two chunks of a session, the look behind the first finds the second.
TEST(InferenceThreadUnits, AUnitRefusedAtTheCapStillWakesASleeper) {
    const anira_test::StandIn session(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread thread(lists,
                                          ANIRA_WAIT_BLOCKING,
                                          scheduler::ThreadGroup::Realtime,
                                          ANIRA_THREAD_REALTIME);
        thread.enter_lists();
        while (list.try_take_unit()) {}  // the join's own unit
        ASSERT_EQ(lists.takers_on(list), 1U);
        for (const bool own_look : {false, true}) {
            SCOPED_TRACE(own_look ? "the own next look" : "a post with a wake");
            ASSERT_TRUE(session.push(0, 100));
            ASSERT_TRUE(session.push(1, 200));
            scheduler::Taken taken;  // pick() takes no unit: its caller holds one
            ASSERT_TRUE(thread.pick(taken, /*looping=*/false));
            EXPECT_EQ(taken.m_owed, scheduler::Owed::Nothing) << "one session on the list";
            Waiter waiter(list);
            ASSERT_TRUE(asleep(list, 1));
            list.add_units(1);  // a driver's unit, its wake not yet made: the count at the cap
            const uint32_t wakes = list.wake_calls();
            thread.finish_chunk(taken, /*looping=*/own_look, nullptr, false);
            if (own_look) {
                EXPECT_EQ(list.wake_calls(), wakes) << "the own next look woke a sleeper";
                list.wake(1);  // the driver's wake, behind its call
            } else {
                EXPECT_EQ(list.wake_calls() - wakes, 1U) << "the refused post woke nobody";
            }
            EXPECT_TRUE(waiter.took());
            EXPECT_FALSE(list.try_take_unit()) << "the refused post added a unit";
            ASSERT_TRUE(thread.pick(taken, /*looping=*/false));
            anira_test::give_back(taken);
            while (list.try_take_unit()) {}
        }
    }
    list.remove(session.session());
}

// A pick in a thread's loop that takes a chunk and owes a unit posts it with a wake: the thread
// runs that chunk now, so a thread asleep is woken for the unit, one system call. The loop takes
// a chunk without a model and leaves a head on a model with a free instance behind it. (Who then
// takes the unit is a race: the test's waiter, which runs nothing, or the loop at its next look.)
TEST(InferenceThreadUnits, ALoopsPickThatTakesAChunkAndOwesAUnitWakesASleeper) {
    auto model = anira_test::slots_only(1);
    const anira_test::StandIn session(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread looping(lists, ANIRA_WAIT_BLOCKING);
        ASSERT_TRUE(looping.start());
        const Waiter waiter(list);
        ASSERT_TRUE(asleep(list, 2));
        ASSERT_TRUE(session.push(0, 100));
        ASSERT_TRUE(session.push(1, 200, model.get()));
        const uint32_t wakes = list.wake_calls();
        // No wake: the loop finds the unit at the end of its slice; the waiter sleeps on.
        list.add_units(1);
        // The pick posts what it owes before it runs the chunk it took.
        EXPECT_TRUE(eventually(
            [&session] { return session.session().m_struct_pool[0]->m_completion.done(); }));
        EXPECT_EQ(list.wake_calls() - wakes, 1U)
            << "the owed unit went to the loop's own count, without a wake";
        looping.stop();
        list.post(1);  // the waiter's unit, should the loop have taken the owed one
    }
    list.remove(session.session());
}

#if defined(ANIRA_TEST_SEAMS)
namespace {

/// What the pick seam of the test below does inside a host's execute(), once: it starts the
/// object's own loop (the race of a host's call with a loop that begins behind its check), adds a
/// unit for the loop, and waits until the thread asleep on the semaphore got a unit.
struct LoopBesideTheHost {
    scheduler::InferenceThread* m_thread = nullptr;
    scheduler::RunList* m_list = nullptr;
    Waiter* m_waiter = nullptr;
    bool m_done = false;
    bool m_waiter_took = false;
};

void start_the_loop(void* context, scheduler::RunList::PickSeamPoint point) {
    auto& beside = *static_cast<LoopBesideTheHost*>(context);
    if (point != scheduler::RunList::PickSeamPoint::Claimed || beside.m_done) { return; }
    beside.m_done = true;
    EXPECT_TRUE(beside.m_thread->start());
    beside.m_list->add_units(1);
    beside.m_waiter_took = beside.m_waiter->took();
}

}  // namespace

// A loop whose pick is refused because a host's execute() on the same object is inside its own
// (the host passed its check before the loop began) owes its unit to a sleeper: it posts it with
// a wake instead of taking it back at its next look, which would be refused again.
TEST(InferenceThreadUnits, ALoopRefusedByItsSlotsOtherUserWakesASleeper) {
    auto model = anira_test::slots_only(1);
    const anira_test::StandIn session(80, 1);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
        Waiter waiter(list);
        ASSERT_TRUE(asleep(list, 1));
        ASSERT_TRUE(session.push(0, 100, model.get()));
        LoopBesideTheHost beside{.m_thread = &thread, .m_list = &list, .m_waiter = &waiter};
        scheduler::RunList::set_pick_seam(&start_the_loop, &beside);
        list.add_units(1);
        EXPECT_TRUE(thread.execute()) << "the host's chunk";
        scheduler::RunList::set_pick_seam(nullptr, nullptr);
        EXPECT_TRUE(beside.m_done);
        EXPECT_TRUE(beside.m_waiter_took) << "the refused loop's unit woke nobody";
        thread.stop();
    }
    list.remove(session.session());
}
#endif

// An object whose own loop runs serves no execute() beside it: its loop is the one user of its
// reader slot. The call takes nothing and returns false, though a chunk may start.
TEST(InferenceThreadUnits, ExecuteBesideTheObjectsOwnLoopTakesNothing) {
    const anira_test::StandIn session(80, 1);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(session.session());
    {
        scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
        ASSERT_TRUE(thread.start());
        ASSERT_TRUE(eventually([&list] { return list.sleepers() == 1; }));
        ASSERT_TRUE(session.push(0, 100));
        list.add_units(1);
        EXPECT_FALSE(thread.execute());
        thread.stop();
    }
    list.remove(session.session());
}
#endif

#if !defined(__EMSCRIPTEN__)
// Behind every chunk it ran, a thread looks at the whole list and owes a unit for any chunk that
// may start, not only its own session's next one (#337). The list here holds two chunks of two
// stateful sessions and one unit: the other unit went into a pick that took the first chunk, or
// into a pick that found nothing because a push tore its scan. The host's thread takes the first
// chunk with the unit, and its let-go looks: the second chunk gets the unit, and the next
// execute() takes it. Before, a let-go looked at its own ring alone, and the second chunk waited
// for a push that, at a stream's end, never came (the hang of VariantSet's add beside a playing
// stateful handler and its twin).
// The first chunk is a stateful session's (its pick takes a hold) or a chunk that claims neither a
// hold nor an instance: the look comes behind either.
TEST(InferenceThreadUnits, AThreadBehindItsChunkPostsForAChunkOfAnotherSession) {
    for (const bool held : {true, false}) {
        const anira_test::StandIn first(90, 1, /*one_at_a_time=*/held);
        const anira_test::StandIn second(80, 1, /*one_at_a_time=*/true);
        scheduler::RunLists lists;
        scheduler::RunList& list = lists.m_realtime;
        list.add(first.session());
        list.add(second.session());
        {
            scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
            ASSERT_TRUE(first.push(0, 100));
            ASSERT_TRUE(second.push(0, 100));
            list.add_units(1);
            EXPECT_TRUE(thread.execute()) << "the first session's chunk";
            EXPECT_TRUE(first.actor().empty());
            EXPECT_FALSE(first.actor().held());
            EXPECT_TRUE(thread.execute())
                << (held ? "behind a hold" : "behind a chunk that took nothing")
                << ": the second session's chunk got no unit";
            EXPECT_TRUE(second.actor().empty());
            thread.stop();
        }
        list.remove(first.session());
        list.remove(second.session());
    }
}

namespace {

/// The units posted on `list`'s semaphore and not taken (counted by taking them, then added back:
/// no thread runs).
uint32_t units_on(scheduler::RunList& list) {
    uint32_t count = 0;
    while (list.try_take_unit()) { ++count; }
    list.add_units(count);
    return count;
}

}  // namespace

// A pick that takes a Hard chunk between its push and the push's look spends the unit it came
// with, which stood for another chunk, and the look reads the pick's claim (the last instance of
// the chunk's model, or the hold of a session whose chunks run one at a time) and posts nothing:
// the pick owes the unit, since its scan saw that other chunk (#337's follow-up). Here an Async
// job and its unit, then a Hard chunk of a higher priority pushed, a realtime thread's pick with
// the job's unit, and the push's look behind it: a unit is left for the job.
TEST(InferenceThreadUnits, APickThatTakesAHardChunkAheadOfItsPushsLookOwesTheUnitItCameWith) {
    for (const bool held : {false, true}) {
        SCOPED_TRACE(held ? "a session held" : "an instance claimed");
        auto model = anira_test::slots_only(2);
        auto hard_model = anira_test::slots_only(1);
        engine::Loaded* const looked = held ? nullptr : hard_model.get();
        const anira_test::JobStandIn jobs(60, 2, 8);
        const anira_test::StandIn hard(80, 2, /*one_at_a_time=*/held);
        scheduler::RunLists lists;
        scheduler::RunList& list = lists.m_realtime;
        list.add(jobs.session());
        list.add(hard.session());
        {
            scheduler::InferenceThread thread(lists,
                                              ANIRA_WAIT_BLOCKING,
                                              scheduler::ThreadGroup::Realtime,
                                              ANIRA_THREAD_REALTIME);
            thread.enter_lists();
            while (list.try_take_unit()) {}  // the join's own unit
            ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
            lists.post_for_job(jobs.session());
            ASSERT_TRUE(hard.push(0, 1000, looked));
            // The thread wakes with the job's unit and takes the Hard chunk, which its order puts
            // first; the push's look comes behind the pick.
            ASSERT_TRUE(list.try_take_unit());
            scheduler::Taken taken;
            ASSERT_TRUE(thread.pick(taken, /*looping=*/false));
            EXPECT_FALSE(taken.m_job) << "the pick took the Hard chunk";
            EXPECT_FALSE(lists.post_for_chunk(hard.actor(), looked))
                << "the look reads the pick's claim";
            EXPECT_EQ(units_on(list), 1U) << "no unit left for the job";
            thread.finish_chunk(taken, /*looping=*/false, nullptr, false);
            while (list.try_take_unit()) {}
        }
        uint64_t head = 0;
        scheduler::ChunkRef ref;
        while (jobs.session().m_actor.peek(head, ref)) {
            static_cast<void>(jobs.session().m_actor.pop(head));
        }
        list.remove(jobs.session());
        list.remove(hard.session());
    }
}

// The same while NORMAL work rides on the REALTIME semaphore (no thread serves NORMAL work alone,
// one serves both classes): the unit the pick came with stood for a NORMAL job its REALTIME scan
// does not read. The pick looks at the NORMAL list and owes the unit there.
TEST(InferenceThreadUnits, APickThatTakesAHardChunkAheadOfItsPushsLookOwesItForRidingNormalWork) {
    auto model = anira_test::slots_only(2);
    auto hard_model = anira_test::slots_only(1);
    const anira_test::JobStandIn jobs(0, 2, 8);
    jobs.session().m_work_class = ANIRA_THREAD_NORMAL;
    const anira_test::StandIn hard(80, 2);
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    lists.m_normal.add(jobs.session());
    list.add(hard.session());
    {
        scheduler::InferenceThread thread(lists,
                                          ANIRA_WAIT_BLOCKING,
                                          scheduler::ThreadGroup::Realtime,
                                          ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL);
        thread.enter_lists();
        ASSERT_TRUE(lists.normal_on_realtime());
        while (list.try_take_unit()) {}  // the join's own units
        ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
        lists.post_for_job(jobs.session());  // on the REALTIME semaphore, where NORMAL work rides
        ASSERT_TRUE(hard.push(0, 1000, hard_model.get()));
        ASSERT_TRUE(list.try_take_unit());
        scheduler::Taken taken;
        ASSERT_TRUE(thread.pick(taken, /*looping=*/false));
        EXPECT_FALSE(taken.m_job) << "the pick took the Hard chunk";
        EXPECT_FALSE(lists.post_for_chunk(hard.actor(), hard_model.get()))
            << "the look reads the pick's claim";
        EXPECT_EQ(units_on(list), 1U) << "no unit left for the NORMAL job";
        thread.finish_chunk(taken, /*looping=*/false, nullptr, false);
        while (list.try_take_unit()) {}
        while (lists.m_normal.try_take_unit()) {}
    }
    uint64_t head = 0;
    scheduler::ChunkRef ref;
    while (jobs.session().m_actor.peek(head, ref)) {
        static_cast<void>(jobs.session().m_actor.pop(head));
    }
    lists.m_normal.remove(jobs.session());
    list.remove(hard.session());
}
#endif

namespace {

/// Holds a starting thread between its count in the loop count and its in-loop mark for 20 ms,
/// as the OS taking it off its CPU there would.
void hold_the_loop_entry(void* /*context*/) noexcept {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
}

}  // namespace

// start() returns once the thread is inside its loop, and by then the loop count the _wait twins
// and the warm-up read counts it: a thread held between the two at its entry leaves start()
// waiting, not returned with the count at 0. Marked in the loop before it was counted, such a
// thread let every _wait twin called right after the prepare refuse ANIRA_ERROR_INVALID_STATE
// (AbiCallWindows.TheOverlapIsRetainedAcrossWindowsOfEveryLength under ThreadSanitizer on a
// loaded runner, its five calls in 40 ms).
TEST(InferenceThreadStart, AStartedThreadIsCountedInItsLoopWhenStartReturns) {
    ASSERT_FALSE(scheduler::InferenceThread::any_loop_active());
    scheduler::RunLists lists;
    const scheduler::RunList& list = lists.m_realtime;
    scheduler::InferenceThread::set_loop_entry_seam(&hold_the_loop_entry, nullptr);
    {
        scheduler::InferenceThread thread(lists, ANIRA_WAIT_BLOCKING);
        ASSERT_TRUE(thread.start());
        EXPECT_TRUE(scheduler::InferenceThread::any_loop_active())
            << "start() returned before the loop count counted the thread";
        thread.stop();
    }
    scheduler::InferenceThread::set_loop_entry_seam(nullptr, nullptr);
    EXPECT_FALSE(scheduler::InferenceThread::any_loop_active());
}
