// anira/abi/thread.h: user-driven inference threads over a context with num_threads = 0,
// serving a C handler's session.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>
#include <tanh/core/threading/Thread.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#include <thread>
#include <utility>
#include <vector>

#include "../../extras/models/model_files.h"
#include "../support/log_record_collector.h"
#include "capi/thread_policy.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/ThreadGroup.h"

using namespace anira;

namespace {

// Generous hang guard, not a performance bound (see test_InferenceThread.cpp).
constexpr int k_timeout_s = 30;

struct UserThreadContext {
    UserThreadContext() {
        EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_realtime_threads(m_config, 0), ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_realtime_idle_wait(m_config, ANIRA_WAIT_SPIN_BACKOFF),
                  ANIRA_OK);
        EXPECT_EQ(anira_context_config_set_log_level(m_config, ANIRA_LOG_ERROR), ANIRA_OK);
        EXPECT_EQ(anira_context_create(m_config, &m_context, &m_err), ANIRA_OK) << m_err.message;
    }
    ~UserThreadContext() {
        anira_context_destroy(m_context);
        anira_context_config_destroy(m_config);
    }
    UserThreadContext(const UserThreadContext&) = delete;
    UserThreadContext& operator=(const UserThreadContext&) = delete;
    anira_context_config* m_config = nullptr;
    anira_context* m_context = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

}  // namespace

TEST(AbiInferenceThread, NullArgumentsAreRefused) {
    const UserThreadContext context;
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_inference_thread_create(nullptr, ANIRA_THREAD_REALTIME, &thread, &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(
        anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, nullptr, &err),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_inference_thread_has_exited(nullptr), 0U);
    EXPECT_EQ(anira_inference_thread_should_exit(nullptr), 0U);
    EXPECT_EQ(anira_inference_thread_is_running(nullptr), 0U);
    EXPECT_EQ(anira_inference_thread_execute(nullptr), 0U);
    EXPECT_EQ(anira_inference_thread_start(nullptr, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_inference_thread_stop(nullptr);
    anira_inference_thread_run_loop(nullptr);
    anira_inference_thread_destroy(nullptr);
}

TEST(AbiInferenceThread, TheFlagsFollowTheLoop) {
    const UserThreadContext context;
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(
        anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &thread, &err),
        ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira_inference_thread_is_running(thread), 0U);
    EXPECT_EQ(anira_inference_thread_should_exit(thread), 0U);
    EXPECT_EQ(anira_inference_thread_has_exited(thread), 0U);
    EXPECT_EQ(anira_inference_thread_execute(thread), 0U) << "nothing queued";
    EXPECT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_timeout_s);
    while (anira_inference_thread_is_running(thread) == 0U &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_NE(anira_inference_thread_is_running(thread), 0U);
    EXPECT_EQ(anira_inference_thread_has_exited(thread), 0U);
    // A second start while the loop runs is refused, not silently ignored.
    EXPECT_EQ(anira_inference_thread_start(thread, &err), ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(std::strstr(err.message, "already running"), nullptr) << err.message;
    anira_inference_thread_stop(thread);  // native: joins
    EXPECT_EQ(anira_inference_thread_is_running(thread), 0U);
    EXPECT_NE(anira_inference_thread_should_exit(thread), 0U);
    EXPECT_NE(anira_inference_thread_has_exited(thread), 0U);
    anira_inference_thread_destroy(thread);
}

TEST(AbiInferenceThread, RunLoopOnTheCallersOwnThread) {
    const UserThreadContext context;
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(
        anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &thread, &err),
        ANIRA_OK)
        << err.message;
    std::thread worker([thread] { anira_inference_thread_run_loop(thread); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_timeout_s);
    while (scheduler::InferenceThread::get_num_loop_active() == 0 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_GE(scheduler::InferenceThread::get_num_loop_active(), 1U);
    EXPECT_EQ(anira_inference_thread_has_exited(thread), 0U);
    EXPECT_EQ(Core::release_core_if_idle(), false) << "a thread inside its loop uses the core";
    anira_inference_thread_stop(thread);
    worker.join();
    EXPECT_NE(anira_inference_thread_has_exited(thread), 0U);
    anira_inference_thread_destroy(thread);
}

TEST(AbiInferenceThread, ServesASessionWithoutAPool) {
    constexpr uint32_t k_buffer_size = 512;
    constexpr double k_sample_rate = 44100.0;
    // Zero auto-pool threads: the user owns the threading.
    const anira_test::Context context(0);

    // The bundled gain model's custom row on the pass-through: one block run by the user's
    // thread is the whole check.
    const std::vector<anira_backend_id> candidates{{.struct_size = sizeof(anira_backend_id),
                                                    .engine = ANIRA_ENGINE_CUSTOM,
                                                    .provider = ANIRA_PROVIDER_CPU,
                                                    .engine_id = anira_test::k_custom}};
    anira_test::Handler handler(context, anira_test::gain_with_custom(), candidates);

    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(
        anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &thread, &err),
        ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;

    ASSERT_EQ(handler.prepare(
                  anira_test::file_contract(k_gain_contract_json, k_buffer_size, k_sample_rate)),
              ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(anira_num_realtime_threads(), 0U) << "no pool: the user's thread serves";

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
    // Submit-only: the available samples rise exactly when the user-driven thread has
    // executed the inference (see test_InferenceThread.cpp for why process() would race).
    const size_t prev_samples = anira_test::available(handler.m_handler);
    ASSERT_EQ(anira_handler_push_data(handler.m_handler, &block, 0), ANIRA_OK);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_timeout_s);
    while (anira_test::available(handler.m_handler) <= prev_samples) {
        if (std::chrono::steady_clock::now() > deadline) {
            FAIL() << "the user-driven inference thread did not process the block";
        }
        std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
    anira_inference_thread_stop(thread);
    EXPECT_NE(anira_inference_thread_has_exited(thread), 0U);
    anira_inference_thread_destroy(thread);
}

// ---- the two thread groups (#333) ------------------------------------------------------------

namespace {

const std::vector<anira_backend_id> k_custom_only{{.struct_size = sizeof(anira_backend_id),
                                                   .engine = ANIRA_ENGINE_CUSTOM,
                                                   .provider = ANIRA_PROVIDER_CPU,
                                                   .engine_id = anira_test::k_custom}};

/// One host block into the handler's input 0: one inference into the queue.
void push_block(anira_handler* handler) {
    const std::vector<float> in = anira_test::ramp(1);
    const std::array<const float*, 1> in_ptrs{in.data()};
    const anira_tensor tensor = anira_test::planar_f32(in_ptrs.data(), 1, anira_test::k_block);
    ASSERT_EQ(anira_handler_push_data(handler, &tensor, 0), ANIRA_OK);
}

anira_inference_thread* host_thread(const anira_test::Context& context, uint32_t classes) {
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_inference_thread_create(context.m_context, classes, &thread, &err), ANIRA_OK)
        << err.message;
    return thread;
}

#if defined(__linux__)
/// A thread's scheduling as /proc/self/task/<tid>/stat reports it.
struct TaskClass {
    int m_policy = -1;      ///< SCHED_OTHER, SCHED_FIFO, ... (field 41)
    int m_nice = 0;         ///< field 19
    int m_rt_priority = 0;  ///< the SCHED_FIFO / SCHED_RR priority, 0 otherwise (field 40)
};

/// The scheduling of the task whose directory is `task` (std::nullopt once it left).
std::optional<TaskClass> class_of_task(const std::filesystem::path& task) {
    std::ifstream stat(task / "stat");
    std::string text;
    if (!std::getline(stat, text)) { return std::nullopt; }
    // The name in field 2 sits in parentheses and may hold spaces: the fields after the last ')'
    // start with field 3.
    std::istringstream rest(text.substr(text.rfind(')') + 2));
    std::vector<std::string> fields{std::istream_iterator<std::string>(rest), {}};
    if (fields.size() < 39) { return std::nullopt; }
    return TaskClass{.m_policy = std::stoi(fields[38]),
                     .m_nice = std::stoi(fields[16]),
                     .m_rt_priority = std::stoi(fields[37])};
}

/// The scheduling of each thread of this process named `name` (/proc/self/task/<tid>/comm); a
/// thread that leaves while the directory is read is left out.
std::vector<TaskClass> threads_named(const std::string& name) {
    std::vector<TaskClass> found;
    std::error_code error;
    for (const std::filesystem::directory_entry& task :
         std::filesystem::directory_iterator("/proc/self/task", error)) {
        std::ifstream comm(task.path() / "comm");
        std::string line;
        if (!std::getline(comm, line) || line != name) { continue; }
        if (const std::optional<TaskClass> scheduling = class_of_task(task.path())) {
            found.push_back(*scheduling);
        }
    }
    return found;
}

/// How many threads are named `name` once that is `expected`, or after 5 s: a joined thread may
/// stay listed for a moment after its join returned (the join wakes before the task is reaped).
size_t count_settled(const std::string& name, size_t expected) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    size_t count = threads_named(name).size();
    while (count != expected && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        count = threads_named(name).size();
    }
    return count;
}

/// The calling thread's scheduling.
TaskClass this_thread_class() {
    return class_of_task(std::filesystem::path("/proc/self/task") / std::to_string(gettid()))
        .value_or(TaskClass{});
}

/// Whether a thread this thread starts may set `nice` on itself: a scratch thread tries it, so the
/// answer is the kernel's for anira's threads too (the same creator, rights, limits and cgroup).
bool nice_reachable(int nice) {
    bool reachable = false;
    std::thread probe(
        [nice, &reachable] { reachable = setpriority(PRIO_PROCESS, gettid(), nice) == 0; });
    probe.join();
    return reachable;
}

/// The nice a thread started by `creator` ends at when its level asks for `nice`: that, or the
/// inherited one where it may not set it (tanh-lib logs a Warning and keeps it).
int nice_granted(int nice, const TaskClass& creator) {
    return nice_reachable(nice) ? nice : creator.m_nice;
}

/// Whether a thread this thread starts may switch to SCHED_FIFO `priority`, asked of the kernel
/// by a scratch thread as nice_reachable does.
bool fifo_reachable(int priority) {
    bool reachable = false;
    std::thread probe([priority, &reachable] {
        // NOLINTNEXTLINE(misc-include-cleaner) <sched.h>'s (glibc defines it in a bits header)
        sched_param param{};
        param.sched_priority = priority;
        reachable = pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) == 0;
    });
    probe.join();
    return reachable;
}

/// The words tanh-lib's to_string(ThreadState) gives a SCHED_OTHER thread at `nice`.
std::string other_at(int nice) {
    return "(SCHED_OTHER, nice " + std::to_string(nice) + ")";
}
#endif

}  // namespace

// A host thread declares the classes of work it serves: ANIRA_THREAD_REALTIME,
// ANIRA_THREAD_NORMAL or both; 0 and any other bit are refused, never read as a default.
TEST(AbiThreadGroups, AHostThreadDeclaresItsClasses) {
    const UserThreadContext context;
    anira_error err = ANIRA_ERROR_INIT;
    for (const uint32_t refused : {0U, 4U, ANIRA_THREAD_REALTIME | 8U}) {
        anira_inference_thread* thread = nullptr;
        EXPECT_EQ(anira_inference_thread_create(context.m_context, refused, &thread, &err),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << refused;
        EXPECT_EQ(thread, nullptr);
        EXPECT_NE(std::strstr(err.message, "ANIRA_THREAD_REALTIME"), nullptr) << err.message;
    }
    for (const uint32_t classes : {ANIRA_THREAD_REALTIME,
                                   ANIRA_THREAD_NORMAL,
                                   ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL}) {
        anira_inference_thread* thread = nullptr;
        ASSERT_EQ(anira_inference_thread_create(context.m_context, classes, &thread, &err),
                  ANIRA_OK)
            << err.message;
        anira_inference_thread_destroy(thread);
    }
}

// Every Hard handler's work is REALTIME. A host thread that serves NORMAL work alone takes none
// of it while the realtime group has threads of its own to bring (NORMAL work comes with the
// Async contract): its execute runs nothing, and its loop, asleep on the NORMAL list's semaphore,
// is counted by no wait.
// A thread of the REALTIME class takes the block. Under a realtime ANIRA_THREADS_SHARED the
// normal threads run REALTIME work, a NORMAL host thread among them. A prepare whose work no
// thread serves yet says so.
TEST(AbiThreadGroups, ANormalHostThreadTakesRealtimeWorkOnlyUnderARealtimeShared) {
    for (const bool shared : {false, true}) {
        SCOPED_TRACE(shared ? "realtime threads SHARED" : "realtime threads 0");
        ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
        anira_test::RecordCollector collector;
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = shared ? ANIRA_THREADS_SHARED : 0U,
                                        .m_normal = 0U},
            ANIRA_LOG_WARNING);
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_TRUE(collector.has("no thread serves REALTIME work yet", "native"));
        EXPECT_EQ(collector.has("runs its REALTIME work on the normal threads", "native"), shared);
        EXPECT_EQ(anira_num_realtime_threads(), 0U);
        EXPECT_EQ(anira_num_normal_threads(), 0U);

        anira_inference_thread* normal = host_thread(context, ANIRA_THREAD_NORMAL);
        anira_inference_thread* realtime = host_thread(context, ANIRA_THREAD_REALTIME);
        push_block(handler.m_handler);
        if (shared) {
            EXPECT_EQ(anira_inference_thread_execute(normal), 1U) << "a normal thread runs it";
        } else {
            for (int i = 0; i < 10; ++i) {
                EXPECT_EQ(anira_inference_thread_execute(normal), 0U) << "no NORMAL work exists";
            }
            // Its loop takes NORMAL work alone and counts as no thread a wait may count on:
            // natively the start returns once the thread is inside its loop.
            anira_error err = ANIRA_ERROR_INIT;
            ASSERT_EQ(anira_inference_thread_start(normal, &err), ANIRA_OK) << err.message;
            EXPECT_NE(anira_inference_thread_is_running(normal), 0U);
            EXPECT_EQ(anira_inference_thread_has_exited(normal), 0U);
            EXPECT_EQ(scheduler::InferenceThread::get_num_loop_active(), 0U);
            EXPECT_EQ(anira_inference_thread_execute(realtime), 1U) << "a realtime thread runs it";
            anira_inference_thread_stop(normal);
            EXPECT_NE(anira_inference_thread_has_exited(normal), 0U);
        }
        anira_inference_thread_destroy(realtime);
        anira_inference_thread_destroy(normal);
    }
}

#if !defined(__EMSCRIPTEN__)
// #334's run-time check compares what the two groups got: on Linux the kernel's policies first
// (SCHED_FIFO and SCHED_RR above SCHED_OTHER and SCHED_BATCH, those above SCHED_IDLE), then two
// real-time threads by their priority and two others by their nice; elsewhere the level in
// effect. Equal is not above.
TEST(AbiThreadGroups, TheRealtimeThreadsAreAboveTheNormalOnesByWhatEachGot) {
    using thl::core::ThreadPriority;
    using thl::core::ThreadState;
    const auto state = [](ThreadPriority level, int policy, int fifo, int nice) {
        ThreadState granted;
        granted.m_priority = level;
        granted.m_linux.m_policy = policy;
        granted.m_linux.m_fifo_priority = fifo;
        granted.m_linux.m_nice = nice;
        return granted;
    };
#if defined(__linux__)
    const ThreadState fifo_4 = state(ThreadPriority::RealTime, SCHED_FIFO, 4, 0);
    const ThreadState fifo_2 = state(ThreadPriority::RealTime, SCHED_FIFO, 2, 0);
    const ThreadState nice_0 = state(ThreadPriority::Normal, SCHED_OTHER, 0, 0);
    const ThreadState nice_m10 = state(ThreadPriority::VeryHigh, SCHED_OTHER, 0, -10);
    const ThreadState idle = state(ThreadPriority::Background, SCHED_IDLE, 0, 19);
    constexpr int k_sched_deadline = 6;  // the kernel's uapi; glibc's <sched.h> does not name it
    const ThreadState deadline = state(ThreadPriority::RealTime, k_sched_deadline, 0, 0);
    EXPECT_TRUE(anira::capi::scheduled_above(fifo_4, nice_0));
    EXPECT_TRUE(anira::capi::scheduled_above(fifo_4, fifo_2));
    EXPECT_FALSE(anira::capi::scheduled_above(fifo_2, fifo_4));
    EXPECT_TRUE(anira::capi::scheduled_above(nice_m10, nice_0));
    EXPECT_FALSE(anira::capi::scheduled_above(nice_0, nice_0))
        << "a refused level: level with them";
    EXPECT_FALSE(anira::capi::scheduled_above(nice_0, fifo_2));
    EXPECT_TRUE(anira::capi::scheduled_above(nice_0, idle));
    EXPECT_FALSE(anira::capi::scheduled_above(fifo_4, deadline)) << "SCHED_DEADLINE runs first";
    EXPECT_TRUE(anira::capi::scheduled_above(deadline, fifo_4));
#else
    const ThreadState realtime = state(ThreadPriority::RealTime, 0, 0, 0);
    const ThreadState normal = state(ThreadPriority::Normal, 0, 0, 0);
    EXPECT_TRUE(anira::capi::scheduled_above(realtime, normal));
    EXPECT_FALSE(anira::capi::scheduled_above(normal, normal));
#endif
}
#endif

// A host thread waits by the idle wait of the group whose work it runs: under a realtime
// ANIRA_THREADS_SHARED a thread of the REALTIME class runs the normal threads' work and waits by
// their idle wait, the one the latency's pickup margin follows, not by the realtime threads'
// default.
TEST(AbiThreadGroups, AHostThreadOfASharedGroupWaitsByTheServingGroupsIdleWait) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const anira_test::Context context(
        anira_test::Context::Groups{.m_realtime = ANIRA_THREADS_SHARED,
                                    .m_normal = 0U,
                                    .m_normal_idle_wait = ANIRA_WAIT_SPIN_BACKOFF},
        ANIRA_LOG_ERROR);
    anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    for (const uint32_t classes : {ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL}) {
        SCOPED_TRACE(classes == ANIRA_THREAD_REALTIME ? "REALTIME" : "NORMAL");
        const std::unique_ptr<scheduler::InferenceThread> thread =
            Core::make_inference_thread(classes);
        EXPECT_EQ(thread->wait_strategy(), ANIRA_WAIT_SPIN_BACKOFF);
        EXPECT_TRUE(thread->takes_realtime_work()) << "the normal threads run REALTIME work";
    }
}

#ifndef __EMSCRIPTEN__
// What a group's policy hands tanh-lib, on every platform: AUTO resolved for the group (the
// realtime threads RealTime at SCHED_FIFO 4 and Apple's 7.5 ms within 15 ms, the normal threads
// Normal), the level's nice spelled out, the REALTIME fields on REALTIME alone and the relative
// priority below it.
TEST(AbiThreadGroups, AGroupsPolicyMapsToTanhLibsPolicy) {
    using anira::capi::resolved_policy;
    using anira::capi::to_thread_policy;
    const thl::core::ThreadPolicy realtime_auto = to_thread_policy(
        resolved_policy(ANIRA_THREAD_POLICY_INIT, scheduler::ThreadGroup::Realtime));
    EXPECT_EQ(realtime_auto.m_priority, thl::core::ThreadPriority::RealTime);
    EXPECT_EQ(realtime_auto.m_linux.m_fifo_priority, 4);
    EXPECT_EQ(realtime_auto.m_linux.m_nice, std::optional<int>{-10});
    EXPECT_EQ(realtime_auto.m_apple.m_time_constraint,
              (thl::core::RealtimeConstraint{.m_period_ms = 0.0,
                                             .m_computation_ms = 7.5,
                                             .m_constraint_ms = 15.0}));
    EXPECT_EQ(realtime_auto.m_apple.m_relative_priority, 0);
    const thl::core::ThreadPolicy normal_auto =
        to_thread_policy(resolved_policy(ANIRA_THREAD_POLICY_INIT, scheduler::ThreadGroup::Normal));
    EXPECT_EQ(normal_auto.m_priority, thl::core::ThreadPriority::Normal);
    EXPECT_EQ(normal_auto.m_linux.m_fifo_priority, 0);
    EXPECT_EQ(normal_auto.m_linux.m_nice, std::optional<int>{0});
    EXPECT_EQ(normal_auto.m_apple.m_time_constraint, thl::core::RealtimeConstraint{});

    anira_thread_policy set = ANIRA_THREAD_POLICY_INIT;
    set.linux_fifo_priority = 9;
    set.linux_nice = -3;
    set.apple_computation_ms = 2.5;
    set.apple_constraint_ms = 5.0;
    set.apple_period_ms = 10.0;
    const thl::core::ThreadPolicy realtime_set =
        to_thread_policy(resolved_policy(set, scheduler::ThreadGroup::Realtime));
    EXPECT_EQ(realtime_set.m_linux.m_fifo_priority, 9);
    EXPECT_EQ(realtime_set.m_linux.m_nice, std::optional<int>{-3});
    EXPECT_EQ(realtime_set.m_apple.m_time_constraint,
              (thl::core::RealtimeConstraint{.m_period_ms = 10.0,
                                             .m_computation_ms = 2.5,
                                             .m_constraint_ms = 5.0}));

    anira_thread_policy low = ANIRA_THREAD_POLICY_INIT;
    low.priority = ANIRA_THREAD_PRIORITY_LOW;
    low.apple_relative_priority = -4;
    const thl::core::ThreadPolicy normal_low =
        to_thread_policy(resolved_policy(low, scheduler::ThreadGroup::Normal));
    EXPECT_EQ(normal_low.m_priority, thl::core::ThreadPriority::Low);
    EXPECT_EQ(normal_low.m_linux.m_fifo_priority, 0);
    EXPECT_EQ(normal_low.m_linux.m_nice, std::optional<int>{10});
    EXPECT_EQ(normal_low.m_apple.m_time_constraint, thl::core::RealtimeConstraint{});
    EXPECT_EQ(normal_low.m_apple.m_relative_priority, -4);
}
#endif

#if defined(__linux__)
// The threads of a group carry its name and its OS class: the realtime threads "anira-realtime",
// the normal threads "anira-normal" (under a realtime SHARED they run every Hard handler's work) at
// the normal class: SCHED_OTHER at nice 0, set explicitly, so a thread started by a real-time one
// leaves its class (where the process runs at a higher nice without the right to lower it, that
// nice), and a host thread started by anira the name of the group of its classes. A thread that is
// gone leaves the listing a moment after its join (count_settled).
TEST(AbiThreadGroups, AGroupsThreadsCarryItsNameAndClass) {
    {
        ASSERT_TRUE(anira_test::fresh_core());
        const anira_test::Context context(anira_test::Context::Groups{.m_realtime = 2U});
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_num_realtime_threads(), 2U);
        EXPECT_EQ(anira_num_normal_threads(), 0U) << "a host of Hard handlers has none";
        EXPECT_EQ(count_settled("anira-realtime", 2U), 2U);
        EXPECT_EQ(count_settled("anira-normal", 0U), 0U);
    }
    {
        ASSERT_TRUE(anira_test::fresh_core());
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = ANIRA_THREADS_SHARED, .m_normal = 2U});
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_num_realtime_threads(), 0U);
        EXPECT_EQ(anira_num_normal_threads(), 2U) << "they run the Hard handler's work";
        EXPECT_EQ(count_settled("anira-normal", 2U), 2U);
        EXPECT_EQ(count_settled("anira-realtime", 0U), 0U);
        const TaskClass creator = this_thread_class();
        const std::vector<TaskClass> normals = threads_named("anira-normal");
        ASSERT_EQ(normals.size(), 2U) << "both threads' classes are read";
        for (const TaskClass& normal : normals) {
            EXPECT_EQ(normal.m_policy, SCHED_OTHER) << "NORMAL leaves an inherited class";
            EXPECT_EQ(normal.m_nice, nice_granted(0, creator));
        }
    }
    ASSERT_TRUE(anira_test::fresh_core());
    const UserThreadContext context;
    anira_error err = ANIRA_ERROR_INIT;
    for (const auto& [classes, name] :
         {std::pair{ANIRA_THREAD_REALTIME, "anira-realtime"},
          std::pair{ANIRA_THREAD_NORMAL, "anira-normal"},
          std::pair{ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL, "anira-realtime"}}) {
        anira_inference_thread* thread = nullptr;
        ASSERT_EQ(anira_inference_thread_create(context.m_context, classes, &thread, &err),
                  ANIRA_OK)
            << err.message;
        ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
        EXPECT_EQ(count_settled(name, 1U), 1U) << classes;
        anira_inference_thread_destroy(thread);
        EXPECT_EQ(count_settled(name, 0U), 0U) << classes;
    }
}

// The realtime threads' AUTO policy is REALTIME: SCHED_FIFO 4 where the user has rtprio rights
// (#250: below JACK2's clients at 5), VERY_HIGH at nice -10 where not (tanh-lib's fallback, with
// a Warning), and the nice they inherit where the nice is refused too. The prepare's Info record
// says what they got, and that the system did not grant the policy asked for where it did not.
TEST(AbiThreadGroups, TheRealtimeThreadsRunAtFifo4OrTheirFallbackAndTheInfoRecordSaysSo) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const anira_test::Context context(anira_test::Context::Groups{.m_realtime = 2U},
                                      ANIRA_LOG_INFO);
    anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    const TaskClass creator = this_thread_class();
    ASSERT_EQ(count_settled("anira-realtime", 2U), 2U);
    const std::vector<TaskClass> realtime = threads_named("anira-realtime");
    ASSERT_EQ(realtime.size(), 2U);
    std::string expected;
    if (fifo_reachable(4)) {
        for (const TaskClass& thread : realtime) {
            EXPECT_EQ(thread.m_policy, SCHED_FIFO);
            EXPECT_EQ(thread.m_rt_priority, 4);
        }
        expected = "2 started at RealTime (SCHED_FIFO 4)";
        EXPECT_FALSE(collector.has("the system did not grant the policy asked for", "native"));
    } else {
        const int nice = nice_granted(-10, creator);
        for (const TaskClass& thread : realtime) {
            EXPECT_EQ(thread.m_policy, SCHED_OTHER) << "RealTime refused: no SCHED_FIFO";
            EXPECT_EQ(thread.m_nice, nice);
        }
        expected = other_at(nice);
        EXPECT_TRUE(collector.has("the system did not grant the policy asked for", "native"));
        if (nice == -10) {
            EXPECT_TRUE(collector.has(("VeryHigh " + other_at(-10)).c_str(), "native"));
        }
    }
    EXPECT_TRUE(collector.has("realtime threads: 2 started at", "native"));
    EXPECT_TRUE(collector.has(expected.c_str(), "native")) << expected;
    EXPECT_TRUE(
        collector.has("under the policy RealTime (Linux: SCHED_FIFO 4, nice -10", "native"));
    EXPECT_FALSE(collector.has("Apple's time constraint is the context's", "native"))
        << "AUTO's constraint is anira's";
}

// A set SCHED_FIFO priority is what the realtime threads ask for, and get where the user may: the
// Info record names it either way.
TEST(AbiThreadGroups, ASetFifoPriorityIsWhatTheRealtimeThreadsAskFor) {
    ASSERT_TRUE(anira_test::fresh_core());
    ASSERT_EQ(count_settled("anira-realtime", 0U), 0U);
    anira_test::RecordCollector collector;
    anira_thread_policy fifo_3 = ANIRA_THREAD_POLICY_INIT;
    fifo_3.linux_fifo_priority = 3;
    fifo_3.apple_computation_ms = 5.0;  // named in the record as the context's
    fifo_3.apple_constraint_ms = 10.0;
    const anira_test::Context context(
        anira_test::Context::Groups{.m_realtime = 1U, .m_realtime_thread_policy = fifo_3},
        ANIRA_LOG_INFO);
    anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    EXPECT_TRUE(
        collector.has("under the policy RealTime (Linux: SCHED_FIFO 3, nice -10", "native"));
    EXPECT_TRUE(collector.has("Apple's time constraint is the context's", "native"));
    ASSERT_EQ(count_settled("anira-realtime", 1U), 1U);
    const TaskClass thread = threads_named("anira-realtime").front();
    if (fifo_reachable(3)) {
        EXPECT_EQ(thread.m_policy, SCHED_FIFO);
        EXPECT_EQ(thread.m_rt_priority, 3);
        EXPECT_TRUE(collector.has("1 started at RealTime (SCHED_FIFO 3)", "native"));
        EXPECT_FALSE(collector.has("the system did not grant the policy asked for", "native"));
    } else {
        EXPECT_EQ(thread.m_policy, SCHED_OTHER) << "RealTime refused: its fallback";
        EXPECT_TRUE(collector.has("the system did not grant the policy asked for", "native"));
    }
}

// A group's policy is what its threads apply: a realtime level below REALTIME (a host whose audio
// thread is SCHED_OTHER), the normal threads at BACKGROUND (SCHED_IDLE, which any thread may
// take), and a host thread anira starts the policy of the group that runs its work.
TEST(AbiThreadGroups, AGroupsThreadsApplyItsPolicy) {
    anira_thread_policy low = ANIRA_THREAD_POLICY_INIT;
    low.priority = ANIRA_THREAD_PRIORITY_LOW;
    anira_thread_policy background = ANIRA_THREAD_POLICY_INIT;
    background.priority = ANIRA_THREAD_PRIORITY_BACKGROUND;
    const TaskClass creator = this_thread_class();
    for (const std::optional<int32_t> nice :
         {std::optional<int32_t>{}, std::optional<int32_t>{15}}) {
        SCOPED_TRACE(nice ? "LOW at a set nice of 15" : "LOW at its own nice");
        ASSERT_TRUE(anira_test::fresh_core());
        ASSERT_EQ(count_settled("anira-realtime", 0U), 0U);
        anira_thread_policy realtime_policy = low;
        if (nice) { realtime_policy.linux_nice = *nice; }
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = 2U,
                                        .m_realtime_thread_policy = realtime_policy,
                                        .m_normal_thread_policy = background});
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        ASSERT_EQ(count_settled("anira-realtime", 2U), 2U);
        const std::vector<TaskClass> realtime = threads_named("anira-realtime");
        ASSERT_EQ(realtime.size(), 2U);
        for (const TaskClass& thread : realtime) {
            EXPECT_EQ(thread.m_policy, SCHED_OTHER);
            EXPECT_EQ(thread.m_nice, nice_granted(nice.value_or(10), creator)) << "LOW is nice 10";
        }
    }
    {
        ASSERT_TRUE(anira_test::fresh_core());
        ASSERT_EQ(count_settled("anira-normal", 0U), 0U);
        anira_test::RecordCollector collector;
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = ANIRA_THREADS_SHARED,
                                        .m_normal = 2U,
                                        .m_normal_thread_policy = background},
            ANIRA_LOG_INFO);
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        ASSERT_EQ(count_settled("anira-normal", 2U), 2U);
        const std::vector<TaskClass> normal = threads_named("anira-normal");
        ASSERT_EQ(normal.size(), 2U);
        for (const TaskClass& thread : normal) {
            EXPECT_EQ(thread.m_policy, SCHED_IDLE) << "BACKGROUND is SCHED_IDLE";
        }
        EXPECT_TRUE(collector.has(
            "normal threads: 2 started at Background (SCHED_IDLE), under the policy Background",
            "native"));
        EXPECT_FALSE(collector.has("realtime threads:", "native")) << "realtime SHARED: none";
        EXPECT_FALSE(collector.has("the system did not grant the policy asked for", "native"))
            << "SCHED_IDLE is granted to any thread";
    }
    {
        // A REALTIME host thread under a realtime SHARED runs the normal threads' work, and
        // their policy.
        ASSERT_TRUE(anira_test::fresh_core());
        ASSERT_EQ(count_settled("anira-realtime", 0U), 0U);
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = ANIRA_THREADS_SHARED,
                                        .m_normal = 0U,
                                        .m_normal_thread_policy = background});
        anira_inference_thread* thread = host_thread(context, ANIRA_THREAD_REALTIME);
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
        ASSERT_EQ(count_settled("anira-realtime", 1U), 1U);
        const std::vector<TaskClass> host = threads_named("anira-realtime");
        ASSERT_EQ(host.size(), 1U);
        EXPECT_EQ(host.front().m_policy, SCHED_IDLE);
        anira_inference_thread_destroy(thread);
    }
}

// The Info record compares what each thread got with what it asked for, the nice included: a
// nice the user may not set leaves the thread at the one it inherits, which may lie in the band of
// the level asked for (NORMAL at nice -5 without RLIMIT_NICE in a process at nice 0, LOW below the
// process's nice in one at a positive nice), and the record says so; where the nice is granted, it
// says nothing.
TEST(AbiThreadGroups, TheInfoRecordSaysWhenTheNiceIsNotGranted) {
    const TaskClass creator = this_thread_class();
    anira_thread_policy normal_nice = ANIRA_THREAD_POLICY_INIT;
    normal_nice.priority = ANIRA_THREAD_PRIORITY_NORMAL;
    normal_nice.linux_nice = -5;
    anira_thread_policy low_nice = ANIRA_THREAD_POLICY_INIT;
    low_nice.priority = ANIRA_THREAD_PRIORITY_LOW;
    low_nice.linux_nice = std::max(creator.m_nice - 1, -20);
    anira_thread_policy low = ANIRA_THREAD_POLICY_INIT;
    low.priority = ANIRA_THREAD_PRIORITY_LOW;
    anira_thread_policy background = ANIRA_THREAD_POLICY_INIT;
    background.priority = ANIRA_THREAD_PRIORITY_BACKGROUND;
    for (const auto& [realtime, normal] :
         {std::pair{normal_nice, low}, std::pair{low_nice, background}}) {
        SCOPED_TRACE("linux_nice " + std::to_string(realtime.linux_nice));
        ASSERT_TRUE(anira_test::fresh_core());
        ASSERT_EQ(count_settled("anira-realtime", 0U), 0U);
        anira_test::RecordCollector collector;
        const anira_test::Context context(
            anira_test::Context::Groups{.m_realtime = 1U,
                                        .m_realtime_thread_policy = realtime,
                                        .m_normal_thread_policy = normal},
            ANIRA_LOG_INFO);
        anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        ASSERT_EQ(count_settled("anira-realtime", 1U), 1U);
        const bool reachable = nice_reachable(realtime.linux_nice);
        EXPECT_EQ(threads_named("anira-realtime").front().m_nice,
                  reachable ? realtime.linux_nice : creator.m_nice);
        EXPECT_TRUE(collector.has("realtime threads: 1 started at", "native"));
        EXPECT_EQ(collector.has("the system did not grant the policy asked for", "native"),
                  !reachable);
    }
}

// The normal threads leave a class they would inherit: NORMAL sets SCHED_OTHER at nice 0
// explicitly (tanh-lib v0.9.0; v0.8.0's Normal set nothing). Started by a SCHED_BATCH thread,
// which any thread may become, they run SCHED_OTHER.
TEST(AbiThreadGroups, TheNormalThreadsLeaveTheirCreatorsClass) {
    ASSERT_TRUE(anira_test::fresh_core());
    ASSERT_EQ(count_settled("anira-normal", 0U), 0U);
    const anira_test::Context context(
        anira_test::Context::Groups{.m_realtime = ANIRA_THREADS_SHARED, .m_normal = 2U});
    anira_test::Handler handler(context, anira_test::gain_with_custom(), k_custom_only);
    bool batch = false;
    anira_status status = ANIRA_ERROR_INVALID_STATE;
    std::thread creator([&] {
        // NOLINTNEXTLINE(misc-include-cleaner) <sched.h>'s (glibc defines it in a bits header)
        const sched_param param{};
        batch = pthread_setschedparam(pthread_self(), SCHED_BATCH, &param) == 0;
        if (batch) { status = handler.prepare(anira_test::explicit_contract()); }
    });
    creator.join();
    if (!batch) { GTEST_SKIP() << "the system refuses SCHED_BATCH to a thread of this process"; }
    ASSERT_EQ(status, ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(count_settled("anira-normal", 2U), 2U);
    for (const TaskClass& normal : threads_named("anira-normal")) {
        EXPECT_EQ(normal.m_policy, SCHED_OTHER) << "not the creator's SCHED_BATCH";
    }
}

#endif
