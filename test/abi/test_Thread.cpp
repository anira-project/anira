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
#include <sched.h>
#include <unistd.h>
#endif
#include <thread>
#include <utility>
#include <vector>

#include "../../extras/models/model_files.h"
#include "../support/log_record_collector.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"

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
    int m_policy = -1;  ///< SCHED_OTHER, SCHED_FIFO, ... (field 41)
    int m_nice = 0;     ///< field 19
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
    return TaskClass{.m_policy = std::stoi(fields[38]), .m_nice = std::stoi(fields[16])};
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
// Async contract): its execute runs nothing and its loop waits for its stop, counted by no wait.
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
            // Its loop waits for its stop and counts as no thread in its loop: natively the start
            // returns once the thread is inside its loop.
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
        EXPECT_TRUE(thread->takes_queue_work()) << "the normal threads run REALTIME work";
    }
}

#if defined(__linux__)
// The threads of a group carry its name and its OS class: the realtime threads "anira-realtime",
// the normal threads "anira-normal" (under a realtime SHARED they run every Hard handler's work) at
// the normal class, no real-time policy and the nice of the thread that started them (tanh-lib
// v0.8.0's ThreadPriority::Normal sets nothing; #334 sets it explicitly), and a host thread started
// by anira the name of the group of its classes. A thread that is gone leaves the listing a moment
// after its join (count_settled).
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
        // The creator's class, whatever it is; no real-time policy unless the test runs under
        // one itself (chrt, a real-time harness).
        const bool creator_realtime =
            creator.m_policy == SCHED_FIFO || creator.m_policy == SCHED_RR;
        const std::vector<TaskClass> normals = threads_named("anira-normal");
        ASSERT_EQ(normals.size(), 2U) << "both threads' classes are read";
        for (const TaskClass& normal : normals) {
            EXPECT_EQ(normal.m_policy, creator.m_policy)
                << "the policy of the thread that started it";
            if (!creator_realtime) {
                EXPECT_NE(normal.m_policy, SCHED_FIFO);
                EXPECT_NE(normal.m_policy, SCHED_RR);
            }
            EXPECT_EQ(normal.m_nice, creator.m_nice) << "the nice of the thread that started it";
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
#endif
