// The engine room's interface (src/engines/Adapter.h: Loaded, Prepared, Executor) and the
// legacy adapter over the 2.x virtual, driven directly: no core, no session. The claim loop
// under several threads, the exclusive path, a session's own executor beside the shared slots
// (on every built-in engine of the build too), the float32 helpers of the built-in adapters, the
// 2.x plan table as requests, the copies the legacy adapter makes around a descriptor that names
// other memory than the struct's buffer, and a call's engine extents (call_extents, CallSlot,
// the built-in engines' ANIRA_ENGINE_FLAG_DYNAMIC_TIME, ONNX Runtime at each call's extent).

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "utils/Logger.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>  // NOLINT(modernize-deprecated-headers) POSIX: clock_gettime, CLOCK_THREAD_CPUTIME_ID
#endif

#include "capi/validate.h"
#include "data_dependent_models.h"
#include "engine_test_support.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "gtest/gtest.h"
#include "utils/StatusError.h"

namespace {

using anira::StatusError;
using anira::engine::Bindings;
using anira::engine::BuiltinEngine;
using anira::engine::EngineTensor;
using anira::engine::Executor;
using anira::engine::ExecutorLoaded;
using anira::engine::ExtentRule;
using anira::engine::Loaded;
using anira::engine::Model;
using anira::engine::Prepared;
using anira::engine::PrepareRequest;
using anira::engine::SlotBinding;
using anira::engine::StopSignal;
using anira::engine::TensorInfo;

constexpr size_t k_block = 512;

// A record of one float32 tensor of `dims`.
TensorInfo f32_tensor(const std::string& name, std::vector<int64_t> dims) {
    TensorInfo tensor;
    tensor.m_name = name;
    tensor.m_dims = std::move(dims);
    size_t elements = 1;
    for (const int64_t extent : tensor.m_dims) { elements *= static_cast<size_t>(extent); }
    tensor.m_num_elements = elements;
    return tensor;
}

// A record of one float32 tensor of `dims` that the entry's tensors record names `engine_name`.
TensorInfo named_tensor(const std::string& name,
                        const std::string& engine_name,
                        std::vector<int64_t> dims) {
    TensorInfo tensor = f32_tensor(name, std::move(dims));
    tensor.m_export_name = engine_name;
    return tensor;
}

// One float32 tensor of an engine's side.
EngineTensor engine_f32(const std::string& name, std::vector<int64_t> dims) {
    EngineTensor tensor;
    tensor.m_name = name;
    tensor.m_dims = std::move(dims);
    tensor.m_dtype = ANIRA_DTYPE_F32;
    tensor.m_type_word = "float32";
    return tensor;
}

// The StatusError a call throws; a failure of the case when it throws nothing else.
template <typename Call>
anira::StatusError status_error_of(Call&& call) {
    try {
        call();
    } catch (const anira::StatusError& error) { return error; }
    ADD_FAILURE() << "no StatusError was thrown";
    return {ANIRA_OK, ""};
}

// A descriptor over `data` as the packed float32 block of `dims`.
anira_tensor descriptor_over(std::vector<float>& data, const std::vector<int64_t>& dims) {
    anira_tensor tensor{};
    anira_tensor_init_host(&tensor,
                           data.data(),
                           ANIRA_DTYPE_F32,
                           static_cast<uint32_t>(dims.size()),
                           dims.data());
    return tensor;
}

// A model of one [1, 1, k_block] float32 tensor per side.
Model gain_model(uint32_t instances = 1) {
    Model model;
    model.m_engine = ANIRA_ENGINE_NONE;
    model.m_path = "placeholder";
    model.m_inputs.push_back(f32_tensor("audio_in", {1, 1, k_block}));
    model.m_outputs.push_back(f32_tensor("audio_out", {1, 1, k_block}));
    model.m_instances = instances;
    return model;
}

/// The init record the core hands an engine: the level in effect, no thread pool, no context.
anira_init_info init_info() {
    anira_init_info info = ANIRA_INIT_INFO_INIT;
    info.log_level = static_cast<uint32_t>(anira::get_log_level());
    return info;
}

/// What every executor of a RecordingLoaded records: the calls, whether two calls ever ran at
/// once on one executor, the calls per shared slot, the calls out of range, the resets and the
/// flags of the last call, and the calls and resets per executor (in the order they were made:
/// the probe is 0). A closed gate (m_open false) holds every call inside process, after it
/// counted itself in m_entered, until the gate opens.
struct Recording {
    static constexpr uint32_t k_max_instances = 8;
    static constexpr uint32_t k_max_executors = 8;

    std::atomic<bool> m_open{true};
    std::atomic<uint32_t> m_entered{0};
    std::atomic<uint32_t> m_calls{0};
    std::atomic<uint32_t> m_overlaps{0};
    std::atomic<uint32_t> m_out_of_range{0};
    std::atomic<uint32_t> m_resets{0};
    std::atomic<uint32_t> m_reset_instance{k_max_instances};
    std::atomic<uint32_t> m_last_flags{0};
    std::atomic<uint32_t> m_own_calls{0};
    std::atomic<uint32_t> m_executors_made{0};
    std::array<std::atomic<uint32_t>, k_max_instances> m_per_instance{};
    std::array<std::atomic<uint32_t>, k_max_executors> m_per_executor{};
    std::array<std::atomic<uint32_t>, k_max_executors> m_resets_per_executor{};
    anira_status m_status = ANIRA_OK;
    std::chrono::microseconds m_hold{200};
};

/// One executor: records into the shared Recording; its own busy flag tells an overlap.
class RecordingExecutor final : public Executor {
public:
    explicit RecordingExecutor(Recording& recording)
        : m_recording(&recording)
        , m_id(std::min(m_recording->m_executors_made.fetch_add(1),
                        Recording::k_max_executors - 1)) {}

    /// The executor's place in the order they were made, the probe 0.
    uint32_t id() const noexcept { return m_id; }

    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        m_recording->m_per_executor.at(m_id).fetch_add(1);
        if (m_in_use.exchange(true)) { m_recording->m_overlaps.fetch_add(1); }
        m_recording->m_entered.fetch_add(1);
        while (!m_recording->m_open.load()) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        std::this_thread::sleep_for(m_recording->m_hold);
        m_recording->m_last_flags.store(ctx.flags);
        if ((ctx.flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U) {
            m_recording->m_own_calls.fetch_add(1);
        } else if (ctx.instance >= Recording::k_max_instances) {
            m_recording->m_out_of_range.fetch_add(1);
        } else {
            m_recording->m_per_instance.at(ctx.instance).fetch_add(1);
        }
        m_recording->m_calls.fetch_add(1);
        m_in_use.store(false);
        return m_recording->m_status;
    }

    void reset(const anira_engine_ctx& ctx) noexcept override {
        m_recording->m_resets.fetch_add(1);
        m_recording->m_resets_per_executor.at(m_id).fetch_add(1);
        m_recording->m_reset_instance.store(ctx.instance);
    }

private:
    Recording* m_recording;
    uint32_t m_id;
    std::atomic<bool> m_in_use{false};
};

/// The engine object of the recording doubles: counts its inits, refuses them when told to.
class RecordingEngine final : public BuiltinEngine {
public:
    /// Under any engine value: a double that says it is a built-in engine's object is one an
    /// adapter refuses.
    explicit RecordingEngine(anira_engine engine = ANIRA_ENGINE_NONE) : BuiltinEngine(engine) {}

    uint32_t m_inits = 0;
    anira_status m_refuse = ANIRA_OK;  ///< what do_init throws while not ANIRA_OK

protected:
    void do_init(const anira_init_info& /*info*/) override {
        ++m_inits;
        if (m_refuse != ANIRA_OK) { throw StatusError(m_refuse, "the recording engine refused"); }
    }
};

/// The engine object of a recording loaded model, initialised as the core has it before a
/// load.
std::shared_ptr<RecordingEngine> initialised_engine() {
    auto engine = std::make_shared<RecordingEngine>();
    engine->ensure_init(init_info());
    return engine;
}

/// A loaded model of recording executors: the probe and every further one made over it, over
/// an initialised engine object of its own unless one is given.
class RecordingLoaded final : public ExecutorLoaded {
public:
    RecordingLoaded() : ExecutorLoaded(initialised_engine()) {}
    explicit RecordingLoaded(std::shared_ptr<BuiltinEngine> engine)
        : ExecutorLoaded(std::move(engine)) {}

    Recording m_recording;

protected:
    void do_load(const Model& model) override {
        static_cast<void>(model);
        adopt(std::make_unique<RecordingExecutor>(m_recording));
    }
    std::unique_ptr<Executor> make_executor() override {
        return std::make_unique<RecordingExecutor>(m_recording);
    }
};

/// A shared session's handle over `loaded` (no record: a built-in engine's shape).
std::unique_ptr<Prepared> shared_session(Loaded& loaded) {
    return loaded.prepare(
        PrepareRequest{.m_exclusive = false, .m_own_executor = false, .m_info = nullptr});
}

/// The handle over `loaded` of a session with an executor of its own that is not exclusive:
/// what a stateless handler whose prepare carries ANIRA_PREPARE_OWN_EXECUTOR asks for.
std::unique_ptr<Prepared> own_executor_session(Loaded& loaded) {
    return loaded.prepare(
        PrepareRequest{.m_exclusive = false, .m_own_executor = true, .m_info = nullptr});
}

/// An exclusive session's handle over `loaded`.
std::unique_ptr<Prepared> exclusive_session(Loaded& loaded) {
    return loaded.prepare(
        PrepareRequest{.m_exclusive = true, .m_own_executor = true, .m_info = nullptr});
}

// The context of one call over `inputs` and `outputs`, instance 0, no ticket.
anira_engine_ctx context_of(const std::vector<anira_tensor>& inputs,
                            std::vector<anira_tensor>& outputs) {
    anira_engine_ctx ctx{};
    ctx.num_inputs = static_cast<uint32_t>(inputs.size());
    ctx.num_outputs = static_cast<uint32_t>(outputs.size());
    ctx.ticket = ANIRA_TICKET_INVALID;
    ctx.inputs = inputs.data();
    ctx.outputs = outputs.data();
    return ctx;
}

// The CPU time the calling thread has consumed so far.
std::chrono::nanoseconds thread_cpu_time() {
#if defined(_WIN32)
    FILETIME creation{};
    FILETIME exit{};
    FILETIME kernel{};
    FILETIME user{};
    GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernel, &user);
    const auto ticks = [](const FILETIME& time) {
        return (static_cast<uint64_t>(time.dwHighDateTime) << 32U) | time.dwLowDateTime;
    };
    // FILETIME counts 100 ns ticks.
    return std::chrono::nanoseconds(static_cast<int64_t>((ticks(kernel) + ticks(user)) * 100));
#else
    timespec now{};
    // NOLINTNEXTLINE(misc-include-cleaner) glibc defines the clock ids in <bits/time.h>
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &now);
    return std::chrono::seconds(now.tv_sec) + std::chrono::nanoseconds(now.tv_nsec);
#endif
}

// Polls `done` every millisecond until it holds or `timeout` ran out; whether it held.
template <typename Done>
bool wait_until(Done&& done, std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!done()) {
        if (std::chrono::steady_clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// The stop signal of a test thread: stopping while `flag` is set.
StopSignal stop_signal_over(const std::atomic<bool>& flag) {
    return StopSignal{.m_stopping =
                          [](const void* context) noexcept {
                              return static_cast<const std::atomic<bool>*>(context)->load();
                          },
                      .m_context = &flag};
}

}  // namespace

// ============================================================================================
// The lifecycle and the claim loop
// ============================================================================================

TEST(Adapter, PrepareRefusesBeforeLoad) {
    RecordingLoaded loaded;
    EXPECT_FALSE(loaded.loaded());
    EXPECT_EQ(loaded.num_instances(), 0U);
    const anira::StatusError error = status_error_of([&] { shared_session(loaded); });
    EXPECT_EQ(error.status(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(loaded.m_recording.m_calls.load(), 0U);
}

// load keeps the record, makes one executor per shared slot (the probe first) and warms each up
// once; a record without a shared slot keeps its probe as the spare of the first exclusive
// session, and a second exclusive session gets one more executor.
TEST(Adapter, LoadKeepsTheRecordAndSizesTheSharedSlots) {
    RecordingLoaded loaded;
    const Model model = gain_model(3);
    loaded.load(model);
    EXPECT_TRUE(loaded.loaded());
    EXPECT_EQ(loaded.model(), model);
    EXPECT_EQ(loaded.num_instances(), 3U);
    EXPECT_EQ(loaded.model().m_inputs.at(0).m_num_elements, k_block);
    EXPECT_EQ(loaded.m_recording.m_executors_made.load(), 3U) << "one executor per shared slot";

    RecordingLoaded stateful;
    stateful.load(gain_model(0));
    EXPECT_EQ(stateful.num_instances(), 0U);
    EXPECT_EQ(stateful.m_recording.m_executors_made.load(), 1U) << "the probe, kept as the spare";
    const std::unique_ptr<Prepared> first = exclusive_session(stateful);
    EXPECT_EQ(stateful.m_recording.m_executors_made.load(), 1U) << "the first session takes it";
    const std::unique_ptr<Prepared> second = exclusive_session(stateful);
    EXPECT_EQ(stateful.m_recording.m_executors_made.load(), 2U) << "the second gets one more";
    EXPECT_TRUE(first->exclusive() && second->exclusive());
    EXPECT_EQ(&first->loaded(), &stateful);
}

// Every shared call gets a slot below the record's count, never two calls at once on one, and
// no call starves: N threads x M calls of one session on 3 slots all complete; the caller's
// context stays as it is.
TEST(Adapter, TheClaimLoopHandsOutDistinctInstancesUnderThreads) {
    RecordingLoaded loaded;
    loaded.load(gain_model(3));
    const std::unique_ptr<Prepared> session = shared_session(loaded);
    EXPECT_FALSE(session->exclusive());
    constexpr uint32_t k_threads = 6;
    constexpr uint32_t k_calls = 40;
    std::atomic<uint32_t> failures{0};
    std::vector<std::thread> threads;
    threads.reserve(k_threads);
    for (uint32_t t = 0; t < k_threads; ++t) {
        threads.emplace_back([&session, &failures]() {
            anira_engine_ctx ctx{};
            ctx.instance = 77;  // the caller's copy stays as it is
            for (uint32_t call = 0; call < k_calls; ++call) {
                if (session->run_shared(ctx) != ANIRA_OK) { failures.fetch_add(1); }
            }
            if (ctx.instance != 77 || ctx.flags != 0U) { failures.fetch_add(1); }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
    const Recording& recording = loaded.m_recording;
    EXPECT_EQ(failures.load(), 0U);
    EXPECT_EQ(recording.m_calls.load(), k_threads * k_calls);
    EXPECT_EQ(recording.m_overlaps.load(), 0U) << "two calls at once on one executor";
    EXPECT_EQ(recording.m_out_of_range.load(), 0U) << "a slot at or above the count";
    EXPECT_EQ(recording.m_own_calls.load(), 0U) << "a shared session claims";
    uint32_t seen = 0;
    for (uint32_t i = 0; i < 3; ++i) { seen += recording.m_per_instance.at(i).load(); }
    EXPECT_EQ(seen, k_threads * k_calls);
    EXPECT_GT(recording.m_per_instance.at(1).load() + recording.m_per_instance.at(2).load(), 0U)
        << "six threads on three slots never used a second one";
}

// An exclusive session claims nothing: its calls carry ANIRA_ENGINE_CALL_OWN_EXECUTOR with
// instance 0 and run on its own executor, reset runs on it right before the call when asked,
// and the status process returns is run's. A shared session is never reset.
TEST(Adapter, AnExclusiveSessionRunsOnItsOwnExecutorAndResetsWhenAsked) {
    RecordingLoaded loaded;
    loaded.load(gain_model(0));
    const std::unique_ptr<Prepared> session = exclusive_session(loaded);
    Recording& recording = loaded.m_recording;
    const anira_engine_ctx ctx{};
    EXPECT_EQ(session->run_own(ctx, false), ANIRA_OK);
    EXPECT_EQ(recording.m_resets.load(), 0U);
    EXPECT_EQ(recording.m_own_calls.load(), 1U);
    EXPECT_EQ(recording.m_last_flags.load() & ANIRA_ENGINE_CALL_OWN_EXECUTOR, 1U);
    EXPECT_EQ(session->run_own(ctx, true), ANIRA_OK);
    EXPECT_EQ(recording.m_resets.load(), 1U);
    EXPECT_EQ(recording.m_reset_instance.load(), 0U);
    recording.m_status = ANIRA_ERROR_ENGINE;
    EXPECT_EQ(session->run_own(ctx, false), ANIRA_ERROR_ENGINE);
    EXPECT_EQ(recording.m_calls.load(), 3U);

    // A shared call over a model with slots takes no reset at all (a shared slot keeps
    // nothing per stream), and a shared call on a model without a slot refuses.
    RecordingLoaded shared;
    shared.load(gain_model(1));
    const std::unique_ptr<Prepared> shared_one = shared_session(shared);
    EXPECT_EQ(shared_one->run_shared(ctx), ANIRA_OK);
    EXPECT_EQ(shared.m_recording.m_resets.load(), 0U);
    const std::unique_ptr<Prepared> shared_none = shared_session(loaded);
    EXPECT_EQ(shared_none->run_shared(ctx), ANIRA_ERROR_INVALID_STATE) << "no shared slot to claim";
}

// A session with an executor of its own beside the loaded model's shared slots (a stateless
// handler whose prepare carries ANIRA_PREPARE_OWN_EXECUTOR): the prepare makes one more
// executor, none of the slots'. The caller chooses where a call runs. run_own carries
// ANIRA_ENGINE_CALL_OWN_EXECUTOR with instance 0 onto that executor and claims nothing, with
// every slot held, and resets it only when the caller asks. run_shared with every slot held
// and its thread told to stop gives up, never falling back on the own executor. A call on a
// slot the caller claimed runs on that slot's executor with the flag cleared. A second such
// session gets an executor of its own again, and a session without one sends a call that
// arrives with the flag through the claim loop.
TEST(Adapter, AnOwnExecutorBesideTheSharedSlotsIsNoneOfThem) {
    RecordingLoaded loaded;
    loaded.load(gain_model(2));
    Recording& recording = loaded.m_recording;
    ASSERT_EQ(recording.m_executors_made.load(), 2U);
    const std::unique_ptr<Prepared> session = own_executor_session(loaded);
    EXPECT_EQ(recording.m_executors_made.load(), 3U) << "one more, made at the prepare";
    EXPECT_TRUE(session->own_executor());
    EXPECT_FALSE(session->exclusive());
    EXPECT_TRUE(session->claims_instance()) << "the shared slots stay the session's too";
    const auto* prepared = dynamic_cast<const anira::engine::ExecutorPrepared*>(session.get());
    ASSERT_NE(prepared, nullptr);
    const auto* own = dynamic_cast<const RecordingExecutor*>(prepared->own());
    ASSERT_NE(own, nullptr);
    EXPECT_EQ(own->id(), 2U);
    EXPECT_NE(prepared->own(), &loaded.executor(0));
    EXPECT_NE(prepared->own(), &loaded.executor(1));

    uint32_t first = 0;
    uint32_t second = 0;
    ASSERT_TRUE(loaded.try_claim(first));
    ASSERT_TRUE(loaded.try_claim(second));
    ASSERT_EQ(second, 1U);
    const std::atomic<bool> stop{true};
    anira_engine_ctx ctx{};
    ctx.instance = 5;  // the caller's copy stays as it is
    EXPECT_EQ(session->run_own(ctx, false), ANIRA_OK);
    EXPECT_EQ(ctx.instance, 5U);
    EXPECT_EQ(recording.m_per_executor.at(2).load(), 1U);
    EXPECT_EQ(recording.m_own_calls.load(), 1U);
    EXPECT_EQ(recording.m_last_flags.load(), ANIRA_ENGINE_CALL_OWN_EXECUTOR);
    EXPECT_EQ(recording.m_resets.load(), 0U) << "a reset nobody asked for";
    // The reset is the caller's boundary (a stateful session's alone): asked, it lands on the
    // own executor.
    EXPECT_EQ(session->run_own(ctx, true), ANIRA_OK);
    EXPECT_EQ(recording.m_resets_per_executor.at(2).load(), 1U);
    EXPECT_EQ(recording.m_resets.load(), 1U);
    EXPECT_EQ(session->run_shared(ctx, stop_signal_over(stop)), ANIRA_ERROR_INVALID_STATE)
        << "every slot is held and the thread is told to stop";
    EXPECT_EQ(recording.m_per_executor.at(2).load(), 2U) << "a shared call ran on the own one";
    EXPECT_EQ(recording.m_calls.load(), 2U);

    anira_engine_ctx flagged{};
    flagged.flags = ANIRA_ENGINE_CALL_OWN_EXECUTOR;
    EXPECT_EQ(session->run_claimed(flagged, second), ANIRA_OK);
    EXPECT_EQ(recording.m_per_executor.at(1).load(), 1U) << "the claimed slot's executor";
    EXPECT_EQ(recording.m_per_instance.at(1).load(), 1U);
    EXPECT_EQ(recording.m_last_flags.load(), 0U) << "a claimed call carries no flag";
    EXPECT_EQ(recording.m_per_executor.at(2).load(), 2U) << "the own executor ran it";
    loaded.release(second);
    loaded.release(first);

    const std::unique_ptr<Prepared> another = own_executor_session(loaded);
    EXPECT_EQ(recording.m_executors_made.load(), 4U) << "every such session has its own";
    const std::unique_ptr<Prepared> shared = shared_session(loaded);
    EXPECT_FALSE(shared->own_executor());
    EXPECT_EQ(dynamic_cast<const anira::engine::ExecutorPrepared&>(*shared).own(), nullptr);
    EXPECT_EQ(shared->run_shared(flagged), ANIRA_OK);
    EXPECT_EQ(recording.m_last_flags.load(), 0U) << "a shared session's call claimed a slot";
    EXPECT_EQ(recording.m_own_calls.load(), 2U);
    EXPECT_EQ(recording.m_executors_made.load(), 4U);
}

// A call the handle cannot place runs nothing. run_own on a session without an own executor is
// anira's own bug (ANIRA_ERROR_INTERNAL), and the reset asked for with it is skipped; a call on
// a claimed slot at or above the loaded model's count is the caller's
// (ANIRA_ERROR_INVALID_ARGUMENT).
TEST(Adapter, ACallTheHandleCannotPlaceRunsNothing) {
    RecordingLoaded loaded;
    loaded.load(gain_model(2));
    const std::unique_ptr<Prepared> shared = shared_session(loaded);
    const anira_engine_ctx ctx{};
    EXPECT_EQ(shared->run_own(ctx, true), ANIRA_ERROR_INTERNAL);
    EXPECT_EQ(shared->run_claimed(ctx, 2), ANIRA_ERROR_INVALID_ARGUMENT);
    const Recording& recording = loaded.m_recording;
    EXPECT_EQ(recording.m_entered.load(), 0U) << "an engine call";
    EXPECT_EQ(recording.m_resets.load(), 0U) << "a reset";
}

// An exclusive session runs on an executor of its own (its model has no shared slot): one
// asked for without it would run on nothing, anira's own bug, refused at the prepare. The
// spare of the load stays for the next session.
TEST(Adapter, AnExclusiveSessionWithoutAnOwnExecutorIsRefused) {
    RecordingLoaded loaded;
    loaded.load(gain_model(0));
    const StatusError error = status_error_of([&loaded] {
        loaded.prepare(
            PrepareRequest{.m_exclusive = true, .m_own_executor = false, .m_info = nullptr});
    });
    EXPECT_EQ(error.status(), ANIRA_ERROR_INTERNAL);
    const std::unique_ptr<Prepared> session = exclusive_session(loaded);
    EXPECT_EQ(loaded.m_recording.m_executors_made.load(), 1U) << "the spare went to this one";
}

// The calls on a session's own executor and its calls on the shared slots run at once, never
// two at once on one executor: one thread runs the session's own calls while two others claim
// slots and run the session's shared calls on them.
TEST(Adapter, AnOwnExecutorsCallsRunBesideTheSharedSlotsCalls) {
    RecordingLoaded loaded;
    loaded.load(gain_model(2));
    const std::unique_ptr<Prepared> session = own_executor_session(loaded);
    constexpr uint32_t k_calls = 40;
    std::atomic<uint32_t> failures{0};
    std::thread driver([&session, &failures]() {
        const anira_engine_ctx ctx{};
        for (uint32_t call = 0; call < k_calls; ++call) {
            if (session->run_own(ctx, false) != ANIRA_OK) { failures.fetch_add(1); }
        }
    });
    std::vector<std::thread> helpers;
    helpers.reserve(2);
    for (int helper = 0; helper < 2; ++helper) {
        helpers.emplace_back([&loaded, &session, &failures]() {
            const anira_engine_ctx ctx{};
            for (uint32_t call = 0; call < k_calls; ++call) {
                uint32_t instance = 0;
                while (!loaded.try_claim(instance)) { std::this_thread::yield(); }
                if (session->run_claimed(ctx, instance) != ANIRA_OK) { failures.fetch_add(1); }
                loaded.release(instance);
            }
        });
    }
    driver.join();
    for (std::thread& helper : helpers) { helper.join(); }
    const Recording& recording = loaded.m_recording;
    EXPECT_EQ(failures.load(), 0U);
    EXPECT_EQ(recording.m_overlaps.load(), 0U) << "two calls at once on one executor";
    EXPECT_EQ(recording.m_per_executor.at(2).load(), k_calls) << "the own executor";
    EXPECT_EQ(recording.m_own_calls.load(), k_calls);
    EXPECT_EQ(recording.m_per_executor.at(0).load() + recording.m_per_executor.at(1).load(),
              2 * k_calls)
        << "the shared slots";
}

// A shared call that finds every slot busy backs off instead of spinning: a second thread
// waits 200 ms for the one slot a gated call holds, on a fraction of a core, and runs on the
// slot once the holder left it.
TEST(Adapter, TheClaimLoopWaitsForABusySlotWithoutBurningACore) {
    RecordingLoaded loaded;
    loaded.load(gain_model(1));
    const std::unique_ptr<Prepared> session = shared_session(loaded);
    Recording& recording = loaded.m_recording;
    recording.m_open.store(false);
    const anira_engine_ctx ctx{};

    std::atomic<anira_status> held{ANIRA_ERROR_UNKNOWN};
    std::thread holder([&]() { held.store(session->run_shared(ctx)); });
    ASSERT_TRUE(wait_until([&]() { return recording.m_entered.load() == 1; }));

    std::atomic<anira_status> waited{ANIRA_ERROR_UNKNOWN};
    std::chrono::nanoseconds cpu{};
    std::chrono::nanoseconds wall{};
    std::thread waiter([&]() {
        const std::chrono::nanoseconds cpu_before = thread_cpu_time();
        const auto before = std::chrono::steady_clock::now();
        waited.store(session->run_shared(ctx));
        wall = std::chrono::steady_clock::now() - before;
        cpu = thread_cpu_time() - cpu_before;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(recording.m_entered.load(), 1U) << "the waiter claimed the held slot";
    recording.m_open.store(true);
    holder.join();
    waiter.join();

    EXPECT_EQ(held.load(), ANIRA_OK);
    EXPECT_EQ(waited.load(), ANIRA_OK);
    EXPECT_EQ(recording.m_calls.load(), 2U);
    EXPECT_EQ(recording.m_per_instance.at(0).load(), 2U);
    EXPECT_EQ(recording.m_overlaps.load(), 0U);
    // A spinning waiter consumes its whole wall time as CPU time; the backoff sleeps 100 us
    // per pass, so the waiter uses a few percent of it. A quarter leaves room for a loaded
    // runner and the sanitizers.
    EXPECT_GE(wall, std::chrono::milliseconds(150));
    EXPECT_LT(cpu * 4, wall) << "the waiter used " << cpu.count() << " ns of CPU time in "
                             << wall.count() << " ns";
}

// A shared call that waits for a slot gives up once its thread is told to stop, while the
// holder is still inside the engine: ANIRA_ERROR_INVALID_STATE, no engine call, and the
// holder's call completes on its own afterwards.
TEST(Adapter, TheClaimLoopGivesUpWhenItsThreadIsToldToStop) {
    RecordingLoaded loaded;
    loaded.load(gain_model(1));
    const std::unique_ptr<Prepared> session = shared_session(loaded);
    Recording& recording = loaded.m_recording;
    recording.m_open.store(false);
    const anira_engine_ctx ctx{};

    std::atomic<anira_status> held{ANIRA_ERROR_UNKNOWN};
    std::thread holder([&]() { held.store(session->run_shared(ctx)); });
    ASSERT_TRUE(wait_until([&]() { return recording.m_entered.load() == 1; }));

    std::atomic<bool> stop{false};
    std::atomic<bool> returned{false};
    std::atomic<anira_status> waited{ANIRA_ERROR_UNKNOWN};
    std::thread waiter([&]() {
        waited.store(session->run_shared(ctx, stop_signal_over(stop)));
        returned.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(returned.load()) << "the waiter left before it was told to stop";
    stop.store(true);
    EXPECT_TRUE(wait_until([&]() { return returned.load(); }, std::chrono::seconds(1)))
        << "the waiter did not give up within a second of the stop";
    EXPECT_EQ(recording.m_calls.load(), 0U) << "the holder is still inside the engine";
    EXPECT_EQ(recording.m_entered.load(), 1U) << "the waiter reached the engine";
    EXPECT_EQ(waited.load(), ANIRA_ERROR_INVALID_STATE);

    recording.m_open.store(true);
    holder.join();
    waiter.join();
    EXPECT_EQ(held.load(), ANIRA_OK);
    EXPECT_EQ(recording.m_calls.load(), 1U);

    // A free slot is claimed whatever the signal says: the stop ends a wait, not a call.
    EXPECT_EQ(session->run_shared(ctx, stop_signal_over(stop)), ANIRA_OK);
    EXPECT_EQ(recording.m_calls.load(), 2U);
}

// ============================================================================================
// The float32 helpers of the built-in adapters
// ============================================================================================

TEST(Adapter, HostPackedAcceptsPackedAndAllZeroStrides) {
    std::array<float, 8> data{};
    const std::array<int64_t, 3> shape{1, 2, 4};
    anira_tensor tensor;
    anira_tensor_init_host(&tensor, data.data(), ANIRA_DTYPE_F32, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), data.data())
        << "all-zero strides";

    tensor.strides[0] = 8;
    tensor.strides[1] = 4;
    tensor.strides[2] = 1;
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), data.data())
        << "row-major strides";

    tensor.strides[0] = 999;  // an axis of extent 1 is never stepped
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), data.data());

    anira_tensor_init_host(&tensor, data.data(), ANIRA_DTYPE_F32, 3, shape.data());
    tensor.byte_offset = sizeof(float);
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), data.data() + 1)
        << "the offset";

    anira_tensor_init_pinned(&tensor, data.data(), ANIRA_DTYPE_F32, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), data.data())
        << "page-locked host";

    // Any dtype: the element count is the shape's, whatever the element's size.
    std::array<int16_t, 8> words{};
    anira_tensor_init_host(&tensor, words.data(), ANIRA_DTYPE_I16, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_I16, 8), words.data());
    EXPECT_TRUE(anira::engine::aligned_to(words.data(), alignof(int16_t)));
}

TEST(Adapter, HostPackedRefusals) {
    std::array<float, 8> data{};
    const std::array<int64_t, 3> shape{1, 2, 4};
    anira_tensor tensor;

    anira_tensor_init_host(&tensor, data.data(), ANIRA_DTYPE_I16, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), nullptr) << "dtype";
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_I16, 8), data.data())
        << "a tensor of the dtype asked for";

    anira_tensor_init_host(&tensor, data.data(), ANIRA_DTYPE_F32, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 7), nullptr) << "wrong count";
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 9), nullptr) << "wrong count";

    tensor.strides[0] = 8;
    tensor.strides[1] = 1;
    tensor.strides[2] = 2;
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), nullptr) << "strided";

    const std::array<const float*, 1> planes{data.data()};
    const std::array<int64_t, 2> planar_shape{1, 8};
    anira_tensor_init_host_planar(&tensor,
                                  static_cast<const void*>(planes.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  planar_shape.data());
    ASSERT_EQ(tensor.dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), nullptr) << "planar";

    anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 3, shape.data());
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), nullptr) << "no memory";

    anira_tensor_init_host(&tensor, data.data(), ANIRA_DTYPE_F32, 3, shape.data());
    tensor.domain = static_cast<uint32_t>(ANIRA_DOMAIN_CUDA);
    EXPECT_EQ(anira::engine::host_packed(tensor, ANIRA_DTYPE_F32, 8), nullptr) << "a device domain";

    const anira_tensor zero{};
    EXPECT_EQ(anira::engine::host_packed(zero, ANIRA_DTYPE_F32, 0), nullptr)
        << "a refused factory's record";
}

TEST(Adapter, RequireF32NamesTheEngineAndTheFirstOtherTensor) {
    Model model = gain_model();
    EXPECT_NO_THROW(anira::engine::require_f32(model, "onnxruntime"));

    model.m_inputs.push_back(f32_tensor("gain", {1}));
    model.m_inputs.back().m_dtype = ANIRA_DTYPE_I16;
    model.m_outputs.push_back(f32_tensor("peak", {1}));
    model.m_outputs.back().m_dtype = ANIRA_DTYPE_I32;
    try {
        anira::engine::require_f32(model, "onnxruntime");
        FAIL() << "an int16 input passed";
    } catch (const anira::StatusError& e) {
        EXPECT_EQ(e.status(), ANIRA_ERROR_NOT_SUPPORTED);
        const std::string message = e.what();
        EXPECT_NE(message.find("onnxruntime"), std::string::npos) << message;
        EXPECT_NE(message.find("input tensor 'gain'"), std::string::npos) << message;
        EXPECT_EQ(message.find("peak"), std::string::npos) << "the first offender is named";
    }

    model.m_inputs.back().m_dtype = ANIRA_DTYPE_F32;
    try {
        anira::engine::require_f32(model, "libtorch");
        FAIL() << "an int32 output passed";
    } catch (const anira::StatusError& e) {
        EXPECT_EQ(e.status(), ANIRA_ERROR_NOT_SUPPORTED);
        const std::string message = e.what();
        EXPECT_NE(message.find("libtorch"), std::string::npos) << message;
        EXPECT_NE(message.find("output tensor 'peak'"), std::string::npos) << message;
    }
}

// ============================================================================================
// The record
// ============================================================================================

TEST(Adapter, ModelsCompareByWhatAnAdapterReads) {
    const Model a = gain_model(2);
    Model b = gain_model(2);
    EXPECT_EQ(a, b);
    b.m_bytes_owner = std::shared_ptr<const void>(std::make_shared<int>(1));
    EXPECT_EQ(a, b) << "the owner is no part of the identity";
    b = gain_model(3);
    EXPECT_NE(a, b) << "the instances are";
    b = gain_model(2);
    b.m_inputs.at(0).m_dims.back() = 256;
    EXPECT_NE(a, b) << "the dims are";
    b = gain_model(2);
    b.m_entry = "encode";
    EXPECT_NE(a, b) << "the entry is";
    b = gain_model(0);
    EXPECT_NE(a, b) << "a record without a shared slot (an exclusive session's) is another";
    b = gain_model(2);
    b.m_provider = ANIRA_PROVIDER_CUDA;
    EXPECT_NE(a, b) << "the provider is";
    b = gain_model(2);
    b.m_provider = ANIRA_PROVIDER_CUSTOM;
    b.m_provider_id = "QNNExecutionProvider";
    EXPECT_NE(a, b) << "a custom provider is";
    b = gain_model(2);
    b.m_options = {{"device_id", "1"}};
    EXPECT_NE(a, b) << "the provider's options are";
}

// ============================================================================================
// The binding rule and the check
// ============================================================================================

// A slot the entry's tensors record names binds to that tensor; a slot without a record binds
// to the tensor of its canonical name where the side has one, else to the tensor at its own
// position; the engine's order does not matter to a named slot.
TEST(Adapter, BindSlotsByRecordNameByCanonicalNameAndByPosition) {
    const std::vector<TensorInfo> slots{named_tensor("audio_in", "data", {1, 1, k_block}),
                                        f32_tensor("gain", {1}),
                                        f32_tensor("extra", {1})};
    const std::vector<std::string> engine{"data", "gain", "other"};
    const std::vector<SlotBinding> bindings =
        anira::engine::bind_slots(slots, engine, engine.size(), "test", "input");
    ASSERT_EQ(bindings.size(), 3U);
    EXPECT_EQ(bindings[0].m_index, 0U);
    EXPECT_EQ(bindings[0].m_binding, ANIRA_BINDING_NAME) << "the record's name";
    EXPECT_EQ(bindings[1].m_index, 1U);
    EXPECT_EQ(bindings[1].m_binding, ANIRA_BINDING_NAME) << "the canonical name";
    EXPECT_EQ(bindings[2].m_index, 2U);
    EXPECT_EQ(bindings[2].m_binding, ANIRA_BINDING_POSITION) << "neither";

    const std::vector<std::string> reordered{"gain", "data"};
    const std::vector<TensorInfo> two{named_tensor("audio_in", "data", {1, 1, k_block}),
                                      f32_tensor("gain", {1})};
    const std::vector<SlotBinding> by_name =
        anira::engine::bind_slots(two, reordered, 2, "test", "input");
    EXPECT_EQ(by_name[0].m_index, 1U);
    EXPECT_EQ(by_name[1].m_index, 0U);

    // A side without names: every slot by position.
    const std::vector<std::string> unnamed{"", ""};
    const std::vector<SlotBinding> positional =
        anira::engine::bind_slots({f32_tensor("a", {1}), f32_tensor("b", {1})},
                                  unnamed,
                                  2,
                                  "test",
                                  "output");
    EXPECT_EQ(positional[0].m_index, 0U);
    EXPECT_EQ(positional[0].m_binding, ANIRA_BINDING_POSITION);
    EXPECT_EQ(positional[1].m_index, 1U);
    EXPECT_EQ(positional[1].m_binding, ANIRA_BINDING_POSITION);

    // The 2.x path: no names on either side.
    const std::vector<SlotBinding> legacy =
        anira::engine::bind_slots({f32_tensor("", {1})}, unnamed, 1, "test", "input");
    EXPECT_EQ(legacy[0].m_index, 0U);
    EXPECT_EQ(legacy[0].m_binding, ANIRA_BINDING_POSITION);
}

TEST(Adapter, BindSlotsRefusals) {
    // A record name the side lacks: CONFIG listing the names.
    {
        const anira::StatusError error = status_error_of([] {
            anira::engine::bind_slots({named_tensor("in", "ghost", {1})},
                                      {"data", "gain"},
                                      2,
                                      "onnxruntime",
                                      "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("onnxruntime: input slot 0 'in'"), std::string::npos) << message;
        EXPECT_NE(message.find("'ghost'"), std::string::npos) << message;
        EXPECT_NE(message.find("'data', 'gain'"), std::string::npos) << message;
    }
    // A record name on a side without names.
    {
        const anira::StatusError error = status_error_of([] {
            anira::engine::bind_slots({named_tensor("out", "y", {1})},
                                      {""},
                                      1,
                                      "libtorch",
                                      "output");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("the side binds by position alone"),
                  std::string::npos)
            << error.what();
    }
    // A position the engine has no tensor at.
    {
        const anira::StatusError error = status_error_of([] {
            anira::engine::bind_slots({f32_tensor("a", {1}), f32_tensor("b", {1})},
                                      {"x"},
                                      1,
                                      "test",
                                      "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("binds by position, and the test model has 1"),
                  std::string::npos)
            << error.what();
    }
    // An engine tensor no slot binds.
    {
        const anira::StatusError error = status_error_of([] {
            anira::engine::bind_slots({f32_tensor("a", {1})}, {"x", "y"}, 2, "test", "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("'y' (index 1) is bound by no slot"),
                  std::string::npos)
            << error.what();
    }
    // The same engine tensor at or above `required` may stay unbound (a LibTorch argument
    // with a default value).
    EXPECT_NO_THROW(
        anira::engine::bind_slots({f32_tensor("a", {1})}, {"x", "y"}, 1, "test", "input"));
    // Two slots on one engine tensor: one by name, one by position.
    {
        const anira::StatusError error = status_error_of([] {
            anira::engine::bind_slots({f32_tensor("p", {1}), f32_tensor("x", {1})},
                                      {"x", "y"},
                                      2,
                                      "test",
                                      "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("slots 0 'p' (by position) and 1 'x' (by name) both bind"),
                  std::string::npos)
            << message;
    }
}

TEST(Adapter, CheckEngineTensorComparesDtypeRankAndEveryStaticExtent) {
    const TensorInfo slot = f32_tensor("audio_in", {1, 1, k_block});
    EXPECT_NO_THROW(anira::engine::check_engine_tensor(slot,
                                                       engine_f32("data", {1, 1, k_block}),
                                                       ExtentRule::Exact,
                                                       "test",
                                                       "input"));
    EXPECT_NO_THROW(anira::engine::check_engine_tensor(slot,
                                                       engine_f32("data", {1, 1, -1}),
                                                       ExtentRule::Exact,
                                                       "test",
                                                       "input"))
        << "a dynamic extent matches anything";
    {
        const anira::StatusError error = status_error_of([&slot] {
            anira::engine::check_engine_tensor(slot,
                                               engine_f32("data", {1, k_block}),
                                               ExtentRule::Exact,
                                               "test",
                                               "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("input tensor 'audio_in' bound to the model's 'data'"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("the ranks differ"), std::string::npos) << message;
    }
    {
        const anira::StatusError error = status_error_of([&slot] {
            anira::engine::check_engine_tensor(slot,
                                               engine_f32("data", {1, 1, 256}),
                                               ExtentRule::Exact,
                                               "test",
                                               "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("[1, 1, 256]"), std::string::npos) << message;
        EXPECT_NE(message.find("[1, 1, 512]"), std::string::npos) << message;
        EXPECT_NE(message.find("axis 2: 256 against 512"), std::string::npos) << message;
    }
    {
        EngineTensor int16 = engine_f32("data", {1, 1, k_block});
        int16.m_dtype = ANIRA_DTYPE_I16;
        int16.m_type_word = "int16";
        const anira::StatusError error = status_error_of([&slot, &int16] {
            anira::engine::check_engine_tensor(slot, int16, ExtentRule::Exact, "test", "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("element type is int16"), std::string::npos)
            << error.what();
    }
    // The upper-bound rule of a planned engine: at or below the bound matches, above does not.
    EXPECT_NO_THROW(anira::engine::check_engine_tensor(slot,
                                                       engine_f32("", {1, 1, 65536}),
                                                       ExtentRule::UpperBound,
                                                       "executorch",
                                                       "input"));
    {
        const anira::StatusError error = status_error_of([&slot] {
            anira::engine::check_engine_tensor(slot,
                                               engine_f32("", {1, 1, 256}),
                                               ExtentRule::UpperBound,
                                               "executorch",
                                               "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("bound to the model's unnamed input"), std::string::npos) << message;
        EXPECT_NE(message.find("256 is the planned upper bound of 512"), std::string::npos)
            << message;
    }
    {
        const anira::StatusError error = status_error_of([&slot] {
            anira::engine::check_engine_tensor(slot,
                                               engine_f32("data", {1, 1, 65536}),
                                               ExtentRule::Exact,
                                               "test",
                                               "input");
        });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG) << "exact means exact";
    }
}

TEST(Adapter, BindSideBindsThenChecksAndBindingsOfReports) {
    const std::vector<TensorInfo> slots{f32_tensor("audio_in", {1, 1, k_block}),
                                        f32_tensor("gain", {1})};
    const std::vector<EngineTensor> engine{engine_f32("data", {1, 1, -1}), engine_f32("gain", {1})};
    const std::vector<SlotBinding> inputs =
        anira::engine::bind_side(slots, engine, 2, ExtentRule::Exact, "test", "input");
    EXPECT_EQ(inputs[0].m_binding, ANIRA_BINDING_POSITION);
    EXPECT_EQ(inputs[1].m_binding, ANIRA_BINDING_NAME);
    const std::vector<EngineTensor> wrong{engine_f32("data", {1, 1, 256}), engine_f32("gain", {1})};
    const anira::StatusError error = status_error_of([&slots, &wrong] {
        anira::engine::bind_side(slots, wrong, 2, ExtentRule::Exact, "test", "input");
    });
    EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
    const Bindings report =
        anira::engine::bindings_of(inputs,
                                   {SlotBinding{.m_index = 0, .m_binding = ANIRA_BINDING_NAME}});
    EXPECT_EQ(report.m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_NAME}));
    EXPECT_EQ(report.m_outputs, (std::vector<anira_binding>{ANIRA_BINDING_NAME}));
}

// Every slot reports position until the engine's load says otherwise.
TEST(Adapter, LoadReportsPositionForEverySlotUntilTheEngineSaysOtherwise) {
    RecordingLoaded loaded;
    EXPECT_TRUE(loaded.bindings().m_inputs.empty());
    loaded.load(gain_model());
    EXPECT_EQ(loaded.bindings().m_inputs, (std::vector<anira_binding>{ANIRA_BINDING_POSITION}));
    EXPECT_EQ(loaded.bindings().m_outputs, (std::vector<anira_binding>{ANIRA_BINDING_POSITION}));
}

// ============================================================================================
// The built-in adapters
// ============================================================================================

// Every engine of the build has an engine object (uninitialised until a loaded model's init)
// and an adapter over it (unloaded until load loads a model); an engine the build does not
// carry, and the custom engine, have neither.
TEST(Adapter, MakeBuiltInEngineAndLoadedAnswerTheEnginesOfTheBuild) {
    EXPECT_EQ(anira::engine::make_builtin_engine(ANIRA_ENGINE_NONE), nullptr);
    EXPECT_EQ(anira::engine::make_builtin_loaded(nullptr), nullptr);
    EXPECT_EQ(anira::engine::make_builtin_engine(ANIRA_ENGINE_CUSTOM), nullptr);
    for (const anira_engine engine : anira::capi::enabled_engines()) {
        const std::shared_ptr<BuiltinEngine> object = anira::engine::make_builtin_engine(engine);
        ASSERT_NE(object, nullptr) << "engine " << static_cast<int>(engine);
        EXPECT_EQ(object->kind(), engine);
        EXPECT_FALSE(object->initialised());
        const std::shared_ptr<Loaded> loaded = anira::engine::make_builtin_loaded(object);
        ASSERT_NE(loaded, nullptr) << "engine " << static_cast<int>(engine);
        EXPECT_FALSE(loaded->loaded());
        EXPECT_EQ(&dynamic_cast<ExecutorLoaded&>(*loaded).builtin(), object.get())
            << "the loaded model holds the object it was made over";
        // The query needs no init and lists the default provider first.
        const std::vector<anira::engine::ProviderInfo> providers = object->providers();
        ASSERT_FALSE(providers.empty());
        EXPECT_EQ(providers.front(), anira::engine::ProviderInfo{});
        EXPECT_EQ(providers, anira::engine::builtin_providers(engine));
        EXPECT_FALSE(object->initialised()) << "the query initialises nothing";
        // An object that claims the engine but is not the adapter's own is refused.
        const auto foreign = std::make_shared<RecordingEngine>(engine);
        try {
            static_cast<void>(anira::engine::make_builtin_loaded(foreign));
            ADD_FAILURE() << "a recording engine object passed as engine "
                          << static_cast<int>(engine);
        } catch (const StatusError& e) { EXPECT_EQ(e.status(), ANIRA_ERROR_INVALID_ARGUMENT); }
    }
#ifndef USE_ONNXRUNTIME
    EXPECT_EQ(anira::engine::make_builtin_engine(ANIRA_ENGINE_ONNXRUNTIME), nullptr);
#endif
}

// call_extents (#323): a call of the template's element count gets the template's extents; one of
// another count gets the template's with its Time extent where the slot's axis takes it; anything
// else fits nothing. The call's own shape is the spec's (here [1, T], a layout inserting the
// engine's unit axis), never read for more than its element count.
TEST(Adapter, CallExtentsReadTheCallsTimeExtent) {
    constexpr int64_t k_min = 37;
    constexpr int64_t k_max = 4096;
    anira::engine::TensorInfo slot;
    slot.m_dims = {1, 1, k_max};
    slot.m_num_elements = k_max;
    slot.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = k_min};
    std::array<int64_t, ANIRA_MAX_RANK> dims{};
    const auto call_of = [](int64_t extent) {
        const std::array<int64_t, 2> shape{1, extent};
        anira_tensor tensor{};
        anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    };
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), dims), static_cast<size_t>(k_max));
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, k_max}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(500), dims), 500U);
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, 500}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min), dims), static_cast<size_t>(k_min));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min - 1), dims), 0U)
        << "below the smallest";
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max + 1), dims), 0U)
        << "above the template";
    EXPECT_TRUE(slot.time_varies());

    // Two channels: a count the other extents do not divide fits nothing.
    anira::engine::TensorInfo stereo = slot;
    stereo.m_dims = {1, 2, k_max};
    stereo.m_num_elements = 2 * k_max;
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(501), dims), 0U);
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(1000), dims), 1000U);
    EXPECT_EQ(dims[2], 500);

    // No Time axis, or one that never varies: the template's count alone. A smallest extent below
    // 1 is 1, so a template of extent 1 never varies.
    anira::engine::TensorInfo fixed = slot;
    fixed.m_time.reset();
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);
    EXPECT_FALSE(fixed.time_varies());
    fixed.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = k_max};
    EXPECT_FALSE(fixed.time_varies());
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);
    anira::engine::TensorInfo single = slot;
    single.m_dims = {1, 1, 1};
    single.m_num_elements = 1;
    single.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = 0};
    EXPECT_FALSE(single.time_varies());
    // A Time axis whose smallest extent is left unset never varies: the template's is its only one.
    anira::engine::TensorInfo unset = slot;
    unset.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2};
    EXPECT_FALSE(unset.time_varies());
    EXPECT_EQ(anira::engine::call_extents(unset, call_of(500), dims), 0U);

    // A template without a positive Time extent (an unbounded one, D3's pass-through, which no
    // record carries yet: the adapters need the largest extent a call carries) fits no other
    // count, and neither does one whose other extent is not positive.
    anira::engine::TensorInfo unbounded = slot;
    unbounded.m_dims = {1, 1, -1};
    unbounded.m_num_elements = 0;
    EXPECT_EQ(anira::engine::call_extents(unbounded, call_of(500), dims), 0U);
    anira::engine::TensorInfo empty_channel = slot;
    empty_channel.m_dims = {1, 0, k_max};
    empty_channel.m_num_elements = 0;
    EXPECT_EQ(anira::engine::call_extents(empty_channel, call_of(500), dims), 0U);

    // A template whose extents multiply past the largest element count fits nothing. Wrapped,
    // this one's product would be k_max, and a call of 500 would run at [max, max, 500].
    anira::engine::TensorInfo huge = slot;
    huge.m_dims = {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::max(), k_max};
    huge.m_num_elements = 0;
    EXPECT_EQ(anira::engine::call_extents(huge, call_of(500), dims), 0U);

    // A call of no element fits nothing.
    const std::array<int64_t, 2> no_elements{1, 0};
    anira_tensor empty_call{};
    anira_tensor_init_host(&empty_call, nullptr, ANIRA_DTYPE_F32, 2, no_elements.data());
    EXPECT_EQ(anira::engine::call_extents(slot, empty_call, dims), 0U);

    // Storage too short for the template's rank: nothing written, nothing fits.
    std::array<int64_t, 2> short_dims{};
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), short_dims), 0U);

    // An executor's slot: a call taken is its memory as a packed block of its count, at its
    // engine extents; a refusal names the engine, the side and the slot (the call's count and the
    // range, with the effective smallest extent; the block it is not).
    anira::engine::CallSlot input(slot, "engine", "input", 3);
    std::vector<float> memory(100);
    const std::array<int64_t, 2> shape{1, 100};
    anira_tensor packed{};
    anira_tensor_init_host(&packed, memory.data(), ANIRA_DTYPE_F32, 2, shape.data());
    const anira::engine::CallSlot::Memory taken = input.memory_of(packed);
    EXPECT_EQ(taken.m_data, memory.data());
    EXPECT_EQ(taken.m_elements, 100U);
    EXPECT_EQ(std::vector<int64_t>(taken.m_dims.begin(), taken.m_dims.end()),
              (std::vector<int64_t>{1, 1, 100}));
    const auto refusal_of = [](anira::engine::CallSlot& call_slot, const anira_tensor& call) {
        try {
            static_cast<void>(call_slot.memory_of(call));
        } catch (const StatusError& e) {
            EXPECT_EQ(e.status(), ANIRA_ERROR_INVALID_ARGUMENT);
            return std::string(e.what());
        }
        ADD_FAILURE() << "the call was taken";
        return std::string();
    };
    std::string message = refusal_of(input, call_of(k_max + 1));
    EXPECT_NE(message.find("engine: input slot 3 carries 4097 elements"), std::string::npos)
        << message;
    EXPECT_NE(message.find("from 37 to 4096"), std::string::npos) << message;
    message = refusal_of(input, call_of(100));
    EXPECT_NE(message.find("engine: input slot 3 is not a packed"), std::string::npos) << message;
    anira::engine::TensorInfo from_zero = slot;
    from_zero.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = 0};
    anira::engine::CallSlot output(from_zero, "engine", "output", 0);
    message = refusal_of(output, call_of(k_max + 1));
    EXPECT_NE(message.find("from 1 to 4096"), std::string::npos) << message;
}

// An output whose extent the model decides (ANIRA_DATA_DEPENDENT on one axis, D4): the record
// names the axis, has no template count, and reads a call's own shape at the engine's rank: any
// positive extent on that axis (the capacity), a Time extent within its range, every other extent
// the template's.
TEST(Adapter, ADataDependentSlotTakesACallsCapacity) {
    anira::engine::TensorInfo slot;
    slot.m_dims = {2, ANIRA_DATA_DEPENDENT};
    slot.m_dtype = ANIRA_DTYPE_I64;
    EXPECT_EQ(slot.data_dependent_axis(), std::optional<size_t>(1));
    EXPECT_EQ(slot.template_elements(), 0U);
    std::array<int64_t, 2> dims{};
    std::array<int64_t, 8> memory{};
    const auto fit = [&](std::span<const int64_t> shape) {
        anira_tensor call;
        anira_tensor_init_host(&call,
                               memory.data(),
                               ANIRA_DTYPE_I64,
                               static_cast<uint32_t>(shape.size()),
                               shape.data());
        return anira::engine::call_extents(slot, call, dims);
    };
    EXPECT_EQ(fit(std::array<int64_t, 2>{2, 4}), 8U);
    EXPECT_EQ(dims, (std::array<int64_t, 2>{2, 4}));
    EXPECT_EQ(fit(std::array<int64_t, 2>{1, 8}), 0U) << "axis 0 is the template's 2";
    EXPECT_EQ(fit(std::array<int64_t, 1>{8}), 0U) << "another rank";
    EXPECT_EQ(fit(std::array<int64_t, 2>{2, 0}), 0U) << "no capacity";
    anira::engine::TensorInfo other;
    other.m_dims = {2, 4};
    EXPECT_FALSE(other.data_dependent_axis().has_value());

    // [T, N]: the job sets T (from 4 to 16), the model decides N.
    slot.m_dims = {16, ANIRA_DATA_DEPENDENT};
    slot.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 0, .m_min = 4};
    EXPECT_EQ(fit(std::array<int64_t, 2>{8, 1}), 8U);
    EXPECT_EQ(dims, (std::array<int64_t, 2>{8, 1}));
    EXPECT_EQ(fit(std::array<int64_t, 2>{2, 4}), 0U) << "a Time extent below 4";
    EXPECT_EQ(fit(std::array<int64_t, 2>{17, 1}), 0U) << "a Time extent above 16";
}

// CallSlot takes a data-dependent output's descriptor at the engine's rank alone, and delivers
// what a runtime produced: into the front of the memory with the produced extent written back
// into the descriptor, ANIRA_ERROR_ENGINE for another extent on another axis, and
// ANIRA_ERROR_CAPACITY past the capacity, the needed extent in the message and in the
// descriptor (which an Async job's error names) and nothing copied.
TEST(Adapter, ACallSlotDeliversADataDependentOutputWithinItsCapacity) {
    anira::engine::TensorInfo record;
    record.m_dims = {1, ANIRA_DATA_DEPENDENT};
    record.m_dtype = ANIRA_DTYPE_I64;
    anira::engine::CallSlot slot(record, "test", "output", 0);
    constexpr int64_t k_guard = -7;
    std::array<int64_t, 4> memory{};
    memory.fill(k_guard);
    const std::array<int64_t, 1> flat{4};
    anira_tensor descriptor;
    anira_tensor_init_host(&descriptor, memory.data(), ANIRA_DTYPE_I64, 1, flat.data());
    try {
        static_cast<void>(slot.memory_of(descriptor));
        ADD_FAILURE() << "a descriptor of another rank was taken";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_INVALID_ARGUMENT) << message;
        EXPECT_NE(message.find("test: output slot 0 has a data-dependent axis, so its descriptor "
                               "carries the engine's rank (2), not 1"),
                  std::string::npos)
            << message;
    }
    const std::array<int64_t, 2> capacity{1, 4};
    anira_tensor_init_host(&descriptor, memory.data(), ANIRA_DTYPE_I64, 2, capacity.data());
    const anira::engine::CallSlot::Memory taken = slot.memory_of(descriptor);
    const std::array<int64_t, 5> produced_data{10, 11, 12, 13, 14};
    const std::array<int64_t, 2> five{1, 5};
    try {
        static_cast<void>(
            slot.deliver_data_dependent(taken, five, produced_data.data(), descriptor));
        ADD_FAILURE() << "5 delivered into a capacity of 4";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_CAPACITY) << message;
        EXPECT_NE(message.find("capacity of 4 (it needs 5)"), std::string::npos) << message;
    }
    EXPECT_EQ(memory, (std::array<int64_t, 4>{k_guard, k_guard, k_guard, k_guard}));
    EXPECT_EQ(descriptor.shape[1], 5) << "the descriptor carries the extent the model needs";
    descriptor.shape[1] = 4;
    // What the runtime made, against the call: another extent off the marked axis, another
    // rank, a negative extent are the engine's failure, and change nothing.
    const std::array<int64_t, 2> other_axis{2, 1};
    const std::array<int64_t, 1> other_rank{3};
    const std::array<int64_t, 2> negative{1, -1};
    for (const std::span<const int64_t> produced : {std::span<const int64_t>(other_axis),
                                                    std::span<const int64_t>(other_rank),
                                                    std::span<const int64_t>(negative)}) {
        try {
            static_cast<void>(
                slot.deliver_data_dependent(taken, produced, produced_data.data(), descriptor));
            ADD_FAILURE() << "delivered a result of another shape";
        } catch (const anira::StatusError& error) {
            EXPECT_EQ(error.status(), ANIRA_ERROR_ENGINE) << error.what();
        }
        EXPECT_EQ(memory, (std::array<int64_t, 4>{k_guard, k_guard, k_guard, k_guard}));
        EXPECT_EQ(descriptor.shape[1], 4);
    }
    const std::array<int64_t, 2> three{1, 3};
    EXPECT_EQ(slot.deliver_data_dependent(taken, three, produced_data.data(), descriptor),
              3 * sizeof(int64_t));
    EXPECT_EQ(memory, (std::array<int64_t, 4>{10, 11, 12, k_guard}));
    EXPECT_EQ(descriptor.shape[1], 3);

    // A slot without a marked axis has nothing to deliver: an internal error, nothing written.
    anira::engine::TensorInfo plain;
    plain.m_dims = {1, 4};
    plain.m_dtype = ANIRA_DTYPE_I64;
    const anira::engine::CallSlot plain_slot(plain, "test", "output", 1);
    try {
        static_cast<void>(
            plain_slot.deliver_data_dependent(taken, three, produced_data.data(), descriptor));
        ADD_FAILURE() << "delivered into a slot without a data-dependent axis";
    } catch (const anira::StatusError& error) {
        EXPECT_EQ(error.status(), ANIRA_ERROR_INTERNAL) << error.what();
    }
    EXPECT_EQ(memory, (std::array<int64_t, 4>{10, 11, 12, k_guard}));
}

// A data-dependent output's call of the engine's rank but another shape is refused by its
// shape: the call's and the template's, the marked axis and the Time axis's range named.
TEST(Adapter, ADataDependentSlotNamesTheShapeItRefuses) {
    anira::engine::TensorInfo record;
    record.m_dims = {16, ANIRA_DATA_DEPENDENT};
    record.m_dtype = ANIRA_DTYPE_F32;
    record.m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 0, .m_min = 4};
    anira::engine::CallSlot slot(record, "test", "output", 2);
    std::array<float, 8> memory{};
    const std::array<int64_t, 2> short_time{2, 4};
    anira_tensor descriptor;
    anira_tensor_init_host(&descriptor, memory.data(), ANIRA_DTYPE_F32, 2, short_time.data());
    try {
        static_cast<void>(slot.memory_of(descriptor));
        ADD_FAILURE() << "a Time extent below the range was taken";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_INVALID_ARGUMENT) << message;
        EXPECT_NE(message.find("test: output slot 2 carries [2, 4], which its extents [16, -2] do "
                               "not give for any Time extent (axis 0) from 4 to 16: the "
                               "data-dependent axis 1 takes any capacity above 0, every other "
                               "axis the template's extent"),
                  std::string::npos)
            << message;
    }
}

// The edge of a slot the adapter copies beside the provider's own move: the copy's class on a
// provider over host memory, the provider's worse class off it, both movers, the copy's reason.
TEST(Adapter, ASlotTheAdapterCopiesKeepsTheProvidersMove) {
    using SlotEdge = anira::engine::Loaded::SlotEdge;
    const SlotEdge host = anira::engine::Loaded::copied_by_adapter(SlotEdge{}, "copied");
    EXPECT_EQ(host.m_class, ANIRA_EDGE_COPY);
    EXPECT_EQ(host.m_moved_by, static_cast<uint32_t>(ANIRA_MOVER_ANIRA));
    EXPECT_STREQ(host.m_reason, "copied");
    const SlotEdge device =
        anira::engine::Loaded::copied_by_adapter(SlotEdge{.m_class = ANIRA_EDGE_DEDICATED_TRANSFER,
                                                          .m_moved_by = ANIRA_MOVER_ENGINE,
                                                          .m_reason = "readback"},
                                                 "copied; readback");
    EXPECT_EQ(device.m_class, ANIRA_EDGE_DEDICATED_TRANSFER);
    EXPECT_EQ(device.m_moved_by,
              static_cast<uint32_t>(ANIRA_MOVER_ENGINE) | static_cast<uint32_t>(ANIRA_MOVER_ANIRA));
    EXPECT_STREQ(device.m_reason, "copied; readback");
    // The reason a loaded model keeps for it: its own, the provider's beside it where it has one.
    EXPECT_EQ(anira::engine::Loaded::copy_reason("copied", SlotEdge{}), "copied");
    EXPECT_EQ(anira::engine::Loaded::copy_reason("copied",
                                                 SlotEdge{.m_class = ANIRA_EDGE_DEDICATED_TRANSFER,
                                                          .m_moved_by = ANIRA_MOVER_ENGINE,
                                                          .m_reason = "readback"}),
              "copied; readback");
}

// The produced tensor lands pitched when the data-dependent axis is not the outermost one that
// varies ([2, N]: each row at the front of the destination's own row, the rest untouched; #325,
// decided for M3-C), and the descriptor gets the produced extent at the capacity's row-major
// strides, so it describes that block.
TEST(Adapter, ACallSlotDeliversAPitchedBlockAndItsStrides) {
    anira::engine::TensorInfo record;
    record.m_dims = {2, ANIRA_DATA_DEPENDENT};
    record.m_dtype = ANIRA_DTYPE_F32;
    anira::engine::CallSlot slot(record, "test", "output", 0);
    std::array<float, 8> memory{};
    memory.fill(-1.0F);
    const std::array<int64_t, 2> capacity{2, 4};
    anira_tensor descriptor;
    anira_tensor_init_host(&descriptor, memory.data(), ANIRA_DTYPE_F32, 2, capacity.data());
    descriptor.strides[0] = 4;
    descriptor.strides[1] = 1;
    const anira::engine::CallSlot::Memory taken = slot.memory_of(descriptor);
    const std::array<float, 6> produced_data{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    const std::array<int64_t, 2> produced{2, 3};
    EXPECT_EQ(slot.deliver_data_dependent(taken, produced, produced_data.data(), descriptor),
              6 * sizeof(float));
    EXPECT_EQ(memory, (std::array<float, 8>{1.0F, 2.0F, 3.0F, -1.0F, 4.0F, 5.0F, 6.0F, -1.0F}));
    EXPECT_EQ(descriptor.shape[0], 2);
    EXPECT_EQ(descriptor.shape[1], 3);
    EXPECT_EQ(descriptor.strides[0], 4);
    EXPECT_EQ(descriptor.strides[1], 1);

    // All-zero strides in: the pitched block needs explicit ones out.
    memory.fill(-1.0F);
    anira_tensor packed;
    anira_tensor_init_host(&packed, memory.data(), ANIRA_DTYPE_F32, 2, capacity.data());
    const anira::engine::CallSlot::Memory taken_packed = slot.memory_of(packed);
    EXPECT_EQ(slot.deliver_data_dependent(taken_packed, produced, produced_data.data(), packed),
              6 * sizeof(float));
    EXPECT_EQ(memory, (std::array<float, 8>{1.0F, 2.0F, 3.0F, -1.0F, 4.0F, 5.0F, 6.0F, -1.0F}));
    EXPECT_EQ(packed.strides[0], 4);
    EXPECT_EQ(packed.strides[1], 1);
}

// The binding check takes any engine extent on an axis the record declares data-dependent: an
// export that states a fixed extent there (a graph's shape inference) or a dynamic one binds, and
// every other axis still must match.
TEST(Adapter, TheBindingCheckTakesAnyExtentOnADataDependentAxis) {
    anira::engine::TensorInfo slot;
    slot.m_name = "indices";
    slot.m_dims = {1, ANIRA_DATA_DEPENDENT};
    slot.m_dtype = ANIRA_DTYPE_I64;
    anira::engine::EngineTensor engine_tensor;
    engine_tensor.m_name = "indices";
    engine_tensor.m_dtype = ANIRA_DTYPE_I64;
    for (const int64_t extent : {int64_t{5}, int64_t{-1}}) {
        engine_tensor.m_dims = {1, extent};
        EXPECT_NO_THROW(anira::engine::check_engine_tensor(slot,
                                                           engine_tensor,
                                                           anira::engine::ExtentRule::Exact,
                                                           "test",
                                                           "output"))
            << extent;
    }
    engine_tensor.m_dims = {2, 5};
    EXPECT_THROW(anira::engine::check_engine_tensor(slot,
                                                    engine_tensor,
                                                    anira::engine::ExtentRule::Exact,
                                                    "test",
                                                    "output"),
                 anira::StatusError);
}

// The bound rule takes an output's data-dependent axis (a capacity per call, no template
// extent); an engine that returns no such output refuses it by name.
TEST(Adapter, TheLoadRulesOfADataDependentOutput) {
    anira::engine::Model model;
    model.m_inputs.resize(1);
    model.m_inputs[0].m_name = "in";
    model.m_inputs[0].m_dims = {16};
    model.m_outputs.resize(1);
    model.m_outputs[0].m_name = "boxes";
    model.m_outputs[0].m_dims = {ANIRA_DATA_DEPENDENT, 6};
    EXPECT_NO_THROW(anira::engine::require_bounded(model, "test"));
    try {
        anira::engine::require_no_data_dependent(model, "test");
        ADD_FAILURE() << "a data-dependent output passed";
    } catch (const anira::StatusError& error) {
        const std::string message = error.what();
        EXPECT_EQ(error.status(), ANIRA_ERROR_NOT_SUPPORTED) << message;
        EXPECT_NE(message.find("test: output slot 0 'boxes': axis 0 is data-dependent"),
                  std::string::npos)
            << message;
    }
    model.m_outputs[0].m_dims = {ANIRA_DATA_DEPENDENT, ANIRA_DATA_DEPENDENT};
    EXPECT_THROW(anira::engine::require_bounded(model, "test"), anira::StatusError)
        << "a second marker on one output is no capacity";
    model.m_outputs[0].m_dims = {ANIRA_DATA_DEPENDENT, 6};
    model.m_inputs[0].m_dims = {ANIRA_DATA_DEPENDENT};
    EXPECT_THROW(anira::engine::require_bounded(model, "test"), anira::StatusError)
        << "an input's marker is no capacity";
}

// The flags as built (#323, #324): every built-in engine promises per-call extents on the CPU
// path, and no provider beyond it earns them before a probe runs it.
TEST(Adapter, EveryBuiltinEngineRunsEachCallAtItsExtentsOnTheCpu) {
    for (const anira_engine engine : {ANIRA_ENGINE_ONNXRUNTIME,
                                      ANIRA_ENGINE_LIBTORCH,
                                      ANIRA_ENGINE_TFLITE,
                                      ANIRA_ENGINE_LITERT,
                                      ANIRA_ENGINE_EXECUTORCH}) {
        EXPECT_EQ(anira::engine::builtin_flags(engine, ANIRA_PROVIDER_CPU),
                  static_cast<uint32_t>(ANIRA_ENGINE_FLAG_DYNAMIC_TIME))
            << "engine " << static_cast<int>(engine);
        EXPECT_EQ(anira::engine::builtin_flags(engine, ANIRA_PROVIDER_CUDA), 0U);
        EXPECT_EQ(anira::engine::builtin_flags(engine, ANIRA_PROVIDER_XNNPACK), 0U);
    }
}

// A built-in engine's init is its object's, once: the first loaded model's init runs it with
// the record, every later one finds it done, and load refuses to run before it (what load
// builds runs over what init built). A refused init is not remembered, so the next init runs
// it again.
TEST(Adapter, ALoadedModelInitialisesItsEngineObjectOnceAndLoadsAfterItAlone) {
    const auto engine = std::make_shared<RecordingEngine>();
    RecordingLoaded first(engine);
    RecordingLoaded second(engine);
    EXPECT_EQ(&first.builtin(), engine.get());
    EXPECT_FALSE(engine->initialised());
    try {
        first.load(gain_model());
        ADD_FAILURE() << "a load before init";
    } catch (const StatusError& e) {
        EXPECT_EQ(e.status(), ANIRA_ERROR_INVALID_STATE);
        EXPECT_NE(std::string(e.what()).find("init runs before load"), std::string::npos)
            << e.what();
    }
    EXPECT_FALSE(first.loaded());
    EXPECT_EQ(engine->m_inits, 0U);

    engine->m_refuse = ANIRA_ERROR_ENGINE;
    try {
        first.init(init_info());
        ADD_FAILURE() << "a refused init";
    } catch (const StatusError& e) { EXPECT_EQ(e.status(), ANIRA_ERROR_ENGINE); }
    EXPECT_FALSE(engine->initialised()) << "a refused init is not remembered";
    EXPECT_EQ(engine->m_inits, 1U);

    engine->m_refuse = ANIRA_OK;
    first.init(init_info());
    EXPECT_TRUE(engine->initialised());
    EXPECT_EQ(engine->m_inits, 2U);
    second.init(init_info());
    EXPECT_EQ(engine->m_inits, 2U) << "once per object";
    first.load(gain_model());
    second.load(gain_model());
    EXPECT_TRUE(first.loaded());
    EXPECT_TRUE(second.loaded());
}

namespace {

/// A built-in engine's loaded model and one session's handle over it, driven directly: what
/// the inference thread runs. prepare loads the record and prepares one session, exclusive when
/// the record has no shared slot.
class Rig {
public:
    explicit Rig(std::shared_ptr<Loaded> loaded) : m_loaded(std::move(loaded)) {}

    void prepare(const Model& model) {
        m_prepared.reset();
        m_loaded->init(init_info());
        m_loaded->load(model);
        m_prepared = m_loaded->prepare(PrepareRequest{.m_exclusive = model.m_instances == 0,
                                                      .m_own_executor = model.m_instances == 0,
                                                      .m_info = nullptr});
    }
    bool prepared() const noexcept { return m_loaded->loaded() && m_prepared != nullptr; }
    const Model& model() const noexcept { return m_loaded->model(); }
    const Bindings& bindings() const noexcept { return m_loaded->bindings(); }
    Loaded& loaded() const noexcept { return *m_loaded; }
    anira_status run(const anira_engine_ctx& ctx, bool reset_first) noexcept {
        return m_prepared->own_executor() ? m_prepared->run_own(ctx, reset_first)
                                          : m_prepared->run_shared(ctx);
    }
    /// The executor the session runs on: its own for an exclusive session, else shared slot 0.
    const anira::engine::Executor& executor() const {
        const auto* prepared =
            dynamic_cast<const anira::engine::ExecutorPrepared*>(m_prepared.get());
        if (prepared != nullptr && prepared->own() != nullptr) { return *prepared->own(); }
        return dynamic_cast<const anira::engine::ExecutorLoaded&>(*m_loaded).executor(0);
    }

private:
    std::shared_ptr<Loaded> m_loaded;
    std::unique_ptr<Prepared> m_prepared;
};

/// The rig of a built-in engine of the build; a null loaded model for one it does not carry.
std::shared_ptr<Rig> builtin_rig(anira_engine engine) {
    std::shared_ptr<Loaded> loaded =
        anira::engine::make_builtin_loaded(anira::engine::make_builtin_engine(engine));
    return loaded == nullptr ? nullptr : std::make_shared<Rig>(std::move(loaded));
}

}  // namespace

// The edge rule of the plan rows and the capability rows: a provider that runs over host memory
// (the CPU path, XNNPACK, ONNX Runtime's CPU-side execution providers by name) takes a slot bound
// in place without a copy; every other one is a device whose runtime uploads the slot itself.
TEST(AdapterEdges, AHostMemoryProviderTakesTheSlotAndADeviceUploadsIt) {
    using anira::engine::host_memory_provider;
    EXPECT_TRUE(host_memory_provider(ANIRA_PROVIDER_CPU, ""));
    EXPECT_TRUE(host_memory_provider(ANIRA_PROVIDER_XNNPACK, ""));
    EXPECT_TRUE(host_memory_provider(ANIRA_PROVIDER_CUSTOM, "DnnlExecutionProvider"));
    EXPECT_TRUE(host_memory_provider(ANIRA_PROVIDER_CUSTOM, "ACLExecutionProvider"));
    EXPECT_TRUE(host_memory_provider(ANIRA_PROVIDER_CUSTOM, "ArmNNExecutionProvider"));
    for (const anira_provider device : {ANIRA_PROVIDER_CUDA,
                                        ANIRA_PROVIDER_WEBGPU,
                                        ANIRA_PROVIDER_VULKAN,
                                        ANIRA_PROVIDER_DIRECTML,
                                        ANIRA_PROVIDER_COREML}) {
        EXPECT_FALSE(host_memory_provider(device, "")) << device;
    }
    for (const char* device :
         {"gpu", "npu", "TensorrtExecutionProvider", "ROCMExecutionProvider", "MPSBackend"}) {
        EXPECT_FALSE(host_memory_provider(ANIRA_PROVIDER_CUSTOM, device)) << device;
    }
}

// ============================================================================================
// ONNX Runtime
// ============================================================================================

#ifdef USE_ONNXRUNTIME

namespace {

std::string gain_onnx() {
    return ANIRA_EXTRAS_MODELS_DIR
        "/model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono.onnx";
}

std::string accumulator_onnx() {
    return ANIRA_EXTRAS_MODELS_DIR
        "/model-pool/example-models/StatefulAccumulatorNetwork/models/"
        "stateful_accumulator_network_stereo.onnx";
}

// The bundled gain model as gain.model.json describes it: the canonical names, no records.
// The graph's names are data / gain / processed_data / peak.
Model onnx_gain_model() {
    Model model;
    model.m_engine = ANIRA_ENGINE_ONNXRUNTIME;
    model.m_path = gain_onnx();
    model.m_inputs.push_back(f32_tensor("audio_in", {1, 1, k_block}));
    model.m_inputs.push_back(f32_tensor("gain", {1}));
    model.m_outputs.push_back(f32_tensor("audio_out", {1, 1, k_block}));
    model.m_outputs.push_back(f32_tensor("gain_out", {1}));
    return model;
}

// The bundled accumulator as stateful_accumulator.model.json describes it: the canonical names
// are the graph's (state_in / data / processed_data / state_out).
Model onnx_accumulator_model() {
    Model model;
    model.m_engine = ANIRA_ENGINE_ONNXRUNTIME;
    model.m_path = accumulator_onnx();
    model.m_inputs.push_back(f32_tensor("state_in", {1, 2, 2}));
    model.m_inputs.push_back(f32_tensor("data", {1, 2, 64}));
    model.m_outputs.push_back(f32_tensor("processed_data", {1, 2, 64}));
    model.m_outputs.push_back(f32_tensor("state_out", {1, 2, 2}));
    return model;
}

}  // namespace

// The provider of the record: the default one always; a provider of the enum or a registered
// name exactly when the runtime lists it among its available execution providers, never
// Vulkan; a record on a provider the adapter does not serve is refused at load with the
// runtime's list, before anything of the model is read.
TEST(AdapterOnnxRuntime, TheProviderIsServedWhenTheRuntimeListsIt) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
    ASSERT_NE(adapter, nullptr);
    const Loaded& loaded = adapter->loaded();
    EXPECT_TRUE(loaded.serves(ANIRA_PROVIDER_CPU, ""));
    EXPECT_FALSE(loaded.serves(ANIRA_PROVIDER_VULKAN, ""));
    EXPECT_FALSE(loaded.serves(ANIRA_PROVIDER_CUSTOM, "com.example.nobody"));
    const std::vector<anira::engine::ProviderInfo> listed = anira::engine::onnxruntime_providers();
    for (const anira::engine::ProviderInfo& info : listed) {
        EXPECT_TRUE(loaded.serves(info.m_provider, info.m_provider_id)) << info.m_provider_id;
    }
    const bool has_cuda = std::ranges::any_of(listed, [](const anira::engine::ProviderInfo& p) {
        return p.m_provider == ANIRA_PROVIDER_CUDA;
    });
    EXPECT_EQ(loaded.serves(ANIRA_PROVIDER_CUDA, ""), has_cuda);
    EXPECT_NE(loaded.provider_reason().find("execution providers"), std::string::npos)
        << loaded.provider_reason();

    Model nobody = onnx_gain_model();
    nobody.m_provider = ANIRA_PROVIDER_CUSTOM;
    nobody.m_provider_id = "com.example.nobody";
    const anira::StatusError refused =
        status_error_of([&nobody] { builtin_rig(ANIRA_ENGINE_ONNXRUNTIME)->prepare(nobody); });
    EXPECT_EQ(refused.status(), ANIRA_ERROR_NOT_SUPPORTED);
    const std::string message = refused.what();
    EXPECT_NE(message.find("engine 'onnxruntime' does not serve provider 'com.example.nobody'"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("execution providers"), std::string::npos) << message;
    if (!has_cuda) {
        Model cuda = onnx_gain_model();
        cuda.m_provider = ANIRA_PROVIDER_CUDA;
        cuda.m_options = {{"device_id", "0"}};  // travel to the V2 options, refused with them
        const anira::StatusError no_cuda =
            status_error_of([&cuda] { builtin_rig(ANIRA_ENGINE_ONNXRUNTIME)->prepare(cuda); });
        EXPECT_EQ(no_cuda.status(), ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(std::string(no_cuda.what()).find("provider 'cuda'"), std::string::npos)
            << no_cuda.what();
    }
}

// The gain: audio_in and the two outputs bind by position (the graph names them data,
// processed_data and peak), the gain input by its canonical name; the check passes on the
// graph's [1, 1, -1] and [1]; the run applies the gain over the descriptors' memory, in place.
TEST(AdapterOnnxRuntime, TheGainBindsByPositionAndByNameAndRunsOverTheDescriptors) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(onnx_gain_model());
    ASSERT_TRUE(adapter->prepared());
    EXPECT_EQ(adapter->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_NAME}));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));

    std::vector<float> audio_in(k_block);
    for (size_t n = 0; n < k_block; ++n) { audio_in[n] = static_cast<float>(n) / k_block; }
    std::vector<float> gain{0.5F};
    std::vector<float> audio_out(k_block, -1.F);
    std::vector<float> gain_out{-1.F};
    const std::vector<anira_tensor> inputs{descriptor_over(audio_in, {1, 1, k_block}),
                                           descriptor_over(gain, {1})};
    std::vector<anira_tensor> outputs{descriptor_over(audio_out, {1, 1, k_block}),
                                      descriptor_over(gain_out, {1})};
    for (int run = 0; run < 2; ++run) {
        ASSERT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_OK);
        for (size_t n = 0; n < k_block; ++n) {
            ASSERT_EQ(audio_out[n], 0.5F * audio_in[n]) << "sample " << n;
        }
        EXPECT_GT(gain_out[0], 0.F) << "the peak landed in the caller's memory";
    }
}

// The accumulator's canonical names are the graph's: every slot binds by name, whatever order
// the slots are declared in, and the closed form of one block holds on a zero state.
TEST(AdapterOnnxRuntime, TheAccumulatorBindsByNameOnEverySlotInAnyOrder) {
    Model model = onnx_accumulator_model();
    std::swap(model.m_inputs[0], model.m_inputs[1]);    // data first, state_in second
    std::swap(model.m_outputs[0], model.m_outputs[1]);  // state_out first
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
    adapter->prepare(model);
    EXPECT_EQ(adapter->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_NAME, ANIRA_BINDING_NAME}));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_NAME, ANIRA_BINDING_NAME}));

    std::vector<float> data(128);
    for (size_t n = 0; n < data.size(); ++n) { data[n] = static_cast<float>(n % 7); }
    std::vector<float> state_in(4, 0.F);
    std::vector<float> state_out(4, -1.F);
    std::vector<float> processed(128, -1.F);
    const std::vector<anira_tensor> inputs{descriptor_over(data, {1, 2, 64}),
                                           descriptor_over(state_in, {1, 2, 2})};
    std::vector<anira_tensor> outputs{descriptor_over(state_out, {1, 2, 2}),
                                      descriptor_over(processed, {1, 2, 64})};
    ASSERT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_OK);
    for (size_t n = 0; n < data.size(); ++n) { ASSERT_EQ(processed[n], data[n]) << "sample " << n; }
    float sum0 = 0.F;
    float sum1 = 0.F;
    for (size_t n = 0; n < 64; ++n) {
        sum0 += data[n];
        sum1 += data[64 + n];
    }
    EXPECT_EQ(state_out[0], sum0);
    EXPECT_EQ(state_out[1], 1.F);
    EXPECT_EQ(state_out[2], sum1);
    EXPECT_EQ(state_out[3], 1.F);
}

TEST(AdapterOnnxRuntime, PrepareRefusals) {
    // A record naming a tensor the graph lacks: CONFIG listing the graph's names.
    {
        Model model = onnx_gain_model();
        model.m_inputs[0].m_export_name = "ghost";
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("onnxruntime: input slot 0 'audio_in'"), std::string::npos)
            << message;
        EXPECT_NE(message.find("'ghost'"), std::string::npos) << message;
        EXPECT_NE(message.find("'data', 'gain'"), std::string::npos) << message;
        EXPECT_FALSE(adapter->prepared());
    }
    // A shape the graph does not have: CONFIG naming the slot, the graph tensor and both shapes.
    {
        Model model = onnx_gain_model();
        model.m_inputs[1] = f32_tensor("gain", {2});
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("input tensor 'gain' bound to the model's 'gain'"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("axis 0: 1 against 2"), std::string::npos) << message;
    }
    // A rank the graph does not have.
    {
        Model model = onnx_gain_model();
        model.m_outputs[0] = f32_tensor("audio_out", {k_block});
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("the ranks differ"), std::string::npos)
            << error.what();
    }
    // Bytes ONNX Runtime cannot parse: MODEL_LOAD with its text and the location.
    {
        const std::string junk = "definitely not a model";
        Model model = onnx_gain_model();
        model.m_path.clear();
        model.m_bytes = junk.data();
        model.m_num_bytes = junk.size();
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_MODEL_LOAD);
        EXPECT_NE(std::string(error.what()).find("onnxruntime: memory: "), std::string::npos)
            << error.what();
    }
    // A missing file: NO_SUCH_FILE, before ONNX Runtime sees the path.
    {
        Model model = onnx_gain_model();
        model.m_path = "this/model/does/not/exist.onnx";
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_NO_SUCH_FILE);
    }
    // An int16 record over the float32 file: ONNX Runtime carries int16, so the file is opened
    // and the binding check refuses its float32 tensor, CONFIG naming the engine, the tensor
    // and both types.
    {
        Model model = onnx_gain_model();
        model.m_inputs[0].m_dtype = ANIRA_DTYPE_I16;
        const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
        const anira::StatusError error = status_error_of([&] { adapter->prepare(model); });
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("the spec's dtype int16"), std::string::npos)
            << error.what();
        EXPECT_NE(std::string(error.what()).find("onnxruntime: input tensor 'audio_in'"),
                  std::string::npos)
            << error.what();
    }
}

// A descriptor the adapter cannot hand the engine fails the call with INVALID_ARGUMENT, and
// nothing is written; a shorter or a foreign-typed block are the cases.
TEST(AdapterOnnxRuntime, ADescriptorTheAdapterCannotBindFailsTheCall) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_ONNXRUNTIME);
    adapter->prepare(onnx_gain_model());
    std::vector<float> audio_in(k_block, 0.25F);
    std::vector<float> gain{0.5F};
    std::vector<float> audio_out(k_block, -1.F);
    std::vector<float> gain_out{-1.F};
    std::vector<anira_tensor> inputs{descriptor_over(audio_in, {1, 1, k_block / 2}),
                                     descriptor_over(gain, {1})};
    std::vector<anira_tensor> outputs{descriptor_over(audio_out, {1, 1, k_block}),
                                      descriptor_over(gain_out, {1})};
    EXPECT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_ERROR_INVALID_ARGUMENT)
        << "half the elements";
    EXPECT_EQ(audio_out[0], -1.F) << "nothing ran";
    inputs[0] = descriptor_over(audio_in, {1, 1, k_block});
    inputs[0].dtype = ANIRA_DTYPE_I16;
    EXPECT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_ERROR_INVALID_ARGUMENT)
        << "not the record's float32";
    inputs[0].dtype = ANIRA_DTYPE_F32;
    anira_engine_ctx short_ctx = context_of(inputs, outputs);
    short_ctx.num_inputs = 1;
    EXPECT_EQ(adapter->run(short_ctx, false), ANIRA_ERROR_INVALID_ARGUMENT)
        << "a context of another slot count";
    EXPECT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_OK);
    EXPECT_EQ(audio_out[0], 0.125F);
}

// A session with an executor of its own beside the gain graph's two shared slots runs on that
// executor (a session of its own), never on a slot's, and a claimed call still runs on its slot
// (anira_test::expect_own_executor_beside_shared_slots).
TEST(AdapterOnnxRuntime, AnOwnExecutorRunsBesideTheSharedSlots) {
    anira_test::expect_own_executor_beside_shared_slots(ANIRA_ENGINE_ONNXRUNTIME,
                                                        onnx_gain_model());
}

// Per-call extents (#323): a record whose Time axis varies runs every call at the extents its
// descriptors carry, from the smallest to the template's, both sides bound in place (no copy
// either way); a call outside the range is refused.
TEST(AdapterOnnxRuntime, EachCallRunsAtItsOwnTimeExtentInPlace) {
    anira_test::expect_each_call_runs_at_its_time_extent(ANIRA_ENGINE_ONNXRUNTIME, "onnx", 0);
}

// A call whose output descriptor is at another legal extent than its input's fails
// (ANIRA_ERROR_ENGINE) and writes nothing past the output's memory.
TEST(AdapterOnnxRuntime, AnOutputAtAnotherExtentThanItsInputIsRefused) {
    anira_test::expect_an_output_at_another_extent_is_refused(ANIRA_ENGINE_ONNXRUNTIME, "onnx");
}

// A template without a bound on its Time axis (an unbounded window's), on either side, is
// refused at load, naming the engine (every built-in adapter runs a call at or below its
// template).
TEST(AdapterOnnxRuntime, AnUnboundedTemplateIsRefusedAtLoad) {
    anira_test::expect_an_unbounded_template_is_refused_at_load(ANIRA_ENGINE_ONNXRUNTIME,
                                                                "onnx",
                                                                "onnxruntime");
}

// A record whose Time axis varies over an export whose Time axis is fixed fails at load: the
// warm-up at the smallest extents is a call the export cannot run.
TEST(AdapterOnnxRuntime, AStaticExportRefusesAVaryingRecordAtLoad) {
    anira_test::expect_a_static_export_refuses_a_varying_record_at_load(
        ANIRA_ENGINE_ONNXRUNTIME,
        "onnx",
        "onnxruntime: warm-up: Got invalid dimensions for input");
}

// An output whose extent the model decides (D4, #325): a NonZero model fills the front of its
// destination's capacity and reports the produced extent; past the capacity it fails with
// ANIRA_ERROR_CAPACITY and copies nothing. The plan row says the adapter copies.
TEST(AdapterOnnxRuntime, ADataDependentOutputFillsTheFrontOfItsCapacity) {
    anira_test::expect_a_data_dependent_output_fills_the_front_of_its_capacity(
        ANIRA_ENGINE_ONNXRUNTIME,
        anira_test::k_zero_positions_onnx.data(),
        anira_test::k_zero_positions_onnx.size());
}

// A malformed model whose output's declared rank (8, ANIRA_MAX_RANK) is below the rank it makes
// (9; ONNX Runtime only warns): the call fails with ANIRA_ERROR_ENGINE and writes nothing. The
// adapter reads the produced shape one extent past a record's rank, so a higher rank never
// passes for the record's by its leading extents.
TEST(AdapterOnnxRuntime, AProducedRankPastTheRecordsFailsTheCall) {
    anira::engine::Model model =
        anira_test::model_record(ANIRA_ENGINE_ONNXRUNTIME, "", {{9}}, {{1, 1, 1, 1, 1, 1, 1, 1}});
    model.m_inputs[0].m_name = "shape";
    model.m_inputs[0].m_dtype = ANIRA_DTYPE_I64;
    model.m_outputs[0].m_name = "out";
    model.m_outputs[0].m_dims = {1, 1, 1, 1, 1, 1, 1, ANIRA_DATA_DEPENDENT};
    model.m_outputs[0].m_num_elements = 0;
    // The bytes are static (data_dependent_models.h): the record points at them.
    model.m_path.clear();
    model.m_bytes = anira_test::k_rank_past_record_onnx.data();
    model.m_num_bytes = anira_test::k_rank_past_record_onnx.size();
    const anira_test::OwnExecutorSession session(model);

    // ConstantOfShape(shape + 1): [1, 1, 1, 1, 1, 1, 1, 1, 2], rank 9.
    std::array<int64_t, 9> shape{0, 0, 0, 0, 0, 0, 0, 0, 1};
    std::array<float, 6> output{};
    output.fill(-7.0F);
    const std::array<int64_t, 1> input_dims{9};
    const std::array<int64_t, 8> output_dims{1, 1, 1, 1, 1, 1, 1, 4};
    std::vector<anira_tensor> inputs(1);
    std::vector<anira_tensor> outputs(1);
    anira_tensor_init_host(&inputs[0], shape.data(), ANIRA_DTYPE_I64, 1, input_dims.data());
    anira_tensor_init_host(&outputs[0], output.data(), ANIRA_DTYPE_F32, 8, output_dims.data());
    EXPECT_EQ(session.run(inputs, outputs), ANIRA_ERROR_ENGINE);
    EXPECT_EQ(outputs[0].shape[7], 4) << "the descriptor's extent kept";
    for (const float value : output) { EXPECT_EQ(value, -7.0F) << "nothing written"; }
}

// A record whose Time axis does not vary (every record a Hard prepare makes today) refuses a call
// below the template.
TEST(AdapterOnnxRuntime, AFixedRecordRefusesAShorterCall) {
    anira_test::expect_a_fixed_record_refuses_a_shorter_call(ANIRA_ENGINE_ONNXRUNTIME, "onnx");
}

#endif  // USE_ONNXRUNTIME

// ============================================================================================
// TensorFlow Lite and LiteRT: the bundled exports through their signatures
// ============================================================================================

#if defined(USE_TFLITE) || defined(USE_LITERT)

namespace {

std::string gain_tflite() {
    return ANIRA_EXTRAS_MODELS_DIR
        "/model-pool/example-models/SimpleGainNetwork/models/simple_gain_network_mono.tflite";
}

std::string accumulator_tflite() {
    return ANIRA_EXTRAS_MODELS_DIR
        "/model-pool/example-models/StatefulAccumulatorNetwork/models/"
        "stateful_accumulator_network_stereo.tflite";
}

std::string guitarlstm_tflite() {
    return ANIRA_EXTRAS_MODELS_DIR
        "/hybrid-nn/GuitarLSTM/tensorflow-version/models/model_0/GuitarLSTM-256.tflite";
}

// The bundled gain export as gain.model.json describes it for its TensorFlow rows: the static
// gain re-viewed to the export's rank 3 by the row's layout (the engine dims here), no names.
// The signature's keys are args_0 / args_0_1 / output_0 / output_1.
Model tensorflow_gain_model(anira_engine engine) {
    Model model;
    model.m_engine = engine;
    model.m_path = gain_tflite();
    model.m_inputs.push_back(f32_tensor("audio_in", {1, 1, k_block}));
    model.m_inputs.push_back(f32_tensor("gain", {1, 1, 1}));
    model.m_outputs.push_back(f32_tensor("audio_out", {1, 1, k_block}));
    model.m_outputs.push_back(f32_tensor("gain_out", {1}));
    return model;
}

// The bundled accumulator export as stateful_accumulator.model.json describes it: the
// canonical names (none a signature key), the state first in the inputs and last in the
// outputs.
Model tensorflow_accumulator_model(anira_engine engine) {
    Model model;
    model.m_engine = engine;
    model.m_path = accumulator_tflite();
    model.m_inputs.push_back(f32_tensor("state_in", {1, 2, 2}));
    model.m_inputs.push_back(f32_tensor("data", {1, 2, 64}));
    model.m_outputs.push_back(f32_tensor("processed_data", {1, 2, 64}));
    model.m_outputs.push_back(f32_tensor("state_out", {1, 2, 2}));
    return model;
}

// One block of the gain through `adapter`: the ramp halved lands in the caller's memory.
void expect_gain_of_one_half(Rig& adapter) {
    std::vector<float> audio_in(k_block);
    for (size_t n = 0; n < k_block; ++n) { audio_in[n] = static_cast<float>(n) / k_block; }
    std::vector<float> gain{0.5F};
    std::vector<float> audio_out(k_block, -1.F);
    std::vector<float> gain_out{-1.F};
    const std::vector<anira_tensor> inputs{descriptor_over(audio_in, {1, 1, k_block}),
                                           descriptor_over(gain, {1, 1, 1})};
    std::vector<anira_tensor> outputs{descriptor_over(audio_out, {1, 1, k_block}),
                                      descriptor_over(gain_out, {1})};
    ASSERT_EQ(adapter.run(context_of(inputs, outputs), false), ANIRA_OK);
    for (size_t n = 0; n < k_block; ++n) {
        ASSERT_EQ(audio_out[n], 0.5F * audio_in[n]) << "sample " << n;
    }
    EXPECT_GT(gain_out[0], 0.F) << "the peak landed in the caller's memory";
}

// One block of the accumulator on a zero state through `adapter`: the closed form of one block.
void expect_accumulator_closed_form(Rig& adapter) {
    std::vector<float> data(128);
    for (size_t n = 0; n < data.size(); ++n) { data[n] = static_cast<float>(n % 7); }
    std::vector<float> state_in(4, 0.F);
    std::vector<float> state_out(4, -1.F);
    std::vector<float> processed(128, -1.F);
    const std::vector<anira_tensor> inputs{descriptor_over(state_in, {1, 2, 2}),
                                           descriptor_over(data, {1, 2, 64})};
    std::vector<anira_tensor> outputs{descriptor_over(processed, {1, 2, 64}),
                                      descriptor_over(state_out, {1, 2, 2})};
    ASSERT_EQ(adapter.run(context_of(inputs, outputs), true), ANIRA_OK)
        << "the first inference of a stream: reset, then process";
    for (size_t n = 0; n < data.size(); ++n) { ASSERT_EQ(processed[n], data[n]) << "sample " << n; }
    float sum0 = 0.F;
    float sum1 = 0.F;
    for (size_t n = 0; n < 64; ++n) {
        sum0 += data[n];
        sum1 += data[64 + n];
    }
    EXPECT_EQ(state_out[0], sum0);
    EXPECT_EQ(state_out[1], 1.F);
    EXPECT_EQ(state_out[2], sum1);
    EXPECT_EQ(state_out[3], 1.F);
}

/// `count` floats `skew` floats past a 64-byte boundary: a slot's memory that meets the
/// engine's boundary (skew 0, as a chunk's buffer does) or misses it.
class FloatsAt {
public:
    FloatsAt(size_t count, size_t skew) : m_floats(count + skew + (64 / sizeof(float))) {
        void* start = m_floats.data();
        size_t space = m_floats.size() * sizeof(float);
        std::align(64, (count + skew) * sizeof(float), start, space);
        m_data = static_cast<float*>(start) + skew;
    }
    float* data() const noexcept { return m_data; }
    float& operator[](size_t i) const noexcept { return m_data[i]; }
    anira_tensor descriptor(const std::vector<int64_t>& dims) const {
        anira_tensor tensor{};
        anira_tensor_init_host(&tensor,
                               m_data,
                               ANIRA_DTYPE_F32,
                               static_cast<uint32_t>(dims.size()),
                               dims.data());
        return tensor;
    }

private:
    std::vector<float> m_floats;
    float* m_data = nullptr;
};

// The gain export through `adapter` over two memories on the 64-byte boundary (two chunks) and
// one a float past it, each run more than once with new values: the results follow what the
// memory holds now, with no copy on the boundary and one per slot each way past it; the engine
// asks the chunk for that boundary and reports `edge` moved by `moved_by` (zero-copy on the CPU,
// the accelerator's own transfer on a device). The results are exact, or within `relative` of
// the exact value on a device that computes a float32 model at a lower precision (LiteRT's GPU
// accelerator: float16).
void expect_bound_on_the_boundary(Rig& adapter,
                                  anira_edge_class edge = ANIRA_EDGE_ZERO_COPY,
                                  anira_mover_flags moved_by = ANIRA_MOVER_NONE,
                                  float relative = 0.F) {
    EXPECT_EQ(adapter.loaded().buffer_alignment(), 64U);
    for (const bool is_input : {true, false}) {
        for (const uint32_t slot : {0U, 1U}) {
            const Loaded::SlotEdge slot_edge = adapter.loaded().slot_edge(is_input, slot);
            EXPECT_EQ(slot_edge.m_class, edge);
            EXPECT_EQ(slot_edge.m_moved_by, moved_by);
            EXPECT_EQ(slot_edge.m_reason != nullptr, edge != ANIRA_EDGE_ZERO_COPY);
        }
    }
    struct Memory {
        explicit Memory(size_t skew)
            : m_audio_in(k_block, skew)
            , m_gain(1, skew)
            , m_audio_out(k_block, skew)
            , m_gain_out(1, skew) {}
        FloatsAt m_audio_in;
        FloatsAt m_gain;
        FloatsAt m_audio_out;
        FloatsAt m_gain_out;
    };
    const Memory first(0);
    const Memory second(0);
    const Memory past(1);
    const auto run_over = [&adapter, relative](const Memory& memory, float scale, uint64_t copies) {
        for (size_t n = 0; n < k_block; ++n) {
            memory.m_audio_in[n] = scale * static_cast<float>(n) / k_block;
            memory.m_audio_out[n] = -1.F;
        }
        memory.m_gain[0] = 0.5F;
        memory.m_gain_out[0] = -1.F;
        const std::vector<anira_tensor> inputs{memory.m_audio_in.descriptor({1, 1, k_block}),
                                               memory.m_gain.descriptor({1, 1, 1})};
        std::vector<anira_tensor> outputs{memory.m_audio_out.descriptor({1, 1, k_block}),
                                          memory.m_gain_out.descriptor({1})};
        const uint64_t copies_in = adapter.executor().copies_in();
        const uint64_t copies_out = adapter.executor().copies_out();
        ASSERT_EQ(adapter.run(context_of(inputs, outputs), false), ANIRA_OK);
        EXPECT_EQ(adapter.executor().copies_in() - copies_in, copies);
        EXPECT_EQ(adapter.executor().copies_out() - copies_out, copies);
        for (size_t n = 0; n < k_block; ++n) {
            const float want = 0.5F * memory.m_audio_in[n];
            if (relative == 0.F) {
                ASSERT_EQ(memory.m_audio_out[n], want) << "sample " << n;
            } else {
                ASSERT_NEAR(memory.m_audio_out[n], want, relative * std::max(1.F, std::abs(want)))
                    << "sample " << n;
            }
        }
        EXPECT_GT(memory.m_gain_out[0], 0.F) << "the peak landed in the caller's memory";
    };
    run_over(first, 1.F, 0);
    run_over(second, 2.F, 0);
    run_over(first, 3.F, 0);
    run_over(second, 4.F, 0);
    run_over(past, 1.F, 2);
    run_over(past, 2.F, 2);
    run_over(first, 5.F, 0);
}

/// Per-call extents off the runtime's boundary (#324): a record of the double variant whose Time
/// axis varies, its calls at 512, 100, 512 and the template's 4096 over memory one float past an
/// aligned block, so neither side can be bound in place. Every call doubles its input and costs
/// one copy each way, at the call's extent (TFLite: the executor's block as the tensors'
/// allocation; LiteRT: a managed buffer of the call's extents, never the template's).
void expect_off_boundary_calls_copied_at_their_extent(anira_engine engine) {
    const anira_test::OwnExecutorSession session(
        anira_test::variant_gain_double_record(engine,
                                               "tflite",
                                               anira_test::k_call_min,
                                               anira_test::k_call_max));
    ASSERT_NE(session.loaded(), nullptr);
    ASSERT_NE(session.own(), nullptr);
    for (const int64_t extent :
         {int64_t{512}, int64_t{100}, int64_t{512}, anira_test::k_call_max}) {
        const auto count = static_cast<size_t>(extent);
        anira_test::AlignedFloats input(count + 1);
        anira_test::AlignedFloats output(count + 1);
        for (size_t n = 0; n < count; ++n) {
            input[n + 1] = static_cast<float>(static_cast<int64_t>(n % 64) - 32) * 0.5F;
            output[n + 1] = -1.F;
        }
        const std::array<int64_t, 3> dims{1, 1, extent};
        std::vector<anira_tensor> inputs(1);
        std::vector<anira_tensor> outputs(1);
        anira_tensor_init_host(&inputs[0], input.data() + 1, ANIRA_DTYPE_F32, 3, dims.data());
        anira_tensor_init_host(&outputs[0], output.data() + 1, ANIRA_DTYPE_F32, 3, dims.data());
        const uint64_t copies_in = session.own()->copies_in();
        const uint64_t copies_out = session.own()->copies_out();
        ASSERT_EQ(session.run(inputs, outputs), ANIRA_OK) << "extent " << extent;
        for (size_t n = 0; n < count; ++n) {
            ASSERT_EQ(output[n + 1], 2.F * input[n + 1]) << "extent " << extent << " sample " << n;
        }
        EXPECT_EQ(session.own()->copies_in() - copies_in, 1U) << "extent " << extent;
        EXPECT_EQ(session.own()->copies_out() - copies_out, 1U) << "extent " << extent;
    }
}

}  // namespace

#endif  // USE_TFLITE || USE_LITERT

#ifdef USE_TFLITE

// The gain through the signature runner: audio_in and gain bind by position to args_0 and
// args_0_1 (the runner lists the keys in key order), the gain at the export's rank 3 through
// the row's layout, args_0 resized to the template's window; the outputs bind by position to
// output_0 (the stream) and output_1 (the peak), the file's own order [peak, stream]
// notwithstanding. Without the layout the rank-1 gain is refused against the export's rank 3.
TEST(AdapterTFLite, TheGainBindsByPositionThroughTheSignatureRunner) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_TFLITE);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(tensorflow_gain_model(ANIRA_ENGINE_TFLITE));
    EXPECT_EQ(adapter->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    expect_gain_of_one_half(*adapter);
    expect_gain_of_one_half(*adapter);

    Model rank_one = tensorflow_gain_model(ANIRA_ENGINE_TFLITE);
    rank_one.m_inputs[1] = f32_tensor("gain", {1});
    const anira::StatusError error =
        status_error_of([&rank_one] { builtin_rig(ANIRA_ENGINE_TFLITE)->prepare(rank_one); });
    EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
    const std::string message = error.what();
    EXPECT_NE(message.find("tflite: input tensor 'gain' bound to the model's 'args_0_1'"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("[1, 1, 1]"), std::string::npos) << message;
    EXPECT_NE(message.find("the ranks differ"), std::string::npos) << message;
}

// The accumulator through the signature runner binds by position in the runner's key order,
// which is the declared one, and follows the closed form; reset before the first inference
// of a stream re-initialises the variable tensors, of which the export has none.
TEST(AdapterTFLite, TheAccumulatorBindsByPositionThroughTheSignatureRunner) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_TFLITE);
    adapter->prepare(tensorflow_accumulator_model(ANIRA_ENGINE_TFLITE));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    expect_accumulator_closed_form(*adapter);

    // A record naming the keys binds the same slots by name.
    Model named = tensorflow_accumulator_model(ANIRA_ENGINE_TFLITE);
    named.m_outputs[0].m_export_name = "output_0";
    named.m_outputs[1].m_export_name = "output_1";
    const std::shared_ptr<Rig> by_name = builtin_rig(ANIRA_ENGINE_TFLITE);
    by_name->prepare(named);
    EXPECT_EQ(by_name->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_NAME, ANIRA_BINDING_NAME}));
    expect_accumulator_closed_form(*by_name);

    // A record naming a key the signature lacks: CONFIG listing the keys.
    named.m_outputs[0].m_export_name = "ghost";
    const anira::StatusError error =
        status_error_of([&named] { builtin_rig(ANIRA_ENGINE_TFLITE)->prepare(named); });
    EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string(error.what()).find("'output_0', 'output_1'"), std::string::npos)
        << error.what();
}

// A file without a signature (the GuitarLSTM export) runs through the interpreter itself: the
// slots bind by position in the interpreter's order, the tensor names (args_0, Identity) being
// the names a record could use.
TEST(AdapterTFLite, AFileWithoutASignatureRunsThroughTheInterpreter) {
    Model model;
    model.m_engine = ANIRA_ENGINE_TFLITE;
    model.m_path = guitarlstm_tflite();
    model.m_inputs.push_back(f32_tensor("audio_in", {256, 150, 1}));
    model.m_outputs.push_back(f32_tensor("audio_out", {256, 1}));
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_TFLITE);
    adapter->prepare(model);
    EXPECT_EQ(adapter->bindings().m_inputs, (std::vector<anira_binding>{ANIRA_BINDING_POSITION}));
    std::vector<float> audio_in(size_t{256} * 150, 0.1F);
    std::vector<float> audio_out(256, 0.F);
    const std::vector<anira_tensor> inputs{descriptor_over(audio_in, {256, 150, 1})};
    std::vector<anira_tensor> outputs{descriptor_over(audio_out, {256, 1})};
    ASSERT_EQ(adapter->run(context_of(inputs, outputs), false), ANIRA_OK);
    bool written = false;
    for (const float sample : audio_out) { written = written || sample != 0.F; }
    EXPECT_TRUE(written);

    Model named = model;
    named.m_inputs[0].m_export_name = "args_0";
    named.m_outputs[0].m_export_name = "Identity";
    const std::shared_ptr<Rig> by_name = builtin_rig(ANIRA_ENGINE_TFLITE);
    by_name->prepare(named);
    EXPECT_EQ(by_name->bindings().m_inputs, (std::vector<anira_binding>{ANIRA_BINDING_NAME}));
    EXPECT_EQ(by_name->bindings().m_outputs, (std::vector<anira_binding>{ANIRA_BINDING_NAME}));
}

// TFLite binds a slot's memory in place, as the tensor's custom allocation per call, where it
// starts on TFLite's 64-byte boundary (as every chunk's buffer does: buffer_alignment), and
// copies through a block of the executor's own where it does not.
TEST(AdapterTFLite, AnAlignedSlotIsBoundInPlaceAndAnotherCopied) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_TFLITE);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(tensorflow_gain_model(ANIRA_ENGINE_TFLITE));
    expect_bound_on_the_boundary(*adapter);
}

// A session with an executor of its own beside the gain export's two shared slots runs on that
// executor (an interpreter of its own), never on a slot's, and a claimed call still runs on its
// slot (anira_test::expect_own_executor_beside_shared_slots).
TEST(AdapterTFLite, AnOwnExecutorRunsBesideTheSharedSlots) {
    anira_test::expect_own_executor_beside_shared_slots(ANIRA_ENGINE_TFLITE,
                                                        tensorflow_gain_model(ANIRA_ENGINE_TFLITE));
}

// Per-call extents (#324): a record whose Time axis varies runs every call at the extents its
// descriptors carry (the input resized where the extent changed, the call's memory each
// tensor's allocation), both sides bound in place (no copy either way); a call outside the
// range is refused.
TEST(AdapterTFLite, EachCallRunsAtItsOwnTimeExtentInPlace) {
    anira_test::expect_each_call_runs_at_its_time_extent(ANIRA_ENGINE_TFLITE, "tflite", 0);
}

// A record whose Time axis does not vary (every record a Hard prepare makes today) refuses a call
// below the template.
TEST(AdapterTFLite, AFixedRecordRefusesAShorterCall) {
    anira_test::expect_a_fixed_record_refuses_a_shorter_call(ANIRA_ENGINE_TFLITE, "tflite");
}

// A call whose output descriptor is at another legal extent than its input's fails
// (ANIRA_ERROR_ENGINE) and writes nothing past the output's memory.
TEST(AdapterTFLite, AnOutputAtAnotherExtentThanItsInputIsRefused) {
    anira_test::expect_an_output_at_another_extent_is_refused(ANIRA_ENGINE_TFLITE, "tflite");
}

// A template without a bound on its Time axis (an unbounded window's), on either side, is
// refused at load, naming the engine (every built-in adapter runs a call at or below its
// template).
TEST(AdapterTFLite, AnUnboundedTemplateIsRefusedAtLoad) {
    anira_test::expect_an_unbounded_template_is_refused_at_load(ANIRA_ENGINE_TFLITE,
                                                                "tflite",
                                                                "tflite");
}

// A record whose Time axis varies over an export whose Time axis is fixed fails at load: the
// warm-up at the smallest extents is a call the export cannot run.
TEST(AdapterTFLite, AStaticExportRefusesAVaryingRecordAtLoad) {
    anira_test::expect_a_static_export_refuses_a_varying_record_at_load(
        ANIRA_ENGINE_TFLITE,
        "tflite",
        "tflite: input slot 0: the interpreter refused the call's extents");
}

// An output whose extent the model decides (D4) is refused at load, naming the engine.
TEST(AdapterTFLite, ADataDependentOutputIsRefusedAtLoad) {
    anira_test::expect_a_data_dependent_output_is_refused_at_load(ANIRA_ENGINE_TFLITE,
                                                                  "tflite",
                                                                  "tflite");
}

// A stateful export (state in resource variables) keeps its state across a change of length:
// the plan made again for the new length leaves it alone.
TEST(AdapterTFLite, AStatefulExportKeepsItsStateAcrossAChangeOfLength) {
    anira_test::expect_a_stateful_export_keeps_its_state_across_a_change_of_length(
        ANIRA_ENGINE_TFLITE);
}

// An output the runtime sizes only in the run: its plan row and its copies, under a record
// whose calls vary and under a fixed one.
TEST(AdapterTFLite, ARunSizedOutputsRowSaysHowItIsBound) {
    anira_test::expect_a_run_sized_outputs_row_and_copies(ANIRA_ENGINE_TFLITE,
                                                          ANIRA_EDGE_ZERO_COPY,
                                                          0);
}

// An output the runtime sizes only in the run is checked after a change of length: its
// descriptor at the last run's count for an input at another is refused.
TEST(AdapterTFLite, ARunSizedOutputIsCheckedAfterAChangeOfLength) {
    anira_test::expect_a_run_sized_output_is_checked_after_a_change_of_length(ANIRA_ENGINE_TFLITE);
}

// Off TFLite's boundary, a call at another extent than the template's is copied through the
// executor's block at the call's bytes, after the resize: every call doubles its input, each side
// copied once.
TEST(AdapterTFLite, AnOffBoundaryCallAtAShorterExtentIsCopiedAtItsExtent) {
    expect_off_boundary_calls_copied_at_their_extent(ANIRA_ENGINE_TFLITE);
}

#endif  // USE_TFLITE

#ifdef USE_LITERT

// LiteRT lists the gain export's signature outputs in the file's order, [output_1 (the peak),
// output_0 (the stream)], and the adapter binds a slot without a name by the KEY order of the
// signature (the names sorted, as TensorFlow Lite's signature runner lists them), so the
// declared order puts the stream on output_0 and the peak on output_1, as it does on TFLite,
// and the gain runs at the export's rank 3; the names of the file's litert row bind the same.
TEST(AdapterLiteRt, TheGainBindsByPositionInTheSignaturesKeyOrder) {
    const std::shared_ptr<Rig> positional = builtin_rig(ANIRA_ENGINE_LITERT);
    ASSERT_NE(positional, nullptr);
    positional->prepare(tensorflow_gain_model(ANIRA_ENGINE_LITERT));
    EXPECT_EQ(positional->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    EXPECT_EQ(positional->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    expect_gain_of_one_half(*positional);
    expect_gain_of_one_half(*positional);

    Model named = tensorflow_gain_model(ANIRA_ENGINE_LITERT);
    named.m_outputs[0].m_export_name = "output_0";
    named.m_outputs[1].m_export_name = "output_1";
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_LITERT);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(named);
    EXPECT_EQ(adapter->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_NAME, ANIRA_BINDING_NAME}));
    expect_gain_of_one_half(*adapter);
    expect_gain_of_one_half(*adapter);
}

// The provider of the record on LiteRT: an accelerator by its hardware's name beside CUSTOM
// ("gpu", "npu"), never a provider of the enum; a name whose hardware no registered
// accelerator supports here is refused at load naming the registered ones (the environment's
// automatic registration loads the accelerator libraries it finds; a LiteRT library that does
// not export its accelerator query, the Windows DLL, knows the CPU alone and says so).
TEST(AdapterLiteRt, AnAcceleratorIsNamedByItsHardware) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_LITERT);
    ASSERT_NE(adapter, nullptr);
    const Loaded& loaded = adapter->loaded();
    EXPECT_TRUE(loaded.serves(ANIRA_PROVIDER_CPU, ""));
    EXPECT_TRUE(loaded.serves(ANIRA_PROVIDER_CUSTOM, "gpu"));
    EXPECT_TRUE(loaded.serves(ANIRA_PROVIDER_CUSTOM, "npu"));
    EXPECT_FALSE(loaded.serves(ANIRA_PROVIDER_CUSTOM, "tpu"));
    EXPECT_FALSE(loaded.serves(ANIRA_PROVIDER_CUDA, ""));
    EXPECT_FALSE(loaded.serves(ANIRA_PROVIDER_XNNPACK, ""));
    EXPECT_NE(loaded.provider_reason().find("'gpu'"), std::string::npos)
        << loaded.provider_reason();

    Model enum_provider = tensorflow_gain_model(ANIRA_ENGINE_LITERT);
    enum_provider.m_provider = ANIRA_PROVIDER_CUDA;
    const anira::StatusError refused = status_error_of(
        [&enum_provider] { builtin_rig(ANIRA_ENGINE_LITERT)->prepare(enum_provider); });
    EXPECT_EQ(refused.status(), ANIRA_ERROR_NOT_SUPPORTED);
    EXPECT_NE(std::string(refused.what()).find("engine 'litert' does not serve provider 'cuda'"),
              std::string::npos)
        << refused.what();

    const std::vector<anira::engine::ProviderInfo> listed = anira::engine::litert_providers();
    const bool has_gpu = std::ranges::any_of(listed, [](const anira::engine::ProviderInfo& p) {
        return p.m_provider_id == "gpu";
    });
    if (!has_gpu) {
        Model gpu = tensorflow_gain_model(ANIRA_ENGINE_LITERT);
        gpu.m_outputs[0].m_export_name = "output_0";
        gpu.m_outputs[1].m_export_name = "output_1";
        gpu.m_provider = ANIRA_PROVIDER_CUSTOM;
        gpu.m_provider_id = "gpu";
        const anira::StatusError no_gpu =
            status_error_of([&gpu] { builtin_rig(ANIRA_ENGINE_LITERT)->prepare(gpu); });
        EXPECT_EQ(no_gpu.status(), ANIRA_ERROR_NOT_SUPPORTED);
        const std::string message = no_gpu.what();
        EXPECT_NE(message.find("no registered accelerator supports 'gpu'"), std::string::npos)
            << message;
        // The refusal lists what the runtime registered: the CPU accelerator where the package
        // carries one, then the accelerators the provider list names. A package without any
        // registered accelerator (Windows arm64's static one, which runs on LiteRT's built-in
        // kernels) lists none.
        std::string others;
        for (const anira::engine::ProviderInfo& provider : listed) {
            if (!others.empty()) { others += ", "; }
            others += provider.m_provider_id;
        }
        const std::string with_cpu = others.empty() ? "cpu" : "cpu, " + others;
        const std::string without_cpu = others.empty() ? "none" : others;
        EXPECT_TRUE(message.find("support: " + with_cpu) != std::string::npos ||
                    message.find("support: " + without_cpu) != std::string::npos)
            << message;
    }
}

// The accumulator on LiteRT: the same file order on the output side, bound by position in the
// key order (the closed form holds, as on TFLite) and by the keys of the file's litert row.
TEST(AdapterLiteRt, TheAccumulatorBindsByPositionInTheSignaturesKeyOrder) {
    const std::shared_ptr<Rig> positional = builtin_rig(ANIRA_ENGINE_LITERT);
    positional->prepare(tensorflow_accumulator_model(ANIRA_ENGINE_LITERT));
    EXPECT_EQ(positional->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    expect_accumulator_closed_form(*positional);

    Model named = tensorflow_accumulator_model(ANIRA_ENGINE_LITERT);
    named.m_outputs[0].m_export_name = "output_0";
    named.m_outputs[1].m_export_name = "output_1";
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_LITERT);
    adapter->prepare(named);
    EXPECT_EQ(adapter->bindings().m_inputs,
              (std::vector<anira_binding>{ANIRA_BINDING_POSITION, ANIRA_BINDING_POSITION}));
    EXPECT_EQ(adapter->bindings().m_outputs,
              (std::vector<anira_binding>{ANIRA_BINDING_NAME, ANIRA_BINDING_NAME}));
    expect_accumulator_closed_form(*adapter);

    // A record naming a key the signature lacks: CONFIG listing the keys in the key order.
    named.m_outputs[1].m_export_name = "ghost";
    const anira::StatusError missing =
        status_error_of([&named] { builtin_rig(ANIRA_ENGINE_LITERT)->prepare(named); });
    EXPECT_EQ(missing.status(), ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string(missing.what()).find("'output_0', 'output_1'"), std::string::npos)
        << missing.what();
}

// On the CPU path LiteRT binds a slot's memory in place where it starts on LiteRT's 64-byte
// boundary (as every chunk's buffer does: buffer_alignment), over a tensor buffer it keeps for
// that memory's next call, and copies through the slot's managed buffer where it does not.
TEST(AdapterLiteRt, AnAlignedSlotIsBoundInPlaceAndAnotherCopied) {
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_LITERT);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(tensorflow_gain_model(ANIRA_ENGINE_LITERT));
    expect_bound_on_the_boundary(*adapter);
}

// A session with an executor of its own beside the gain export's two shared slots runs on that
// executor (a compiled model of its own), never on a slot's, and a claimed call still runs on
// its slot (anira_test::expect_own_executor_beside_shared_slots).
TEST(AdapterLiteRt, AnOwnExecutorRunsBesideTheSharedSlots) {
    anira_test::expect_own_executor_beside_shared_slots(ANIRA_ENGINE_LITERT,
                                                        tensorflow_gain_model(ANIRA_ENGINE_LITERT));
}

// Per-call extents (#324): a record whose Time axis varies runs every call at the extents its
// descriptors carry (a tensor buffer typed at the call's extents over each memory), both sides
// bound in place (no copy either way); a call outside the range is refused.
TEST(AdapterLiteRt, EachCallRunsAtItsOwnTimeExtentInPlace) {
    anira_test::expect_each_call_runs_at_its_time_extent(ANIRA_ENGINE_LITERT, "tflite", 0);
}

// A record whose Time axis does not vary (every record a Hard prepare makes today) refuses a call
// below the template.
TEST(AdapterLiteRt, AFixedRecordRefusesAShorterCall) {
    anira_test::expect_a_fixed_record_refuses_a_shorter_call(ANIRA_ENGINE_LITERT, "tflite");
}

// A call whose output descriptor is at another legal extent than its input's fails
// (ANIRA_ERROR_ENGINE) and writes nothing past the output's memory.
TEST(AdapterLiteRt, AnOutputAtAnotherExtentThanItsInputIsRefused) {
    anira_test::expect_an_output_at_another_extent_is_refused(ANIRA_ENGINE_LITERT, "tflite");
}

// A template without a bound on its Time axis (an unbounded window's), on either side, is
// refused at load, naming the engine (every built-in adapter runs a call at or below its
// template).
TEST(AdapterLiteRt, AnUnboundedTemplateIsRefusedAtLoad) {
    anira_test::expect_an_unbounded_template_is_refused_at_load(ANIRA_ENGINE_LITERT,
                                                                "tflite",
                                                                "litert");
}

// A record whose Time axis varies over an export whose Time axis is fixed fails at load: the
// warm-up at the smallest extents is a call the export cannot run.
TEST(AdapterLiteRt, AStaticExportRefusesAVaryingRecordAtLoad) {
    anira_test::expect_a_static_export_refuses_a_varying_record_at_load(
        ANIRA_ENGINE_LITERT,
        "tflite",
        "litert: LiteRtCompiledModelResizeInputTensor");
}

// An output whose extent the model decides (D4) is refused at load, naming the engine.
TEST(AdapterLiteRt, ADataDependentOutputIsRefusedAtLoad) {
    anira_test::expect_a_data_dependent_output_is_refused_at_load(ANIRA_ENGINE_LITERT,
                                                                  "tflite",
                                                                  "litert");
}

// A stateful export (state in resource variables) keeps its state across a change of length:
// the plan made again for the new length leaves it alone.
TEST(AdapterLiteRt, AStatefulExportKeepsItsStateAcrossAChangeOfLength) {
    anira_test::expect_a_stateful_export_keeps_its_state_across_a_change_of_length(
        ANIRA_ENGINE_LITERT);
}

// An output the runtime sizes only in the run: its plan row and its copies, under a record
// whose calls vary and under a fixed one.
TEST(AdapterLiteRt, ARunSizedOutputsRowSaysHowItIsBound) {
    anira_test::expect_a_run_sized_outputs_row_and_copies(ANIRA_ENGINE_LITERT, ANIRA_EDGE_COPY, 1);
}

// An output the runtime sizes only in the run is checked after a change of length: its
// descriptor at the last run's count for an input at another is refused.
TEST(AdapterLiteRt, ARunSizedOutputIsCheckedAfterAChangeOfLength) {
    anira_test::expect_a_run_sized_output_is_checked_after_a_change_of_length(ANIRA_ENGINE_LITERT);
}

// After a call refused for one of its descriptors (here the gain's dtype) at another input
// extent than the last, the same call with its descriptors right runs: no output count left
// behind the plan refuses it (every slot's memory is taken before the plan, and a plan made
// again is read before the next call's check).
TEST(AdapterLiteRt, TheCallAfterOneRefusedForADescriptorRuns) {
    Model model = tensorflow_gain_model(ANIRA_ENGINE_LITERT);
    for (anira::engine::TensorInfo* tensor : {&model.m_inputs[0], &model.m_outputs[0]}) {
        tensor->m_time = anira::engine::TensorInfo::TimeAxis{.m_index = 2, .m_min = 64};
    }
    const anira_test::OwnExecutorSession session(model);
    ASSERT_NE(session.own(), nullptr);
    const auto call = [&session](int64_t extent, anira_dtype gain_dtype) {
        anira_test::AlignedFloats audio(static_cast<size_t>(extent));
        anira_test::AlignedFloats audio_out(static_cast<size_t>(extent));
        anira_test::AlignedFloats gain(1);
        anira_test::AlignedFloats gain_out(1);
        for (size_t n = 0; n < audio.size(); ++n) { audio[n] = 0.5F; }
        gain[0] = 2.F;
        const std::array<int64_t, 3> audio_dims{1, 1, extent};
        const std::array<int64_t, 3> gain_dims{1, 1, 1};
        const std::array<int64_t, 1> gain_out_dims{1};
        std::vector<anira_tensor> inputs(2);
        std::vector<anira_tensor> outputs(2);
        anira_tensor_init_host(&inputs[0], audio.data(), ANIRA_DTYPE_F32, 3, audio_dims.data());
        anira_tensor_init_host(&inputs[1], gain.data(), gain_dtype, 3, gain_dims.data());
        anira_tensor_init_host(&outputs[0],
                               audio_out.data(),
                               ANIRA_DTYPE_F32,
                               3,
                               audio_dims.data());
        anira_tensor_init_host(&outputs[1],
                               gain_out.data(),
                               ANIRA_DTYPE_F32,
                               1,
                               gain_out_dims.data());
        const anira_status status = session.run(inputs, outputs);
        bool scaled = true;
        for (size_t n = 0; n < audio_out.size(); ++n) { scaled = scaled && audio_out[n] == 1.F; }
        return std::pair{status, scaled};
    };
    EXPECT_EQ(call(static_cast<int64_t>(k_block), ANIRA_DTYPE_F32), std::pair(ANIRA_OK, true));
    EXPECT_EQ(call(64, ANIRA_DTYPE_F64).first, ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(call(64, ANIRA_DTYPE_F32), std::pair(ANIRA_OK, true));
}

// LiteRT writes the output its plan makes into the buffer it is handed, whatever that buffer's
// size: a record whose output template is shorter than what the model makes at the template's
// inputs (here half the double variant's) is refused at load (ANIRA_ERROR_CONFIG, naming the slot
// and both counts), before any buffer of the template's is run over.
TEST(AdapterLiteRt, AnOutputTemplateTheModelDoesNotMakeIsRefusedAtLoad) {
    Model model = anira_test::variant_gain_double_record(ANIRA_ENGINE_LITERT,
                                                         "tflite",
                                                         anira_test::k_call_max,
                                                         anira_test::k_call_max);
    model.m_outputs[0].m_dims[2] = anira_test::k_call_max / 2;
    model.m_outputs[0].m_num_elements = static_cast<size_t>(anira_test::k_call_max / 2);
    try {
        const anira_test::OwnExecutorSession session(model);
        FAIL() << "the record loaded";
    } catch (const anira::StatusError& error) {
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        const std::string message = error.what();
        EXPECT_NE(message.find("litert: output slot 0"), std::string::npos) << message;
        EXPECT_NE(message.find("makes 4096 elements there at the template's inputs, more than "
                               "the record's 2048"),
                  std::string::npos)
            << message;
    }
}

// Off LiteRT's boundary, a call at another extent than the template's goes through a managed
// buffer of its own extent (never the template's, whose layout would run the template's extent):
// every call doubles its input, each side copied once.
TEST(AdapterLiteRt, AnOffBoundaryCallAtAShorterExtentRunsThroughABufferOfItsExtent) {
    expect_off_boundary_calls_copied_at_their_extent(ANIRA_ENGINE_LITERT);
}

// On a GPU accelerator, where the runtime registers one (a LiteRT -gpu package: the WebGPU
// accelerator over Dawn; on a machine without a GPU, Mesa's software Vulkan, lavapipe), the slots
// are bound in place exactly as on the CPU path: the accelerator takes host-memory buffers though
// its requirements list only its own buffer type (probe P2g), reads the kept buffers' memory at
// every run with no lock, and leaves the results in it when the run returns. It uploads the slots
// itself: over a record whose device memory is unified (lavapipe's, as the handler's context
// would give it), the report says ANIRA_EDGE_UNIFIED_TRANSFER moved by the engine, with the
// reason naming the memory, and anira counts no copy. The
// executor's creation warm-up runs over the managed buffers first, then the runs go in place, off
// the boundary (the managed buffers again) and in place once more: a compiled model refuses a run
// over another buffer type than its first run's (P2g), so every buffer the adapter hands it is of
// LiteRT's host-memory type, and this order runs through. Skipped where no GPU accelerator is
// registered (the pinned CPU package, the CI legs).
TEST(AdapterLiteRt, AnAcceleratorBindsTheSlotsInPlace) {
    const std::vector<anira::engine::ProviderInfo> listed = anira::engine::litert_providers();
    if (!std::ranges::any_of(listed, [](const anira::engine::ProviderInfo& p) {
            return p.m_provider_id == "gpu";
        })) {
        GTEST_SKIP() << "no GPU accelerator is registered here";
    }
    Model gpu = tensorflow_gain_model(ANIRA_ENGINE_LITERT);
    gpu.m_outputs[0].m_export_name = "output_0";
    gpu.m_outputs[1].m_export_name = "output_1";
    gpu.m_provider = ANIRA_PROVIDER_CUSTOM;
    gpu.m_provider_id = "gpu";
    gpu.m_device_memory = anira::engine::DeviceMemory{
        .m_kind = ANIRA_MEMORY_UNIFIED,
        .m_why =
            "Vulkan device 0 'llvmpipe': type CPU; memory type 0 is device-local and "
            "host-visible"};
    const std::shared_ptr<Rig> adapter = builtin_rig(ANIRA_ENGINE_LITERT);
    ASSERT_NE(adapter, nullptr);
    adapter->prepare(gpu);  // the creation warm-up: a run over the managed host buffers
    // The accelerator computes the float32 export in float16 (its default precision): two
    // roundings of 2^-11 each.
    expect_bound_on_the_boundary(*adapter,
                                 ANIRA_EDGE_UNIFIED_TRANSFER,
                                 ANIRA_MOVER_ENGINE,
                                 1.F / 512.F);
    const char* reason = adapter->loaded().slot_edge(true, 0).m_reason;
    ASSERT_NE(reason, nullptr);
    EXPECT_NE(std::string_view(reason).find("computes in the host's memory (Vulkan device 0 "
                                            "'llvmpipe'"),
              std::string_view::npos)
        << reason;
}

#endif  // USE_LITERT

// The warm-up's scratch is sized with every product checked: a template whose bytes pass the
// address space is refused (StatusError ANIRA_ERROR_CONFIG), never a scratch smaller than the
// descriptor over it (#341).
TEST(Adapter, AWarmUpScratchPastTheAddressSpaceIsRefused) {
    anira::engine::TensorInfo record;
    record.m_dims = {int64_t{1} << 62};
    record.m_dtype = ANIRA_DTYPE_F32;
    std::vector<std::byte> bytes;
    anira_tensor tensor{};
    try {
        anira::engine::warm_up_scratch(record, false, bytes, tensor);
        ADD_FAILURE() << "a scratch past the address space was described";
    } catch (const anira::StatusError& error) {
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_TRUE(bytes.empty());
    }
    record.m_dims = {2, 3};
    anira::engine::warm_up_scratch(record, false, bytes, tensor);
    EXPECT_EQ(bytes.size(), size_t{2} * 3 * 4);
    EXPECT_EQ(tensor.shape[1], 3);
}
