// The deadlines of Async jobs (#354; D15, D17): a job's deadline is the submit's absolute one,
// else the submit time plus the contract's relative one, else none. Within a REALTIME priority it
// orders the job on the run list, earliest first; under NORMAL it orders nothing. In both classes
// it judges the job: under ANIRA_LATE_FINISH every window runs and the job's end makes it DONE or
// LATE; under ANIRA_LATE_DROP the first chunk boundary past it (a window's start) cancels the job,
// ANIRA_TICKET_CANCELLED with ANIRA_ERROR_DEADLINE, the windows before it written, and a job whose
// last window ends past it is LATE (no boundary is left).
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "handler_support.h"

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;
using anira_test::Context;
using anira_test::custom_candidates;
using anira_test::custom_model;
using anira_test::GateEngine;
using anira_test::Handler;

// ---- the models ------------------------------------------------------------------------------

/// The one-inference model: a Buffer input "in" and a Buffer output "out", both [1, T], whose Time
/// extent the job sets within [1, 4096]; the identity over the pass-through.
ModelConfig buffer_model() {
    ModelConfig model = custom_model(1);
    TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    in.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC).window(1, 4096, 0);
    TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    out.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    model.input(in);
    model.output(out);
    return model;
}

constexpr int64_t k_hop = 64;

/// A Streamed tensor [1, T] of a fixed window of k_hop without an overlap.
TensorSpec stream_tensor(const char* name) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, k_hop).window(k_hop, k_hop, 0);
    return spec;
}

/// The windowed model: a Streamed input and a Streamed output of the hop following it 1:1, over
/// `instances` instances; the identity over the pass-through, so that a job's destination holds
/// its input where a window ran.
ModelConfig stream_model(uint32_t instances = 1) {
    ModelConfig model = custom_model(instances);
    model.input(stream_tensor("in"));
    TensorSpec out = stream_tensor("out");
    out.time_ratio(1, 1);
    model.output(out);
    return model;
}

/// The stateful windowed model: stream_model()'s tensors and a State input and output of one
/// float (the state's source the output), so that its windows run one at a time, held by their
/// pick (CountingGate's body).
ModelConfig stateful_model() {
    ModelConfig model = custom_model(1);
    model.input(stream_tensor("in"));
    TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 1);
    EXPECT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    model.input(state_in);
    TensorSpec out = stream_tensor("out");
    out.time_ratio(1, 1);
    model.output(out);
    TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 1);
    model.output(state_out);
    return model;
}

/// An Async contract with the late policy, the relative deadline (none by default), the class
/// (REALTIME at priority 50, or NORMAL at nice 0) and `parallel` inferences.
ContractHandle contract_of(anira_late_policy on_late,
                           std::optional<std::chrono::nanoseconds> deadline = std::nullopt,
                           anira_scheduling policy = ANIRA_SCHEDULING_REALTIME,
                           uint32_t parallel = 1) {
    anira::Async async;
    async.deadline = deadline;
    async.on_late = on_late;
    async.parallel = parallel;
    async.scheduling = policy == ANIRA_SCHEDULING_REALTIME
                           ? anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50}
                           : anira::Scheduling{.policy = ANIRA_SCHEDULING_NORMAL, .value = 0};
    return ContractHandle(async);
}

// ---- the engine ------------------------------------------------------------------------------

/// The pass-through that holds some of its calls: the call of index m_hold (counted from 0 over
/// every call of the engine; -1 holds none), or with m_hold_later every call from it on, waits
/// inside the engine until m_release, or until release_one() let it go (the held calls in the
/// order they were held); every other call passes. A call then fails as GateEngine's
/// m_fail_next says, or runs (GateEngine::process's body, behind this gate instead of m_open).
/// Each call takes a stamp of a clock every engine shares (the order across handlers).
class HoldingGate : public GateEngine {
public:
    HoldingGate() { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }
    ~HoldingGate() override { m_release.store(true); }
    HoldingGate(const HoldingGate&) = delete;
    HoldingGate& operator=(const HoldingGate&) = delete;
    HoldingGate(HoldingGate&&) = delete;
    HoldingGate& operator=(HoldingGate&&) = delete;

    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        const int index = m_entered.fetch_add(1);
        if (index >= 0 && static_cast<size_t>(index) < m_stamps.size()) {
            m_stamps.at(static_cast<size_t>(index)).store(s_clock.fetch_add(1));
        }
        const int hold = m_hold.load();
        if (hold >= 0 && (index == hold || (m_hold_later.load() && index > hold))) {
            const int order = m_held.fetch_add(1);
            while (!m_release.load() && m_let_go.load() <= order) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        anira_status status = failure();
        if (status == ANIRA_OK) { status = run(ctx); }
        m_calls.fetch_add(1);
        return status;
    }

    /// Waits until `count` calls are held inside the engine (10 s at most).
    bool wait_held(int count = 1) const { return wait_until(m_held, count); }

    /// Waits until `count` calls have run to their end (10 s at most).
    bool wait_calls(int count) const { return wait_until(m_calls, count); }

    /// Holds the call of index `index`, and with `later` every call after it, from now on (a new
    /// hold: the earlier one released).
    void hold(int index, bool later = false) {
        m_held.store(0);
        m_let_go.store(0);
        m_release.store(false);
        m_hold_later.store(later);
        m_hold.store(index);
    }

    /// Lets the held call that was held first, of those still held, go on.
    void release_one() { m_let_go.fetch_add(1); }

    std::atomic<int> m_hold{-1};
    std::atomic<bool> m_hold_later{false};
    std::atomic<int> m_held{0};
    std::atomic<int> m_let_go{0};  ///< the held calls let go one at a time (release_one())
    std::atomic<bool> m_release{false};
    std::atomic<int> m_entered{0};
    std::array<std::atomic<uint32_t>, 16> m_stamps{};
    inline static std::atomic<uint32_t> s_clock{1};

private:
    /// Waits until `counter` reaches `count` (10 s at most); whether it did.
    static bool wait_until(const std::atomic<int>& counter, int count) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (counter.load() < count) {
            if (std::chrono::steady_clock::now() >= until) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    }
};

/// HoldingGate over stateful_model(): element j of output 0 is input 0's plus the state, which
/// every inference counts up by one, so window k of a NEW job adds k.
class CountingGate : public HoldingGate {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* state_in = anira_tensor_data_f32(&ctx.inputs[1]);
        float* y = anira_tensor_data_f32(&ctx.outputs[0]);
        float* state_out = anira_tensor_data_f32(&ctx.outputs[1]);
        if (x == nullptr || state_in == nullptr || y == nullptr || state_out == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        for (size_t j = 0; j < anira_test::elements_of(ctx.outputs[0]); ++j) {
            y[j] = x[j] + state_in[0];
        }
        state_out[0] = state_in[0] + 1.0F;
        return ANIRA_OK;
    }
};

/// The engine (declared first, so the handler goes first) and a handler of `model` over it,
/// prepared under `contract`.
template <class Engine>
struct RigOf {
    RigOf(const Context& context, const ModelConfig& model, const ContractHandle& contract)
        : m_handler(context, model, m_candidates, {}, m_engine.engine()) {
        m_status = m_handler.prepare(contract);
    }
    // The held calls go on before the handler's destroy waits for the running jobs.
    ~RigOf() { m_engine.m_release.store(true); }
    RigOf(const RigOf&) = delete;
    RigOf& operator=(const RigOf&) = delete;
    RigOf(RigOf&&) = delete;
    RigOf& operator=(RigOf&&) = delete;

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    Engine m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

using Rig = RigOf<HoldingGate>;

// ---- the memory of a job ---------------------------------------------------------------------

/// Floats on a 64-byte boundary (the plans' buffer alignment), each `value`.
class AlignedFloats {
public:
    explicit AlignedFloats(size_t count, float value = 0.0F)
        : m_count(count)
        , m_data(static_cast<float*>(::operator new(count * sizeof(float), std::align_val_t{64}))) {
        std::fill(m_data, m_data + count, value);
    }
    ~AlignedFloats() { ::operator delete(m_data, std::align_val_t{64}); }
    AlignedFloats(const AlignedFloats&) = delete;
    AlignedFloats& operator=(const AlignedFloats&) = delete;
    AlignedFloats(AlignedFloats&&) = delete;
    AlignedFloats& operator=(AlignedFloats&&) = delete;

    float* data() noexcept { return m_data; }
    float& operator[](size_t i) noexcept { return m_data[i]; }
    size_t size() const noexcept { return m_count; }

    /// A packed host tensor [1, size()] over the floats.
    anira_tensor row() noexcept {
        anira_tensor tensor{};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(m_count)};
        anira_tensor_init_host(&tensor, m_data, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    }

private:
    size_t m_count;
    float* m_data;
};

/// Input values: distinct, none of them 0 or -1.
void fill_input(AlignedFloats& in) {
    for (size_t i = 0; i < in.size(); ++i) { in[i] = static_cast<float>(i + 1) / 1024.0F; }
}

/// The wake of the tests' jobs: the status its job ended with and the thread it ran on.
struct EndWake {
    std::atomic<int> m_calls{0};
    std::atomic<anira_ticket_status> m_status{ANIRA_TICKET_PENDING};
    std::atomic<std::thread::id> m_thread{};
};

// The type promises nonblocking (anira_job_end_fn); std::this_thread::get_id() carries no such
// promise, so the compile-time analysis is silenced for the recorder alone.
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfunction-effects"
#endif
void ANIRA_CALL record_end(anira_handler* /*handler*/,
                           anira_ticket /*ticket*/,
                           anira_ticket_status status,
                           void* user_data) ANIRA_NONBLOCKING {
    auto& wake = *static_cast<EndWake*>(user_data);
    wake.m_status.store(status);
    wake.m_thread.store(std::this_thread::get_id());
    wake.m_calls.fetch_add(1);  // last: a test that reads the count reads the record behind it
}
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic pop
#endif

/// Job options: the wake into `wake`, and, for a Streamed job, no head trim and no tail flush
/// (the raw stream: exactly its extent's windows).
class Options {
public:
    explicit Options(EndWake& wake, bool streamed = false) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_on_end(m_options, record_end, &wake), ANIRA_OK);
        if (streamed) {
            const int64_t trim = 0;
            EXPECT_EQ(anira_job_options_set_head_trim(m_options, 1, &trim), ANIRA_OK);
            EXPECT_EQ(anira_job_options_set_tail_flush(m_options, 0U), ANIRA_OK);
        }
    }
    ~Options() { anira_job_options_destroy(m_options); }
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
    Options(Options&&) = delete;
    Options& operator=(Options&&) = delete;

    const anira_job_options* get() const noexcept { return m_options; }

private:
    anira_job_options* m_options = nullptr;
};

/// Submits one job of an input and an output tensor; the ticket (ANIRA_TICKET_INVALID on a
/// refusal, which fails the test).
anira_ticket submit(anira_handler* handler,
                    const anira_tensor& in,
                    const anira_tensor& out,
                    double deadline_ms,
                    const anira_job_options* options = nullptr) {
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(
        anira_handler_submit(handler, &in, 1, &out, 1, options, deadline_ms, nullptr, &ticket),
        ANIRA_OK);
    return ticket;
}

anira_ticket_status wait_ended(const anira_handler* handler, anira_ticket ticket) {
    return anira_handler_ticket_wait(handler, ticket, 10000.0);
}

anira_ticket_info info_of(const anira_handler* handler, anira_ticket ticket) {
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    EXPECT_EQ(anira_handler_ticket_info(handler, ticket, &info), ANIRA_OK);
    return info;
}

anira_job_counts counts_of(const anira_handler* handler) {
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(handler, &counts), ANIRA_OK);
    return counts;
}

anira_error error_of(const anira_handler* handler, anira_ticket ticket) {
    anira_error error = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_ticket_error(handler, ticket, &error), ANIRA_OK);
    return error;
}

/// Sleeps until anira's clock is past `deadline_ms`.
void sleep_past(double deadline_ms) {
    while (anira_now_ms() <= deadline_ms + 1.0) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

/// Waits until a wake ran (10 s at most).
bool wait_woken(const EndWake& wake) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (wake.m_calls.load() == 0) {
        if (std::chrono::steady_clock::now() >= until) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

/// The classes a deadline judges a job in: REALTIME (the realtime threads) and NORMAL (the normal
/// threads), one thread each.
constexpr std::array<anira_scheduling, 2> k_classes{ANIRA_SCHEDULING_REALTIME,
                                                    ANIRA_SCHEDULING_NORMAL};

const Context::Groups k_one_each{.m_realtime = 1, .m_normal = 1};

}  // namespace

// ============================================================================================
// The order
// ============================================================================================

// Two handlers of one REALTIME priority, their jobs held behind a third handler's job on the one
// realtime thread: the job due first starts first, whatever the submit order. A job's deadline is
// the submit time plus its contract's relative deadline (the first round: the handler of the
// shorter one submits second and starts first), unless the submit names an absolute one (the
// second round: the other handler's job, due before the first handler's by the submit's own).
TEST(AbiJobDeadlines, TwoHandlersJobsOfOnePriorityStartInDeadlineOrder) {
    const Context context(1);
    Rig blocker(context, buffer_model(), contract_of(ANIRA_LATE_FINISH));
    Rig soon(context, buffer_model(), contract_of(ANIRA_LATE_FINISH, std::chrono::seconds(10)));
    Rig later(context, buffer_model(), contract_of(ANIRA_LATE_FINISH, std::chrono::seconds(20)));
    for (const Rig* rig : {&blocker, &soon, &later}) {
        ASSERT_EQ(rig->m_status, ANIRA_OK) << rig->m_handler.m_err.message;
    }
    AlignedFloats in(16);
    fill_input(in);
    std::array<AlignedFloats, 5> outs{AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16)};

    // Round 1: the contracts' relative deadlines.
    blocker.m_engine.hold(0);
    const anira_ticket held = submit(blocker.get(), in.row(), outs[0].row(), -1.0);
    ASSERT_TRUE(blocker.m_engine.wait_held()) << "the one realtime thread is busy";
    const anira_ticket first_later = submit(later.get(), in.row(), outs[1].row(), -1.0);
    const anira_ticket first_soon = submit(soon.get(), in.row(), outs[2].row(), -1.0);
    const anira_ticket_info later_info = info_of(later.get(), first_later);
    const anira_ticket_info soon_info = info_of(soon.get(), first_soon);
    EXPECT_DOUBLE_EQ(later_info.deadline_ms, later_info.submit_ms + 20000.0);
    EXPECT_DOUBLE_EQ(soon_info.deadline_ms, soon_info.submit_ms + 10000.0);
    blocker.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(blocker.get(), held), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(later.get(), first_later), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(soon.get(), first_soon), ANIRA_TICKET_DONE);
    EXPECT_LT(soon.m_engine.m_stamps.at(0).load(), later.m_engine.m_stamps.at(0).load())
        << "the job due first (submitted second) started first";

    // Round 2: the submit's absolute deadline over the contract's relative one.
    blocker.m_engine.hold(1);
    const anira_ticket held_again = submit(blocker.get(), in.row(), outs[0].row(), -1.0);
    ASSERT_TRUE(blocker.m_engine.wait_held());
    const anira_ticket second_soon = submit(soon.get(), in.row(), outs[3].row(), -1.0);
    const double absolute = anira_now_ms() + 10.0;
    const anira_ticket second_later = submit(later.get(), in.row(), outs[4].row(), absolute);
    EXPECT_DOUBLE_EQ(info_of(later.get(), second_later).deadline_ms, absolute);
    blocker.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(blocker.get(), held_again), ANIRA_TICKET_DONE);
    // FINISH: the job of the absolute deadline may end past it (LATE), the other ends DONE.
    const anira_ticket_status second_later_status = wait_ended(later.get(), second_later);
    EXPECT_TRUE(second_later_status == ANIRA_TICKET_DONE ||
                second_later_status == ANIRA_TICKET_LATE)
        << second_later_status;
    ASSERT_EQ(wait_ended(soon.get(), second_soon), ANIRA_TICKET_DONE);
    EXPECT_LT(later.m_engine.m_stamps.at(1).load(), soon.m_engine.m_stamps.at(1).load())
        << "the submit's absolute deadline (due first) started first";
    for (size_t i = 1; i < outs.size(); ++i) {
        EXPECT_EQ(std::memcmp(outs[i].data(), in.data(), in.size() * sizeof(float)), 0) << i;
    }
}

// ============================================================================================
// ANIRA_LATE_FINISH
// ============================================================================================

// Under FINISH a job past its deadline runs to its end, its outputs written, and ends LATE: counted
// late, woken with LATE on the inference thread that ended it, its error none; a job that ends
// within its deadline ends DONE. NORMAL judges the job as REALTIME does.
TEST(AbiJobDeadlines, UnderFinishAJobPastItsDeadlineIsLateAndCounted) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        Rig rig(context, buffer_model(), contract_of(ANIRA_LATE_FINISH, std::nullopt, policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        AlignedFloats in(32);
        fill_input(in);
        AlignedFloats late_out(32, -1.0F);
        AlignedFloats on_time_out(32, -1.0F);
        EndWake wake;
        const Options options(wake);

        rig.m_engine.hold(0);
        const double deadline = anira_now_ms() + 20.0;
        const anira_ticket late =
            submit(rig.get(), in.row(), late_out.row(), deadline, options.get());
        ASSERT_TRUE(rig.m_engine.wait_held());
        sleep_past(deadline);
        rig.m_engine.m_release.store(true);
        ASSERT_EQ(wait_ended(rig.get(), late), ANIRA_TICKET_LATE);
        EXPECT_EQ(std::memcmp(late_out.data(), in.data(), in.size() * sizeof(float)), 0)
            << "a LATE job's outputs are written";
        const anira_ticket_info info = info_of(rig.get(), late);
        EXPECT_EQ(info.status, static_cast<uint32_t>(ANIRA_TICKET_LATE));
        EXPECT_DOUBLE_EQ(info.deadline_ms, deadline);
        EXPECT_GT(info.end_ms, info.deadline_ms);
        EXPECT_EQ(info.chunks_done, 1U);
        const anira_error error = error_of(rig.get(), late);
        EXPECT_EQ(error.status, ANIRA_OK);
        EXPECT_STREQ(error.message, "");
        ASSERT_TRUE(wait_woken(wake));
        EXPECT_EQ(wake.m_status.load(), ANIRA_TICKET_LATE);
        EXPECT_NE(wake.m_thread.load(), std::this_thread::get_id())
            << "the wake runs on the inference thread that ended the job";

        const anira_ticket on_time =
            submit(rig.get(), in.row(), on_time_out.row(), anira_now_ms() + 60000.0);
        ASSERT_EQ(wait_ended(rig.get(), on_time), ANIRA_TICKET_DONE);
        EXPECT_LE(info_of(rig.get(), on_time).end_ms, info_of(rig.get(), on_time).deadline_ms);

        const anira_job_counts counts = counts_of(rig.get());
        EXPECT_EQ(counts.late, 1U);
        EXPECT_EQ(counts.done, 1U);
        EXPECT_EQ(counts.cancelled, 0U);
        EXPECT_EQ(counts.pending, 0U);
        anira_handler_ticket_close(rig.get(), late);
        anira_handler_ticket_close(rig.get(), on_time);
    }
}

// ============================================================================================
// ANIRA_LATE_DROP
// ============================================================================================

// Under DROP a job of n windows whose deadline passes while its window k - 1 runs (k = 2 of n = 5,
// one window at a time) is cancelled at the next boundary: the k windows before it wrote their part
// of the destination, the rest end without an inference, and the ticket ends CANCELLED with
// ANIRA_ERROR_DEADLINE and the numbers; the wake runs on the inference thread that ended the job.
// Both classes.
TEST(AbiJobDeadlines, UnderDropAJobCancelledAfterKOfNWindowsWritesKWindows) {
    constexpr uint32_t k_windows = 5;
    constexpr uint32_t k_ran = 2;
    constexpr size_t k_length = static_cast<size_t>(k_hop) * k_windows;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        Rig rig(context, stream_model(), contract_of(ANIRA_LATE_DROP, std::nullopt, policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        AlignedFloats in(k_length);
        fill_input(in);
        AlignedFloats out(k_length, -1.0F);
        EndWake wake;
        const Options options(wake, /*streamed=*/true);

        // Window k - 1 is held inside the engine; it began before the deadline, the next window's
        // boundary comes past it.
        rig.m_engine.hold(static_cast<int>(k_ran) - 1);
        const double deadline = anira_now_ms() + 1500.0;
        const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
        ASSERT_TRUE(rig.m_engine.wait_held());
        ASSERT_LT(anira_now_ms(), deadline) << "window k - 1 began before the deadline";
        sleep_past(deadline);
        rig.m_engine.m_release.store(true);
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);

        const anira_ticket_info info = info_of(rig.get(), ticket);
        EXPECT_EQ(info.chunks, k_windows);
        EXPECT_EQ(info.chunks_done, k_ran);
        EXPECT_EQ(info.chunks_in_order, k_ran);
        EXPECT_EQ(rig.m_engine.m_calls.load(), static_cast<int>(k_ran))
            << "no window past the boundary ran";
        const size_t written = static_cast<size_t>(k_hop) * k_ran;
        for (size_t n = 0; n < written; ++n) {
            ASSERT_EQ(out[n], in[n]) << "the windows before the boundary wrote sample " << n;
        }
        for (size_t n = written; n < k_length; ++n) {
            ASSERT_EQ(out[n], -1.0F) << "a window past the boundary, sample " << n;
        }
        const anira_error error = error_of(rig.get(), ticket);
        EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
        const std::string message(error.message);
        EXPECT_NE(message.find("the job's deadline cannot be met"), std::string::npos) << message;
        EXPECT_NE(message.find("after 2 of its 5 windows ran"), std::string::npos) << message;
        // The numbers: the deadline as the submit gave it, to the microsecond, and how far past
        // it the boundary came: at least the millisecond sleep_past() waits beyond it.
        const auto deadline_us = std::llround(deadline * 1000.0);
        const std::string deadline_text = std::to_string(deadline_us / 1000) + "." +
                                          std::string(deadline_us % 1000 < 100 ? "0" : "") +
                                          std::string(deadline_us % 1000 < 10 ? "0" : "") +
                                          std::to_string(deadline_us % 1000) +
                                          " ms on anira_now_ms)";
        EXPECT_NE(message.find(deadline_text), std::string::npos)
            << message << " / " << deadline_text;
        const std::string boundary_word = "chunk boundary ";
        const size_t late_at = message.find(boundary_word);
        ASSERT_NE(late_at, std::string::npos) << message;
        const double late_ms = std::stod(message.substr(late_at + boundary_word.size()));
        EXPECT_GE(late_ms, 1.0) << message;
        EXPECT_LT(late_ms, 10000.0) << message;

        const anira_job_counts counts = counts_of(rig.get());
        EXPECT_EQ(counts.cancelled, 1U);
        EXPECT_EQ(counts.late, 0U);
        EXPECT_EQ(counts.done, 0U);
        ASSERT_TRUE(wait_woken(wake));
        EXPECT_EQ(wake.m_status.load(), ANIRA_TICKET_CANCELLED);
        EXPECT_NE(wake.m_thread.load(), std::this_thread::get_id())
            << "the wake runs on the inference thread that ended the job";
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// A job whose deadline passes while it waits for its start: its start is its first boundary. Under
// DROP it ends CANCELLED there without an inference (0 of its windows ran, no start time); under
// FINISH the same job runs and ends LATE.
TEST(AbiJobDeadlines, AJobPastItsDeadlineAtItsStartIsDroppedOrRunsLate) {
    for (const anira_late_policy on_late : {ANIRA_LATE_DROP, ANIRA_LATE_FINISH}) {
        SCOPED_TRACE(on_late);
        const Context context(1);
        Rig blocker(context, buffer_model(), contract_of(ANIRA_LATE_FINISH));
        const Rig rig(context, buffer_model(), contract_of(on_late));
        ASSERT_EQ(blocker.m_status, ANIRA_OK) << blocker.m_handler.m_err.message;
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        AlignedFloats in(16);
        fill_input(in);
        AlignedFloats held_out(16);
        AlignedFloats out(16, -1.0F);
        EndWake wake;
        const Options options(wake);

        blocker.m_engine.hold(0);
        const anira_ticket held = submit(blocker.get(), in.row(), held_out.row(), -1.0);
        ASSERT_TRUE(blocker.m_engine.wait_held()) << "the one realtime thread is busy";
        const double deadline = anira_now_ms() + 20.0;
        const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
        sleep_past(deadline);
        blocker.m_engine.m_release.store(true);
        ASSERT_EQ(wait_ended(blocker.get(), held), ANIRA_TICKET_DONE);
        if (on_late == ANIRA_LATE_DROP) {
            ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
            const anira_ticket_info ended = info_of(rig.get(), ticket);
            EXPECT_EQ(ended.chunks_done, 0U);
            EXPECT_LT(ended.start_ms, 0.0) << "no window started";
            EXPECT_EQ(rig.m_engine.m_calls.load(), 0);
            EXPECT_EQ(out[0], -1.0F);
            const anira_error error = error_of(rig.get(), ticket);
            EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
            EXPECT_NE(std::string(error.message).find("after 0 of its 1 windows ran"),
                      std::string::npos)
                << error.message;
            EXPECT_EQ(counts_of(rig.get()).cancelled, 1U);
        } else {
            ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_LATE);
            EXPECT_EQ(rig.m_engine.m_calls.load(), 1);
            EXPECT_EQ(std::memcmp(out.data(), in.data(), in.size() * sizeof(float)), 0);
            EXPECT_EQ(counts_of(rig.get()).late, 1U);
        }
        ASSERT_TRUE(wait_woken(wake));
        EXPECT_EQ(wake.m_status.load(),
                  on_late == ANIRA_LATE_DROP ? ANIRA_TICKET_CANCELLED : ANIRA_TICKET_LATE);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// Under DROP no boundary is left behind a job's last window: a job whose last (here only) window
// began within its deadline and ends past it completes, its outputs written, and ends LATE.
TEST(AbiJobDeadlines, UnderDropAJobWhoseLastWindowEndsPastItsDeadlineIsLate) {
    const Context context(1);
    Rig rig(context, buffer_model(), contract_of(ANIRA_LATE_DROP));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(16);
    fill_input(in);
    AlignedFloats out(16, -1.0F);
    rig.m_engine.hold(0);
    const double deadline = anira_now_ms() + 1500.0;
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline);
    ASSERT_TRUE(rig.m_engine.wait_held());
    ASSERT_LT(anira_now_ms(), deadline) << "the window began before the deadline";
    sleep_past(deadline);
    rig.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_LATE);
    EXPECT_EQ(std::memcmp(out.data(), in.data(), in.size() * sizeof(float)), 0);
    EXPECT_EQ(error_of(rig.get(), ticket).status, ANIRA_OK);
    const anira_job_counts counts = counts_of(rig.get());
    EXPECT_EQ(counts.late, 1U);
    EXPECT_EQ(counts.cancelled, 0U);
    anira_handler_ticket_close(rig.get(), ticket);
}

// Under DROP a job without a deadline, and one within it, runs every window and ends DONE.
TEST(AbiJobDeadlines, UnderDropAJobWithinItsDeadlineOrWithoutOneIsDone) {
    constexpr size_t k_length = static_cast<size_t>(k_hop) * 3;
    const Context context(1);
    const Rig rig(context, stream_model(), contract_of(ANIRA_LATE_DROP));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(k_length);
    fill_input(in);
    EndWake wake;
    const Options options(wake, /*streamed=*/true);
    for (const double deadline : {-1.0, anira_now_ms() + 60000.0}) {
        SCOPED_TRACE(deadline);
        AlignedFloats out(k_length, -1.0F);
        const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(info_of(rig.get(), ticket).chunks_done, 3U);
        EXPECT_EQ(std::memcmp(out.data(), in.data(), in.size() * sizeof(float)), 0);
        anira_handler_ticket_close(rig.get(), ticket);
    }
    EXPECT_EQ(counts_of(rig.get()).done, 2U);
}

// ============================================================================================
// Which reason ends a job (first error first)
// ============================================================================================

namespace {

/// What a DROP job ended with: its status, its ticket's error and info, the engine's calls.
struct JobEnd {
    anira_ticket_status m_status = ANIRA_TICKET_PENDING;
    anira_error m_error = ANIRA_ERROR_INIT;
    anira_ticket_info m_info = ANIRA_TICKET_INFO_INIT;
    int m_calls = 0;
};

/// A DROP job of `windows` windows on stream_model() whose window 1 is held inside the engine
/// until the job's deadline has passed, `inside(rig, ticket)` running while it is held; then the
/// window goes on and the job ends.
template <class Inside>
JobEnd hold_window_one_past_the_deadline(uint32_t windows, Inside&& inside) {
    JobEnd result;
    const size_t length = static_cast<size_t>(k_hop) * windows;
    const Context context(1);
    Rig rig(context, stream_model(), contract_of(ANIRA_LATE_DROP));
    if (rig.m_status != ANIRA_OK) {
        ADD_FAILURE() << "prepare: " << rig.m_handler.m_err.message;
        return result;
    }
    AlignedFloats in(length);
    fill_input(in);
    AlignedFloats out(length, -1.0F);
    EndWake wake;
    const Options options(wake, /*streamed=*/true);
    rig.m_engine.hold(1);
    const double deadline = anira_now_ms() + 1500.0;
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
    if (ticket == ANIRA_TICKET_INVALID || !rig.m_engine.wait_held()) {
        ADD_FAILURE() << "window 1 was never held";
        return result;
    }
    EXPECT_LT(anira_now_ms(), deadline) << "window 1 began before the deadline";
    inside(rig, ticket);
    sleep_past(deadline);
    rig.m_engine.m_release.store(true);
    result.m_status = wait_ended(rig.get(), ticket);
    result.m_error = error_of(rig.get(), ticket);
    result.m_info = info_of(rig.get(), ticket);
    result.m_calls = rig.m_engine.m_calls.load();
    anira_handler_ticket_close(rig.get(), ticket);
    return result;
}

}  // namespace

// A host's cancel that comes before the first boundary past the deadline is the job's reason: the
// boundary reads the cancel first, and the job ends CANCELLED with ANIRA_OK ("cancelled"), not
// ANIRA_ERROR_DEADLINE; the windows before it written.
TEST(AbiJobDeadlines, AHostCancelBeforeABoundaryPastTheDeadlineIsTheReason) {
    const JobEnd held =
        hold_window_one_past_the_deadline(5, [](const Rig& rig, anira_ticket ticket) {
            EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), ticket), ANIRA_OK);
        });
    EXPECT_EQ(held.m_status, ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(held.m_error.status, ANIRA_OK);
    EXPECT_STREQ(held.m_error.message, "cancelled");
    EXPECT_EQ(held.m_info.chunks_done, 2U);
    EXPECT_EQ(held.m_calls, 2);
}

// A window's failure that comes before the first boundary past the deadline is the job's reason:
// the failure names the job's error first, the boundary finds it named, and the job ends FAILED
// with the engine's status, the window before the failed one written.
TEST(AbiJobDeadlines, AFailureBeforeABoundaryPastTheDeadlineIsTheReason) {
    const JobEnd held = hold_window_one_past_the_deadline(5, [](Rig& rig, anira_ticket /*ticket*/) {
        rig.m_engine.m_fail_next.store(ANIRA_ERROR_ENGINE);  // the held window 1 fails
    });
    EXPECT_EQ(held.m_status, ANIRA_TICKET_FAILED);
    EXPECT_EQ(held.m_error.status, ANIRA_ERROR_ENGINE);
    EXPECT_EQ(held.m_info.chunks_done, 1U);
    EXPECT_EQ(held.m_info.chunks_in_order, 1U);
    EXPECT_EQ(held.m_calls, 2);
}

// A host's cancel of a job whose one inference (a job without a Streamed tensor) has begun comes
// at no boundary: the job completes, and past its deadline it ends LATE, its outputs written.
TEST(AbiJobDeadlines, ACancelledJobWhoseInferenceBeganIsLatePastItsDeadline) {
    const Context context(1);
    Rig rig(context, buffer_model(), contract_of(ANIRA_LATE_FINISH));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(16);
    fill_input(in);
    AlignedFloats out(16, -1.0F);
    rig.m_engine.hold(0);
    const double deadline = anira_now_ms() + 20.0;
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline);
    ASSERT_TRUE(rig.m_engine.wait_held());
    EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), ticket), ANIRA_OK);
    sleep_past(deadline);
    rig.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_LATE);
    EXPECT_EQ(std::memcmp(out.data(), in.data(), in.size() * sizeof(float)), 0);
    EXPECT_EQ(counts_of(rig.get()).late, 1U);
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// DROP beside parallel windows and a stateful model
// ============================================================================================

// Under DROP the windows of a stateless job that run at once (parallel 2, two threads, two
// instances) finish when the deadline passes while they run, and the next boundary drops the job.
// Window 0 runs, the next two (windows 1 and 2, whichever thread runs which) are held until past
// the deadline; then one of them goes on, its thread's next claim cuts windows 3 to 5 (they end
// without an inference) while the other still runs, and that one, let go last, ends the job: one
// end, one wake. (Two windows that reach one boundary at once are not forced here: the CAS of the
// job's error decides between them.)
TEST(AbiJobDeadlines, UnderDropTheRunningWindowsOfAParallelJobFinish) {
    constexpr uint32_t k_windows = 6;
    constexpr size_t k_length = static_cast<size_t>(k_hop) * k_windows;
    const Context context(2);
    Rig rig(context,
            stream_model(2),
            contract_of(ANIRA_LATE_DROP, std::nullopt, ANIRA_SCHEDULING_REALTIME, 2));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(k_length);
    fill_input(in);
    AlignedFloats out(k_length, -1.0F);
    EndWake wake;
    const Options options(wake, /*streamed=*/true);
    rig.m_engine.hold(1, /*later=*/true);
    const double deadline = anira_now_ms() + 1500.0;
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
    ASSERT_TRUE(rig.m_engine.wait_held(2)) << "two windows run at once";
    ASSERT_LT(anira_now_ms(), deadline) << "both began before the deadline";
    sleep_past(deadline);
    // One window goes on; its thread's next claim, past the deadline, cuts the windows left. The
    // job waits for the window still held.
    rig.m_engine.release_one();
    ASSERT_TRUE(rig.m_engine.wait_calls(2)) << "window 0 and the window let go ran";
    // Best effort: the API shows no sign of the cut, so the test gives the let-go window's thread
    // time to make it while the sibling still runs. Should the sibling's thread make it instead (a
    // loaded machine), every check below holds all the same.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(anira_handler_ticket_status(rig.get(), ticket), ANIRA_TICKET_PENDING)
        << "a window still runs";
    EXPECT_EQ(wake.m_calls.load(), 0);
    rig.m_engine.release_one();
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
    const anira_ticket_info info = info_of(rig.get(), ticket);
    EXPECT_EQ(info.chunks_done, 3U);
    EXPECT_EQ(info.chunks_in_order, 3U);
    EXPECT_EQ(rig.m_engine.m_calls.load(), 3);
    const size_t written = static_cast<size_t>(k_hop) * 3;
    for (size_t n = 0; n < written; ++n) {
        ASSERT_EQ(out[n], in[n]) << "a window that began before the deadline, sample " << n;
    }
    for (size_t n = written; n < k_length; ++n) {
        ASSERT_EQ(out[n], -1.0F) << "a window past the boundary, sample " << n;
    }
    const anira_error error = error_of(rig.get(), ticket);
    EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
    EXPECT_NE(std::string(error.message).find("after 3 of its 6 windows ran"), std::string::npos)
        << error.message;
    ASSERT_TRUE(wait_woken(wake));
    EXPECT_EQ(wake.m_calls.load(), 1) << "one end, one wake";
    anira_handler_ticket_close(rig.get(), ticket);
}

// Under DROP a stateful model's job (its windows one at a time, each held by its pick) is cut at
// the boundary past its deadline as a stateless one is: k = 2 of n = 5 windows ran, window k with
// the state k, and the job ends CANCELLED with ANIRA_ERROR_DEADLINE.
TEST(AbiJobDeadlines, UnderDropAStatefulJobIsCancelledAfterKOfNWindows) {
    constexpr uint32_t k_windows = 5;
    constexpr size_t k_length = static_cast<size_t>(k_hop) * k_windows;
    const Context context(1);
    RigOf<CountingGate> rig(context, stateful_model(), contract_of(ANIRA_LATE_DROP));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(k_length);
    fill_input(in);
    AlignedFloats out(k_length, -1.0F);
    anira_tensor none{};
    const std::array<int64_t, 2> empty_shape{1, 0};
    anira_tensor_init_host(&none, nullptr, ANIRA_DTYPE_F32, 2, empty_shape.data());
    const std::array<anira_tensor, 2> inputs{in.row(), none};
    const std::array<anira_tensor, 2> outputs{out.row(), none};
    rig.m_engine.hold(1);
    const double deadline = anira_now_ms() + 1500.0;
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(rig.get(),
                                   inputs.data(),
                                   2,
                                   outputs.data(),
                                   2,
                                   nullptr,
                                   deadline,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_TRUE(rig.m_engine.wait_held());
    ASSERT_LT(anira_now_ms(), deadline) << "window 1 began before the deadline";
    sleep_past(deadline);
    rig.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(info_of(rig.get(), ticket).chunks_done, 2U);
    EXPECT_EQ(error_of(rig.get(), ticket).status, ANIRA_ERROR_DEADLINE);
    for (size_t n = 0; n < k_length; ++n) {
        const size_t index = n / static_cast<size_t>(k_hop);  // the window of sample n
        const auto window = static_cast<float>(index);
        ASSERT_EQ(out[n], n < static_cast<size_t>(k_hop) * 2 ? in[n] + window : -1.0F)
            << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// The error's numbers
// ============================================================================================

// A job whose deadline a host gave as a far-future sentinel (1e300 ms: finite, so submit takes it)
// ends DONE, and reading its error converts no time out of range: anira_handler_ticket_error, a
// callback-safe entry a real-time thread may call, raises no floating-point exception (a host that
// traps them would get a signal inside it). The drop message's times are converted in its own
// case, clamped ahead of the scaling.
TEST(AbiJobDeadlines, TheErrorOfAJobWithAFarDeadlineRaisesNoFloatingPointException) {
    const Context context(1);
    const Rig rig(context, buffer_model(), contract_of(ANIRA_LATE_DROP));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(16);
    fill_input(in);
    AlignedFloats out(16);
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), 1.0e300);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    std::feclearexcept(FE_ALL_EXCEPT);
    const anira_error error = error_of(rig.get(), ticket);
    EXPECT_EQ(std::fetestexcept(FE_INVALID | FE_OVERFLOW), 0)
        << "a floating-point exception inside anira_handler_ticket_error";
    EXPECT_EQ(error.status, ANIRA_OK);
    anira_handler_ticket_close(rig.get(), ticket);
}
