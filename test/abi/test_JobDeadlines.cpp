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
#include <chrono>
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

/// The windowed model: a Streamed input [1, T] of a fixed window of k_hop without an overlap and a
/// Streamed output of the hop following it 1:1; the identity over the pass-through, so that a job's
/// destination holds its input where a window ran.
ModelConfig stream_model() {
    ModelConfig model = custom_model(1);
    TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    in.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, k_hop).window(k_hop, k_hop, 0);
    TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    out.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, k_hop).window(k_hop, k_hop, 0);
    out.time_ratio(1, 1);
    model.input(in);
    model.output(out);
    return model;
}

/// An Async contract with the late policy, the relative deadline (none by default), one parallel
/// inference and the class: REALTIME at priority 50, or NORMAL at nice 0.
ContractHandle contract_of(anira_late_policy on_late,
                           std::optional<std::chrono::nanoseconds> deadline = std::nullopt,
                           anira_scheduling policy = ANIRA_SCHEDULING_REALTIME) {
    anira::Async async;
    async.deadline = deadline;
    async.on_late = on_late;
    async.parallel = 1;
    async.scheduling = policy == ANIRA_SCHEDULING_REALTIME
                           ? anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50}
                           : anira::Scheduling{.policy = ANIRA_SCHEDULING_NORMAL, .value = 0};
    return ContractHandle(async);
}

// ---- the engine ------------------------------------------------------------------------------

/// The pass-through that holds one of its calls: the call of index m_hold (counted from 0 over
/// every call of the engine; -1 holds none) waits inside the engine until m_release, every other
/// call passes. Each call takes a stamp of a clock every engine shares (the order across handlers).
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
        if (index == m_hold.load()) {
            m_holding.store(true);
            while (!m_release.load()) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
        const anira_status status = run(ctx);
        m_calls.fetch_add(1);
        return status;
    }

    /// Waits until the held call is inside the engine (10 s at most).
    bool wait_holding() const {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!m_holding.load()) {
            if (std::chrono::steady_clock::now() >= until) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    }

    /// Holds the call of index `index` from now on (a new hold: the earlier one released).
    void hold(int index) {
        m_holding.store(false);
        m_release.store(false);
        m_hold.store(index);
    }

    std::atomic<int> m_hold{-1};
    std::atomic<bool> m_holding{false};
    std::atomic<bool> m_release{false};
    std::atomic<int> m_entered{0};
    std::array<std::atomic<uint32_t>, 16> m_stamps{};
    inline static std::atomic<uint32_t> s_clock{1};
};

/// The engine (declared first, so the handler goes first) and a handler of `model` over it,
/// prepared under `contract`.
struct Rig {
    Rig(const Context& context, const ModelConfig& model, const ContractHandle& contract)
        : m_handler(context, model, m_candidates, {}, m_engine.engine()) {
        m_status = m_handler.prepare(contract);
    }
    // The held call goes on before the handler's destroy waits for the running jobs.
    ~Rig() { m_engine.m_release.store(true); }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    HoldingGate m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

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
    Rig soon(context,
             buffer_model(),
             contract_of(ANIRA_LATE_FINISH, std::chrono::milliseconds(100)));
    Rig later(context,
              buffer_model(),
              contract_of(ANIRA_LATE_FINISH, std::chrono::milliseconds(2000)));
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
    ASSERT_TRUE(blocker.m_engine.wait_holding()) << "the one realtime thread is busy";
    const anira_ticket first_later = submit(later.get(), in.row(), outs[1].row(), -1.0);
    const anira_ticket first_soon = submit(soon.get(), in.row(), outs[2].row(), -1.0);
    const anira_ticket_info later_info = info_of(later.get(), first_later);
    const anira_ticket_info soon_info = info_of(soon.get(), first_soon);
    EXPECT_DOUBLE_EQ(later_info.deadline_ms, later_info.submit_ms + 2000.0);
    EXPECT_DOUBLE_EQ(soon_info.deadline_ms, soon_info.submit_ms + 100.0);
    blocker.m_engine.m_release.store(true);
    ASSERT_EQ(wait_ended(blocker.get(), held), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(later.get(), first_later), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(soon.get(), first_soon), ANIRA_TICKET_DONE);
    EXPECT_LT(soon.m_engine.m_stamps.at(0).load(), later.m_engine.m_stamps.at(0).load())
        << "the job due first (submitted second) started first";

    // Round 2: the submit's absolute deadline over the contract's relative one.
    blocker.m_engine.hold(1);
    const anira_ticket held_again = submit(blocker.get(), in.row(), outs[0].row(), -1.0);
    ASSERT_TRUE(blocker.m_engine.wait_holding());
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
        ASSERT_TRUE(rig.m_engine.wait_holding());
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
        const double deadline = anira_now_ms() + 500.0;
        const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
        ASSERT_TRUE(rig.m_engine.wait_holding());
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
        ASSERT_TRUE(blocker.m_engine.wait_holding()) << "the one realtime thread is busy";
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
    const double deadline = anira_now_ms() + 500.0;
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline);
    ASSERT_TRUE(rig.m_engine.wait_holding());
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
