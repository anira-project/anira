// The warm-up pass and admission of Async jobs (#355; D17). Under a contract deadline the prepare
// measures each fixed-shape plan on the thread group that runs the handler's class: its row
// reports the figure (one window's inference), its real-time factor over the relative deadline and
// the verdict, and the prepare stands for any figure. Under ANIRA_LATE_DROP a job whose plan has a
// figure is cancelled when a thread is about to start its first window if now + figure *
// ceil(windows / parallel) lies past its deadline: CANCELLED, ANIRA_ERROR_DEADLINE with the
// numbers, no window run. A dynamic plan (its jobs set their extents) gets no figure and is
// cancelled at chunk boundaries only. The plans anira_handler_add_variant adds under a
// contract deadline are measured the same way, by a pass of the call's own (#356).
//
// No test reads a measured figure against an upper bound (busy runners make those flaky): an
// engine of known cost bounds a figure from below, and admission's numbers come from a figure the
// test stands in for the measured one (JobTable::set_figure_seam).
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "../support/log_record_collector.h"
#include "handler_support.h"
#include "job_factors.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/JobTable.h"
#include "scheduler/SessionElement.h"

#ifdef USE_ONNXRUNTIME
#include "../engines/data_dependent_models.h"
#endif

namespace {

using anira::ContractHandle;
using anira::ModelConfig;
using anira::TensorSpec;
using anira::scheduler::JobTable;
using anira_test::Context;
using anira_test::custom_candidates;
using anira_test::custom_model;
using anira_test::GateEngine;
using anira_test::Handler;

// ---- the models ------------------------------------------------------------------------------

constexpr int64_t k_hop = 64;

/// A Streamed tensor [1, T] of a fixed window of k_hop without an overlap.
TensorSpec stream_tensor(const char* name) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED);
    spec.axis(0, ANIRA_AXIS_CHANNEL, 1).axis(1, ANIRA_AXIS_TIME, k_hop).window(k_hop, k_hop, 0);
    return spec;
}

/// The fixed-shape windowed model: a Streamed input and output of one window, the output
/// following 1:1, over `instances` instances; a job of n hops runs n windows.
ModelConfig stream_model(uint32_t instances = 1) {
    ModelConfig model = custom_model(instances);
    model.input(stream_tensor("in"));
    TensorSpec out = stream_tensor("out");
    out.time_ratio(1, 1);
    model.output(out);
    return model;
}

/// The fixed-shape model of one inference per job: a Buffer input and output [1, k_hop].
ModelConfig fixed_buffer_model() {
    ModelConfig model = custom_model(1);
    TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    in.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, k_hop);
    TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    out.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, k_hop);
    model.input(in);
    model.output(out);
    return model;
}

/// The dynamic model: a Buffer input and output [1, T], T set by the job within [1, 4096].
ModelConfig dynamic_buffer_model() {
    ModelConfig model = custom_model(1);
    TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    in.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC).window(1, 4096, 0);
    TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    out.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    model.input(in);
    model.output(out);
    return model;
}

/// The stateful windowed model: stream_model()'s tensors and a State pair of one float, so that
/// the declared state carries from one inference to the next (CountingEngine).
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

/// An Async contract: the late policy, the relative deadline, the class (REALTIME at priority 50,
/// or NORMAL at nice 0) and `parallel` inferences.
ContractHandle contract_of(anira_late_policy on_late,
                           std::optional<std::chrono::nanoseconds> deadline,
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

// ---- the engines -----------------------------------------------------------------------------

/// The pass-through of a known cost: every call sleeps `cost` first (a figure is never below it),
/// and counts itself.
class CostEngine : public GateEngine {
public:
    explicit CostEngine(std::chrono::microseconds cost = std::chrono::microseconds(0))
        : m_cost(cost) {
        m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
    }

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        if (m_cost.count() > 0) { std::this_thread::sleep_for(m_cost); }
        return anira_test::passthrough(ctx);
    }

    std::chrono::microseconds m_cost;
};

/// CostEngine over stateful_model(): element j of output 0 is input 0's plus the state, which
/// every inference counts up by one.
class CountingEngine : public CostEngine {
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

/// CostEngine whose every inference fails while m_fail is set (from its construction on).
class FailingEngine : public CostEngine {
public:
    FailingEngine() { m_fail.store(true); }
};

/// CostEngine that records whether every input element it saw was zero, and whether its first
/// input started on a 64-byte boundary (the warm-up's zeros, over the chunk's storage or its
/// scratch).
class ZeroCheckEngine : public CostEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* x = anira_tensor_data_f32(&ctx.inputs[0]);
        if (x == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        constexpr uintptr_t k_boundary = 64;
        if (reinterpret_cast<uintptr_t>(x) % k_boundary != 0) { m_misaligned.store(true); }
        for (size_t j = 0; j < anira_test::elements_of(ctx.inputs[0]); ++j) {
            if (x[j] != 0.0F) { m_saw_nonzero.store(true); }
        }
        return anira_test::passthrough(ctx);
    }

    std::atomic<bool> m_saw_nonzero{false};
    std::atomic<bool> m_misaligned{false};
};

/// An engine with a state of its own: element j of the output is the input's plus the count of
/// its inferences since its last reset. anira resets it at the first inference of a new stream of
/// a stateful handler (anira_engine_desc.reset), which runs its inferences one at a time.
class ResettingEngine {
public:
    ResettingEngine() = default;
    ~ResettingEngine() { anira_custom_engine_destroy(m_engine); }
    ResettingEngine(const ResettingEngine&) = delete;
    ResettingEngine& operator=(const ResettingEngine&) = delete;
    ResettingEngine(ResettingEngine&&) = delete;
    ResettingEngine& operator=(ResettingEngine&&) = delete;

    /// The engine object, created on the first call.
    anira_custom_engine* engine() {
        if (m_engine == nullptr) {
            anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
            desc.user_data = this;
            desc.process = &process_slot;
            desc.reset = &reset_slot;
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(anira_custom_engine_create(anira_test::k_custom, &desc, &m_engine, &err),
                      ANIRA_OK)
                << err.message;
        }
        return m_engine;
    }

    std::atomic<int> m_calls{0};
    std::chrono::microseconds m_cost{0};  ///< read by RigOf; this engine has no cost

private:
    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        auto& self = *static_cast<ResettingEngine*>(user_data);
        const float* x = anira_tensor_data_f32(&ctx->inputs[0]);
        float* y = anira_tensor_data_f32(&ctx->outputs[0]);
        if (x == nullptr || y == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        for (size_t j = 0; j < anira_test::elements_of(ctx->outputs[0]); ++j) {
            y[j] = x[j] + self.m_count;
        }
        self.m_count += 1.0F;
        self.m_calls.fetch_add(1);
        return ANIRA_OK;
    }
    static void ANIRA_CALL reset_slot(const anira_engine_ctx* /*ctx*/,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
        static_cast<ResettingEngine*>(user_data)->m_count = 0.0F;
    }

    /// The engine's own state: the handler runs one inference at a time.
    float m_count = 0.0F;
    anira_custom_engine* m_engine = nullptr;
};

/// The row of plan 0 in a handler's report.
anira_plan_info row_of(const anira_handler* handler) {
    anira_plan_info info = ANIRA_PLAN_INFO_INIT;
    const anira_plan_report* report = anira_handler_plan_report(handler);
    EXPECT_NE(report, nullptr);
    if (report == nullptr) { return info; }
    uint32_t count = 1;
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, &info), ANIRA_OK);
    return info;
}

/// The engine (declared first, so the handler goes first) and a handler of `model` over it,
/// prepared under `contract`; the engine's calls during the prepare (the warm-up's).
template <class Engine>
struct RigOf {
    RigOf(const Context& context,
          const ModelConfig& model,
          const ContractHandle& contract,
          std::chrono::microseconds cost = std::chrono::microseconds(0))
        : m_handler(context, model, m_candidates, {}, engine_of(m_engine, cost)) {
        m_status = m_handler.prepare(contract);
        m_warm_up_calls = m_engine.m_calls.load();
    }
    ~RigOf() = default;
    RigOf(const RigOf&) = delete;
    RigOf& operator=(const RigOf&) = delete;
    RigOf(RigOf&&) = delete;
    RigOf& operator=(RigOf&&) = delete;

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    /// The row of plan 0 in the handler's report.
    anira_plan_info row() const { return row_of(get()); }

    Engine m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
    int m_warm_up_calls = 0;

private:
    static anira_custom_engine* engine_of(Engine& engine, std::chrono::microseconds cost) {
        engine.m_cost = cost;
        return engine.engine();
    }
};

using Rig = RigOf<CostEngine>;

/// Stands `figure_ms` in for every figure an Async prepare measures while it lives
/// (JobTable::set_figure_seam).
class FigureSeam {
public:
    explicit FigureSeam(double figure_ms) : m_figure_ms(figure_ms) {
        JobTable::set_figure_seam(&answer, this);
    }
    ~FigureSeam() { JobTable::set_figure_seam(nullptr, nullptr); }
    FigureSeam(const FigureSeam&) = delete;
    FigureSeam& operator=(const FigureSeam&) = delete;
    FigureSeam(FigureSeam&&) = delete;
    FigureSeam& operator=(FigureSeam&&) = delete;

private:
    static double answer(void* context) {
        return static_cast<const FigureSeam*>(context)->m_figure_ms;
    }
    double m_figure_ms;
};

// ---- the memory and the end of a job ---------------------------------------------------------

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

/// Job options: for a Streamed job no head trim and no tail flush (exactly its extent's windows).
class Options {
public:
    explicit Options(bool streamed) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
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
                    const anira_job_options* options) {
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

/// A time in whole microseconds as the error's message prints it: "<ms>.<three digits>".
std::string ms_text(double ms) {
    const long long us = std::llround(ms * 1000.0);
    std::array<char, 64> text{};
    std::snprintf(text.data(), text.size(), "%lld.%03lld", us / 1000, us % 1000);
    return text.data();
}

/// The number the error's message prints after `label` (a time "<ms>.<three digits>").
double number_after(const std::string& message, const std::string& label) {
    const size_t at = message.find(label);
    if (at == std::string::npos) { return -1.0; }
    return std::stod(message.substr(at + label.size()));
}

/// The result of a prepare run on a thread of its own, failing the test and aborting the binary
/// when it has not returned within 30 s: the pass waits without a time limit, so a regression of
/// its thread check would hang the test (and with it a single-process run of every test).
anira_status result_or_abort(std::future<anira_status>& preparing) {
    if (preparing.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
        ADD_FAILURE() << "the prepare did not return within 30 s";
        std::abort();
    }
    return preparing.get();
}

/// `handler.prepare(contract)` under result_or_abort()'s guard.
anira_status prepare_or_abort(Handler& handler, const ContractHandle& contract) {
    std::future<anira_status> preparing =
        std::async(std::launch::async, [&handler, &contract] { return handler.prepare(contract); });
    return result_or_abort(preparing);
}

/// The classes a deadline judges a job in, one thread each.
constexpr std::array<anira_scheduling, 2> k_classes{ANIRA_SCHEDULING_REALTIME,
                                                    ANIRA_SCHEDULING_NORMAL};

const Context::Groups k_one_each{.m_realtime = 1, .m_normal = 1};

}  // namespace

// ============================================================================================
// The warm-up and the row
// ============================================================================================

// A contract deadline below what one window takes (an engine that sleeps 20 ms a call, a 5 ms
// deadline): the prepare measures the plan on the threads of the handler's class and stands, and
// the plan's row says so: the figure (at least the engine's cost) as its measurement and its
// budget, the anchor's one window at both measured points, the factor of the figure over the
// deadline, the handler's parallel, and ANIRA_RT_NOT_REALTIME. The pass ran before any job.
TEST(AbiJobAdmission, AnInfeasibleContractDeadlineIsReportedAndThePrepareStands) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        const Rig rig(context,
                      stream_model(),
                      contract_of(ANIRA_LATE_DROP, std::chrono::milliseconds(5), policy),
                      std::chrono::milliseconds(20));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        EXPECT_GE(rig.m_warm_up_calls, 1) << "the prepare ran the warm-up pass";
        const anira_plan_info row = rig.row();
        EXPECT_NE(row.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
        EXPECT_GE(row.warmup_iterations, 1U);
        EXPECT_GE(row.measured_ms, 20.0) << "one window sleeps 20 ms";
        EXPECT_DOUBLE_EQ(row.budget_ms, row.measured_ms);
        EXPECT_EQ(row.measured_low_window, k_hop);
        EXPECT_EQ(row.measured_high_window, k_hop);
        EXPECT_DOUBLE_EQ(row.measured_high_ms, row.measured_ms);
        EXPECT_DOUBLE_EQ(row.rt_factor, row.measured_ms / 5.0);
        EXPECT_EQ(row.rt_parallel, 1U);
        EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME));
    }
}

// A deadline far above one window's time (an engine without a cost, a 60 s deadline) is
// comfortable; the warm-up runs under ANIRA_LATE_FINISH as well (the row is the contract
// deadline's, whatever the late policy).
TEST(AbiJobAdmission, AFeasibleContractDeadlineIsComfortable) {
    for (const anira_late_policy on_late : {ANIRA_LATE_DROP, ANIRA_LATE_FINISH}) {
        SCOPED_TRACE(on_late);
        const Context context(k_one_each);
        const Rig rig(context, stream_model(), contract_of(on_late, std::chrono::seconds(60)));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        EXPECT_GE(rig.m_warm_up_calls, 1);
        const anira_plan_info row = rig.row();
        EXPECT_GT(row.measured_ms, 0.0);
        EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE));
    }
}

// The pass runs on the threads that take the handler's class of work: a NORMAL handler's on the
// normal threads of a context whose realtime group has none; under a SHARED normal group on the
// realtime threads, which take NORMAL work then. The pass is no job of the NORMAL session's fair
// share: its virtual time stays at 0.
TEST(AbiJobAdmission, TheWarmUpRunsOnTheThreadsOfTheHandlersClass) {
    for (const Context::Groups groups :
         {Context::Groups{.m_realtime = 0, .m_normal = 1},
          Context::Groups{.m_realtime = 1, .m_normal = ANIRA_THREADS_SHARED}}) {
        SCOPED_TRACE(groups.m_normal == ANIRA_THREADS_SHARED ? "normal threads SHARED"
                                                             : "normal threads of their own");
        // The core's thread groups are its first context's, and its fair share's floor its own.
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(groups);
        CostEngine engine(std::chrono::milliseconds(2));
        Handler handler(context, stream_model(), custom_candidates(), {}, engine.engine());
        ASSERT_EQ(
            prepare_or_abort(
                handler,
                contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), ANIRA_SCHEDULING_NORMAL)),
            ANIRA_OK)
            << handler.m_err.message;
        EXPECT_GE(engine.m_calls.load(), 1);
        EXPECT_NE(row_of(handler.m_handler).rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
        EXPECT_EQ(handler.m_handler->m_jobs->session().m_actor.vtime(), 0U)
            << "the pass is no job of the NORMAL session's fair share";
    }
}

// Without a contract deadline there is no pass and no figure: the row stays unmeasured.
TEST(AbiJobAdmission, WithoutAContractDeadlineThereIsNoWarmUp) {
    const Context context(k_one_each);
    const Rig rig(context, stream_model(), contract_of(ANIRA_LATE_DROP, std::nullopt));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_EQ(rig.m_warm_up_calls, 0);
    const anira_plan_info row = rig.row();
    EXPECT_EQ(row.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
    EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_DOUBLE_EQ(row.measured_ms, 0.0);
}

// The pass feeds a stateful plan's declared state and engine; a NEW job behind it starts both
// over: window k of the first job adds k (the state counts from 0), as on a handler without a
// warm-up.
TEST(AbiJobAdmission, TheFirstJobBehindThePassStartsItsStreamOver) {
    const Context context(k_one_each);
    const RigOf<CountingEngine> rig(context,
                                    stateful_model(),
                                    contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    ASSERT_GE(rig.m_warm_up_calls, 1) << "the pass counted the state up";
    constexpr size_t k_windows = 3;
    AlignedFloats in(k_windows * k_hop);
    fill_input(in);
    AlignedFloats out(k_windows * k_hop, -1.0F);
    // The State slots take the empty tensor: the declared state is the handler's.
    anira_tensor none{};
    const std::array<int64_t, 2> empty_shape{1, 0};
    anira_tensor_init_host(&none, nullptr, ANIRA_DTYPE_F32, 2, empty_shape.data());
    const std::array<anira_tensor, 2> inputs{in.row(), none};
    const std::array<anira_tensor, 2> outputs{out.row(), none};
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(rig.get(),
                                   inputs.data(),
                                   2,
                                   outputs.data(),
                                   2,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < out.size(); ++n) {
        const size_t index = n / static_cast<size_t>(k_hop);  // the window of sample n
        ASSERT_FLOAT_EQ(out[n], in[n] + static_cast<float>(index)) << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), ticket);
}

// The pass runs a stateful engine's own state on (an engine that counts its inferences); the
// first job behind it is the first inference of a new stream, so the engine is reset ahead of it:
// window k of the job adds k. The pass's inferences carry a stream stamp no job has.
TEST(AbiJobAdmission, TheFirstJobBehindThePassResetsAStatefulEngine) {
    const Context context(k_one_each);
    ModelConfig model = stream_model();
    model.state(ANIRA_MODEL_STATEFUL);
    const RigOf<ResettingEngine> rig(context,
                                     model,
                                     contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    ASSERT_GE(rig.m_warm_up_calls, 1) << "the pass counted the engine's state up";
    constexpr size_t k_windows = 3;
    AlignedFloats in(k_windows * k_hop);
    fill_input(in);
    AlignedFloats out(k_windows * k_hop, -1.0F);
    const Options options(/*streamed=*/true);
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), -1.0, options.get());
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < out.size(); ++n) {
        const size_t index = n / static_cast<size_t>(k_hop);  // the window of sample n
        ASSERT_FLOAT_EQ(out[n], in[n] + static_cast<float>(index)) << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// Admission
// ============================================================================================

// A job of 5 windows whose plan's figure is 10 s (stood in for the measured one), parallel 1,
// due 30 s after its submit: its projected end, 5 rounds of 10 s, lies 20 s past the deadline at
// the earliest, so a thread about to start its first window cancels it (a start that late would
// be a boundary drop instead): CANCELLED, ANIRA_ERROR_DEADLINE with the numbers (the windows,
// parallel, the rounds, the figure, how far past the deadline the projected end lies, the
// deadline), no window run, the engine not called past the warm-up, counted cancelled. Both
// classes.
TEST(AbiJobAdmission, AnAdmissionCancelCarriesTheNumbers) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const FigureSeam seam(10000.0);
        const Context context(k_one_each);
        const Rig rig(context,
                      stream_model(),
                      contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        EXPECT_DOUBLE_EQ(rig.row().measured_ms, 10000.0);
        constexpr size_t k_windows = 5;
        AlignedFloats in(k_windows * k_hop);
        fill_input(in);
        AlignedFloats out(k_windows * k_hop, -1.0F);
        const Options options(/*streamed=*/true);
        const double deadline = anira_now_ms() + 30000.0;
        const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), deadline, options.get());
        ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
        const anira_ticket_info info = info_of(rig.get(), ticket);
        EXPECT_EQ(info.chunks, k_windows);
        EXPECT_EQ(info.chunks_done, 0U);
        EXPECT_EQ(info.chunks_in_order, 0U);
        EXPECT_EQ(rig.m_engine.m_calls.load(), rig.m_warm_up_calls) << "no window ran";
        for (size_t n = 0; n < out.size(); ++n) { ASSERT_EQ(out[n], -1.0F) << "sample " << n; }
        const anira_error error = error_of(rig.get(), ticket);
        EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
        const std::string message = error.message;
        EXPECT_NE(message.find("cancelled it at admission, no window run"), std::string::npos)
            << message;
        EXPECT_NE(message.find("its 5 windows, 1 at a time (parallel), 5 rounds of the plan's "
                               "figure 10000.000 ms"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("(" + ms_text(deadline) + " ms on anira_now_ms)"), std::string::npos)
            << message;
        // now + 50000 - (submit + 30000): at least 20000 ms past, the job's start lies after its
        // submit.
        EXPECT_GE(number_after(message, "would end "), 20000.0) << message;
        const anira_job_counts counts = counts_of(rig.get());
        EXPECT_EQ(counts.cancelled, 1U);
        EXPECT_EQ(counts.done, 0U);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// The projected end counts the windows that run at once: 5 windows at parallel 2 are ceil(5 / 2)
// = 3 rounds of the figure. Due 25 s after its submit, the job is cancelled (30 s); due 40 s
// after, it is admitted and runs (at parallel 1 its 50 s would have been refused).
TEST(AbiJobAdmission, AdmissionCountsTheWindowsThatRunAtOnce) {
    const FigureSeam seam(10000.0);
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    const Rig rig(context,
                  stream_model(/*instances=*/2),
                  contract_of(ANIRA_LATE_DROP,
                              std::chrono::seconds(60),
                              ANIRA_SCHEDULING_REALTIME,
                              /*parallel=*/2));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_EQ(rig.row().rt_parallel, 2U);
    constexpr size_t k_windows = 5;
    AlignedFloats in(k_windows * k_hop);
    fill_input(in);
    const Options options(/*streamed=*/true);

    AlignedFloats refused_out(k_windows * k_hop, -1.0F);
    const anira_ticket refused =
        submit(rig.get(), in.row(), refused_out.row(), anira_now_ms() + 25000.0, options.get());
    ASSERT_EQ(wait_ended(rig.get(), refused), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(rig.get(), refused);
    EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
    EXPECT_NE(std::string(error.message)
                  .find("its 5 windows, 2 at a time (parallel), 3 rounds of the plan's figure"),
              std::string::npos)
        << error.message;
    EXPECT_EQ(info_of(rig.get(), refused).chunks_done, 0U);

    AlignedFloats admitted_out(k_windows * k_hop, -1.0F);
    const anira_ticket admitted =
        submit(rig.get(), in.row(), admitted_out.row(), anira_now_ms() + 40000.0, options.get());
    ASSERT_EQ(wait_ended(rig.get(), admitted), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < admitted_out.size(); ++n) {
        ASSERT_EQ(admitted_out[n], in[n]) << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), refused);
    anira_handler_ticket_close(rig.get(), admitted);
}

// A job of one window is admitted at its start (the run's first look): one round of a 10 s figure
// past a deadline 5 s ahead is cancelled, no inference; one within a deadline 30 s ahead runs. A
// plan without a figure (no contract deadline) admits every job.
TEST(AbiJobAdmission, AJobOfOneWindowIsAdmittedAtItsStart) {
    const FigureSeam seam(10000.0);
    const Context context(k_one_each);
    const Rig rig(context, fixed_buffer_model(), contract_of(ANIRA_LATE_DROP, std::nullopt));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_EQ(rig.row().rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED))
        << "no contract deadline: no figure, so no admission";
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket unseen =
        submit(rig.get(), in.row(), out.row(), anira_now_ms() + 5000.0, nullptr);
    ASSERT_EQ(wait_ended(rig.get(), unseen), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), unseen);

    const Rig measured(context,
                       fixed_buffer_model(),
                       contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(measured.m_status, ANIRA_OK) << measured.m_handler.m_err.message;
    const anira_ticket refused =
        submit(measured.get(), in.row(), out.row(), anira_now_ms() + 5000.0, nullptr);
    ASSERT_EQ(wait_ended(measured.get(), refused), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(measured.get(), refused);
    EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
    EXPECT_NE(std::string(error.message)
                  .find("its 1 windows, 1 at a time (parallel), 1 rounds of the plan's figure "
                        "10000.000 ms"),
              std::string::npos)
        << error.message;
    EXPECT_EQ(measured.m_engine.m_calls.load(), measured.m_warm_up_calls) << "no inference";
    const anira_ticket admitted =
        submit(measured.get(), in.row(), out.row(), anira_now_ms() + 30000.0, nullptr);
    ASSERT_EQ(wait_ended(measured.get(), admitted), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(measured.get(), refused);
    anira_handler_ticket_close(measured.get(), admitted);
}

// A continued job that completes no window (#350: its input waits in the stream for a later job's
// window) runs no inference, so admission never cancels it: under ANIRA_LATE_DROP with a plan's
// figure of 10 s, such a job due 500 ms ahead ends DONE with no chunk, where a job of one window
// due as soon would be refused; the continued job behind it, due 30 s ahead, completes the window
// the two make.
TEST(AbiJobAdmission, AContinuedJobThatCompletesNoWindowIsNeverCancelledAtAdmission) {
    const FigureSeam seam(10000.0);
    const Context context(k_one_each);
    const Rig rig(context, stream_model(), contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    anira_job_options* options = nullptr;
    ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_stream(options, ANIRA_JOB_STREAM_CONTINUE), ANIRA_OK);
    AlignedFloats head(k_hop / 4);
    fill_input(head);
    AlignedFloats rest(k_hop);
    fill_input(rest);
    AlignedFloats head_out(k_hop, -1.0F);
    AlignedFloats rest_out(k_hop, -1.0F);

    const anira_ticket windowless =
        submit(rig.get(), head.row(), head_out.row(), anira_now_ms() + 500.0, options);
    ASSERT_EQ(wait_ended(rig.get(), windowless), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(rig.get(), windowless).chunks, 0U) << "it completes no window";
    EXPECT_EQ(rig.m_engine.m_calls.load(), rig.m_warm_up_calls) << "no inference";
    const anira_ticket windowed =
        submit(rig.get(), rest.row(), rest_out.row(), anira_now_ms() + 30000.0, options);
    ASSERT_EQ(wait_ended(rig.get(), windowed), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(rig.get(), windowed).chunks, 1U);
    anira_job_options_destroy(options);
    anira_handler_ticket_close(rig.get(), windowless);
    anira_handler_ticket_close(rig.get(), windowed);
}

// Under ANIRA_LATE_FINISH admission cancels nothing: the job runs every window and ends LATE past
// its deadline.
TEST(AbiJobAdmission, UnderFinishNoJobIsCancelledAtAdmission) {
    const FigureSeam seam(1000.0);
    const Context context(k_one_each);
    const Rig rig(context,
                  fixed_buffer_model(),
                  contract_of(ANIRA_LATE_FINISH, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket ticket =
        submit(rig.get(), in.row(), out.row(), anira_now_ms() + 500.0, nullptr);
    const anira_ticket_status status = wait_ended(rig.get(), ticket);
    EXPECT_TRUE(status == ANIRA_TICKET_DONE || status == ANIRA_TICKET_LATE) << status;
    EXPECT_EQ(info_of(rig.get(), ticket).chunks_done, 1U);
    anira_handler_ticket_close(rig.get(), ticket);
}

// A dynamic plan (its jobs set their Time extent, within [1, 4096]) gets no figure under a
// contract deadline: no warm-up, its row unmeasured, and a job whose projected end by any figure
// would lie past its deadline (the 10 s figure stood in for a measured one would cancel a
// fixed-shape plan's) is never cancelled at admission: due 5 s ahead, it runs and ends DONE.
TEST(AbiJobAdmission, ADynamicPlanIsNeverCancelledAtAdmission) {
    const FigureSeam seam(10000.0);
    const Context context(k_one_each);
    const Rig rig(context,
                  dynamic_buffer_model(),
                  contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_EQ(rig.m_warm_up_calls, 0) << "a dynamic plan runs no warm-up";
    const anira_plan_info row = rig.row();
    EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(row.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
    AlignedFloats in(37);
    fill_input(in);
    AlignedFloats out(37, -1.0F);
    const anira_ticket ticket =
        submit(rig.get(), in.row(), out.row(), anira_now_ms() + 5000.0, nullptr);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < out.size(); ++n) { ASSERT_EQ(out[n], in[n]) << "sample " << n; }
    anira_handler_ticket_close(rig.get(), ticket);
}

// A boundary past the deadline is a boundary drop, not admission: a job queued until its deadline
// passed is cancelled at its first window's start with the boundary's message.
TEST(AbiJobAdmission, AJobPastItsDeadlineAtItsStartIsDroppedAtTheBoundary) {
    const FigureSeam seam(1.0);
    const Context context(k_one_each);
    const Rig rig(context,
                  fixed_buffer_model(),
                  contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), 1.0, nullptr);
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(rig.get(), ticket);
    EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
    EXPECT_NE(std::string(error.message).find("at a chunk boundary"), std::string::npos)
        << error.message;
    anira_handler_ticket_close(rig.get(), ticket);
}

// ============================================================================================
// The pass's corners and failures
// ============================================================================================

// A second handler of the model takes the figure the first one's pass measured: no pass of its own
// (the engine not called), ANIRA_WARMUP_OUTCOME_REUSED, the same figure and its verdict.
TEST(AbiJobAdmission, ASecondHandlerOfTheModelReusesItsFigure) {
    const Context context(k_one_each);
    CostEngine engine(std::chrono::milliseconds(1));
    const std::vector<anira_backend_id> candidates = custom_candidates();
    const ContractHandle contract = contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60));
    Handler first(context, stream_model(), candidates, {}, engine.engine());
    ASSERT_EQ(first.prepare(contract), ANIRA_OK) << first.m_err.message;
    const int calls = engine.m_calls.load();
    ASSERT_GE(calls, 1);
    const anira_plan_info measured = row_of(first.m_handler);
    Handler second(context, stream_model(), candidates, {}, engine.engine());
    ASSERT_EQ(second.prepare(contract), ANIRA_OK) << second.m_err.message;
    EXPECT_EQ(engine.m_calls.load(), calls) << "the second prepare ran no pass";
    const anira_plan_info reused = row_of(second.m_handler);
    EXPECT_EQ(reused.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_DOUBLE_EQ(reused.measured_ms, measured.measured_ms);
    EXPECT_DOUBLE_EQ(reused.rt_factor, measured.rt_factor);
    EXPECT_EQ(reused.rt_verdict, measured.rt_verdict);
}

// A contract deadline of 0 counts as a nanosecond: the factor stays finite, not real-time, and
// the prepare stands.
TEST(AbiJobAdmission, AContractDeadlineOfZeroIsNotRealTime) {
    const Context context(k_one_each);
    const Rig rig(context,
                  stream_model(),
                  contract_of(ANIRA_LATE_DROP, std::chrono::nanoseconds(0)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    const anira_plan_info row = rig.row();
    EXPECT_TRUE(std::isfinite(row.rt_factor));
    EXPECT_DOUBLE_EQ(row.rt_factor, row.measured_ms / 1.0e-6);
    EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME));
}

// Under the edge cost ANIRA_EDGE_ZERO_COPY a Buffer input has no storage in the chunk (no job
// stages it): the pass binds it to scratch of its own, zeros on the boundary the plan needs, and
// measures the plan.
TEST(AbiJobAdmission, AnInputNoJobStagesIsWarmedUpOverScratch) {
    const Context context(k_one_each);
    anira::Async async;
    async.deadline = std::chrono::seconds(60);
    async.on_late = ANIRA_LATE_DROP;
    async.edge_cost = ANIRA_EDGE_ZERO_COPY;
    const RigOf<ZeroCheckEngine> rig(context, fixed_buffer_model(), ContractHandle(async));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_FALSE(rig.get()->m_jobs->session().jobs().form().m_inputs[0].has_storage());
    ASSERT_GE(rig.m_warm_up_calls, 1);
    EXPECT_FALSE(rig.m_engine.m_saw_nonzero.load()) << "the pass's inputs are zeros";
    EXPECT_FALSE(rig.m_engine.m_misaligned.load());
    EXPECT_NE(rig.row().rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
}

// A warm-up inference that fails fails the prepare (ANIRA_ERROR_ENGINE: a broken engine, not a
// slow one), and leaves the handler unprepared; prepared again with an engine that works, the
// handler warms up and runs a job.
TEST(AbiJobAdmission, AFailedWarmUpInferenceFailsThePrepare) {
    const Context context(k_one_each);
    RigOf<FailingEngine> rig(context,
                             stream_model(),
                             contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    EXPECT_EQ(rig.m_status, ANIRA_ERROR_ENGINE);
    EXPECT_NE(std::string(rig.m_handler.m_err.message).find("warm-up inference"), std::string::npos)
        << rig.m_handler.m_err.message;
    rig.m_engine.m_fail.store(false);
    ASSERT_EQ(rig.m_handler.prepare(contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60))),
              ANIRA_OK)
        << rig.m_handler.m_err.message;
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const Options options(/*streamed=*/true);
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), -1.0, options.get());
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), ticket);
}

// The pass needs a thread inside its loop that takes the handler's class of work: a NORMAL
// handler on a context whose only threads take REALTIME work, and a REALTIME handler on one whose
// only threads take NORMAL work, fail at once (ANIRA_ERROR_INVALID_STATE), never after a wait.
TEST(AbiJobAdmission, WithoutAThreadOfTheHandlersClassThePrepareFailsAtOnce) {
    struct Case {
        Context::Groups m_groups;
        anira_scheduling m_policy;
        anira_scheduling m_other;
        bool m_idle_normal_host;  ///< a host thread of ANIRA_THREAD_NORMAL that runs no loop
        const char* m_work;
    };
    for (const Case& the_case :
         {Case{.m_groups = {.m_realtime = 1, .m_normal = 0},
               .m_policy = ANIRA_SCHEDULING_NORMAL,
               .m_other = ANIRA_SCHEDULING_REALTIME,
               .m_idle_normal_host = false,
               .m_work = "NORMAL work"},
          Case{.m_groups = {.m_realtime = 0, .m_normal = 1},
               .m_policy = ANIRA_SCHEDULING_REALTIME,
               .m_other = ANIRA_SCHEDULING_NORMAL,
               .m_idle_normal_host = false,
               .m_work = "REALTIME work"},
          // The realtime threads take NORMAL work beside REALTIME work (the normal group SHARED),
          // but a host's normal-only thread routes NORMAL units to the NORMAL semaphore, and it
          // runs no loop: nobody would take the pass's inference.
          Case{.m_groups = {.m_realtime = 1, .m_normal = ANIRA_THREADS_SHARED},
               .m_policy = ANIRA_SCHEDULING_NORMAL,
               .m_other = ANIRA_SCHEDULING_REALTIME,
               .m_idle_normal_host = true,
               .m_work = "NORMAL work"}}) {
        SCOPED_TRACE(testing::Message()
                     << the_case.m_work
                     << (the_case.m_idle_normal_host ? ", an idle normal host" : ""));
        // The core's thread groups are its first context's: none left from an earlier test.
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(the_case.m_groups);
        // A handler of the other class (no deadline, no pass) starts the other group's threads.
        const Rig other(context,
                        stream_model(),
                        contract_of(ANIRA_LATE_DROP, std::nullopt, the_case.m_other));
        ASSERT_EQ(other.m_status, ANIRA_OK) << other.m_handler.m_err.message;
        ASSERT_GT(anira::scheduler::InferenceThread::get_num_loops(), 0U);
        anira_inference_thread* host = nullptr;
        if (the_case.m_idle_normal_host) {
            anira_error err = ANIRA_ERROR_INIT;
            ASSERT_EQ(
                anira_inference_thread_create(context.m_context, ANIRA_THREAD_NORMAL, &host, &err),
                ANIRA_OK)
                << err.message;
        }
        CostEngine engine;
        Handler handler(context, stream_model(), custom_candidates(), {}, engine.engine());
        const auto started = std::chrono::steady_clock::now();
        EXPECT_EQ(prepare_or_abort(
                      handler,
                      contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), the_case.m_policy)),
                  ANIRA_ERROR_INVALID_STATE);
        EXPECT_NE(std::string(handler.m_err.message).find(the_case.m_work), std::string::npos)
            << handler.m_err.message;
        EXPECT_LT(std::chrono::steady_clock::now() - started, std::chrono::seconds(5))
            << "at once, not after a wait";
        EXPECT_EQ(engine.m_calls.load(), 0);
        if (host != nullptr) { anira_inference_thread_destroy(host); }
    }
}

// A warm-up inference a thread took runs to its end there, whatever the route of the class's units
// does meanwhile: a NORMAL handler's pass runs on the realtime threads (the normal group SHARED);
// while its first inference is held in the engine, a host thread of ANIRA_THREAD_NORMAL is made, so
// NORMAL units go to the NORMAL semaphore, where nobody is in a loop yet. The pass waits for the
// taken inference instead of failing; the host thread then runs its loop and takes the rest.
TEST(AbiJobAdmission, ATakenWarmUpInferenceRunsToItsEndWhenTheRouteMoves) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = ANIRA_THREADS_SHARED});
    CostEngine engine;
    engine.m_open.store(false);
    Handler handler(context, stream_model(), custom_candidates(), {}, engine.engine());
    std::future<anira_status> preparing = std::async(std::launch::async, [&handler] {
        return handler.prepare(
            contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), ANIRA_SCHEDULING_NORMAL));
    });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (engine.m_in_process.load() == 0 && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (engine.m_in_process.load() == 0) {
        engine.m_open.store(true);
        static_cast<void>(result_or_abort(preparing));
        FAIL() << "the pass's first inference never reached the engine";
    }
    // The route moves while the taken inference is held, and the pass looks at it meanwhile.
    anira_inference_thread* host = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    if (anira_inference_thread_create(context.m_context, ANIRA_THREAD_NORMAL, &host, &err) !=
        ANIRA_OK) {
        // The prepare is let go first: the future's destructor would wait for it.
        engine.m_open.store(true);
        static_cast<void>(result_or_abort(preparing));
        FAIL() << err.message;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // The premise: no thread that takes NORMAL work alone is in a loop yet (the host thread's
    // object exists, its loop not started), while the taken inference is held.
    EXPECT_EQ(anira::scheduler::InferenceThread::get_num_normal_only_loops(), 0U);
    EXPECT_EQ(engine.m_in_process.load(), 1);
    std::thread loop([host] { anira_inference_thread_run_loop(host); });
    while (anira::scheduler::InferenceThread::get_num_normal_only_loops() == 0 &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    engine.m_open.store(true);
    const anira_status status = result_or_abort(preparing);
    anira_inference_thread_stop(host);
    loop.join();
    anira_inference_thread_destroy(host);
    EXPECT_EQ(status, ANIRA_OK) << handler.m_err.message;
    EXPECT_GE(engine.m_calls.load(), 2) << "the host thread ran the pass's later inferences";
}

// The only thread that takes the handler's class leaves its loop while the pass's inference waits
// behind another handler's job on it: the prepare fails (ANIRA_ERROR_INVALID_STATE, its threads
// lost) and its quiesce pops the reference left on the ring, which names no job, unrun.
TEST(AbiJobAdmission, APassWhoseThreadsLeaveFailsThePrepare) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(Context::Groups{.m_realtime = 0, .m_normal = 0});
    anira_inference_thread* host = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &host, &err),
              ANIRA_OK)
        << err.message;
    std::thread loop([host] { anira_inference_thread_run_loop(host); });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (anira::scheduler::InferenceThread::get_num_loop_active() == 0 &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(anira::scheduler::InferenceThread::get_num_loop_active(), 0U);

    // A job that holds the one thread inside its engine.
    Rig blocker(context, fixed_buffer_model(), contract_of(ANIRA_LATE_FINISH, std::nullopt));
    ASSERT_EQ(blocker.m_status, ANIRA_OK) << blocker.m_handler.m_err.message;
    blocker.m_engine.m_open.store(false);
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket held = submit(blocker.get(), in.row(), out.row(), -1.0, nullptr);
    while (blocker.m_engine.m_in_process.load() == 0 && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(blocker.m_engine.m_in_process.load(), 1) << "the thread runs the held job";

    // The prepare under a contract deadline: its first warm-up reference queues behind the job.
    CostEngine engine;
    Handler measured(context, stream_model(), custom_candidates(), {}, engine.engine());
    std::future<anira_status> preparing = std::async(std::launch::async, [&] {
        return measured.prepare(contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    });
    const auto queued = [] {
        for (const std::shared_ptr<anira::SessionElement>& session : anira::Core::get_sessions()) {
            if (session->has_jobs() && !session->m_actor.empty()) { return true; }
        }
        return false;
    };
    while (!queued() && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_TRUE(queued()) << "the warm-up's reference waits on its ring";
    // The thread is asked to leave its loop, then let go: it ends the held job and leaves (or
    // runs one warm-up inference first; the next one finds no thread).
    anira_inference_thread_stop(host);
    blocker.m_engine.m_open.store(true);
    const anira_status status = result_or_abort(preparing);
    loop.join();
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(std::string(measured.m_err.message).find("lost its inference threads"),
              std::string::npos)
        << measured.m_err.message;
    EXPECT_LE(engine.m_calls.load(), 1);
    EXPECT_EQ(anira_handler_ticket_status(blocker.get(), held), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(blocker.get(), held);
    anira_inference_thread_destroy(host);
}

#ifdef ENABLE_LOGGING
// The prepare says at Warning what a row's verdict says: a plan one window of which takes the
// deadline or more, and a dynamic plan that gets no figure.
TEST(AbiJobAdmission, ThePrepareWarnsOfAnInfeasibleDeadlineAndOfADynamicPlan) {
    anira_test::RecordCollector collector;
    const Context context(k_one_each, ANIRA_LOG_WARNING);
    const Rig slow(context,
                   stream_model(),
                   contract_of(ANIRA_LATE_DROP, std::chrono::milliseconds(5)),
                   std::chrono::milliseconds(20));
    ASSERT_EQ(slow.m_status, ANIRA_OK) << slow.m_handler.m_err.message;
    const Rig dynamic(context,
                      dynamic_buffer_model(),
                      contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(dynamic.m_status, ANIRA_OK) << dynamic.m_handler.m_err.message;
    anira_drain_log();
    EXPECT_TRUE(collector.wait_for("not real-time; the prepare stands", "native"));
    EXPECT_TRUE(
        collector.wait_for("the plans are dynamic (input slot 0 'in' runs windows of [1, "
                           "4096])",
                           "native"));
}
#endif

#ifdef USE_ONNXRUNTIME
// A plan whose output's extent the model decides (ANIRA_DATA_DEPENDENT) is dynamic too: no figure,
// its row unmeasured under a contract deadline, and its job runs.
TEST(AbiJobAdmission, ADataDependentOutputMakesThePlanDynamic) {
    const Context context(k_one_each);
    ModelConfig model;
    const std::span<const std::byte> bytes(
        reinterpret_cast<const std::byte*>(anira_test::k_zero_positions_onnx.data()),  // NOLINT
        anira_test::k_zero_positions_onnx.size());
    model.add_model_bytes(ANIRA_ENGINE_ONNXRUNTIME, bytes);
    TensorSpec data("data", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    data.axis(0, ANIRA_AXIS_ANY, 16);
    model.input(data);
    TensorSpec indices("indices", ANIRA_DTYPE_I64, ANIRA_ROLE_BUFFER);
    indices.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT);
    model.output(indices);
    const std::vector<anira_backend_id> onnxruntime{{.struct_size = sizeof(anira_backend_id),
                                                     .engine = ANIRA_ENGINE_ONNXRUNTIME,
                                                     .provider = ANIRA_PROVIDER_CPU,
                                                     .engine_id = nullptr}};
    Handler handler(context, model, onnxruntime);
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60))), ANIRA_OK)
        << handler.m_err.message;
    const anira_plan_info row = row_of(handler.m_handler);
    EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(row.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
    std::array<float, 16> in{};
    in.fill(1.0F);
    in[3] = 0.0F;
    std::array<int64_t, 4> positions{};
    positions.fill(-1);
    anira_tensor input{};
    const std::array<int64_t, 1> input_shape{16};
    anira_tensor_init_host(&input, in.data(), ANIRA_DTYPE_F32, 1, input_shape.data());
    anira_tensor output{};
    const std::array<int64_t, 2> capacity{1, 4};
    anira_tensor_init_host(&output, positions.data(), ANIRA_DTYPE_I64, 2, capacity.data());
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &input,
                                   1,
                                   &output,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(positions[0], 3);
    anira_handler_ticket_close(handler.m_handler, ticket);
}
#endif

// ============================================================================================
// An add under a contract deadline (#356)
// ============================================================================================

namespace {

using anira_test::job_factors::FactorEngine;

/// A handler over one variant of the factor engine (job_factors.h: a gain of 2), Streamed jobs in
/// windows of k_hop, or, `streamed` false, Buffer jobs of a flexible window (a dynamic form),
/// prepared under `contract`. add() adds a variant of another gain beside it.
class AddRig {
public:
    AddRig(const Context& context,
           const ContractHandle& contract,
           bool streamed = true,
           const anira_processor_desc* processor = nullptr)
        : m_streamed(streamed) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        anira_custom_engine* const engine =
            anira_test::job_factors::make_factor_engine(m_engine,
                                                        anira_test::job_factors::k_engine);
        anira_test::add_engine(m_pipeline, engine);
        anira_custom_engine_destroy(engine);
        const ModelConfig first = model_of("2");
        const std::array<const anira_model_config*, 1> variants{first.native()};
        const std::array<anira_backend_id, 1> candidates{
            anira_test::job_factors::candidate(anira_test::job_factors::k_engine)};
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               variants.data(),
                                               static_cast<uint32_t>(variants.size()),
                                               candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &err),
                  ANIRA_OK)
            << err.message;
        if (processor != nullptr) {
            EXPECT_EQ(anira_pipeline_add_processor(m_pipeline, processor, &err), ANIRA_OK)
                << err.message;
        }
        EXPECT_EQ(anira_handler_create(context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
        m_status = anira_handler_prepare(m_handler, contract.native(), &err);
        m_message = err.message;
    }
    ~AddRig() {
        m_engine.m_gate_open.store(true);  // a failed test leaves a call at the gate
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    AddRig(const AddRig&) = delete;
    AddRig& operator=(const AddRig&) = delete;
    AddRig(AddRig&&) = delete;
    AddRig& operator=(AddRig&&) = delete;

    anira_handler* get() const noexcept { return m_handler; }

    /// The model of the gain `factor` in this rig's form.
    ModelConfig model_of(const char* factor) const {
        return m_streamed ? anira_test::job_factors::streamed_factor_model(factor, k_hop)
                          : anira_test::job_factors::factor_model(factor);
    }

    /// Adds a variant of the gain `factor`: the call's status, the variant's index in `variant`.
    anira_status add(const char* factor, uint32_t& variant) {
        const ModelConfig model = model_of(factor);
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status =
            anira_handler_add_variant(m_handler, model.native(), &variant, &err);
        m_message = err.message;
        return status;
    }

    /// The row of plan `plan` in the handler's report.
    anira_plan_info row(uint32_t plan) const {
        const anira_plan_report* report = anira_handler_plan_report(m_handler);
        EXPECT_NE(report, nullptr);
        uint32_t count = 0;
        if (report == nullptr ||
            anira_plan_report_plans(report, sizeof(anira_plan_info), &count, nullptr) != ANIRA_OK ||
            plan >= count) {
            ADD_FAILURE() << "no row " << plan;
            return ANIRA_PLAN_INFO_INIT;
        }
        std::vector<anira_plan_info> rows(count, ANIRA_PLAN_INFO_INIT);
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
                  ANIRA_OK);
        return rows.at(plan);
    }

    FactorEngine m_engine;  ///< before the handler, which goes first
    anira_status m_status = ANIRA_OK;
    std::string m_message;

private:
    bool m_streamed;
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
};

/// Job options of a Streamed job (no head trim, no tail flush) that chooses `variant`.
class VariantOptions {
public:
    explicit VariantOptions(uint32_t variant) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        const int64_t trim = 0;
        EXPECT_EQ(anira_job_options_set_head_trim(m_options, 1, &trim), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_tail_flush(m_options, 0U), ANIRA_OK);
        m_variant.variant = variant;
        EXPECT_EQ(anira_job_options_set_ext(m_options, &m_variant.header), ANIRA_OK);
    }
    ~VariantOptions() { anira_job_options_destroy(m_options); }
    VariantOptions(const VariantOptions&) = delete;
    VariantOptions& operator=(const VariantOptions&) = delete;
    VariantOptions(VariantOptions&&) = delete;
    VariantOptions& operator=(VariantOptions&&) = delete;

    const anira_job_options* get() const noexcept { return m_options; }

private:
    anira_ext_job_variant m_variant = ANIRA_EXT_JOB_VARIANT_INIT;
    anira_job_options* m_options = nullptr;
};

}  // namespace

// Under a contract deadline an add warms its new plans up as the prepare does (D17), both
// classes: the added variant's engine runs during the call (the pass, on the threads of the
// handler's class), the new row reports the figure (10 s, stood in for the measured one), its
// real-time factor over the 60 s deadline and the prepared row's verdict, and admission reads
// the figure for the jobs that choose the variant: one of 5 windows due 30 s ahead is cancelled
// at admission, one of a single window is admitted and done.
TEST(AbiJobAdmission, AnAddUnderAContractDeadlineWarmsUpItsPlans) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        // No figure of the model left in the core's index by an earlier test: the add measures.
        ASSERT_TRUE(anira_test::fresh_core());
        const FigureSeam seam(10000.0);
        const Context context(k_one_each);
        AddRig rig(context, contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
        EXPECT_EQ(rig.m_engine.calls_of(5), 0);
        uint32_t variant = 0;
        ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
        EXPECT_EQ(variant, 1U);
        EXPECT_GE(rig.m_engine.calls_of(5), 1) << "the add's pass ran the new plan";
        const int warm_up_calls = rig.m_engine.calls_of(5);
        const anira_plan_info prepared = rig.row(0);
        const anira_plan_info added = rig.row(1);
        EXPECT_EQ(added.variant, 1U);
        EXPECT_NE(added.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
        EXPECT_GE(added.warmup_iterations, 1U);
        EXPECT_DOUBLE_EQ(added.measured_ms, 10000.0);
        EXPECT_DOUBLE_EQ(added.budget_ms, 10000.0);
        EXPECT_DOUBLE_EQ(added.rt_factor, 10000.0 / 60000.0);
        EXPECT_EQ(added.rt_parallel, 1U);
        EXPECT_NE(added.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
        EXPECT_EQ(added.rt_verdict, prepared.rt_verdict) << "the prepare's verdict rules";

        const VariantOptions chooses(variant);
        constexpr size_t k_windows = 5;
        AlignedFloats in(k_windows * k_hop);
        fill_input(in);
        AlignedFloats refused_out(k_windows * k_hop, -1.0F);
        const anira_ticket refused =
            submit(rig.get(), in.row(), refused_out.row(), anira_now_ms() + 30000.0, chooses.get());
        ASSERT_EQ(wait_ended(rig.get(), refused), ANIRA_TICKET_CANCELLED);
        const anira_error error = error_of(rig.get(), refused);
        EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
        EXPECT_NE(std::string(error.message).find("at admission"), std::string::npos)
            << error.message;
        EXPECT_EQ(rig.m_engine.calls_of(5), warm_up_calls) << "no window of it ran";
        AlignedFloats one(k_hop);
        fill_input(one);
        AlignedFloats admitted_out(k_hop, -1.0F);
        const anira_ticket admitted = submit(rig.get(),
                                             one.row(),
                                             admitted_out.row(),
                                             anira_now_ms() + 30000.0,
                                             chooses.get());
        ASSERT_EQ(wait_ended(rig.get(), admitted), ANIRA_TICKET_DONE);
        EXPECT_EQ(admitted_out[0], one[0] * 5.0F) << "it ran on the added variant";
        anira_handler_ticket_close(rig.get(), refused);
        anira_handler_ticket_close(rig.get(), admitted);
    }
}

// Without a contract deadline an add measures nothing, as the prepare does: the new row stays
// ANIRA_RT_UNMEASURED, and the variant's engine is not called by the add.
TEST(AbiJobAdmission, AnAddWithoutAContractDeadlineRunsNoPass) {
    const Context context(k_one_each);
    AddRig rig(context, contract_of(ANIRA_LATE_DROP, std::nullopt));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(5), 0) << "no pass";
    const anira_plan_info added = rig.row(1);
    EXPECT_EQ(added.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
    EXPECT_EQ(added.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
}

// A dynamic form's add under a contract deadline measures nothing either: its plans get no
// figure, their rows stay ANIRA_RT_UNMEASURED.
TEST(AbiJobAdmission, AnAddOfADynamicFormRunsNoPass) {
    const Context context(k_one_each);
    AddRig rig(context,
               contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)),
               /*streamed=*/false);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(5), 0) << "no pass";
    EXPECT_EQ(rig.row(1).rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
}

// An add whose model a prepare has measured reuses that figure (ANIRA_WARMUP_OUTCOME_REUSED),
// as a second prepare of the model does: a handler prepared over the gain of 5 measured it, and
// the add of that model to another handler runs no inference of it.
TEST(AbiJobAdmission, AnAddReusesTheFigureAPrepareMeasured) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(k_one_each);
    const ContractHandle contract = contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60));
    AddRig rig(context, contract);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const ModelConfig five = rig.model_of("5");
    FactorEngine engine;
    anira_custom_engine* const custom =
        anira_test::job_factors::make_factor_engine(engine, anira_test::job_factors::k_engine);
    const std::array<anira_backend_id, 1> candidates{
        anira_test::job_factors::candidate(anira_test::job_factors::k_engine)};
    Handler measuring(context, five, candidates, {}, custom);
    anira_custom_engine_destroy(custom);
    ASSERT_EQ(measuring.prepare(contract), ANIRA_OK) << measuring.m_err.message;
    ASSERT_GE(engine.calls_of(5), 1) << "the other handler's prepare measured the model";
    const int measured_calls = engine.calls_of(5);
    uint32_t variant = 0;
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(5), 0) << "the add reused the figure";
    EXPECT_EQ(engine.calls_of(5), measured_calls) << "on either handler's engine";
    const anira_plan_info added = rig.row(1);
    EXPECT_EQ(added.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_NE(added.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
}

// The add's pass calls no processor, so an added plan's figure is its engine's pass plus what the
// processor's two inference hooks took at the prepare, as the Hard add's: its row marks the hook
// times an estimate, the prepared row's own, and its figure holds them (a lower bound: the
// hooks spin for a known time).
TEST(AbiJobAdmission, AnAddedPlansFigureCountsTheProcessorsHooks) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_processor_desc processor =
        anira_test::spinning_processor("org.example.job_admission_spinning_hooks");
    const Context context(k_one_each);
    AddRig rig(context,
               contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)),
               /*streamed=*/true,
               &processor);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const anira_plan_info prepared = rig.row(0);
    ASSERT_EQ(prepared.hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_MEASURED));
    ASSERT_GE(prepared.before_inference_ms, static_cast<double>(anira_test::k_spin_before_ms));
    ASSERT_GE(prepared.after_inference_ms, static_cast<double>(anira_test::k_spin_after_ms));
    uint32_t variant = 0;
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_GE(rig.m_engine.calls_of(5), 1) << "the add's own pass";
    const anira_plan_info added = rig.row(1);
    EXPECT_EQ(added.hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_ESTIMATED));
    EXPECT_DOUBLE_EQ(added.before_inference_ms, prepared.before_inference_ms);
    EXPECT_DOUBLE_EQ(added.after_inference_ms, prepared.after_inference_ms);
    EXPECT_GE(added.measured_ms, added.before_inference_ms + added.after_inference_ms)
        << "the figure holds the hooks' times";
    EXPECT_DOUBLE_EQ(added.rt_factor, added.measured_ms / 60000.0);
}

namespace {

/// Waits until `counter` reaches `count` (10 s at most); whether it did.
bool reaches(const std::atomic<int>& counter, int count) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (counter.load() < count) {
        if (std::chrono::steady_clock::now() >= until) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

}  // namespace

// The add's pass beside a playing job, both classes: the one thread of the handler's class runs a
// job of the playing variant, held at the gate, and another queues behind it; the add waits for
// that thread (the pass's inference queues as a job's would), returns once the held inference let
// it go, and the playing jobs end DONE. Its build session leaves the core with the call.
TEST(AbiJobAdmission, AnAddsPassRunsBesideThePlayingJobs) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(k_one_each);
        AddRig rig(context, contract_of(ANIRA_LATE_FINISH, std::chrono::seconds(60), policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
        const int sessions = anira::Core::get_num_sessions();
        const Options streamed(/*streamed=*/true);
        AlignedFloats in(k_hop);
        fill_input(in);
        AlignedFloats held_out(k_hop, -1.0F);
        AlignedFloats queued_out(k_hop, -1.0F);
        rig.m_engine.m_gated_factor.store(2);
        rig.m_engine.m_gate_open.store(false);
        const anira_ticket held = submit(rig.get(), in.row(), held_out.row(), -1.0, streamed.get());
        ASSERT_TRUE(reaches(rig.m_engine.m_at_gate, 1)) << "the class's one thread is busy";
        const anira_ticket queued =
            submit(rig.get(), in.row(), queued_out.row(), -1.0, streamed.get());

        std::future<anira_status> adding = std::async(std::launch::async, [&rig] {
            uint32_t variant = 0;
            return rig.add("5", variant);
        });
        EXPECT_EQ(adding.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout)
            << "the pass waits for the class's thread";
        rig.m_engine.m_gate_open.store(true);
        ASSERT_EQ(result_or_abort(adding), ANIRA_OK) << rig.m_message;
        EXPECT_GE(rig.m_engine.calls_of(5), 1) << "the pass ran";
        ASSERT_EQ(wait_ended(rig.get(), held), ANIRA_TICKET_DONE);
        ASSERT_EQ(wait_ended(rig.get(), queued), ANIRA_TICKET_DONE);
        EXPECT_EQ(held_out[0], in[0] * 2.0F);
        EXPECT_EQ(queued_out[0], in[0] * 2.0F);
        EXPECT_EQ(anira::Core::get_num_sessions(), sessions) << "the build's session went";
        const anira_job_counts counts = counts_of(rig.get());
        EXPECT_EQ(counts.submitted, 2U) << "the pass's inferences are no jobs of the handler";
        EXPECT_EQ(counts.done, 2U);
        EXPECT_EQ(counts.pending, 0U);
        EXPECT_EQ(counts.open, 2U);
        anira_handler_ticket_close(rig.get(), held);
        anira_handler_ticket_close(rig.get(), queued);
    }
}

// An add whose pass finds no thread of the handler's class inside its loop fails at once with
// ANIRA_ERROR_INVALID_STATE, naming the new plan by the handler's index and the build's, and
// leaves the handler as it was: no inference of the added model, the report's one row, the
// core's sessions as before (the build's went with the call).
TEST(AbiJobAdmission, AnAddWithoutAThreadOfTheClassFailsAndLeavesTheHandler) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(Context::Groups{.m_realtime = 0, .m_normal = 0});
    anira_inference_thread* host = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &host, &err),
              ANIRA_OK)
        << err.message;
    std::thread loop([host] { anira_inference_thread_run_loop(host); });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (anira::scheduler::InferenceThread::get_num_loop_active() == 0 &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_GT(anira::scheduler::InferenceThread::get_num_loop_active(), 0U);
    {
        AddRig rig(context, contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
        // The one thread leaves its loop: the add's pass finds none.
        anira_inference_thread_stop(host);
        loop.join();
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
        const int sessions = anira::Core::get_num_sessions();
        uint32_t variant = 0;
        EXPECT_EQ(rig.add("5", variant), ANIRA_ERROR_INVALID_STATE);
        EXPECT_NE(rig.m_message.find("the warm-up of the new plan 1 (plan 0 of the call's own "
                                     "session)"),
                  std::string::npos)
            << rig.m_message;
        EXPECT_EQ(rig.m_engine.calls_of(5), 0);
        uint32_t rows = 0;
        const anira_plan_report* report = anira_handler_plan_report(rig.get());
        ASSERT_NE(report, nullptr);
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &rows, nullptr),
                  ANIRA_OK);
        EXPECT_EQ(rows, 1U) << "the handler as it was";
        EXPECT_EQ(anira::Core::get_num_sessions(), sessions) << "the build's session went";
    }
    anira_inference_thread_destroy(host);
}

// An add whose model a prepare measured with the same processor's inference hooks reuses that
// figure, hooks and all (ANIRA_WARMUP_OUTCOME_REUSED, ANIRA_HOOK_SOURCE_REUSED), as the Hard add
// asks the key with the hooks first: another handler of the same processor measured the model at
// its prepare, and the add runs no inference of it.
TEST(AbiJobAdmission, AnAddReusesAFigureMeasuredWithTheSameHooks) {
    ASSERT_TRUE(anira_test::fresh_core());
    const anira_processor_desc processor =
        anira_test::spinning_processor("org.example.job_admission_reused_hooks");
    const Context context(k_one_each);
    const ContractHandle contract = contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60));
    AddRig rig(context, contract, /*streamed=*/true, &processor);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const ModelConfig five = rig.model_of("5");
    FactorEngine engine;
    anira_custom_engine* const custom =
        anira_test::job_factors::make_factor_engine(engine, anira_test::job_factors::k_engine);
    const std::array<anira_backend_id, 1> candidates{
        anira_test::job_factors::candidate(anira_test::job_factors::k_engine)};
    const std::array<anira_processor_desc, 1> processors{processor};
    Handler measuring(context, five, candidates, processors, custom);
    anira_custom_engine_destroy(custom);
    ASSERT_EQ(measuring.prepare(contract), ANIRA_OK) << measuring.m_err.message;
    ASSERT_GE(engine.calls_of(5), 1) << "the other handler's prepare measured the model";
    const int measured_calls = engine.calls_of(5);
    uint32_t variant = 0;
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(rig.m_engine.calls_of(5), 0) << "the add reused the figure";
    EXPECT_EQ(engine.calls_of(5), measured_calls);
    const anira_plan_info added = rig.row(1);
    EXPECT_EQ(added.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED));
    EXPECT_EQ(added.hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_REUSED));
    EXPECT_GE(added.before_inference_ms, static_cast<double>(anira_test::k_spin_before_ms));
}

// An add whose warm-up inference fails fails with ANIRA_ERROR_ENGINE, naming the new plan, and
// leaves the handler as it was: the report's one row, the core's sessions as before, a job of the
// playing variant runs; the same add goes through once the engine runs.
TEST(AbiJobAdmission, AnAddWhoseWarmUpInferenceFailsLeavesTheHandler) {
    // No figure of the model left in the core's index by an earlier test: the add measures.
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(k_one_each);
    AddRig rig(context, contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const int sessions = anira::Core::get_num_sessions();
    rig.m_engine.m_failing_factor.store(5);
    uint32_t variant = 0;
    EXPECT_EQ(rig.add("5", variant), ANIRA_ERROR_ENGINE);
    EXPECT_NE(rig.m_message.find("the warm-up of the new plan 1 (plan 0 of the call's own "
                                 "session)"),
              std::string::npos)
        << rig.m_message;
    uint32_t rows = 0;
    const anira_plan_report* report = anira_handler_plan_report(rig.get());
    ASSERT_NE(report, nullptr);
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &rows, nullptr), ANIRA_OK);
    EXPECT_EQ(rows, 1U) << "the handler as it was";
    EXPECT_EQ(anira::Core::get_num_sessions(), sessions) << "the build's session went";
    const Options streamed(/*streamed=*/true);
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket ticket = submit(rig.get(), in.row(), out.row(), -1.0, streamed.get());
    ASSERT_EQ(wait_ended(rig.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(out[0], in[0] * 2.0F);
    anira_handler_ticket_close(rig.get(), ticket);
    rig.m_engine.m_failing_factor.store(0);
    ASSERT_EQ(rig.add("5", variant), ANIRA_OK) << rig.m_message;
    EXPECT_EQ(variant, 1U);
}

#ifdef ENABLE_LOGGING
// The add says at Warning what its rows say, as the prepare does: a new plan one window of which
// takes the deadline or more (the figure stood in), and a dynamic form whose plans get no figure.
TEST(AbiJobAdmission, TheAddWarnsOfAnInfeasibleDeadlineAndOfADynamicForm) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const FigureSeam seam(10000.0);
    const Context context(k_one_each, ANIRA_LOG_WARNING);
    AddRig slow(context, contract_of(ANIRA_LATE_DROP, std::chrono::seconds(5)));
    ASSERT_EQ(slow.m_status, ANIRA_OK) << slow.m_message;
    AddRig dynamic(context,
                   contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)),
                   /*streamed=*/false);
    ASSERT_EQ(dynamic.m_status, ANIRA_OK) << dynamic.m_message;
    uint32_t variant = 0;
    ASSERT_EQ(slow.add("5", variant), ANIRA_OK) << slow.m_message;
    ASSERT_EQ(dynamic.add("5", variant), ANIRA_OK) << dynamic.m_message;
    anira_drain_log();
    EXPECT_TRUE(collector.wait_for("anira_handler_add_variant: plan 1", "native"));
    EXPECT_TRUE(collector.wait_for("not real-time; the add stands", "native"));
    EXPECT_TRUE(collector.wait_for(
        "anira_handler_add_variant: Async: no warm-up, no figure: the plans are dynamic",
        "native"));
}
#endif

#ifdef ENABLE_LOGGING
// The add's closing Info record says whether it measured: against the contract's deadline, not
// for a dynamic form, not without a contract deadline.
TEST(AbiJobAdmission, TheAddSaysWhetherItMeasured) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const Context context(k_one_each, ANIRA_LOG_INFO);
    AddRig measured(context, contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    AddRig dynamic(context,
                   contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)),
                   /*streamed=*/false);
    AddRig without(context, contract_of(ANIRA_LATE_DROP, std::nullopt));
    for (AddRig* rig : {&measured, &dynamic, &without}) {
        ASSERT_EQ(rig->m_status, ANIRA_OK) << rig->m_message;
        uint32_t variant = 0;
        ASSERT_EQ(rig->add("5", variant), ANIRA_OK) << rig->m_message;
    }
    anira_drain_log();
    EXPECT_TRUE(
        collector.wait_for("beside the jobs in flight; measured against the contract's "
                           "deadline",
                           "native"));
    EXPECT_TRUE(
        collector.wait_for("beside the jobs in flight; unmeasured (dynamic plans)", "native"));
    EXPECT_TRUE(collector.wait_for("beside the jobs in flight; unmeasured (no contract deadline)",
                                   "native"));
}
#endif
