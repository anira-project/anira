// The warm-up pass and admission of Async jobs (#355; D17). Under a contract deadline the prepare
// measures each fixed-shape plan on the thread group that runs the handler's class: its row
// reports the figure (one window's inference), its real-time factor over the relative deadline and
// the verdict, and the prepare stands for any figure. Under ANIRA_LATE_DROP a job whose plan has a
// figure is cancelled when a thread is about to start its first window if now + figure *
// ceil(windows / parallel) lies past its deadline: CANCELLED, ANIRA_ERROR_DEADLINE with the
// numbers, no window run. A dynamic plan (its jobs set their extents) gets no figure and is
// cancelled at chunk boundaries only.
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
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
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
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "handler_support.h"
#include "scheduler/JobTable.h"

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
    anira_plan_info row() const {
        anira_plan_info info = ANIRA_PLAN_INFO_INIT;
        const anira_plan_report* report = anira_handler_plan_report(get());
        EXPECT_NE(report, nullptr);
        if (report == nullptr) { return info; }
        uint32_t count = 1;
        EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, &info),
                  ANIRA_OK);
        return info;
    }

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
    static double answer(void* context, uint32_t /*plan*/, double /*measured_ms*/) {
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

// The pass runs on the thread group that runs the handler's class: a context whose realtime
// group has no threads warms a NORMAL handler up on its normal threads.
TEST(AbiJobAdmission, TheWarmUpRunsOnTheThreadsOfTheHandlersClass) {
    const Context context(Context::Groups{.m_realtime = 0, .m_normal = 1});
    const Rig rig(context,
                  stream_model(),
                  contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), ANIRA_SCHEDULING_NORMAL));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_GE(rig.m_warm_up_calls, 1);
    EXPECT_NE(rig.row().rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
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

// A job of 5 windows whose plan's figure is 1000 ms (stood in for the measured one), parallel 1,
// due 3 s after its submit: 5 rounds of 1000 ms end 2 s past the deadline at the earliest, so a
// thread about to start its first window cancels it: CANCELLED, ANIRA_ERROR_DEADLINE with the
// numbers (the windows, parallel, the rounds, the figure, how far past the deadline the estimate
// ends, the deadline), no window run, the engine not called past the warm-up, counted cancelled.
// Both classes.
TEST(AbiJobAdmission, AnAdmissionCancelCarriesTheNumbers) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const FigureSeam seam(1000.0);
        const Context context(k_one_each);
        const Rig rig(context,
                      stream_model(),
                      contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60), policy));
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        EXPECT_DOUBLE_EQ(rig.row().measured_ms, 1000.0);
        constexpr size_t k_windows = 5;
        AlignedFloats in(k_windows * k_hop);
        fill_input(in);
        AlignedFloats out(k_windows * k_hop, -1.0F);
        const Options options(/*streamed=*/true);
        const double deadline = anira_now_ms() + 3000.0;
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
                               "figure 1000.000 ms"),
                  std::string::npos)
            << message;
        EXPECT_NE(message.find("(" + ms_text(deadline) + " ms on anira_now_ms)"), std::string::npos)
            << message;
        // now + 5000 - (submit + 3000): at least 2000 ms past, the job's start lies after its
        // submit.
        EXPECT_GE(number_after(message, "would end "), 2000.0) << message;
        const anira_job_counts counts = counts_of(rig.get());
        EXPECT_EQ(counts.cancelled, 1U);
        EXPECT_EQ(counts.done, 0U);
        anira_handler_ticket_close(rig.get(), ticket);
    }
}

// The estimate counts the windows that run at once: 5 windows at parallel 2 are ceil(5 / 2) = 3
// rounds of the figure. Due 2.5 s after its submit, the job is cancelled (3 s); due 4 s after, it
// is admitted and runs (at parallel 1 its 5 s would have been refused).
TEST(AbiJobAdmission, AdmissionCountsTheWindowsThatRunAtOnce) {
    const FigureSeam seam(1000.0);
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
        submit(rig.get(), in.row(), refused_out.row(), anira_now_ms() + 2500.0, options.get());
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
        submit(rig.get(), in.row(), admitted_out.row(), anira_now_ms() + 4000.0, options.get());
    ASSERT_EQ(wait_ended(rig.get(), admitted), ANIRA_TICKET_DONE);
    for (size_t n = 0; n < admitted_out.size(); ++n) {
        ASSERT_EQ(admitted_out[n], in[n]) << "sample " << n;
    }
    anira_handler_ticket_close(rig.get(), refused);
    anira_handler_ticket_close(rig.get(), admitted);
}

// A job of one window is admitted at its start (the run's first look): one round of a 1000 ms
// figure past a deadline 500 ms ahead is cancelled, no inference; one within a deadline 3 s ahead
// runs. A job without a deadline is never estimated.
TEST(AbiJobAdmission, AJobOfOneWindowIsAdmittedAtItsStart) {
    const FigureSeam seam(1000.0);
    const Context context(k_one_each);
    const Rig rig(context, fixed_buffer_model(), contract_of(ANIRA_LATE_DROP, std::nullopt));
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    EXPECT_EQ(rig.row().rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED))
        << "no contract deadline: no figure, so no admission";
    AlignedFloats in(k_hop);
    fill_input(in);
    AlignedFloats out(k_hop, -1.0F);
    const anira_ticket unseen =
        submit(rig.get(), in.row(), out.row(), anira_now_ms() + 500.0, nullptr);
    ASSERT_EQ(wait_ended(rig.get(), unseen), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(rig.get(), unseen);

    const Rig measured(context,
                       fixed_buffer_model(),
                       contract_of(ANIRA_LATE_DROP, std::chrono::seconds(60)));
    ASSERT_EQ(measured.m_status, ANIRA_OK) << measured.m_handler.m_err.message;
    const anira_ticket refused =
        submit(measured.get(), in.row(), out.row(), anira_now_ms() + 500.0, nullptr);
    ASSERT_EQ(wait_ended(measured.get(), refused), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(measured.get(), refused);
    EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
    EXPECT_NE(std::string(error.message)
                  .find("its 1 windows, 1 at a time (parallel), 1 rounds of the plan's figure "
                        "1000.000 ms"),
              std::string::npos)
        << error.message;
    EXPECT_EQ(measured.m_engine.m_calls.load(), measured.m_warm_up_calls) << "no inference";
    const anira_ticket admitted =
        submit(measured.get(), in.row(), out.row(), anira_now_ms() + 3000.0, nullptr);
    ASSERT_EQ(wait_ended(measured.get(), admitted), ANIRA_TICKET_DONE);
    anira_handler_ticket_close(measured.get(), refused);
    anira_handler_ticket_close(measured.get(), admitted);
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
// contract deadline: no warm-up, its row unmeasured, and a job whose estimate by any figure would
// end past its deadline (the 1000 ms figure stood in for a measured one would cancel a fixed-shape
// plan's) is never cancelled at admission: due 500 ms ahead, it runs and ends DONE.
TEST(AbiJobAdmission, ADynamicPlanIsNeverCancelledAtAdmission) {
    const FigureSeam seam(1000.0);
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
        submit(rig.get(), in.row(), out.row(), anira_now_ms() + 500.0, nullptr);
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
