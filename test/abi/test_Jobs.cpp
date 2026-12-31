// The Async contract's jobs and tickets (anira/abi/ticket.h, #341): an Async prepare, submit of
// one-inference jobs (Buffer, Static and State slots), the ticket accessors, cancel, close, the
// job counts, anira's own tensors, and the Async sessions on the run lists; Async beside Hard
// (#342): the Hard reserve, parallel, the normal threads, the fair share and the semaphore rule;
// end and close (#343): ended, the waits, the on_end wake, and the job stream.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>
#include <tanh/core/threading/Thread.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <ratio>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <linux/prctl.h>  // PR_GET_NAME
#include <sys/prctl.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "../../extras/models/model_files.h"
#include "../engines/data_dependent_models.h"
#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "capi/handler.h"
#include "capi/thread_policy.h"
#include "handler_support.h"
#include "scheduler/Actor.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/JobTable.h"
#include "scheduler/Reserve.h"
#include "scheduler/SessionElement.h"
#include "scheduler/ThreadGroup.h"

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

constexpr int64_t k_window_max = 4096;

/// A Buffer tensor [1, T] of float32 whose Time extent the job sets, within [1, window_max].
TensorSpec buffer_tensor(const char* name, int64_t window_max = k_window_max, bool window = true) {
    TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    if (window) { spec.window(1, window_max, 0); }
    return spec;
}

/// The custom row with a Buffer input "in" and a Buffer output "out", both [1, T]: the identity
/// over the pass-through.
ModelConfig identity_model(uint32_t max_instances = 2, int64_t window_max = k_window_max) {
    ModelConfig model = custom_model(max_instances);
    model.input(buffer_tensor("in", window_max));
    model.output(buffer_tensor("out", window_max, /*window=*/false));
    return model;
}

/// The custom row with one Static input and one Static output of four floats: the pass-through
/// copies the one into the other.
ModelConfig static_model(uint32_t max_instances = 2) {
    ModelConfig model = custom_model(max_instances);
    model.input(anira_test::static_tensor("value", {4}));
    model.output(anira_test::static_tensor("copy", {4}));
    return model;
}

/// An Async contract under NORMAL (nice 0) with the given parallel.
ContractHandle normal_contract(uint32_t parallel) {
    anira::Async async;
    async.parallel = parallel;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_NORMAL, .value = 0};
    return ContractHandle(async);
}

/// An Async contract with the given policy, REALTIME at `priority`.
ContractHandle async_contract(uint32_t parallel = 0,
                              uint32_t max_tickets = 0,
                              int32_t priority = 50,
                              std::optional<int64_t> window_max = std::nullopt) {
    anira::Async async;
    async.parallel = parallel;
    async.max_tickets = max_tickets;
    async.window_max = window_max;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = priority};
    return ContractHandle(async);
}

// ---- the memory of a job ---------------------------------------------------------------------

/// Floats on a 64-byte boundary (the plans' buffer alignment), zeroed.
class AlignedFloats {
public:
    explicit AlignedFloats(size_t count)
        : m_count(count)
        , m_data(static_cast<float*>(
              ::operator new(std::max<size_t>(count, 1) * sizeof(float), std::align_val_t{64}))) {
        std::memset(m_data, 0, std::max<size_t>(count, 1) * sizeof(float));
    }
    ~AlignedFloats() { ::operator delete(m_data, std::align_val_t{64}); }
    AlignedFloats(const AlignedFloats&) = delete;
    AlignedFloats& operator=(const AlignedFloats&) = delete;
    AlignedFloats(AlignedFloats&&) = delete;
    AlignedFloats& operator=(AlignedFloats&&) = delete;

    float* data() noexcept { return m_data; }
    float& operator[](size_t i) noexcept { return m_data[i]; }
    std::span<float> span() noexcept { return {m_data, m_count}; }
    size_t size() const noexcept { return m_count; }

private:
    size_t m_count;
    float* m_data;
};

/// A packed host tensor [1, n] over `data`.
anira_tensor row(float* data, int64_t n) {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, n};
    anira_tensor_init_host(&tensor, data, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// A packed host tensor of the given shape over `data`.
anira_tensor of_shape(float* data, std::initializer_list<int64_t> extents) {
    anira_tensor tensor{};
    const std::vector<int64_t> shape(extents);
    anira_tensor_init_host(&tensor,
                           data,
                           ANIRA_DTYPE_F32,
                           static_cast<uint32_t>(shape.size()),
                           shape.data());
    return tensor;
}

/// The empty tensor: a slot the job leaves out.
anira_tensor empty_tensor() {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, 0};
    anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// Waits for a ticket's job to end; its status (ANIRA_TICKET_PENDING at the timeout).
anira_ticket_status wait_ended(const anira_handler* handler,
                               anira_ticket ticket,
                               std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    const auto until = std::chrono::steady_clock::now() + timeout;
    anira_ticket_status status = ANIRA_TICKET_PENDING;
    while ((status = anira_handler_ticket_status(handler, ticket)) == ANIRA_TICKET_PENDING &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return status;
}

/// The job's ticket_info.
anira_ticket_info info_of(const anira_handler* handler, anira_ticket ticket) {
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    EXPECT_EQ(anira_handler_ticket_info(handler, ticket, &info), ANIRA_OK);
    return info;
}

/// The handler's job counts.
anira_job_counts counts_of(const anira_handler* handler) {
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(handler, &counts), ANIRA_OK);
    return counts;
}

/// The pass-through behind a gate (GateEngine) that counts the calls inside process: a test that
/// closes the gate knows when a job's inference is running.
class EnteringGate : public GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        const int index = m_entered.fetch_add(1);
        if (index >= 0 && static_cast<size_t>(index) < m_order.size()) {
            m_order.at(static_cast<size_t>(index)).store(ctx.ticket);
            m_stamps.at(static_cast<size_t>(index)).store(s_clock.fetch_add(1));
        }
        m_last_ticket.store(ctx.ticket);
        m_last_entry.store(ctx.entry);
        m_last_thread.store(std::this_thread::get_id());
        return GateEngine::process(ctx);
    }

    /// Waits until `count` calls are inside process (or past it); false at the timeout.
    bool wait_entered(int count, std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
        const auto until = std::chrono::steady_clock::now() + timeout;
        while (m_entered.load() < count) {
            if (std::chrono::steady_clock::now() >= until) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    }

    std::atomic<int> m_entered{0};
    std::atomic<uint32_t> m_last_ticket{ANIRA_TICKET_INVALID};
    std::atomic<uint32_t> m_last_entry{0};
    std::atomic<std::thread::id> m_last_thread{};  ///< the thread of the last inference
    /// The tickets of the first inferences in the order they entered, and each one's stamp of a
    /// clock every gate shares (the order across handlers).
    std::array<std::atomic<uint32_t>, 32> m_order{};
    std::array<std::atomic<uint32_t>, 32> m_stamps{};
    inline static std::atomic<uint32_t> s_clock{1};
};

/// A pass-through engine with per-call lengths, behind a gate.
struct IdentityRig {
    explicit IdentityRig(uint32_t flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME) {
        m_engine.m_flags = flags;
    }
    EnteringGate m_engine;
};

/// An identity handler: the rig's engine (declared before it, so the handler goes first) over
/// identity_model() on `context`, prepared under `contract`.
struct IdentityHandler {
    IdentityHandler(const Context& context,
                    const ContractHandle& contract,
                    ModelConfig model = identity_model(),
                    std::span<const anira_processor_desc> processors = {})
        : m_handler(context, model, m_candidates, processors, m_rig.m_engine.engine()) {
        m_status = m_handler.prepare(contract);
    }
    // The gate opens before the handler's destroy waits for the running jobs.
    ~IdentityHandler() { m_rig.m_engine.m_open.store(true); }
    IdentityHandler(const IdentityHandler&) = delete;
    IdentityHandler& operator=(const IdentityHandler&) = delete;
    IdentityHandler(IdentityHandler&&) = delete;
    IdentityHandler& operator=(IdentityHandler&&) = delete;

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    IdentityRig m_rig;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

/// Submits [1, n] in to [1, n] out; the ticket, or ANIRA_TICKET_INVALID with `status` set.
anira_ticket submit_row(anira_handler* handler,
                        const anira_tensor& in,
                        const anira_tensor& out,
                        anira_status* status = nullptr,
                        const anira_job_options* options = nullptr,
                        double deadline_ms = -1.0) {
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    const anira_status result =
        anira_handler_submit(handler, &in, 1, &out, 1, options, deadline_ms, nullptr, &ticket);
    if (status != nullptr) { *status = result; }
    return ticket;
}

// ============================================================================================
// One-inference jobs
// ============================================================================================

// An identity Buffer job returns its input: the destination holds the job's elements, the
// ticket ends DONE, its info and counts say one job done, and a conforming job (packed, on the
// plans' alignment, a plan that binds the slots in place) stages nothing.
TEST(AbiJobs, AnIdentityBufferJobReturnsItsInput) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, identity_model(), candidates, {}, rig.m_engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;

    constexpr int64_t k_n = 300;
    AlignedFloats in(k_n);
    AlignedFloats out(k_n);
    for (int64_t i = 0; i < k_n; ++i) { in[i] = static_cast<float>(i) * 0.5F - 7.0F; }
    const anira_tensor input = row(in.data(), k_n);
    const anira_tensor output = row(out.data(), k_n);
    int marker = 0;
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &input,
                                   1,
                                   &output,
                                   1,
                                   nullptr,
                                   -1.0,
                                   &marker,
                                   &ticket),
              ANIRA_OK);
    EXPECT_NE(ticket, ANIRA_TICKET_INVALID);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    for (int64_t i = 0; i < k_n; ++i) { ASSERT_EQ(out[i], in[i]) << "element " << i; }

    const anira_ticket_info info = info_of(handler.m_handler, ticket);
    EXPECT_EQ(info.status, static_cast<uint32_t>(ANIRA_TICKET_DONE));
    EXPECT_EQ(info.chunks, 1U);
    EXPECT_EQ(info.chunks_done, 1U);
    EXPECT_EQ(info.input_copies, 0U);
    EXPECT_EQ(info.output_copies, 0U);
    EXPECT_GE(info.start_ms, info.submit_ms);
    EXPECT_GE(info.end_ms, info.start_ms);
    EXPECT_LT(info.deadline_ms, 0.0);
    void* user_data = nullptr;
    EXPECT_EQ(anira_handler_ticket_user_data(handler.m_handler, ticket, &user_data), ANIRA_OK);
    EXPECT_EQ(user_data, &marker);
    size_t extent = 0;
    EXPECT_EQ(anira_handler_ticket_output_extent(handler.m_handler, ticket, 0, &extent), ANIRA_OK);
    EXPECT_EQ(extent, static_cast<size_t>(k_n));

    const anira_job_counts counts = counts_of(handler.m_handler);
    EXPECT_EQ(counts.submitted, 1U);
    EXPECT_EQ(counts.done, 1U);
    EXPECT_EQ(counts.open, 1U);
    EXPECT_EQ(counts.pending, 0U);
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);
    EXPECT_EQ(counts_of(handler.m_handler).open, 0U);
}

// A Static-only job carries its value (the pass-through copies it into its Static output), takes
// the handler's store where its input is the empty tensor (anira_handler_set_static_input), and
// discards an output it leaves empty.
TEST(AbiJobs, AStaticOnlyJobReturnsItsValueOrTheStore) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, static_model(), candidates, {}, rig.m_engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;

    AlignedFloats value(4);
    AlignedFloats copy(4);
    for (size_t i = 0; i < 4; ++i) { value[i] = 1.5F + static_cast<float>(i); }
    const anira_tensor in = of_shape(value.data(), {4});
    const anira_tensor out = of_shape(copy.data(), {4});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(
        anira_handler_submit(handler.m_handler, &in, 1, &out, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 4; ++i) { EXPECT_EQ(copy[i], value[i]) << i; }
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);

    // The empty input takes the store.
    AlignedFloats stored(4);
    for (size_t i = 0; i < 4; ++i) { stored[i] = -3.0F * static_cast<float>(i + 1); }
    const anira_tensor store = of_shape(stored.data(), {4});
    ASSERT_EQ(anira_handler_set_static_input(handler.m_handler, 0, &store), ANIRA_OK);
    const anira_tensor none = empty_tensor();
    ASSERT_EQ(
        anira_handler_submit(handler.m_handler, &none, 1, &out, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 4; ++i) { EXPECT_EQ(copy[i], stored[i]) << i; }
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);

    // Both empty: a job of no host memory, whose output is discarded.
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &none,
                                   1,
                                   &none,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);
}

// What prepare resolves of an Async contract: WORKER execution, the scheduling pair (REALTIME 50
// under a deadline, NORMAL 0 without), the chunk pool of parallel chunks, the session on the run
// list at its priority (a NORMAL handler at 0, below every REALTIME priority, in this
// pre-release), and the plan rows' Buffer window at the effective maximum.
TEST(AbiJobs, ThePrepareResolvesTheAsyncContract) {
    const Context context;
    {
        anira::Async async;
        async.deadline = std::chrono::milliseconds(20);
        async.window_max = 1000;
        const IdentityHandler handler(context, ContractHandle(async));
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.get()), ANIRA_EXECUTION_WORKER);
        anira_scheduling policy = ANIRA_SCHEDULING_AUTO;
        int32_t value = 0;
        ASSERT_EQ(anira_handler_get_scheduling(handler.get(), &policy, &value), ANIRA_OK);
        EXPECT_EQ(policy, ANIRA_SCHEDULING_REALTIME);
        EXPECT_EQ(value, 50);
        // parallel auto: the load's instances (2); max_tickets auto under a deadline: parallel + 1.
        EXPECT_EQ(anira_handler_num_entries(handler.get()), 2U);
        const anira::SessionElement& session = handler.get()->m_jobs->session();
        EXPECT_EQ(session.jobs().parallel(), 2U);
        EXPECT_EQ(session.jobs().max_tickets(), 3U);
        EXPECT_EQ(session.m_actor.priority(), 50);
        EXPECT_GE(anira::Core::get_num_sessions(), 1);
        // The Buffer slots' rows: the effective maximum, the contract's cap, never advanced.
        const anira_plan_report* report = anira_handler_plan_report(handler.get());
        ASSERT_NE(report, nullptr);
        std::array<anira_plan_slot, 1> rows{};
        uint32_t count = 1;
        ASSERT_EQ(
            anira_plan_report_slots(report, 0, 1, sizeof(anira_plan_slot), &count, rows.data()),
            ANIRA_OK);
        EXPECT_EQ(rows[0].role, static_cast<uint32_t>(ANIRA_ROLE_BUFFER));
        EXPECT_EQ(rows[0].window, 1000);
        EXPECT_EQ(rows[0].hop, 0);
    }
    {
        const IdentityHandler handler(context, ContractHandle(anira::Async{}));
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
        anira_scheduling policy = ANIRA_SCHEDULING_AUTO;
        int32_t value = 1;
        ASSERT_EQ(anira_handler_get_scheduling(handler.get(), &policy, &value), ANIRA_OK);
        EXPECT_EQ(policy, ANIRA_SCHEDULING_NORMAL);
        EXPECT_EQ(value, 0);
        const anira::SessionElement& session = handler.get()->m_jobs->session();
        EXPECT_EQ(session.jobs().max_tickets(), 64U) << "max_tickets auto without a deadline";
        EXPECT_EQ(session.m_work_class, ANIRA_THREAD_NORMAL) << "on the NORMAL list";
        EXPECT_EQ(session.m_actor.weight(), 1024U) << "nice 0's weight";
        // A NORMAL handler's jobs run all the same.
        AlignedFloats in(8);
        AlignedFloats out(8);
        in[3] = 4.0F;
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 8), row(out.data(), 8));
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(out[3], 4.0F);
    }
}

// The Async refusals of the prepare: max_tickets above 65536 (the ticket's 16 bits), parallel above
// 1 for a stateful model, a window_max below the anchor's window_min, a window_max that leaves no
// legal window on the quantum's grid, a processor that fills pre_process or post_process.
TEST(AbiJobs, ThePrepareRefusesWhatTheAsyncContractCannotRun) {
    const Context context;
    IdentityHandler handler(context, async_contract(0, 65536));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(handler.m_handler.prepare(async_contract(0, 65537), &err), ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string(err.message).find("max_tickets 65537 is above 65536"), std::string::npos)
        << err.message;

    EXPECT_EQ(handler.m_handler.prepare(async_contract(0, 0, 50, 0 + 1), &err), ANIRA_OK)
        << err.message;
    {
        // window [8, 64] on a quantum of 16: a cap of 4 is below window_min, a cap of 15 holds
        // no multiple of 16 above 8.
        ModelConfig model = custom_model();
        TensorSpec in = buffer_tensor("in", 64);
        in.window(8, 64, 0).window_quantum(16);
        model.input(in);
        model.output(buffer_tensor("out", 64, false));
        IdentityHandler quantized(context, async_contract(0, 0, 50, 4), std::move(model));
        EXPECT_EQ(quantized.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(quantized.m_handler.m_err.message)
                      .find("window_max 4 is below the window_min 8"),
                  std::string::npos)
            << quantized.m_handler.m_err.message;
        EXPECT_EQ(quantized.m_handler.prepare(async_contract(0, 0, 50, 15), &err),
                  ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(err.message).find("no legal window"), std::string::npos)
            << err.message;
        EXPECT_EQ(quantized.m_handler.prepare(async_contract(0, 0, 50, 40), &err), ANIRA_OK)
            << err.message;
        const anira::scheduler::JobSlot& anchor =
            quantized.get()->m_jobs->session().jobs().form().m_inputs[0];
        EXPECT_EQ(anchor.m_window_min, 16) << "the smallest legal window on the grid";
        EXPECT_EQ(anchor.m_window_max, 32) << "the largest legal window under the cap";
    }
    {
        ModelConfig model = identity_model();
        model.state(ANIRA_MODEL_STATEFUL);
        IdentityHandler stateful(context, async_contract(2), std::move(model));
        EXPECT_EQ(stateful.m_status, ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(
            std::string(stateful.m_handler.m_err.message).find("parallel 2 for a stateful model"),
            std::string::npos)
            << stateful.m_handler.m_err.message;
        EXPECT_EQ(stateful.m_handler.prepare(async_contract(1), &err), ANIRA_OK) << err.message;
        EXPECT_EQ(anira_handler_num_entries(stateful.get()), 1U);
    }
}

// A flexible Buffer window (a job's extent is the call's, D3) needs every plan's engine to run each
// call at its own Time extent (ANIRA_ENGINE_FLAG_DYNAMIC_TIME): prepare refuses an engine without
// it, naming the engine and the tensor, and a fixed Buffer window needs nothing of the engine.
TEST(AbiJobs, ADynamicBufferIsRefusedOnAnEngineWithoutPerCallLengths) {
    const Context context;
    {
        IdentityRig rig(/*flags=*/0);
        const std::vector<anira_backend_id> candidates = custom_candidates();
        Handler handler(context, identity_model(), candidates, {}, rig.m_engine.engine());
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(handler.prepare(async_contract(), &err), ANIRA_ERROR_NOT_SUPPORTED);
        EXPECT_NE(std::string(err.message).find("ANIRA_ENGINE_FLAG_DYNAMIC_TIME"),
                  std::string::npos)
            << err.message;
        EXPECT_NE(std::string(err.message).find("'in'"), std::string::npos) << err.message;
    }
    {
        IdentityRig rig(/*flags=*/0);
        const std::vector<anira_backend_id> candidates = custom_candidates();
        ModelConfig model = custom_model();
        TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        in.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, 64);
        TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        out.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, 64);
        model.input(in);
        model.output(out);
        Handler handler(context, model, candidates, {}, rig.m_engine.engine());
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(handler.prepare(async_contract(), &err), ANIRA_OK) << err.message;
    }
}

// A Hard entry on an Async handler and a ticket entry on a Hard one are ANIRA_ERROR_WRONG_CONTRACT;
// on an unprepared handler ANIRA_ERROR_NOT_PREPARED.
TEST(AbiJobs, TheEntriesOfTheOtherContractAreRefused) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats block(512);
    const anira_tensor io = of_shape(block.data(), {1, 512});
    EXPECT_EQ(anira_handler_process(handler.get(), &io, 0, &io, 0, nullptr),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_handler_rt_error(handler.get()), ANIRA_ERROR_WRONG_CONTRACT);
    anira_handler_reset(handler.get());  // no stream to reset: it re-arms the latch alone
    EXPECT_EQ(anira_handler_rt_error(handler.get()), ANIRA_OK);

    Handler hard(context, anira_test::mono_stream_model());
    ASSERT_EQ(hard.prepare(anira_test::explicit_contract()), ANIRA_OK) << hard.m_err.message;
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(anira_handler_submit(hard.m_handler, &io, 1, &io, 1, nullptr, -1.0, nullptr, &ticket),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    EXPECT_EQ(anira_handler_ticket_status(hard.m_handler, 0x10000U), ANIRA_TICKET_FAILED);
    EXPECT_EQ(anira_handler_ticket_cancel(hard.m_handler, 0x10000U), ANIRA_ERROR_WRONG_CONTRACT);
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(hard.m_handler, &counts), ANIRA_ERROR_WRONG_CONTRACT);

    const Handler unprepared(context, identity_model());
    EXPECT_EQ(
        anira_handler_submit(unprepared.m_handler, &io, 1, &io, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_NOT_PREPARED);
    EXPECT_EQ(anira_handler_ticket_close(unprepared.m_handler, 0x10000U), ANIRA_ERROR_NOT_PREPARED);
    // A prepared Async handler's variants are added and removed with its jobs in flight (#359,
    // test_JobVariantChange.cpp), but never its last one removed.
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_remove_variant(handler.get(), 0, &err), ANIRA_ERROR_INVALID_STATE);
    const ModelConfig other = identity_model();
    uint32_t variant = 0;
    EXPECT_EQ(anira_handler_add_variant(handler.get(), other.native(), &variant, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(variant, 1U);
    // An Async handler has no stream: its latencies read 0.
    EXPECT_EQ(anira_handler_get_latency(handler.get(), 0), 0U);
    std::array<uint32_t, 1> latencies{7};
    uint32_t count = 1;
    EXPECT_EQ(anira_handler_get_latencies(handler.get(), &count, latencies.data()), ANIRA_OK);
    EXPECT_EQ(latencies[0], 0U);
    size_t available = 1;
    EXPECT_EQ(anira_handler_get_available_samples(handler.get(), 0, 0, &available),
              ANIRA_ERROR_WRONG_CONTRACT);
}

// ============================================================================================
// The ticket's life
// ============================================================================================

// No ticket is ANIRA_TICKET_INVALID: every slot of a full table names its own job, and every
// generation is at least 1.
TEST(AbiJobs, TicketValuesAreNeverInvalid) {
    const Context context;
    IdentityHandler handler(context, async_contract(0, 16));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    handler.m_rig.m_engine.m_open.store(false);
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::vector<anira_ticket> tickets;
    for (int i = 0; i < 16; ++i) {
        outs.push_back(std::make_unique<AlignedFloats>(16));
        anira_status status = ANIRA_OK;
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 16), row(outs.back()->data(), 16), &status);
        ASSERT_EQ(status, ANIRA_OK);
        EXPECT_NE(ticket, ANIRA_TICKET_INVALID);
        EXPECT_GE(ticket >> 16, 1U);
        for (const anira_ticket other : tickets) { EXPECT_NE(ticket, other); }
        tickets.push_back(ticket);
    }
    handler.m_rig.m_engine.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    }
}

// The generation of a slot moves on with every close and wraps from 0xffff to 1, never 0: the
// ticket after the wrap is a new value, and the one before it is stale.
TEST(AbiJobs, TheGenerationWrapsAndSkipsZero) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, identity_model(), candidates, {}, rig.m_engine.engine());
    // White-box: the next table starts its slots one below the wrap.
    handler.m_handler->m_next_ticket_generation = 0xfffe;
    ASSERT_EQ(handler.prepare(async_contract(1, 1)), ANIRA_OK) << handler.m_err.message;
    AlignedFloats in(8);
    AlignedFloats out(8);
    std::vector<anira_ticket> tickets;
    for (int i = 0; i < 3; ++i) {
        anira_status status = ANIRA_OK;
        const anira_ticket ticket =
            submit_row(handler.m_handler, row(in.data(), 8), row(out.data(), 8), &status);
        ASSERT_EQ(status, ANIRA_OK);
        ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
        ASSERT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);
        tickets.push_back(ticket);
    }
    EXPECT_EQ(tickets[0], 0xfffe0000U);
    EXPECT_EQ(tickets[1], 0xffff0000U);
    EXPECT_EQ(tickets[2], 0x00010000U) << "past 0xffff the generation is 1, never 0";
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(anira_handler_ticket_status(handler.m_handler, ticket), ANIRA_TICKET_FAILED);
    }
}

// Every accessor of a closed (stale) ticket and of ANIRA_TICKET_INVALID answers
// ANIRA_ERROR_TICKET_STALE (the status ANIRA_TICKET_FAILED); a second close too; a slot's later job
// does not answer for the earlier ticket.
TEST(AbiJobs, TheAccessorsOfAStaleTicketAnswerStale) {
    const Context context;
    const IdentityHandler handler(context, async_contract(1, 1));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats in(8);
    AlignedFloats out(8);
    const anira_ticket first = submit_row(handler.get(), row(in.data(), 8), row(out.data(), 8));
    ASSERT_EQ(wait_ended(handler.get(), first), ANIRA_TICKET_DONE);
    ASSERT_EQ(anira_handler_ticket_close(handler.get(), first), ANIRA_OK);
    const anira_ticket second = submit_row(handler.get(), row(in.data(), 8), row(out.data(), 8));
    ASSERT_NE(second, ANIRA_TICKET_INVALID);
    EXPECT_EQ(second & 0xffffU, first & 0xffffU) << "one slot";
    ASSERT_EQ(wait_ended(handler.get(), second), ANIRA_TICKET_DONE);
    for (const anira_ticket stale : {first, static_cast<anira_ticket>(ANIRA_TICKET_INVALID)}) {
        EXPECT_EQ(anira_handler_ticket_status(handler.get(), stale), ANIRA_TICKET_FAILED);
        anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
        EXPECT_EQ(anira_handler_ticket_info(handler.get(), stale, &info), ANIRA_ERROR_TICKET_STALE);
        anira_error error = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_ticket_error(handler.get(), stale, &error),
                  ANIRA_ERROR_TICKET_STALE);
        void* user_data = nullptr;
        EXPECT_EQ(anira_handler_ticket_user_data(handler.get(), stale, &user_data),
                  ANIRA_ERROR_TICKET_STALE);
        anira_sync_token token{};
        EXPECT_EQ(anira_handler_ticket_input_released(handler.get(), stale, 0, &token),
                  ANIRA_ERROR_TICKET_STALE);
        EXPECT_EQ(anira_handler_ticket_output_ready(handler.get(), stale, 0, &token),
                  ANIRA_ERROR_TICKET_STALE);
        size_t extent = 0;
        EXPECT_EQ(anira_handler_ticket_output_extent(handler.get(), stale, 0, &extent),
                  ANIRA_ERROR_TICKET_STALE);
        EXPECT_EQ(anira_handler_ticket_cancel(handler.get(), stale), ANIRA_ERROR_TICKET_STALE);
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), stale), ANIRA_ERROR_TICKET_STALE);
    }
    EXPECT_EQ(anira_handler_ticket_status(handler.get(), second), ANIRA_TICKET_DONE);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), second), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), second), ANIRA_ERROR_TICKET_STALE)
        << "a second close";
}

// A full table refuses the next submit with ANIRA_ERROR_CAPACITY (back-pressure: no ticket,
// counted as refused, not recorded in rt_error); a close frees a slot for the next one.
TEST(AbiJobs, AFullTableAnswersCapacity) {
    const Context context;
    IdentityHandler handler(context, async_contract(1, 2));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    handler.m_rig.m_engine.m_open.store(false);
    AlignedFloats in(8);
    AlignedFloats out_a(8);
    AlignedFloats out_b(8);
    AlignedFloats out_c(8);
    const anira_ticket a = submit_row(handler.get(), row(in.data(), 8), row(out_a.data(), 8));
    const anira_ticket b = submit_row(handler.get(), row(in.data(), 8), row(out_b.data(), 8));
    ASSERT_NE(a, ANIRA_TICKET_INVALID);
    ASSERT_NE(b, ANIRA_TICKET_INVALID);
    anira_status status = ANIRA_OK;
    const anira_ticket c =
        submit_row(handler.get(), row(in.data(), 8), row(out_c.data(), 8), &status);
    EXPECT_EQ(status, ANIRA_ERROR_CAPACITY);
    EXPECT_EQ(c, ANIRA_TICKET_INVALID);
    EXPECT_EQ(anira_handler_rt_error(handler.get()), ANIRA_OK) << "back-pressure is not recorded";
    anira_job_counts counts = counts_of(handler.get());
    EXPECT_EQ(counts.submitted, 2U);
    EXPECT_EQ(counts.refused, 1U);
    EXPECT_EQ(counts.open, 2U);
    EXPECT_EQ(counts.pending, 2U);
    handler.m_rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(handler.get(), a), ANIRA_TICKET_DONE);
    // Ended but open: the slot is still taken.
    EXPECT_EQ(submit_row(handler.get(), row(in.data(), 8), row(out_c.data(), 8), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CAPACITY);
    ASSERT_EQ(anira_handler_ticket_close(handler.get(), a), ANIRA_OK);
    const anira_ticket d =
        submit_row(handler.get(), row(in.data(), 8), row(out_c.data(), 8), &status);
    EXPECT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), b), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(handler.get(), d), ANIRA_TICKET_DONE);
    counts = counts_of(handler.get());
    EXPECT_EQ(counts.refused, 2U);
    EXPECT_EQ(counts.done, 3U);
}

// Cancel: a job that has not started ends CANCELLED at its next chunk boundary (its error ANIRA_OK,
// "cancelled", no inference); a running one-inference job finishes and ends DONE, its outputs
// written; an ended ticket is untouched. Cancel never closes.
TEST(AbiJobs, CancelStopsAPendingJobAndLeavesARunningAndAnEndedOne) {
    const Context context;
    IdentityHandler handler(context, async_contract(1, 4));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    engine.m_open.store(false);
    AlignedFloats in(8);
    AlignedFloats out_running(8);
    AlignedFloats out_queued(8);
    for (size_t i = 0; i < 8; ++i) { in[i] = static_cast<float>(i + 1); }
    const anira_ticket running =
        submit_row(handler.get(), row(in.data(), 8), row(out_running.data(), 8));
    ASSERT_TRUE(engine.wait_entered(1));
    const anira_ticket queued =
        submit_row(handler.get(), row(in.data(), 8), row(out_queued.data(), 8));
    EXPECT_EQ(anira_handler_ticket_status(handler.get(), queued), ANIRA_TICKET_PENDING);
    EXPECT_EQ(anira_handler_ticket_cancel(handler.get(), queued), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_cancel(handler.get(), running), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_cancel(handler.get(), queued), ANIRA_OK) << "twice";
    engine.m_open.store(true);
    ASSERT_EQ(wait_ended(handler.get(), running), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(handler.get(), queued), ANIRA_TICKET_CANCELLED);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(out_running[i], in[i]);
        EXPECT_EQ(out_queued[i], 0.0F) << "the cancelled job wrote nothing";
    }
    EXPECT_EQ(engine.m_entered.load(), 1) << "the cancelled job ran no inference";
    anira_error error = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_ticket_error(handler.get(), queued, &error), ANIRA_OK);
    EXPECT_EQ(error.status, ANIRA_OK);
    EXPECT_STREQ(error.message, "cancelled");
    anira_sync_token token{};
    EXPECT_EQ(anira_handler_ticket_output_ready(handler.get(), queued, 0, &token), ANIRA_PENDING)
        << "a cancelled job's output is never ready";
    EXPECT_EQ(anira_handler_ticket_input_released(handler.get(), queued, 0, &token), ANIRA_OK);
    ASSERT_EQ(anira_handler_ticket_error(handler.get(), running, &error), ANIRA_OK);
    EXPECT_EQ(error.status, ANIRA_OK);
    EXPECT_STREQ(error.message, "");
    EXPECT_EQ(anira_handler_ticket_cancel(handler.get(), running), ANIRA_OK) << "an ended ticket";
    EXPECT_EQ(anira_handler_ticket_status(handler.get(), running), ANIRA_TICKET_DONE);
    const anira_job_counts counts = counts_of(handler.get());
    EXPECT_EQ(counts.done, 1U);
    EXPECT_EQ(counts.cancelled, 1U);
    EXPECT_EQ(counts.open, 2U) << "cancel never closes";
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), running), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), queued), ANIRA_OK);
}

// Close of a pending ticket: one whose job borrows host memory is ANIRA_ERROR_INVALID_STATE (D29:
// cancel it, close it once it ended); one without any tensor of the host's is detached, and its
// slot frees when its job ends.
TEST(AbiJobs, AClosedPendingTicketDetachesOnlyWithoutHostMemory) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler handler(context, static_model(), candidates, {}, rig.m_engine.engine());
    ASSERT_EQ(handler.prepare(async_contract(1, 2)), ANIRA_OK) << handler.m_err.message;
    rig.m_engine.m_open.store(false);
    AlignedFloats value(4);
    AlignedFloats copy(4);
    const anira_tensor in = of_shape(value.data(), {4});
    const anira_tensor out = of_shape(copy.data(), {4});
    const anira_tensor none = empty_tensor();
    anira_ticket borrowing = ANIRA_TICKET_INVALID;
    anira_ticket detached = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &in,
                                   1,
                                   &out,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &borrowing),
              ANIRA_OK);
    ASSERT_EQ(anira_handler_submit(handler.m_handler,
                                   &none,
                                   1,
                                   &none,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &detached),
              ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, borrowing), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, detached), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_status(handler.m_handler, detached), ANIRA_TICKET_FAILED)
        << "closed: the value names no job for the caller";
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, detached), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(counts_of(handler.m_handler).open, 2U)
        << "a detached ticket counts until its job ends";
    rig.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(handler.m_handler, borrowing), ANIRA_TICKET_DONE);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (counts_of(handler.m_handler).open != 1U && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    EXPECT_EQ(counts_of(handler.m_handler).open, 1U) << "the detached slot freed at the job's end";
    EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, borrowing), ANIRA_OK);
}

// ============================================================================================
// Zero copy, per job (D10)
// ============================================================================================

// A conforming job stages nothing; a strided one (every other element) and a misaligned one are
// staged and counted, input and output; a planar one is staged; every one returns its input.
TEST(AbiJobs, AConformingJobStagesNothingAndTheOthersAreStagedAndCounted) {
    const Context context;
    IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    constexpr int64_t k_n = 64;
    AlignedFloats source(2 * k_n + 16);
    for (size_t i = 0; i < source.size(); ++i) { source[i] = static_cast<float>(i) + 0.25F; }

    const auto expect_copy = [&](const anira_tensor& in,
                                 const anira_tensor& out,
                                 const std::function<float(int64_t)>& input_at,
                                 const std::function<float(int64_t)>& output_at,
                                 uint32_t input_copies,
                                 uint32_t output_copies,
                                 const char* what) {
        anira_status status = ANIRA_OK;
        const anira_ticket ticket = submit_row(handler.get(), in, out, &status);
        ASSERT_EQ(status, ANIRA_OK) << what;
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE) << what;
        for (int64_t i = 0; i < k_n; ++i) {
            ASSERT_EQ(output_at(i), input_at(i)) << what << " " << i;
        }
        const anira_ticket_info info = info_of(handler.get(), ticket);
        EXPECT_EQ(info.input_copies, input_copies) << what;
        EXPECT_EQ(info.output_copies, output_copies) << what;
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    };

    {
        AlignedFloats out(k_n);
        expect_copy(
            row(source.data(), k_n),
            row(out.data(), k_n),
            [&](int64_t i) { return source[static_cast<size_t>(i)]; },
            [&](int64_t i) { return out[static_cast<size_t>(i)]; },
            0,
            0,
            "conforming");
    }
    {
        // Every other element, in and out: strides {2 * n, 2}.
        AlignedFloats out(2 * k_n);
        anira_tensor in = row(source.data(), k_n);
        in.strides[0] = 2 * k_n;
        in.strides[1] = 2;
        anira_tensor strided_out = row(out.data(), k_n);
        strided_out.strides[0] = 2 * k_n;
        strided_out.strides[1] = 2;
        expect_copy(
            in,
            strided_out,
            [&](int64_t i) { return source[static_cast<size_t>(2 * i)]; },
            [&](int64_t i) { return out[static_cast<size_t>(2 * i)]; },
            1,
            1,
            "strided");
    }
    {
        // One float past the boundary: packed, misaligned.
        AlignedFloats out(k_n + 1);
        expect_copy(
            row(source.data() + 1, k_n),
            row(out.data() + 1, k_n),
            [&](int64_t i) { return source[static_cast<size_t>(i + 1)]; },
            [&](int64_t i) { return out[static_cast<size_t>(i + 1)]; },
            1,
            1,
            "misaligned");
    }
    {
        // Planar: one plane of n elements, in and out.
        AlignedFloats out(k_n);
        const std::array<const float*, 1> in_planes{source.data()};
        const std::array<float*, 1> out_planes{out.data()};
        const std::array<int64_t, 2> shape{1, k_n};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(in_planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        anira_tensor planar_out{};
        anira_tensor_init_host_planar(&planar_out,
                                      static_cast<const void*>(out_planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        expect_copy(
            in,
            planar_out,
            [&](int64_t i) { return source[static_cast<size_t>(i)]; },
            [&](int64_t i) { return out[static_cast<size_t>(i)]; },
            1,
            1,
            "planar");
    }
}

// Under an unbounded effective window (no window_max, a Buffer window [1, unbounded]) anira holds
// nothing of a job's size: a conforming job binds in place and runs; a strided and a planar one are
// refused at submit, naming window_max; an empty output is refused too.
TEST(AbiJobs, UnderAnUnboundedWindowAStagedTensorIsRefused) {
    const Context context;
    ModelConfig model = custom_model();
    model.input(buffer_tensor("in", k_window_max, /*window=*/false));
    model.output(buffer_tensor("out", k_window_max, /*window=*/false));
    const IdentityHandler handler(context, async_contract(), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    const anira::scheduler::JobSlot& anchor =
        handler.get()->m_jobs->session().jobs().form().m_inputs[0];
    EXPECT_TRUE(anchor.unbounded());
    EXPECT_FALSE(anchor.has_storage()) << "no chunk storage for an unbounded slot";

    constexpr int64_t k_n = 10000;
    AlignedFloats in(2 * k_n);
    AlignedFloats out(2 * k_n);
    for (int64_t i = 0; i < k_n; ++i) { in[static_cast<size_t>(i)] = static_cast<float>(i); }
    anira_status status = ANIRA_OK;
    const anira_ticket ticket =
        submit_row(handler.get(), row(in.data(), k_n), row(out.data(), k_n), &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(out[static_cast<size_t>(k_n - 1)], static_cast<float>(k_n - 1));
    EXPECT_EQ(info_of(handler.get(), ticket).input_copies, 0U);

    anira_tensor strided = row(in.data(), k_n);
    strided.strides[0] = 2 * k_n;
    strided.strides[1] = 2;
    EXPECT_EQ(submit_row(handler.get(), strided, row(out.data(), k_n), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    EXPECT_EQ(anira_handler_rt_error(handler.get()), ANIRA_ERROR_CONFIG) << "a refusal is recorded";
    const std::array<const float*, 1> planes{in.data()};
    const std::array<int64_t, 2> shape{1, k_n};
    anira_tensor planar{};
    anira_tensor_init_host_planar(&planar,
                                  static_cast<const void*>(planes.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    EXPECT_EQ(submit_row(handler.get(), planar, row(out.data(), k_n), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    EXPECT_EQ(submit_row(handler.get(), row(in.data(), k_n), empty_tensor(), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
}

// Under the contract's edge cost ANIRA_EDGE_ZERO_COPY a tensor that would be staged is refused at
// submit; a conforming one runs.
TEST(AbiJobs, UnderTheEdgeCostZeroCopyAStagedTensorIsRefused) {
    const Context context;
    anira::Async async;
    async.edge_cost = ANIRA_EDGE_ZERO_COPY;
    const IdentityHandler handler(context, ContractHandle(async));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    // A Buffer input can never be staged under the cost (submit binds it in place or refuses it):
    // its chunks keep no storage of it (an output keeps its: a discarded one lands there).
    const anira::scheduler::JobForm& form = handler.get()->m_jobs->session().jobs().form();
    EXPECT_FALSE(form.m_inputs[0].has_storage());
    EXPECT_TRUE(form.m_outputs[0].has_storage());
    AlignedFloats in(64);
    AlignedFloats out(64);
    anira_status status = ANIRA_OK;
    const anira_ticket ticket =
        submit_row(handler.get(), row(in.data(), 32), row(out.data(), 32), &status);
    ASSERT_EQ(status, ANIRA_OK);
    EXPECT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(submit_row(handler.get(), row(in.data() + 1, 32), row(out.data(), 32), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "a misaligned input would be staged";
}

// ============================================================================================
// The window and the pad option at submit (D3)
// ============================================================================================

// A Buffer job's Time extent: within the effective maximum and on the quantum's grid, or refused
// (ANIRA_PAD_REJECT); ANIRA_PAD_ZEROS pads it with zeros up to the next legal window (staged) and
// trims the output back; above the effective maximum it is refused whatever the pad.
TEST(AbiJobs, TheWindowAndThePadOptionAtSubmit) {
    const Context context;
    ModelConfig model = custom_model();
    TensorSpec in = buffer_tensor("in", 256);
    in.window(16, 256, 0).window_quantum(16);
    model.input(in);
    model.output(buffer_tensor("out", 256, false));
    const IdentityHandler handler(context, async_contract(0, 0, 50, 128), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;

    AlignedFloats source(256);
    AlignedFloats out(256);
    for (size_t i = 0; i < 256; ++i) { source[i] = static_cast<float>(i + 1); }
    anira_status status = ANIRA_OK;
    // 40: off the grid; 8: below window_min; 144: above the cap of 128.
    for (const int64_t n : {40, 8, 144}) {
        EXPECT_EQ(submit_row(handler.get(), row(source.data(), n), row(out.data(), n), &status),
                  ANIRA_TICKET_INVALID)
            << n;
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << n;
    }
    anira_job_options* options = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_job_options_create(&options, &err), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_pad(options, ANIRA_PAD_ZEROS), ANIRA_OK);
    EXPECT_EQ(
        submit_row(handler.get(), row(source.data(), 144), row(out.data(), 144), &status, options),
        ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "above the cap, whatever the pad";
    std::ranges::fill(out.span(), -1.0F);
    const anira_ticket padded =
        submit_row(handler.get(), row(source.data(), 40), row(out.data(), 40), &status, options);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), padded), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 40; ++i) { EXPECT_EQ(out[i], source[i]) << i; }
    EXPECT_EQ(out[40], -1.0F) << "the output trimmed back to the job's 40";
    const anira_ticket_info info = info_of(handler.get(), padded);
    EXPECT_EQ(info.input_copies, 1U) << "a padded job is staged";
    EXPECT_EQ(info.output_copies, 1U);
    const anira_ticket exact =
        submit_row(handler.get(), row(source.data(), 48), row(out.data(), 48), &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), exact), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.get(), exact).input_copies, 0U);
    // An output whose extent is not the anchor's.
    EXPECT_EQ(submit_row(handler.get(), row(source.data(), 48), row(out.data(), 32), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
    anira_job_options_destroy(options);
}

// What submit refuses of its tensors, each with no ticket: an empty Buffer input, a State slot's
// non-empty tensor, another dtype, another rank, an extent off the spec, a read-only output, device
// memory and an acquire token (NOT_SUPPORTED until M4), an argument count off the lists.
TEST(AbiJobs, SubmitRefusesATensorThatDoesNotFitItsSlot) {
    const Context context;
    IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats data(64);
    const anira_tensor good = row(data.data(), 16);
    const auto refused = [&](const anira_tensor& in,
                             const anira_tensor& out,
                             anira_status expected,
                             const char* what) {
        anira_ticket ticket = 1;
        EXPECT_EQ(
            anira_handler_submit(handler.get(), &in, 1, &out, 1, nullptr, -1.0, nullptr, &ticket),
            expected)
            << what;
        EXPECT_EQ(ticket, ANIRA_TICKET_INVALID) << what;
    };
    refused(empty_tensor(), good, ANIRA_ERROR_INVALID_ARGUMENT, "an empty Buffer input");
    anira_tensor wrong_dtype = good;
    wrong_dtype.dtype = ANIRA_DTYPE_F64;
    refused(wrong_dtype, good, ANIRA_ERROR_CONFIG, "another dtype");
    const std::array<int64_t, 3> three{1, 1, 16};
    anira_tensor wrong_rank{};
    anira_tensor_init_host(&wrong_rank, data.data(), ANIRA_DTYPE_F32, 3, three.data());
    refused(wrong_rank, good, ANIRA_ERROR_CONFIG, "another rank");
    refused(of_shape(data.data(), {2, 16}), good, ANIRA_ERROR_CONFIG, "an extent off the spec");
    anira_tensor read_only = good;
    read_only.flags |= ANIRA_TENSOR_READ_ONLY;
    refused(good, read_only, ANIRA_ERROR_INVALID_ARGUMENT, "a read-only output");
    anira_tensor device = good;
    device.domain = ANIRA_DOMAIN_CUDA;
    refused(device, good, ANIRA_ERROR_NOT_SUPPORTED, "device memory");
    anira_tensor fenced = good;
    fenced.acquire.kind = ANIRA_SYNC_QUEUE_ORDERED;
    refused(fenced, good, ANIRA_ERROR_NOT_SUPPORTED, "an acquire token");
    anira_tensor negative = good;
    negative.shape[0] = -1;
    refused(negative, good, ANIRA_ERROR_INVALID_ARGUMENT, "a negative extent");
    anira_ticket ticket = 1;
    for (const double deadline : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
        EXPECT_EQ(anira_handler_submit(handler.get(),
                                       &good,
                                       1,
                                       &good,
                                       1,
                                       nullptr,
                                       deadline,
                                       nullptr,
                                       &ticket),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << deadline;
        EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    }
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &good, 0, &good, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &good, 1, &good, 1, nullptr, -1.0, nullptr, nullptr),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(counts_of(handler.get()).submitted, 0U);
}

// ============================================================================================
// anira's own tensors
// ============================================================================================

// allocate_input and allocate_output hand out conforming tensors (a job over them stages nothing);
// a slot whose Time axis the job sets needs a shape; free_tensor takes one back once, and a prepare
// frees the rest.
TEST(AbiJobs, AllocatedTensorsConformAndGoBack) {
    const Context context;
    IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    anira_tensor in{};
    anira_tensor out{};
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(
        anira_handler_allocate_input(handler.get(), 0, ANIRA_DOMAIN_HOST, 0, nullptr, &in, &err),
        ANIRA_ERROR_CONFIG)
        << "a Time axis the job sets needs a shape";
    const std::array<int64_t, 2> shape{1, 100};
    ASSERT_EQ(anira_handler_allocate_input(handler.get(),
                                           0,
                                           ANIRA_DOMAIN_HOST,
                                           2,
                                           shape.data(),
                                           &in,
                                           &err),
              ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_handler_allocate_output(handler.get(),
                                            0,
                                            ANIRA_DOMAIN_HOST,
                                            2,
                                            shape.data(),
                                            &out,
                                            &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(reinterpret_cast<uintptr_t>(in.handle.host.ptr) % 64, 0U);  // NOLINT
    EXPECT_EQ(in.dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(in.shape[1], 100);
    float* in_data = anira_tensor_data_f32(&in);
    for (size_t i = 0; i < 100; ++i) { in_data[i] = static_cast<float>(i) * 2.0F; }
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.get(), &in, 1, &out, 1, nullptr, -1.0, nullptr, &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(anira_tensor_data_f32(&out)[99], 198.0F);
    EXPECT_EQ(info_of(handler.get(), ticket).input_copies, 0U);
    EXPECT_EQ(info_of(handler.get(), ticket).output_copies, 0U);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    const std::array<int64_t, 2> too_long{1, k_window_max + 1};
    anira_tensor spare{};
    EXPECT_EQ(anira_handler_allocate_input(handler.get(),
                                           0,
                                           ANIRA_DOMAIN_HOST,
                                           2,
                                           too_long.data(),
                                           &spare,
                                           &err),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(anira_handler_allocate_input(handler.get(),
                                           0,
                                           ANIRA_DOMAIN_CUDA,
                                           2,
                                           shape.data(),
                                           &spare,
                                           &err),
              ANIRA_ERROR_NOT_SUPPORTED);
    EXPECT_EQ(anira_handler_allocate_input(handler.get(),
                                           3,
                                           ANIRA_DOMAIN_HOST,
                                           2,
                                           shape.data(),
                                           &spare,
                                           &err),
              ANIRA_ERROR_INVALID_ARGUMENT);
    anira_tensor copy = in;
    EXPECT_EQ(anira_handler_free_tensor(handler.get(), &in), ANIRA_OK);
    EXPECT_EQ(in.handle.host.ptr, nullptr);
    EXPECT_EQ(anira_handler_free_tensor(handler.get(), &copy), ANIRA_ERROR_INVALID_ARGUMENT)
        << "twice";
    EXPECT_EQ(handler.get()->m_allocated.size(), 1U);
    ASSERT_EQ(handler.m_handler.prepare(async_contract()), ANIRA_OK);
    EXPECT_TRUE(handler.get()->m_allocated.empty()) << "a prepare frees the rest";
}

// ============================================================================================
// The real-time contract
// ============================================================================================

// Submits a job and reads every accessor of it, inside a nonblocking scope: under
// RealtimeSanitizer (the desktop-tests-rtsan leg) an allocation, a lock or a system call in any of
// them aborts the test; the wake of a sleeping inference thread is outside the scope for that call
// alone (RtsanExempt).
anira_status submit_and_read(anira_handler* handler,
                             const anira_tensor* in,
                             const anira_tensor* out,
                             anira_ticket* ticket) ANIRA_NONBLOCKING {
    const anira_status submitted =
        anira_handler_submit(handler, in, 1, out, 1, nullptr, -1.0, nullptr, ticket);
    if (submitted != ANIRA_OK) { return submitted; }
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    anira_sync_token token{};
    void* user_data = nullptr;
    size_t extent = 0;
    static_cast<void>(anira_handler_ticket_status(handler, *ticket));
    static_cast<void>(anira_handler_ticket_info(handler, *ticket, &info));
    static_cast<void>(anira_handler_ticket_user_data(handler, *ticket, &user_data));
    static_cast<void>(anira_handler_ticket_input_released(handler, *ticket, 0, &token));
    static_cast<void>(anira_handler_ticket_output_ready(handler, *ticket, 0, &token));
    static_cast<void>(anira_handler_ticket_output_extent(handler, *ticket, 0, &extent));
    static_cast<void>(anira_handler_job_counts(handler, &counts));
    return ANIRA_OK;
}

/// The accessors that read an ended job's record, its error among them, the list of ended tickets
/// (its count, then the tickets), then cancel and close, inside a nonblocking scope: whether the
/// list held the ticket, and close's status.
anira_status read_ended_and_close(anira_handler* handler, anira_ticket ticket) ANIRA_NONBLOCKING {
    anira_error error = ANIRA_ERROR_INIT;
    static_cast<void>(anira_handler_ticket_error(handler, ticket, &error));
    static_cast<void>(anira_handler_ticket_status(handler, ticket));
    uint32_t count = 0;
    if (anira_handler_ended(handler, nullptr, &count) != ANIRA_OK || count != 1) {
        return ANIRA_ERROR_INTERNAL;
    }
    std::array<anira_ticket, 4> listed{};
    count = static_cast<uint32_t>(listed.size());
    if (anira_handler_ended(handler, listed.data(), &count) != ANIRA_OK || count != 1 ||
        listed[0] != ticket) {
        return ANIRA_ERROR_INTERNAL;
    }
    static_cast<void>(anira_handler_ticket_cancel(handler, ticket));
    return anira_handler_ticket_close(handler, ticket);
}

TEST(AbiJobs, SubmitAndTheAccessorsRunInsideANonblockingScope) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats in(32);
    AlignedFloats out(32);
    const anira_tensor input = row(in.data(), 32);
    const anira_tensor output = row(out.data(), 32);
    for (int round = 0; round < 50; ++round) {
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        ASSERT_EQ(submit_and_read(handler.get(), &input, &output, &ticket), ANIRA_OK);
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(read_ended_and_close(handler.get(), ticket), ANIRA_OK);
    }
}

// ============================================================================================
// Threads
// ============================================================================================

// Four submitters, a poller and a canceller against completing jobs on two inference threads:
// every job ends (DONE or CANCELLED) and is closed by its submitter, the counts add up, and the
// table is empty at the end. The ticket table's lock-free paths under ThreadSanitizer.
TEST(AbiJobs, ConcurrentSubmittersPollersCancelsAndClosesAgreeOnTheTable) {
    const Context context;
    IdentityHandler handler(context, async_contract(2, 16));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    constexpr int k_threads = 4;
    constexpr int k_jobs = 200;
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> last{ANIRA_TICKET_INVALID};
    std::atomic<int> done{0};
    std::atomic<int> cancelled{0};
    std::atomic<int> refused{0};
    std::vector<std::thread> submitters;
    submitters.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
        submitters.emplace_back([&, t] {
            AlignedFloats in(16);
            AlignedFloats out(16);
            for (int job = 0; job < k_jobs; ++job) {
                in[0] = static_cast<float>(t * k_jobs + job);
                anira_status status = ANIRA_OK;
                const anira_ticket ticket =
                    submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), &status);
                if (status == ANIRA_ERROR_CAPACITY) {
                    refused.fetch_add(1);
                    std::this_thread::yield();
                    continue;
                }
                ASSERT_EQ(status, ANIRA_OK);
                last.store(ticket);
                const anira_ticket_status ended = wait_ended(handler.get(), ticket);
                if (ended == ANIRA_TICKET_DONE) {
                    EXPECT_EQ(out[0], in[0]);
                    done.fetch_add(1);
                } else {
                    EXPECT_EQ(ended, ANIRA_TICKET_CANCELLED);
                    cancelled.fetch_add(1);
                }
                EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
            }
        });
    }
    std::thread poller([&] {
        while (!stop.load()) {
            const anira_ticket ticket = last.load();
            anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
            const anira_status status = anira_handler_ticket_info(handler.get(), ticket, &info);
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_ERROR_TICKET_STALE) << status;
            static_cast<void>(counts_of(handler.get()));
        }
    });
    std::thread canceller([&] {
        while (!stop.load()) {
            const anira_status status = anira_handler_ticket_cancel(handler.get(), last.load());
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_ERROR_TICKET_STALE) << status;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    for (std::thread& submitter : submitters) { submitter.join(); }
    stop.store(true);
    poller.join();
    canceller.join();
    const anira_job_counts counts = counts_of(handler.get());
    EXPECT_EQ(counts.open, 0U);
    EXPECT_EQ(counts.pending, 0U);
    EXPECT_EQ(counts.submitted, static_cast<uint32_t>(done.load() + cancelled.load()));
    EXPECT_EQ(counts.done, static_cast<uint32_t>(done.load()));
    EXPECT_EQ(counts.cancelled, static_cast<uint32_t>(cancelled.load()));
    EXPECT_EQ(counts.refused, static_cast<uint32_t>(refused.load()));
    EXPECT_EQ(counts.failed, 0U);
}

// A destroy with jobs queued and running: the queued ones end CANCELLED, the running one is waited
// for, nothing touches the host's memory behind the destroy.
TEST(AbiJobs, ADestroyEndsTheQueuedJobsAndWaitsForTheRunningOne) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    AlignedFloats in(8);
    for (size_t i = 0; i < 8; ++i) { in[i] = static_cast<float>(i + 1); }
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::atomic<bool> destroyed{false};
    std::atomic<bool> opened_before_destroyed{false};
    {
        // Declared ahead of the handler, so it joins after the handler's destroy returned.
        anira_test::JoiningThread opener;
        Handler handler(context, identity_model(), candidates, {}, rig.m_engine.engine());
        ASSERT_EQ(handler.prepare(async_contract(1, 8)), ANIRA_OK) << handler.m_err.message;
        rig.m_engine.m_open.store(false);
        for (int i = 0; i < 5; ++i) {
            outs.push_back(std::make_unique<AlignedFloats>(8));
            anira_status status = ANIRA_OK;
            submit_row(handler.m_handler, row(in.data(), 8), row(outs.back()->data(), 8), &status);
            ASSERT_EQ(status, ANIRA_OK);
        }
        ASSERT_TRUE(rig.m_engine.wait_entered(1));
        // The gate opens a while into the destroy: the destroy waits for the running job.
        opener = anira_test::JoiningThread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            opened_before_destroyed.store(!destroyed.load());
            rig.m_engine.m_open.store(true);
        });
    }
    destroyed.store(true);
    EXPECT_TRUE(opened_before_destroyed.load()) << "the destroy returned before the job ended";
    EXPECT_EQ(rig.m_engine.m_calls.load(), 1) << "the four queued jobs ran no inference";
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ((*outs[0])[i], in[i]) << "the running job ended with its output written";
        for (size_t job = 1; job < outs.size(); ++job) { EXPECT_EQ((*outs[job])[i], 0.0F); }
    }
}

// ============================================================================================
// What a job's end says, the order of jobs, released inputs, the windows of followers
// ============================================================================================

namespace {

/// A processor hook that fails (ANIRA_ERROR_UNKNOWN).
anira_status ANIRA_CALL failing_hook(const anira_processor_ctx* /*ctx*/,
                                     void* /*prepared*/,
                                     void* /*user_data*/) noexcept {
    return ANIRA_ERROR_UNKNOWN;
}

/// A processor hook that does nothing.
anira_status ANIRA_CALL quiet_hook(const anira_processor_ctx* /*ctx*/,
                                   void* /*prepared*/,
                                   void* /*user_data*/) noexcept {
    return ANIRA_OK;
}

/// A processor reset that counts its calls in the atomic user_data points at.
void ANIRA_CALL counting_reset(const anira_processor_ctx* /*ctx*/,
                               void* /*prepared*/,
                               void* user_data) noexcept {
    static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
}

/// The ticket's error message.
std::string error_of(const anira_handler* handler, anira_ticket ticket, anira_status& status) {
    anira_error error = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_ticket_error(handler, ticket, &error), ANIRA_OK);
    status = static_cast<anira_status>(error.status);
    return error.message;
}

}  // namespace

// A job whose inference fails ends FAILED and says what failed: the engine, a processor's hook, an
// extension of its options nothing consumes; the counts say failed.
TEST(AbiJobs, AFailedJobSaysWhatFailed) {
    const Context context;
    AlignedFloats in(16);
    AlignedFloats out(16);
    anira_status status = ANIRA_OK;
    {
        IdentityHandler handler(context, async_contract());
        ASSERT_EQ(handler.m_status, ANIRA_OK);
        handler.m_rig.m_engine.m_fail_next.store(ANIRA_ERROR_ENGINE);
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_FAILED);
        const std::string message = error_of(handler.get(), ticket, status);
        EXPECT_EQ(status, ANIRA_ERROR_ENGINE);
        EXPECT_NE(message.find("the engine of plan 0 returned"), std::string::npos) << message;
        anira_sync_token token{};
        EXPECT_EQ(anira_handler_ticket_output_ready(handler.get(), ticket, 0, &token),
                  ANIRA_PENDING)
            << "a failed job's output is not written";
        EXPECT_EQ(counts_of(handler.get()).failed, 1U);
    }
    {
        anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
        processor.before_inference = failing_hook;
        const std::array<anira_processor_desc, 1> processors{processor};
        const IdentityHandler handler(context, async_contract(), identity_model(), processors);
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_FAILED);
        const std::string message = error_of(handler.get(), ticket, status);
        EXPECT_EQ(status, ANIRA_ERROR_UNKNOWN);
        EXPECT_NE(message.find("the processor's before_inference"), std::string::npos) << message;
    }
    {
        const IdentityHandler handler(context, async_contract());
        ASSERT_EQ(handler.m_status, ANIRA_OK);
        anira_job_options* options = nullptr;
        ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
        const std::string ext = "{}";
        ASSERT_EQ(
            anira_job_options_set_ext_json(options, "test.unconsumed", ext.data(), ext.size()),
            ANIRA_OK);
        anira_status submitted = ANIRA_ERROR_UNKNOWN;
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), &submitted, options);
        anira_job_options_destroy(options);
        ASSERT_EQ(submitted, ANIRA_OK) << "the job fails, never the submit";
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_FAILED);
        const std::string message = error_of(handler.get(), ticket, status);
        EXPECT_EQ(status, ANIRA_ERROR_EXTENSION_UNCONSUMED);
        EXPECT_NE(message.find("extension"), std::string::npos) << message;
        EXPECT_EQ(handler.m_rig.m_engine.m_calls.load(), 0) << "no inference ran";
    }
}

// A stateful handler runs its jobs one at a time (parallel resolves to 1, D12), each from a new
// stream: the processor's reset runs ahead of every job.
TEST(AbiJobs, AStatefulHandlersJobsRunOneAtATimeEachFromANewStream) {
    const Context context(4);
    std::atomic<int> resets{0};
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &resets;
    processor.reset = counting_reset;
    const std::array<anira_processor_desc, 1> processors{processor};
    ModelConfig model = identity_model(4);
    model.state(ANIRA_MODEL_STATEFUL);
    IdentityHandler handler(context, async_contract(), std::move(model), processors);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    EXPECT_EQ(anira_handler_num_entries(handler.get()), 1U);
    EnteringGate& engine = handler.m_rig.m_engine;
    engine.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 3> outs{AlignedFloats(16), AlignedFloats(16), AlignedFloats(16)};
    std::vector<anira_ticket> tickets;
    tickets.reserve(outs.size());
    for (AlignedFloats& out : outs) {
        tickets.push_back(submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16)));
    }
    ASSERT_TRUE(engine.wait_entered(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(engine.m_entered.load(), 1) << "one job at a time, four threads and instances";
    engine.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    }
    EXPECT_EQ(resets.load(), 3) << "every NEW job (the default) starts a stream of its own";
    for (size_t i = 0; i < tickets.size(); ++i) {
        EXPECT_EQ(engine.m_order.at(i).load(), tickets[i]) << "in submit order";
    }
}

// ============================================================================================
// End and close (D8)
// ============================================================================================

namespace {

/// The handler's ended open tickets (anira_handler_ended), at most `capacity`; ANIRA_OK expected.
std::vector<anira_ticket> ended_of(const anira_handler* handler, uint32_t capacity = 16) {
    std::vector<anira_ticket> listed(capacity);
    uint32_t count = capacity;
    EXPECT_EQ(anira_handler_ended(handler, listed.data(), &count), ANIRA_OK);
    listed.resize(std::min(count, capacity));
    return listed;
}

/// Waits until `condition` holds; false at the timeout.
template <class Condition>
bool wait_until(Condition&& condition,
                std::chrono::milliseconds timeout = std::chrono::seconds(10)) {
    const auto until = std::chrono::steady_clock::now() + timeout;
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= until) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

/// What the on_end wakes of a test saw, one record per call in the order the calls came (at most
/// k_wakes), and what the entries a wake called answered from inside it.
struct EndWakes {
    static constexpr int k_wakes = 16;

    anira_handler* m_handler = nullptr;
    const ContractHandle* m_contract = nullptr;
    /// Whether a wake calls the control entries (prepare, remove_variant, destroy), the waits and
    /// the callback-safe entries (ended) of its handler, and whether it closes its ticket.
    std::atomic<bool> m_call_entries{false};
    std::atomic<bool> m_close{false};

    /// The records claimed (at a wake's entry) and those complete (at its exit).
    std::atomic<int> m_claimed{0};
    std::atomic<int> m_calls{0};
    std::array<std::atomic<std::thread::id>, k_wakes> m_threads{};
    std::array<std::atomic<anira_ticket>, k_wakes> m_tickets{};
    std::array<std::atomic<int>, k_wakes> m_statuses{};
    std::array<std::atomic<anira_handler*>, k_wakes> m_handlers{};
    /// What the entries answered in the last wake that called them.
    std::atomic<int> m_prepare{ANIRA_OK};
    std::atomic<int> m_remove{ANIRA_OK};
    std::atomic<int> m_ticket_wait{ANIRA_TICKET_PENDING};
    std::atomic<int> m_wait_ended{ANIRA_OK};
    std::atomic<int> m_ended{ANIRA_OK};
    std::atomic<bool> m_listed_itself{false};
    std::atomic<int> m_closed{ANIRA_OK};
};

// The on_end wake of the tests: records the call, and calls the entries EndWakes asks for. Its
// type promises nonblocking (anira_job_end_fn); the entries it calls on purpose make messages
// (the refusals) and are outside RealtimeSanitizer's scope, so the compile-time analysis is
// silenced here and the runtime check disabled around them.
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wfunction-effects"
#endif
void ANIRA_CALL record_end(anira_handler* handler,
                           anira_ticket ticket,
                           anira_ticket_status status,
                           void* user_data) ANIRA_NONBLOCKING {
    auto& wakes = *static_cast<EndWakes*>(user_data);
    // Claimed at entry: two wakes may run at once (on two inference threads).
    const int index = wakes.m_claimed.fetch_add(1);
    if (wakes.m_call_entries.load()) {
        const anira_test::RtsanDisabled unchecked;
        wakes.m_prepare.store(anira_handler_prepare(handler, wakes.m_contract->native(), nullptr));
        wakes.m_remove.store(anira_handler_remove_variant(handler, 0, nullptr));
        anira_handler_destroy(handler);  // does nothing from inside a wake
        wakes.m_ticket_wait.store(anira_handler_ticket_wait(handler, ticket, ANIRA_WAIT_FOREVER));
        wakes.m_wait_ended.store(anira_handler_wait_ended(handler, ANIRA_WAIT_FOREVER));
        std::array<anira_ticket, 16> listed{};
        auto count = static_cast<uint32_t>(listed.size());
        wakes.m_ended.store(anira_handler_ended(handler, listed.data(), &count));
        wakes.m_listed_itself.store(
            std::find(listed.begin(), listed.begin() + std::min<uint32_t>(count, 16), ticket) !=
            listed.begin() + std::min<uint32_t>(count, 16));
    }
    if (wakes.m_close.load()) { wakes.m_closed.store(anira_handler_ticket_close(handler, ticket)); }
    if (index < EndWakes::k_wakes) {
        wakes.m_threads.at(static_cast<size_t>(index)).store(std::this_thread::get_id());
        wakes.m_tickets.at(static_cast<size_t>(index)).store(ticket);
        wakes.m_statuses.at(static_cast<size_t>(index)).store(status);
        wakes.m_handlers.at(static_cast<size_t>(index)).store(handler);
    }
    // Last: a test that reads m_calls reads the record behind it.
    wakes.m_calls.fetch_add(1);
}
#if defined(__clang__) && __clang_major__ >= 20
#pragma clang diagnostic pop
#endif

/// Job options whose jobs wake `wakes` at their end.
anira_job_options* options_waking(EndWakes& wakes) {
    anira_job_options* options = nullptr;
    EXPECT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    EXPECT_EQ(anira_job_options_set_on_end(options, record_end, &wakes), ANIRA_OK);
    return options;
}

}  // namespace

// ended() lists the open tickets that have ended, earliest end first, from their end until their
// close; a pending ticket and a closed one are not listed; the count protocol: NULL asks for the
// count, a short buffer answers INCOMPLETE with the count and the earliest ones written.
TEST(AbiJobs, EndedListsTheEndedOpenTicketsEarliestFirstUntilTheyAreClosed) {
    const Context context;
    // The jobs' memory, ahead of the handler: it outlives every job (#340).
    AlignedFloats in(16);
    AlignedFloats out(16);
    IdentityHandler handler(context, async_contract(1, 8));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    engine.m_open.store(false);
    std::vector<anira_ticket> tickets;
    tickets.reserve(4);
    for (int i = 0; i < 4; ++i) {
        tickets.push_back(submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16)));
    }
    uint32_t count = 99;
    ASSERT_EQ(anira_handler_ended(handler.get(), nullptr, &count), ANIRA_OK);
    EXPECT_EQ(count, 0U) << "every job pending";
    EXPECT_TRUE(ended_of(handler.get()).empty());
    engine.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    }
    EXPECT_EQ(ended_of(handler.get()), tickets) << "one at a time: the end order is submit order";
    ASSERT_EQ(anira_handler_ended(handler.get(), nullptr, &count), ANIRA_OK);
    EXPECT_EQ(count, 4U);
    std::array<anira_ticket, 2> two{};
    count = static_cast<uint32_t>(two.size());
    ASSERT_EQ(anira_handler_ended(handler.get(), two.data(), &count), ANIRA_INCOMPLETE);
    EXPECT_EQ(count, 4U) << "the count of them";
    EXPECT_EQ(two[0], tickets[0]);
    EXPECT_EQ(two[1], tickets[1]) << "the earliest ones";
    EXPECT_EQ(ended_of(handler.get()), tickets) << "a look reports nothing away";
    ASSERT_EQ(anira_handler_ticket_close(handler.get(), tickets[1]), ANIRA_OK);
    EXPECT_EQ(ended_of(handler.get()),
              (std::vector<anira_ticket>{tickets[0], tickets[2], tickets[3]}))
        << "a closed ticket leaves the list";
    const anira_ticket last = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    ASSERT_EQ(wait_ended(handler.get(), last), ANIRA_TICKET_DONE);
    EXPECT_EQ(ended_of(handler.get()),
              (std::vector<anira_ticket>{tickets[0], tickets[2], tickets[3], last}));
    for (const anira_ticket ticket : ended_of(handler.get())) {
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    }
    EXPECT_TRUE(ended_of(handler.get()).empty());
    EXPECT_EQ(counts_of(handler.get()).open, 0U);
    {
        // A ticket closed while pending (a job without host memory: a Static model's empty
        // tensors) is never listed.
        IdentityRig rig;
        const std::vector<anira_backend_id> candidates = custom_candidates();
        Handler detaching(context, static_model(), candidates, {}, rig.m_engine.engine());
        ASSERT_EQ(detaching.prepare(async_contract(1, 2)), ANIRA_OK) << detaching.m_err.message;
        rig.m_engine.m_open.store(false);
        const anira_tensor none = empty_tensor();
        anira_ticket detached = ANIRA_TICKET_INVALID;
        ASSERT_EQ(anira_handler_submit(detaching.m_handler,
                                       &none,
                                       1,
                                       &none,
                                       1,
                                       nullptr,
                                       -1.0,
                                       nullptr,
                                       &detached),
                  ANIRA_OK);
        ASSERT_EQ(anira_handler_ticket_close(detaching.m_handler, detached), ANIRA_OK);
        rig.m_engine.m_open.store(true);
        EXPECT_TRUE(wait_until([&] { return counts_of(detaching.m_handler).open == 0U; }));
        EXPECT_TRUE(ended_of(detaching.m_handler).empty());
        EXPECT_EQ(anira_handler_wait_ended(detaching.m_handler, 0.0), ANIRA_TIMEOUT);
    }
    // The refusals.
    EXPECT_EQ(anira_handler_ended(handler.get(), nullptr, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_ended(nullptr, nullptr, &count), ANIRA_ERROR_INVALID_ARGUMENT);
    const Handler unprepared(context, identity_model());
    EXPECT_EQ(anira_handler_ended(unprepared.m_handler, nullptr, &count), ANIRA_ERROR_NOT_PREPARED);
}

// Two threads calling ended() at once see the same tickets, in the same order, every time: there
// is no flag of having been reported.
TEST(AbiJobs, TwoThreadsCallingEndedSeeTheSameTickets) {
    const Context context;
    const IdentityHandler handler(context, async_contract(2, 8));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::vector<anira_ticket> tickets;
    for (int i = 0; i < 6; ++i) {
        outs.push_back(std::make_unique<AlignedFloats>(16));
        tickets.push_back(
            submit_row(handler.get(), row(in.data(), 16), row(outs.back()->data(), 16)));
    }
    for (const anira_ticket ticket : tickets) {
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    }
    const std::vector<anira_ticket> expected = ended_of(handler.get());
    ASSERT_EQ(expected.size(), tickets.size());
    std::atomic<int> disagreements{0};
    std::atomic<int> ready{0};
    const auto look = [&] {
        ready.fetch_add(1);
        while (ready.load() < 2) {}
        for (int i = 0; i < 2000; ++i) {
            if (ended_of(handler.get()) != expected) { disagreements.fetch_add(1); }
        }
    };
    std::thread first(look);
    std::thread second(look);
    first.join();
    second.join();
    EXPECT_EQ(disagreements.load(), 0);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    }
}

// wait_ended() is level-triggered: it returns at once while an ended ticket is open, waits while
// none is, wakes for an end, and answers TIMEOUT at its timeout; the timeout's refusals.
TEST(AbiJobs, WaitEndedReturnsAtOnceWhileAnEndedTicketIsOpenAndWakesForAnEnd) {
    const Context context;
    IdentityHandler handler(context, async_contract(1, 4));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    EXPECT_EQ(anira_handler_wait_ended(handler.get(), 0.0), ANIRA_TIMEOUT) << "nothing ended";
    const auto before = std::chrono::steady_clock::now();
    EXPECT_EQ(anira_handler_wait_ended(handler.get(), 20.0), ANIRA_TIMEOUT);
    EXPECT_GE(std::chrono::steady_clock::now() - before, std::chrono::milliseconds(20));
    AlignedFloats in(16);
    AlignedFloats out(16);
    engine.m_open.store(false);
    const anira_ticket ticket = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    ASSERT_TRUE(engine.wait_entered(1));
    std::atomic<int> woken{ANIRA_ERROR_UNKNOWN};
    std::thread waiter(
        [&] { woken.store(anira_handler_wait_ended(handler.get(), ANIRA_WAIT_FOREVER)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(woken.load(), ANIRA_ERROR_UNKNOWN) << "it waits while the job runs";
    engine.m_open.store(true);
    waiter.join();
    EXPECT_EQ(woken.load(), ANIRA_OK) << "the end woke it";
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(anira_handler_wait_ended(handler.get(), ANIRA_WAIT_FOREVER), ANIRA_OK)
            << "at once while the ended ticket is open";
    }
    ASSERT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    EXPECT_EQ(anira_handler_wait_ended(handler.get(), 0.0), ANIRA_TIMEOUT) << "closed";
    EXPECT_EQ(anira_handler_wait_ended(handler.get(), -2.0), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_wait_ended(handler.get(), std::nan("")), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_wait_ended(nullptr, 0.0), ANIRA_ERROR_INVALID_ARGUMENT);
}

// ticket_wait() waits for one job and answers its status: PENDING at the timeout, the final
// status once it ended, FAILED for a stale ticket and a refused timeout; it neither closes nor
// cancels.
TEST(AbiJobs, TicketWaitWaitsForItsJobAndAnswersItsStatus) {
    const Context context;
    IdentityHandler handler(context, async_contract(1, 4));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    AlignedFloats in(16);
    AlignedFloats out(16);
    engine.m_open.store(false);
    const anira_ticket ticket = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, 0.0), ANIRA_TICKET_PENDING);
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, 10.0), ANIRA_TICKET_PENDING);
    std::thread opener([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        engine.m_open.store(true);
    });
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, ANIRA_WAIT_FOREVER),
              ANIRA_TICKET_DONE);
    opener.join();
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, 0.0), ANIRA_TICKET_DONE)
        << "still open: the wait closed nothing";
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, -2.0), ANIRA_TICKET_FAILED);
    ASSERT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ticket, ANIRA_WAIT_FOREVER),
              ANIRA_TICKET_FAILED)
        << "stale: at once";
    EXPECT_EQ(anira_handler_ticket_wait(handler.get(), ANIRA_TICKET_INVALID, 0.0),
              ANIRA_TICKET_FAILED);
    EXPECT_EQ(anira_handler_ticket_wait(nullptr, ticket, 0.0), ANIRA_TICKET_FAILED);
}

// No end is lost to a waiter: a reaper that waits for every end (wait_ended, then ended and a
// close of each), and four threads that each wait for their own jobs (ticket_wait), against
// submitters on two inference threads. Each wait is bounded at ten seconds, and the jobs end within
// milliseconds: a wait that lasts five seconds or more slept through an end (it returns at its
// bound with the end seen, level-triggered) and fails the test. The end signal's protocol under
// ThreadSanitizer.
TEST(AbiJobs, NoEndIsLostToAWaiter) {
    using std::chrono::steady_clock;
    constexpr auto k_lost = std::chrono::seconds(5);
    const Context context;
    {
        // One input every job reads, declared ahead of the handler so that it outlives every job;
        // the outputs are discarded (the empty tensor), so no two jobs running at once write one
        // destination.
        AlignedFloats in(16);
        const IdentityHandler handler(context, async_contract(2, 16));
        ASSERT_EQ(handler.m_status, ANIRA_OK);
        constexpr int k_submitters = 3;
        constexpr int k_jobs = 100;
        std::atomic<bool> lost{false};
        std::thread reaper([&] {
            int closed = 0;
            while (closed < k_submitters * k_jobs) {
                const auto before = steady_clock::now();
                const anira_status waited = anira_handler_wait_ended(handler.get(), 10000.0);
                if (waited != ANIRA_OK || steady_clock::now() - before >= k_lost) {
                    lost.store(true);
                    return;
                }
                for (const anira_ticket ticket : ended_of(handler.get())) {
                    if (anira_handler_ticket_close(handler.get(), ticket) == ANIRA_OK) { ++closed; }
                }
            }
        });
        std::vector<std::thread> submitters;
        submitters.reserve(k_submitters);
        for (int s = 0; s < k_submitters; ++s) {
            submitters.emplace_back([&] {
                for (int job = 0; job < k_jobs && !lost.load();) {
                    anira_status status = ANIRA_OK;
                    submit_row(handler.get(), row(in.data(), 16), empty_tensor(), &status);
                    if (status == ANIRA_ERROR_CAPACITY) {
                        std::this_thread::yield();
                        continue;
                    }
                    ASSERT_EQ(status, ANIRA_OK);
                    ++job;
                }
            });
        }
        for (std::thread& submitter : submitters) { submitter.join(); }
        reaper.join();
        EXPECT_FALSE(lost.load()) << "a reaper slept through an end";
        if (!lost.load()) { EXPECT_EQ(counts_of(handler.get()).open, 0U); }
    }
    {
        const IdentityHandler handler(context, async_contract(2, 16));
        ASSERT_EQ(handler.m_status, ANIRA_OK);
        std::atomic<int> late{0};
        std::vector<std::thread> waiters;
        waiters.reserve(4);
        for (int w = 0; w < 4; ++w) {
            waiters.emplace_back([&] {
                AlignedFloats in(16);
                AlignedFloats out(16);
                for (int job = 0; job < 100; ++job) {
                    const anira_ticket ticket =
                        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
                    const auto before = steady_clock::now();
                    const anira_ticket_status ended =
                        anira_handler_ticket_wait(handler.get(), ticket, 10000.0);
                    const bool slept_through = steady_clock::now() - before >= k_lost;
                    // The memory outlives the job: on a failure too, its end comes first.
                    EXPECT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
                    EXPECT_EQ(anira_handler_ticket_close(handler.get(), ticket), ANIRA_OK);
                    if (ended != ANIRA_TICKET_DONE || slept_through) {
                        late.fetch_add(1);
                        return;
                    }
                }
            });
        }
        for (std::thread& waiter : waiters) { waiter.join(); }
        EXPECT_EQ(late.load(), 0) << "a ticket_wait slept through its job's end";
    }
}

// on_end runs once per job, behind its end, on the inference thread that ended it (the thread of
// its inference; another inference thread, never the submitter, for a job cancelled before it
// started and for one whose extension nothing consumes), with the handler, the ticket and the
// status; a control entry from inside it is refused (destroy does nothing), and so are the waits;
// the callback-safe entries answer (ended lists the ticket), and it may close its ticket.
TEST(AbiJobs, OnEndRunsOnTheThreadThatEndsTheJobAndRefusesControlEntries) {
    const Context context;
    const ContractHandle contract = async_contract(1, 8);
    // Ahead of the handler (#340): the wake's user data, which a job's on_end may write after a
    // wait saw its end until the handler's destroy returns, and the jobs' memory.
    EndWakes wakes;
    AlignedFloats in(16);
    AlignedFloats out(16);
    IdentityHandler handler(context, contract);
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    wakes.m_handler = handler.get();
    wakes.m_contract = &contract;
    anira_job_options* options = options_waking(wakes);

    wakes.m_call_entries.store(true);
    const anira_ticket done =
        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), nullptr, options);
    ASSERT_TRUE(wait_until([&] { return wakes.m_calls.load() == 1; }));
    wakes.m_call_entries.store(false);
    EXPECT_EQ(wakes.m_tickets[0].load(), done);
    EXPECT_EQ(wakes.m_statuses[0].load(), ANIRA_TICKET_DONE);
    EXPECT_EQ(wakes.m_handlers[0].load(), handler.get());
    EXPECT_EQ(wakes.m_threads[0].load(), engine.m_last_thread.load())
        << "the thread of the job's inference";
    EXPECT_NE(wakes.m_threads[0].load(), std::this_thread::get_id());
    EXPECT_EQ(wakes.m_prepare.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(wakes.m_remove.load(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(wakes.m_ticket_wait.load(), ANIRA_TICKET_FAILED) << "no wait inside a wake";
    EXPECT_EQ(wakes.m_wait_ended.load(), ANIRA_ERROR_INVALID_STATE) << "no wait inside a wake";
    EXPECT_EQ(wakes.m_ended.load(), ANIRA_OK);
    EXPECT_TRUE(wakes.m_listed_itself.load()) << "ended, then woken";
    EXPECT_EQ(anira_handler_ticket_status(handler.get(), done), ANIRA_TICKET_DONE)
        << "the destroy from inside the wake did nothing";
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), done), ANIRA_OK);

    // A job cancelled while queued, behind a running one: woken CANCELLED on an inference thread.
    engine.m_open.store(false);
    const anira_ticket running =
        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), nullptr, options);
    ASSERT_TRUE(engine.wait_entered(2));
    const anira_ticket cancelled =
        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), nullptr, options);
    ASSERT_EQ(anira_handler_ticket_cancel(handler.get(), cancelled), ANIRA_OK);
    engine.m_open.store(true);
    ASSERT_TRUE(wait_until([&] { return wakes.m_calls.load() == 3; }));
    EXPECT_EQ(wakes.m_tickets[1].load(), running);
    EXPECT_EQ(wakes.m_statuses[1].load(), ANIRA_TICKET_DONE);
    EXPECT_EQ(wakes.m_tickets[2].load(), cancelled);
    EXPECT_EQ(wakes.m_statuses[2].load(), ANIRA_TICKET_CANCELLED);
    EXPECT_NE(wakes.m_threads[2].load(), std::this_thread::get_id());
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), running), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), cancelled), ANIRA_OK);

    // A job whose extension nothing consumes: the submit succeeds, the job ends FAILED at its
    // start, its wake on an inference thread, never inside the submit (whose thread this is).
    const std::string ext = "{}";
    ASSERT_EQ(anira_job_options_set_ext_json(options, "test.unconsumed", ext.data(), ext.size()),
              ANIRA_OK);
    anira_status submitted = ANIRA_ERROR_UNKNOWN;
    const anira_ticket failed =
        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), &submitted, options);
    ASSERT_EQ(submitted, ANIRA_OK);
    ASSERT_TRUE(wait_until([&] { return wakes.m_calls.load() == 4; }));
    EXPECT_EQ(wakes.m_tickets[3].load(), failed);
    EXPECT_EQ(wakes.m_statuses[3].load(), ANIRA_TICKET_FAILED);
    EXPECT_NE(wakes.m_threads[3].load(), std::this_thread::get_id());
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), failed), ANIRA_OK);
    anira_job_options_destroy(options);

    // A wake that closes its own ticket: the host's next close answers stale.
    options = options_waking(wakes);
    wakes.m_close.store(true);
    const anira_ticket self_closed =
        submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), nullptr, options);
    ASSERT_TRUE(wait_until([&] { return wakes.m_calls.load() == 5; }));
    EXPECT_EQ(wakes.m_closed.load(), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_close(handler.get(), self_closed), ANIRA_ERROR_TICKET_STALE);
    EXPECT_TRUE(wait_until([&] { return counts_of(handler.get()).open == 0U; }));
    anira_job_options_destroy(options);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    EXPECT_EQ(wakes.m_calls.load(), 5) << "once per job";
}

// A prepare and a destroy end the queued jobs CANCELLED (ANIRA_ERROR_INVALID_STATE) without a wake
// (their tickets go stale with the call); the running job ends on its inference thread and is
// woken there, before the call returns; behind the prepare every ticket of the old table is stale.
// The gate opens a while into the call: a job that ran is woken DONE, and none is woken that did
// not run (on a slow machine a queued job may start before the call took the session off the run
// list, and then it runs and is woken like the first).
TEST(AbiJobs, APrepareAndADestroyEndTheQueuedJobsWithoutAWake) {
    const Context context;
    const ContractHandle contract = async_contract(1, 8);
    for (const bool destroy : {false, true}) {
        EndWakes wakes;
        IdentityRig rig;
        const std::vector<anira_backend_id> candidates = custom_candidates();
        // The jobs' memory, ahead of the handler: it outlives every job.
        AlignedFloats in(16);
        std::vector<std::unique_ptr<AlignedFloats>> outs;
        outs.reserve(3);
        anira_test::JoiningThread opener;
        Handler handler(context, identity_model(), candidates, {}, rig.m_engine.engine());
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        anira_job_options* options = options_waking(wakes);
        rig.m_engine.m_open.store(false);
        std::vector<anira_ticket> tickets;
        tickets.reserve(3);
        for (int i = 0; i < 3; ++i) {
            outs.push_back(std::make_unique<AlignedFloats>(16));
            tickets.push_back(submit_row(handler.m_handler,
                                         row(in.data(), 16),
                                         row(outs.back()->data(), 16),
                                         nullptr,
                                         options));
        }
        anira_job_options_destroy(options);
        ASSERT_TRUE(rig.m_engine.wait_entered(1));
        opener = anira_test::JoiningThread([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            rig.m_engine.m_open.store(true);
        });
        if (destroy) {
            handler.destroy();
        } else {
            ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        }
        const int ran = rig.m_engine.m_calls.load();
        ASSERT_GE(ran, 1);
        EXPECT_LT(ran, 3) << "the call cancelled no queued job: the gate opened too early";
        ASSERT_EQ(wakes.m_calls.load(), ran)
            << "the jobs that ran alone, woken before the call returned";
        EXPECT_EQ(wakes.m_tickets[0].load(), tickets[0]);
        for (int i = 0; i < ran; ++i) {
            const auto at = static_cast<size_t>(i);
            EXPECT_EQ(wakes.m_statuses.at(at).load(), ANIRA_TICKET_DONE);
            EXPECT_NE(wakes.m_threads.at(at).load(), std::this_thread::get_id());
        }
        if (!destroy) {
            for (const anira_ticket ticket : tickets) {
                EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket),
                          ANIRA_ERROR_TICKET_STALE)
                    << "the tickets do not outlive the session";
            }
            EXPECT_TRUE(ended_of(handler.m_handler).empty());
        }
    }
}

// anira never calls a tensor's release: not at a job's end, its close, a prepare that cancels
// queued jobs, nor the handler's destroy.
TEST(AbiJobs, AniraNeverCallsATensorsRelease) {
    static std::atomic<int> releases{0};
    const auto counting_release = [](anira_tensor* /*tensor*/) { releases.fetch_add(1); };
    const Context context;
    {
        // The jobs' memory, ahead of the handler: it outlives every job, the last one's too.
        AlignedFloats in(16);
        std::array<AlignedFloats, 3> outs{AlignedFloats(16), AlignedFloats(16), AlignedFloats(16)};
        IdentityHandler handler(context, async_contract(1, 8));
        ASSERT_EQ(handler.m_status, ANIRA_OK);
        const auto owned = [&](float* data) {
            anira_tensor tensor = row(data, 16);
            tensor.release = +counting_release;
            tensor.manager_ctx = data;
            return tensor;
        };
        const anira_ticket ended =
            submit_row(handler.get(), owned(in.data()), owned(outs[0].data()));
        ASSERT_EQ(wait_ended(handler.get(), ended), ANIRA_TICKET_DONE);
        ASSERT_EQ(anira_handler_ticket_close(handler.get(), ended), ANIRA_OK);
        handler.m_rig.m_engine.m_open.store(false);
        submit_row(handler.get(), owned(in.data()), owned(outs[1].data()));
        ASSERT_TRUE(handler.m_rig.m_engine.wait_entered(2));
        submit_row(handler.get(), owned(in.data()), owned(outs[2].data()));
        handler.m_rig.m_engine.m_open.store(true);
        ASSERT_EQ(handler.m_handler.prepare(async_contract(1, 8)), ANIRA_OK);
        submit_row(handler.get(), owned(in.data()), owned(outs[0].data()));
    }
    EXPECT_EQ(releases.load(), 0);
}

// ============================================================================================
// The job stream (D5)
// ============================================================================================

namespace {

/// The model of the stream tests: a Buffer "in" and "out" of [1, T] (T up to 64) and a declared
/// State pair of two floats, "state_in" fed by "state_out".
ModelConfig counting_state_model() {
    ModelConfig model = custom_model(1);
    model.input(buffer_tensor("in", 64));
    TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 2);
    EXPECT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    model.input(state_in);
    model.output(buffer_tensor("out", 64, /*window=*/false));
    TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 2);
    model.output(state_out);
    return model;
}

/// An engine over counting_state_model(), behind a gate: every element of "out" is the first
/// element of the state the inference read, and the state it writes is that plus one. A job's
/// output says how many inferences of its stream ran before it.
class StateCountingEngine : public EnteringGate {
public:
    StateCountingEngine() { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const auto* state_in =
            static_cast<const float*>(anira_tensor_data(&ctx.inputs[1], ANIRA_DTYPE_F32));
        auto* out = static_cast<float*>(anira_tensor_data(&ctx.outputs[0], ANIRA_DTYPE_F32));
        auto* state_out = static_cast<float*>(anira_tensor_data(&ctx.outputs[1], ANIRA_DTYPE_F32));
        if (state_in == nullptr || out == nullptr || state_out == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        const float seen = state_in[0];
        const size_t count = anira_test::elements_of(ctx.outputs[0]);
        for (size_t i = 0; i < count; ++i) { out[i] = seen; }
        state_out[0] = seen + 1.0F;
        state_out[1] = state_in[1];
        return ANIRA_OK;
    }
};

/// A handler over counting_state_model() and its engine, with a processor whose reset counts.
struct StreamHandler {
    explicit StreamHandler(const Context& context)
        : m_handler(context,
                    counting_state_model(),
                    m_candidates,
                    std::array<anira_processor_desc, 1>{processor(m_resets)},
                    m_engine.engine()) {
        m_status = m_handler.prepare(async_contract());
    }

    static anira_processor_desc processor(std::atomic<int>& resets) {
        anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
        desc.user_data = &resets;
        desc.reset = counting_reset;
        return desc;
    }

    /// Submits a job of `stream` into `out` (16 floats); the ticket.
    anira_ticket submit(anira_job_stream stream, AlignedFloats& in, AlignedFloats& out) {
        anira_job_options* options = nullptr;
        EXPECT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_stream(options, stream), ANIRA_OK);
        const anira_tensor none = empty_tensor();
        const std::array<anira_tensor, 2> inputs{row(in.data(), 16), none};
        const std::array<anira_tensor, 2> outputs{row(out.data(), 16), none};
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        EXPECT_EQ(anira_handler_submit(m_handler.m_handler,
                                       inputs.data(),
                                       2,
                                       outputs.data(),
                                       2,
                                       options,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_OK);
        anira_job_options_destroy(options);
        return ticket;
    }

    std::atomic<int> m_resets{0};
    StateCountingEngine m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

}  // namespace

// A NEW job (the default) starts the declared state from zeros and the processor's reset runs
// ahead of it; a CONTINUE job runs with the state its stream's previous job left, in submit order;
// a cancelled job leaves the state as it was; the first job of a prepare continues nothing.
TEST(AbiJobs, NewJobsStartFromZerosAndContinueJobsCarryTheStateInSubmitOrder) {
    const Context context(2);
    StreamHandler handler(context);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    anira_handler* h = handler.m_handler.m_handler;
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> owned;
    owned.reserve(8);
    for (int i = 0; i < 8; ++i) { owned.push_back(std::make_unique<AlignedFloats>(16)); }
    const auto outs = [&owned](size_t i) -> AlignedFloats& { return *owned.at(i); };
    // Behind a closed gate, so the stream's order is the submit order alone.
    handler.m_engine.m_open.store(false);
    const std::array<anira_job_stream, 5> streams{ANIRA_JOB_STREAM_NEW,
                                                  ANIRA_JOB_STREAM_CONTINUE,
                                                  ANIRA_JOB_STREAM_CONTINUE,
                                                  ANIRA_JOB_STREAM_NEW,
                                                  ANIRA_JOB_STREAM_CONTINUE};
    std::vector<anira_ticket> tickets;
    tickets.reserve(streams.size());
    for (size_t i = 0; i < streams.size(); ++i) {
        tickets.push_back(handler.submit(streams.at(i), in, outs(i)));
    }
    handler.m_engine.m_open.store(true);
    const std::array<float, 5> seen{0.0F, 1.0F, 2.0F, 0.0F, 1.0F};
    for (size_t i = 0; i < tickets.size(); ++i) {
        ASSERT_EQ(wait_ended(h, tickets[i]), ANIRA_TICKET_DONE);
        EXPECT_EQ(outs(i)[0], seen.at(i)) << "job " << i;
        EXPECT_EQ(outs(i)[15], seen.at(i)) << "job " << i;
        ASSERT_EQ(anira_handler_ticket_close(h, tickets[i]), ANIRA_OK);
    }
    EXPECT_EQ(handler.m_resets.load(), 2) << "one reset per NEW job";

    // A cancelled job of the stream: the next one reads the state the one before it left.
    handler.m_engine.m_open.store(false);
    const anira_ticket head = handler.submit(ANIRA_JOB_STREAM_NEW, in, outs(0));
    ASSERT_TRUE(handler.m_engine.wait_entered(6));
    const anira_ticket dropped = handler.submit(ANIRA_JOB_STREAM_CONTINUE, in, outs(1));
    const anira_ticket next = handler.submit(ANIRA_JOB_STREAM_CONTINUE, in, outs(2));
    ASSERT_EQ(anira_handler_ticket_cancel(h, dropped), ANIRA_OK);
    handler.m_engine.m_open.store(true);
    ASSERT_EQ(wait_ended(h, head), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(h, dropped), ANIRA_TICKET_CANCELLED);
    ASSERT_EQ(wait_ended(h, next), ANIRA_TICKET_DONE);
    EXPECT_EQ(outs(0)[0], 0.0F);
    EXPECT_EQ(outs(2)[0], 1.0F) << "the cancelled job ran nothing and left the state";
    for (const anira_ticket ticket : {head, dropped, next}) {
        ASSERT_EQ(anira_handler_ticket_close(h, ticket), ANIRA_OK);
    }

    // A prepare starts the stream over: its first job continues nothing.
    ASSERT_EQ(handler.m_handler.prepare(async_contract()), ANIRA_OK);
    const int resets = handler.m_resets.load();
    const anira_ticket first = handler.submit(ANIRA_JOB_STREAM_CONTINUE, in, outs(3));
    const anira_ticket second = handler.submit(ANIRA_JOB_STREAM_CONTINUE, in, outs(4));
    ASSERT_EQ(wait_ended(h, first), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(h, second), ANIRA_TICKET_DONE);
    EXPECT_EQ(outs(3)[0], 0.0F) << "from zeros";
    EXPECT_EQ(outs(4)[0], 1.0F);
    EXPECT_EQ(handler.m_resets.load(), resets + 1);
}

// Jobs of one stream submitted from two threads at once, NEW and CONTINUE mixed: each job reads the
// state its stream's previous job left, in the order the jobs ran (which the engine records), as
// if one thread had submitted them in that order.
TEST(AbiJobs, ConcurrentSubmittersOfOneStreamGetTheStateOfTheRunOrder) {
    const Context context(2);
    constexpr size_t k_per_thread = 12;
    // The jobs' memory, ahead of the handler: it outlives every job, on a failure too.
    std::vector<std::unique_ptr<AlignedFloats>> memory;
    memory.reserve((2 * k_per_thread) + 1);
    for (size_t i = 0; i < (2 * k_per_thread) + 1; ++i) {
        memory.push_back(std::make_unique<AlignedFloats>(16));
    }
    AlignedFloats& in = *memory.back();
    StreamHandler handler(context);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    anira_handler* h = handler.m_handler.m_handler;
    std::array<std::array<anira_ticket, k_per_thread>, 2> tickets{};
    std::array<std::array<anira_job_stream, k_per_thread>, 2> streams{};
    // Every thread's jobs: NEW at every third, CONTINUE between.
    for (size_t t = 0; t < 2; ++t) {
        for (size_t j = 0; j < k_per_thread; ++j) {
            streams.at(t).at(j) =
                (j + t) % 3 == 0 ? ANIRA_JOB_STREAM_NEW : ANIRA_JOB_STREAM_CONTINUE;
        }
    }
    std::atomic<int> ready{0};
    const auto submit_all = [&](size_t t) {
        ready.fetch_add(1);
        while (ready.load() < 2) {}
        for (size_t j = 0; j < k_per_thread; ++j) {
            tickets.at(t).at(j) =
                handler.submit(streams.at(t).at(j), in, *memory.at((t * k_per_thread) + j));
        }
    };
    std::thread first(submit_all, 0);
    std::thread second(submit_all, 1);
    first.join();
    second.join();
    // The run order, from the engine's record of the first inferences' tickets.
    std::vector<anira_ticket> order;
    order.reserve(2 * k_per_thread);
    for (size_t t = 0; t < 2; ++t) {
        for (size_t j = 0; j < k_per_thread; ++j) {
            ASSERT_EQ(wait_ended(h, tickets.at(t).at(j)), ANIRA_TICKET_DONE);
        }
    }
    for (size_t i = 0; i < 2 * k_per_thread; ++i) {
        order.push_back(handler.m_engine.m_order.at(i).load());
    }
    float state = 0.0F;
    bool started = false;
    for (const anira_ticket ran : order) {
        size_t thread = 2;
        size_t job = 0;
        for (size_t t = 0; t < 2; ++t) {
            for (size_t j = 0; j < k_per_thread; ++j) {
                if (tickets.at(t).at(j) == ran) {
                    thread = t;
                    job = j;
                }
            }
        }
        ASSERT_LT(thread, 2U) << "an inference of no job";
        const bool fresh = !started || streams.at(thread).at(job) == ANIRA_JOB_STREAM_NEW;
        state = fresh ? 0.0F : state + 1.0F;
        started = true;
        EXPECT_EQ((*memory.at((thread * k_per_thread) + job))[0], state)
            << "thread " << thread << " job " << job;
    }
    for (size_t t = 0; t < 2; ++t) {
        for (size_t j = 0; j < k_per_thread; ++j) {
            EXPECT_EQ(anira_handler_ticket_close(h, tickets.at(t).at(j)), ANIRA_OK);
        }
    }
}

// The setters' refusals: a NULL options, an unknown stream; NULL clears the wake.
TEST(AbiJobs, TheStreamAndTheWakeSettersRefuseWhatTheyCannotTake) {
    anira_job_options* options = nullptr;
    ASSERT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    EXPECT_EQ(anira_job_options_set_stream(nullptr, ANIRA_JOB_STREAM_NEW),
              ANIRA_ERROR_INVALID_ARGUMENT);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    EXPECT_EQ(anira_job_options_set_stream(options, static_cast<anira_job_stream>(2)),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_job_options_set_stream(options, ANIRA_JOB_STREAM_CONTINUE), ANIRA_OK);
    EXPECT_EQ(options->m_stream, ANIRA_JOB_STREAM_CONTINUE);
    EndWakes wakes;
    EXPECT_EQ(anira_job_options_set_on_end(nullptr, record_end, &wakes),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_job_options_set_on_end(options, record_end, &wakes), ANIRA_OK);
    EXPECT_EQ(anira_job_options_set_on_end(options, nullptr, &wakes), ANIRA_OK);
    EXPECT_EQ(options->m_on_end, nullptr);
    EXPECT_EQ(options->m_on_end_user_data, nullptr);
    anira_job_options_destroy(options);
}

// Within one priority the run list takes the job due first, across REALTIME handlers (a job
// without a deadline last); a handler's own jobs start in submit order (its ring). Under NORMAL a
// deadline orders nothing: the job goes on the ring as one without, and the ticket keeps it.
TEST(AbiJobs, TheRunListTakesTheJobDueFirstUnderRealtimeAndNoneUnderNormal) {
    const Context context(1);
    IdentityHandler blocker(context, async_contract(1));
    IdentityHandler none(context, async_contract(1));
    IdentityHandler late(context, async_contract(1));
    IdentityHandler soon(context, async_contract(1));
    for (const IdentityHandler* handler : {&blocker, &none, &late, &soon}) {
        ASSERT_EQ(handler->m_status, ANIRA_OK) << handler->m_handler.m_err.message;
    }
    EnteringGate& gate = blocker.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 4> outs{AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16)};
    const anira_ticket first =
        submit_row(blocker.get(), row(in.data(), 16), row(outs[0].data(), 16));
    ASSERT_TRUE(gate.wait_entered(1)) << "the one realtime thread is busy";
    const double now = anira_now_ms();
    const anira_ticket a = submit_row(none.get(), row(in.data(), 16), row(outs[1].data(), 16));
    const anira_ticket b = submit_row(late.get(),
                                      row(in.data(), 16),
                                      row(outs[2].data(), 16),
                                      nullptr,
                                      nullptr,
                                      now + 1e6);
    // Deadlines far enough ahead that every job ends DONE, not LATE (#354).
    const anira_ticket c = submit_row(soon.get(),
                                      row(in.data(), 16),
                                      row(outs[3].data(), 16),
                                      nullptr,
                                      nullptr,
                                      now + 6e4);
    gate.m_open.store(true);
    ASSERT_EQ(wait_ended(blocker.get(), first), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(none.get(), a), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(late.get(), b), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(soon.get(), c), ANIRA_TICKET_DONE);
    const uint32_t stamp_a = none.m_rig.m_engine.m_stamps.at(0).load();
    const uint32_t stamp_b = late.m_rig.m_engine.m_stamps.at(0).load();
    const uint32_t stamp_c = soon.m_rig.m_engine.m_stamps.at(0).load();
    EXPECT_LT(stamp_c, stamp_b) << "the earlier deadline first";
    EXPECT_LT(stamp_b, stamp_a) << "a job without a deadline last";

    // Under NORMAL the job's reference carries no deadline; its ticket keeps it.
    IdentityHandler normal(context, normal_contract(1));
    ASSERT_EQ(normal.m_status, ANIRA_OK) << normal.m_handler.m_err.message;
    normal.m_rig.m_engine.m_open.store(false);
    const anira_ticket running =
        submit_row(normal.get(), row(in.data(), 16), row(outs[0].data(), 16));
    ASSERT_TRUE(normal.m_rig.m_engine.wait_entered(1));
    const anira_ticket queued = submit_row(normal.get(),
                                           row(in.data(), 16),
                                           row(outs[1].data(), 16),
                                           nullptr,
                                           nullptr,
                                           now + 6e4);
    uint64_t head = 0;
    anira::scheduler::ChunkRef ref;
    ASSERT_TRUE(normal.get()->m_jobs->session().m_actor.peek(head, ref));
    EXPECT_EQ(ref.m_deadline_ns, INT64_MAX);
    EXPECT_GE(info_of(normal.get(), queued).deadline_ms, now + 6e4 - 1.0);
    normal.m_rig.m_engine.m_open.store(true);
    EXPECT_EQ(wait_ended(normal.get(), running), ANIRA_TICKET_DONE);
    EXPECT_EQ(wait_ended(normal.get(), queued), ANIRA_TICKET_DONE);
}

// On one realtime thread that serves both classes (the normal threads ANIRA_THREADS_SHARED), a
// NORMAL Async handler's job waits behind a REALTIME one submitted after it: the thread takes
// REALTIME work first (#342).
TEST(AbiJobs, ANormalJobWaitsBehindARealtimeOneOnASharedThread) {
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = ANIRA_THREADS_SHARED});
    IdentityHandler realtime(context, async_contract(1));
    IdentityHandler normal(context, normal_contract(1));
    ASSERT_EQ(realtime.m_status, ANIRA_OK);
    ASSERT_EQ(normal.m_status, ANIRA_OK);
    EnteringGate& gate = realtime.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 3> outs{AlignedFloats(16), AlignedFloats(16), AlignedFloats(16)};
    const anira_ticket blocking =
        submit_row(realtime.get(), row(in.data(), 16), row(outs[0].data(), 16));
    ASSERT_TRUE(gate.wait_entered(1));
    const anira_ticket background =
        submit_row(normal.get(), row(in.data(), 16), row(outs[1].data(), 16));
    const anira_ticket urgent =
        submit_row(realtime.get(), row(in.data(), 16), row(outs[2].data(), 16));
    gate.m_open.store(true);
    ASSERT_EQ(wait_ended(realtime.get(), blocking), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(realtime.get(), urgent), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(normal.get(), background), ANIRA_TICKET_DONE);
    EXPECT_EQ(gate.m_order.at(1).load(), urgent);
    EXPECT_LT(gate.m_stamps.at(1).load(), normal.m_rig.m_engine.m_stamps.at(0).load())
        << "the REALTIME job submitted later ran first";
}

// With normal threads of their own, a NORMAL Async handler's job runs there while the one
// realtime thread is busy with a REALTIME job: the classes take no thread from each other (#342).
TEST(AbiJobs, ANormalJobRunsOnTheNormalThreadsBesideABusyRealtimeOne) {
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1});
    IdentityHandler realtime(context, async_contract(1));
    const IdentityHandler normal(context, normal_contract(1));
    ASSERT_EQ(realtime.m_status, ANIRA_OK);
    ASSERT_EQ(normal.m_status, ANIRA_OK);
    EXPECT_EQ(anira_num_normal_threads(), 1U) << "the first NORMAL prepare starts the group";
    EnteringGate& gate = realtime.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    const anira_ticket blocking =
        submit_row(realtime.get(), row(in.data(), 16), row(outs[0].data(), 16));
    ASSERT_TRUE(gate.wait_entered(1));
    const anira_ticket background =
        submit_row(normal.get(), row(in.data(), 16), row(outs[1].data(), 16));
    EXPECT_EQ(wait_ended(normal.get(), background), ANIRA_TICKET_DONE)
        << "the NORMAL job waited for the realtime thread";
    gate.m_open.store(true);
    EXPECT_EQ(wait_ended(realtime.get(), blocking), ANIRA_TICKET_DONE);
}

// An input reads released once anira reads it no more: a staged one behind its copy (while the
// inference runs), one bound in place behind the inference, an empty Static one at once.
TEST(AbiJobs, AnInputReadsReleasedOnceAniraReadsItNoMore) {
    const Context context;
    IdentityHandler handler(context, async_contract(2));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    engine.m_open.store(false);
    AlignedFloats in(16);
    AlignedFloats strided_data(32);
    AlignedFloats out_in_place(16);
    AlignedFloats out_staged(16);
    const anira_ticket in_place =
        submit_row(handler.get(), row(in.data(), 16), row(out_in_place.data(), 16));
    anira_tensor strided = row(strided_data.data(), 16);
    strided.strides[0] = 32;
    strided.strides[1] = 2;
    const anira_ticket staged = submit_row(handler.get(), strided, row(out_staged.data(), 16));
    ASSERT_TRUE(engine.wait_entered(2));
    anira_sync_token token{};
    EXPECT_EQ(anira_handler_ticket_input_released(handler.get(), in_place, 0, &token),
              ANIRA_PENDING)
        << "the engine reads the host's memory in place";
    EXPECT_EQ(anira_handler_ticket_input_released(handler.get(), staged, 0, &token), ANIRA_OK)
        << "the staged copy was taken ahead of the inference";
    EXPECT_EQ(token.kind, static_cast<uint32_t>(ANIRA_SYNC_NONE));
    engine.m_open.store(true);
    ASSERT_EQ(wait_ended(handler.get(), in_place), ANIRA_TICKET_DONE);
    ASSERT_EQ(wait_ended(handler.get(), staged), ANIRA_TICKET_DONE);
    EXPECT_EQ(anira_handler_ticket_input_released(handler.get(), in_place, 0, &token), ANIRA_OK);

    // A Static-only job whose input takes the handler's store borrows nothing of the host's on
    // that side: released at once, while queued.
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler stored(context, static_model(), candidates, {}, rig.m_engine.engine());
    ASSERT_EQ(stored.prepare(async_contract(1)), ANIRA_OK) << stored.m_err.message;
    rig.m_engine.m_open.store(false);
    AlignedFloats copy(4);
    AlignedFloats copy_queued(4);
    const anira_tensor none = empty_tensor();
    const anira_tensor out = of_shape(copy.data(), {4});
    const anira_tensor out_queued = of_shape(copy_queued.data(), {4});
    anira_ticket running = ANIRA_TICKET_INVALID;
    anira_ticket queued = ANIRA_TICKET_INVALID;
    ASSERT_EQ(
        anira_handler_submit(stored.m_handler, &none, 1, &out, 1, nullptr, -1.0, nullptr, &running),
        ANIRA_OK);
    ASSERT_TRUE(rig.m_engine.wait_entered(1));
    ASSERT_EQ(anira_handler_submit(stored.m_handler,
                                   &none,
                                   1,
                                   &out_queued,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &queued),
              ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_status(stored.m_handler, queued), ANIRA_TICKET_PENDING);
    EXPECT_EQ(anira_handler_ticket_input_released(stored.m_handler, queued, 0, &token), ANIRA_OK);
    rig.m_engine.m_open.store(true);
    EXPECT_EQ(wait_ended(stored.m_handler, running), ANIRA_TICKET_DONE);
    EXPECT_EQ(wait_ended(stored.m_handler, queued), ANIRA_TICKET_DONE);
}

// A follower ahead of its anchor in the input list is checked against the anchor's extent as the
// host gives it, before the anchor's own check: a Time extent near int64's end, by the ratio,
// refuses the job (the product is checked), never overflows.
TEST(AbiJobs, AFollowerOfAnAnchorExtentNearInt64sEndIsRefused) {
    const Context context;
    ModelConfig model = custom_model();
    TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
    cond.time_ratio(2, 1);
    model.input(cond);
    model.input(buffer_tensor("in", 1024));
    model.output(buffer_tensor("out", 1024, /*window=*/false));
    model.anchor("in");
    const IdentityHandler handler(context, async_contract(), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats data(64);
    std::array<anira_tensor, 2> inputs{row(data.data(), 32), row(data.data(), 16)};
    inputs[1].shape[1] = INT64_MAX;
    const anira_tensor out = row(data.data(), 16);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(anira_handler_submit(handler.get(),
                                   inputs.data(),
                                   2,
                                   &out,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
}

// A follower's range counts whole multiples of its ratio's denominator (an anchor window k * den
// gives k * num), with no rest product: under the ratio (2^31 + 1)/(2^32 + 1) the anchor window
// 2^32 + 1 gives 2^31 + 1, though the anchor's smallest 2^32 by the numerator passes int64. It
// prepares: no storage under ZERO_COPY, the Static output's alone (64 bits: the anchor's 16 GiB).
TEST(AbiJobs, AFollowersRangeCountsWholeMultiplesOfItsDenominator) {
    const Context context;
    ModelConfig model = custom_model();
    TensorSpec in = buffer_tensor("in", (int64_t{1} << 32) + 1);
    in.window(int64_t{1} << 32, (int64_t{1} << 32) + 1, 0);
    model.input(in);
    TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
    cond.time_ratio((int64_t{1} << 31) + 1, (int64_t{1} << 32) + 1);
    model.input(cond);
    model.output(anira_test::static_tensor("copy", {4}));
    anira::Async async;
    async.edge_cost = ANIRA_EDGE_ZERO_COPY;
    const IdentityHandler handler(context, ContractHandle(async), std::move(model));
    EXPECT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
}

// A follower of ratio 3/4 under an anchor of [1, 7] takes a whole count only at the anchor's
// window 4 (k * 4 gives k * 3): its largest window, its storage and its report row are 3, and a
// job at 4 writes 3 output samples; a job at 6 gives it no count and is refused at submit.
TEST(AbiJobs, AFollowerOfAReducedRatioRunsOnlyOnMultiplesOfItsDenominator) {
    const Context context;
    ModelConfig model = custom_model();
    model.input(buffer_tensor("in", 7));
    TensorSpec out = buffer_tensor("out", k_window_max, /*window=*/false);
    out.time_ratio(3, 4);
    model.output(out);
    const IdentityHandler handler(context, async_contract(), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    const anira_plan_report* report = anira_handler_plan_report(handler.get());
    ASSERT_NE(report, nullptr);
    std::array<anira_plan_slot, 1> rows{};
    uint32_t count = 1;
    ASSERT_EQ(anira_plan_report_slots(report,
                                      0,
                                      /*inputs=*/0,
                                      sizeof(anira_plan_slot),
                                      &count,
                                      rows.data()),
              ANIRA_OK);
    ASSERT_EQ(count, 1U);
    EXPECT_EQ(rows[0].window, 3) << "the count the anchor's window 4 gives, not 7 * 3 / 4";

    AlignedFloats source(8);
    AlignedFloats made(8);
    std::ranges::fill(made.span(), -1.0F);
    anira_status status = ANIRA_OK;
    const anira_ticket ticket =
        submit_row(handler.get(), row(source.data(), 4), row(made.data(), 3), &status);
    ASSERT_EQ(status, ANIRA_OK);
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    size_t extent = 0;
    ASSERT_EQ(anira_handler_ticket_output_extent(handler.get(), ticket, 0, &extent), ANIRA_OK);
    EXPECT_EQ(extent, 3U);
    for (size_t i = 0; i < 3; ++i) { EXPECT_EQ(made[i], 0.0F) << i; }
    EXPECT_EQ(made[3], -1.0F) << "three samples written, no more";
    EXPECT_EQ(submit_row(handler.get(), row(source.data(), 6), row(made.data(), 4), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "6 is no multiple of 4";
    // 5 by 3/4 truncates to 3, a legal window of the output: only the exact count refuses it.
    EXPECT_EQ(submit_row(handler.get(), row(source.data(), 5), row(made.data(), 3), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CONFIG) << "5 is no multiple of 4";
}

// A host descriptor that reaches past anira's bounds is refused at submit before any product or
// address over it (the packed strides, the conformance check, the copies), under an unbounded
// window that bounds no extent: extents whose count passes int64 ([2, 2^62] floats), a stride
// whose largest offset passes ptrdiff_t in bytes, strides whose sum passes int64, and a
// byte_offset that with the largest offset passes ptrdiff_t (alone, or beside 12 bytes). A planar
// tensor's strides[0] reaches nothing (it is refused only for the staging the window cannot hold).
TEST(AbiJobs, ADescriptorReachingPastItsBoundsIsRefused) {
    const Context context;
    ModelConfig model = custom_model();
    for (const bool is_input : {true, false}) {
        TensorSpec spec(is_input ? "in" : "out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        spec.axis(0, ANIRA_AXIS_ANY, 2).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        if (is_input) {
            model.input(spec);
        } else {
            model.output(spec);
        }
    }
    const IdentityHandler handler(context, async_contract(), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats data(16);
    anira_tensor input{};
    const std::array<int64_t, 2> past{2, int64_t{1} << 62};
    anira_tensor_init_host(&input, data.data(), ANIRA_DTYPE_F32, 2, past.data());
    anira_tensor output{};
    anira_tensor_init_host(&output, data.data(), ANIRA_DTYPE_F32, 2, past.data());
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    // A planar [2, 2] with strides {2^62, 1}: strides[0] is ignored by the reach as well, so
    // the descriptor passes, and the staging an unbounded window cannot hold refuses it (CONFIG).
    {
        const std::array<const void*, 2> planes{data.data(), data.data() + 4};
        const std::array<int64_t, 2> two_by_two{2, 2};
        anira_tensor planar{};
        anira_tensor_init_host_planar(&planar,
                                      static_cast<const void*>(planes.data()),
                                      2,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      two_by_two.data());
        planar.strides[0] = int64_t{1} << 62;
        planar.strides[1] = 1;
        anira_tensor packed{};
        anira_tensor_init_host(&packed, data.data() + 8, ANIRA_DTYPE_F32, 2, two_by_two.data());
        EXPECT_EQ(anira_handler_submit(handler.get(),
                                       &planar,
                                       1,
                                       &packed,
                                       1,
                                       nullptr,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_ERROR_CONFIG)
            << "a planar tensor's strides[0] reaches nothing";
        EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    }
    // Strides that reach past it with few elements: [2, 2] at a stride of 2^62 on the channel.
    const std::array<int64_t, 2> two{2, 2};
    anira_tensor_init_host(&input, data.data(), ANIRA_DTYPE_F32, 2, two.data());
    input.strides[0] = int64_t{1} << 62;
    input.strides[1] = 1;
    anira_tensor_init_host(&output, data.data(), ANIRA_DTYPE_F32, 2, two.data());
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "2^62 elements of 4 bytes";
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    // Strides whose sum passes int64 with few elements: [2, 3] at 2^62 on both axes.
    const std::array<int64_t, 2> six{2, 3};
    anira_tensor_init_host(&input, data.data(), ANIRA_DTYPE_F32, 2, six.data());
    input.strides[0] = int64_t{1} << 62;
    input.strides[1] = int64_t{1} << 62;
    anira_tensor_init_host(&output, data.data(), ANIRA_DTYPE_F32, 2, six.data());
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "2^62 + 2 * 2^62 elements";
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    // A byte_offset past ptrdiff_t beside a packed [2, 2].
    const std::array<int64_t, 2> four{2, 2};
    anira_tensor_init_host(&input, data.data(), ANIRA_DTYPE_F32, 2, four.data());
    input.byte_offset = uint64_t{1} << 63;
    anira_tensor_init_host(&output, data.data(), ANIRA_DTYPE_F32, 2, four.data());
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "a byte_offset of 2^63";
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    input.byte_offset = (uint64_t{1} << 63) - 8;
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_ERROR_INVALID_ARGUMENT)
        << "2^63 - 8 bytes in, beside a largest offset of 12 bytes";
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
}

// A descriptor whose memory or strides cannot address it is refused at submit, no ticket: packed
// memory two bytes off its element size (by its byte_offset), a stride of 0 on an axis longer
// than 1 beside a stride given, and a negative stride, on an axis of one element too (the sign
// has no extent condition).
TEST(AbiJobs, ADescriptorThatCannotAddressItsElementsIsRefused) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats data(32);
    AlignedFloats made(16);
    anira_status status = ANIRA_OK;
    anira_tensor in = row(data.data(), 16);
    in.byte_offset = 2;
    EXPECT_EQ(submit_row(handler.get(), in, row(made.data(), 16), &status), ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << "two bytes off a float";
    for (const int64_t stride : {int64_t{0}, int64_t{-1}}) {
        anira_tensor strided = row(data.data(), 16);
        strided.strides[0] = 16;
        strided.strides[1] = stride;
        EXPECT_EQ(submit_row(handler.get(), strided, row(made.data(), 16), &status),
                  ANIRA_TICKET_INVALID)
            << stride;
        EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << stride;
    }
    anira_tensor negative_unit = row(data.data(), 16);
    negative_unit.strides[0] = -1;
    negative_unit.strides[1] = 1;
    EXPECT_EQ(submit_row(handler.get(), negative_unit, row(made.data(), 16), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT)
        << "a negative stride on an axis of one element";
}

// A stride of 0 on an axis of one element is no refusal (the axis is never stepped): the job runs.
TEST(AbiJobs, AStrideOfZeroOnAnAxisOfOneElementIsAccepted) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats data(16);
    AlignedFloats made(16);
    anira_status status = ANIRA_OK;
    for (size_t i = 0; i < 16; ++i) { data[i] = static_cast<float>(i) + 1.0F; }
    std::ranges::fill(made.span(), -1.0F);
    anira_tensor zero_unit = row(data.data(), 16);
    zero_unit.strides[0] = 0;
    zero_unit.strides[1] = 1;
    const anira_ticket ticket = submit_row(handler.get(), zero_unit, row(made.data(), 16), &status);
    ASSERT_EQ(status, ANIRA_OK) << "a stride of 0 on an axis of one element";
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 16; ++i) { EXPECT_EQ(made[i], data[i]) << i; }
}

// A planar tensor as tensor.h describes it: its plane count is its shape[0] (a count that differs
// is refused before a plane is read), strides[0] is ignored (strides {k, 0} are packed planes),
// and an axis of one element is never stepped, whatever its stride: the copy of such a job is
// right and forms no product past int64.
TEST(AbiJobs, APlanarTensorIsReadAsTensorHDescribesIt) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats source(16);
    for (size_t i = 0; i < 16; ++i) { source[i] = static_cast<float>(i) + 1.0F; }
    AlignedFloats made(16);
    const std::array<const float*, 1> planes{source.data()};
    const auto submit = [&](anira_tensor& in, int64_t n, anira_status& status) {
        const anira_tensor out = row(made.data(), n);
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        status =
            anira_handler_submit(handler.get(), &in, 1, &out, 1, nullptr, -1.0, nullptr, &ticket);
        return ticket;
    };
    anira_status status = ANIRA_OK;
    {
        const std::array<int64_t, 2> shape{1, 16};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        in.shape[0] = 2;
        EXPECT_EQ(submit(in, 16, status), ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << "two planes named, one given";
    }
    {
        // A plane that does not start on a multiple of the element size.
        const std::array<const void*, 1> misaligned{
            static_cast<const void*>(reinterpret_cast<const char*>(source.data()) + 1)};  // NOLINT
        const std::array<int64_t, 2> shape{1, 8};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(misaligned.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        EXPECT_EQ(submit(in, 8, status), ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << "a plane one byte off";
        // An aligned plane two bytes in by the byte_offset.
        const std::array<int64_t, 2> eight{1, 8};
        anira_tensor offset{};
        anira_tensor_init_host_planar(&offset,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      eight.data());
        offset.byte_offset = 2;
        EXPECT_EQ(submit(offset, 8, status), ANIRA_TICKET_INVALID);
        EXPECT_EQ(status, ANIRA_ERROR_INVALID_ARGUMENT) << "the byte_offset counts per plane";
    }
    {
        const std::array<int64_t, 2> shape{1, 16};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        in.strides[0] = 16;
        in.strides[1] = 0;
        std::ranges::fill(made.span(), -1.0F);
        const anira_ticket ticket = submit(in, 16, status);
        ASSERT_EQ(status, ANIRA_OK) << "strides {16, 0}: packed planes";
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        for (size_t i = 0; i < 16; ++i) { EXPECT_EQ(made[i], source[i]) << i; }
    }
    {
        // strides[0] is ignored by the stride checks too: a negative one is no refusal.
        const std::array<int64_t, 2> shape{1, 16};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        in.strides[0] = -1;
        in.strides[1] = 1;
        std::ranges::fill(made.span(), -1.0F);
        const anira_ticket ticket = submit(in, 16, status);
        ASSERT_EQ(status, ANIRA_OK) << "strides {-1, 1} under PLANAR";
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        for (size_t i = 0; i < 16; ++i) { EXPECT_EQ(made[i], source[i]) << i; }
    }
    {
        const std::array<int64_t, 2> shape{1, 1};
        anira_tensor in{};
        anira_tensor_init_host_planar(&in,
                                      static_cast<const void*>(planes.data()),
                                      1,
                                      ANIRA_DTYPE_F32,
                                      2,
                                      shape.data());
        in.strides[1] = int64_t{1} << 62;
        std::ranges::fill(made.span(), -1.0F);
        const anira_ticket ticket = submit(in, 1, status);
        ASSERT_EQ(status, ANIRA_OK) << "an axis of one element is never stepped";
        ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(made[0], source[0]);
        EXPECT_EQ(made[1], -1.0F);
    }
}

// A padded job's window is counted without an addition past int64: a one-byte anchor of window
// [1, INT64_MAX] on quantum 5 (its largest INT64_MAX - 2) and a job of INT64_MAX - 3 under
// ANIRA_PAD_ZEROS pads to INT64_MAX - 2, which ANIRA_EDGE_ZERO_COPY cannot stage: refused at
// submit, no ticket. The old sum wrapped past int64: CI's ASan+UBSan leg (halt_on_error) stops
// on it; elsewhere time_extent_status refuses the unpadded run as no legal window, so the
// status alone does not tell the two apart. 64 bits.
TEST(AbiJobs, APaddedWindowNearInt64sEndIsCountedWithoutOverflow) {
    const Context context;
    ModelConfig model = custom_model();
    TensorSpec in("in", ANIRA_DTYPE_I8, ANIRA_ROLE_BUFFER);
    in.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    in.window(1, INT64_MAX, 0).window_quantum(5);
    model.input(in);
    model.output(anira_test::static_tensor("copy", {4}));
    anira::Async async;
    async.edge_cost = ANIRA_EDGE_ZERO_COPY;
    const IdentityHandler handler(context, ContractHandle(async), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    anira_job_options* options = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_job_options_create(&options, &err), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_pad(options, ANIRA_PAD_ZEROS), ANIRA_OK);
    // On the plan's boundary: a job bound in place would not be refused as misaligned.
    alignas(64) std::array<int8_t, 64> bytes{};
    anira_tensor input{};
    const std::array<int64_t, 2> shape{1, INT64_MAX - 3};
    anira_tensor_init_host(&input, bytes.data(), ANIRA_DTYPE_I8, 2, shape.data());
    AlignedFloats copy(4);
    const anira_tensor output = of_shape(copy.data(), {4});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(
        anira_handler_submit(handler.get(), &input, 1, &output, 1, options, -1.0, nullptr, &ticket),
        ANIRA_ERROR_CONFIG);
    EXPECT_EQ(ticket, ANIRA_TICKET_INVALID);
    anira_job_options_destroy(options);
}

// A follower's ratio counts in lowest terms: 2^61/2^60 is 2/1, so an anchor window of 4 gives the
// follower 8, which the spec's terms would carry past int64 (the prepare refused it as such).
TEST(AbiJobs, AFollowersRatioCountsInLowestTerms) {
    const Context context;
    ModelConfig model = custom_model();
    model.input(buffer_tensor("in", 4));
    TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
    cond.time_ratio(int64_t{1} << 61, int64_t{1} << 60);
    model.input(cond);
    model.output(buffer_tensor("out", 4, /*window=*/false));
    const IdentityHandler handler(context, async_contract(), std::move(model));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats a(4);
    AlignedFloats b(8);
    AlignedFloats c(4);
    for (size_t i = 0; i < 4; ++i) { a[i] = static_cast<float>(i) + 1.0F; }
    const std::array<anira_tensor, 2> inputs{row(a.data(), 4), row(b.data(), 8)};
    const anira_tensor out = row(c.data(), 4);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(handler.get(),
                                   inputs.data(),
                                   2,
                                   &out,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK)
        << handler.m_handler.m_err.message;
    EXPECT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 4; ++i) { EXPECT_EQ(c[i], a[i]) << i; }
    const std::array<anira_tensor, 2> off{row(a.data(), 4), row(b.data(), 6)};
    anira_ticket refused = ANIRA_TICKET_INVALID;
    EXPECT_EQ(anira_handler_submit(handler.get(),
                                   off.data(),
                                   2,
                                   &out,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &refused),
              ANIRA_ERROR_CONFIG)
        << "the follower's extent is the anchor's by the ratio, 8";
}

// A follower's inference runs at the anchor's window by its ratio, which must be a legal window
// of its own: a follower input whose own window is smaller than the anchor's is refused above it,
// and so is a discarded output (both would overflow the chunk's storage, sized at their own).
TEST(AbiJobs, AFollowerOutsideItsOwnWindowIsRefused) {
    const Context context;
    AlignedFloats a(1024);
    AlignedFloats b(1024);
    AlignedFloats c(1024);
    // The follower is the input "side" (a ratio of 1/1, its own window [1, 512]) or the output
    // "out" (no ratio: 1/1, its own window [1, 512]); the anchor "in" runs [1, 1024].
    for (const bool follower_input : {true, false}) {
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", 1024));
        if (follower_input) {
            TensorSpec side = buffer_tensor("side", 512);
            side.time_ratio(1, 1);
            model.input(side);
            model.output(buffer_tensor("out", 1024, /*window=*/false));
        } else {
            model.output(buffer_tensor("out", 512));
        }
        IdentityRig rig;
        const std::vector<anira_backend_id> candidates = custom_candidates();
        Handler handler(context, model, candidates, {}, rig.m_engine.engine());
        ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
        const auto submit = [&](int64_t n, bool discard) {
            const std::array<anira_tensor, 2> inputs{row(a.data(), n), row(b.data(), n)};
            const anira_tensor output = discard ? empty_tensor() : row(c.data(), n);
            anira_ticket ticket = ANIRA_TICKET_INVALID;
            const anira_status status = anira_handler_submit(handler.m_handler,
                                                             inputs.data(),
                                                             follower_input ? 2 : 1,
                                                             &output,
                                                             1,
                                                             nullptr,
                                                             -1.0,
                                                             nullptr,
                                                             &ticket);
            if (ticket != ANIRA_TICKET_INVALID) {
                EXPECT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
                EXPECT_EQ(anira_handler_ticket_close(handler.m_handler, ticket), ANIRA_OK);
            }
            return status;
        };
        const char* what = follower_input ? "the follower input" : "the output";
        EXPECT_EQ(submit(512, false), ANIRA_OK) << what;
        EXPECT_EQ(submit(512, true), ANIRA_OK) << what;
        EXPECT_EQ(submit(1024, false), ANIRA_ERROR_CONFIG) << what << " past its own window";
        EXPECT_EQ(submit(1024, true), ANIRA_ERROR_CONFIG) << what << ", the output discarded";
        EXPECT_EQ(rig.m_engine.m_calls.load(), 2) << what;
    }
}

// A processor that fills before_inference sees the model inputs and may write them: every input
// of a job is staged (counted), never the host's memory, and the outputs still bind in place.
TEST(AbiJobs, ABeforeInferenceProcessorStagesEveryInput) {
    const Context context;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.before_inference = quiet_hook;
    const std::array<anira_processor_desc, 1> processors{processor};
    const IdentityHandler handler(context, async_contract(), identity_model(), processors);
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    AlignedFloats in(16);
    AlignedFloats out(16);
    for (size_t i = 0; i < 16; ++i) { in[i] = static_cast<float>(i); }
    const anira_ticket ticket = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info info = info_of(handler.get(), ticket);
    EXPECT_EQ(info.input_copies, 1U) << "a conforming input staged all the same";
    EXPECT_EQ(info.output_copies, 0U);
    for (size_t i = 0; i < 16; ++i) { EXPECT_EQ(out[i], in[i]); }
}

// A ticket of an earlier prepare is stale on the next table, whatever its generation reached: the
// next table starts past every generation the earlier one handed out.
TEST(AbiJobs, ATicketOfAnEarlierPrepareIsStale) {
    const Context context;
    IdentityHandler handler(context, async_contract(1, 2));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    AlignedFloats in(16);
    AlignedFloats out(16);
    // The first slot moves on twice; its third ticket stays open across the prepare.
    anira_ticket kept = ANIRA_TICKET_INVALID;
    for (int i = 0; i < 3; ++i) {
        kept = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
        ASSERT_EQ(wait_ended(handler.get(), kept), ANIRA_TICKET_DONE);
        if (i < 2) { ASSERT_EQ(anira_handler_ticket_close(handler.get(), kept), ANIRA_OK); }
    }
    ASSERT_EQ(handler.m_handler.prepare(async_contract(1, 2)), ANIRA_OK);
    EXPECT_EQ(anira_handler_ticket_status(handler.get(), kept), ANIRA_TICKET_FAILED);
    for (int i = 0; i < 4; ++i) {
        const anira_ticket next =
            submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
        EXPECT_NE(next, kept) << "a new job under an old ticket's value";
        ASSERT_EQ(wait_ended(handler.get(), next), ANIRA_TICKET_DONE);
        EXPECT_EQ(anira_handler_ticket_close(handler.get(), kept), ANIRA_ERROR_TICKET_STALE);
        ASSERT_EQ(anira_handler_ticket_close(handler.get(), next), ANIRA_OK);
    }
}

// ============================================================================================
// Refusals around the table, the ring's back-pressure, a job's plan, the prepare's refusals
// ============================================================================================

// A prepare that refuses after it made the session, before the session had its table (a
// processor's before_inference under an unbounded window), answers the refusal and leaves the
// handler unprepared; the next prepare runs. A chunk's storage past the address space (a large
// window_max) is refused at prepare, and a tensor of anira's past it at its allocation.
TEST(AbiJobs, RefusalsAroundTheTableAnswerTheirStatus) {
    const Context context;
    {
        anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
        processor.before_inference = quiet_hook;
        const std::array<anira_processor_desc, 1> processors{processor};
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", k_window_max, /*window=*/false));
        model.output(buffer_tensor("out", k_window_max, /*window=*/false));
        IdentityHandler handler(context, async_contract(), std::move(model), processors);
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("before_inference"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_EQ(handler.get()->m_jobs, nullptr);
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(handler.m_handler.prepare(async_contract(0, 0, 50, 1024), &err), ANIRA_OK)
            << err.message;
    }
    {
        ModelConfig model = custom_model();
        TensorSpec wide("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        wide.axis(0, ANIRA_AXIS_ANY, 1024).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        model.input(wide);
        TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        out.axis(0, ANIRA_AXIS_ANY, 1024).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        model.output(out);
        const IdentityHandler handler(context,
                                      async_contract(0, 0, 50, int64_t{1} << 52),
                                      std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("window_max"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", k_window_max, /*window=*/false));
        model.output(buffer_tensor("out", k_window_max, /*window=*/false));
        const IdentityHandler handler(context, async_contract(), std::move(model));
        ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
        const std::array<int64_t, 2> huge{1, int64_t{1} << 62};
        anira_tensor tensor{};
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_allocate_input(handler.get(),
                                               0,
                                               ANIRA_DOMAIN_HOST,
                                               2,
                                               huge.data(),
                                               &tensor,
                                               &err),
                  ANIRA_ERROR_OUT_OF_MEMORY)
            << err.message;
        EXPECT_EQ(anira_handler_allocate_output(handler.get(),
                                                0,
                                                ANIRA_DOMAIN_HOST,
                                                2,
                                                huge.data(),
                                                &tensor,
                                                &err),
                  ANIRA_ERROR_OUT_OF_MEMORY)
            << err.message;
    }
}

// The session's ring holds twice max_tickets. A push that finds no free position (a pop
// preempted between its two steps holds one back) takes the job back: the submit answers
// ANIRA_ERROR_CAPACITY, counted refused, and the ticket's slot is free again. The ring is filled
// by hand here, on a context whose threads never pop it.
TEST(AbiJobs, APushWithoutAFreePositionAnswersCapacity) {
    const Context context(0);
    const IdentityHandler handler(context, async_contract(1, 2));
    ASSERT_EQ(handler.m_status, ANIRA_OK) << handler.m_handler.m_err.message;
    anira::scheduler::Actor& ring = handler.get()->m_jobs->session().m_actor;
    EXPECT_EQ(ring.capacity(), 4U);
    // References to no job (generation 0 is never a ticket's): a quiesce passes them over.
    for (uint32_t i = 0; i < 4; ++i) {
        ASSERT_TRUE(ring.push_shared(
            anira::scheduler::ChunkRef{.m_entry = 0,
                                       .m_offer = anira::scheduler::ChunkRef::k_job,
                                       .m_deadline_ns = INT64_MAX}));
    }
    AlignedFloats in(16);
    AlignedFloats out(16);
    anira_status status = ANIRA_OK;
    EXPECT_EQ(submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16), &status),
              ANIRA_TICKET_INVALID);
    EXPECT_EQ(status, ANIRA_ERROR_CAPACITY);
    const anira_job_counts counts = counts_of(handler.get());
    EXPECT_EQ(counts.submitted, 0U);
    EXPECT_EQ(counts.refused, 1U);
    EXPECT_EQ(counts.open, 0U);
    EXPECT_EQ(counts.pending, 0U);
    EXPECT_EQ(anira_handler_rt_error(handler.get()), ANIRA_OK) << "back-pressure, not recorded";
}

// A deadline past the clock's range (about 292 years) orders as none on the run list; the ticket
// keeps it.
TEST(AbiJobs, ADeadlinePastTheClocksRangeOrdersAsNone) {
    const Context context;
    IdentityHandler handler(context, async_contract(1));
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EnteringGate& engine = handler.m_rig.m_engine;
    engine.m_open.store(false);
    AlignedFloats in(16);
    AlignedFloats out(16);
    AlignedFloats later(16);
    const anira_ticket running = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    ASSERT_TRUE(engine.wait_entered(1));
    const anira_ticket queued = submit_row(handler.get(),
                                           row(in.data(), 16),
                                           row(later.data(), 16),
                                           nullptr,
                                           nullptr,
                                           1e13);
    ASSERT_NE(queued, ANIRA_TICKET_INVALID);
    uint64_t head = 0;
    anira::scheduler::ChunkRef ref;
    ASSERT_TRUE(handler.get()->m_jobs->session().m_actor.peek(head, ref));
    EXPECT_EQ(ref.m_deadline_ns, INT64_MAX);
    EXPECT_EQ(info_of(handler.get(), queued).deadline_ms, 1e13);
    engine.m_open.store(true);
    EXPECT_EQ(wait_ended(handler.get(), running), ANIRA_TICKET_DONE);
    EXPECT_EQ(wait_ended(handler.get(), queued), ANIRA_TICKET_DONE);
}

// The selection entries work on an Async handler: its plan is the one a job is stamped with
// (anira_ticket_info.plan); an index out of range and a backend without a plan are refused, the
// selection unchanged.
TEST(AbiJobs, TheSelectionPicksTheJobsPlan) {
    const Context context;
    const IdentityHandler handler(context, async_contract());
    ASSERT_EQ(handler.m_status, ANIRA_OK);
    EXPECT_EQ(anira_handler_get_plan(handler.get()), 0U);
    EXPECT_EQ(anira_handler_set_plan(handler.get(), 0), ANIRA_OK);
    EXPECT_EQ(anira_handler_set_plan(handler.get(), 5), ANIRA_ERROR_CONFIG);
    const anira_backend_id elsewhere{.struct_size = sizeof(anira_backend_id),
                                     .engine = ANIRA_ENGINE_ONNXRUNTIME,
                                     .provider = ANIRA_PROVIDER_NONE,
                                     .engine_id = nullptr};
    EXPECT_EQ(anira_handler_set_backend(handler.get(), &elsewhere), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(anira_handler_get_plan(handler.get()), 0U);
    AlignedFloats in(16);
    AlignedFloats out(16);
    const anira_ticket ticket = submit_row(handler.get(), row(in.data(), 16), row(out.data(), 16));
    ASSERT_EQ(wait_ended(handler.get(), ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.get(), ticket).plan, 0U);
}

namespace {

/// An engine's edge statement: every output copied into the engine's own memory.
anira_status ANIRA_CALL copying_outputs(void* /*loaded*/,
                                        uint32_t is_input,
                                        uint32_t /*slot*/,
                                        anira_engine_edge* out,
                                        void* /*user_data*/) noexcept {
    if (is_input == 0U) { out->edge_class = static_cast<uint32_t>(ANIRA_EDGE_COPY); }
    return ANIRA_OK;
}

/// The rig's pass-through as an engine that copies its outputs (a plan row of ANIRA_EDGE_COPY).
class CopyingEngine {
public:
    explicit CopyingEngine(IdentityRig& rig) {
        anira_engine_desc desc = rig.m_engine.desc();
        desc.edge = copying_outputs;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_custom_engine_create(anira_test::k_custom, &desc, &m_engine, &err),
                  ANIRA_OK)
            << err.message;
    }
    ~CopyingEngine() { anira_custom_engine_destroy(m_engine); }
    CopyingEngine(const CopyingEngine&) = delete;
    CopyingEngine& operator=(const CopyingEngine&) = delete;
    CopyingEngine(CopyingEngine&&) = delete;
    CopyingEngine& operator=(CopyingEngine&&) = delete;

    anira_custom_engine* get() const noexcept { return m_engine; }

private:
    anira_custom_engine* m_engine = nullptr;
};

}  // namespace

// A processor's before_inference under the edge cost ZERO_COPY is refused over a Buffer input
// (ThePrepareRefusesWhatNoJobCouldRun), not over a Static one: a job may leave a Static input
// empty, taking the handler's store into the slot's storage, so nothing of the host's is staged.
// A model whose job inputs are Static alone prepares and runs such a job; a job that carries its
// Static input is refused at submit (it would be staged under the cost).
TEST(AbiJobs, AStaticOnlyModelRunsUnderABeforeInferenceProcessorAndZeroCopy) {
    const Context context;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.before_inference = quiet_hook;
    const std::array<anira_processor_desc, 1> processors{processor};
    anira::Async async;
    async.edge_cost = ANIRA_EDGE_ZERO_COPY;
    IdentityRig rig;
    Handler statics(context, static_model(), candidates, processors, rig.m_engine.engine());
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(statics.prepare(ContractHandle(async), &err), ANIRA_OK) << err.message;
    AlignedFloats value(4);
    AlignedFloats copy(4);
    const anira_tensor none = empty_tensor();
    const anira_tensor out = of_shape(copy.data(), {4});
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(
        anira_handler_submit(statics.m_handler, &none, 1, &out, 1, nullptr, -1.0, nullptr, &ticket),
        ANIRA_OK)
        << "an empty Static input takes the store: nothing of the host's is staged";
    EXPECT_EQ(wait_ended(statics.m_handler, ticket), ANIRA_TICKET_DONE);
    const anira_tensor in = of_shape(value.data(), {4});
    anira_ticket refused = ANIRA_TICKET_INVALID;
    EXPECT_EQ(
        anira_handler_submit(statics.m_handler, &in, 1, &out, 1, nullptr, -1.0, nullptr, &refused),
        ANIRA_ERROR_CONFIG)
        << "a Static input of the host's would be staged under the cost";
}

// What the prepare refuses because no job could run, every refusal ahead of any load: a plan that
// copies a slot under an unbounded window (nothing of the job's size is staged), the edge cost
// ZERO_COPY over such a plan (no plan left), a processor's before_inference under the edge cost
// ZERO_COPY over a Buffer input (every input staged), a slot without storage whose bytes at its
// largest window pass the address space, an independent input, a slot without a Time axis or a
// data-dependent output past it, a follower left no legal window (no count of the anchor's range
// a multiple of its ratio's denominator, its own window against the anchor's range by its ratio, a
// first multiple of its quantum past int64), a follower whose smallest window passes int64 or,
// without a window of its own, whose largest does, and a chunk whose slots fit the address space
// one by one but not together (with a Time axis or without).
TEST(AbiJobs, ThePrepareRefusesWhatNoJobCouldRun) {
    const Context context;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    {
        IdentityRig rig;
        const CopyingEngine engine(rig);
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", k_window_max, /*window=*/false));
        model.output(buffer_tensor("out", k_window_max, /*window=*/false));
        Handler handler(context, model, candidates, {}, engine.get());
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(handler.prepare(async_contract(), &err), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(err.message).find("window_max"), std::string::npos) << err.message;
        EXPECT_EQ(handler.prepare(async_contract(0, 0, 50, 1024), &err), ANIRA_OK) << err.message;
    }
    {
        IdentityRig rig;
        const CopyingEngine engine(rig);
        Handler handler(context, identity_model(), candidates, {}, engine.get());
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(handler.prepare(ContractHandle(async), &err), ANIRA_ERROR_EDGE_UNREACHABLE)
            << err.message;
    }
    {
        anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
        processor.before_inference = quiet_hook;
        const std::array<anira_processor_desc, 1> processors{processor};
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        const IdentityHandler handler(context, ContractHandle(async), identity_model(), processors);
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("before_inference"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'in'"), std::string::npos)
            << "names the Buffer input";
    }
    {
        // A slot without storage (a Buffer input under ZERO_COPY) is still loaded at its largest
        // window: past the address space it is refused before any load, naming it.
        ModelConfig model = custom_model();
        TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        in.axis(0, ANIRA_AXIS_ANY, 1024).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        in.window(1, int64_t{1} << 52, 0);
        model.input(in);
        model.output(anira_test::static_tensor("out", {4}));
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        const IdentityHandler handler(context, ContractHandle(async), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'in'"), std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("address space"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        // An independent input (no time ratio) is capped by its spec's window, not the contract's:
        // a window past the address space is refused, naming the spec's window.
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", 1024));
        TensorSpec source("source", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        source.axis(0, ANIRA_AXIS_ANY, 1024).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        source.window(1, int64_t{1} << 52, 0);
        model.input(source);
        model.output(buffer_tensor("out", 1024, /*window=*/false));
        const IdentityHandler handler(context, async_contract(0, 0, 50, 1024), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'source'"), std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("does not cap"),
                  std::string::npos)
            << "its own window bounds it: " << handler.m_handler.m_err.message;
    }
    {
        // Each slot 2^63 bytes on 64 bits (2^31 on 32), the two together past the address space.
        constexpr int64_t k_rows = 512;
        const int64_t window = sizeof(size_t) == 8 ? int64_t{1} << 52 : int64_t{1} << 20;
        ModelConfig model = custom_model();
        TensorSpec in("in", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        in.axis(0, ANIRA_AXIS_ANY, k_rows).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        model.input(in);
        TensorSpec out("out", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        out.axis(0, ANIRA_AXIS_ANY, k_rows).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        model.output(out);
        const IdentityHandler handler(context, async_contract(0, 0, 50, window), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        // The prepare's own sum, ahead of any load (the chunk's backstop words it otherwise).
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("contract: the chunk"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'out'"), std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        // A data-dependent output with a Time axis the job sets: its bytes at its largest window
        // (the warm-up's capacity of 1 on the data-dependent axis) past the address space,
        // refused ahead of any load.
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", int64_t{1} << 52));
        TensorSpec boxes("boxes", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        boxes.axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
            .axis(1, ANIRA_AXIS_ANY, 4096)
            .axis(2, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT);
        model.output(boxes);
        const IdentityHandler handler(context, async_contract(), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG) << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'boxes'"), std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        // A slot without a Time axis the job sets, its spec's extents past the address space.
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", 1024));
        TensorSpec big("big", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        big.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, int64_t{1} << 62);
        model.output(big);
        const IdentityHandler handler(context, async_contract(), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG) << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'big'"), std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("extents are the spec's"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        // A follower (1/1) whose own window [1000, 2000] holds none of the anchor's [1, 512].
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", 512));
        TensorSpec cond("cond", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
        cond.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
        cond.window(1000, 2000, 0);
        cond.time_ratio(1, 1);
        model.input(cond);
        model.output(buffer_tensor("out", 512, /*window=*/false));
        const IdentityHandler handler(context, async_contract(), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'cond'"), std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("no legal window"),
                  std::string::npos)
            << handler.m_handler.m_err.message;
    }
    {
        // Two slots without a Time axis the job sets (the windowed input not stored under
        // ZERO_COPY), each half the address space: their chunk passes it, and no window_max helps.
        const auto half = static_cast<int64_t>((SIZE_MAX / 2 + 1) / sizeof(float));
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", 1024));
        for (const char* name : {"a", "b"}) {
            TensorSpec fixed(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
            fixed.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_ANY, half);
            model.output(fixed);
        }
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        const IdentityHandler handler(context, ContractHandle(async), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_handler.m_err.message;
        EXPECT_NE(message.find("together"), std::string::npos) << message;
        EXPECT_NE(message.find("'b'"), std::string::npos) << message;
        EXPECT_NE(message.find("extents are the spec's"), std::string::npos) << message;
    }
    {
        // An anchor range [4, 5] holds no multiple of the ratio 2^62/3's denominator: refused as
        // such, though its smallest count (6 by the ratio) passes int64 too.
        ModelConfig model = custom_model();
        TensorSpec in = buffer_tensor("in", 5);
        in.window(4, 5, 0);
        model.input(in);
        TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
        cond.time_ratio(int64_t{1} << 62, 3);
        model.input(cond);
        model.output(buffer_tensor("out", 5, /*window=*/false));
        const IdentityHandler handler(context, async_contract(), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_handler.m_err.message;
        EXPECT_NE(message.find("denominator 3"), std::string::npos) << message;
        EXPECT_EQ(message.find("smallest window"), std::string::npos) << message;
    }
    {
        // A follower whose smallest window, the anchor's 2^33 by its ratio 2^31, passes int64:
        // its own window [1, 16] holds no count any anchor window gives it.
        ModelConfig model = custom_model();
        TensorSpec in = buffer_tensor("in", int64_t{1} << 33);
        in.window(int64_t{1} << 33, int64_t{1} << 33, 0);
        model.input(in);
        TensorSpec out = buffer_tensor("out", 16);
        out.time_ratio(int64_t{1} << 31, 1);
        model.output(out);
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        const IdentityHandler handler(context, ContractHandle(async), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_handler.m_err.message;
        EXPECT_NE(message.find("'out'"), std::string::npos) << message;
        EXPECT_NE(message.find("smallest window"), std::string::npos) << message;
        EXPECT_NE(message.find("window_min of the anchor"), std::string::npos)
            << "the advice that moves the smallest window: " << message;
        EXPECT_EQ(message.find("denominator"), std::string::npos)
            << "no rounding to a denominator of 1: " << message;
    }
    {
        // A follower whose first multiple of its quantum at or above its smallest window passes
        // int64: 2^61 by 3 is 3 * 2^61, whose next multiple of 2^62 is 2^63. No legal window,
        // counted without an overflow (tensor_run::next_multiple).
        ModelConfig model = custom_model();
        TensorSpec in = buffer_tensor("in", int64_t{1} << 61);
        in.window(int64_t{1} << 61, int64_t{1} << 61, 0);
        model.input(in);
        TensorSpec cond = buffer_tensor("cond", INT64_MAX);
        cond.window_quantum(int64_t{1} << 62);
        cond.time_ratio(3, 1);
        model.input(cond);
        model.output(anira_test::static_tensor("copy", {4}));
        anira::Async async;
        async.edge_cost = ANIRA_EDGE_ZERO_COPY;
        const IdentityHandler handler(context, ContractHandle(async), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_handler.m_err.message;
        EXPECT_NE(message.find("'cond'"), std::string::npos) << message;
        EXPECT_NE(message.find("no legal window"), std::string::npos) << message;
    }
    {
        // No anchor window of [4, 5] is a multiple of the ratio 2/3's denominator: no whole
        // count for the follower (it was admitted, every job refused at submit).
        ModelConfig model = custom_model();
        TensorSpec in = buffer_tensor("in", 5);
        in.window(4, 5, 0);
        model.input(in);
        TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
        cond.time_ratio(2, 3);
        model.input(cond);
        model.output(buffer_tensor("out", 5, /*window=*/false));
        const IdentityHandler handler(context, async_contract(), std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_handler.m_err.message;
        EXPECT_NE(message.find("'cond'"), std::string::npos) << message;
        EXPECT_NE(message.find("denominator 3"), std::string::npos) << message;
    }
    {
        // A follower without a window of its own whose largest window (the anchor's by its
        // ratio) passes int64.
        ModelConfig model = custom_model();
        model.input(buffer_tensor("in", k_window_max, /*window=*/false));
        TensorSpec cond = buffer_tensor("cond", k_window_max, /*window=*/false);
        cond.time_ratio(4096, 1);
        model.input(cond);
        model.output(buffer_tensor("out", k_window_max, /*window=*/false));
        const IdentityHandler handler(context,
                                      async_contract(0, 0, 50, (int64_t{1} << 53) - 1),
                                      std::move(model));
        EXPECT_EQ(handler.m_status, ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("'cond'"), std::string::npos)
            << handler.m_handler.m_err.message;
        EXPECT_NE(std::string(handler.m_handler.m_err.message).find("int64"), std::string::npos)
            << handler.m_handler.m_err.message;
    }
}

// The plan a job runs on is the one selected at its submit: with two variants, set_plan to the
// second one's plan stamps the next job with it.
TEST(AbiJobs, AJobRunsOnThePlanSelectedAtItsSubmit) {
    const Context context;
    IdentityRig rig;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    const ModelConfig first = identity_model();
    const ModelConfig second = identity_model();
    const std::array<const anira_model_config*, 2> variants{first.native(), second.native()};
    Handler handler(context, variants, candidates, {}, rig.m_engine.engine());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;
    AlignedFloats in(16);
    AlignedFloats out(16);
    const anira_ticket before =
        submit_row(handler.m_handler, row(in.data(), 16), row(out.data(), 16));
    ASSERT_EQ(wait_ended(handler.m_handler, before), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, before).plan, 0U);
    ASSERT_EQ(anira_handler_set_plan(handler.m_handler, 1), ANIRA_OK);
    const anira_ticket after =
        submit_row(handler.m_handler, row(in.data(), 16), row(out.data(), 16));
    ASSERT_EQ(wait_ended(handler.m_handler, after), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(handler.m_handler, after).plan, 1U);
}

// ============================================================================================
// The handler's own loads (D26) and a built-in engine
// ============================================================================================

#ifdef USE_ONNXRUNTIME
/// The bundled gain model with its Streamed tensors turned Buffer tensors of the same extents:
/// the same file, the same records, an Async handler's.
ModelConfig buffer_gain_model() {
    std::ifstream file(k_gain_model_json);
    std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    for (size_t at = text.find("\"streamed\""); at != std::string::npos;
         at = text.find("\"streamed\"", at)) {
        text.replace(at, 10, "\"buffer\"");
    }
    const std::string base = std::filesystem::path(k_gain_model_json).parent_path().string();
    return ModelConfig::from_json(text, base);
}

std::vector<anira_backend_id> onnxruntime_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_ONNXRUNTIME,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = nullptr}};
}

// A Hard and an Async handler of one model hold two loads (D26: an offline job never holds an
// instance a Hard latency was sized for); a second Async handler of it shares the Async load.
// The Async one runs the gain over a Buffer job with a Static gain per job.
TEST(AbiJobs, AHardAndAnAsyncHandlerOfOneModelHoldTwoLoads) {
    const Context context;
    const std::vector<anira_backend_id> candidates = onnxruntime_only();
    const size_t before = anira::Core::get_num_loaded_models();
    Handler hard(context, ModelConfig::from_file(k_gain_model_json), candidates);
    ASSERT_EQ(hard.prepare(anira_test::explicit_contract()), ANIRA_OK) << hard.m_err.message;
    EXPECT_EQ(anira::Core::get_num_loaded_models(), before + 1);
    Handler async(context, buffer_gain_model(), candidates);
    ASSERT_EQ(async.prepare(async_contract()), ANIRA_OK) << async.m_err.message;
    EXPECT_EQ(anira::Core::get_num_loaded_models(), before + 2) << "the Async handler's own load";
    Handler second(context, buffer_gain_model(), candidates);
    ASSERT_EQ(second.prepare(async_contract()), ANIRA_OK) << second.m_err.message;
    EXPECT_EQ(anira::Core::get_num_loaded_models(), before + 2) << "Async handlers share theirs";

    AlignedFloats audio(512);
    AlignedFloats gained(512);
    AlignedFloats gain(1);
    AlignedFloats peak(1);
    for (size_t i = 0; i < 512; ++i) { audio[i] = std::sin(static_cast<float>(i) * 0.01F) * 0.5F; }
    gain[0] = 2.0F;
    const std::array<anira_tensor, 2> inputs{of_shape(audio.data(), {1, 1, 512}),
                                             of_shape(gain.data(), {1})};
    const std::array<anira_tensor, 2> outputs{of_shape(gained.data(), {1, 1, 512}),
                                              of_shape(peak.data(), {1})};
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(anira_handler_submit(async.m_handler,
                                   inputs.data(),
                                   2,
                                   outputs.data(),
                                   2,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_OK);
    ASSERT_EQ(wait_ended(async.m_handler, ticket), ANIRA_TICKET_DONE);
    for (size_t i = 0; i < 512; ++i) { EXPECT_NEAR(gained[i], audio[i] * 2.0F, 1e-6F) << i; }
}

// A job over an output whose extent the model decides (ANIRA_DATA_DEPENDENT, D4): the engine's
// adapter writes the produced elements into the front of the destination, whose extent on that
// axis is the capacity, and the ticket reports the produced extent; a result past the capacity
// fails the job with ANIRA_ERROR_CAPACITY, the needed extent in its error, nothing written. An
// empty or a strided destination is refused at submit.
TEST(AbiJobs, AJobOverADataDependentOutputGetsWhatTheModelMade) {
    const Context context;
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
    Handler handler(context, model, onnxruntime_only());
    ASSERT_EQ(handler.prepare(async_contract()), ANIRA_OK) << handler.m_err.message;

    AlignedFloats in(16);
    std::array<int64_t, 8> positions{};
    const auto run = [&](std::initializer_list<size_t> zeros, anira_ticket_status expected) {
        for (size_t i = 0; i < 16; ++i) { in[i] = 1.0F; }
        for (const size_t zero : zeros) { in[zero] = 0.0F; }
        positions.fill(-1);
        anira_tensor input{};
        const std::array<int64_t, 1> input_shape{16};
        anira_tensor_init_host(&input, in.data(), ANIRA_DTYPE_F32, 1, input_shape.data());
        anira_tensor output{};
        const std::array<int64_t, 2> capacity{1, 8};
        anira_tensor_init_host(&output, positions.data(), ANIRA_DTYPE_I64, 2, capacity.data());
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                       &input,
                                       1,
                                       &output,
                                       1,
                                       nullptr,
                                       -1.0,
                                       nullptr,
                                       &ticket),
                  ANIRA_OK);
        EXPECT_EQ(wait_ended(handler.m_handler, ticket), expected);
        return ticket;
    };
    const anira_ticket made = run({2, 5, 7}, ANIRA_TICKET_DONE);
    size_t extent = 0;
    ASSERT_EQ(anira_handler_ticket_output_extent(handler.m_handler, made, 0, &extent), ANIRA_OK);
    EXPECT_EQ(extent, 3U);
    EXPECT_EQ(positions, (std::array<int64_t, 8>{2, 5, 7, -1, -1, -1, -1, -1}))
        << "the produced elements at the front, the rest untouched";

    const anira_ticket past = run({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, ANIRA_TICKET_FAILED);
    anira_error error = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_ticket_error(handler.m_handler, past, &error), ANIRA_OK);
    EXPECT_EQ(error.status, ANIRA_ERROR_CAPACITY);
    EXPECT_NE(std::string(error.message).find("it needs 10"), std::string::npos) << error.message;
    EXPECT_NE(std::string(error.message).find("capacity of 8"), std::string::npos) << error.message;
    EXPECT_EQ(anira_handler_ticket_output_extent(handler.m_handler, past, 0, &extent),
              ANIRA_PENDING);
    EXPECT_EQ(positions, (std::array<int64_t, 8>{-1, -1, -1, -1, -1, -1, -1, -1}))
        << "nothing truncated into the destination";

    anira_tensor input{};
    const std::array<int64_t, 1> input_shape{16};
    anira_tensor_init_host(&input, in.data(), ANIRA_DTYPE_F32, 1, input_shape.data());
    anira_tensor empty{};
    const std::array<int64_t, 2> none{1, 0};
    anira_tensor_init_host(&empty, nullptr, ANIRA_DTYPE_I64, 2, none.data());
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                   &input,
                                   1,
                                   &empty,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_ERROR_CONFIG)
        << "a data-dependent output needs its destination";
    std::array<int64_t, 16> wide{};
    anira_tensor strided{};
    const std::array<int64_t, 2> capacity{1, 8};
    anira_tensor_init_host(&strided, wide.data(), ANIRA_DTYPE_I64, 2, capacity.data());
    strided.strides[0] = 16;
    strided.strides[1] = 2;
    EXPECT_EQ(anira_handler_submit(handler.m_handler,
                                   &input,
                                   1,
                                   &strided,
                                   1,
                                   nullptr,
                                   -1.0,
                                   nullptr,
                                   &ticket),
              ANIRA_ERROR_CONFIG)
        << "the engine writes the destination packed";
}

// A data-dependent output may carry a Time axis the job sets beside the axis the model decides.
// Under a bounded window the plan's record holds that Time axis at the largest window, which is
// no layout of the engine side: the prepare takes it, and a job gets what the model made, pitched
// in the destination of [T, 2, capacity].
TEST(AbiJobs, ADataDependentOutputWithATimeAxisRunsUnderABoundedWindow) {
    const Context context;
    ModelConfig model;
    const std::span<const std::byte> bytes(
        reinterpret_cast<const std::byte*>(anira_test::k_time_positions_onnx.data()),  // NOLINT
        anira_test::k_time_positions_onnx.size());
    model.add_model_bytes(ANIRA_ENGINE_ONNXRUNTIME, bytes);
    model.input(buffer_tensor("data", 64));
    TensorSpec positions("positions", ANIRA_DTYPE_I64, ANIRA_ROLE_BUFFER);
    positions.axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
        .axis(1, ANIRA_AXIS_ANY, 2)
        .axis(2, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT);
    model.output(positions);
    Handler handler(context, model, onnxruntime_only());
    ASSERT_EQ(handler.prepare(async_contract(0, 0, 50, 64)), ANIRA_OK) << handler.m_err.message;

    AlignedFloats data(4);
    data[0] = 1.0F;
    data[2] = 2.0F;
    std::array<int64_t, 32> made{};
    made.fill(-1);
    const anira_tensor input = row(data.data(), 4);
    anira_tensor output{};
    const std::array<int64_t, 3> capacity{4, 2, 4};
    anira_tensor_init_host(&output, made.data(), ANIRA_DTYPE_I64, 3, capacity.data());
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
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    size_t extent = 0;
    ASSERT_EQ(anira_handler_ticket_output_extent(handler.m_handler, ticket, 0, &extent), ANIRA_OK);
    EXPECT_EQ(extent, 2U) << "two non-zero elements";
    for (size_t t = 0; t < 4; ++t) {
        // Per Time step the positions [[0, 0], [0, 2]] at the front of each row of capacity 4.
        const std::array<int64_t, 8> expected{0, 0, -1, -1, 0, 2, -1, -1};
        for (size_t k = 0; k < 8; ++k) {
            EXPECT_EQ(made[(t * 8) + k], expected[k]) << t << " " << k;
        }
    }
}

// ANIRA_PAD_ZEROS cannot trim a data-dependent output back: the engine writes it at the padded
// window, so a job off the grid over such an output with a Time axis is refused at submit, no
// ticket; a job on the grid runs.
TEST(AbiJobs, APaddedJobOverADataDependentOutputWithATimeAxisIsRefused) {
    const Context context;
    ModelConfig model;
    const std::span<const std::byte> bytes(
        reinterpret_cast<const std::byte*>(anira_test::k_time_positions_onnx.data()),  // NOLINT
        anira_test::k_time_positions_onnx.size());
    model.add_model_bytes(ANIRA_ENGINE_ONNXRUNTIME, bytes);
    TensorSpec data = buffer_tensor("data", 64);
    data.window_quantum(8);
    model.input(data);
    TensorSpec positions("positions", ANIRA_DTYPE_I64, ANIRA_ROLE_BUFFER);
    positions.axis(0, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
        .axis(1, ANIRA_AXIS_ANY, 2)
        .axis(2, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT);
    model.output(positions);
    Handler handler(context, model, onnxruntime_only());
    ASSERT_EQ(handler.prepare(async_contract(0, 0, 50, 64)), ANIRA_OK) << handler.m_err.message;

    anira_job_options* options = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_job_options_create(&options, &err), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_pad(options, ANIRA_PAD_ZEROS), ANIRA_OK);
    AlignedFloats in(32);
    std::array<int64_t, 256> made{};  // [32, 2, 4] at most
    const auto submit = [&](int64_t n, anira_ticket& ticket) {
        const anira_tensor input = row(in.data(), n);
        anira_tensor output{};
        const std::array<int64_t, 3> capacity{n, 2, 4};
        anira_tensor_init_host(&output, made.data(), ANIRA_DTYPE_I64, 3, capacity.data());
        return anira_handler_submit(handler.m_handler,
                                    &input,
                                    1,
                                    &output,
                                    1,
                                    options,
                                    -1.0,
                                    nullptr,
                                    &ticket);
    };
    anira_ticket refused = ANIRA_TICKET_INVALID;
    EXPECT_EQ(submit(30, refused), ANIRA_ERROR_CONFIG) << "30 pads to 32";
    EXPECT_EQ(refused, ANIRA_TICKET_INVALID);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    ASSERT_EQ(submit(32, ticket), ANIRA_OK) << "on the grid: nothing padded";
    EXPECT_EQ(wait_ended(handler.m_handler, ticket), ANIRA_TICKET_DONE);
    anira_job_options_destroy(options);
}

// A data-dependent output keeps its spec's axes in this pre-release: a layout that moves a unit
// axis around the data-dependent one (spec [N, 1], the export's [1, N]) is refused at prepare,
// naming the plan, since the destination is described in the spec's order.
TEST(AbiJobs, ADataDependentOutputLaidOutApartFromItsSpecIsRefused) {
    const Context context;
    ModelConfig model;
    const std::span<const std::byte> bytes(
        reinterpret_cast<const std::byte*>(anira_test::k_zero_positions_onnx.data()),  // NOLINT
        anira_test::k_zero_positions_onnx.size());
    model.add_model_bytes(ANIRA_ENGINE_ONNXRUNTIME, bytes);
    TensorSpec data("data", ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    data.axis(0, ANIRA_AXIS_ANY, 16);
    model.input(data);
    TensorSpec indices("indices", ANIRA_DTYPE_I64, ANIRA_ROLE_BUFFER);
    indices.axis(0, ANIRA_AXIS_ANY, ANIRA_DATA_DEPENDENT).axis(1, ANIRA_AXIS_ANY, 1);
    model.output(indices);
    const std::array<uint32_t, 2> layout{1, 0};
    model.tensor_layout(0, "indices", layout);
    Handler handler(context, model, onnxruntime_only());
    EXPECT_EQ(handler.prepare(async_contract()), ANIRA_ERROR_NOT_SUPPORTED)
        << handler.m_err.message;
    EXPECT_NE(std::string(handler.m_err.message).find("laid out apart"), std::string::npos)
        << handler.m_err.message;
}
#endif

// ============================================================================================
// Async beside Hard (#342): the Hard reserve, parallel, the normal threads, the fair share
// ============================================================================================

/// The pass-through that holds its thread for m_hold per inference: a slow model. It sleeps, so a
/// flood of it holds threads without taking the machine's cores. It records how many of its calls
/// ran at once, and when each call ran (the first k_spans, readable once their jobs ended).
class SlowEngine : public GateEngine {
public:
    SlowEngine() { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }

    static constexpr size_t k_spans = 512;
    using Span =
        std::pair<std::chrono::steady_clock::time_point, std::chrono::steady_clock::time_point>;

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const int running = m_running.fetch_add(1) + 1;
        int seen = m_most_at_once.load();
        while (running > seen && !m_most_at_once.compare_exchange_weak(seen, running)) {}
        const auto start = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(m_hold);
        const auto end = std::chrono::steady_clock::now();
        const size_t index = m_runs.fetch_add(1);
        if (index < k_spans) { m_spans.at(index) = {start, end}; }
        m_running.fetch_sub(1);
        return anira_test::passthrough(ctx);
    }

    std::chrono::microseconds m_hold{30000};
    std::atomic<int> m_running{0};
    std::atomic<int> m_most_at_once{0};
    std::atomic<size_t> m_runs{0};
    std::array<Span, k_spans> m_spans{};
};

/// Keeps `depth` jobs of an Async handler submitted ([1, 16] in to out), until stopped: a flood.
/// stop() (and the destructor) stops the feeder, cancels what is left and waits for it to end.
class Flood {
public:
    Flood(anira_handler* handler, size_t depth)
        : m_handler(handler), m_tickets(depth, ANIRA_TICKET_INVALID) {
        m_outs.reserve(depth);
        for (size_t i = 0; i < depth; ++i) {
            m_outs.push_back(std::make_unique<AlignedFloats>(16));
        }
        m_feeder = std::thread([this] { feed(); });
    }
    ~Flood() { stop(); }
    Flood(const Flood&) = delete;
    Flood& operator=(const Flood&) = delete;
    Flood(Flood&&) = delete;
    Flood& operator=(Flood&&) = delete;

    void stop() {
        if (!m_feeder.joinable()) { return; }
        m_stop.store(true);
        m_feeder.join();
        for (const anira_ticket ticket : m_tickets) {
            if (ticket == ANIRA_TICKET_INVALID) { continue; }
            static_cast<void>(anira_handler_ticket_cancel(m_handler, ticket));
            EXPECT_NE(wait_ended(m_handler, ticket, std::chrono::seconds(30)),
                      ANIRA_TICKET_PENDING);
            static_cast<void>(anira_handler_ticket_close(m_handler, ticket));
        }
    }

    /// The flood's jobs that ended DONE so far.
    size_t done() const { return m_done.load(); }

private:
    void feed() {
        while (!m_stop.load()) {
            for (size_t i = 0; i < m_tickets.size(); ++i) {
                anira_ticket& ticket = m_tickets[i];
                if (ticket != ANIRA_TICKET_INVALID) {
                    const anira_ticket_status status =
                        anira_handler_ticket_status(m_handler, ticket);
                    if (status == ANIRA_TICKET_PENDING) { continue; }
                    if (status == ANIRA_TICKET_DONE) { m_done.fetch_add(1); }
                    EXPECT_EQ(anira_handler_ticket_close(m_handler, ticket), ANIRA_OK);
                }
                ticket = submit_row(m_handler, row(m_in.data(), 16), row(m_outs[i]->data(), 16));
            }
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    }

    anira_handler* m_handler;
    AlignedFloats m_in{16};
    std::vector<std::unique_ptr<AlignedFloats>> m_outs;
    std::vector<anira_ticket> m_tickets;
    std::atomic<bool> m_stop{false};
    std::atomic<size_t> m_done{0};
    std::thread m_feeder;
};

constexpr size_t k_hard_block = 128;
constexpr double k_hard_rate = 48000.0;

/// A Hard contract of blocks of `block` samples at 48 kHz under worker execution, its budget
/// `budget_ms` (the engine takes microseconds): by default blocks of 128 (2.67 ms) and a budget of
/// 2 ms, a stream that needs an inference thread within milliseconds.
ContractHandle hard_worker_contract(size_t block = k_hard_block, double budget_ms = 2.0) {
    anira::Hard hard{.host_block_min = static_cast<double>(block),
                     .host_block_max = static_cast<double>(block),
                     .host_rate = k_hard_rate,
                     .budget = std::chrono::duration<double, std::milli>(budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = 0;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_WORKER;
    return ContractHandle(hard);
}

/// The open pass-through that stamps when each of its runs began and ended (the first k_stamps,
/// the steady clock's counts; 0 for none yet): when a Hard stream's chunks ran, a missed block's
/// account.
class StampingEngine : public GateEngine {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t k_stamps = 1024;

    /// A run's span; an end of the clock's epoch while it runs.
    struct Span {
        Clock::time_point m_began;
        Clock::time_point m_ended;
    };

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const size_t index = m_runs.fetch_add(1);
        if (index < k_stamps) { m_began.at(index).store(Clock::now().time_since_epoch().count()); }
        const anira_status status = anira_test::passthrough(ctx);
        if (index < k_stamps) { m_ended.at(index).store(Clock::now().time_since_epoch().count()); }
        return status;
    }

    /// The first run that began at `from` or later; none such: nullopt.
    std::optional<Span> first_run_from(Clock::time_point from) const {
        const size_t runs = std::min(m_runs.load(), k_stamps);
        for (size_t index = 0; index < runs; ++index) {
            const Clock::rep began = m_began.at(index).load();
            if (began == 0 || Clock::time_point(Clock::duration(began)) < from) { continue; }
            return Span{.m_began = Clock::time_point(Clock::duration(began)),
                        .m_ended = Clock::time_point(Clock::duration(m_ended.at(index).load()))};
        }
        return std::nullopt;
    }

    std::atomic<size_t> m_runs{0};
    std::array<std::atomic<Clock::rep>, k_stamps> m_began{};
    std::array<std::atomic<Clock::rep>, k_stamps> m_ended{};
};

/// A Hard handler on the open pass-through that stamps its runs (mono_stream_model of `block`,
/// one instance: one parallel inference in the Hard reserve) under hard_worker_contract(block,
/// budget_ms).
struct HardHandler {
    explicit HardHandler(const Context& context,
                         size_t block = k_hard_block,
                         double budget_ms = 2.0)
        : m_handler(context,
                    anira_test::mono_stream_model(static_cast<int64_t>(block), 1),
                    m_candidates,
                    {},
                    m_engine.engine()) {
        m_status = m_handler.prepare(hard_worker_contract(block, budget_ms));
    }

    anira_handler* get() const noexcept { return m_handler.m_handler; }

    StampingEngine m_engine;
    std::vector<anira_backend_id> m_candidates = custom_candidates();
    Handler m_handler;
    anira_status m_status = ANIRA_OK;
};

/// What a paced Hard stream saw: its blocks, those that missed, those of them the account lays at
/// the scheduler's door, those during which `holds` said the flood beside it held its threads,
/// whether its driver ran under anira's realtime policy, and an account of each missed block.
struct PacedStream {
    size_t m_blocks = 0;
    size_t m_missed = 0;
    size_t m_scheduler_missed = 0;
    size_t m_held = 0;
    bool m_realtime = false;
    std::string m_misses;
};

/// Streams `blocks` blocks of `samples` samples through `hard`, one at each block's period (an
/// absolute sleep per block, as a device's callback comes), asking `holds` after each. The driver
/// is a thread of its own that first asks for the policy of anira's realtime threads, as a
/// device's callback thread runs real-time: m_realtime, whether the system granted it (where it
/// did, it granted anira's realtime threads the same: one process, one set of rights). A missed
/// block's account: how long after the block before it came, how late that one came, and when the
/// chunk that one pushed began (the engine's first run from that call on), after that call began,
/// and how long it ran; and whose the miss is, against the contract's `budget_ms`:
/// - the driver's: the block came less than a budget after the block before (behind a late one),
///   which left the chunk that one pushed less than the budget its latency is sized for;
/// - the scheduler's (m_scheduler_missed): the driver left the chunk its budget, and it began more
///   than a budget after its push, or never (a pick, a wake or a unit that came late or not at
///   all);
/// - the OS's: the chunk began in time and the block still missed (its run, microseconds of the
///   pass-through, was preempted, or the thread was taken off its core before the chunk was marked
///   done).
PacedStream paced_stream(
    const HardHandler& hard,
    size_t blocks,
    size_t samples,
    double budget_ms,
    const std::function<bool()>& holds = [] { return false; }) {
    using Clock = std::chrono::steady_clock;
    struct Call {
        Clock::time_point m_due;
        Clock::time_point m_start;
        Clock::time_point m_end;
        bool m_missed = false;
    };
    PacedStream result;
    std::vector<Call> calls;
    calls.reserve(blocks);
    std::thread driver([&] {
        result.m_realtime = thl::core::Thread::set_current_policy(anira::capi::to_thread_policy(
            anira::capi::resolved_policy(ANIRA_THREAD_POLICY_INIT,
                                         anira::scheduler::ThreadGroup::Realtime)));
        AlignedFloats in(samples);
        AlignedFloats out(samples);
        const anira_tensor input = row(in.data(), static_cast<int64_t>(samples));
        const anira_tensor output = row(out.data(), static_cast<int64_t>(samples));
        const auto period = std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(static_cast<double>(samples) / k_hard_rate));
        auto next = Clock::now();
        for (size_t block = 0; block < blocks; ++block) {
            next += period;
            std::this_thread::sleep_until(next);
            size_t delivered = 0;
            const Clock::time_point start = Clock::now();
            const anira_status status =
                anira_handler_process(hard.get(), &input, 0, &output, 0, &delivered);
            calls.push_back({next, start, Clock::now(), status == ANIRA_MISSED});
            EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << "block " << block;
            result.m_missed += status == ANIRA_MISSED ? 1U : 0U;
            result.m_held += holds() ? 1U : 0U;
            ++result.m_blocks;
        }
    });
    driver.join();
    const auto ms = [](Clock::duration span) {
        return std::chrono::duration<double, std::milli>(span).count();
    };
    // The first block's chunk is the stream before's: no account, and it counts against the
    // scheduler.
    if (!calls.empty() && calls.front().m_missed) {
        result.m_misses += "; block 0: the stream's first [no account]";
        ++result.m_scheduler_missed;
    }
    for (size_t block = 1; block < calls.size(); ++block) {
        if (!calls[block].m_missed) { continue; }
        const Call& before = calls[block - 1];
        std::array<char, 256> line{};
        std::snprintf(line.data(),
                      line.size(),
                      "; block %zu: %.2f ms after block %zu, which came %.2f ms late",
                      block,
                      ms(calls[block].m_start - before.m_end),
                      block - 1,
                      ms(before.m_start - before.m_due));
        result.m_misses += line.data();
        const std::optional<StampingEngine::Span> run =
            hard.m_engine.first_run_from(before.m_start);
        if (run.has_value()) {
            std::snprintf(line.data(),
                          line.size(),
                          " and whose chunk began %.2f ms after that call began",
                          ms(run->m_began - before.m_start));
            result.m_misses += line.data();
            if (run->m_ended >= run->m_began) {
                std::snprintf(line.data(),
                              line.size(),
                              " and ran %.2f ms",
                              ms(run->m_ended - run->m_began));
                result.m_misses += line.data();
            } else {
                result.m_misses += " and still ran";
            }
        } else {
            result.m_misses += " and whose chunk never began";
        }
        // Whose the miss is (the function's comment).
        if (ms(calls[block].m_start - before.m_start) < budget_ms) {
            result.m_misses += " [the driver: less than a budget after the block before]";
        } else if (!run.has_value() || ms(run->m_began - before.m_end) > budget_ms) {
            result.m_misses += " [the scheduler: the chunk began late, or never]";
            ++result.m_scheduler_missed;
        } else {
            result.m_misses += " [the OS: the chunk began in time]";
        }
    }
    return result;
}

/// A Hard handler streams beside an offline flood of a slow Async model on one context, its work
/// of `flood_class`, two realtime threads and one normal one: the Hard stream (blocks of 512, 10.7
/// ms, a budget of 5 ms) misses no block.
/// REALTIME: the flood's chunks hold at most the realtime threads the Hard reserve leaves (two
/// minus the Hard session's one), so one realtime thread stays the Hard stream's. NORMAL: the
/// flood runs on the normal thread and takes no realtime thread at all.
///
/// Robust by the measured regime: a quiet stream of as many blocks first measures the machine
/// (a machine that misses without the flood skips: its misses are not the flood's), and a stream
/// that missed beside the flood is followed by another quiet one (a machine that misses there too
/// was out of the regime meanwhile, as a loaded test run can be, and skips); the flood's jobs hold
/// their thread for 80 ms, sixteen times the Hard stream's budget and more than seven blocks, so a
/// Hard chunk that waited for one would miss a run of blocks; and the case asserts the flood held
/// its threads while the stream ran (a flood that held none skips: it tested nothing). The flood's
/// jobs sleep, so the case proves which threads the Async work holds, the scheduler's part; that
/// NORMAL work at its OS class leaves the realtime threads their cores is the kernel's (the thread
/// policy, #334's Warning when the system did not grant the order).
///
/// No block missed for the scheduler, only where the system grants the realtime policy (the
/// stream's driver asks for it, paced_stream). Without it the driver and a woken inference thread
/// wait for a core as long as the OS lets them, and a miss says nothing of the scheduler: under
/// load on Linux, a block came 8 ms late, 2.7 ms ahead of the next, and the chunk it pushed, with
/// both realtime threads asleep, began 4 ms after it; another came 13.7 ms late and the next 3 us
/// after it, ahead of any chunk (#342, the iOS simulator's CI missed one of 150). Its misses and
/// their accounts are printed then; the flood's bounds, the scheduler's part, are asserted either
/// way. With the policy, a virtual machine still delivers the driver late (the iOS simulator, whose
/// time-constraint threads every thread gets: a block 20 ms late, the next 0 ms behind it): the
/// strict form counts only the misses paced_stream's account lays at the scheduler (a chunk that
/// the driver left its budget and that began more than a budget after its push, or never), and
/// prints the driver's and the OS's (a chunk that began in time, its run or its marking
/// preempted).
void expect_no_miss_beside_a_flood(anira_scheduling flood_class) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    constexpr size_t k_block = 512;
    constexpr double k_budget_ms = 5.0;
    const HardHandler hard(context, k_block, k_budget_ms);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    SlowEngine slow;
    slow.m_hold = std::chrono::microseconds(80000);
    // REALTIME: parallel 2 on the two realtime threads, held to the reserve's one. NORMAL: the
    // one normal thread.
    const bool realtime = flood_class == ANIRA_SCHEDULING_REALTIME;
    Handler async(context,
                  identity_model(realtime ? 2 : 1),
                  custom_candidates(),
                  {},
                  slow.engine());
    ASSERT_EQ(async.prepare(realtime ? async_contract(2) : normal_contract(1)), ANIRA_OK)
        << async.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->limit(), 1U) << "two realtime threads, one held for the Hard session";

    constexpr size_t k_blocks = 150;
    const PacedStream quiet = paced_stream(hard, k_blocks, k_block, k_budget_ms);
    PacedStream loud;
    {
        Flood flood(async.m_handler, 8);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (slow.m_running.load() == 0 && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        reserve->reset_high_water();
        loud = paced_stream(hard, k_blocks, k_block, k_budget_ms, [&slow] {
            return slow.m_running.load() > 0;
        });
        flood.stop();
        EXPECT_GT(flood.done(), 0U) << "the flood's jobs ran";
    }
    // A stream that missed beside the flood: the machine measured once more, quiet.
    const PacedStream after =
        loud.m_missed > 0 ? paced_stream(hard, k_blocks, k_block, k_budget_ms) : PacedStream{};
    if (quiet.m_missed > 0) {
        GTEST_SKIP() << "the machine misses without the flood (" << quiet.m_missed << " of "
                     << quiet.m_blocks << " blocks): its regime tells nothing about the flood";
    }
    if (after.m_missed > 0) {
        GTEST_SKIP() << "the machine missed " << after.m_missed << " of " << after.m_blocks
                     << " blocks without the flood after the run beside it: out of the regime";
    }
    if (loud.m_held < loud.m_blocks / 2) {
        GTEST_SKIP() << "the flood held its threads during " << loud.m_held << " of "
                     << loud.m_blocks << " blocks only: the case tested nothing";
    }
    if (loud.m_realtime) {
        // The misses the account lays at the scheduler's door; the driver's and the OS's are
        // printed (a VM delivers even a real-time driver late: the iOS simulator's came 20 ms
        // late, and its next block 0 ms behind it).
        EXPECT_EQ(loud.m_scheduler_missed, 0U)
            << "blocks missed beside the flood for the scheduler, none without it" << loud.m_misses;
        if (loud.m_missed > loud.m_scheduler_missed) {
            std::printf(
                "[ AsyncBesideHard ] %zu of %zu blocks missed beside the flood for the "
                "driver or the OS%s\n",
                loud.m_missed - loud.m_scheduler_missed,
                loud.m_blocks,
                loud.m_misses.c_str());
        }
    } else {
        std::printf(
            "[ AsyncBesideHard ] the system did not grant the realtime policy: no zero-miss "
            "check, %zu of %zu blocks missed beside the flood%s\n",
            loud.m_missed,
            loud.m_blocks,
            loud.m_misses.c_str());
    }
    EXPECT_EQ(slow.m_most_at_once.load(), 1)
        << "the flood ran more chunks at once than its threads allow";
    if (flood_class == ANIRA_SCHEDULING_REALTIME) {
        EXPECT_EQ(reserve->high_water(), 1U) << "the flood held one realtime thread, no more";
    } else {
        EXPECT_EQ(reserve->high_water(), 0U) << "NORMAL work took a realtime thread";
    }
}

// The acceptance of #342 under REALTIME: an Async flood within the Hard reserve.
TEST(AbiAsyncBesideHard, AHardStreamMissesNothingBesideARealtimeFlood) {
    expect_no_miss_beside_a_flood(ANIRA_SCHEDULING_REALTIME);
}

// The acceptance of #342 under NORMAL: an Async flood on the normal threads.
TEST(AbiAsyncBesideHard, AHardStreamMissesNothingBesideANormalFlood) {
    expect_no_miss_beside_a_flood(ANIRA_SCHEDULING_NORMAL);
}

// A handler's parallel bounds its running jobs, and the Hard reserve bounds the Async jobs on the
// threads that serve REALTIME work: on four realtime threads a handler of parallel 2 runs two of
// four jobs at once; with a second handler and a Hard session of one parallel inference, the
// Async jobs hold three threads at most; the Hard session released, its place lets a fourth start
// (the release posts for it).
TEST(AbiAsyncBesideHard, ParallelAndTheReserveBoundTheRunningJobs) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 4, .m_normal = 1});
    IdentityHandler pair(context, async_contract(2), identity_model(4));
    IdentityHandler wide(context, async_contract(4), identity_model(4));
    ASSERT_EQ(pair.m_status, ANIRA_OK) << pair.m_handler.m_err.message;
    ASSERT_EQ(wide.m_status, ANIRA_OK) << wide.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    pair.m_rig.m_engine.m_open.store(false);
    wide.m_rig.m_engine.m_open.store(false);
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::vector<std::pair<anira_handler*, anira_ticket>> tickets;
    const auto submit = [&](IdentityHandler& handler) {
        outs.push_back(std::make_unique<AlignedFloats>(16));
        const anira_ticket ticket =
            submit_row(handler.get(), row(in.data(), 16), row(outs.back()->data(), 16));
        ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
        tickets.emplace_back(handler.get(), ticket);
    };
    for (int i = 0; i < 4; ++i) { submit(pair); }
    ASSERT_TRUE(pair.m_rig.m_engine.wait_entered(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(pair.m_rig.m_engine.m_in_process.load(), 2) << "parallel 2 on four free threads";
    {
        const HardHandler hard(context);
        ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
        EXPECT_EQ(reserve->limit(), 3U) << "four realtime threads, one held for the Hard session";
        for (int i = 0; i < 4; ++i) { submit(wide); }
        ASSERT_TRUE(wide.m_rig.m_engine.wait_entered(1));
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        EXPECT_EQ(wide.m_rig.m_engine.m_in_process.load(), 1) << "the reserve's third place";
        EXPECT_EQ(reserve->running(), 3U);
        EXPECT_EQ(reserve->high_water(), 3U);
    }
    // The Hard session released: its place goes to a waiting job.
    EXPECT_TRUE(wide.m_rig.m_engine.wait_entered(2)) << "the released place started no job";
    EXPECT_EQ(reserve->limit(), 4U);
    pair.m_rig.m_engine.m_open.store(true);
    wide.m_rig.m_engine.m_open.store(true);
    for (const auto& [handler, ticket] : tickets) {
        EXPECT_EQ(wait_ended(handler, ticket), ANIRA_TICKET_DONE);
    }
    EXPECT_LE(reserve->high_water(), 4U);
}

// When the Hard sessions reserve every realtime thread, Async work still takes one, and the
// prepare that makes it so logs a Warning naming the handlers and the remedy, whichever handler's
// prepare it is: the Async one's after the Hard one's, or the Hard one's after the Async one's.
TEST(AbiAsyncBesideHard, AReserveOfEveryRealtimeThreadLetsAsyncTakeOneAndWarns) {
    for (const bool hard_first : {true, false}) {
        SCOPED_TRACE(hard_first ? "the Hard prepare first" : "the Async prepare first");
        ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
        anira_test::RecordCollector collector;
        const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1}, ANIRA_LOG_WARNING);
        std::optional<HardHandler> hard;
        std::optional<IdentityHandler> async;
        if (hard_first) { hard.emplace(context); }
        EXPECT_FALSE(collector.has("reserve all", "native"));
        async.emplace(context, async_contract(1));
        if (!hard_first) {
            EXPECT_FALSE(collector.has("reserve all", "native")) << "no Hard session yet";
            hard.emplace(context);
        }
        ASSERT_EQ(hard->m_status, ANIRA_OK) << hard->m_handler.m_err.message;
        ASSERT_EQ(async->m_status, ANIRA_OK) << async->m_handler.m_err.message;
        EXPECT_TRUE(collector.has("Hard sessions reserve all 1 realtime threads", "native"));
        EXPECT_TRUE(collector.has("add threads that serve REALTIME work", "native"));
        // The handlers by their handles: the Hard one that holds the reserve, the Async one.
        for (const anira_handler* handler : {hard->get(), async->get()}) {
            std::array<char, 32> handle{};
            static_cast<void>(std::snprintf(handle.data(),
                                            handle.size(),
                                            "%p (session",
                                            static_cast<const void*>(handler)));
            EXPECT_TRUE(collector.has(handle.data(), "native")) << handle.data();
        }
        EXPECT_EQ(anira_test::count_records(collector, "reserve all", "native"), 1U)
            << "once, by one prepare";
        AlignedFloats in(16);
        AlignedFloats out(16);
        const anira_ticket ticket =
            submit_row(async->get(), row(in.data(), 16), row(out.data(), 16));
        EXPECT_EQ(wait_ended(async->get(), ticket), ANIRA_TICKET_DONE) << "Async took the one";
        async.reset();
        hard.reset();
    }
}

/// A host thread of `classes`, created and started on `context`: the caller stops and destroys
/// it (stop_host_thread).
anira_inference_thread* start_host_thread(const Context& context, uint32_t classes) {
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_inference_thread_create(context.m_context, classes, &thread, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
    return thread;
}

void stop_host_thread(anira_inference_thread* thread) {
    anira_inference_thread_stop(thread);
    anira_inference_thread_destroy(thread);
}

// The Warning follows the counts wherever they change: a host thread of REALTIME work made gives
// the realtime threads one more, so the Hard sessions no longer reserve them all; a second Hard
// session's prepare makes them reserve all again, and that prepare warns again; that session
// released, the host thread's destroy makes the first reserve the one thread again, and warns.
TEST(AbiAsyncBesideHard, TheReserveWarningFollowsTheThreadsCountedInAndOut) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1}, ANIRA_LOG_WARNING);
    const HardHandler first(context);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_handler.m_err.message;
    const IdentityHandler async(context, async_contract(1));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    EXPECT_EQ(anira_test::count_records(collector, "reserve all", "native"), 1U);
    anira_inference_thread* host = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &host, &err),
              ANIRA_OK)
        << err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->threads(), 2U) << "a host's thread counts from its making";
    EXPECT_EQ(reserve->limit(), 1U);
    {
        const HardHandler second(context);
        ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_handler.m_err.message;
        EXPECT_EQ(anira_test::count_records(collector, "reserve all 2 realtime threads", "native"),
                  1U)
            << "the second Hard prepare made the reserve cover every thread again";
    }
    // The second Hard session released, the host thread's destroy leaves the first covering
    // the one realtime thread again: the destroy warns.
    anira_inference_thread_destroy(host);
    EXPECT_EQ(reserve->threads(), 1U);
    EXPECT_EQ(anira_test::count_records(collector, "reserve all 1 realtime threads", "native"), 2U)
        << "the destroy that made the reserve cover every thread again";
}

// A host thread of both classes brings NORMAL work onto the threads that serve REALTIME work
// where no thread serves NORMAL work alone: made where the Hard sessions reserve every such
// thread, it makes the reserve cover them with Async work there, and its making warns. The NORMAL
// job it then takes runs within the one place.
TEST(AbiAsyncBesideHard, AHostThreadThatBringsNormalWorkOntoCoveredThreadsWarns) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 0}, ANIRA_LOG_WARNING);
    const HardHandler first(context);
    const HardHandler second(context);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_handler.m_err.message;
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_handler.m_err.message;
    const IdentityHandler normal(context, normal_contract(1), identity_model(1));
    ASSERT_EQ(normal.m_status, ANIRA_OK) << normal.m_handler.m_err.message;
    EXPECT_EQ(anira_test::count_records(collector, "reserve all", "native"), 0U)
        << "no Async work on the realtime threads yet";
    anira_inference_thread* both =
        start_host_thread(context, ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL);
    EXPECT_EQ(anira_test::count_records(collector, "reserve all 2 realtime threads", "native"), 1U)
        << "the making that brought NORMAL work onto the covered threads";
    AlignedFloats in(16);
    AlignedFloats out(16);
    const anira_ticket ticket = submit_row(normal.get(), row(in.data(), 16), row(out.data(), 16));
    EXPECT_EQ(wait_ended(normal.get(), ticket), ANIRA_TICKET_DONE);
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->high_water(), 1U) << "the NORMAL job held the one place";
    stop_host_thread(both);
}

// Under a normal ANIRA_THREADS_SHARED NORMAL work rides on the realtime threads, and the Hard
// reserve holds it there as it holds REALTIME Async work: two realtime threads and a Hard session
// of one inference leave a NORMAL handler of parallel 2 one place.
TEST(AbiAsyncBesideHard, NormalWorkOnTheRealtimeThreadsKeepsToTheReserve) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = ANIRA_THREADS_SHARED});
    const HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    IdentityHandler normal(context, normal_contract(2), identity_model(2));
    ASSERT_EQ(normal.m_status, ANIRA_OK) << normal.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->limit(), 1U);
    reserve->reset_high_water();
    EnteringGate& gate = normal.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    std::array<anira_ticket, 2> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets.at(i) = submit_row(normal.get(), row(in.data(), 16), row(outs.at(i).data(), 16));
        ASSERT_NE(tickets.at(i), ANIRA_TICKET_INVALID);
    }
    ASSERT_TRUE(gate.wait_entered(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(gate.m_in_process.load(), 1) << "the reserve's one place";
    EXPECT_EQ(reserve->running(), 1U);
    gate.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(normal.get(), ticket), ANIRA_TICKET_DONE);
    }
    EXPECT_EQ(reserve->high_water(), 1U);
}

// A Hard session whose chunks run one at a time (a stateful model) holds one inference in the
// reserve.
TEST(AbiAsyncBesideHard, AStatefulSessionReservesOneInference) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 3, .m_normal = 1});
    GateEngine engine;
    anira::ModelConfig model = anira_test::mono_stream_model(static_cast<int64_t>(k_hard_block), 1);
    model.state(ANIRA_MODEL_STATEFUL);
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler stateful(context, model, candidates, {}, engine.engine());
    ASSERT_EQ(stateful.prepare(hard_worker_contract()), ANIRA_OK) << stateful.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->hard(), 1U);
    EXPECT_EQ(reserve->limit(), 2U);
}

#if defined(__linux__)
// Realtime threads the system grants no more than the normal ones get #334's Warning, once per
// pair of groups: the case lowers the process's soft limits for real-time priority and nice to 0
// (any process may, and raise them back to its hard limits), so the realtime threads' SCHED_FIFO
// and their fallback's nice -10 are refused and they keep the process's nice, the normal threads'
// own. A second NORMAL prepare starts no thread and logs nothing more. root ignores the limits.
TEST(AbiAsyncBesideHard, GroupsOutOfOrderLogTheWarningOncePerPair) {
    if (geteuid() == 0) { GTEST_SKIP() << "root is granted SCHED_FIFO whatever its limits"; }
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    struct Limits {
        Limits() {
            EXPECT_EQ(getrlimit(RLIMIT_RTPRIO, &m_rtprio), 0);
            EXPECT_EQ(getrlimit(RLIMIT_NICE, &m_nice), 0);
            const rlimit none_rtprio{.rlim_cur = 0, .rlim_max = m_rtprio.rlim_max};
            const rlimit none_nice{.rlim_cur = 0, .rlim_max = m_nice.rlim_max};
            EXPECT_EQ(setrlimit(RLIMIT_RTPRIO, &none_rtprio), 0);
            EXPECT_EQ(setrlimit(RLIMIT_NICE, &none_nice), 0);
        }
        ~Limits() {
            setrlimit(RLIMIT_RTPRIO, &m_rtprio);
            setrlimit(RLIMIT_NICE, &m_nice);
        }
        Limits(const Limits&) = delete;
        Limits& operator=(const Limits&) = delete;
        Limits(Limits&&) = delete;
        Limits& operator=(Limits&&) = delete;
        rlimit m_rtprio{};
        rlimit m_nice{};
    } const limits;
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1}, ANIRA_LOG_WARNING);
    const HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    const IdentityHandler first(context, normal_contract(1), identity_model(1));
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_handler.m_err.message;
    const IdentityHandler second(context, normal_contract(1), identity_model(1));
    ASSERT_EQ(second.m_status, ANIRA_OK) << second.m_handler.m_err.message;
    EXPECT_EQ(anira_test::count_records(collector,
                                        "are not scheduled above the normal threads",
                                        "native"),
              1U);
}
#endif

/// The pass-through that counts where it ran: on a thread named "anira-normal" or elsewhere (on
/// Linux and Android, by the thread's name, read with prctl(PR_GET_NAME): Bionic declares
/// pthread_getname_np from API 26 only; elsewhere it counts every call elsewhere).
class WhereEngine : public GateEngine {
public:
    WhereEngine() { m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME; }

    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        bool on_normal = false;
#if defined(__linux__)
        std::array<char, 16> name{};  // PR_GET_NAME writes at most 16 bytes, the NUL included
        on_normal =
            prctl(PR_GET_NAME, name.data()) == 0 && std::string_view(name.data()) == "anira-normal";
#endif
        (on_normal ? m_on_normal : m_elsewhere).fetch_add(1);
        return anira_test::passthrough(ctx);
    }

    std::atomic<int> m_on_normal{0};
    std::atomic<int> m_elsewhere{0};
};

/// Submits `jobs` jobs to `handler`, at most `depth` open at once, closing each as it ends: the
/// jobs that ended DONE.
size_t submit_and_close(anira_handler* handler, size_t jobs, size_t depth) {
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::vector<anira_ticket> open(depth, ANIRA_TICKET_INVALID);
    outs.reserve(depth);
    for (size_t i = 0; i < depth; ++i) { outs.push_back(std::make_unique<AlignedFloats>(16)); }
    size_t submitted = 0;
    size_t done = 0;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while ((submitted < jobs ||
            std::ranges::any_of(
                open,
                [](anira_ticket ticket) { return ticket != ANIRA_TICKET_INVALID; })) &&
           std::chrono::steady_clock::now() < until) {
        for (size_t i = 0; i < depth; ++i) {
            anira_ticket& ticket = open[i];
            if (ticket != ANIRA_TICKET_INVALID) {
                const anira_ticket_status status = anira_handler_ticket_status(handler, ticket);
                if (status == ANIRA_TICKET_PENDING) { continue; }
                done += status == ANIRA_TICKET_DONE ? 1U : 0U;
                EXPECT_EQ(anira_handler_ticket_close(handler, ticket), ANIRA_OK);
                ticket = ANIRA_TICKET_INVALID;
            }
            if (submitted < jobs) {
                ticket = submit_row(handler, row(in.data(), 16), row(outs[i]->data(), 16));
                if (ticket != ANIRA_TICKET_INVALID) { ++submitted; }
            }
        }
        std::this_thread::yield();
    }
    // A job still pending at the timeout borrows outs: cancelled and waited out before they go.
    for (const anira_ticket ticket : open) {
        if (ticket == ANIRA_TICKET_INVALID) { continue; }
        static_cast<void>(anira_handler_ticket_cancel(handler, ticket));
        static_cast<void>(wait_ended(handler, ticket, std::chrono::seconds(30)));
    }
    return done;
}

/// One thread configuration of the semaphore rule (#342): the groups' counts and the host threads
/// started, by their classes; whether NORMAL work then runs on normal-only threads alone.
struct ThreadConfiguration {
    const char* m_name;
    uint32_t m_realtime;
    uint32_t m_normal;
    std::vector<uint32_t> m_host_threads;
    bool m_normal_on_normal_threads;
};

// Every job ends under each thread configuration of the semaphore rule ("holding a unit, a thread
// finds work", per semaphore), with REALTIME and NORMAL Async work and a Hard stream at once from
// several threads: a lost unit would leave a job pending. Normal-only threads beside host threads
// of both classes: NORMAL work runs on the normal threads alone (a thread of both classes never
// takes it beside them). The normal threads SHARED: NORMAL work rides the realtime threads within
// the reserve. Host threads of both classes alone: they take both. anira's realtime threads beside
// a host thread of both classes, no normal-only thread: every thread on the realtime semaphore
// takes NORMAL work (the judgement call of the mixed case). The realtime threads SHARED: the
// normal threads serve both classes, NORMAL work within the reserve. No configuration runs
// REALTIME work on a normal-only thread. Run under ThreadSanitizer, the race check of the two lists
// and their routes.
TEST(AbiAsyncBesideHard, EveryJobEndsUnderEachThreadConfiguration) {
    constexpr uint32_t k_both = ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL;
    const std::array<ThreadConfiguration, 5> configurations{{
        {.m_name = "normal-only threads beside host threads of both classes",
         .m_realtime = 0,
         .m_normal = 2,
         .m_host_threads = {k_both, k_both},
         .m_normal_on_normal_threads = true},
        {.m_name = "the normal threads SHARED",
         .m_realtime = 2,
         .m_normal = ANIRA_THREADS_SHARED,
         .m_host_threads = {},
         .m_normal_on_normal_threads = false},
        {.m_name = "host threads of both classes alone",
         .m_realtime = 0,
         .m_normal = 0,
         .m_host_threads = {k_both, k_both},
         .m_normal_on_normal_threads = false},
        {.m_name = "realtime threads beside a host thread of both classes",
         .m_realtime = 1,
         .m_normal = 0,
         .m_host_threads = {k_both},
         .m_normal_on_normal_threads = false},
        {.m_name = "the realtime threads SHARED",
         .m_realtime = ANIRA_THREADS_SHARED,
         .m_normal = 2,
         .m_host_threads = {},
         .m_normal_on_normal_threads = false},
    }};
    for (const ThreadConfiguration& configuration : configurations) {
        SCOPED_TRACE(configuration.m_name);
        ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
        const Context context(Context::Groups{.m_realtime = configuration.m_realtime,
                                              .m_normal = configuration.m_normal});
        std::vector<anira_inference_thread*> hosts;
        for (const uint32_t classes : configuration.m_host_threads) {
            anira_inference_thread* thread = nullptr;
            anira_error err = ANIRA_ERROR_INIT;
            ASSERT_EQ(anira_inference_thread_create(context.m_context, classes, &thread, &err),
                      ANIRA_OK)
                << err.message;
            ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
            hosts.push_back(thread);
        }
        {
            WhereEngine realtime_engine;
            WhereEngine normal_engine;
            Handler realtime(context,
                             identity_model(2),
                             custom_candidates(),
                             {},
                             realtime_engine.engine());
            Handler normal(context,
                           identity_model(2),
                           custom_candidates(),
                           {},
                           normal_engine.engine());
            ASSERT_EQ(realtime.prepare(async_contract(2)), ANIRA_OK) << realtime.m_err.message;
            ASSERT_EQ(normal.prepare(normal_contract(2)), ANIRA_OK) << normal.m_err.message;
            const HardHandler hard(context);
            ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;

            constexpr size_t k_jobs = 200;
            std::array<std::atomic<size_t>, 4> done{};
            std::vector<std::thread> submitters;
            for (size_t i = 0; i < done.size(); ++i) {
                anira_handler* const handler = i % 2 == 0 ? realtime.m_handler : normal.m_handler;
                submitters.emplace_back([handler, &done, i] {
                    done.at(i).store(submit_and_close(handler, k_jobs, 4));
                });
            }
            // The Hard stream meanwhile, unpaced: its chunks between the jobs on the REALTIME list.
            AlignedFloats in(k_hard_block);
            AlignedFloats out(k_hard_block);
            const anira_tensor input = row(in.data(), static_cast<int64_t>(k_hard_block));
            const anira_tensor output = row(out.data(), static_cast<int64_t>(k_hard_block));
            for (int block = 0; block < 400; ++block) {
                size_t delivered = 0;
                const anira_status status =
                    anira_handler_process(hard.get(), &input, 0, &output, 0, &delivered);
                EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << "block " << block;
            }
            for (std::thread& submitter : submitters) { submitter.join(); }
            for (size_t i = 0; i < done.size(); ++i) {
                EXPECT_EQ(done.at(i).load(), k_jobs) << "submitter " << i << ": a job never ended";
            }
            // Then one job at a time, every thread idle: nothing else posts, so a unit that
            // reached a semaphore whose threads cannot run its job would leave the job pending
            // for good ("holding a unit, a thread finds work", per semaphore).
            for (int round = 0; round < 25; ++round) {
                for (Handler* handler : {&realtime, &normal}) {
                    AlignedFloats in(16);
                    AlignedFloats out(16);
                    const anira_ticket ticket =
                        submit_row(handler->m_handler, row(in.data(), 16), row(out.data(), 16));
                    ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
                    ASSERT_EQ(wait_ended(handler->m_handler, ticket), ANIRA_TICKET_DONE)
                        << "round " << round
                        << ": a lone job's unit reached no thread of its class";
                    EXPECT_EQ(anira_handler_ticket_close(handler->m_handler, ticket), ANIRA_OK);
                }
            }
            // Under a realtime SHARED the normal threads, named "anira-normal", serve both
            // classes: REALTIME work runs there by design.
            if (configuration.m_realtime != ANIRA_THREADS_SHARED) {
                EXPECT_EQ(realtime_engine.m_on_normal.load(), 0)
                    << "REALTIME work ran on a normal-only thread";
            }
#if defined(__linux__)
            if (configuration.m_normal_on_normal_threads) {
                EXPECT_EQ(normal_engine.m_elsewhere.load(), 0)
                    << "a thread of both classes took NORMAL work beside normal-only threads";
            }
#endif
        }
        for (anira_inference_thread* thread : hosts) {
            anira_inference_thread_stop(thread);
            anira_inference_thread_destroy(thread);
        }
    }
}

// A NORMAL job waits while no thread serves NORMAL work (its prepare warns), and starts once a
// thread object that serves it is counted in: a host thread of both classes moves NORMAL units to
// the REALTIME semaphore, and the count's own posts there wake it for the job already queued; a
// normal-only host thread moves them back, takes the next job, and the thread of both classes
// takes no NORMAL work beside it.
TEST(AbiAsyncBesideHard, ANormalJobStartsOnceAThreadServesItsClass) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 0}, ANIRA_LOG_WARNING);
    WhereEngine engine;
    Handler normal(context, identity_model(1), custom_candidates(), {}, engine.engine());
    ASSERT_EQ(normal.prepare(normal_contract(1)), ANIRA_OK) << normal.m_err.message;
    EXPECT_TRUE(collector.has("no thread serves NORMAL work yet", "native"));
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    const anira_ticket waiting =
        submit_row(normal.m_handler, row(in.data(), 16), row(outs[0].data(), 16));
    ASSERT_NE(waiting, ANIRA_TICKET_INVALID);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(anira_handler_ticket_status(normal.m_handler, waiting), ANIRA_TICKET_PENDING)
        << "no thread serves NORMAL work";

    anira_inference_thread* both =
        start_host_thread(context, ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL);
    EXPECT_EQ(wait_ended(normal.m_handler, waiting), ANIRA_TICKET_DONE)
        << "the route's move posted no unit for the queued job";
    anira_inference_thread* alone = start_host_thread(context, ANIRA_THREAD_NORMAL);
    const int elsewhere = engine.m_elsewhere.load();
    const anira_ticket next =
        submit_row(normal.m_handler, row(in.data(), 16), row(outs[1].data(), 16));
    EXPECT_EQ(wait_ended(normal.m_handler, next), ANIRA_TICKET_DONE);
#if defined(__linux__)
    EXPECT_EQ(engine.m_elsewhere.load(), elsewhere)
        << "the thread of both classes took NORMAL work beside a normal-only one";
#endif
    stop_host_thread(alone);
    stop_host_thread(both);
}

// A thread that serves REALTIME work, counted in, adds a place to the Hard reserve, and its count
// posts for it: a job the full reserve held back starts at once. Two realtime threads and a Hard
// session of one inference leave one place; a host thread of REALTIME work makes it two.
TEST(AbiAsyncBesideHard, ANewRealtimeThreadGivesAHeldJobItsPlace) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    const HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    IdentityHandler async(context, async_contract(2), identity_model(2));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->limit(), 1U);
    EnteringGate& gate = async.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    std::array<anira_ticket, 2> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets.at(i) = submit_row(async.get(), row(in.data(), 16), row(outs.at(i).data(), 16));
        ASSERT_NE(tickets.at(i), ANIRA_TICKET_INVALID);
    }
    ASSERT_TRUE(gate.wait_entered(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(gate.m_in_process.load(), 1) << "the reserve's one place";
    anira_inference_thread* host = start_host_thread(context, ANIRA_THREAD_REALTIME);
    EXPECT_EQ(reserve->limit(), 2U);
    EXPECT_TRUE(gate.wait_entered(2)) << "the new thread's place started no job";
    gate.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(async.get(), ticket), ANIRA_TICKET_DONE);
    }
    stop_host_thread(host);
}

// A Hard handler's re-prepare keeps its previous session's places counted until the new session
// takes them over: two realtime threads, a Hard session of one inference, a job of an Async handler
// of parallel 2 held at the gate on the one place and a second one held by the reserve. Released
// with the previous session, the place would let the second job start during the re-prepare and
// hold its thread past it, beside the new Hard session.
TEST(AbiAsyncBesideHard, AReprepareKeepsItsPlacesInTheReserve) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    IdentityHandler async(context, async_contract(2), identity_model(2));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->limit(), 1U);
    EnteringGate& gate = async.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    std::array<anira_ticket, 2> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets.at(i) = submit_row(async.get(), row(in.data(), 16), row(outs.at(i).data(), 16));
        ASSERT_NE(tickets.at(i), ANIRA_TICKET_INVALID);
    }
    ASSERT_TRUE(gate.wait_entered(1));
    for (int round = 0; round < 5; ++round) {
        ASSERT_EQ(hard.m_handler.prepare(hard_worker_contract()), ANIRA_OK)
            << hard.m_handler.m_err.message;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(gate.m_in_process.load(), 1) << "a job started on the re-prepared session's place";
    EXPECT_EQ(reserve->high_water(), 1U);
    EXPECT_EQ(reserve->hard(), 1U) << "the places counted once";
    gate.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(async.get(), ticket), ANIRA_TICKET_DONE);
    }
}

// A re-prepare that fails before a new session takes the places over gives them back at the
// hold's end: the job the reserve held back starts, and the count of Hard inferences is the other
// handlers' alone. Two realtime threads, a Hard session of one inference, an Async handler of
// parallel 2 with one job at the gate and a second held; the Hard handler's re-prepare is refused
// (its host blocks unset) and leaves it unprepared.
TEST(AbiAsyncBesideHard, AFailedReprepareGivesItsPlacesBack) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    IdentityHandler async(context, async_contract(2), identity_model(2));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->limit(), 1U);
    EnteringGate& gate = async.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 2> outs{AlignedFloats(16), AlignedFloats(16)};
    std::array<anira_ticket, 2> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets.at(i) = submit_row(async.get(), row(in.data(), 16), row(outs.at(i).data(), 16));
        ASSERT_NE(tickets.at(i), ANIRA_TICKET_INVALID);
    }
    ASSERT_TRUE(gate.wait_entered(1));
    EXPECT_EQ(hard.m_handler.prepare(ContractHandle(anira::Hard{})), ANIRA_ERROR_CONFIG);
    EXPECT_TRUE(gate.wait_entered(2)) << "the held job did not start on the place given back";
    EXPECT_EQ(reserve->hard(), 0U);
    EXPECT_EQ(reserve->limit(), 2U);
    gate.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(async.get(), ticket), ANIRA_TICKET_DONE);
    }
}

// Under ANIRA_EXECUTION_AUTO a re-prepare may build inline first and, where a figure does not fit,
// build again as worker within the one call: the inline session holds no place, so the previous
// session's places wait for the worker session through both builds. Four realtime threads, two
// Hard sessions of one inference each (limit 2), an Async handler of parallel 3 with two jobs at
// the gate and a third held by the reserve; the second Hard handler's engine takes 10 ms an
// inference, which no inline period of 128 samples at 48 kHz fits. Given back at the inline
// build, the place would let the third job start and hold its thread past the prepare, beside the
// new worker session.
TEST(AbiAsyncBesideHard, AnAutoReprepareKeepsItsPlacesThroughItsInlineBuild) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 4, .m_normal = 1}, ANIRA_LOG_INFO);
    const HardHandler first(context);
    ASSERT_EQ(first.m_status, ANIRA_OK) << first.m_handler.m_err.message;
    SlowEngine slow;
    slow.m_hold = std::chrono::microseconds(10000);
    slow.m_flags |= ANIRA_ENGINE_FLAG_REALTIME_SAFE;  // else AUTO builds no inline session
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler second(context,
                   anira_test::mono_stream_model(static_cast<int64_t>(k_hard_block), 1),
                   candidates,
                   {},
                   slow.engine());
    ASSERT_EQ(second.prepare(hard_worker_contract()), ANIRA_OK) << second.m_err.message;
    IdentityHandler async(context, async_contract(3), identity_model(3));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    ASSERT_EQ(reserve->limit(), 2U);
    EnteringGate& gate = async.m_rig.m_engine;
    gate.m_open.store(false);
    AlignedFloats in(16);
    std::array<AlignedFloats, 3> outs{AlignedFloats(16), AlignedFloats(16), AlignedFloats(16)};
    std::array<anira_ticket, 3> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets.at(i) = submit_row(async.get(), row(in.data(), 16), row(outs.at(i).data(), 16));
        ASSERT_NE(tickets.at(i), ANIRA_TICKET_INVALID);
    }
    ASSERT_TRUE(gate.wait_entered(2));
    anira::Hard auto_hard{.host_block_min = static_cast<double>(k_hard_block),
                          .host_block_max = static_cast<double>(k_hard_block),
                          .host_rate = k_hard_rate,
                          .budget = std::chrono::duration<double, std::milli>(1e-6)};
    auto_hard.warmup = ANIRA_WARMUP_FIXED;
    auto_hard.warmup_iterations = 2;
    auto_hard.on_miss = ANIRA_MISS_ZEROS;
    auto_hard.execution = ANIRA_EXECUTION_AUTO;
    ASSERT_EQ(second.prepare(ContractHandle(auto_hard)), ANIRA_OK) << second.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(second.m_handler), ANIRA_EXECUTION_WORKER);
    ASSERT_EQ(anira_test::count_records(collector, "; built again as worker", "native"), 1U)
        << "the inline build came first";
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_EQ(gate.m_in_process.load(), 2) << "a job started on a place the inline build gave back";
    EXPECT_EQ(reserve->high_water(), 2U);
    EXPECT_EQ(reserve->hard(), 2U) << "the places counted once";
    gate.m_open.store(true);
    for (const anira_ticket ticket : tickets) {
        EXPECT_EQ(wait_ended(async.get(), ticket), ANIRA_TICKET_DONE);
    }
}

// A reserve's Warning raised while a re-prepare holds a handler's places (Core::ReserveHold) names
// that handler among the Hard ones: here a host thread's destroy, during the hold, leaves the held
// place covering the one realtime thread. The hold's end gives the place back.
TEST(AbiAsyncBesideHard, AWarningDuringAReprepareNamesTheHandlerWhosePlacesItHolds) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 1}, ANIRA_LOG_WARNING);
    anira_inference_thread* host = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(context.m_context, ANIRA_THREAD_REALTIME, &host, &err),
              ANIRA_OK)
        << err.message;
    const HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    const IdentityHandler async(context, async_contract(1));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    EXPECT_FALSE(collector.has("reserve all", "native")) << "one place on two threads";
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    {
        const anira::Core::ReserveHold hold(hard.get());
        EXPECT_EQ(reserve->hard(), 1U) << "the hold keeps the place counted";
        anira_inference_thread_destroy(host);
        EXPECT_EQ(reserve->threads(), 1U);
        EXPECT_EQ(anira_test::count_records(collector, "reserve all 1 realtime threads", "native"),
                  1U);
        std::array<char, 48> held{};
        static_cast<void>(std::snprintf(held.data(),
                                        held.size(),
                                        "%p (re-preparing)",
                                        static_cast<const void*>(hard.get())));
        EXPECT_TRUE(collector.has(held.data(), "native")) << held.data();
    }
    EXPECT_EQ(reserve->hard(), 0U) << "the hold's end gave the place back";
}

// The reserve's Warning names the newest sessions first, so that a list too long for the record,
// cut short with "...", keeps the session whose prepare raised it: nine realtime threads, an Async
// handler on the REALTIME list, then nine Hard handlers of one inference each, the ninth of which
// makes the reserve cover the threads. Nine entries never fit the list, however wide the platform
// prints a handle: of its 192 bytes the list keeps 186 for entries (the rest is the room for
// ", ..." and the terminator), and nine take at least 187 (an entry at least 12 characters beside
// its handle, a separator 2 more, a handle at least 7). The ninth handler's is the first, and the
// first handler's is cut.
TEST(AbiAsyncBesideHard, TheWarningNamesTheNewestSessionsFirst) {
    constexpr uint32_t k_sessions = 9;
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    const Context context(Context::Groups{.m_realtime = k_sessions, .m_normal = 1},
                          ANIRA_LOG_WARNING);
    const IdentityHandler async(context, async_contract(1));
    ASSERT_EQ(async.m_status, ANIRA_OK) << async.m_handler.m_err.message;
    std::vector<std::unique_ptr<HardHandler>> hard;
    for (uint32_t i = 1; i <= k_sessions; ++i) {
        hard.push_back(std::make_unique<HardHandler>(context));
        ASSERT_EQ(hard.back()->m_status, ANIRA_OK) << hard.back()->m_handler.m_err.message;
        EXPECT_EQ(anira_test::count_records(collector, "reserve all", "native"),
                  i < k_sessions ? 0U : 1U)
            << "after the Hard prepare " << i;
    }
    const auto named = [&collector](const anira_handler* handler) {
        std::array<char, 32> handle{};
        static_cast<void>(std::snprintf(handle.data(),
                                        handle.size(),
                                        "%p (session",
                                        static_cast<const void*>(handler)));
        return collector.has(handle.data(), "native");
    };
    EXPECT_TRUE(named(hard.back()->get())) << "the prepare that raised the Warning was cut";
    EXPECT_FALSE(named(hard.front()->get())) << "the oldest Hard session was not the one cut";
    const std::string cut = ", ..., " + std::to_string(k_sessions) + " parallel inferences";
    EXPECT_TRUE(collector.has(cut.c_str(), "native")) << "the list was not cut";
    EXPECT_TRUE(named(async.get()));
}

// A hybrid Hard session holds its shared slots in the reserve, not the driver thread's own
// executor: the plan rows' rt_parallel (k = 1 + the shared slots the pool runs) less one.
TEST(AbiAsyncBesideHard, AHybridSessionReservesItsSharedSlots) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 4, .m_normal = 1});
    GateEngine engine;
    engine.m_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE;
    const std::vector<anira_backend_id> candidates = custom_candidates();
    Handler hybrid(context,
                   anira_test::mono_stream_model(static_cast<int64_t>(k_hard_block), 3),
                   candidates,
                   {},
                   engine.engine());
    anira::ContractHandle contract = anira_test::explicit_contract(4 * k_hard_block,
                                                                   k_hard_rate,
                                                                   ANIRA_MISS_ZEROS,
                                                                   ANIRA_DRIVER_RATIO_AUTO,
                                                                   1.0,
                                                                   0);
    contract.hard_execution(ANIRA_EXECUTION_HYBRID);
    ASSERT_EQ(hybrid.prepare(contract), ANIRA_OK) << hybrid.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(hybrid.m_handler), ANIRA_EXECUTION_HYBRID);
    const anira_plan_report* report = anira_handler_plan_report(hybrid.m_handler);
    ASSERT_NE(report, nullptr);
    uint32_t count = 1;
    anira_plan_info row = ANIRA_PLAN_INFO_INIT;
    ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, &row), ANIRA_OK);
    anira::scheduler::Reserve* const reserve = anira::Core::hard_reserve();
    ASSERT_NE(reserve, nullptr);
    EXPECT_EQ(reserve->hard(), row.rt_parallel - 1) << "the shared slots, not the own executor";
    EXPECT_EQ(reserve->limit(), 4U - (row.rt_parallel - 1));
}

/// What a processor's init saw of the thread groups (anira_init_info).
struct InitSeen {
    std::atomic<uint32_t> m_realtime{UINT32_MAX};
    std::atomic<uint32_t> m_normal{UINT32_MAX};
};

anira_status ANIRA_CALL record_init(const anira_init_info* info, void* user_data) {
    auto* seen = static_cast<InitSeen*>(user_data);
    seen->m_realtime.store(info->realtime_threads);
    seen->m_normal.store(info->normal_threads);
    return ANIRA_OK;
}

// A NORMAL handler's prepare reads the facts of the group that runs its class: its processor's
// init names the normal threads it grows (the realtime group as it is), and its plan rows the
// pickup margin of the normal threads' idle wait.
TEST(AbiAsyncBesideHard, ANormalPrepareReadsTheNormalThreadsFacts) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 1,
                                          .m_normal = 3,
                                          .m_realtime_idle_wait = ANIRA_WAIT_BLOCKING,
                                          .m_normal_idle_wait = ANIRA_WAIT_SPIN_BACKOFF});
    InitSeen seen;
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &seen;
    processor.init = record_init;
    const std::array<anira_processor_desc, 1> processors{processor};
    const IdentityHandler normal(context, normal_contract(1), identity_model(1), processors);
    ASSERT_EQ(normal.m_status, ANIRA_OK) << normal.m_handler.m_err.message;
    EXPECT_EQ(seen.m_normal.load(), 3U) << "the normal threads the prepare grows";
    EXPECT_EQ(seen.m_realtime.load(), 0U) << "no REALTIME work: no realtime threads yet";
    const anira_plan_report* report = anira_handler_plan_report(normal.get());
    ASSERT_NE(report, nullptr);
    uint32_t count = 1;
    anira_plan_info row = ANIRA_PLAN_INFO_INIT;
    ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, &row), ANIRA_OK);
    EXPECT_EQ(row.pickup_margin_ms,
              anira::scheduler::InferenceThread::worst_pickup_ms(ANIRA_WAIT_SPIN_BACKOFF))
        << "the normal threads' idle wait";
}

// A thread object reads the core's run lists from its making to its destruction, whatever its
// classes and whether it ever started: the core is not released under it, even with no context.
TEST(AbiAsyncBesideHard, AHostThreadObjectKeepsTheCore) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_inference_thread* thread = nullptr;
    {
        const Context context(Context::Groups{.m_realtime = 0, .m_normal = 0});
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(
            anira_inference_thread_create(context.m_context, ANIRA_THREAD_NORMAL, &thread, &err),
            ANIRA_OK)
            << err.message;
    }
    EXPECT_EQ(anira_release_core_if_idle(), 0U) << "a thread object reads the core's lists";
    anira_inference_thread_destroy(thread);
    EXPECT_NE(anira_release_core_if_idle(), 0U);
}

// Normal threads at BACKGROUND (SCHED_IDLE on Linux, granted to any user) sit below the realtime
// threads whatever these got: once both groups have threads, #334's comparison logs no Warning.
TEST(AbiAsyncBesideHard, GroupsInOrderLogNoWarning) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    anira_test::RecordCollector collector;
    anira_thread_policy background = ANIRA_THREAD_POLICY_INIT;
    background.priority = ANIRA_THREAD_PRIORITY_BACKGROUND;
    const Context context(
        Context::Groups{.m_realtime = 1, .m_normal = 1, .m_normal_thread_policy = background},
        ANIRA_LOG_WARNING);
    const HardHandler hard(context);
    ASSERT_EQ(hard.m_status, ANIRA_OK) << hard.m_handler.m_err.message;
    const IdentityHandler normal(context, normal_contract(1), identity_model(1));
    ASSERT_EQ(normal.m_status, ANIRA_OK) << normal.m_handler.m_err.message;
    EXPECT_EQ(anira_num_normal_threads(), 1U) << "the normal group started";
    EXPECT_FALSE(collector.has("are not scheduled above the normal threads", "native"));
}

// nice 0 and nice 5 share a normal thread about three to one (the kernel's weights 1024 and 335),
// both backlogged. Each job holds the thread 4 ms; the jobs are queued before the thread starts
// (a host thread of NORMAL, started behind the submits), so both are backlogged from the first
// pick until the nice-0 handler's last job ends: the window.
//
// The fair share keeps the two handlers' virtual times (run time over weight) within one job's
// charge of each other. The case measures the window's regime and holds the run times to that
// bound: each side's longest job, and the time the thread spent between jobs (anira's charge of a
// job beyond the engine's own time is inside it). A machine on which that bound cannot tell three
// to one from two to one (the thread off its CPU much of the window) skips.
TEST(AbiAsyncBesideHard, NiceZeroAndNiceFiveShareANormalThreadAboutThreeToOne) {
    ASSERT_TRUE(anira_test::fresh_core()) << "the groups' shape is the first context's";
    const Context context(Context::Groups{.m_realtime = 1, .m_normal = 0});
    SlowEngine nice_0_engine;
    SlowEngine nice_5_engine;
    nice_0_engine.m_hold = std::chrono::microseconds(4000);
    nice_5_engine.m_hold = std::chrono::microseconds(4000);
    Handler nice_0(context, identity_model(1), custom_candidates(), {}, nice_0_engine.engine());
    Handler nice_5(context, identity_model(1), custom_candidates(), {}, nice_5_engine.engine());
    const auto contract_at = [](int32_t nice) {
        anira::Async async;
        async.parallel = 1;
        async.max_tickets = 256;
        async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_NORMAL, .value = nice};
        return ContractHandle(async);
    };
    ASSERT_EQ(nice_0.prepare(contract_at(0)), ANIRA_OK) << nice_0.m_err.message;
    ASSERT_EQ(nice_5.prepare(contract_at(5)), ANIRA_OK) << nice_5.m_err.message;

    constexpr size_t k_jobs = 100;
    AlignedFloats in(16);
    std::vector<std::unique_ptr<AlignedFloats>> outs;
    std::vector<std::pair<anira_handler*, anira_ticket>> tickets;
    for (size_t i = 0; i < k_jobs; ++i) {
        for (anira_handler* handler : {nice_0.m_handler, nice_5.m_handler}) {
            outs.push_back(std::make_unique<AlignedFloats>(16));
            const anira_ticket ticket =
                submit_row(handler, row(in.data(), 16), row(outs.back()->data(), 16));
            ASSERT_NE(ticket, ANIRA_TICKET_INVALID);
            tickets.emplace_back(handler, ticket);
        }
    }
    anira_inference_thread* thread = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_inference_thread_create(context.m_context, ANIRA_THREAD_NORMAL, &thread, &err),
              ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_inference_thread_start(thread, &err), ANIRA_OK) << err.message;
    for (const auto& [handler, ticket] : tickets) {
        EXPECT_EQ(wait_ended(handler, ticket, std::chrono::seconds(60)), ANIRA_TICKET_DONE);
    }
    anira_inference_thread_stop(thread);
    anira_inference_thread_destroy(thread);
    ASSERT_EQ(nice_0_engine.m_runs.load(), k_jobs);
    ASSERT_EQ(nice_5_engine.m_runs.load(), k_jobs);

    // The window: from the first job's start to the end of the last job of the side that
    // finished first (the nice-0 one, if the share holds).
    using Clock = std::chrono::steady_clock;
    const auto last_end = [](const SlowEngine& engine) {
        Clock::time_point last{};
        for (size_t i = 0; i < k_jobs; ++i) { last = std::max(last, engine.m_spans.at(i).second); }
        return last;
    };
    const Clock::time_point end_0 = last_end(nice_0_engine);
    const Clock::time_point end_5 = last_end(nice_5_engine);
    const Clock::time_point window_end = std::min(end_0, end_5);
    Clock::time_point window_start = Clock::time_point::max();
    for (const SlowEngine* engine : {&nice_0_engine, &nice_5_engine}) {
        for (size_t i = 0; i < k_jobs; ++i) {
            window_start = std::min(window_start, engine->m_spans.at(i).first);
        }
    }
    // Each side's run time in the window and its longest job, in nanoseconds.
    const auto run_in_window = [&](const SlowEngine& engine, double& longest) {
        double total = 0.0;
        for (size_t i = 0; i < k_jobs; ++i) {
            const auto& [start, end] = engine.m_spans.at(i);
            if (end > window_end) { continue; }
            const auto ns = static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
            total += ns;
            longest = std::max(longest, ns);
        }
        return total;
    };
    double longest_0 = 0.0;
    double longest_5 = 0.0;
    const double run_0 = run_in_window(nice_0_engine, longest_0);
    const double run_5 = run_in_window(nice_5_engine, longest_5);
    const double window = static_cast<double>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(window_end - window_start).count());
    const double between = std::max(0.0, window - run_0 - run_5);
    // Virtual time, as anira counts it: a nanosecond of nice 0 once, of nice 5 1024 / 335 times.
    constexpr double k_weight_0 = 1024.0;
    constexpr double k_weight_5 = 335.0;
    const double vtime_0 = run_0 * 1024.0 / k_weight_0;
    const double vtime_5 = run_5 * 1024.0 / k_weight_5;
    // One job's charge on either side, and the time between jobs counted at the smaller weight
    // (where it weighs most).
    const double bound = longest_0 * 1024.0 / k_weight_0 + longest_5 * 1024.0 / k_weight_5 +
                         between * 1024.0 / k_weight_5;
    const double ratio = run_0 / std::max(run_5, 1.0);
    std::ostringstream regime;
    regime << "run " << run_0 / 1e6 << " ms at nice 0, " << run_5 / 1e6 << " ms at nice 5 (ratio "
           << ratio << "), window " << window / 1e6 << " ms, between jobs " << between / 1e6
           << " ms, longest jobs " << longest_0 / 1e6 << " and " << longest_5 / 1e6 << " ms";
    // The bound as a ratio: how far it lets the share stray from 1024 / 335.
    const double slack = bound / std::max(vtime_5, 1.0);
    if (slack > 0.25) {
        GTEST_SKIP() << "the window's regime cannot tell three to one from two to one: "
                     << regime.str();
    }
    EXPECT_LT(end_0, end_5) << "the nice-0 handler finished first: " << regime.str();
    EXPECT_LE(std::abs(vtime_0 - vtime_5), bound) << regime.str();
}

}  // namespace
