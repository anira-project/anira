// The variants of a prepared Async handler change with jobs in flight (#359, D13):
// anira_handler_remove_variant takes the variant's jobs off the run list and cuts their windows no
// thread took (#346): a queued job ends CANCELLED with ANIRA_ERROR_NOT_FOUND at once, without its
// on_end; one with a window in flight ends behind it, woken there. The call waits for the windows
// in flight alone (one inference each), never for the backlog; the other variants' jobs keep their
// order and run.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "capi/handler.h"
#include "handler_support.h"
#include "job_factors.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::job_factors::candidate;
using anira_test::job_factors::factor_model;
using anira_test::job_factors::FactorEngine;
using anira_test::job_factors::k_engine;
using anira_test::job_factors::make_factor_engine;
using anira_test::job_factors::streamed_factor_model;

constexpr int64_t k_n = 16;
/// The gain of variant 1, the one the tests remove.
constexpr int k_removed_factor = 3;

/// A handler prepared under an Async contract (REALTIME 50, `parallel`, `max_tickets`) over two
/// variants of one form on k_engine's CPU path: variant 0 a gain of 2 (plan 0, the selection),
/// variant 1 a gain of 3 (plan 1); Buffer jobs, or Streamed ones in windows of `streamed_hop`.
class Rig {
public:
    Rig(uint32_t parallel,
        uint32_t max_tickets,
        anira_scheduling policy = ANIRA_SCHEDULING_REALTIME,
        int64_t streamed_hop = 0)
        : m_context(2) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        anira_custom_engine* const engine = make_factor_engine(m_engine, k_engine);
        anira_test::add_engine(m_pipeline, engine);
        anira_custom_engine_destroy(engine);
        const anira::ModelConfig variant0 =
            streamed_hop > 0 ? streamed_factor_model("2", streamed_hop) : factor_model("2");
        const anira::ModelConfig variant1 =
            streamed_hop > 0 ? streamed_factor_model("3", streamed_hop) : factor_model("3");
        const std::array<const anira_model_config*, 2> variants{variant0.native(),
                                                                variant1.native()};
        const std::array<anira_backend_id, 1> candidates{candidate(k_engine)};
        EXPECT_EQ(anira_pipeline_add_inference(m_pipeline,
                                               variants.data(),
                                               static_cast<uint32_t>(variants.size()),
                                               candidates.data(),
                                               static_cast<uint32_t>(candidates.size()),
                                               &err),
                  ANIRA_OK)
            << err.message;
        EXPECT_EQ(anira_handler_create(m_context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
        anira::Async async;
        async.parallel = parallel;
        async.max_tickets = max_tickets;
        async.scheduling = anira::Scheduling{.policy = policy,
                                             .value = policy == ANIRA_SCHEDULING_REALTIME ? 50 : 0};
        const anira::ContractHandle contract(async);
        m_status = anira_handler_prepare(m_handler, contract.native(), &err);
        m_message = err.message;
    }
    ~Rig() {
        // A test that failed with the gate closed leaves a job waiting at it.
        m_engine.m_gate_open.store(true);
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;
    Rig(Rig&&) = delete;
    Rig& operator=(Rig&&) = delete;

    anira_handler* h() const noexcept { return m_handler; }

    FactorEngine m_engine;  ///< before the handler, which dies first
    anira_status m_status = ANIRA_OK;
    std::string m_message;

private:
    anira_test::Context m_context;
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
};

/// What the on_end wakes saw: the calls per ticket slot.
struct Wakes {
    std::array<std::atomic<int>, 128> m_of_slot{};
    std::atomic<int> m_calls{0};
};

void ANIRA_CALL count_wake(anira_handler* /*handler*/,
                           anira_ticket ticket,
                           anira_ticket_status /*status*/,
                           void* user_data) ANIRA_NONBLOCKING {
    auto& wakes = *static_cast<Wakes*>(user_data);
    const uint32_t slot = ticket & 0xffffU;
    if (slot < wakes.m_of_slot.size()) { wakes.m_of_slot.at(slot).fetch_add(1); }
    wakes.m_calls.fetch_add(1);
}

/// A job's options, destroyed with the object: the variant it chooses (none: the selection's), a
/// wake that counts into `wakes` (none for NULL), and whether the job continues the handler's
/// stream (ANIRA_JOB_STREAM_CONTINUE). The options borrow the extension's record, which the object
/// holds.
class Options {
public:
    explicit Options(std::optional<uint32_t> variant = std::nullopt,
                     Wakes* wakes = nullptr,
                     bool continued = false) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        if (continued) {
            EXPECT_EQ(anira_job_options_set_stream(m_options, ANIRA_JOB_STREAM_CONTINUE), ANIRA_OK);
        }
        if (variant.has_value()) {
            m_variant.variant = *variant;
            EXPECT_EQ(anira_job_options_set_ext(m_options, &m_variant.header), ANIRA_OK);
        }
        if (wakes != nullptr) {
            EXPECT_EQ(anira_job_options_set_on_end(m_options, count_wake, wakes), ANIRA_OK);
        }
    }
    ~Options() { anira_job_options_destroy(m_options); }
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
    Options(Options&&) = delete;
    Options& operator=(Options&&) = delete;

    const anira_job_options* get() const noexcept { return m_options; }

private:
    anira_ext_job_variant m_variant = ANIRA_EXT_JOB_VARIANT_INIT;
    anira_job_options* m_options = nullptr;
};

/// One job's host memory and ticket: the job borrows the memory until it ends.
struct Job {
    std::array<float, k_n> m_in{};
    std::array<float, k_n> m_out{};
    anira_ticket m_ticket = ANIRA_TICKET_INVALID;
    anira_status m_status = ANIRA_ERROR_INTERNAL;

    /// The factor the output holds (-1, its fill, where the job wrote nothing).
    float factor() const { return m_out[0]; }
};

/// A packed host tensor [1, n] over `data`.
anira_tensor row(float* data, int64_t n) {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, n};
    anira_tensor_init_host(&tensor, data, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

/// Submits `job` (ones in, -1 out) through `options`; the submit's status.
anira_status submit(anira_handler* handler, Job& job, const Options& options) {
    job.m_in.fill(1.0F);
    job.m_out.fill(-1.0F);
    const anira_tensor input = row(job.m_in.data(), k_n);
    const anira_tensor output = row(job.m_out.data(), k_n);
    job.m_status = anira_handler_submit(handler,
                                        &input,
                                        1,
                                        &output,
                                        1,
                                        options.get(),
                                        -1.0,
                                        nullptr,
                                        &job.m_ticket);
    return job.m_status;
}

/// Waits for a ticket's job to end; its status. A job still pending after 10 s (a test that
/// failed) is cancelled and waited for without a bound before ANIRA_TICKET_PENDING is answered, so
/// the caller's buffers outlive it.
anira_ticket_status wait_ended(anira_handler* handler, anira_ticket ticket) {
    const anira_ticket_status status = anira_handler_ticket_wait(handler, ticket, 10000.0);
    if (status != ANIRA_TICKET_PENDING) { return status; }
    static_cast<void>(anira_handler_ticket_cancel(handler, ticket));
    static_cast<void>(anira_handler_ticket_wait(handler, ticket, ANIRA_WAIT_FOREVER));
    return ANIRA_TICKET_PENDING;
}

/// Waits up to 10 s for `done()`.
template <class Done>
bool eventually(Done&& done) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!done()) {
        if (std::chrono::steady_clock::now() >= until) { return done(); }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    return true;
}

/// A ticket's error: its status and its message.
anira_error error_of(const anira_handler* handler, anira_ticket ticket) {
    anira_error error = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_ticket_error(handler, ticket, &error), ANIRA_OK);
    return error;
}

anira_job_counts counts_of(const anira_handler* handler) {
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(handler, &counts), ANIRA_OK);
    return counts;
}

/// The hop and the windows of the Streamed jobs of the removal tests (Rig's streamed_hop).
constexpr int64_t k_hop = 16;
constexpr uint32_t k_windows = 4;
constexpr int64_t k_samples = k_hop * k_windows;

/// One Streamed stretch's host memory and ticket: ones in, -1 out.
struct Stretch {
    std::array<float, k_samples> m_in{};
    std::array<float, k_samples> m_out{};
    anira_ticket m_ticket = ANIRA_TICKET_INVALID;
};

/// Submits `samples` elements of `stretch` (a job of samples / k_hop windows) through `options`;
/// the submit's status.
anira_status submit_stretch(anira_handler* handler,
                            Stretch& stretch,
                            int64_t samples,
                            const Options& options) {
    stretch.m_in.fill(1.0F);
    stretch.m_out.fill(-1.0F);
    const anira_tensor input = row(stretch.m_in.data(), samples);
    const anira_tensor output = row(stretch.m_out.data(), samples);
    return anira_handler_submit(handler,
                                &input,
                                1,
                                &output,
                                1,
                                options.get(),
                                -1.0,
                                nullptr,
                                &stretch.m_ticket);
}

anira_ticket_info info_of(const anira_handler* handler, anira_ticket ticket) {
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    EXPECT_EQ(anira_handler_ticket_info(handler, ticket, &info), ANIRA_OK);
    return info;
}

/// A removal of variant 1 on its own thread: whether it returned, and its status once joined.
class Remover {
public:
    explicit Remover(anira_handler* handler)
        : m_thread([this, handler] {
            anira_error err = ANIRA_ERROR_INIT;
            m_status = anira_handler_remove_variant(handler, 1, &err);
            m_returned.store(true);
        }) {}
    ~Remover() {
        if (m_thread.joinable()) { m_thread.join(); }
    }
    Remover(const Remover&) = delete;
    Remover& operator=(const Remover&) = delete;
    Remover(Remover&&) = delete;
    Remover& operator=(Remover&&) = delete;

    bool returned() const { return m_returned.load(); }
    anira_status join() {
        m_thread.join();
        return m_status;
    }

private:
    std::atomic<bool> m_returned{false};
    anira_status m_status = ANIRA_ERROR_INTERNAL;
    std::thread m_thread;
};

}  // namespace

// The acceptance of #359: a removal with a backlog of 50 jobs of the variant returns after the one
// inference of it that runs, the 50 ended CANCELLED with ANIRA_ERROR_NOT_FOUND while it waits for
// that one, without their on_end; the other variant's jobs queued among them keep their order and
// run; a later job of the variant is refused at submit (ANIRA_ERROR_NOT_FOUND, no ticket).
TEST(AbiJobVariantChange, ARemovalWithABacklogOfFiftyReturnsAfterOneInference) {
    constexpr int k_backlog = 50;
    constexpr int k_others = 5;
    // Ahead of the handler: a job's on_end may run after a wait saw its end, until the
    // handler's destroy returns (anira_job_options_set_on_end), #340.
    Wakes wakes;
    Rig rig(/*parallel=*/1, /*max_tickets=*/64);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, &wakes);
    const Options selected(std::nullopt, &wakes);

    // One job of variant 1 runs, held at the gate; the backlog queues behind it, with a job of
    // variant 0 after every tenth.
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Job running;
    ASSERT_EQ(submit(rig.h(), running, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    std::vector<std::unique_ptr<Job>> backlog;
    std::vector<std::unique_ptr<Job>> others;
    std::vector<anira_ticket> expected_ends;
    for (int i = 0; i < k_backlog; ++i) {
        backlog.push_back(std::make_unique<Job>());
        ASSERT_EQ(submit(rig.h(), *backlog.back(), removed_variant), ANIRA_OK);
        expected_ends.push_back(backlog.back()->m_ticket);
        if (i % 10 == 9) {
            others.push_back(std::make_unique<Job>());
            ASSERT_EQ(submit(rig.h(), *others.back(), selected), ANIRA_OK);
        }
    }
    expected_ends.push_back(running.m_ticket);
    for (const std::unique_ptr<Job>& other : others) { expected_ends.push_back(other->m_ticket); }

    std::atomic<bool> returned{false};
    anira_status removal = ANIRA_ERROR_INTERNAL;
    std::thread remover([&] {
        anira_error err = ANIRA_ERROR_INIT;
        removal = anira_handler_remove_variant(rig.h(), 1, &err);
        returned.store(true);
    });
    // The backlog ends while the removal waits for the running inference.
    EXPECT_TRUE(eventually([&] {
        return std::ranges::all_of(backlog, [&](const std::unique_ptr<Job>& job) {
            return anira_handler_ticket_status(rig.h(), job->m_ticket) != ANIRA_TICKET_PENDING;
        });
    })) << "the removal did not end the backlog";
    EXPECT_FALSE(returned.load()) << "the removal returned before the running inference ended";
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), running.m_ticket), ANIRA_TICKET_PENDING);
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    EXPECT_EQ(removal, ANIRA_OK);

    EXPECT_EQ(wait_ended(rig.h(), running.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(running.factor(), static_cast<float>(k_removed_factor)) << "it ran to its end";
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 1) << "one inference of the variant";
    for (const std::unique_ptr<Job>& job : backlog) {
        EXPECT_EQ(anira_handler_ticket_status(rig.h(), job->m_ticket), ANIRA_TICKET_CANCELLED);
        const anira_error error = error_of(rig.h(), job->m_ticket);
        EXPECT_EQ(error.status, ANIRA_ERROR_NOT_FOUND);
        EXPECT_NE(std::string(error.message).find("was removed"), std::string::npos)
            << error.message;
        EXPECT_EQ(job->factor(), -1.0F) << "a cancelled job writes nothing";
        EXPECT_EQ(wakes.m_of_slot.at(job->m_ticket & 0xffffU).load(), 0)
            << "a job the removal cancels is not woken";
    }
    for (const std::unique_ptr<Job>& other : others) {
        EXPECT_EQ(wait_ended(rig.h(), other->m_ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(other->factor(), 2.0F);
    }
    EXPECT_TRUE(eventually([&] { return wakes.m_calls.load() == 1 + k_others; }))
        << "the running job and the other variant's are woken";
    EXPECT_EQ(wakes.m_of_slot.at(running.m_ticket & 0xffffU).load(), 1);

    // The ends: the backlog in submit order, while the removal waited, then the running job, then
    // the other variant's jobs in submit order.
    std::vector<anira_ticket> ended(expected_ends.size() + 1);
    auto count = static_cast<uint32_t>(ended.size());
    ASSERT_EQ(anira_handler_ended(rig.h(), ended.data(), &count), ANIRA_OK);
    ended.resize(count);
    EXPECT_EQ(ended, expected_ends);

    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.cancelled, static_cast<uint32_t>(k_backlog));
    EXPECT_EQ(counts.done, static_cast<uint32_t>(1 + k_others));
    EXPECT_EQ(counts.pending, 0U);

    Job later;
    EXPECT_EQ(submit(rig.h(), later, removed_variant), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(later.m_ticket, ANIRA_TICKET_INVALID);
    Job plain;
    ASSERT_EQ(submit(rig.h(), plain, selected), ANIRA_OK);
    EXPECT_EQ(wait_ended(rig.h(), plain.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(plain.factor(), 2.0F);
    for (const anira_ticket ticket : ended) {
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
    }
    EXPECT_EQ(anira_handler_ticket_close(rig.h(), plain.m_ticket), ANIRA_OK);
}

// A removal of the variant of a Streamed job a thread partly ran (#346 beside #359): the job's
// windows no thread took are cut at once and its reference, which stays at the run list's head
// while it is partly taken, leaves, while its window in flight runs on; the job ends CANCELLED
// with ANIRA_ERROR_NOT_FOUND behind that window, woken on its inference thread before the removal
// returns, the window before the cut written and none after. A queued job of the variant ends at
// once, without a wake; the other variant's job behind them runs. The removal waits for the one
// window alone.
TEST(AbiJobVariantChange, ARemovalCutsAStreamedJobBehindItsWindowInFlight) {
    // Ahead of the handler: a job's on_end may run after a wait saw its end, until the
    // handler's destroy returns (anira_job_options_set_on_end), #340.
    Wakes wakes;
    Rig rig(/*parallel=*/1, /*max_tickets=*/8, ANIRA_SCHEDULING_REALTIME, k_hop);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, &wakes);
    const Options selected(std::nullopt, &wakes);

    // The Streamed job of the variant: its first window runs, held at the gate (parallel 1, so its
    // other windows wait at the head); a job of one window of the variant and one of the other
    // variant queue behind it.
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Stretch streamed;
    ASSERT_EQ(submit_stretch(rig.h(), streamed, k_samples, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    EXPECT_EQ(info_of(rig.h(), streamed.m_ticket).chunks, k_windows);
    Stretch queued;
    ASSERT_EQ(submit_stretch(rig.h(), queued, k_hop, removed_variant), ANIRA_OK);
    Stretch other;
    ASSERT_EQ(submit_stretch(rig.h(), other, k_hop, selected), ANIRA_OK);

    Remover remover(rig.h());
    // The queued job ends while the removal waits for the window in flight.
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), queued.m_ticket) != ANIRA_TICKET_PENDING;
    })) << "the removal did not end the queued job";
    EXPECT_FALSE(remover.returned()) << "the removal returned before the window in flight ended";
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), streamed.m_ticket), ANIRA_TICKET_PENDING)
        << "a job with a window in flight ends behind it";
    rig.m_engine.m_gate_open.store(true);
    EXPECT_EQ(remover.join(), ANIRA_OK);

    // Woken behind its window, before the removal returned.
    EXPECT_EQ(wakes.m_of_slot.at(streamed.m_ticket & 0xffffU).load(), 1)
        << "the job of the window in flight is woken before the removal returns";
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), streamed.m_ticket), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(rig.h(), streamed.m_ticket);
    EXPECT_EQ(error.status, ANIRA_ERROR_NOT_FOUND);
    EXPECT_NE(std::string(error.message).find("was removed"), std::string::npos) << error.message;
    const anira_ticket_info info = info_of(rig.h(), streamed.m_ticket);
    EXPECT_EQ(info.chunks, k_windows);
    EXPECT_EQ(info.chunks_done, 1U) << "the window in flight, and none after the cut";
    EXPECT_EQ(info.chunks_in_order, 1U);
    for (int64_t i = 0; i < k_samples; ++i) {
        EXPECT_EQ(streamed.m_out.at(static_cast<size_t>(i)),
                  i < k_hop ? static_cast<float>(k_removed_factor) : -1.0F)
            << "sample " << i << ": the window before the cut written, none after";
    }
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 1) << "one inference of the variant";

    EXPECT_EQ(anira_handler_ticket_status(rig.h(), queued.m_ticket), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(error_of(rig.h(), queued.m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(wakes.m_of_slot.at(queued.m_ticket & 0xffffU).load(), 0)
        << "a queued job the removal cancels is not woken";
    EXPECT_EQ(queued.m_out.at(0), -1.0F);

    EXPECT_EQ(wait_ended(rig.h(), other.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(other.m_out.at(0), 2.0F) << "the other variant's job runs";
    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.cancelled, 2U);
    EXPECT_EQ(counts.done, 1U);
    EXPECT_EQ(counts.pending, 0U);
    for (const anira_ticket ticket : {streamed.m_ticket, queued.m_ticket, other.m_ticket}) {
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
    }
}

// A removal of the variant of continued jobs (#351 beside #359): their windows' output is a loss of
// the stream, which goes on, their input in its ring. A continued job of the variant with a window
// in flight is cut behind it, a queued one ends at once; the stream's next job, on another
// variant, reports the break once (anira_ticket_info.discontinuity, its sequence past the removed
// jobs' windows), and the job behind it reports none.
TEST(AbiJobVariantChange, ARemovalOfContinuedJobsIsALossTheNextJobReports) {
    Rig rig(/*parallel=*/1, /*max_tickets=*/8, ANIRA_SCHEDULING_REALTIME, k_hop);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, nullptr, /*continued=*/true);
    const Options selected(std::nullopt, nullptr, /*continued=*/true);

    // The stream's first job, of the variant, three windows, its first held at the gate; one of
    // one window behind it.
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Stretch cut;
    ASSERT_EQ(submit_stretch(rig.h(), cut, k_hop * 3, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    Stretch queued;
    ASSERT_EQ(submit_stretch(rig.h(), queued, k_hop, removed_variant), ANIRA_OK);

    Remover remover(rig.h());
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), queued.m_ticket) != ANIRA_TICKET_PENDING;
    })) << "the removal did not end the queued job";
    rig.m_engine.m_gate_open.store(true);
    EXPECT_EQ(remover.join(), ANIRA_OK);
    for (const Stretch* removed : {&cut, &queued}) {
        EXPECT_EQ(wait_ended(rig.h(), removed->m_ticket), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(error_of(rig.h(), removed->m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    }
    EXPECT_EQ(info_of(rig.h(), cut.m_ticket).chunks_done, 1U);

    // The stream goes on, on variant 0: its next job reports the break, the one behind it none.
    Stretch next;
    ASSERT_EQ(submit_stretch(rig.h(), next, k_hop, selected), ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.h(), next.m_ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info reported = info_of(rig.h(), next.m_ticket);
    EXPECT_EQ(reported.discontinuity, 1U);
    EXPECT_EQ(reported.sequence, 4U) << "behind the removed jobs' four windows";
    EXPECT_EQ(next.m_out.at(0), 2.0F);
    Stretch behind;
    ASSERT_EQ(submit_stretch(rig.h(), behind, k_hop, selected), ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.h(), behind.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(info_of(rig.h(), behind.m_ticket).discontinuity, 0U) << "one report per loss";
    EXPECT_EQ(info_of(rig.h(), behind.m_ticket).sequence, 5U);
    for (const Stretch* job : {&cut, &queued, &next, &behind}) {
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), job->m_ticket), ANIRA_OK);
    }
}

// The review of #349's lane-end merge (S1): in a session whose windows run in parallel a job ahead
// of the job that reported a break may end behind the report, and its loss is part of that break.
// Here the removal cuts a continued job with two windows in flight and ends the two queued behind
// it at once; one window passes, the stream's next job (variant 0) runs on the thread it freed and
// reports the break; the cut job ends behind its last window, and its loss, ahead of the report,
// is no second break for the job behind.
TEST(AbiJobVariantChange, ALossAheadOfAReportOfItsStreamIsNotReportedAgain) {
    Rig rig(/*parallel=*/2, /*max_tickets=*/8, ANIRA_SCHEDULING_REALTIME, k_hop);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, nullptr, /*continued=*/true);
    const Options selected(std::nullopt, nullptr, /*continued=*/true);

    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Stretch cut;
    ASSERT_EQ(submit_stretch(rig.h(), cut, k_hop * 3, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 2; }))
        << "two windows of the job in flight";
    Stretch first;
    Stretch second;
    ASSERT_EQ(submit_stretch(rig.h(), first, k_hop, removed_variant), ANIRA_OK);
    ASSERT_EQ(submit_stretch(rig.h(), second, k_hop, removed_variant), ANIRA_OK);

    Remover remover(rig.h());
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), first.m_ticket) != ANIRA_TICKET_PENDING &&
               anira_handler_ticket_status(rig.h(), second.m_ticket) != ANIRA_TICKET_PENDING;
    })) << "the removal did not end the queued jobs";
    // One window of the cut job passes; the stream's next job runs on the thread it freed.
    rig.m_engine.m_gate_passes.store(1);
    Stretch next;
    ASSERT_EQ(submit_stretch(rig.h(), next, k_hop, selected), ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.h(), next.m_ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info reported = info_of(rig.h(), next.m_ticket);
    EXPECT_EQ(reported.discontinuity, 1U);
    EXPECT_EQ(reported.sequence, 5U);
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), cut.m_ticket), ANIRA_TICKET_PENDING)
        << "the cut job still has a window in flight";

    // Its last window ends it behind the report: its loss lies ahead of the reporter.
    rig.m_engine.m_gate_open.store(true);
    EXPECT_EQ(remover.join(), ANIRA_OK);
    EXPECT_EQ(wait_ended(rig.h(), cut.m_ticket), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(info_of(rig.h(), cut.m_ticket).chunks_done, 2U);
    Stretch behind;
    ASSERT_EQ(submit_stretch(rig.h(), behind, k_hop, selected), ANIRA_OK);
    ASSERT_EQ(wait_ended(rig.h(), behind.m_ticket), ANIRA_TICKET_DONE);
    const anira_ticket_info after = info_of(rig.h(), behind.m_ticket);
    EXPECT_EQ(after.discontinuity, 0U) << "the late loss is part of the break reported";
    EXPECT_EQ(after.sequence, 6U);
    for (const Stretch* job : {&cut, &first, &second, &next, &behind}) {
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), job->m_ticket), ANIRA_OK);
    }
}

// The host's cancel of a Streamed job in flight ahead of a removal of its variant stands, as a
// job's first cause stands everywhere: the removal cuts the job's windows left all the same and
// waits for its window in flight, behind which the job ends CANCELLED with the host's ANIRA_OK
// ("cancelled"), not the removal's NOT_FOUND, woken there, its first window written and none after.
TEST(AbiJobVariantChange, ARemovalKeepsTheHostsCancelOfAStreamedJobInFlight) {
    // Ahead of the handler: a job's on_end may run after a wait saw its end, until the
    // handler's destroy returns (anira_job_options_set_on_end), #340.
    Wakes wakes;
    Rig rig(/*parallel=*/1, /*max_tickets=*/8, ANIRA_SCHEDULING_REALTIME, k_hop);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, &wakes);
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Stretch streamed;
    ASSERT_EQ(submit_stretch(rig.h(), streamed, k_samples, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    ASSERT_EQ(anira_handler_ticket_cancel(rig.h(), streamed.m_ticket), ANIRA_OK);
    // A job of the variant behind it: the withdrawal reaches it after the Streamed job (ring
    // order), so its end says the removal cut the Streamed job before the gate opens.
    Stretch queued;
    ASSERT_EQ(submit_stretch(rig.h(), queued, k_hop, removed_variant), ANIRA_OK);

    Remover remover(rig.h());
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), queued.m_ticket) != ANIRA_TICKET_PENDING;
    })) << "the removal did not reach the jobs of the variant";
    EXPECT_FALSE(remover.returned());
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), streamed.m_ticket), ANIRA_TICKET_PENDING);
    rig.m_engine.m_gate_open.store(true);
    EXPECT_EQ(remover.join(), ANIRA_OK);

    EXPECT_EQ(wakes.m_of_slot.at(streamed.m_ticket & 0xffffU).load(), 1)
        << "woken behind its window in flight, before the removal returned";
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), streamed.m_ticket), ANIRA_TICKET_CANCELLED);
    const anira_error error = error_of(rig.h(), streamed.m_ticket);
    EXPECT_EQ(error.status, ANIRA_OK) << "the host's cancel came first";
    EXPECT_NE(std::string(error.message).find("cancelled"), std::string::npos) << error.message;
    EXPECT_EQ(std::string(error.message).find("was removed"), std::string::npos) << error.message;
    EXPECT_EQ(info_of(rig.h(), streamed.m_ticket).chunks_done, 1U);
    EXPECT_EQ(streamed.m_out.at(0), static_cast<float>(k_removed_factor));
    EXPECT_EQ(streamed.m_out.at(k_hop), -1.0F) << "no window after the cut";
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 1);
    EXPECT_EQ(error_of(rig.h(), queued.m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    for (const anira_ticket ticket : {streamed.m_ticket, queued.m_ticket}) {
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), ticket), ANIRA_OK);
    }
}

// The other variant's jobs run while the removal waits (parallel 2): two jobs of the variant held
// in the engine, its backlog and five jobs of the other variant queued behind them. The backlog
// ends at once; one held job is let through, and the other variant's jobs run to their end on its
// chunk while the removal still waits for the second; it returns once that one ends.
TEST(AbiJobVariantChange, OtherVariantsJobsRunWhileTheRemovalWaits) {
    constexpr int k_backlog = 20;
    constexpr int k_others = 5;
    Rig rig(/*parallel=*/2, /*max_tickets=*/64);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U);
    const Options selected;
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    std::array<Job, 2> held{};
    for (Job& job : held) { ASSERT_EQ(submit(rig.h(), job, removed_variant), ANIRA_OK); }
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 2; }));
    std::vector<std::unique_ptr<Job>> backlog;
    for (int i = 0; i < k_backlog; ++i) {
        backlog.push_back(std::make_unique<Job>());
        ASSERT_EQ(submit(rig.h(), *backlog.back(), removed_variant), ANIRA_OK);
    }
    std::vector<std::unique_ptr<Job>> others;
    for (int i = 0; i < k_others; ++i) {
        others.push_back(std::make_unique<Job>());
        ASSERT_EQ(submit(rig.h(), *others.back(), selected), ANIRA_OK);
    }

    std::atomic<bool> returned{false};
    anira_status removal = ANIRA_ERROR_INTERNAL;
    std::thread remover([&] {
        removal = anira_handler_remove_variant(rig.h(), 1, nullptr);
        returned.store(true);
    });
    EXPECT_TRUE(eventually([&] {
        return std::ranges::all_of(backlog, [&](const std::unique_ptr<Job>& job) {
            return anira_handler_ticket_status(rig.h(), job->m_ticket) == ANIRA_TICKET_CANCELLED;
        });
    })) << "the removal did not end the backlog";
    // One held job through: its chunk runs the other variant's jobs.
    rig.m_engine.m_gate_passes.store(1);
    EXPECT_TRUE(eventually([&] {
        return std::ranges::all_of(others, [&](const std::unique_ptr<Job>& job) {
            return anira_handler_ticket_status(rig.h(), job->m_ticket) == ANIRA_TICKET_DONE;
        });
    })) << "the other variant's jobs did not run while the removal waited";
    EXPECT_FALSE(returned.load()) << "the removal returned before the second held job ended";
    for (const std::unique_ptr<Job>& job : others) { EXPECT_EQ(job->factor(), 2.0F); }
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    EXPECT_EQ(removal, ANIRA_OK);
    for (const Job& job : held) {
        EXPECT_EQ(wait_ended(rig.h(), job.m_ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(job.factor(), static_cast<float>(k_removed_factor));
    }
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 2) << "the two held inferences alone";
}

// A removal keeps a queued job's first cause, as a job's end keeps it everywhere: a job of the
// variant the host had cancelled while it was queued ends CANCELLED with the host's ANIRA_OK
// ("cancelled"), one whose options carry an extension nothing consumes FAILED with
// ANIRA_ERROR_EXTENSION_UNCONSUMED, as its start would have ended each; a job the removal is the
// first to end ends CANCELLED with ANIRA_ERROR_NOT_FOUND. None of them runs or is woken.
TEST(AbiJobVariantChange, ARemovalKeepsAQueuedJobsFirstCause) {
    // Ahead of the handler: a job's on_end may run after a wait saw its end, until the
    // handler's destroy returns (anira_job_options_set_on_end), #340.
    Wakes wakes;
    Rig rig(/*parallel=*/1, /*max_tickets=*/16);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U, &wakes);
    // The variant's options with an extension nothing consumes beside the variant's choice.
    anira_job_options* unconsumed = nullptr;
    ASSERT_EQ(anira_job_options_create(&unconsumed, nullptr), ANIRA_OK);
    anira_ext_job_variant choice = ANIRA_EXT_JOB_VARIANT_INIT;
    choice.variant = 1;
    anira_ext_entry entry = ANIRA_EXT_ENTRY_INIT;
    entry.name = "forward";
    ASSERT_EQ(anira_job_options_set_ext(unconsumed, &choice.header), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_ext(unconsumed, &entry.header), ANIRA_OK);
    ASSERT_EQ(anira_job_options_set_on_end(unconsumed, count_wake, &wakes), ANIRA_OK);

    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Job running;
    ASSERT_EQ(submit(rig.h(), running, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    Job cancelled;
    ASSERT_EQ(submit(rig.h(), cancelled, removed_variant), ANIRA_OK);
    ASSERT_EQ(anira_handler_ticket_cancel(rig.h(), cancelled.m_ticket), ANIRA_OK);
    Job failed;
    failed.m_in.fill(1.0F);
    failed.m_out.fill(-1.0F);
    const anira_tensor input = row(failed.m_in.data(), k_n);
    const anira_tensor output = row(failed.m_out.data(), k_n);
    ASSERT_EQ(anira_handler_submit(rig.h(),
                                   &input,
                                   1,
                                   &output,
                                   1,
                                   unconsumed,
                                   -1.0,
                                   nullptr,
                                   &failed.m_ticket),
              ANIRA_OK);
    Job removed;
    ASSERT_EQ(submit(rig.h(), removed, removed_variant), ANIRA_OK);

    std::thread remover(
        [&] { EXPECT_EQ(anira_handler_remove_variant(rig.h(), 1, nullptr), ANIRA_OK); });
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), removed.m_ticket) != ANIRA_TICKET_PENDING;
    })) << "the removal did not end the queued jobs";
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    EXPECT_EQ(wait_ended(rig.h(), running.m_ticket), ANIRA_TICKET_DONE);

    EXPECT_EQ(anira_handler_ticket_status(rig.h(), cancelled.m_ticket), ANIRA_TICKET_CANCELLED);
    const anira_error cancel = error_of(rig.h(), cancelled.m_ticket);
    EXPECT_EQ(cancel.status, ANIRA_OK) << "the host's cancel came first";
    EXPECT_STREQ(cancel.message, "cancelled");
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), failed.m_ticket), ANIRA_TICKET_FAILED);
    EXPECT_EQ(error_of(rig.h(), failed.m_ticket).status, ANIRA_ERROR_EXTENSION_UNCONSUMED)
        << "the submit's failure came first";
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), removed.m_ticket), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(error_of(rig.h(), removed.m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    for (const Job* job : {&cancelled, &failed, &removed}) {
        EXPECT_EQ(job->factor(), -1.0F) << "no inference";
        EXPECT_EQ(wakes.m_of_slot.at(job->m_ticket & 0xffffU).load(), 0) << "no wake";
    }
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 1);
    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.cancelled, 2U);
    EXPECT_EQ(counts.failed, 1U);
    anira_job_options_destroy(unconsumed);
}

// A NORMAL handler's removal (its jobs on the NORMAL run list, in its fair share) alike: the
// backlog ends while the removal waits for the one running inference, and the other variant's job
// runs behind it.
TEST(AbiJobVariantChange, ANormalHandlersRemovalEndsItsBacklogAndWaitsForOneInference) {
    constexpr int k_backlog = 10;
    Rig rig(/*parallel=*/1, /*max_tickets=*/16, ANIRA_SCHEDULING_NORMAL);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U);
    const Options selected;
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(k_removed_factor);
    Job running;
    ASSERT_EQ(submit(rig.h(), running, removed_variant), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    std::vector<std::unique_ptr<Job>> backlog;
    for (int i = 0; i < k_backlog; ++i) {
        backlog.push_back(std::make_unique<Job>());
        ASSERT_EQ(submit(rig.h(), *backlog.back(), removed_variant), ANIRA_OK);
    }
    Job other;
    ASSERT_EQ(submit(rig.h(), other, selected), ANIRA_OK);
    std::atomic<bool> returned{false};
    std::thread remover([&] {
        EXPECT_EQ(anira_handler_remove_variant(rig.h(), 1, nullptr), ANIRA_OK);
        returned.store(true);
    });
    EXPECT_TRUE(eventually([&] {
        return std::ranges::all_of(backlog, [&](const std::unique_ptr<Job>& job) {
            return anira_handler_ticket_status(rig.h(), job->m_ticket) == ANIRA_TICKET_CANCELLED;
        });
    })) << "the removal did not end the backlog";
    EXPECT_FALSE(returned.load()) << "the removal returned before the running inference ended";
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    EXPECT_EQ(wait_ended(rig.h(), running.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(wait_ended(rig.h(), other.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(other.factor(), 2.0F);
    EXPECT_EQ(rig.m_engine.calls_of(k_removed_factor), 1);
    for (const std::unique_ptr<Job>& job : backlog) {
        EXPECT_EQ(error_of(rig.h(), job->m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    }
}

// A removal refuses the selected plan's variant on an Async handler as on a Hard one, and its own
// last variant; a removal with no job of the variant in flight leaves the other jobs as they were.
TEST(AbiJobVariantChange, ARemovalRefusesTheSelectedVariantAndTheLastOne) {
    const Rig rig(/*parallel=*/2, /*max_tickets=*/8);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_remove_variant(rig.h(), 0, &err), ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(std::string(err.message).find("selected plan"), std::string::npos) << err.message;
    const Options selected;
    Job before;
    ASSERT_EQ(submit(rig.h(), before, selected), ANIRA_OK);
    EXPECT_EQ(anira_handler_remove_variant(rig.h(), 1, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(wait_ended(rig.h(), before.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(before.factor(), 2.0F);
    EXPECT_EQ(anira_handler_remove_variant(rig.h(), 0, &err), ANIRA_ERROR_INVALID_STATE)
        << "the last variant";
    EXPECT_EQ(anira_handler_remove_variant(rig.h(), 1, &err), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(anira_handler_ticket_close(rig.h(), before.m_ticket), ANIRA_OK);
}

// Submitting threads keep submitting jobs of both variants while the variant is removed: every
// job of the removed variant either ran (DONE, its gain) or ended CANCELLED with
// ANIRA_ERROR_NOT_FOUND, or its submit was refused with ANIRA_ERROR_NOT_FOUND, never once the
// removal returned; every job of the other variant ran; nothing is left pending. A submit stamps,
// publishes and pushes its job inside its lease on the plan table, so the removal, which waits for
// the leases, finds every job of the variant on the run list (ThreadSanitizer's case).
TEST(AbiJobVariantChange, SubmittersBesideARemovalLeaveNoJobBehind) {
    constexpr int k_submitters = 3;
    constexpr size_t k_in_flight = 12;
    Rig rig(/*parallel=*/2, /*max_tickets=*/64);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const Options removed_variant(1U);
    const Options selected;
    std::atomic<bool> removed{false};
    std::atomic<bool> stop{false};
    std::atomic<int> taken_after{0};
    std::atomic<int> wrong{0};
    std::atomic<int> ran_removed{0};
    std::atomic<int> cancelled_removed{0};
    std::atomic<int> ran_selected{0};
    std::atomic<int> submitted{0};
    const auto reap = [&](Job& job, bool of_removed) {
        const anira_ticket_status status = wait_ended(rig.h(), job.m_ticket);
        if (status == ANIRA_TICKET_DONE) {
            const float expected = of_removed ? static_cast<float>(k_removed_factor) : 2.0F;
            if (job.factor() != expected) { wrong.fetch_add(1); }
            (of_removed ? ran_removed : ran_selected).fetch_add(1);
        } else if (status == ANIRA_TICKET_CANCELLED && of_removed &&
                   error_of(rig.h(), job.m_ticket).status == ANIRA_ERROR_NOT_FOUND) {
            cancelled_removed.fetch_add(1);
        } else {
            wrong.fetch_add(1);
        }
        EXPECT_EQ(anira_handler_ticket_close(rig.h(), job.m_ticket), ANIRA_OK);
    };
    std::vector<std::thread> submitters;
    submitters.reserve(k_submitters);
    for (int submitter = 0; submitter < k_submitters; ++submitter) {
        submitters.emplace_back([&, submitter] {
            struct InFlight {
                std::unique_ptr<Job> m_job;
                bool m_of_removed = false;
            };
            std::vector<InFlight> in_flight;
            uint32_t n = 0;
            while (!stop.load()) {
                if (in_flight.size() == k_in_flight) {
                    reap(*in_flight.front().m_job, in_flight.front().m_of_removed);
                    in_flight.erase(in_flight.begin());
                }
                const bool of_removed = (n++ + static_cast<uint32_t>(submitter)) % 2 == 0;
                auto job = std::make_unique<Job>();
                const bool removed_before = removed.load();
                const anira_status status =
                    submit(rig.h(), *job, of_removed ? removed_variant : selected);
                if (status == ANIRA_ERROR_CAPACITY) { continue; }
                if (status == ANIRA_ERROR_NOT_FOUND && of_removed) { continue; }
                if (status != ANIRA_OK) {
                    wrong.fetch_add(1);
                    continue;
                }
                if (of_removed && removed_before) { taken_after.fetch_add(1); }
                submitted.fetch_add(1);
                in_flight.push_back({std::move(job), of_removed});
            }
            for (InFlight& job : in_flight) { reap(*job.m_job, job.m_of_removed); }
        });
    }
    ASSERT_TRUE(eventually([&] { return submitted.load() >= 200; }));
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_remove_variant(rig.h(), 1, &err), ANIRA_OK) << err.message;
    removed.store(true);
    const int at_removal = submitted.load();
    EXPECT_TRUE(eventually([&] { return submitted.load() >= at_removal + 200; }));
    stop.store(true);
    for (std::thread& submitter : submitters) { submitter.join(); }
    EXPECT_EQ(wrong.load(), 0);
    EXPECT_EQ(taken_after.load(), 0) << "a job of the variant was taken after its removal";
    EXPECT_EQ(ran_removed.load() + cancelled_removed.load() + ran_selected.load(),
              submitted.load());
    EXPECT_GT(ran_selected.load(), 0);
    const anira_job_counts counts = counts_of(rig.h());
    EXPECT_EQ(counts.pending, 0U);
    EXPECT_EQ(counts.open, 0U);
    RecordProperty("ran_removed", ran_removed.load());
    RecordProperty("cancelled_removed", cancelled_removed.load());
}

// ============================================================================================
// Adding
// ============================================================================================

// A variant added beside a running job and a backlog: the call returns while the job still runs
// (nothing of the playing session is waited for), the new plan's row is READY on worker execution
// with the handler's parallel and no measurement, a registered engine's prepare sees
// ANIRA_PREPARE_LIVE, and a job that chooses the new variant runs on it behind the backlog, which
// runs as before. The selection does not move. The added variant is removed again with a job of it
// queued, which ends CANCELLED with ANIRA_ERROR_NOT_FOUND.
TEST(AbiJobVariantChange, AVariantAddedBesideJobsInFlightRunsTheJobsThatChooseIt) {
    constexpr int k_backlog = 5;
    Rig rig(/*parallel=*/1, /*max_tickets=*/16);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const int prepares = rig.m_engine.m_prepares.load();
    EXPECT_EQ(rig.m_engine.m_live_prepares.load(), 0);
    const Options selected;
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(2);
    Job running;
    ASSERT_EQ(submit(rig.h(), running, selected), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    std::vector<std::unique_ptr<Job>> backlog;
    for (int i = 0; i < k_backlog; ++i) {
        backlog.push_back(std::make_unique<Job>());
        ASSERT_EQ(submit(rig.h(), *backlog.back(), selected), ANIRA_OK);
    }

    const anira::ModelConfig added = factor_model("5");
    uint32_t variant = 0;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(rig.h(), added.native(), &variant, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(variant, 2U);
    EXPECT_EQ(anira_handler_ticket_status(rig.h(), running.m_ticket), ANIRA_TICKET_PENDING)
        << "the add waited for nothing of the playing session";
    EXPECT_EQ(rig.m_engine.m_prepares.load(), prepares + 1);
    EXPECT_EQ(rig.m_engine.m_live_prepares.load(), 1);
    EXPECT_EQ(anira_handler_get_plan(rig.h()), 0U) << "the selection does not move";
    const anira_plan_report* report = anira_handler_plan_report(rig.h());
    uint32_t count = anira_plan_report_num_plans(report);
    ASSERT_EQ(count, 3U);
    std::vector<anira_plan_info> rows(count);
    ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    const anira_plan_info& row = rows[2];
    EXPECT_EQ(row.variant, 2U);
    EXPECT_EQ(row.state, static_cast<uint32_t>(ANIRA_PLAN_READY));
    EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_WORKER));
    EXPECT_EQ(row.rt_parallel, 1U);
    EXPECT_EQ(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
    EXPECT_EQ(row.pickup_margin_ms, rows[0].pickup_margin_ms);

    const Options chosen(2U);
    Job on_added;
    ASSERT_EQ(submit(rig.h(), on_added, chosen), ANIRA_OK);
    Job removed_later;
    ASSERT_EQ(submit(rig.h(), removed_later, chosen), ANIRA_OK);
    rig.m_engine.m_gate_open.store(true);
    EXPECT_EQ(wait_ended(rig.h(), running.m_ticket), ANIRA_TICKET_DONE);
    for (const std::unique_ptr<Job>& job : backlog) {
        EXPECT_EQ(wait_ended(rig.h(), job->m_ticket), ANIRA_TICKET_DONE);
        EXPECT_EQ(job->factor(), 2.0F);
    }
    EXPECT_EQ(wait_ended(rig.h(), on_added.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(on_added.factor(), 5.0F) << "the job ran on the added variant";
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    ASSERT_EQ(anira_handler_ticket_info(rig.h(), on_added.m_ticket, &info), ANIRA_OK);
    EXPECT_EQ(info.plan, 2U);
    EXPECT_EQ(wait_ended(rig.h(), removed_later.m_ticket), ANIRA_TICKET_DONE);

    // Removed again with a job of it held at the gate and one queued behind it.
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_at_gate.store(0);
    rig.m_engine.m_gated_factor.store(5);
    Job held;
    ASSERT_EQ(submit(rig.h(), held, chosen), ANIRA_OK);
    ASSERT_TRUE(eventually([&] { return rig.m_engine.m_at_gate.load() == 1; }));
    Job queued;
    ASSERT_EQ(submit(rig.h(), queued, chosen), ANIRA_OK);
    std::thread remover([&] {
        anira_error removal = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_remove_variant(rig.h(), variant, &removal), ANIRA_OK)
            << removal.message;
    });
    EXPECT_TRUE(eventually([&] {
        return anira_handler_ticket_status(rig.h(), queued.m_ticket) == ANIRA_TICKET_CANCELLED;
    }));
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    EXPECT_EQ(wait_ended(rig.h(), held.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(error_of(rig.h(), queued.m_ticket).status, ANIRA_ERROR_NOT_FOUND);
    Job refused;
    EXPECT_EQ(submit(rig.h(), refused, chosen), ANIRA_ERROR_NOT_FOUND);
}

// An add that is refused (a model of another form) leaves the handler as it was: the plans, the
// report and the jobs in flight, which run on.
TEST(AbiJobVariantChange, ARefusedAddLeavesTheHandlerAndItsJobsAsTheyWere) {
    const Rig rig(/*parallel=*/1, /*max_tickets=*/8);
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
    const anira_plan_report* before = anira_handler_plan_report(rig.h());
    const Options selected;
    Job job;
    ASSERT_EQ(submit(rig.h(), job, selected), ANIRA_OK);
    anira::ModelConfig other;
    other.add_model_path(k_engine, "7");
    other.input(anira_test::job_factors::buffer_tensor("in", true));
    other.output(anira_test::job_factors::buffer_tensor("out", false));
    other.output(anira_test::job_factors::buffer_tensor("extra", false));
    uint32_t variant = 99;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_add_variant(rig.h(), other.native(), &variant, &err),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(variant, 99U) << "not written on a failure";
    EXPECT_EQ(anira_handler_plan_report(rig.h()), before);
    EXPECT_EQ(anira_plan_report_num_plans(before), 2U);
    EXPECT_EQ(wait_ended(rig.h(), job.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(job.factor(), 2.0F);

    // A plan that binds on a coarser boundary than the handler's chunks start on. Every engine
    // binds on the default one, so the test lowers what the session says its chunks were built
    // with (white-box, as the Hard add's test does): the model loads, the add is refused naming
    // the plan by its dense index, nothing is published.
    anira::SessionElement& session = rig.h()->m_jobs->session();
    const size_t alignment = session.m_chunk_alignment;
    ASSERT_GE(alignment, 64U);
    session.m_chunk_alignment = 32;
    const anira::ModelConfig coarse = factor_model("6");
    EXPECT_EQ(anira_handler_add_variant(rig.h(), coarse.native(), &variant, &err),
              ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string(err.message).find("32-byte one"), std::string::npos) << err.message;
    session.m_chunk_alignment = alignment;
    EXPECT_EQ(anira_handler_plan_report(rig.h()), before);

    const anira::ModelConfig next = factor_model("5");
    EXPECT_EQ(anira_handler_add_variant(rig.h(), next.native(), &variant, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(variant, 2U) << "the refused variants took no index";
}

// An add's refusal under a flexible Buffer window: a variant whose only plan runs on an engine
// without per-call lengths (ANIRA_ENGINE_FLAG_DYNAMIC_TIME) is refused with
// ANIRA_ERROR_NOT_SUPPORTED, as at prepare, before anything joins the handler; its jobs run on.
TEST(AbiJobVariantChange, AnAddWhoseEngineLacksPerCallLengthsIsRefused) {
    static constexpr const char* k_fixed_engine = "org.example.job_factors_fixed";
    FactorEngine engine;
    FactorEngine fixed;
    const anira_test::Context context(2);
    anira_pipeline* pipeline = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_pipeline_create(&pipeline, &err), ANIRA_OK) << err.message;
    anira_custom_engine* const dynamic_engine = make_factor_engine(engine, k_engine);
    anira_custom_engine* const fixed_engine = make_factor_engine(fixed, k_fixed_engine, {}, 0U);
    anira_test::add_engine(pipeline, dynamic_engine);
    anira_test::add_engine(pipeline, fixed_engine);
    anira_custom_engine_destroy(dynamic_engine);
    anira_custom_engine_destroy(fixed_engine);
    const anira::ModelConfig first = factor_model("2");
    const std::array<const anira_model_config*, 1> variants{first.native()};
    ASSERT_EQ(anira_pipeline_add_inference(pipeline, variants.data(), 1, nullptr, 0, &err),
              ANIRA_OK)
        << err.message;
    anira_handler* handler = nullptr;
    ASSERT_EQ(anira_handler_create(context.m_context, pipeline, &handler, &err), ANIRA_OK)
        << err.message;
    anira::Async async;
    async.parallel = 1;
    async.scheduling = anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50};
    const anira::ContractHandle contract(async);
    ASSERT_EQ(anira_handler_prepare(handler, contract.native(), &err), ANIRA_OK) << err.message;
    const anira_plan_report* before = anira_handler_plan_report(handler);

    anira::ModelConfig on_fixed;
    on_fixed.add_model_path(k_fixed_engine, "5");
    on_fixed.input(anira_test::job_factors::buffer_tensor("in", true));
    on_fixed.output(anira_test::job_factors::buffer_tensor("out", false));
    on_fixed.max_instances(2);
    uint32_t variant = 99;
    EXPECT_EQ(anira_handler_add_variant(handler, on_fixed.native(), &variant, &err),
              ANIRA_ERROR_NOT_SUPPORTED);
    EXPECT_NE(std::string(err.message).find("DYNAMIC_TIME"), std::string::npos) << err.message;
    EXPECT_EQ(variant, 99U);
    EXPECT_EQ(anira_handler_plan_report(handler), before) << "nothing was published";
    EXPECT_EQ(fixed.m_prepares.load(), 0) << "nothing was built";
    const Options selected;
    Job job;
    ASSERT_EQ(submit(handler, job, selected), ANIRA_OK);
    EXPECT_EQ(wait_ended(handler, job.m_ticket), ANIRA_TICKET_DONE);
    EXPECT_EQ(job.factor(), 2.0F);
    EXPECT_EQ(anira_handler_ticket_close(handler, job.m_ticket), ANIRA_OK);
    anira_handler_destroy(handler);
    anira_pipeline_destroy(pipeline);
}
