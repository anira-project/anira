// The C++ Async half (anira.hpp over anira/abi/ticket.h, #344): InferenceHandler::submit and the
// Ticket (its look, its accessors, its close in the destructor, a pending job detached), ended,
// wait_ended and for_each_ended, job_counts, anira's own tensors, the job records the handler
// keeps (the release of a job's tensor once the job ended and its ticket closed; a prepare's and
// a destroy's stale tickets), JobOptions' stream and wake, and a job's own variant or backend
// (ext::JobVariant, ext::JobBackend, #358). The C cases are test_Jobs.cpp's and
// test_JobSelection.cpp's.
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "capi/handles.h"  // IWYU pragma: keep (anira_job_options, read in a test)
#include "handler_support.h"
#include "job_factors.h"

namespace {

using anira::InferenceHandler;
using anira::Ticket;

// ---- the model, the contract, the handler ----------------------------------------------------

/// A Buffer tensor [1, T] of float32 whose Time extent the job sets, within [1, 64].
anira::TensorSpec buffer_tensor(const char* name, bool window = true) {
    anira::TensorSpec spec(name, ANIRA_DTYPE_F32, ANIRA_ROLE_BUFFER);
    spec.axis(0, ANIRA_AXIS_ANY, 1).axis(1, ANIRA_AXIS_TIME, ANIRA_DYNAMIC);
    if (window) { spec.window(1, 64, 0); }
    return spec;
}

/// The custom row with a Buffer input "in" and a Buffer output "out", both [1, T]: the identity
/// over the gate's pass-through.
anira::ModelConfig identity_model() {
    anira::ModelConfig model = anira_test::custom_model(2);
    model.input(buffer_tensor("in"));
    model.output(buffer_tensor("out", /*window=*/false));
    return model;
}

/// An Async contract under REALTIME (priority 50), on the realtime threads.
anira::Async async_contract(uint32_t parallel = 1, uint32_t max_tickets = 8) {
    return anira::Async{.parallel = parallel,
                        .max_tickets = max_tickets,
                        .scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 50}};
}

/// A handler over identity_model() on `engine` (a gate the test opens and closes), prepared under
/// async_contract(): the engine is declared ahead of the handler, so the handler goes first.
struct JobRig {
    explicit JobRig(anira::Context& context, const anira::Async& async = async_contract())
        : m_handler(handler_over(context, m_engine)) {
        static_cast<void>(m_handler.prepare(async));
    }
    ~JobRig() { m_engine.m_open.store(true); }
    JobRig(const JobRig&) = delete;
    JobRig& operator=(const JobRig&) = delete;
    JobRig(JobRig&&) = delete;
    JobRig& operator=(JobRig&&) = delete;

    static InferenceHandler handler_over(anira::Context& context, anira_test::GateEngine& engine) {
        engine.m_flags = ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
        anira::Pipeline pipe;
        anira_test::add_engine(pipe.native(), engine.engine());
        pipe.add_inference(identity_model(),
                           {anira::BackendId{.struct_size = sizeof(anira_backend_id),
                                             .engine = ANIRA_ENGINE_CUSTOM,
                                             .provider = ANIRA_PROVIDER_CPU,
                                             .engine_id = anira_test::k_custom}});
        return {context, pipe};
    }

    anira_test::GateEngine m_engine;
    InferenceHandler m_handler;
};

anira::Context realtime_context() {
    return anira::Context(anira::ContextConfig{}.realtime_threads(2).log_level(ANIRA_LOG_ERROR));
}

/// Floats of one job's tensor, [1, 16], on the plans' alignment (64 bytes).
struct Row {
    alignas(64) std::array<float, 16> m_data{};
    Row() = default;
    explicit Row(float first) { m_data.at(0) = first; }
    anira::Tensor tensor() {
        const std::array<int64_t, 2> shape{1, 16};
        return anira::Tensor::from_host(m_data.data(), ANIRA_DTYPE_F32, shape);
    }
};

/// A tensor over `row` that carries a release: the release counts its calls in `releases`.
anira::Tensor releasing(Row& row, std::atomic<int>& releases) {
    anira::Tensor tensor = row.tensor();
    tensor.manager_ctx = &releases;
    tensor.release = [](anira_tensor* released) {
        static_cast<std::atomic<int>*>(released->manager_ctx)->fetch_add(1);
        released->release = nullptr;
        released->manager_ctx = nullptr;
    };
    return tensor;
}

/// Submits one job over `in` and `out`; the status.
anira_status submit(InferenceHandler& handler,
                    anira::Tensor in,
                    anira::Tensor out,
                    Ticket& ticket,
                    const anira::JobOptionsHandle* options = nullptr,
                    void* user_data = nullptr) {
    const std::array<anira::Tensor, 1> inputs{in};
    const std::array<anira::Tensor, 1> outputs{out};
    return handler.submit(inputs, outputs, ticket, options, -1.0, user_data);
}

/// The number of the handler's open tickets whose jobs have ended (InferenceHandler::ended): the
/// list reads every job's word with acquire, so its outputs are visible behind a count that
/// includes it.
uint32_t ended_count(const InferenceHandler& handler) {
    uint32_t count = 0;
    EXPECT_EQ(handler.ended({}, count), ANIRA_OK);
    return count;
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

}  // namespace

// ============================================================================================
// The Ticket
// ============================================================================================

// A submitted job ends DONE; its Ticket reads the status, the info, the user data and the output's
// extent; the job counts as open while its Ticket lives, and the destructor closes it.
TEST(AbiCxxJobs, ASubmittedJobEndsAndItsTicketClosesInItsDestructor) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    Row in(3.0F);
    Row out;
    int marker = 0;
    {
        Ticket ticket;
        ASSERT_EQ(submit(rig.m_handler, in.tensor(), out.tensor(), ticket, nullptr, &marker),
                  ANIRA_OK);
        EXPECT_NE(ticket.native(), ANIRA_TICKET_INVALID);
        EXPECT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
        EXPECT_EQ(ticket.status(), ANIRA_TICKET_DONE);
        EXPECT_EQ(out.m_data.at(0), 3.0F) << "the identity's output";
        anira_ticket_info info{};
        ASSERT_EQ(ticket.info(info), ANIRA_OK);
        EXPECT_EQ(info.status, static_cast<uint32_t>(ANIRA_TICKET_DONE));
        EXPECT_EQ(info.input_copies, 0U) << "a conforming job binds in place";
        void* user_data = nullptr;
        ASSERT_EQ(ticket.user_data(user_data), ANIRA_OK);
        EXPECT_EQ(user_data, &marker);
        size_t extent = 0;
        ASSERT_EQ(ticket.output_extent(0, extent), ANIRA_OK);
        EXPECT_EQ(extent, 16U);
        anira_error error{};
        ASSERT_EQ(ticket.error(error), ANIRA_OK);
        EXPECT_EQ(error.status, ANIRA_OK);
        EXPECT_EQ(rig.m_handler.job_counts().open, 1U) << "open while the Ticket lives";
    }
    const anira_job_counts counts = rig.m_handler.job_counts();
    EXPECT_EQ(counts.open, 0U) << "the destructor closed it";
    EXPECT_EQ(counts.done, 1U);
}

// A Ticket is move-only: a moved-from one and a default one name no job (status FAILED, close
// STALE); close() closes once; a move assignment closes the job the target named.
TEST(AbiCxxJobs, ATicketNamesItsJobUntilItIsClosedOrMovedFrom) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    Ticket none;
    EXPECT_EQ(none.native(), ANIRA_TICKET_INVALID);
    EXPECT_EQ(none.status(), ANIRA_TICKET_FAILED);
    EXPECT_EQ(none.close(), ANIRA_ERROR_TICKET_STALE);
    Row in;
    Row out;
    Ticket first;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), out.tensor(), first), ANIRA_OK);
    ASSERT_EQ(first.wait(), ANIRA_TICKET_DONE);
    const anira_ticket value = first.native();
    Ticket moved(std::move(first));
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): a moved-from Ticket
    EXPECT_EQ(first.native(), ANIRA_TICKET_INVALID);
    EXPECT_EQ(moved.native(), value);
    Ticket second;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), out.tensor(), second), ANIRA_OK);
    ASSERT_EQ(second.wait(), ANIRA_TICKET_DONE);
    EXPECT_EQ(rig.m_handler.job_counts().open, 2U);
    moved = std::move(second);
    EXPECT_EQ(rig.m_handler.job_counts().open, 1U) << "the assignment closed the first job";
    EXPECT_EQ(moved.close(), ANIRA_OK);
    EXPECT_EQ(moved.native(), ANIRA_TICKET_INVALID);
    EXPECT_EQ(moved.close(), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(rig.m_handler.job_counts().open, 0U);
}

// A Ticket closed while its job is pending and borrows host memory detaches it: close() answers
// ANIRA_OK, the job runs to its end, and the handler closes the ticket once it ended (at
// wait_ended here); for_each_ended does not visit it.
TEST(AbiCxxJobs, AClosedPendingTicketDetachesAndTheHandlerClosesItOnceItEnds) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    Row in(5.0F);
    Row out;
    rig.m_engine.m_open.store(false);
    Ticket ticket;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), out.tensor(), ticket), ANIRA_OK);
    EXPECT_EQ(ticket.close(), ANIRA_OK) << "detached, not refused";
    EXPECT_EQ(rig.m_handler.job_counts().open, 1U) << "the job runs on";
    rig.m_engine.m_open.store(true);
    ASSERT_TRUE(wait_until([&] { return ended_count(rig.m_handler) == 1U; }));
    EXPECT_EQ(out.m_data.at(0), 5.0F) << "the detached job wrote its output";
    EXPECT_EQ(rig.m_handler.for_each_ended([](Ticket& /*visited*/) {}), 0U)
        << "a detached job is the handler's";
    EXPECT_EQ(rig.m_handler.wait_ended(0.0), ANIRA_TIMEOUT) << "closed by the handler";
    EXPECT_EQ(rig.m_handler.job_counts().open, 0U);
}

// ============================================================================================
// The releases of a job's tensors
// ============================================================================================

// The submit takes over the release of every tensor that carries one: the handler calls each once,
// behind the job's end and the close of its ticket; for a detached job once the handler closed it;
// for the jobs of a table a prepare dropped behind the prepare; for the jobs of a destroyed handler
// behind the destroy. A Ticket kept across a prepare or a destroy answers stale and holds nothing.
TEST(AbiCxxJobs, TheHandlerCallsATensorsReleaseOnceItsJobEndedAndItsTicketClosed) {
    anira::Context context = realtime_context();
    std::atomic<int> releases{0};
    Row in;
    std::array<Row, 4> outs{};
    {
        JobRig rig(context);
        Ticket ticket;
        ASSERT_EQ(
            submit(rig.m_handler, releasing(in, releases), releasing(outs.at(0), releases), ticket),
            ANIRA_OK);
        ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
        EXPECT_EQ(releases.load(), 0) << "ended, not closed";
        EXPECT_EQ(ticket.close(), ANIRA_OK);
        EXPECT_EQ(releases.load(), 2) << "each tensor once, behind the close";

        // Detached: the releases come when the handler closes the ended job.
        rig.m_engine.m_open.store(false);
        ASSERT_EQ(
            submit(rig.m_handler, releasing(in, releases), releasing(outs.at(1), releases), ticket),
            ANIRA_OK);
        EXPECT_EQ(ticket.close(), ANIRA_OK);
        rig.m_engine.m_open.store(true);
        ASSERT_TRUE(wait_until([&] { return ended_count(rig.m_handler) == 1U; }));
        EXPECT_EQ(releases.load(), 2) << "ended, not closed yet";
        static_cast<void>(rig.m_handler.wait_ended(0.0));
        EXPECT_EQ(releases.load(), 4);

        // Across a prepare: the job runs on to its end, the prepare drops its table, and the
        // releases come behind the prepare; the Ticket kept across it answers stale.
        rig.m_engine.m_open.store(false);
        ASSERT_EQ(
            submit(rig.m_handler, releasing(in, releases), releasing(outs.at(2), releases), ticket),
            ANIRA_OK);
        anira_test::JoiningThread opener([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            rig.m_engine.m_open.store(true);
        });
        static_cast<void>(rig.m_handler.prepare(async_contract()));
        EXPECT_EQ(releases.load(), 6) << "behind the prepare";
        EXPECT_EQ(ticket.status(), ANIRA_TICKET_FAILED) << "stale";
        EXPECT_EQ(ticket.close(), ANIRA_ERROR_TICKET_STALE);
        EXPECT_EQ(releases.load(), 6) << "nothing twice";
        opener.join();

        // Across the destroy: the Ticket outlives its handler.
        ASSERT_EQ(
            submit(rig.m_handler, releasing(in, releases), releasing(outs.at(3), releases), ticket),
            ANIRA_OK);
        ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
        rig.m_handler = InferenceHandler(JobRig::handler_over(context, rig.m_engine));
        EXPECT_EQ(releases.load(), 8) << "behind the destroy";
        EXPECT_EQ(ticket.status(), ANIRA_TICKET_FAILED);
        anira_ticket_info info{};
        EXPECT_EQ(ticket.info(info), ANIRA_ERROR_TICKET_STALE) << "the handler is gone";
        EXPECT_EQ(ticket.cancel(), ANIRA_ERROR_TICKET_STALE);
        EXPECT_EQ(ticket.close(), ANIRA_ERROR_TICKET_STALE);
    }
    EXPECT_EQ(releases.load(), 8);
}

// A prepare refused after it released the session (a Hard contract over Buffer tensors) ends the
// jobs as one that succeeds: their tensors' releases are called behind it, and a Ticket of the old
// table answers stale (the C entries' NOT_PREPARED for it). A visit's close calls the releases of
// a submitted job once; the submit's Ticket then answers stale.
TEST(AbiCxxJobs, ARefusedPrepareAndAVisitLetGoOfTheJobsOnce) {
    anira::Context context = realtime_context();
    std::atomic<int> releases{0};
    Row in;
    std::array<Row, 2> outs{};
    JobRig rig(context);
    Ticket visited;
    ASSERT_EQ(
        submit(rig.m_handler, releasing(in, releases), releasing(outs.at(0), releases), visited),
        ANIRA_OK);
    ASSERT_EQ(visited.wait(), ANIRA_TICKET_DONE);
    EXPECT_EQ(rig.m_handler.for_each_ended([](Ticket& /*ended*/) {}), 1U);
    EXPECT_EQ(releases.load(), 2) << "the visit closed it";
    EXPECT_EQ(visited.close(), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(releases.load(), 2) << "once";

    Ticket kept;
    ASSERT_EQ(submit(rig.m_handler, releasing(in, releases), releasing(outs.at(1), releases), kept),
              ANIRA_OK);
    ASSERT_EQ(kept.wait(), ANIRA_TICKET_DONE);
    EXPECT_THROW(static_cast<void>(rig.m_handler.prepare(anira::Hard{})), anira::Error)
        << "a Hard contract refuses every Buffer spec";
    EXPECT_EQ(releases.load(), 4) << "behind the refused prepare";
    anira_ticket_info info{};
    EXPECT_EQ(kept.info(info), ANIRA_ERROR_TICKET_STALE) << "not NOT_PREPARED: the ticket is stale";
    EXPECT_EQ(kept.status(), ANIRA_TICKET_FAILED);
    EXPECT_EQ(kept.close(), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(releases.load(), 4);
}

// The handler's records tell jobs apart by a serial of their submit, not by the ticket value alone,
// which repeats once a slot's 16-bit generation wraps: a close that carries another record's
// serial (an old Ticket whose value a later job's ticket repeats) is stale without a C close, and
// the later job stays open. White-box, on the keeper itself (detail::JobKeeper), which stands in
// for a wrap 65535 jobs long.
TEST(AbiCxxJobs, ARecordIsMatchedByItsSubmitsSerialNotTheTicketValueAlone) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    anira::detail::JobKeeper keeper;
    keeper.attach(rig.m_handler.native());
    Row in;
    Row out;
    const std::array<anira::Tensor, 1> inputs{in.tensor()};
    const std::array<anira::Tensor, 1> outputs{out.tensor()};
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    uint64_t first = 0;
    ASSERT_EQ(keeper.submit(inputs, outputs, nullptr, -1.0, nullptr, ticket, first), ANIRA_OK);
    ASSERT_EQ(anira_handler_ticket_wait(rig.m_handler.native(), ticket, ANIRA_WAIT_FOREVER),
              ANIRA_TICKET_DONE);
    uint64_t second = 0;
    anira_ticket later = ANIRA_TICKET_INVALID;
    ASSERT_EQ(keeper.submit(inputs, outputs, nullptr, -1.0, nullptr, later, second), ANIRA_OK);
    EXPECT_NE(second, first);
    ASSERT_EQ(anira_handler_ticket_wait(rig.m_handler.native(), later, ANIRA_WAIT_FOREVER),
              ANIRA_TICKET_DONE);
    EXPECT_EQ(keeper.close(later, first), ANIRA_ERROR_TICKET_STALE)
        << "the later job's value, the first job's serial: no close";
    EXPECT_EQ(rig.m_handler.job_counts().open, 2U) << "both jobs open still";
    EXPECT_EQ(keeper.close(later, second), ANIRA_OK);
    EXPECT_EQ(keeper.close(ticket, first), ANIRA_OK);
    EXPECT_EQ(keeper.close(ticket, first), ANIRA_ERROR_TICKET_STALE) << "the record is gone";
    EXPECT_EQ(rig.m_handler.job_counts().open, 0U);
    keeper.forget_all();
}

// One Ticket reused for job after job at max_tickets 1: submit closes the job its `out` named
// before it claims a ticket, so every submit finds the slot free.
TEST(AbiCxxJobs, OneTicketReusedSubmitsJobAfterJobAtOneTicket) {
    anira::Context context = realtime_context();
    JobRig rig(context, async_contract(1, 1));
    Row in;
    Row out;
    Ticket ticket;
    for (int job = 0; job < 4; ++job) {
        ASSERT_EQ(submit(rig.m_handler, in.tensor(), out.tensor(), ticket), ANIRA_OK) << job;
        ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
    }
    EXPECT_EQ(rig.m_handler.job_counts().done, 4U);
}

// ============================================================================================
// End and close
// ============================================================================================

// for_each_ended visits each open ticket whose job has ended, earliest end first, and closes each
// behind its visit unless the visit moved it out; a Ticket the host still holds of a visited job
// answers stale.
TEST(AbiCxxJobs, ForEachEndedVisitsEachEndedTicketAndClosesItUnlessKept) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    Row in;
    std::array<Row, 3> outs{};
    std::array<Ticket, 3> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(i).tensor(), tickets.at(i)), ANIRA_OK);
    }
    for (const Ticket& ticket : tickets) { ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE); }
    std::vector<anira_ticket> visited;
    Ticket kept;
    EXPECT_EQ(rig.m_handler.for_each_ended([&](Ticket& ended) {
        visited.push_back(ended.native());
        if (ended.native() == tickets.at(1).native()) { kept = std::move(ended); }
    }),
              3U);
    EXPECT_EQ(visited,
              (std::vector<anira_ticket>{tickets.at(0).native(),
                                         tickets.at(1).native(),
                                         tickets.at(2).native()}))
        << "earliest end first (one at a time)";
    EXPECT_EQ(rig.m_handler.job_counts().open, 1U) << "the kept one alone";
    EXPECT_EQ(tickets.at(0).status(), ANIRA_TICKET_FAILED) << "closed by its visit";
    EXPECT_EQ(kept.status(), ANIRA_TICKET_DONE);
    EXPECT_EQ(kept.close(), ANIRA_OK);
    EXPECT_EQ(tickets.at(1).close(), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(rig.m_handler.job_counts().open, 0U);
}

// ended and wait_ended are the C entries: the count protocol, the level, the timeout and its
// refusals.
TEST(AbiCxxJobs, EndedAndWaitEndedAreTheCEntries) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    EXPECT_EQ(rig.m_handler.wait_ended(0.0), ANIRA_TIMEOUT);
    EXPECT_EQ(rig.m_handler.wait_ended(-2.0), ANIRA_ERROR_INVALID_ARGUMENT);
    Row in;
    std::array<Row, 2> outs{};
    std::array<Ticket, 2> tickets{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(i).tensor(), tickets.at(i)), ANIRA_OK);
    }
    for (const Ticket& ticket : tickets) { ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE); }
    EXPECT_EQ(rig.m_handler.wait_ended(), ANIRA_OK) << "at once while one is open";
    uint32_t count = 0;
    ASSERT_EQ(rig.m_handler.ended({}, count), ANIRA_OK);
    EXPECT_EQ(count, 2U);
    std::array<anira_ticket, 1> one{};
    EXPECT_EQ(rig.m_handler.ended(one, count), ANIRA_INCOMPLETE);
    EXPECT_EQ(count, 2U);
    EXPECT_EQ(one.at(0), tickets.at(0).native());
    std::array<anira_ticket, 4> all{};
    ASSERT_EQ(rig.m_handler.ended(all, count), ANIRA_OK);
    EXPECT_EQ(count, 2U);
}

// ============================================================================================
// Options, anira's tensors, refusals
// ============================================================================================

namespace {

std::atomic<int> g_wakes{0};

void ANIRA_CALL count_wake(anira_handler* /*handler*/,
                           anira_ticket /*ticket*/,
                           anira_ticket_status /*status*/,
                           void* user_data) ANIRA_NONBLOCKING {
    static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
}

}  // namespace

// JobOptions' stream and wake land in the handle; the wake runs once per job; a job a prepare
// cancels while queued gets none.
TEST(AbiCxxJobs, JobOptionsCarryTheStreamAndTheWake) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    g_wakes.store(0);
    const anira::JobOptionsHandle options(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE,
                                                            .on_end = count_wake,
                                                            .on_end_user_data = &g_wakes});
    EXPECT_EQ(options.native()->m_stream, ANIRA_JOB_STREAM_CONTINUE);
    EXPECT_EQ(options.native()->m_on_end, &count_wake);
    Row in;
    std::array<Row, 3> outs{};
    Ticket ticket;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(0).tensor(), ticket, &options), ANIRA_OK);
    ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
    ASSERT_TRUE(wait_until([] { return g_wakes.load() == 1; }));
    // One running behind a closed gate, one queued behind it: the prepare wakes the running one
    // alone.
    rig.m_engine.m_open.store(false);
    Ticket running;
    Ticket queued;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(1).tensor(), running, &options), ANIRA_OK);
    ASSERT_TRUE(wait_until([&] { return rig.m_engine.m_in_process.load() == 1; }));
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(2).tensor(), queued, &options), ANIRA_OK);
    const anira_test::JoiningThread opener([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        rig.m_engine.m_open.store(true);
    });
    static_cast<void>(rig.m_handler.prepare(async_contract()));
    const int ran = rig.m_engine.m_calls.load();
    EXPECT_EQ(g_wakes.load(), ran) << "a wake for each job that ran, none for the cancelled one";
    EXPECT_EQ(queued.status(), ANIRA_TICKET_FAILED) << "stale behind the prepare";
}

// anira's own tensors bind in place (the job stages nothing) and go back with free_tensor.
TEST(AbiCxxJobs, AllocatedTensorsBindInPlaceAndGoBack) {
    anira::Context context = realtime_context();
    JobRig rig(context);
    const std::array<int64_t, 2> shape{1, 16};
    anira::Tensor in = rig.m_handler.allocate_input(0, ANIRA_DOMAIN_HOST, shape);
    anira::Tensor out = rig.m_handler.allocate_output(0, ANIRA_DOMAIN_HOST, shape);
    ASSERT_NE(in.data_f32(), nullptr);
    in.data_f32()[0] = 7.0F;  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    Ticket ticket;
    ASSERT_EQ(submit(rig.m_handler, in, out, ticket), ANIRA_OK);
    ASSERT_EQ(ticket.wait(), ANIRA_TICKET_DONE);
    anira_ticket_info info{};
    ASSERT_EQ(ticket.info(info), ANIRA_OK);
    EXPECT_EQ(info.input_copies + info.output_copies, 0U);
    EXPECT_EQ(out.data_f32()[0], 7.0F);  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    EXPECT_EQ(ticket.close(), ANIRA_OK);
    EXPECT_EQ(rig.m_handler.free_tensor(in), ANIRA_OK);
    EXPECT_EQ(rig.m_handler.free_tensor(out), ANIRA_OK);
    EXPECT_THROW(static_cast<void>(rig.m_handler.allocate_input(9)), anira::Error);
}

// A refused submit returns the C status, and the Ticket names no job: the wrong number of slots,
// a full table (back-pressure), a handler that is not prepared.
TEST(AbiCxxJobs, ARefusedSubmitReturnsTheStatusAndNoTicket) {
    anira::Context context = realtime_context();
    JobRig rig(context, async_contract(1, 1));
    Row in;
    std::array<Row, 2> outs{};
    Ticket ticket;
    EXPECT_EQ(rig.m_handler.submit({}, {}, ticket), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(ticket.native(), ANIRA_TICKET_INVALID);
    rig.m_engine.m_open.store(false);
    Ticket held;
    ASSERT_EQ(submit(rig.m_handler, in.tensor(), outs.at(0).tensor(), held), ANIRA_OK);
    EXPECT_EQ(submit(rig.m_handler, in.tensor(), outs.at(1).tensor(), ticket),
              ANIRA_ERROR_CAPACITY);
    EXPECT_EQ(ticket.native(), ANIRA_TICKET_INVALID);
    rig.m_engine.m_open.store(true);
    EXPECT_EQ(held.wait(), ANIRA_TICKET_DONE);
    InferenceHandler unprepared = JobRig::handler_over(context, rig.m_engine);
    EXPECT_EQ(submit(unprepared, in.tensor(), outs.at(1).tensor(), ticket),
              ANIRA_ERROR_NOT_PREPARED);
}

// ============================================================================================
// A job's own variant or backend (#358)
// ============================================================================================

namespace {

using anira_test::job_factors::candidate;
using anira_test::job_factors::factor_model;
using anira_test::job_factors::FactorEngine;
using anira_test::job_factors::k_engine;
using anira_test::job_factors::k_npu;
using anira_test::job_factors::k_other_engine;
using anira_test::job_factors::k_served;
using anira_test::job_factors::make_factor_engine;

/// test_JobSelection.cpp's rig through anira.hpp: two variants of a Buffer job over the two factor
/// engines of job_factors.h, five plans each writing a factor of its own (variant 0: 2 on the CPU
/// path, 32 on k_npu; variant 1: 4, 64, and 8 on k_other_engine), the selection at plan 0. The
/// engines are declared ahead of the handler, so the handler goes first.
struct FactorRig {
    explicit FactorRig(anira::Context& context)
        : m_handler(handler_over(context, m_engine, m_other)) {
        static_cast<void>(m_handler.prepare(async_contract(2, 16)));
    }
    ~FactorRig() = default;
    FactorRig(const FactorRig&) = delete;
    FactorRig& operator=(const FactorRig&) = delete;
    FactorRig(FactorRig&&) = delete;
    FactorRig& operator=(FactorRig&&) = delete;

    static InferenceHandler handler_over(anira::Context& context,
                                         FactorEngine& engine,
                                         FactorEngine& other) {
        anira::Pipeline pipe;
        anira_custom_engine* const first = make_factor_engine(engine, k_engine, k_served);
        anira_custom_engine* const second = make_factor_engine(other, k_other_engine);
        anira_test::add_engine(pipe.native(), first);
        anira_test::add_engine(pipe.native(), second);
        anira_custom_engine_destroy(first);
        anira_custom_engine_destroy(second);
        const anira::ModelConfig variant0 = factor_model("2");
        const anira::ModelConfig variant1 = factor_model("4", "8");
        pipe.add_inference(
            {variant0, variant1},
            {candidate(k_engine), candidate(k_engine, k_npu), candidate(k_other_engine)});
        return {context, pipe};
    }

    /// The plan of `variant` on `engine_id` and `provider_id` (NULL: the CPU path) as the report
    /// finds it; -1 for none.
    int plan_of(uint32_t variant, const char* engine_id, const char* provider_id = nullptr) const {
        const anira::PlanQuery query{
            .variant = variant,
            .backend = {
                .engine = ANIRA_ENGINE_CUSTOM,
                .provider = provider_id != nullptr ? ANIRA_PROVIDER_CUSTOM : ANIRA_PROVIDER_CPU,
                .engine_id = engine_id,
                .provider_id = provider_id}};
        const std::optional<uint32_t> plan = m_handler.plan_report().find(query);
        return plan.has_value() ? static_cast<int>(*plan) : -1;
    }

    FactorEngine m_engine;
    FactorEngine m_other;
    InferenceHandler m_handler;
};

/// What one job of ones did: the submit's status, how it ended, the factor its output holds and
/// its plan (-1 without a ticket).
struct FactorJob {
    anira_status m_status = ANIRA_OK;
    anira_ticket_status m_ended = ANIRA_TICKET_PENDING;
    float m_factor = -1.0F;
    int m_plan = -1;
};

FactorJob factor_job(InferenceHandler& handler, const anira::JobOptionsHandle* options) {
    Row in;
    in.m_data.fill(1.0F);
    Row out;
    out.m_data.fill(-1.0F);
    Ticket ticket;
    FactorJob job;
    job.m_status = submit(handler, in.tensor(), out.tensor(), ticket, options);
    if (job.m_status != ANIRA_OK) {
        EXPECT_EQ(ticket.native(), ANIRA_TICKET_INVALID) << "a refused submit names no job";
        EXPECT_EQ(out.m_data.at(0), -1.0F) << "a refused job writes nothing";
        return job;
    }
    job.m_ended = ticket.wait();
    anira_ticket_info info{};
    EXPECT_EQ(ticket.info(info), ANIRA_OK);
    job.m_plan = static_cast<int>(info.plan);
    job.m_factor = out.m_data.at(0);
    return job;
}

}  // namespace

// A job runs on the variant and the backend its options name (JobOptionsHandle::ext with
// ext::JobVariant and ext::JobBackend) while the selection names another, which does not move. The
// handle copies a backend's ids: the caller's strings may change behind ext().
TEST(AbiCxxJobs, AJobRunsOnTheVariantAndTheBackendItsOptionsName) {
    anira::Context context = realtime_context();
    FactorRig rig(context);
    ASSERT_EQ(rig.m_handler.get_plan(), 0U);
    anira::JobOptionsHandle second;
    second.ext(anira::ext::JobVariant{.variant = 1});
    FactorJob job = factor_job(rig.m_handler, &second);
    ASSERT_EQ(job.m_status, ANIRA_OK);
    EXPECT_EQ(job.m_ended, ANIRA_TICKET_DONE);
    EXPECT_EQ(job.m_factor, 4.0F) << "variant 1 on the selected backend, the CPU path";
    EXPECT_EQ(job.m_plan, rig.plan_of(1, k_engine));
    EXPECT_EQ(rig.m_handler.get_plan(), 0U) << "the job's choice moves no selection";

    std::string provider = k_npu;
    anira::JobOptionsHandle both;
    both.ext(anira::ext::JobVariant{.variant = 1})
        .ext(anira::ext::JobBackend{.backend = {.engine = ANIRA_ENGINE_CUSTOM,
                                                .provider = ANIRA_PROVIDER_CUSTOM,
                                                .engine_id = k_engine,
                                                .provider_id = provider.c_str()}});
    provider.assign("gone");
    job = factor_job(rig.m_handler, &both);
    ASSERT_EQ(job.m_status, ANIRA_OK);
    EXPECT_EQ(job.m_factor, 64.0F) << "variant 1 on k_npu";
    EXPECT_EQ(job.m_plan, rig.plan_of(1, k_engine, k_npu));
    EXPECT_EQ(factor_job(rig.m_handler, nullptr).m_factor, 2.0F) << "the selection, as before";
}

// A variant removed from a C++ Async handler with jobs of it queued (#359): remove_variant ends
// the queued ones CANCELLED with ANIRA_ERROR_NOT_FOUND and waits for the running ones alone (at
// most the handler's parallel); the host reaps them with for_each_ended, no wake having come.
TEST(AbiCxxJobs, ARemovalEndsTheVariantsQueuedJobsForTheHostToReap) {
    anira::Context context = realtime_context();
    FactorRig rig(context);
    rig.m_engine.m_gate_open.store(false);
    rig.m_engine.m_gated_factor.store(4);
    anira::JobOptionsHandle second;
    second.ext(anira::ext::JobVariant{.variant = 1});
    constexpr size_t k_jobs = 6;
    std::array<Row, k_jobs> ins{};
    std::array<Row, k_jobs> outs{};
    std::array<Ticket, k_jobs> tickets;
    for (size_t i = 0; i < k_jobs; ++i) {
        ins.at(i).m_data.fill(1.0F);
        outs.at(i).m_data.fill(-1.0F);
        ASSERT_EQ(
            submit(rig.m_handler, ins.at(i).tensor(), outs.at(i).tensor(), tickets.at(i), &second),
            ANIRA_OK);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (rig.m_engine.m_at_gate.load() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    ASSERT_GE(rig.m_engine.m_at_gate.load(), 1);
    std::thread remover([&rig] {
        try {
            rig.m_handler.remove_variant(1);
        } catch (const anira::Error& error) {
            ADD_FAILURE() << "remove_variant threw: " << error.what();
        }
    });
    // The queued ones end while the removal waits for the running ones.
    while (rig.m_handler.job_counts().cancelled + 2 < k_jobs &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    rig.m_engine.m_gate_open.store(true);
    remover.join();
    uint32_t not_found = 0;
    uint32_t done = 0;
    rig.m_handler.for_each_ended([&](Ticket& ticket) {
        anira_error error{};
        if (ticket.status() == ANIRA_TICKET_DONE) { ++done; }
        if (ticket.error(error) == ANIRA_OK && error.status == ANIRA_ERROR_NOT_FOUND) {
            ++not_found;
        }
    });
    EXPECT_EQ(done + not_found, k_jobs);
    EXPECT_GE(not_found, k_jobs - 2) << "at most the handler's parallel ran";
    EXPECT_EQ(static_cast<int>(done), rig.m_engine.calls_of(4)) << "a cancelled job never ran";
    anira::JobOptionsHandle again;
    again.ext(anira::ext::JobVariant{.variant = 1});
    EXPECT_EQ(factor_job(rig.m_handler, &again).m_status, ANIRA_ERROR_NOT_FOUND);
}

// A pair without a plan refuses the submit with ANIRA_ERROR_NOT_FOUND, and the Ticket names no job:
// nothing is submitted.
TEST(AbiCxxJobs, APairWithoutAPlanIsRefusedAtSubmitWithNoTicket) {
    anira::Context context = realtime_context();
    FactorRig rig(context);
    anira::JobOptionsHandle other;
    other.ext(anira::ext::JobBackend{
        .backend = {.engine = ANIRA_ENGINE_CUSTOM, .engine_id = k_other_engine}});
    EXPECT_EQ(factor_job(rig.m_handler, &other).m_status, ANIRA_ERROR_NOT_FOUND)
        << "the selected variant 0 runs on no plan of k_other_engine";
    anira::JobOptionsHandle past;
    past.ext(anira::ext::JobVariant{.variant = 2});
    EXPECT_EQ(factor_job(rig.m_handler, &past).m_status, ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(rig.m_handler.job_counts().submitted, 0U);
    other.ext(anira::ext::JobVariant{.variant = 1});
    const FactorJob job = factor_job(rig.m_handler, &other);
    ASSERT_EQ(job.m_status, ANIRA_OK) << "the same backend beside variant 1 has a plan";
    EXPECT_EQ(job.m_factor, 8.0F);
}
