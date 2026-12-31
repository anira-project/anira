// The accounting of Async jobs (#356; D9): anira_handler_job_counts (submitted, refused, open,
// pending, done, late, cancelled, failed) matches the tickets' statuses after every scenario of
// the M3 test plan (the deadline order of two handlers' jobs, ANIRA_LATE_FINISH, ANIRA_LATE_DROP
// at a boundary, admission) and every other way a job ends in M3 (the host's cancel, a window's
// failure, an extension nothing consumes, a job of several windows, a refused submit, a ticket
// closed while its job runs, a removal of its variant, a prepare's and a destroy's quiesce, many
// threads at once). Each test keeps a ledger of its own: every submit's answer, every close and
// every job's wake; it reads each open ticket's status from the handler and compares the counts
// with the ledger field by field.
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
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "handler_support.h"
#include "job_factors.h"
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

/// The one-inference model: a Buffer input "in" and a Buffer output "out", both [1, T], whose Time
/// extent the job sets within [1, 4096] (a dynamic plan); the identity over the pass-through.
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

/// The windowed model (a fixed-shape plan): a Streamed input and a Streamed output of the hop
/// following it 1:1, over `instances` instances; the identity over the pass-through.
ModelConfig stream_model(uint32_t instances = 1) {
    ModelConfig model = custom_model(instances);
    model.input(stream_tensor("in"));
    TensorSpec out = stream_tensor("out");
    out.time_ratio(1, 1);
    model.output(out);
    return model;
}

/// The fixed model: a Static input and output of 4 floats, whose jobs may leave both empty (the
/// chunk's storage), so that such a job borrows no memory of the host's.
ModelConfig static_model() {
    ModelConfig model = custom_model(1);
    model.input(anira_test::static_tensor("value", {4}));
    model.output(anira_test::static_tensor("copy", {4}));
    return model;
}

/// What an Async contract sets in these tests: the late policy, the relative deadline (none by
/// default), the class (REALTIME at priority 50, or NORMAL at nice 0), `parallel` inferences and
/// the most tickets open (0: auto).
struct Terms {
    anira_late_policy m_on_late = ANIRA_LATE_FINISH;
    std::optional<std::chrono::nanoseconds> m_deadline{};
    anira_scheduling m_policy = ANIRA_SCHEDULING_REALTIME;
    uint32_t m_parallel = 1;
    uint32_t m_max_tickets = 0;
};

ContractHandle contract_of(const Terms& terms) {
    anira::Async async;
    async.deadline = terms.m_deadline;
    async.on_late = terms.m_on_late;
    async.parallel = terms.m_parallel;
    async.max_tickets = terms.m_max_tickets;
    async.scheduling = terms.m_policy == ANIRA_SCHEDULING_REALTIME
                           ? anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 50}
                           : anira::Scheduling{.policy = ANIRA_SCHEDULING_NORMAL, .value = 0};
    return ContractHandle(async);
}

// ---- the engine ------------------------------------------------------------------------------

/// Waits until `counter` reaches `count` (10 s at most); whether it did.
bool wait_until(const std::atomic<int>& counter, int count) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (counter.load() < count) {
        if (std::chrono::steady_clock::now() >= until) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
}

/// The pass-through that holds some of its calls: the call of index m_hold (counted from 0 over
/// every call of the engine, the warm-up's included; -1 holds none), or with m_hold_later every
/// call from it on, waits inside the engine until m_release, or until release_one() let it go
/// (the held calls in the order they were held). A call then fails as GateEngine's m_fail_next
/// says, or runs the pass-through. Each call takes a stamp of a clock every engine shares (the
/// order across handlers).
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

    /// Holds the next call, and with `later` every call after it, from now on (a new hold: the
    /// earlier one released).
    void hold_next(bool later = false) {
        m_held.store(0);
        m_let_go.store(0);
        m_release.store(false);
        m_hold_later.store(later);
        m_hold.store(m_entered.load());
    }

    /// Holds the call `ahead` calls past the next one (0: the next).
    void hold_ahead(int ahead) {
        hold_next();
        m_hold.store(m_entered.load() + ahead);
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
};

/// The engine (declared first, so the handler goes first) and a handler of `model` over it,
/// prepared under `terms`.
struct Rig {
    Rig(const Context& context, const ModelConfig& model, const Terms& terms)
        : m_handler(context, model, m_candidates, {}, m_engine.engine()) {
        m_status = m_handler.prepare(contract_of(terms));
    }
    // The held calls go on before the handler's destroy waits for the running jobs.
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

/// Stands a plan's figure in for the measured one while it lives (JobTable::set_figure_seam).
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

    /// A packed host tensor [1, count] over the first `count` floats (all of them by default).
    anira_tensor row(size_t count = 0) noexcept {
        anira_tensor tensor{};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(count > 0 ? count : m_count)};
        anira_tensor_init_host(&tensor, m_data, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    }

    /// The packed host tensor [1, count] from float `first` on.
    anira_tensor row_at(size_t first, size_t count) noexcept {
        anira_tensor tensor{};
        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(count)};
        anira_tensor_init_host(&tensor, m_data + first, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    }

    /// The packed host tensor [count] over every float.
    anira_tensor flat() noexcept {
        anira_tensor tensor{};
        const std::array<int64_t, 1> shape{static_cast<int64_t>(m_count)};
        anira_tensor_init_host(&tensor, m_data, ANIRA_DTYPE_F32, 1, shape.data());
        return tensor;
    }

private:
    size_t m_count;
    float* m_data;
};

/// The empty tensor: a slot the job leaves out (the chunk's storage).
anira_tensor empty_tensor() {
    anira_tensor tensor{};
    const std::array<int64_t, 2> shape{1, 0};
    anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
    return tensor;
}

// ---- the ledger ------------------------------------------------------------------------------

/// The wake of one job: how often it ran (once, or never for a job a quiesce ends with no window
/// in flight) and the status it ran with.
struct Wake {
    std::atomic<int> m_calls{0};
    std::atomic<anira_ticket_status> m_status{ANIRA_TICKET_PENDING};
};

void ANIRA_CALL record_wake(anira_handler* /*handler*/,
                            anira_ticket /*ticket*/,
                            anira_ticket_status status,
                            void* user_data) ANIRA_NONBLOCKING {
    auto& wake = *static_cast<Wake*>(user_data);
    wake.m_status.store(status);
    wake.m_calls.fetch_add(1);  // last: a test that reads the count reads the status behind it
}

/// What a job carries beside its tensors and its deadline.
struct JobKind {
    bool m_streamed = false;    ///< no head trim and no tail flush: exactly its extent's windows
    bool m_unconsumed = false;  ///< an extension nothing consumes
    std::optional<uint32_t> m_variant{};  ///< the variant the job chooses (job_variant), if any
};

/// Job options with the wake into `wake` and what `kind` asks.
class Options {
public:
    Options(Wake& wake, JobKind kind) {
        EXPECT_EQ(anira_job_options_create(&m_options, nullptr), ANIRA_OK);
        EXPECT_EQ(anira_job_options_set_on_end(m_options, record_wake, &wake), ANIRA_OK);
        if (kind.m_streamed) {
            const int64_t trim = 0;
            EXPECT_EQ(anira_job_options_set_head_trim(m_options, 1, &trim), ANIRA_OK);
            EXPECT_EQ(anira_job_options_set_tail_flush(m_options, 0U), ANIRA_OK);
        }
        if (kind.m_unconsumed) {
            const std::string ext = "{}";
            EXPECT_EQ(anira_job_options_set_ext_json(m_options,
                                                     "test.unconsumed",
                                                     ext.data(),
                                                     ext.size()),
                      ANIRA_OK);
        }
        if (kind.m_variant.has_value()) {
            m_variant.variant = *kind.m_variant;
            EXPECT_EQ(anira_job_options_set_ext(m_options, &m_variant.header), ANIRA_OK);
        }
    }
    ~Options() { anira_job_options_destroy(m_options); }
    Options(const Options&) = delete;
    Options& operator=(const Options&) = delete;
    Options(Options&&) = delete;
    Options& operator=(Options&&) = delete;

    const anira_job_options* get() const noexcept { return m_options; }

private:
    anira_ext_job_variant m_variant = ANIRA_EXT_JOB_VARIANT_INIT;  ///< borrowed by the options
    anira_job_options* m_options = nullptr;
};

anira_job_counts counts_of(const anira_handler* handler) {
    anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
    EXPECT_EQ(anira_handler_job_counts(handler, &counts), ANIRA_OK);
    return counts;
}

/// Adds one job of `status` to the ended counts (or pending) of `counts`.
void tally(anira_job_counts& counts, anira_ticket_status status) {
    switch (status) {
        case ANIRA_TICKET_PENDING: ++counts.pending; break;
        case ANIRA_TICKET_DONE: ++counts.done; break;
        case ANIRA_TICKET_LATE: ++counts.late; break;
        case ANIRA_TICKET_CANCELLED: ++counts.cancelled; break;
        case ANIRA_TICKET_FAILED:
        case ANIRA_TICKET_STATUS_FORCE32: ++counts.failed; break;
    }
}

/// Compares two records field by field (`where` names the scenario's step).
void expect_counts_equal(const anira_job_counts& counts,
                         const anira_job_counts& expected,
                         const std::string& where) {
    EXPECT_EQ(counts.submitted, expected.submitted) << where << ": submitted";
    EXPECT_EQ(counts.refused, expected.refused) << where << ": refused";
    EXPECT_EQ(counts.open, expected.open) << where << ": open";
    EXPECT_EQ(counts.pending, expected.pending) << where << ": pending";
    EXPECT_EQ(counts.done, expected.done) << where << ": done";
    EXPECT_EQ(counts.late, expected.late) << where << ": late";
    EXPECT_EQ(counts.cancelled, expected.cancelled) << where << ": cancelled";
    EXPECT_EQ(counts.failed, expected.failed) << where << ": failed";
}

/// The test's own account of one handler's jobs since its prepare: every submit's answer (a
/// ticket, a refusal with ANIRA_ERROR_CAPACITY, or another refusal, which counts nowhere), every
/// close, and every job's wake. expect_counts() reads each open ticket's status from the handler
/// and checks it against its job's wake (a job marked ends_without_wake() has none), and the
/// counts against what the statuses add up to: a closed ticket's job by its status at the close,
/// or, closed while pending, by its wake (its ticket names it no more), open until it ends. Call
/// it where no job is ending: each job held or queued behind a held one, or ended.
class Ledger {
public:
    explicit Ledger(anira_handler* handler) : m_handler(handler) {}

    /// Submits a job of one input and one output, its wake into a new entry: the submit's
    /// status. A ticket joins the ledger; ANIRA_ERROR_CAPACITY counts a refusal.
    anira_status submit(const anira_tensor& in,
                        const anira_tensor& out,
                        double deadline_ms,
                        JobKind kind = {}) {
        Entry& entry = m_entries.emplace_back();
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        anira_status status = ANIRA_ERROR_UNKNOWN;
        {
            const Options options(entry.m_wake, kind);
            status = anira_handler_submit(m_handler,
                                          &in,
                                          1,
                                          &out,
                                          1,
                                          options.get(),
                                          deadline_ms,
                                          nullptr,
                                          &ticket);
        }
        if (status == ANIRA_OK) {
            entry.m_ticket = ticket;
        } else {
            m_entries.pop_back();
            if (status == ANIRA_ERROR_CAPACITY) { ++m_refused; }
        }
        return status;
    }

    /// The ticket of the job submitted `index`th (counted over the submits that took a job).
    anira_ticket ticket(size_t index) const { return m_entries.at(index).m_ticket; }

    /// The wake of that job.
    const Wake& wake(size_t index) const { return m_entries.at(index).m_wake; }

    size_t size() const noexcept { return m_entries.size(); }

    /// Waits for that job's end (10 s at most): its status, as its ticket and its wake say.
    anira_ticket_status wait(size_t index) const {
        const Entry& entry = m_entries.at(index);
        const anira_ticket_status status =
            anira_handler_ticket_wait(m_handler, entry.m_ticket, 10000.0);
        if (!entry.m_wakes) {
            EXPECT_EQ(entry.m_wake.m_calls.load(), 0) << "job " << index << " has no wake";
            return status;
        }
        EXPECT_TRUE(wait_until(entry.m_wake.m_calls, 1)) << "job " << index << " was woken";
        EXPECT_EQ(entry.m_wake.m_status.load(), status) << "job " << index << "'s wake";
        return status;
    }

    /// Marks that job as one that ends without a wake (a removal ends its variant's queued jobs on
    /// the control thread): its ticket's status is its end, and its wake never runs.
    void ends_without_wake(size_t index) { m_entries.at(index).m_wakes = false; }

    /// Closes that job's ticket (ANIRA_OK: an ended job's, or a pending one that borrows no memory
    /// of the host's).
    void close(size_t index) {
        Entry& entry = m_entries.at(index);
        entry.m_status_at_close = anira_handler_ticket_status(m_handler, entry.m_ticket);
        EXPECT_EQ(anira_handler_ticket_close(m_handler, entry.m_ticket), ANIRA_OK)
            << "job " << index;
        entry.m_closed = true;
    }

    /// Closes every open ticket (each job ended).
    void close_all() {
        for (size_t index = 0; index < m_entries.size(); ++index) {
            if (!m_entries[index].m_closed) { close(index); }
        }
    }

    /// The counts the ledger adds up to; with `check_tickets`, each open ticket's status read and
    /// checked against its job's wake on the way, and the handler's list of ended open tickets
    /// against them (`where` names the step).
    anira_job_counts expected(const std::string& where, bool check_tickets = true) const {
        anira_job_counts expected = ANIRA_JOB_COUNTS_INIT;
        expected.submitted = static_cast<uint32_t>(m_entries.size());
        expected.refused = m_refused;
        uint32_t ended_open = 0;
        for (size_t index = 0; index < m_entries.size(); ++index) {
            const Entry& entry = m_entries[index];
            const int calls = entry.m_wake.m_calls.load();
            EXPECT_LE(calls, 1) << where << ": job " << index << "'s wake runs once";
            if (!entry.m_wakes) { EXPECT_EQ(calls, 0) << where << ": job " << index; }
            const anira_ticket_status woken =
                calls > 0 ? entry.m_wake.m_status.load() : ANIRA_TICKET_PENDING;
            anira_ticket_status status = woken;
            if (!entry.m_closed) {
                ++expected.open;
                if (check_tickets) {
                    status = anira_handler_ticket_status(m_handler, entry.m_ticket);
                    if (entry.m_wakes) {
                        EXPECT_EQ(status, woken)
                            << where << ": job " << index << "'s ticket says what its wake said";
                    }
                    if (status != ANIRA_TICKET_PENDING) { ++ended_open; }
                }
            } else if (entry.m_status_at_close != ANIRA_TICKET_PENDING) {
                status = entry.m_status_at_close;
                if (entry.m_wakes) {
                    EXPECT_EQ(woken, status) << where << ": job " << index << "'s wake";
                }
            } else if (calls == 0) {
                ++expected.open;  // closed while pending: its slot frees at its end
            }
            tally(expected, status);
        }
        if (check_tickets) {
            uint32_t listed = 0;
            EXPECT_EQ(anira_handler_ended(m_handler, nullptr, &listed), ANIRA_OK);
            EXPECT_EQ(listed, ended_open) << where << ": the ended open tickets listed";
        }
        return expected;
    }

    /// Waits for the wakes of the jobs whose tickets say they ended, then compares the counts
    /// with what the ledger adds up to.
    void expect_counts(const std::string& where) const {
        for (size_t index = 0; index < m_entries.size(); ++index) {
            const Entry& entry = m_entries[index];
            if (!entry.m_closed && entry.m_wakes &&
                anira_handler_ticket_status(m_handler, entry.m_ticket) != ANIRA_TICKET_PENDING) {
                EXPECT_TRUE(wait_until(entry.m_wake.m_calls, 1))
                    << where << ": job " << index << " ended and was woken";
            }
        }
        expect_counts_equal(counts_of(m_handler), expected(where), where);
    }

private:
    /// One job of the ledger: its ticket, its wake, whether it has one, and whether the test
    /// closed its ticket, with its status then (PENDING: its wake tells its end).
    struct Entry {
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
        Wake m_wake;
        bool m_wakes = true;
        bool m_closed = false;
        anira_ticket_status m_status_at_close = ANIRA_TICKET_PENDING;
    };

    anira_handler* m_handler;
    std::deque<Entry> m_entries;  // stable addresses: the wakes' user data
    uint32_t m_refused = 0;
};

/// Sleeps until anira's clock is past `deadline_ms`.
void sleep_past(double deadline_ms) {
    while (anira_now_ms() <= deadline_ms + 1.0) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

/// The classes a deadline judges a job in: REALTIME (the realtime threads) and NORMAL (the normal
/// threads), one thread each.
constexpr std::array<anira_scheduling, 2> k_classes{ANIRA_SCHEDULING_REALTIME,
                                                    ANIRA_SCHEDULING_NORMAL};

const Context::Groups k_one_each{.m_realtime = 1, .m_normal = 1};

}  // namespace

// ============================================================================================
// The scenarios of the test plan
// ============================================================================================

// The deadline order of two handlers' jobs of one REALTIME priority, held behind a third
// handler's job on the one realtime thread: each handler counts its own job pending while it
// waits, then done, the job due first (submitted second) started first; with the submit's
// absolute deadline the other handler's job goes first, DONE or LATE as its end falls.
TEST(AbiJobAccounting, TheDeadlineOrderOfTwoHandlersJobs) {
    const Context context(1);
    Rig blocker(context, buffer_model(), Terms{});
    Rig soon(context, buffer_model(), Terms{.m_deadline = std::chrono::seconds(10)});
    Rig later(context, buffer_model(), Terms{.m_deadline = std::chrono::seconds(20)});
    for (const Rig* rig : {&blocker, &soon, &later}) {
        ASSERT_EQ(rig->m_status, ANIRA_OK) << rig->m_handler.m_err.message;
    }
    Ledger blocker_jobs(blocker.get());
    Ledger soon_jobs(soon.get());
    Ledger later_jobs(later.get());
    AlignedFloats in(16, 0.5F);
    std::array<AlignedFloats, 6> outs{AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(16)};

    for (int round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        const auto first = static_cast<size_t>(round) * 3;
        blocker.m_engine.hold_next();
        ASSERT_EQ(blocker_jobs.submit(in.row(), outs.at(first).row(), -1.0), ANIRA_OK);
        ASSERT_TRUE(blocker.m_engine.wait_held()) << "the one realtime thread is busy";
        // Round 0: the contracts' relative deadlines; round 1: the later handler's job due 10 ms
        // from now by the submit's absolute deadline.
        const double absolute = round == 0 ? -1.0 : anira_now_ms() + 10.0;
        ASSERT_EQ(later_jobs.submit(in.row(), outs.at(first + 1).row(), absolute), ANIRA_OK);
        ASSERT_EQ(soon_jobs.submit(in.row(), outs.at(first + 2).row(), -1.0), ANIRA_OK);
        blocker_jobs.expect_counts("the blocker held");
        soon_jobs.expect_counts("the sooner job queued");
        later_jobs.expect_counts("the later job queued");

        blocker.m_engine.m_release.store(true);
        const auto index = static_cast<size_t>(round);
        EXPECT_EQ(blocker_jobs.wait(index), ANIRA_TICKET_DONE);
        EXPECT_EQ(soon_jobs.wait(index), ANIRA_TICKET_DONE);
        const anira_ticket_status later_status = later_jobs.wait(index);
        if (round == 0) {
            EXPECT_EQ(later_status, ANIRA_TICKET_DONE);
            EXPECT_LT(soon.m_engine.m_stamps.at(0).load(), later.m_engine.m_stamps.at(0).load())
                << "the job due first started first";
        } else {
            EXPECT_TRUE(later_status == ANIRA_TICKET_DONE || later_status == ANIRA_TICKET_LATE)
                << later_status;
            EXPECT_LT(later.m_engine.m_stamps.at(1).load(), soon.m_engine.m_stamps.at(1).load())
                << "the submit's absolute deadline started first";
        }
        blocker_jobs.expect_counts("the blocker done");
        soon_jobs.expect_counts("the sooner job done");
        later_jobs.expect_counts("the later job ended");
    }
    for (Ledger* jobs : {&blocker_jobs, &soon_jobs, &later_jobs}) {
        jobs->close_all();
        jobs->expect_counts("every ticket closed");
    }
}

// ANIRA_LATE_FINISH, both classes: a job held past its deadline runs to its end and is counted
// late, one within its deadline and one without a deadline done; pending while held.
TEST(AbiJobAccounting, UnderFinishLateAndDone) {
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        Rig rig(context, buffer_model(), Terms{.m_policy = policy});
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        Ledger jobs(rig.get());
        AlignedFloats in(32, 0.5F);
        std::array<AlignedFloats, 3> outs{AlignedFloats(32), AlignedFloats(32), AlignedFloats(32)};

        rig.m_engine.hold_next();
        const double deadline = anira_now_ms() + 20.0;
        ASSERT_EQ(jobs.submit(in.row(), outs[0].row(), deadline), ANIRA_OK);
        ASSERT_TRUE(rig.m_engine.wait_held());
        jobs.expect_counts("held");
        sleep_past(deadline);
        rig.m_engine.m_release.store(true);
        EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_LATE);
        jobs.expect_counts("late");

        ASSERT_EQ(jobs.submit(in.row(), outs[1].row(), anira_now_ms() + 60000.0), ANIRA_OK);
        EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_DONE);
        ASSERT_EQ(jobs.submit(in.row(), outs[2].row(), -1.0), ANIRA_OK);
        EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_DONE);
        jobs.expect_counts("done within the deadline and without one");
        jobs.close_all();
        jobs.expect_counts("closed");
    }
}

// ANIRA_LATE_DROP at a boundary, both classes: a job of 5 windows whose deadline passes while its
// window 1 runs is cancelled after 2 of them; a job queued behind it whose deadline passes before
// its start is cancelled there, without an inference; a job of one window that ends past its
// deadline (no boundary left) is late; one without a deadline is done.
TEST(AbiJobAccounting, UnderDropABoundaryCancels) {
    constexpr size_t k_windows = 5;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        Rig rig(context, stream_model(), Terms{.m_on_late = ANIRA_LATE_DROP, .m_policy = policy});
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        Ledger jobs(rig.get());
        const JobKind streamed{.m_streamed = true};
        AlignedFloats in(k_windows * k_hop, 0.5F);
        AlignedFloats out(4 * k_windows * k_hop);

        rig.m_engine.hold_ahead(1);
        const double deadline = anira_now_ms() + 1500.0;
        ASSERT_EQ(jobs.submit(in.row(), out.row_at(0, k_windows * k_hop), deadline, streamed),
                  ANIRA_OK);
        ASSERT_TRUE(rig.m_engine.wait_held()) << "window 1 runs";
        const double queued_deadline = anira_now_ms() + 20.0;
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(k_windows * k_hop, k_hop),
                              queued_deadline,
                              streamed),
                  ANIRA_OK);
        jobs.expect_counts("window 1 held, a job queued behind it");
        sleep_past(std::max(deadline, queued_deadline));
        rig.m_engine.m_release.store(true);
        EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_CANCELLED);
        anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
        EXPECT_EQ(anira_handler_ticket_info(rig.get(), jobs.ticket(0), &info), ANIRA_OK);
        EXPECT_EQ(info.chunks_done, 2U) << "2 of its 5 windows ran";
        EXPECT_EQ(anira_handler_ticket_info(rig.get(), jobs.ticket(1), &info), ANIRA_OK);
        EXPECT_EQ(info.chunks_done, 0U) << "cancelled at its start";
        jobs.expect_counts("cancelled at a window's boundary and at the start");

        rig.m_engine.hold_next();
        const double last_deadline = anira_now_ms() + 20.0;
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(2 * k_windows * k_hop, k_hop),
                              last_deadline,
                              streamed),
                  ANIRA_OK);
        ASSERT_TRUE(rig.m_engine.wait_held());
        sleep_past(last_deadline);
        rig.m_engine.m_release.store(true);
        EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_LATE);
        ASSERT_EQ(jobs.submit(in.row(),
                              out.row_at(3 * k_windows * k_hop, k_windows * k_hop),
                              -1.0,
                              streamed),
                  ANIRA_OK);
        EXPECT_EQ(jobs.wait(3), ANIRA_TICKET_DONE);
        jobs.expect_counts("late past its last window, done without a deadline");
        jobs.close_all();
        jobs.expect_counts("closed");
    }
}

// Admission, both classes: under ANIRA_LATE_DROP with a plan's figure of 10 s (stood in for the
// measured one) and a contract deadline of 60 s, a job of 5 windows due 30 s ahead is cancelled at
// admission, one of a single window due 30 s ahead and one of 5 windows due by the contract's
// 60 s are admitted and done; under FINISH nothing is cancelled at admission; a dynamic plan's
// job due 500 ms ahead (which the figure would refuse) is done.
TEST(AbiJobAccounting, AdmissionCancels) {
    constexpr size_t k_windows = 5;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const FigureSeam seam(10000.0);
        const Context context(k_one_each);
        const Terms drop{.m_on_late = ANIRA_LATE_DROP,
                         .m_deadline = std::chrono::seconds(60),
                         .m_policy = policy,
                         .m_max_tickets = 8};
        Rig rig(context, stream_model(), drop);
        Terms finish = drop;
        finish.m_on_late = ANIRA_LATE_FINISH;
        Rig finishing(context, stream_model(), finish);
        Rig dynamic(context, buffer_model(), drop);
        for (const Rig* each : {&rig, &finishing, &dynamic}) {
            ASSERT_EQ(each->m_status, ANIRA_OK) << each->m_handler.m_err.message;
        }
        const JobKind streamed{.m_streamed = true};
        AlignedFloats in(k_windows * k_hop, 0.5F);
        AlignedFloats out(4 * k_windows * k_hop);

        Ledger jobs(rig.get());
        ASSERT_EQ(jobs.submit(in.row(),
                              out.row_at(0, k_windows * k_hop),
                              anira_now_ms() + 30000.0,
                              streamed),
                  ANIRA_OK);
        EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_CANCELLED);
        anira_error error = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_ticket_error(rig.get(), jobs.ticket(0), &error), ANIRA_OK);
        EXPECT_EQ(error.status, ANIRA_ERROR_DEADLINE);
        EXPECT_NE(std::string(error.message).find("at admission"), std::string::npos)
            << error.message;
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(k_windows * k_hop, k_hop),
                              anira_now_ms() + 30000.0,
                              streamed),
                  ANIRA_OK);
        EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_DONE);
        ASSERT_EQ(jobs.submit(in.row(),
                              out.row_at(2 * k_windows * k_hop, k_windows * k_hop),
                              -1.0,
                              streamed),
                  ANIRA_OK);
        EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_DONE);
        jobs.expect_counts("one cancelled at admission, two admitted");

        Ledger finished(finishing.get());
        ASSERT_EQ(finished.submit(in.row(),
                                  out.row_at(3 * k_windows * k_hop, k_windows * k_hop),
                                  anira_now_ms() + 30000.0,
                                  streamed),
                  ANIRA_OK);
        EXPECT_EQ(finished.wait(0), ANIRA_TICKET_DONE);
        finished.expect_counts("no admission under FINISH");

        Ledger dynamic_jobs(dynamic.get());
        AlignedFloats buffer_out(16);
        ASSERT_EQ(dynamic_jobs.submit(in.row(16), buffer_out.row(), anira_now_ms() + 500.0),
                  ANIRA_OK);
        EXPECT_EQ(dynamic_jobs.wait(0), ANIRA_TICKET_DONE);
        dynamic_jobs.expect_counts("a dynamic plan's job admitted");

        for (Ledger* each : {&jobs, &finished, &dynamic_jobs}) {
            each->close_all();
            each->expect_counts("closed");
        }
    }
}

// ============================================================================================
// The other ends of a job
// ============================================================================================

// The host's cancel, a window's failure and an extension nothing consumes, both classes: a job of
// 4 windows cancelled while its window 0 runs (the window finishes, the rest skipped) and a job
// cancelled while queued are cancelled; a job whose inference fails, a job of 4 windows whose
// window 1 fails (the rest skipped) and one whose options carry an extension nothing consumes
// are failed, each counted once; a plain one is done.
TEST(AbiJobAccounting, CancelsAndFailures) {
    constexpr size_t k_windows = 4;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        Rig rig(context, stream_model(), Terms{.m_policy = policy});
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        Ledger jobs(rig.get());
        const JobKind streamed{.m_streamed = true};
        AlignedFloats in(k_windows * k_hop, 0.5F);
        AlignedFloats out(6 * k_windows * k_hop);

        rig.m_engine.hold_next();
        ASSERT_EQ(jobs.submit(in.row(), out.row_at(0, k_windows * k_hop), -1.0, streamed),
                  ANIRA_OK);
        ASSERT_TRUE(rig.m_engine.wait_held());
        ASSERT_EQ(jobs.submit(in.row(k_hop), out.row_at(k_windows * k_hop, k_hop), -1.0, streamed),
                  ANIRA_OK);
        EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), jobs.ticket(0)), ANIRA_OK);
        EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), jobs.ticket(1)), ANIRA_OK);
        jobs.expect_counts("a running and a queued job cancelled, neither ended");
        rig.m_engine.m_release.store(true);
        EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_CANCELLED);
        anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
        EXPECT_EQ(anira_handler_ticket_info(rig.get(), jobs.ticket(0), &info), ANIRA_OK);
        EXPECT_EQ(info.chunks_done, 1U) << "the running window finished";
        jobs.expect_counts("cancelled");

        rig.m_engine.m_fail_next.store(ANIRA_ERROR_ENGINE);
        ASSERT_EQ(
            jobs.submit(in.row(k_hop), out.row_at(2 * k_windows * k_hop, k_hop), -1.0, streamed),
            ANIRA_OK);
        EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_FAILED);
        const int calls = rig.m_engine.m_calls.load();
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(3 * k_windows * k_hop, k_hop),
                              -1.0,
                              JobKind{.m_streamed = true, .m_unconsumed = true}),
                  ANIRA_OK)
            << "the job fails, never the submit";
        EXPECT_EQ(jobs.wait(3), ANIRA_TICKET_FAILED);
        EXPECT_EQ(rig.m_engine.m_calls.load(), calls) << "no inference for the unconsumed one";
        ASSERT_EQ(jobs.submit(in.row(),
                              out.row_at(4 * k_windows * k_hop, k_windows * k_hop),
                              -1.0,
                              streamed),
                  ANIRA_OK);
        EXPECT_EQ(jobs.wait(4), ANIRA_TICKET_DONE);
        jobs.expect_counts("failed twice, then done");

        // Window 1 of a job of 4 fails: the job ends FAILED behind it, the windows after it
        // skipped, counted once.
        rig.m_engine.hold_ahead(1);
        ASSERT_EQ(jobs.submit(in.row(),
                              out.row_at(5 * k_windows * k_hop, k_windows * k_hop),
                              -1.0,
                              streamed),
                  ANIRA_OK);
        ASSERT_TRUE(rig.m_engine.wait_held()) << "window 1 runs";
        rig.m_engine.m_fail_next.store(ANIRA_ERROR_ENGINE);
        jobs.expect_counts("window 1 held");
        rig.m_engine.m_release.store(true);
        EXPECT_EQ(jobs.wait(5), ANIRA_TICKET_FAILED);
        EXPECT_EQ(anira_handler_ticket_info(rig.get(), jobs.ticket(5), &info), ANIRA_OK);
        EXPECT_EQ(info.chunks_done, 1U) << "window 0 alone ran to its end";
        jobs.expect_counts("a later window failed");
        jobs.close_all();
        jobs.expect_counts("closed");
    }
}

// A job of several windows is one job: 8 windows at parallel 2 count one pending job while a window
// is held, and one done job at the end, as a job of one window does.
TEST(AbiJobAccounting, AJobOfSeveralWindowsIsOneJob) {
    constexpr size_t k_windows = 8;
    const Context context(Context::Groups{.m_realtime = 2, .m_normal = 1});
    Rig rig(context, stream_model(/*instances=*/2), Terms{.m_parallel = 2});
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Ledger jobs(rig.get());
    const JobKind streamed{.m_streamed = true};
    AlignedFloats in(k_windows * k_hop, 0.5F);
    AlignedFloats out(2 * k_windows * k_hop);

    rig.m_engine.hold_ahead(3);
    ASSERT_EQ(jobs.submit(in.row(), out.row_at(0, k_windows * k_hop), -1.0, streamed), ANIRA_OK);
    ASSERT_TRUE(rig.m_engine.wait_held()) << "window 3 runs";
    jobs.expect_counts("a window held");
    rig.m_engine.m_release.store(true);
    EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_DONE);
    ASSERT_EQ(jobs.submit(in.row(k_hop), out.row_at(k_windows * k_hop, k_hop), -1.0, streamed),
              ANIRA_OK);
    EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_DONE);
    EXPECT_GE(rig.m_engine.m_calls.load(), static_cast<int>(k_windows) + 1);
    jobs.expect_counts("8 windows and 1 window, two jobs");
    jobs.close_all();
    jobs.expect_counts("closed");
}

// A refused submit: with every ticket of max_tickets 2 open, a submit is refused with
// ANIRA_ERROR_CAPACITY and counted refused, not submitted; a submit refused for its tensor (a
// window above the spec's) counts nowhere; a close frees a ticket for the next submit.
TEST(AbiJobAccounting, RefusedSubmits) {
    const Context context(k_one_each);
    Rig rig(context, buffer_model(), Terms{.m_max_tickets = 2});
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Ledger jobs(rig.get());
    AlignedFloats in(8192, 0.5F);
    std::array<AlignedFloats, 4> outs{AlignedFloats(16),
                                      AlignedFloats(16),
                                      AlignedFloats(8192),
                                      AlignedFloats(16)};

    rig.m_engine.hold_next();
    ASSERT_EQ(jobs.submit(in.row(16), outs[0].row(), -1.0), ANIRA_OK);
    ASSERT_TRUE(rig.m_engine.wait_held());
    ASSERT_EQ(jobs.submit(in.row(16), outs[1].row(), -1.0), ANIRA_OK);
    EXPECT_EQ(jobs.submit(in.row(16), outs[3].row(), -1.0), ANIRA_ERROR_CAPACITY);
    EXPECT_EQ(jobs.submit(in.row(16), outs[3].row(), -1.0), ANIRA_ERROR_CAPACITY);
    jobs.expect_counts("two refused for capacity");
    const anira_status oversized = jobs.submit(in.row(8192), outs[2].row(), -1.0);
    EXPECT_NE(oversized, ANIRA_OK);
    EXPECT_NE(oversized, ANIRA_ERROR_CAPACITY);
    jobs.expect_counts("a refusal for the tensor counts nowhere");
    rig.m_engine.m_release.store(true);
    EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_DONE);
    EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_DONE);
    EXPECT_EQ(jobs.submit(in.row(16), outs[3].row(), -1.0), ANIRA_ERROR_CAPACITY)
        << "an ended ticket stays open until its close";
    jobs.close(0);
    ASSERT_EQ(jobs.submit(in.row(16), outs[3].row(), -1.0), ANIRA_OK);
    EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_DONE);
    jobs.expect_counts("a close made room");
    jobs.close_all();
    jobs.expect_counts("closed");
}

// A ticket closed while its job runs: a job that borrows no memory of the host's (its tensors the
// chunk's storage) closes at once and stays open in the counts until its job ends; a job that
// borrows the host's memory is not closed while pending (ANIRA_ERROR_INVALID_STATE).
TEST(AbiJobAccounting, ATicketClosedWhileItsJobRuns) {
    const Context context(k_one_each);
    Rig rig(context, static_model(), Terms{});
    ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
    Ledger jobs(rig.get());
    AlignedFloats value(4, 0.5F);
    AlignedFloats copy(4);
    const anira_tensor none = empty_tensor();

    rig.m_engine.hold_next();
    ASSERT_EQ(jobs.submit(none, none, -1.0), ANIRA_OK);
    ASSERT_TRUE(rig.m_engine.wait_held());
    ASSERT_EQ(jobs.submit(value.flat(), copy.flat(), -1.0), ANIRA_OK);
    jobs.close(0);
    EXPECT_EQ(anira_handler_ticket_close(rig.get(), jobs.ticket(1)), ANIRA_ERROR_INVALID_STATE)
        << "a pending job that borrows the host's memory";
    jobs.expect_counts("closed while held");
    rig.m_engine.m_release.store(true);
    EXPECT_TRUE(wait_until(jobs.wake(0).m_calls, 1));
    EXPECT_EQ(jobs.wake(0).m_status.load(), ANIRA_TICKET_DONE);
    EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_DONE);
    jobs.expect_counts("the closed one ended: its slot free");
    jobs.close_all();
    jobs.expect_counts("closed");
}

namespace {

using anira_test::job_factors::FactorEngine;

/// A handler over two variants of one form on the factor engine (job_factors.h): variant 0 a gain
/// of 2 (the selection), variant 1 a gain of 3, Streamed jobs in windows of k_hop, prepared under
/// `terms`.
class VariantRig {
public:
    VariantRig(const Context& context, const Terms& terms) {
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_pipeline_create(&m_pipeline, &err), ANIRA_OK) << err.message;
        anira_custom_engine* const engine =
            anira_test::job_factors::make_factor_engine(m_engine,
                                                        anira_test::job_factors::k_engine);
        anira_test::add_engine(m_pipeline, engine);
        anira_custom_engine_destroy(engine);
        const ModelConfig variant0 = anira_test::job_factors::streamed_factor_model("2", k_hop);
        const ModelConfig variant1 = anira_test::job_factors::streamed_factor_model("3", k_hop);
        const std::array<const anira_model_config*, 2> variants{variant0.native(),
                                                                variant1.native()};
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
        EXPECT_EQ(anira_handler_create(context.m_context, m_pipeline, &m_handler, &err), ANIRA_OK)
            << err.message;
        m_status = anira_handler_prepare(m_handler, contract_of(terms).native(), &err);
        m_message = err.message;
    }
    ~VariantRig() {
        m_engine.m_gate_open.store(true);  // a failed test leaves a call at the gate
        anira_handler_destroy(m_handler);
        anira_pipeline_destroy(m_pipeline);
    }
    VariantRig(const VariantRig&) = delete;
    VariantRig& operator=(const VariantRig&) = delete;
    VariantRig(VariantRig&&) = delete;
    VariantRig& operator=(VariantRig&&) = delete;

    anira_handler* get() const noexcept { return m_handler; }

    FactorEngine m_engine;  ///< before the handler, which goes first
    anira_status m_status = ANIRA_OK;
    std::string m_message;

private:
    anira_pipeline* m_pipeline = nullptr;
    anira_handler* m_handler = nullptr;
};

anira_error error_of(const anira_handler* handler, anira_ticket ticket) {
    anira_error error = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_ticket_error(handler, ticket, &error), ANIRA_OK);
    return error;
}

}  // namespace

// A removal of a variant with jobs of it in flight (#359), both classes: the variant's queued
// jobs end at the removal, without a wake, by their first cause: the removal's (CANCELLED,
// ANIRA_ERROR_NOT_FOUND), the host's cancel before it (CANCELLED, ANIRA_OK) or an extension
// nothing consumes (FAILED); its Streamed job with a window in flight ends CANCELLED
// (ANIRA_ERROR_NOT_FOUND) behind that window, woken; the other variant's job behind them runs.
// The counts are pending throughout the hold, then the ends by status.
TEST(AbiJobAccounting, ARemovalEndsTheVariantsJobs) {
    constexpr size_t k_windows = 4;
    constexpr uint32_t k_removed = 1;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        VariantRig rig(context, Terms{.m_policy = policy, .m_max_tickets = 16});
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_message;
        Ledger jobs(rig.get());
        const JobKind removed{.m_streamed = true, .m_variant = k_removed};
        AlignedFloats in(k_windows * k_hop, 0.5F);
        AlignedFloats out(5 * k_windows * k_hop, -1.0F);

        // The Streamed job of the variant runs its first window, held at the gate (parallel 1:
        // its other windows wait at the head); three jobs of the variant and one of the other
        // queue behind it.
        rig.m_engine.m_gated_factor.store(3);
        rig.m_engine.m_gate_open.store(false);
        ASSERT_EQ(jobs.submit(in.row(), out.row_at(0, k_windows * k_hop), -1.0, removed), ANIRA_OK);
        ASSERT_TRUE(wait_until(rig.m_engine.m_at_gate, 1)) << "the first window runs";
        ASSERT_EQ(jobs.submit(in.row(k_hop), out.row_at(k_windows * k_hop, k_hop), -1.0, removed),
                  ANIRA_OK);
        ASSERT_EQ(
            jobs.submit(in.row(k_hop), out.row_at(2 * k_windows * k_hop, k_hop), -1.0, removed),
            ANIRA_OK);
        EXPECT_EQ(anira_handler_ticket_cancel(rig.get(), jobs.ticket(2)), ANIRA_OK);
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(3 * k_windows * k_hop, k_hop),
                              -1.0,
                              JobKind{.m_streamed = true, .m_unconsumed = true, .m_variant = 1U}),
                  ANIRA_OK);
        ASSERT_EQ(jobs.submit(in.row(k_hop),
                              out.row_at(4 * k_windows * k_hop, k_hop),
                              -1.0,
                              JobKind{.m_streamed = true}),
                  ANIRA_OK);
        for (const size_t queued : {1U, 2U, 3U}) { jobs.ends_without_wake(queued); }
        jobs.expect_counts("a window held, four jobs queued");

        std::future<anira_status> removal = std::async(std::launch::async, [&rig] {
            anira_error err = ANIRA_ERROR_INIT;
            return anira_handler_remove_variant(rig.get(), k_removed, &err);
        });
        // The queued jobs of the variant end while the removal waits for the window in flight.
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (anira_handler_ticket_status(rig.get(), jobs.ticket(3)) == ANIRA_TICKET_PENDING &&
               std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        jobs.expect_counts("the removal ended the queued jobs, a window still held");
        rig.m_engine.m_gate_open.store(true);
        ASSERT_EQ(removal.get(), ANIRA_OK);

        EXPECT_EQ(jobs.wait(0), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(error_of(rig.get(), jobs.ticket(0)).status, ANIRA_ERROR_NOT_FOUND);
        EXPECT_EQ(jobs.wait(1), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(error_of(rig.get(), jobs.ticket(1)).status, ANIRA_ERROR_NOT_FOUND);
        EXPECT_EQ(jobs.wait(2), ANIRA_TICKET_CANCELLED);
        EXPECT_EQ(error_of(rig.get(), jobs.ticket(2)).status, ANIRA_OK) << "the host's cancel";
        EXPECT_EQ(jobs.wait(3), ANIRA_TICKET_FAILED);
        EXPECT_EQ(error_of(rig.get(), jobs.ticket(3)).status, ANIRA_ERROR_EXTENSION_UNCONSUMED);
        EXPECT_EQ(jobs.wait(4), ANIRA_TICKET_DONE);
        EXPECT_EQ(rig.m_engine.calls_of(3), 1) << "one inference of the removed variant";
        jobs.expect_counts("the removal's ends and the other variant's job");
        jobs.close_all();
        jobs.expect_counts("closed");
    }
}

// The quiesce of a prepare and of a destroy, both classes: the job with a window in flight is
// waited for and ends cancelled, its wake before the call returns; the jobs queued behind it end
// with no wake. The prepare drops the ticket table with them: its tickets are stale and the new
// session counts from zero.
TEST(AbiJobAccounting, AQuiesceEndsTheTable) {
    constexpr size_t k_windows = 16;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(k_one_each);
        const Terms terms{.m_policy = policy};
        Rig rig(context, stream_model(), terms);
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        const JobKind streamed{.m_streamed = true};
        AlignedFloats in(k_windows * k_hop, 0.5F);
        AlignedFloats out(6 * k_windows * k_hop);

        // One ledger per ticket table: the prepare makes a new one.
        auto jobs = std::make_unique<Ledger>(rig.get());
        for (int round = 0; round < 2; ++round) {
            const bool destroy = round == 1;
            SCOPED_TRACE(destroy ? "the destroy" : "the prepare");
            const auto base = static_cast<size_t>(round) * 3 * k_windows * k_hop;
            const size_t first = jobs->size();
            // Every window of the first job is held; the quiesce comes while one is.
            rig.m_engine.hold_next(/*later=*/true);
            ASSERT_EQ(jobs->submit(in.row(), out.row_at(base, k_windows * k_hop), -1.0, streamed),
                      ANIRA_OK);
            ASSERT_TRUE(rig.m_engine.wait_held());
            ASSERT_EQ(jobs->submit(in.row(k_hop),
                                   out.row_at(base + k_windows * k_hop, k_hop),
                                   -1.0,
                                   streamed),
                      ANIRA_OK);
            ASSERT_EQ(jobs->submit(in.row(k_hop),
                                   out.row_at(base + 2 * k_windows * k_hop, k_hop),
                                   -1.0,
                                   streamed),
                      ANIRA_OK);
            jobs->expect_counts("a window in flight, two jobs queued");
            const std::vector<anira_ticket> tickets{jobs->ticket(first),
                                                    jobs->ticket(first + 1),
                                                    jobs->ticket(first + 2)};

            std::future<anira_status> ended = std::async(std::launch::async, [&] {
                if (destroy) {
                    rig.m_handler.destroy();
                    return ANIRA_OK;
                }
                return rig.m_handler.prepare(contract_of(terms));
            });
            // The held windows go one at a time until the call returns: the quiesce claims the
            // windows left while one is in flight (a slow quiesce lets another start, held too).
            int released = 0;
            while (ended.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) {
                if (++released == static_cast<int>(k_windows) - 1) {
                    ADD_FAILURE() << "the quiesce did not come before the first job's last window";
                    rig.m_engine.m_release.store(true);
                }
                rig.m_engine.release_one();
            }
            ASSERT_EQ(ended.get(), ANIRA_OK) << rig.m_handler.m_err.message;
            EXPECT_EQ(jobs->wake(first).m_calls.load(), 1) << "woken before the call returned";
            EXPECT_EQ(jobs->wake(first).m_status.load(), ANIRA_TICKET_CANCELLED);
            EXPECT_EQ(jobs->wake(first + 1).m_calls.load(), 0) << "a queued job, no wake";
            EXPECT_EQ(jobs->wake(first + 2).m_calls.load(), 0);
            if (destroy) { break; }

            for (const anira_ticket ticket : tickets) {
                EXPECT_EQ(anira_handler_ticket_close(rig.get(), ticket), ANIRA_ERROR_TICKET_STALE)
                    << "the table went with the prepare";
            }
            rig.m_engine.m_release.store(true);
            jobs = std::make_unique<Ledger>(rig.get());
            jobs->expect_counts("the new session counts from zero");
            ASSERT_EQ(jobs->submit(in.row(k_hop),
                                   out.row_at(base + k_windows * k_hop, k_hop),
                                   -1.0,
                                   streamed),
                      ANIRA_OK);
            EXPECT_EQ(jobs->wait(0), ANIRA_TICKET_DONE);
            jobs->expect_counts("the new session's first job");
        }
    }
}

// ============================================================================================
// Many threads at once
// ============================================================================================

namespace {

/// The ends of a flood's jobs, counted by status (wakes on the inference threads, or the reaper's
/// reads of the ended tickets ahead of their close).
struct EndTally {
    std::atomic<uint32_t> m_done{0};
    std::atomic<uint32_t> m_late{0};
    std::atomic<uint32_t> m_cancelled{0};
    std::atomic<uint32_t> m_failed{0};
    std::atomic<uint32_t> m_other{0};

    void add(anira_ticket_status status) {
        switch (status) {
            case ANIRA_TICKET_DONE: m_done.fetch_add(1); break;
            case ANIRA_TICKET_LATE: m_late.fetch_add(1); break;
            case ANIRA_TICKET_CANCELLED: m_cancelled.fetch_add(1); break;
            case ANIRA_TICKET_FAILED: m_failed.fetch_add(1); break;
            case ANIRA_TICKET_PENDING:
            case ANIRA_TICKET_STATUS_FORCE32: m_other.fetch_add(1); break;
        }
    }
};

void ANIRA_CALL tally_wake(anira_handler* /*handler*/,
                           anira_ticket /*ticket*/,
                           anira_ticket_status status,
                           void* user_data) ANIRA_NONBLOCKING {
    static_cast<EndTally*>(user_data)->add(status);
}

}  // namespace

// Four threads submit 100 jobs each (1 to 4 windows; no deadline, one already passed, one a few
// tenths of a millisecond ahead, or one far ahead; one in eight with an extension nothing
// consumes; one in six cancelled at once) into a table of 24 tickets under ANIRA_LATE_DROP at
// parallel 2, while a reaper closes the tickets that ended: every job is counted once, by its
// status as the reaper read it and as its wake said, and every refusal for capacity once. Both
// classes.
TEST(AbiJobAccounting, ManyThreadsJobsAreEachCountedOnce) {
    constexpr int k_threads = 4;
    constexpr size_t k_jobs = 100;
    constexpr size_t k_most_windows = 4;
    for (const anira_scheduling policy : k_classes) {
        SCOPED_TRACE(policy);
        const Context context(Context::Groups{.m_realtime = 2, .m_normal = 2});
        Rig rig(context,
                stream_model(/*instances=*/2),
                Terms{.m_on_late = ANIRA_LATE_DROP,
                      .m_policy = policy,
                      .m_parallel = 2,
                      .m_max_tickets = 24});
        ASSERT_EQ(rig.m_status, ANIRA_OK) << rig.m_handler.m_err.message;
        AlignedFloats in(k_most_windows * k_hop, 0.5F);
        EndTally woken;
        EndTally reaped;
        std::atomic<uint32_t> submitted{0};
        std::atomic<uint32_t> refused{0};
        std::atomic<uint32_t> closed{0};
        std::atomic<int> submitters_left{k_threads};

        std::thread reaper([&] {
            std::array<anira_ticket, 32> ended{};
            for (;;) {
                const bool last = submitters_left.load() == 0;
                if (last && closed.load() == submitted.load()) { return; }
                static_cast<void>(anira_handler_wait_ended(rig.get(), 20.0));
                auto count = static_cast<uint32_t>(ended.size());
                const anira_status listed = anira_handler_ended(rig.get(), ended.data(), &count);
                EXPECT_TRUE(listed == ANIRA_OK || listed == ANIRA_INCOMPLETE) << listed;
                count = std::min(count, static_cast<uint32_t>(ended.size()));
                for (uint32_t i = 0; i < count; ++i) {
                    const anira_ticket_status status =
                        anira_handler_ticket_status(rig.get(), ended.at(i));
                    reaped.add(status);
                    EXPECT_EQ(anira_handler_ticket_close(rig.get(), ended.at(i)), ANIRA_OK);
                    closed.fetch_add(1);
                }
            }
        });
        // Each job writes its own memory, which outlives every job.
        std::vector<std::unique_ptr<AlignedFloats>> memory;
        memory.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            memory.push_back(std::make_unique<AlignedFloats>(k_jobs * k_most_windows * k_hop));
        }
        std::vector<std::thread> submitters;
        submitters.reserve(k_threads);
        for (int t = 0; t < k_threads; ++t) {
            submitters.emplace_back([&, t] {
                std::mt19937 random(static_cast<uint32_t>(t + 1));
                AlignedFloats& outs = *memory.at(static_cast<size_t>(t));
                const int64_t trim = 0;
                const std::string ext = "{}";
                std::array<anira_job_options*, 2> options{};  // plain, and with the extension
                for (anira_job_options*& each : options) {
                    EXPECT_EQ(anira_job_options_create(&each, nullptr), ANIRA_OK);
                    EXPECT_EQ(anira_job_options_set_on_end(each, tally_wake, &woken), ANIRA_OK);
                    EXPECT_EQ(anira_job_options_set_head_trim(each, 1, &trim), ANIRA_OK);
                    EXPECT_EQ(anira_job_options_set_tail_flush(each, 0U), ANIRA_OK);
                }
                EXPECT_EQ(anira_job_options_set_ext_json(options[1],
                                                         "test.unconsumed",
                                                         ext.data(),
                                                         ext.size()),
                          ANIRA_OK);
                for (size_t j = 0; j < k_jobs; ++j) {
                    const size_t windows = 1 + (random() % k_most_windows);
                    const double now = anira_now_ms();
                    const std::array<double, 4> deadlines{-1.0,
                                                          now - 1.0,
                                                          now + 0.3,
                                                          now + 60000.0};
                    const double deadline = deadlines.at(random() % deadlines.size());
                    const bool extension = random() % 8 == 0;
                    const bool cancel = random() % 6 == 0;
                    const anira_tensor input = in.row(windows * k_hop);
                    const anira_tensor output =
                        outs.row_at(j * k_most_windows * k_hop, windows * k_hop);
                    anira_ticket ticket = ANIRA_TICKET_INVALID;
                    const anira_status status = anira_handler_submit(rig.get(),
                                                                     &input,
                                                                     1,
                                                                     &output,
                                                                     1,
                                                                     options.at(extension ? 1 : 0),
                                                                     deadline,
                                                                     nullptr,
                                                                     &ticket);
                    if (status == ANIRA_ERROR_CAPACITY) {
                        refused.fetch_add(1);
                        std::this_thread::sleep_for(std::chrono::microseconds(200));
                        continue;
                    }
                    EXPECT_EQ(status, ANIRA_OK);
                    if (status != ANIRA_OK) { continue; }
                    submitted.fetch_add(1);
                    if (cancel) {
                        // The reaper may have closed it already.
                        const anira_status cancelled =
                            anira_handler_ticket_cancel(rig.get(), ticket);
                        EXPECT_TRUE(cancelled == ANIRA_OK || cancelled == ANIRA_ERROR_TICKET_STALE)
                            << cancelled;
                    }
                }
                for (anira_job_options* each : options) { anira_job_options_destroy(each); }
                submitters_left.fetch_sub(1);
            });
        }
        for (std::thread& submitter : submitters) { submitter.join(); }
        reaper.join();

        const uint32_t total = submitted.load();
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        auto woken_total = [&] {
            return woken.m_done.load() + woken.m_late.load() + woken.m_cancelled.load() +
                   woken.m_failed.load() + woken.m_other.load();
        };
        while (woken_total() < total && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        EXPECT_EQ(woken_total(), total) << "every job woken once";
        EXPECT_EQ(woken.m_other.load(), 0U);
        EXPECT_EQ(reaped.m_other.load(), 0U);
        EXPECT_EQ(reaped.m_done.load(), woken.m_done.load());
        EXPECT_EQ(reaped.m_late.load(), woken.m_late.load());
        EXPECT_EQ(reaped.m_cancelled.load(), woken.m_cancelled.load());
        EXPECT_EQ(reaped.m_failed.load(), woken.m_failed.load());
        EXPECT_GT(reaped.m_cancelled.load(), 0U) << "a past deadline or a cancel";
        EXPECT_GT(reaped.m_failed.load(), 0U) << "an unconsumed extension";
        EXPECT_GT(reaped.m_done.load(), 0U);

        anira_job_counts expected = ANIRA_JOB_COUNTS_INIT;
        expected.submitted = total;
        expected.refused = refused.load();
        expected.done = reaped.m_done.load();
        expected.late = reaped.m_late.load();
        expected.cancelled = reaped.m_cancelled.load();
        expected.failed = reaped.m_failed.load();
        expect_counts_equal(counts_of(rig.get()), expected, "every ticket closed");
    }
}
