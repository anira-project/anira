// An Async session's ticket table (src/scheduler/JobTable.h, #341), white-box: the host tensors of
// a job (job_tensor: empty, strides, conforming, the first element, the copy of a box), the states
// of a slot and the ticket that names it, the free stack, cancel and close against the run, the
// generations within a table and across the handler's next one, the counts, the claim of a
// Static store, the table under several submitting, running and closing threads at once, the
// list of ended tickets, the end signal of the waits, and the job stream's stamps.
// The C entries over it: test/abi/test_Jobs.cpp.

#include <anira/abi/core.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "capi/validate.h"
#include "scheduler/Actor.h"
#include "scheduler/ChunkStorage.h"
#include "scheduler/JobTable.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::scheduler::JobForm;
using anira::scheduler::JobState;
using anira::scheduler::JobTable;

/// A table of jobs of no tensors: the states, the tickets and the counts alone.
JobTable table_of(uint32_t max_tickets, uint16_t first_generation = 1) {
    return JobTable(JobForm{}, 1, max_tickets, first_generation);
}

/// Claims a slot and publishes its job; its ticket.
anira_ticket submit(JobTable& table) {
    const std::optional<uint32_t> slot = table.claim();
    EXPECT_TRUE(slot.has_value());
    if (!slot.has_value()) { return ANIRA_TICKET_INVALID; }
    const anira_ticket ticket = table.ticket_of_claimed(slot.value());
    table.publish(slot.value());
    return ticket;
}

/// Starts and ends the job of `ticket` as an inference thread does, with `status`.
void run(JobTable& table, anira_ticket ticket, anira_ticket_status status = ANIRA_TICKET_DONE) {
    ASSERT_EQ(table.start(JobTable::slot_of(ticket), JobTable::generation_of(ticket)),
              JobTable::Start::Run);
    table.end(JobTable::slot_of(ticket), status);
}

uint32_t state_of(const JobTable& table, anira_ticket ticket) {
    return JobTable::state_of(
        table.record(JobTable::slot_of(ticket)).m_word.load(std::memory_order::relaxed));
}

/// A chunk of no tensors: what a window's claim marks.
std::unique_ptr<anira::SessionElement::ThreadSafeStruct> chunk_of_nothing() {
    return std::make_unique<anira::SessionElement::ThreadSafeStruct>(
        std::vector<anira::capi::DerivedSpec>{},
        std::vector<anira::capi::DerivedSpec>{},
        std::vector<bool>{},
        std::vector<bool>{},
        anira::host_chunk_storage(),
        64);
}

/// Claims a slot, opens `windows` windows and publishes the job; its ticket.
anira_ticket submit_windows(JobTable& table, uint32_t windows) {
    const std::optional<uint32_t> slot = table.claim();
    EXPECT_TRUE(slot.has_value());
    if (!slot.has_value()) { return ANIRA_TICKET_INVALID; }
    const anira_ticket ticket = table.ticket_of_claimed(slot.value());
    table.open_windows(slot.value(), windows);
    table.publish(slot.value());
    return ticket;
}

}  // namespace

// ---- the host tensors of a job --------------------------------------------------------------

namespace job_tensor = anira::scheduler::job_tensor;

// A tensor is empty with a rank of 1 or more and an extent of 0 on any axis, never at rank 0 (one
// element); all-zero strides read as packed, a planar tensor's axis 0 picks the plane.
TEST(JobTensor, EmptyAndStrides) {
    std::array<float, 8> data{};
    anira_tensor packed{};
    const std::array<int64_t, 2> shape{2, 4};
    anira_tensor_init_host(&packed, data.data(), ANIRA_DTYPE_F32, 2, shape.data());
    EXPECT_FALSE(job_tensor::is_empty(packed));
    EXPECT_FALSE(job_tensor::is_empty(anira_tensor{}))
        << "rank 0 is one element, a zeroed record's too (the _multi forms' empty tensor has a "
           "rank of 1 or more)";
    anira_tensor none = packed;
    none.shape[1] = 0;
    EXPECT_TRUE(job_tensor::is_empty(none));
    anira_tensor scalar{};
    anira_tensor_init_host(&scalar, data.data(), ANIRA_DTYPE_F32, 0, nullptr);
    EXPECT_FALSE(job_tensor::is_empty(scalar)) << "rank 0 holds one element";

    const std::array<int64_t, ANIRA_MAX_RANK> strides = job_tensor::strides_of(packed);
    EXPECT_EQ(strides[0], 4);
    EXPECT_EQ(strides[1], 1);
    anira_tensor strided = packed;
    strided.strides[0] = 1;
    strided.strides[1] = 2;
    EXPECT_EQ(job_tensor::strides_of(strided)[0], 1);
    EXPECT_EQ(job_tensor::strides_of(strided)[1], 2);
    const std::array<const void*, 2> planes{data.data(), data.data() + 4};
    anira_tensor planar{};
    anira_tensor_init_host_planar(&planar,
                                  static_cast<const void*>(planes.data()),
                                  2,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    EXPECT_EQ(job_tensor::strides_of(planar)[0], 0) << "axis 0 picks the plane";
    EXPECT_EQ(job_tensor::strides_of(planar)[1], 1);

    // An axis of one element is never stepped: a stride of 1, whatever the descriptor says.
    anira_tensor single{};
    const std::array<int64_t, 2> one_by_one{1, 1};
    anira_tensor_init_host(&single, data.data(), ANIRA_DTYPE_F32, 2, one_by_one.data());
    single.strides[1] = int64_t{1} << 62;
    EXPECT_TRUE(job_tensor::has_strides(single));
    EXPECT_EQ(job_tensor::strides_of(single)[0], 1);
    EXPECT_EQ(job_tensor::strides_of(single)[1], 1);
    anira_tensor column{};
    const std::array<int64_t, 2> four_by_one{4, 1};
    anira_tensor_init_host(&column, data.data(), ANIRA_DTYPE_F32, 2, four_by_one.data());
    column.strides[0] = 1;
    column.strides[1] = int64_t{1} << 62;
    EXPECT_EQ(job_tensor::strides_of(column)[0], 1);
    EXPECT_EQ(job_tensor::strides_of(column)[1], 1);
    EXPECT_TRUE(job_tensor::conforms(column, 0)) << "a column of one sample is packed";
    // Under ANIRA_TENSOR_PLANAR strides[0] is ignored, also when deciding whether strides are
    // given: {16, 0} are packed planes.
    anira_tensor planar_packed = planar;
    planar_packed.strides[0] = 16;
    planar_packed.strides[1] = 0;
    EXPECT_FALSE(job_tensor::has_strides(planar_packed));
    EXPECT_EQ(job_tensor::strides_of(planar_packed)[0], 0);
    EXPECT_EQ(job_tensor::strides_of(planar_packed)[1], 1);
}

// A tensor conforms (binds in place) when it is packed, not planar and its first element (memory
// plus byte_offset) sits on the alignment.
TEST(JobTensor, ConformingAndTheFirstElement) {
    alignas(64) std::array<float, 32> data{};
    const std::array<int64_t, 2> shape{1, 16};
    anira_tensor packed{};
    anira_tensor_init_host(&packed, data.data(), ANIRA_DTYPE_F32, 2, shape.data());
    EXPECT_TRUE(job_tensor::conforms(packed, 64));
    EXPECT_EQ(job_tensor::first_element(packed), data.data());
    anira_tensor explicit_packed = packed;
    explicit_packed.strides[0] = 16;
    explicit_packed.strides[1] = 1;
    EXPECT_TRUE(job_tensor::conforms(explicit_packed, 64)) << "the packed strides, spelled out";
    anira_tensor offset = packed;
    offset.byte_offset = sizeof(float);
    EXPECT_EQ(job_tensor::first_element(offset), data.data() + 1);
    EXPECT_FALSE(job_tensor::conforms(offset, 64)) << "off the boundary";
    EXPECT_TRUE(job_tensor::conforms(offset, 0)) << "no boundary asked";
    anira_tensor strided = packed;
    strided.strides[0] = 32;
    strided.strides[1] = 2;
    EXPECT_FALSE(job_tensor::conforms(strided, 64));
    const std::array<const void*, 1> planes{data.data()};
    anira_tensor planar{};
    anira_tensor_init_host_planar(&planar,
                                  static_cast<const void*>(planes.data()),
                                  1,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    EXPECT_FALSE(job_tensor::conforms(planar, 64));
}

// copy_box copies a box element by element between any two descriptions: strided into packed,
// planar into packed, packed into strided, and a box smaller than either tensor.
TEST(JobTensor, CopyBoxBetweenTheThreeDescriptions) {
    // Source [2, 3]: rows 0 1 2 / 10 11 12, as an interleaved buffer (strides {1, 2}).
    std::array<float, 6> interleaved{0, 10, 1, 11, 2, 12};
    const std::array<int64_t, 2> shape{2, 3};
    anira_tensor from{};
    anira_tensor_init_host(&from, interleaved.data(), ANIRA_DTYPE_F32, 2, shape.data());
    from.strides[0] = 1;
    from.strides[1] = 2;
    std::array<float, 6> packed_data{};
    anira_tensor packed{};
    anira_tensor_init_host(&packed, packed_data.data(), ANIRA_DTYPE_F32, 2, shape.data());
    job_tensor::copy_box(from, packed, shape.data(), sizeof(float));
    EXPECT_EQ(packed_data, (std::array<float, 6>{0, 1, 2, 10, 11, 12}));

    const std::array<float, 3> row0{5, 6, 7};
    const std::array<float, 3> row1{8, 9, 4};
    const std::array<const void*, 2> planes{row0.data(), row1.data()};
    anira_tensor planar{};
    anira_tensor_init_host_planar(&planar,
                                  static_cast<const void*>(planes.data()),
                                  2,
                                  ANIRA_DTYPE_F32,
                                  2,
                                  shape.data());
    job_tensor::copy_box(planar, packed, shape.data(), sizeof(float));
    EXPECT_EQ(packed_data, (std::array<float, 6>{5, 6, 7, 8, 9, 4}));

    std::array<float, 6> out{};
    anira_tensor to_strided{};
    anira_tensor_init_host(&to_strided, out.data(), ANIRA_DTYPE_F32, 2, shape.data());
    to_strided.strides[0] = 1;
    to_strided.strides[1] = 2;
    const std::array<int64_t, 2> box{2, 2};
    job_tensor::copy_box(packed, to_strided, box.data(), sizeof(float));
    EXPECT_EQ(out, (std::array<float, 6>{5, 8, 6, 9, 0, 0})) << "the box alone, the rest untouched";
}

// ---- a slot and its ticket --------------------------------------------------------------------

// A submit's slot goes CLAIMED, then QUEUED; a thread starts it RUNNING and ends it ENDED; the
// close frees it with the next generation, and its ticket is stale from then on. The counts follow
// every step.
TEST(JobTable, ATicketNamesItsJobFromSubmitToClose) {
    JobTable table = table_of(4);
    const std::optional<uint32_t> slot = table.claim();
    if (!slot.has_value()) { FAIL() << "no free slot"; }
    const anira_ticket ticket = table.ticket_of_claimed(slot.value());
    EXPECT_NE(ticket, ANIRA_TICKET_INVALID);
    EXPECT_EQ(JobTable::slot_of(ticket), slot.value());
    EXPECT_EQ(JobTable::generation_of(ticket), 1U);
    EXPECT_FALSE(table.open_word(ticket).has_value()) << "a claimed slot is no open job yet";
    table.publish(slot.value());
    EXPECT_EQ(state_of(table, ticket), static_cast<uint32_t>(JobState::Queued));
    ASSERT_TRUE(table.open_word(ticket).has_value());
    JobTable::Counts counts = table.counts();
    EXPECT_EQ(counts.m_submitted, 1U);
    EXPECT_EQ(counts.m_open, 1U);
    EXPECT_EQ(counts.m_pending, 1U);

    ASSERT_EQ(table.start(slot.value(), 1), JobTable::Start::Run);
    EXPECT_EQ(state_of(table, ticket), static_cast<uint32_t>(JobState::Running));
    EXPECT_EQ(table.start(slot.value(), 1), JobTable::Start::Gone) << "started once";
    table.end(slot.value(), ANIRA_TICKET_DONE);
    EXPECT_EQ(state_of(table, ticket), static_cast<uint32_t>(JobState::Ended));
    counts = table.counts();
    EXPECT_EQ(counts.m_pending, 0U);
    EXPECT_EQ(counts.m_done, 1U);
    EXPECT_EQ(counts.m_open, 1U) << "open until the close";

    EXPECT_EQ(table.close(ticket), ANIRA_OK);
    EXPECT_FALSE(table.open_word(ticket).has_value());
    EXPECT_EQ(table.close(ticket), ANIRA_ERROR_TICKET_STALE) << "a second close";
    EXPECT_EQ(table.cancel(ticket), ANIRA_ERROR_TICKET_STALE);
    EXPECT_EQ(table.counts().m_open, 0U);
    // The free stack hands the slot out again, at the next generation.
    const anira_ticket next = submit(table);
    EXPECT_EQ(JobTable::slot_of(next), slot.value());
    EXPECT_EQ(JobTable::generation_of(next), 2U);
    EXPECT_FALSE(table.open_word(ticket).has_value()) << "the old ticket names nothing";
}

// ---- end and close (#343) ----------------------------------------------------------------------

// The list of ended tickets: earliest end first, until the close; a ticket closed while pending is
// never listed; a full capacity says whether more followed.
TEST(JobTable, TheEndedListOrdersByEndAndDropsAClosedTicket) {
    JobTable table = table_of(6);
    const anira_ticket first = submit(table);
    const anira_ticket second = submit(table);
    const anira_ticket third = submit(table);
    const anira_ticket detached = submit(table);
    EXPECT_EQ(table.close(detached), ANIRA_OK) << "no host memory: detached";
    run(table, third);
    run(table, first);
    run(table, detached);
    run(table, second);
    EXPECT_EQ(table.count_ended(), 3U);
    std::array<anira_ticket, 4> listed{};
    JobTable::Ended found = table.ended(listed.data(), 4);
    EXPECT_EQ(found.m_written, 3U);
    EXPECT_FALSE(found.m_more);
    EXPECT_EQ(listed[0], third);
    EXPECT_EQ(listed[1], first);
    EXPECT_EQ(listed[2], second);
    found = table.ended(listed.data(), 2);
    EXPECT_EQ(found.m_written, 2U);
    EXPECT_TRUE(found.m_more);
    EXPECT_TRUE(table.any_ended());
    EXPECT_EQ(table.close(first), ANIRA_OK);
    found = table.ended(listed.data(), 4);
    EXPECT_EQ(found.m_written, 2U);
    EXPECT_EQ(listed[0], third);
    EXPECT_EQ(listed[1], second);
    EXPECT_EQ(table.close(third), ANIRA_OK);
    EXPECT_EQ(table.close(second), ANIRA_OK);
    EXPECT_FALSE(table.any_ended());
    EXPECT_EQ(table.ended(listed.data(), 4).m_written, 0U);
}

// A sleep reads the count of ends again behind its registration: a job that ends between a
// waiter's last look and its registration (the seam) posts nothing, since no waiter is registered
// yet, and the waiter sees the end at its second look instead of sleeping to its deadline.
TEST(JobTable, AnEndBetweenAWaitersLookAndItsRegistrationIsSeen) {
    JobTable table = table_of(2);
    const anira_ticket ticket = submit(table);
    ASSERT_EQ(table.start(JobTable::slot_of(ticket), JobTable::generation_of(ticket)),
              JobTable::Start::Run);
    struct Seam {
        JobTable* m_table;
        anira_ticket m_ticket;
        std::atomic<int> m_calls{0};
    };
    Seam seam{.m_table = &table, .m_ticket = ticket};
    JobTable::set_wait_seam(
        [](void* context) {
            auto& at = *static_cast<Seam*>(context);
            if (at.m_calls.fetch_add(1) == 0) {
                at.m_table->end(JobTable::slot_of(at.m_ticket), ANIRA_TICKET_DONE);
            }
        },
        &seam);
    const auto before = std::chrono::steady_clock::now();
    const bool ended = table.wait_for_end([&table] { return table.any_ended(); },
                                          before + std::chrono::seconds(10));
    const auto waited = std::chrono::steady_clock::now() - before;
    JobTable::set_wait_seam(nullptr, nullptr);
    EXPECT_TRUE(ended);
    EXPECT_EQ(seam.m_calls.load(), 1);
    EXPECT_LT(waited, std::chrono::seconds(5)) << "the sleep missed the end";
}

// Every waiter sleeps on a semaphore of its own: an end posts each one asleep, and no waiter takes
// another's post. Three waiters whose condition the end does not meet sleep beside one that waits
// for any end; the end wakes that one (a shared semaphore let a woken waiter take another's post,
// which then slept to the end of its sleep, 20 ms before its 10 s deadline). Repeated, so that the
// waiters wake in many orders. The bound tells a post from the sleep's end: half the deadline. A
// post that woke the waiter still leaves it to the scheduler, and on a runner whose cores spinning
// tests beside it hold (Windows CI: two stress tests of several spinning threads each ran over
// 100 s there), a woken waiter ran a second or more behind the end; no timed return of the wait
// comes before its sleep's end.
TEST(JobTable, AnEndWakesEveryWaiterAndNoneTakesAnothersPost) {
    using std::chrono::steady_clock;
    JobTable table = table_of(4);
    for (int round = 0; round < 20; ++round) {
        const anira_ticket ticket = submit(table);
        ASSERT_EQ(table.start(JobTable::slot_of(ticket), JobTable::generation_of(ticket)),
                  JobTable::Start::Run);
        std::atomic<bool> stop{false};
        std::vector<std::thread> others;
        others.reserve(3);
        for (int i = 0; i < 3; ++i) {
            others.emplace_back([&] {
                static_cast<void>(
                    table.wait_for_end([&stop] { return stop.load(); },
                                       steady_clock::now() + std::chrono::seconds(10)));
            });
        }
        std::thread reaper([&] {
            EXPECT_TRUE(table.wait_for_end([&table] { return table.any_ended(); },
                                           steady_clock::now() + std::chrono::seconds(10)));
        });
        // Every waiter past its spin and asleep, most of the time.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const auto ended = steady_clock::now();
        table.end(JobTable::slot_of(ticket), ANIRA_TICKET_DONE);
        reaper.join();
        EXPECT_LT(steady_clock::now() - ended, std::chrono::seconds(5))
            << "round " << round << ": the waiter slept to the end of its sleep";
        // The others: their condition met, and an end to wake them.
        stop.store(true);
        const anira_ticket wake = submit(table);
        run(table, wake);
        for (std::thread& other : others) { other.join(); }
        EXPECT_EQ(table.close(ticket), ANIRA_OK);
        EXPECT_EQ(table.close(wake), ANIRA_OK);
    }
}

// The list holds while jobs end and close on other threads (a smoke test of its two looks under
// ThreadSanitizer): every listing ends, and none names a ticket twice.
TEST(JobTable, TheEndedListHoldsWhileJobsEndAndClose) {
    JobTable table = table_of(16);
    std::atomic<bool> stop{false};
    std::thread runner([&] {
        while (!stop.load()) {
            const std::optional<uint32_t> slot = table.claim();
            if (!slot.has_value()) {
                std::this_thread::yield();
                continue;
            }
            const anira_ticket ticket = table.ticket_of_claimed(*slot);
            table.publish(*slot);
            run(table, ticket);
        }
    });
    std::thread closer([&] {
        std::array<anira_ticket, 16> listed{};
        while (!stop.load()) {
            const JobTable::Ended found = table.ended(listed.data(), 16);
            for (uint32_t i = 0; i < found.m_written; ++i) {
                const anira_status closed = table.close(listed.at(i));
                EXPECT_TRUE(closed == ANIRA_OK || closed == ANIRA_ERROR_TICKET_STALE) << closed;
            }
        }
    });
    std::atomic<int> duplicates{0};
    const auto look = [&] {
        std::array<anira_ticket, 16> listed{};
        for (int i = 0; i < 5000; ++i) {
            const JobTable::Ended found = table.ended(listed.data(), 16);
            std::set<anira_ticket> seen;
            for (uint32_t k = 0; k < found.m_written; ++k) {
                if (!seen.insert(listed.at(k)).second) { duplicates.fetch_add(1); }
            }
        }
    };
    std::thread first(look);
    std::thread second(look);
    first.join();
    second.join();
    stop.store(true);
    runner.join();
    closer.join();
    EXPECT_EQ(duplicates.load(), 0);
}

// A NEW job takes a new stream stamp and makes it the table's; a CONTINUE job takes the table's,
// a new one for the table's first job.
TEST(JobTable, AContinueJobTakesTheStreamOfTheLatestNewOne) {
    JobTable table = table_of(2);
    const uint64_t first = table.stream_for(true);
    EXPECT_NE(first, 0U);
    EXPECT_EQ(table.stream_for(true), first) << "the first job's stream, continued";
    const uint64_t renewed = table.stream_for(false);
    EXPECT_NE(renewed, first);
    EXPECT_EQ(table.stream_for(true), renewed);
    EXPECT_EQ(table.stream_for(true), renewed);
    EXPECT_NE(table.stream_for(false), renewed);
}

// A full table answers nothing; a slot that frees serves the next claim.
TEST(JobTable, AFullTableHandsOutNoSlot) {
    JobTable table = table_of(3);
    std::vector<anira_ticket> tickets;
    tickets.reserve(3);
    for (int i = 0; i < 3; ++i) { tickets.push_back(submit(table)); }
    EXPECT_FALSE(table.claim().has_value());
    std::set<uint32_t> slots;
    for (const anira_ticket ticket : tickets) { slots.insert(JobTable::slot_of(ticket)); }
    EXPECT_EQ(slots.size(), 3U) << "three slots";
    run(table, tickets[1]);
    EXPECT_FALSE(table.claim().has_value()) << "an ended ticket holds its slot until its close";
    ASSERT_EQ(table.close(tickets[1]), ANIRA_OK);
    const std::optional<uint32_t> slot = table.claim();
    if (!slot.has_value()) { FAIL() << "no free slot"; }
    EXPECT_EQ(slot.value(), JobTable::slot_of(tickets[1]));
}

// A claimed slot given back keeps its generation (no ticket of it was handed out); a published job
// taken back (its push failed) does too, and undoes the submit's counts, counted refused.
TEST(JobTable, ASlotGivenBackOrTakenBackKeepsItsGeneration) {
    JobTable table = table_of(1);
    std::optional<uint32_t> slot = table.claim();
    if (!slot.has_value()) { FAIL() << "no free slot"; }
    const anira_ticket first = table.ticket_of_claimed(slot.value());
    table.give_back(slot.value());
    slot = table.claim();
    if (!slot.has_value()) { FAIL() << "no free slot"; }
    EXPECT_EQ(table.ticket_of_claimed(slot.value()), first);
    table.publish(slot.value());
    EXPECT_EQ(table.counts().m_submitted, 1U);
    table.unpublish(slot.value());
    const JobTable::Counts counts = table.counts();
    EXPECT_EQ(counts.m_submitted, 0U);
    EXPECT_EQ(counts.m_open, 0U);
    EXPECT_EQ(counts.m_pending, 0U);
    EXPECT_EQ(counts.m_refused, 1U);
    EXPECT_FALSE(table.open_word(first).has_value());
    EXPECT_EQ(submit(table), first) << "the same ticket, never handed out before";
}

// ---- cancel and close against the run ---------------------------------------------------------

// A cancel before the start ends the job CANCELLED without a run; a cancel of a running job
// leaves it to end; a cancel of an ended one changes nothing.
TEST(JobTable, CancelStopsAJobOnlyBeforeItStarts) {
    JobTable table = table_of(3);
    const anira_ticket queued = submit(table);
    const anira_ticket running = submit(table);
    const anira_ticket ended = submit(table);
    run(table, ended);
    ASSERT_EQ(table.start(JobTable::slot_of(running), JobTable::generation_of(running)),
              JobTable::Start::Run);

    EXPECT_EQ(table.cancel(queued), ANIRA_OK);
    EXPECT_EQ(table.cancel(queued), ANIRA_OK) << "twice is once";
    EXPECT_EQ(table.start(JobTable::slot_of(queued), JobTable::generation_of(queued)),
              JobTable::Start::Cancelled);
    EXPECT_EQ(table.cancel(running), ANIRA_OK);
    EXPECT_EQ(state_of(table, running), static_cast<uint32_t>(JobState::Running));
    table.end(JobTable::slot_of(running), ANIRA_TICKET_DONE);
    EXPECT_EQ(table.cancel(ended), ANIRA_OK);
    EXPECT_EQ(table.record(JobTable::slot_of(ended)).m_status.load(), ANIRA_TICKET_DONE);
    EXPECT_EQ(table.cancel(ANIRA_TICKET_INVALID), ANIRA_ERROR_TICKET_STALE);
}

// The control thread's end of a queued job (end_unclaimed): CANCELLED with the error of its
// cause, a quiesce's ANIRA_ERROR_INVALID_STATE or a removal's ANIRA_ERROR_NOT_FOUND (#359), its
// ticket open and listed as ended, its slot freed at once where the host closed it while pending;
// nothing for a job whose every window a pick claimed or of another generation. pending_plan
// reads a pending job's plan slot alone.
TEST(JobTable, AControlThreadEndsAQueuedJobWithItsCause) {
    using anira::scheduler::JobError;
    JobTable table = table_of(4);
    const anira_ticket quiesced = submit_windows(table, 1);
    const anira_ticket removed = submit_windows(table, 1);
    const anira_ticket detached = submit_windows(table, 1);
    const anira_ticket running = submit_windows(table, 2);
    const auto slot_of = [](anira_ticket ticket) { return JobTable::slot_of(ticket); };
    const auto generation_of = [](anira_ticket ticket) { return JobTable::generation_of(ticket); };
    EXPECT_EQ(table.pending_plan(slot_of(removed), generation_of(removed)), nullptr)
        << "a job without a plan slot (a white-box submit)";
    EXPECT_EQ(table.pending_plan(slot_of(removed), generation_of(removed) + 1), nullptr);
    // The running job: a job of two windows whose both windows picks claimed (the claim of the last
    // one pops its reference), then the job started. A job of one window never claims in its
    // record: its pick pops its reference at once, so no removal or quiesce finds it on the ring.
    const auto chunk = chunk_of_nothing();
    ASSERT_EQ(table.claim_windows(slot_of(running), generation_of(running), *chunk).m_count, 1U);
    ASSERT_TRUE(table.claim_windows(slot_of(running), generation_of(running), *chunk).m_last);
    ASSERT_EQ(table.start(slot_of(running), generation_of(running)), JobTable::Start::Run);

    table.end_unclaimed(slot_of(quiesced), generation_of(quiesced), JobError::Quiesced, false);
    table.end_unclaimed(slot_of(removed), generation_of(removed), JobError::Removed, false);
    const auto error_of = [&table](anira_ticket ticket) {
        return static_cast<JobError>(table.record(JobTable::slot_of(ticket)).m_error.load());
    };
    const auto status_of = [&table](anira_ticket ticket) {
        return table.record(JobTable::slot_of(ticket)).m_error_status.load();
    };
    EXPECT_EQ(error_of(quiesced), JobError::Quiesced);
    EXPECT_EQ(status_of(quiesced), ANIRA_ERROR_INVALID_STATE);
    EXPECT_EQ(error_of(removed), JobError::Removed);
    EXPECT_EQ(status_of(removed), ANIRA_ERROR_NOT_FOUND);
    for (const anira_ticket ended : {quiesced, removed}) {
        EXPECT_EQ(state_of(table, ended), static_cast<uint32_t>(JobState::Ended));
        EXPECT_EQ(table.record(slot_of(ended)).m_status.load(), ANIRA_TICKET_CANCELLED);
    }
    std::array<anira_ticket, 4> listed{};
    const JobTable::Ended found = table.ended(listed.data(), 4);
    EXPECT_EQ(found.m_written, 2U);
    EXPECT_EQ(listed[0], quiesced);
    EXPECT_EQ(listed[1], removed);

    ASSERT_EQ(table.close(detached), ANIRA_OK);
    table.end_unclaimed(slot_of(detached), generation_of(detached), JobError::Removed, false);
    EXPECT_EQ(state_of(table, detached), static_cast<uint32_t>(JobState::Free))
        << "a ticket closed while pending frees at its end";

    table.end_unclaimed(slot_of(running), generation_of(running), JobError::Removed, true);
    EXPECT_EQ(state_of(table, running), static_cast<uint32_t>(JobState::Running))
        << "a job whose every window a pick claimed is its threads'";
    table.end_unclaimed(slot_of(removed), generation_of(removed), JobError::Quiesced, false);
    EXPECT_EQ(error_of(removed), JobError::Removed) << "an ended job is not ended twice";
    const JobTable::Counts counts = table.counts();
    EXPECT_EQ(counts.m_cancelled, 3U);
    EXPECT_EQ(counts.m_pending, 1U);
    table.end(slot_of(running), ANIRA_TICKET_DONE);
}

// A removal keeps a job's first cause, its ticket being open for the host to read (#359): a job
// the host cancelled while it was queued ends CANCELLED with the host's ANIRA_OK, one its submit
// found failed (an extension nothing consumes) FAILED with its own error, as the job's start would
// have ended each; the removal's NOT_FOUND is the cause of the jobs it is the first to end. A
// quiesce's tickets go stale with its call: it gives every queued job its own reason.
TEST(JobTable, ARemovalKeepsAJobsFirstCause) {
    using anira::scheduler::JobError;
    JobTable table = table_of(4);
    const anira_ticket cancelled = submit_windows(table, 1);
    const anira_ticket failed = submit_windows(table, 1);
    const anira_ticket quiesced = submit_windows(table, 1);
    for (const anira_ticket ticket : {failed, quiesced}) {
        anira::scheduler::JobRecord& record = table.record(JobTable::slot_of(ticket));
        record.m_error_status.store(ANIRA_ERROR_EXTENSION_UNCONSUMED);
        record.m_error.store(static_cast<uint32_t>(JobError::ExtensionUnconsumed));
    }
    ASSERT_EQ(table.cancel(cancelled), ANIRA_OK);
    for (const anira_ticket ticket : {cancelled, failed}) {
        table.end_unclaimed(JobTable::slot_of(ticket),
                            JobTable::generation_of(ticket),
                            JobError::Removed,
                            false);
    }
    table.end_unclaimed(JobTable::slot_of(quiesced),
                        JobTable::generation_of(quiesced),
                        JobError::Quiesced,
                        false);
    const auto& cancelled_record = table.record(JobTable::slot_of(cancelled));
    EXPECT_EQ(cancelled_record.m_status.load(), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(static_cast<JobError>(cancelled_record.m_error.load()), JobError::Cancelled);
    EXPECT_EQ(cancelled_record.m_error_status.load(), ANIRA_OK);
    const auto& failed_record = table.record(JobTable::slot_of(failed));
    EXPECT_EQ(failed_record.m_status.load(), ANIRA_TICKET_FAILED);
    EXPECT_EQ(static_cast<JobError>(failed_record.m_error.load()), JobError::ExtensionUnconsumed);
    EXPECT_EQ(failed_record.m_error_status.load(), ANIRA_ERROR_EXTENSION_UNCONSUMED);
    const auto& quiesced_record = table.record(JobTable::slot_of(quiesced));
    EXPECT_EQ(quiesced_record.m_status.load(), ANIRA_TICKET_CANCELLED);
    EXPECT_EQ(static_cast<JobError>(quiesced_record.m_error.load()), JobError::Quiesced);
    EXPECT_EQ(quiesced_record.m_error_status.load(), ANIRA_ERROR_INVALID_STATE);
    const JobTable::Counts counts = table.counts();
    EXPECT_EQ(counts.m_cancelled, 2U);
    EXPECT_EQ(counts.m_failed, 1U);
    EXPECT_EQ(counts.m_pending, 0U);
}

// A pending ticket closes as a detached one when its job borrows nothing: its end frees the slot.
// One whose job borrows host memory does not close until it has ended (D29).
TEST(JobTable, APendingTicketClosesOnlyWithoutHostMemory) {
    JobTable table = table_of(2);
    const anira_ticket borrowing = submit(table);
    table.record(JobTable::slot_of(borrowing)).m_borrows.store(true);
    EXPECT_EQ(table.close(borrowing), ANIRA_ERROR_INVALID_STATE);
    ASSERT_TRUE(table.open_word(borrowing).has_value());

    const anira_ticket detached = submit(table);
    EXPECT_EQ(table.close(detached), ANIRA_OK);
    EXPECT_FALSE(table.open_word(detached).has_value()) << "closed: stale for the host";
    EXPECT_FALSE(table.claim().has_value()) << "its slot counts until the job ends";
    run(table, detached);
    EXPECT_EQ(table.counts().m_open, 1U) << "the end freed the detached slot";
    const std::optional<uint32_t> slot = table.claim();
    if (!slot.has_value()) { FAIL() << "no free slot"; }
    EXPECT_EQ(slot.value(), JobTable::slot_of(detached));
    EXPECT_EQ(JobTable::generation_of(table.ticket_of_claimed(slot.value())), 2U);
}

// ---- the generations --------------------------------------------------------------------------

// A slot's generation wraps from 0xffff to 1, never 0, so no ticket is ANIRA_TICKET_INVALID.
TEST(JobTable, TheGenerationWrapsPastZero) {
    JobTable table = table_of(1, 0xfffe);
    for (const uint32_t expected : {0xfffeU, 0xffffU, 1U, 2U}) {
        const anira_ticket ticket = submit(table);
        EXPECT_NE(ticket, ANIRA_TICKET_INVALID);
        EXPECT_EQ(JobTable::generation_of(ticket), expected);
        run(table, ticket);
        ASSERT_EQ(table.close(ticket), ANIRA_OK);
    }
    EXPECT_EQ(JobTable::next_generation(0xffff), 1U);
    EXPECT_EQ(table_of(1, 0).ticket_of_claimed(0) >> 16, 1U) << "0 reads 1";
}

// The handler's next table starts past every generation this one handed out: the slot moved on
// farthest decides, the cycle skipping 0.
TEST(JobTable, TheNextTableStartsPastEveryGenerationHandedOut) {
    const JobTable fresh = table_of(4, 7);
    EXPECT_EQ(fresh.first_generation_after(), 8U) << "nothing moved: one past the first";

    JobTable table = table_of(4, 7);
    // The lowest slot moves on three times, the next once.
    for (int i = 0; i < 3; ++i) {
        const anira_ticket ticket = submit(table);
        run(table, ticket);
        ASSERT_EQ(table.close(ticket), ANIRA_OK);
    }
    const anira_ticket held = submit(table);  // slot 0 at generation 10, open
    const anira_ticket other = submit(table);
    run(table, other);
    ASSERT_EQ(table.close(other), ANIRA_OK);
    EXPECT_EQ(JobTable::generation_of(held), 10U);
    EXPECT_EQ(table.first_generation_after(), 11U);

    JobTable wrapping = table_of(2, 0xffff);
    const anira_ticket last = submit(wrapping);
    run(wrapping, last);
    ASSERT_EQ(wrapping.close(last), ANIRA_OK);  // slot 0 at generation 1
    EXPECT_EQ(wrapping.first_generation_after(), 2U);
}

// ---- the Static store's claim -----------------------------------------------------------------

// One thread at a time holds a slot's claim; the claims of two slots are apart.
TEST(JobTable, AStoreClaimIsOneThreadsAtATime) {
    JobForm form;
    form.m_inputs.resize(2);
    JobTable table(std::move(form), 2, 4, 1);
    std::atomic<int> inside{0};
    std::atomic<bool> overlap{false};
    std::vector<std::thread> threads;
    threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                const JobTable::StoreClaim claim(table, 0);
                if (inside.fetch_add(1) != 0) { overlap.store(true); }
                const JobTable::StoreClaim other(table, 1);  // another slot's: no wait on ours
                inside.fetch_sub(1);
            }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
    EXPECT_FALSE(overlap.load());
}

// ---- under several threads --------------------------------------------------------------------

// Submitters claim and publish, runners start and end, closers close, pollers read the open words,
// all at once: every job ends exactly once, every slot comes back, and the counts add up.
TEST(JobTable, TheTableHoldsUnderSeveralThreads) {
    constexpr uint32_t k_slots = 8;
    constexpr int k_jobs_per_submitter = 3000;
    constexpr int k_submitters = 3;
    JobTable table = table_of(k_slots);
    std::atomic<int> submitted{0};
    std::atomic<int> ended{0};
    std::atomic<bool> done{false};
    // The submitted tickets, handed to the runners in a ring of their own.
    std::vector<std::atomic<anira_ticket>> queue(static_cast<size_t>(k_slots) * 2);
    for (std::atomic<anira_ticket>& entry : queue) { entry.store(ANIRA_TICKET_INVALID); }
    std::vector<std::atomic<anira_ticket>> ended_queue(static_cast<size_t>(k_slots) * 2);
    for (std::atomic<anira_ticket>& entry : ended_queue) { entry.store(ANIRA_TICKET_INVALID); }

    std::vector<std::thread> threads;
    threads.reserve(k_submitters + 3);
    for (int s = 0; s < k_submitters; ++s) {
        threads.emplace_back([&] {
            for (int i = 0; i < k_jobs_per_submitter;) {
                const std::optional<uint32_t> slot = table.claim();
                if (!slot.has_value()) {
                    std::this_thread::yield();
                    continue;
                }
                const anira_ticket ticket = table.ticket_of_claimed(slot.value());
                table.publish(slot.value());
                // Each slot's ticket goes to the slot's own place: one open ticket per slot.
                queue[slot.value()].store(ticket, std::memory_order::release);
                submitted.fetch_add(1);
                ++i;
            }
        });
    }
    // The runner: starts and ends whatever is queued, a cancelled one too.
    threads.emplace_back([&] {
        while (ended.load() < k_submitters * k_jobs_per_submitter) {
            for (uint32_t slot = 0; slot < k_slots; ++slot) {
                const anira_ticket ticket = queue[slot].exchange(ANIRA_TICKET_INVALID);
                if (ticket == ANIRA_TICKET_INVALID) { continue; }
                switch (table.start(slot, JobTable::generation_of(ticket))) {
                    case JobTable::Start::Run: table.end(slot, ANIRA_TICKET_DONE); break;
                    case JobTable::Start::Cancelled: table.end(slot, ANIRA_TICKET_CANCELLED); break;
                    case JobTable::Start::Gone: ADD_FAILURE() << "a queued job gone"; break;
                }
                ended_queue[slot].store(ticket, std::memory_order::release);
                ended.fetch_add(1);
            }
        }
    });
    // The closer: closes every ended ticket, cancels now and then before.
    threads.emplace_back([&] {
        int closed = 0;
        while (closed < k_submitters * k_jobs_per_submitter) {
            for (uint32_t slot = 0; slot < k_slots; ++slot) {
                const anira_ticket ticket = ended_queue[slot].exchange(ANIRA_TICKET_INVALID);
                if (ticket == ANIRA_TICKET_INVALID) { continue; }
                EXPECT_EQ(table.cancel(ticket), ANIRA_OK);
                EXPECT_EQ(table.close(ticket), ANIRA_OK);
                EXPECT_EQ(table.close(ticket), ANIRA_ERROR_TICKET_STALE);
                ++closed;
            }
        }
        done.store(true);
    });
    // The poller: an open word it reads always names a state past CLAIMED.
    threads.emplace_back([&] {
        while (!done.load()) {
            for (uint32_t slot = 0; slot < k_slots; ++slot) {
                const uint32_t word = table.record(slot).m_word.load(std::memory_order::acquire);
                const anira_ticket ticket = (JobTable::generation_of_word(word) << 16) | slot;
                if (const std::optional<uint32_t> open = table.open_word(ticket)) {
                    const uint32_t state = JobTable::state_of(*open);
                    EXPECT_GE(state, static_cast<uint32_t>(JobState::Queued));
                    EXPECT_LE(state, static_cast<uint32_t>(JobState::Ended));
                }
            }
        }
    });
    for (std::thread& thread : threads) { thread.join(); }
    const JobTable::Counts counts = table.counts();
    const auto total = static_cast<uint32_t>(k_submitters * k_jobs_per_submitter);
    EXPECT_EQ(counts.m_submitted, total);
    EXPECT_EQ(counts.m_open, 0U);
    EXPECT_EQ(counts.m_pending, 0U);
    EXPECT_EQ(counts.m_done + counts.m_cancelled, total);
    for (uint32_t i = 0; i < k_slots; ++i) {
        EXPECT_TRUE(table.claim().has_value()) << "every slot came back";
    }
}

// ============================================================================================
// Windows (#346)
// ============================================================================================

// The windows of a job are claimed one at a time, in order; the claim of the last one says so
// (its pick pops the job's reference), and a claim behind it, or of a stale reference, takes
// nothing. Each claim marks its chunk with the ticket and the window.
TEST(JobTable, TheWindowsOfAJobAreClaimedInOrder) {
    JobTable table = table_of(2);
    const auto chunk = chunk_of_nothing();
    const anira_ticket ticket = submit_windows(table, 3);
    const uint32_t slot = JobTable::slot_of(ticket);
    const uint32_t generation = JobTable::generation_of(ticket);
    for (uint32_t window = 0; window < 3; ++window) {
        const anira::scheduler::WindowClaim claim = table.claim_windows(slot, generation, *chunk);
        EXPECT_EQ(claim.m_first, window);
        EXPECT_EQ(claim.m_count, 1U);
        EXPECT_EQ(claim.m_last, window == 2);
        EXPECT_EQ(chunk->m_job_window.load(), (uint64_t{ticket} << 32U) | window);
    }
    EXPECT_EQ(table.claim_windows(slot, generation, *chunk).m_count, 0U) << "none left";
    EXPECT_EQ(table.claim_windows(slot, generation + 1, *chunk).m_count, 0U) << "a stale one";
}

// The run list's look at a head of several windows (windows_left): a job with a window no pick
// claimed may start; one whose last window a pick claimed (and pops) may not, nor a stale
// reference.
TEST(JobTable, AJobWhoseLastWindowIsClaimedHasNoWindowLeft) {
    JobTable table = table_of(2);
    const auto chunk = chunk_of_nothing();
    const anira_ticket ticket = submit_windows(table, 2);
    const uint32_t slot = JobTable::slot_of(ticket);
    const uint32_t generation = JobTable::generation_of(ticket);
    EXPECT_TRUE(table.windows_left(slot, generation));
    EXPECT_FALSE(table.windows_left(slot, generation + 1)) << "a stale reference";
    EXPECT_EQ(table.claim_windows(slot, generation, *chunk).m_count, 1U);
    EXPECT_TRUE(table.windows_left(slot, generation));
    EXPECT_TRUE(table.claim_windows(slot, generation, *chunk).m_last);
    EXPECT_FALSE(table.windows_left(slot, generation));
}

// A pick that finds the job cancelled claims every window left at once (each skipped by its run).
TEST(JobTable, ACancelledJobsWindowsLeftAreClaimedAtOnce) {
    JobTable table = table_of(2);
    const auto chunk = chunk_of_nothing();
    const anira_ticket ticket = submit_windows(table, 5);
    const uint32_t slot = JobTable::slot_of(ticket);
    const uint32_t generation = JobTable::generation_of(ticket);
    EXPECT_EQ(table.claim_windows(slot, generation, *chunk).m_count, 1U);
    ASSERT_EQ(table.cancel(ticket), ANIRA_OK);
    const anira::scheduler::WindowClaim cut = table.claim_windows(slot, generation, *chunk);
    EXPECT_EQ(cut.m_first, 1U);
    EXPECT_EQ(cut.m_count, 4U);
    EXPECT_TRUE(cut.m_last);
}

// Under ANIRA_LATE_DROP a claim that finds the job past its deadline claims every window left at
// once (each skipped by its run, #354); a job within its deadline, one without one, and every job
// under ANIRA_LATE_FINISH have their windows claimed one at a time.
TEST(JobTable, ADroppedJobsWindowsLeftAreClaimedAtOnce) {
    for (const anira_late_policy on_late : {ANIRA_LATE_DROP, ANIRA_LATE_FINISH}) {
        SCOPED_TRACE(on_late);
        JobTable table(JobForm{.m_on_late = on_late}, 1, 4, 1);
        const auto chunk = chunk_of_nothing();
        for (const double deadline : {-1.0, anira_now_ms() + 60000.0, 0.0}) {
            SCOPED_TRACE(deadline);
            const anira_ticket ticket = submit_windows(table, 4);
            const uint32_t slot = JobTable::slot_of(ticket);
            const uint32_t generation = JobTable::generation_of(ticket);
            // The first window claimed within the job's time; then its deadline is `deadline`.
            table.record(slot).m_deadline_ms.store(-1.0);
            EXPECT_EQ(table.claim_windows(slot, generation, *chunk).m_count, 1U);
            table.record(slot).m_deadline_ms.store(deadline);
            const anira::scheduler::WindowClaim next =
                table.claim_windows(slot, generation, *chunk);
            const bool dropped = on_late == ANIRA_LATE_DROP && deadline == 0.0;
            EXPECT_EQ(next.m_first, 1U);
            EXPECT_EQ(next.m_count, dropped ? 3U : 1U);
            EXPECT_EQ(next.m_last, dropped);
        }
    }
}

// Under ANIRA_LATE_DROP the claim of a job's window 0 is its admission (#355): a job whose plan's
// figure says it would end past its deadline (now + figure * ceil(windows / parallel)) has every
// window claimed at once, each skipped by its run; one that would end within it, one without a
// figure, and every job under ANIRA_LATE_FINISH claim one window, and the claim of a later window
// never estimates again.
TEST(JobTable, AJobAdmissionRefusesAtWindow0IsClaimedWhole) {
    for (const anira_late_policy on_late : {ANIRA_LATE_DROP, ANIRA_LATE_FINISH}) {
        for (const uint32_t parallel : {1U, 2U}) {
            SCOPED_TRACE(testing::Message() << on_late << " parallel " << parallel);
            JobTable table(JobForm{.m_on_late = on_late}, parallel, 8, 1);
            const auto chunk = chunk_of_nothing();
            // 4 windows of a 1000 ms figure: 4 s at parallel 1, 2 s at parallel 2.
            struct Case {
                double m_figure_ms;
                double m_ahead_ms;  ///< the deadline, from now
                bool m_refused_alone;
                bool m_refused_two;
            };
            for (const Case job : {Case{.m_figure_ms = -1.0,
                                        .m_ahead_ms = 1000.0,
                                        .m_refused_alone = false,
                                        .m_refused_two = false},
                                   Case{.m_figure_ms = 1000.0,
                                        .m_ahead_ms = 3000.0,
                                        .m_refused_alone = true,
                                        .m_refused_two = false},
                                   Case{.m_figure_ms = 1000.0,
                                        .m_ahead_ms = 1000.0,
                                        .m_refused_alone = true,
                                        .m_refused_two = true},
                                   Case{.m_figure_ms = 1000.0,
                                        .m_ahead_ms = 60000.0,
                                        .m_refused_alone = false,
                                        .m_refused_two = false}}) {
                SCOPED_TRACE(testing::Message() << job.m_figure_ms << " ms, " << job.m_ahead_ms);
                const anira_ticket ticket = submit_windows(table, 4);
                const uint32_t slot = JobTable::slot_of(ticket);
                const uint32_t generation = JobTable::generation_of(ticket);
                table.record(slot).m_figure_ms.store(job.m_figure_ms);
                table.record(slot).m_deadline_ms.store(anira_now_ms() + job.m_ahead_ms);
                const bool refused = on_late == ANIRA_LATE_DROP &&
                                     (parallel == 1 ? job.m_refused_alone : job.m_refused_two);
                const anira::scheduler::WindowClaim first =
                    table.claim_windows(slot, generation, *chunk);
                EXPECT_EQ(first.m_first, 0U);
                EXPECT_EQ(first.m_count, refused ? 4U : 1U);
                EXPECT_EQ(first.m_last, refused);
                if (refused) { continue; }
                // Admitted: a later claim does not estimate again, whatever the figure says now.
                table.record(slot).m_figure_ms.store(1.0e9);
                EXPECT_EQ(table.claim_windows(slot, generation, *chunk).m_count, 1U);
            }
        }
    }
}

// The done prefix of a running job: the windows claimed, at most the smallest window a chunk
// still runs, at most the smallest that did not complete; a job none of whose windows a pick
// claimed has none, and a quiesce that finds none claimed ends it CANCELLED at once, without a
// wake; one with a window claimed is left to that window's run.
TEST(JobTable, TheDonePrefixAndAQuiesce) {
    JobTable table = table_of(2);
    const auto first = chunk_of_nothing();
    const std::vector<std::shared_ptr<anira::SessionElement::ThreadSafeStruct>> pool{
        std::shared_ptr<anira::SessionElement::ThreadSafeStruct>(chunk_of_nothing())};
    const anira_ticket ticket = submit_windows(table, 4);
    const uint32_t slot = JobTable::slot_of(ticket);
    const uint32_t generation = JobTable::generation_of(ticket);
    EXPECT_EQ(table.windows_in_order(slot, pool), 0U);
    ASSERT_EQ(table.claim_windows(slot, generation, *pool.front()).m_count, 1U);
    ASSERT_EQ(table.claim_windows(slot, generation, *first).m_count, 1U);
    EXPECT_EQ(table.windows_in_order(slot, pool), 0U) << "window 0 still runs in the pool";
    pool.front()->m_job_window.store(anira::SessionElement::ThreadSafeStruct::k_no_job_window);
    EXPECT_EQ(table.windows_in_order(slot, pool), 2U) << "both claimed windows ended";

    // A quiesce: the windows left (2 and 3) end skipped; window 1 is not ended, so the job is
    // left to it.
    table.end_unclaimed(slot, generation, anira::scheduler::JobError::Quiesced, true);
    EXPECT_EQ(state_of(table, ticket), static_cast<uint32_t>(JobState::Queued));
    EXPECT_EQ(table.windows_in_order(slot, pool), 2U) << "the skipped windows end the prefix";

    // A job none of whose windows a pick claimed ends at the quiesce.
    const anira_ticket untouched = submit_windows(table, 3);
    table.end_unclaimed(JobTable::slot_of(untouched),
                        JobTable::generation_of(untouched),
                        anira::scheduler::JobError::Quiesced,
                        true);
    EXPECT_EQ(state_of(table, untouched), static_cast<uint32_t>(JobState::Ended));
    EXPECT_EQ(table.record(JobTable::slot_of(untouched)).m_status.load(),
              static_cast<uint32_t>(ANIRA_TICKET_CANCELLED));
}

// A running job of one window is never on its session's ring (its pick pops its reference before
// it runs), and it claims nothing in its record, so end_unclaimed would read it as unclaimed and
// end it twice: told the reference is of one window, it refuses a running job (an assertion in a
// debug build, which a death test checks where googletest has them: not on iOS, whose simulator
// legs build this binary too), and the job runs on.
#ifdef GTEST_HAS_DEATH_TEST
/// The death-test style for one scope, the one before restored at its end (a failed ASSERT
/// returns early, too): a later death test of the binary runs in the style it was given.
class DeathTestStyle {
public:
    explicit DeathTestStyle(const char* style) : m_before(GTEST_FLAG_GET(death_test_style)) {
        GTEST_FLAG_SET(death_test_style, style);
    }
    ~DeathTestStyle() { GTEST_FLAG_SET(death_test_style, m_before); }
    DeathTestStyle(const DeathTestStyle&) = delete;
    DeathTestStyle& operator=(const DeathTestStyle&) = delete;
    DeathTestStyle(DeathTestStyle&&) = delete;
    DeathTestStyle& operator=(DeathTestStyle&&) = delete;

private:
    std::string m_before;
};

TEST(JobTableDeathTest, EndUnclaimedRefusesARunningJobOfOneWindow) {
    using anira::scheduler::JobError;
    // The threadsafe style off Windows alone, as test/abi/test_Handles.cpp's death test sets it.
#ifndef _WIN32
    const DeathTestStyle threadsafe("threadsafe");
#endif
    JobTable table = table_of(2);
    const anira_ticket running = submit_windows(table, 1);
    ASSERT_EQ(table.start(JobTable::slot_of(running), JobTable::generation_of(running)),
              JobTable::Start::Run);
    EXPECT_DEBUG_DEATH(table.end_unclaimed(JobTable::slot_of(running),
                                           JobTable::generation_of(running),
                                           JobError::Removed,
                                           false),
                       "a running job of one window");
    EXPECT_EQ(state_of(table, running), static_cast<uint32_t>(JobState::Running));
    EXPECT_EQ(table.counts().m_pending, 1U) << "nothing ended";
    table.end(JobTable::slot_of(running), ANIRA_TICKET_DONE);
}
#endif

// A removal of a job of several windows that a pick partly claimed (#346 beside #359): the windows
// no pick claimed are cut at once, the gap at the first of them, and the job, with a window in
// flight, is left to that window's run, which ends it CANCELLED with the removal's NOT_FOUND
// (JobTable::end_job, behind the last window); a pending job's plan slot is still read
// (pending_plan, the withdrawal's look: the job is running). A job the host cancelled before keeps
// the host's cancel (cut: CANCELLED with ANIRA_OK at its end), one with a failure its failure.
TEST(JobTable, ARemovalCutsTheWindowsOfAPartlyClaimedJob) {
    using anira::scheduler::JobError;
    JobTable table = table_of(4);
    const auto chunk = chunk_of_nothing();
    const auto slot_of = [](anira_ticket ticket) { return JobTable::slot_of(ticket); };
    const auto generation_of = [](anira_ticket ticket) { return JobTable::generation_of(ticket); };
    const anira_ticket removed = submit_windows(table, 3);
    const anira_ticket cancelled = submit_windows(table, 3);
    const anira_ticket failed = submit_windows(table, 3);
    for (const anira_ticket ticket : {removed, cancelled, failed}) {
        ASSERT_EQ(table.claim_windows(slot_of(ticket), generation_of(ticket), *chunk).m_count, 1U);
        ASSERT_EQ(table.start(slot_of(ticket), generation_of(ticket)), JobTable::Start::Run);
    }
    ASSERT_EQ(table.cancel(cancelled), ANIRA_OK);
    anira::scheduler::JobRecord& failure = table.record(slot_of(failed));
    failure.m_error_status.store(ANIRA_ERROR_INTERNAL);
    failure.m_error.store(static_cast<uint32_t>(JobError::Phase));

    for (const anira_ticket ticket : {removed, cancelled, failed}) {
        table.end_unclaimed(slot_of(ticket), generation_of(ticket), JobError::Removed, true);
        const anira::scheduler::JobRecord& record = table.record(slot_of(ticket));
        EXPECT_FALSE(table.windows_left(slot_of(ticket), generation_of(ticket)))
            << "the windows left are claimed: no pick takes one";
        EXPECT_EQ(record.m_first_gap.load(), 1U) << "the cut starts behind the window claimed";
        EXPECT_EQ(state_of(table, ticket), static_cast<uint32_t>(JobState::Running))
            << "a window in flight ends the job";
        EXPECT_EQ(record.m_status.load(), static_cast<uint32_t>(ANIRA_TICKET_PENDING));
    }
    const auto error_of = [&table](anira_ticket ticket) {
        return static_cast<JobError>(table.record(JobTable::slot_of(ticket)).m_error.load());
    };
    EXPECT_EQ(error_of(removed), JobError::Removed);
    EXPECT_EQ(table.record(slot_of(removed)).m_error_status.load(), ANIRA_ERROR_NOT_FOUND);
    EXPECT_EQ(error_of(cancelled), JobError::None) << "the host's cancel stands";
    EXPECT_TRUE(table.record(slot_of(cancelled)).m_cut.load()) << "cut: CANCELLED with ANIRA_OK";
    EXPECT_EQ(error_of(failed), JobError::Phase) << "a failure stands";
    EXPECT_EQ(table.record(slot_of(failed)).m_error_status.load(), ANIRA_ERROR_INTERNAL);
    EXPECT_EQ(table.counts().m_pending, 3U);

    // A second removal (or a quiesce) finds every window claimed: nothing changes.
    table.end_unclaimed(slot_of(removed), generation_of(removed), JobError::Quiesced, true);
    EXPECT_EQ(error_of(removed), JobError::Removed);
    for (const anira_ticket ticket : {removed, cancelled, failed}) {
        table.end(slot_of(ticket), ANIRA_TICKET_CANCELLED);
    }
}

namespace {

/// A withdrawal that takes the reference of one ticket slot off the ring and cuts its job as Core's
/// withdrawal of a removed plan's jobs does (end_unclaimed, Removed); every other one it keeps.
struct WithdrawSlot {
    JobTable* m_table = nullptr;
    uint32_t m_slot = 0;

    static bool withdrawn(void* context, const anira::scheduler::ChunkRef& ref) noexcept {
        auto& self = *static_cast<WithdrawSlot*>(context);
        if (ref.m_entry != self.m_slot) { return false; }
        self.m_table->end_unclaimed(ref.m_entry,
                                    ref.generation(),
                                    anira::scheduler::JobError::Removed,
                                    ref.several_windows());
        return true;
    }
};

}  // namespace

// A withdrawal that keeps a job of several windows partly claimed at the ring's head and takes the
// reference behind it moves the kept head up into the position it took (in-place compaction,
// #359): the next pick reads the moved head whole (its job, its generation, its flag), proves it
// the head's (Actor::still_head) and claims the job's next window from its record, whose claims
// the move left as they were; the claim of the last window pops it (#346 beside #359).
TEST(JobTable, AWithdrawalMovesAPartlyClaimedHeadItKeeps) {
    using anira::scheduler::ChunkRef;
    JobTable table = table_of(4);
    anira::scheduler::Actor actor;
    actor.prepare(8, 50, false, /*multi_producer=*/true);
    const auto chunk = chunk_of_nothing();
    const anira_ticket kept = submit_windows(table, 2);
    const anira_ticket removed = submit_windows(table, 1);
    const uint32_t kept_slot = JobTable::slot_of(kept);
    const uint32_t kept_generation = JobTable::generation_of(kept);
    ASSERT_TRUE(actor.push_shared(
        ChunkRef{.m_entry = kept_slot,
                 .m_offer = ChunkRef::k_job | ChunkRef::k_several_windows | kept_generation}));
    ASSERT_TRUE(
        actor.push_shared(ChunkRef{.m_entry = JobTable::slot_of(removed),
                                   .m_offer = ChunkRef::k_job | JobTable::generation_of(removed)}));

    // A pick's claim of the kept job's window 0: its reference stays at the head.
    uint64_t head = 0;
    ChunkRef ref;
    ASSERT_TRUE(actor.peek(head, ref));
    ASSERT_EQ(ref.m_entry, kept_slot);
    ASSERT_TRUE(actor.still_head(head));
    const anira::scheduler::WindowClaim first =
        table.claim_windows(kept_slot, kept_generation, *chunk);
    ASSERT_EQ(first.m_count, 1U);
    ASSERT_FALSE(first.m_last);

    // The withdrawal takes the removed job behind it: the kept head moves up one position.
    WithdrawSlot withdrawal{.m_table = &table, .m_slot = JobTable::slot_of(removed)};
    EXPECT_EQ(actor.withdraw(&WithdrawSlot::withdrawn, &withdrawal), 1U);
    EXPECT_EQ(actor.size(), 1U);
    EXPECT_EQ(state_of(table, removed), static_cast<uint32_t>(JobState::Ended));
    EXPECT_EQ(table.record(JobTable::slot_of(removed)).m_status.load(),
              static_cast<uint32_t>(ANIRA_TICKET_CANCELLED));

    // The next pick: the moved head, read whole, its next window claimed there, which pops it.
    uint64_t moved = 0;
    ChunkRef next;
    ASSERT_TRUE(actor.peek(moved, next));
    EXPECT_EQ(moved, head + 1) << "the kept head moved into the position the withdrawal took";
    EXPECT_EQ(next.m_entry, kept_slot);
    EXPECT_TRUE(next.several_windows());
    EXPECT_EQ(next.generation(), kept_generation);
    ASSERT_TRUE(actor.still_head(moved));
    const anira::scheduler::WindowClaim last =
        table.claim_windows(kept_slot, kept_generation, *chunk);
    EXPECT_EQ(last.m_first, 1U) << "the claims the move left as they were";
    EXPECT_EQ(last.m_count, 1U);
    EXPECT_TRUE(last.m_last);
    EXPECT_TRUE(actor.pop(moved));
    EXPECT_FALSE(actor.peek(moved, next)) << "the ring is empty";
    table.end(kept_slot, ANIRA_TICKET_DONE);
}
