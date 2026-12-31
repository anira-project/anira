// The loss of an Async handler's continued stream (src/scheduler/JobStream.h, #351), white-box:
// one job reports each loss, never one ahead of the lost job's windows nor one of another stream;
// losses of one stream before a report make one report, and a loss ahead of a report (a job ahead
// of the reporter that ended behind it) is part of it; the windows' indices and the streams'
// epochs (31 bits) wrap, and a report covers no loss past its horizon. The stream itself:
// test/abi/test_JobWindows.cpp (AbiJobStream), a removal: test/abi/test_JobVariantChange.cpp.

#include <gtest/gtest.h>

#include <cstdint>

#include "scheduler/JobStream.h"
#include "scheduler/JobTable.h"

namespace {

using anira::scheduler::JobForm;
using anira::scheduler::JobStream;

/// The last stream epoch: the loss word holds 31 bits of it.
constexpr uint32_t k_last_epoch = 0x7FFF'FFFFU;

}  // namespace

// The loss of a job whose windows end at the stream's window 6 (stream 1): a job ahead of it (its
// windows from 2) does not report it, nor a job of another stream; the first job at or behind it
// does, and once.
TEST(JobStream, OneJobAtOrBehindTheLostOneReportsALoss) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    EXPECT_FALSE(stream.take_loss(1, 0)) << "no loss";
    stream.note_loss(1, 6);
    EXPECT_FALSE(stream.take_loss(1, 2)) << "a job ahead of the lost one";
    EXPECT_FALSE(stream.take_loss(2, 6)) << "a job of another stream";
    EXPECT_TRUE(stream.take_loss(1, 6)) << "the job right behind it";
    EXPECT_FALSE(stream.take_loss(1, 6)) << "one report per loss";
    stream.note_loss(1, 10);
    EXPECT_TRUE(stream.take_loss(1, 14)) << "a later loss: a job further behind";
}

// Two losses of one stream before a report: the one further on covers the other, and a job
// behind both reports them once; one between them reports nothing. A loss noted late, ahead of the
// one waiting, changes nothing.
TEST(JobStream, ALossFurtherOnCoversAnEarlierOne) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    stream.note_loss(1, 4);
    stream.note_loss(1, 9);
    EXPECT_FALSE(stream.take_loss(1, 4)) << "between the two";
    stream.note_loss(1, 6);
    EXPECT_TRUE(stream.take_loss(1, 9));
    EXPECT_FALSE(stream.take_loss(1, 12));
}

// A loss of another stream replaces the one waiting: its stream's job reports it, the replaced
// one's reports nothing.
TEST(JobStream, ALossOfAnotherStreamReplacesTheOneWaiting) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    stream.note_loss(1, 4);
    stream.note_loss(2, 3);
    EXPECT_FALSE(stream.take_loss(1, 4));
    EXPECT_TRUE(stream.take_loss(2, 3));
    stream.note_loss(2, 8);
    stream.note_loss(1, 12);
    EXPECT_TRUE(stream.take_loss(1, 12)) << "an older stream's loss noted later replaces it too";
    EXPECT_FALSE(stream.take_loss(2, 8));
}

// The windows' indices are modulo 2^32 (anira_ticket_info.sequence), and so are the streams'
// epochs: a job past the wrap of its stream's windows is behind a loss below it, and a stream
// whose epoch passed the wrap reports its losses as every other does.
TEST(JobStream, ALossSurvivesTheWrapOfTheWindowsAndTheEpochs) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    stream.note_loss(k_last_epoch, UINT32_MAX - 1);
    EXPECT_FALSE(stream.take_loss(k_last_epoch, UINT32_MAX - 3)) << "ahead of it";
    EXPECT_TRUE(stream.take_loss(k_last_epoch, 2)) << "behind it, past the windows' wrap";
    stream.note_loss(1, 3);
    EXPECT_TRUE(stream.take_loss(1, 3)) << "a stream past the epochs' wrap";
    stream.note_loss(k_last_epoch, 5);
    stream.note_loss(k_last_epoch, 3);
    EXPECT_FALSE(stream.take_loss(k_last_epoch, 4)) << "the loss at 5 covers the one at 3";
    EXPECT_TRUE(stream.take_loss(k_last_epoch, 5));
}

// A report covers a loss ahead of it (the review of #349's lane-end merge, S1): in a session whose
// windows run in parallel, a job ahead of the reporter may end behind the report, and its loss is
// part of the break already reported, so no later job reports it again; a loss behind the
// reporter is a new one, which the next job reports.
TEST(JobStream, AReportCoversALossAheadOfIt) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    stream.note_loss(1, 9);
    EXPECT_TRUE(stream.take_loss(1, 9)) << "the job behind the loss reports it";
    stream.note_loss(1, 4);
    EXPECT_FALSE(stream.take_loss(1, 14)) << "a loss ahead of the reporter, noted behind it";
    stream.note_loss(1, 12);
    EXPECT_FALSE(stream.take_loss(1, 10)) << "a job ahead of the new loss";
    EXPECT_TRUE(stream.take_loss(1, 14)) << "a loss behind the reporter is a new break";
    stream.note_loss(2, 4);
    EXPECT_TRUE(stream.take_loss(2, 4)) << "another stream's loss replaces the report";
}

// A report covers losses within its horizon alone (the windows the ring holds ahead of a job still
// reading it; for a form without a ring, a quarter of the windows' indices): a loss far ahead of an
// old report, once the windows' indices wrapped past it, is a new break, never hidden by it.
TEST(JobStream, AReportHidesNoLossPastItsHorizon) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    stream.note_loss(1, 5);
    ASSERT_TRUE(stream.take_loss(1, 5));
    const uint32_t far = 5U + (uint32_t{1} << 31U) + 3U;
    stream.note_loss(1, far);
    EXPECT_TRUE(stream.take_loss(1, far)) << "2^31 windows on: a new break";
    stream.note_loss(1, far - 7U);
    EXPECT_FALSE(stream.take_loss(1, far + 1U)) << "7 windows ahead of the report: covered";
}

// The open stream's report marker goes once the stream planned the horizon's windows past it (no
// job ahead of the reporter can end then), at the claimed submit's look (release()): a loss the
// windows' indices put within the horizon of the old report once they wrapped is a new break.
TEST(JobStream, TheOpenStreamsReportGoesPastItsHorizon) {
    const JobForm form;
    JobStream stream(form, 1, 4);
    const auto ended = [](uint32_t /*slot*/, uint32_t /*generation*/) noexcept { return true; };
    JobStream::Plan first;
    first.m_first_job = true;
    first.m_epoch = 1;
    first.m_windows = 9;
    stream.commit(first, 0, 1);
    stream.note_loss(1, 9);
    ASSERT_TRUE(stream.take_loss(1, 9));
    stream.release(ended);
    stream.note_loss(1, 4);
    EXPECT_FALSE(stream.take_loss(1, 10)) << "within the horizon the report stays";
    // The stream plans 2^32 - 1 windows more: its next window's index is 8, one ahead of the
    // report's modulo 2^32. The next submit's look drops the report.
    JobStream::Plan along;
    along.m_epoch = 1;
    along.m_windows = UINT32_MAX;
    stream.commit(along, 1, 1);
    stream.release(ended);
    stream.note_loss(1, 6);
    EXPECT_TRUE(stream.take_loss(1, 7)) << "no stale report covers a new loss";
}
