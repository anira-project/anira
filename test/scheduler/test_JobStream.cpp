// The loss of an Async handler's continued stream (src/scheduler/JobStream.h, #351), white-box:
// one job reports each loss, never one ahead of the lost job's windows nor one of another stream;
// losses of one stream before a report make one report; the windows' indices and the streams'
// epochs wrap. The stream itself: test/abi/test_JobWindows.cpp (AbiJobStream).

#include <gtest/gtest.h>

#include <cstdint>

#include "scheduler/JobStream.h"
#include "scheduler/JobTable.h"

namespace {

using anira::scheduler::JobForm;
using anira::scheduler::JobStream;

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
    stream.note_loss(UINT32_MAX, UINT32_MAX - 1);
    EXPECT_FALSE(stream.take_loss(UINT32_MAX, UINT32_MAX - 3)) << "ahead of it";
    EXPECT_TRUE(stream.take_loss(UINT32_MAX, 2)) << "behind it, past the windows' wrap";
    stream.note_loss(1, 3);
    EXPECT_TRUE(stream.take_loss(1, 3)) << "a stream past the epochs' wrap";
    stream.note_loss(UINT32_MAX, 5);
    stream.note_loss(UINT32_MAX, 3);
    EXPECT_FALSE(stream.take_loss(UINT32_MAX, 4)) << "the loss at 5 covers the one at 3";
    EXPECT_TRUE(stream.take_loss(UINT32_MAX, 5));
}
