// The driver thread's wait for a chunk, white-box: a chunk's completion word
// (src/scheduler/CompletionWord.h), the backoff's clamp to a deadline (src/utils/Backoff.h), and
// Core::wait_for_chunk / Core::collect_next over a session. Counts and orders, never a time: a
// wait that must end early is given a deadline of k_long that a passing run never reaches, and
// the semaphore's call counts (anira::Semaphore::releases, waits) say which path touched it.
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "../abi/float_face.h"
#include "../abi/handler_support.h"
#include "gtest/gtest.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/Core.h"
#include "scheduler/SessionElement.h"
#include "utils/Backoff.h"

namespace {

using anira::CompletionWord;
using anira::Core;
using anira::SessionElement;
using Clock = std::chrono::steady_clock;

/// The deadline of a wait that must end before it: a passing run never reaches it.
constexpr std::chrono::seconds k_long{10};

/// Spins until `condition` holds or k_long passed; whether it held.
template <typename Condition>
bool spin_until(Condition condition) {
    const auto deadline = Clock::now() + k_long;
    while (!condition()) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::yield();
    }
    return true;
}

}  // namespace

// The order DONE, then WAITER: the waiter's registration reads DONE and it never sleeps, and the
// completer saw no waiter, so neither calls the semaphore.
TEST(CompletionWord, ADoneBeforeTheWaiterMakesNoSemaphoreCall) {
    CompletionWord word;
    EXPECT_FALSE(word.done());
    word.complete();
    EXPECT_TRUE(word.done());
    EXPECT_TRUE(word.wait_until(Clock::now() + k_long));
    EXPECT_EQ(word.semaphore().releases(), 0U);
    EXPECT_EQ(word.semaphore().waits(), 0U);
}

// The order WAITER, then DONE: the completer reads the WAITER bit and releases once, which wakes
// the sleeping waiter, and the waiter finds DONE.
TEST(CompletionWord, AWaiterBeforeTheDoneIsWokenByOneRelease) {
    CompletionWord word;
    std::atomic<bool> returned{false};
    bool done = false;
    std::thread waiter([&] {
        done = word.wait_until(Clock::now() + k_long);
        returned.store(true, std::memory_order::release);
    });
    ASSERT_TRUE(spin_until([&] { return word.has_waiter(); })) << "the waiter never registered";
    EXPECT_FALSE(returned.load(std::memory_order::acquire)) << "a waiter returned without DONE";
    word.complete();
    waiter.join();
    EXPECT_TRUE(done);
    EXPECT_EQ(word.semaphore().releases(), 1U) << "one release, for the registered waiter";
    EXPECT_GE(word.semaphore().waits(), 1U);
}

// The race of the two read-modify-writes, either first, on one word reused like a struct's: the
// word cleared between two chunks, the completer's release possibly late (a leftover for the
// next chunk's waiter). A lost wake would keep the waiter asleep until its k_long deadline and
// return false; every iteration returns true.
TEST(CompletionWord, NeitherOrderOfDoneAndWaiterLosesAWake) {
    constexpr int k_rounds = 20000;
    CompletionWord word;
    std::atomic<int> go{-1};
    std::atomic<int> completed{-1};
    std::thread completer([&] {
        std::minstd_rand random(7);
        for (int round = 0; round < k_rounds; ++round) {
            while (go.load(std::memory_order::acquire) != round) { std::this_thread::yield(); }
            // Either side may come first: a few pause hints before the DONE in some rounds.
            for (unsigned spins = random() % 64; spins > 0; --spins) { anira::detail::cpu_pause(); }
            word.complete();
            completed.store(round, std::memory_order::release);
        }
    });
    std::minstd_rand random(11);
    int lost = 0;
    for (int round = 0; round < k_rounds; ++round) {
        word.reset();
        go.store(round, std::memory_order::release);
        for (unsigned spins = random() % 64; spins > 0; --spins) { anira::detail::cpu_pause(); }
        if (!word.wait_until(Clock::now() + k_long)) { ++lost; }
        // The completer is past its fetch_or (the waiter saw DONE); its release may still come.
        while (completed.load(std::memory_order::acquire) != round) { std::this_thread::yield(); }
    }
    completer.join();
    EXPECT_EQ(lost, 0) << "a waiter missed a completion";
    // Every release is a registered waiter's, and a round releases once at most.
    EXPECT_LE(word.semaphore().releases(), static_cast<uint32_t>(k_rounds));
}

// A waiter whose deadline passes without a completion withdraws: it returns false, its WAITER
// bit is gone, and a later completion releases nothing.
TEST(CompletionWord, AWaiterGivesUpAtItsDeadlineWithoutAFalseCompletion) {
    CompletionWord word;
    EXPECT_FALSE(word.wait_until(Clock::now() + std::chrono::milliseconds(1)));
    EXPECT_FALSE(word.has_waiter());
    EXPECT_FALSE(word.done());
    EXPECT_GE(word.semaphore().waits(), 1U);
    word.complete();
    EXPECT_TRUE(word.done());
    EXPECT_EQ(word.semaphore().releases(), 0U) << "nobody waits any more";
}

// A count left on the semaphore (a waiter of an earlier chunk gave up after its completer had
// seen the WAITER bit) costs the next waiter one spurious wake: it re-reads the word, finds no
// DONE and sleeps again, then gives up at its deadline without a false completion, the count
// consumed. With a completion during the wait it is woken a second time and finds DONE.
TEST(CompletionWord, ALeftoverCountCostsOneSpuriousWake) {
    CompletionWord word;
    word.semaphore().release();  // the leftover
    EXPECT_FALSE(word.wait_until(Clock::now() + std::chrono::milliseconds(5)))
        << "a leftover count is no completion";
    EXPECT_GE(word.semaphore().waits(), 2U) << "the spurious wake, then the wait to the deadline";
    EXPECT_FALSE(word.semaphore().try_acquire()) << "the leftover was consumed";

    word.reset();
    word.semaphore().release();  // another leftover
    const uint32_t waits_before = word.semaphore().waits();
    bool done = false;
    std::thread waiter([&] { done = word.wait_until(Clock::now() + k_long); });
    // The waiter took the leftover, found no DONE and sleeps again.
    ASSERT_TRUE(spin_until([&] { return word.semaphore().waits() >= waits_before + 2; }));
    EXPECT_TRUE(word.has_waiter());
    word.complete();
    waiter.join();
    EXPECT_TRUE(done);
}

// What does not wait reads the word alone: the reads, the clear, and a completion nobody waits
// for call no semaphore.
TEST(CompletionWord, ThePathsThatDoNotWaitReadTheWordAlone) {
    CompletionWord word;
    for (int chunk = 0; chunk < 100; ++chunk) {
        EXPECT_FALSE(word.done());
        word.complete();
        EXPECT_TRUE(word.done());
        word.reset();
    }
    EXPECT_EQ(word.semaphore().releases(), 0U);
    EXPECT_EQ(word.semaphore().waits(), 0U);
}

// A polling wait with a deadline never sleeps past it: the last phase's sleep is the schedule's
// step or the time the deadline leaves, whichever is shorter, and nothing once it passed.
TEST(Backoff, TheLastPhaseSleepsNoLongerThanTheDeadlineLeaves) {
    using anira::detail::Backoff;
    using std::chrono::microseconds;
    using std::chrono::nanoseconds;
    EXPECT_EQ(Backoff::sleep_within(nanoseconds::max()), Backoff::k_sleep);
    EXPECT_EQ(Backoff::sleep_within(std::chrono::milliseconds(1)), Backoff::k_sleep);
    EXPECT_EQ(Backoff::sleep_within(microseconds(30)), microseconds(30));
    EXPECT_EQ(Backoff::sleep_within(nanoseconds(1)), nanoseconds(1));
    EXPECT_EQ(Backoff::sleep_within(nanoseconds(0)), nanoseconds(0));
    EXPECT_EQ(Backoff::sleep_within(microseconds(-5)), nanoseconds(0));
}

namespace {

/// A handler over the mono stream on a gate engine, prepared with a driver ratio (its waits sleep
/// on the chunks' semaphores) or without one (its waits poll the words).
struct WaitRig {
    explicit WaitRig(double driver_ratio) {
        EXPECT_EQ(m_handler.prepare(anira_test::explicit_contract(anira_test::k_block,
                                                                  anira_test::k_rate,
                                                                  ANIRA_MISS_ZEROS,
                                                                  driver_ratio,
                                                                  5.0)),
                  ANIRA_OK)
            << m_handler.m_err.message;
        m_session = anira_test::session_of(m_handler.m_handler);
    }

    /// One push of a block of ones: it forms one chunk and never waits (a process call under the
    /// driver ratio would wait for its block, #264).
    anira_status push() {
        std::vector<float> block(anira_test::k_block, 1.0F);
        const std::array<float*, 1> planes{block.data()};
        const anira_tensor in = anira_test::planar_f32(planes.data(), 1, anira_test::k_block);
        return anira_handler_push_data(m_handler.m_handler, &in, 0);
    }

    /// The struct of the oldest chunk in flight (the collection's next one), or none.
    SessionElement::ThreadSafeStruct* oldest() const {
        if (m_session->m_time_stamps.empty()) { return nullptr; }
        for (const auto& chunk : m_session->m_struct_pool) {
            if (!chunk->m_free.load() && chunk->m_time_stamp == m_session->m_time_stamps.back()) {
                return chunk.get();
            }
        }
        return nullptr;
    }

    anira_test::Context m_context;
    anira_test::GateEngine m_gate;
    anira_test::Handler m_handler{m_context,
                                  anira_test::mono_stream_model(),
                                  {},
                                  {},
                                  m_gate.engine()};
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
    std::shared_ptr<SessionElement> m_session;
};

class WaitForChunk : public ::testing::TestWithParam<double> {};

}  // namespace

// k_no_wait reads the word and nothing else, under either primitive: a chunk held on the gate is
// not done (Deadline) and no step collects it, then done once the gate opens; the semaphore is
// never called.
TEST_P(WaitForChunk, UnderNoWaitReadsTheWordAlone) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.oldest();
    ASSERT_NE(chunk, nullptr) << "the call formed a chunk";
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Core::k_no_wait),
              Core::WaitOutcome::Deadline);
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Deadline);
    rig.m_gate.m_open.store(true);
    ASSERT_TRUE(spin_until([&] { return chunk->m_completion.done(); }));
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Core::k_no_wait),
              Core::WaitOutcome::Done);
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Collected);
    EXPECT_FALSE(chunk->m_completion.done()) << "the collection clears the word of a free struct";
    EXPECT_TRUE(chunk->m_free.load());
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Empty);
    EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U);
    EXPECT_EQ(chunk->m_completion.semaphore().releases(), 0U);
}

// A deadline that passed reads the word once more and gives up, without sleeping on the
// semaphore.
TEST_P(WaitForChunk, ADeadlineThatPassedGivesUpWithoutASemaphoreCall) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.oldest();
    ASSERT_NE(chunk, nullptr);
    EXPECT_EQ(Core::wait_for_chunk(rig.m_session, *chunk, Clock::now() - std::chrono::seconds(1)),
              Core::WaitOutcome::Deadline);
    EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U);
    rig.m_gate.m_open.store(true);
}

// A wait that began before its chunk completed ends when the chunk completes: under the driver
// ratio the driver thread sleeps on the chunk's semaphore (its WAITER bit, one release), without
// one it polls the word (no semaphore call at all).
TEST_P(WaitForChunk, AWaitEndsWhenItsChunkCompletes) {
    WaitRig rig(GetParam());
    ASSERT_NE(rig.m_session, nullptr);
    const bool sleeps = GetParam() > 0.0;
    rig.m_gate.m_open.store(false);
    ASSERT_FALSE(ANIRA_FAILED(rig.push()));
    SessionElement::ThreadSafeStruct* const chunk = rig.oldest();
    ASSERT_NE(chunk, nullptr);
    Core::WaitOutcome outcome = Core::WaitOutcome::Deadline;
    std::atomic<bool> returned{false};
    std::thread driver([&] {
        outcome = Core::wait_for_chunk(rig.m_session, *chunk, Clock::now() + k_long);
        returned.store(true, std::memory_order::release);
    });
    if (sleeps) {
        ASSERT_TRUE(spin_until([&] { return chunk->m_completion.has_waiter(); }));
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_FALSE(returned.load(std::memory_order::acquire));
    rig.m_gate.m_open.store(true);
    driver.join();
    EXPECT_EQ(outcome, Core::WaitOutcome::Done);
    EXPECT_EQ(chunk->m_completion.semaphore().releases(), sleeps ? 1U : 0U);
    if (!sleeps) { EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U); }
    EXPECT_EQ(Core::collect_next(rig.m_session, Core::k_no_wait), Core::Collect::Collected);
}

INSTANTIATE_TEST_SUITE_P(Primitives,
                         WaitForChunk,
                         ::testing::Values(0.0, 0.5),
                         [](const ::testing::TestParamInfo<double>& info) {
                             return info.param > 0.0 ? std::string("Semaphore")
                                                     : std::string("Backoff");
                         });
