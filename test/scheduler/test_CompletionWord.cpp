// A chunk's completion word (src/scheduler/CompletionWord.h), white-box: the two orders of
// DONE and WAITER and their race, a waiter that gives up at its deadline, a leftover count, the
// paths that do not wait, and a driver-thread chunk's claim states and claim sequence (the
// driver thread's claim against a hybrid ticket's, #260). Counts and orders, never a time: a wait
// that must end early is given a
// deadline of k_long that a passing run never reaches, and the semaphore's call counts
// (anira::Semaphore::releases, waits) say which path touched it.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <random>
#include <thread>

#include "gtest/gtest.h"
#include "scheduler/CompletionWord.h"
#include "utils/Backoff.h"

namespace {

using anira::CompletionWord;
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

// A driver-thread chunk's claim states (#260): formed UNCLAIMED with its claim sequence, claimed
// once, by the driver thread (DRIVER) or by an inference thread through its ticket (POOL), never
// both; the sequence survives the claim and the completion, and a ticket of another formation
// claims nothing. Nobody waits for an UNCLAIMED or a DRIVER chunk; a POOL chunk is waited for.
TEST(CompletionWord, AChunkIsClaimedOnceByTheDriverOrByItsTicket) {
    CompletionWord word;
    word.form_unclaimed(41);
    EXPECT_TRUE(word.unclaimed());
    EXPECT_TRUE(word.unclaimed(41));
    EXPECT_FALSE(word.unclaimed(40)) << "another formation";
    EXPECT_EQ(word.sequence(), 41U);
    EXPECT_TRUE(word.awaits_driver());
    EXPECT_FALSE(word.claim_for_pool(40)) << "a ticket that outlived its chunk claims nothing";
    EXPECT_TRUE(word.claim_for_pool(41));
    EXPECT_FALSE(word.unclaimed());
    EXPECT_FALSE(word.awaits_driver()) << "a POOL chunk is an inference thread's to complete";
    EXPECT_FALSE(word.claim_for_driver()) << "claimed once";
    EXPECT_FALSE(word.claim_for_pool(41));
    EXPECT_EQ(word.sequence(), 41U);
    word.complete();
    EXPECT_TRUE(word.done());
    EXPECT_EQ(word.sequence(), 41U);

    word.reset();
    word.form_unclaimed(42);
    EXPECT_TRUE(word.claim_for_driver());
    EXPECT_TRUE(word.awaits_driver()) << "a DRIVER chunk is the driver thread's to complete";
    EXPECT_FALSE(word.claim_for_pool(42)) << "the ticket comes too late";
    word.complete();
    EXPECT_TRUE(word.done());
    EXPECT_FALSE(word.awaits_driver());

    // A chunk completed as zeros at its formation is never UNCLAIMED: nobody claims it.
    word.reset();
    word.complete();
    EXPECT_FALSE(word.claim_for_driver());
    EXPECT_FALSE(word.claim_for_pool(0));
    EXPECT_EQ(word.semaphore().releases(), 0U);
}

// The sequence wraps at its mask: a formation and the one 2^24 later share a word, which a
// ticket can never outlive (the struct pool of a session is formed far fewer times in a
// ticket's life).
TEST(CompletionWord, TheClaimSequenceWraps) {
    CompletionWord word;
    word.form_unclaimed(CompletionWord::k_sequence_mask + 5U);
    EXPECT_EQ(word.sequence(), 4U);
    EXPECT_TRUE(word.unclaimed(4U));
    EXPECT_TRUE(word.claim_for_pool(CompletionWord::k_sequence_mask + 5U));
}

// The race of the two claims on one word, round after round: the driver thread's
// claim_for_driver and an inference thread's claim_for_pool from the same formation, either
// first. Exactly one wins every round, the winner completes, and a POOL winner's completion
// wakes a driver thread that waits for it (no lost wake).
TEST(CompletionWord, TheDriverAndATicketRaceForAChunkAndOneWins) {
    constexpr int k_rounds = 20000;
    CompletionWord word;
    std::atomic<int> go{-1};
    std::atomic<int> finished{-1};
    std::atomic<int> pool_wins{0};
    std::thread helper([&] {
        std::minstd_rand random(5);
        for (int round = 0; round < k_rounds; ++round) {
            while (go.load(std::memory_order::acquire) != round) { std::this_thread::yield(); }
            for (unsigned spins = random() % 64; spins > 0; --spins) { anira::detail::cpu_pause(); }
            if (word.claim_for_pool(static_cast<uint32_t>(round))) {
                pool_wins.fetch_add(1, std::memory_order::relaxed);
                word.complete();
            }
            finished.store(round, std::memory_order::release);
        }
    });
    std::minstd_rand random(3);
    int driver_wins = 0;
    int lost = 0;
    for (int round = 0; round < k_rounds; ++round) {
        word.reset();
        word.form_unclaimed(static_cast<uint32_t>(round));
        go.store(round, std::memory_order::release);
        for (unsigned spins = random() % 64; spins > 0; --spins) { anira::detail::cpu_pause(); }
        if (word.claim_for_driver()) {
            ++driver_wins;
            word.complete();
        } else if (!word.wait_until(Clock::now() + k_long)) {
            ++lost;
        }
        while (finished.load(std::memory_order::acquire) != round) { std::this_thread::yield(); }
        EXPECT_TRUE(word.done()) << "round " << round;
    }
    helper.join();
    EXPECT_EQ(lost, 0) << "a wait for a POOL chunk missed its completion";
    EXPECT_EQ(driver_wins + pool_wins.load(), k_rounds) << "exactly one claim won every round";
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
