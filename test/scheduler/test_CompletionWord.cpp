// A chunk's completion word (src/scheduler/CompletionWord.h), white-box: the two orders of
// DONE and WAITER and their race, a waiter that gives up at its deadline, a leftover count, the
// paths that do not wait. Counts and orders, never a time: a wait that must end early is given a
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
