// A session's ring of chunk references on the run list (src/scheduler/Actor.h, #337), white-box:
// bounded and first in first out, a prepare that starts over, and every reference popped exactly
// once under several popping threads; the multi-producer ring of an Async session (#341) alike,
// under several pushing threads too.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "engines/Adapter.h"
#include "scheduler/Actor.h"

namespace {

using anira::scheduler::Actor;
using anira::scheduler::ChunkRef;

/// A loaded model of shared slots and no engine: a pointer a reference carries.
class SlotsOnly final : public anira::engine::Loaded {
private:
    void do_load(const anira::engine::Model& model) override { static_cast<void>(model); }
    std::unique_ptr<anira::engine::Prepared> do_prepare(
        const anira::engine::PrepareRequest& request) override {
        static_cast<void>(request);
        return nullptr;
    }
};

}  // namespace

// ---- the ring ---------------------------------------------------------------------------------

// A ring holds as many references as it was prepared for and refuses one more; they come out in
// the order they went in, each with what it carried; a pop names the head its peek read, so a pop
// of a head another pop already took fails.
TEST(Actor, TheRingIsBoundedAndFirstInFirstOut) {
    auto model = std::make_unique<SlotsOnly>();
    Actor actor;
    actor.prepare(3, 70, false);
    EXPECT_EQ(actor.capacity(), 3U);
    EXPECT_EQ(actor.priority(), 70);
    EXPECT_FALSE(actor.one_at_a_time());
    EXPECT_TRUE(actor.empty());
    for (uint32_t entry = 0; entry < 3; ++entry) {
        EXPECT_TRUE(actor.push(ChunkRef{.m_entry = entry,
                                        .m_offer = ChunkRef::k_offer | (entry + 5),
                                        .m_model = model.get(),
                                        .m_deadline_ns = int64_t{100} + entry}));
    }
    EXPECT_FALSE(actor.push(ChunkRef{.m_entry = 9})) << "a full ring refuses";
    EXPECT_EQ(actor.size(), 3U);
    for (uint32_t entry = 0; entry < 3; ++entry) {
        uint64_t head = 0;
        ChunkRef ref;
        ASSERT_TRUE(actor.peek(head, ref));
        EXPECT_EQ(ref.m_entry, entry);
        EXPECT_TRUE(ref.offer());
        EXPECT_EQ(ref.sequence(), entry + 5);
        EXPECT_EQ(ref.m_model, model.get());
        EXPECT_EQ(ref.m_deadline_ns, int64_t{100} + entry);
        EXPECT_TRUE(actor.pop(head));
        EXPECT_FALSE(actor.pop(head)) << "the head moved on";
    }
    EXPECT_TRUE(actor.empty());
    uint64_t head = 0;
    ChunkRef ref;
    EXPECT_FALSE(actor.peek(head, ref));
    EXPECT_TRUE(actor.push(ChunkRef{.m_entry = 4})) << "room again, past the wrap";
}

// A ring prepared for no chunk holds one; a prepare starts every index over and lets go.
TEST(Actor, APrepareStartsOver) {
    Actor actor;
    actor.prepare(0, 80, true);
    EXPECT_EQ(actor.capacity(), 1U);
    EXPECT_TRUE(actor.push(ChunkRef{}));
    EXPECT_TRUE(actor.try_hold());
    EXPECT_FALSE(actor.try_hold()) << "one holder";
    EXPECT_TRUE(actor.held());
    actor.prepare(2, 90, false);
    EXPECT_TRUE(actor.empty());
    EXPECT_FALSE(actor.held());
    EXPECT_EQ(actor.priority(), 90);
}

// One pushing thread, several popping: every reference comes out exactly once, and a popping
// thread sees them in the order they went in.
TEST(Actor, EveryReferenceIsPoppedOnceUnderSeveralPoppers) {
    constexpr uint32_t k_count = 200000;
    constexpr size_t k_poppers = 4;
    Actor actor;
    actor.prepare(64, 80, false);
    std::vector<std::atomic<uint32_t>> seen(k_count);
    std::atomic<uint32_t> popped{0};
    std::vector<std::thread> poppers;
    poppers.reserve(k_poppers);
    std::atomic<bool> out_of_order{false};
    for (size_t p = 0; p < k_poppers; ++p) {
        poppers.emplace_back([&] {
            int64_t last = -1;
            while (popped.load(std::memory_order::relaxed) < k_count) {
                uint64_t head = 0;
                ChunkRef ref;
                if (!actor.peek(head, ref)) { continue; }
                if (!actor.pop(head)) { continue; }
                if (ref.m_deadline_ns <= last) { out_of_order.store(true); }
                last = ref.m_deadline_ns;
                seen[static_cast<size_t>(ref.m_deadline_ns)].fetch_add(1,
                                                                       std::memory_order::relaxed);
                popped.fetch_add(1, std::memory_order::relaxed);
            }
        });
    }
    for (uint32_t i = 0; i < k_count; ++i) {
        while (!actor.push(ChunkRef{.m_entry = i % 64, .m_deadline_ns = i})) {
            std::this_thread::yield();
        }
    }
    for (std::thread& popper : poppers) { popper.join(); }
    EXPECT_FALSE(out_of_order.load());
    EXPECT_TRUE(std::ranges::all_of(seen, [](const std::atomic<uint32_t>& count) {
        return count.load() == 1;
    })) << "a reference lost or taken twice";
}

// Whether nothing is ahead of the newest reference: true on an empty ring and with one reference,
// false with two, and true again once the first is popped.
TEST(Actor, HoldsOneAtMostSaysWhetherAnythingIsAheadOfTheNewest) {
    Actor actor;
    actor.prepare(4, 80, true);
    EXPECT_TRUE(actor.holds_one_at_most());
    ASSERT_TRUE(actor.push(ChunkRef{.m_entry = 0}));
    EXPECT_TRUE(actor.holds_one_at_most());
    ASSERT_TRUE(actor.push(ChunkRef{.m_entry = 1}));
    EXPECT_FALSE(actor.holds_one_at_most());
    uint64_t head = 0;
    ChunkRef ref;
    ASSERT_TRUE(actor.peek(head, ref));
    ASSERT_TRUE(actor.pop(head));
    EXPECT_TRUE(actor.holds_one_at_most());
}

// ---- the multi-producer ring (an Async session's) ---------------------------------------------

// A multi-producer ring is bounded and first in first out as the single-producer one, past its
// wrap, and a job reference carries its ticket's slot and generation.
TEST(Actor, AMultiProducerRingIsBoundedAndFirstInFirstOut) {
    Actor actor;
    actor.prepare(2, 50, false, /*multi_producer=*/true);
    EXPECT_EQ(actor.capacity(), 2U);
    for (int lap = 0; lap < 3; ++lap) {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            EXPECT_TRUE(actor.push_shared(ChunkRef{.m_entry = slot,
                                                   .m_offer = ChunkRef::k_job | (7U + slot),
                                                   .m_deadline_ns = INT64_MAX}));
        }
        EXPECT_FALSE(actor.push_shared(ChunkRef{.m_entry = 9})) << "a full ring refuses";
        for (uint32_t slot = 0; slot < 2; ++slot) {
            uint64_t head = 0;
            ChunkRef ref;
            ASSERT_TRUE(actor.peek(head, ref));
            EXPECT_TRUE(ref.job());
            EXPECT_FALSE(ref.offer());
            EXPECT_EQ(ref.m_entry, slot);
            EXPECT_EQ(ref.generation(), 7U + slot);
            EXPECT_EQ(ref.m_deadline_ns, INT64_MAX);
            EXPECT_TRUE(actor.pop(head));
        }
        EXPECT_TRUE(actor.empty());
    }
}

// Several pushing threads and several popping ones at once: every reference comes out exactly
// once, and each producer's references come out in the order it pushed them.
TEST(Actor, EveryReferenceIsPoppedOnceUnderSeveralProducersAndPoppers) {
    constexpr uint32_t k_producers = 3;
    constexpr uint32_t k_per_producer = 50000;
    constexpr uint32_t k_count = k_producers * k_per_producer;
    constexpr size_t k_poppers = 3;
    Actor actor;
    actor.prepare(16, 50, false, /*multi_producer=*/true);
    std::vector<std::atomic<uint32_t>> seen(k_count);
    std::atomic<uint32_t> popped{0};
    std::atomic<bool> out_of_order{false};
    std::vector<std::thread> threads;
    threads.reserve(k_producers + k_poppers);
    for (size_t p = 0; p < k_poppers; ++p) {
        threads.emplace_back([&] {
            std::vector<int64_t> last(k_producers, -1);
            while (popped.load(std::memory_order::relaxed) < k_count) {
                uint64_t head = 0;
                ChunkRef ref;
                if (!actor.peek(head, ref)) { continue; }
                if (!actor.pop(head)) { continue; }
                // m_entry is the producer, m_deadline_ns its sequence.
                if (ref.m_deadline_ns <= last[ref.m_entry]) { out_of_order.store(true); }
                last[ref.m_entry] = ref.m_deadline_ns;
                const size_t index = (static_cast<size_t>(ref.m_entry) * k_per_producer) +
                                     static_cast<size_t>(ref.m_deadline_ns);
                seen[index].fetch_add(1, std::memory_order::relaxed);
                popped.fetch_add(1, std::memory_order::relaxed);
            }
        });
    }
    for (uint32_t producer = 0; producer < k_producers; ++producer) {
        threads.emplace_back([&actor, producer] {
            for (uint32_t i = 0; i < k_per_producer; ++i) {
                while (!actor.push_shared(ChunkRef{.m_entry = producer,
                                                   .m_offer = ChunkRef::k_job,
                                                   .m_deadline_ns = i})) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
    EXPECT_FALSE(out_of_order.load()) << "a producer's references out of its order";
    EXPECT_TRUE(std::ranges::all_of(seen, [](const std::atomic<uint32_t>& count) {
        return count.load() == 1;
    })) << "a reference lost or taken twice";
}

// The fair share's weights are the kernel's of the nice values (sched_prio_to_weight): nice 0 is
// 1024, nice 5 is 335 (about a third), each step about 1.25 times; a value outside -20 to 19 is
// clamped (#342).
TEST(Actor, TheWeightOfANiceValueIsTheKernels) {
    using anira::scheduler::Actor;
    EXPECT_EQ(Actor::weight_of_nice(0), 1024U);
    EXPECT_EQ(Actor::weight_of_nice(5), 335U);
    EXPECT_EQ(Actor::weight_of_nice(1), 820U);
    EXPECT_EQ(Actor::weight_of_nice(-20), 88761U);
    EXPECT_EQ(Actor::weight_of_nice(19), 15U);
    EXPECT_EQ(Actor::weight_of_nice(-40), 88761U);
    EXPECT_EQ(Actor::weight_of_nice(40), 15U);
    Actor actor;
    actor.set_weight(335);
    actor.charge(335);
    EXPECT_EQ(actor.vtime(), 1024U) << "a run counts 1024 / weight per nanosecond";
    actor.lift_vtime(500);
    EXPECT_EQ(actor.vtime(), 1024U) << "never lowered";
    actor.lift_vtime(4096);
    EXPECT_EQ(actor.vtime(), 4096U);
    actor.set_weight(1024);
    EXPECT_EQ(actor.vtime(), 0U) << "a new weight starts over";
}
