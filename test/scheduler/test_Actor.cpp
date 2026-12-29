// A session's ring of chunk references on the run list (src/scheduler/Actor.h, #337), white-box:
// bounded and first in first out, a prepare that starts over, and every reference popped exactly
// once under several popping threads.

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
