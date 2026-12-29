// The run list (src/scheduler/RunList.h, #337), white-box: a session's ring (scheduler::Actor),
// the pick's order (priority, then deadline, then in turn), its hold of a session whose chunks run
// one at a time, its claim of an instance before a chunk, the look a release owes, the units, and
// the protocol under several picking threads and pushing threads at once.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "capi/handles.h"
#include "capi/port.h"
#include "capi/processor.h"
#include "capi/validate.h"
#include "engines/Adapter.h"
#include "scheduler/Actor.h"
#include "scheduler/ChunkStorage.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::SessionElement;
using anira::scheduler::Actor;
using anira::scheduler::ChunkRef;
using anira::scheduler::RunList;
using anira::scheduler::Taken;

/// A loaded model of shared slots and no engine: what a pick claims an instance of.
class SlotsOnly final : public anira::engine::Loaded {
private:
    void do_load(const anira::engine::Model& model) override { static_cast<void>(model); }
    std::unique_ptr<anira::engine::Prepared> do_prepare(
        const anira::engine::PrepareRequest& request) override {
        static_cast<void>(request);
        return nullptr;
    }
};

/// A loaded model of `instances` shared slots.
std::unique_ptr<SlotsOnly> slots_only(uint32_t instances) {
    auto loaded = std::make_unique<SlotsOnly>();
    anira::engine::Model model;
    model.m_instances = instances;
    loaded->load(model);
    return loaded;
}

/// A session of no tensors, no processor and no engine with `chunks` chunks of no tensors and a
/// ring of as many, at `priority`: what a pick reads.
class StandIn {
public:
    StandIn(int32_t priority, uint32_t chunks, bool one_at_a_time = false)
        : m_session(std::make_shared<SessionElement>(0,
                                                     nullptr,
                                                     m_runner,
                                                     std::vector<size_t>{},
                                                     m_derived,
                                                     &m_hard,
                                                     1)) {
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            m_session->m_struct_pool.push_back(std::make_shared<SessionElement::ThreadSafeStruct>(
                std::vector<anira::capi::DerivedSpec>{},
                std::vector<anira::capi::DerivedSpec>{},
                std::vector<bool>{},
                std::vector<bool>{},
                anira::host_chunk_storage(),
                64));
        }
        m_session->m_priority = priority;
        m_session->m_actor.prepare(chunks, priority, one_at_a_time);
    }

    SessionElement& session() const { return *m_session; }
    Actor& actor() const { return m_session->m_actor; }
    int active() const { return m_session->m_active_inferences->load(); }

    /// A chunk reference onto the ring, as the driver thread pushes one.
    bool push(uint32_t entry, int64_t deadline_ns, anira::engine::Loaded* model = nullptr) const {
        return actor().push(
            ChunkRef{.m_entry = entry, .m_model = model, .m_deadline_ns = deadline_ns});
    }

private:
    anira::capi::Ports m_inputs{0};
    anira::capi::Ports m_outputs{0};
    anira::capi::ProcessorRunner m_runner{nullptr, m_inputs, m_outputs};
    anira::capi::Derived m_derived;
    anira::capi::HardContract m_hard;
    std::shared_ptr<SessionElement> m_session;
};

/// What InferenceThread::run_taken gives back behind a chunk it ran, without the run: the
/// instance, the hold, the in-flight count.
void give_back(const Taken& taken) {
    if (taken.m_model != nullptr) { taken.m_model->release(taken.m_instance); }
    if (taken.m_held) { taken.m_session->m_actor.let_go(); }
    taken.m_session->m_active_inferences->fetch_sub(1);
}

}  // namespace

// ---- the ring ---------------------------------------------------------------------------------

// A ring holds as many references as it was prepared for and refuses one more; they come out in
// the order they went in, each with what it carried; a pop names the head its peek read, so a pop
// of a head another pop already took fails.
TEST(RunListActor, TheRingIsBoundedAndFirstInFirstOut) {
    auto model = slots_only(1);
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
TEST(RunListActor, APrepareStartsOver) {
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
TEST(RunListActor, EveryReferenceIsPoppedOnceUnderSeveralPoppers) {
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

// ---- the pick ---------------------------------------------------------------------------------

// The higher priority first, then the earlier deadline: the pick reads every session's head and
// takes the one that goes first, counting it in flight.
TEST(RunList, APickTakesTheHigherPriorityFirstThenTheEarlierDeadline) {
    const StandIn a(80, 1);
    const StandIn b(90, 1);
    const StandIn c(80, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(a.session());
    list.add(b.session());
    list.add(c.session());
    EXPECT_EQ(list.size(), 3U);
    ASSERT_TRUE(a.push(0, 300));
    ASSERT_TRUE(b.push(0, 500));
    ASSERT_TRUE(c.push(0, 100));
    std::vector<SessionElement*> order;
    Taken taken;
    while (list.take(reader, taken)) {
        EXPECT_EQ(taken.m_session->m_active_inferences->load(), 1);
        order.push_back(taken.m_session);
        give_back(taken);
    }
    EXPECT_EQ(order, (std::vector<SessionElement*>{&b.session(), &c.session(), &a.session()}));
    list.remove(a.session());
    list.remove(b.session());
    list.remove(c.session());
    EXPECT_EQ(list.size(), 0U);
}

// The hop-64 session's chunks go before a hop-4096 one's when they are due first, though the long
// hop's chunk went onto its ring first: on one thread, at one priority, the order is the deadline.
TEST(RunList, ShortHopChunksDueFirstGoBeforeALongHopsChunk) {
    const StandIn long_hop(80, 1);
    const StandIn short_hop(80, 8);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(long_hop.session());
    list.add(short_hop.session());
    // At 48 kHz: the long hop's chunk is due 85 ms out, the short hop's every 1.3 ms.
    ASSERT_TRUE(long_hop.push(0, 85'333'333));
    for (uint32_t chunk = 0; chunk < 8; ++chunk) {
        ASSERT_TRUE(short_hop.push(chunk, static_cast<int64_t>(chunk + 1) * 1'333'333));
    }
    std::vector<SessionElement*> order;
    Taken taken;
    while (list.take(reader, taken)) {
        order.push_back(taken.m_session);
        give_back(taken);
    }
    ASSERT_EQ(order.size(), 9U);
    EXPECT_TRUE(std::all_of(order.begin(), order.end() - 1, [&](SessionElement* session) {
        return session == &short_hop.session();
    }));
    EXPECT_EQ(order.back(), &long_hop.session());
    list.remove(long_hop.session());
    list.remove(short_hop.session());
}

// Equal sessions are taken in turn: each pick starts its scan one session further on.
TEST(RunList, EqualSessionsAreTakenInTurn) {
    const StandIn a(80, 10);
    const StandIn b(80, 10);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(a.session());
    list.add(b.session());
    for (uint32_t chunk = 0; chunk < 10; ++chunk) {
        ASSERT_TRUE(a.push(chunk, 1000));
        ASSERT_TRUE(b.push(chunk, 1000));
    }
    std::array<int, 2> counts{};
    Taken taken;
    for (int pick = 0; pick < 10; ++pick) {
        ASSERT_TRUE(list.take(reader, taken));
        ++counts[taken.m_session == &a.session() ? 0 : 1];
        give_back(taken);
    }
    EXPECT_EQ(counts[0], 5);
    EXPECT_EQ(counts[1], 5);
    list.remove(a.session());
    list.remove(b.session());
}

// A session whose chunks run one at a time is held by the thread that took its chunk: the pick
// passes over it, whatever its priority, until the holder lets go; its chunks come out in order.
TEST(RunList, AHeldSessionIsPassedOverUntilItsHolderLetsGo) {
    const StandIn stateful(99, 2, /*one_at_a_time=*/true);
    const StandIn other(10, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(stateful.session());
    list.add(other.session());
    ASSERT_TRUE(stateful.push(0, 100));
    ASSERT_TRUE(stateful.push(1, 200));
    ASSERT_TRUE(other.push(0, 900));
    Taken first;
    ASSERT_TRUE(list.take(reader, first));
    EXPECT_EQ(first.m_session, &stateful.session());
    EXPECT_EQ(first.m_entry, 0U);
    EXPECT_TRUE(first.m_held);
    EXPECT_EQ(first.m_model, nullptr) << "its own executor: no instance";
    EXPECT_TRUE(stateful.actor().held());
    Taken second;
    ASSERT_TRUE(list.take(reader, second));
    EXPECT_EQ(second.m_session, &other.session()) << "the held session is passed over";
    EXPECT_FALSE(second.m_held);
    give_back(second);
    Taken none;
    EXPECT_FALSE(list.take(reader, none));
    EXPECT_FALSE(list.any_startable(reader)) << "the held session's chunk may not start";
    give_back(first);
    EXPECT_TRUE(list.any_startable(reader)) << "a let-go owes the look at its own ring";
    Taken third;
    ASSERT_TRUE(list.take(reader, third));
    EXPECT_EQ(third.m_session, &stateful.session());
    EXPECT_EQ(third.m_entry, 1U);
    give_back(third);
    EXPECT_EQ(stateful.active(), 0);
    list.remove(stateful.session());
    list.remove(other.session());
}

// An instance before a chunk: a chunk whose model has no free instance stays on its ring and the
// pick takes the next session's; a release makes it startable again (the look it owes).
TEST(RunList, AChunkWhoseModelIsBusyStaysOnItsRing) {
    auto model = slots_only(1);
    const StandIn pooled(90, 2);
    const StandIn other(50, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(pooled.session());
    list.add(other.session());
    ASSERT_TRUE(pooled.push(0, 100, model.get()));
    ASSERT_TRUE(pooled.push(1, 200, model.get()));
    ASSERT_TRUE(other.push(0, 900));
    Taken first;
    ASSERT_TRUE(list.take(reader, first));
    EXPECT_EQ(first.m_session, &pooled.session());
    EXPECT_EQ(first.m_model, model.get());
    EXPECT_EQ(first.m_instance, 0U);
    EXPECT_EQ(model->free_instances(), 0U);
    EXPECT_TRUE(list.any_startable(reader)) << "the other session's chunk";
    Taken second;
    ASSERT_TRUE(list.take(reader, second));
    EXPECT_EQ(second.m_session, &other.session()) << "the busy model's chunk waits";
    give_back(second);
    EXPECT_FALSE(list.any_startable(reader));
    Taken none;
    EXPECT_FALSE(list.take(reader, none));
    EXPECT_EQ(pooled.actor().size(), 1U) << "nothing was taken without an instance";
    EXPECT_EQ(pooled.active(), 1);
    give_back(first);
    EXPECT_TRUE(list.any_startable(reader)) << "a release owes the look";
    Taken third;
    ASSERT_TRUE(list.take(reader, third));
    EXPECT_EQ(third.m_entry, 1U);
    give_back(third);
    EXPECT_EQ(model->free_instances(), 1U);
    list.remove(pooled.session());
    list.remove(other.session());
}

// A session taken off the list is never picked again.
TEST(RunList, ARemovedSessionIsNotPicked) {
    const StandIn a(80, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(a.session());
    ASSERT_TRUE(a.push(0, 100));
    list.remove(a.session());
    Taken taken;
    EXPECT_FALSE(list.take(reader, taken));
    EXPECT_FALSE(list.any_startable(reader));
    EXPECT_EQ(a.active(), 0);
}

// ---- units ------------------------------------------------------------------------------------

#if !defined(__EMSCRIPTEN__)
// A unit posted is taken once; added without a wake, it is there for the next look all the same.
// A thread asleep on the semaphore wakes at a post, and the wake is one system call.
TEST(RunList, AUnitIsTakenOnceAndAPostWakesASleeper) {
    RunList list;
    EXPECT_FALSE(list.try_take_unit());
    list.post(1);
    EXPECT_TRUE(list.try_take_unit());
    EXPECT_FALSE(list.try_take_unit());
    list.add_units(2);
    EXPECT_TRUE(list.try_take_unit());
    EXPECT_TRUE(list.try_take_unit());
    EXPECT_EQ(list.wake_calls(), 0U) << "no sleeper: no system call";

    std::atomic<bool> woken{false};
    std::thread sleeper([&] {
        woken.store(
            list.take_unit_until(std::chrono::steady_clock::now() + std::chrono::seconds(20)));
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (list.sleepers() == 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_EQ(list.sleepers(), 1U);
    list.post(1);
    sleeper.join();
    EXPECT_TRUE(woken.load());
    EXPECT_GE(list.wake_calls(), 1U);
}
#endif

// ---- the protocol under load ------------------------------------------------------------------

// Several pushing threads (one per session, as each session has one driver thread) and several
// picking threads at once, over sessions of mixed priorities, one whose chunks run one at a time
// and two that share a model of two instances: every chunk is taken exactly once, a held session's
// in order and by one thread at a time, and never more chunks of the model run at once than it has
// instances. Run under ThreadSanitizer, this is the claim, hold and pop protocol's race check.
TEST(RunList, EveryChunkIsTakenOnceUnderManyPickersAndPushers) {
    constexpr uint32_t k_chunks = 20000;
    constexpr uint32_t k_ring = 16;
    constexpr size_t k_pickers = 4;
    auto model = slots_only(2);
    std::vector<std::unique_ptr<StandIn>> sessions;
    sessions.push_back(std::make_unique<StandIn>(90, k_ring, /*one_at_a_time=*/true));
    sessions.push_back(std::make_unique<StandIn>(80, k_ring));
    sessions.push_back(std::make_unique<StandIn>(80, k_ring));
    sessions.push_back(std::make_unique<StandIn>(30, k_ring));
    RunList list;
    for (const auto& session : sessions) { list.add(session->session()); }
    // Sessions 1 and 2 claim an instance of the model.
    const auto model_of = [&model](size_t session) {
        return session == 1 || session == 2 ? model.get() : nullptr;
    };

    std::vector<std::atomic<uint32_t>> taken_count(sessions.size());
    std::atomic<int> in_model{0};
    std::atomic<bool> over_instances{false};
    std::atomic<int> holders{0};
    std::atomic<bool> two_holders{false};
    std::atomic<bool> out_of_order{false};
    std::atomic<uint32_t> next_held{0};
    std::atomic<uint32_t> total{0};
    const uint32_t expected_total = k_chunks * static_cast<uint32_t>(sessions.size());

    std::vector<std::thread> pickers;
    pickers.reserve(k_pickers);
    for (size_t p = 0; p < k_pickers; ++p) {
        pickers.emplace_back([&] {
            const RunList::Reader reader = list.acquire_reader();
            Taken taken;
            while (total.load(std::memory_order::relaxed) < expected_total) {
                if (!list.take(reader, taken)) {
                    std::this_thread::yield();
                    continue;
                }
                const auto index = static_cast<size_t>(
                    std::ranges::find_if(
                        sessions,
                        [&taken](const auto& s) { return &s->session() == taken.m_session; }) -
                    sessions.begin());
                if (taken.m_model != nullptr && in_model.fetch_add(1) + 1 > 2) {
                    over_instances.store(true);
                }
                if (taken.m_held) {
                    if (holders.fetch_add(1) != 0) { two_holders.store(true); }
                    const uint32_t expected = next_held.load(std::memory_order::relaxed) % k_ring;
                    if (taken.m_entry != expected) { out_of_order.store(true); }
                    next_held.fetch_add(1, std::memory_order::relaxed);
                    holders.fetch_sub(1);
                }
                if (taken.m_model != nullptr) { in_model.fetch_sub(1); }
                taken_count[index].fetch_add(1, std::memory_order::relaxed);
                give_back(taken);
                total.fetch_add(1, std::memory_order::relaxed);
            }
        });
    }
    std::vector<std::thread> pushers;
    pushers.reserve(sessions.size());
    for (size_t s = 0; s < sessions.size(); ++s) {
        pushers.emplace_back([&, s] {
            for (uint32_t chunk = 0; chunk < k_chunks; ++chunk) {
                while (!sessions[s]->push(chunk % k_ring, chunk, model_of(s))) {
                    std::this_thread::yield();
                }
            }
        });
    }
    for (std::thread& pusher : pushers) { pusher.join(); }
    for (std::thread& picker : pickers) { picker.join(); }
    for (size_t s = 0; s < sessions.size(); ++s) {
        EXPECT_EQ(taken_count[s].load(), k_chunks) << "session " << s;
        EXPECT_EQ(sessions[s]->active(), 0) << "session " << s;
        EXPECT_TRUE(sessions[s]->actor().empty()) << "session " << s;
    }
    EXPECT_FALSE(over_instances.load()) << "more chunks of the model at once than instances";
    EXPECT_FALSE(two_holders.load()) << "two threads held the one-at-a-time session";
    EXPECT_FALSE(out_of_order.load()) << "the held session's chunks out of order";
    EXPECT_EQ(model->free_instances(), 2U);
    for (const auto& session : sessions) { list.remove(session->session()); }
}
