// The run list (src/scheduler/RunList.h, #337), white-box: the pick's order (priority, then
// deadline, then in turn), its hold of a session whose chunks run one at a time, its claim of an
// instance before a chunk, the look a release owes, the look behind a driver's push and the unit a
// pick owes when it took the pushed chunk ahead of it, what a pick gives back, the reader slots and
// their sections, the units, a thread's own unit and the wake behind its loop, and the protocol
// under several picking threads and pushing threads at once; an Async session's jobs, each on a
// chunk of its session's pool (#341), within the Hard reserve, and the NORMAL list's fair share
// (#342). The ring itself: test_Actor.cpp.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "run_list_support.h"
#include "scheduler/Actor.h"
#include "scheduler/JobTable.h"
#include "scheduler/Reserve.h"
#include "scheduler/RunList.h"
#include "scheduler/RunLists.h"
#include "scheduler/SessionElement.h"

namespace {

using anira::SessionElement;
using anira::scheduler::ChunkRef;
using anira::scheduler::Reserve;
using anira::scheduler::RunList;
using anira::scheduler::Taken;
using anira_test::give_back;
using anira_test::give_back_job;
using anira_test::JobStandIn;
using anira_test::slots_only;
using anira_test::SlotsOnly;
using anira_test::StandIn;

}  // namespace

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

// A session set aside (a removal of a variant withdraws its jobs, #359) is not picked while the
// object lives, keeps its entry (a session added meanwhile takes another) and is picked again
// once it is back; one not on the list is set aside as nothing.
TEST(RunList, ASessionSetAsideIsPickedAgainOnceItIsBack) {
    const StandIn a(80, 1);
    const StandIn b(70, 1);
    const StandIn never(60, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(a.session());
    ASSERT_TRUE(a.push(0, 100));
    {
        const RunList::Aside aside(list, a.session());
        Taken taken;
        EXPECT_FALSE(list.take(reader, taken));
        EXPECT_FALSE(list.any_startable(reader));
        list.add(b.session());
        EXPECT_EQ(list.size(), 2U) << "the session set aside keeps its entry";
        const RunList::Aside nothing(list, never.session());
    }
    Taken taken;
    ASSERT_TRUE(list.take(reader, taken));
    EXPECT_EQ(taken.m_session, &a.session());
    give_back(taken);
    list.remove(a.session());
    list.remove(b.session());
    EXPECT_EQ(list.size(), 0U);
}

// A chunk whose model has no free instance is passed over by the scan, however many such models
// there are: seventeen sessions of a higher priority, each on a model of one instance held
// elsewhere, and the chunk of a session without a model behind them is taken.
TEST(RunList, EveryBusyModelIsPassedOverForAChunkThatMayStart) {
    constexpr size_t k_busy = 17;
    std::vector<std::unique_ptr<SlotsOnly>> models;
    std::vector<std::unique_ptr<StandIn>> busy;
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    for (size_t index = 0; index < k_busy; ++index) {
        models.push_back(slots_only(1));
        uint32_t instance = 0;
        ASSERT_TRUE(models.back()->try_claim(instance));
        busy.push_back(std::make_unique<StandIn>(90, 1));
        ASSERT_TRUE(busy.back()->push(0, 100, models.back().get()));
        list.add(busy.back()->session());
    }
    const StandIn free(10, 1);
    ASSERT_TRUE(free.push(0, 900));
    list.add(free.session());
    Taken taken;
    ASSERT_TRUE(list.take(reader, taken));
    EXPECT_EQ(taken.m_session, &free.session());
    give_back(taken);
    for (const auto& session : busy) {
        EXPECT_EQ(session->actor().size(), 1U);
        list.remove(session->session());
    }
    list.remove(free.session());
    for (const auto& model : models) { model->release(0); }
}

#if !defined(__EMSCRIPTEN__)
// A pick that runs out of attempts owes the unit it came with: a storm of stale offers (a session
// that does not run, whose every offer the pick pops and drops) ends the pick after its bound, the
// unit owed (Owed::Unit, which its caller adds back) and the rest of the offers on the
// ring.
TEST(RunList, APickOutOfAttemptsOwesItsUnit) {
    const StandIn stale(80, 32);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(stale.session());
    for (uint32_t offer = 0; offer < 30; ++offer) {
        ASSERT_TRUE(stale.actor().push(
            ChunkRef{.m_entry = 0, .m_offer = ChunkRef::k_offer | offer, .m_deadline_ns = 100}));
    }
    const uint64_t dropped = RunList::num_offers_dropped();
    Taken taken;
    EXPECT_FALSE(list.take(reader, taken));
    EXPECT_EQ(RunList::num_offers_dropped() - dropped, 18U) << "one stale offer per attempt";
    EXPECT_EQ(stale.actor().size(), 12U);
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit) << "the pick's unit is not owed back";
    list.remove(stale.session());
}
#endif

// A reader slot given back is the next one handed out; a new one is made only when none is spare.
TEST(RunList, AReaderSlotGivenBackIsHandedOutAgain) {
    RunList list;
    const RunList::Reader first = list.acquire_reader();
    const RunList::Reader second = list.acquire_reader();
    EXPECT_FALSE(first == second);
    list.release_reader(first);
    EXPECT_TRUE(list.acquire_reader() == first);
    EXPECT_FALSE(list.acquire_reader() == second) << "a third slot, none spare";
    EXPECT_FALSE(static_cast<bool>(RunList::Reader{}));
}

#if defined(ANIRA_TEST_SEAMS)
namespace {

/// What the seam of the test below does inside the first user's pick, and what it saw.
struct InsideThePick {
    RunList* m_list = nullptr;
    RunList::Reader m_reader;
    RunList::Reader m_watcher;  ///< a slot of the test's own, which sees the removal's clear
    SessionElement* m_removed = nullptr;
    bool m_second_took = true;
    bool m_second_owes = false;
    bool m_second_looked = false;
    std::atomic<bool> m_removal_done{false};
    bool m_removal_done_inside = true;
    bool m_entry_cleared = false;
    std::thread m_remover;
};

void inside_the_pick(void* context, RunList::PickSeamPoint point) {
    if (point != RunList::PickSeamPoint::OfferPopped) { return; }
    auto& inside = *static_cast<InsideThePick*>(context);
    Taken nested;
    inside.m_second_took = inside.m_list->take(inside.m_reader, nested);
    inside.m_second_owes = nested.m_owed == anira::scheduler::Owed::UnitToASleeper;
    inside.m_second_looked = inside.m_list->any_startable(inside.m_reader);
    inside.m_remover = std::thread([&inside] {
        inside.m_list->remove(*inside.m_removed);
        inside.m_removal_done.store(true);
    });
    // The removal clears the other session's entry ahead of its grace period. The first pick's
    // next scan must read it cleared, so wait until the test's own slot sees no chunk that may
    // start (the other session's was the one left), not a fixed time: a 50 ms sleep did not cover a
    // Windows runner's thread start, and that scan took the chunk.
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (inside.m_list->any_startable(inside.m_watcher) &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    inside.m_entry_cleared = !inside.m_list->any_startable(inside.m_watcher);
    // The grace period waits for this section, however long it lasts: a removal done by now
    // missed it.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    inside.m_removal_done_inside = inside.m_removal_done.load();
}

}  // namespace

// One reader slot, two users at once (two host threads calling execute() on one thread object):
// the second, inside the first's pick, reads nothing (its take() takes nothing though a chunk may
// start, and owes its unit to a sleeper; its any_startable() answers true), and the grace period
// still waits for the first: a removal on another thread returns only once the first pick ended.
TEST(RunList, ASecondUserOfOneSlotReadsNothingAndTheGracePeriodWaitsForTheFirst) {
    auto model = slots_only(1);
    const StandIn offering(80, 1);
    offering.session().m_initialized.store(true);
    offering.session().m_struct_pool[0]->m_completion.form_unclaimed(7);
    ASSERT_TRUE(offering.actor().push(ChunkRef{.m_entry = 0,
                                               .m_offer = ChunkRef::k_offer | 7U,
                                               .m_model = model.get(),
                                               .m_deadline_ns = 100}));
    const StandIn other(10, 1);
    ASSERT_TRUE(other.push(0, 900));
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    const RunList::Reader watcher = list.acquire_reader();
    list.add(offering.session());
    list.add(other.session());
    InsideThePick inside{.m_list = &list,
                         .m_reader = reader,
                         .m_watcher = watcher,
                         .m_removed = &other.session()};
    RunList::set_pick_seam(&inside_the_pick, &inside);
    Taken taken;
    const bool took = list.take(reader, taken);
    RunList::set_pick_seam(nullptr, nullptr);
    inside.m_remover.join();
    EXPECT_TRUE(inside.m_entry_cleared) << "the removal never cleared the other session's entry";
    EXPECT_FALSE(inside.m_second_took) << "the second user took the other session's chunk";
    EXPECT_TRUE(inside.m_second_looked);
    EXPECT_FALSE(inside.m_removal_done_inside) << "the grace period missed the first user";
    EXPECT_TRUE(inside.m_removal_done.load());
    // The offer's chunk carries no plan slot of the model: its claim completes it as zeros.
    EXPECT_FALSE(took);
    EXPECT_TRUE(offering.session().m_struct_pool[0]->m_completion.done());
    EXPECT_EQ(model->free_instances(), 1U);
    EXPECT_TRUE(inside.m_second_owes) << "the second user's unit is not owed back";
    list.remove(offering.session());
    offering.session().m_initialized.store(false);
}
#endif

#if defined(ANIRA_TEST_SEAMS)
namespace {

/// What the pick seam of the tests below does: at the hold, it empties the held session's ring
/// as another holder would have; when the pick found it empty, it pushes a chunk on it, as a
/// driver thread that finds the session held would (its look posts nothing), and, with
/// `m_higher`, one on a session of a higher priority, which the pick's scan then takes.
struct AtTheHold {
    const StandIn* m_held = nullptr;
    const StandIn* m_higher = nullptr;
    int m_points = 0;
};

void at_the_hold(void* context, RunList::PickSeamPoint point) {
    auto& at = *static_cast<AtTheHold*>(context);
    if (point != RunList::PickSeamPoint::Held && point != RunList::PickSeamPoint::FoundEmpty) {
        return;
    }
    // Once each: the rescan behind the let-go passes Held again and takes what it finds.
    if (++at.m_points > 2) { return; }
    if (point == RunList::PickSeamPoint::Held) {
        uint64_t head = 0;
        ChunkRef ref;
        ASSERT_TRUE(at.m_held->actor().peek(head, ref));
        ASSERT_TRUE(at.m_held->actor().pop(head));
        return;
    }
    ASSERT_TRUE(at.m_held->push(1, 200));
    if (at.m_higher != nullptr) { ASSERT_TRUE(at.m_higher->push(0, 300)); }
}

}  // namespace

// A pick that lets a held session go because another holder ran the chunk its scan saw, and then
// takes another session's chunk, owes a unit for the chunk behind its let-go: a push that found
// the session held posted nothing. The owe is the scan's (behind the let-go it counts the held
// session's chunk beside the one it takes).
TEST(RunList, APickThatLetsAHeldSessionGoAndTakesAnotherOwesForTheChunkBehindIt) {
    const StandIn held(80, 2, /*one_at_a_time=*/true);
    const StandIn higher(99, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(held.session());
    list.add(higher.session());
    ASSERT_TRUE(held.push(0, 100));
    AtTheHold at{.m_held = &held, .m_higher = &higher};
    RunList::set_pick_seam(&at_the_hold, &at);
    Taken taken;
    const bool took = list.take(reader, taken);
    RunList::set_pick_seam(nullptr, nullptr);
    EXPECT_EQ(at.m_points, 2);
    ASSERT_TRUE(took);
    EXPECT_EQ(taken.m_session, &higher.session());
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit)
        << "the chunk behind the let-go has no unit";
    EXPECT_FALSE(held.actor().held());
    EXPECT_EQ(held.actor().size(), 1U);
    give_back(taken);
    list.remove(held.session());
    list.remove(higher.session());
}

// The complement: the chunk behind the let-go alone may start, and the pick's rescan takes it
// itself (holding the session again) and owes nothing. #337's own owe at the let-go (a ring not
// empty behind it) went with the scan's rule: it owed a spurious unit here.
TEST(RunList, APickThatLetsAHeldSessionGoTakesTheChunkBehindItItself) {
    const StandIn held(80, 2, /*one_at_a_time=*/true);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(held.session());
    ASSERT_TRUE(held.push(0, 100));
    AtTheHold at{.m_held = &held};
    RunList::set_pick_seam(&at_the_hold, &at);
    Taken taken;
    const bool took = list.take(reader, taken);
    RunList::set_pick_seam(nullptr, nullptr);
    EXPECT_EQ(at.m_points, 2 + 1) << "the rescan's hold passes Held again";
    ASSERT_TRUE(took);
    EXPECT_EQ(taken.m_session, &held.session());
    EXPECT_EQ(taken.m_entry, 1U);
    EXPECT_TRUE(taken.m_held);
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Nothing);
    give_back(taken);
    list.remove(held.session());
}

namespace {

/// What the pick seam of the tests below does at an instance's claim: for each race of
/// `m_races` in turn, it pops the chunk the pick claimed for, as the winner of the race would, and
/// pushes the race's next chunk (a session of a higher priority, its model), which the pick's scan
/// chooses next; at the claim behind the last race it does nothing.
struct Race {
    const StandIn* m_raced = nullptr;
    const StandIn* m_next = nullptr;
    anira::engine::Loaded* m_next_model = nullptr;
};

struct AtTheClaim {
    std::vector<Race> m_races;
    size_t m_done = 0;
};

void at_the_claim(void* context, RunList::PickSeamPoint point) {
    auto& at = *static_cast<AtTheClaim*>(context);
    if (point != RunList::PickSeamPoint::Claimed || at.m_done == at.m_races.size()) { return; }
    const Race& race = at.m_races[at.m_done++];
    uint64_t head = 0;
    ChunkRef ref;
    ASSERT_TRUE(race.m_raced->actor().peek(head, ref));
    ASSERT_TRUE(race.m_raced->actor().pop(head));
    ASSERT_TRUE(race.m_next->push(0, 50, race.m_next_model));
}

}  // namespace

// A pick that loses the race for a chunk gives the instance it claimed back: it owes a unit when
// it then takes a chunk of another model or of a session whose chunks run one at a time (a chunk
// of the raced model may start on the instance given back), and nothing when the chunk it takes
// is of the same model (it runs on that instance).
TEST(RunList, ALostRaceOwesAUnitUnlessTheChunkTakenRunsOnItsInstance) {
    enum class Then : uint8_t { AnotherModel, SameModel, Held };
    for (const Then then_kind : {Then::AnotherModel, Then::SameModel, Then::Held}) {
        const bool same_model = then_kind == Then::SameModel;
        SCOPED_TRACE(static_cast<int>(then_kind));
        auto raced_model = slots_only(2);
        auto other_model = slots_only(1);
        const StandIn raced(80, 1);
        const StandIn then(90, 1, /*one_at_a_time=*/then_kind == Then::Held);
        RunList list;
        const RunList::Reader reader = list.acquire_reader();
        list.add(raced.session());
        list.add(then.session());
        ASSERT_TRUE(raced.push(0, 100, raced_model.get()));
        anira::engine::Loaded* then_model = other_model.get();
        if (then_kind == Then::SameModel) { then_model = raced_model.get(); }
        if (then_kind == Then::Held) { then_model = nullptr; }
        AtTheClaim at{
            .m_races = {Race{.m_raced = &raced, .m_next = &then, .m_next_model = then_model}}};
        RunList::set_pick_seam(&at_the_claim, &at);
        Taken taken;
        const bool took = list.take(reader, taken);
        RunList::set_pick_seam(nullptr, nullptr);
        ASSERT_TRUE(took);
        EXPECT_EQ(taken.m_session, &then.session());
        EXPECT_EQ(taken.m_owed,
                  same_model ? anira::scheduler::Owed::Nothing : anira::scheduler::Owed::Unit);
        EXPECT_FALSE(taken.m_owed_across) << "a Hard load serves no Async handler";
        give_back(taken);
        EXPECT_EQ(raced_model->free_instances(), 2U);
        list.remove(raced.session());
        list.remove(then.session());
    }
}
// Two lost races in one pick, on two models, then a chunk of the second model: the second race's
// instance runs that chunk, the first's is owed for.
TEST(RunList, TwoLostRacesOnTwoModelsOweForTheFirst) {
    auto first_model = slots_only(1);
    auto second_model = slots_only(2);
    const StandIn first(80, 1);
    const StandIn second(90, 1);
    const StandIn third(95, 1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(first.session());
    list.add(second.session());
    list.add(third.session());
    ASSERT_TRUE(first.push(0, 100, first_model.get()));
    AtTheClaim at{
        .m_races = {
            Race{.m_raced = &first, .m_next = &second, .m_next_model = second_model.get()},
            Race{.m_raced = &second, .m_next = &third, .m_next_model = second_model.get()}}};
    RunList::set_pick_seam(&at_the_claim, &at);
    Taken taken;
    const bool took = list.take(reader, taken);
    RunList::set_pick_seam(nullptr, nullptr);
    ASSERT_TRUE(took);
    EXPECT_EQ(at.m_done, 2U);
    EXPECT_EQ(taken.m_session, &third.session());
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit)
        << "the first race's instance is not owed for";
    give_back(taken);
    EXPECT_EQ(first_model->free_instances(), 1U);
    EXPECT_EQ(second_model->free_instances(), 2U);
    list.remove(first.session());
    list.remove(second.session());
    list.remove(third.session());
}
#endif

// A pop that leaves a new head on another model with a free instance (a plan switched between two
// pushes) owes a unit: that head's push may have posted for a pick that found the old head
// blocked. A new head on the same model owes nothing (the taker's release looks behind it).
TEST(RunList, APopThatLeavesAHeadOnAnotherFreeModelOwesAUnit) {
    auto first = slots_only(1);
    auto second = slots_only(1);
    const StandIn session(80, 3);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(session.session());
    ASSERT_TRUE(session.push(0, 100, first.get()));
    ASSERT_TRUE(session.push(1, 200, first.get()));
    ASSERT_TRUE(session.push(2, 300, second.get()));
    Taken taken;
    ASSERT_TRUE(list.take(reader, taken));
    EXPECT_EQ(taken.m_entry, 0U);
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Nothing) << "the new head is on the same model";
    give_back(taken);
    ASSERT_TRUE(list.take(reader, taken));
    EXPECT_EQ(taken.m_entry, 1U);
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit)
        << "the new head is on another model, free";
    give_back(taken);
    list.remove(session.session());
}

// ---- the look behind a driver's push ----------------------------------------------------------

// The look behind a Hard chunk's push (RunLists::post_for_chunk, Core::push_chunk and push_offers):
// one unit on the REALTIME semaphore, without a wake, exactly when the chunk may start: a free
// instance of its model (none needed without one); for a session whose chunks run one at a time,
// the session not held and nothing ahead of the chunk on its ring.
TEST(RunList, APushsLookPostsOnlyForAChunkThatMayStart) {
    anira::scheduler::RunLists lists;
    RunList& list = lists.m_realtime;
    const auto units = [&list] {
        uint32_t count = 0;
        while (list.try_take_unit()) { ++count; }
        return count;
    };
    auto model = slots_only(1);
    const StandIn pooled(80, 2);
    list.add(pooled.session());
    ASSERT_TRUE(pooled.push(0, 100, model.get()));
    EXPECT_TRUE(lists.post_for_chunk(pooled.actor(), model.get())) << "an instance free";
    EXPECT_EQ(units(), 1U);
    uint32_t instance = 0;
    ASSERT_TRUE(model->try_claim(instance));
    ASSERT_TRUE(pooled.push(1, 200, model.get()));
    EXPECT_FALSE(lists.post_for_chunk(pooled.actor(), model.get())) << "every instance busy";
    EXPECT_TRUE(lists.post_for_chunk(pooled.actor(), nullptr)) << "no instance to claim";
    EXPECT_EQ(units(), 1U);
    model->release(instance);

    const StandIn stateful(80, 2, /*one_at_a_time=*/true);
    list.add(stateful.session());
    ASSERT_TRUE(stateful.push(0, 100));
    EXPECT_TRUE(lists.post_for_chunk(stateful.actor(), nullptr)) << "the head, not held";
    ASSERT_TRUE(stateful.push(1, 200));
    EXPECT_FALSE(lists.post_for_chunk(stateful.actor(), nullptr)) << "a chunk ahead of it";
    EXPECT_EQ(units(), 1U);
    const RunList::Reader reader = list.acquire_reader();
    for (const StandIn* session : {&pooled, &stateful}) {
        while (session->actor().size() > 0) {
            Taken taken;
            ASSERT_TRUE(list.take(reader, taken));
            give_back(taken);
        }
    }
    ASSERT_TRUE(stateful.actor().try_hold());
    ASSERT_TRUE(stateful.push(0, 300));
    EXPECT_FALSE(lists.post_for_chunk(stateful.actor(), nullptr)) << "the session held";
    stateful.actor().let_go();
    static_cast<void>(units());
    list.remove(pooled.session());
    list.remove(stateful.session());
}

// Whatever it takes, a pick whose scan saw another session whose chunk may start owes the unit it
// came with (RunList.h: the posts): that unit may have stood for the other chunk. A Hard chunk on
// an instance or a hold, or a chunk that claims nothing, beside another chunk or a job; alone on
// the list it owes nothing.
TEST(RunList, APickWhoseScanSawAnotherSessionThatMayStartOwesItsUnit) {
    struct Case {
        const char* m_what = "";
        bool m_held = false;   ///< the chunk's session runs one chunk at a time
        bool m_model = false;  ///< the chunk claims an instance
        bool m_job = false;    ///< the other session's head is a job (else a chunk without a model)
        bool m_other = false;  ///< the other session has work
    };
    for (const Case& c : {
             Case{.m_what = "an instance, another chunk", .m_model = true, .m_other = true},
             Case{.m_what = "an instance, another job",
                  .m_model = true,
                  .m_job = true,
                  .m_other = true},
             Case{.m_what = "an instance, alone", .m_model = true},
             Case{.m_what = "a hold, another chunk", .m_held = true, .m_other = true},
             Case{.m_what = "a hold, alone", .m_held = true},
             Case{.m_what = "no claim, another chunk", .m_other = true},
         }) {
        SCOPED_TRACE(c.m_what);
        auto model = slots_only(1);
        auto other_model = slots_only(2);
        const StandIn hard(90, 2, c.m_held);
        const StandIn other(50, 1);
        const JobStandIn jobs(50, 1, 4);
        RunList list;
        const RunList::Reader reader = list.acquire_reader();
        list.add(hard.session());
        list.add(c.m_job ? jobs.session() : other.session());
        ASSERT_TRUE(hard.push(0, 100, c.m_model ? model.get() : nullptr));
        if (c.m_other) {
            ASSERT_TRUE(c.m_job ? jobs.push(0, INT64_MAX, other_model.get()) : other.push(0, 900));
        }
        Taken taken;
        ASSERT_TRUE(list.take(reader, taken));
        EXPECT_EQ(taken.m_session, &hard.session());
        EXPECT_EQ(taken.m_owed,
                  c.m_other ? anira::scheduler::Owed::Unit : anira::scheduler::Owed::Nothing);
        give_back(taken);
        while (list.take(reader, taken)) {
            if (taken.m_job) {
                give_back_job(taken);
            } else {
                give_back(taken);
            }
        }
        list.remove(hard.session());
        list.remove(c.m_job ? jobs.session() : other.session());
    }
}

#if defined(ANIRA_TEST_SEAMS)
namespace {

/// What the scan seam of the test below does once, behind the first pick's read of `m_late`'s
/// ring: a job of `m_late` submitted there, and a second pick (another thread's) on the list.
struct BehindTheRead {
    RunList* m_list = nullptr;
    RunList::Reader m_reader;
    const SessionElement* m_late = nullptr;  ///< the session whose ring the push lands on
    bool (*m_push)(const void* stand_in) = nullptr;
    const void* m_stand_in = nullptr;
    bool m_done = false;
    bool m_took = false;
    Taken m_taken;
};

void behind_the_read(void* context, const SessionElement& session) {
    auto& at = *static_cast<BehindTheRead*>(context);
    if (at.m_done || &session != at.m_late) { return; }
    at.m_done = true;
    ASSERT_TRUE(at.m_push(at.m_stand_in));
    at.m_took = at.m_list->take(at.m_reader, at.m_taken);
}

}  // namespace

// A scan is no snapshot (#337's follow-up, the real-time review's finding 1): a pick reads R2's
// ring empty; then a job of R2 is submitted and its unit goes to a second pick, which takes R's job
// (a higher priority) instead; the first pick reads R's ring empty and drops its unit. The second
// pick saw R2's job beside the one it took: it owes the unit it came with, which stood for R2's.
TEST(RunList, AJobPushedBehindAScansReadIsOwedByThePickThatTookAnother) {
    auto model = slots_only(2);
    const JobStandIn r(60, 2, 4);
    const JobStandIn r2(50, 2, 4);
    RunList list;
    const RunList::Reader first = list.acquire_reader();
    // The first pick's scan reads R2, then R.
    list.add(r2.session());
    list.add(r.session());
    list.restart_turn();
    ASSERT_TRUE(r.push(0, INT64_MAX, model.get()));
    BehindTheRead at{
        .m_list = &list,
        .m_reader = list.acquire_reader(),
        .m_late = &r2.session(),
        .m_push =
            [](const void* stand_in) {
                return static_cast<const JobStandIn*>(stand_in)->push(1, INT64_MAX, nullptr);
            },
        .m_stand_in = &r2};
    RunList::set_scan_seam(&behind_the_read, &at);
    Taken taken;
    const bool took = list.take(first, taken);
    RunList::set_scan_seam(nullptr, nullptr);
    ASSERT_TRUE(at.m_done);
    ASSERT_TRUE(at.m_took);
    EXPECT_EQ(at.m_taken.m_session, &r.session()) << "the second pick took R's job";
    EXPECT_EQ(at.m_taken.m_owed, anira::scheduler::Owed::Unit) << "R2's job is left without a unit";
    EXPECT_FALSE(took) << "the first pick read R2 ahead of the push and R behind the second pick";
    give_back_job(at.m_taken);
    while (list.take(first, taken)) { give_back_job(taken); }
    list.remove(r.session());
    list.remove(r2.session());
}

// The same with Hard chunks alone (interleaving B of the review: two plugin instances on one audio
// callback): H1's chunk C is pushed and looked at; a pick reads H2's ring empty; then H2's driver
// pushes J and its unit goes to a second pick, which takes C (H1 ranks first). C's look ran long
// before: the second pick owes the unit it came with all the same, which stood for J.
TEST(RunList, AHardChunkPushedBehindAScansReadIsOwedByThePickThatTookAnother) {
    auto model = slots_only(1);
    auto other_model = slots_only(1);
    const StandIn h1(90, 2);
    const StandIn h2(80, 2);
    RunList list;
    const RunList::Reader first = list.acquire_reader();
    // The first pick's scan reads H2, then H1.
    list.add(h2.session());
    list.add(h1.session());
    list.restart_turn();
    ASSERT_TRUE(h1.push(0, 100, model.get()));
    struct Late {
        const StandIn* m_session;
        anira::engine::Loaded* m_model;
    };
    const Late late{.m_session = &h2, .m_model = other_model.get()};
    BehindTheRead at{.m_list = &list,
                     .m_reader = list.acquire_reader(),
                     .m_late = &h2.session(),
                     .m_push =
                         [](const void* stand_in) {
                             const auto& pushed = *static_cast<const Late*>(stand_in);
                             return pushed.m_session->push(0, 200, pushed.m_model);
                         },
                     .m_stand_in = &late};
    RunList::set_scan_seam(&behind_the_read, &at);
    Taken taken;
    const bool took = list.take(first, taken);
    RunList::set_scan_seam(nullptr, nullptr);
    ASSERT_TRUE(at.m_done);
    ASSERT_TRUE(at.m_took);
    EXPECT_EQ(at.m_taken.m_session, &h1.session()) << "the second pick took H1's chunk";
    EXPECT_EQ(at.m_taken.m_owed, anira::scheduler::Owed::Unit)
        << "H2's chunk is left without a unit";
    EXPECT_FALSE(took) << "the first pick read H2 ahead of the push and H1 behind the second pick";
    EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Nothing)
        << "the first pick drops its unit: the second pick's is H2's chunk's only one";
    give_back(at.m_taken);
    while (list.take(first, taken)) { give_back(taken); }
    list.remove(h1.session());
    list.remove(h2.session());
}
#endif

// ---- an Async session's jobs ------------------------------------------------------------------

// A job runs on a chunk of its session's pool: with every chunk running one, the next job waits
// (the pick passes it over), though an instance of its model is free; the chunk given back lets it
// start. The pick claims the chunk before the instance and reports the ticket's slot and
// generation beside it.
TEST(RunList, AJobWaitsForAChunkOfItsSessionsPool) {
    auto model = slots_only(2);
    const JobStandIn jobs(50, 1, 4);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(jobs.session());
    ASSERT_TRUE(jobs.push(3, INT64_MAX, model.get()));
    ASSERT_TRUE(jobs.push(1, INT64_MAX, model.get()));
    EXPECT_EQ(jobs.session().free_job_chunks(), 1U);

    Taken first;
    ASSERT_TRUE(list.take(reader, first));
    EXPECT_TRUE(first.m_job);
    EXPECT_EQ(first.m_ticket_slot, 3U);
    EXPECT_EQ(first.m_job_generation, 1U);
    EXPECT_EQ(first.m_model, model.get());
    EXPECT_EQ(jobs.session().free_job_chunks(), 0U);
    EXPECT_EQ(model->free_instances(), 1U);
    Taken none;
    EXPECT_FALSE(list.take(reader, none)) << "the pool is busy, an instance free";
    EXPECT_FALSE(list.any_startable(reader));

    give_back_job(first);
    EXPECT_TRUE(list.any_startable(reader)) << "the chunk given back: the look finds the job";
    Taken second;
    ASSERT_TRUE(list.take(reader, second));
    EXPECT_EQ(second.m_ticket_slot, 1U);
    give_back_job(second);
    EXPECT_EQ(jobs.session().free_job_chunks(), 1U);
    list.remove(jobs.session());
}

// A pop that leaves another job of the session at the head, startable, owes a unit whatever the
// job's model: the ring has several producers, and that job's push may have posted for a pick
// that found the head claimed but not yet published. A job that cannot start owes nothing.
TEST(RunList, APopThatLeavesAStartableJobOwesAUnit) {
    auto model = slots_only(2);
    const JobStandIn jobs(50, 2, 4);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(jobs.session());
    for (uint32_t slot = 0; slot < 3; ++slot) {
        ASSERT_TRUE(jobs.push(slot, INT64_MAX, model.get()));
    }
    Taken first;
    ASSERT_TRUE(list.take(reader, first));
    EXPECT_EQ(first.m_owed, anira::scheduler::Owed::Unit)
        << "the next job, on the same model, may start: a chunk and an instance free";
    Taken second;
    ASSERT_TRUE(list.take(reader, second));
    EXPECT_EQ(second.m_owed, anira::scheduler::Owed::Nothing)
        << "the third job cannot start: the pool and the instances are busy";
    give_back_job(first);
    give_back_job(second);
    Taken third;
    ASSERT_TRUE(list.take(reader, third));
    give_back_job(third);
    list.remove(jobs.session());
}

// ---- the Hard reserve (#342) ------------------------------------------------------------------

// An Async job taken by a thread that serves REALTIME work claims a place of the reserve after the
// chunk of its pool (Taken::m_reserved): with the reserve full, a job waits though its pool and
// its model have room, and the look finds nothing for it; a Hard chunk never waits for the
// reserve; the place given back lets the job start. A thread that serves NORMAL work alone reads
// no reserve.
TEST(RunList, AJobWaitsForAPlaceOfTheHardReserve) {
    auto model = slots_only(4);
    const JobStandIn jobs(50, 4, 8);
    const StandIn hard(90, 2);
    Reserve reserve;
    reserve.add_thread(true);
    reserve.add_thread(true);
    reserve.add_hard(1);
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(jobs.session());
    list.add(hard.session());
    ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
    ASSERT_TRUE(jobs.push(1, INT64_MAX, model.get()));

    Taken first;
    ASSERT_TRUE(list.take(reader, first, &reserve));
    EXPECT_TRUE(first.m_job);
    EXPECT_TRUE(first.m_reserved);
    EXPECT_EQ(reserve.running(), 1U);
    Taken none;
    EXPECT_FALSE(list.take(reader, none, &reserve)) << "the reserve's one place is taken";
    EXPECT_FALSE(list.any_startable(reader, &reserve));
    EXPECT_TRUE(list.any_startable(reader)) << "a thread that reads no reserve may start it";

    ASSERT_TRUE(hard.push(0, 1));
    Taken chunk;
    ASSERT_TRUE(list.take(reader, chunk, &reserve)) << "a Hard chunk waits for no reserve";
    EXPECT_FALSE(chunk.m_job);
    EXPECT_FALSE(chunk.m_reserved);
    give_back(chunk);

    reserve.release();
    give_back_job(first);
    EXPECT_TRUE(list.any_startable(reader, &reserve)) << "the place given back: the look finds it";
    Taken second;
    ASSERT_TRUE(list.take(reader, second, &reserve));
    EXPECT_EQ(second.m_ticket_slot, 1U);
    EXPECT_EQ(reserve.high_water(), 1U) << "never more than the limit";
    reserve.release();
    give_back_job(second);

    ASSERT_TRUE(jobs.push(2, INT64_MAX, model.get()));
    Taken unreserved;
    ASSERT_TRUE(list.take(reader, unreserved));
    EXPECT_FALSE(unreserved.m_reserved) << "no reserve read, none claimed";
    give_back_job(unreserved);
    list.remove(hard.session());
    list.remove(jobs.session());
}

namespace {

/// What the pick seam of the test below takes when the pick has chosen: the reserve's last place,
/// or the last instance of the chosen job's model, as another thread's pick would since the scan.
struct TakenAtChoice {
    Reserve* m_reserve = nullptr;
    anira::engine::Loaded* m_model = nullptr;
    uint32_t m_instance = 0;
    bool m_done = false;
};

void take_at_choice(void* context, RunList::PickSeamPoint point) {
    auto& at = *static_cast<TakenAtChoice*>(context);
    if (point != RunList::PickSeamPoint::Chosen || at.m_done) { return; }
    at.m_done = true;
    if (at.m_reserve != nullptr) { ASSERT_TRUE(at.m_reserve->try_claim()); }
    if (at.m_model != nullptr) { ASSERT_TRUE(at.m_model->try_claim(at.m_instance)); }
}

}  // namespace

// A pick that loses the reserve's last place to another thread after its scan gives the chunk of
// the job's pool back and owes a unit (its next scan reads the reserve full); one that claims the
// place and then loses the model's last instance gives back both, the place too.
TEST(RunList, APickThatLosesThePlaceOrTheInstanceGivesBackWhatItClaimed) {
    for (const auto& [lose_place, order] : {std::pair{true, RunList::Order::Priority},
                                            std::pair{false, RunList::Order::Priority},
                                            std::pair{true, RunList::Order::FairShare},
                                            std::pair{false, RunList::Order::FairShare}}) {
        SCOPED_TRACE(lose_place ? "the place lost" : "the instance lost");
        SCOPED_TRACE(order == RunList::Order::FairShare ? "the NORMAL list" : "the REALTIME list");
        auto model = slots_only(1);
        const JobStandIn jobs(50, 2, 4);
        Reserve reserve;
        reserve.add_thread(true);
        RunList list(order);
        const RunList::Reader reader = list.acquire_reader();
        list.add(jobs.session());
        ASSERT_TRUE(jobs.push(0, INT64_MAX, model.get()));
        TakenAtChoice at{.m_reserve = lose_place ? &reserve : nullptr,
                         .m_model = lose_place ? nullptr : model.get()};
        RunList::set_pick_seam(&take_at_choice, &at);
        Taken taken;
        const bool took = list.take(reader, taken, &reserve);
        RunList::set_pick_seam(nullptr, nullptr);
        EXPECT_FALSE(took);
        EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit);
        // A place given back by a NORMAL pick riding on the REALTIME-serving threads may let a
        // REALTIME Async job start: owed to that class too. On the REALTIME list it is its own.
        EXPECT_EQ(taken.m_owed_across, !lose_place && order == RunList::Order::FairShare);
        EXPECT_EQ(jobs.session().free_job_chunks(), 2U) << "the pool's chunk given back";
        EXPECT_EQ(reserve.running(), lose_place ? 1U : 0U) << "the pick's place given back";
        if (lose_place) {
            reserve.release();
        } else {
            model->release(at.m_instance);
        }
        Taken now;
        ASSERT_TRUE(list.take(reader, now, &reserve)) << "the job starts once both are free";
        EXPECT_TRUE(now.m_reserved);
        reserve.release();
        give_back_job(now);
        list.remove(jobs.session());
    }
}

namespace {

/// What the pick seam of the test below does once the pick claimed an instance for the raced job:
/// pops that job, as the winner of the race for it would, and pushes a job of a session of a
/// higher priority on `m_next_model`, which the pick's next scan takes.
struct JobRace {
    const JobStandIn* m_raced = nullptr;
    const JobStandIn* m_next = nullptr;
    anira::engine::Loaded* m_next_model = nullptr;
    bool m_done = false;
};

void job_race_at_claim(void* context, RunList::PickSeamPoint point) {
    auto& race = *static_cast<JobRace*>(context);
    if (point != RunList::PickSeamPoint::Claimed || race.m_done) { return; }
    race.m_done = true;
    uint64_t head = 0;
    ChunkRef ref;
    ASSERT_TRUE(race.m_raced->session().m_actor.peek(head, ref));
    ASSERT_TRUE(race.m_raced->session().m_actor.pop(head));
    ASSERT_TRUE(race.m_next->push(0, INT64_MAX, race.m_next_model));
}

}  // namespace

// An instance of an Async load given back after a lost race is owed to the other class as well
// (Async handlers of both classes share a load, D26), also when the pick then takes a chunk and
// already owes for the pool's chunk it gave back: unless the chunk it takes runs on that instance.
TEST(RunList, AnAsyncInstanceGivenBackIsOwedAcrossTheClasses) {
    for (const bool same_model : {false, true}) {
        SCOPED_TRACE(same_model ? "the next job on the same load" : "the next job on another load");
        auto raced_model = slots_only(1);
        auto other_model = slots_only(1);
        const JobStandIn raced(50, 1, 4);
        const JobStandIn next(90, 1, 4);
        RunList list;
        const RunList::Reader reader = list.acquire_reader();
        list.add(raced.session());
        list.add(next.session());
        ASSERT_TRUE(raced.push(0, INT64_MAX, raced_model.get()));
        JobRace race{.m_raced = &raced,
                     .m_next = &next,
                     .m_next_model = same_model ? raced_model.get() : other_model.get()};
        RunList::set_pick_seam(&job_race_at_claim, &race);
        Taken taken;
        const bool took = list.take(reader, taken);
        RunList::set_pick_seam(nullptr, nullptr);
        ASSERT_TRUE(took);
        EXPECT_EQ(taken.m_session, &next.session());
        EXPECT_EQ(taken.m_owed, anira::scheduler::Owed::Unit) << "the raced job's pool chunk";
        EXPECT_EQ(taken.m_owed_across, !same_model);
        give_back_job(taken);
        list.remove(raced.session());
        list.remove(next.session());
    }
}

// ---- the fair share (#342) --------------------------------------------------------------------

// The NORMAL list's order: the session furthest behind in virtual time goes next, its chunks'
// run time counted 1024 / weight per nanosecond. Two backlogged sessions at nice 0 and nice 5
// (weights 1024 and 335), each chunk a run of 1 ms: after every pick their virtual times are
// within one chunk's charge of each other, so the nice-0 session gets its 1024 / 335 share of the
// picks, about three to one.
TEST(RunList, AFairShareListGivesEachSessionItsWeightsShareOfTheRunTime) {
    const JobStandIn nice_0(0, 1, 4);
    const JobStandIn nice_5(0, 1, 4);
    nice_0.session().m_actor.set_weight(anira::scheduler::Actor::weight_of_nice(0));
    nice_5.session().m_actor.set_weight(anira::scheduler::Actor::weight_of_nice(5));
    RunList list(RunList::Order::FairShare);
    const RunList::Reader reader = list.acquire_reader();
    list.add(nice_0.session());
    list.add(nice_5.session());
    ASSERT_TRUE(nice_0.push(0, INT64_MAX, nullptr));
    ASSERT_TRUE(nice_5.push(0, INT64_MAX, nullptr));
    constexpr uint64_t k_run_ns = 1'000'000;
    const uint64_t charge_0 = k_run_ns * 1024 / 1024;
    const uint64_t charge_5 = k_run_ns * 1024 / 335;
    uint32_t picks_0 = 0;
    uint32_t picks_5 = 0;
    for (int pick = 0; pick < 400; ++pick) {
        Taken taken;
        ASSERT_TRUE(list.take(reader, taken));
        const bool first = taken.m_session == &nice_0.session();
        (first ? picks_0 : picks_5) += 1;
        taken.m_session->m_actor.charge(k_run_ns);
        give_back_job(taken);
        // Backlogged: the session's next job behind the one it ran.
        ASSERT_TRUE((first ? nice_0 : nice_5).push(0, INT64_MAX, nullptr));
        const uint64_t v0 = nice_0.session().m_actor.vtime();
        const uint64_t v5 = nice_5.session().m_actor.vtime();
        ASSERT_LE(v0 > v5 ? v0 - v5 : v5 - v0, std::max(charge_0, charge_5)) << "pick " << pick;
    }
    // Within one chunk of each side: picks_0 * charge_0 and picks_5 * charge_5 differ by at most
    // the larger charge.
    const uint64_t run_0 = picks_0 * charge_0;
    const uint64_t run_5 = picks_5 * charge_5;
    EXPECT_LE(run_0 > run_5 ? run_0 - run_5 : run_5 - run_0, std::max(charge_0, charge_5))
        << picks_0 << " picks at nice 0, " << picks_5 << " at nice 5";
    EXPECT_EQ(picks_0 + picks_5, 400U);
    list.remove(nice_5.session());
    list.remove(nice_0.session());
}

// A session that joins a fair-share list, or comes back to it from idle, starts at the list's
// floor (the least virtual time among the sessions with work): it does not run ahead for the time
// it was away. A session's own running chunk keeps the floor from passing it.
TEST(RunList, ANewOrIdleSessionStartsAtTheFloor) {
    const JobStandIn busy(0, 1, 4);
    const JobStandIn late(0, 1, 4);
    RunList list(RunList::Order::FairShare);
    const RunList::Reader reader = list.acquire_reader();
    list.add(busy.session());
    constexpr uint64_t k_run_ns = 1'000'000;
    for (int pick = 0; pick < 50; ++pick) {
        ASSERT_TRUE(busy.push(0, INT64_MAX, nullptr));
        Taken taken;
        ASSERT_TRUE(list.take(reader, taken));
        // Running: the floor reaches the session's virtual time, not past it.
        ASSERT_TRUE(busy.push(1, INT64_MAX, nullptr));
        Taken passed;
        EXPECT_FALSE(list.take(reader, passed)) << "the pool's one chunk runs";
        taken.m_session->m_actor.charge(k_run_ns);
        give_back_job(taken);
        uint64_t head = 0;
        ChunkRef ref;
        ASSERT_TRUE(busy.session().m_actor.peek(head, ref));
        ASSERT_TRUE(busy.session().m_actor.pop(head));
    }
    const uint64_t behind = busy.session().m_actor.vtime();
    EXPECT_EQ(behind, 50 * k_run_ns);
    list.add(late.session());
    EXPECT_GE(late.session().m_actor.vtime(), behind - k_run_ns)
        << "the new session starts at the floor, not at 0";
    // From there the two take turns.
    ASSERT_TRUE(busy.push(0, INT64_MAX, nullptr));
    ASSERT_TRUE(late.push(0, INT64_MAX, nullptr));
    uint32_t late_picks = 0;
    for (int pick = 0; pick < 10; ++pick) {
        Taken taken;
        ASSERT_TRUE(list.take(reader, taken));
        const bool is_late = taken.m_session == &late.session();
        late_picks += is_late ? 1U : 0U;
        taken.m_session->m_actor.charge(k_run_ns);
        give_back_job(taken);
        ASSERT_TRUE((is_late ? late : busy).push(0, INT64_MAX, nullptr));
    }
    EXPECT_GE(late_picks, 4U);
    EXPECT_LE(late_picks, 6U) << "the new session ran ahead";
    list.remove(late.session());
    list.remove(busy.session());
}

// ---- units ------------------------------------------------------------------------------------

#if !defined(__EMSCRIPTEN__)
// A unit posted is taken once; added without a wake, it is there for the next look all the same,
// and no system call is made while no thread waits. A thread waiting on the semaphore takes a unit
// posted (woken by the post, or finding it at its look before it sleeps, when the post's wake then
// sees no waiter: the wake's count of system calls says nothing here).
TEST(RunList, AUnitIsTakenOnceAndAWaitingThreadTakesAPost) {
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

namespace {

/// A pick seam that holds the pick inside it at Chosen until released (HeldSeam).
struct HeldSeam {
    std::atomic<bool> m_entered{false};
    std::atomic<bool> m_release{false};
    std::atomic<int> m_calls{0};
};

/// Whether a seam was ever called without its context (a removal that cleared it under a pick).
std::atomic<bool> g_seam_without_context{false};

void hold_in_the_seam(void* context, RunList::PickSeamPoint point) {
    if (context == nullptr) {
        g_seam_without_context.store(true);
        return;
    }
    if (point != RunList::PickSeamPoint::Chosen) { return; }
    auto& held = *static_cast<HeldSeam*>(context);
    held.m_calls.fetch_add(1);
    held.m_entered.store(true);
    while (!held.m_release.load()) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
}

}  // namespace

// A pick seam removed while a pick runs it (#340: the hybrid test's seam died ahead of its
// handler, whose threads still picked): the removal keeps the context the pick reads, and a grace
// period behind it waits for that pick to leave the seam, so what the context names may die
// behind it; a pick behind the removal calls no seam.
TEST(RunList, ASeamRemovedWhileAPickRunsItIsWaitedForByTheGracePeriod) {
    const StandIn session(10, 2);
    ASSERT_TRUE(session.push(0, 900));
    ASSERT_TRUE(session.push(1, 901));
    RunList list;
    const RunList::Reader reader = list.acquire_reader();
    list.add(session.session());
    g_seam_without_context.store(false);
    HeldSeam held;
    RunList::set_pick_seam(&hold_in_the_seam, &held);
    Taken first;
    std::thread picker([&list, &reader, &first] { EXPECT_TRUE(list.take(reader, first)); });
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!held.m_entered.load() && std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    ASSERT_TRUE(held.m_entered.load()) << "the pick never reached the seam";
    RunList::set_pick_seam(nullptr, nullptr);
    std::atomic<bool> synchronized{false};
    std::thread grace([&list, &synchronized] {
        list.synchronize();
        synchronized.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    EXPECT_FALSE(synchronized.load()) << "the grace period ended with a pick inside the seam";
    held.m_release.store(true);
    grace.join();
    picker.join();
    EXPECT_TRUE(synchronized.load());
    give_back(first);
    Taken second;
    ASSERT_TRUE(list.take(reader, second));
    give_back(second);
    EXPECT_EQ(held.m_calls.load(), 1) << "a pick behind the removal called the seam";
    EXPECT_FALSE(g_seam_without_context.load()) << "a seam ran without its context";
    list.remove(session.session());
}
