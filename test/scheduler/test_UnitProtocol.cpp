// The units' protocol of the two run lists (RunList.h, RunLists.h, #342) over every small state,
// on the production objects and without a thread: the run lists and the Hard reserve, Async
// stand-in sessions of both classes, and thread objects whose steps the test calls itself, the
// pick (InferenceThread::pick, RunList::take and the settlement of the units it owes) apart from
// the job's end (InferenceThread::finish_job: what the pick took given back, the looks and their
// posts). A breadth-first search over event paths, each replayed on a fresh world:
//
//   the world   the REALTIME list with two Async sessions, R (priority 60, parallel 2) on a load M
//               of two instances and R2 (priority 50, parallel 1) on a load M2 of one; the NORMAL
//               list with an Async session N (parallel 2) on M, the load Async handlers of both
//               classes share (D26); thread objects of REALTIME work alone, of NORMAL work alone
//               and of both, at most two of a kind and three in all;
//   the events  a thread object made and counted in (a host's thread made, a group's start) or
//               counted out (its destruction); a job submitted (pushed, then its look and unit,
//               RunLists::post_for_job), at most two pending per session, one for R2; an idle
//               thread's wake (a unit of its semaphore taken, then its pick); a race: two idle
//               threads woken at once, the second picking inside the first's pick (the pick seam,
//               where the scan chose a session or claimed an instance), as a thread that wins the
//               chunk would; a job's end; a Hard session's places added or taken back
//               (RunLists::add_hard), at most two;
//   after each  the invariant of the units (spurious ones allowed, a missing one never): a
//               semaphore with an idle thread object asleep on it and a job its threads may start
//               now holds a unit; and a place of the Hard reserve claimed only within its limit;
//   each state  liveness: the threads alone (a wake while a unit is posted, a job's end
//               otherwise, nothing submitted) run every pending job of a class some thread serves.
//
// A path that breaks either prints its events. The state a path reaches is keyed by what the
// protocol reads (the threads by kind, idle or running a job of which session; the jobs pending;
// the units, three counted as many; the Hard places), and a key seen once is not searched again.

#if !defined(__EMSCRIPTEN__)

#include <anira/abi/enums.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "run_list_support.h"
#include "scheduler/Actor.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/Reserve.h"
#include "scheduler/RunList.h"
#include "scheduler/RunLists.h"
#include "scheduler/SessionElement.h"
#include "scheduler/ThreadGroup.h"

namespace {

using anira::scheduler::ChunkRef;
using anira::scheduler::InferenceThread;
using anira::scheduler::RunList;
using anira::scheduler::RunLists;
using anira::scheduler::Taken;
using anira::scheduler::ThreadGroup;
using PickSeamPoint = RunList::PickSeamPoint;

/// A thread object's work: REALTIME alone, NORMAL alone, both.
enum class Kind : uint8_t { Realtime, Normal, Both };
constexpr std::array<Kind, 3> k_kinds{Kind::Realtime, Kind::Normal, Kind::Both};
constexpr uint32_t k_most_of_a_kind = 2;
constexpr uint32_t k_most_threads = 3;

uint32_t classes_of(Kind kind) {
    switch (kind) {
        case Kind::Realtime: return ANIRA_THREAD_REALTIME;
        case Kind::Normal: return ANIRA_THREAD_NORMAL;
        case Kind::Both: return ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL;
    }
    return 0;
}

const char* name_of(Kind kind) {
    switch (kind) {
        case Kind::Realtime: return "realtime";
        case Kind::Normal: return "normal";
        case Kind::Both: return "both";
    }
    return "?";
}

/// The sessions: R and R2 on the REALTIME list, N on the NORMAL list.
enum class Session : uint8_t { R, R2, N };
constexpr std::array<Session, 3> k_sessions{Session::R, Session::R2, Session::N};
constexpr std::array<uint32_t, 3> k_most_pending{2, 1, 2};
constexpr uint32_t k_most_hard = 2;

const char* name_of(Session session) {
    switch (session) {
        case Session::R: return "R";
        case Session::R2: return "R2";
        case Session::N: return "N";
    }
    return "?";
}

/// One step of a path.
struct Event {
    enum class Type : uint8_t { Join, Leave, Submit, Wake, Race, End, HardUp, HardDown };
    Type m_type = Type::Join;
    Kind m_kind = Kind::Realtime;    ///< the thread (Join, Leave, Wake, End), the first (Race)
    Kind m_second = Kind::Realtime;  ///< the thread that picks inside the first's pick (Race)
    Kind m_third = Kind::Realtime;   ///< one more that picks there behind it (Race, m_three)
    bool m_three = false;            ///< a race of three threads
    Session m_session = Session::R;  ///< the job's session (Submit, End)
    PickSeamPoint m_point = PickSeamPoint::Chosen;  ///< where the others pick (Race)
};

std::string text_of(const Event& event) {
    std::ostringstream text;
    switch (event.m_type) {
        case Event::Type::Join: text << "join " << name_of(event.m_kind); break;
        case Event::Type::Leave: text << "leave " << name_of(event.m_kind); break;
        case Event::Type::Submit: text << "submit " << name_of(event.m_session); break;
        case Event::Type::Wake: text << "wake " << name_of(event.m_kind); break;
        case Event::Type::Race:
            text << "race: " << name_of(event.m_kind) << " picks, " << name_of(event.m_second);
            if (event.m_three) { text << " then " << name_of(event.m_third); }
            text << " pick inside it"
                 << (event.m_point == PickSeamPoint::Chosen ? " at Chosen" : " at Claimed");
            break;
        case Event::Type::End:
            text << "end " << name_of(event.m_session) << " on " << name_of(event.m_kind);
            break;
        case Event::Type::HardUp: text << "hard +1"; break;
        case Event::Type::HardDown: text << "hard -1"; break;
    }
    return text.str();
}

std::string text_of(const std::vector<Event>& path) {
    std::string text;
    for (const Event& event : path) { text += "\n  " + text_of(event); }
    return text;
}

/// Every event that may apply somewhere (the world says whether it does).
std::vector<Event> every_event() {
    std::vector<Event> events;
    for (const Kind kind : k_kinds) {
        events.push_back({.m_type = Event::Type::Join, .m_kind = kind});
        events.push_back({.m_type = Event::Type::Leave, .m_kind = kind});
        events.push_back({.m_type = Event::Type::Wake, .m_kind = kind});
        for (const Session session : k_sessions) {
            events.push_back({.m_type = Event::Type::End, .m_kind = kind, .m_session = session});
        }
        for (const Kind second : k_kinds) {
            for (const PickSeamPoint point : {PickSeamPoint::Chosen, PickSeamPoint::Claimed}) {
                events.push_back({.m_type = Event::Type::Race,
                                  .m_kind = kind,
                                  .m_second = second,
                                  .m_point = point});
                for (const Kind third : k_kinds) {
                    events.push_back({.m_type = Event::Type::Race,
                                      .m_kind = kind,
                                      .m_second = second,
                                      .m_third = third,
                                      .m_three = true,
                                      .m_point = point});
                }
            }
        }
    }
    for (const Session session : k_sessions) {
        events.push_back({.m_type = Event::Type::Submit, .m_session = session});
    }
    events.push_back({.m_type = Event::Type::HardUp});
    events.push_back({.m_type = Event::Type::HardDown});
    return events;
}

/// The threads of a race that pick inside the first's pick (the pick seam), in order.
struct Race {
    std::array<InferenceThread*, 2> m_others{};
    size_t m_count = 0;
    PickSeamPoint m_point = PickSeamPoint::Chosen;
    bool m_armed = false;
    std::array<bool, 2> m_took{};
    std::array<Taken, 2> m_taken{};

    void pick_all() {
        m_armed = false;  // their picks pass the seam
        for (size_t i = 0; i < m_count; ++i) {
            m_took.at(i) = m_others.at(i)->pick(m_taken.at(i), /*looping=*/false);
        }
    }
};

void pick_inside(void* context, PickSeamPoint point) {
    auto& race = *static_cast<Race*>(context);
    if (race.m_armed && point == race.m_point) { race.pick_all(); }
}

/// The world a path builds.
class World {
public:
    World() {
        m_lists.m_realtime.add(m_r.session());
        m_lists.m_realtime.add(m_r2.session());
        m_n.session().m_work_class = ANIRA_THREAD_NORMAL;
        m_lists.m_normal.add(m_n.session());
    }

    ~World() {
        // The jobs end, the thread objects go (counted out), the sessions leave the lists.
        for (Thread& thread : m_threads) {
            if (thread.m_job.has_value()) {
                thread.m_object->finish_job(*thread.m_job, /*looping=*/false, nullptr);
            }
        }
        m_threads.clear();
        m_lists.m_realtime.remove(m_r.session());
        m_lists.m_realtime.remove(m_r2.session());
        m_lists.m_normal.remove(m_n.session());
    }

    World(const World&) = delete;
    World& operator=(const World&) = delete;
    World(World&&) = delete;
    World& operator=(World&&) = delete;

    /// Whether `event` applies here (apply() then changes the world and returns true).
    bool applies(const Event& event) {
        const auto list_of = [this](Kind kind) -> RunList& {
            return kind == Kind::Normal ? m_lists.m_normal : m_lists.m_realtime;
        };
        switch (event.m_type) {
            case Event::Type::Join: {
                const auto of_kind = std::ranges::count_if(m_threads, [&](const Thread& thread) {
                    return thread.m_kind == event.m_kind;
                });
                return std::cmp_less(of_kind, k_most_of_a_kind) &&
                       m_threads.size() < k_most_threads;
            }
            case Event::Type::Leave: return find(event.m_kind, /*idle=*/true) != nullptr;
            case Event::Type::Submit:
                return pending(event.m_session) <
                       k_most_pending.at(static_cast<size_t>(event.m_session));
            case Event::Type::Wake:
                return find(event.m_kind, /*idle=*/true) != nullptr &&
                       units(list_of(event.m_kind)) > 0;
            case Event::Type::Race: {
                const std::optional<std::array<Thread*, 3>> threads = racers(event);
                if (!threads.has_value()) { return false; }
                uint32_t realtime = 0;
                uint32_t normal = 0;
                for (const Thread* thread : *threads) {
                    if (thread == nullptr) { continue; }
                    ++(&thread->m_object->sleep_list() == &m_lists.m_realtime ? realtime : normal);
                }
                return units(m_lists.m_realtime) >= realtime && units(m_lists.m_normal) >= normal;
            }
            case Event::Type::End:
                return std::ranges::any_of(m_threads, [&](const Thread& thread) {
                    return thread.m_kind == event.m_kind && thread.m_job.has_value() &&
                           session_of(*thread.m_job) == event.m_session;
                });
            case Event::Type::HardUp: return m_hard < k_most_hard;
            case Event::Type::HardDown: return m_hard > 0;
        }
        return false;
    }

    /// Applies `event`: false when it does not apply here (nothing changed then).
    bool apply(const Event& event) {
        switch (event.m_type) {
            case Event::Type::Join: return join(event.m_kind);
            case Event::Type::Leave: return leave(event.m_kind);
            case Event::Type::Submit: return submit(event.m_session);
            case Event::Type::Wake: return wake(event.m_kind);
            case Event::Type::Race: return race(event);
            case Event::Type::End: return end(event.m_kind, event.m_session);
            case Event::Type::HardUp:
                if (m_hard == k_most_hard) { return false; }
                ++m_hard;
                static_cast<void>(m_lists.add_hard(1));
                return true;
            case Event::Type::HardDown:
                if (m_hard == 0) { return false; }
                --m_hard;
                static_cast<void>(m_lists.add_hard(-1));
                return true;
        }
        return false;
    }

    /// The invariants after an event: empty, or what broke.
    std::string violation() {
        for (RunList* list : {&m_lists.m_realtime, &m_lists.m_normal}) {
            uint32_t idle = 0;
            for (const Thread& thread : m_threads) {
                if (!thread.m_job.has_value() && &thread.m_object->sleep_list() == list) { ++idle; }
            }
            if (idle > 0 && startable_on(*list) && units(*list) == 0) {
                return std::string("the ") + (list == &m_lists.m_realtime ? "REALTIME" : "NORMAL") +
                       " semaphore has an idle thread and a job it may start, and no unit";
            }
        }
        if (m_reserve_overrun) { return "a place of the Hard reserve was claimed above its limit"; }
        return {};
    }

    /// Liveness: the threads alone run every pending job of a class some thread serves. Empty,
    /// or what was left.
    std::string drain() {
        for (int step = 0; step < 1000; ++step) {
            bool moved = false;
            for (Thread& thread : m_threads) {
                if (thread.m_job.has_value() || !thread.m_object->sleep_list().try_take_unit()) {
                    continue;
                }
                take(thread);
                moved = true;
                break;
            }
            if (moved) { continue; }
            for (Thread& thread : m_threads) {
                if (!thread.m_job.has_value()) { continue; }
                finish(thread);
                moved = true;
                break;
            }
            if (!moved) { break; }
        }
        const bool serves_realtime = std::ranges::any_of(m_threads, [](const Thread& thread) {
            return thread.m_kind != Kind::Normal;
        });
        const bool serves_normal = std::ranges::any_of(m_threads, [](const Thread& thread) {
            return thread.m_kind != Kind::Realtime;
        });
        std::string left;
        for (const Session session : k_sessions) {
            const bool served = session == Session::N ? serves_normal : serves_realtime;
            if (served && pending(session) > 0) {
                left +=
                    std::string(" ") + name_of(session) + " x" + std::to_string(pending(session));
            }
        }
        return left.empty() ? std::string() : "jobs never ran:" + left;
    }

    /// What the protocol reads, as one word.
    uint64_t key() {
        uint64_t key = 0;
        const auto put = [&key](uint64_t value, uint32_t bits) { key = (key << bits) | value; };
        for (const Kind kind : k_kinds) {
            std::array<uint64_t, 4> counts{};  // idle, then running a job of R, R2, N
            for (const Thread& thread : m_threads) {
                if (thread.m_kind != kind) { continue; }
                const size_t at = thread.m_job.has_value()
                                      ? 1 + static_cast<size_t>(session_of(*thread.m_job))
                                      : 0;
                ++counts.at(at);
            }
            for (const uint64_t count : counts) { put(count, 2); }
        }
        for (const Session session : k_sessions) { put(pending(session), 2); }
        put(std::min<uint32_t>(units(m_lists.m_realtime), 3), 2);
        put(std::min<uint32_t>(units(m_lists.m_normal), 3), 2);
        put(m_hard, 2);
        return key;
    }

private:
    struct Thread {
        Kind m_kind = Kind::Realtime;
        std::unique_ptr<InferenceThread> m_object;
        std::optional<Taken> m_job;  ///< the job it runs, taken by its last pick
    };

    anira_test::JobStandIn& stand_in(Session session) {
        switch (session) {
            case Session::R: return m_r;
            case Session::R2: return m_r2;
            case Session::N: return m_n;
        }
        return m_r;
    }

    anira::engine::Loaded* model_of(Session session) const {
        return session == Session::R2 ? m_m2.get() : m_m.get();
    }

    Session session_of(const Taken& taken) {
        for (const Session session : k_sessions) {
            if (taken.m_session == &stand_in(session).session()) { return session; }
        }
        ADD_FAILURE() << "a job of no session of the world";
        return Session::R;
    }

    uint32_t& pending(Session session) { return m_pending.at(static_cast<size_t>(session)); }

    /// The units posted on `list`'s semaphore and not taken (counted by taking them, then added
    /// back: no thread runs).
    static uint32_t units(RunList& list) {
        uint32_t count = 0;
        while (list.try_take_unit()) { ++count; }
        list.add_units(count);
        return count;
    }

    /// Whether a job of `session` may start now on a thread that claims a place of the reserve
    /// (`reserved`) or not, counted from the world's own facts.
    bool may_start(Session session, bool reserved) {
        const anira::SessionElement& element = stand_in(session).session();
        return pending(session) > 0 && element.free_job_chunks() > 0 &&
               model_of(session)->free_instances() > 0 &&
               (!reserved || m_lists.m_reserve.running() < m_lists.m_reserve.limit());
    }

    /// Whether a thread asleep on `list`'s semaphore may start a pending job now.
    bool startable_on(const RunList& list) {
        const bool normal_on_realtime = m_lists.normal_on_realtime();
        if (&list == &m_lists.m_realtime) {
            return may_start(Session::R, true) || may_start(Session::R2, true) ||
                   (normal_on_realtime && may_start(Session::N, true));
        }
        return !normal_on_realtime && may_start(Session::N, false);
    }

    Thread* find(Kind kind,
                 bool idle,
                 const Thread* other = nullptr,
                 const Thread* another = nullptr) {
        for (Thread& thread : m_threads) {
            if (&thread != other && &thread != another && thread.m_kind == kind &&
                thread.m_job.has_value() != idle) {
                return &thread;
            }
        }
        return nullptr;
    }

    bool join(Kind kind) {
        const auto of_kind = std::ranges::count_if(m_threads, [kind](const Thread& thread) {
            return thread.m_kind == kind;
        });
        if (std::cmp_equal(of_kind, k_most_of_a_kind) || m_threads.size() == k_most_threads) {
            return false;
        }
        auto object = std::make_unique<InferenceThread>(
            m_lists,
            ANIRA_WAIT_BLOCKING,
            kind == Kind::Normal ? ThreadGroup::Normal : ThreadGroup::Realtime,
            classes_of(kind));
        object->enter_lists();
        m_threads.push_back(Thread{.m_kind = kind, .m_object = std::move(object)});
        return true;
    }

    bool leave(Kind kind) {
        Thread* const thread = find(kind, /*idle=*/true);
        if (thread == nullptr) { return false; }
        m_threads.erase(m_threads.begin() + (thread - m_threads.data()));  // counted out
        return true;
    }

    bool submit(Session session) {
        if (pending(session) == k_most_pending.at(static_cast<size_t>(session))) { return false; }
        anira::SessionElement& element = stand_in(session).session();
        const ChunkRef ref{.m_entry = 0,
                           .m_offer = ChunkRef::k_job | 1U,
                           .m_model = model_of(session),
                           .m_deadline_ns = INT64_MAX};
        if (!element.m_actor.push_shared(ref)) {
            ADD_FAILURE() << "the ring of " << name_of(session) << " is full";
            return false;
        }
        ++pending(session);
        static_cast<void>(m_lists.post_for_job(element, ref));
        return true;
    }

    /// A pick's result: the job it took, if any.
    void took(Thread& thread, bool picked, const Taken& taken) {
        if (!picked) { return; }
        if (taken.m_reserved && m_lists.m_reserve.running() > m_lists.m_reserve.limit()) {
            m_reserve_overrun = true;
        }
        --pending(session_of(taken));
        thread.m_job = taken;
    }

    /// A wake: the thread holds a unit, then picks.
    void take(Thread& thread) {
        Taken taken;
        const bool picked = thread.m_object->pick(taken, /*looping=*/false);
        took(thread, picked, taken);
    }

    bool wake(Kind kind) {
        Thread* const thread = find(kind, /*idle=*/true);
        if (thread == nullptr || !thread->m_object->sleep_list().try_take_unit()) { return false; }
        take(*thread);
        return true;
    }

    /// The idle threads of a race, distinct: the first, the second, the third (null without).
    std::optional<std::array<Thread*, 3>> racers(const Event& event) {
        Thread* const first = find(event.m_kind, /*idle=*/true);
        if (first == nullptr) { return std::nullopt; }
        Thread* const second = find(event.m_second, /*idle=*/true, first);
        if (second == nullptr) { return std::nullopt; }
        Thread* third = nullptr;
        if (event.m_three) {
            third = find(event.m_third, /*idle=*/true, first, second);
            if (third == nullptr) { return std::nullopt; }
        }
        return std::array<Thread*, 3>{first, second, third};
    }

    bool race(const Event& event) {
        const std::optional<std::array<Thread*, 3>> threads = racers(event);
        if (!threads.has_value()) { return false; }
        // All woken at once: each holds a unit of its semaphore.
        size_t woken = 0;
        for (Thread* thread : *threads) {
            if (thread == nullptr) { continue; }
            if (!thread->m_object->sleep_list().try_take_unit()) {
                for (size_t i = 0; i < woken; ++i) {
                    threads->at(i)->m_object->sleep_list().add_units(1);
                }
                return false;
            }
            ++woken;
        }
        Race race{.m_point = event.m_point, .m_armed = true};
        for (size_t i = 1; i < woken; ++i) {
            race.m_others.at(race.m_count++) = threads->at(i)->m_object.get();
        }
        RunList::set_pick_seam(&pick_inside, &race);
        Taken taken;
        const bool picked = threads->at(0)->m_object->pick(taken, /*looping=*/false);
        RunList::set_pick_seam(nullptr, nullptr);
        // A first pick that never reached the point: the others pick behind it.
        if (race.m_armed) { race.pick_all(); }
        for (size_t i = 0; i < race.m_count; ++i) {
            took(*threads->at(i + 1), race.m_took.at(i), race.m_taken.at(i));
        }
        took(*threads->at(0), picked, taken);
        return true;
    }

    void finish(Thread& thread) {
        if (!thread.m_job.has_value()) { return; }
        thread.m_object->finish_job(*thread.m_job, /*looping=*/false, nullptr);
        thread.m_job.reset();
    }

    bool end(Kind kind, Session session) {
        for (Thread& thread : m_threads) {
            if (thread.m_kind == kind && thread.m_job.has_value() &&
                session_of(*thread.m_job) == session) {
                finish(thread);
                return true;
            }
        }
        return false;
    }

    std::unique_ptr<anira_test::SlotsOnly> m_m = anira_test::slots_only(2);
    std::unique_ptr<anira_test::SlotsOnly> m_m2 = anira_test::slots_only(1);
    anira_test::JobStandIn m_r{60, 2, 8};
    anira_test::JobStandIn m_r2{50, 1, 8};
    anira_test::JobStandIn m_n{0, 2, 8};
    RunLists m_lists;
    std::vector<Thread> m_threads;
    std::array<uint32_t, 3> m_pending{};
    uint32_t m_hard = 0;
    bool m_reserve_overrun = false;
};

}  // namespace

// The search: every state the events reach, each checked after the event that reached it and
// drained once.
TEST(UnitProtocol, EverySmallStateKeepsAUnitForWorkAThreadMayStart) {
#if defined(ANIRA_WITH_TSAN)
    GTEST_SKIP() << "the search runs no second thread: nothing for ThreadSanitizer to see, at the "
                    "cost of many minutes";
#endif
    const std::vector<Event> events = every_event();
    std::unordered_set<uint64_t> seen;
    std::deque<std::vector<Event>> frontier;
    {
        World world;
        seen.insert(world.key());
    }
    frontier.emplace_back();
    size_t states = 1;
    while (!frontier.empty()) {
        const std::vector<Event> path = std::move(frontier.front());
        frontier.pop_front();
        // The events that apply in the state the path reaches: one replay to learn them, one
        // each to apply them.
        std::vector<Event> applying;
        {
            World world;
            for (const Event& step : path) { ASSERT_TRUE(world.apply(step)) << text_of(path); }
            for (const Event& event : events) {
                if (world.applies(event)) { applying.push_back(event); }
            }
        }
        for (const Event& event : applying) {
            std::vector<Event> next = path;
            next.push_back(event);
            uint64_t key = 0;
            {
                World world;
                for (const Event& step : path) { ASSERT_TRUE(world.apply(step)) << text_of(path); }
                ASSERT_TRUE(world.apply(event)) << text_of(next);
                const std::string broken = world.violation();
                ASSERT_TRUE(broken.empty()) << broken << " after:" << text_of(next);
                key = world.key();
            }
            if (!seen.insert(key).second) { continue; }
            ++states;
            {
                World world;
                for (const Event& step : next) { ASSERT_TRUE(world.apply(step)); }
                const std::string left = world.drain();
                ASSERT_TRUE(left.empty()) << left << " after:" << text_of(next);
            }
            frontier.push_back(std::move(next));
        }
    }
    RecordProperty("states", static_cast<int>(states));
    std::printf("[ UnitProtocol ] %zu states\n", states);
}

#endif  // !defined(__EMSCRIPTEN__)
