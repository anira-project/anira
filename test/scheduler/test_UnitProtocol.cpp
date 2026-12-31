// The units' protocol of the two run lists (RunList.h, RunLists.h, #342) over every small state,
// on the production objects and without a thread: the run lists and the Hard reserve, Async
// stand-in sessions of both classes beside a Hard one, and thread objects whose steps the test
// calls itself, the pick (InferenceThread::pick, RunList::take and the settlement of the units it
// owes) apart from the end of what it took (InferenceThread::finish_job, finish_chunk: what the
// pick took given back, the looks and their posts). A breadth-first search over event paths, each
// replayed on the world reset:
//
//   the worlds  the Async world: the REALTIME list with two Async sessions, R (priority 60,
//               parallel 2) on a load M of two instances and R2 (priority 50, one job at a time: a
//               stateful model's, held by the pick that takes one) on a load M2 of one; the NORMAL
//               list with an Async session N (parallel 2) on M, the load Async handlers of both
//               classes share (D26). The Hard world: R2 replaced by a Hard session H (priority 80,
//               worker execution) on a model M3 of one instance, whose chunks its driver pushes
//               (#337's follow-up). The stateful Hard world: H's chunks run one at a time instead
//               (a stateful model's, on its own executor: held by the pick that takes one, no
//               instance), so its push's look reads the hold. In each, thread objects of REALTIME
//               work alone, of NORMAL work alone and of both, at most two of a kind and three in
//               all;
//   the events  a thread object made and counted in (a host's thread made, a group's start) or
//               counted out (its destruction); a job submitted (pushed, then its unit,
//               RunLists::post_for_job) or a chunk of H pushed by its driver (pushed, then its
//               look and its unit when the chunk may start, RunLists::post_for_chunk), at most two
//               pending per session (in the Async world also a job of two windows of R, R2 or N,
//               #346: one reference that stays at its ring's head until a pick claims its last
//               window, its windows counted pending and the key telling it from two jobs; R's and
//               R2's may pass its deadline, and their handlers drop late jobs, ANIRA_LATE_DROP, so
//               the next pick claims every window left at once and pops it, #354), and
//               either with an idle thread's pick between its push and
//               its look (the driver's push racing a pick: the pick may take the chunk and the
//               instance or the hold the look reads, #337's follow-up); a chunk of H pushed and an
//               idle thread's pick with that push's look inside it, where its scan chose a session,
//               took a hold or claimed an instance, and optionally the driver's next push behind
//               the look; a pick's scan torn (the scan seam: behind its read of a session's ring,
//               work of that session is pushed and another idle thread picks, so the scan misses
//               it while that work's unit goes into the other pick, the real-time review's finding
//               1 of #337's follow-up); an idle thread's wake (a unit of its semaphore taken, then
//               its pick); a
//               race: idle threads woken at once, one or two of them picking inside the first's
//               pick (the pick seam: where its scan chose a session, took the hold of a
//               one-at-a-time session, found the held ring empty, or claimed an instance), as
//               threads that win its chunk or look while it holds its claims would; a control step
//               inside a pick (a thread object counted in or out, which may move the route of
//               NORMAL units, a Hard place added or taken back, where its scan chose a session or
//               claimed an instance; a job submitted or a chunk pushed, or another thread's pick
//               and the end of what it took, at any of the four points); FoundEmpty's window, in a
//               world with a session whose work runs one at a time, R2 or the stateful H (another
//               thread runs its work where the pick chose it, then where it found its held ring
//               empty its work is pushed and a third thread may pick: the pick lets it go with work
//               on its ring; a race or a single step armed at FoundEmpty reaches it only so, and
//               runs behind the pick otherwise); a job's or a chunk's end; a Hard session's places
//               added or taken back (RunLists::add_hard), at most two; a removal of a variant
//               with jobs in flight (#359) on an Async session (RunLists::withdraw_jobs): the
//               session set aside, inside the aside one other thread's step (a job of the session
//               ends and its look reads the session away, a job of it is submitted, an idle thread
//               takes a unit and picks without seeing it) or none, the first job on its ring
//               withdrawn or none (a job of two windows a pick partly claimed included: its
//               reference at the head leaves, the rest of its windows cut, JobTable::end_unclaimed,
//               while the window claimed runs on its thread), the session back on its list with
//               the removal's unit;
//   the units   on each semaphore after every event, three at most (three wake every thread):
//               an inference thread's post never raises the count above the threads that take
//               units there (InferenceThread::owe_unit), a driver's or a submit's may;
//   after each  the invariant of the units (spurious ones allowed, a missing one never): a
//               semaphore with an idle thread object asleep on it and a job or a chunk its threads
//               may start now holds a unit; and a place of the Hard reserve claimed only within its
//               limit;
//   each state  liveness: the threads alone (a wake while a unit is posted, an end otherwise,
//               nothing submitted) run every pending job or chunk of a class some thread serves.
//
// A path that breaks either prints its events. The state a path reaches is keyed by what the
// protocol reads: the threads by kind, idle or running work of which session; the work pending;
// the units; the Hard places. Units above three on a semaphore are taken off after every event
// (three wake every thread; fewer units are the harder case, so none is pruned in their favour),
// which keeps the key exact; a key seen once is not searched again. Every replay checks that it
// reached the key it was stored under.

#if !defined(__EMSCRIPTEN__)

#include <anira/abi/core.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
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
#include <unordered_map>
#include <utility>
#include <vector>

#include "run_list_support.h"
#include "scheduler/Actor.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/JobTable.h"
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
/// The units a semaphore keeps across events: one for every thread.
constexpr uint32_t k_most_units = 3;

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

const char* name_of(PickSeamPoint point) {
    switch (point) {
        case PickSeamPoint::Chosen: return "Chosen";
        case PickSeamPoint::Held: return "Held";
        case PickSeamPoint::FoundEmpty: return "FoundEmpty";
        case PickSeamPoint::Claimed: return "Claimed";
        case PickSeamPoint::OfferPopped: return "OfferPopped";
        case PickSeamPoint::Scanned: return "Scanned";
    }
    return "?";
}

/// The sessions: H (Hard), R and R2 on the REALTIME list, N on the NORMAL list.
enum class Session : uint8_t { R, R2, N, H };
constexpr std::array<Session, 4> k_sessions{Session::R, Session::R2, Session::N, Session::H};
constexpr std::array<uint32_t, 4> k_most_pending{2, 2, 2, 2};
constexpr uint32_t k_most_hard = 2;

const char* name_of(Session session) {
    switch (session) {
        case Session::R: return "R";
        case Session::R2: return "R2";
        case Session::N: return "N";
        case Session::H: return "H";
    }
    return "?";
}

/// What puts work of `session` on its ring: a submit, or the push of H's driver.
const char* verb_of(Session session) {
    return session == Session::H ? "push " : "submit ";
}

/// One step of a path.
struct Event {
    enum class Type : uint8_t {
        Join,              ///< a thread object of m_kind counted in
        Leave,             ///< an idle one counted out
        Submit,            ///< a job of m_session (H: a chunk its driver pushes)
        SubmitWindows,     ///< a job of two windows of m_session (R, R2, N: #346), one reference
                           ///< that stays at its ring's head until a pick claims its last window
        SplitSubmit,       ///< the same, an idle m_kind thread picking between push and look
        Wake,              ///< an idle m_kind thread takes a unit and picks
        Race,              ///< m_kind picks; m_second (and m_third) pick inside it at m_point
        Inside,            ///< m_kind picks; the control step m_inner runs inside it at m_point
        InsideFoundEmpty,  ///< m_kind picks; inside it an m_second thread runs m_session's
                           ///< work (one at a time) at Chosen, then at FoundEmpty work of
                           ///< m_session is pushed and, with m_three, an idle m_third thread
                           ///< picks
        Picks,             ///< (a step only) an idle m_kind thread takes a unit and picks
        LateLook,          ///< a chunk of H pushed; m_kind picks; inside it at m_point the
                           ///< push's look, then with m_three another chunk of H pushed
        Look,              ///< (a step only) the look of H's last push
        InsideScan,        ///< m_kind picks; behind its scan's read of m_session's ring, work
                           ///< of m_session is pushed (and posted or looked at) and an idle
                           ///< m_second thread picks
        End,               ///< a job or chunk of m_session on an m_kind thread ends
        Late,              ///< the deadline of m_session's job of several windows at its ring's
                           ///< head passes (ANIRA_LATE_DROP: the next claim takes every window
                           ///< left, #354)
        HardUp,            ///< a Hard place added
        HardDown,          ///< a Hard place taken back
        Withdraw,          ///< a removal on Async m_session: set aside, the step m_inner (End
                           ///< of its job on an m_second thread, Submit of it, Picks of an idle
                           ///< m_second thread; Withdraw for none) inside the aside, with
                           ///< m_three its ring's first job withdrawn, back with its unit
    };
    Type m_type = Type::Join;
    Kind m_kind = Kind::Realtime;
    Kind m_second = Kind::Realtime;  ///< Race: the second thread; Inside: a Join or Leave's kind
    Kind m_third = Kind::Realtime;   ///< Race with m_three: the third thread
    bool m_three = false;
    Session m_session = Session::R;  ///< Submit, SplitSubmit, End; Inside: a Submit's session
    PickSeamPoint m_point = PickSeamPoint::Chosen;
    Type m_inner = Type::Join;  ///< Inside: Join, Leave, Submit, HardUp, HardDown, or Wake:
                                ///< an idle m_second thread picks and what it took ends at once
};

/// The text of an Inside event's control step.
std::string text_of_inner(const Event& event) {
    switch (event.m_inner) {
        case Event::Type::Join: return std::string("join ") + name_of(event.m_second);
        case Event::Type::Leave: return std::string("leave ") + name_of(event.m_second);
        case Event::Type::Submit:
            return verb_of(event.m_session) + std::string(name_of(event.m_session));
        case Event::Type::HardUp: return "hard +1";
        case Event::Type::HardDown: return "hard -1";
        case Event::Type::Wake:
            return std::string(name_of(event.m_second)) + " picks and what it took ends";
        default: return "?";
    }
}

std::string text_of(const Event& event) {
    std::ostringstream text;
    switch (event.m_type) {
        case Event::Type::Join: text << "join " << name_of(event.m_kind); break;
        case Event::Type::Leave: text << "leave " << name_of(event.m_kind); break;
        case Event::Type::Submit:
            text << verb_of(event.m_session) << name_of(event.m_session);
            break;
        case Event::Type::SubmitWindows:
            text << "submit " << name_of(event.m_session) << " of two windows";
            break;
        case Event::Type::SplitSubmit:
            text << verb_of(event.m_session) << name_of(event.m_session) << ", "
                 << name_of(event.m_kind) << " picks between its push and its look";
            break;
        case Event::Type::Wake: text << "wake " << name_of(event.m_kind); break;
        case Event::Type::Race:
            text << "race: " << name_of(event.m_kind) << " picks, " << name_of(event.m_second);
            if (event.m_three) { text << " then " << name_of(event.m_third); }
            text << " pick inside it at " << name_of(event.m_point);
            break;
        case Event::Type::Inside:
            text << name_of(event.m_kind) << " picks; inside it at " << name_of(event.m_point)
                 << ": " << text_of_inner(event);
            break;
        case Event::Type::InsideFoundEmpty:
            text << name_of(event.m_kind)
                 << " picks; inside it at Chosen: " << name_of(event.m_second)
                 << " picks and what it took ends; at FoundEmpty: " << verb_of(event.m_session)
                 << name_of(event.m_session);
            if (event.m_three) { text << ", " << name_of(event.m_third) << " picks"; }
            break;
        case Event::Type::Picks: text << name_of(event.m_kind) << " picks"; break;
        case Event::Type::LateLook:
            text << "push H, " << name_of(event.m_kind) << " picks; inside it at "
                 << name_of(event.m_point) << ": its look";
            if (event.m_three) { text << ", push H"; }
            break;
        case Event::Type::Look: text << "H's look"; break;
        case Event::Type::InsideScan:
            text << name_of(event.m_kind) << " picks; its scan read " << name_of(event.m_session)
                 << ", then " << verb_of(event.m_session) << name_of(event.m_session) << ", "
                 << name_of(event.m_second) << " picks";
            break;
        case Event::Type::End:
            text << "end " << name_of(event.m_session) << " on " << name_of(event.m_kind);
            break;
        case Event::Type::Late:
            text << "the deadline of " << name_of(event.m_session)
                 << "'s job of two windows passes";
            break;
        case Event::Type::HardUp: text << "hard +1"; break;
        case Event::Type::HardDown: text << "hard -1"; break;
        case Event::Type::Withdraw:
            text << "remove a variant of " << name_of(event.m_session) << " (withdraws "
                 << (event.m_three ? "its first job" : "no job") << "); while it is aside: ";
            switch (event.m_inner) {
                case Event::Type::End:
                    text << "end " << name_of(event.m_session) << " on " << name_of(event.m_second);
                    break;
                case Event::Type::Submit: text << "submit " << name_of(event.m_session); break;
                case Event::Type::Picks: text << name_of(event.m_second) << " picks"; break;
                default: text << "nothing"; break;
            }
            break;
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
            events.push_back(
                {.m_type = Event::Type::SplitSubmit, .m_kind = kind, .m_session = session});
        }
        for (const Kind second : k_kinds) {
            for (const PickSeamPoint point : {PickSeamPoint::Chosen,
                                              PickSeamPoint::Held,
                                              PickSeamPoint::FoundEmpty,
                                              PickSeamPoint::Claimed}) {
                events.push_back({.m_type = Event::Type::Race,
                                  .m_kind = kind,
                                  .m_second = second,
                                  .m_point = point});
            }
            for (const PickSeamPoint point : {PickSeamPoint::Chosen, PickSeamPoint::Claimed}) {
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
        for (const PickSeamPoint point : {PickSeamPoint::Chosen,
                                          PickSeamPoint::Held,
                                          PickSeamPoint::FoundEmpty,
                                          PickSeamPoint::Claimed}) {
            // Where the scan chose or the pick claimed: a count's change, a Hard place.
            const bool counts = point == PickSeamPoint::Chosen || point == PickSeamPoint::Claimed;
            for (const Kind other : k_kinds) {
                for (const Event::Type inner :
                     {Event::Type::Join, Event::Type::Leave, Event::Type::Wake}) {
                    if (inner != Event::Type::Wake && !counts) { continue; }
                    events.push_back({.m_type = Event::Type::Inside,
                                      .m_kind = kind,
                                      .m_second = other,
                                      .m_point = point,
                                      .m_inner = inner});
                }
            }
            for (const Session session : k_sessions) {
                events.push_back({.m_type = Event::Type::Inside,
                                  .m_kind = kind,
                                  .m_session = session,
                                  .m_point = point,
                                  .m_inner = Event::Type::Submit});
            }
            if (!counts) { continue; }
            for (const Event::Type inner : {Event::Type::HardUp, Event::Type::HardDown}) {
                events.push_back({.m_type = Event::Type::Inside,
                                  .m_kind = kind,
                                  .m_point = point,
                                  .m_inner = inner});
            }
        }
        // A scan is no snapshot: work pushed on a ring the scan has read, and another thread's
        // pick, behind that read.
        for (const Session scanned : k_sessions) {
            for (const Kind other : k_kinds) {
                events.push_back({.m_type = Event::Type::InsideScan,
                                  .m_kind = kind,
                                  .m_second = other,
                                  .m_session = scanned});
            }
        }
        // H's chunks run on the threads that serve REALTIME work, and so does the work of R2 or
        // of the stateful H that FoundEmpty's window runs, the picker's and the others' alike.
        if (kind == Kind::Normal) { continue; }
        // H's look inside a pick of a thread that may take H's chunk.
        for (const PickSeamPoint point :
             {PickSeamPoint::Chosen, PickSeamPoint::Held, PickSeamPoint::Claimed}) {
            for (const bool next : {false, true}) {
                events.push_back({.m_type = Event::Type::LateLook,
                                  .m_kind = kind,
                                  .m_three = next,
                                  .m_point = point});
            }
        }
        // FoundEmpty's window.
        for (const Session held : {Session::R2, Session::H}) {
            for (const Kind second : {Kind::Realtime, Kind::Both}) {
                events.push_back({.m_type = Event::Type::InsideFoundEmpty,
                                  .m_kind = kind,
                                  .m_second = second,
                                  .m_session = held});
                for (const Kind third : {Kind::Realtime, Kind::Both}) {
                    events.push_back({.m_type = Event::Type::InsideFoundEmpty,
                                      .m_kind = kind,
                                      .m_second = second,
                                      .m_third = third,
                                      .m_three = true,
                                      .m_session = held});
                }
            }
        }
    }
    for (const Session session : k_sessions) {
        events.push_back({.m_type = Event::Type::Submit, .m_session = session});
        if (session != Session::H) {
            events.push_back({.m_type = Event::Type::SubmitWindows, .m_session = session});
        }
        // A deadline passes for the REALTIME list's jobs: R's (claimed behind an instance) and R2's
        // (claimed behind its hold), the two legs of RunList::take; N's list runs R's leg. Only a
        // claim reads it (a scan reads no deadline), so a deadline that passes inside a pick,
        // ahead of its claim, is this event ahead of that pick.
        if (session == Session::R || session == Session::R2) {
            events.push_back({.m_type = Event::Type::Late, .m_session = session});
        }
    }
    events.push_back({.m_type = Event::Type::HardUp});
    events.push_back({.m_type = Event::Type::HardDown});
    // A removal of a variant on each Async session, with one other thread's step inside the
    // aside or none, withdrawing the ring's first job or none.
    for (const Session session : {Session::R, Session::R2, Session::N}) {
        for (const bool one : {false, true}) {
            events.push_back({.m_type = Event::Type::Withdraw,
                              .m_three = one,
                              .m_session = session,
                              .m_inner = Event::Type::Withdraw});
            events.push_back({.m_type = Event::Type::Withdraw,
                              .m_three = one,
                              .m_session = session,
                              .m_inner = Event::Type::Submit});
            for (const Kind kind : k_kinds) {
                for (const Event::Type inner : {Event::Type::End, Event::Type::Picks}) {
                    events.push_back({.m_type = Event::Type::Withdraw,
                                      .m_second = kind,
                                      .m_three = one,
                                      .m_session = session,
                                      .m_inner = inner});
                }
            }
        }
    }
    return events;
}

class World;

/// What runs inside a pick (the pick seam), once, at its point: the picks of a race's other
/// threads, in order, or a control step.
struct Inside {
    World* m_world = nullptr;
    PickSeamPoint m_point = PickSeamPoint::Chosen;
    bool m_armed = false;
    // A race: the other threads' objects, what they took.
    std::array<InferenceThread*, 2> m_others{};
    size_t m_count = 0;
    std::array<bool, 2> m_took{};
    std::array<Taken, 2> m_taken{};
    // Control steps, each at its point, in order, and the picking object (which a Leave and the
    // steps' picks spare).
    std::array<std::pair<PickSeamPoint, Event>, 3> m_steps{};
    size_t m_num_steps = 0;
    size_t m_next_step = 0;
    const InferenceThread* m_picker = nullptr;
    const anira::SessionElement* m_scanned = nullptr;  ///< Scanned: the session read
    bool m_ran_ahead = false;    ///< a step ran ahead of the pick's claim of a place
    bool m_look_inside = false;  ///< a Look step ran inside the pick, at its point

    /// The race's other picks, or the steps armed at `point` (all of them for nullopt: behind
    /// a pick that never reached their points).
    void run(std::optional<PickSeamPoint> point = std::nullopt);
};

/// How often a pick of a race or of a step inside one passed each seam point, and how often
/// something ran there (a race's other picks, a step that applied), over the search: each point
/// must have had both, or the search did not reach that leg of RunList::take with something that
/// can break it.
std::array<uint64_t, 6> g_passed{};
std::array<uint64_t, 6> g_fired{};
/// How often a pick that found the held ring of R2 or the stateful H empty let it go with work
/// pushed on it meanwhile and no unit left on the REALTIME semaphore, the state in which the
/// pick's rescan behind the let-go takes that work or owes for it (RunList::take).
uint64_t g_let_go_refilled = 0;
/// How often a pick took H's chunk between its push and its look, and the look posted nothing:
/// one race the pick's owed unit is for (RunList::take).
uint64_t g_push_look_spent = 0;
/// How often the look of a LateLook event ran inside the pick, at its point, and posted nothing,
/// the pick taking H's chunk: the look that read the pick's claim.
uint64_t g_late_look_spent = 0;
/// How often a pick took a window of a job of several windows (#346) that stayed at its ring's
/// head: the pick that owes the next window's unit where it may start (RunList::take).
uint64_t g_window_stayed = 0;
/// How often a pick claimed every window left of a job at once, its deadline passed (#354): the
/// pick that pops a job at an earlier window's claim and owes no next window's unit.
uint64_t g_window_cut = 0;
/// How often a removal's withdrawal ran another thread's step while its session was aside, and
/// how many jobs the withdrawals took off (#359).
uint64_t g_aside_steps = 0;
uint64_t g_withdrawn_jobs = 0;
/// How often a withdrawal took a job of several windows off with a window of it claimed (the
/// reference at its ring's head, the rest of its windows cut), and with that window still
/// running on a thread.
uint64_t g_withdrawn_partly = 0;
uint64_t g_withdrawn_running = 0;

bool held_queued_without_unit(World& world);

void run_inside(void* context, PickSeamPoint point) {
    ++g_passed.at(static_cast<size_t>(point));
    auto& inside = *static_cast<Inside*>(context);
    if (!inside.m_armed || point != inside.m_point) { return; }
    inside.run(point);
    if (point == PickSeamPoint::FoundEmpty && held_queued_without_unit(*inside.m_world)) {
        ++g_let_go_refilled;
    }
}

/// The scan seam: the steps armed at Scanned run behind the scan's read of their session's ring.
void run_scanned(void* context, const anira::SessionElement& session) {
    ++g_passed.at(static_cast<size_t>(PickSeamPoint::Scanned));
    auto& inside = *static_cast<Inside*>(context);
    if (!inside.m_armed || inside.m_point != PickSeamPoint::Scanned ||
        &session != inside.m_scanned) {
        return;
    }
    inside.run(PickSeamPoint::Scanned);
}

/// The sessions a world holds: the Async world R, R2 and N; the Hard worlds H, R and N, H's
/// chunks on an instance (Hard) or one at a time (StatefulHard).
enum class Shape : uint8_t { Async, Hard, StatefulHard };

/// The world a path builds.
class World {
public:
    explicit World(Shape shape) : m_shape(shape) {
        m_threads.reserve(k_most_threads + 1);  // a join inside a pick moves no thread
        m_n.session().m_work_class = ANIRA_THREAD_NORMAL;
        for (const Session session : k_sessions) {
            if (holds(session)) { list_of(session).add(element(session)); }
        }
    }

    ~World() {
        reset();
        for (const Session session : k_sessions) {
            if (holds(session)) { list_of(session).remove(element(session)); }
        }
    }

    World(const World&) = delete;
    World& operator=(const World&) = delete;
    World(World&&) = delete;
    World& operator=(World&&) = delete;

    /// Back to the world as made: what the threads took ends, the thread objects go (counted
    /// out), the jobs and chunks left on the rings are popped, the Hard places and the units go.
    void reset() {
        for (Thread& thread : m_threads) { finish(thread); }
        m_threads.clear();
        if (m_hard > 0) { static_cast<void>(m_lists.add_hard(-static_cast<int32_t>(m_hard))); }
        m_hard = 0;
        for (const Session session : k_sessions) {
            anira::scheduler::Actor& actor = element(session).m_actor;
            uint64_t head = 0;
            ChunkRef ref;
            while (actor.peek(head, ref)) { static_cast<void>(actor.pop(head)); }
            pending(session) = 0;
            m_next_slot = 0;
        }
        for (RunList* list : {&m_lists.m_realtime, &m_lists.m_normal}) {
            while (list->try_take_unit()) {}
            list->restart_turn();  // a replay reads the sessions in the order the path did
        }
        m_reserve_overrun = false;
    }

    /// Whether `event` applies here (apply() then changes the world and returns true).
    bool applies(const Event& event) {
        switch (event.m_type) {
            case Event::Type::Join: return may_join(event.m_kind);
            case Event::Type::Leave: return find(event.m_kind, /*idle=*/true) != nullptr;
            case Event::Type::Submit: return may_submit(event.m_session);
            case Event::Type::SubmitWindows:
                // The Async world's alone: the Hard worlds keep their size (a window's pick takes
                // no Hard chunk; the Async world runs every leg of RunList::take for jobs).
                return m_shape == Shape::Async && may_submit(event.m_session, 2);
            case Event::Type::SplitSubmit:
                return may_submit(event.m_session) && wakes(event.m_kind);
            case Event::Type::Wake: return wakes(event.m_kind);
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
            case Event::Type::Inside: {
                const Thread* const picker = find(event.m_kind, /*idle=*/true);
                return picker != nullptr && units(picker->m_object->sleep_list()) > 0 &&
                       control_applies(inner_of(event),
                                       picker->m_object.get(),
                                       /*picker_holds_unit=*/false);
            }
            case Event::Type::InsideFoundEmpty: {
                const Thread* const picker = find(event.m_kind, /*idle=*/true);
                return picker != nullptr && units(picker->m_object->sleep_list()) > 0 &&
                       control_applies(Event{.m_type = Event::Type::Wake, .m_kind = event.m_second},
                                       picker->m_object.get(),
                                       /*picker_holds_unit=*/false) &&
                       may_submit(event.m_session) &&
                       element(event.m_session).m_actor.one_at_a_time();
            }
            case Event::Type::End:
                return std::ranges::any_of(m_threads, [&](const Thread& thread) {
                    return thread.m_kind == event.m_kind && thread.m_job.has_value() &&
                           session_of(*thread.m_job) == event.m_session;
                });
            case Event::Type::Late: return may_pass_deadline(event.m_session);
            case Event::Type::HardUp: return m_hard < k_most_hard;
            case Event::Type::HardDown: return m_hard > 0;
            case Event::Type::LateLook: {
                const Thread* const picker = find(event.m_kind, /*idle=*/true);
                const uint32_t pushes = event.m_three ? 2 : 1;
                return picker != nullptr && units(picker->m_object->sleep_list()) > 0 &&
                       may_submit(Session::H) &&
                       pending(Session::H) + pushes <=
                           k_most_pending.at(static_cast<size_t>(Session::H));
            }
            case Event::Type::InsideScan: {
                const Thread* const picker = find(event.m_kind, /*idle=*/true);
                return picker != nullptr && units(picker->m_object->sleep_list()) > 0 &&
                       may_submit(event.m_session) &&
                       find(event.m_second, /*idle=*/true, picker->m_object.get()) != nullptr;
            }
            case Event::Type::Withdraw: return withdraw_applies(event);
            case Event::Type::Picks:
            case Event::Type::Look: return false;  // a step inside a pick only
        }
        return false;
    }

    /// Applies `event`: false when it does not apply here (nothing changed then). The units
    /// above k_most_units go behind it.
    bool apply(const Event& event) {
        m_claim_limit = m_lists.m_reserve.limit();
        const bool applied = apply_event(event);
        for (RunList* list : {&m_lists.m_realtime, &m_lists.m_normal}) {
            uint32_t count = units(*list);
            while (count > k_most_units && list->try_take_unit()) { --count; }
        }
        return applied;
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
                       " semaphore has an idle thread and work it may start, and no unit";
            }
        }
        if (m_reserve_overrun) { return "a place of the Hard reserve was claimed above its limit"; }
        return {};
    }

    /// Liveness: the threads alone run every pending job and chunk of a class some thread
    /// serves. Empty, or what was left.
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
        return left.empty() ? std::string() : "work never ran:" + left;
    }

    /// What the protocol reads, as one word.
    uint64_t key() {
        uint64_t key = 0;
        const auto put = [&key](uint64_t value, uint32_t bits) { key = (key << bits) | value; };
        for (const Kind kind : k_kinds) {
            std::array<uint64_t, 5> counts{};  // idle, then running work of R, R2, N, H
            for (const Thread& thread : m_threads) {
                if (thread.m_kind != kind) { continue; }
                const size_t at = thread.m_job.has_value()
                                      ? 1 + static_cast<size_t>(session_of(*thread.m_job))
                                      : 0;
                ++counts.at(at);
            }
            for (const uint64_t count : counts) { put(count, 2); }
        }
        for (const Session session : k_sessions) {
            put(pending(session), 2);
            // Whether the pending work is a job of several windows: one reference, not two; and
            // whether that job's deadline passed (its next claim takes every window left).
            uint64_t head = 0;
            ChunkRef ref;
            const bool several = element(session).m_actor.peek(head, ref) && ref.several_windows();
            put(several ? 1U : 0U, 1);
            put(several && past_deadline(session, ref) ? 1U : 0U, 1);
        }
        put(units(m_lists.m_realtime), 2);
        put(units(m_lists.m_normal), 2);
        put(m_hard, 2);
        return key;
    }

    /// Whether a thread runs a window of the job of `session` that names ticket slot `slot` now.
    bool runs_window_of(Session session, uint32_t slot) {
        return std::ranges::any_of(m_threads, [&](const Thread& thread) {
            return thread.m_job.has_value() && thread.m_job->m_job &&
                   session_of(*thread.m_job) == session && thread.m_job->m_ticket_slot == slot;
        });
    }

    /// Whether the ring of the world's session whose work runs one at a time (R2, the stateful H)
    /// holds work and the REALTIME semaphore no unit.
    bool held_queued_without_unit() {
        for (const Session session : {Session::R2, Session::H}) {
            const anira::scheduler::Actor& actor = element(session).m_actor;
            if (holds(session) && actor.one_at_a_time() && !actor.empty()) {
                return units(m_lists.m_realtime) == 0;
            }
        }
        return false;
    }

    /// A control step inside a pick (Inside::run): whether it applied.
    bool control(const Event& step, const InferenceThread* picker, bool picker_holds_unit) {
        if (!control_applies(step, picker, picker_holds_unit)) { return false; }
        switch (step.m_type) {
            case Event::Type::Join: return join(step.m_kind);
            case Event::Type::Leave: return leave(step.m_kind, picker);
            case Event::Type::Submit: return submit(step.m_session, nullptr);
            case Event::Type::HardUp: return hard(1);
            case Event::Type::HardDown: return hard(-1);
            case Event::Type::Wake: return runs_a_job(step.m_kind, picker);
            case Event::Type::Picks: return picks(step.m_kind, picker);
            case Event::Type::Look: {
                m_look_posted = look_after_push(Session::H);
                return true;
            }
            default: return false;
        }
    }

private:
    struct Thread {
        Kind m_kind = Kind::Realtime;
        std::unique_ptr<InferenceThread> m_object;
        std::optional<Taken> m_job;  ///< the job or chunk it runs, taken by its last pick
    };

    bool apply_event(const Event& event) {
        if (!applies(event)) { return false; }
        switch (event.m_type) {
            case Event::Type::Join: return join(event.m_kind);
            case Event::Type::Leave: return leave(event.m_kind, nullptr);
            case Event::Type::Submit: return submit(event.m_session, nullptr);
            case Event::Type::SubmitWindows: return submit(event.m_session, nullptr, 2);
            case Event::Type::SplitSubmit:
                return submit(event.m_session, find(event.m_kind, /*idle=*/true));
            case Event::Type::Wake: return wake(event.m_kind);
            case Event::Type::Race: return race(event);
            case Event::Type::Inside:
            case Event::Type::InsideFoundEmpty:
            case Event::Type::LateLook:
            case Event::Type::InsideScan: return inside(event);
            case Event::Type::End: return end(event.m_kind, event.m_session);
            case Event::Type::Late: return pass_deadline(event.m_session);
            case Event::Type::HardUp: return hard(1);
            case Event::Type::HardDown: return hard(-1);
            case Event::Type::Withdraw: return withdraw(event);
            case Event::Type::Picks:
            case Event::Type::Look: return false;  // a step inside a pick only
        }
        return false;
    }

    /// Whether a removal on an Async session applies: the session is the world's, a job is on its
    /// ring when it withdraws one, and its step applies before the aside (the aside changes
    /// nothing it reads: an end, a submit, an idle thread with a unit).
    bool withdraw_applies(const Event& event) {
        if (!holds(event.m_session) || event.m_session == Session::H) { return false; }
        if (event.m_three && pending(event.m_session) == 0 &&
            event.m_inner != Event::Type::Submit) {
            return false;
        }
        switch (event.m_inner) {
            case Event::Type::End:
                return std::ranges::any_of(m_threads, [&](const Thread& thread) {
                    return thread.m_kind == event.m_second && thread.m_job.has_value() &&
                           session_of(*thread.m_job) == event.m_session;
                });
            case Event::Type::Submit: return may_submit(event.m_session);
            case Event::Type::Picks: {
                const Thread* const other = find(event.m_second, /*idle=*/true);
                return other != nullptr && units(other->m_object->sleep_list()) > 0;
            }
            default: return true;
        }
    }

    /// What a removal's withdrawal runs while its session is aside, and which job it takes off.
    struct Withdrawal {
        World* m_world = nullptr;
        Event m_event;
        Session m_session = Session::R;
        bool m_take = false;
        bool m_taken = false;
        uint32_t m_windows = 0;  ///< the windows the job it took off had left

        static bool withdrawn(void* context, const ChunkRef& ref) noexcept {
            auto& self = *static_cast<Withdrawal*>(context);
            if (!self.m_take || self.m_taken) { return false; }
            self.m_taken = true;
            self.m_windows = 1;
            if (ref.several_windows()) {
                // A job of several windows: every window no pick claimed is cut, as Core's
                // withdrawal cuts it (JobTable::end_unclaimed); the windows a pick claimed run
                // on their threads, and their ends look at the ring as every job's end does.
                anira::scheduler::JobTable& jobs = self.m_world->element(self.m_session).jobs();
                const anira::scheduler::JobRecord& record = jobs.record(ref.m_entry);
                const auto claimed = static_cast<uint32_t>(record.m_window_claims.load());
                self.m_windows = record.m_window_count.load() - claimed;
                if (claimed > 0) {
                    ++g_withdrawn_partly;
                    if (self.m_world->runs_window_of(self.m_session, ref.m_entry)) {
                        ++g_withdrawn_running;
                    }
                }
                jobs.end_unclaimed(ref.m_entry,
                                   ref.generation(),
                                   anira::scheduler::JobError::Removed,
                                   ref.several_windows());
            }
            return true;
        }

        static void aside(void* context, const anira::SessionElement& session) {
            static_cast<void>(session);
            auto& self = *static_cast<Withdrawal*>(context);
            World& world = *self.m_world;
            const Event& event = self.m_event;
            bool applied = false;
            switch (event.m_inner) {
                case Event::Type::End: applied = world.end(event.m_second, event.m_session); break;
                case Event::Type::Submit: applied = world.submit(event.m_session, nullptr); break;
                case Event::Type::Picks: applied = world.picks(event.m_second, nullptr); break;
                default: return;
            }
            if (applied) { ++g_aside_steps; }
        }
    };

    /// A removal of a variant on an Async session (RunLists::withdraw_jobs): its step inside the
    /// aside, the ring's first job withdrawn or none.
    bool withdraw(const Event& event) {
        Withdrawal withdrawal{.m_world = this,
                              .m_event = event,
                              .m_session = event.m_session,
                              .m_take = event.m_three};
        RunLists::set_withdraw_seam(&Withdrawal::aside, &withdrawal);
        const uint32_t taken =
            m_lists.withdraw_jobs(element(event.m_session), &Withdrawal::withdrawn, &withdrawal);
        RunLists::set_withdraw_seam(nullptr, nullptr);
        // The windows the job taken off had left (one for a job of one window).
        pending(event.m_session) -= taken > 0 ? withdrawal.m_windows : 0U;
        g_withdrawn_jobs += taken;
        return true;
    }

    /// A Hard place added (+1) or taken back (-1).
    bool hard(int32_t change) {
        m_hard = static_cast<uint32_t>(static_cast<int32_t>(m_hard) + change);
        static_cast<void>(m_lists.add_hard(change));
        return true;
    }

    static Event inner_of(const Event& event) {
        return Event{.m_type = event.m_inner,
                     .m_kind = event.m_second,
                     .m_session = event.m_session};
    }

    /// Whether a control step applies with `picker` in a pick (a Leave spares it).
    bool control_applies(const Event& step, const InferenceThread* picker, bool picker_holds_unit) {
        switch (step.m_type) {
            case Event::Type::Join: return may_join(step.m_kind);
            case Event::Type::Leave: return find(step.m_kind, /*idle=*/true, picker) != nullptr;
            case Event::Type::Submit: return may_submit(step.m_session);
            case Event::Type::HardUp: return m_hard < k_most_hard;
            case Event::Type::HardDown: return m_hard > 0;
            case Event::Type::Look: return true;  // behind its push, inside the same event
            case Event::Type::Wake:
            case Event::Type::Picks: {
                const Thread* const other = find(step.m_kind, /*idle=*/true, picker);
                if (other == nullptr) { return false; }
                // Before the picker takes its unit (the event's applies()), one of a shared
                // semaphore's units is the picker's.
                RunList& list = other->m_object->sleep_list();
                const bool shared =
                    !picker_holds_unit && picker != nullptr && &picker->sleep_list() == &list;
                return units(list) > (shared ? 1U : 0U);
            }
            default: return false;
        }
    }

    /// An idle thread of `kind` (not `picker`) takes a unit and picks; the job it took runs on.
    bool picks(Kind kind, const InferenceThread* picker) {
        Thread* const other = find(kind, /*idle=*/true, picker);
        if (other == nullptr || !other->m_object->sleep_list().try_take_unit()) { return false; }
        InferenceThread* const object = other->m_object.get();
        Taken taken;
        const bool picked = object->pick(taken, /*looping=*/false);
        took(thread_of(object), picked, taken);
        return true;
    }

    /// An idle thread of `kind` (not `picker`) takes a unit and picks, and what it took ends at
    /// once (a thread that runs a job between a pick's scan and its hold).
    bool runs_a_job(Kind kind, const InferenceThread* picker) {
        Thread* const other = find(kind, /*idle=*/true, picker);
        if (other == nullptr || !other->m_object->sleep_list().try_take_unit()) { return false; }
        Taken taken;
        if (other->m_object->pick(taken, /*looping=*/false)) {
            pending(session_of(taken)) -= taken.m_window_claim.m_count;
            end_of(*other->m_object, taken);
        }
        return true;
    }

    /// The end of what `object`'s pick took, behind its run: a job's or a chunk's.
    static void end_of(InferenceThread& object, const Taken& taken) {
        if (taken.m_job) {
            object.finish_job(taken, /*looping=*/false, nullptr);
        } else {
            object.finish_chunk(taken, /*looping=*/false, nullptr, /*served=*/false);
        }
    }

    anira::SessionElement& element(Session session) {
        switch (session) {
            case Session::R: return m_r.session();
            case Session::R2: return m_r2.session();
            case Session::N: return m_n.session();
            case Session::H: return m_h.session();
        }
        return m_r.session();
    }

    anira::engine::Loaded* model_of(Session session) const {
        switch (session) {
            case Session::R2: return m_m2.get();
            case Session::H: return m_shape == Shape::StatefulHard ? nullptr : m_m3.get();
            default: return m_m.get();
        }
    }

    Session session_of(const Taken& taken) {
        for (const Session session : k_sessions) {
            if (taken.m_session == &element(session)) { return session; }
        }
        ADD_FAILURE() << "work of no session of the world";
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
    /// (`reserved`) or not, or a chunk of H (no place: Hard work; one at a time, while H is not
    /// held), counted from the world's own facts.
    bool may_start(Session session, bool reserved) {
        if (pending(session) == 0) { return false; }
        if (session == Session::H && m_h.actor().one_at_a_time()) { return !m_h.actor().held(); }
        if (model_of(session)->free_instances() == 0) { return false; }
        if (session == Session::H) { return true; }
        const anira::SessionElement& jobs = element(session);
        const anira::scheduler::Actor& actor = jobs.m_actor;
        return !(actor.one_at_a_time() && actor.held()) && jobs.free_job_chunks() > 0 &&
               (!reserved || m_lists.m_reserve.running() < m_lists.m_reserve.limit());
    }

    /// Whether a thread asleep on `list`'s semaphore may start a pending job now.
    bool startable_on(const RunList& list) {
        const bool normal_on_realtime = m_lists.normal_on_realtime();
        if (&list == &m_lists.m_realtime) {
            return may_start(Session::H, false) || may_start(Session::R, true) ||
                   may_start(Session::R2, true) ||
                   (normal_on_realtime && may_start(Session::N, true));
        }
        return !normal_on_realtime && may_start(Session::N, false);
    }

    /// An idle thread of `kind`, not `other`'s and not `another`'s (thread objects).
    Thread* find(Kind kind,
                 bool idle,
                 const InferenceThread* other = nullptr,
                 const InferenceThread* another = nullptr) {
        for (Thread& thread : m_threads) {
            if (thread.m_object.get() != other && thread.m_object.get() != another &&
                thread.m_kind == kind && thread.m_job.has_value() != idle) {
                return &thread;
            }
        }
        return nullptr;
    }

    Thread* thread_of(const InferenceThread* object) {
        for (Thread& thread : m_threads) {
            if (thread.m_object.get() == object) { return &thread; }
        }
        return nullptr;
    }

    bool may_join(Kind kind) {
        const auto of_kind = std::ranges::count_if(m_threads, [kind](const Thread& thread) {
            return thread.m_kind == kind;
        });
        return std::cmp_less(of_kind, k_most_of_a_kind) && m_threads.size() < k_most_threads;
    }

    /// Whether a job of `windows` windows of `session` may be submitted (its windows pending).
    bool may_submit(Session session, uint32_t windows = 1) {
        return holds(session) &&
               pending(session) + windows <= k_most_pending.at(static_cast<size_t>(session));
    }

    /// Whether the world holds `session` (Shape).
    bool holds(Session session) const {
        switch (session) {
            case Session::R2: return m_shape == Shape::Async;
            case Session::H: return m_shape != Shape::Async;
            default: return true;
        }
    }

    RunList& list_of(Session session) {
        return session == Session::N ? m_lists.m_normal : m_lists.m_realtime;
    }

    /// Whether an idle thread of `kind` may wake: a unit on its semaphore.
    bool wakes(Kind kind) {
        const Thread* const thread = find(kind, /*idle=*/true);
        return thread != nullptr && units(thread->m_object->sleep_list()) > 0;
    }

    bool join(Kind kind) {
        if (!may_join(kind)) { return false; }
        auto object = std::make_unique<InferenceThread>(
            m_lists,
            ANIRA_WAIT_BLOCKING,
            kind == Kind::Normal ? ThreadGroup::Normal : ThreadGroup::Realtime,
            classes_of(kind));
        object->enter_lists();
        m_threads.push_back(Thread{.m_kind = kind, .m_object = std::move(object)});
        return true;
    }

    /// An idle thread of `kind` counted out, `spared` excepted (a thread inside its pick).
    bool leave(Kind kind, const InferenceThread* spared) {
        Thread* const thread = find(kind, /*idle=*/true, spared);
        if (thread == nullptr) { return false; }
        m_threads.erase(m_threads.begin() + (thread - m_threads.data()));  // counted out
        return true;
    }

    /// A job submitted, or a chunk of H pushed by its driver: pushed, `between`'s wake and pick
    /// (if any), then the push's post or look (look_after_push()).
    bool submit(Session session, Thread* between, uint32_t windows = 1) {
        if (!push(session, windows)) { return false; }
        bool took_it = false;
        if (between != nullptr && between->m_object->sleep_list().try_take_unit()) {
            take(*between);
            took_it = between->m_job.has_value() && session_of(*between->m_job) == session;
        }
        if (!look_after_push(session) && took_it) { ++g_push_look_spent; }
        return true;
    }

    /// A job's or H's chunk's push onto its ring, without what follows it. A job of several
    /// windows (#346) names a slot of its session's table whose windows are open (the table's
    /// first generation, 1), one reference for all of them; a job of one names slot 0, whose
    /// record no pick reads.
    bool push(Session session, uint32_t windows = 1) {
        anira::SessionElement& pushed = element(session);
        const bool chunk = session == Session::H;
        uint32_t slot = 0;
        if (windows > 1) {
            slot = m_next_slot++ % k_window_slots;
            // The record's error afresh, as a submit writes it: a removal's cut of an earlier
            // job of the slot (JobTable::end_unclaimed) left its own, which would cut this job's
            // windows at its first claim.
            anira::scheduler::JobRecord& record = pushed.jobs().record(slot);
            record.m_error.store(static_cast<uint32_t>(anira::scheduler::JobError::None));
            record.m_error_status.store(ANIRA_OK);
            pushed.jobs().open_windows(slot, windows);
            pushed.jobs().record(slot).m_deadline_ms.store(-1.0);  // none, until a Late event
        }
        const ChunkRef ref{.m_entry = slot,
                           .m_offer = chunk ? 0U
                                            : ChunkRef::k_job |
                                                  (windows > 1 ? ChunkRef::k_several_windows : 0U) |
                                                  1U,
                           .m_model = model_of(session),
                           .m_deadline_ns = chunk ? 1000 : INT64_MAX};
        if (!(chunk ? pushed.m_actor.push(ref) : pushed.m_actor.push_shared(ref))) {
            ADD_FAILURE() << "the ring of " << name_of(session) << " is full";
            return false;
        }
        pending(session) += windows;
        return true;
    }

    /// Whether the job of several windows `ref` names (at `session`'s ring's head) has a deadline
    /// that passed (the search's jobs have none until a Late event stores one long passed).
    bool past_deadline(Session session, const ChunkRef& ref) {
        const double deadline = element(session).jobs().record(ref.m_entry).m_deadline_ms.load();
        return deadline >= 0.0 && deadline < anira_now_ms();
    }

    /// Whether the deadline of `session`'s job may pass: the Async world's, a job of several
    /// windows at its ring's head none of whose windows a pick claimed yet, its deadline not
    /// passed. Behind its first window's claim the job's next claim takes its last window either
    /// way, so a deadline passed there is a state the search has (no new path, only more states).
    bool may_pass_deadline(Session session) {
        if (m_shape != Shape::Async || session == Session::H) { return false; }
        anira::SessionElement& jobs = element(session);
        uint64_t head = 0;
        ChunkRef ref;
        return jobs.m_actor.peek(head, ref) && ref.several_windows() &&
               static_cast<uint32_t>(jobs.jobs().record(ref.m_entry).m_window_claims.load()) == 0 &&
               !past_deadline(session, ref);
    }

    /// The deadline of `session`'s job at its ring's head passes: one long passed is stored, which
    /// its handler (ANIRA_LATE_DROP) reads at the job's next claim.
    bool pass_deadline(Session session) {
        if (!may_pass_deadline(session)) { return false; }
        uint64_t head = 0;
        ChunkRef ref;
        anira::SessionElement& jobs = element(session);
        static_cast<void>(jobs.m_actor.peek(head, ref));
        jobs.jobs().record(ref.m_entry).m_deadline_ms.store(0.0);
        return true;
    }

    /// What follows a push: a job's post (always), or the look of H's chunk and its unit when
    /// the chunk may start (woken for at once: the driver's wake behind its call). Whether it
    /// posted.
    bool look_after_push(Session session) {
        const anira::SessionElement& pushed = element(session);
        if (session != Session::H) {
            m_lists.post_for_job(pushed);
            return true;
        }
        if (!m_lists.post_for_chunk(pushed.m_actor, model_of(session))) { return false; }
        m_lists.m_realtime.wake(1);
        return true;
    }

    /// A pick's result: the job it took, if any.
    void took(Thread* thread, bool picked, const Taken& taken) {
        if (!picked) { return; }
        if (thread == nullptr) {
            ADD_FAILURE() << "a pick of a thread object that left";
            return;
        }
        // A claim within the limit at its time (m_claim_limit): a step inside the pick ahead
        // of its claim may change the limit; one behind it that lowers it leaves the claim to
        // run, as a limit that falls under running jobs does.
        if (taken.m_reserved && m_lists.m_reserve.running() > m_claim_limit) {
            m_reserve_overrun = true;
        }
        const Session session = session_of(taken);
        pending(session) -= taken.m_job ? taken.m_window_claim.m_count : 1U;
        thread->m_job = taken;
        // A window of a job of several that stayed at the head of its ring.
        uint64_t head = 0;
        ChunkRef ref;
        if (taken.m_job && element(session).m_actor.peek(head, ref) && ref.several_windows() &&
            ref.m_entry == taken.m_ticket_slot) {
            ++g_window_stayed;
        }
        // Every window left of a job claimed at once: its deadline passed.
        if (taken.m_job && taken.m_window_claim.m_count > 1) { ++g_window_cut; }
    }

    /// A wake: the thread holds a unit, then picks.
    void take(Thread& thread) {
        Taken taken;
        const bool picked = thread.m_object->pick(taken, /*looping=*/false);
        took(&thread, picked, taken);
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
        Thread* const second = find(event.m_second, /*idle=*/true, first->m_object.get());
        if (second == nullptr) { return std::nullopt; }
        Thread* third = nullptr;
        if (event.m_three) {
            third = find(event.m_third,
                         /*idle=*/true,
                         first->m_object.get(),
                         second->m_object.get());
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
        Inside inside{.m_world = this, .m_point = event.m_point, .m_armed = true};
        for (size_t i = 1; i < woken; ++i) {
            inside.m_others.at(inside.m_count++) = threads->at(i)->m_object.get();
        }
        RunList::set_pick_seam(&run_inside, &inside);
        Taken taken;
        const bool picked = threads->at(0)->m_object->pick(taken, /*looping=*/false);
        RunList::set_pick_seam(nullptr, nullptr);
        // A first pick that never reached the point: the others pick behind it.
        if (inside.m_armed) { inside.run(); }
        for (size_t i = 0; i < inside.m_count; ++i) {
            took(threads->at(i + 1), inside.m_took.at(i), inside.m_taken.at(i));
        }
        took(threads->at(0), picked, taken);
        return true;
    }

    bool inside(const Event& event) {
        Thread* const picker = find(event.m_kind, /*idle=*/true);
        if (picker == nullptr || !picker->m_object->sleep_list().try_take_unit()) { return false; }
        InferenceThread* const object = picker->m_object.get();
        Inside inside{.m_world = this, .m_armed = true, .m_picker = object};
        if (event.m_type == Event::Type::Inside) {
            inside.m_steps.at(inside.m_num_steps++) = {event.m_point, inner_of(event)};
        } else if (event.m_type == Event::Type::InsideScan) {
            inside.m_scanned = &element(event.m_session);
            inside.m_steps.at(inside.m_num_steps++) = {
                PickSeamPoint::Scanned,
                Event{.m_type = Event::Type::Submit, .m_session = event.m_session}};
            inside.m_steps.at(inside.m_num_steps++) = {
                PickSeamPoint::Scanned,
                Event{.m_type = Event::Type::Picks, .m_kind = event.m_second}};
        } else if (event.m_type == Event::Type::LateLook) {
            // The push ahead of the pick (the picker holds its unit already); its look inside.
            if (!push(Session::H)) { return false; }
            inside.m_steps.at(inside.m_num_steps++) = {event.m_point,
                                                       Event{.m_type = Event::Type::Look}};
            if (event.m_three) {
                inside.m_steps.at(inside.m_num_steps++) = {
                    event.m_point,
                    Event{.m_type = Event::Type::Submit, .m_session = Session::H}};
            }
        } else {
            inside.m_steps.at(inside.m_num_steps++) = {
                PickSeamPoint::Chosen,
                Event{.m_type = Event::Type::Wake, .m_kind = event.m_second}};
            inside.m_steps.at(inside.m_num_steps++) = {
                PickSeamPoint::FoundEmpty,
                Event{.m_type = Event::Type::Submit, .m_session = event.m_session}};
            if (event.m_three) {
                inside.m_steps.at(inside.m_num_steps++) = {
                    PickSeamPoint::FoundEmpty,
                    Event{.m_type = Event::Type::Picks, .m_kind = event.m_third}};
            }
        }
        inside.m_point = inside.m_steps.at(0).first;
        RunList::set_pick_seam(&run_inside, &inside);
        RunList::set_scan_seam(&run_scanned, &inside);
        Taken taken;
        const bool picked = object->pick(taken, /*looping=*/false);
        RunList::set_scan_seam(nullptr, nullptr);
        RunList::set_pick_seam(nullptr, nullptr);
        // A step that ran ahead of the pick's claim of a place (a scan's choice, a hold, an empty
        // ring found): the claim read the limit after it. At Claimed, or behind a pick that never
        // reached a step's point, the claim came first.
        if (inside.m_ran_ahead) { m_claim_limit = m_lists.m_reserve.limit(); }
        inside.run();  // the steps not run inside the pick, behind it
        if (event.m_type == Event::Type::LateLook && inside.m_look_inside && !m_look_posted &&
            picked && session_of(taken) == Session::H) {
            ++g_late_look_spent;
        }
        took(thread_of(object), picked, taken);  // a leave may have moved its entry
        return true;
    }

    void finish(Thread& thread) {
        if (!thread.m_job.has_value()) { return; }
        end_of(*thread.m_object, *thread.m_job);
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

    Shape m_shape;
    std::unique_ptr<anira_test::SlotsOnly> m_m = anira_test::slots_only(2);
    std::unique_ptr<anira_test::SlotsOnly> m_m2 = anira_test::slots_only(1);
    std::unique_ptr<anira_test::SlotsOnly> m_m3 = anira_test::slots_only(1);
    anira_test::StandIn m_h{80, 2, /*one_at_a_time=*/m_shape == Shape::StatefulHard};
    // R's and R2's handlers drop late jobs (ANIRA_LATE_DROP): a job whose deadline passed (a Late
    // event) has every window left claimed at once. N's list runs R's leg of the pick, so N gets
    // no Late event, and finishes late jobs.
    anira_test::JobStandIn m_r{60, 2, 8, /*one_at_a_time=*/false, ANIRA_LATE_DROP};
    anira_test::JobStandIn m_r2{50, 1, 8, /*one_at_a_time=*/true, ANIRA_LATE_DROP};
    anira_test::JobStandIn m_n{0, 2, 8};
    RunLists m_lists;
    std::vector<Thread> m_threads;
    std::array<uint32_t, 4> m_pending{};
    uint32_t m_hard = 0;
    /// The next slot a job of several windows names (push()), cycling through the stand-ins'
    /// tables.
    uint32_t m_next_slot = 0;
    static constexpr uint32_t k_window_slots = 8;
    uint32_t m_claim_limit = 0;  ///< the reserve's limit the event's claims read
    bool m_look_posted = false;  ///< whether the last Look step posted
    bool m_reserve_overrun = false;
};

void Inside::run(std::optional<PickSeamPoint> point) {
    m_armed = false;  // what runs here passes the seam
    if (m_num_steps == 0) {
        for (size_t i = 0; i < m_count; ++i) {
            m_took.at(i) = m_others.at(i)->pick(m_taken.at(i), /*looping=*/false);
        }
        if (point.has_value()) { ++g_fired.at(static_cast<size_t>(*point)); }
        return;
    }
    while (m_next_step < m_num_steps &&
           (!point.has_value() || m_steps.at(m_next_step).first == *point)) {
        if (point.has_value() && *point != PickSeamPoint::Claimed) { m_ran_ahead = true; }
        if (point.has_value() && m_steps.at(m_next_step).second.m_type == Event::Type::Look) {
            m_look_inside = true;
        }
        // The picker took its unit before its pick: inside it or behind it alike.
        const bool applied = m_world->control(m_steps.at(m_next_step).second,
                                              m_picker,
                                              /*picker_holds_unit=*/true);
        if (applied && point.has_value()) { ++g_fired.at(static_cast<size_t>(*point)); }
        ++m_next_step;
    }
    // The next step armed at its point.
    if (m_next_step < m_num_steps && point.has_value()) {
        m_point = m_steps.at(m_next_step).first;
        m_armed = true;
    }
}

bool held_queued_without_unit(World& world) {
    return world.held_queued_without_unit();
}

/// The world reset and the path replayed on it; false when a step did not apply or the state
/// it reached is not the one stored for it.
::testing::AssertionResult replay(World& world,
                                  const std::vector<Event>& path,
                                  std::optional<uint64_t> key = std::nullopt) {
    world.reset();
    for (const Event& step : path) {
        if (!world.apply(step)) {
            return ::testing::AssertionFailure() << "a step did not apply:" << text_of(path);
        }
    }
    if (key.has_value() && world.key() != *key) {
        return ::testing::AssertionFailure() << "a replay reached another state:" << text_of(path);
    }
    return ::testing::AssertionSuccess();
}

/// The search: every state the events reach from `world` as made, each checked after the event
/// that reached it and drained once; `states` counts them. The counts of the seam points and the
/// races start at zero.
void search(World& world, size_t& states) {
    g_passed = {};
    g_fired = {};
    g_let_go_refilled = 0;
    g_push_look_spent = 0;
    g_late_look_spent = 0;
    g_window_stayed = 0;
    g_window_cut = 0;
    g_aside_steps = 0;
    g_withdrawn_jobs = 0;
    g_withdrawn_partly = 0;
    g_withdrawn_running = 0;
    const std::vector<Event> events = every_event();
    world.reset();
    std::unordered_map<uint64_t, size_t> seen{{world.key(), 0}};
    std::deque<std::pair<std::vector<Event>, uint64_t>> frontier{{{}, world.key()}};
    states = 1;
    while (!frontier.empty()) {
        const auto [path, path_key] = std::move(frontier.front());
        frontier.pop_front();
        // The events that apply in the state the path reaches: one replay to learn them, one
        // each to apply them.
        ASSERT_TRUE(replay(world, path, path_key));
        std::vector<Event> applying;
        for (const Event& event : events) {
            if (world.applies(event)) { applying.push_back(event); }
        }
        for (const Event& event : applying) {
            std::vector<Event> next = path;
            next.push_back(event);
            ASSERT_TRUE(replay(world, path));
            ASSERT_TRUE(world.apply(event)) << text_of(next);
            const std::string broken = world.violation();
            ASSERT_TRUE(broken.empty()) << broken << " after:" << text_of(next);
            const uint64_t key = world.key();
            if (!seen.emplace(key, states).second) { continue; }
            ++states;
            const std::string left = world.drain();
            ASSERT_TRUE(left.empty()) << left << " after:" << text_of(next);
            frontier.emplace_back(std::move(next), key);
        }
    }
}

}  // namespace

// The Async world's search (#342).
TEST(UnitProtocol, EverySmallStateKeepsAUnitForWorkAThreadMayStart) {
#if defined(ANIRA_WITH_TSAN)
    GTEST_SKIP() << "the search runs no second thread: nothing for ThreadSanitizer to see, at the "
                    "cost of many minutes";
#endif
    World world(Shape::Async);
    size_t states = 0;
    search(world, states);
    if (HasFatalFailure()) { return; }
    for (const PickSeamPoint point : {PickSeamPoint::Chosen,
                                      PickSeamPoint::Held,
                                      PickSeamPoint::FoundEmpty,
                                      PickSeamPoint::Claimed,
                                      PickSeamPoint::Scanned}) {
        EXPECT_GT(g_passed.at(static_cast<size_t>(point)), 0U)
            << "no pick passed " << name_of(point);
        EXPECT_GT(g_fired.at(static_cast<size_t>(point)), 0U)
            << "nothing ran inside a pick at " << name_of(point);
    }
    // The let-go behind FoundEmpty with a job on the ring and no unit left for it: the rescan
    // behind the let-go takes the job, or takes another and owes for it. #337's own owe behind
    // that let-go went: with the torn scan, these searches and RunList.ALetGoInsideAPickOwesAUnit-
    // ForTheChunkBehindIt pass without it (the stateful Hard world reaches the same window).
    EXPECT_GT(g_let_go_refilled, 0U)
        << "no pick let R2 go with a job pushed on its ring and no unit for it";
    // A pick that took a window of a job of several, which stayed at its ring's head (#346): it
    // owes the next window's unit where that window may start (RunList::take).
    EXPECT_GT(g_window_stayed, 0U) << "no pick took a window of a job that stayed at the head";
    // A pick that claimed every window left of a job past its deadline at once (#354): it pops the
    // job at what would have been an earlier window's claim, and owes no next window's unit.
    EXPECT_GT(g_window_cut, 0U) << "no pick claimed the windows left of a job past its deadline";
    EXPECT_GT(g_aside_steps, 0U) << "no step ran while a removal held its session aside";
    EXPECT_GT(g_withdrawn_jobs, 0U) << "no removal withdrew a job";
    // A removal of a job of several windows that a pick partly claimed (#346 beside #359): its
    // reference at the ring's head leaves with the rest of its windows cut, while the window
    // claimed runs on its thread.
    EXPECT_GT(g_withdrawn_partly, 0U)
        << "no removal withdrew a job of several windows with a window of it claimed";
    EXPECT_GT(g_withdrawn_running, 0U)
        << "no removal withdrew a job of several windows with a window of it running";
    RecordProperty("states", static_cast<int>(states));
    std::printf(
        "[ UnitProtocol ] %zu states; something ran inside a pick at Chosen %llu, Held %llu, "
        "FoundEmpty %llu (a job pushed meanwhile %llu), Claimed %llu times; a window of a job "
        "that stayed at the head taken %llu times, every window left of a job past its deadline "
        "%llu times\n",
        states,
        static_cast<unsigned long long>(g_fired.at(0)),
        static_cast<unsigned long long>(g_fired.at(1)),
        static_cast<unsigned long long>(g_fired.at(2)),
        static_cast<unsigned long long>(g_let_go_refilled),
        static_cast<unsigned long long>(g_fired.at(3)),
        static_cast<unsigned long long>(g_window_stayed),
        static_cast<unsigned long long>(g_window_cut));
}

// The Hard world's search (#337's follow-up): a Hard session's chunks, pushed by its driver and
// looked at behind the push, beside Async jobs of both classes; a pick between the push and its
// look takes the chunk and the instance the look reads. No session there runs one at a time: no
// pick takes a hold (Held, FoundEmpty: the Async world's).
TEST(UnitProtocol, EverySmallStateWithAHardSessionKeepsAUnitForWorkAThreadMayStart) {
#if defined(ANIRA_WITH_TSAN)
    GTEST_SKIP() << "the search runs no second thread: nothing for ThreadSanitizer to see, at the "
                    "cost of many minutes";
#endif
    World world(Shape::Hard);
    size_t states = 0;
    search(world, states);
    if (HasFatalFailure()) { return; }
    for (const PickSeamPoint point :
         {PickSeamPoint::Chosen, PickSeamPoint::Claimed, PickSeamPoint::Scanned}) {
        EXPECT_GT(g_fired.at(static_cast<size_t>(point)), 0U)
            << "nothing ran inside a pick at " << name_of(point);
    }
    EXPECT_GT(g_push_look_spent, 0U)
        << "no pick took H's chunk between its push and its look with the look posting nothing";
    EXPECT_GT(g_late_look_spent, 0U)
        << "no look ran inside a pick that took H's chunk, reading its claim";
    RecordProperty("states", static_cast<int>(states));
    std::printf(
        "[ UnitProtocol ] %zu states; something ran inside a pick at Chosen %llu, Claimed %llu "
        "times; a pick took H's chunk ahead of its push's look %llu times, the look inside it "
        "%llu\n",
        states,
        static_cast<unsigned long long>(g_fired.at(0)),
        static_cast<unsigned long long>(g_fired.at(3)),
        static_cast<unsigned long long>(g_push_look_spent),
        static_cast<unsigned long long>(g_late_look_spent));
}

// The stateful Hard world's search (#337's follow-up): H's chunks run one at a time, so its push's
// look reads the hold; a pick between the push and the look takes the hold; FoundEmpty's window
// with H: a holder lets H go with a chunk pushed behind its scan, whose push posted nothing while
// H was held (#337's own shape).
TEST(UnitProtocol, EverySmallStateWithAStatefulHardSessionKeepsAUnitForWorkAThreadMayStart) {
#if defined(ANIRA_WITH_TSAN)
    GTEST_SKIP() << "the search runs no second thread: nothing for ThreadSanitizer to see, at the "
                    "cost of many minutes";
#endif
    World world(Shape::StatefulHard);
    size_t states = 0;
    search(world, states);
    if (HasFatalFailure()) { return; }
    for (const PickSeamPoint point : {PickSeamPoint::Chosen,
                                      PickSeamPoint::Held,
                                      PickSeamPoint::FoundEmpty,
                                      PickSeamPoint::Claimed,
                                      PickSeamPoint::Scanned}) {
        EXPECT_GT(g_passed.at(static_cast<size_t>(point)), 0U)
            << "no pick passed " << name_of(point);
        EXPECT_GT(g_fired.at(static_cast<size_t>(point)), 0U)
            << "nothing ran inside a pick at " << name_of(point);
    }
    EXPECT_GT(g_let_go_refilled, 0U)
        << "no pick let H go with a chunk pushed on its ring and no unit for it";
    EXPECT_GT(g_push_look_spent, 0U)
        << "no pick took H's chunk between its push and its look with the look posting nothing";
    EXPECT_GT(g_late_look_spent, 0U)
        << "no look ran inside a pick that took H's chunk, reading its hold";
    RecordProperty("states", static_cast<int>(states));
    std::printf(
        "[ UnitProtocol ] %zu states; something ran inside a pick at Chosen %llu, Held %llu, "
        "FoundEmpty %llu (a chunk pushed meanwhile %llu), Claimed %llu times; a pick took H's "
        "chunk ahead of its push's look %llu times, the look inside it %llu\n",
        states,
        static_cast<unsigned long long>(g_fired.at(0)),
        static_cast<unsigned long long>(g_fired.at(1)),
        static_cast<unsigned long long>(g_fired.at(2)),
        static_cast<unsigned long long>(g_let_go_refilled),
        static_cast<unsigned long long>(g_fired.at(3)),
        static_cast<unsigned long long>(g_push_look_spent),
        static_cast<unsigned long long>(g_late_look_spent));
}

#endif  // !defined(__EMSCRIPTEN__)
