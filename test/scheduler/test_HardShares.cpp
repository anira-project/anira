// The Hard sessions' places in the Hard reserve across prepares, re-prepares and destroys
// (scheduler::HardShares, #342) over every small state: two handlers whose control entries the
// core runs one at a time each but interleaved with each other, beside thread objects counted in
// and out and Async jobs claiming places, on the production ledger and the production reserve
// (Reserve::add_hard takes every change the ledger returns, as the core's
// apply_hard_change_locked does). A breadth-first search over event paths, each replayed:
//
//   a handler   prepared or not, its session a Hard one of one or two places, an Async one or an
//               inline one; while a prepare runs (between its hold's start and end,
//               Core::ReserveHold, anira_handler_prepare) its previous session released or not,
//               and the session it builds (Core::prepare_session, once or again: AUTO's inline
//               build, released when it misfits, then the worker build; a build that fails and
//               is released);
//   the events  a prepare starts (the hold); the previous session is released (the prepare's
//               unprepare, or a refused prepare's after its end); a session is built, of each
//               kind; the same session prepared again (the second sizing); the built session is
//               released (an AUTO misfit, a failure behind the build); the prepare ends (the
//               hold's end); a prepared handler is destroyed; a thread object that serves REALTIME
//               work counted in or out; an Async job claims a place or gives one back;
//   after each  the reserve's count of Hard inferences is the ledger's total; the ledger holds
//               no place but the handlers' sessions' and their holds' (nothing leaked); while a
//               prepare runs and no session took its places over, its handler's places are those
//               it had when the prepare started (the previous session's old places count in the
//               reserve, through AUTO's inline build too); a handler with no prepare running holds
//               no place in a hold; an Async place is claimed only within the limit;
//   each state  nothing leaks: every prepare ended and every handler destroyed, the count is 0.

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "scheduler/HardShares.h"
#include "scheduler/Reserve.h"

namespace {

using anira::scheduler::HardShares;
using anira::scheduler::Reserve;
using Build = HardShares::Build;

/// What a session is, as a key of the search: none, a Hard one of one or two places, an Async
/// one, an inline one.
enum class Kind : uint8_t { None, Hard1, Hard2, Async, Inline };
constexpr std::array<Kind, 4> k_built{Kind::Hard1, Kind::Hard2, Kind::Async, Kind::Inline};

Build build_of(Kind kind) {
    switch (kind) {
        case Kind::Hard1:
        case Kind::Hard2: return Build::HardOnThreads;
        case Kind::Async: return Build::AsyncOnThreads;
        case Kind::None:
        case Kind::Inline: return Build::Inline;
    }
    return Build::Inline;
}

uint32_t share_of(Kind kind) {
    return kind == Kind::Hard1 ? 1U : kind == Kind::Hard2 ? 2U : 0U;
}

const char* name_of(Kind kind) {
    switch (kind) {
        case Kind::None: return "none";
        case Kind::Hard1: return "Hard of 1";
        case Kind::Hard2: return "Hard of 2";
        case Kind::Async: return "Async";
        case Kind::Inline: return "inline";
    }
    return "?";
}

constexpr uint32_t k_handlers = 2;
constexpr uint32_t k_most_threads = 3;

/// One step of a path.
struct Event {
    enum class Type : uint8_t {
        Start,       ///< a prepare starts: the hold
        ReleaseOld,  ///< the previous session released
        Build,       ///< a session built (m_kind)
        BuildAgain,  ///< the built session prepared again
        ReleaseNew,  ///< the built session released
        End,         ///< the prepare ends: the hold's end
        Destroy,     ///< a prepared handler destroyed
        ThreadIn,    ///< a thread object that serves REALTIME work counted in
        ThreadOut,   ///< ... counted out
        Claim,       ///< an Async job claims a place
        GiveBack,    ///< an Async job gives its place back
    };
    Type m_type = Type::Start;
    uint32_t m_handler = 0;
    Kind m_kind = Kind::None;
};

std::string text_of(const Event& event) {
    std::ostringstream text;
    const auto handler = [&event] { return "handler " + std::to_string(event.m_handler) + ": "; };
    switch (event.m_type) {
        case Event::Type::Start: text << handler() << "prepare starts"; break;
        case Event::Type::ReleaseOld: text << handler() << "previous session released"; break;
        case Event::Type::Build: text << handler() << "builds " << name_of(event.m_kind); break;
        case Event::Type::BuildAgain: text << handler() << "prepares it again"; break;
        case Event::Type::ReleaseNew: text << handler() << "built session released"; break;
        case Event::Type::End: text << handler() << "prepare ends"; break;
        case Event::Type::Destroy: text << handler() << "destroyed"; break;
        case Event::Type::ThreadIn: text << "thread in"; break;
        case Event::Type::ThreadOut: text << "thread out"; break;
        case Event::Type::Claim: text << "Async claims a place"; break;
        case Event::Type::GiveBack: text << "Async gives a place back"; break;
    }
    return text.str();
}

std::string text_of(const std::vector<Event>& path) {
    std::string text;
    for (const Event& event : path) { text += "\n  " + text_of(event); }
    return text;
}

std::vector<Event> every_event() {
    std::vector<Event> events;
    for (uint32_t handler = 0; handler < k_handlers; ++handler) {
        for (const Event::Type type : {Event::Type::Start,
                                       Event::Type::ReleaseOld,
                                       Event::Type::BuildAgain,
                                       Event::Type::ReleaseNew,
                                       Event::Type::End,
                                       Event::Type::Destroy}) {
            events.push_back({.m_type = type, .m_handler = handler});
        }
        for (const Kind kind : k_built) {
            events.push_back({.m_type = Event::Type::Build, .m_handler = handler, .m_kind = kind});
        }
    }
    for (const Event::Type type : {Event::Type::ThreadIn,
                                   Event::Type::ThreadOut,
                                   Event::Type::Claim,
                                   Event::Type::GiveBack}) {
        events.push_back({.m_type = type});
    }
    return events;
}

/// The world a path builds: the ledger, the reserve, and what each handler is.
class World {
public:
    /// Applies `event`: false when it does not apply here (nothing changed then).
    bool apply(const Event& event) {
        Handler& handler = m_handlers.at(event.m_handler);
        switch (event.m_type) {
            case Event::Type::Start:
                if (handler.m_preparing) { return false; }
                handler.m_preparing = true;
                handler.m_taken_over = false;
                handler.m_places_at_start = places_of(event.m_handler);
                m_shares.hold(key_of(event.m_handler));
                return true;
            case Event::Type::ReleaseOld:
                // The prepare's unprepare, or a refused prepare's behind its end.
                if (!handler.m_current.has_value()) { return false; }
                apply_change(m_shares.release(session_key(*handler.m_current)));
                handler.m_current.reset();
                handler.m_current_kind = Kind::None;
                return true;
            case Event::Type::Build:
                if (!handler.m_preparing || handler.m_current.has_value() ||
                    handler.m_built.has_value()) {
                    return false;
                }
                handler.m_built = m_next_session++;
                handler.m_built_kind = event.m_kind;
                prepare_built(event.m_handler);
                return true;
            case Event::Type::BuildAgain:
                if (!handler.m_built.has_value()) { return false; }
                prepare_built(event.m_handler);
                return true;
            case Event::Type::ReleaseNew:
                if (!handler.m_built.has_value()) { return false; }
                apply_change(m_shares.release(session_key(*handler.m_built)));
                handler.m_built.reset();
                handler.m_built_kind = Kind::None;
                return true;
            case Event::Type::End:
                if (!handler.m_preparing) { return false; }
                apply_change(m_shares.end_hold(key_of(event.m_handler)));
                handler.m_preparing = false;
                if (handler.m_built.has_value()) {
                    // The built session is the handler's from here; a refused prepare leaves the
                    // previous one, released behind (ReleaseOld).
                    handler.m_current = handler.m_built;
                    handler.m_current_kind = handler.m_built_kind;
                    handler.m_built.reset();
                    handler.m_built_kind = Kind::None;
                }
                return true;
            case Event::Type::Destroy:
                if (handler.m_preparing || !handler.m_current.has_value()) { return false; }
                apply_change(m_shares.release(session_key(*handler.m_current)));
                handler.m_current.reset();
                handler.m_current_kind = Kind::None;
                return true;
            case Event::Type::ThreadIn:
                if (m_threads == k_most_threads) { return false; }
                ++m_threads;
                static_cast<void>(m_reserve.add_thread(true));
                return true;
            case Event::Type::ThreadOut:
                if (m_threads == 0) { return false; }
                --m_threads;
                static_cast<void>(m_reserve.add_thread(false));
                return true;
            case Event::Type::Claim:
                if (!m_reserve.try_claim()) { return false; }
                if (m_reserve.running() > m_reserve.limit()) { m_overrun = true; }
                return true;
            case Event::Type::GiveBack:
                if (m_reserve.running() == 0) { return false; }
                m_reserve.release();
                return true;
        }
        return false;
    }

    /// The invariants after an event: empty, or what broke.
    std::string violation() const {
        if (m_reserve.hard() != m_shares.total()) {
            return "the reserve counts " + std::to_string(m_reserve.hard()) +
                   " Hard inferences, the ledger " + std::to_string(m_shares.total());
        }
        uint32_t handlers_places = 0;
        for (uint32_t index = 0; index < k_handlers; ++index) {
            const Handler& handler = m_handlers.at(index);
            const uint32_t places = places_of(index);
            handlers_places += places;
            if (handler.m_preparing && !handler.m_taken_over &&
                places != handler.m_places_at_start) {
                return "handler " + std::to_string(index) + " holds " + std::to_string(places) +
                       " places while its prepare runs, " +
                       std::to_string(handler.m_places_at_start) + " before it";
            }
            if (!handler.m_preparing && held_of(index) > 0) {
                return "handler " + std::to_string(index) + " has places held with no prepare";
            }
        }
        if (handlers_places != m_shares.total()) {
            return "the ledger holds " + std::to_string(m_shares.total()) +
                   " places, the handlers' sessions and holds " + std::to_string(handlers_places);
        }
        if (m_overrun) { return "an Async place was claimed above the limit"; }
        return {};
    }

    /// Every prepare ended and every handler destroyed: what is left (0 when nothing leaked).
    uint32_t left_after_teardown() {
        for (uint32_t index = 0; index < k_handlers; ++index) {
            const Handler& handler = m_handlers.at(index);
            if (handler.m_built.has_value()) {
                static_cast<void>(
                    apply(Event{.m_type = Event::Type::ReleaseNew, .m_handler = index}));
            }
            if (handler.m_preparing) {
                static_cast<void>(apply(Event{.m_type = Event::Type::End, .m_handler = index}));
            }
            if (handler.m_current.has_value()) {
                static_cast<void>(
                    apply(Event{.m_type = Event::Type::ReleaseOld, .m_handler = index}));
            }
        }
        return m_reserve.hard() + m_shares.total();
    }

    /// What the search keys a state by.
    uint64_t key() const {
        uint64_t key = 0;
        const auto put = [&key](uint64_t value, uint32_t bits) { key = (key << bits) | value; };
        for (uint32_t index = 0; index < k_handlers; ++index) {
            const Handler& handler = m_handlers.at(index);
            put(static_cast<uint64_t>(handler.m_current_kind), 3);
            put(static_cast<uint64_t>(handler.m_built_kind), 3);
            put(handler.m_preparing ? 1 : 0, 1);
            put(handler.m_taken_over ? 1 : 0, 1);
            put(handler.m_places_at_start, 3);
            put(places_of(index), 3);
            put(held_of(index), 3);
        }
        put(m_threads, 2);
        put(m_reserve.running(), 2);
        return key;
    }

private:
    struct Handler {
        std::optional<uint32_t> m_current;  ///< its session (prepared, or kept by a refusal)
        Kind m_current_kind = Kind::None;
        std::optional<uint32_t> m_built;  ///< the session its running prepare built
        Kind m_built_kind = Kind::None;
        bool m_preparing = false;
        bool m_taken_over = false;  ///< a session on the threads took the held places over
        uint32_t m_places_at_start = 0;
    };

    const void* key_of(uint32_t handler) const { return &m_handler_keys.at(handler); }
    const void* session_key(uint32_t session) const { return &m_session_keys.at(session); }

    uint32_t held_of(uint32_t handler) const {
        for (const HardShares::Held& held : m_shares.held()) {
            if (held.first == key_of(handler)) { return held.second; }
        }
        return 0;
    }

    uint32_t places_of(uint32_t index) const {
        const Handler& handler = m_handlers.at(index);
        uint32_t places = held_of(index);
        if (handler.m_current.has_value()) {
            places += m_shares.share_of(session_key(*handler.m_current));
        }
        if (handler.m_built.has_value()) {
            places += m_shares.share_of(session_key(*handler.m_built));
        }
        return places;
    }

    void prepare_built(uint32_t index) {
        Handler& handler = m_handlers.at(index);
        if (!handler.m_built.has_value()) { return; }
        const Kind kind = handler.m_built_kind;
        apply_change(m_shares.prepare(session_key(*handler.m_built),
                                      key_of(index),
                                      build_of(kind),
                                      share_of(kind)));
        if (build_of(kind) != Build::Inline) { handler.m_taken_over = true; }
    }

    void apply_change(int32_t change) { static_cast<void>(m_reserve.add_hard(change)); }

    HardShares m_shares;
    Reserve m_reserve;
    std::array<Handler, k_handlers> m_handlers{};
    std::array<char, k_handlers> m_handler_keys{};  ///< the handlers' addresses
    std::array<char, 64> m_session_keys{};          ///< the sessions' addresses, in turn
    uint32_t m_next_session = 0;
    uint32_t m_threads = 0;
    bool m_overrun = false;
};

}  // namespace

TEST(HardShares, EverySmallStateKeepsThePlacesOfAPrepareAndLeaksNone) {
    const std::vector<Event> events = every_event();
    std::unordered_set<uint64_t> seen{World{}.key()};
    std::deque<std::vector<Event>> frontier{std::vector<Event>{}};
    size_t states = 1;
    while (!frontier.empty()) {
        const std::vector<Event> path = std::move(frontier.front());
        frontier.pop_front();
        for (const Event& event : events) {
            std::vector<Event> next = path;
            next.push_back(event);
            World world;
            for (const Event& step : path) { ASSERT_TRUE(world.apply(step)) << text_of(path); }
            if (!world.apply(event)) { continue; }
            const std::string broken = world.violation();
            ASSERT_TRUE(broken.empty()) << broken << " after:" << text_of(next);
            if (!seen.insert(world.key()).second) { continue; }
            ++states;
            ASSERT_LT(next.size(), 60U) << "a path that long: a session key would run out";
            ASSERT_EQ(world.left_after_teardown(), 0U) << "places leaked after:" << text_of(next);
            frontier.push_back(std::move(next));
        }
    }
    std::printf("[ HardShares ] %zu states\n", states);
}
