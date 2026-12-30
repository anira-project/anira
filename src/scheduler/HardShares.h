#ifndef ANIRA_SCHEDULER_HARDSHARES_H
#define ANIRA_SCHEDULER_HARDSHARES_H

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace anira::scheduler {

/**
 * @brief The Hard sessions' parallel inferences in the Hard reserve (Reserve::add_hard), per
 * session and across a handler's re-prepare: the one place their bookkeeping lives (D15)
 *
 * The reserve's count of Hard inferences is the sum of the sessions' shares and the places held
 * (total()). Every operation returns the change it makes to that sum, which its caller passes on
 * to the reserve (RunLists::add_hard, which posts for the places the limit gains), so the two
 * agree whatever the order of a prepare's steps:
 * - prepare(): a session's prepare. On the inference threads (a Hard session, its share; an
 *   Async one, none) it first takes over the places its handler's re-prepare holds (hold()) and
 *   replaces them in one step, so that no place opens between the two sessions; an inline
 *   session holds none and takes nothing over, since under ANIRA_EXECUTION_AUTO a worker build
 *   may follow it.
 * - release(): a session's places go back.
 * - hold(): a re-prepare's start (Core::ReserveHold) moves its handler's sessions' places into
 *   one held entry: releasing the previous session then gives none back, and no Async job the
 *   reserve holds back starts on them while the next session is built (a model load, a warm-up).
 * - end_hold(): the prepare's end gives back what no session took over (an inline session was
 *   built, or the prepare failed first).
 *
 * Sessions and handlers are keys, by address (the core's SessionElement, the C handler). Control
 * thread, under the core's lifecycle lock. prepare() and hold() may allocate, before they change
 * anything (a throw leaves the ledger as it was); release() and end_hold() never do. Copyable,
 * for the exhaustive test of its interleavings (test/scheduler/test_HardShares.cpp).
 */
class HardShares {
public:
    /// What a session's prepare builds.
    enum class Build : uint8_t {
        HardOnThreads,   ///< a Hard session on the inference threads: its share
        AsyncOnThreads,  ///< an Async session on the inference threads: no share
        Inline,          ///< a session the driver thread runs: no share, nothing taken over
    };

    /// A session's prepare (Core::prepare_session), its prepare again included (the same share
    /// replaces itself): its share is `share` for a Hard session on the threads and none
    /// otherwise. The change of the count it makes.
    int32_t prepare(const void* session, const void* handler, Build build, uint32_t share) {
        const uint32_t places = build == Build::HardOnThreads ? share : 0;
        // Room first: nothing below may fail once the count changed.
        if (places > 0) { m_shares.reserve(m_shares.size() + 1); }
        int64_t change = 0;
        if (build != Build::Inline) { change -= take_held(handler); }
        change -= take_share(session);
        if (places > 0) {
            m_shares.push_back(
                Share{.m_session = session, .m_handler = handler, .m_places = places});
            change += places;
        }
        return static_cast<int32_t>(change);
    }

    /// A session's release (Core::release_session): its places go back. The change of the count.
    int32_t release(const void* session) noexcept {
        return -static_cast<int32_t>(take_share(session));
    }

    /// A handler's re-prepare starts (Core::ReserveHold): its sessions' places move into one held
    /// entry, the count unchanged. A handler without places makes no entry.
    void hold(const void* handler) {
        const auto of_handler = [handler](const Share& share) {
            return share.m_handler == handler;
        };
        if (std::ranges::none_of(m_shares, of_handler)) { return; }
        // Room first: nothing below may fail once a share moved. A handler holds one entry (its
        // control entries run one at a time); a second hold adds to it.
        const bool holds = std::ranges::find(m_held, handler, &Held::first) != m_held.end();
        if (!holds) { m_held.reserve(m_held.size() + 1); }
        uint32_t places = 0;
        for (const Share& share : m_shares) {
            if (of_handler(share)) { places += share.m_places; }
        }
        std::erase_if(m_shares, of_handler);
        if (holds) {
            std::ranges::find(m_held, handler, &Held::first)->second += places;
        } else {
            m_held.emplace_back(handler, places);
        }
    }

    /// A handler's re-prepare ends (Core::ReserveHold's end): what no session took over goes
    /// back. The change of the count.
    int32_t end_hold(const void* handler) noexcept {
        return -static_cast<int32_t>(take_held(handler));
    }

    /// The places a session holds.
    uint32_t share_of(const void* session) const noexcept {
        const auto found = std::ranges::find(m_shares, session, &Share::m_session);
        return found != m_shares.end() ? found->m_places : 0U;
    }

    /// The handlers whose re-prepare holds places, with those places.
    using Held = std::pair<const void*, uint32_t>;
    std::span<const Held> held() const noexcept { return m_held; }

    /// The reserve's count of Hard inferences: every session's share and every place held.
    uint32_t total() const noexcept {
        uint32_t total = 0;
        for (const Share& share : m_shares) { total += share.m_places; }
        for (const Held& entry : m_held) { total += entry.second; }
        return total;
    }

private:
    struct Share {
        const void* m_session = nullptr;
        const void* m_handler = nullptr;
        uint32_t m_places = 0;
    };

    /// Takes a handler's held entry out: its places.
    uint32_t take_held(const void* handler) noexcept {
        const auto entry = std::ranges::find(m_held, handler, &Held::first);
        if (entry == m_held.end()) { return 0; }
        const uint32_t places = entry->second;
        m_held.erase(entry);
        return places;
    }

    /// Takes a session's share out: its places.
    uint32_t take_share(const void* session) noexcept {
        const auto found = std::ranges::find(m_shares, session, &Share::m_session);
        if (found == m_shares.end()) { return 0; }
        const uint32_t places = found->m_places;
        m_shares.erase(found);
        return places;
    }

    std::vector<Share> m_shares;  ///< the sessions with places
    std::vector<Held> m_held;     ///< the handlers whose re-prepare holds places
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_HARDSHARES_H
