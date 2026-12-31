#ifndef ANIRA_SCHEDULER_RUNLISTS_H
#define ANIRA_SCHEDULER_RUNLISTS_H

#include <anira/abi/export.h>
#include <anira/abi/thread.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "Reserve.h"
#include "RunList.h"

namespace anira::scheduler {

/**
 * @brief The two run lists the inference threads take from, the Hard reserve between them, and
 * which semaphore NORMAL work's units go to (D15, D16)
 *
 * The REALTIME list (Order::Priority) carries every Hard handler's sessions and the Async
 * REALTIME ones; the NORMAL list (Order::FairShare) the Async NORMAL ones. A thread that serves
 * REALTIME work sleeps on the REALTIME list's semaphore and takes its work first; a thread that
 * serves NORMAL work alone sleeps on the NORMAL list's semaphore.
 *
 * The semaphore rule ("holding a unit, a thread finds work", per semaphore): NORMAL work's units
 * go to the NORMAL list's semaphore while a thread serves NORMAL work alone (anira's normal
 * threads, a host's normal-only threads), and every thread there can run them. Without such a
 * thread but with one that serves both classes (the realtime threads under a normal
 * ANIRA_THREADS_SHARED, the normal threads and a host's thread of ANIRA_THREAD_NORMAL under a
 * realtime one, a host's threads of both classes), they go to the REALTIME list's
 * semaphore (normal_on_realtime()), and then every thread asleep there takes NORMAL work behind
 * REALTIME work, within the Hard reserve, so that a unit posted there for a NORMAL chunk never
 * meets a thread that cannot run it. With no thread that serves NORMAL work at all they go to
 * the NORMAL list's semaphore, where nobody takes them until such a thread exists (a prepare
 * warns).
 *
 * The route is read from one word of the counts of thread objects at every post (route()), and
 * each count's change knows from its own atomic step whether it moved the route
 * (count_thread()): the caller then posts on the new route for every thread that may sleep there.
 */
struct RunLists {
    RunList m_realtime{RunList::Order::Priority};
    RunList m_normal{RunList::Order::FairShare};
    Reserve m_reserve;

    /// The thread objects alive that read these lists (InferenceThread: from its making, before
    /// its reader slots, to its destruction, behind its last touch): the core that holds the
    /// lists is not freed while one exists (Core::release_core_if_idle).
    std::atomic<uint32_t> m_objects{0};

    /// Where a chunk of one class goes: the semaphore its unit is posted on, and the reserve its
    /// picks and looks read there (none on normal-only threads). One snapshot of the route.
    struct Route {
        RunList* m_list;
        Reserve* m_reserve;
    };

    /// The route of a chunk of `work_class` (SessionElement::m_work_class), from one load of the
    /// counts: REALTIME work on the REALTIME semaphore within the reserve; NORMAL work on the
    /// REALTIME semaphore within the reserve while it rides there (normal_on_realtime()), else on
    /// the NORMAL semaphore without one.
    Route route(uint32_t work_class) noexcept ANIRA_NONBLOCKING {
        if (work_class != ANIRA_THREAD_NORMAL ||
            on_realtime(m_normal_takers.load(std::memory_order::seq_cst))) {
            return {.m_list = &m_realtime, .m_reserve = &m_reserve};
        }
        return {.m_list = &m_normal, .m_reserve = nullptr};
    }

    /// Whether NORMAL work's units go to the REALTIME list's semaphore, whose threads then take
    /// NORMAL work too: no thread serves NORMAL work alone, and one serves it beside REALTIME
    /// work. One load.
    bool normal_on_realtime() const noexcept ANIRA_NONBLOCKING {
        return on_realtime(m_normal_takers.load(std::memory_order::seq_cst));
    }

    /// The thread objects counted in that serve NORMAL work, alone or beside REALTIME work.
    uint32_t normal_takers() const noexcept {
        const uint64_t takers = m_normal_takers.load(std::memory_order::seq_cst);
        return static_cast<uint32_t>(takers & k_half) + static_cast<uint32_t>(takers >> 32U);
    }

    /// The list of a session of `work_class`: the NORMAL list for ANIRA_THREAD_NORMAL, the
    /// REALTIME list otherwise.
    RunList& list_of(uint32_t work_class) noexcept {
        return work_class == ANIRA_THREAD_NORMAL ? m_normal : m_realtime;
    }

    /**
     * @brief The Hard sessions' parallel inferences changed by `delta` (Reserve::add_hard: a Hard
     * session's prepare, release or re-prepare, scheduler::HardShares), and a unit on the REALTIME
     * semaphore for each place the reserve's limit gained: an Async chunk the reserve held back may
     * start (every chunk it holds runs on that semaphore's threads; a spurious unit at worst)
     *
     * Control thread, under the core's lifecycle lock. Returns the places gained: the caller wakes
     * a parked Worker (InferenceThread::notify_work) when there are any.
     */
    uint32_t add_hard(int32_t delta) noexcept {
        const uint32_t gained = m_reserve.add_hard(delta);
        m_realtime.post(gained);
        return gained;
    }

    /**
     * @brief The unit of an Async job's push (Core::push_job): one on the semaphore of the
     * threads that take the session's class (route()), for every job, whether it may start now
     * or not
     *
     * Behind the push (sequentially consistent, Actor::push_shared). A pick may take the job
     * between its push and this post, holding a unit that stood for another chunk (it takes the
     * job its order puts first, published and not yet posted for): this unit then stands for that
     * chunk. A look behind the push would read the pick's own claims on the job (the session's
     * hold, a chunk of its pool, a place of the reserve, an instance) and post nothing, and the
     * other chunk would wait for a thread's look behind its own chunk; found by the exhaustive
     * search of the units (test/scheduler/test_UnitProtocol.cpp). A job that may not start now
     * (its session held, its pool's chunks running, the reserve full, its model's instances
     * busy) makes the unit a spurious one, which its taker drops; the thread that gives back what
     * the job waits for posts for it (RunList.h). The caller wakes a parked Worker
     * (InferenceThread::notify_work).
     */
    void post_for_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Takes the queued jobs `withdrawn` names off an Async session's ring, the others kept
     * in submit order, and posts the unit of the session's return (a removal of a variant with
     * jobs in flight: Core::withdraw_jobs, #359); how many it took off
     *
     * The session is set aside (RunList::Aside: off its list behind the grace period), its ring
     * withdrawn (Actor::withdraw, where `withdrawn` ends each job it takes off), the session put
     * back in its entry, then one unit on its route with the wake of one thread asleep there
     * (post_for_job). Nothing a pick takes is in a withdrawn job's hand (no chunk of the pool, no
     * hold, no place of the reserve, no instance: it never left the ring), so nothing goes back;
     * the unit stands for what the looks missed while the session was aside: a job a pick's unit
     * was posted for, which its scan did not see, and the chunk of the pool, the place or the
     * instance that a job's taker gave back while its look read the session away. One unit
     * restarts the chain (RunList.h): its taker owes one behind its pop for a next job that may
     * start, and a job's taker looks behind its release. A spurious unit at worst. Control thread,
     * never inside a pick; blocks for one pick at most (the grace period) and for a producer
     * between its claim and its publication. No allocation. The caller wakes a parked Worker
     * (InferenceThread::notify_work).
     */
    uint32_t withdraw_jobs(SessionElement& session,
                           Actor::Withdrawn withdrawn,
                           void* context) noexcept;

    /**
     * @brief A test seam of withdraw_jobs(): `seam(context, session)` is called while the session
     * is set aside, ahead of the ring's withdrawal; nullptr removes it
     *
     * The search of the units (test/scheduler/test_UnitProtocol.cpp) runs other threads' steps
     * there: a job's end whose look reads the session away, a submit, a pick. Only a build with
     * tests (ANIRA_TEST_SEAMS) calls it. Set and removed while no thread withdraws.
     */
    static void set_withdraw_seam(void (*seam)(void* context, const SessionElement& session),
                                  void* context) noexcept;

    /**
     * @brief The look behind a Hard chunk's push or a hybrid offer's (Core::push_chunk,
     * Core::push_offers), and its unit: one on the REALTIME semaphore, added without a wake, when
     * the chunk may start now; whether it added one
     *
     * The driver thread's, behind the push (sequentially consistent, Actor::push), on a ring of
     * the REALTIME list. The chunk may start when its session is not held and nothing is ahead of
     * it on the ring, where the session's chunks run one at a time (`actor`), and otherwise when
     * `model` (the model whose instance its plan claims, null for none) has a free instance. The
     * caller counts the units and wakes once behind its call (Core::wake_for). Wait-free; one
     * unit at most. A pick that takes the chunk between its push and this look claims what the
     * look reads (the hold, the last instance), and the look then posts nothing: that pick owes
     * the unit it came with, as every take does whose scan saw another chunk that may start
     * (RunList::take).
     */
    bool post_for_chunk(const Actor& actor, const engine::Loaded* model) noexcept ANIRA_NONBLOCKING;

    /// The thread objects that take units on `list`'s semaphore, one at least: on the REALTIME
    /// list's those that serve REALTIME work (the reserve's count), on the NORMAL list's those
    /// that serve NORMAL work alone. The cap of an inference thread's post
    /// (InferenceThread::owe_unit).
    uint32_t takers_on(const RunList& list) const noexcept {
        const uint32_t takers =
            &list == &m_realtime
                ? m_reserve.threads()
                : static_cast<uint32_t>(m_normal_takers.load(std::memory_order::seq_cst) & k_half);
        return std::max<uint32_t>(takers, 1);
    }

    /// The units a count's change owes, per semaphore (count_thread()).
    struct Posts {
        uint32_t m_realtime = 0;
        uint32_t m_normal = 0;
    };

    /**
     * @brief Counts a thread object's work classes in (`joins`) or out: the Hard reserve's
     * threads, the routes of NORMAL units; the units the change owes, which the caller posts
     *
     * A thread that serves REALTIME work adds a place to the reserve: an Async chunk the full
     * reserve held back may start, a unit on the REALTIME semaphore per place gained. A change
     * that moves the route of NORMAL units (normal_on_realtime(), read before and after this
     * change from its own atomic step) owes the new route as many units as threads may sleep
     * there: a unit posted on the old route for a NORMAL chunk may have met a thread that no
     * longer takes NORMAL work and been dropped. A thread that joins the NORMAL semaphore owes it
     * one unit as well, moved or not: the move paid the threads there at its instant, and a
     * backlog of jobs that had no unit (the reserve held them back on the REALTIME semaphore)
     * reaches the threads that join after it one by one. Spurious units at worst. Exact under
     * concurrent changes too (each reads its own atomic step); the core makes every change under
     * its lifecycle lock all the same, where the reserve's Warning reads the counts.
     */
    Posts count_thread(uint32_t work_classes, bool joins) noexcept {
        Posts posts;
        const bool realtime = (work_classes & ANIRA_THREAD_REALTIME) != 0;
        if (realtime) { posts.m_realtime = m_reserve.add_thread(joins); }
        if ((work_classes & ANIRA_THREAD_NORMAL) == 0) { return posts; }
        const uint64_t unit = realtime ? k_beside : k_alone;
        const uint64_t before = joins ? m_normal_takers.fetch_add(unit, std::memory_order::seq_cst)
                                      : m_normal_takers.fetch_sub(unit, std::memory_order::seq_cst);
        const uint64_t after = joins ? before + unit : before - unit;
        if (on_realtime(before) != on_realtime(after)) {
            if (on_realtime(after)) {
                posts.m_realtime += std::max<uint32_t>(m_reserve.threads(), 1);
            } else {
                posts.m_normal = std::max<uint32_t>(static_cast<uint32_t>(after & k_half), 1);
            }
        }
        if (joins && !realtime && !on_realtime(after)) {
            posts.m_normal = std::max<uint32_t>(posts.m_normal, 1);
        }
        return posts;
    }

private:
    static constexpr uint64_t k_half = 0xffffffffULL;
    static constexpr uint64_t k_alone = 1;                   ///< NORMAL alone, the low half
    static constexpr uint64_t k_beside = uint64_t{1} << 32;  ///< NORMAL beside REALTIME, high

    /// The route a word of the counts gives: no thread alone, one beside.
    static bool on_realtime(uint64_t takers) noexcept {
        return (takers & k_half) == 0 && (takers >> 32U) > 0;
    }

    /// The thread objects counted in that take NORMAL work alone (low half) and beside REALTIME
    /// work (high half): one word, so that the route is one load.
    std::atomic<uint64_t> m_normal_takers{0};
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_RUNLISTS_H
