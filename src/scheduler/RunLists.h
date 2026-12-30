#ifndef ANIRA_SCHEDULER_RUNLISTS_H
#define ANIRA_SCHEDULER_RUNLISTS_H

#include <anira/abi/export.h>
#include <anira/abi/thread.h>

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
 * ANIRA_THREADS_SHARED, a host's threads of both classes), they go to the REALTIME list's
 * semaphore (normal_on_realtime()), and then every thread asleep there takes NORMAL work behind
 * REALTIME work, within the Hard reserve, so that a unit posted there for a NORMAL chunk never
 * meets a thread that cannot run it. With no thread that serves NORMAL work at all they go to
 * the NORMAL list's semaphore, where nobody takes them until such a thread exists (a prepare
 * warns). The route is read at every post from the counts of thread objects below; a thread
 * object whose making or destruction moves it posts on the new route (on_route_change()).
 */
struct RunLists {
    RunList m_realtime{RunList::Order::Priority};
    RunList m_normal{RunList::Order::FairShare};
    Reserve m_reserve;

    /// Thread objects alive that take NORMAL work alone, and that take it beside REALTIME work
    /// (their work classes, InferenceThread::work_classes).
    std::atomic<uint32_t> m_normal_alone{0};
    std::atomic<uint32_t> m_normal_beside_realtime{0};

    /// Whether NORMAL work's units go to the REALTIME list's semaphore, whose threads then take
    /// NORMAL work too: no thread serves NORMAL work alone, and one serves it beside REALTIME
    /// work.
    bool normal_on_realtime() const noexcept ANIRA_NONBLOCKING {
        return m_normal_alone.load(std::memory_order::seq_cst) == 0 &&
               m_normal_beside_realtime.load(std::memory_order::seq_cst) > 0;
    }

    /// The list whose semaphore NORMAL work's units go to (normal_on_realtime()).
    RunList& normal_route() noexcept ANIRA_NONBLOCKING {
        return normal_on_realtime() ? m_realtime : m_normal;
    }

    /// The reserve that NORMAL work's picks and looks read: the Hard reserve while it runs on the
    /// threads that serve REALTIME work (normal_on_realtime()), none on normal-only threads.
    Reserve* normal_reserve() noexcept ANIRA_NONBLOCKING {
        return normal_on_realtime() ? &m_reserve : nullptr;
    }

    /// The list of a session of `work_class` (SessionElement::m_work_class): the NORMAL list for
    /// ANIRA_THREAD_NORMAL, the REALTIME list otherwise.
    RunList& list_of(uint32_t work_class) noexcept {
        return work_class == ANIRA_THREAD_NORMAL ? m_normal : m_realtime;
    }

    /// The semaphore a unit for a chunk of `work_class` goes to (normal_route() for NORMAL).
    RunList& route_of(uint32_t work_class) noexcept ANIRA_NONBLOCKING {
        return work_class == ANIRA_THREAD_NORMAL ? normal_route() : m_realtime;
    }

    /// The reserve an Async chunk of `work_class` is held to (normal_reserve() for NORMAL; the
    /// Hard reserve for REALTIME).
    Reserve* reserve_of(uint32_t work_class) noexcept ANIRA_NONBLOCKING {
        return work_class == ANIRA_THREAD_NORMAL ? normal_reserve() : &m_reserve;
    }
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_RUNLISTS_H
