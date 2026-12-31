#include "RunLists.h"

#include <anira/abi/export.h>

#include <atomic>
#include <cstdint>

#include "../engines/Adapter.h"
#include "Actor.h"
#include "RunList.h"
#include "SessionElement.h"

namespace anira::scheduler {

namespace {

#ifdef ANIRA_TEST_SEAMS
std::atomic<void (*)(void*, const SessionElement&)> s_withdraw_seam{nullptr};
std::atomic<void*> s_withdraw_context{nullptr};
#endif

}  // namespace

void RunLists::post_for_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING {
    RunList& list = *route(session.m_work_class).m_list;
    list.add_units(1);
    list.wake(1);
}

uint32_t RunLists::withdraw_jobs(SessionElement& session,
                                 Actor::Withdrawn withdrawn,
                                 void* context) noexcept {
    uint32_t taken = 0;
    {
        const RunList::Aside aside(list_of(session.m_work_class), session);
#ifdef ANIRA_TEST_SEAMS
        if (void (*const seam)(void*, const SessionElement&) =
                s_withdraw_seam.load(std::memory_order::acquire);
            seam != nullptr) {
            seam(s_withdraw_context.load(std::memory_order::acquire), session);
        }
#endif
        taken = session.m_actor.withdraw(withdrawn, context);
    }
    // Behind the session's return to its list (sequentially consistent), the unit of what the
    // looks missed while it was aside.
    post_for_job(session);
    return taken;
}

void RunLists::set_withdraw_seam(void (*seam)(void* context, const SessionElement& session),
                                 void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_withdraw_context.store(context, std::memory_order::release);
    s_withdraw_seam.store(seam, std::memory_order::release);
#else
    static_cast<void>(seam);
    static_cast<void>(context);
#endif
}

bool RunLists::post_for_chunk(const Actor& actor,
                              const engine::Loaded* model) noexcept ANIRA_NONBLOCKING {
    // The head alone may start, while no thread holds the session: a chunk behind an earlier one
    // waits for that one's holder, whose let-go looks at the ring.
    const bool may_start = actor.one_at_a_time() ? !actor.held() && actor.holds_one_at_most()
                                                 : model == nullptr || model->free_instances() > 0;
    if (may_start) { m_realtime.add_units(1); }
    return may_start;
}

}  // namespace anira::scheduler
