#include "RunLists.h"

#include <anira/abi/export.h>

#include "../engines/Adapter.h"
#include "Actor.h"
#include "RunList.h"
#include "SessionElement.h"

namespace anira::scheduler {

void RunLists::post_for_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING {
    RunList& list = *route(session.m_work_class).m_list;
    list.add_units(1);
    list.wake(1);
}

bool RunLists::post_for_chunk(Actor& actor,
                              const engine::Loaded* model) noexcept ANIRA_NONBLOCKING {
    // The head alone may start, while no thread holds the session: a chunk behind an earlier one
    // waits for that one's holder, whose let-go looks at the ring.
    const bool may_start = actor.one_at_a_time() ? !actor.held() && actor.holds_one_at_most()
                                                 : model == nullptr || model->free_instances() > 0;
    if (may_start) { m_realtime.add_units(1); }
    // Behind the look's loads: a pick that reads this mark before its claim owes nothing for it.
    actor.mark_looked();
    return may_start;
}

}  // namespace anira::scheduler
