#include "RunLists.h"

#include <anira/abi/export.h>

#include "../engines/Adapter.h"
#include "Actor.h"
#include "RunList.h"
#include "SessionElement.h"

namespace anira::scheduler {

bool RunLists::post_for_job(const SessionElement& session,
                            const ChunkRef& ref) noexcept ANIRA_NONBLOCKING {
    const Route route = this->route(session.m_work_class);
    const Actor& actor = session.m_actor;
    bool may_start = !(actor.one_at_a_time() && actor.held()) && session.free_job_chunks() > 0;
    if (may_start && route.m_reserve != nullptr) { may_start = route.m_reserve->may_take(); }
    if (may_start && ref.m_model != nullptr) { may_start = ref.m_model->free_instances() > 0; }
    if (!may_start) { return false; }
    route.m_list->add_units(1);
    route.m_list->wake(1);
    return true;
}

}  // namespace anira::scheduler
