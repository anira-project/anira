#include "RunLists.h"

#include <anira/abi/export.h>

#include "RunList.h"
#include "SessionElement.h"

namespace anira::scheduler {

void RunLists::post_for_job(const SessionElement& session) noexcept ANIRA_NONBLOCKING {
    RunList& list = *route(session.m_work_class).m_list;
    list.add_units(1);
    list.wake(1);
}

}  // namespace anira::scheduler
