#ifndef ANIRA_CAPI_SELECTION_H
#define ANIRA_CAPI_SELECTION_H
/*
 * The one resolver of a plan by its axes (selection.cpp): what anira_plan_report_find looks up,
 * what anira_handler_set_variant and anira_handler_set_backend move the selection to, and what a
 * job's own choice of its variant or backend resolves to at anira_handler_submit (ticket.cpp,
 * D13). One rule (matches()) over plan rows (anira_plan_info), the handler's or a session's plan
 * table read as rows (plan_row()). Private to src/capi and the tests. Nothing here allocates or
 * locks.
 */
#include <anira/abi/context.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../scheduler/SessionElement.h"

namespace anira::capi {

/// An entry of a session's published plan table as the resolver reads it: a row with the slot's
/// variant and backend (its ids the session's own strings), ANIRA_PLAN_READY; a NULL entry (a plan
/// taken out) as ANIRA_PLAN_REMOVED.
anira_plan_info plan_row(const SessionElement::PlanSlot* slot) noexcept ANIRA_NONBLOCKING;

/// Whether a plan has every property the (readable) query names: the variant, the engine and
/// the provider, each exact or left open (ANIRA_VARIANT_ANY, ANIRA_ENGINE_NONE,
/// ANIRA_PROVIDER_NONE; a custom engine and a custom provider by their ids). A plan that does
/// not run (ANIRA_PLAN_REMOVED) has none.
bool matches(const anira_plan_info& plan, const anira_plan_query& query) noexcept ANIRA_NONBLOCKING;
/// The same for an entry of a session's published plan table, read as its row (plan_row()).
bool matches(const SessionElement::PlanSlot* slot,
             const anira_plan_query& query) noexcept ANIRA_NONBLOCKING;

/**
 * @brief The one resolver of a selection by its axes: the first plan of `plans`, in dense-index
 * order, that matches `query`
 *
 * Over a handler's plan rows (the selection entries, anira_plan_report_find) or a session's
 * published plan table (a job's choice at submit): both have one entry per dense index.
 *
 * @return Whether one matches; `plan` its dense index
 */
template <class Plan>
bool resolve_plan(const std::vector<Plan>& plans,
                  const anira_plan_query& query,
                  uint32_t& plan) noexcept ANIRA_NONBLOCKING {
    for (size_t i = 0; i < plans.size(); ++i) {
        if (matches(plans[i], query)) {
            plan = static_cast<uint32_t>(i);
            return true;
        }
    }
    return false;
}

/// The query of a selection that moves one axis and keeps the other: the variant `variant`
/// (NULL: `kept`'s) on the backend `backend` (NULL: `kept`'s engine and provider, exactly).
anira_plan_query moved_query(const anira_plan_info& kept,
                             const uint32_t* variant,
                             const anira_backend_id* backend) noexcept ANIRA_NONBLOCKING;

}  // namespace anira::capi

#endif  // ANIRA_CAPI_SELECTION_H
