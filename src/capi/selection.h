#ifndef ANIRA_CAPI_SELECTION_H
#define ANIRA_CAPI_SELECTION_H
/*
 * The one resolver of a plan by its axes (selection.cpp): what anira_plan_report_find looks up,
 * what anira_handler_set_variant and anira_handler_set_backend move the selection to, and what a
 * job's own choice resolves to at anira_handler_submit (ticket.cpp, the extension kinds
 * "job_variant" and "job_backend", D13). One rule (matches()) over the axes of a plan, read from
 * a plan row (anira_plan_info) or from a session's plan slot alike. Private to src/capi and the
 * tests. Nothing here allocates or locks.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "../scheduler/SessionElement.h"

namespace anira::capi {

/// The two extension kinds a job's options carry that anira_handler_submit consumes itself: the
/// job's variant (anira_ext_job_variant) and its backend (anira_ext_job_backend), version 1.
inline constexpr const char* k_job_variant = "job_variant";
inline constexpr const char* k_job_backend = "job_backend";

/// What a plan query reads of one plan: whether it runs (a plan whose variant was removed, a
/// row marked ANIRA_PLAN_REMOVED or an emptied entry of a session's table, has none of the
/// properties a query names), its variant and its backend.
struct PlanAxes {
    bool m_ready = false;
    uint32_t m_variant = 0;
    anira_engine m_engine = ANIRA_ENGINE_NONE;
    anira_provider m_provider = ANIRA_PROVIDER_NONE;
    const char* m_engine_id = nullptr;
    const char* m_provider_id = nullptr;
};

/// The axes of a plan row.
PlanAxes plan_axes(const anira_plan_info& row) noexcept ANIRA_NONBLOCKING;
/// The axes of an entry of a session's published plan table (NULL: a plan taken out).
PlanAxes plan_axes(const SessionElement::PlanSlot* slot) noexcept ANIRA_NONBLOCKING;

/// Whether a plan has every property the (readable) query names: the variant, the engine and
/// the provider, each exact or left open (ANIRA_VARIANT_ANY, ANIRA_ENGINE_NONE,
/// ANIRA_PROVIDER_NONE; a custom engine and a custom provider by their ids). A plan that does
/// not run has none.
bool matches(const PlanAxes& plan, const anira_plan_query& query) noexcept ANIRA_NONBLOCKING;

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
        if (matches(plan_axes(plans[i]), query)) {
            plan = static_cast<uint32_t>(i);
            return true;
        }
    }
    return false;
}

/// The query of a selection that moves one axis and keeps the other: the variant `variant`
/// (NULL: `kept`'s) on the backend `backend` (NULL: `kept`'s engine and provider, exactly).
anira_plan_query moved_query(const PlanAxes& kept,
                             const uint32_t* variant,
                             const anira_backend_id* backend) noexcept ANIRA_NONBLOCKING;

/// A backend record as its caller's header holds it, of which `readable` bytes may be read (at
/// least the fixed head, k_backend_id_head): the engine and the provider, and each id where the
/// record reaches its slot; a slot it ends before reads as ANIRA_BACKEND_ID_INIT holds it.
anira_backend_id readable_backend(const anira_backend_id& backend,
                                  size_t readable) noexcept ANIRA_NONBLOCKING;

/// The pair rule of each axis of a backend a query names: an id exactly beside its CUSTOM value.
bool keeps_pair_rule(const anira_backend_id& backend) noexcept ANIRA_NONBLOCKING;

/// Whether an extension record is a version-1 record of `kind` (one a job's options carry that
/// the submit consumes: k_job_variant or k_job_backend).
bool is_job_kind(const anira_ext_header& header, const char* kind) noexcept ANIRA_NONBLOCKING;

/// The variant a "job_variant" record names, read within its struct_size; nothing for a record
/// that ends before its variant.
std::optional<uint32_t> job_variant_of(const anira_ext_header& header) noexcept ANIRA_NONBLOCKING;

/// The backend a "job_backend" record names, read within its struct_size and the backend's own
/// (as an anira_plan_query's backend is read); nothing for a record that ends before the
/// backend's engine and provider, or for a backend against the pair rule.
std::optional<anira_backend_id> job_backend_of(const anira_ext_header& header) noexcept
    ANIRA_NONBLOCKING;

}  // namespace anira::capi

#endif  // ANIRA_CAPI_SELECTION_H
