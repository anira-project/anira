// anira/abi/handler.h, the plan query and the selection: anira_plan_report_find, and the
// selection entries anira_handler_set_plan, _get_plan, _set_variant and _set_backend, which run
// on any thread while the stream runs. A query names a variant and a backend, each exact or left
// open (matches), and is read within the caller's struct_size; a selection by axis resolves its
// plan with the same rule over the handler's published plan rows, through a read lease of their
// own (anira_handler::m_plan_row_reader), so that neither the selection entries nor the driver
// thread's entries (hard.cpp) hold the other up. The rule and the resolver are selection.h's, so
// that a job's own choice of its variant or backend (ticket.cpp) resolves with them too.
#include "selection.h"

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <vector>

#include "../scheduler/SessionElement.h"
#include "entry.h"
#include "handler.h"

using anira::capi::has_arguments;
using anira::capi::is_prepared;
using anira::capi::k_backend_id_head;
using anira::capi::keeps_pair_rule;
using anira::capi::moved_query;
using anira::capi::plan_axes;
using anira::capi::readable_backend;
using anira::capi::resolve_plan;
using anira::capi::rt_refuse;

namespace {

// The fixed head of anira_plan_query: struct_size, variant.
constexpr uint32_t k_plan_query_head = 2 * sizeof(uint32_t);

/// The query as the caller's header holds it: every field its record (or its backend record)
/// ends before reads as ANIRA_PLAN_QUERY_INIT holds it.
anira_plan_query readable_query(const anira_plan_query& query) noexcept ANIRA_NONBLOCKING {
    anira_plan_query read = ANIRA_PLAN_QUERY_INIT;
    read.variant = query.variant;
    const size_t backend_at = offsetof(anira_plan_query, backend);
    if (query.struct_size < backend_at + k_backend_id_head) { return read; }
    const anira_backend_id& backend = query.backend;
    // The backend record carries its own struct_size; the readable part is what both the
    // query's and the backend's sizes cover.
    const size_t readable = std::min<size_t>(query.struct_size - backend_at, backend.struct_size);
    if (readable < k_backend_id_head) { return read; }
    read.backend = readable_backend(backend, readable);
    return read;
}

/// Two NUL-terminated names are equal (NULL equals nothing).
bool same_name(const char* a, const char* b) noexcept ANIRA_NONBLOCKING {
    if (a == nullptr || b == nullptr) { return false; }
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}

}  // namespace

namespace anira::capi {

PlanAxes plan_axes(const anira_plan_info& row) noexcept ANIRA_NONBLOCKING {
    return {.m_ready = row.state == static_cast<uint32_t>(ANIRA_PLAN_READY),
            .m_variant = row.variant,
            .m_engine = static_cast<anira_engine>(row.engine),
            .m_provider = static_cast<anira_provider>(row.provider),
            .m_engine_id = row.engine_id,
            .m_provider_id = row.provider_id};
}

PlanAxes plan_axes(const SessionElement::PlanSlot* slot) noexcept ANIRA_NONBLOCKING {
    if (slot == nullptr) { return {}; }
    return {.m_ready = true,
            .m_variant = slot->m_variant,
            .m_engine = slot->m_engine,
            .m_provider = slot->m_provider,
            .m_engine_id = slot->m_engine_id,
            .m_provider_id = slot->m_provider_id};
}

// A plan that was removed (ANIRA_PLAN_REMOVED: its variant left the handler) has none of the
// properties: no lookup finds it and no selection by axis resolves to it.
bool matches(const PlanAxes& plan, const anira_plan_query& query) noexcept ANIRA_NONBLOCKING {
    if (!plan.m_ready) { return false; }
    if (query.variant != ANIRA_VARIANT_ANY && plan.m_variant != query.variant) { return false; }
    const anira_backend_id& backend = query.backend;
    if (backend.engine != ANIRA_ENGINE_NONE) {
        if (plan.m_engine != static_cast<anira_engine>(backend.engine)) { return false; }
        if (backend.engine == ANIRA_ENGINE_CUSTOM &&
            !same_name(plan.m_engine_id, backend.engine_id)) {
            return false;
        }
    }
    if (backend.provider != ANIRA_PROVIDER_NONE) {
        if (plan.m_provider != static_cast<anira_provider>(backend.provider)) { return false; }
        if (backend.provider == ANIRA_PROVIDER_CUSTOM &&
            !same_name(plan.m_provider_id, backend.provider_id)) {
            return false;
        }
    }
    return true;
}

anira_plan_query moved_query(const PlanAxes& kept,
                             const uint32_t* variant,
                             const anira_backend_id* backend) noexcept ANIRA_NONBLOCKING {
    anira_plan_query query = ANIRA_PLAN_QUERY_INIT;
    query.variant = variant != nullptr ? *variant : kept.m_variant;
    if (backend != nullptr) {
        query.backend = *backend;
    } else {
        query.backend.engine = static_cast<uint32_t>(kept.m_engine);
        query.backend.provider = static_cast<uint32_t>(kept.m_provider);
        query.backend.engine_id = kept.m_engine_id;
        query.backend.provider_id = kept.m_provider_id;
    }
    return query;
}

anira_backend_id readable_backend(const anira_backend_id& backend,
                                  size_t readable) noexcept ANIRA_NONBLOCKING {
    anira_backend_id read = ANIRA_BACKEND_ID_INIT;
    read.engine = backend.engine;
    read.provider = backend.provider;
    if (readable >= offsetof(anira_backend_id, engine_id) + sizeof(const char*)) {
        read.engine_id = backend.engine_id;
    }
    if (readable >= offsetof(anira_backend_id, provider_id) + sizeof(const char*)) {
        read.provider_id = backend.provider_id;
    }
    return read;
}

bool keeps_pair_rule(const anira_backend_id& backend) noexcept ANIRA_NONBLOCKING {
    return (backend.engine == ANIRA_ENGINE_CUSTOM) == (backend.engine_id != nullptr) &&
           (backend.provider == ANIRA_PROVIDER_CUSTOM) == (backend.provider_id != nullptr);
}

bool is_job_kind(const anira_ext_header& header, const char* kind) noexcept ANIRA_NONBLOCKING {
    return header.version == 1 && header.kind != nullptr && std::strcmp(header.kind, kind) == 0;
}

std::optional<uint32_t> job_variant_of(const anira_ext_header& header) noexcept ANIRA_NONBLOCKING {
    if (header.struct_size < offsetof(anira_ext_job_variant, variant) + sizeof(uint32_t)) {
        return std::nullopt;
    }
    // The record is the caller's (or a parsed payload's), at least as long as the header says.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the header heads its record
    return reinterpret_cast<const anira_ext_job_variant&>(header).variant;
}

std::optional<anira_backend_id> job_backend_of(const anira_ext_header& header) noexcept
    ANIRA_NONBLOCKING {
    const size_t backend_at = offsetof(anira_ext_job_backend, backend);
    if (header.struct_size < backend_at + k_backend_id_head) { return std::nullopt; }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the header heads its record
    const anira_backend_id& backend =
        reinterpret_cast<const anira_ext_job_backend&>(header).backend;
    // What both the record's and the backend's own sizes cover, as a plan query's backend.
    const size_t readable = std::min<size_t>(header.struct_size - backend_at, backend.struct_size);
    if (readable < k_backend_id_head) { return std::nullopt; }
    const anira_backend_id read = readable_backend(backend, readable);
    if (!keeps_pair_rule(read)) { return std::nullopt; }
    return read;
}

}  // namespace anira::capi

anira_status ANIRA_CALL anira_plan_report_find(const anira_plan_report* report,
                                               const anira_plan_query* query,
                                               uint32_t* plan) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (report == nullptr || query == nullptr || plan == nullptr ||
        query->struct_size < k_plan_query_head) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_plan_query read = readable_query(*query);
    if (!keeps_pair_rule(read.backend)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return resolve_plan(report->m_plans, read, *plan) ? ANIRA_OK : ANIRA_ERROR_NOT_FOUND;
}

// ==== the plan selection ======================================================================

namespace {

// How often a selection by axis reads the plan rows before it gives up. It reads them again
// only when the selected plan is none of the version it holds, a plan of a table published
// behind its claim, which the next claim sees: every further attempt takes another table
// published and selected in between.
constexpr int k_selection_attempts = 3;

// The selection moved along one axis and kept on the other: to the plan of `variant` (NULL:
// the selected plan's variant) on `backend` (NULL: the selected plan's engine and provider,
// exactly), resolved in the plan rows through a read lease. A compare-and-swap loop on the
// session's selection: the pair is resolved against the plan selected now and stored only
// while that plan is still the selection, so the selection it moves is never one that
// something else moved meanwhile (a plain anira_handler_set_plan store is not what it would
// lose to: the selection entries share one reader slot and run one at a time; the stream's own
// repair of a selection whose plan was taken out and a removal's are). A set_variant and a
// set_backend from two threads therefore both land and neither undoes the other's axis, the
// one that found the other inside the handler when it is called again. A pair without a plan
// leaves the selection as it is: ANIRA_ERROR_NOT_FOUND, recorded like every real-time refusal.
// Another selection entry inside the handler (the reader slot is held), or rows that a control
// entry replaced under every attempt, is ANIRA_ERROR_CONCURRENT_CALL: the selection as it is,
// not recorded, and the caller calls again.
anira_status select_along_axis(anira_handler& handler,
                               const uint32_t* variant,
                               const anira_backend_id* backend,
                               const char* entry) noexcept ANIRA_NONBLOCKING {
    for (int attempt = 0; attempt < k_selection_attempts; ++attempt) {
        const auto lease = handler.m_plan_row_reader.claim();
        if (!lease.has_value()) { return ANIRA_ERROR_CONCURRENT_CALL; }
        const std::vector<anira_plan_info>& rows = lease->data().m_rows;
        anira::SessionElement& session = anira::capi::prepared_session(handler);
        uint32_t selected = session.m_current_plan.load(std::memory_order_relaxed);
        while (selected < rows.size()) {
            const anira_plan_query query = moved_query(plan_axes(rows[selected]), variant, backend);
            uint32_t plan = 0;
            if (!resolve_plan(rows, query, plan)) {
                rt_refuse(handler, ANIRA_ERROR_NOT_FOUND, entry);
                return ANIRA_ERROR_NOT_FOUND;
            }
            if (session.select_plan_if(selected, plan)) { return ANIRA_OK; }
        }
        // The selected plan is none of these rows: the lease goes back, and the next one holds
        // the table that has it.
    }
    // A control entry replaced the plan rows under every read: the caller calls again, as when
    // another selection entry holds the reader slot.
    return ANIRA_ERROR_CONCURRENT_CALL;
}

}  // namespace

anira_status ANIRA_CALL anira_handler_set_plan(anira_handler* handler,
                                               uint32_t plan) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    // The range check reads the published plan rows through a lease, never the control
    // side's table, which a control thread may be replacing. Another selection entry inside
    // the handler holds the one reader slot: nothing is stored or recorded, the caller calls
    // again.
    const auto rows = handler->m_plan_row_reader.claim();
    if (!rows.has_value()) { return ANIRA_ERROR_CONCURRENT_CALL; }
    if (plan >= rows->data().m_rows.size()) {
        rt_refuse(*handler, ANIRA_ERROR_CONFIG, __func__);
        return ANIRA_ERROR_CONFIG;
    }
    // A plan whose variant was removed keeps its row and its index and is no plan to select.
    // The check and the store below are inside one lease: a removal publishes the rows with
    // the plan marked and waits for the leases that saw it ready before it takes the plan out.
    if (rows->data().m_rows[plan].state != static_cast<uint32_t>(ANIRA_PLAN_READY)) {
        rt_refuse(*handler, ANIRA_ERROR_NOT_FOUND, __func__);
        return ANIRA_ERROR_NOT_FOUND;
    }
    // One relaxed store of the dense index, so concurrent callers cannot tear a pair:
    // get_plan loads the same atomic back. The session's table has the rows' indices, so the
    // range check above is the session's too. The chunk that is already submitted keeps the
    // plan it was stamped with.
    static_cast<void>(anira::capi::prepared_session(*handler).select_plan(plan));
    return ANIRA_OK;
}

uint32_t ANIRA_CALL anira_handler_get_plan(const anira_handler* handler)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) { return 0U; }
    // The selection is the handler's own atomic (the session refers to it): one load, and no
    // read of the session, which a prepare on another thread may be replacing.
    return handler->m_selected_plan.load(std::memory_order_relaxed);
}

anira_status ANIRA_CALL anira_handler_set_variant(anira_handler* handler, uint32_t variant)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    // ANIRA_VARIANT_ANY is a query's "any variant", never a variant's index: it names none.
    if (variant == ANIRA_VARIANT_ANY) {
        rt_refuse(*handler, ANIRA_ERROR_NOT_FOUND, __func__);
        return ANIRA_ERROR_NOT_FOUND;
    }
    return select_along_axis(*handler, &variant, nullptr, __func__);
}

anira_status ANIRA_CALL anira_handler_set_backend(anira_handler* handler,
                                                  const anira_backend_id* backend)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    // The record within its own struct_size, under the pair rule of each axis, as the backend
    // of a plan query is read.
    if (!has_arguments(*handler,
                       backend != nullptr && backend->struct_size >= k_backend_id_head,
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_backend_id read = readable_backend(*backend, backend->struct_size);
    if (!has_arguments(*handler, keeps_pair_rule(read), __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    return select_along_axis(*handler, nullptr, &read, __func__);
}
