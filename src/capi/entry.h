#ifndef ANIRA_CAPI_ENTRY_H
#define ANIRA_CAPI_ENTRY_H
/*
 * What the C entries of anira/abi/handler.h share, whichever file they live in (control.cpp,
 * hard.cpp, selection.cpp; the Async contract's ticket entries in ticket.cpp): the real-time
 * refusals, which record into the handler's latch and log once per re-arm, and the fixed head of
 * a backend record. Private to src/capi.
 */
#include <anira/abi/export.h>
#include <anira/abi/status.h>

#include <atomic>
#include <cstdint>

#include "../utils/Logger.h"
#include "handler.h"

namespace anira::capi {

// The fixed head of anira_backend_id: struct_size, engine, provider.
inline constexpr uint32_t k_backend_id_head = 3 * sizeof(uint32_t);

// ==== the real-time refusals ==================================================================

// A real-time refusal: last-wins into rt_error, logged as a contract-violation record
// (ANIRA_LOG_RECORD_CONTRACT_VIOLATION at the sinks) on the kind's first occurrence since
// the latch was last re-armed, counted afterwards.
inline void rt_refuse(anira_handler& handler,
                      anira_status status,
                      const char* entry) noexcept ANIRA_NONBLOCKING {
    if (!handler.m_rt.record(status)) { return; }
    ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi, "%s: %s", entry, anira_status_string(status));
}

// The prepared check of every Hard and selection entry, after the NULL-handler check and before
// the arguments (the order the registry documents): the session runs and every callback of the
// prepare returned (m_runnable, not m_prepared, which the getters read inside the callbacks).
inline bool is_prepared(anira_handler& handler, const char* entry) noexcept ANIRA_NONBLOCKING {
    if (handler.m_runnable.load(std::memory_order_acquire)) { return true; }
    rt_refuse(handler, ANIRA_ERROR_NOT_PREPARED, entry);
    return false;
}

// The contract check of every Hard entry, behind its prepared check: a handler prepared under an
// Async contract takes jobs (anira/abi/ticket.h), never a host block. One relaxed load: the
// prepare stored the flag before the release of m_runnable that is_prepared() acquired.
inline bool is_hard(anira_handler& handler, const char* entry) noexcept ANIRA_NONBLOCKING {
    if (!handler.m_async.load(std::memory_order_relaxed)) { return true; }
    rt_refuse(handler, ANIRA_ERROR_WRONG_CONTRACT, entry);
    return false;
}

// The session a prepared handler runs: its Hard stream's (m_manager) or its jobs'
// (m_jobs). The caller asked is_prepared() first, whose acquire orders the prepare's pointers.
inline anira::SessionElement& prepared_session(anira_handler& handler) noexcept ANIRA_NONBLOCKING {
    return handler.m_manager != nullptr ? handler.m_manager->session() : handler.m_jobs->session();
}

// The argument check of a Hard or selection entry: a NULL buffer, an index or a channel out of
// range, a backend record too short.
inline bool has_arguments(anira_handler& handler,
                          bool ok,
                          const char* entry) noexcept ANIRA_NONBLOCKING {
    if (ok) { return true; }
    rt_refuse(handler, ANIRA_ERROR_INVALID_ARGUMENT, entry);
    return false;
}

}  // namespace anira::capi

#endif  // ANIRA_CAPI_ENTRY_H
