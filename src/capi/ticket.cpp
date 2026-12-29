// The Async contract's ticket entries of anira/abi/ticket.h (see ticket.h). In this commit a
// handler prepares under an Async contract, and the entries answer ANIRA_ERROR_NOT_SUPPORTED for
// it until submit and the accessors land; the owner of an Async handler's session lives here.
#include "ticket.h"

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "../scheduler/Core.h"
#include "capi_internal.h"
#include "handler.h"

namespace anira::capi {

JobSession::~JobSession() {
    // Off the run list, the queued jobs ended CANCELLED, the running ones waited for, the
    // prepared handles given back, the loaded models released.
    Core::release_session(m_session);
}

}  // namespace anira::capi

namespace {

// Why an entry of a ticket refuses the handler: unprepared, prepared under a Hard contract, or
// prepared under an Async one whose entries are not here yet.
anira_status ticket_handler_status(const anira_handler* handler) noexcept ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!handler->m_runnable.load(std::memory_order_acquire)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (handler->m_async.load(std::memory_order_relaxed)) { return ANIRA_ERROR_NOT_SUPPORTED; }
    return ANIRA_ERROR_WRONG_CONTRACT;
}

}  // namespace

anira_status ANIRA_CALL anira_handler_submit(anira_handler* handler,
                                             const anira_tensor* /*inputs*/,
                                             uint32_t /*num_inputs*/,
                                             const anira_tensor* /*outputs*/,
                                             uint32_t /*num_outputs*/,
                                             const anira_job_options* /*options*/,
                                             double /*deadline_ms*/,
                                             void* /*job_user_data*/,
                                             anira_ticket* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out != nullptr) { *out = ANIRA_TICKET_INVALID; }
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_ticket_status ANIRA_CALL anira_handler_ticket_status(const anira_handler* /*handler*/,
                                                           anira_ticket /*ticket*/)
ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    return ANIRA_TICKET_FAILED;
}

anira_status ANIRA_CALL anira_handler_ticket_info(const anira_handler* handler,
                                                  anira_ticket /*ticket*/,
                                                  anira_ticket_info* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_error(const anira_handler* handler,
                                                   anira_ticket /*ticket*/,
                                                   anira_error* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_user_data(const anira_handler* handler,
                                                       anira_ticket /*ticket*/,
                                                       void** out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_input_released(const anira_handler* handler,
                                                            anira_ticket /*ticket*/,
                                                            uint32_t /*slot*/,
                                                            anira_sync_token* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_output_ready(const anira_handler* handler,
                                                          anira_ticket /*ticket*/,
                                                          uint32_t /*slot*/,
                                                          anira_sync_token* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_output_extent(const anira_handler* handler,
                                                           anira_ticket /*ticket*/,
                                                           uint32_t /*slot*/,
                                                           size_t* extent)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (extent == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_cancel(anira_handler* handler, anira_ticket /*ticket*/)
ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_ticket_close(anira_handler* handler, anira_ticket /*ticket*/)
ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_job_counts(const anira_handler* handler,
                                                 anira_job_counts* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}

anira_status ANIRA_CALL anira_handler_allocate_input(anira_handler* handler,
                                                     uint32_t /*slot*/,
                                                     anira_domain /*domain*/,
                                                     uint32_t /*ndim*/,
                                                     const int64_t* /*shape*/,
                                                     anira_tensor* out,
                                                     anira_error* err) ANIRA_NOEXCEPT {
    const anira_status status =
        out == nullptr ? ANIRA_ERROR_INVALID_ARGUMENT : ticket_handler_status(handler);
    anira::capi::fail(err, status, __func__, "no handler prepared under an Async contract");
    return status;
}

anira_status ANIRA_CALL anira_handler_allocate_output(anira_handler* handler,
                                                      uint32_t /*slot*/,
                                                      anira_domain /*domain*/,
                                                      uint32_t /*ndim*/,
                                                      const int64_t* /*shape*/,
                                                      anira_tensor* out,
                                                      anira_error* err) ANIRA_NOEXCEPT {
    const anira_status status =
        out == nullptr ? ANIRA_ERROR_INVALID_ARGUMENT : ticket_handler_status(handler);
    anira::capi::fail(err, status, __func__, "no handler prepared under an Async contract");
    return status;
}

anira_status ANIRA_CALL anira_handler_free_tensor(anira_handler* handler,
                                                  anira_tensor* tensor) ANIRA_NOEXCEPT {
    if (tensor == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return ticket_handler_status(handler);
}
