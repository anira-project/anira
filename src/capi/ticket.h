#ifndef ANIRA_CAPI_TICKET_H
#define ANIRA_CAPI_TICKET_H
/*
 * The Async contract's ticket entries of anira/abi/ticket.h (ticket.cpp): anira_handler_submit,
 * the ticket accessors, cancel, close, the job counts, and anira's own tensors (allocate_input,
 * allocate_output, free_tensor), beside the handler's control.cpp (whose Async prepare builds the
 * session and its job table), hard.cpp and selection.cpp, over the refusals of entry.h. The ticket
 * table and the run of a job are the scheduler's (src/scheduler/JobTable.h); the entries check
 * the host's tensors against the job form and hand the table what it records. Private to
 * src/capi: nothing is declared here, the entries are the C ABI's.
 */

#endif  // ANIRA_CAPI_TICKET_H
