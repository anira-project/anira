/*
 * anira/abi/ticket.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_TICKET_H
#define ANIRA_ABI_TICKET_H

/**
 * @file ticket.h
 * @brief The Async contract's jobs and tickets: submit, the ticket accessors, end and close (ended, the waits, the on_end wake), cancel, the job counts and anira's own tensors (section 6, M3).
 *
 * A handler prepared under an Async contract (anira_contract_create_async) takes jobs instead
 * of a stream of host blocks. A job is one anira_handler_submit: one tensor per slot of each of
 * the model config's two lists, as the _multi forms of anira/abi/handler.h take them, the role
 * of each slot's spec deciding what the job does with its tensor. A Buffer input is the whole
 * tensor of the job's one inference (required; its Time extent, where the spec has a Time axis
 * the job sets, a legal window of the spec's window and window quantum, within the contract's
 * window_max); a Buffer output is its destination, or the empty tensor (a rank of 1 or more
 * with an extent of 0, as the _multi forms take it), which discards it; a Static input is the
 * job's value, or the empty tensor, which takes the value the handler stores
 * (anira_handler_set_static_input); a Static output receives the job's value, or is the empty
 * tensor; a State slot is the empty tensor (the declared state is the handler's: a job that
 * starts a stream starts it from zeros, one that continues the handler's stream runs with the
 * state its previous job left, anira_job_options_set_stream). A job without a Streamed slot is
 * one inference. A job of a model with a Streamed tensor is a complete stretch of its stream,
 * cut into windows (the ViewChunker): every Streamed input is the stretch (required), every
 * Streamed output its destination or the empty tensor, each running the anchor's extent by its
 * time ratio, rounded up (an analyser's output of one element per hop holds one per hop the job
 * starts; a generator's anchor is its Streamed output, whose destination sets the job's
 * extent); the stream has zero history before the job's first element and zeros past its last.
 * Every window but the last advances the anchor by the largest legal anchor hop whose window
 * (the hop plus the anchor's overlap) is within the effective maximum (the spec's window,
 * anira_tensor_spec_set_window_quantum's grid, the contract's window_max), the last by the next
 * legal hop at or above what is left; a job whose stream fits one such window runs in one shot,
 * at the next legal hop at or above it (anira_job_options_set_pad decides a job whose extent is
 * no legal window). Window k of a Streamed input reads its stream from k hops less the overlap
 * on; window k of a Streamed output writes the newest hop of its model end at k hops, which the
 * destination holds from the job's head trim on (anira_job_options_set_head_trim; the tail
 * flush runs the stream on past the job's end until the trimmed destination is complete,
 * anira_job_options_set_tail_flush, and a destination's tail no window wrote is zeros). A
 * Static and a Buffer input (of fixed extents beside a Streamed tensor) feed every window, a
 * Static and a Buffer output hold the job's last window's value. The windows of a job run in
 * order, up to parallel of them at once for a stateless model and one at a time for a stateful
 * one; a cancel stops a job at its next window, the windows before it written
 * (anira_ticket_info: chunks, chunks_done, chunks_in_order). Under an unbounded effective
 * window every job is one window bound in place (no overlap, no latency, no flush, no padding).
 * A continued job (ANIRA_JOB_STREAM_CONTINUE) of a model whose Streamed anchor is an input is
 * no stretch of its own: it continues the handler's stream, whose Streamed history (the
 * overlap, the elements no window has used yet) carries across the boundary, so windows span
 * jobs. Its Streamed inputs are copied at submit into the stream's ring (one per Streamed input
 * slot, allocated at prepare: 2 * parallel + 2 of the anchor's largest hops, the host's block
 * maximum (anira_contract_async_set_host_block_max) and the overlap, and a mirror of one window
 * behind them), so the host may reuse their buffers when submit returns; its windows are those
 * the stream completes (the largest legal hop while the stream holds one, then the largest
 * legal hop the rest holds, the rest carried to the next job; possibly none); its Streamed
 * destinations are capacities, the outputs of its windows at their front
 * (anira_handler_ticket_output_extent). The head trim is the stream's first job's; a tail
 * flush, which a continued job asks for, runs the stream to its end and ends it, as a NEW job
 * does. Every job carries its outputs: there is no output anira allocates and hands back.
 * submit returns a ticket, a value (anira_ticket: the slot in the low 16 bits, the generation
 * in the high 16) that names the job until the host closes it (anira_handler_ticket_close). The
 * handler holds at most max_tickets open tickets (anira_contract_async_set_policy), from the
 * submit to the close, and one closed while its job is pending counts until the job ends: a
 * submit with none free is ANIRA_ERROR_CAPACITY, back-pressure, counted as refused and not
 * recorded in anira_handler_rt_error. A ticket's job is pending (ANIRA_TICKET_PENDING) until
 * anira ends it: its status is final (DONE, LATE, CANCELLED or FAILED), its outputs are written
 * and anira no longer touches the host's memory. anira ends a ticket, the host closes it: the
 * host learns of an end by looking (anira_handler_ticket_status for one job;
 * anira_handler_ended for the open tickets that have ended, earliest end first, from any
 * thread, two threads seeing the same tickets), by waiting (anira_handler_ticket_wait for one
 * job, anira_handler_wait_ended for any, level-triggered) or by the optional native wake
 * (anira_job_options_set_on_end), and closes what it is done with; a reap loop is wait_ended,
 * ended, then a close of each ticket it read. A slot's generation skips 0, so no ticket ever
 * equals ANIRA_TICKET_INVALID; a ticket the host closed, whose slot a later job took, is stale:
 * an accessor that returns a status answers ANIRA_ERROR_TICKET_STALE,
 * anira_handler_ticket_status answers ANIRA_TICKET_FAILED. A ticket kept across 65535 reuses of
 * its slot names the slot's job again (the generation wraps). The tickets do not outlive the
 * handler's session: a prepare or a destroy ends the jobs with no window in flight (queued, or
 * a Streamed job between two of its windows) ANIRA_TICKET_CANCELLED (ANIRA_ERROR_INVALID_STATE,
 * without their on_end), waits for the ones with a window in flight to end (their on_end on
 * their inference threads) and drops the table, and a ticket of it answers stale from then on
 * (the next prepare's table starts past every generation the dropped one handed out): a host
 * reaps what it wants of its jobs before it prepares the handler again, and one that waits for
 * a wake per job stops waiting for the jobs the prepare ended without one. A removal of a
 * variant (anira_handler_remove_variant) cuts that variant's jobs, the windows of each that no
 * inference thread took (a queued job's every one, a Streamed job's rest): a job with no window
 * in flight ends ANIRA_TICKET_CANCELLED (ANIRA_ERROR_NOT_FOUND, without its on_end; a job's
 * first cause stands, so one the host had cancelled keeps its cancel and one already failed its
 * failure), one with a window in flight behind the last of them (its on_end on its inference
 * thread); the removal waits for those windows alone, one inference each, and leaves every
 * other job queued in its order; the tickets it ended stay open, listed by anira_handler_ended,
 * until the host closes them. The jobs run on the inference threads, from the run list of their
 * class: a REALTIME Async handler's jobs on the threads that serve REALTIME work, by its
 * priority, then by their deadlines (earliest first, a job without one last); a NORMAL one's on
 * the normal threads, in a weighted fair share among the NORMAL handlers by their nice values
 * (nice 0 against nice 5 about three to one of the threads' time; a deadline orders nothing).
 * In both classes a job's deadline judges it: a job that completes past it ends
 * ANIRA_TICKET_LATE, and under the contract's ANIRA_LATE_DROP the job's first chunk boundary
 * past it (the start of one of its windows) cancels it, ANIRA_TICKET_CANCELLED with
 * ANIRA_ERROR_DEADLINE, the windows before it written and a running one finished. A handler's
 * own jobs start in submit order; at most parallel of them run at once
 * (anira_contract_async_set_policy), each on a chunk of the handler's pool of parallel chunks
 * (anira_handler_num_entries) and an instance of the plan's model; and on the threads that
 * serve REALTIME work the Async jobs of every handler run at most those threads minus the
 * parallel inferences of the prepared Hard handlers that use them (the Hard reserve), at least
 * one. A tensor of a job is bound in place, the chunk's descriptor pointing at the host's
 * memory, where the plan binds the slot in place (its slot row ANIRA_EDGE_ZERO_COPY, moved by
 * nobody) and the tensor conforms: host memory, packed (all-zero strides, or the packed
 * strides), its data on the plan's buffer alignment (64 bytes for every built-in engine), not
 * ANIRA_TENSOR_PLANAR; a window of a Streamed tensor is bound in place where it lies inside the
 * job (an output's hop inside the destination, past the head trim, without an output overlap),
 * starts on that boundary, and is one run of the packed memory (every axis ahead of the Time
 * axis of one element: [1, T], an interleaved [T, C]). Every other tensor, and window, is
 * staged, copied into the chunk's own storage (an input ahead of the inference, an output back
 * behind it, by pre_process and post_process: the processor's, or the default bodies) and
 * counted per window and slot (anira_ticket_info.input_copies, output_copies); under the
 * contract's edge cost ANIRA_EDGE_ZERO_COPY a tensor that would be staged, in any window, is
 * refused at submit. When the pipeline's processor fills before_inference, which sees the model
 * inputs and may write them, every input of a job is staged: the host's memory is never handed
 * to it. When it fills pre_process (post_process), it moves every input (output) with a view
 * itself (anira_processor_input_view, _output_view): a Streamed slot, and a Buffer slot of a
 * model without a Streamed tensor; none of them is bound in place, and such a tensor may carry
 * another dtype than its spec's, which the processor converts (anira never converts). A tensor
 * of a job is borrowed: the host keeps its memory valid, and an input unchanged, until the job
 * has ended, and calls its release itself (anira_tensor_release_proc), never anira. The tensors
 * of one job do not overlap (an output over an input reads or writes what the other holds, in
 * no order anira states).
 */

#include <stddef.h>
#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>
#include <anira/abi/tensor.h>
#include <anira/abi/config.h>
#include <anira/abi/context.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief What anira_handler_ticket_info reports of one job: its status, its plan, its progress,
 * its staged copies and its times. Tier 2, struct_size first, filled within the caller's
 * struct_size. The times are anira_now_ms; a time not reached yet, or no deadline, is
 * negative.
 */
typedef struct anira_ticket_info {
    uint32_t struct_size;  /**< sizeof(anira_ticket_info) of the caller's header. */
    uint32_t status;  /**< anira_ticket_status, as anira_handler_ticket_status answers it. */
    /**
     * The dense index of the plan the job runs on: the plan selected at its submit
     * (anira_handler_set_plan, _set_variant, _set_backend), or the one its options' own variant
     * or backend resolved to (anira_ext_job_variant, anira_ext_job_backend).
     */
    uint32_t plan;
    /**
     * The inferences the job makes, its windows: 1 for a job without a Streamed slot, 0 for a
     * continued job that completes no window of its stream.
     */
    uint32_t chunks;
    /**
     * The job's inferences that have completed (a cancelled job's: the windows that ran before
     * the cancel).
     */
    uint32_t chunks_done;
    /**
     * The done prefix: every inference up to this count has completed, so its region of every
     * destination is final (windows run in parallel complete out of order; a skipped or failed
     * window ends the prefix).
     */
    uint32_t chunks_in_order;
    /**
     * The input tensors anira staged for the job's inferences, counted per inference and slot
     * (0 for a job whose every input, in every window, was bound in place or empty), and a
     * continued job's Streamed inputs copied into its stream's ring at submit, one per slot.
     */
    uint32_t input_copies;
    /**
     * The output tensors anira staged, counted the same way: copied back from the chunk's
     * storage into their destination.
     */
    uint32_t output_copies;
    double submit_ms;  /**< When anira_handler_submit took the job. */
    /**
     * When an inference thread started the job's first inference; negative before.
     */
    double start_ms;
    double end_ms;  /**< When anira ended the job; negative while it is pending. */
    /**
     * The job's deadline: the submit's deadline_ms when it is not negative, else the submit
     * time plus the contract's relative deadline (anira_contract_async_set_deadline), else
     * negative (none).
     */
    double deadline_ms;
    /**
     * The index of the job's first window in its stream (D9), modulo 2^32: the windows the
     * stream's continued jobs before it planned, since the stream began
     * (anira_job_options_set_stream), consecutive across them; 0 for a job that starts a stream
     * or is a stretch of its own (a NEW job, a job without a Streamed input anchor). The
     * window's chunk carries the index plus the window's (anira_engine_ctx.sequence).
     */
    uint32_t sequence;
    /**
     * 1 where the job reports a break of its stream (D9): a continued job of the stream with
     * windows ended ANIRA_TICKET_CANCELLED (anira_handler_ticket_cancel, ANIRA_LATE_DROP,
     * anira_handler_remove_variant of its variant) or ANIRA_TICKET_FAILED, so the output of its
     * windows is missing. The stream goes on: the lost job's input is in the stream's ring, so
     * the windows behind it read it as their history (the stream makes what it makes with the
     * lost windows skipped), and the declared state carries on as the windows that ran left it.
     * One job reports each loss, at its first window's run: the first job of the stream behind
     * the lost one whose first window runs after the loss, a job already on the run list or one
     * submitted later; in a stateful session, whose jobs start one at a time in submit order,
     * the stream's next job with windows. Its first window carries
     * ANIRA_ENGINE_CALL_DISCONTINUITY, and its sequence counts the lost windows. In a stateless
     * session, whose windows run in parallel, a later job may report it. Losses close together
     * are reported once, by a job behind the last: two lost jobs of a stream with none reported
     * between (in a row, or two a removal of a variant ended with a job of another variant
     * between, which then reports nothing), a job ahead of the reporter that ends behind its
     * report (its loss is part of the break reported), and of two streams' losses the last one
     * noted alone. A continued job that completes no window loses nothing (its input is the
     * next window's). A loss whose stream ended before a job behind it is not reported: the
     * lost job flushed its tail, or a NEW job came between it and the next continued job (a job
     * that flushes the stream behind a loss is behind it, and reports it). Read while the job
     * is pending, it may still turn 1 at its first window; 0 otherwise.
     */
    uint32_t discontinuity;
} anira_ticket_info;
/**
 * @brief A record with its struct_size set, for anira_handler_ticket_info to fill.
 */
#define ANIRA_TICKET_INFO_INIT ANIRA_INIT(anira_ticket_info, sizeof(anira_ticket_info), ANIRA_TICKET_PENDING, 0u, 0u, 0u, 0u, 0u, 0u, -1.0, -1.0, -1.0, -1.0, 0u, 0u)

/**
 * @brief What anira_handler_job_counts reports of a handler's jobs since its prepare: every
 * submit that took a job, every one refused, the tickets open now and the jobs pending
 * now, and the ended jobs by status. Every job ends once, by one status, the one its
 * ticket reports (and its wake, where it has one: a job a removal, a prepare or a
 * destroy ends with no window in flight has none): while no job is ending, submitted is
 * pending plus done, late, cancelled and failed. A prepare starts every count over (the
 * jobs it ends go with the ticket table it drops). Tier 2, struct_size first, filled
 * within the caller's struct_size.
 */
typedef struct anira_job_counts {
    uint32_t struct_size;  /**< sizeof(anira_job_counts) of the caller's header. */
    uint32_t submitted;  /**< The submits that returned a ticket. */
    /**
     * The submits refused with ANIRA_ERROR_CAPACITY: no free ticket (back-pressure), or,
     * rarely, no free reader slot of the plan table or ring position (anira_handler_submit). A
     * submit refused for anything else counts nowhere (its status is the error,
     * anira_handler_rt_error records it).
     */
    uint32_t refused;
    /**
     * The tickets open now: submitted and not closed, and closed while pending whose job has
     * not ended; at most max_tickets.
     */
    uint32_t open;
    uint32_t pending;  /**< The jobs not ended yet. */
    uint32_t done;  /**< The jobs ended ANIRA_TICKET_DONE. */
    uint32_t late;  /**< The jobs ended ANIRA_TICKET_LATE. */
    uint32_t cancelled;  /**< The jobs ended ANIRA_TICKET_CANCELLED. */
    uint32_t failed;  /**< The jobs ended ANIRA_TICKET_FAILED. */
} anira_job_counts;
/**
 * @brief A record with its struct_size set, for anira_handler_job_counts to fill.
 */
#define ANIRA_JOB_COUNTS_INIT ANIRA_INIT(anira_job_counts, sizeof(anira_job_counts), 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u)

/**
 * @brief The optional wake of a job's end (anira_job_options_set_on_end): called once, behind
 * the job's end, on the inference thread that ended it, one of the group that runs the
 * handler's class (the thread inside anira_inference_thread_execute for a host's
 * thread); a job cancelled before it started, and one whose extension nothing consumes,
 * end on one too, never inside anira_handler_submit. A job a prepare or a destroy of the
 * handler cancels with no window of it in flight (queued, or a Streamed job between two
 * of its windows) is not woken: its ticket goes stale with that call; nor is a job a
 * removal of its variant (anira_handler_remove_variant) cancels with no window of it in
 * flight, whose ticket stays open, ended: the host learns of those ends from the
 * removal's return. A job either call cancels with a window in flight is woken behind
 * the last of them, CANCELLED, before the call returns. The ticket may be closed already
 * (by a thread that read its end first, or by the wake itself), and its slot taken by a
 * later job: the function reads the job through the ticket and the status it is handed,
 * and the host's own state; it touches no memory of the job's. It is real-time code: no
 * allocation, no lock, no wait, of anira the [callback-safe] entries alone
 * (anira_handler_ended and anira_handler_ticket_close among them; anira_handler_ended
 * reads the whole ticket table per ticket it lists). A control entry of the handler from
 * inside it is refused (anira_handler_prepare, anira_handler_add_variant,
 * anira_handler_remove_variant: ANIRA_ERROR_INVALID_STATE; anira_handler_destroy does
 * nothing), and so are the waits (anira_handler_ticket_wait answers ANIRA_TICKET_FAILED,
 * anira_handler_wait_ended ANIRA_ERROR_INVALID_STATE): the thread holds what the
 * handler's next job may need until the wake returns. What it is for is to wake someone:
 * a CLAP plugin's host->request_callback(), a condition the host's own thread waits on.
 * Under clang a function converted to this type must itself be declared
 * ANIRA_NONBLOCKING. Not on WebAssembly.
 * @param handler The handler of the job.
 * @param ticket The job's ticket.
 * @param status The status the job ended with: DONE, LATE, CANCELLED or FAILED.
 * @param user_data The user_data of anira_job_options_set_on_end.
 * @par Thread contract
 * [inference-thread] ANIRA_NONBLOCKING
 */
typedef void (ANIRA_CALL* anira_job_end_fn)(anira_handler* handler,
                                            anira_ticket ticket,
                                            anira_ticket_status status,
                                            void* user_data) ANIRA_NONBLOCKING;

/**
 * @brief The wake of the end of every job submitted with these options (anira_job_end_fn): the
 * pair is copied into the job's record at its submit, so the options may change
 * afterwards. The wake runs behind the job's end, so a host that saw the end by a look
 * or a wait may find it still running: fn and what user_data points to stay valid until
 * the handler's next prepare or its destroy returns, which wait for every running job. A
 * job a prepare or a destroy of the handler cancels with no window of it in flight
 * (queued, or a Streamed job between two of its windows) gets no wake, and its ticket
 * answers ANIRA_ERROR_TICKET_STALE behind that call: a host that waits for a wake per
 * job it submitted stops waiting, once that call returns, for the jobs it has seen no
 * wake of. Nor does a job that anira_handler_remove_variant cancels with no window of it
 * in flight, a job of the removed variant: its ticket stays open, ended
 * ANIRA_TICKET_CANCELLED, so such a host reaps the variant's jobs with
 * anira_handler_ended behind the removal's return; a job of it with a window in flight
 * gets its wake behind the last of them, before the removal returns. Natively only: on
 * WebAssembly no thread of the page may run it (a parked Worker's realm is not the
 * host's), and a host there looks with anira_handler_ended or waits on its own schedule.
 * @param options The options.
 * @param fn The wake, or NULL for none (default).
 * @param user_data Handed to fn as it is; never read by anira.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL options; ANIRA_ERROR_NOT_SUPPORTED
 *         on WebAssembly for a non-NULL fn (NULL clears, and succeeds).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_on_end(anira_job_options* options,
                                                               anira_job_end_fn fn,
                                                               void* user_data) ANIRA_NOEXCEPT;

/**
 * @brief Extension "job_variant", version 1, on a job's options (anira_job_options_set_ext;
 * host "job"): the variant the job runs on, whatever the handler's selection names.
 * anira_handler_submit consumes it itself: the job's plan is the plan of that variant on
 * the engine and provider of the plan selected at the submit (on the backend an
 * anira_ext_job_backend beside it names instead), resolved as anira_handler_set_variant
 * resolves the selection, and the selection does not move. A variant without a plan
 * there (a removed variant, ANIRA_VARIANT_ANY and an index past the inference stage's
 * list included) refuses the submit with ANIRA_ERROR_NOT_FOUND, and no ticket is made.
 * Borrowed and read at every submit, within header.struct_size: a record that ends
 * before variant is ANIRA_ERROR_INVALID_ARGUMENT. A record of another version is a kind
 * nothing consumes (the job fails at its start, anira_job_options_set_ext). JSON
 * (anira_job_options_set_ext_json): {"version": 1, "variant": 1}.
 */
typedef struct anira_ext_job_variant {
    anira_ext_header header;  /**< {sizeof(anira_ext_job_variant), 1, "job_variant"}. */
    /**
     * The variant's index in the inference stage's list (anira_plan_info.variant, what
     * anira_handler_set_variant takes).
     */
    uint32_t variant;
    uint32_t reserved;  /**< 0. */
} anira_ext_job_variant;
/**
 * @brief An anira_ext_job_variant with its header filled, naming variant 0.
 */
#define ANIRA_EXT_JOB_VARIANT_INIT ANIRA_INIT(anira_ext_job_variant, {sizeof(anira_ext_job_variant), 1, "job_variant"}, 0u, 0u)

/**
 * @brief Extension "job_backend", version 1, on a job's options (anira_job_options_set_ext;
 * host "job"): the backend the job runs on, whatever the handler's selection names.
 * anira_handler_submit consumes it itself: the job's plan is the first plan, in
 * dense-index order, of the variant of the plan selected at the submit (of the variant
 * an anira_ext_job_variant beside it names instead) with every property backend names,
 * resolved as anira_handler_set_backend resolves the selection, and the selection does
 * not move. A backend without a plan for that variant refuses the submit with
 * ANIRA_ERROR_NOT_FOUND, and no ticket is made. Borrowed and read at every submit,
 * backend within header.struct_size and its own struct_size as an anira_plan_query's
 * backend is read: a record that ends before backend's engine and provider, or a backend
 * against the pair rule, is ANIRA_ERROR_INVALID_ARGUMENT. A record of another version is
 * a kind nothing consumes (the job fails at its start, anira_job_options_set_ext). JSON
 * (anira_job_options_set_ext_json): {"version": 1, "engine": "onnxruntime", "provider":
 * "cpu"}, the pair as its two keys as a model entry spells them (a built-in engine's
 * word or a custom engine's reverse-URI id; the enum's spelling or a custom provider's
 * name), each one optional: a key left out matches every engine or every provider.
 */
typedef struct anira_ext_job_backend {
    anira_ext_header header;  /**< {sizeof(anira_ext_job_backend), 1, "job_backend"}. */
    /**
     * The engine and the provider, each exact or left open (ANIRA_ENGINE_NONE,
     * ANIRA_PROVIDER_NONE: any), under the pair rule of anira_engine and anira_provider; the
     * ids are borrowed with the record.
     */
    anira_backend_id backend;
} anira_ext_job_backend;
/**
 * @brief An anira_ext_job_backend with its header filled, naming any engine on any provider.
 */
#define ANIRA_EXT_JOB_BACKEND_INIT ANIRA_INIT(anira_ext_job_backend, {sizeof(anira_ext_job_backend), 1, "job_backend"}, {sizeof(anira_backend_id), ANIRA_ENGINE_NONE, ANIRA_PROVIDER_NONE, NULL, NULL})

/**
 * @brief Submits a job and hands out its ticket, from any thread, a host's audio thread
 * included: the tensors are checked against their slots (domain, rank, extents, dtype,
 * flags, the window), a free ticket is claimed, the descriptors are copied into the
 * job's record with its plan, and the job joins the end of its handler's queue on the
 * run list; one inference thread asleep on the run list is woken, whether the job may
 * start now or not (natively one system call while one sleeps, outside
 * RealtimeSanitizer's scope for that call alone; on WebAssembly the parked Workers look
 * at the run list; a job that may not start yet makes it a spurious wake). Nothing is
 * allocated and no lock is taken. A Buffer input whose Time axis the job sets must hold
 * a legal window: its extent within [window_min, the effective maximum], the effective
 * maximum being the smaller of the spec's window_max and the contract's window_max
 * (counted in the anchor's elements; a tensor that follows the anchor by a time ratio in
 * its own elements by that ratio), on the window quantum's grid; a job below window_min
 * or off the grid is refused (ANIRA_PAD_REJECT, the default) or padded with zeros up to
 * the next legal window and its outputs trimmed back (ANIRA_PAD_ZEROS, staged;
 * ANIRA_ERROR_CONFIG over a data-dependent output with a Time axis the job sets, which
 * the engine writes at the padded window and nothing trims back); a job above the
 * effective maximum is refused: a Buffer is one inference, never cut. Every other Buffer
 * tensor follows the anchor by its time ratio, exactly, or, an input without a ratio, is
 * a legal window of its own; the extent a follower's inference runs at (the anchor's run
 * extent by the ratio, a discarded output's too) must be a legal window of the
 * follower's own spec, else the job is refused. A Streamed tensor is the job's whole
 * stretch (see the header): the anchor's (a Streamed input, or a generator's Streamed
 * output) sets the job's extent, every other Streamed tensor runs that extent by its
 * time ratio, rounded up (one element of an analyser's output per hop the job starts), a
 * Streamed input is never empty (a continued job's aside), and the job is cut into
 * windows (anira_ticket_info.chunks); its pad option decides a job whose extent fits the
 * largest legal anchor hop and is no legal hop (refused, or padded), and a job whose
 * stream (its extent and its tail flush) fits one window runs in one shot at the next
 * legal hop at or above it. Without a tail flush a head trim may not pass the job's
 * stream, and a destination's elements past the stream are zeros. A continued job
 * (ANIRA_JOB_STREAM_CONTINUE) of a model whose Streamed anchor is an input continues the
 * handler's stream instead (see the header): its Streamed inputs are copied into the
 * stream's ring here, nonblocking, and anira reads them no more (the host may reuse the
 * buffers when submit returns; the job's other inputs are borrowed as a NEW job's),
 * possibly empty together (a job that adds nothing, a flush); its extent is any up to 2
 * * parallel + 1 of the anchor's largest legal hops plus the host's block maximum
 * (anira_contract_async_set_host_block_max), on every Streamed input's time ratio grid,
 * and needs no legal window or pad; its windows are those its stream completes, possibly
 * none (the job then ends DONE without an inference); its Streamed destinations are
 * capacities: a job whose windows write more than one holds is no refusal, it ends
 * ANIRA_TICKET_FAILED (ANIRA_ERROR_CAPACITY, the needed extent in
 * anira_handler_ticket_error) at its start, without an inference, nothing written, its
 * loss reported by the next job of its stream (anira_ticket_info.discontinuity). One
 * continued submit of a handler runs at a time, and a stream has one order: its
 * continued jobs, and the NEW jobs that end it, come from one thread or from threads the
 * host orders (a NEW job submitted at the same time as a continued one may end the
 * stream before it or behind it). A generator's continued job (a Streamed output anchor)
 * is a stretch of its own that carries the declared state; one of a model with a
 * Streamed output anchor and a Streamed input is refused. A tensor that conforms binds
 * in place where the plan binds the slot in place, every other one is staged (see the
 * header); under an unbounded effective maximum anira stages nothing of the job's size,
 * and a tensor that would be staged, or a job off the grid, is refused. A job's plan is
 * the one selected now (anira_handler_set_plan, _set_variant, _set_backend), or the one
 * its options choose: a variant (anira_ext_job_variant) and a backend
 * (anira_ext_job_backend), each moving its axis of the selected plan as
 * anira_handler_set_variant and _set_backend move the selection, both naming the pair;
 * the selection does not move. A pair without a plan refuses the submit with
 * ANIRA_ERROR_NOT_FOUND, and no ticket is made: the one refusal at submit an extension
 * of the job causes, since no job could run on a plan that does not exist. The plan is
 * read from the plan table through one of eight reader slots for the handler's
 * submitters, each claimed by one compare-and-swap for the call; a submit that finds all
 * eight held answers ANIRA_ERROR_CAPACITY, as rare as eight submits on one handler at
 * one instant. A job whose options carry an extension nothing consumes is no refusal:
 * the submit hands out its ticket, and the job ends ANIRA_TICKET_FAILED at its start,
 * without an inference, on the inference thread that would have run it
 * (ANIRA_ERROR_EXTENSION_UNCONSUMED, anira_handler_ticket_error), its wake there too. A
 * refusal returns at once and leaves no ticket; every one but ANIRA_ERROR_CAPACITY is
 * recorded in anira_handler_rt_error and logged once through the real-time queue, naming
 * the slot, while ANIRA_ERROR_CAPACITY is back-pressure, counted as refused
 * (anira_handler_job_counts) and not recorded.
 * @param handler A handler prepared under an Async contract.
 * @param inputs One tensor per slot of the model config's input list (see the header): a Buffer
 *        input's whole tensor, a Static input's value or the empty tensor, the empty
 *        tensor for a State input. Host memory (ANIRA_DOMAIN_HOST or
 *        ANIRA_DOMAIN_HOST_PINNED), the spec's dtype (nothing converts) and rank, every
 *        extent the spec's but a Time axis the job sets; read by its strides in elements
 *        (all-zero strides being packed row-major), or ANIRA_TENSOR_PLANAR (one pointer
 *        per index of the first axis, the strides of the other axes applied inside
 *        each). The descriptors are copied; the memory is borrowed until the job has
 *        ended, and so is a planar tensor's array of plane pointers
 *        (anira_tensor_init_host_planar).
 * @param num_inputs The length of inputs: the number of tensors of the model config's input
 *        list, State tensors included.
 * @param outputs One tensor per slot of the output list: a Buffer output's destination, its
 *        Time extent the job's anchor extent by the output's time ratio (1:1 without
 *        one), a data-dependent axis (ANIRA_DATA_DEPENDENT) at the capacity the host
 *        gives it; a Static output's destination; or the empty tensor, which discards
 *        the output (not for a data-dependent output, whose destination is its
 *        capacity). Never ANIRA_TENSOR_READ_ONLY. The descriptors are copied; the
 *        memory is borrowed and written until the job has ended.
 * @param num_outputs The length of outputs: the number of tensors of the model config's output
 *        list, State tensors included.
 * @param options The job's options, or NULL for the defaults (ANIRA_PAD_REJECT, the selected
 *        plan); read during the call. Their job_variant and job_backend extensions
 *        (anira_ext_job_variant, anira_ext_job_backend) choose the job's plan. Any
 *        other extension on them, which nothing consumes, fails the job, never the
 *        submit: the ticket is handed out, and the job ends ANIRA_TICKET_FAILED at its
 *        start (anira_job_options_set_ext).
 * @param deadline_ms The job's absolute deadline in anira_now_ms; negative for the contract's
 *        relative deadline from now (anira_contract_async_set_deadline), or none
 *        without one. It orders the job among its handler's priority's jobs
 *        (earliest first) under REALTIME, and nothing under NORMAL (a handler's
 *        jobs start in submit order, the handlers by their fair share); one past
 *        the clock's range (about 292 years) is none; not finite is refused. Under
 *        both classes it judges the job: a job that completes past it ends
 *        ANIRA_TICKET_LATE, and under the contract's ANIRA_LATE_DROP the job's
 *        first chunk boundary past it cancels the job (ANIRA_TICKET_CANCELLED,
 *        ANIRA_ERROR_DEADLINE; anira_contract_async_set_policy), as does admission
 *        where the job's plan has a figure and the job's projected end lies past
 *        it.
 * @param job_user_data The host's pointer for the job, read back by
 *        anira_handler_ticket_user_data; never dereferenced.
 * @param out Receives the ticket; ANIRA_TICKET_INVALID on every failure.
 * @return ANIRA_OK and the ticket; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler, NULL out, a
 *         NULL array with a length above 0, a length other than the list's, a deadline_ms that
 *         is not finite, a non-empty tensor of a State slot, an empty Buffer or Streamed input
 *         (a continued job's Streamed inputs may be empty together, never one alone), an empty
 *         destination of a generator's anchor, head trims (anira_job_options_set_head_trim) not
 *         one per output on a job with a Streamed tensor, NULL memory, a negative extent, a
 *         planar tensor whose plane count is not its shape[0], a negative stride, or a stride
 *         of 0 on an axis longer than 1 unless every stride is 0 (in both, a planar tensor's
 *         strides[0] is ignored), extents or strides that address past int64 or whose largest
 *         offset in bytes passes the platform's pointer-difference range (ptrdiff_t: 2 GiB on
 *         32-bit targets), a byte_offset that, added to the largest offset in bytes, passes
 *         that range, memory or a plane that does not start on a multiple of the element size,
 *         or ANIRA_TENSOR_READ_ONLY on an output, or a job_variant record that ends before its
 *         variant, a job_backend record that ends before the backend's engine and provider or a
 *         backend against the pair rule; ANIRA_ERROR_NOT_PREPARED before a successful prepare;
 *         ANIRA_ERROR_WRONG_CONTRACT on a handler prepared under a Hard contract;
 *         ANIRA_ERROR_NOT_SUPPORTED for a domain other than host memory, an acquire token of
 *         any kind but ANIRA_SYNC_NONE, a flag bit this library does not know, or a continued
 *         job of a model whose Streamed anchor is an output and which has a Streamed input;
 *         ANIRA_ERROR_CONFIG for a dtype or a rank other than the spec's (a slot whose view the
 *         processor moves may carry any dtype this library knows), an extent other than the
 *         spec's or its window's (the message names the slot, the extent and the window), a
 *         follower whose run extent is no legal window of its own, a Streamed tensor whose Time
 *         extent is not the anchor's by its time ratio, a planar Streamed tensor whose planes
 *         are its Time axis, a job whose extent fits the largest legal anchor hop and is no
 *         legal hop under ANIRA_PAD_REJECT, a stream with its tail flush that is no legal hop
 *         under an unbounded effective window, a head trim past the job's stream (the tail
 *         flush off), a stream within a window of int64, a job of more windows than 2^32 - 1, a
 *         tensor that would be staged, in any window, under the edge cost ANIRA_EDGE_ZERO_COPY
 *         or under an unbounded effective window (the message names window_max), an empty or a
 *         strided destination of a data-dependent output, ANIRA_PAD_ZEROS padding a job over a
 *         data-dependent output with a Time axis the job sets, a continued job under an
 *         unbounded effective window (no ring), under the edge cost ANIRA_EDGE_ZERO_COPY (its
 *         inputs are copied), longer than 2 * parallel + 1 of the anchor's largest hops plus
 *         the host's block maximum, off a Streamed input's time ratio grid, with a Streamed
 *         input of another dtype than its spec's, or with a head trim or a tail flush that runs
 *         its stream past int64 (or past 2^32 - 1 windows); ANIRA_ERROR_CONCURRENT_CALL for a
 *         continued job while another continued submit of the handler runs;
 *         ANIRA_ERROR_NOT_FOUND when the variant or the backend the options choose has no plan
 *         with the other axis (a removed variant, ANIRA_VARIANT_ANY and an index past the list
 *         included); ANIRA_ERROR_CAPACITY when every ticket is open (back-pressure, counted as
 *         refused), when a continued job's Streamed inputs do not fit its stream's ring behind
 *         what the jobs ahead still read (back-pressure, counted as refused: submit again once
 *         one ended), when the reader slots of the plan table are all held by other submits at
 *         once, or when the session's ring has no free position because an inference thread was
 *         preempted between the two steps of a pop (rare; each counted as refused: submit
 *         again).
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_submit(anira_handler* handler,
                                                       const anira_tensor* inputs,
                                                       uint32_t num_inputs,
                                                       const anira_tensor* outputs,
                                                       uint32_t num_outputs,
                                                       const anira_job_options* options,
                                                       double deadline_ms,
                                                       void* job_user_data,
                                                       anira_ticket* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The status of a ticket's job: ANIRA_TICKET_PENDING until anira ends it, then its final
 * status (DONE, LATE, CANCELLED, FAILED), which stays until the host closes the ticket.
 * One atomic load, no allocation, no lock.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @return The status; ANIRA_TICKET_FAILED for a NULL or unprepared handler, a Hard handler,
 *         ANIRA_TICKET_INVALID, and a stale ticket (closed, its slot taken by a later job).
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_ticket_status ANIRA_CALL anira_handler_ticket_status(const anira_handler* handler,
                                                                     anira_ticket ticket) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Waits for one job to end and answers its status, as anira_handler_ticket_status does.
 * Natively the wait is the one of ANIRA_WAIT_BLOCKING: a short spin, then a sleep on a
 * semaphore of the waiting thread's own, which every end of the handler's jobs posts
 * while the thread sleeps (up to 64 threads sleep on one handler at once; one beyond
 * them polls). On WebAssembly it polls, as the driver thread's wait does, and a page's
 * main thread must not wait. Any number of threads may wait at once, for one ticket or
 * for several. Refused from inside a chunk of the handler (an on_end wake, an engine's
 * call, a processor's hook, which hold what the job may wait for); never from another
 * callback of anira, from a thread that pumps the inference
 * (anira_inference_thread_execute), which would wait for itself, nor beside a prepare or
 * destroy of the handler, which are control entries. It neither closes nor cancels.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param timeout_ms How long to wait for the job's end, counted from the start of the call: 0
 *        or more milliseconds (0 looks once; a value at or above 1e12 is without
 *        limit), or ANIRA_WAIT_FOREVER, without limit. Any other negative value and
 *        NaN answer ANIRA_TICKET_FAILED.
 * @return The job's final status once it has ended; ANIRA_TICKET_PENDING at the timeout;
 *         ANIRA_TICKET_FAILED for a NULL or unprepared handler, a Hard handler,
 *         ANIRA_TICKET_INVALID, a stale ticket (closed, its slot taken by a later job), a
 *         timeout the parameter refuses, and a call from inside a chunk of the handler.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.6
 */
ANIRA_API anira_ticket_status ANIRA_CALL anira_handler_ticket_wait(const anira_handler* handler,
                                                                   anira_ticket ticket,
                                                                   double timeout_ms) ANIRA_NOEXCEPT;

/**
 * @brief What anira_ticket_info reports of a ticket's job, at any point of its life: the
 * status, the plan, the progress, the staged copies and the times. No allocation, no
 * lock.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param out The record to fill, its struct_size set (ANIRA_TICKET_INFO_INIT); filled within
 *        that size.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a struct_size
 *         below the record's head (its first four fields); ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID and a
 *         stale ticket (nothing written).
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_info(const anira_handler* handler,
                                                            anira_ticket ticket,
                                                            anira_ticket_info* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Why a ticket's job ended CANCELLED or FAILED. CANCELLED: ANIRA_OK with "cancelled" for
 * the host's anira_handler_ticket_cancel; ANIRA_ERROR_DEADLINE for a job ANIRA_LATE_DROP
 * cancelled at a chunk boundary past its deadline, the message naming how far past the
 * deadline the boundary came, the deadline (anira_now_ms) and the windows that ran of
 * the job's, or at admission, the message naming its windows, parallel, the rounds of
 * the plan's figure they take, the figure, how far past the deadline its projected end
 * lies and the deadline; ANIRA_ERROR_NOT_FOUND for a job whose variant
 * anira_handler_remove_variant removed before all its windows ran (the message names the
 * job's plan; only its done prefix, anira_ticket_info.chunks_in_order, is final: a
 * window taken but not begun at the cut is skipped too; a job the host cancelled before
 * keeps ANIRA_OK, "cancelled", and a job past its deadline that a boundary had cut keeps
 * ANIRA_ERROR_DEADLINE); a job a prepare or a destroy of the handler cancelled goes with
 * the handler's ticket table in this pre-release: its ticket answers
 * ANIRA_ERROR_TICKET_STALE. FAILED: the status of what failed with a message naming it:
 * an engine's status (ANIRA_ERROR_ENGINE and the like, naming the plan), a processor's
 * inference hook's, ANIRA_ERROR_CAPACITY for a data-dependent output the model made past
 * its destination's capacity (the message names the slot, the axis, the capacity and the
 * extent it needs), ANIRA_ERROR_EXTENSION_UNCONSUMED for an extension of the job's
 * options that nothing consumes. The message is composed on the call, into the caller's
 * record: no allocation, no lock.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param out Receives why the job ended CANCELLED or FAILED: the status and the message;
 *        ANIRA_OK and an empty message for a job that is pending or ended DONE or LATE. The
 *        record is the result, not a failure of this call.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out;
 *         ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
 *         ANIRA_TICKET_INVALID and a stale ticket (out untouched).
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_error(const anira_handler* handler,
                                                             anira_ticket ticket,
                                                             anira_error* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The host's pointer of a ticket's job, as anira_handler_submit took it.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param out Receives the job_user_data the submit took.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out;
 *         ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
 *         ANIRA_TICKET_INVALID and a stale ticket.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_user_data(const anira_handler* handler,
                                                                 anira_ticket ticket,
                                                                 void** out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Whether anira reads a job's input no more, before the job ends: a staged input once
 * anira copied it into the chunk's storage, one bound in place once the job's inference
 * returned, an empty one at once, a continued job's Streamed input at once (copied into
 * its stream's ring at submit), every input of an ended job. A host that reuses an
 * input's buffer early asks here.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param slot The input slot: the tensor's position in the model config's input list.
 * @param out Receives the token that says when the input's memory is free for its owner:
 *        ANIRA_SYNC_NONE for host memory (free now); written on ANIRA_OK alone.
 * @return ANIRA_OK and the token once anira reads the input no more; ANIRA_PENDING before;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a slot out of range;
 *         ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
 *         ANIRA_TICKET_INVALID and a stale ticket.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_input_released(const anira_handler* handler,
                                                                      anira_ticket ticket,
                                                                      uint32_t slot,
                                                                      anira_sync_token* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Whether a job's output is written: once the job's inference wrote it into its
 * destination (a staged output once anira copied it back). An output of a job that ended
 * CANCELLED or FAILED is never ready; its destination holds whatever anira wrote before
 * the job ended.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param slot The output slot: the tensor's position in the model config's output list.
 * @param out Receives the token that says when the output's bytes are visible to their
 *        consumer: ANIRA_SYNC_NONE for host memory (visible now); written on ANIRA_OK
 *        alone.
 * @return ANIRA_OK and the token once the output is written; ANIRA_PENDING before, and for an
 *         output of a job that ended without writing it; ANIRA_ERROR_INVALID_ARGUMENT for a
 *         NULL handler or out, or a slot out of range; ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID and a
 *         stale ticket.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_output_ready(const anira_handler* handler,
                                                                    anira_ticket ticket,
                                                                    uint32_t slot,
                                                                    anira_sync_token* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief How much a job's output holds, once it is written: what a data-dependent output's
 * destination got (the capacity is the destination's extent on that axis; a model that
 * makes more fails the job with ANIRA_ERROR_CAPACITY, nothing truncated), what the
 * windows of a continued job wrote of a Streamed destination (its capacity likewise,
 * from its front; possibly 0), the Time extent of every other output.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @param slot The output slot: the tensor's position in the model config's output list.
 * @param extent Receives the produced extent: on a data-dependent output (ANIRA_DATA_DEPENDENT)
 *        the extent the model made along that axis, written into the front of the
 *        destination on that axis at the destination's own strides (pitched: element [i,
 *        j] of what the model made is the destination's element [i, j], the rest of the
 *        destination untouched); on any other output the extent of its Time axis, or of
 *        its first axis without one.
 * @return ANIRA_OK and the extent once the output is written; ANIRA_PENDING before, and for an
 *         output the job's end left unwritten; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler
 *         or extent, or a slot out of range; ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for ANIRA_TICKET_INVALID and a
 *         stale ticket.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_output_extent(const anira_handler* handler,
                                                                     anira_ticket ticket,
                                                                     uint32_t slot,
                                                                     size_t* extent) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Stops a job at its next chunk boundary: a job that has not started ends
 * ANIRA_TICKET_CANCELLED (its error ANIRA_OK, "cancelled") when an inference thread
 * reaches it, without an inference; a running inference finishes, and a job whose every
 * inference completed ends ANIRA_TICKET_DONE all the same (ANIRA_TICKET_LATE past its
 * deadline), its outputs written; an ended ticket is untouched. Never waits, and never
 * closes the ticket: the host closes it once it has ended.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @return ANIRA_OK (also for an ended ticket); ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler;
 *         ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_TICKET_STALE for
 *         ANIRA_TICKET_INVALID and a stale ticket.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_cancel(anira_handler* handler,
                                                              anira_ticket ticket) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The host is done with a ticket: from the call on the value names no job for the
 * caller, and the next close of it answers ANIRA_ERROR_TICKET_STALE. Closing never
 * cancels. An ended ticket's slot is free for the next submit at once. A pending ticket
 * whose job still borrows host memory (a non-empty tensor) is not closed: cancel it,
 * then close it once it has ended (a wrapper of a language with references, anira.hpp's,
 * detaches on top of that); a pending job without any tensor of the host's is detached,
 * and its slot frees when the job ends.
 * @param handler A handler prepared under an Async contract.
 * @param ticket A ticket anira_handler_submit handed out.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler; ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_INVALID_STATE for a pending ticket whose job
 *         borrows host memory (nothing changed); ANIRA_ERROR_TICKET_STALE for
 *         ANIRA_TICKET_INVALID, a stale ticket and one closed before.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ticket_close(anira_handler* handler,
                                                             anira_ticket ticket) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief The open tickets whose jobs have ended, earliest end first, with the count protocol of
 * anira_handler_get_latencies. A ticket is listed from its job's end until the host
 * closes it (anira_handler_ticket_close): there is no flag of having been reported, so
 * any thread may call this, and two threads calling it at once see the same tickets; a
 * reap loop progresses by closing what it read. A ticket closed while its job was
 * pending is not listed (its slot frees at the job's end). The tickets are read one at a
 * time while jobs end and close: one that ends or is closed during the call may or may
 * not be listed, and a listed one may be closed by another thread before the caller
 * reads it (its accessors then answer ANIRA_ERROR_TICKET_STALE). No allocation, no lock:
 * the call reads every slot of the table once per ticket it lists.
 * @param handler A handler prepared under an Async contract.
 * @param out Receives the tickets, earliest end first; or NULL to ask for the count.
 * @param count In: the capacity of out; out: the number of open tickets that have ended.
 * @return ANIRA_OK; ANIRA_INCOMPLETE when out is too short (count holds the number of ended
 *         open tickets, the earliest capacity ones are written); ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL handler or count; ANIRA_ERROR_NOT_PREPARED; ANIRA_ERROR_WRONG_CONTRACT.
 * @par Thread contract
 * [thread-safe] [callback-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_ended(const anira_handler* handler,
                                                      anira_ticket* out,
                                                      uint32_t* count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief Waits until an open ticket of the handler has ended: level-triggered, it returns at
 * once while such a ticket is open (listed by anira_handler_ended), so no end is lost to
 * a waiter that looked late, and a loop of wait_ended, ended and
 * anira_handler_ticket_close progresses by closing. An ANIRA_OK may find the list empty
 * (another thread closed the ticket first, or a close is in flight): the loop waits
 * again. Natively the wait is the one of ANIRA_WAIT_BLOCKING: a short spin, then a sleep
 * on a semaphore of the waiting thread's own, which every end of the handler's jobs
 * posts while the thread sleeps (up to 64 threads sleep on one handler at once; one
 * beyond them polls); on WebAssembly it polls, and a page's main thread must not wait.
 * Any number of threads may wait at once; one end wakes them all. A reaper that must
 * stop while no job is pending waits with a finite timeout and looks at its own stop
 * between two waits: only an end or the timeout ends a wait. Refused from inside a chunk
 * of the handler (an on_end wake, an engine's call, a processor's hook); never from
 * another callback of anira, from a thread that pumps the inference
 * (anira_inference_thread_execute), or beside a prepare or destroy of the handler.
 * @param handler A handler prepared under an Async contract.
 * @param timeout_ms How long to wait for an end, counted from the start of the call: 0 or more
 *        milliseconds (0 looks once; a value at or above 1e12 is without limit), or
 *        ANIRA_WAIT_FOREVER, without limit. Any other negative value and NaN are
 *        ANIRA_ERROR_INVALID_ARGUMENT.
 * @return ANIRA_OK while an ended ticket is open (at once, or when a job ends within the
 *         timeout); ANIRA_TIMEOUT at the timeout; ANIRA_ERROR_INVALID_ARGUMENT for a NULL
 *         handler or a timeout the parameter refuses; ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_INVALID_STATE from inside a chunk of the
 *         handler.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_wait_ended(const anira_handler* handler,
                                                           double timeout_ms) ANIRA_NOEXCEPT;

/**
 * @brief The handler's job counts since its prepare (anira_job_counts): each field one relaxed
 * load, so fields read while jobs end may disagree with each other by those jobs.
 * @param handler A handler prepared under an Async contract.
 * @param out The record to fill, its struct_size set (ANIRA_JOB_COUNTS_INIT); filled within
 *        that size.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, or a struct_size
 *         below the record's head (struct_size and submitted); ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT.
 * @par Thread contract
 * [thread-safe] ANIRA_NONBLOCKING
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_job_counts(const anira_handler* handler,
                                                           anira_job_counts* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING;

/**
 * @brief A tensor of anira's for one input slot, one that every plan of the handler binds in
 * place where it binds the slot in place: a job that carries it stages nothing of it
 * (unless the processor fills before_inference, which stages every input). The handler
 * keeps it until anira_handler_free_tensor, the next prepare or the handler's destroy,
 * which free what is left (anira never calls a tensor's release: the descriptor's is
 * empty). Only this handler's jobs carry it: its prepare and its destroy free it without
 * waiting for another handler's jobs, which anira_handler_submit does not check (the web
 * package's submit refuses another handler's tensor).
 * @param handler A handler prepared under an Async contract.
 * @param slot The input slot: a Buffer, a Static or a Streamed tensor.
 * @param domain Where the memory lives: ANIRA_DOMAIN_HOST in this pre-release.
 * @param ndim The rank of shape; 0 with a NULL shape.
 * @param shape The extents, or NULL for the spec's own; a slot whose Time axis the job sets
 *        needs one (its Time extent at most the slot's effective maximum, unbounded
 *        taking any; a Streamed slot's any length, its job cut into windows).
 * @param out Receives the tensor: host memory of anira's, zeroed, packed, on the boundary the
 *        handler's chunks start on (the largest buffer alignment of its plans at the
 *        prepare; a plan anira_handler_add_variant adds needs none coarser), the spec's
 *        dtype, the shape; its release, manager_ctx and acquire empty.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or out, a slot out of
 *         range, a NULL shape with ndim above 0; ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT; ANIRA_ERROR_NOT_SUPPORTED for a domain other than
 *         ANIRA_DOMAIN_HOST; ANIRA_ERROR_CONFIG for a State slot, a rank or an extent the slot
 *         does not take (the message names it), a NULL shape for a slot whose Time axis the job
 *         sets; ANIRA_ERROR_OUT_OF_MEMORY.
 * @par Thread contract
 * [main-thread & prepared]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_allocate_input(anira_handler* handler,
                                                               uint32_t slot,
                                                               anira_domain domain,
                                                               uint32_t ndim,
                                                               const int64_t* shape,
                                                               anira_tensor* out,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief anira_handler_allocate_input for an output slot: a destination every plan of the
 * handler writes in place where it binds the slot in place.
 * @param handler A handler prepared under an Async contract.
 * @param slot The output slot: a Buffer, a Static or a Streamed tensor.
 * @param domain As in anira_handler_allocate_input.
 * @param ndim As in anira_handler_allocate_input.
 * @param shape As in anira_handler_allocate_input; a data-dependent output
 *        (ANIRA_DATA_DEPENDENT) needs one, its extent on that axis the capacity.
 * @param out As in anira_handler_allocate_input.
 * @param err Nullable.
 * @return As anira_handler_allocate_input, and ANIRA_ERROR_CONFIG for a NULL shape of a
 *         data-dependent output.
 * @par Thread contract
 * [main-thread & prepared]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_allocate_output(anira_handler* handler,
                                                                uint32_t slot,
                                                                anira_domain domain,
                                                                uint32_t ndim,
                                                                const int64_t* shape,
                                                                anira_tensor* out,
                                                                anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Gives back a tensor anira_handler_allocate_input or _output made. The host frees it
 * only once every job that carries it has ended: anira does not check.
 * @param handler The handler whose anira_handler_allocate_input or _output made the tensor.
 * @param tensor The tensor; zeroed (an empty descriptor) on ANIRA_OK.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL handler or tensor, or a tensor the
 *         handler did not allocate (or freed before); ANIRA_ERROR_NOT_PREPARED;
 *         ANIRA_ERROR_WRONG_CONTRACT.
 * @par Thread contract
 * [main-thread & prepared]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_handler_free_tensor(anira_handler* handler,
                                                            anira_tensor* tensor) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_TICKET_H */
