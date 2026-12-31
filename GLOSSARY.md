# anira

anira runs neural network inference inside real-time audio hosts. These are the words for the threads
that take part in a handler's stream, for where its inferences run and for what its latency allows them.

## Threads

**Driver thread**:
The thread that drives a handler's stream: it calls the handler's real-time entries, block after block,
and is usually the host's audio thread.
_Avoid_: driving thread, process thread, audio thread (the host's word for the thread that usually is it)

**Inference thread**:
A thread of one of anira's two thread groups, or a host thread lent to them, that takes inferences off
the driver threads and runs them.
_Avoid_: worker thread, pool thread, background thread

**Thread group**:
The inference threads of one class of work, with their count, idle wait and OS class: the **realtime
threads** run REALTIME work (every Hard handler's) at the real-time OS class, the **normal threads**
NORMAL work (the Async contract's background jobs) at the normal one. A group set to SHARED has no
threads of its own: its work runs on the other group's threads.
_Avoid_: realtime pool, background pool

**Thread policy**:
A thread group's OS priority: a portable level (BACKGROUND to REALTIME) and the Linux and Apple
fields that refine it, which every thread of the group applies at its start. The realtime threads'
level stays above the normal threads'.
_Avoid_: scheduling class (the class of work is REALTIME or NORMAL)

**Scheduling class**:
A handler's class of work and its value, set on its contract: REALTIME with a priority from 1 to 99
(every Hard handler; AUTO resolves to 80) or NORMAL with a nice value (an Async contract's). It picks
the thread group and the run list, orders the handler there, and never reaches the kernel: the
threads' OS priority is their group's thread policy.
_Avoid_: thread priority, OS priority (the thread policy's)

**Fair share**:
The NORMAL run list's order: each NORMAL Async handler gets the normal threads' time in proportion to
its weight, the kernel's weight of its nice value (nice 0 1024, nice 5 335, about a third). Its
session's **virtual time** is the run time its jobs took over that weight; the session furthest
behind in virtual time goes next. The list's **floor** is the least virtual time of the sessions
with work, never lowered: a session back from idle starts there, level with the others.
_Avoid_: round robin, CFS (the kernel's), quota

**Semaphore rule**:
Which semaphore a chunk's unit is posted on, so that a thread that holds a unit finds work it may
run: REALTIME work's on the REALTIME list's, where every thread that serves REALTIME work sleeps;
NORMAL work's on the NORMAL list's while a thread serves NORMAL work alone, else, beside a thread of
both classes, on the REALTIME list's, whose every thread then takes NORMAL work behind REALTIME work,
within the Hard reserve.
_Avoid_: wake rule, routing table

**Hard reserve**:
The threads that serve REALTIME work which the prepared Hard handlers' parallel inferences keep from
Async work: Async jobs there hold at most those threads minus the Hard handlers' parallel inferences,
and one when that leaves none.
_Avoid_: reservation, quota, Hard pool

## Execution

**Worker execution**:
A handler's inferences run on the inference threads: the driver thread hands each one off and collects
its result once it is done, in that call or a later one.
_Avoid_: worker mode, asynchronous execution

**Inline execution**:
A handler's inferences run on the driver thread, inside the call that completes their input, so their
results are ready when it returns.
_Avoid_: inline mode, synchronous execution, caller-runs

**Hybrid execution**:
Inline execution in which a call that completes several inferences shares them between the driver
thread and the inference threads, its results arriving in that call or in a later one.
_Avoid_: hybrid mode, parallel inline

**Offered chunk**:
A chunk of a hybrid call that the driver thread offers to the inference threads: an inference thread
takes it only if it can start at once, and the driver thread runs every offered chunk no inference
thread took. The offer is what an inference thread finds on the session's ring of the run list: it
names one offered chunk, and the call takes back every offer nobody claimed before it returns.
_Avoid_: ticket (the Async contract's handle of a submitted job), shared chunk

**Run list**:
The core's list of the sessions of one scheduling class whose inferences run on the inference
threads, each with a ring of the chunks it handed them. On the REALTIME list (every Hard handler's,
the REALTIME Async handlers') an inference thread takes the chunk of the highest priority first,
then the one due first, then the sessions in turn; on the NORMAL list the session the fair share
names. A chunk whose block was already missed, of a stateless session under worker execution whose
outputs all stream and whose processor fills no phase after pre_process, is passed over: zeros,
unrun.
_Avoid_: job queue, inference queue, dispatch gate

**Actor**:
A session on the run list: its ring of the chunks it handed the inference threads, which its
driver thread alone pushes (an Async session's: every thread that submits a job), and its hold
while its chunks run one at a time (`scheduler::Actor`).
_Avoid_: queue, producer

## Jobs

**Job**:
One piece of work a host hands an Async handler with `anira_handler_submit`: its input tensors and
the destinations of its outputs, which travel with it. A job without a Streamed tensor is one
inference over its Buffer, Static and State tensors; a job with one is a whole stretch of the stream, cut
into windows. anira binds a tensor (a window of it) in place or stages it.
_Avoid_: request, task, offline chunk

**Window (of a job)**:
One inference of a job with a Streamed tensor: the anchor's hop at its stream position, each
Streamed tensor's hop plus its overlap by its time ratio, at the largest legal hop under the
effective maximum (the last window at the next legal one at or above what is left). The windows of
a job are one reference on its session's ring, each one pick of the run list (`JobTable::claim_windows`).
The ABI counts them under an older name: `anira_ticket_info`'s `chunks`, `chunks_done` and
`chunks_in_order` count a job's windows; inside anira they are windows (`JobRecord::m_window_count`).
_Avoid_: chunk (a window runs on one chunk of the pool), block, frame

**View**:
The part of a job's tensor that one window moves, a descriptor of the host's memory: what the window
reads of an input, what it writes of an output's destination. The engine binds it in place where it
conforms; a processor reads it in `pre_process` and `post_process` (`anira_processor_input_view`).
_Avoid_: slice, region

**Continued stream**:
The handler's stream that its continued jobs (`ANIRA_JOB_STREAM_CONTINUE`) of a Streamed input anchor
feed: their Streamed inputs are copied at submit into the stream's ring (one per Streamed input
slot, `JobStream`), so the history carries across the boundary and windows span jobs. It starts at
its first continued job and ends at a tail flush or a NEW job.
_Avoid_: push stream, session stream

**Chunk**:
The work of one inference, the unit an inference thread takes off the run list and runs: a Hard
stream's window of samples, or a job's window (a job without a Streamed tensor has one), on one of
the session's pool of chunk structs (its storage, its descriptors and its completion word).
_Avoid_: block (the host's unit of a stream), job (a host's unit of Async work), task

**Ticket**:
The handle of a submitted job: its slot in the handler's ticket table and the slot's generation.
The host reads the job's status and progress through it, cancels it, and closes it once the job has
ended; a closed ticket is stale. In C++ a `Ticket` object, whose destructor closes it.
_Avoid_: job id, handle, future

**Ended**:
A job's state once anira is done with it: its status is final (DONE, LATE, CANCELLED or FAILED), its
outputs are written and anira no longer touches the host's memory. anira ends a job; the host learns
of it by a look (`ticket_status`, `ended`), a wait (`ticket_wait`, `wait_ended`) or the native wake
(`on_end`); a web page through the end pump, which settles the Ticket's `done` (the Promise of the
final status, D20's name). An ended ticket stays listed by `ended` until it is closed.
_Avoid_: completed, finished, delivered, done (a status, not the state)

**Closed**:
A ticket's state once the host is done with it: its slot is free for the next submit and its value
is stale. The host closes a ticket; closing never cancels. A pending ticket whose job borrows host
memory is not closed in C (cancel it, then close it once it ended); the C++ `Ticket` detaches such a
job to its handler, which closes it once it ended. A prepare or a destroy of the handler ends every
job and drops the ticket table: its tickets are stale without a close.
_Avoid_: released (a tensor's release is another call), reaped, freed

**End word**:
A handler's 32-bit word in the module's shared memory (WebAssembly, `anira_em_handler_end_word`)
that every end of one of the handler's jobs increments and notifies. It says that an end happened,
never which: the end pump waits on it, then looks with `ended`.
_Avoid_: end counter, signal, flag

**End pump**:
The web package's reader of a handler's end word: while any Ticket of the package's submits is open
it keeps one `Atomics.waitAsync` armed, and at each wake lists the ended tickets, reads each job's
record, closes its ticket and settles its `done`. Natively the host's own look, wait or `on_end`
takes its place.
_Avoid_: reaper, poller

## Latency

**Deadline**:
When a Hard chunk is due: the start of the first call that pops one of its samples, plus that call's
wait share under its driver ratio, for the earliest any host of its contract's grid of blocks may
need it. A job's deadline is the submit's, or the contract's counted from the submit. Within one
priority the run list takes the chunk or the job due first (a NORMAL handler's jobs in submit
order, the handlers by their fair share). In both classes it judges a job: LATE when the job ends
past it, and under `ANIRA_LATE_DROP` cancelled at its first chunk boundary past it (the start of
one of its windows) or at admission.
_Avoid_: due time, expiry

**Admission**:
Under `ANIRA_LATE_DROP`, the look when a thread is about to start a job's first window: a job whose
plan has a figure is cancelled there when its **projected end**, now + figure × ⌈windows /
parallel⌉, lies past its deadline, no window run. A plan without a figure (a dynamic one, or a
contract without a deadline) is cancelled at chunk boundaries only.
_Avoid_: admission control at dispatch, pre-emptive drop

**Figure**:
What a plan's warm-up measured for one inference (one window of an Async job): the maximum of the
last four times, reported as the plan row's `measured_ms`. An Async contract with a deadline
measures every fixed-shape plan (its jobs run their windows at one set of extents); a dynamic plan
(its jobs set their extents, or an output is data-dependent) has none.
_Avoid_: estimate (D34's line or curve through the figures), cost

**Pickup margin**:
The time a handler's latency allows, once per call, from handing an inference to an idle inference
thread to that thread starting it; inline execution has none.
_Avoid_: pickup latency, pickup delay, wake-up margin, an idle inference thread's pickup
