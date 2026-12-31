.. _usage-jobs:

Jobs
====

A handler prepared under an **Async** contract (:ref:`usage-async`) takes jobs instead of a stream of
host blocks. A **job** is one ``submit``: one tensor per slot of each of the model config's lists,
the inputs and the destinations of the outputs, which travel with the job. anira runs it on the
inference threads and ends it; the host collects it by its **ticket** and closes the ticket once it
is done with the job. A job of a model without a Streamed tensor is one inference over its Buffer,
Static and State tensors; a job of a model with a Streamed tensor is a whole stretch of the
stream, cut into windows (:ref:`usage-async-windows`), or a part of the handler's stream
that a continued job feeds (:ref:`usage-async-continued`).

The C entries are ``anira/abi/ticket.h``'s (``anira_handler_submit`` and the ``anira_handler_ticket_*``
accessors); in C++ they are members of ``anira::InferenceHandler`` and ``anira::Ticket``, with the
same names, returns and defaults.

.. code-block:: cpp

    #include <anira/anira.hpp>

    anira::Context context(anira::ContextConfig{});
    anira::Pipeline pipeline;
    pipeline.add_inference(anira::ModelConfig::from_file("encoder.json"));
    anira::InferenceHandler handler(context, pipeline);
    handler.prepare(anira::Async{});              // no deadline: NORMAL work, on the normal threads

    std::vector<float> tokens(600);               // the job's input, a Buffer [1, T]
    std::vector<float> embedding(600 * 256);      // its output's destination
    const std::array<int64_t, 2> in_shape{1, 600};
    const std::array<int64_t, 3> out_shape{1, 600, 256};
    const std::array<anira::Tensor, 1> inputs{
        anira::Tensor::from_host(tokens.data(), ANIRA_DTYPE_F32, in_shape)};
    const std::array<anira::Tensor, 1> outputs{
        anira::Tensor::from_host(embedding.data(), ANIRA_DTYPE_F32, out_shape)};

    anira::Ticket ticket;
    const anira_status status = handler.submit(inputs, outputs, ticket);
    if (status == ANIRA_ERROR_CAPACITY) { /* every ticket is open: close one, submit again */ }
    const anira_ticket_status ended = ticket.wait();      // DONE, LATE, CANCELLED or FAILED
    // ... read embedding; the Ticket's destructor closes the ticket

What a job's tensors are
------------------------

Each slot's spec decides what its tensor is (:ref:`usage-tensor-specs`). The tensors are host memory
(``ANIRA_DOMAIN_HOST`` or ``ANIRA_DOMAIN_HOST_PINNED``) in the spec's dtype (nothing converts) and
rank, every extent the spec's but a Time axis the job sets.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Role
     - The job's tensor
   * - Buffer input
     - The whole tensor of the inference: a token sequence, an image, a clip. On a Time axis the job
       sets (``ANIRA_DYNAMIC``) its extent is a **legal window**: within ``[window_min, the
       effective maximum]`` and on the window quantum's grid (:ref:`usage-windows`). The effective
       maximum is the smaller of the spec's ``window_max`` and the contract's ``window_max``.
       Below the minimum or off the grid, the job option ``pad`` decides: ``ANIRA_PAD_REJECT`` (the
       default) refuses the submit, ``ANIRA_PAD_ZEROS`` pads with zeros up to the next legal window
       and trims the outputs back. Above the maximum the submit is refused: a Buffer is one
       inference, never cut.
   * - Buffer output
     - The destination, its Time extent the anchor's run extent by the output's time ratio (1:1
       without one); or the empty tensor (a rank of 1 or more with an extent of 0), which discards
       the output. A data-dependent axis (``ANIRA_DATA_DEPENDENT``) is the capacity the host gives:
       the model's result lands at the destination's front, ``output_extent`` says how much, and a
       result past the capacity ends the job ``FAILED`` with ``ANIRA_ERROR_CAPACITY``.
   * - Follower
     - A Buffer tensor that follows the anchor by a time ratio has the anchor's extent by that
       ratio, exactly; the extent its inference runs at must be a legal window of its own spec.
   * - Streamed
     - The whole stretch of the stream: an input never empty, an output its destination or the
       empty tensor, each the anchor's extent by its time ratio, rounded up. anira cuts the job
       into windows at the effective maximum, each a view of the job's memory, bound in place or
       staged; the job options ``head_trim``, ``tail_flush`` and ``pad`` decide its ends
       (:ref:`usage-async-windows`).
   * - Static input
     - The job's value, or the empty tensor, which takes the value the handler stores
       (``set_static_input``).
   * - Static output
     - The destination of the job's value, or the empty tensor.
   * - Streamed input
     - The job's whole stretch of the stream, never empty; the anchor's (or a generator's
       destination) sets the job's extent, and the job is cut into windows
       (:ref:`usage-async-windows`).
   * - Streamed output
     - The destination of the output's stream, the anchor's extent by the output's time ratio,
       rounded up; or the empty tensor.
   * - State
     - The empty tensor: the declared state is the handler's (:ref:`usage-job-stream`).
   * - Streamed
     - The job's stretch of the stream (:ref:`usage-async-windows`): every Streamed input is the
       stretch, every Streamed output its destination or the empty tensor, each the anchor's extent
       by its time ratio. A continued job's Streamed inputs are copied at submit and its Streamed
       destinations are capacities (:ref:`usage-async-continued`).

Four limits meet in one job:

- **The model's:** the spec's window (``window_min``, ``window_max``, the window quantum), what one
  inference accepts.
- **The engine's:** a flexible window needs an engine with per-call lengths
  (``ANIRA_ENGINE_FLAG_DYNAMIC_TIME``); prepare refuses one without them.
- **The host's:** the contract's ``window_max``, what the host can hold in memory per inference.
  Under an unbounded effective maximum anira stages nothing of a job's size (a tensor that would be
  staged is refused).
- **The handler's:** ``max_tickets`` open tickets at once (a submit beyond them answers
  ``ANIRA_ERROR_CAPACITY``, back-pressure) and ``parallel`` inferences at once
  (:ref:`usage-async`).

A tensor is **bound in place** (the chunk's descriptor points at the host's memory) where the plan
binds the slot in place and the tensor conforms: host memory, packed, its data on the plan's buffer
alignment (64 bytes for every built-in engine), not planar. Any other is **staged**: copied into the
chunk's own storage (an input ahead of the inference, an output back behind it) and counted
(``anira_ticket_info.input_copies``, ``output_copies``); under the contract's edge cost
``ANIRA_EDGE_ZERO_COPY`` it is refused at submit. ``allocate_input`` and ``allocate_output`` hand
out tensors of anira's that always conform; the handler keeps them until ``free_tensor``, the next
prepare or the destroy.

.. code-block:: cpp

    const std::array<int64_t, 2> shape{1, 600};
    anira::Tensor in = handler.allocate_input(0, ANIRA_DOMAIN_HOST, shape);   // zeroed, aligned
    // ... fill in.data_f32(), submit as above, read the output once the job ended
    handler.free_tensor(in);

End and close
-------------

anira **ends** a job: its status is final (``ANIRA_TICKET_DONE``, ``LATE``, ``CANCELLED`` or
``FAILED``; ``ticket.error()`` says why a job was cancelled or failed), its outputs are written and
anira no longer touches the host's memory. The host **closes** the ticket: its slot is free for the
next submit and its value is stale (every accessor answers ``ANIRA_ERROR_TICKET_STALE``). Closing
never cancels; ``ticket.cancel()`` stops a job at its next chunk boundary.

The host learns of an end in one of three ways:

- **Look:** ``ticket.status()`` for one job; ``handler.ended(out, count)`` for the open tickets
  whose jobs have ended, earliest end first. A ticket stays listed until it is closed, so any thread
  may look and two threads see the same tickets. Both are nonblocking, callable from a real-time
  thread.
- **Wait:** ``ticket.wait(timeout_ms)`` for one job, ``handler.wait_ended(timeout_ms)`` for any.
  ``wait_ended`` is level-triggered: it returns ``ANIRA_OK`` at once while an ended ticket is open,
  so a reap loop of ``wait_ended`` and ``for_each_ended`` progresses by closing what it visited.
  ``for_each_ended(fn)`` calls ``fn(ticket)`` for each ended open ticket and closes it behind the
  call unless ``fn`` moved it out. The timeout is the ``_wait`` twins' (0 or more milliseconds, or
  ``ANIRA_WAIT_FOREVER``). Never from a callback of anira, from a thread that pumps
  ``InferenceThread::execute``, or beside a prepare or the destroy.
- **Wake** (natively): ``JobOptions::on_end`` is called once per job, behind its end, on the
  inference thread that ended it. It is real-time code (declare it ``ANIRA_NONBLOCKING``): it may
  look and close, but a control entry of the handler and the waits are refused from inside it. What
  it is for is to wake a thread of the host's. ``on_end`` and its user data stay valid until the
  handler's next prepare or its destroy returns. On WebAssembly there is none
  (``ANIRA_ERROR_NOT_SUPPORTED``). A job that a prepare, a destroy or a removal of its variant
  cancels with no window in flight (queued, or a Streamed job between two of its windows) gets none
  (:ref:`usage-job-variants`).

A ``Ticket`` closes in its destructor, and never cancels or waits there. Closing a ticket whose
job is still pending **detaches** the job: it runs on, and the handler closes its ticket once it
ended (at its next ``submit``, ``wait_ended`` or ``for_each_ended``). The memory of a detached job's
borrowed tensors stays the host's to keep valid until the job ends.

A tensor that carries a ``release`` (a DLPack tensor, ``Tensor::from_dlpack``) is the job's from its
submit on: the handler calls the release once, behind the job's end and the close of its ticket,
so such a tensor goes into one submit, and the host calls its release on none of them
(:ref:`usage-tensors`). A tensor without one is borrowed, as every host tensor of a Hard call is.
A Ticket of a dropped table, or of a destroyed handler, answers ``ANIRA_ERROR_TICKET_STALE`` and
holds nothing; a Ticket that ``submit`` handed out closes its job once (the handler's record of it
carries a serial of the submit), so an old Ticket never closes a later job that took its slot.

**Prepare and destroy.** A prepare of the handler, and its destroy, end every job outstanding: one
with no window in flight (queued, or a Streamed job between two of its windows)
``ANIRA_TICKET_CANCELLED`` (``ANIRA_ERROR_INVALID_STATE``) **without a wake**, one with a window
in flight waited for (``CANCELLED`` too, its wake before the call returns). The ticket table goes
with them: every ``Ticket`` of it answers stale from then on, and the handler calls the releases
of the jobs' tensors. Reap what you want before you prepare again, and stop waiting for the wakes
of the jobs you have seen none of: the others get none.

**Counting the jobs.** ``job_counts()`` (``anira_handler_job_counts``) answers what the
handler's jobs did since its prepare: ``submitted``, the submits that handed out a ticket;
``refused``, those refused with ``ANIRA_ERROR_CAPACITY`` (any other refusal counts nowhere: it
is the call's error, and ``rt_error`` records it); ``open``, the tickets not closed yet, a
detached one until its job ends; ``pending``, the jobs not ended yet; and the ends by status,
``done``, ``late``, ``cancelled`` and ``failed``. Every job ends once, by the status its ticket
reports (and its wake, where it has one), so while no job is ending ``submitted`` is ``pending``
plus the four ends. Each field is one relaxed load: read while jobs end, two fields may disagree
by those jobs. A prepare starts every count over: the jobs it ends go with the ticket table it
drops.

**An extension nothing consumes** on a job's options (``JobOptionsHandle::ext``; every kind but the
job's own variant and backend, :ref:`usage-job-plan`) fails the job, never the submit: ``submit``
answers ``ANIRA_OK`` with the ticket, and the job ends ``ANIRA_TICKET_FAILED`` at its start, without
an inference, on the inference thread that would have run it (``ticket.error()``:
``ANIRA_ERROR_EXTENSION_UNCONSUMED``), its wake there too.

**In C** the same calls are ``anira_handler_ticket_status``, ``anira_handler_ended(handler, out,
&count)`` (the count protocol of the list getters: ``out`` NULL asks for the count, a short ``out``
answers ``ANIRA_INCOMPLETE`` with the count), ``anira_handler_ticket_wait``,
``anira_handler_wait_ended``, ``anira_job_options_set_on_end`` and ``anira_handler_ticket_close``.
There a pending ticket whose job borrows host memory is not closed (``ANIRA_ERROR_INVALID_STATE``:
cancel it, then close it once it ended); the C++ ``Ticket`` detaches such a job instead, and anira
itself never calls a tensor's release. An ``ANIRA_OK`` of ``anira_handler_wait_ended`` may find the
list empty when another thread closed first: the loop waits again. A reaper that must stop while no
job is pending waits with a finite timeout and looks at its own stop between two waits. Natively a
wait spins briefly, then sleeps on a semaphore of its own, which every end of the handler's jobs
posts while it sleeps (up to 64 threads sleep on one handler at once, more poll); on WebAssembly it
polls, and a page's main thread must not wait. Both waits are refused inside a chunk of the
handler (an ``on_end`` wake, an engine's call, a processor's hook).

.. _usage-job-deadlines:

Deadlines
---------

A job's **deadline** is ``submit``'s ``deadline_ms`` (absolute, in ``anira_now_ms``), else the
submit time plus the contract's relative ``deadline`` (:ref:`usage-async`), else none. It does two
things:

- **It orders the job** within its handler's ``REALTIME`` priority: of the work of one priority the
  job (or Hard chunk) due first starts first, a job without a deadline last (:doc:`../scheduling`).
  A handler's own jobs still start in submit order. Under ``NORMAL`` it orders nothing: the
  handlers share the normal threads by their nice values.
- **It judges the job** under both classes, by the contract's late policy (``on_late``). Under
  ``ANIRA_LATE_FINISH``, the default, every window runs and the job's end decides: ``DONE`` within
  the deadline, ``LATE`` past it, its outputs written either way. Under ``ANIRA_LATE_DROP`` the
  job's first **chunk boundary** past the deadline cancels it. A boundary is the start of one of
  its windows, its first included: a job still queued when its deadline passes ends without an
  inference, and a job of several windows keeps the windows that ran before the boundary (the done
  prefix, ``chunks_in_order``), a running one finishing. It ends ``CANCELLED``, and
  ``ticket.error()`` answers ``ANIRA_ERROR_DEADLINE`` with how far past the deadline the boundary
  came and how many of its windows ran. A job whose last window ends past the deadline has no
  boundary left: it completes, ``LATE``.
- **Under ANIRA_LATE_DROP it also decides admission**, where the job's plan has a figure (the
  warm-up's, below). When a thread is about to start the job's first window, the job is cancelled
  if its **projected end**, *now + figure × ⌈windows / parallel⌉*, lies past its deadline: the
  figure is one window's inference, and a job of *n* windows runs them ``parallel`` at a time. It
  ends ``CANCELLED`` without running a window, and ``ticket.error()`` answers
  ``ANIRA_ERROR_DEADLINE`` with the numbers: its windows, ``parallel``, the rounds of the figure
  they take, the figure, how far past the deadline its projected end lies, and the deadline. A plan
  without a figure is cancelled at boundaries only, and so is a continued job that completes no
  window (:ref:`usage-async-continued`): it runs no inference.

``job_counts()`` counts the ends (``done``, ``late``, ``cancelled``), and the wake (``on_end``) runs
with the status on the inference thread that ended the job.

.. code-block:: cpp

    handler.prepare(anira::Async{.deadline = std::chrono::milliseconds{40},   // from each submit
                                 .on_late = ANIRA_LATE_DROP});
    anira::Ticket frame;
    handler.submit(inputs, outputs, frame);                   // due 40 ms from now
    // a frame later: DONE; LATE (its last window ended past 40 ms); or CANCELLED, a boundary
    // past 40 ms or admission (frame.error(err) fills err.status == ANIRA_ERROR_DEADLINE)

.. _usage-job-warm-up:

The warm-up under a contract deadline
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A contract with a ``deadline`` warms its handler up at ``prepare``, as a Hard ``MEASURED`` budget
does. Each **fixed-shape** plan, one whose jobs all run their windows at one set of extents (no
Time axis the job sets runs more than one window, no output is data-dependent), runs ordinary
inferences over zeros on the thread group that runs the handler's class (the realtime threads
unless the contract sets ``NORMAL``), under ``ANIRA_WARMUP_UNTIL_STABLE``; a plan whose model an
earlier prepare measured takes that figure instead (``ANIRA_WARMUP_OUTCOME_REUSED``). The pass times
the inference alone, as Hard's does: the processor's two inference hooks and the engine, no
``pre_process`` or ``post_process``. Its plan row reports what came out:

- ``measured_ms`` (and ``budget_ms``): the **figure**, one window's inference;
- ``rt_factor``: the figure over the contract's relative deadline, 1.0 a window as long as the
  deadline;
- ``rt_verdict``: the thresholds of ``anira_rt_verdict`` over ``rt_factor`` itself (a job runs one
  window at least, whatever ``parallel``), and ``rt_parallel`` the handler's ``parallel``.

The prepare never fails for slowness: a deadline one window cannot meet prepares, its rows say
``ANIRA_RT_NOT_REALTIME``, and the log says so at Warning. A **dynamic** plan, whose jobs set their
extents, gets no figure: its rows stay ``ANIRA_RT_UNMEASURED`` (a Warning says why), and its
jobs are cancelled at chunk boundaries only, never at admission. Without a contract deadline
nothing is measured. The pass needs a thread inside its loop that takes the handler's class of
work (``ANIRA_ERROR_INVALID_STATE`` at once without one), and on WebAssembly ``await
context.ready()`` first, as every measuring prepare does; it waits as long as an inference
takes, with no time limit. On the web ``ready()`` awaits the Workers of the group that runs
REALTIME work: a NORMAL handler's pass on normal Workers of their own finds them outside their
loops at its first prepare, and fails, and no promise awaits those Workers yet. On the web, give a
handler with a contract deadline the REALTIME class, or create its context with the normal threads
``ANIRA_THREADS_SHARED``. A thread that dies inside an inference of the pass (an engine's trap on
the web) leaves the prepare waiting for it: the pass has no time limit.

``add_variant`` on a handler prepared with a contract deadline measures the new plans the same
way, by a pass of its own before it returns (:ref:`usage-job-variants`): their rows get the
figure and the verdict, and admission reads the figure for the jobs that choose the new variant.
Its session is the call's own, so the playing stream's declared state does not move. It runs no
processor's inference hook: the figure takes on what the hooks took at the prepare (the row's
``hook_source`` ``ANIRA_HOOK_SOURCE_ESTIMATED``, as a Hard add's), unless a prepare measured that
model with the same processor's hooks (``ANIRA_HOOK_SOURCE_REUSED``). Its inferences, one at a
time, go ahead of the playing jobs queued for the class's threads, behind the inference each of
those threads runs: under ``REALTIME`` ahead of the jobs not due yet (each inference is due at
once), under ``NORMAL`` ahead of the handler's jobs (the fair share never charges the pass).

.. code-block:: cpp

    handler.prepare(anira::Async{.deadline = std::chrono::milliseconds{40},
                                 .on_late = ANIRA_LATE_DROP});
    const anira_plan_info row = handler.plan_report().plans().front();
    // row.measured_ms: one window's figure; row.rt_factor: that over 40 ms;
    // row.rt_verdict: ANIRA_RT_NOT_REALTIME where one window takes 40 ms or more

.. _usage-job-stream:

A stateful model's stream
-------------------------

A stateful model's jobs run one at a time in submit order. ``JobOptions::stream`` says where each
one's declared state starts: ``ANIRA_JOB_STREAM_NEW``, the default, from zeros (the engine's own
state and the processor's ``reset`` start over too); ``ANIRA_JOB_STREAM_CONTINUE`` with the state
the handler's stream's previous job left. The choice is taken when a job starts, so a job cancelled
before it ran leaves the stream as it was, and the first job of a prepare continues nothing.
Without declared state the option changes nothing. A ``CONTINUE`` job of a model whose Streamed
anchor is an input carries the Streamed history too, so its windows span jobs
(:ref:`usage-async-continued`).

.. code-block:: cpp

    const anira::JobOptionsHandle first(anira::JobOptions{});                      // NEW
    const anira::JobOptionsHandle next(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE});
    handler.submit(part_one_in, part_one_out, one, &first);
    handler.submit(part_two_in, part_two_out, two, &next);   // reads what part one left

.. _usage-async-windows:

Streamed jobs: windows
----------------------

A job of a model with a Streamed tensor is a complete stretch of its stream: zero history before
its first element, zeros past its last. Every Streamed input is the stretch (never empty), every
Streamed output its destination or the empty tensor, each the anchor's extent by its time ratio,
rounded up (an analyser's output of one element per hop holds one per hop the job starts, the last
over the stream's tail and the zeros past it); a generator's anchor is its Streamed output, whose
destination sets the job's extent, and an analyser's Static output holds its last window's value. A
Buffer tensor beside a Streamed anchor is anira's, as a Static one: fed whole to every window, an
output taken from the last. anira cuts the stretch into windows:

- Every window but the last advances the anchor by the **largest legal hop** whose window (the hop
  plus the anchor's overlap) fits the effective maximum: the spec's window on its quantum's grid,
  capped by the contract's ``window_max``. The last window takes the next legal hop at or above what
  is left, the stream's zeros behind it. A fixed window cuts every job at its hop.
- A job whose stream fits one such window runs **in one shot**, at the next legal hop at or above
  it. The job option ``pad`` decides on the job's extent: one that is no legal hop is refused under
  ``ANIRA_PAD_REJECT`` (the default) and padded with zeros under ``ANIRA_PAD_ZEROS``. The tail
  flush's zeros never make a job of a legal extent illegal.
- **Head trim** (``anira_job_options_set_head_trim``): a Streamed output's destination holds its
  stream from the trim on; -1 drops the output's own latency (its spec's), so the output is aligned
  with the input. **Tail flush** (``anira_job_options_set_tail_flush``, on by default for a
  ``NEW`` job) runs the stream past the job's end until every trimmed destination is complete;
  without it a trimmed
  destination's tail is zeros, and a trim past the job's stream is refused. No trim and no flush
  give the raw stream, which a Hard handler of the same model delivers after its buffering latency.
- The windows of a job run in order: up to ``parallel`` at once for a stateless model, one at a time
  for a stateful one. ``anira_ticket_info`` counts them (``chunks``), those that ran
  (``chunks_done``) and the done prefix (``chunks_in_order``: the destination is final up to it). A
  cancel stops a job at its next window, and so does a window's start past the job's deadline under
  ``ANIRA_LATE_DROP`` (:ref:`usage-job-deadlines`); the windows before it are written.

Each window is a **view** of the job's memory: in place where the plan binds the slot in place, the
tensor is packed, the window lies inside the job (an output's hop inside its destination, past the
trim, without an output overlap) and starts on the plan's boundary, and the window is one run of the
memory (``[1, T]``, an interleaved ``[T, C]``); otherwise staged, and counted per window. The first
window of an input with an overlap is staged (its history is zeros), and so is every window of a
planar or a channel-major ``[C, T]`` tensor. Under an unbounded ``window_max`` every job is one window
bound in place (pass-through: no overlap, no latency, no flush, no padding, no trim), and under the
edge cost ``ANIRA_EDGE_ZERO_COPY`` a job with a window that would be staged is refused at submit (and
a model whose every job would stage one at prepare: an input with an overlap). A processor's
``pre_process`` and ``post_process`` run under an Async contract too, on the inference thread, and
read the views (:ref:`usage-processing-async`).

.. _usage-async-continued:

Continued streams
-----------------

A ``CONTINUE`` job of a model whose Streamed anchor is an input continues the handler's stream
instead of being a stretch of its own: the stream's Streamed history (the overlap, and the elements
no window has used yet) carries across the boundary, so windows span jobs. An analyser on a host's
audio thread submits each callback's block so, and reads its results as the windows complete
(below); ``examples/async-stream/`` feeds a file so (:ref:`examples-async`).

.. list-table:: A Streamed job, ``NEW`` and ``CONTINUE``
   :header-rows: 1
   :widths: 20 40 40

   * - ``JobOptions::stream``
     - ``ANIRA_JOB_STREAM_NEW`` (the default)
     - ``ANIRA_JOB_STREAM_CONTINUE``
   * - Its stretch
     - A stream of its own: zero history before its first element
     - The next part of the handler's stream, behind the history the jobs before it left
   * - Its Streamed inputs
     - Borrowed until the job ends, bound in place where they conform
     - Copied into the stream's ring at ``submit``: the buffer is the host's again when ``submit``
       returns
   * - Its windows
     - Every window of its stretch, the last over its tail and the zeros past it
     - The windows the stream completes with its elements, possibly none; the rest is carried
   * - Head trim, tail flush
     - Its own; the flush on by default
     - The trim at the stream's first job alone; the flush where the job asks for it (the
       stream's last job)
   * - Its Streamed destinations
     - Each the stretch's extent by its time ratio
     - Capacities: the windows' outputs at their front, ``output_extent`` says how many
   * - The declared state
     - Starts from zeros
     - Carries on from the stream's previous job
   * - The stream
     - Ends it: the next continued job starts one
     - Goes on; a lost job's break is reported by the job behind it (below)

- **The copy at submit.** Each Streamed input slot has a ring, allocated at prepare from the
  effective maximum window, the overlap, ``parallel`` and the host's block maximum: ``2 *
  parallel + 2`` of the anchor's largest hops, the block maximum and the overlap, and one window
  more behind them, by the slot's time ratio, times its frame (its other extents) and its element
  size. A handler of a bounded window with a Streamed input anchor allocates it whether it
  continues a stream or not. A continued job's Streamed inputs are copied into it at ``submit``,
  nonblocking and real-time safe: the host may reuse its buffer when ``submit`` returns
  (``anira_handler_ticket_input_released`` answers at once). A job's other inputs are borrowed as
  a ``NEW`` job's are, and a ``NEW`` job never touches the ring: it binds in place.
- **The windows.** The stream accumulates until the anchor's smallest legal hop, then runs windows
  of the largest legal hop while it holds one and one of the largest legal hop the rest holds,
  retaining the overlap; the rest is carried to the next job. A job may complete no window: it
  ends ``ANIRA_TICKET_DONE`` with no chunk (``anira_ticket_info.chunks`` 0) and an output extent
  of 0.
- **The ends.** The head trim applies at the stream's first job alone. A continued job flushes
  the tail only where its options ask (``anira_job_options_set_tail_flush``; unset, it does not):
  the stream's last job, possibly an empty one (its Streamed inputs empty), runs the rest and the
  flush as a ``NEW`` job runs its stretch, and ends the stream. A ``NEW`` job ends it too (it ran
  its stretch to its end): the next continued job starts a stream with zero history, while its
  declared state carries on from the job before it. Continued jobs of any sizes, the last
  flushing, make exactly what one ``NEW`` job over their concatenation makes: under a fixed window
  always, and under a flexible one for a model whose output does not depend on where its windows
  are cut (a continued stream runs a window as soon as it holds a legal hop, where one ``NEW`` job
  runs the largest).
- **The outputs.** A continued job's Streamed destination is a capacity: the outputs of the
  windows it completes go to its front, ``anira_handler_ticket_output_extent`` reads how many
  (at most the job's extent plus a hop, and the flush). A job whose windows would write more than
  a destination holds ends ``ANIRA_TICKET_FAILED`` with ``ANIRA_ERROR_CAPACITY`` (the needed
  extent in its error), nothing written; its loss is a break of the stream (below).
- **Refused at submit,** no ticket: ``ANIRA_ERROR_CAPACITY`` while the ring holds what the jobs
  ahead still read (back-pressure: submit again once a job ended); ``ANIRA_ERROR_CONFIG`` under an
  unbounded effective window (there is no ring), under the edge cost ``ANIRA_EDGE_ZERO_COPY``, for
  a job longer than ``2 * parallel + 1`` of the anchor's largest hops and the host's block
  maximum (below), for an extent off a
  Streamed input's time ratio, for a Streamed input of another dtype than its spec's (the ring's),
  and for a head trim or a tail flush that runs the stream past int64 (or past 2^32 - 1 windows);
  ``ANIRA_ERROR_CONCURRENT_CALL`` for a continued submit while another of the handler's runs.
- **One thread feeds a stream.** A stream has one order: submit its continued jobs, and the
  ``NEW`` jobs that end it, from one thread, or order the threads yourself. A ``NEW`` job submitted
  at the same time as a continued one may end the stream before it or behind it.
- **A generator** (a model whose Streamed anchor is an output) has nothing to carry: its continued
  job is a stretch of its own that carries the declared state, its tail flush unset by default as
  every continued job's. A continued job of a model whose Streamed anchor is an output and which
  has a Streamed input is ``ANIRA_ERROR_NOT_SUPPORTED`` in this pre-release (submit it ``NEW``).

**The host's block maximum.** Without one, a continued job holds up to ``2 * parallel + 1`` of
the anchor's largest hops: 3 for a stateful model, so an analyser at a hop of 256 takes blocks of
up to 768 elements. A host whose blocks are longer declares the longest, in anchor elements
(``anira::Async::host_block_max``; C ``anira_contract_async_set_host_block_max``;
``"host_block_max"`` in a contract file's ``"async"``), and the ring holds it beside the hops.
Prepare refuses one where the handler has no ring (no Streamed input anchor, an unbounded
effective window, the edge cost ``ANIRA_EDGE_ZERO_COPY``, under which no continued job runs) and
one at which the ring passes the address space.

.. code-block:: cpp

    // An analyser at a hop of 256, fed the audio callback's 1024 frames as continued jobs.
    handler.prepare(anira::Async{.host_block_max = 1024});

**Where a stream broke.** ``anira_ticket_info.sequence`` is the index of a continued job's first
window in its stream, consecutive across its jobs (0 for a job that starts a stream). A continued
job with windows that ends ``CANCELLED`` (``ticket.cancel()``, ``ANIRA_LATE_DROP``, a removal of its
variant: :ref:`usage-job-variants`) or ``FAILED`` loses their output, and the stream goes on: the job's input is in the ring, so the windows behind
it read it as their history, and the stream makes what it makes with the lost windows skipped.
The declared state carries on as the windows that ran left it. One job reports each loss, with
``discontinuity`` 1 on its ticket and the break's bit on its first window's call, at that window:
the job of the stream behind the lost one, on the run list already (the analyser's case with jobs
in flight) or submitted later; in a stateful session, whose jobs start one at a time in submit
order, the stream's next job with windows. In a stateless session, whose windows run in parallel,
a later job may report it. Losses close together are reported once, by a job behind the last (two
lost jobs in a row, say, or a job ahead of the reporter that ends behind its report: its loss is
part of the break reported). Its ``sequence`` counts the lost windows, so the gap says how many are
missing. A job that completes no window loses nothing (its input is the next window's). A loss
whose stream ended before a job behind it is not reported: the lost job flushed its tail, or a
``NEW`` job came between it and the next continued job (a job that flushes behind a loss reports
it, as any job behind it does). Engines and processors see the
same inside each chunk: ``anira_engine_ctx.sequence`` and the ``ANIRA_ENGINE_CALL_DISCONTINUITY``
bit of its flags (``anira::EngineContext::continuity()``), and ``anira_processor_continuity``
(``anira::ProcessorContext::continuity()``), for a stateful engine or processor that starts its own
state over at a break; under a Hard contract too, where hops dropped under overload, and a chunk
that found no room on the run list or in its call's batch or whose ``pre_process`` failed, are the
break.

**An analyser on the audio thread.** The host's audio callback submits each block as a continued
job through the C entry, which is nonblocking (its one system call is the wake of an inference
thread that sleeps) and copies the block into the ring, so the callback reuses its buffer at once.
The callback is the stream's one feeder: a ``NEW`` job from another thread would end the stream.
Each job's results land in a destination the host keeps until the job ended: a pool of them, one
per ticket that may be open (``Async::max_tickets``), made before the stream starts, the pool's
``give_back`` a release and its ``take`` an acquire. A destination holds what a block's windows
complete: one result per hop of the longest block and of the rest the stream carries; a flushing
job's one more, and the hops of the stream's head trim. One other thread (a UI timer, or the main
thread, not both) collects what ended with ``ended()``, nonblocking too, reads each job's results
at its ``sequence`` (one per window, for an output of one element per hop) and closes the ticket,
which frees its destination for a later block.

A submit refused with ``ANIRA_ERROR_CAPACITY`` (the jobs ahead still read the ring, or every
ticket is open) leaves the block out of the stream, and no job reports it. Keep it and submit it
joined to the next callback's block while the two fit ``host_block_max`` (always within the
longest continued job, ``2 * parallel + 1`` of the anchor's largest hops and ``host_block_max``; a
job past that is ``ANIRA_ERROR_CONFIG``), else drop the older: a dropped block is a gap in the
input that the host alone knows of, and the windows' ``sequence`` counts past it as if it had not
been, so every window behind a dropped block of N samples lies N samples later in the host's time
than its ``sequence`` says.

.. code-block:: cpp

    // prepare, on the main thread: an analyser at a hop of 512, the callback's blocks up to 2048
    handler.prepare(anira::Async{.host_block_max = 2048});
    const anira::JobOptionsHandle along(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE});

    // the audio callback: the block in, a free destination out, never a wait
    Destination* slot = pool.take();                  // a lock-free pool of the host's
    anira_status status = ANIRA_ERROR_CAPACITY;
    if (slot != nullptr) {
        const anira::Tensor in = anira::Tensor::from_host(block, ANIRA_DTYPE_F32, block_shape);
        const anira::Tensor out =
            anira::Tensor::from_host(slot->results.data(), ANIRA_DTYPE_F32, results_shape);
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        status = anira_handler_submit(handler.native(), &in, 1, &out, 1, along.native(), -1.0,
                                      slot, &ticket);  // the job's user data: its destination
        if (status != ANIRA_OK) { pool.give_back(slot); }
    }
    if (status != ANIRA_OK) { /* the block is not in the stream: join it to the next, or drop it */ }

    // the one reaper, on another thread: what ended, earliest end first
    std::array<anira_ticket, 32> ended{};
    uint32_t count = 0;
    handler.ended(ended, count);                      // ANIRA_INCOMPLETE: the rest next time
    for (uint32_t i = 0; i < std::min<uint32_t>(count, ended.size()); ++i) {
        anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
        void* user_data = nullptr;
        size_t made = 0;
        if (anira_handler_ticket_info(handler.native(), ended[i], &info) != ANIRA_OK ||
            anira_handler_ticket_user_data(handler.native(), ended[i], &user_data) != ANIRA_OK) {
            continue;                                 // stale: not this reaper's ticket
        }
        auto* done = static_cast<Destination*>(user_data);
        if (info.status == ANIRA_TICKET_DONE &&
            anira_handler_ticket_output_extent(handler.native(), ended[i], 0, &made) == ANIRA_OK) {
            if (info.discontinuity != 0U) { /* windows are missing ahead of window info.sequence */ }
            show(done->results.data(), made, info.sequence);   // windows sequence, sequence + 1, ...
        }   // a CANCELLED or FAILED job: its windows' results are the stream's break
        anira_handler_ticket_close(handler.native(), ended[i]);
        pool.give_back(done);
    }

.. _usage-job-plan:

A job's own variant or backend
------------------------------

A job runs on the plan selected at its submit (``set_plan``, ``set_variant``, ``set_backend``,
:ref:`usage-variant-switch`), unless its options choose their own. Two extension kinds do, and the
submit consumes them itself: ``anira::ext::JobVariant`` (``"job_variant"``,
``anira_ext_job_variant``) and ``anira::ext::JobBackend`` (``"job_backend"``,
``anira_ext_job_backend``; its ``backend`` is the ``PlanQuery::Backend`` that ``set_backend``
takes). They resolve as the selection entries do, by the same resolver: a variant on the selected
plan's backend, a backend (an engine and a provider, each exact or left open) for the selected
plan's variant, or the pair both name. The selection does not move, and ``ticket.info()`` names the
job's plan (``anira_ticket_info.plan``).

.. code-block:: cpp

    anira::JobOptionsHandle on_npu;
    on_npu.ext(anira::ext::JobVariant{.variant = 1})                    // this job on variant 1,
          .ext(anira::ext::JobBackend{.backend = {.provider = ANIRA_PROVIDER_COREML}});  // on Core ML
    anira::Ticket ticket;
    const anira_status status = handler.submit(inputs, outputs, ticket, &on_npu);
    if (status == ANIRA_ERROR_NOT_FOUND) { /* variant 1 has no plan on Core ML: no ticket */ }

A pair without a plan refuses the submit with ``ANIRA_ERROR_NOT_FOUND`` and makes no ticket
(recorded in ``rt_error()``, logged once): the one refusal at submit an extension of a job causes,
since no job could run on a plan that does not exist. ``JobOptionsHandle::ext`` keeps a copy of the
value and the C record over it, the backend's ids included.

**In C** the records are borrowed and read at every submit, so one record whose value the host
changes between two submits serves both; a record of the two kinds that cannot be read (one that
ends before its field, a backend against the pair rule) is ``ANIRA_ERROR_INVALID_ARGUMENT``. The JSON
forms (``anira_job_options_set_ext_json``) are ``{"variant": 1}`` and ``{"engine": "onnxruntime",
"provider": "cpu"}`` (each key of a backend optional), and a kind set in one form replaces the
other.

.. code-block:: c

    anira_ext_job_variant variant = ANIRA_EXT_JOB_VARIANT_INIT;
    variant.variant = 1;                                  /* this job on variant 1 */
    anira_job_options_set_ext(options, &variant.header);  /* borrowed: keep it while submitting */
    status = anira_handler_submit(handler, &in, 1, &out, 1, options, -1.0, NULL, &ticket);
    /* ANIRA_ERROR_NOT_FOUND: variant 1 has no plan on the selected backend; no ticket */

Concurrent submitters of one handler through ``anira_handler_submit`` read its plan table
through eight reader slots of their own, each claimed by one compare-and-swap for the call: no
lock, no allocation, on any thread. A submit that finds all eight held answers
``ANIRA_ERROR_CAPACITY`` (counted as refused, not recorded), as rare as eight submits on one handler
at one instant; it submits again. (``InferenceHandler::submit`` keeps its job records under a lock
of its own, so its submitters reach the C entry one at a time.)

.. _usage-job-variants:

Adding and removing variants with jobs in flight
------------------------------------------------

``add_variant`` and ``remove_variant`` (:ref:`usage-variant-set`) change the variants of a
prepared Async handler while its jobs run.

**Adding** builds the new plans as the prepare built the handler's: the models load as the
handler's own loads, each plan's binding of the jobs' slots is decided and checked, the registered
engines' prepares see ``ANIRA_PREPARE_LIVE``, and the plans join the table behind the others. The
jobs in flight run on and are not waited for. Under a contract deadline the new plans are
measured as the prepare measured the handler's (:ref:`usage-job-warm-up`), before the call
returns; without one, or for a dynamic form, the new rows say ``ANIRA_RT_UNMEASURED``. From the
call's return a job whose options choose the new variant (:ref:`usage-job-plan`) runs on it,
admitted by its plan's figure; a job without a choice keeps running the selected plan.

**Removing** takes a variant out and never waits for a backlog of its jobs:

- Every job of the variant leaves the run list at once, and its windows that no inference thread
  took are **cut**: a queued job's every window, a Streamed job's rest (:ref:`usage-async-windows`;
  only its done prefix, ``anira_ticket_info.chunks_in_order``, is final: a window a thread took
  but had not begun at the cut is skipped too). The job ends ``ANIRA_TICKET_CANCELLED`` with
  ``ANIRA_ERROR_NOT_FOUND`` (``ticket.error()``: the variant was removed). A job's first cause
  stands: one the host had cancelled keeps its ``ANIRA_OK`` "cancelled", and one with a failure of
  its own (an extension nothing consumes, a continued job's short destination, a window that
  failed) ends ``ANIRA_TICKET_FAILED`` with
  its own error. A continued job's input is in the stream's ring already: the stream goes on, and
  the removed job's windows are a loss that the stream's next continued job, on another variant,
  reports (``discontinuity``, :ref:`usage-async-continued`). Submitting the removed job's input
  again would feed it to the stream twice.
- A job with **no window in flight** (queued, or a Streamed job between two windows) ends at once,
  **without a wake**: ``on_end`` runs on an inference thread, and such a job ends on the thread
  that removes, inside the host's own call, as at a prepare or a destroy. A job with **a window in
  flight** ends behind the last of them, on its inference thread, its wake there; the call waits
  for those windows alone, one inference each, then gives the variant's models back. So every wake
  the removal causes comes before it returns. The tickets stay open, listed by ``handler.ended()``,
  until the host closes them: a host that waits for a wake per job reaps the variant's jobs behind
  the removal's return.
- The **other** variants' jobs stay queued in their order and run, while the call waits too.
- From the removal on, a job whose options choose the variant (``ext::JobVariant``,
  ``ext::JobBackend``, :ref:`usage-job-plan`) is refused at submit with ``ANIRA_ERROR_NOT_FOUND``
  and no ticket. The variant of the selected plan is not removed (``ANIRA_ERROR_INVALID_STATE``:
  select another first), so a job without a choice always has a plan.

.. code-block:: cpp

    handler.set_variant(0);                 // the selection leaves variant 1
    handler.remove_variant(1);              // its jobs end CANCELLED / NOT_FOUND by its return
    handler.for_each_ended([](anira::Ticket& ticket) {   // reap them: a queued one had no wake
        anira_error error = ANIRA_ERROR_INIT;
        if (ticket.error(error) == ANIRA_OK && error.status == ANIRA_ERROR_NOT_FOUND) {
            // the variant was removed before all the job's windows ran
        }
    });

In C: ``anira_handler_remove_variant(handler, 1, &err)``, then ``anira_handler_ended`` and
``anira_handler_ticket_close``. A submit stamps its job inside its lease on the handler's plan
table, so the removal, which waits for the leases first (a few stores each), finds every job of the
variant on the run list.

Four hosts
----------

An **offline render**: submit, wait, read. The destructor closes.
``examples/minimal-inference/async-offline/`` is this host in full, its progress read from the
ticket while it waits; ``async-image/`` is the same host over one image (:ref:`usage-processing-jobs`).

.. code-block:: cpp

    anira::Ticket ticket;
    handler.submit(inputs, outputs, ticket);
    if (ticket.wait() == ANIRA_TICKET_DONE) { /* write the rendered file */ }

A **GL frame**: submit while building one frame, look at the next one, never wait on the render
thread.

.. code-block:: cpp

    // frame N
    handler.submit(inputs, outputs, pending);         // pending: an anira::Ticket member
    // frame N + 1, N + 2, ...
    if (pending.native() != ANIRA_TICKET_INVALID && pending.status() != ANIRA_TICKET_PENDING) {
        // upload the output, then:
        pending.close();
    }

A **batch of files**: submit them all, back-pressure from ``max_tickets``, and reap whatever ended.
The job's user data names its file. The loop keeps every Ticket until its job was visited: a Ticket
destroyed while its job is pending detaches the job, and ``for_each_ended`` does not visit a
detached job.

.. code-block:: cpp

    std::vector<anira::Ticket> open;                  // the tickets of the jobs in flight
    for (size_t file = 0; file < files.size();) {
        anira::Ticket ticket;
        const anira_status status =
            handler.submit(files[file].inputs, files[file].outputs, ticket, nullptr, -1.0, &files[file]);
        if (status == ANIRA_OK) {
            open.push_back(std::move(ticket));
            ++file;
            continue;
        }
        if (status != ANIRA_ERROR_CAPACITY) { break; }   // a refusal: report it
        handler.wait_ended(100.0);                       // full: let one end
        handler.for_each_ended([&](anira::Ticket& ended) {
            void* user_data = nullptr;
            if (ended.user_data(user_data) == ANIRA_OK) {
                write_out(*static_cast<File*>(user_data), ended.status());
            }
        });                                              // closes each behind its visit
    }
    while (handler.job_counts().open > 0) {           // every job not visited yet
        handler.wait_ended(1000.0);
        handler.for_each_ended([&](anira::Ticket& ended) { /* write it out as above */ });
    }
    open.clear();                                     // every job was visited: stale, closed

A **CLAP plugin**: the audio thread submits through the C entry, which is nonblocking; the wake
asks the host for a main-thread callback, which collects what ended. The plugin counts the jobs it
waits for, one wake each.

.. code-block:: cpp

    // On the inference thread that ended a job: real-time code.
    void ANIRA_CALL wake_main_thread(anira_handler*, anira_ticket, anira_ticket_status,
                                     void* user_data) ANIRA_NONBLOCKING {
        const auto* host = static_cast<const clap_host_t*>(user_data);
        host->request_callback(host);                 // [thread-safe] in CLAP
    }

    // activate(), on the main thread
    handler.prepare(anira::Async{.max_tickets = 16});
    options = std::make_unique<anira::JobOptionsHandle>(anira::JobOptions{
        .on_end = wake_main_thread, .on_end_user_data = const_cast<clap_host_t*>(host)});

    // process(), on the audio thread
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    if (anira_handler_submit(handler.native(), inputs, 1, outputs, 1, options->native(), -1.0,
                             nullptr, &ticket) == ANIRA_OK) {
        jobs_in_flight.fetch_add(1);
    }

    // on_main_thread(): collect what ended, closing each ticket
    jobs_in_flight.fetch_sub(handler.for_each_ended([&](anira::Ticket& ended) {
        if (ended.status() == ANIRA_TICKET_DONE) { /* hand the result to the UI */ }
    }));

    // deactivate() or destroy(), on the main thread, with process() stopped: the jobs with no
    // window in flight end CANCELLED and get no wake, the others are waited for (their wakes come
    // before the call returns), and every ticket is stale behind it. Stop waiting for wakes first.
    jobs_in_flight.store(0);
    handler.prepare(anira::Async{.max_tickets = 16});  // or the handler's destructor

Threads
-------

``submit``, ``for_each_ended``, ``allocate_*``, ``free_tensor``, ``prepare`` and the destructor are
main-thread calls (they may allocate and lock), and so are a ``Ticket``'s ``close()``, its
destructor and its move assignment, which take the handler's lock of its job records.
``wait_ended`` and ``ticket.wait()`` block on any thread; ``wait_ended`` first closes the detached
jobs that ended, under the same lock. ``Ticket``'s ``status``,
``info``, ``error``, ``user_data``, ``input_released``, ``output_ready``, ``output_extent`` and
``cancel``, and the handler's ``ended``, are nonblocking, thread-safe and callback-safe: a
real-time thread may call them, and so may an ``on_end`` wake; ``job_counts`` is nonblocking and
thread-safe. One Ticket object is one thread's at a time while one of
them closes or moves it, and no call runs beside a prepare or the destroy of the handler. A
real-time thread that submits calls ``anira_handler_submit`` itself, which is nonblocking; the C++
``submit`` keeps a record per job for the releases and the detaching, under a lock.
