.. _usage-jobs:

Jobs
====

A handler prepared under an **Async** contract (:ref:`usage-async`) takes jobs instead of a stream of
host blocks. A **job** is one ``submit``: one tensor per slot of each of the model config's lists,
the inputs and the destinations of the outputs, which travel with the job. anira runs it on the
inference threads and ends it; the host collects it by its **ticket** and closes the ticket once it
is done with the job. A job of a model without a Streamed tensor is one inference over its Buffer,
Static and State tensors; a job of a model with a Streamed tensor is a whole stretch of the
stream, cut into windows (:ref:`usage-async-windows`).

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
  with the input. **Tail flush** (``anira_job_options_set_tail_flush``, on by default) runs the
  stream past the job's end until every trimmed destination is complete; without it a trimmed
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
  handler's next prepare or its destroy returns. A job a prepare or a destroy cancels with no
  window of it in flight gets no wake (below). On WebAssembly there is none
  (``ANIRA_ERROR_NOT_SUPPORTED``).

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
with them: every ``Ticket`` of it answers stale from then on, and the handler calls the releases of
the jobs' tensors. Reap what you want before you prepare again, and stop waiting, once the call
returns, for the wakes of the jobs you have seen no wake of: they get none.

**Counting the jobs.** ``job_counts()`` (``anira_handler_job_counts``) answers what the
handler's jobs did since its prepare: ``submitted``, the submits that handed out a ticket;
``refused``, those refused with ``ANIRA_ERROR_CAPACITY`` (any other refusal counts nowhere: it
is the call's error, and ``rt_error`` records it); ``open``, the tickets not closed yet, a
detached one until its job ends; ``pending``, the jobs not ended yet; and the ends by status,
``done``, ``late``, ``cancelled`` and ``failed``. Every job ends once, by the status its ticket
and its wake report, so while no job is ending ``submitted`` is ``pending`` plus the four ends.
Each field is one relaxed load: read while jobs end, two fields may disagree by those jobs. A
prepare starts every count over: the jobs it ends go with the ticket table it drops.

**An extension nothing consumes** on a job's options (``JobOptionsHandle::ext``) fails the job,
never the submit: ``submit`` answers ``ANIRA_OK`` with the ticket, and the job ends
``ANIRA_TICKET_FAILED`` at its start, without an inference, on the inference thread that would have
run it (``ticket.error()``: ``ANIRA_ERROR_EXTENSION_UNCONSUMED``), its wake there too.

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
  without a figure is cancelled at boundaries only.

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
Without declared state the option changes nothing. In this pre-release a stream carries the
declared state alone: a job's windows span its own stretch, so no window spans two jobs.

.. code-block:: cpp

    const anira::JobOptionsHandle first(anira::JobOptions{});                      // NEW
    const anira::JobOptionsHandle next(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE});
    handler.submit(part_one_in, part_one_out, one, &first);
    handler.submit(part_two_in, part_two_out, two, &next);   // reads what part one left

Four hosts
----------

An **offline render**: submit, wait, read. The destructor closes.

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
    // before the call returns), and every ticket is stale behind it. Stop waiting for the wakes.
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
