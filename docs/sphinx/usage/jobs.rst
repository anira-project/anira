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

.. _usage-job-stream:

A stateful model's stream
-------------------------

A stateful model's jobs run one at a time in submit order. ``JobOptions::stream`` says where each
one's declared state starts: ``ANIRA_JOB_STREAM_NEW``, the default, from zeros (the engine's own
state and the processor's ``reset`` start over too); ``ANIRA_JOB_STREAM_CONTINUE`` with the state
the handler's stream's previous job left. The choice is taken when a job starts, so a job cancelled
before it ran leaves the stream as it was, and the first job of a prepare continues nothing.
Without declared state the option changes nothing. In this pre-release the stream carries the
declared state alone: a Streamed job's windows span its own stretch (zero history before its first
element), so no window spans two jobs.

.. code-block:: cpp

    const anira::JobOptionsHandle first(anira::JobOptions{});                      // NEW
    const anira::JobOptionsHandle next(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE});
    handler.submit(part_one_in, part_one_out, one, &first);
    handler.submit(part_two_in, part_two_out, two, &next);   // reads what part one left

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
jobs in flight run on and are not waited for. No warm-up pass runs in this pre-release (an Async
prepare runs none either): the new rows say ``ANIRA_RT_UNMEASURED``. From the call's return a job
whose options choose the new variant (:ref:`usage-job-plan`) runs on it; a job without a choice
keeps running the selected plan.

**Removing** takes a variant out and never waits for a backlog of its jobs:

- Every job of the variant leaves the run list at once, and its windows that no inference thread
  took are **cut**: a queued job's every window, a Streamed job's rest (:ref:`usage-async-windows`;
  only its done prefix, ``anira_ticket_info.chunks_in_order``, is final: a window a thread took
  but had not begun at the cut is skipped too). The job ends ``ANIRA_TICKET_CANCELLED`` with
  ``ANIRA_ERROR_NOT_FOUND`` (``ticket.error()``: the variant was removed). A job's first cause
  stands: one the host had cancelled keeps its ``ANIRA_OK`` "cancelled", and one with a failure of
  its own (an extension nothing consumes, a window that failed) ends ``ANIRA_TICKET_FAILED`` with
  its own error.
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
