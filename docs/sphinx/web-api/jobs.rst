.. _web-jobs:

Async Jobs
==========

A handler prepared under an **Async** contract (``ContractHandle.async``, :ref:`usage-async`)
takes jobs from the page's main thread instead of a stream of render quanta: one
:js:meth:`InferenceHandler.submit` per job, the job's tensors in and the destinations of its
outputs, and a :js:class:`Ticket` back, whose ``done`` Promise settles once the job has ended. The
inference Workers run the job; nothing on the page blocks. What a job's tensors are (per role, the
windows of a Streamed job, the caps) is the C and C++ side's, :ref:`usage-jobs`; this page is what
the web package adds and where it differs.

A First Job: an Offline Render
------------------------------

A decoded file through a model with a Streamed input and output, as one job: the whole stretch in,
anira cuts it into windows, the whole stretch out.

.. code-block:: ts

    import {
      Anira, Context, ContractHandle, InferenceHandler, ModelConfig, Pipeline, Tensor,
      ANIRA_DTYPE_F32, anira_ticket_status,
    } from '@anira-project/anira'

    const anira = await Anira.create()
    const context = Context.create(anira)                  // its Workers run the jobs
    await context.ready()

    const model = await ModelConfig.fromUrl(anira, '/models/denoiser.model.json')
    const pipeline = Pipeline.create(anira).addInference(model)
    const handler = InferenceHandler.create(context, pipeline)
    pipeline.destroy()
    const contract = ContractHandle.async(anira)          // no deadline: NORMAL work
    handler.prepare(contract)
    contract.destroy()

    const decoded = await new AudioContext().decodeAudioData(await (await fetch(url)).arrayBuffer())
    const samples = decoded.getChannelData(0)
    const input = Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, samples.length])
    input.data().set(samples)
    const output = Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, samples.length])

    const ticket = handler.submit([input], [output])
    if ((await ticket.done) === anira_ticket_status.ANIRA_TICKET_DONE) {
      const rendered = output.data().slice()                 // copy out before the destroy
    }
    input.destroy()
    output.destroy()

``submit`` takes one tensor per input and output slot of the model, in the model's order; ``null``
is a slot's empty tensor (a Static input taking the handler's stored value, an output whose result
the job discards). It throws an :js:class:`AniraError` where ``anira::InferenceHandler::submit``
returns its status, and the job then does not exist.

Tensors
-------

A job's tensors are host memory in the module's heap, in the spec's dtype (nothing converts):

* ``Tensor.allocate(anira, dtype, shape)`` makes one of the package's: zeroed, its elements on a
  64-byte boundary, so a plan that binds the slot in place binds it without a copy. ``data()`` is
  a typed view of the elements as the memory is now (take a new one after any call that may grow
  the memory), ``destroy()`` frees it.
* ``handler.allocateInput(slot)`` and ``handler.allocateOutput(slot)`` hand out the handler's own
  tensors, which always conform; ``handler.freeTensor(tensor)`` gives one back. They go with the
  handler's session: the next prepare that releases it (one refused before it touched the session
  keeps them) and the destroy free them, and their ``data()`` throws from then on. Only the handler
  that made one may submit it; another handler's ``submit`` refuses it with
  ``ANIRA_ERROR_INVALID_ARGUMENT``.

A job **borrows** its tensors until its ``done`` settles: a ``destroy()`` (or a ``freeTensor``)
meanwhile is deferred until then, so the page may let go of a tensor right after the submit.

The Ticket
----------

The :js:class:`Ticket` answers as ``anira::Ticket`` does:

``status()``
   ``ANIRA_TICKET_PENDING`` until anira ends the job, then ``DONE``, ``LATE``, ``CANCELLED`` or
   ``FAILED``.
``info()``, ``error()``
   The job's plan, its windows (``chunks``, ``chunksDone``), its staged copies and times; why it
   was cancelled or failed (``ANIRA_OK`` with "cancelled" for the page's own ``cancel()``).
``outputExtent(slot)``, ``outputReady(slot)``, ``inputReleased(slot)``
   What an output holds, whether it is written, whether anira reads an input no more.
``cancel()``
   The job ends ``CANCELLED`` at its next chunk boundary: a running inference finishes, a queued
   job runs none, and a job whose every inference has completed by then ends ``DONE`` all the
   same (a Buffer job that has started runs its one inference).
``done``
   A Promise of the final status.
``userData``
   The submit's ``jobUserData``, any JavaScript value.

The Wake
--------

On the web the page's main thread may not block, so a Ticket has no ``wait``; ``done`` takes its
place, and nothing has to poll. Every end of a handler's jobs moves a word of the handler's in the
shared memory and notifies it (``anira_em_handler_end_word``), on the inference Worker that ended
the job. The handler's **end pump** keeps one ``Atomics.waitAsync`` armed on that word while any of
its Tickets is open: the Worker's notify resolves it, the pump lists the ended tickets, reads each
job's record, closes its ticket and settles its ``done``. The main thread is idle meanwhile; a page
that awaits ``done`` does nothing else. Chromium and Firefox have ``Atomics.waitAsync`` (the browser
test requires it in both); an engine without it is looked at on a 1 ms timer instead.

There is no ``onEnd`` on the web (``anira_job_options_set_on_end`` answers
``ANIRA_ERROR_NOT_SUPPORTED``): a function in an inference Worker's realm could not settle the
page's Promise. ``done`` is the wake.

End and Close
-------------

anira **ends** a job: its status is final, its outputs are written, and it no longer touches the
tensors. The pump **closes** the ticket right behind, once it has read the job's record: the
Ticket answers from that record from then on, and its slot in the handler's ticket table is free
for the next submit. ``ticket.close()`` lets the page go of the Ticket: its accessors throw an
``AniraError`` with ``ANIRA_ERROR_TICKET_STALE``, ``status()`` answers ``ANIRA_TICKET_FAILED``,
``cancel()`` and ``close()`` return ``ANIRA_ERROR_TICKET_STALE``; a job still pending is detached,
its end still read and its tensors given back then. A ticket submitted through the raw C entry
(``anira_handler_submit``) is the page's to look at and close; ``handler.ended()`` lists the open
tickets whose jobs have ended. A Ticket of the package's is closed with ``close()``, never with the
raw ``anira_handler_ticket_close``: the pump would list its job no more, and its ``done`` would
wait for the handler's next prepare or destroy.

A **prepare** of the handler, and its **destroy**, end every job outstanding (a queued one
``CANCELLED``, a running one waited for) and drop the ticket table: the ``done`` of every job whose
end was not read yet resolves ``ANIRA_TICKET_FAILED``, as ``anira::Ticket::wait`` answers for a
ticket of a dropped table. Await the jobs first.

Back-Pressure and Cancel
------------------------

A handler holds at most ``maxTickets`` tickets open, from submit to close (64 without a deadline):
a submit beyond them throws an :js:class:`AniraError` with ``ANIRA_ERROR_CAPACITY`` and makes no
job. Since the pump closes each ticket as soon as its job ended, the answer is to await a ``done``
and submit again:

.. code-block:: ts

    const handler = InferenceHandler.create(context, pipeline)
    const contract = ContractHandle.async(anira, { maxTickets: 4 })
    handler.prepare(contract)
    contract.destroy()
    const inFlight = new Set<Promise<number>>()
    for (const file of files) {
      for (;;) {
        try {
          const done = handler.submit(file.inputs, file.outputs, undefined, -1, file).done
          inFlight.add(done)
          void done.then(() => inFlight.delete(done))
          break
        } catch (error) {
          const full =
            error instanceof AniraError && error.status === anira_status.ANIRA_ERROR_CAPACITY
          if (!full) throw error
          await Promise.race(inFlight)                    // one ends: the pump closed its ticket
        }
      }
    }
    await Promise.all(inFlight)

``ticket.cancel()`` stops a pending job at its next chunk boundary, and its ``done`` resolves
``CANCELLED``: a running inference finishes, a queued job runs none, and a job whose every
inference has completed by then (a Buffer job that has started) ends ``DONE`` all the same; a job
that has ended already is left as it ended.

A Frame Per Animation Frame
---------------------------

A model with Buffer tensors runs one inference per job, a frame, an image, a clip. A renderer
submits in one animation frame and looks at the Ticket in the next ones, never awaiting:

.. code-block:: ts

    const input = handler.allocateInput(0)                  // [1, 4, 90, 160], in place
    const output = handler.allocateOutput(0)
    let ticket: Ticket | null = null
    const frame = () => {
      if (ticket === null) {
        drawInto(input.data())
        ticket = handler.submit([input], [output])
      } else if (ticket.status() !== anira_ticket_status.ANIRA_TICKET_PENDING) {
        if (ticket.status() === anira_ticket_status.ANIRA_TICKET_DONE) upload(output.data())
        ticket = null                                       // the end pump closes it
      }
      requestAnimationFrame(frame)
    }
    requestAnimationFrame(frame)

Job Options
-----------

:js:class:`JobOptionsHandle` mints a job's options once, for any number of submits:
``JobOptionsHandle.create(anira, { headTrim, tailFlush, pad, stream })``, the fields of
``anira::JobOptions`` (:ref:`usage-async-windows`, :ref:`usage-job-stream`), destroyed with
``destroy()``.

Per-job extensions go on the handle. The two kinds the submit consumes itself choose the job's plan
without moving the handler's selection, typed as in ``anira.hpp`` (``anira::ext::JobVariant``,
``anira::ext::JobBackend``):

.. code-block:: ts

    import { JobOptionsHandle, ext, anira_engine } from '@anira-project/anira'

    const lightVariant = JobOptionsHandle.create(anira).ext(new ext.JobVariant({ variant: 1 }))
    const onOrt = JobOptionsHandle.create(anira).ext(
      new ext.JobBackend({ backend: { engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME } }),
    )
    handler.submit([input], [output], lightVariant)       // variant 1's plan, this job alone

A variant or a backend without a plan refuses the submit with ``ANIRA_ERROR_NOT_FOUND``, a
backend against the pair rule (``ANIRA_ENGINE_CUSTOM`` without ``engineId``, an id beside a
built-in value) with ``ANIRA_ERROR_INVALID_ARGUMENT``; no job is made. The C
entry borrows the extension's record until the submits that read it have returned, so the handle
keeps what it mints until its ``destroy()``. Any other kind is set as JSON, ``extJson(kind, json)``;
one that nothing consumes fails the job, never the submit.

Threads
-------

A job runs on the context's inference Workers. An Async contract without a deadline resolves to
``NORMAL`` work, with one to ``REALTIME`` 50. On the web the normal threads default to
``'shared'``: the Workers that run REALTIME work run the NORMAL jobs too, a Hard stream's chunks
first. Where the Hard handlers' parallel inferences cover every Worker (a stateless model's Hard
handler on the pool, whose default instance count is the Workers' count, does), the scheduler warns
that the Async work takes one anyway, and a live stream could miss while a job runs. A
``normalThreads`` count in the context's options gives NORMAL work Workers of its own; they start
with the context, and :js:meth:`Context.ready` waits for them too.

Where the Web Differs
---------------------

From ``anira.hpp``'s ``InferenceHandler``, ``Ticket`` and ``JobOptionsHandle``:

* ``done``, a Promise, in place of a blocking ``wait``; no ``wait_ended`` and no
  ``for_each_ended`` (the end pump closes every job's ticket itself);
* no ``onEnd``;
* an explicit ``destroy()`` for a :js:class:`Tensor` (deferred while a job borrows it) and a
  :js:class:`JobOptionsHandle`;
* a refused submit throws an :js:class:`AniraError` where the C++ member returns its status;
* ``inputReleased`` and ``outputReady`` answer a boolean (host memory: no sync token);
* ``submit`` refuses another handler's tensor, and ``destroy()`` inside a callback of the handler's
  own control entry throws, two checks the C entries leave to the host.

