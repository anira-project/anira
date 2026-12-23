Custom Processors
=================

A JavaScript processor is the pipeline's one processor written in TypeScript: the counterpart of a C
``anira_processor_desc`` (:doc:`../custom_preprocessing`), defined by name in every scope that runs
one of its phases, with no rebuild of the module.

Defining a Processor
--------------------

.. code-block:: ts

   import { defineProcessor } from '@anira-project/anira/scope'

   defineProcessor('org.example.my-processor', (env) => ({
     preProcess(ctx, prepared) { /* ... */ },
   }))

The factory builds the scope's instance over its ``env``: ``env.abi`` (the bindings over the
scope's module instance) and ``env.module`` (its heap views: ``env.module.HEAPF32``, ...). Each
method receives pointers into the shared memory: ``ctx`` an ``anira_processor_ctx`` (``layout``),
``prepared`` what this handler's ``prepare`` stored. A method returns an ``anira_status``
(nothing is ``ANIRA_OK``); one that throws fails its call. A processor without ``preProcess`` or
``postProcess`` runs anira's default body there.

Every method is synchronous. A method that answers with a status and returns a Promise fails its
call with ``ANIRA_ERROR_UNKNOWN``, as one that throws does: ``preProcess``, ``postProcess``,
``beforeInference`` and ``afterInference`` their chunk (zeros, the real-time error latched),
``prepare`` and ``init`` the handler's prepare. The first Promise of a method in a scope logs one
Error record naming the processor and the method, once for the scope's life. An ``async`` method
that never awaits returns a Promise too, so it fails although it did its work: remove the
``async``. ``reset``, ``unprepare`` and ``release`` return nothing, so a Promise of theirs is not
read, and what an ``async`` one does after its first ``await`` runs later, if at all. Asynchronous
JavaScript callbacks come in M4 of the 3.0 roadmap (:ref:`web-registry`).

The phases run in different scopes (:doc:`architecture`): ``preProcess``, ``postProcess`` and
``reset`` in the audio worklet under a Hard contract, ``beforeInference`` and
``afterInference`` on the inference Workers, ``init``, ``prepare``, ``unprepare`` and
``release`` on the main thread. Define the processor in each scope its phases need: import the
module on the main thread, list it in the context's ``workerModule`` for the Workers' phases,
and in ``createAudioNode``'s ``workletModules`` for the worklet's. One name is one processor
(:js:func:`~registry.keyOf`). Under inline execution (:ref:`web-inline`) ``beforeInference`` and
``afterInference`` run where the inference runs, in the audio worklet, and for the prepare's
warm-up pass on the main thread: a processor that fills them is defined in both, and the Workers
need none of it.

Adding It to the Pipeline
-------------------------

.. code-block:: ts

   pipeline.addProcessor('org.example.my-processor', {
     phases:
       ANIRA_EM_PROCESSOR_HOOK_PRE | ANIRA_EM_PROCESSOR_HOOK_RESET | ANIRA_EM_PROCESSOR_HOOK_PREPARE | ANIRA_EM_PROCESSOR_HOOK_UNPREPARE,
   })

``phases`` names the phases that cross into JavaScript; a phase without its bit runs anira's default
and never crosses. Each bit is ``1 << ANIRA_PHASE_*``, one index space with
``anira::Processor::k_*`` of ``anira.hpp`` (``ANIRA_EM_PROCESSOR_HOOK_AFTER`` is
``Processor::k_after_inference``, 16), the lifecycle phases (prepare, release, reset, unprepare,
init) above the data phases. ``realtimePhases`` is the processor's real-time promise per phase,
stated, never derived from ``phases``: an OR of ``ANIRA_PHASE_BIT(phase)``, the same bits, over the
hooks that allocate nothing, lock nothing and wait for nothing. A Hard contract requires the bit of
every ``preProcess``, ``postProcess`` and ``reset`` hook (they run on the audio thread), and the
default is those three bits; ``beforeInference`` and ``afterInference`` run on the Workers and
need none under worker execution. Under inline execution they run on the audio thread too and
need their bits (``ANIRA_ERROR_CONFIG`` naming the phase otherwise), and under the default,
``ANIRA_EXECUTION_AUTO``, a filled one without its bit keeps the handler on the Workers. Where
the C++ ``realtime_phases()`` defaults to no promise, the web's defaults to the
three phases of the audio thread, since a JavaScript processor's usual hook runs there:

.. code-block:: ts

   pipeline.addProcessor('org.example.heavy-hooks', {
     phases: ANIRA_EM_PROCESSOR_HOOK_PRE | ANIRA_EM_PROCESSOR_HOOK_BEFORE | ANIRA_EM_PROCESSOR_HOOK_AFTER,
     realtimePhases: ANIRA_PHASE_BIT(anira_phase.ANIRA_PHASE_PRE_PROCESS),   // the hooks may allocate
   })

**The warm-up.** Under any warm-up but ``ANIRA_WARMUP_NONE``, unless the model's figure is
reused, the prepare's pass runs
``beforeInference`` and ``afterInference`` on the Workers (on the main thread under inline
execution; never ``preProcess`` or
``postProcess``), timed with the engine call, so a hook must accept an entry ``preProcess`` never
filled. Under a measured budget ``prepare`` may run twice in one prepare: ``prepare``, the pass, then
``unprepare`` and ``prepare`` again when the pass moved the entry count (:ref:`processor-lifecycle`).
The processor's id, for the model's measured figure, is ``org.anira.web.processor.<key>``, the key of
its name: processors defined under one name share the figure (:ref:`usage-budget-warmup`).

**Model variants.** The processor is prepared once per handler and serves every variant of the
inference stage: the variants have one form, and ``ctx``'s ``variant`` field
(``layout.anira_processor_ctx``) says which one a chunk runs. :js:meth:`InferenceHandler.addVariant`
and :js:meth:`InferenceHandler.removeVariant` call no hook of the processor: neither ``prepare`` nor
``unprepare``, and no phase for the warm-up of the added plans (:ref:`usage-variant-set`).

The Example's Processor
-----------------------

``INPUT_GAIN_PROCESSOR`` of ``web/examples/processor-and-engine/`` scales the model's audio input by
the Static input ``gain`` in ``preProcess``, ramping from the previous block's gain across the
block. Its ``prepare`` and ``unprepare`` run on the main thread and allocate its per-handler memory
in the shared heap; ``preProcess`` and ``reset`` run in the worklet and reach that memory through
``prepared``; ``preProcess`` reads the tensors through the processor accessors
(``_anira_processor_input_tensor``, ``anira_tensor_data_f32``). The same module is imported by the
page (``main.ts``) and bundled into the worklet:

.. literalinclude:: ../../../web/examples/processor-and-engine/gain-processor.ts
   :language: ts
