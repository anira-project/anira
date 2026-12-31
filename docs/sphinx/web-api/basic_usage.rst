Basic Usage
===========

This guide walks through the smallest end-to-end ``Anira Web`` setup: a bundled model config
run by the module's built-in ONNX Runtime engine on the context's inference Worker, streamed
through the handler's audio node. The code is ``web/examples/model-file/main.ts``, which
``npm run examples`` type-checks and builds and the browser test renders offline in Chromium and
Firefox. The steps are the native host's (:doc:`../usage`), each a
class over the C handle:

1. instantiate the module (:js:class:`Anira`) and route the log,
2. a context (:js:class:`Context`): the inference Workers,
3. the model config and the contract, from the same files a native host loads
   (:js:class:`ModelConfig`, :js:class:`ContractHandle`),
4. the pipeline and the handler (:js:class:`Pipeline`, :js:class:`InferenceHandler`),
5. the audio node (:js:meth:`InferenceHandler.createAudioNode`),
6. the teardown.

The classes are ``anira.hpp``'s in TypeScript: the same class names and the same member words
(``InferenceHandler.getLatency`` for ``get_latency``, ``ContractHandle.hardHostBlocks`` for
``hard_host_blocks``), the same return values (``prepare`` returns the :js:class:`PlanReport`) and
defaults; where the web differs (``Anira.create``, the worker module, ``Context.ready``, the
audio node, ``measureRenderGeometry``, ``fromUrl``, the log pump, ``destroy()`` instead of RAII,
a thrown :js:class:`AniraError` instead of a returned status), the class's doc comment says so.
Each class hands out its C handle with ``native()``, and the module's bindings are in ``abi``
(:js:class:`AniraBindings`, one method per ``anira_*`` entry, generated from the ABI registry),
so anything the classes do not cover is one ``anira.abi.anira_*`` call away. A failed call throws
an :js:class:`AniraError` with the entry's message and its ``status``. Four entries return their
status instead, as C does, because their caller reads it: the handler's three selection entries
and ``anira_handler_rt_error``, and with them :js:meth:`InferenceHandler.setPlan`,
:js:meth:`InferenceHandler.setVariant`, :js:meth:`InferenceHandler.setBackend` and
:js:meth:`InferenceHandler.rtError`.

.. note::
   The page must be cross-origin isolated (``Cross-Origin-Opener-Policy: same-origin``,
   ``Cross-Origin-Embedder-Policy: require-corp``): the module runs on a shared
   ``WebAssembly.Memory``. See :doc:`installation_building`.

1. The Module and the Log
-------------------------

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [module]
   :end-before: // [module]
   :dedent:

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [log]
   :end-before: // [log]
   :dedent:

The hook replaces the module's platform sink (the console by level), so each record reaches
the console once, through the console method of its level (:doc:`../logging`).

:js:meth:`Anira.create` makes the module's shared memory: 128 MiB growing to 2 GiB as handlers
need it, ``{ memory: { initial, maximum } }`` to size it, equal sizes to fix it
(:ref:`the memory <web-memory>`).

2. A Context
------------

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [context]
   :end-before: // [context]
   :dedent:

The context's inference threads are Wasm Workers anira starts from C when the context is created:
the realtime threads, as many as the context config says, by default ``ANIRA_THREADS_AUTO`` (half
the cores, at least one) as on a native host; ``realtimeThreads`` sets a count (the realtime
threads, which run every Hard handler's work; ``normalThreads`` is ``'shared'`` on the web by
default, and both groups take ``'auto'``, ``'shared'`` or a number, with ``realtimeIdleWait`` and
``normalIdleWait`` beside them, as ``anira::ContextConfig``'s four setters; ``realtimeThreadPolicy``
and ``normalThreadPolicy`` are checked as natively and without effect, since a Worker has no OS
priority). A Worker enters its
loop only once the page's thread yields, so the Workers boot while the page awaits its next promise,
and :js:meth:`Context.ready` resolves once every one of them is in its loop and one thread that
takes REALTIME work is (under ``realtimeThreads: 0``, one of the page's own). A page with JavaScript engines names the module every
Worker imports first, ``workerModule`` (:doc:`custom_inference_backends`); the built-in engines need
none. The wait includes that import and the engines' ``init``, a model download among them, so it
has no time limit unless the page passes one (``context.ready(30000)`` rejects after 30 s). A Worker
whose import or engine ``init`` fails records it once its boot has ended (every engine's ``init``
runs to its end), and the wait rejects then with an :js:class:`AniraError`
(``ANIRA_ERROR_INVALID_STATE``) naming the module, the engine and the error; a prepare on the
context is refused with the same text until the context is destroyed.

3. Configs Once
---------------

The model and contract files of a native host load unchanged (``modelsUrl``: the directory
that serves ``extras/models/model-pool/``):

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [configs]
   :end-before: // [configs]
   :dedent:

:js:meth:`ModelConfig.fromUrl` parses the file (``anira_model_config_from_json``) and, for every
model entry whose engine the module compiled in (the ONNX Runtime one) or a JavaScript engine's,
fetches the entry's file relative to the config's URL and attaches it as bytes
(``anira_model_config_set_model_bytes``); the other entries (a LibTorch or a TFLite one) keep
their paths unfetched. A JavaScript engine reads its entry's bytes from that memory in every
Worker (``load(info)``, :doc:`custom_inference_backends`; the ONNX Runtime Web engine does), so
each model file is fetched once. Serve the model files beside the config the way its paths say. A contract
file may leave the Hard host blocks to the host: :js:func:`~renderGeometry.measureRenderGeometry` gives them, blocks
from the render quantum up to the context's burst at the context's rate. A live context renders
a device callback's worth of quanta back to back, so ``host_block_max`` must cover that burst for the
inferences to keep up; the latency the handler reports then covers it too, and a live context
must run when it is measured (:doc:`audio_nodes`).
:js:meth:`ModelConfig.fromJson` and :js:meth:`ContractHandle.hard` build the same in code.

4. The Pipeline and the InferenceHandler
----------------------------------------

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [handler]
   :end-before: // [handler]
   :dedent:

``await context.ready()`` comes before the prepare: a contract warms up by default (a measured
budget, ``UNTIL_STABLE``), and its warm-up pass runs every plan through the session on the
Workers, so a prepare before they run is refused with ``ANIRA_ERROR_INVALID_STATE`` naming
``context.ready()``. :js:meth:`ContractHandle.hard` takes the same defaults as ``anira::Hard``:
``budgetMs`` left out is the budget the pass measures, ``warmup`` left out is ``UNTIL_STABLE``;
``budgetMs`` with ``warmup: ANIRA_WARMUP_NONE`` is an explicit budget without a pass, which needs no
running Worker. The report's rows carry what the pass measured and the plan's real-time factor and
verdict (``warmupIterations``, ``warmupOutcome``, ``measuredMs``, ``medianMs``, ``rtFactor``,
``rtParallel``, ``rtVerdict``; :ref:`usage-plan-report`); a re-prepare of the same model reuses its
figure and runs no pass. Under a JavaScript processor with a ``beforeInference`` or an
``afterInference``, which run on the Worker inside the inference, the row also says what each of
the two took of ``measuredMs`` (``beforeInferenceMs``, ``afterInferenceMs``) and where the two
times come from (``hookSource``, an ``anira_hook_source``: measured by this prepare, reused with
the model's figure, estimated for a variant added at run time, or none). A browser coarsens the
clock the Worker reads, so a hook faster than one of its steps reads 0 ms; ``hookSource`` tells it
from a hook that is not filled.

Where the inferences run is the contract's ``execution`` (``ANIRA_EXECUTION_AUTO`` when left out,
as in ``anira::Hard``): the example's handler runs on the Workers, the default's choice for every
built-in engine and every JavaScript engine. ``execution: anira_execution.ANIRA_EXECUTION_INLINE``
runs the built-in ONNX Runtime engine (or a C engine compiled into the module) in the audio node's
render callback instead: the latency has no queue term, no Worker is needed, and the prepare runs
its warm-up pass on the main thread without ``context.ready()``.
:js:meth:`InferenceHandler.getExecution` and every row's ``execution`` say what the prepare chose
(:ref:`web-inline`).

Every prepare starts the handler on the config's default plan. A host that runs another one
looks its index up in the report with :js:meth:`PlanReport.find`, which takes the fields of
``anira::PlanQuery`` (``variant``, ``engine``, ``engineId``, ``provider``, ``providerId``; a field
left out matches every plan): ``{ engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME }`` for a built-in
engine, ``{ engine: anira_engine.ANIRA_ENGINE_CUSTOM, engineId: 'org.example.double' }`` for a
JavaScript engine, ``{ provider }`` for a provider whatever its engine. It returns null when no
plan matches and throws an :js:class:`AniraError` for a query against the pair rule (an id beside
a built-in value, ``ANIRA_ENGINE_CUSTOM`` without one), and the index goes to
:js:meth:`InferenceHandler.setPlan`, which returns the entry's status as ``set_plan`` does
(``anira_status.ANIRA_OK`` for a plan of the report) and throws nothing: the example reads it. A
re-prepare starts on the default again, so the example picks its plan in the report of every
prepare. :js:meth:`InferenceHandler.setBackend` selects a backend without the lookup, and
:js:meth:`InferenceHandler.setVariant` another variant of the inference stage
(`Model Variants`_).

5. The Audio Node
-----------------

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [node]
   :end-before: // [node]
   :dedent:

A page that plays live acts on the verdict of the plan it runs: the example logs every plan's
row after each prepare, holds the node (``audioNode.hold(true)``: silent, no inference, the dry path
plays) while the plan is ``NOT_REALTIME`` until a "Try nonetheless" button releases it, keeps the
worst verdict the user accepted, and never holds an offline render (``waitMs`` above 0):

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [verdict]
   :end-before: // [verdict]
   :dedent:

The handler's latency, in samples, delays the dry path beside the model's, so the two stay
aligned:

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [latency]
   :end-before: // [latency]
   :dedent:

The node is a Wasm Audio Worklet node whose render callback is C: per quantum it hands the
node's buffers to ``anira_handler_process`` as tensors and applies the miss rule
(:doc:`audio_nodes`). Connect ``audioNode.node`` into the graph. ``params`` serves float32 Static scalars as AudioParams of the node;
``staticInputs`` serves Static inputs of any shape through ``audioNode.setStaticInput``. For an
``OfflineAudioContext`` render that waits for its inferences, pass ``waitMs``: every quantum
then waits for its own block (over a range whose calls collect what they submit, for the
inferences in flight too, :ref:`usage-wait`), at most ``waitMs`` (the Workers are running
already: the prepare awaited ``context.ready()``).

6. Teardown
-----------

.. literalinclude:: ../../../web/examples/model-file/main.ts
   :language: ts
   :start-after: // [teardown]
   :end-before: // [teardown]
   :dedent:

C objects are freed by their ``destroy``, never by the garbage collector.

Model Variants
--------------

A handler runs several models of one form in one stream and switches between them while the node
renders (:ref:`usage-variants`). The members are ``anira.hpp``'s: :js:meth:`Pipeline.addInference`
takes the list, :js:meth:`InferenceHandler.setVariant` and :js:meth:`InferenceHandler.setBackend`
move one axis of the selection, :js:meth:`InferenceHandler.addVariant` and
:js:meth:`InferenceHandler.removeVariant` change the set at run time, and ``variantState`` of
:js:meth:`ContractHandle.hard` is ``anira::Hard::variant_state``. ``half``, ``twice`` and
``inverted`` are three :js:class:`ModelConfig` objects of one form, each from its own model file:

.. code-block:: ts

   const pipeline = Pipeline.create(anira).addInference([half, twice]) // variants 0 and 1
   const handler = InferenceHandler.create(context, pipeline)
   const contract = ContractHandle.hard(anira, {
     hostBlockMin: geometry.quantum,
     hostBlockMax: geometry.burst,
     hostRate: audioContext.sampleRate,
     variantState: anira_variant_state.ANIRA_VARIANT_STATE_KEEP, // left out: ANIRA_VARIANT_STATE_FRESH
   })
   await context.ready()
   handler.prepare(contract) // every plan of both variants, loaded and measured
   const audioNode = await handler.createAudioNode(audioContext)

   // from the next chunk the render callback forms; the status is returned, never thrown
   if (handler.setVariant(1) !== anira_status.ANIRA_OK) {
     // no plan of variant 1 on the backend that runs: the selection is as it was
   }

   // while the node renders
   const added = handler.addVariant(inverted) // variant 2; blocks this thread: the load, the warm-up
   handler.setVariant(added)
   handler.removeVariant(0) // blocks until variant 0's model is released
   for (const plan of handler.planReport().plans()) {
     if (plan.state === anira_plan_state.ANIRA_PLAN_REMOVED) continue // variant 0's rows keep their indices
     console.log(`variant ${plan.variant}: budget ${plan.budgetMs} ms`)
   }

- **The selection** (``setPlan``, ``setVariant``, ``setBackend``) is a store the render callback
  reads when it forms its next chunk. A chunk in flight finishes on its plan, and nothing
  restarts. The three return the entry's status, as the C++ members do, and throw nothing:
  ``setVariant`` and ``setBackend`` return ``ANIRA_ERROR_NOT_FOUND`` when the variant has no plan
  on that backend, and the selection is then as it was (:ref:`usage-variant-switch`).
- **The control entries run on the main thread while the worklet renders.**
  ``addVariant`` and ``removeVariant`` block the main thread like ``prepare``, and the audio thread
  keeps calling the handler meanwhile: the render callback is the driver thread and reads the plan
  table through a reader slot it holds for one quantum. :js:meth:`InferenceHandler.prepare` is
  refused while an audio node streams (re-prepare through the node, :doc:`audio_nodes`);
  ``addVariant`` and ``removeVariant`` are not, and need no hold.
- ``addVariant`` **warms up on the Workers.** Under a contract that warms up, the new plans without
  a stored figure are measured on the inference Workers, beside the stream's own inferences, while
  the main thread waits; the Workers must be in their loops (``await context.ready()``), as for a
  prepare. Quanta may miss during the call. The pass does not call the JavaScript processor, so it
  measures the engine alone: the row of an added plan adds what the processor's
  ``beforeInference`` and ``afterInference`` took at the last prepare, and marks the two times as
  an estimate (``PlanInfo.hookSource`` is ``ANIRA_HOOK_SOURCE_ESTIMATED``;
  :ref:`usage-variant-set`).
- ``removeVariant`` **waits** for the quantum in flight to return and for the variant's inferences
  on the Workers to end, then releases the variant's model. It throws ``ANIRA_ERROR_INVALID_STATE``
  for the variant of the selected plan and for the last variant, ``ANIRA_ERROR_NOT_FOUND`` for an
  index that names no variant.
- **Read the report again.** Each call makes a new report: ``handler.planReport()`` returns the
  newest, and a :js:class:`PlanReport` taken earlier keeps the rows it had until the next prepare.
  ``PlanInfo.state`` is ``ANIRA_PLAN_READY`` or ``ANIRA_PLAN_REMOVED``; a removed plan keeps its
  row and its index, and a variant's index is never given to another variant. A prepare numbers
  the plans anew and keeps the variants' indices (:ref:`usage-variant-set`).
- **The state of a switch** is the contract's: ``variantState`` (the contract file's
  ``"variant_state"``), ``ANIRA_VARIANT_STATE_FRESH`` when left out (:ref:`usage-variant-state`).
- Every variant stays loaded until it is removed, in the module's one memory
  (:ref:`the memory <web-memory>`).

Complete Examples
-----------------

``web/examples/model-file/`` is the page of this guide: ``main.ts`` builds the chain above and
plays a tone through it, ``check.ts`` renders it offline with the gain automated. Its Vite config
serves the repository's ``extras/models`` at ``/extras/models/``.

``web/examples/processor-and-engine/`` is a complete page that writes its own processor and engine
in TypeScript (:doc:`custom_pre_post_processing`, :doc:`custom_inference_backends`): a gain
processor in the worklet and a stand-in engine on the inference Worker, bundled by Vite. ``npm run
examples`` type-checks and builds it, and the browser test renders its check page offline in
Chromium and Firefox, built and under Vite's dev server. Its ``main.ts``:

.. literalinclude:: ../../../web/examples/processor-and-engine/main.ts
   :language: ts

Raw Calls
---------

Every C entry is a method of ``anira.abi`` under its C name, its out parameters returned, its
``anira_error`` made for it:

.. code-block:: ts

   const config = anira.abi.anira_context_config_create()
   anira.abi.anira_context_config_set_realtime_threads(config, 2)
   anira.abi.anira_context_config_set_realtime_idle_wait(config, anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF)
   const raw = anira.abi.anira_context_create(config)
   anira.abi.anira_context_config_destroy(config)

Records are read through ``layout`` (``layout.anira_tensor``, ...), and enums and defines come
from the package by their C names.
