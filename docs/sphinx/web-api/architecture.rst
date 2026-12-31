Architecture
============

Anira Web runs the WebAssembly module on one shared ``WebAssembly.Memory`` in every thread of
the page that needs it, and starts those threads the way native anira starts OS threads: from C.

Three Kinds of Threads
----------------------

The main thread
   :js:meth:`Anira.create` instantiates the module here. The configuration happens here (the
   context, the configs, the pipeline, the handler, its prepare), and so do the main-thread
   phases of a JavaScript processor (``init``, ``prepare``, ``unprepare``, ``release``) and an
   engine's ``query``. A prepare whose contract warms up spins here while the Workers run the pass,
   so it needs them in their loops first (:js:meth:`Context.ready`); under inline execution the
   pass runs here itself, and no Worker is needed (:ref:`web-inline`). The control entries that run
   beside a playing stream, :js:meth:`InferenceHandler.addVariant` and
   :js:meth:`InferenceHandler.removeVariant`, run here too, while the audio thread renders: the
   main thread blocks for the call, the audio thread never waits for it. There is no log drain thread
   on the web: :js:meth:`Anira.startLogPump` drains the real-time records on an interval.

The context's inference Workers
   The context starts every thread group with threads of its own (the realtime threads, or the
   normal threads under a realtime ``SHARED``, and a normal group of its own under a count) when it
   is created (natively a group starts at a session's prepare), and the groups live while a context
   or a handler's session does, so a re-prepare while
   a context lives keeps its booted Workers. ``InferenceThread::start`` creates each as a Wasm
   Worker (``src/platform/emscripten/em_worker.cpp``): Emscripten loads the module's glue into a
   module Worker on the same memory with a stack and a thread-local block of its own. Its first
   JavaScript imports the context's worker module (``anira_em_context_config_set_worker_module``,
   :js:class:`Context`'s ``workerModule``) and awaits the boot of the Worker's registry (the
   JavaScript engines' ``init``), then it enters ``run_loop``. While the run list holds no chunk it
   may start the loop parks on the wake word (``memory.atomic.wait32``, at most 5 ms at a time);
   every push and every stop notifies it, and it looks at the list on every wake. The realtime
   threads' count and ``ANIRA_THREADS_AUTO`` size the group as natively (the normal threads'
   ``ANIRA_THREADS_AUTO`` is ``ANIRA_THREADS_SHARED`` on the web: a Worker has no OS class to tell
   the groups apart, so the realtime threads run both groups' work), and
   ``anira_inference_thread_start`` starts a Worker for a user-driven thread. A Worker starts
   only once the main thread yields to its event loop: :js:meth:`Context.ready` waits for every
   Worker of the thread groups to be inside its loop (``anira_em_group_threads_in_loop``) and for
   one thread that takes REALTIME work (``anira_em_realtime_work_threads_in_loop``; under
   ``realtimeThreads: 0`` one of the page's own), with no time limit of its own, since the wait
   includes the engines' ``init`` and the model downloads in it. A Worker whose
   import of the worker module or whose engine's ``init`` fails records the failure in the shared
   memory (the first one wins: the module's URL, the engine's id and the error) and enters its
   loop all the same, so the thread groups' accounting stays as it is. :js:meth:`Context.ready`
   rejects with the record as soon as there is one (``anira_em_inference_thread_boot_failure``), a
   prepare of a session on the inference threads is refused with it (``ANIRA_ERROR_INVALID_STATE``),
   and a load of the failed engine on that Worker throws it instead of reaching the engine. The stop
   of the thread groups forgets the record, so a new context boots afresh. When the last context
   and session are gone the thread groups stop: each Worker leaves its loop and is terminated. A
   Worker still booting (loading the glue, importing the worker module, awaiting its engines'
   ``init``) is not terminated there, which a browser reports as an error: the stop cancels its
   boot, the Worker finishes it without entering the loop, and a main-thread timer frees its memory
   once it is done (one that never finishes is terminated after 10 s, its 4 MiB region left
   allocated). A cancelled boot records no failure.

The audio thread
   :js:meth:`InferenceHandler.createAudioNode` creates a Wasm Audio Worklet node
   (``anira_em_audio_node_create``, ``src/platform/emscripten/em_audio.cpp``). The first node of
   an audio context starts the context's worklet thread (Emscripten loads the glue into its
   AudioWorkletGlobalScope), a node of *n* AudioParams registers the processor
   ``anira-node-n`` once per context, and the render callback of every node is C
   (:doc:`audio_nodes`). It is the handler's driver thread: under inline execution it runs the
   inferences itself (:ref:`web-inline`).

The memory is shared, so a config, a handler, a ring or a tensor lives at one address in every
thread and a pointer crosses as a number. ``std::mutex`` is a real futex mutex across the
threads (the module links ``-pthread``); the audio thread never waits on one.

.. _web-registry:

The Scope Registry
------------------

What runs in JavaScript (a processor, an engine, the log) is reached through the trampolines of
``anira/anira_em.h``: a JavaScript processor or engine is a C descriptor whose slots are trampolines
compiled into anira. Each calls the registry of the scope that runs the C call,
``globalThis[Symbol.for('anira.registry')]``, with the instance's ``Module``, the processor's or
engine's key, the ``anira_phase`` and two pointers. The key is :js:func:`~registry.keyOf` of the
name (the 32-bit FNV-1a hash of its UTF-16 code units), the same in every scope; a registry refuses
to define a second name whose key is taken, with an error naming both: a processor defined under one
name on the main thread and in the worklet is one processor with one instance per scope, built over
the scope's ``env`` (its bindings and its ``Module``). :js:func:`~registry.defineProcessor` and
:js:func:`~registry.defineEngine` install the registry.

A hook that throws is caught in the trampoline and reported on the console (rate-limited); the
call fails the usual way (zeros, the real-time error latched). No JavaScript exception unwinds
through a C frame. A hook that answers with a status (an engine's ``process``; a processor's
``preProcess``, ``postProcess``, ``beforeInference``, ``afterInference``, ``prepare`` and ``init``)
and returns a Promise (an ``async`` method, also one that never awaits) fails its call the same
way: the C call returns before the Promise settles, so anira cannot wait for it, and the registry
answers the status a throw gets, ``ANIRA_ERROR_ENGINE`` for the engine's ``process`` and
``ANIRA_ERROR_UNKNOWN`` for a processor's phase. The first such Promise of a method in a scope logs
one Error record (``anira.web``) naming the engine or the processor and the method, once for the
scope's life, through the real-time queue, which the page's ``drainLog`` delivers from every scope.
A hook that returns nothing (``reset``, ``unprepare``, ``release``) has no status to fail, and its
Promise is not read. Asynchronous JavaScript callbacks come in M4 of the 3.0 roadmap
(:ref:`web-realms`); an engine's ``init``, which the Worker awaits before its loop, may be
asynchronous already.

Where Each Phase Runs
---------------------

.. list-table::
   :header-rows: 1

   * - Phase
     - Scope
   * - processor ``preProcess``, ``postProcess``, ``reset`` (Hard contract)
     - the audio worklet (a ``workletModules`` module of
       :js:meth:`InferenceHandler.createAudioNode`)
   * - processor ``beforeInference``, ``afterInference``; engine ``init``, ``load`` and a loaded
       model's ``process``, ``reset``, ``destroy``
     - the inference Workers (the context's ``workerModule``)
   * - processor ``beforeInference``, ``afterInference`` under inline execution (a JavaScript
       engine never runs inline)
     - the audio worklet, and the main thread for the warm-up pass inside ``prepare``
   * - processor ``init``, ``prepare``, ``unprepare``, ``release``; engine ``query``
     - the main thread

A processor whose phases span scopes is one module imported in each:
``web/examples/processor-and-engine/gain-processor.ts`` allocates its per-handler memory in ``prepare`` on the main
thread and reads it in ``preProcess`` in the worklet, through the ``prepared`` pointer.

.. _web-inline:

Where the Inferences Run
------------------------

A Hard contract's ``execution`` (:ref:`usage-execution`) decides it on the web as natively, with
one refusal and without hybrid:

``ANIRA_EXECUTION_WORKER``
   On the inference Workers: the render callback hands each chunk to them and collects it in a
   later quantum.
``ANIRA_EXECUTION_INLINE``
   In the audio node's render callback, on the audio thread: the quantum that completes a hop runs
   its inferences inside its ``anira_handler_process_multi``, on an executor of the handler's own,
   and delivers its own block, so the latency drops the queue term (hop 512 under a quantum of 128:
   384 samples) and the node never waits, live or offline. No Worker takes part: a context without
   realtime threads (``realtimeThreads: 0``) streams it, and its prepare runs the warm-up pass on
   the main thread inside ``prepare``, without :js:meth:`Context.ready` (the pass's figure stands in
   for the audio thread's). Only an engine that is code of the module runs there: the built-in ONNX
   Runtime engine, the module's only built-in engine, and a C engine compiled into the module. A
   JavaScript engine lives in the Workers' realms alone (#259): a forced inline over one is refused
   at prepare with ``ANIRA_ERROR_NOT_SUPPORTED`` naming the engine, and so is
   :js:meth:`InferenceHandler.addVariant` of such a variant on an inline handler. A JavaScript
   processor is allowed: its ``preProcess`` and ``postProcess`` run in the worklet as under worker,
   and its ``beforeInference`` and ``afterInference`` run there too, and on the main thread for the
   pass, so a processor that fills them is defined in a ``workletModules`` module and on the main
   thread, and promises both phases (``realtimePhases``).
``ANIRA_EXECUTION_AUTO`` (the default)
   Inline where every plan's engine and every filled inference hook promise real-time safety
   (``ANIRA_ENGINE_FLAG_REALTIME_SAFE``, ``realtimePhases``) and every plan's inline load is below
   the driver ratio, worker otherwise. A JavaScript engine never counts as promising, whatever
   flags :js:meth:`Pipeline.addEngine` declared, and no built-in engine promises, so the default
   runs worker on the web unless every plan runs on a C engine of the module that promises it.
``ANIRA_EXECUTION_HYBRID``
   Refused at prepare with ``ANIRA_ERROR_NOT_SUPPORTED``: its helpers would be Wasm Workers
   sharing a quantum with the audio worklet.

:js:meth:`InferenceHandler.getExecution` and every plan row's ``execution`` say what the prepare
resolved. Every wait of the driver thread (the audio thread, or the main thread inside a prepare)
spins, also under a ``driverWait`` of ``ANIRA_WAIT_BLOCKING`` (:ref:`usage-driver-wait`); an
inline quantum never waits. The worklet's stack is 512 KiB, and what an engine of the module does
on the audio thread beyond the browser test (``web/test/browser/inline.html``: the built-in ONNX
Runtime engine on the bundled gain model, in Chromium and Firefox, through an
``OfflineAudioContext``) is not measured: an inference that outlasts the quantum's period is the
audio thread's overrun, which no miss policy fills.

.. _web-realms:

What an Inference Worker and the Worklet Can See
------------------------------------------------

Every inference Worker and the AudioWorkletGlobalScope is a JavaScript realm of its own: its own
globals, its own module graph, its own instance of the module's glue. Only the WebAssembly memory
is shared. No closure, object or class of the main thread reaches a Worker or the worklet, so a
processor or an engine is defined in the realm that runs it, by the module that realm imports (the
context's worker module, a ``workletModules`` module), and *N* inference threads build *N*
instances of each engine: up to *N* loads of each model, one in every Worker that runs it.

A Worker runs the engines' ``init`` (which may be asynchronous: a fetch, a runtime to
instantiate) and then enters the C loop, which blocks: it parks on ``memory.atomic.wait32`` while
the run list holds nothing for it and calls ``process`` synchronously when work arrives. From then
until the stop the Worker's event loop never runs again: no promise continuation, no
``onmessage``, no ``setTimeout`` and no ``fetch`` completion. ``process`` is therefore
synchronous; ``init`` may be ``async``. A ``process``, or a processor's phase that answers with a
status, that returns a Promise fails its call (:ref:`the scope registry <web-registry>`).

Once the Workers run, what reaches a processor or an engine is what the shared memory carries:

* the model's Static inputs (``setStaticInput``, an AudioParam of the node), stored in the
  handler from the thread that has the value;
* a processor's ``prepared`` pointer, written by its ``prepare`` on the main thread and read by
  every phase in every realm;
* an engine's model entry, read by anira's load on the main thread and handed to the engine's
  ``load`` in each Worker that runs the model (``info.modelBytes``: the bytes the config's loader
  attached, a view of the shared memory; :ref:`web-engine-loaded`);
* a block of the page's own in the WebAssembly heap (``anira.module._malloc``), coordinated with
  ``Atomics``.

A running inference Worker takes no ``postMessage``. The worklet realm has no ``fetch`` and no
``performance`` (``createAudioNode`` loads a polyfill of ``performance.now`` for the module's
clock).

.. warning::
   **Asynchronous engines are not supported.** An inference that completes as a promise cannot
   run in ``process``: onnxruntime-web's ``session.run()``, a WebGPU readback (``mapAsync``),
   tfjs's ``data()``. A ``process`` that returns a Promise fails every inference with
   ``ANIRA_ERROR_ENGINE``, also an ``async`` one that wrote its outputs before it returned.
   Asynchronous JavaScript callbacks, these engines and WebGPU in the browser among them, come in
   M4 of the 3.0 roadmap.

The Memory and Its Views
------------------------

The memory grows (:ref:`the memory <web-memory>`: 128 MiB to begin with, up to 2 GiB), and any
thread's malloc may grow it: in practice the main thread's, where handlers are created and
prepared; the audio path in C allocates nothing, so the audio thread never grows it. A growth
gives the shared memory a new, longer ``SharedArrayBuffer``, and every realm reads the heap
through typed-array views it made over the old one, which cover the old length only. Each realm
rebuilds its own:

* Emscripten's glue, built with ``-pthread`` and growth, checks its views at every heap access
  of its own (``growMemViews()``; the worklet's ``process()`` re-creates its output views when
  the buffer changed) and with them the instance's ``Module.HEAP*``;
* the package's code reads the heap through ``heap(module)`` of the bindings, which compares the
  views' buffer with ``memory.buffer`` and rebuilds the seven views once after a growth. The
  generated bindings call it at every access, the typed layer's classes too, and the processor and
  engine trampolines before every call into a JavaScript processor or engine, so a processor's or an
  engine's ``module.HEAPF32`` is current for the memory that existed when its call began. The
  rebuild is a small JavaScript allocation, at most once per realm and growth: on the audio
  thread, in a JavaScript processor's realm, the first call after a growth makes it.

``heap`` needs the realm's memory: the main thread's ``Module.wasmMemory`` is the memory
:js:meth:`Anira.create` passed, and anira's boot of an inference Worker and of the worklet sets the
realm's (their ``Module`` starts without it; ``wasmMemory`` is a runtime export of the module, so a
Debug build's assertions leave the property writable there). Pointers handed across realms are
offsets, valid in every realm; a view kept across calls (an engine's ``model.bytes``, a
``Float32Array`` a processor built in its ``prepare``) stays valid for the memory it covers, and one
made over memory that existed then needs no rebuild.

The Bindings
------------

``web/src/abi/bindings.ts`` is generated by ``tools/abi/gen.py`` from ``abi/anira.yml``: the
class :js:class:`AniraBindings`, one method per entry point under its C name, derived from the
registry's types, so no hand-written wrapper can drift from the ABI. A string crosses as a JS
string, the out parameters are returned, the ``anira_error`` is made on the stack and a failed
status throws an :js:class:`AniraError`. The entries the registry marks ``ts_returns_status``
(the three selection entries of a handler and ``anira_handler_rt_error``) return their status
instead, as the C entry does: their caller reads it, a Worker or the worklet included, and a
refused call allocates no ``Error``. Records are read through the generated offsets of
``abi/layout.ts``; the enums and defines are ``abi/enums.ts``. The classes of the package
(:js:class:`Context`, :js:class:`Pipeline`, ...) are a few lines each over these methods; the
four members of :js:class:`InferenceHandler` over the marked entries hand that status on.

Lifecycle and Cleanup
---------------------

C objects are freed by their ``destroy``, never by the garbage collector. Tear down in the
reverse order: the audio nodes (their render callbacks stop calling the handler), the handlers,
the configs, the contexts (the last one stops the thread groups). A context and a pipeline may be
destroyed while their handlers live: a handler holds what it needs.
