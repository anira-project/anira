Architecture
============

How anira runs a model behind the API of the guides. The internals named here (the session, the
chunk pool, the run list, the executors) are private (``src/``) and may change in any release. The
design record is ``docs/anira-v3-architecture.md`` in the repository.

.. code-block:: text

     anira_handler (anira::InferenceHandler) ----------> anira_context (anira::Context)
       | created from an anira_pipeline:                    a view of the process-wide core:
       |   the inference stage (model config, candidates),  inference threads, run list,
       |   at most one processor, custom engines            log queue, loaded-model pool
       v
     session (private): rings, chunk pool, latency, plan table
       |  per hop: a chunk, pushed onto the session's ring on the core's run list
       v
     inference thread: state bind, before_inference, edge, engine, edge, after_inference
       |
       v
     engine: ONNX Runtime, LibTorch, LiteRT / TFLite, ExecuTorch, or a registered engine

The handler, the context, the pipeline and the engines are reachable from C11 through
``anira/abi/``; ``anira/anira.hpp`` is a header-only C++20 face over those entries, and the
TypeScript package another (:doc:`web-api/architecture`).

One chunk
---------

A *chunk* is one inference's worth of data: one hop of every Streamed tensor, the Static values,
the State pair. Its life, under a Hard contract:

1. **Driver thread** (the host's audio callback): the Hard entry copies the host block into the
   input rings. Once a ring holds a hop, a chunk of the handler's pool is formed: the Static inputs
   are materialised, ``pre_process`` (the processor's or anira's default) moves the hop into the
   model tensors, and the chunk is stamped with the selected plan and its deadline
   (:ref:`latency-deadline`) and pushed onto the session's ring of the run list (below). Nothing
   here allocates, locks or waits; the call reads the monotonic clock once, when it pushes its
   first chunk, to date the deadlines.
2. **Inference thread:** it takes the chunk from the run list, binds the State pair, runs
   ``before_inference``, crosses the edge into the engine's domain, runs the engine on a free
   instance of the loaded model (an exclusive handler's chunk: on the executor its prepare built),
   crosses back, runs ``after_inference`` and flips the State pair.
3. **Driver thread, a later callback:** completed chunks are collected in order; ``post_process``
   pushes each output hop into its ring and the Static outputs are captured. The host pops its
   block from the output rings, at the stream's latency (:doc:`latency`). A block whose chunk has
   not completed is a miss, filled by the contract's miss policy.

The pool of chunks is sized at prepare from the latency's closed form (twice the chunks the stream
keeps in flight, so a wait-free ``reset`` never runs short; :doc:`latency`, *Inference slots*).
Under an Async contract every phase of a job runs on an inference thread, on a chunk of a pool
of ``parallel`` chunks that the job claims when a thread takes it; its tensors are bound in place
or staged into the chunk's storage (:ref:`usage-async`).

The plan table
--------------

A session holds one *plan slot* per plan: the loaded model and the session's prepared handle over
it. The plans of every model variant of the inference stage are slots of the one table, and one
stream runs them all (:ref:`usage-variants`).

- **A chunk carries its plan.** When the driver thread forms a chunk it stamps the selected plan on
  it: the index, the slot, and copies of what the later phases report (the variant, the engine and
  the provider). The inference thread and every later phase read the chunk, never the table, so a
  chunk in flight finishes on the plan it was formed on whatever is selected or removed meanwhile.
- **A slot counts the chunks that need it.** The count goes up at the stamp and down when an
  inference thread is done with the chunk. It does not depend on the driver thread collecting the
  result, so a stopped transport holds no slot.
- **The table is a published snapshot.** The session publishes its table through an RCU
  (``thl::RCU`` of the private tanh-lib copy). An entry of the driver thread that can form a chunk
  reads it through the table's one reader slot, held until the entry returns, and stamps every
  chunk of the call from that one version; reading allocates nothing and locks nothing. A control
  thread publishes a new table when a variant is added or removed and waits for the reader that
  was out. The handler's plan rows are published the same way for the three selection entries,
  with a reader slot of their own, so neither group holds the other up. An entry that finds its
  group's slot held returns ``ANIRA_ERROR_CONCURRENT_CALL``: from a selection entry a legal
  overlap (the caller calls again), from a driver entry a second driver thread, which the thread
  contract forbids.
- **The control lock.** One mutex per handler serialises ``prepare``, ``add_variant``,
  ``remove_variant`` and ``destroy``. No real-time path takes it.

An add publishes the session's table first and the rows second, a removal the rows first and the
table second, so every index a thread can select has a slot in the table the driver thread reads.

Threads
-------

- **The driver thread** is the host's. The bare Hard entries are ``ANIRA_NONBLOCKING`` and talk to
  the inference threads through lock-free queues and atomics. anira makes the driver thread wait
  only where the host asks for it: a ``_wait`` twin, and ``process`` / ``pop_data`` under a
  ``driver_ratio`` above 0, which wait that share of the block for its inference
  (:ref:`usage-ratio-wait`). Under the context's default ``ANIRA_WAIT_BLOCKING`` a call that
  pushes chunks to the run list also wakes the inference threads asleep on their group's
  semaphore, once, with a system call made only while one sleeps there (on Apple platforms one
  ``semaphore_signal`` per thread woken); under ``ANIRA_WAIT_SPIN_BACKOFF`` it makes none. A call
  that hands chunks to the inference threads reads the monotonic clock once, to date their
  deadlines; an inline call reads none.
- **The inference threads** are the core's two thread groups, one per process for every handler of
  this copy of anira (:ref:`usage-thread-groups`): the realtime threads (``anira-realtime``) run
  every Hard handler's work, the normal threads (``anira-normal``) the Async contract's background
  jobs. A group is sized by the live contexts (``ANIRA_THREADS_AUTO``: half the hardware threads, at
  least one; a later context's prepare grows it, nothing shrinks it while it runs), started with the
  first handler whose work it runs (its threads start at the first prepare) and joined when the last
  handler is destroyed. A host may bring its own (``anira_inference_thread_create``, declaring the
  classes each serves) instead. Natively the realtime threads run at real-time priority where the
  system grants it, on macOS and iOS under the Mach time-constraint policy
  (:ref:`usage-thread-scheduling`). That OS priority is the group's thread policy alone: a handler's
  scheduling priority orders the run list and never reaches the kernel (:doc:`scheduling`). On the
  web the inference threads are Wasm Workers (:doc:`web-api/architecture`).
- **The log drain thread** (``anira-log``, low priority) delivers the real-time log records,
  natively by default; under ``ANIRA_LOG_DRAIN_MANUAL`` and on the web the host pumps
  ``anira_drain_log`` instead (:doc:`logging`).

How an idle inference thread waits is its thread group's idle wait
(``context.realtime_idle_wait(wait)``, ``anira_context_config_set_realtime_idle_wait``; the normal
threads' beside it), and only that: how the driver thread waits for a result is the Hard contract's
``driver_wait`` (:ref:`usage-driver-wait`), and the two combine freely.

- ``ANIRA_WAIT_BLOCKING`` (the default natively) spins through the backoff schedule's immediate
  and paused looks (:ref:`usage-backoff`; a few microseconds, no sleep), then sleeps on its
  group's semaphore, which counts the chunks on the run list that may start now: a call that
  pushes such chunks wakes the threads asleep there once (one bounded, non-blocking signal, a
  system call on the pushing thread, on Apple platforms one ``semaphore_signal`` per thread
  woken, the kind audio servers issue every cycle, outside RealtimeSanitizer's scope), as does a
  thread that gives back an instance, or lets a held session go, that a chunk was waiting for; a
  chunk that comes right behind the last one is taken in the spin. Almost no idle CPU (a wake-up
  every 5 ms that looks for a stop). The driver thread's ``BLOCKING`` wait for a result is the same
  wait: the spin on the result's completion word, then its semaphore.
- ``ANIRA_WAIT_SPIN_BACKOFF`` (the default on WebAssembly) looks at the run list with the backoff:
  the same spin, then sleeps from 10 µs doubling to 100 µs: a push signals nothing, so the
  driver thread makes no system call, at the cost of wake-ups while idle. On Windows, where a
  sleep would end at the next tick of the system's timer (15.6 ms), each inference thread sleeps
  on a high-resolution timer of its own (Windows 10 1803 and later), which ends within about half
  a millisecond of the sleep's time.

For models whose inference dominates the round trip the two have the same throughput:
``BLOCKING`` removes the idle CPU and power; choose ``SPIN_BACKOFF`` to keep the driver thread
free of system calls. On WebAssembly an idle Worker parks on the core's wake word under either
strategy (a ``BLOCKING`` that is set is coerced to ``SPIN_BACKOFF`` with a warning).

Instances and dispatch
----------------------

Every session whose inferences run on the inference threads (worker and hybrid execution) is on
the core's *run list* from its prepare to its release: a ring of references to its chunks, sized
at prepare for its whole chunk pool, onto which the driver thread pushes each chunk it forms for
the inference threads. The list is a published snapshot, so an inference thread reads it without
a lock. A thread picks the chunk it starts next among the sessions whose next chunk may start now:
the session of the highest priority first (the handler's ``REALTIME`` value,
:ref:`usage-contract-options`; ``AUTO`` resolves to 80 for every Hard handler), then the one whose
chunk is due first (:ref:`latency-deadline`), then the sessions in turn; a session's own chunks
start in the order it formed them. So under overload a higher-priority handler goes first, and a
hop-64 session's chunks that are due first are taken before a hop-4096 session's chunk even if
that one was pushed earlier. anira never interrupts a running chunk. A chunk whose block its call
already missed, of a stateless session under worker execution whose outputs all stream and whose
processor fills no phase after ``pre_process``, is passed over when a thread takes it: it
completes as zeros without running, since the catch-up discards its samples anyway
(:doc:`latency`, *When the inference does not keep up*). :doc:`scheduling` has the order from a
host's side: the classes and their defaults, its two differences from ``SCHED_FIFO``
(:ref:`scheduling-sched-fifo`), a chunk's deadline with an example, what the order does under
overload, and what it costs.

A stateless model runs on the *instances* of its loaded model, one inference at a time on each,
shared by every handler that runs the model. ``max_instances`` is their ceiling: by default
(``ANIRA_INSTANCES_AUTO``) the thread count of the group that runs the handler's work (the realtime
threads for a Hard handler, the normal threads under a realtime ``SHARED``,
:ref:`usage-thread-groups`), at least 1 and 1 when the host brings its own threads; an explicit
count is clamped to that group's size. A group that grows later leaves the count as it was. Each
instance is a full copy of the model in memory, and fewer instances can mean more latency
(:doc:`latency`). An inference thread claims a free instance of a chunk's model before it takes the
chunk; a chunk whose model has no free instance stays on its session's ring, and the thread takes
another session's chunk meanwhile, so one busy model never holds up another. The thread that gives
an instance back looks at the run list and wakes a thread for a chunk that may start then, without
polling. A release, a destroy or a prepare takes the session off the run list, completes the chunks
left on its ring as zeros and then waits for its chunks in flight, and nothing more: no other
session's work is touched.

A stateful model (``ANIRA_MODEL_STATEFUL``, or a declared State pair) has no shared instance: each
of its handlers is *exclusive*, its inferences run one at a time and in submission order on what
the handler's own prepare built. On the inference threads the run list holds such a session while
one of its chunks runs, and a pick passes over it until the thread that holds it lets go. That
thread then looks at the whole run list, as one that gives an instance back does, and wakes a
thread for any chunk that may start: also for one whose wake-up its own pick used up, when a
chunk was pushed while the pick held its session, or while another pick read the list.

What one load shares
--------------------

A *loaded model* is pooled per process: two handlers on the same engine object, an equal model
configuration resolved to equal tensors, the same provider and provider options share one load.
An *executor* is what one call runs on (a session, an interpreter, a method) and owns everything
with run-time state; a load shares only what is immutable during a run:

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * - Engine
     - Shared by the load
     - Per executor
   * - ONNX Runtime
     - the session options, over the engine's one environment per process (on the web with a
       global thread pool of one thread)
     - one ``Ort::Session`` (its own allocator)
   * - LibTorch
     - the record and the binding tables
     - one TorchScript module with its own copy of the weights
   * - TensorFlow Lite
     - the parsed ``TfLiteModel`` and the options
     - one interpreter with its signature runner
   * - LiteRT
     - the model and the compilation options, over the engine's one environment
     - one compiled model with its buffers
   * - ExecuTorch
     - the data loader and the parsed ``Program``
     - one ``Module`` with its loaded method; XNNPACK gets a workspace per delegate instance and no
       process-wide weight cache (a workspace and an unpacked copy of the weights per executor), and
       every call runs inline on the inference thread

Each engine makes the executors of the shared instances at load and one more for a handler whose
prepare asks for an executor of its own (``ANIRA_PREPARE_OWN_EXECUTOR``: a stateful handler
in this release, beside ``ANIRA_PREPARE_EXCLUSIVE``, which says only that its inferences run one at
a time and in order with a reset at every stream start), never one of the shared instances; a call
carrying ``ANIRA_ENGINE_CALL_OWN_EXECUTOR`` runs on it, every other call on the shared instance it
names. Each warms every executor it makes up over its own scratch (one inference at the template's
extents, LibTorch's two, and one more at the smallest extents for a model whose calls vary in
length, which also checks at load that the model runs them), so none is handed out cold. A registered engine should draw the
same line between its ``Loaded`` and its ``Prepared`` (:doc:`custom_engines`).
