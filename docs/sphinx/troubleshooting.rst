Troubleshooting & FAQ
=====================

Questions
---------

Which platforms are supported?
   macOS, Linux and Windows (x86_64 and arm64), Android, iOS, and the browser through WebAssembly
   (:doc:`web-api/index`). The engines each platform ships are in README's platform table
   (:doc:`getting_started`).

Which engines are supported?
   ONNX Runtime, LibTorch, LiteRT (or the legacy TensorFlow Lite runtime, mutually exclusive with
   it) and ExecuTorch, plus any engine you register (:doc:`custom_engines`), and on the web the
   ONNX Runtime Web engine.

How does anira stay real-time safe?
   The ``ANIRA_NONBLOCKING`` entries never allocate or lock: the driver thread copies into and out
   of preallocated rings, runs the processor's ``pre_process`` / ``post_process`` (which must keep
   the processor's real-time promise) and enqueues chunks into a lock-free queue. Under worker
   execution, what ``auto`` chooses for every built-in engine, the inferences run on the context's
   inference threads, one pool per process for every handler (:ref:`usage-execution` for inline
   and hybrid). The driver thread waits only where the host asks for it: in a ``_wait`` twin, and
   in ``process`` / ``pop_data`` under a ``driver_ratio`` above 0 (:ref:`usage-ratio-wait`). Under
   the context's default ``ANIRA_WAIT_BLOCKING`` a call that hands sleeping inference threads work
   wakes them with one system call (on Apple platforms one ``semaphore_signal`` per thread woken);
   ``ANIRA_WAIT_SPIN_BACKOFF`` makes none (:doc:`architecture`).

What latency can I get?
   The figure anira computes from the host blocks, the model, the contract's inference budget and
   driver ratio, and the instance count (:doc:`latency`); a declared latency replaces it. Under a
   driver ratio above 0 the ordinary entries can collect a result in the callback that submitted it,
   at the price of waiting on the audio thread (:ref:`usage-ratio-wait`).

Can I run several models at once?
   Yes: one handler per model. All handlers of a process share the one inference pool.

Is anira free and open source?
   Yes, under the Apache-2.0 license.

Troubleshooting
---------------

Compilation Issues
~~~~~~~~~~~~~~~~~~

Engines fail to download or configure
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Turn off what you do not need (``-DANIRA_WITH_LIBTORCH=OFF``, ``-DANIRA_WITH_ONNXRUNTIME=OFF``,
``-DANIRA_WITH_LITERT=OFF``, ``-DANIRA_WITH_EXECUTORCH=OFF``; the legacy TensorFlow Lite engine,
``ANIRA_WITH_TFLITE``, is off by default and needs LiteRT off), point an engine at a prebuilt tree
with ``-DANIRA_<ENGINE>_ROOTDIR=/path`` (``include/`` and ``lib/``), or build offline with
``-DANIRA_BACKENDS_SKIP_REMOTE_CHECK=ON`` (README, *C++ Build Options*). An engine that does not
ship the linkage of the build (LibTorch in a static build, ExecuTorch in a shared one) is disabled
with a warning.

Compiler errors about the C++ standard
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

anira and ``anira/anira.hpp`` need C++20; the C headers compile as C11 and C++17.

Runtime Issues
~~~~~~~~~~~~~~

Audio Glitches or Dropouts
^^^^^^^^^^^^^^^^^^^^^^^^^^

**Issue**: Audio processing experiences dropouts or glitches during inference.

**Solutions**:
    1. Read the plan's verdict (the plan report, logged at prepare; :ref:`usage-plan-report`): a ``MARGINAL`` or ``NOT_REALTIME`` plan does not keep up on this machine (below).
    2. Pin an explicit budget above the measured one (``anira::Hard::budget``, ``"budget": {"ms": x}`` in the contract file): more latency, more headroom for load the warm-up could not see.
    3. Reduce the complexity of your neural network model
    4. Increase audio buffer size (though this increases latency)
    5. Check if other processes are consuming CPU resources
    6. Use the benchmark fixture of ``examples/benchmark/fixture/`` (:doc:`benchmarking`) to identify performance bottlenecks

``ANIRA_MISSED`` from a Hard entry, or ``anira_handler_rt_error`` reporting ``ANIRA_ERROR_CAPACITY``, tells the two kinds apart: a missed block (an inference late for its block) and a dropped hop (every inference slot busy, the hop never inferred). Both are filled by the contract's miss policy at their own stream positions, a late result is discarded and never delivered, and the output returns to exactly the reported latency by itself once the inferences keep up again (:doc:`latency`, *When the inference does not keep up*). A host that pops faster than it pushes keeps missing: every sample that arrives is late for a pop it already made.

A model too slow for the stream
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Not an error (one exception: an inline execution of a flexible window whose calls cannot fit
their period is ``ANIRA_ERROR_NOT_SUPPORTED``, :ref:`usage-flexible-windows`): the prepare
succeeds, the plan's ``rt_verdict`` reads ``ANIRA_RT_NOT_REALTIME``, a Warning says so, the
session is sized for one host block's burst and the stream misses blocks under the miss policy.
Hold the plan and ask the user ("Try nonetheless", :ref:`usage-plan-report`), or pick another
engine or provider, a smaller model, a larger block. An offline render is never held.

Prepare refuses a flexible window with ``ANIRA_ERROR_NOT_SUPPORTED``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A flexible window (``window_min < window_max`` on a dynamic Time axis, or no window on one, which
derives ``[1, unbounded]``) promises that the model runs any legal length per call, and the message
names the tensor and what each plan's engine lacks (:ref:`usage-flexible-windows`):

- "an engine without per-call lengths (``ANIRA_ENGINE_FLAG_DYNAMIC_TIME``)": a registered engine
  without the flag, or a built-in engine on another provider than the CPU or under WebAssembly.
  Declare a fixed window, ``window_min = window_max``, at the length the model runs.
- "does not promise to run a new length without allocating (``ANIRA_ENGINE_FLAG_REALTIME_SAFE``)":
  a forced inline or hybrid execution runs the lengths on the driver thread. Run worker execution
  (or leave ``auto``, which does), or declare a fixed window.
- "a call of the host block of N samples of the anchor runs up to ... beyond its period": under a
  forced inline execution a call's windows cannot fit the call's period at that block. Run worker
  execution, whose latency counts the calls an inference takes, or, where the host's blocks never
  get that small, declare its true ``host_block_min``.

Up to 3.0.0-alpha.4 a flexible window ran one pinned length on any engine; such a model now needs
one of the above.

Prepare fails with ``ANIRA_ERROR_INVALID_STATE`` about the warm-up
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The contract's warm-up pass (the default) runs on the inference threads, so a prepare needs one in
its loop. Natively that is a context of ``threads(0)`` with no thread started: start an
:cpp:class:`anira::InferenceThread` (``anira_inference_thread_start`` returns once it is in its loop)
or run ``run_loop`` on a thread of your own before the prepare. On the web it is a prepare before
``await context.ready()``. The same status names a pass inference that did not complete within 10 s.
An explicit budget with ``ANIRA_WARMUP_NONE`` needs no thread (:ref:`usage-budget-warmup`).

Missed blocks right after a JUCE standalone starts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A JUCE standalone logs a few ``Missing samples`` warnings at start-up, then runs clean. Its
wrapper starts the audio device before ``AudioProcessorPlayer::setProcessor`` calls
``prepareToPlay`` under the lock the audio callback takes, so the first ``processBlock`` calls
arrive back to back after the prepare and outrun the first inferences. Plugin hosts resume at their
real-time pace and do not show it. Nothing to do: the stream stays time-aligned. When you chain
handlers by hand (one's ``pop_data`` into another's ``push_data``), treat a pop that returns
``ANIRA_MISSED`` like a delivered block, or the chain stays out of step.

A model does not load
^^^^^^^^^^^^^^^^^^^^^

The status and message name the engine, the path and the engine's own text (:doc:`logging`).
Check that the file exists (a path in a model file resolves relative to that file), that its format
is the entry's engine's, and that the tensor specs match the export's shapes; the plan report says
how each slot was bound. Try another engine or provider. The minimal-inference examples run a file
on an engine without anira (:doc:`examples`).

``wait strategy mismatch`` in the log
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All handlers of a process share one pool, which waits with the strategy of the first context; a
later context asking for another one is ignored with this warning. The results are the same, but
the idle-CPU and pickup behaviour stays the first context's. Use one wait strategy in every
context config and context file of the process. How the driver thread waits is each handler's own
(the contract's ``driver_wait``, :ref:`usage-driver-wait`) and is not part of this.

Thread priority fails on Linux
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Allow real-time priorities for your user in ``/etc/security/limits.conf`` and log in again:

.. code-block:: text

    your_username - rtprio 99

The time-constraint policy is refused on macOS or iOS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A Warning of group ``thl.thread`` names the refused values. The inference threads run at
``QOS_CLASS_USER_INTERACTIVE`` then, and a job that is ready can wait for a core behind any
real-time thread. A virtual machine may refuse the policy (:ref:`usage-thread-scheduling`).

Wrong output or crashes
^^^^^^^^^^^^^^^^^^^^^^^

Check the tensor specs and the bindings in the plan report against the export, the processor
against the hop rule (:doc:`custom_preprocessing`), and the same model on another engine.

The log is empty, or a record is missing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

anira hands a failure back to the caller and does not log it; the log carries what nobody could
receive and the real-time refusals (:doc:`logging`).

- Two switches, both off by default: ``ANIRA_LOG_FLAG_TRACE_FAILURES`` on the context config logs
  every failed status too, and a sink of your own (``anira_log_fn``,
  ``anira::ContextConfig::log_sink``) receives every record, to keep the last ones for your crash
  handler.
- Real-time records wait in a queue for the drain thread (10 ms by default) or a failing
  control-path call, and anira installs no crash handler: a crash inside that window loses them.
  Lower ``drain_interval_ms`` in a debug build, or pump ``anira_drain_log`` from your crash handler
  if your sink is async-signal-safe. On the web the page pumps ``anira.drainLog()``.
- Where the records go on each platform: :doc:`logging`, *Sinks*.

Plugins
~~~~~~~

A plugin that crashes inside one host, a host that ships its own engine runtime or tanh-lib, and a
crash when the host unloads the plugin: :doc:`plugins`.

.. note::
    If a problem remains, file an issue on `GitHub <https://github.com/anira-project/anira/issues>`_.
