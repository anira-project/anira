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
   the processor's real-time promise) and pushes chunks onto its session's lock-free ring of the
   run list. Under worker
   execution, what ``auto`` chooses for every built-in engine, the inferences run on the context's
   inference threads, two thread groups per process shared by every handler (:ref:`usage-execution`
   for inline and hybrid). The driver thread waits only where the host asks for it: in a ``_wait``
   twin, and in ``process`` / ``pop_data`` under a ``driver_ratio`` above 0
   (:ref:`usage-ratio-wait`). Under the context's default ``ANIRA_WAIT_BLOCKING`` a call that hands
   sleeping inference threads work wakes them with one system call (on Apple platforms one
   ``semaphore_signal`` per thread woken); ``ANIRA_WAIT_SPIN_BACKOFF`` makes none
   (:doc:`architecture`).

What latency can I get?
   The figure anira computes from the host blocks, the model, the contract's inference budget and
   driver ratio, and the instance count (:doc:`latency`); a declared latency replaces it. Under a
   driver ratio above 0 the ordinary entries can collect a result in the callback that submitted it,
   at the price of waiting on the audio thread (:ref:`usage-ratio-wait`).

Can I run several models at once?
   Yes: one handler per model. All handlers of a process share the two thread groups
   (:ref:`usage-thread-groups`).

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

``ANIRA_MISSED`` from a Hard entry, or ``anira_handler_rt_error`` reporting ``ANIRA_ERROR_CAPACITY``, tells the two kinds apart: a missed block (an inference late for its block) and a dropped hop (every inference slot busy, the hop never inferred). Both are filled by the contract's miss policy at their own stream positions, a late result is discarded and never delivered (an inference that has not started when its block is missed is passed over, not run, for a stateless model whose outputs all stream, under worker execution, without a processor that fills a phase after ``pre_process``), and the output returns to exactly the reported latency by itself once the inferences keep up again (:doc:`latency`, *When the inference does not keep up*). A host that pops faster than it pushes keeps missing: every sample that arrives is late for a pop it already made.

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

Up to 3.0.0-alpha.5 a flexible window ran one pinned length on any engine; such a model now needs
one of the above.

Prepare fails with ``ANIRA_ERROR_INVALID_STATE`` about the warm-up
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The contract's warm-up pass (the default) runs on the inference threads, so a prepare needs one in
its loop. Natively that is a context of ``realtime_threads(0)`` with no thread started: start an
:cpp:class:`anira::InferenceThread` of the REALTIME class (``ANIRA_THREAD_REALTIME``;
``anira_inference_thread_start`` returns once it is in its loop) or run ``run_loop`` on a thread of
your own before the prepare. A thread of ``ANIRA_THREAD_NORMAL`` alone does not count: it takes no
Hard handler's work unless the realtime threads are ``ANIRA_THREADS_SHARED``. On the web it is a
prepare before ``await context.ready()``. For a Hard handler the same status names a pass
inference that did not complete within 10 s. An Async contract with a deadline warms up on the
threads that take its class of work (:ref:`usage-job-warm-up`): a NORMAL handler's on a thread
of ``ANIRA_THREAD_NORMAL`` in its loop (or, where none serves NORMAL work alone, on the realtime
threads); its pass has no time limit and fails only when no thread in its loop would take its
next inference by the semaphore rule (the threads left their loops, or a thread of
``ANIRA_THREAD_NORMAL`` alone was made or destroyed meanwhile). On the
web it also refuses a prepare after an inference Worker failed its boot: the message names the
worker module, the JavaScript engine whose ``init`` failed and the error, and
:js:meth:`Context.ready` rejected with it already. Fix the cause (often a model download the
engine's ``init`` makes), destroy the context and create a new one. An explicit budget with
``ANIRA_WARMUP_NONE`` needs no thread (:ref:`usage-budget-warmup`).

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

``idle wait mismatch`` or ``thread group mismatch`` in the log
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All handlers of a process share the two thread groups (:ref:`usage-thread-groups`). Which group is
``ANIRA_THREADS_SHARED`` and how each group's idle threads wait are the first context's; a later
context asking for another one is ignored with one of these warnings, naming the group. The results
are the same, but the idle-CPU and pickup behaviour stays the first context's. Use one idle wait per
group, and one choice of a SHARED group, in every context config and context file of the process.
A group's count is not compared: a prepare grows the group to the largest count among the live
contexts. How the driver thread waits is each handler's own (the contract's ``driver_wait``,
:ref:`usage-driver-wait`) and is not part of this.

.. _troubleshooting-thread-order:

Dropouts while the inference threads run: the ordering rule
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The inference threads must run below the host's audio thread and above the desktop's load. Above
the audio thread, an inference preempts it for a whole job, milliseconds, and the stream drops
out; below the desktop's load, a busy machine delays every job. By default the realtime threads
run at ``SCHED_FIFO`` 4 on Linux (:ref:`usage-thread-scheduling`): below JACK2's clients at 5,
RTKit's PipeWire (at most 20), JUCE's ``startRealtimeThread`` (``SCHED_RR`` 50), threaded IRQs (50)
and PipeWire with rtprio rights (83 and 88), and above every thread that is not real-time. On
macOS and iOS (the time-constraint policy, below Core Audio's I/O threads) and on Windows
(``TIME_CRITICAL``, below MMCSS's Pro Audio class) the order holds as it is. On Android an app is
normally refused ``SCHED_FIFO`` and its threads run at nice -10, below AAudio's callbacks; where
``SCHED_FIFO`` 4 is granted, the realtime threads sit above the app's real-time callbacks, which
Android runs at ``SCHED_FIFO`` 1 to 3: give them a ``linux_fifo_priority`` below the callback's
or a level below ``REALTIME``.

Check it on Linux with the host running and its audio playing:

.. code-block:: text

    ps -eLo pid,tid,cls,rtprio,ni,comm | grep -E 'anira|<the host audio thread>'
    chrt -p <tid>

``CLS`` reads ``FF`` for ``SCHED_FIFO`` (``RR`` for ``SCHED_RR``) with its priority in ``RTPRIO``,
``TS`` for a thread that is not real-time with its nice in ``NI``. anira's threads are named
``anira-realtime`` and ``anira-normal``, and the prepare logs what they got at Info (set the
context's level to ``ANIRA_LOG_INFO``): ``realtime threads: 2 started at RealTime (SCHED_FIFO 4),
under the policy ...``.

- **The host's audio thread is real-time** above priority 4 (JACK2, PipeWire, JUCE's
  ``startRealtimeThread``): the order holds. A host thread at 4 or below lowers the realtime
  threads' ``linux_fifo_priority`` beneath it.
- **The host's audio thread is not real-time** (``TS``: a JUCE standalone on ALSA runs its I/O
  thread at ``SCHED_OTHER``): any ``SCHED_FIFO`` thread preempts it, so no priority serves it, and
  the real fix is a real-time audio thread (JACK2, PipeWire, JUCE's ``startRealtimeThread``). Short
  of that, a level below ``REALTIME`` is a trade: ``realtime_thread_policy({.priority =
  ANIRA_THREAD_PRIORITY_VERY_HIGH})`` (nice -10) or ``HIGH`` (nice -5) stays above the desktop's
  load but still outweighs an audio thread at nice 0 on a shared core (the scheduler gives it about
  90 % and 75 % of the core), while ``NORMAL`` (``realtime_threads(ANIRA_THREADS_SHARED)``, or the
  realtime threads at ``NORMAL`` beside normal threads at ``LOW``) shares the core evenly with the
  audio thread and with the desktop's load.
- **The realtime threads cannot get** ``SCHED_FIFO`` (a Warning of group ``thl.thread``:
  ``SCHED_FIFO 4 refused (error 1): give the user rtprio rights``): they run at ``VERY_HIGH``,
  nice -10, below every real-time audio thread, which keeps the order; a nice below 0 needs
  ``RLIMIT_NICE``, else they keep the nice they inherit (the Warning says so too), level with
  normal threads at ``NORMAL``. To grant both,
  add the user to the ``audio`` or ``realtime`` group or to ``/etc/security/limits.conf``, and log
  in again:

  .. code-block:: text

      your_username - rtprio 4
      your_username - nice -10

  ``rtprio 4`` suffices for anira's default; a higher ``linux_fifo_priority`` needs as much.
- **The process is killed with SIGXCPU or SIGKILL** where ``RLIMIT_RTTIME`` is set (RTKit asks its
  clients for it; systemd's ``LimitRTTIME``): a ``SCHED_FIFO`` thread that runs past it without
  blocking is signalled. The realtime threads block whenever no chunk on the run list may start,
  but under sustained overload, a run list that never runs dry, they may not: lower the load, or
  raise the limit.

A host thread anira starts (``anira_inference_thread_start``) carries the name of the classes it
declared (``anira-realtime`` for one that serves REALTIME work) and the policy of the group that
runs its work: under a realtime ``ANIRA_THREADS_SHARED`` an ``anira-realtime`` host thread runs the
normal threads' policy.

Once both groups have threads, the prepare that starts them compares what each got. A Warning
``the realtime threads (...) are not scheduled above the normal threads (...)`` says the system
granted the realtime threads no more than the normal ones (both at nice 0 where neither rtprio nor
a negative nice was granted): NORMAL work then competes with REALTIME work for the cores, and a Hard
latency may miss under an Async flood. Grant the rights above, or give the normal threads a lower
level (``normal_thread_policy({.priority = ANIRA_THREAD_PRIORITY_LOW})``).

A Warning ``Hard sessions reserve all N realtime threads`` says the Hard handlers' parallel
inferences cover every realtime thread while Async jobs run there: the Async jobs take one anyway,
and a Hard latency may miss while one runs. Add threads that serve REALTIME work, or run the
Async work as ``NORMAL`` on threads of its own (not under a realtime ``ANIRA_THREADS_SHARED``, where
every thread that serves ``NORMAL`` work serves ``REALTIME`` work too; :ref:`scheduling-reserve`).

The ``_wait`` entries (``anira_handler_process_wait``, ``anira_handler_pop_data_wait``, ...) and the
compatibility layer's ``blocking_ratio`` above 0 (``anira/compat/v2.hpp``, :doc:`migration/compat`)
make the audio thread wait for an inference
that only an inference thread of a lower priority can complete: a priority inversion by
construction. A semaphore or a futex has no owner, so priority inheritance cannot help; only the
wait's timeout bounds it. The ordinary Hard entries never wait under a ``driver_ratio`` of 0, the
default of worker execution; a ratio above 0 waits the same way, at most its share of the block
(:ref:`usage-ratio-wait`).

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
