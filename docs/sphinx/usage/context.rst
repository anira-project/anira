.. _usage-context:

The context
===========

A **context** is a handle over this copy of anira's *core*, the process-wide object every handler
shares: the inference threads, the log queue, the loaded models. Its configuration says how many
inference threads there are in each of the two thread groups, how idle ones wait, and how anira
logs.

.. code-block:: cpp

    anira::ContextConfig config;
    config.realtime_threads(4)                     // four realtime threads; idle ones sleep
        .log_level(ANIRA_LOG_WARNING)
        .log_drain(ANIRA_LOG_DRAIN_THREAD, 10);   // the drain thread, every 10 ms
    anira::Context context(config);                // anira_context_create

    const anira::Capabilities caps = context.capabilities();
    for (const anira::BackendId& backend : caps.backends()) { /* an engine on a provider, usable here */ }
    const anira::BackendId cpu = caps.backends().front();           // the CPU path comes first
    const anira_edge_info in = caps.edge(ANIRA_DOMAIN_HOST, cpu);    // the way an input goes
    const anira_edge_info out = caps.edge(cpu, ANIRA_DOMAIN_HOST);   // the way an output goes

``anira::Context context{anira::ContextConfig{}}`` runs on the defaults; the context file is the
same configuration (:ref:`usage-json`).

The configuration
-----------------

- **Threads:** two thread groups, the realtime threads and the normal threads, a setter per fact:
  ``realtime_threads(count)``, ``realtime_idle_wait(wait)``, ``normal_threads(count)``,
  ``normal_idle_wait(wait)`` (:ref:`usage-thread-groups`). ``ANIRA_THREADS_AUTO`` (the default) is
  half the hardware threads, at least one; ``0`` means the host brings its own threads (below). The
  idle wait is what an idle inference thread of the group does, and nothing else:
  ``ANIRA_WAIT_BLOCKING``, the default natively, spins through the backoff schedule's immediate and
  paused looks and then sleeps on the group's semaphore, so that a call that pushes chunks to the
  run list wakes the sleeping threads once, a system call on the driver thread (on Apple platforms
  one ``semaphore_signal`` per thread woken); ``ANIRA_WAIT_SPIN_BACKOFF``, the default on
  WebAssembly, backs off (:ref:`usage-backoff`) and the driver thread signals nothing. A host that
  keeps its audio callback free of system calls sets ``ANIRA_WAIT_SPIN_BACKOFF``;
  :doc:`../architecture` compares the two. How the driver thread waits for a result is the Hard
  contract's ``driver_wait`` (:ref:`usage-driver-wait`). The realtime threads run at real-time
  priority where the system grants it (:ref:`usage-thread-scheduling`).
- **Logging:** ``log_level``, ``log_drain``, ``log_queue_capacity``, ``log_flags``,
  ``log_sink(callback, user_data)``, or all at once with ``log(desc)``; :doc:`../logging` says what
  each does.
- **Devices:** ``cuda``, ``gl``, ``vulkan``, ``metal``, ``d3d12`` and ``webgpu`` take an
  ``ANIRA_*_DESC_INIT`` descriptor naming a device anira creates and owns, or a handle the host lends.
  Every context is Host-only in this pre-release: a device block is refused with
  ``ANIRA_ERROR_NOT_SUPPORTED`` (:ref:`usage-pre-release`).
- **WebAssembly:** the inference threads are Wasm Workers, each importing the context's worker
  module first (``anira_em_context_config_set_worker_module``), and the group that runs the Hard
  handlers' work starts when the context is created (:doc:`../web-api/architecture`). There is no
  drain thread, so the page drains the log; ``webgpu`` is ``ANIRA_ERROR_NOT_SUPPORTED`` there (the
  browser's WebGPU is a JavaScript API).

.. _usage-thread-groups:

The two thread groups
---------------------

anira runs two groups of inference threads. **The realtime threads** (named ``anira-realtime``) run
REALTIME work, every Hard handler's, at the real-time OS class (below). **The normal threads**
(named ``anira-normal``) run NORMAL work, the Async contract's background jobs, at the normal OS
class, so the kernel sets them aside whenever a realtime thread needs the core. No thread ever
changes its OS class.

.. code-block:: cpp

    anira::ContextConfig config;
    config.realtime_threads(4)                         // the Hard handlers' threads
        .realtime_idle_wait(ANIRA_WAIT_SPIN_BACKOFF)   // keep the audio thread out of the kernel
        .normal_threads(2);                            // the background jobs' threads

In C: ``anira_context_config_set_realtime_threads``, ``_set_realtime_idle_wait``,
``_set_normal_threads`` and ``_set_normal_idle_wait``, a getter each
(``anira_context_config_realtime_threads``, ...); in a context file the keys
``"realtime_threads"``, ``"realtime_idle_wait"``, ``"normal_threads"`` and ``"normal_idle_wait"``
(:ref:`usage-json`).

- **A group's count** is a number of threads; ``ANIRA_THREADS_AUTO``, the default (the realtime
  threads half the hardware threads, at least one; the normal threads the same count natively and
  ``ANIRA_THREADS_SHARED`` on WebAssembly); ``0``, no thread of anira's (the host's threads that
  serve the class are the ones there are, :ref:`usage-own-threads`); or ``ANIRA_THREADS_SHARED``,
  no thread of its own: the group's work runs on the other group's threads, at that group's OS
  class, REALTIME work first.
- **A group's idle wait** is how its idle threads wait for work, anira's and a host thread's of its
  class: ``ANIRA_WAIT_BLOCKING`` or ``ANIRA_WAIT_SPIN_BACKOFF`` (above). The pickup margin a Hard
  latency counts follows the idle wait of the group that runs its work, the realtime threads' (the
  normal threads' under a realtime ``SHARED``, :ref:`usage-pickup-margin`). The normal threads have
  their own, since a submit may run on an audio thread: a host that keeps that thread out of the
  kernel sets ``ANIRA_WAIT_SPIN_BACKOFF`` for both groups.
- **A group's thread policy** is the OS level its threads run at (``realtime_thread_policy``,
  ``normal_thread_policy``): by default ``REALTIME`` for the realtime threads (``SCHED_FIFO`` 4 on
  Linux) and ``NORMAL`` for the normal threads, the realtime level always above the normal one
  (:ref:`usage-thread-scheduling`).
- **Refused** at ``anira_context_create`` and in a context file, with ``ANIRA_ERROR_CONFIG`` naming
  the settings: both groups ``ANIRA_THREADS_SHARED`` (no thread at all; ``0`` and ``0`` is how a
  host brings every thread), and an idle wait or a thread policy set for a ``SHARED`` group (no
  thread of its own waits or takes it). On WebAssembly, where the normal group's
  ``ANIRA_THREADS_AUTO`` is ``SHARED``, a realtime ``SHARED`` needs a normal count, and an idle wait
  or a thread policy set for the normal threads under their ``ANIRA_THREADS_AUTO`` is accepted and
  without effect (one context file serves both targets).
- **A realtime** ``SHARED`` suits a host that may not hold real-time threads (a container without
  the right to them, an offline tool): every Hard handler's work runs on the normal threads, which
  the kernel schedules as any other thread, while its latency is sized with the pickup margin of the
  normal threads' idle wait, which counts an idle thread that wakes at once, so its prepare logs a
  Warning; every thread that serves NORMAL work then serves REALTIME work too, and NORMAL work
  keeps to the Hard reserve (:ref:`scheduling-reserve`). **A normal** ``SHARED`` saves threads (the
  default on WebAssembly, where a Worker has no OS class to tell the groups apart) and runs NORMAL
  work on the realtime threads, at the real-time OS class, within the threads the Hard reserve
  leaves (:ref:`scheduling-reserve`).
- **A group starts** at the first ``prepare`` of a handler whose work it runs, and stops with the
  last session: a host of Hard handlers never has normal threads (unless the realtime group is
  ``SHARED``, when the normal threads run their work). ``anira::num_realtime_threads()`` and
  ``anira::num_normal_threads()`` (``anira_num_realtime_threads``, ``anira_num_normal_threads``)
  count anira's threads of each group now; a host's threads are not counted.
- **A group grows and never shrinks while it runs:** its size is the largest count among the live
  contexts, and a ``prepare`` grows it to its context's count. A context with fewer threads stops
  none (#211). A model loaded before a growth keeps the instance count it was prepared with
  (``ANIRA_INSTANCES_AUTO`` resolves against the group that runs the handler's work, the realtime
  threads for a Hard handler, the normal threads under a realtime ``SHARED``): fewer instances
  than threads, never more.

.. _usage-thread-scheduling:

How the inference threads are scheduled
---------------------------------------

Each thread group has an OS policy, ``anira_thread_policy``: a portable level and the Linux and
Apple fields that refine it, every field AUTO by default. The policy alone sets the OS priority of
the group's threads; a handler's scheduling priority orders the run list and never reaches the
kernel (:ref:`scheduling-os-priority`). ``realtime_thread_policy(policy)`` and
``normal_thread_policy(policy)`` set it (in C ``anira_context_config_set_realtime_thread_policy``
and ``_set_normal_thread_policy``, a getter each; in a context file the objects
``"realtime_thread_policy"`` and ``"normal_thread_policy"``, :ref:`usage-json`):

.. code-block:: cpp

    anira::ContextConfig config;
    config.realtime_thread_policy({.priority = ANIRA_THREAD_PRIORITY_REALTIME,
                                   .linux_fifo_priority = 3})  // below a host thread at 4
        .normal_thread_policy({.priority = ANIRA_THREAD_PRIORITY_LOW});

Every thread of the group applies it when it starts: anira's own, and a host thread anira starts
(``anira_inference_thread_start``) the policy of the group that runs its work; a loop on the host's
own thread keeps the host's scheduling. The levels are tanh-lib's ladder:

.. list-table::
   :header-rows: 1

   * - level
     - Linux and Android
     - macOS and iOS
     - Windows
   * - ``REALTIME``, the realtime threads' AUTO
     - ``SCHED_FIFO`` at ``linux_fifo_priority`` (4 by default), after a timer slack of 1 ns
     - the Mach time-constraint policy: ``apple_computation_ms`` within ``apple_constraint_ms``
     - ``TIME_CRITICAL``
   * - ``VERY_HIGH``, where ``REALTIME`` is refused
     - ``SCHED_OTHER``, nice -10
     - ``QOS_CLASS_USER_INTERACTIVE``
     - ``HIGHEST``
   * - ``HIGH``
     - ``SCHED_OTHER``, nice -5
     - ``QOS_CLASS_USER_INITIATED``
     - ``ABOVE_NORMAL``
   * - ``NORMAL``, the normal threads' AUTO
     - ``SCHED_OTHER``, nice 0, set explicitly
     - ``QOS_CLASS_DEFAULT``
     - ``NORMAL``
   * - ``LOW``
     - ``SCHED_OTHER``, nice 10
     - ``QOS_CLASS_UTILITY``
     - ``BELOW_NORMAL``
   * - ``BACKGROUND``
     - ``SCHED_IDLE`` (where refused, nice 19)
     - ``QOS_CLASS_BACKGROUND``
     - background mode

``linux_nice`` (-20 to 19) replaces a level's nice, REALTIME's and BACKGROUND's for their
fallback; ``apple_relative_priority`` (-15 to 0) refines the QoS class of a level below REALTIME.

- **Linux and Android:** the realtime threads ask for ``SCHED_FIFO`` 4, the highest priority below
  JACK2's clients at 5, so also below RTKit's PipeWire, JUCE's ``startRealtimeThread`` and threaded
  IRQs, and above every thread that is not real-time (it was 50, above most hosts' audio threads,
  #250). Without ``rtprio`` rights the request is refused and the threads run at ``VERY_HIGH``,
  nice -10, where the user may lower the nice (``RLIMIT_NICE``), else at the nice they inherit,
  with a Warning each (group ``thl.thread``). The timer slack of 1 ns is set before the request:
  the kernel's default of 50 µs would end each sleep and timed wait of a thread left at nice -10
  up to 50 µs late. No ``SCHED_FIFO`` priority serves a host whose audio thread is ``SCHED_OTHER``
  (a JUCE standalone on ALSA): the ordering rule and how to check it are on the
  :doc:`../troubleshooting` page.
- **Windows:** ``THREAD_PRIORITY_TIME_CRITICAL``, below MMCSS's Pro Audio class.
- **macOS and iOS:** the Mach time-constraint policy, the kernel's real-time band, which Core
  Audio's I/O threads run under: by default no period, 7.5 ms of computation within a constraint
  of 15 ms (a later release derives them from the prepared sessions, #255). One group of threads
  serves every session whatever its hop and budget, so the values are no session's: 15 ms is the
  budget of a 10 ms hop with half a hop to spare and later than the deadline of a host's audio
  thread at buffers up to 720 samples at 48 kHz, so a job never claims more urgency than the audio
  thread it feeds; 7.5 ms, half the constraint, is the least the kernel grants with it and about
  one job. A host may set ``apple_computation_ms``, ``apple_constraint_ms`` and
  ``apple_period_ms``, an expert setting: the values hold for every session the group runs,
  whatever its model, so a computation shorter than one job brings back the waits the policy
  exists to avoid. Where the system refuses the policy (a virtual machine may) the thread runs at
  ``QOS_CLASS_USER_INTERACTIVE``, with a Warning in the log (group ``thl.thread``).
- **WebAssembly:** a Wasm Worker has no scheduling of its own: the policies are accepted and
  without effect, and refused where they are refused natively.

``anira_context_create`` and the context file refuse a policy with ``ANIRA_ERROR_CONFIG`` naming
the field, the same on every platform, so a context file fails the same everywhere:

- a value out of its range: ``linux_fifo_priority`` 1 to 99 (0 for the default), ``linux_nice``
  -20 to 19, ``apple_computation_ms`` 0.05 to 50 ms and ``apple_constraint_ms`` from the
  computation to 4294 ms (0 for the defaults), ``apple_period_ms`` 0 to 4294 ms (the longest the
  kernel's fields hold on every Mac), ``apple_relative_priority`` -15 to 0;
- a field the level does not read: the ``linux_fifo_priority`` and Apple times of ``REALTIME`` on
  another level, ``apple_relative_priority`` on ``REALTIME``;
- a realtime level not strictly above the normal level, unless a group is
  ``ANIRA_THREADS_SHARED``, so realtime work keeps its precedence (``SCHED_FIFO``) or, at the
  levels' own nices, the larger share of a core over background work. The level alone counts: a
  ``linux_nice`` is outside the rule, and a realtime ``REALTIME`` that falls back
  without ``rtprio`` runs at nice -10, level with a normal ``VERY_HIGH`` (keep the normal threads at
  ``HIGH`` or below where that matters);
- a policy set on a group set to ``ANIRA_THREADS_SHARED``, one of every field AUTO included, as an
  idle wait set there (accepted and without effect where the normal threads are SHARED by their
  ``ANIRA_THREADS_AUTO``, WebAssembly).

The first context's policies hold while the core has users; a later context whose policy differs,
once resolved (a level's own nice spelled out is no difference), logs ``thread policy mismatch``,
naming the fields.

What the threads got is the prepare's Info record, one per group and start, from what each thread
read back once it applied its policy, for example ``realtime threads: 2 started at RealTime
(SCHED_FIFO 4), under the policy RealTime (Linux: SCHED_FIFO 4, nice -10; Apple: computation
7.5 ms, constraint 15 ms, period 0 ms)``, or without ``rtprio`` rights ``realtime threads: 2
started at VeryHigh (SCHED_OTHER, nice -10), under the policy ...; the system did not grant the
policy asked for``. A time constraint the context set is named so (``Apple's time constraint is the
context's, not anira's default``).

On macOS and iOS the kernel has a fail-safe: a real-time thread that runs for about a second
without blocking is demoted to the timeshare band for about two seconds. Both wait strategies block
between jobs after a few microseconds of spinning (``ANIRA_WAIT_BLOCKING`` on the group's
semaphore, ``ANIRA_WAIT_SPIN_BACKOFF`` in the sleeps of its last phase, below), so threads that
keep up are never demoted. Threads under sustained overload, whose run list never runs dry, block in
neither and can be demoted while the overload lasts.

.. _usage-backoff:

How an idle inference thread backs off
--------------------------------------

Under ``ANIRA_WAIT_SPIN_BACKOFF`` an idle inference thread looks at the run list for a chunk it may
start, and between two empty looks it backs off by one schedule (``src/utils/Backoff.h``), which
the driver thread's wait under ``driver_wait`` ``ANIRA_WAIT_SPIN_BACKOFF`` (every sleep no longer
than the time left to its deadline), the engine room's wait for a free instance of a model and
anira's short spin locks share. ``ANIRA_WAIT_BLOCKING``, an idle inference thread's and the driver
thread's alike, spins through the schedule's immediate and paused looks and then sleeps on a
semaphore instead of the sleeps:

1. The immediate and paused looks: 16 looks at once, then 128 with a CPU pause hint before each,
   a few microseconds of spinning, no sleep, which takes a chunk that comes right behind the last
   one;
2. the sleeps: a sleep before every look, without a yield: 10, 20, 40 and 80 µs, and 100 µs from
   there on until a chunk comes.

The thread starts the schedule over after every chunk. The schedule was chosen by measurement
(``anira_backoff_probe``, :ref:`contributing-backoff-probe`, on the build server and on five CI
images): of the shapes measured, it keeps the idle CPU at or below that of the schedule before it
(4 looks, 32 paused, then a yield and a fixed 100 µs sleep) and has the shortest pickup on the
worst machine, then the shortest overshoot of a driver-thread spin wait. The yield went: it cost
CPU on an idle machine, and on a loaded one it gave the thread's CPU away, so that its pickup took
milliseconds.

p99 in µs (the idle CPU as the mean, in % of one core, of one idle thread); before = the earlier
schedule, after = this one, blocking = ``ANIRA_WAIT_BLOCKING`` as it waited before #302 (the job
queue's moodycamel semaphore, up to 10,000 looks at its count before the sleep, and the chunk's
semaphore without a spin), blocking (#302) = ``ANIRA_WAIT_BLOCKING`` since, the one wait of #302:
the schedule's immediate and paused looks, then the job queue's semaphore (the thread group's
semaphore of the run list since #337) or the chunk's (the probe's ``blocking`` shape,
:ref:`contributing-backoff-probe`). The pickup of these rows is from an enqueue on the job queue
to the dequeue after an idle gap (the probe measures a chunk's push to the run list to its done
signal since #337); the overshoot is a driver-thread wait's past a completion 0.01 ms
after the wait began, ``Core::wait_for_chunk`` itself under ``driver_wait`` ``SPIN_BACKOFF`` with
the schedule (``BLOCKING`` for the blocking rows). CI's rows are run 50841701910 of
``build_benchmark`` (1addebf5), the blocking (#302) rows run 50903905813 (9eaa551e; macOS its
second attempt), with
tanh-lib v0.8.0's scheduling of the inference threads
(:ref:`usage-thread-scheduling`; the probe's own driving thread keeps
``QOS_CLASS_USER_INTERACTIVE`` on macOS, #255), and on Windows with the high-resolution timers
below and the CPU counted by cycles. The build server's rows are an earlier run, before tanh-lib
v0.8.0; its overshoot is the probe's earlier stand-in for that wait (the flag polled with the
schedule, a semaphore for blocking). CI's runners are shared virtual machines, so their numbers
rank schedules and promise no latency; "RT" is the probe under ``sudo``, where its threads run
``SCHED_FIFO``.

.. list-table::
   :header-rows: 1

   * - Machine
     - Schedule
     - Pickup, 0.1 ms idle
     - 1 ms idle
     - 1 s idle
     - Overshoot
     - Idle CPU
   * - Build server, Linux x86_64
     - before
     - 102
     - 151
     - 1,000
     - 148
     - 0.76
   * - Build server, Linux x86_64
     - after
     - 90
     - 149
     - 149
     - 61
     - 0.62
   * - Build server, Linux x86_64
     - blocking
     - 3.1
     - 6.1
     - 14,112
     - 5.6
     - 0.25
   * - Linux x86_64 (CI)
     - before
     - 111
     - 109
     - 112
     - 118
     - 6.45
   * - Linux x86_64 (CI)
     - after
     - 90
     - 112
     - 112
     - 26
     - 5.77
   * - Linux x86_64 (CI)
     - blocking
     - 15
     - 19
     - 32
     - 22
     - 0.32
   * - Linux x86_64 (CI)
     - blocking (#302)
     - 25
     - 28
     - 204
     - 12
     - 0.24
   * - Linux x86_64 (CI, RT)
     - before
     - 103
     - 104
     - 106
     - 102
     - 4.24
   * - Linux x86_64 (CI, RT)
     - after
     - 83
     - 104
     - 110
     - 15
     - 4.07
   * - Linux x86_64 (CI, RT)
     - blocking
     - 4.8
     - 18
     - 161
     - 3.6
     - 0.41
   * - Linux x86_64 (CI, RT)
     - blocking (#302)
     - 4.1
     - 5.7
     - 156
     - 3.8
     - 0.36
   * - Linux arm64 (CI)
     - before
     - 104
     - 105
     - 158
     - 104
     - 1.92
   * - Linux arm64 (CI)
     - after
     - 84
     - 104
     - 204
     - 14
     - 1.53
   * - Linux arm64 (CI)
     - blocking
     - 10
     - 12
     - 115
     - 11
     - 0.13
   * - Linux arm64 (CI)
     - blocking (#302)
     - 9.0
     - 14
     - 90
     - 6.0
     - 0.07
   * - Linux arm64 (CI, RT)
     - before
     - 104
     - 103
     - 105
     - 105
     - 1.64
   * - Linux arm64 (CI, RT)
     - after
     - 84
     - 104
     - 104
     - 15
     - 1.32
   * - Linux arm64 (CI, RT)
     - blocking
     - 9.0
     - 12
     - 20
     - 7.3
     - 0.13
   * - Linux arm64 (CI, RT)
     - blocking (#302)
     - 9.1
     - 12
     - 20
     - 6.6
     - 0.05
   * - macOS arm64 (CI)
     - before
     - 178
     - 198
     - 182
     - 3,095
     - 5.86
   * - macOS arm64 (CI)
     - after
     - 132
     - 181
     - 180
     - 2.1
     - 4.57
   * - macOS arm64 (CI)
     - blocking
     - 82
     - 84
     - 79
     - 51
     - 0.42
   * - macOS arm64 (CI)
     - blocking (#302)
     - 185
     - 396
     - 68
     - 4.9
     - 0.30
   * - Windows x86_64 (CI)
     - before
     - 521
     - 532
     - 508
     - 563
     - 1.80
   * - Windows x86_64 (CI)
     - after
     - 526
     - 539
     - 531
     - 558
     - 1.68
   * - Windows x86_64 (CI)
     - blocking
     - 34
     - 38
     - 42
     - 18
     - 0.17
   * - Windows x86_64 (CI)
     - blocking (#302)
     - 33
     - 42
     - 42
     - 28
     - 0.13
   * - Windows arm64 (CI)
     - before
     - 474
     - 516
     - 524
     - 526
     - 0.77
   * - Windows arm64 (CI)
     - after
     - 474
     - 515
     - 522
     - 526
     - 0.73
   * - Windows arm64 (CI)
     - blocking
     - 10
     - 13
     - 115
     - 10
     - 0.10
   * - Windows arm64 (CI)
     - blocking (#302)
     - 9.9
     - 12
     - 85
     - 8.2
     - 0.02

What the numbers say beyond the choice:

- **Linux** sleeps about 50 µs longer than asked outside the real-time class at the kernel's
  default timer slack: the cap's 100 µs were about 150 µs there, and a pickup after a long idle
  gap up to that (the build server's rows). Since tanh-lib v0.8.0 every inference thread has a
  timer slack of 1 ns (:ref:`usage-thread-scheduling`), so CI's legs without "RT", whose runners
  refuse ``SCHED_FIFO`` and nice -10 alike and leave the probe's threads at nice 0, pick a job up
  as the RT legs do, within 104 to 112 µs after 1 ms idle (p99). Real-time threads sleep to the
  microsecond.
- **macOS** (the CI's arm64 image) ended a sleep of 100 µs or less after about 1.1 to 1.4 ms at
  ``QOS_CLASS_USER_INTERACTIVE``, before the time-constraint policy; under it
  (:ref:`usage-thread-scheduling`) an idle inference thread picks a job up within 132 to 197 µs
  (p99, after any idle gap of 0.1 ms or more), the short first sleeps taking a job that comes soon
  after the last one sooner. The overshoot is the probe's driving thread's, which keeps QoS alone
  there: the earlier schedule, asleep by 0.01 ms, overshoots by 3.1 ms. Only the CI's image, a
  virtual machine, measured this, no Apple hardware.
- **Windows** ended every sleep shorter than its timer period at the next tick, 15.6 ms on the CI
  images: under ``ANIRA_WAIT_SPIN_BACKOFF`` a pickup after any idle gap longer than the spin, and
  a driver-thread spin wait past its completion, took 15 to 17 ms (p99), whatever the schedule,
  and its CPU clock, which counts at the same tick, said nothing (0 to 0.14 %). A timed wait on a
  semaphore ended on the same tick past its deadline, while a release woke its waiter at once.
  Since #282 each inference thread sleeps on a high-resolution waitable timer of its own, made
  with the thread (a host thread lent to the thread groups sleeps on it in the loop or within each
  ``anira_inference_thread_execute`` call); a driver thread's spin wait for a chunk sleeps on its
  session's, made at the prepare, and the semaphore a ``BLOCKING`` driver wait sleeps on carries
  one too, made with the chunk (Windows 10 1803 and later; before it the timers are ordinary ones
  and end on the tick). The table's Windows rows sleep on them: a
  sleep ends about half a millisecond after its time, the timer's resolution, so every shape with
  a cap of 0.1 ms picks a job up after 0.47 to 0.56 ms (p99), a job right behind the last one
  included (the spin is over before the probe's next job comes there), and a spin wait overshoots
  its completion or deadline by about the same, while the 1 ms cap takes 1.5 ms. The pickup margin
  of ``ANIRA_WAIT_SPIN_BACKOFF`` counts most of that lateness there (:ref:`usage-pickup-margin`). A
  timed semaphore wait ends 0.51 to 0.94 ms (p99, run 49406095949) past its deadline, and a release
  still wakes its waiter at once. The CPU, now counted by the threads' cycles, ranks the shapes as
  on the other machines: the chosen schedule's idle thread costs 1.68 % of a core for the earlier
  schedule's 1.80 % (x86_64) and 0.73 for 0.77 % (arm64). No timer is made by a wait, and the
  system's timer resolution is left alone (``timeBeginPeriod`` would speed up the tick for every
  process, and cost power, for as long as anira's threads run).
- **A BLOCKING driver wait** (a timed wait on a chunk's semaphore) sleeps in the operating
  system's own wait on Linux, Android and Apple platforms, a futex or a Mach semaphore: it ends
  at its deadline as late as the kernel's timer allows (about 50 µs on Linux outside the
  real-time class) and at once for a completion. CI's blocking rows wait on it; the build
  server's was measured on ``std::binary_semaphore``, whose timed wait there does neither (#281;
  ``src/utils/NativeSemaphore.h`` says why): :ref:`the table below <usage-semaphore-wait>`
  compares the two. On Windows the semaphore's own high-resolution timer ends it about half a
  millisecond past its deadline (#282, above; :ref:`usage-driver-wait`).
- **ANIRA_WAIT_BLOCKING since #302** (run 50903905813, the CI legs of the blocking (#302) rows):
  the spin in front of the semaphore ends a wait whose completion comes within it, 2 µs after
  the wait began, 0.10 to 0.38 µs past the completion (p99), where the semaphore alone (the
  probe's ``blocking:0:0``) took 6.5 to 37 µs. A completion 10 µs in ends 3.8 to 28 µs past it,
  about as with the semaphore alone (3.8 to 72 µs). An idle thread picks a job up within 5.7 to
  42 µs after 1 ms idle (p99) on Linux and on Windows, where the shipped schedule under
  ``ANIRA_WAIT_SPIN_BACKOFF`` takes 0.50 to 0.54 ms. On macOS (three hardware threads) the p99
  scatters from 68 to 400 µs over the idle gaps, against 146 to 598 µs for that schedule, with
  medians of 26 to 39 µs against 40 to 111 µs. Idle, it costs 0.02 to 0.36 % of a core, against
  0.35 to 5.6 % for that schedule in the same run.
- **The price** of the spin and the short first sleeps is CPU in the first milliseconds of an
  idle period: with a job every millisecond, the busy thread's CPU rose from 6.8 to 9.7 % of a
  core (CI Linux x86_64), 2.3 to 2.9 % (arm64) and 6.4 to 7.8 % (macOS); with jobs 10 ms apart it
  is level or lower, and a thread idle for longer costs less than before.

On WebAssembly an idle Worker parks on the core's wake word instead of sleeping (a notify ends the
park at once), and the schedule serves only the spin locks there; its sleeps keep the earlier
values (4 immediate looks, 32 paused, then 100 µs) until a browser measures others.

.. _usage-semaphore-wait:

The driver thread's timed wait on a semaphore, before and after #281: ``std::binary_semaphore``
(before) against ``anira::Semaphore`` (after: a futex on Linux, a Mach semaphore in sleeps of
100 µs at most on macOS), measured by the probe in one run on each image, shapes ``std`` and
``blocking`` (build_benchmark run 49408422787 for Linux, run 49460604701 for macOS). The overshoot
is p99 in µs past a completion 1 or 10 ms after the wait began, and past a deadline 1 or 10 ms
away (each time drawn from 0.5 to 1.5 times the nominal); the waiting thread's CPU is the mean
of the waits for a completion 0.1 ms away, in % of one core. On Linux arm64 the standard
library's timed wait sleeps by its backoff: its 16 spin rounds took 6.0 µs there (p50; 5.2 µs
in the real-time class), past the 4 µs below which it reaches its futex, against 0.9 µs on
x86_64.

.. list-table::
   :header-rows: 1

   * - Machine
     - Semaphore
     - Completion, 1 ms
     - 10 ms
     - Deadline, 1 ms
     - 10 ms
     - CPU
   * - Linux arm64 (CI)
     - before
     - 649
     - 7,409
     - 639
     - 6,791
     - 53
   * - Linux arm64 (CI)
     - after
     - 11
     - 21
     - 59
     - 161
     - 2.4
   * - Linux arm64 (CI, RT)
     - before
     - 601
     - 6,952
     - 594
     - 6,978
     - 61
   * - Linux arm64 (CI, RT)
     - after
     - 12
     - 100
     - 8.9
     - 87
     - 2.3
   * - Linux x86_64 (CI)
     - before
     - 274
     - 250
     - 95
     - 186
     - 5.3
   * - Linux x86_64 (CI)
     - after
     - 223
     - 269
     - 125
     - 176
     - 4.1
   * - Linux x86_64 (CI, RT)
     - before
     - 9.1
     - 11
     - 11
     - 16
     - 3.5
   * - Linux x86_64 (CI, RT)
     - after
     - 7.0
     - 11
     - 16
     - 94
     - 1.9
   * - macOS arm64 (CI)
     - before
     - 6,219
     - 34,402
     - 9,368
     - 50,528
     - 30
   * - macOS arm64 (CI)
     - after
     - 1,369
     - 2,531
     - 1,202
     - 1,429
     - 6.5

On macOS a release ends the wait after 25 µs (p50) where the standard library's polling wait
took 2.7 and 11 ms (1 and 10 ms in); the p99 of 1.4 and 2.5 ms is that image's floor for a
sleeping thread, which the spin shapes' sleeps of 100 µs or less show alike there (1.1 to 2.0 ms
p99 past a completion, about 1.2 ms past a deadline). A deadline ends 0.4 to 0.5 ms late (p50),
whatever the wait's length, because the wait sleeps 100 µs at most at a time and looks at its
clock after each sleep (``src/utils/NativeSemaphore.h``, ``timed_sleep``): the kernel stretches
a longer Mach timeout far past its length. One timed wait up to the deadline ended 4.8 ms past
a 1 ms deadline and 21 ms past a 10 ms one (p50, run 49408422787), and a chain of sleeps each a
quarter of the time left ended 1.7 and 6.8 ms late (p50; 3.6 and 21 ms p99; run 49550067783):
its first sleeps, 250 µs and 2.5 ms, were stretched far more than four times.

The price is a wake-up of the waiting thread per sleep while a timed wait lasts: one per 100 µs
where the timer is exact, about one per half millisecond on the CI's image. A driver's wait under
a wait ratio lasts the ratio times its block at most, so its wake-ups are few; a long timed wait,
such as an Explicit ``_wait`` twin's timeout, is where they add up (a 50 ms wait sleeps up to 500
times). Only the CI's macOS image (a virtual machine) measured this, no Apple hardware.

On x86_64 the standard library's rounds fit and its wait mostly reached the futex, so the two
are alike at p99; its maxima were the sleeps all the same (5.4 ms past a 10 ms completion,
2.9 ms past a 10 ms deadline, against 0.37 and 0.22 ms after). On Windows both were the MSVC
STL's semaphore in that run: a release woke the wait within 0.1 ms (p99), and a deadline ended on
the timer tick. Since #282 anira's semaphore there is its own, over a high-resolution timer: a
deadline ends 0.51 to 0.94 ms past (p99, run 49406095949), and a release still wakes the wait at
once.

.. _usage-pickup-margin:

What the latency counts for the pickup
--------------------------------------

A session whose inferences run on the inference threads (worker execution, a stateful handler's
included, and hybrid) is sized for an idle inference thread's worst pickup under the idle wait of
the group that runs its work (the realtime threads', or the normal threads' under a realtime
``ANIRA_THREADS_SHARED``), the **pickup margin**: the backoff schedule's longest sleep, 0.1 ms,
under ``ANIRA_WAIT_SPIN_BACKOFF`` (on WebAssembly too, where an idle Worker parks on the core's wake
word and a notify ends the park at once; on Windows 0.5 ms, the sleep and 0.4 ms of the lateness of
its high-resolution timer), one wake from the group's semaphore, 0.1 ms, under
``ANIRA_WAIT_BLOCKING`` on every platform. The values are the CI's p99 pickups (the table above),
taken optimistic, since a margin too large only adds latency: ``BLOCKING``'s covers every image
after an idle gap of 0.1 or 1 ms, not every longer one (up to about 160 µs); the spin's lies 4 to 13
µs below Linux's after 1 ms idle; Windows' 0.5 ms is the maintainer's choice, a little under the
Windows images' 0.47 to 0.54 ms (after 0.1 ms to 1 s idle); and macOS's 0.1 ms stays optimistic
against the CI's virtual machine, 132 to 197 µs, until Apple hardware is measured (#255). The run
list (#337) left them where they were: measured side by side with the job queue before it on the
build server (#338, Linux x86_64, the threads in the normal class), an idle thread's p99 pickup
under ``BLOCKING`` is 3.0 µs after 0.1 ms idle and 5.1 µs after 1 ms (the job queue: 3.8 and 4.9),
under ``SPIN_BACKOFF`` 80.7 and 100.1 µs (the same), and 255 idle sessions on the list beside the
one picked add 0.3 to 1.0 µs (p50). The idle wait is the group's: the first context's, whatever a
later one asks for (one core, many contexts, below). An inline session has none: its call runs its
inferences itself.

The margin is a delay of a job's start, not part of its inference time: a thread that waits idle
picks up a call's first job up to the margin late, and a thread that is busy takes its next job as
soon as it is done, so the latency counts the margin once per call (:doc:`../latency`). It moves no
feasibility and no worker verdict, since it costs no throughput (a hybrid verdict counts it once in
the driver thread's share). It moves a latency only where the inference time lies within the margin
below an edge, and there by at most as many host blocks as the margin spans, rounded up: one
wherever the margin is no longer than a host block's period (blocks of 5 samples or more at 48 kHz,
of 24 or more under ``ANIRA_WAIT_SPIN_BACKOFF`` on Windows), more for shorter blocks. The session
record names it beside the budget, and every plan row carries it
(``anira_plan_info.pickup_margin_ms``, ``PlanInfo.pickupMarginMs`` on the web; 0 for an inline
plan), which the plan report's line and a worker or hybrid plan's record print
(:ref:`usage-plan-report`, :doc:`../logging`).

What the margin does not cover is the rest of a platform's lateness of a sleep, measured above:
Linux outside the real-time class at the kernel's default timer slack (about 50 µs more; the
inference threads anira starts run in that class where the system allows, and have a slack of 1 ns
either way), macOS's, where the CI's virtual machine picks a job up within 132 to 197 µs (p99)
under the time-constraint policy (:ref:`usage-thread-scheduling`) and no Apple hardware has measured
it yet (#255), and what Windows' high-resolution timers end a sleep later than the 0.4 ms counted
(up to about 40 µs at the CI's p99). A thread of your own (:ref:`usage-own-threads`) gets the same
margin, and when it really looks for work is your loop's: a thread you pump with ``execute()`` takes
a job when you call it.

The driver thread has a delay of its own, which no figure counts: under ``driver_wait``
``ANIRA_WAIT_SPIN_BACKOFF`` its wait for a chunk polls the completion word with the same schedule,
so it notices a completion up to one sleep, and the platform's overshoot, late. That costs the
host's callback time and never a miss: every sleep ends at the wait's deadline at the latest, and
the wait looks at the chunk before it looks at the deadline, so a chunk done in time is collected
by that call (:ref:`usage-driver-wait`). Under ``ANIRA_WAIT_BLOCKING``, the native default, the
driver thread spins through the schedule's immediate and paused looks at the word and then sleeps
on the chunk's semaphore, which wakes it at the completion; on WebAssembly it spins and has no such
delay.

One core, many contexts
-----------------------

Creating a context reconciles its configuration into the core, registers its log sink and probes
what it can do; destroying it unregisters the sink. Two contexts in one process are two views of one
core. The first configuration is the one in effect, and every later context is reconciled against
it:

- the log level: the most verbose request wins;
- which thread group is ``ANIRA_THREADS_SHARED``, the groups' idle waits, the drain mode, the queue
  capacity and the drain interval: the first wins, with a warning on a mismatch;
- a group's count: a ``prepare`` grows the group that runs its work to the largest count among the
  live contexts, and no running group shrinks (:ref:`usage-thread-groups`).

Natively a thread group exists exactly while sessions that run on it exist: the first ``prepare``
starts its threads, and destroying the last handler stops and joins every inference thread before
its destructor returns. ``anira::num_realtime_threads()`` is 0 before the first handler is
prepared. Once every context and handler is gone, the next configuration takes effect whole, and a
plugin host may unload the library (:ref:`plugin-library-unload`).

.. _usage-capabilities:

Capabilities
------------

``anira::enabled_engines()`` (``anira_enabled_engines``) is what this build compiled in.
``caps.backends()`` (``anira_capabilities_backends``) is what is usable here: one row per compiled-in
engine and provider its runtime reports usable on this machine, ``ANIRA_PROVIDER_CPU`` first.

- ONNX Runtime lists its available execution providers (the enum's value where one fits, else
  ``ANIRA_PROVIDER_CUSTOM`` with the runtime's name in ``provider_id``); LiteRT its registered
  accelerators by their hardware (``"gpu"``, ``"npu"``; the Windows DLL lists the CPU path alone);
  ExecuTorch its registered backends (``XnnpackBackend`` as ``ANIRA_PROVIDER_XNNPACK``); LibTorch
  and TFLite the CPU path alone in this pre-release.
- ``caps.edges()`` (``anira_capabilities_edges``) has two directed rows per backend row, in its
  order: row ``2i`` from ``ANIRA_DOMAIN_HOST`` to backend ``i`` (the way an input goes), row ``2i +
  1`` back (the way an output goes). Each end is a domain or a backend. A row is the provider's edge
  before any model exists: the best a plan on that backend can do (:ref:`usage-edges`); a plan's
  own slots are the plan report's.
- ``caps.edge(from, to)`` (``anira_capabilities_edge``) finds one row by its two ends, set on an
  ``ANIRA_EDGE_INFO_INIT`` record (``from_domain = ANIRA_DOMAIN_HOST`` with the backend in
  ``to_engine`` / ``to_provider``, or the reverse; ``ANIRA_ENGINE_NONE`` at a domain end, a custom
  provider found by its name); a pair without a row is ``ANIRA_ERROR_EDGE_UNREACHABLE``.
- In C, ``anira_context_capabilities`` returns the handle the enumerators take:
  ``anira_capabilities_backends`` / ``_domains`` / ``_ext_kinds`` / ``_edges`` (the enumeration
  convention, :ref:`usage-c-api`) and ``_edge``.
- A handler admits a built-in engine's provider exactly when its context lists it.
  ``context.probe()`` (``anira_context_probe``) asks the runtimes again.

A custom engine belongs to a pipeline, so its rows are the pipeline's:
``pipe.capabilities(context).backends()`` / ``.edge(from, to)``
(``anira_pipeline_capabilities_backends`` / ``_edge``) lists the context's rows and then, per custom
engine, one row per provider its ``query`` reports usable (:ref:`engines-capabilities`).

.. _usage-provider-options:

Provider options
----------------

The options an engine's runtime takes for a provider travel on the context config as the
``provider_options`` extension, one set per backend, keys in the runtime's vocabulary:

.. code-block:: cpp

    config.ext(anira::ext::ProviderOptions{
        .sets = {{.engine = ANIRA_ENGINE_ONNXRUNTIME, .provider = ANIRA_PROVIDER_CUDA,
                  .options = {{"device_id", "0"}}}}});

In C: ``anira_context_config_set_ext`` with an ``anira_ext_provider_options``.

- In a context file: ``"provider_options": {"sets": [{"engine": "onnxruntime", "provider": "cuda",
  "options": {"device_id": "0"}}]}``.
- A set's engine must read the kind: the ONNX Runtime adapter (CUDA's V2 options and the generic
  map alike), or a custom engine whose descriptor lists ``"context:provider_options"``. Otherwise
  the set is refused as unconsumed, at ``anira_context_create`` for a built-in engine and at
  ``anira_handler_create`` for a custom one.
- Its provider must be one the engine serves here, else ``ANIRA_ERROR_NOT_SUPPORTED`` at
  ``anira_handler_create``, so a misspelled provider is refused, not ignored. A set for a backend no
  plan runs on is no error.
- At prepare the set of every plan's backend joins its loaded model, so two contexts with different
  options for one backend load twice. ONNX Runtime's ``device_id`` also names the device whose memory
  kind the plan's slots follow.

Process-wide functions
----------------------

These take no context, since the queue and the thread groups are the core's:

- ``anira::now_ms()`` / ``anira_now_ns``: the steady clock deadlines are spelled in;
- ``anira::drain_log()`` (``anira_drain_log``), ``anira::num_realtime_threads()`` and
  ``anira::num_normal_threads()``;
- ``anira::shutdown()`` (``anira_shutdown``, a plugin's module-exit entry point): stops the core's
  threads once no context and no handler exist, ``ANIRA_ERROR_INVALID_STATE`` while one does;
- ``anira::has_core()`` and ``anira::release_core_if_idle()``: an unload hook's questions
  (:ref:`usage-teardown`).

.. _usage-own-threads:

Your own inference threads
--------------------------

Ask for ``0`` threads of a group and run the loop on threads you create, each declaring the
classes of work it serves:

.. code-block:: cpp

    anira::Context context(anira::ContextConfig{}.realtime_threads(0));   // anira starts none
    anira::InferenceHandler inference_handler(context, pipeline);

    anira::InferenceThread thread(context, ANIRA_THREAD_REALTIME);
    thread.start();         // an OS thread anira spawns; or run_loop() on a thread of your own
    // ... process audio ...
    thread.stop();          // or, natively, let it go out of scope: the destructor stops and joins
                            // (WebAssembly: stop(), then wait for has_exited())

In C: ``anira_inference_thread_create(context, classes, &thread, &err)``, ``_start`` (natively it
returns once its thread is inside its loop, so a prepare may follow at once;
``ANIRA_ERROR_INVALID_STATE`` for a thread already running, ``ANIRA_ERROR_OUT_OF_MEMORY`` when the
system refused it) or ``_run_loop``, ``_stop`` (natively it joins), ``_has_exited`` (true once the
loop returned: what a WebAssembly Worker's owner polls), ``_execute`` (one pass, for a host that
pumps itself: one caller per object at a time, and none beside the object's own loop; such a call
takes nothing and returns 0) and ``_destroy``. ``anira_num_realtime_threads`` is 0 then.

- **The classes** are ``ANIRA_THREAD_REALTIME``, ``ANIRA_THREAD_NORMAL``, or both ORed (REALTIME
  work first); ``0`` is ``ANIRA_ERROR_INVALID_ARGUMENT``. A thread is of the group of its classes:
  it waits by that group's idle wait, and ``_start`` gives it the group's name and OS class (one of
  both classes the realtime group's); a loop on the host's own thread keeps the host's.
- **The work it takes:** every Hard handler's work is REALTIME; NORMAL work is the Async
  ``NORMAL`` handlers' jobs. A thread of ``ANIRA_THREAD_NORMAL`` alone takes NORMAL work (REALTIME
  work too under a realtime ``ANIRA_THREADS_SHARED``, when the normal threads run it). A thread of
  both classes takes REALTIME work first, and NORMAL work only while no thread serves NORMAL alone;
  then every thread that serves REALTIME work takes it, within the Hard reserve
  (:ref:`scheduling-threads`).
- A ``prepare`` whose work no thread serves yet (the group's count is ``0`` and no host thread of
  the class exists) logs a Warning; the host may start one later.

A thread pumped with ``execute()`` does not count as an inference thread in its loop for a ``_wait``
entry or the warm-up pass: a prepare that warms up (the default) on a context of ``0`` realtime
threads needs a thread of the REALTIME class in its loop, else ``ANIRA_ERROR_INVALID_STATE``. A
session on your threads is sized for the group's pickup margin as on anira's own
(:ref:`usage-pickup-margin`); when a thread really picks a job up is your loop's.
