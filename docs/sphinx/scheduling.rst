Scheduling
==========

Two orders decide when an inference runs, and they are set in two places:

- **anira's order** decides which chunk a free inference thread takes next. It is the core's run
  lists (:doc:`architecture`), one per scheduling class, ordered per handler by the class and value
  of the handler's contract (below).
- **The OS's order** decides when an inference thread runs at all, against the host's audio thread
  and every other thread of the machine. It is the thread policy of the context's thread groups
  (:ref:`usage-thread-scheduling`).

Neither reaches the other: a handler's priority never changes a thread's OS priority, and a thread
policy never reorders a run list.

.. _scheduling-classes:

Classes, priorities and defaults
--------------------------------

A handler's contract carries a scheduling class and a value (``contract.scheduling(...)``, C
``anira_contract_set_scheduling``, a top-level ``"scheduling"`` in the contract file;
:ref:`usage-contract-options`):

.. code-block:: cpp

    anira::Hard meter{/* ... */};
    // after a main effect at the default 80
    meter.scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 60};

.. code-block:: c

    anira_contract_set_scheduling(contract, ANIRA_SCHEDULING_REALTIME, 60);

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Contract
     - ``ANIRA_SCHEDULING_AUTO`` resolves to
     - May set
   * - Hard
     - ``REALTIME`` 80
     - ``REALTIME`` with a priority from 1 to 99. ``NORMAL`` is ``ANIRA_ERROR_CONFIG``: a Hard
       handler is always realtime.
   * - Async with a deadline
     - ``REALTIME`` 50
     - ``REALTIME`` 1 to 99, or ``NORMAL`` with a nice value from -20 to 19
   * - Async without a deadline
     - ``NORMAL`` 0
     - the same

An Async handler's jobs join the run list of their class. A ``REALTIME`` one joins the Hard
handlers' list by its priority, its jobs by their deadlines within it (a job without one last),
within the Hard reserve (:ref:`scheduling-reserve`). A ``NORMAL`` one joins the ``NORMAL`` list,
whose fair share weighs it by its nice value (:ref:`scheduling-fair-share`), and a deadline
orders nothing there. A handler's own jobs start in submit order. Under both classes a job's
deadline judges it: ``LATE`` when it ends past it, and, under the contract's ``ANIRA_LATE_DROP``,
cancelled at its first chunk boundary past it, or at admission where its plan has a figure
(:ref:`usage-job-deadlines`). ``AUTO``, the default, resolves once, at prepare, from the contract
alone.
The prepare's Info record names the pair (``scheduling realtime, priority 80 (auto resolves the
contract to it)``), and ``get_scheduling()`` (``anira_handler_get_scheduling``) answers it once the
handler is prepared.

The class also chooses the thread group: ``REALTIME`` work runs on the realtime threads and
``NORMAL`` work on the normal threads, which start at the first ``NORMAL`` prepare. A group set to
``ANIRA_THREADS_SHARED`` runs its work on the other group's threads, ``REALTIME`` work first
(:ref:`usage-thread-groups`; which thread takes which work: :ref:`scheduling-threads`).

.. _scheduling-order:

The order of the ``REALTIME`` list
----------------------------------

A free inference thread looks at every session whose next chunk may start now. A chunk may start
when its session is not held by another of its chunks and a shared instance of its model is free
(an Async job also needs a chunk of its handler's pool of ``parallel`` and a place in the Hard
reserve). Of these sessions it takes:

1. the session of the highest priority;
2. within one priority, the session whose chunk is due first (below);
3. among sessions equal in both, the sessions in turn.

A session's own chunks start in the order it formed them. A stateful session's chunks run one at a
time: the run list holds the session while one of its chunks runs. A chunk whose model has no free
instance stays on its session's ring while the thread takes another session's chunk, and the thread
that gives an instance back wakes a thread for it.

The priorities order the handlers of one process, every context included: the core, one per
process for every handler of this copy of anira, keeps the run lists, one per scheduling class:
the ``REALTIME`` list, every Hard handler's and the ``REALTIME`` Async handlers', and the
``NORMAL`` list, the ``NORMAL`` Async handlers'.

What the order costs was measured on the run list (#338, Linux x86_64, the threads in the normal
class):

- an idle thread's p99 pickup under ``ANIRA_WAIT_BLOCKING`` is 3.0 µs after 0.1 ms idle and 5.1 µs
  after 1 ms, and under ``ANIRA_WAIT_SPIN_BACKOFF`` 80.7 and 100.1 µs; the pickup margin a latency
  counts is weighed against them in :ref:`usage-pickup-margin`;
- 255 idle sessions on the list beside the one picked add 0.3 to 1.0 µs (p50) to a pickup, about
  1 to 4 ns a session;
- each session's ring holds a reference to every chunk of its pool, 24 bytes a chunk, allocated at
  prepare.

.. _scheduling-fair-share:

The fair share of the ``NORMAL`` list
-------------------------------------

The ``NORMAL`` list orders its handlers as the kernel's fair class orders threads by their nice
values: each gets the normal threads' time in proportion to its weight, the kernel's weight of its
nice (nice 0 weighs 1024, each step about 1.25 times less, nice 5 335). A free normal thread takes
the job of the handler furthest behind, counted in run time over weight: each nanosecond a job of
nice 0 ran counts once, one of nice 5 about three times.

**For example**, two handlers with jobs queued, one at nice 0 and one at nice 5, on one normal
thread: of every four jobs of the same length about three are the nice-0 handler's. A handler that
had nothing queued for a while starts level with those that ran meanwhile: it does not run ahead for
the time it was away. A job is counted when it ends, and none is interrupted, so the share holds
over many jobs, within one job of each handler at any moment.

.. _scheduling-reserve:

The Hard reserve
----------------

anira never interrupts a running chunk, so a priority alone cannot keep a Hard latency's threads
free: an Async job that holds a realtime thread for its whole inference holds it from the Hard
handlers. Async jobs on the threads that serve ``REALTIME`` work therefore hold at most those
threads minus the parallel inferences of the prepared Hard handlers that use them: a worker
handler's instances, a hybrid handler's shared slots. Every Async handler's jobs count together,
each handler's within its own ``parallel`` (``anira_contract_async_set_policy``); the normal threads
carry ``NORMAL`` work alone and need no reserve (under a realtime ``ANIRA_THREADS_SHARED`` every
thread that serves ``NORMAL`` work serves ``REALTIME`` work too, and ``NORMAL`` work keeps to the
reserve).

**For example**, four realtime threads and a Hard handler of two instances: the Async jobs on the
realtime threads hold two of them at most, and the Hard handler keeps the other two whatever the
Async load.

The reserve bounds the Async jobs that start, not those already running. A change that lowers the
limit leaves the jobs running on the threads it now reserves to their end, since anira interrupts no
job, and only new ones wait: a Hard prepare that adds places (a handler's first, a re-prepare to
more parallel inferences, the warm-up pass of ``anira_handler_add_variant`` while it runs), or a
thread that serves ``REALTIME`` work destroyed. A Hard stream that starts at once may miss blocks
until they end, as long as an Async job lasts. Prepare the Hard handlers before the Async load
starts, or keep Async jobs short. A re-prepare (a new block range, a new contract) keeps its
previous session's places counted until the new session takes them over, under
``ANIRA_EXECUTION_AUTO`` through an inline build that a worker build follows, so no Async job starts
on them in between; a re-prepare to an inline or an Async session gives them back by its end.

When the Hard handlers reserve every realtime thread, the Async jobs still take one, so that they
run at all. The change that makes it so (a prepare, whichever handler's it is, a group's start, or a
host thread made or destroyed) logs a Warning naming the handlers by their handles, the newest
sessions first: ``Hard sessions reserve all 2 realtime threads (handlers 0x5571a0 (session 0), 2
parallel inferences); Async work takes one anyway (handlers 0x5572f0 (session 1)) and a Hard latency
may miss while it runs: add threads that serve REALTIME work ...``. Add threads that serve
``REALTIME`` work (the realtime count, the normal count when the realtime threads are
``ANIRA_THREADS_SHARED``, or a host thread of ``ANIRA_THREAD_REALTIME``), or run the Async work as
``NORMAL`` on threads of its own (the normal count, or a host thread of ``ANIRA_THREAD_NORMAL``; not
under a realtime ``ANIRA_THREADS_SHARED``, where every thread that serves ``NORMAL`` work serves
``REALTIME`` work too). A handler whose re-prepare holds its places at that moment is named among
the Hard ones as ``0x5571a0 (re-preparing)``, and a list too long for the record ends in ``...``.

The threads counted are the ones that serve ``REALTIME`` work: anira's from their start, a host's
thread object from its making (``anira_inference_thread_create``; it may be pumped without a
start).

.. _scheduling-threads:

Which thread takes which work
-----------------------------

A thread that serves ``REALTIME`` work (the realtime threads, a host thread of
``ANIRA_THREAD_REALTIME``) sleeps on the ``REALTIME`` list's semaphore and takes ``REALTIME`` work
first. A thread that serves ``NORMAL`` work alone (the normal threads, a host thread of
``ANIRA_THREAD_NORMAL``) sleeps on the ``NORMAL`` list's and takes ``NORMAL`` work. Each semaphore
counts the chunks that may start: a thread woken by it always finds work it may run.

So where a thread serves ``NORMAL`` work alone, ``NORMAL`` work runs there, and a thread of both
classes (a host thread of ``ANIRA_THREAD_REALTIME | ANIRA_THREAD_NORMAL``) never takes it. Where
none does (the normal threads ``ANIRA_THREADS_SHARED``, the normal threads ``0`` with host threads
of both classes and none of ``ANIRA_THREAD_NORMAL`` alone, or the realtime threads
``ANIRA_THREADS_SHARED``, under which every thread that serves ``NORMAL`` work serves ``REALTIME``
work too, at the normal threads' OS class), ``NORMAL`` work runs on the threads that serve
``REALTIME`` work, every one of them, behind the ``REALTIME`` work and within the Hard reserve. In
the first two shapes that is **the real-time OS class**: background jobs there set aside every
non-real-time thread on their core, and on Apple platforms a long one may be demoted by the
time-constraint fail-safe. To keep ``NORMAL`` work off the real-time class, give the normal threads
a count: instead of ``ANIRA_THREADS_SHARED`` in the first context's configuration (which group is
``SHARED`` is the first context's), instead of ``0`` in any context's (a prepare grows the group to
the largest count among them); or, under the normal threads ``0``, start a host thread of
``ANIRA_THREAD_NORMAL``. Under a normal ``ANIRA_THREADS_SHARED`` such a host thread takes ``NORMAL``
work off the realtime threads and out of the reserve, but runs it under the realtime threads' OS
policy, the policy of the group that runs ``NORMAL`` work there. In the shapes where ``NORMAL`` work
rides on the threads that serve ``REALTIME`` work, its jobs also share the reserve's places with the
``REALTIME`` Async jobs: a running background job holds its place to its end, so a ``REALTIME``
Async job may wait a whole background job for one. With no thread that serves ``NORMAL`` work at
all, a ``NORMAL`` prepare logs a Warning and its jobs wait for one.

Once both groups have threads, anira compares what the system granted them: when the realtime
threads are not scheduled above the normal ones (on Linux a nice the user may not lower, a refused
``SCHED_FIFO``), it logs a Warning naming both, once per pair of groups
(:ref:`troubleshooting-thread-order`).

.. _scheduling-sched-fifo:

The two differences from ``SCHED_FIFO``
---------------------------------------

The priorities read like ``SCHED_FIFO``'s, 1 to 99 with the higher first, and behave like them in
one respect: a chunk of a higher priority that may start is always taken before any of a lower
priority. They differ in two:

- **anira never preempts a running chunk.** Under ``SCHED_FIFO`` a thread of a higher priority that
  becomes runnable takes the CPU at once. On the run list a chunk of a higher priority waits until
  a thread is free: when every thread runs a chunk of a lower priority, until the first of them
  ends. Chunks of its priority or above that come before it in the order, and a model with no free
  instance, add to that wait. A handler's latency counts its own inferences on its model's
  instances (:doc:`latency`), not other handlers' chunks that hold the threads, so waiting behind
  them can make it miss a block.
- **Within one priority the earliest deadline runs first.** ``SCHED_FIFO`` runs the threads of one
  priority in the order they became runnable. The run list takes the chunk due first, whatever was
  pushed earlier, and only sessions equal in priority and deadline go in turn. Under an overload
  that lasts, this order has a weakness of its own, which the pass-over breaks for some sessions
  (:ref:`scheduling-overload`).

.. _scheduling-os-priority:

A handler's priority is not a thread's
--------------------------------------

The scheduling value orders anira's own work only and never reaches the kernel. Every chunk, of any
priority, runs at the OS priority of the thread that takes it, and that is the thread policy of its
group (``realtime_thread_policy``, ``normal_thread_policy``, #334; :ref:`usage-thread-scheduling`).
By default the realtime threads run at ``SCHED_FIFO`` 4 on Linux, under the Mach time-constraint
policy on macOS and iOS, and at ``TIME_CRITICAL`` on Windows.

So a handler at ``REALTIME`` 90 goes before a handler at 80 on anira's threads. Its inference still
runs at ``SCHED_FIFO`` 4, below a host's audio thread at ``SCHED_FIFO`` 5 or higher. To place
anira's threads among the machine's other threads, set the thread policy. To order anira's handlers
among themselves, set their scheduling. :ref:`troubleshooting-thread-order` shows how to check where
the threads landed.

.. _scheduling-deadline:

When a chunk is due
-------------------

A Hard chunk is due when the driver thread will collect it: at the start of the first call that pops
one of its samples, plus the share of that call the driver ratio lets it wait (``driver_ratio``; 0
under worker execution by default, so the call's start). The driver thread stamps the deadline on
each chunk as the call that forms it. It is computed from the latency and the contract's host
blocks, for the earliest any host of the contract may need the chunk. A call that hands chunks to
the inference threads reads the monotonic clock once for it.

**For example**, two handlers at one priority, 48 kHz, worker execution, one block of latency each:

- a handler of hop and block 64 forms a chunk due 1.33 ms after the call that forms it, one block's
  period;
- a handler of hop and block 4096 forms a chunk due 85.3 ms after its call.

A thread that comes free takes whichever is due first: a hop-64 chunk formed up to 84 ms after a
hop-4096 chunk still goes before it.

The rule for block ranges, fractional blocks and several streams is in :ref:`latency-deadline`.
A call that starts late moves the deadlines of the chunks it forms later by as much: the deadline
assumes the latency's model of the host's timing, in which no call starts later than its block's
place in the stream.

.. _scheduling-overload:

Under overload
--------------

While the inferences keep up, the order only decides which chunk waits a little. When they do not,
the deadline order has a known weakness, **earliest-deadline-first's domino effect**. Once behind,
the threads run the oldest chunks first. Under an overload that lasts, each of them finishes too
late for its block, so equal sessions miss every block, all of them, until the load drops.

anira breaks this, for the sessions named below, by **passing over** a chunk whose block was already
missed. When a call misses a block (``ANIRA_MISSED``), the chunks in flight whose every output
sample the catch-up will discard are marked. A thread that takes a marked chunk completes it as
zeros without running it, and goes on to chunks that can still make their blocks. The driver thread
reads no clock for the mark. The host sees a missed block as it always did: ``ANIRA_MISSED``, the
miss policy's fill, the catch-up (:ref:`usage-miss-policy`). The site "inference passed over (its
block already missed)" logs one Warning per prepare (:doc:`logging`). The rule is in :doc:`latency`,
*When the inference does not keep up*.

On the real-time harness (#338, a machine without real-time rights), eight equal sessions at 104 %
of two threads missed every block without the pass-over and miss 29 % with it. A spike of one
inference eight times as long every 250th block costs 0.33 % of the blocks, against 0.74 % without.

**Only some sessions are passed over:** a stateless model whose outputs all stream, under worker
execution, without a processor that fills ``before_inference``, ``after_inference`` or
``post_process``. These sessions run every chunk:

- **a stateful model**, whose state carries from one chunk to the next, so its chunks run in order;
- a session with **a Static output**, which reaches the host from every chunk collected;
- a session whose **processor fills a phase after** ``pre_process``, which may carry one chunk into
  the next (an overlap buffer, a filter's history);
- **inline and hybrid** execution.

**A stateful session under a sustained overload can miss every block.** Each of its chunks runs
after the one before, late, and each is then discarded. What helps is what helps any overload: less
load on its threads or a lighter model; where other handlers' load is what overloads it, a priority
above theirs, so that its chunks go first.

A hop that finds every inference slot of its session busy is dropped either way. It costs one hop of
the miss policy's fill, and ``rt_error`` reports ``ANIRA_ERROR_CAPACITY`` (:doc:`latency`).

.. _scheduling-measure:

What needs a machine with real-time rights
------------------------------------------

The figures on this page come from a machine that grants no real-time rights: no ``rtprio`` and no
``RLIMIT_NICE``, every thread in the normal class at nice 5. There the OS preempts the inference
threads and the host's thread alike. In #338's measurements a heavy load (eight sessions at 80 % of
two threads, under ``ANIRA_WAIT_SPIN_BACKOFF``; the first command below) missed 0.02 % of its
blocks. Each burst of misses began with an inference thread that started nothing for 2.4 to 3.7 ms,
taken off its CPU.

Under ``SCHED_FIFO`` those preemptions should go. That is not yet measured. Measuring it needs a
Linux machine whose user has ``rtprio`` rights (:ref:`troubleshooting-thread-order` shows how to
grant and check them):

- **The real-time harness** (``anira_realtime_harness``, :ref:`contributing-realtime-harness`): host
  threads paced at their block's period at ``SCHED_FIFO`` (``--host-fifo``, 70 by default), Hard
  handlers on the realtime threads at their policy's ``SCHED_FIFO`` 4, and per run the calls, the
  misses and the blocks delivered wrong. Measure the normal loads, a spike and an overload, pinned
  to cores nothing else uses:

  .. code-block:: bash

      taskset -c 8-15 build/probe/test/anira_realtime_harness --sessions 8 --load 0.2 --threads 2 \
            --wait spin --seconds 20 --label heavy-spin --out harness.csv
      taskset -c 8-15 build/probe/test/anira_realtime_harness --sessions 8 --load 0.2 --threads 2 \
            --spike-every 250 --spike-factor 8 --seconds 20 --label spike --out harness.csv
      taskset -c 8-15 build/probe/test/anira_realtime_harness --sessions 8 --load 0.26 --threads 2 \
            --seconds 20 --label overload --out harness.csv

  The stderr line says whether the host threads got ``SCHED_FIFO``, and the library's Info record
  what the inference threads got.

- **The backoff probe** (``anira_backoff_probe``, :ref:`contributing-backoff-probe`): an idle
  thread's pickup after an idle gap, under each idle wait, and with ``--sessions`` beside idle
  sessions on the run list. On a dispatch of ``build_benchmark`` each Linux image runs it a second
  time under ``sudo`` (the ``-rt`` leg), where its threads get ``SCHED_FIFO``.

  .. code-block:: bash

      taskset -c 14,15 build/probe/test/anira_backoff_probe --shape blocking --shape library \
            --metrics pickup,idle --gaps 0,0.1,1,10,100 --out pickup.csv

The harness has run on Linux alone so far; macOS, iOS and Windows are not measured.
