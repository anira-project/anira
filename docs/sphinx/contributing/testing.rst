Tests and CI
============

Running the tests
-----------------

Every CI leg runs the full suite, so a plain ``ctest`` in any test-enabled tree reproduces what
CI runs; the tiers differ only in which configurations build. ``ctest -L test_scheduler`` selects
one binary (the label is the binary's name).

.. code-block:: bash

    cmake --preset desktop-tests-debug && cmake --build --preset desktop-tests-debug
    ctest --preset desktop-tests-debug

    # the benchmarks are tests too, one at a time so they do not compete for the cores
    cmake --preset desktop-benchmark-tests-debug && cmake --build --preset desktop-benchmark-tests-debug
    ctest --preset desktop-benchmark-tests-debug -R '^Benchmark' -j 1

Test layout
-----------

``test/`` mirrors ``src/``: ``test/<dir>/test_<Unit>.cpp`` covers ``src/<dir>/<Unit>.h``, and the
directory decides the binary (``test/CMakeLists.txt``).

- ``scheduler/``, ``utils/`` and ``engines/`` (the adapters) map one to one; ``test/abi/`` covers
  the C ABI (``include/anira/abi/``, implemented under ``src/capi/``) and holds the header gates.
  The exception is ``test/engines/test_Extents<Engine>.cpp``: they probe the runtime behind an
  adapter, and the adapter over it where it runs each call at its own extents
  (``test_engine_extents`` below).
- The ``anira.hpp`` handler (``test_InferenceHandler``), the 2.x face (``test_InferenceHandlerApi``)
  and the cross-unit suites (``test_OneSidedStreaming``) are root-level ``test_*.cpp`` files. A
  file's binary follows the API it targets: the white-box cases of a black-box suite go to a
  white-box binary (``scheduler/test_OneSidedStreamingInternals.cpp`` in ``test_scheduler``).
- ``test/contracts/`` checks the build, link and packaging contracts: engine linkage, the
  library-unload harness, the installed-package consumers. ``test/support/`` is shared
  infrastructure, and holds the one test of a piece of it, ``test_MallocProbe.cpp`` (the counting
  ``malloc`` of ``test_engine_extents``, below), since the piece covers no unit of ``src/``.
- ``test/emscripten/`` holds the C++ test sources that the Emscripten toolchain alone compiles
  (``em_backoff.cpp`` of the node gate ``anira_em_backoff``; ``test/abi/CMakeLists.txt`` defines
  the target). The native compile database has no command for such a file, so the directory
  stays outside clang-tidy's ``SOURCES`` (``.github/workflows/clang_tidy.yml``), as
  ``src/platform/emscripten/`` does; a ``.cpp`` under ``test/abi/`` or ``test/platform/`` is
  checked against that database.
- A binary is white-box or black-box (``anira_add_test_binary(<target> [WHITE_BOX] ...)``). The
  white-box ones (``test_utils``, ``test_scheduler``, ``test_platform``, ``test_engines``,
  ``test_abi``, ``test_allocation``, ``test_clock``, ``test_engine_extents``) link the library's
  objects with ``src/`` on the include path and ``ANIRA_STATIC``; every other binary links
  ``anira::anira`` and sees only what a consumer sees.
- ``test_allocation`` (``test/abi/test_VariantSetAllocation.cpp``,
  ``test/abi/test_HardEntryAllocation.cpp``, ``test/abi/test_ReserveAllocation.cpp``,
  ``test/scheduler/test_RunListAllocation.cpp``, ``test/utils/test_LogSinkAllocation.cpp``) is a
  binary of its own because it replaces the global ``operator new`` and ``operator delete``
  (``test/support/allocation_probe.h``): it counts what a thread allocates and makes the n-th
  request fail, so that a suite fails each allocation of a control entry in turn, and checks that
  the Hard entries of an inline handler, of a worker handler under a driver ratio above 0 and of a
  hybrid handler, ask for nothing on the driver thread, that the run list's removal of a session
  allocates nothing, that a re-prepare whose hold of the Hard reserve's places cannot allocate fails
  whole, that a host thread's destroy that raises the reserve's Warning completes whatever request
  fails, and that a log record whose dispatch cannot allocate leaves no sink counted in flight. It
  is built on Linux and macOS, and not under ThreadSanitizer or LeakSanitizer, whose runtimes define
  these operators themselves (``test/CMakeLists.txt`` has the reasons).
- The offline oracle (``test/abi/test_OfflineOracle.cpp`` over ``test/abi/offline_oracle.h``,
  #347) is the M3 exit: the Streamed outputs of an Async job with a head trim of -1 on every
  output and the tail flush on equal the output of a Hard twin of the same model (a worker
  handler whose calls wait for every inference, so both run in the inference threads'
  floating-point mode) advanced by that
  handler's reported latency, bit for bit. ``AbiCompat.TheNonRealtimeOutputEqualsTheAsyncRender``
  holds the same against the 2.x shim's ``set_non_realtime`` output, the Async twin built from the
  shim's own model configuration, for the gain model on every gain plan, the steerable-nafx CNN
  (an overlap, where the build has one of its engines) and two inputs and two outputs with
  declared latencies. Expected values come from
  the twin, never from literals. Its fixtures are the gain model, the small CNN (an overlap), the
  stateful accumulator, the typed gain models (int16, int8, float16), and two custom-row models
  (two inputs and two outputs with a declared latency; a time ratio of 1/2), at lengths on the
  hop, off it and shorter than a hop. The bundled models run on every built-in engine the build
  has (a build without one runs the custom-row cases alone), and each length renders two jobs of
  different inputs, the second checked against the first for a stale output.
- The exhaustive searches of ``test_scheduler`` (``test/scheduler/test_UnitProtocol.cpp``,
  ``test/scheduler/test_HardShares.cpp``, #342) reach every small state of the units' protocol of
  the two run lists (thread objects of each kind made and destroyed, Async jobs of both classes, a
  session whose jobs run one at a time, jobs of two windows that stay at their ring's head between
  their picks (#346, in the Async world) and whose deadline may pass under ``ANIRA_LATE_DROP``, so
  that a pick claims every window left at once (#354), and in two more worlds a Hard session's
  chunks beside them,
  pushed by its driver, on an instance or one at a time; picks, races of two and three picks
  through the pick seam, and inside a pick at each seam point a thread object made or destroyed, a
  Hard place, a job submitted or a chunk pushed, or another thread's pick and the end of what it
  took; a pick between a submit's or a driver's push and its look, a driver's look inside a pick
  where its scan chose a session, took a hold or claimed an instance, and work pushed behind a
  scan's read of its ring with another thread's pick there (a scan is no snapshot); ends, the Hard
  places)
  and of the Hard places across prepares (two handlers' prepares, builds of each kind, failures,
  destroys, beside threads and Async places), on the production objects without a thread, each
  state by replaying the events that reached it.
  After every event they assert that a semaphore with an idle thread and work its threads may start
  holds a unit, that every pending job and chunk some thread serves runs, that a prepare keeps its
  handler's places until a session takes them over, and that no place leaks, and they assert that
  something ran inside a pick at every seam point the world reaches and that a pick took a Hard
  chunk between its push and its look; a path that breaks one prints its events. The units' three
  searches take about a minute and a half together in a Debug build; they are skipped under
  ThreadSanitizer, since they run no second thread.
- ``test_clock`` (``test/abi/test_DriverClock.cpp``) is a binary of its own because it defines
  ``clock_gettime`` and ``gettimeofday`` (``test/support/clock_probe.h``): ELF symbol interposition
  binds every clock read of the process to them, the C++ runtime's included, and they count the
  reads per thread before they forward to the C library. It checks that the driver thread reads no
  clock inside the Hard entries of an inline handler and of a hybrid call that shares nothing and
  has nothing in flight (one that shares its chunks reads it at its start, as a wait can come),
  and at most once per call inside those of a worker handler at a driver ratio of 0 and of a
  call that requests no Streamed output under a ratio above 0 (the read that dates the chunks it
  hands to the inference threads, #337). Each case first counts
  what a measuring prepare reads on the same thread and skips, never passes, where the probe saw
  nothing. It is built on Linux alone, and not under AddressSanitizer or ThreadSanitizer, whose
  runtimes define ``clock_gettime`` themselves, nor under LeakSanitizer; elsewhere the inline
  path's proof is that a stream chunk is never timed
  (``AbiExecution.AnInlineStreamReadsNoClockAndWaitsForNothing``).
- ``test_engine_extents`` (``test/engines/test_Extents<Engine>.cpp`` and ``extent_probe.h``)
  asks each built-in engine's runtime itself, through its own API, what it does with a Time
  extent that changes from call to call and with an output whose extent the model decides: the
  model's Time axis as the runtime reports it, every extent in place or copied, a bounded and an
  unbounded template, an extent above an export's bound, and whether a change of extent allocates
  more than a call at a steady length once a warm-up ran both ends of the range. It is a binary of
  its own because it defines the C library's allocation entries (``test/support/malloc_probe.h``:
  ``malloc`` and its siblings, which count every request of the process while a probe counts and
  forward to glibc's allocator; ``test/support/test_MallocProbe.cpp`` tests the counter itself).
  For the engines' headers it links each engine's ``anira::<engine>`` target, as a consumer whose
  own code calls an engine does. A case pins a relation between kinds of call and prints its
  counts (``[extents]`` lines); where it compares a call with a steady one, it also checks that
  the counter saw the runtime allocate (every engine's steady call does today but TensorFlow
  Lite's with the bundled model, whose every change of extent does instead). It is built on Linux
  alone (ELF interposition and glibc's ``__libc_malloc``), and not under AddressSanitizer,
  ThreadSanitizer, LeakSanitizer or RealtimeSanitizer, whose runtimes define these entries
  themselves (an UndefinedBehaviorSanitizer tree builds it); the shared, static and tflite legs run
  its five engines between them. Each engine's file also asks the same of anira's adapter over it
  (``AdapterRunner``; every built-in adapter sets ``ANIRA_ENGINE_FLAG_DYNAMIC_TIME``): a load
  record whose Time axis varies, every call through the engine room's own-executor path, counted
  from the first call after the executor's own warm-up.
- The core's C++ headers are private and never installed. What anira installs is the list of
  ``cmake/public-headers.cmake``; a header under ``include/anira`` that is not listed fails the
  configure.
- Do not re-test what tanh-lib covers upstream: the threading primitives are aliases over
  ``thl::core``, and each ring holds a ``thl::core::RingBuffer<T>``. anira tests its own contract on
  top (the dtype tag, the refusals, the window pop); coverage of the container itself goes to
  tanh-lib.

The installed package
---------------------

``test/contracts/install`` is an external project that consumes an installed anira through
``find_package(anira)``. The ``build_install`` workflow runs it in the merge queue and on tags:

.. code-block:: bash

    cmake --preset ci-install-shared
    cmake --build build/ci/install-shared --target anira
    cmake --install build/ci/install-shared --prefix $PWD/prefix
    cmake -S test/contracts/install -B build-consumer -DCMAKE_PREFIX_PATH=$PWD/prefix
    cmake --build build-consumer && ./build-consumer/consumer

Whatever a consumer needs (public headers, the exported target, the engine runtimes) must be in
that tree. The ``ci-install-*`` presets build ONNX Runtime only; ``desktop-install-release`` /
``desktop-install-debug`` install the default engine set (without ``--prefix`` into
``<build dir>/anira-<version>``).

CI tiers
--------

Which tests run when is defined in four places, each what CI itself reads (three files and, last,
the ruleset in the repository settings):

- **PR or merge queue:** the ``"pr"`` flags of ``.github/*_matrix.json``; a row without
  ``"pr": true`` runs in the queue only. A guard in ``build_test``'s ``result`` job keeps the static
  and tflite legs (the ExecuTorch and desktop-TFLite coverage) in the PR tier.
- **PR stubs:** a workflow guarded by ``if: github.event_name != 'pull_request'`` reports its
  status on a pull request without running; the merge queue is its gate.
- **clang-tidy:** ``.github/workflows/clang_tidy.yml``. A pull request checks the ``.cpp`` files it
  changes (``CHANGED_FILES_ONLY``); the queue sweeps every source. A full sweep takes about an hour
  of CPU time, most of it in the test files.
- **What the queue requires:** the ``<name> result`` contexts of the branch's ruleset, each made by
  the ``result`` job at the bottom of its workflow. The ruleset is authoritative, and the branches'
  rulesets need not be identical.
- **A macOS runner that never comes:** on a pull request, ``build_test result`` and
  ``mobile result`` pass when the only job that did not succeed is a macOS leg (or the iOS job)
  that GitHub cancelled before it started because no hosted runner picked it up (ci-actions'
  ``aggregate-result``, ``TOLERATE_UNSTARTED_LABELS``). In the merge queue the same holds for
  every ``<name> result`` with a macOS leg (``build_test``, ``mobile``, ``examples``,
  ``install``, ``benchmark``): a macOS leg that ran must pass, one that never started does not
  hold the merge. A dispatched run and ``on_tag`` require every job to succeed, so a release
  is never built without its macOS legs.

Sanitizers
----------

Three sanitizer presets gate the merge queue; each reproduces locally:

.. code-block:: bash

    cmake --preset <name> && cmake --build --preset <name> && ctest --preset <name>

``desktop-tests-rtsan``
   RealtimeSanitizer over the full engine set (clang 20 or later), no suppressions: an allocation,
   lock, sleep, semaphore or stream syscall reached from an ``ANIRA_NONBLOCKING`` entry fails. The
   library exempts four things on purpose (``detail::RtsanExempt`` in
   ``src/utils/RealtimeSanitizer.h``): the wait of an ordinary Hard entry under a driver ratio above
   0 (opened in ``Core::wait_for_chunk`` around the wait alone; the non-real-time mode's wait stays
   checked); the wake of the inference threads asleep on their group's semaphore, once per call
   that pushes chunks to the run list for inference threads of ``ANIRA_WAIT_BLOCKING`` (opened in
   ``scheduler::RunList::wake`` around the kernel's wake alone, which only a sleeping thread calls
   for; the count's adds stay checked;
   ``AbiExecution.ASubmitWakesASleepingInferenceThreadOutsideTheScope`` proves it, and without the
   exemption it fails); the ``reset`` and ``process`` of an engine without
   ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` that a forced inline handler runs on the driver thread
   (opened in ``Core::call_engine`` around the engine call alone; a promising engine's calls and
   anira's own code stay checked); and a processor phase whose bit is not in ``realtime_phases``, on
   whichever thread runs it (opened in ``ProcessorRunner::run_phase`` around the processor's call
   alone; that function is ``ANIRA_NONBLOCKING``, so an inference hook runs in a real-time context
   on an inference thread too, and a promised phase stays checked there). Prepare refuses an
   unpromised phase the driver thread would run, so the phases that run unpromised are
   ``before_inference`` and ``after_inference`` under worker execution, and under an Async contract
   ``pre_process`` and ``post_process`` as well (a job's windows), each on an inference thread; on
   the driver thread every phase is checked. Everything else stays checked. The compile-time half is
   ``anira_abi_rt_contract`` (``test/abi/test_rt_contract.c``) under ``-Werror=function-effects``: a
   nonblocking body calls only ``ANIRA_NONBLOCKING`` entries, and a function converted to a
   nonblocking callback type (``anira_miss_fn``) is declared ``ANIRA_NONBLOCKING`` itself.

   The inline path's proof runs here. ``test/abi/realtime_run.h`` is a pipeline with every
   per-chunk piece (a Static input and output, a declared State pair, a processor that fills and
   promises all five phases, an engine that promises real-time safety), driven through blocks of
   1/4, 1, 3/2 and 4 hops and a range from 1 sample to a hop, the six Hard entries, the ``_wait``
   twins called from an ``ANIRA_NONBLOCKING`` function, resets, and a variant switch and Static
   stores on two more threads. ``AbiExecution.TheInlineRunIsRealtimeSafe``,
   ``TheRegisteredEnginesThatPromiseTakeTheInlineRun`` (the repository's registered engines that
   set ``ANIRA_ENGINE_FLAG_REALTIME_SAFE``), ``AWorkerRunWaitsOutsideTheScopeUnderARatio`` and
   ``TheHybridRunIsRealtimeSafeUpToItsWait`` (the run without the State pair, its calls of several
   hops shared with the inference threads, without the twins) run it clean; ``OnlyAPromisingEngineRunsInsideRealtimeSanitizersScope`` and
   ``ABrokenRealtimePromiseIsCaught`` are death tests: an engine that promises and allocates in
   ``process`` or locks in ``reset``, and hooks that promise and allocate, must end the process,
   while ``AnUnpromisedHookRunsOutsideTheScope`` runs allocating hooks that promise nothing clean
   under worker execution. RealtimeSanitizer
   intercepts no clock function and no ``sem_*`` call, so a green leg proves no allocation, lock,
   sleep or intercepted system call; ``test_clock`` proves the clock, and ``test_allocation`` the
   allocations, on every leg that builds them. Locally, without a clang 20 or later on the
   ``PATH``, LLVM's release tarball unpacked anywhere serves:

   .. code-block:: bash

       cmake --preset desktop-tests-rtsan \
           -DCMAKE_C_COMPILER=<llvm>/bin/clang -DCMAKE_CXX_COMPILER=<llvm>/bin/clang++
       cmake --build --preset desktop-tests-rtsan
       ctest --preset desktop-tests-rtsan -R '^AbiExecution\.'       # the inline path's cases
       ctest --preset desktop-tests-rtsan -L 'test_clock|test_allocation'

``desktop-tests-asan``
   AddressSanitizer and UndefinedBehaviorSanitizer, including clang's function sanitizer (hence
   ``no_sanitize("function")`` on the DLPack trampoline of ``src/capi/tensor.cpp``). Set
   ``UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`` by hand, as CI does on every leg; the
   default prints and continues.
``desktop-tests-tsan``
   ThreadSanitizer.

The ASan and TSan presets build no engines (the prebuilt runtimes are uninstrumented) and are
``RelWithDebInfo`` with ``-DNDEBUG`` dropped. Each sanitizer is also an option on any
configuration (``ANIRA_WITH_RTSAN``, ``ANIRA_WITH_ASAN``, ``ANIRA_WITH_UBSAN``, ``ANIRA_WITH_TSAN``,
``ANIRA_WITH_LSAN``), instrumenting the tanh-lib built beside anira too; TSan does not combine
with ASan or LSan.

.. note::
   On macOS 26 the Apple clang ASan and TSan runtimes are broken (a hello-world hangs or crashes).
   Use Homebrew LLVM with an explicit SDK
   (``-DCMAKE_CXX_COMPILER=/opt/homebrew/opt/llvm/bin/clang++ -DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)``).
   LeakSanitizer does not exist on macOS.

.. _contributing-backoff-probe:

The backoff probe
-----------------

``anira_backoff_probe`` (``test/scheduler/backoff_probe.cpp``) measures what a backoff schedule
(``src/utils/Backoff.h``) gives and costs on the machine it runs on. The suites hold no
measurement: three cases bound a time, loosely, where Windows would otherwise end it on its
15.6 ms timer tick (``Backoff.AOneMillisecondSleepEndsCloseToIt``,
``SemaphoreTest.TryAcquireUntilEndsCloseToItsDeadline`` and
``WaitForChunkWindows.ASpinWaitSleepsOnTheSessionsTimer``, the shortest of 11 sleeps or waits of
1 ms under 8 ms on Windows, timed on a time-critical thread behind one untimed wait;
``test/support/timed_waits.h`` says why), and nothing ranks one schedule against another. So the
probe is no test and has no ctest entry; it is built with every desktop test tree. A shape is
spelled ``immediate:paused:yield:first_sleep_us:factor:cap_us``; ``library`` is the schedule the
build ships and ``blocking`` the library's ``ANIRA_WAIT_BLOCKING`` (an inference thread waiting
for work, a driver-thread wait under ``driver_wait`` ``ANIRA_WAIT_BLOCKING``: the one wait of
#302, the library schedule's immediate and paused looks and then a sleep on the run list's
semaphore, ``scheduler::RunList``, or the chunk's, ``anira::Semaphore``).
``blocking:immediate:paused`` is that wait with another spin, ``blocking:0:0`` the semaphore
alone. ``std`` is the driver-thread wait on
``std::binary_semaphore`` instead,
the backend ``anira::Semaphore`` had on Linux and Apple platforms before #281
(``src/utils/NativeSemaphore.h`` says what its timed wait does): it runs the ``completion``,
``driver_cpu`` and ``deadline`` metrics alone, and with libstdc++ ``std_spin``. Per shape it
writes CSV rows of p50, p99 and max:

- ``pickup``: an idle inference thread's latency from a chunk's push to its done signal, after
  idle gaps of 0 to 1000 ms (the library's ``scheduler::InferenceThread`` on the shape, over a run
  list of the probe's own, taking the one chunk of a stand-in session that was never initialised,
  so that it runs no model and completes the chunk as zeros); with ``--sessions N`` the run list
  holds N - 1 more stand-in sessions, their rings empty, which every pick scans beside the measured
  one (the condition ``gap_ms=G/sessions=N``): what the run list costs a pickup under many
  sessions;
- ``gap_cpu``: the inference thread's CPU over each of those idle gaps;
- ``completion`` and ``driver_cpu``: a driver-thread wait's overshoot past a completion 0.002 to
  10 ms after its start (2 µs: within a blocking wait's spin; 10 µs: just past it), and the
  waiting thread's CPU;
- ``deadline``: the overshoot past the deadline of a wait whose completion never comes;
- ``idle_cpu``: the CPU of 1, 4 and the default count of idle inference threads, per thread;
- ``std_spin`` (``std``, libstdc++ only): how long libstdc++'s timed semaphore wait spins before it
  first reads the clock (16 rounds of a load and a CPU pause hint or a ``sched_yield``), the time
  that decides whether that wait reaches its futex (``src/utils/NativeSemaphore.h``).

Each event's gap, delay or deadline is its condition's value times a factor drawn from
[0.5, 1.5): a fixed time locks onto a schedule's grid of wake-ups (on Linux a 50 µs sleep takes
about 100 µs with the kernel's timer slack, and ends right at a 0.1 ms gap every time).

The CPU figures come from the thread's and the process's CPU clocks. Windows counts those at its
timer's tick, to whichever thread the tick finds running, so there the probe counts the threads'
cycles (``QueryThreadCycleTime``, ``QueryProcessCycleTime``) and turns them into time at the rate
a busy thread shows when the probe starts; the CSV's first line names that rate and whether the
probe thread's timer is a high-resolution one. Windows gives no clock for the cycle count, so its
figures rank schedules on one machine and compare loosely with other machines'.

The driver-thread wait is the scheduler's own, ``Core::wait_for_chunk``, over a chunk of a stand-in
session whose ``driver_wait`` is the shape's (``ANIRA_WAIT_SPIN_BACKOFF`` with the shape's schedule,
every sleep no longer than the time left to the deadline; ``ANIRA_WAIT_BLOCKING`` with the shape's
spin); an idle inference thread parked on ``ANIRA_WAIT_BLOCKING`` keeps a loop active meanwhile.
The probe is built with the tests, and so against a library with its test seams
(``ANIRA_TEST_SEAMS``): a ``SPIN_BACKOFF`` spin there adds one relaxed increment of the process's
poll count per look at the word, which the library a host links does not. On Windows the wait
sleeps on the stand-in session's high-resolution timer, as a host's driver thread does on its
session's. Build it optimised; the engines do not matter:

.. code-block:: bash

    cmake -S . -B build/probe -G Ninja -DCMAKE_BUILD_TYPE=Release -DANIRA_WITH_TESTS=ON \
          -DANIRA_WITH_LIBTORCH=OFF -DANIRA_WITH_ONNXRUNTIME=OFF -DANIRA_WITH_LITERT=OFF \
          -DANIRA_WITH_EXECUTORCH=OFF -DANIRA_WITH_TFLITE=OFF
    cmake --build build/probe --target anira_backoff_probe
    # the shipped schedule and the reference, the full metric set (about four minutes a shape),
    # on two cores nothing else uses
    taskset -c 2,3 build/probe/test/anira_backoff_probe --shape library --shape blocking --out backoff.csv
    # the CI's comparison (the shapes of BACKOFF_SHAPES), interleaved
    taskset -c 2,3 build/probe/test/anira_backoff_probe --shape blocking --shape 4:32:1:100:1:100 \
          --shape 16:128:0:10:2:100 --rounds 5 --out compare.csv
    # a quick look at one shape: fewer events, no condition longer than 3 s
    build/probe/test/anira_backoff_probe --shape 4:32:1:10:2:100 --events 200 --budget 3 --idle-seconds 2

``--help`` lists the options (the metrics, the gaps, delays and deadlines, the events per condition
and the time budget that shortens the long ones). ``--rounds N`` splits every condition into N
rounds, each running every shape in turn, so that a load that comes and goes falls on every shape
alike; use it to rank shapes on a machine others use. Pin it to cores nothing else uses, and give
the inference threads real-time rights where the numbers should be an audio machine's: without
them (``ulimit -r`` 0 on Linux) they run in the scheduler's normal class, and a loaded machine
delays every wake-up by milliseconds.

On CI the probe runs on a dispatch of ``build_benchmark`` alone (job ``backoff_probe``), never on a
pull request or in the queue: on ``ubuntu-24.04``, ``ubuntu-24.04-arm``, ``macOS-latest``,
``windows-latest`` and ``windows-11-arm``, each leg measuring the shapes of the job's
``BACKOFF_SHAPES`` and uploading its CSV as the artifact ``backoff-probe-<leg>``. Each Linux image
has a second leg, ``-rt``, which runs the probe under ``sudo``, where its threads get
``SCHED_FIFO``. Each leg interleaves the shapes in five rounds. To measure other shapes, change
``BACKOFF_SHAPES`` on a branch and dispatch the workflow on that branch's ref (the Actions tab's
"Run workflow", or ``gh workflow run build_benchmark.yml --ref <branch>``); the benchmark legs run
too. A second dispatch on the same ref cancels a run still in progress, its probe legs included
(the workflow's concurrency group): wait for a run's artifacts before dispatching again. The
runners are shared virtual machines: their numbers rank shapes and promise no latency.
:ref:`usage-backoff` has the table of the measurement behind the shipped schedule.

.. _contributing-realtime-harness:

The real-time harness
---------------------

``anira_realtime_harness`` (``test/scheduler/realtime_harness.cpp``) counts the blocks a host paced
at its device period misses on the machine it runs on, through the public API alone. Each of its
``--hosts`` threads is an audio callback woken at its block's period by an absolute sleep, as a
device's callback comes (every host on the same phase, the worst case), and processes ``--sessions``
Hard handlers in turn, one ``InferenceHandler::process()`` of ``--block`` samples each. The model's
window is the block, on an engine of the harness's that needs no model file and spins its inference
for ``--load`` times the block's period of the thread's CPU time (the wall clock on Windows), so
that a preemption delays it as it would a model. With ``--spike-every N`` one inference of every Nth
block spins ``--spike-factor`` times as long: a transient overload of a known size, on the same
blocks on both sides of a comparison. The handlers run under worker execution on ``--threads``
realtime threads, idle under ``--wait`` (and at ``SCHED_FIFO`` ``--thread-fifo`` where the release
lets a host set it), at the latency their prepare computes.

Each block's samples are its call's index plus one, so a block that comes back carrying anything but
the index its latency names (the zeros of a miss or of a dropped hop, a stale result) counts as
wrong, whatever the call's status said. Per run the harness appends one CSV row: the process calls
counted (after ``--warmup`` seconds), those that returned ``ANIRA_MISSED``, the blocks delivered
wrong, any other status, the callbacks, those that ran past their period, the periods the host
skipped behind one, and p50, p99 and max (nearest rank, as the probe's) of a call, of a callback and
of a callback's wake past its period's start. The paced threads allocate nothing and touch no new
page: the vectors are sized and touched before the loop. The host threads ask for ``SCHED_FIFO``
(``--host-fifo``, 70 by default, 0 for none) and, on Linux, a timer slack of 1 ns; the stderr line
says whether they got it, and the library's log what the inference threads got.

It builds against 3.0.0-alpha.5 as well (that release's thread-count setter; it sets its threads'
``SCHED_FIFO`` 50 itself, so give the later side ``--thread-fifo 50`` to compare at one priority),
so that one source measures both sides of a scheduler change: #338 ran it against ``main``'s job
queue and the run list. Nothing builds it against that release automatically. Like the probe
it is no test and has no ctest entry, and it is built with every desktop test tree:

.. code-block:: bash

    cmake --build build/probe --target anira_realtime_harness
    # one host thread, eight sessions, each inference a fifth of the block's period, two threads
    taskset -c 8-15 build/probe/test/anira_realtime_harness --sessions 8 --load 0.2 --threads 2 \
          --seconds 20 --label heavy --out harness.csv

``--help`` lists the options. Pin it to cores nothing else uses, and give it real-time rights where
the misses should be an audio machine's: in the normal class a loaded machine delays the host's own
wake-ups by milliseconds, which shows as overruns and wake times, not as anira's misses.

The web package
---------------

The ``wasm-abi`` preset is ``wasm-release`` plus ``ANIRA_WITH_ABI_TESTS``, the one test option
WebAssembly allows. It needs the emsdk of :doc:`../web-api/installation_building` and ``tsc`` on the
``PATH`` (``--emit-tsd`` runs it):

.. code-block:: bash

    cmake -P extras/fetch-models.cmake   # the model fixtures: anira_em_oom, the browser test and the model-file example read them
    cmake --preset wasm-abi && cmake --build --preset wasm-abi
    cmake --build --preset wasm-abi --target anira_abi_wasm_gates   # the ABI gates under node

    cd web && npm install
    npm test                           # unit tests under node, no build needed
    npm run build                      # tsc && vite build
    npm run examples                   # type-check and build web/examples/*
    node test/browser/run.mjs chromium # or firefox; needs Playwright (CI: 1.64.1)

The browser test renders the package's pages and the examples' check pages (processor-and-engine's
also under Vite's dev server), offline contexts of render sizes 256 and 480 where the browser takes
``renderSizeHint``, and in Chromium a live ``AudioContext`` (``live.html``); headless Firefox keeps
a live context suspended. ``run.mjs`` starts Chromium with ``--disable-audio-output``: every
context then plays into the browser's fake output, a timer that asks for callbacks of 481 frames
on a regular grid, on a machine with a sound card as on a CI runner without one. ``live.html``
compares ``measureRenderGeometry`` with the context's ``baseLatency``, which describes that output;
a real device may hand the browser its callbacks in bunches (two or three at a time from an ALSA
card), and the page's comparisons then fail on every run.

A page that changes something in the middle of an offline render needs a known point to do it at,
never a timer: a render runs some hundred times faster than real time, and Firefox has no
``OfflineAudioContext.suspend``. Hold the render thread instead: with a worklet node of the page's
ahead of anira's (``render-gate.js``, ``growth.html``), outside every anira callback, so a re-prepare
can run while the render stands still; or with a JavaScript processor whose ``pre_process`` holds a
chunk (``variants-worklet.js``), where a call that waits for the render callback must open the gate
first. The wasm gates are listed in :doc:`abi`.
