Errors and logging
==================

anira reports a failure in one of two ways, never both for the same event on a control path: a call
that can hand the failure back hands it back and stays quiet; anira logs only where there is nobody
to hand it to; the real-time entries do both, because nobody checks their return on every block. The
runtime half of this page is the handler's (:ref:`usage-status`): ``rt_error``, the per-handler latch
and the drain summary.

The rule
--------

Every fallible C entry returns an ``anira_status``: negative values are failures, ``ANIRA_OK`` and
the positive values successes. An entry that can fail for more than one reason takes a caller-owned
``anira_error`` as its last parameter and writes the status and a message into it; the C++ face
throws it as an ``anira::Error``.

1. **Returned, not logged.** A control-path entry that fails (``prepare``, a loader, a setter, a
   create) writes the diagnosis into your ``anira_error`` and returns the status; C++ throws it. No
   log record: the message is yours.
2. **Logged, because there is no caller.** Where nothing can receive a status, anira logs one Error
   record: a failure inside a destroy or a void entry, on a thread anira owns (the inference
   threads, the drain thread), a sink that misbehaves, and ``ANIRA_ERROR_INTERNAL`` (below).
3. **Both, on the real-time path.** An ``ANIRA_NONBLOCKING`` entry (``process``, ``push_data``,
   ``pop_data``, ``submit``) has no ``anira_error``, so a refusal returns its failure status (with a
   delivered count of 0), records the status on the handler and pushes one record into the
   real-time log queue (:ref:`logging-realtime`). A missed block is no refusal: ``ANIRA_MISSED`` is
   a success, the buffers hold what the miss policy chose, and nothing is recorded or logged for the
   handler (the operational "missing samples" Warning, once per prepare, is the site's).

``anira::Error`` derives from ``std::runtime_error``: ``.status`` is the ``anira_status``,
``what()`` anira's message (the entry's name and the status text when the entry carries no error
record).

.. code-block:: cpp

    #include <anira/anira.hpp>

    try {
        anira::ModelConfig cfg = anira::ModelConfig::from_file("model.json");
        anira::ContextConfig context;
        context.log_level(ANIRA_LOG_WARNING);
        if (cfg.upgraded()) {
            // a 2.x document, upgraded in memory: a success (ANIRA_SUCCESS_UPGRADED), reported
            // as a flag on the handle rather than as an exception
            std::fprintf(stderr, "model.json is a 2.x file; write it out with to_json()\n");
        }
    } catch (const anira::Error& e) {
        // e.status: ANIRA_ERROR_NO_SUCH_FILE, ANIRA_ERROR_JSON, ...; e.what(): the message
        std::fprintf(stderr, "%s: %s\n", anira_status_string(e.status), e.what());
        return 1;
    }

In C, initialise the record with ``ANIRA_ERROR_INIT`` and test with ``ANIRA_FAILED``, never with ``!=
ANIRA_OK`` (a minor release may add positive statuses; ``ANIRA_SUCCESS_UPGRADED`` is one already).
Pass ``NULL`` for the ``anira_error`` when you do not want the message; the status is returned either
way, and out-parameters are left untouched on failure.

.. code-block:: c

    #include <anira/abi/config.h>

    anira_error err = ANIRA_ERROR_INIT;
    anira_model_config* cfg = NULL;
    anira_status status = anira_model_config_from_json_file("model.json", &cfg, &err);
    if (ANIRA_FAILED(status)) {
        fprintf(stderr, "%s: %s\n", anira_status_string(err.status), err.message);
        return 1;
    }
    if (status == ANIRA_SUCCESS_UPGRADED) {
        fprintf(stderr, "model.json is a 2.x file; write it out with anira_model_config_to_json\n");
    }

What a message contains
-----------------------

The reason comes first and the place second, so the reason survives truncation:

- a model the engine refused: ``"<engine>: <path>: <engine text>"`` (``memory`` in place of the path
  for a model loaded from bytes), ``ANIRA_ERROR_MODEL_LOAD``; an
  engine that failed at run time or in the warm-up, ``ANIRA_ERROR_ENGINE``, the same shape; an engine
  not in the build, ``ANIRA_ERROR_NOT_SUPPORTED``;
- a model file that does not resolve to a readable file: ``ANIRA_ERROR_NO_SUCH_FILE`` with the
  resolved absolute path and the engine, checked by anira before any engine sees the path, so the
  message is the same on every engine;
- a JSON document: ``ANIRA_ERROR_JSON`` with the key path and the value (``models[0].engine: "foo"
  is not one of ...``);
- prepare-time legality: ``ANIRA_ERROR_CONFIG`` with the tensor's canonical name and what disagrees
  (a window against its axis, a name the export lacks, an extension kind nobody consumes).

``anira_error::message`` holds 512 bytes (``ANIRA_ERROR_MESSAGE_CAPACITY``), UTF-8, NUL-terminated,
cut at the end; the record is 520 bytes on every target, so it lives on the stack, in a struct or in a
WebAssembly allocation of ``anira_sizeof(ANIRA_STRUCT_ERROR)``.

``ANIRA_ERROR_INTERNAL`` is a bug in anira, an exception the firewall could not classify: a
returned failure anira also logs, once, at Error, with the entry's name. Report it with the log line.
The other is a Promise from a JavaScript processor's ``prepare`` or ``init`` on the web, once per
scope (:ref:`below <logging-js-promise>`).

**The trace flag.** ``ANIRA_LOG_FLAG_TRACE_FAILURES`` (``context.log_flags(...)``,
``anira_context_config_set_log_flags``, the ``flags`` of ``anira_log_desc``) makes every failed status
also an Error record, the ``anira_error`` message prefixed by the entry and the status: for an
application that swallowed the status when all you have is the device log. Off by default; in effect
while a context that set it lives (counted across contexts).

.. _logging-realtime:

The real-time path
------------------

An ``ANIRA_NONBLOCKING`` entry that refuses does at most three things:

1. It returns the failure status; a form with a count writes 0 (the multi forms zero their
   ``delivered`` array).
2. For a contract violation, it stores the status into the handler's ``rt_error``, a relaxed atomic
   readable through ``anira_handler_rt_error(h)`` from any thread and any callback, last-wins, cleared
   by ``prepare`` and ``reset``; a plain word in the handler, readable from a crash handler and a core
   dump:

   ``ANIRA_ERROR_WRONG_CONTRACT`` (a Hard entry on an Async handler, or the reverse),
   ``ANIRA_ERROR_NOT_PREPARED``, ``ANIRA_ERROR_CONFIG`` (a submitted tensor's dtype or axis tags, a
   ring accessor's dtype, a float entry on a non-float32 ring, a host tensor whose dtype is not its
   slot's, a plan index out of range), ``ANIRA_ERROR_INVALID_STATE`` (a ``_wait`` entry without an
   inference thread inside its loop, an accessor asked outside its phase),
   ``ANIRA_ERROR_INVALID_ARGUMENT`` (a NULL buffer, a slot or channel out of range, a malformed host
   tensor), ``ANIRA_ERROR_NOT_SUPPORTED`` (a host tensor with a flag bit this library does not know),
   ``ANIRA_ERROR_NOT_FOUND`` (a selection without a plan: ``set_variant`` or ``set_backend`` for a
   variant that has no plan on that backend, ``set_plan`` on the index of a removed plan; the
   selection stays as it was, :ref:`usage-variant-switch`).

3. It pushes one fixed-size record into the core's lock-free log queue, at Error, flagged
   ``ANIRA_LOG_RECORD_REALTIME | ANIRA_LOG_RECORD_CONTRACT_VIOLATION``.

Two statuses reach ``rt_error`` from elsewhere, each logged by its own latched record rather than
as a violation: ``ANIRA_ERROR_ENGINE`` from the inference thread (a failed inference, whose output is
zeros), and ``ANIRA_ERROR_CAPACITY`` from the scheduler, for a hop it drops because every inference
slot is busy (the entry still returns its own status, the hop is filled under the miss policy at its
position, and the site "no free inference slot" logs one Warning per prepare). The same status
*returned* by an entry (no free ticket slot, a full ring) is back-pressure: the return value only.
An inference passed over because its block was already missed (:doc:`latency`) records nothing on
``rt_error``, since the miss was reported already; the site "inference passed over (its block already missed)" logs one Warning per
prepare.
``ANIRA_ERROR_CONCURRENT_CALL`` depends on who returns it: a driver-thread entry that overlapped
another one (two threads drive one handler) records it and logs it as a violation, like every other
refusal; a selection entry that met another one inside the handler (``set_plan``, ``set_variant``,
``set_backend``) and a ``set_static_input`` that met another store of the same slot return it and
record nothing: legal overlaps, the caller calls again. A chunk its session's ring of the run list
has no room for is recorded too (zeros at its position, one Error per prepare, "A chunk found no
room on its session's ring of the run list!"): the ring holds the whole chunk pool, so only an
anira bug gets there.

**The latch.** A record is latched per handler and per kind of status: the first occurrence after
``prepare`` or ``reset`` is logged, later ones increment a suppressed counter with one relaxed add.
No clock is read on the real-time thread. The drain thread reports counters that grew since its last
summary at most every 10 seconds ("still failing, N more suppressed", naming the handler or the
condition) without re-arming anything, and the re-arm (``prepare`` and ``reset`` for a handler,
``prepare`` for the operational sites) logs the final count; the summary runs on the drain thread, or
in ``anira_drain_log`` under ``ANIRA_LOG_DRAIN_MANUAL`` and on WebAssembly. The same latch, per site,
covers the operational conditions that would otherwise fire on every block: missing samples, an output
stream nobody pops, an engine without a model, an inference dropped for a full ring, an inference
passed over (its block already missed), a host tensor
whose dtype is not its slot's (the input is not pushed, the output is zero-filled and reports 0), a
failed inference. A failed inference (an engine exception, or an engine call that returns a
failure) zero-fills its output, never the previous job's data, sets ``ANIRA_ERROR_ENGINE`` and is one
latched record; the inference thread survives it. A processor's phase that returns a status other
than ``ANIRA_OK`` latches *that* status and its chunk delivers zeros; the hop rule latches
``ANIRA_ERROR_CONFIG``; a refused accessor latches ``ANIRA_ERROR_CONFIG`` (a dtype not the ring's),
``ANIRA_ERROR_INVALID_STATE`` (asked outside its phase) or ``ANIRA_ERROR_INVALID_ARGUMENT`` (a slot
or channel out of range), each with one record naming the entry and the slot or channel
(:ref:`processor-accessors`).

.. _logging-js-promise:

**A JavaScript callback that returns a Promise** (on the web: an engine's ``process``, a processor's
``preProcess``, ``postProcess``, ``beforeInference``, ``afterInference``, ``prepare`` or ``init``)
fails its call as one that throws does, and the scope's registry logs one Error record
(``anira.web``) naming the engine or the processor and the method, through the real-time queue
from every scope: the status the call fails with cannot say why. A Promise from ``prepare`` or
``init`` fails ``anira_handler_prepare``, whose message says only that the processor refused, so
it is logged too: an exception to rule 1, beside ``ANIRA_ERROR_INTERNAL``. The registry's latch
is per method and scope (the main thread, each inference Worker, the worklet) for the scope's life,
with no counter and no re-arm: several inference Workers may log an engine's record once per
Worker, and a later handler in a scope that logged already gets the C side's record of the failed
phase alone (:ref:`web-registry`).

Levels
------

The four levels are ``ANIRA_LOG_DEBUG`` (0) to ``ANIRA_LOG_ERROR`` (3). Every failure record is
Error; Warning is a condition the call survived (a clamped value, a process-global setting a later
context could not change, a slow plan); Info is lifecycle (a thread group started, a session
prepared); Debug additionally switches the engines' verbose output on. The context config's
``log_level`` (default ``ANIRA_LOG_WARNING``; across contexts the most verbose wins) applies to
anira's logger and is forwarded to the engines' runtimes that take one (ONNX Runtime, LiteRT,
LibTorch's c10; TFLite and ExecuTorch expose none) at each engine's init, when its first model
loads, with the level in effect then (:ref:`engines-lifecycle`).

.. list-table::
   :header-rows: 1
   :widths: 12 22 24 42

   * - anira
     - Android (logcat)
     - Apple (``os_log``)
     - What the platform keeps
   * - Error
     - ``ANDROID_LOG_ERROR``
     - ``OS_LOG_TYPE_ERROR``
     - Apple persists it to the log store, and with it the process's recent in-memory Info records.
   * - Warning
     - ``ANDROID_LOG_WARN``
     - ``OS_LOG_TYPE_DEFAULT``
     - Apple persists it.
   * - Info
     - ``ANDROID_LOG_INFO``
     - ``OS_LOG_TYPE_INFO``
     - Apple keeps it in memory only, purged as the buffer fills, unless an Error follows or a
       configuration change persists it.
   * - Debug
     - ``ANDROID_LOG_DEBUG``
     - ``OS_LOG_TYPE_DEBUG``
     - Apple captures it only while it is streamed (``log stream --level debug``, Console.app with
       debug messages on).

logcat's buffers are rings in memory; all four priorities reach them, and ``log.tag.<tag>`` raises
one tag's minimum (``adb shell setprop log.tag.anira ERROR``). On Linux, Windows and the macOS terminal
the platform sink is stdout/stderr: Error and Warning on stderr, Info and Debug on stdout.

**Release builds.** tanh-lib, whose logger anira uses, compiles Warning, Info and Debug out of its
own ``Release`` builds (``THL_LOG_COMPILED_MAX_LEVEL=1``). anira sets ``TANH_LOG_COMPILED_MAX_LEVEL``
to 4 for its private copy in every build type, so the runtime level is the only filter and a warning
exists in a shipped build.

.. _logging-prepare:

What a prepare logs
-------------------

Every successful prepare logs its measurement and then its plan report, in the group ``anira.capi``
(:ref:`usage-plan-report`): one record per plan (Info; Warning for a marginal or not real-time plan;
a worker plan's names the pickup margin its row carries beside its load, which the margin does not
move), a Warning for a pass that did not settle and for an explicit budget below its measurement,
one record for the session (its budget and the pickup margin it is sized for once per call,
:ref:`usage-pickup-margin`; the worst verdict, the latency and the entries; a Warning when the
inference threads cannot keep up), then the report at Info:

.. code-block:: text

    anira_handler_prepare: plan 0 (onnxruntime, cpu): warm-up until_stable, 6 inferences, stable; measured 1.842 ms (median 1.701 ms) on the inference threads; real-time factor 0.17 of 4 parallel inferences (load 0.04; pickup margin 0.100 ms, counted once per call): comfortable (96 % headroom)
    anira_handler_prepare: plan 0 (onnxruntime, cpu): the model's figure from an earlier prepare (6 inferences, stable, 21 s ago): 1.842 ms (median 1.701 ms); real-time factor 0.17 of 4 parallel inferences (load 0.04; pickup margin 0.100 ms, counted once per call): comfortable (96 % headroom)
    anira_handler_prepare: plan 0 (onnxruntime, cpu): warm-up until_stable, 6 inferences, stable; measured 4.849 ms (median 4.708 ms; before_inference 2.004 ms, after_inference 1.003 ms) on the inference threads; real-time factor 0.45 of 4 parallel inferences (load 0.11; pickup margin 0.100 ms, counted once per call): comfortable (89 % headroom)
    anira_handler_prepare: plan 0 (onnxruntime, cpu): the model's figure from an earlier prepare (6 inferences, stable, 21 s ago): 4.849 ms (median 4.708 ms; before_inference 2.004 ms, after_inference 1.003 ms); real-time factor 0.45 of 4 parallel inferences (load 0.11; pickup margin 0.100 ms, counted once per call): comfortable (89 % headroom)
    anira_handler_prepare: plan 1 (libtorch, cpu): warm-up until_stable, 5 inferences, stable; measured 9.100 ms (median 8.870 ms) on the inference threads; real-time factor 0.85 of 1 parallel inference (load 0.85; pickup margin 0.100 ms, counted once per call): marginal (15 % headroom); the stream may miss blocks under load
    anira_handler_prepare: plan 0 (onnxruntime, cpu): the warm-up did not settle in 32 inferences (the last four 1.701-2.380 ms); the budget is their maximum, 2.380 ms
    anira_handler_prepare: plan 0 (onnxruntime, cpu): the warm-up did not settle in 40 inferences (over the measured window lengths; the largest window's: the last four 1.812-1.890 ms); the budget is their maximum, 1.890 ms
    anira_handler_prepare: plan 0 (onnxruntime, cpu): measured 1.842 ms per inference, above the explicit budget 1.500 ms; the latency is sized for 1.500 ms
    anira_handler_prepare: plan 0 (onnxruntime, cpu): no warm-up; real-time factor 0.47 of 4 parallel inferences (load 0.12; pickup margin 0.100 ms, counted once per call) from the explicit budget 5.000 ms: unmeasured
    anira_handler_prepare: plan 1 (libtorch, cpu): warm-up until_stable, 5 inferences, stable; measured 48.120 ms (median 47.990 ms) on the inference threads; real-time factor 4.51 of 4 parallel inferences (load 1.13; pickup margin 0.100 ms, counted once per call): NOT real-time on this machine; the stream will miss blocks, which on_miss fills
    anira_handler_prepare: budget 48.120 ms, measured (the slowest of 2 plans), pickup margin 0.100 ms, counted once per call: not real-time; the inference threads cannot keep up (every hop brings 4.51 hop periods of inference for 4 parallel inferences): latency 3072 samples and 12 entries are sized for one host block's burst, and the stream will miss blocks
    anira_handler_prepare: budget 1.842 ms, measured (the slowest of 1 plan), pickup margin 0.100 ms, counted once per call: comfortable; latency 512 samples, 4 entries
    anira_handler_prepare: plan report: plans 1, input slots 1, output slots 1, selected plan 0
    anira_handler_prepare: plan 0: variant 0, engine onnxruntime, provider cpu, execution worker, budget 1.842 ms (measured), pickup margin 0.100 ms, memory unified

These lines come from different prepares; one prepare writes one measurement record per plan, then
its Warnings, the session record and the report. The plan line names the handler's execution
(:ref:`usage-execution`) and the pickup margin the row carries (``pickup_margin_ms``,
:ref:`usage-pickup-margin`; 0.000 ms for an inline plan).

**A flexible window's estimate.** Where the calls vary in length (a flexible window,
:ref:`usage-flexible-windows`) each plan's measurement record is followed by one Info record naming
the estimate of a window's time its figures read and why: the line through the two measured ends,
with where the middle point lay; the curve through the three points, with how far the middle lay
above the line; or, without a measurement, the explicit budget for every window. Its measurement
record counts every pass's inferences and names the largest window's figure. Under a measured
budget the session's record names the peak of the estimate the session is sized for, at or above
every plan's at each window (:ref:`latency-window-time`), which may lie above every plan's own
figure:

.. code-block:: text

    anira_handler_prepare: plan 0 (my.engine, cpu): estimate: line through the windows 64 and 4128 (0.226 and 1.858 ms), the middle point (window 2080, 1.037 ms) 0.001 ms above it, within the warm-up's tolerance of 0.207 ms
    anira_handler_prepare: plan 1 (my.engine, cpu): estimate: curve, the middle point lay 0.471 ms above the line, beyond the warm-up's tolerance of 0.304 ms: the parabola through the windows 64, 2080 and 4128 (0.111, 1.522 and 2.005 ms), only between the two ends
    anira_handler_prepare: plan 2 (my.engine, cpu): estimate: line through the windows 64 and 4128 (0.109 and 1.881 ms), the middle point (window 2080, 0.655 ms) on or below it
    anira_handler_prepare: budget 2.025 ms, measured (the peak of an estimate covering 3 plans at each window), pickup margin 0.100 ms, counted once per call: comfortable; latency 4260 samples, 272 entries

**A range counted in steps of its smallest block.** A Hard block range without
``host_block_quantum`` whose ``host_block_min`` is below one anchor element (a control-rate model's
fractional blocks) is counted in multiples of that smallest block; before anything is built the
prepare logs one Warning naming the step, as a fraction of an anchor element, and the field a host
with finer blocks declares (:ref:`usage-fractional-blocks`):

.. code-block:: text

    anira_handler_prepare: host blocks counted in steps of host_block_min (1/32 of an anchor element); declare host_block_quantum if the host's blocks are finer

**An inline handler.** Under ``ANIRA_EXECUTION_INLINE`` a plan's record names the mode and the
inline load against the resolved driver ratio, which its verdict reads (:ref:`usage-plan-report`),
in place of the load of parallel inferences; its pass ran on the preparing thread. The session's
record names the execution, the ratio and the largest inline load of its plans instead of a
budget and a pickup margin, since the session is sized for no inference time and no pickup; an explicit budget below a plan's
measurement is no Warning there (the verdict says what fits). Over a block range from 1 sample a
model of 0.05 ms is not real-time at 48 kHz, one sample's period being 20.8 µs:

.. code-block:: text

    anira_handler_prepare: plan 0 (anira.v2.custom, cpu): warm-up until_stable, 6 inferences, stable; measured 0.050 ms (median 0.048 ms) on the preparing thread; real-time factor 0.00, execution inline (inline load 2.40 against the driver ratio 0.50): NOT real-time on this machine; the host's callback will overrun, which no miss policy fills
    anira_handler_prepare: execution inline, driver ratio 0.50, inline load 2.40 at most, budget measured (the slowest of 1 plan): not real-time; latency 511 samples, 2 entries
    anira_handler_prepare: plan 0: variant 0, engine anira.v2.custom, provider cpu, execution inline, budget 0.050 ms (measured), pickup margin 0.000 ms, memory unified

A forced inline prepare whose engines do not set ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` writes one
Warning naming those plans (``execution inline on an engine without
ANIRA_ENGINE_FLAG_REALTIME_SAFE, plan 0 (onnxruntime): ...``), and so does an
``anira_handler_add_variant`` of an inline handler for the plans it adds, its record opened by the
entry's name. Set the context's
level to ``ANIRA_LOG_INFO`` to see the Info records; a default run (Warning) shows the problems alone.

**A hybrid handler.** Under ``ANIRA_EXECUTION_HYBRID`` (:ref:`its contract option <usage-hybrid>`) a
plan's record reads the two loads its verdict takes the worse of: the load of its ``k`` parallel
inferences, as a worker plan's, and the driver thread's share of a block against the driver ratio.
Beside them it prints the largest delay of a call's batch in calls, with the pickup margin it counts
once per call, and the inline load, what the driver thread takes when no inference thread is free;
its pass ran on the preparing thread. The session's record is a worker's with the execution, the
ratio, ``k`` and that delay in front. A forced hybrid that can gain nothing writes one Info record
of why it resolved to inline, and an ``anira_handler_add_variant`` whose plan needs more calls than
the stream is sized for writes a Warning. Over hop 512 at 48 kHz, a block of 2048, 3 realtime
threads (``ANIRA_WAIT_SPIN_BACKOFF``) and a 30 ms budget:

.. code-block:: text

    anira_handler_prepare: plan 0 (anira.v2.custom, cpu): no warm-up; real-time factor 2.81 of 4 parallel inferences, execution hybrid (load 0.70; the driver thread's share 0.71 against the driver ratio 0.50; a call's batch collected up to 1 calls later, pickup margin 0.100 ms, counted once per call; inline load 2.81, the driver thread alone) from the explicit budget 30.000 ms: unmeasured
    anira_handler_prepare: execution hybrid, driver ratio 0.50, 4 parallel inferences, a call's batch collected up to 1 calls later, budget 30.000 ms, explicit, pickup margin 0.100 ms, counted once per call: unmeasured; latency 2048 samples, 16 entries
    anira_handler_prepare: execution hybrid resolves to inline: no call of the host block range runs two inferences (host_block_max 512 samples of the anchor: 1 at most)

**What auto chose.** Under ``ANIRA_EXECUTION_AUTO`` the prepare writes one Info record of the
execution it resolved and why, ahead of the build's records: inline, where every promise is there
and every plan's inline load is below the ratio, or worker, naming the first promise or plan that
kept it from inline (a plan by its entry, its variant in a pipeline of several and its backend)
and whether anything was built inline first. A figure known before the build (the explicit
budget, or the model's figure from an earlier prepare) that does not fit decides worker with
nothing built inline. Where the figure index lacked a plan's inline figure, the inline build's
pass measured it; a plan whose pass figure did not fit made the prepare build the handler again
as worker, and the one record, worker's, says so:

.. code-block:: text

    anira_handler_prepare: execution auto resolves to worker: models[0] on onnxruntime runs on an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE; nothing is built inline
    anira_handler_prepare: execution auto resolves to worker: every plan: inline load 240.00, not below the driver ratio 0.50 (the explicit budget, 5.000 ms per inference); nothing is built inline
    anira_handler_prepare: execution auto resolves to worker: models[0] on anira.v2.custom: inline load 2.40, not below the driver ratio 0.50 (the model's figure, 0.050 ms per inference); nothing is built inline
    anira_handler_prepare: execution auto resolves to worker: models[1] of variants[1] on my.engine: inline load 2.40, not below the driver ratio 0.50 (the inline pass's figure, 0.050 ms per inference); built again as worker
    anira_handler_prepare: execution auto resolves to inline: every plan's engine and every filled inference hook promise real-time safety, and every plan's inline load is below the driver ratio 0.50 (0.47 at most)

**The scheduling class.** Every prepare writes one Info record of the handler's scheduling class
and value (:ref:`usage-contract-options`, ``scheduling``), ahead of the build's records: the pair
the contract set, or what ``ANIRA_SCHEDULING_AUTO`` resolved it to, and which of the two:

.. code-block:: text

    anira_handler_prepare: scheduling realtime, priority 80 (auto resolves the contract to it)
    anira_handler_prepare: scheduling realtime, priority 60 (as the contract sets it)

**The hooks' times.** A plan whose row has hook times (``anira_plan_info.hook_source`` other than
``ANIRA_HOOK_SOURCE_NONE``: the pipeline's processor fills ``before_inference`` or
``after_inference``) names what the processor's two hooks took of the figure beside the median, as
the third and fourth line do; both hooks are named when either is filled, an unfilled one with
0.000 ms. A plan without hook times reads as the first two lines (:ref:`usage-plan-report`).

**An add.** ``anira_handler_add_variant`` on a prepared handler (:ref:`usage-variant-set`) writes the
same measurement record for each plan it brings, at the same levels, under the variant, the plan's
index and the plan's entry, and a pass of its own says that it ran beside the playing stream:

.. code-block:: text

    anira_handler_add_variant: variants[1]: plan 1 (models[0] on onnxruntime): warm-up until_stable, 6 inferences, stable; measured 1.842 ms (median 1.701 ms) on the inference threads, beside the playing stream; real-time factor 0.17 of 4 parallel inferences (load 0.04; pickup margin 0.100 ms, counted once per call): comfortable (96 % headroom)
    anira_handler_add_variant: variants[2]: plan 2 (models[0] on onnxruntime): the model's figure from an earlier prepare (6 inferences, stable, 21 s ago): 1.842 ms (median 1.701 ms); real-time factor 0.17 of 4 parallel inferences (load 0.04; pickup margin 0.100 ms, counted once per call): comfortable (96 % headroom)
    anira_handler_add_variant: variants[3]: plan 3 (models[0] on onnxruntime): no warm-up; real-time factor 0.47 of 4 parallel inferences (load 0.12; pickup margin 0.100 ms, counted once per call) from the explicit budget 5.000 ms: unmeasured
    anira_handler_add_variant: variants[1]: plan 1 (models[0] on onnxruntime): warm-up until_stable, 6 inferences, stable; measured 4.849 ms (median 4.708 ms; before_inference 2.004 ms, after_inference 1.003 ms, estimated from the last prepare) on the inference threads, beside the playing stream; real-time factor 0.45 of 4 parallel inferences (load 0.11; pickup margin 0.100 ms, counted once per call): comfortable (89 % headroom)
    anira_handler_add_variant: variants[2]: plan 2 (models[0] on onnxruntime): the model's figure from an earlier prepare (6 inferences, stable, 21 s ago): 4.849 ms (median 4.708 ms; before_inference 2.004 ms, after_inference 1.003 ms, estimated from the last prepare); real-time factor 0.45 of 4 parallel inferences (load 0.11; pickup margin 0.100 ms, counted once per call): comfortable (89 % headroom)

Under a processor that fills an inference hook (the last two lines) an added plan's figure is the
engine's pass plus the hooks' times of the last prepare, since an add's pass does not call the
processor: the record names the two times it added and says that they are an estimate
(``ANIRA_HOOK_SOURCE_ESTIMATED``, :ref:`usage-variant-set`). An added plan that reuses a figure an
earlier prepare measured with the hooks reads as a prepare's reused line, without that mark.

Beside an inline stream the record of an added plan reads as an inline prepare's, its pass "on the
calling thread, beside the playing stream". Behind the records the add writes the Warning above for
the plans it adds whose engines do not set ``ANIRA_ENGINE_FLAG_REALTIME_SAFE``, and, where
``ANIRA_EXECUTION_AUTO`` chose inline at the last prepare, one Warning that names every plan it
adds that auto would not have chosen inline for, with what it lacks (:ref:`usage-variant-cost`).

An add writes no session record (the stream's budget, latency and entries do not move in it), and
its own Warnings are in :ref:`usage-variant-cost`.

Delivery
--------

**Control path.** The sinks run synchronously on the thread that logs, before the entry returns: the
platform sink (one ``__android_log_print`` / ``os_log`` / ``fprintf`` plus ``fflush`` per record), the
file sink (flushed per record) and the host callback. A record emitted before a status is returned is
at the sink before you see the status: in logd's queue on Android, in the log store's shared memory on
Apple, in the kernel on stdio (stderr is unbuffered, stdout flushed per record even when redirected,
so a non-flushing ``abort()`` loses nothing).

**Real-time path.** A real-time record waits in the queue until it is drained: by the drain thread
every ``drain_interval_ms`` (default 10 ms; a low-priority thread named ``anira-log``, so that under
contention delivery is delayed rather than competing with the audio; the core starts it with the
first context and stops and joins it when the last context and handler are destroyed, flushing the
queue on the destroying thread; at process exit on Linux and macOS the core's exit handler does the
same on the exiting thread, before the logger's static state is torn down), or by the host through
``anira_drain_log()`` under
``ANIRA_LOG_DRAIN_MANUAL``. That window is the only place a record can be lost, and it is closed where
it matters: **when a** ``[main-thread]`` **entry fails, it drains the real-time queue on the failing
caller's thread before it returns**, so the records that preceded the failure are in front of you
before you act on it (not for ``[callback-safe]`` entries, and not inside a sink). The drain is
lock-free and the queue multi-consumer, so a real-time record may arrive on the failing caller's thread
as well as on the drain thread. Releasing the last handler and ``anira_shutdown`` (``anira::shutdown()``)
drain it too.

**Manual mode and WebAssembly.** Under ``ANIRA_LOG_DRAIN_MANUAL`` there is no thread: the host pumps
``anira_drain_log`` (``anira::drain_log()``; ``anira.drainLog()`` or ``anira.startLogPump()`` on the
web) from a timer and once more after any failed call. The queue is the process's, so one pump drains
every handler. WebAssembly has no drain thread: ``ANIRA_LOG_DRAIN_THREAD`` is coerced to manual with a
warning, and a page that never pumps never sees a real-time record.

**A full queue** drops and counts records until the next drain, which reports how many were lost.
``queue_capacity`` (``log_queue_capacity``, rounded up to a power of two and clamped to [64, 65536],
fixed once the first context created the core) against the burst rate times the drain interval is the
rule of thumb.

**On a crash** everything a control-path call logged is at its sink; what is in the real-time queue,
and whatever a host sink buffered, is lost. anira installs no signal, crash or terminate handler and
makes no async-signal-safety promise for ``anira_drain_log``: keep the last records on the host side
(below).

Sinks
-----

The host owns the sinks; the context config says which run.

**The platform sink** is on by default: logcat on Android, ``os_log`` on macOS and iOS (on macOS also
stdout/stderr, and stdout/stderr *only* while a debugger is attached), stdout/stderr on Linux and
Windows, the browser console by level on WebAssembly (``console.debug`` … ``console.error``; tanh-lib's
own stderr sink, which the glue would print as ``console.error`` for every level, stays off there).
``ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK`` switches it off while that context lives (counted across
contexts), for a host that shows its own log or a DAW that mirrors stderr; the JavaScript log hook
(``anira.setLogSink()``, ``anira_em_set_log_hook``) takes the same hold while it is set, on every
thread, so a record reaches the console once, at its level. The hook hands a record to the registry
of the scope that logs it: the page's sink on the main thread; on an inference Worker or the audio
worklet that scope's ``scopeRegistry().logSink``, ``consoleLogSink`` unless the scope's module
sets another (``null`` drops them), so a Worker's own records still reach its console. A scope
without a registry (a Worker whose module defined nothing, or that has no module; the audio
worklet without a JavaScript processor) has its records written to its console as the platform
sink writes them, once, at their level.

**The host sink.** ``log_sink(callback, user_data)`` (``anira_context_config_set_log_sink``, the
``callback`` of ``anira_log_desc``) receives **every** record the platform sink would, as an
``anira_log_record``: ``level``, ``flags`` (``ANIRA_LOG_RECORD_REALTIME`` through the queue,
``ANIRA_LOG_RECORD_CONTRACT_VIOLATION`` when the C layer or the wrapper raised it), ``dropped_before``
(records the queue lost before this one), ``sequence``, ``timestamp_ms`` (UTC), ``monotonic_ns``,
``group`` (``"anira.<component>"``) and ``message``, valid until the callback returns. The sink runs on
whichever thread logs, never on the driver thread, possibly under anira's lifecycle lock, and must not
call anira. A context's sink is called only while that context lives: destroying it unregisters the
sink and waits for a call in flight.

A sink that must survive a crash keeps a ring the host's own crash handler writes out. The sink side
may allocate and lock, the crash handler may not, so the ring is fixed storage, each slot written
completely before it is published, and the handler uses ``write(2)`` only:

.. code-block:: c

    enum { k_slots = 64, k_line = 320 };
    static struct { unsigned len; char text[k_line]; } g_ring[k_slots];
    static atomic_uint g_next;      /* records ever written */
    static int g_crash_fd = -1;     /* opened once at start-up: open(path, O_WRONLY|O_CREAT|O_APPEND) */

    static void ANIRA_CALL ring_sink(const anira_log_record* r, void* user_data) {
        (void)user_data;
        unsigned slot = atomic_fetch_add(&g_next, 1u) % k_slots;
        int n = snprintf(g_ring[slot].text, k_line, "%lld %s%s %s\n",
                         (long long)r->timestamp_ms,
                         (r->flags & ANIRA_LOG_RECORD_REALTIME) ? "[rt] " : "",
                         r->group, r->message);
        g_ring[slot].len = n < 0 ? 0u : (n >= k_line ? k_line - 1u : (unsigned)n);
    }

    /* the host's crash handler; async-signal-safe: no malloc, no stdio, no locks */
    static void flush_ring_on_crash(void) {
        unsigned end = atomic_load(&g_next);
        unsigned begin = end > k_slots ? end - k_slots : 0u;
        for (unsigned i = begin; i < end; ++i) {
            write(g_crash_fd, g_ring[i % k_slots].text, g_ring[i % k_slots].len);
        }
    }

    /* context.log_sink(ring_sink) or anira_context_config_set_log_sink(config, ring_sink, NULL) */

One slot may be torn when the crash lands inside a ``snprintf``: the price of a lock-free ring, and
why the handler writes the slot's recorded length rather than scanning for a terminator.

Where to look
-------------

anira files every record under its own identity: the Android tag and the Apple subsystem and category
are ``anira``, and every line reads ``[<source>][<group>] <message>``, ``source`` being ``native`` or
``rt`` and ``group`` ``anira.<component>`` (``anira.core``, ``anira.scheduler``, ``anira.config``,
``anira.system``, ``anira.engine.<engine>``, ``anira.web``, ``anira.capi``). A host that also uses
tanh-lib has a second logger under ``thl``, which anira never touches, with a shared or a static anira
(anira's own copy lives in ``thl::anira``: :ref:`host-tanh-lib`).

- **Android:** ``adb logcat -s anira:W`` for anira's warnings and errors, ``adb logcat -s anira`` for
  everything at the runtime level, ``adb logcat -s anira onnxruntime tflite ExecuTorch`` with the
  engines; ``adb shell setprop log.tag.anira DEBUG`` lowers the tag's minimum for the session.
- **macOS and iOS:** ``log stream --predicate 'subsystem == "anira"' --level info`` while the app runs
  (``--level debug`` for Debug), ``log show --predicate 'subsystem == "anira"' --last 1h`` afterwards,
  or Console.app with the subsystem in the search field and *Include Info Messages* / *Include Debug
  Messages*. Under a debugger on macOS the lines are on stdout/stderr (the Xcode console), not in
  ``log``.
- **Linux and Windows:** stderr for Error and Warning, stdout for Info and Debug; a plugin host shows
  them where it shows its own stderr, or not at all, which is what the host sink is for.
- **WebAssembly:** the browser console by level, through the log hook or the platform sink; the page
  pumps ``anira.drainLog()`` (``startLogPump``) for real-time records.
- **The engines** keep their own tags: ONNX Runtime's ``onnxruntime``, LiteRT's and TFLite's
  ``tflite``, ExecuTorch's ``ExecuTorch``, LibTorch's c10 warnings on stderr; anira forwards its level
  to those that take one and never re-logs their output.

**Privacy.** Every argument of anira's ``os_log`` calls is ``%{public}s``, and logcat has no private
mode: anyone with the device log (a customer's sysdiagnose included) sees model paths, tensor names
and engine messages. Keep personal data out of model paths.

Exceptions and app boundaries
-----------------------------

- ``anira/anira.hpp`` throws ``anira::Error`` and nothing else for a failed call (an allocation
  failure is ``std::bad_alloc``). Constructors throw, so a handle is never half-built; destructors,
  moves and ``native()`` are ``noexcept``; the wrapper catches and logs nothing. An exception-free mode
  (``ANIRA_CXX_NO_EXCEPTIONS``, ``anira::Result<T>``) comes with a later pre-release, and
  ``anira.hpp`` refuses the macro until then.
- The C entries never let an exception out: every control-path entry's function-try-block handler is
  the firewall, which turns ``std::bad_alloc`` into ``ANIRA_ERROR_OUT_OF_MEMORY``, anira's own
  exception into its status, an engine's into ``ANIRA_ERROR_MODEL_LOAD`` / ``ANIRA_ERROR_ENGINE``, and
  anything else into ``ANIRA_ERROR_INTERNAL``. Every entry is ``ANIRA_NOEXCEPT``, so an exception that
  escaped would be a deterministic ``std::terminate``, not undefined behaviour in an ``extern "C"``
  frame; exception types never leave ``libanira``. A failure inside a destroy or a void entry is
  logged once and swallowed.
- Real-time entries are ``noexcept`` and ``ANIRA_NONBLOCKING``, and nothing inside them throws by
  contract (throwing allocates; unwinding may take a global lock). Never throw in an audio callback of
  your own either: a plugin host (CLAP, VST3, AU, LV2) does not catch it. The wrapper's throwing methods
  are configuration-time only; the Hard entries cannot throw by construction.
- **App boundaries.** A C++ exception must not cross into Java, Objective-C or JavaScript: the glue
  checks the status and translates. JNI, with the C entries:

  .. code-block:: cpp

      extern "C" JNIEXPORT jlong JNICALL
      Java_com_example_Model_load(JNIEnv* env, jobject, jstring jpath) {
          const char* path = env->GetStringUTFChars(jpath, nullptr);
          anira_error err = ANIRA_ERROR_INIT;
          anira_model_config* cfg = nullptr;
          const anira_status status = anira_model_config_from_json_file(path, &cfg, &err);
          env->ReleaseStringUTFChars(jpath, path);
          if (ANIRA_FAILED(status)) {
              env->ThrowNew(env->FindClass("java/io/IOException"), err.message);
              return 0;
          }
          return reinterpret_cast<jlong>(cfg);
      }

  Objective-C++, with the C++ face: catch ``anira::Error`` at the method boundary and return an
  ``NSError``, never an ``NSException``:

  .. code-block:: objc

      - (BOOL)loadModelAtPath:(NSString*)path error:(NSError**)error {
          try {
              _config = std::make_unique<anira::ModelConfig>(
                  anira::ModelConfig::from_file(path.fileSystemRepresentation));
              return YES;
          } catch (const anira::Error& e) {
              if (error != nil) {
                  *error = [NSError errorWithDomain:@"anira"
                                               code:e.status
                                           userInfo:@{NSLocalizedDescriptionKey: @(e.what())}];
              }
              return NO;
          }
      }

  Both may log at their boundary; that is the platform's idiom for an app-level error, not anira's
  duplicate.

The design record behind this page is ``docs/anira-v3-error-and-log-strategy.md``; recipes for a log
that stays empty are in :doc:`troubleshooting`.
