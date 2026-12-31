.. _usage-handler:

The pipeline and the handler
============================

A **pipeline** says what a handler runs: one inference stage (the model config, or several
variants of one form, and its candidate backends), at most one processor, and the custom engines
its entries name. An
:cpp:class:`anira::InferenceHandler` is created from it on a context and prepared with a contract.

.. code-block:: cpp

    anira::Pipeline pipeline;
    pipeline.add_inference(model);                            // the default candidate set
    // pipeline.add_inference(model, {anira::BackendId{...}}) // or named candidates
    // pipeline.add_processor(std::make_shared<MyProcessor>());   (custom_preprocessing)
    // pipeline.add_engine(std::make_shared<MyEngine>());         (custom_engines)
    anira::InferenceHandler handler(context, pipeline);       // copies the pipeline

    contract.hard_host_blocks(block_size, block_size, sample_rate);
    const anira::PlanReport report = handler.prepare(contract);   // the plans that run here

    const auto plans = report.plans();
    for (uint32_t i = 0; i < plans.size(); ++i) {
        std::printf("plan %u: budget %.3f ms, measured %.3f ms over %u inferences, "
                    "real-time factor %.2f of %u: verdict %u\n",
                    i, plans[i].budget_ms, plans[i].measured_ms, plans[i].warmup_iterations,
                    plans[i].rt_factor, plans[i].rt_parallel, plans[i].rt_verdict);
    }
    if (const std::optional<uint32_t> plan = report.find({.backend = {.engine = ANIRA_ENGINE_ONNXRUNTIME}})) {
        handler.set_plan(*plan);
    }
    const uint32_t latency = handler.get_latency(0);              // samples of output 0, for the host

.. _usage-pipeline:

The pipeline
------------

- **The candidates** are ``anira::BackendId`` rows (``anira_backend_id``: an engine on a provider,
  never ``ANIRA_PROVIDER_NONE``). Without them the default set applies: every engine of this build
  on ``ANIRA_PROVIDER_CPU``, every custom engine a model entry names, and every provider a pinned
  entry names. Under it every entry is one plan: a pinned entry on its pin, a neutral one on its
  engine's home provider (the CPU path, or a custom engine's first listed provider when it does not
  serve the CPU path). A plan whose provider its engine cannot use here is dropped, and an entry of
  an engine this build lacks is skipped; a variant left with no plan is ``ANIRA_ERROR_CONFIG``.
- **Named candidates are checked:** an entry is one plan per candidate that names its engine and a
  provider it accepts (a neutral entry any, a pinned entry its pin alone), so ``onnxruntime:coreml``
  and ``onnxruntime`` make two plans of one neutral entry. The plan table is in variant order
  (:ref:`usage-variants`), then entry order, then candidate order. A candidate's provider is
  checked for its syntax here; one its engine cannot
  serve here is ``ANIRA_ERROR_NOT_SUPPORTED`` at ``anira_handler_create``, and candidates that
  match no entry are ``ANIRA_ERROR_CONFIG`` there.
- **At most one processor:** a second ``add_processor`` is ``ANIRA_ERROR_INVALID_STATE``
  (:doc:`../custom_preprocessing`). **Custom engines** are the pipeline's, named by their ids in
  the model entries (:doc:`../custom_engines`).
- The handler copies the pipeline at create, so the pipeline (and your ``Processor`` and ``Engine``
  objects) may go right after; a later addition does not reach that handler. In C:
  ``anira_pipeline_create``, ``anira_pipeline_add_inference``, ``anira_pipeline_add_processor``,
  ``anira_pipeline_add_engine``, ``anira_handler_create(context, pipeline, &h, &err)``.

``anira_handler_create`` (the constructor) checks what the configuration alone decides and throws
``anira::Error`` otherwise: an entry whose engine id no engine of the pipeline serves
(``ANIRA_ERROR_NOT_SUPPORTED``), a default engine without an entry (``ANIRA_ERROR_CONFIG``), a
candidate's provider that its engine does not serve here (``ANIRA_ERROR_NOT_SUPPORTED``). The handler adds a reference to its
context, so the context may be destroyed by its creator first; it is move-only, and its destructor
drains its in-flight inferences.

.. _usage-prepare:

Prepare
-------

``prepare`` is the blocking quiescence point: never on the driver thread, never overlapped by
another entry of the handler, and called again for new host blocks (a new block size or rate),
which drains the in-flight work first. It takes a ``ContractHandle``, an ``anira::Hard``, an
``anira::Async`` or an ``anira::Contract``, and in order it:

1. validates the configuration against the contract (the rules of :ref:`usage-models` and
   :ref:`usage-contracts`, the processor's real-time promise against where its phases run);
2. runs the processor's ``init`` if it has not run yet (once per registration, before any model
   loads);
3. loads the model of every candidate with an entry, once per loaded model the core pools (a
   second handler on an equal model shares it);
4. sizes the rings for the block range and the budget, builds the plan table and the report, and
   selects the default engine's plan (:ref:`usage-default-plan`);
5. prepares every registered engine on its loaded model, then the processor's ``prepare``;
6. runs the contract's warm-up pass and sizes the session again for what it measured
   (:ref:`usage-budget-warmup`).

A status other than ``ANIRA_OK`` from any step fails the prepare with it and leaves the handler
unprepared. A second prepare replaces the session whole; under an Async contract it ends the jobs
outstanding first, and their tickets go stale (:ref:`usage-jobs`). ``anira_handler_num_entries(h)`` then says
how many chunks may be in flight at once, the size of a processor's per-entry scratch. What this
pre-release refuses at prepare: :ref:`usage-pre-release`.

.. _usage-plan-report:

The plan report
---------------

``prepare`` returns the :cpp:class:`anira::PlanReport` (``anira_handler_plan_report(h)``), the
handler's own, valid until its next prepare or destroy. A variant added or removed at run time
makes a new report, and ``anira_handler_plan_report`` returns the newest
(:ref:`usage-variant-set`). Its rows follow the enumeration convention
(:ref:`usage-c-api`; ``plans()``, ``slots(plan, inputs)``, ``extensions(plan)``):

- **One** ``anira_plan_info`` **per plan:** ``variant``, ``engine`` / ``engine_id``, ``provider`` /
  ``provider_id``, the engine's ``engine_flags`` (its promises as its loaded model answers them: a
  registered engine's descriptor's, a built-in engine's own: ``ANIRA_ENGINE_FLAG_DYNAMIC_TIME`` on
  the CPU path of a native build, 0 on another provider and on the web in this pre-release),
  ``budget_ms``, the device's ``memory_kind`` (:ref:`usage-edges`), what the warm-up measured and
  what the processor's inference hooks took of it (below), ``state`` (``ANIRA_PLAN_READY``, or
  ``ANIRA_PLAN_REMOVED`` for a plan of a removed variant), ``execution`` (``anira_execution``: where
  the handler's inferences run, the same in every row, :ref:`usage-execution`; worker, inline or
  hybrid, never auto, which the prepare resolved), which ``get_execution()``
  (``anira_handler_get_execution``) answers too, and ``pickup_margin_ms``, the pickup margin the
  latency is sized with beside the budget (:ref:`usage-pickup-margin`: an idle inference thread's
  worst pickup under the idle wait of the group that runs the plan's inferences for a worker or
  hybrid plan, 0 for an inline one; the same in every row, a row of a variant added at run time
  included), and the window lengths the warm-up measured (below).
- **One** ``anira_plan_slot`` **per slot of either side:** ``role``, ``binding``
  (``ANIRA_BINDING_NAME``, ``POSITION``, or ``ENGINE`` for a registered engine, which bound itself),
  ``dtype`` and ``ring_dtype`` (0 without a ring), ``window``, ``hop`` and ``window_derived`` (0 on a
  slot without a window), the edge: ``from_domain`` / ``to_domain``, ``edge_class`` and
  ``moved_by`` with its reason (:ref:`usage-edges`), ``wait_strategy`` (the handler's
  ``driver_wait`` as the prepare resolved it, :ref:`usage-driver-wait`), recipe ``"host"``.
- **One** ``anira_plan_ext`` **per extension** a plan consumes, naming its consumer.

``report.find(query)`` (``anira_plan_report_find``) finds the first plan, in dense-index order,
with every property an :cpp:struct:`anira::PlanQuery` names (``variant``, ``backend.engine`` /
``engine_id``, ``backend.provider`` / ``provider_id``; a field left out matches every plan),
``std::nullopt`` (``ANIRA_ERROR_NOT_FOUND``) when none has them; a row marked
``ANIRA_PLAN_REMOVED`` is never found. In C start from
``ANIRA_PLAN_QUERY_INIT``, which matches every plan (``ANIRA_VARIANT_ANY``, ``ANIRA_ENGINE_NONE``,
``ANIRA_PROVIDER_NONE``; a custom engine or provider with its id), never from a zeroed struct:
``variant`` 0 is a real variant and ``struct_size`` 0 is ``ANIRA_ERROR_INVALID_ARGUMENT``. It allocates nothing and is ``[thread-safe]`` and
``ANIRA_NONBLOCKING`` while the report is valid, so a host resolves a backend choice where it
applies it.

**What the warm-up measured, and whether the plan keeps up.** Every plan row carries the pass's
result: ``warmup_iterations``, ``warmup_outcome`` (``anira_warmup_outcome``: ``NONE`` without a
pass, ``FIXED``, ``STABLE``, ``CAPPED`` for a pass that did not settle in 32 inferences, ``REUSED``
for the model's figure from an earlier prepare), ``measured_ms`` (the maximum of the last four
inference times) and ``median_ms``, and the window lengths it measured with its figure at each:
``measured_low_window`` / ``measured_low_ms``, ``measured_mid_window`` / ``measured_mid_ms`` and
``measured_high_window`` / ``measured_high_ms``, the anchor's window in anchor elements. A fixed
window reports its one window as both ends and no middle (0). A flexible window
(:ref:`usage-flexible-windows`) runs a pass at the largest window a call runs, the smallest legal
one and the legal one nearest their middle, and every window's time is estimated from the three
points: the line through the two ends, or the parabola through all three where the middle lies above
the line beyond the warm-up's tolerance. Its ``warmup_iterations`` count every pass,
``measured_ms``, ``median_ms`` and, under a measured budget, ``budget_ms`` are the largest window's.
Beside it the **real-time factor** ``rt_factor``: the inference time (``measured_ms``, or
``budget_ms`` without a measurement) over the anchor's hop period, the latency model's
:math:`\kappa` (:doc:`../latency`); 1.0 is an inference as long as the audio it produces. For a
flexible window it is the worst window's, the largest estimated time of a legal window over the
anchor elements it advances, usually the smallest window's, where an inference's overhead weighs
most. ``rt_parallel`` is the plan's parallel inferences (1 for an exclusive handler and for an
inline one, :math:`k` for a hybrid one, the driver thread beside the model's shared slots,
:ref:`hybrid execution <usage-hybrid>`, else the model's ``max_instances`` as the thread group
resolves it, one value for every variant of the stage), and the **load** ``rt_factor / rt_parallel``
the share of that capacity one hop takes; a hybrid plan's verdict reads it as a worker's does, and
takes the worse of that and the driver thread's share of a block against the driver ratio
(:ref:`hybrid execution <usage-hybrid>`). ``rt_verdict`` (``anira_rt_verdict``) applies anira's
thresholds:

.. list-table::
   :header-rows: 1
   :widths: 26 16 58

   * - ``rt_verdict``
     - load
     - meaning
   * - ``ANIRA_RT_COMFORTABLE``
     - below 0.75
     - Misses are unlikely while the machine stays as it was at the prepare.
   * - ``ANIRA_RT_MARGINAL``
     - 0.75 to below 1
     - It keeps up on average, but load the measurement could not see (other handlers, other
       applications, the clock speed) can push it over: misses are likely under load.
   * - ``ANIRA_RT_NOT_REALTIME``
     - 1 or more
     - The inference threads cannot finish what the stream submits: misses are certain, and the miss
       policy fills them. The session is sized for one host block's burst, and the prepare succeeds
       (an inline execution of a flexible window excepted, :ref:`usage-flexible-windows`).
   * - ``ANIRA_RT_UNMEASURED``
     -
     - No pass (an explicit budget with ``ANIRA_WARMUP_NONE`` or ``FIXED`` 0): the factor is the
       declared budget's,
       a statement about the contract, not the machine.

**Inline, the verdict reads the inline load.** Under inline execution (:ref:`usage-execution`)
the call that completes a hop runs its inference in its own callback, so what counts is the share
of a block's period the inferences that block completes take, over every block the contract
allows: the **inline load** :math:`\lambda = \kappa \cdot \max_b P \lceil b/P \rceil / b`
(:math:`\kappa` the real-time factor, :math:`P` the anchor's hop, :math:`b` in samples of the
anchor). The blocks :math:`b` of a range are its two ends, as they are, and the blocks between
them the worker's latency counts: every multiple of the range's quantum, the declared
``host_block_quantum`` or, without one, one anchor sample, or ``host_block_min`` where that is
smaller (:ref:`usage-fractional-blocks`). A fixed block of whole hops
gives :math:`\lambda` = ``rt_factor``; a block range from 256 to 512 over a hop of 512 twice that;
a range from 1 sample
:math:`\lambda = T \cdot f_s`, the inference time over one sample's period (20.8 µs at 48 kHz),
so such a range keeps an inline plan comfortable only below 10.4 µs at the default ratio. Where
the calls vary in length (a flexible window, :ref:`usage-flexible-windows`) a call runs its windows
rather than one inference per hop, and the load counts them, each window at its own length's
estimated time: :math:`\lambda = \max_b S(b) f_s / b`, :math:`S(b)` the largest sum of the
estimates over the windows a call forms from the at most :math:`R - 1 + b` elements it holds
(:math:`R` the smallest anchor hop); a call that runs a few long windows weighs less than its hops,
and a short call of a short window weighs that window's time, not the largest window's: under a
window [32, unbounded] with blocks of 32 to 512 a call of 32 runs one window of at most 63
elements. The
verdict is ``COMFORTABLE`` below the resolved ``driver_ratio`` (0.5 unless set), ``MARGINAL``
below 1 (the host's callback may overrun under load; at a ratio of 0 a plan is at best
marginal), and ``NOT_REALTIME`` from 1: a block's inferences take longer than its period, and the
host's callback overruns, an xrun of its whole graph that no miss policy fills. The measurement
record of the prepare's log names the mode and the inline load against the ratio
(:doc:`../logging`).

The verdict is an estimate at prepare: below the limit a likelihood, above it a certainty (a
quarter of headroom absorbs a third more inference time). The rows can be read at any time after the
prepare. **A host that plays live** acts on the row of the plan it
runs:

- it holds a ``NOT_REALTIME`` plan (bypassed or silent) and asks its user, "Try nonetheless", before
  it runs it, plays a ``MARGINAL`` one with a note ("marginal on this machine: may drop out under
  load"), and plays a ``COMFORTABLE`` one;
- it never gates an offline render (a DAW bounce, JUCE's ``isNonRealtime()``, CLAP's offline render
  mode, an ``OfflineAudioContext``), which does not run against the clock;
- after a re-prepare (a new device, block size or sample rate) it asks again only when the verdict
  got worse than the one its user accepted.

The JUCE, CLAP and web examples hold a ``NOT_REALTIME`` plan behind a "Try nonetheless" control
(:doc:`../examples`).

**What the processor's inference hooks took.** ``measured_ms`` is the whole job on its inference
thread: the state's feed and capture, the processor's ``before_inference`` and ``after_inference``,
and the engine call. The pass also times the processor's own call of each hook inside every
inference, and the row reports the two beside the whole, so that a slow plan shows whether the
model or the processor takes the time: ``before_inference_ms`` and ``after_inference_ms``, each the
maximum over the same last four inferences, as the clock gave it (not raised to the clock step).
The three maxima may come from different inferences: ``measured_ms`` is at least each hook's time,
and not always their sum. ``hook_source`` (``anira_hook_source``) says where the two come from:

- ``ANIRA_HOOK_SOURCE_MEASURED``: the pass of this prepare timed them;
- ``ANIRA_HOOK_SOURCE_REUSED``: they came with the model's figure, which an earlier prepare
  measured with the same hooks (:ref:`usage-budget-warmup`);
- ``ANIRA_HOOK_SOURCE_ESTIMATED``: an estimate, for a plan ``add_variant`` brought, whose pass does
  not call the processor: per hook the largest time the handler's ready plans report, with
  ``measured_ms`` and ``median_ms`` the engine's pass plus both (:ref:`usage-variant-set`);
- ``ANIRA_HOOK_SOURCE_NONE``: the row has none, and both read 0: a pipeline without a processor, a
  processor that fills neither hook, or a plan without a measurement.

A filled hook faster than one clock step reads 0 ms under ``MEASURED``: ``hook_source`` tells it
from a hook that is not filled. ``pre_process`` and ``post_process`` run on the driver thread,
outside the inference time, and a pass never calls them: they are in none of these figures.

**The log.** Every successful prepare logs the measurement, then the report, in the group
``anira.capi``: one record per plan's measurement (Info; Warning for a marginal or not real-time
plan, a pass that did not settle and an explicit budget below its measurement), one for the session
(its budget and its pickup margin, the worst verdict, the latency and the entries; Warning when the
inference threads cannot keep up),
then the report at Info (set the context's level to ``ANIRA_LOG_INFO`` to see it): a head line, one
record per plan, per slot and per consumed extension. A worker plan's measurement record and every
plan line name the pickup margin the row carries.

.. code-block:: text

    anira_handler_prepare: plan 0 (onnxruntime, cpu): warm-up until_stable, 6 inferences, stable; measured 1.842 ms (median 1.701 ms) on the inference threads; real-time factor 0.17 of 4 parallel inferences (load 0.04; pickup margin 0.100 ms, counted once per call): comfortable (96 % headroom)
    anira_handler_prepare: plan 1 (libtorch, cpu): warm-up until_stable, 5 inferences, stable; measured 48.120 ms (median 47.990 ms) on the inference threads; real-time factor 4.51 of 4 parallel inferences (load 1.13; pickup margin 0.100 ms, counted once per call): NOT real-time on this machine; the stream will miss blocks, which on_miss fills
    anira_handler_prepare: budget 48.120 ms, measured (the slowest of 2 plans), pickup margin 0.100 ms, counted once per call: not real-time; the inference threads cannot keep up (every hop brings 4.51 hop periods of inference for 4 parallel inferences): latency 3072 samples and 12 entries are sized for one host block's burst, and the stream will miss blocks
    anira_handler_prepare: plan report: plans 2, input slots 1, output slots 1, selected plan 0
    anira_handler_prepare: plan 0: variant 0, engine onnxruntime, provider cpu, execution worker, budget 1.842 ms (measured), pickup margin 0.100 ms, memory unified
    anira_handler_prepare: plan 0: input 0 'audio_in': host -> host, edge zero_copy (allocate zero_copy), moved by none, wait blocking, recipe host, dtype float32, ring float32, window 13844, hop 512, bound by position
    ...

A slot line names how a window was chosen where the spec did not fix it: ``derived from the Time
extent``, ``derived, flexible: the smallest a call runs`` or ``flexible: the smallest a call runs``
(each call runs the largest legal windows its elements allow, :ref:`usage-flexible-windows`).

.. _usage-select-plan:

Selecting a plan
----------------

A plan is a dense index ``0 .. num_plans - 1``. ``set_plan(plan)`` selects one and ``get_plan()``
reads the selection (``anira_handler_set_plan`` / ``_get_plan``): one relaxed store of
the index, ``ANIRA_NONBLOCKING`` and callable from any thread (a UI may switch while audio runs),
but not while ``prepare`` runs, which rebuilds the report. Two plans on one engine (two variants,
two providers) stay distinct. The switch applies from the next
submitted chunk: a chunk keeps the plan it was stamped with from its pre- to its post-processing,
so exactly one engine runs for every chunk. A switch inside one variant keeps the model's state;
what a switch to another variant does to it is the contract's (:ref:`usage-variant-state`).
``set_variant(variant)`` and ``set_backend(backend)`` move one axis of the same selection and keep
the other (:ref:`usage-variant-switch`). An index out of range is a no-op recorded as
``ANIRA_ERROR_CONFIG`` in ``rt_error()``, the index of a removed plan one recorded as
``ANIRA_ERROR_NOT_FOUND``. The three selection entries run one at a time on a handler: a call that
finds another of them inside returns ``ANIRA_ERROR_CONCURRENT_CALL`` with the selection unchanged
and nothing recorded, and the caller calls again (a real-time caller with its next block). Every
prepare starts on the default plan again.

The engines a build may carry are ``ANIRA_ENGINE_ONNXRUNTIME`` (``"onnxruntime"``),
``ANIRA_ENGINE_LIBTORCH`` (``"libtorch"``), ``ANIRA_ENGINE_LITERT`` (``"litert"``, the default of
the TensorFlow Lite family), ``ANIRA_ENGINE_TFLITE`` (``"tflite"``, the legacy one, exclusive with
LiteRT), ``ANIRA_ENGINE_EXECUTORCH`` (``"executorch"``), and ``ANIRA_ENGINE_CUSTOM`` with an id;
``anira::enabled_engines()`` lists them.

.. _usage-latency:

The latency
-----------

``get_latency(slot)`` (slot 0 by default) and ``get_latencies()`` (one per output, ``0`` for a
Static or a State output; ``anira_handler_get_latency`` / ``_get_latencies``) are valid from prepare
on and constant until the next one: what a plugin reports to its host for compensation. anira
computes the figure from the host blocks, the budget and the model (:doc:`../latency`); a contract
that declares one per output replaces it (:ref:`usage-contract-options`). The first ``latency``
samples of the stream are zeros. A plan switch does not change it, and neither does a variant
added or removed at run time. The latency is sized for the contract's driver ratio as the prepare
resolved it, which ``get_driver_ratio()`` (``anira_handler_get_driver_ratio``) answers
(:ref:`usage-contract-options`).

.. _usage-variants:

Model variants
--------------

A **variant** is one more model of the inference stage's form. The variants of a stage differ in
what they compute (other weights, another training of one architecture) and in nothing the stream
can see. One handler loads and measures them together, runs them in one stream and switches
between them while audio runs, as it switches backends. A model of another form (another shape,
another hop, another tensor) is no variant: it is another handler, which the host creates in
place of this one or beside it.

.. code-block:: cpp

    // half, twice, inverted: three anira::ModelConfig of one architecture (a gain of 0.5, 2 and -1)
    anira::Pipeline pipeline;
    pipeline.add_inference({half, twice, inverted}, {});      // variants 0, 1, 2; {}: the default candidates
    anira::InferenceHandler handler(context, pipeline);
    handler.prepare(contract);                                // every plan of every variant, loaded and measured

    handler.set_variant(2);                                   // the inverted gain, on the backend that runs now
    handler.set_backend({.engine = ANIRA_ENGINE_LIBTORCH});   // the same variant on LibTorch

The bundled VariantGainNetwork is such a set:
``extras/models/model-pool/variant_gain_half.model.json``, ``variant_gain_double.model.json`` and
``variant_gain_invert.model.json`` under the one contract file ``variant_gain.contract.json``
(:doc:`../examples`).

In C the variants are the list ``anira_pipeline_add_inference`` takes, and the two selection
entries return their status:

.. code-block:: c

    const anira_model_config* variants[] = { half, twice, inverted };
    anira_pipeline_add_inference(pipe, variants, 3, NULL, 0, &err);   /* NULL, 0: the default set */
    /* ... anira_handler_create, anira_handler_prepare ... */
    const anira_backend_id libtorch = { sizeof(anira_backend_id), ANIRA_ENGINE_LIBTORCH,
                                        ANIRA_PROVIDER_NONE, NULL, NULL };
    anira_status st = anira_handler_set_variant(h, 2);
    if (st == ANIRA_OK) { st = anira_handler_set_backend(h, &libtorch); }
    if (st == ANIRA_ERROR_NOT_FOUND) { /* no such plan: the selection is as it was */ }

In TypeScript ``addInference`` takes the list, and the two selection methods return the status,
as the C++ members do (nothing is thrown):

.. code-block:: ts

    const pipeline = Pipeline.create(anira).addInference([half, twice, inverted])
    const handler = InferenceHandler.create(context, pipeline)
    handler.prepare(contract)
    let status = handler.setVariant(2)
    if (status === anira_status.ANIRA_OK) {
      status = handler.setBackend({ engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME })
    }
    if (status === anira_status.ANIRA_ERROR_NOT_FOUND) {
      // no such plan: the selection is as it was
    }

.. _usage-variant-form:

The form rule
~~~~~~~~~~~~~

Every variant has the form of the first one. The comparison is on the resolved quantities, so two
model files that spell one window differently are variants.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - A property
     - What it covers
   * - **Identical**
     - The number of tensors per side, and at every position the role, the canonical name, the
       dtype, the resolved extents, the channel count, the window in effect (minimum, maximum,
       overlap, the window it runs at), the hop and the Time axis; the anchor and the range of
       anchor hops (:ref:`usage-flexible-windows`); the
       State pairs (which input is fed from which output); whether the handler is exclusive (a
       stateful model or a declared State pair); and, unless the handler is exclusive,
       ``max_instances``.
   * - **Free per variant**
     - Its model entries (engines, providers, files or bytes), their layouts and tensor binding
       names, its extensions, ``default_engine`` and ``default_provider``, the internal latency
       (``latency`` on an output spec).
   * - **Reported, not refused**
     - Differing internal latencies and an added variant slower than the stream is sized for
       (:ref:`usage-variant-cost`).

``max_instances`` is compared as declared, before the prepare resolves it: ``ANIRA_INSTANCES_AUTO``
matches ``ANIRA_INSTANCES_AUTO`` alone, also where the prepare would resolve it to the other
variant's count. The latency is computed for one instance count (:doc:`../latency`, :math:`n`), and
a variant with fewer instances would run below it. An exclusive handler runs one inference at a time
whatever its variants declare, so the value is not compared there.

The rule is checked three times: at ``anira_handler_create`` on the configurations alone (the
anchor hops depend on the model alone), at ``anira_handler_prepare`` under
the contract, and at ``anira_handler_add_variant``. A difference is ``ANIRA_ERROR_CONFIG``, and the
message names the variant, the property and both values, and for a tensor's property its slot:

.. code-block:: text

    variants[1]: input slot 0 'in': the hop is 512, but 256 in variants[0]; every variant of an inference stage has the form of the first one (a model of another form is another handler)
    variants[1]: the max_instances is 2, but ANIRA_INSTANCES_AUTO in variants[0]; every variant of an inference stage has the form of the first one (a model of another form is another handler)

Every message about one variant of a stage with several carries the prefix ``variants[i]:``; the
messages of a stage with one variant are what they were.

The plan table over variants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **One plan per variant, entry and candidate.** A variant is more rows in the plan table: one
  plan per variant, model entry of that variant and candidate that names the entry's engine and a
  provider it accepts. The table is in variant order, then entry order, then candidate order, so
  the plans of one variant are consecutive rows. Three variants with a neutral ONNX Runtime and a
  neutral LibTorch entry each are six plans under the default candidate set of a build with both
  engines, which holds each engine on ``ANIRA_PROVIDER_CPU``: plan 0 is variant 0 on ONNX Runtime
  with the CPU provider and plan 1 variant 0 on LibTorch with the CPU provider, plans 2 and 3 are
  variant 1 on the same two backends, plans 4 and 5 variant 2. A backend is an engine *and* a
  provider: with the named candidates ``onnxruntime``, ``onnxruntime:coreml`` and ``libtorch`` the
  same three variants are nine plans, three consecutive rows each, and plans 0 and 1 both run
  variant 0 on ONNX Runtime.
- **The variant's index** is its position in the list ``add_inference`` took, or the index
  ``add_variant`` returned. It is in every plan row (``anira_plan_info.variant``), in a plan query
  (``report.find({.variant = 1})``, with or without a backend beside it) and in the processor
  context (``ctx.variant()``, :ref:`processor-accessors`).
- **The default candidate set** is the union over the entries of every variant. A variant may
  have fewer plans than another (an entry for one engine only); a variant left with no plan is
  ``ANIRA_ERROR_CONFIG`` at ``anira_handler_create``, naming the variant.
- **Prepare** loads the model of every plan of every variant, and the contract's warm-up pass
  covers every plan (:ref:`usage-budget-warmup`). Every row carries its own figure and verdict,
  and under a measured budget the session runs the slowest plan's (where the calls vary in
  length, an estimate at or above every plan's at each window), so a switch to any plan stays
  within the latency the handler reports. The handler starts on the first variant's default plan
  (:ref:`usage-default-plan`); the defaults of the other variants are not read.

.. _usage-variant-switch:

Switching
~~~~~~~~~

Three entries move the one selection ``get_plan()`` reads. All three are ``[thread-safe]`` and
``ANIRA_NONBLOCKING``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Entry
     - The plan it selects
   * - ``set_plan(plan)``
     - The plan of that dense index: both axes at once.
   * - ``set_variant(variant)``
     - The plan of that variant on the selected plan's backend (its engine and its provider,
       exactly).
   * - ``set_backend(backend)``
     - The first plan, in dense-index order, of the selected plan's variant with every property
       the backend names: an engine and a provider, each exact or left out, as ``find`` reads
       them. ``set_backend({})`` is the variant's first plan.

- **The switch is seamless.** The next chunk the driver thread forms runs on the selected plan. A
  chunk that is queued or in flight finishes on the plan it was formed on and is delivered. Nothing
  restarts, the switch drops and fills nothing, and the latency and the entry count stay as they
  are.
- **One axis moves, the other stays.** ``set_variant`` and ``set_backend`` are each a
  compare-and-swap on the selection: the plan is resolved against the plan selected at that
  moment and stored only while that plan is still selected. A ``set_variant`` and a ``set_backend``
  from two threads both land, in either order: one that meets the other inside the handler returns
  ``ANIRA_ERROR_CONCURRENT_CALL`` and lands when it is called again.
- ``ANIRA_ERROR_NOT_FOUND`` **changes nothing.** When the variant has no plan on that backend (its
  entries run on other engines or providers, the index names no variant, or the variant was
  removed), the selection stays as it is, and the status is recorded in ``rt_error()`` and logged
  once per prepare or reset. The entry returns the status, in C, C++ and TypeScript alike: nothing
  is thrown.
- ``set_backend`` refuses a backend against the pair rule (:ref:`usage-providers`) with
  ``ANIRA_ERROR_INVALID_ARGUMENT``. All three return ``ANIRA_ERROR_NOT_PREPARED`` before a
  successful prepare and ``ANIRA_ERROR_CONCURRENT_CALL`` while another of them is inside the
  handler (:ref:`usage-select-plan`).
- **A job chooses for itself.** Under an Async contract a job's options may name its own variant or
  backend (``anira::ext::JobVariant``, ``anira::ext::JobBackend``), which the submit resolves by
  the rule of ``set_variant`` and ``set_backend`` against the plan selected at the submit, without
  moving the selection (:ref:`usage-job-plan`).

.. _usage-variant-state:

The state of a switch
~~~~~~~~~~~~~~~~~~~~~

What the model's state is behind a switch to another variant is an option of the Hard contract,
read at prepare: ``Hard::variant_state`` (``anira_contract_hard_set_variant_state``, the contract
file's ``"variant_state"``, ``variantState`` of :js:meth:`ContractHandle.hard`), an
``anira_variant_state``.

.. code-block:: cpp

    anira::Hard hard{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000,
                     .variant_state = ANIRA_VARIANT_STATE_KEEP};   // the default: ANIRA_VARIANT_STATE_FRESH

- ``ANIRA_VARIANT_STATE_FRESH`` (the default, ``"fresh"``): the new variant starts from its
  initial state. The driver thread notes the switch when it forms the first chunk on a plan of
  another variant than the chunk before it. Ahead of that chunk's inference, on the inference
  thread, every declared State pair is re-initialised to zeros (:ref:`usage-state`) and, for an
  exclusive handler, the engine of the chunk's plan is reset through its ``reset``. Every plan is
  reset at its own first inference behind the switch. A switch back is a switch: A, B, A starts A
  fresh again.
- ``ANIRA_VARIANT_STATE_KEEP`` (``"keep"``): nothing happens at the switch. The new variant's
  first inference reads the declared State pairs as the previous variant's last one left them,
  which the one form makes the same tensors.
- **A backend switch inside one variant always keeps the declared state,** under either value:
  every plan binds the same State pairs.
- **State an engine keeps inside itself** (a hidden state the model does not declare) is never
  carried from one plan's engine to another's. Under ``KEEP`` each engine continues from where it
  stopped; under ``FRESH`` it starts over.
- The stream continues under both values: chunks formed ahead of the switch finish on the state
  they ran with, the processor's ``reset`` is not called, and the latency does not change.

.. _usage-variant-set:

Adding and removing at run time
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A handler takes one more variant, and gives one back, while its stream plays.

.. code-block:: cpp

    const uint32_t added = handler.add_variant(another);      // blocks: the load, the warm-up; the stream plays on
    handler.set_variant(added);                               // from the next chunk
    handler.remove_variant(0);                                // blocks until variant 0's models are released
    const anira::PlanReport report = handler.plan_report();   // the newest: variant 0's rows read ANIRA_PLAN_REMOVED

In C ``anira_handler_add_variant(h, model, &variant, &err)`` and
``anira_handler_remove_variant(h, variant, &err)``; in TypeScript ``handler.addVariant(model)``
and ``handler.removeVariant(variant)``
(:cpp:func:`anira::InferenceHandler::add_variant`,
:cpp:func:`anira::InferenceHandler::remove_variant`, :js:meth:`InferenceHandler.addVariant`,
:js:meth:`InferenceHandler.removeVariant`). Both are **control entries**, like ``prepare`` and
``destroy``: they block their caller, none is real-time, and one control entry runs on a handler
at a time (a second one on another thread waits for the first). Unlike ``prepare`` they are legal
while the driver thread and the inference threads run. A failed call throws ``anira::Error`` (an
:js:class:`AniraError`) and changes nothing, a call that runs out of memory
(``ANIRA_ERROR_OUT_OF_MEMORY``) included: either call allocates everything it needs, the tables it
publishes among it, before the first of its changes is visible, and nothing behind that can fail.
After a failed removal the variant is still there and still runs.

**Adding.** On an unprepared handler the model is validated as ``anira_handler_create`` validates
it and joins the handler's copy of the pipeline; the next prepare builds it. On a prepared handler
the call, in order:

1. validates the model under the contract of the last prepare and against the handler's form
   (:ref:`usage-variant-form`);
2. derives its plans from the handler's candidates: under the default candidate set the set grows
   by the new variant's entries, under named candidates it stays, and a variant left without a
   plan is ``ANIRA_ERROR_CONFIG``;
3. builds and measures the plans beside the stream, in a session of its own with its own chunks
   and its own State buffers: the models load, the engines' handles are prepared for the entry
   count of the playing stream, a plan above the contract's edge cost is dropped as at prepare,
   and the contract's warm-up pass runs for every new plan whose model has no stored figure;
4. appends the plans to the plan table behind the existing ones and publishes a new plan report.

- **It waits for** the model loads, the engines' prepares and the warm-up pass: as long as a
  prepare takes for those plans. A warm-up needs an inference thread in its loop, as at prepare,
  except beside an inline stream, where the pass runs on the calling thread (below).
- **It never touches** the playing stream: not its chunks, not its rings, not its declared state.
  The selection, the latency and the entry count do not change, and the build's session is dropped
  when the call returns.
- **It never calls the processor.** The processor is prepared once per handler, for shapes every
  variant has, and no phase of it runs for the build: its hooks would run beside the playing
  stream's own calls, on the handler's one prepared object. The pass of an added plan therefore
  measures the engine alone.
- **An added plan's figure is the engine's pass plus the hooks' times of the last prepare.** Every
  variant runs the same hooks, so what they take belongs to the processor, and the last prepare
  timed it (:ref:`usage-plan-report`). Per hook the call takes the largest time the handler's
  ready plans report and adds both to the new row's ``measured_ms`` and ``median_ms``; the row's
  ``before_inference_ms`` and ``after_inference_ms`` are those two times and its ``hook_source``
  is ``ANIRA_HOOK_SOURCE_ESTIMATED``. Its real-time factor and verdict, and its ``budget_ms``
  under a measured budget, follow the sum.

  - The estimate is exact only where a hook takes the same time for every variant and backend. A
    hook that branches on ``ctx.variant()`` or on the backend, or whose time depends on the
    tensors' values, can take longer on the added plan than the row says, until the next prepare
    measures the whole.
  - Nothing is estimated where there is nothing to take: under a contract without a warm-up the
    row is unmeasured, and under a processor that fills neither inference hook it reads
    ``ANIRA_HOOK_SOURCE_NONE``.
  - A plan whose model has a figure an earlier prepare measured with the same hooks reuses it as
    it is (``ANIRA_HOOK_SOURCE_REUSED``).
  - The model's figure the core keeps for the added plan is the engine's alone: a handler
    without the processor that prepares the same model reuses it and reports no hook time.
  - ``pre_process`` and ``post_process`` run on the driver thread, outside the inference time:
    they are in no figure, a prepare's or an add's.
- **It logs** one measurement record per added plan, the record a prepare writes for a plan
  (:ref:`logging-prepare`): Info, and Warning for a marginal or not real-time plan.
- **A failed add publishes nothing** and releases what it built: the report, the plan count, the
  latency, the entry count and ``rt_error()`` are as before the call.
- **Refused** with ``ANIRA_ERROR_CONFIG``: a rule the model breaks, another form, a variant
  without a plan, and a plan whose engine binds a chunk's buffers on a coarser boundary than the
  chunks of the playing stream start on (only a prepare builds the chunks). What fails a prepare
  for a plan fails the add with the same status: a model that does not load, the status an
  engine's ``prepare`` returned, ``ANIRA_ERROR_EDGE_UNREACHABLE`` when no plan of the variant is
  within the edge cost, ``ANIRA_ERROR_ENGINE`` for a failed inference of the warm-up, and
  ``ANIRA_ERROR_INVALID_STATE`` for a warm-up without an inference thread in its loop (beside a
  worker stream) or with an inference not complete within 10 s.
- Beside a worker stream the load and the warm-up share the inference threads with the playing
  stream, so misses during the call are possible.
- **It keeps the execution** (:ref:`usage-execution`). An add never resolves the execution again:
  the plans it adds run where every plan of the handler runs, until the next prepare, and their
  rows' ``execution`` says so.

  - **Beside an inline stream** the call loads each model without a shared slot and prepares
    each plan with an executor of its own (``ANIRA_PREPARE_OWN_EXECUTOR``, as the handler's other
    plans), and the warm-up pass runs on the calling thread, one inference at a time on that
    executor: no inference thread takes part, and none is needed. The pass shares nothing with the
    stream but the machine; the stream's inferences go on running on the driver thread inside its
    calls.
  - The pass runs in chunks of the build's own, so an added plan's first inference on each chunk
    of the stream may make its engine bind that chunk's memory there, on the driver thread (LiteRT
    keeps a buffer per chunk memory it has seen). No built-in engine promises real-time safety,
    so that runs outside RealtimeSanitizer's scope, as every call of such an engine does.
  - The row's verdict reads the inline load of its figure, the hooks' estimate included, against
    the resolved driver ratio, as a prepared plan's does. A plan on an engine without
    ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` gets the Warning a forced inline prepare writes for it.
  - Where ``ANIRA_EXECUTION_AUTO`` chose inline at the last prepare, a plan it would not have
    chosen inline for, because its engine does not set the flag or its inline load is not below
    the driver ratio, still runs inline, with one Warning per add naming each such plan and what
    it lacks (:ref:`usage-variant-cost`); the next prepare resolves the execution again over every
    variant the handler has then. Under a forced inline nothing would resolve otherwise, and there
    is no such Warning. A model with a flexible window is the exception, under either inline: its
    added plans need per-call lengths and the real-time promise, and a call of theirs that cannot
    fit its period is refused (``ANIRA_ERROR_NOT_SUPPORTED``, :ref:`usage-flexible-windows`).
  - On WebAssembly a variant with a plan on a JavaScript engine is refused beside an inline
    stream, forced or chosen by ``auto`` (``ANIRA_ERROR_NOT_SUPPORTED``, naming the plan, the
    engine and the remedy, the handler as it was): such an engine runs on the inference Workers
    alone, so the plan could not run on the driver thread at all (:ref:`web-inline`).
- **Beside an Async handler's jobs** (:ref:`usage-job-variants`) the call builds the plans as an
  Async prepare builds the handler's, the jobs in flight running on and none waited for; under a
  contract deadline it measures the new plans as that prepare measures the handler's
  (:ref:`usage-job-warm-up`), and without one the new rows are unmeasured.

**Removing.** ``remove_variant`` refuses an index that names no variant, or one removed before
(``ANIRA_ERROR_NOT_FOUND``), the last variant the handler has (``ANIRA_ERROR_INVALID_STATE``: a
handler keeps one), and the variant of the selected plan (``ANIRA_ERROR_INVALID_STATE``: select a
plan of another variant first). On an unprepared handler the variant leaves the handler's copy of
the pipeline. On a prepared handler the call, in order:

1. publishes a new plan report in which the variant's rows are marked ``ANIRA_PLAN_REMOVED``
   (``anira_plan_info.state``). From here on ``find``, ``set_variant`` and ``set_backend`` skip
   those rows, and ``set_plan`` on one is ``ANIRA_ERROR_NOT_FOUND``. A selection of such a plan
   that raced the call is moved to the first ready plan, with one Warning record;
2. waits until no entry of the driver thread that could still form a chunk on one of the plans is
   running. A ``_wait`` twin inside its wait is waited for, for its timeout; beside an inline
   stream, the one call that runs, its inferences included;
3. waits until every chunk formed on one of the plans has left the inference threads. A running
   inference of the variant is waited for, without a timeout. Those chunks are delivered as every
   chunk is. An inline call leaves no inference behind it, so beside an inline stream there is
   nothing to wait for here;
4. gives the engines' prepared handles back (a registered engine's ``unprepare``) and releases
   the loaded models, on the calling thread. A model that no other plan of any handler runs is
   unloaded (the engine's ``unload``); one that another handler, or another variant of this one,
   still runs stays loaded.

The call returns when the memory is released (on the web, what a JavaScript engine built for the
model in the inference Workers follows a moment later, released by each Worker:
:ref:`web-engine-loaded`). A driver thread that is not running holds nothing
back. The selection (unless it raced), the entry count and the processor's prepared object do not
change, and neither does the latency: the handler reports what its last prepare computed, also
when the removed variant had the largest internal latency.

On a handler prepared under an Async contract the call takes the variant's jobs off the run list
between steps 2 and 3 and cuts their windows that no inference thread took, a queued job's every
one and a Streamed job's rest; each ends ``ANIRA_TICKET_CANCELLED`` with ``ANIRA_ERROR_NOT_FOUND``
(a job's first cause stands: one the host had cancelled keeps its cancel, one already failed its
failure), at once and without a wake when no window of it is in flight, else behind the last of
them, its wake on its inference thread. So step 3 waits for the variant's windows in flight alone,
one inference each, never for a backlog; the other variants' jobs keep their order
(:ref:`usage-job-variants`).

**Indices are stable between two prepares.**

- Plans are only appended. A removed plan keeps its row and its index, and the row says what the
  plan was.
- A variant's index is never given to another variant: ``add_variant`` continues behind the
  highest index the stage has had.
- Every add and every removal makes a new report and leaves the earlier ones as they were. A
  ``PlanReport`` taken earlier stays valid, with the rows it had, until the next prepare; call
  ``plan_report()`` again for the newest.
- **A prepare numbers the plans anew.** It builds the variants the handler has then: an added one
  is among them, a removed one is not. The remaining variants keep their indices, the plan table
  has no removed row, and the first variant the handler still has takes the role of the first (the
  form the others are compared with, the defaults that select the starting plan). A host that
  holds plan indices looks them up again in the report of every prepare.

**The callbacks of a control entry** (an engine's or a processor's ``init``, ``load``,
``prepare``, ``unprepare`` or ``unload``) run on the thread that called the entry.

- From inside one, every control entry of the same handler (``prepare``, ``add_variant``,
  ``remove_variant``, ``destroy``) is refused with ``ANIRA_ERROR_INVALID_STATE``; ``destroy`` does
  nothing and logs one Error record. The handler's getters answer.
- The callbacks of an add or a removal run beside the playing stream. An engine's ``prepare`` of
  an add carries ``ANIRA_PREPARE_LIVE`` in its record's ``flags``
  (:ref:`a prepare beside running phases <engines-live>`). The two Static entries work from inside
  a callback of either call, as they do on any thread (:ref:`usage-static`).

**From inside a driver-thread entry** of the same handler (a processor's ``pre_process``,
``post_process`` or ``reset``, the two inference hooks under inline execution, the miss callback:
whatever a Hard entry or a ``_wait`` twin calls on the driver thread) every control entry is
refused the same way: ``prepare``, ``add_variant`` and ``remove_variant`` return
``ANIRA_ERROR_INVALID_STATE``, and ``destroy`` does nothing and logs one Error record. A removal
would wait for the entry it is called from, and the others would tear down what that entry runs
on. Control entries belong on a control thread, beside the stream.

**On an inference thread inside a chunk** of the same handler's session (a processor's
``before_inference`` or ``after_inference`` under worker execution, or for a chunk of a hybrid
call that an inference thread took, and an engine's ``process`` there; the inferences of a warm-up
pass on the inference threads too) every control entry is refused the same way: ``prepare``,
``add_variant`` and ``remove_variant`` return ``ANIRA_ERROR_INVALID_STATE``, and ``destroy``
does nothing and logs one Error record. A removal of the chunk's own variant would wait
for that chunk, a prepare or a destroy for the session's inferences in flight, the chunk among
them, and any of them for a control entry of another thread that waits for the chunk. So every
control entry is refused there, whatever it names: the refusal follows the thread, not the hook.

.. _usage-variant-cost:

Warnings and cost
~~~~~~~~~~~~~~~~~

What differs between variants without breaking the form rule is reported, not refused (a flexible
window's added plans excepted, :ref:`usage-flexible-windows`): one Warning record each, in the
group ``anira.capi`` (:doc:`../logging`).

- **Internal latencies at prepare.** The handler reports the largest internal latency per output
  over its variants. A variant with less plays that many samples early against the reported
  latency.
- **The internal latency of an added variant.** The latency does not change in an add, so an added
  variant whose internal latency is not the reported one plays early or late by the difference,
  until a prepare computes the latency again.
- **An added variant slower than the stream.** A playing stream is sized for the budget of its
  last prepare: under a measured budget, the figure of the slowest plan it was prepared with, and
  where the calls vary in length an estimate at or above every plan's at each window. An added
  plan whose inference time (its row's ``measured_ms``, the hooks' estimate included) is above
  that budget, at any window where the calls vary in length, can miss blocks while it is
  selected, until a prepare sizes the stream again; the Warning names its time and the stream's,
  and its row carries its own figure and verdict.
- **An added variant that auto would not run inline.** An inline stream is sized for no inference
  time, so it has no budget to exceed: what fits is the verdict of each row. Beside a stream
  whose inline execution ``ANIRA_EXECUTION_AUTO`` chose, an add names, in one record, every plan
  it brings that auto would not have chosen inline for, with what the plan lacks: the engine's
  real-time promise and an inline load below the driver ratio. The plans run inline all the same
  until the next prepare. Beside a forced inline stream there is no such record (a prepare would
  run them inline too). For a plan without the promise the add also writes, in either case, the
  prepare's Warning, which says that its engine's ``reset`` and ``process`` run on the driver
  thread outside RealtimeSanitizer's scope (:ref:`logging-prepare`). A flexible window's plans are
  the exception beside either inline: they need the per-call lengths and the real-time promise,
  and their calls fit their period, or the add drops or refuses them
  (:ref:`usage-flexible-windows`).

.. code-block:: text

    anira_handler_prepare: the variants differ in their internal latency (output slot 0 'out': variants[0] 0, variants[1] 64 samples, reported 64 samples); the handler reports the largest, and a variant with less plays that many samples early
    anira_handler_add_variant: variants[1] differs from the handler in its internal latency (output slot 0 'out': 16 samples, the handler reports 0, so the variant plays 16 samples late against the reported latency); the latency does not change in this call, and a prepare computes it again
    anira_handler_add_variant: variants[2]: plan 2 (models[0] on onnxruntime) needs 4.210 ms per inference, the stream is sized for 1.842 ms; expect misses on it until the next prepare
    anira_handler_add_variant: variants[3] runs inline, the execution ANIRA_EXECUTION_AUTO chose at the last prepare, which it would not choose for its plan: plan 3 (onnxruntime): runs on an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE, and an inline load of 0.62, not below the driver ratio 0.50; the next prepare resolves the execution again

**Every variant stays loaded** for as long as the handler is prepared, until it is removed:

- the memory is every variant's model on every plan it has (a model the core already holds for
  another handler is shared, :ref:`engines-sharing`);
- a prepare loads every plan and warms up every plan without a stored figure;
- under a measured budget the latency covers the slowest plan of any variant.

Remove a variant, or name fewer candidates, to pay less. The plan reports of the adds and removals
since the last prepare stay allocated until the next prepare.
