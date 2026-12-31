.. _usage-contracts:

Contracts
=========

A **contract** names the run. A **Hard** contract is the real-time stream: the host blocks, the
inference budget, the warm-up, what a missed block delivers, the driver ratio. An **Async** contract
is for jobs, each one inference over Buffer and Static tensors in this pre-release
(:ref:`usage-async`). Its file form is the contract file (:ref:`usage-json`).

.. code-block:: cpp

    // In code: an anira::Hard aggregate, the library's defaults for everything left out
    anira::Hard hard{
        .host_block_min = 1, .host_block_max = 512,   // blocks of 1..512 samples
        .host_rate = 48000.0,                         // of the anchor, per second
        .on_miss = ANIRA_MISS_BYPASS,                 // budget: measured, warm-up: until stable
    };
    anira::ContractHandle contract(hard);

    // From the contract file next to the model, with the host's blocks patched in
    anira::ContractHandle loaded = anira::ContractHandle::from_file("model.contract.json");
    loaded.hard_host_blocks(1, max_block, sample_rate);

    anira::Hard back = loaded.hard();   // every field read back, to change and mint again

``contract.hard()`` reads a Hard handle back into the aggregate (the budget rounded to the
nanosecond; an Async handle throws ``ANIRA_ERROR_WRONG_CONTRACT``), ``contract.async()`` an Async
handle (:ref:`usage-async`; a Hard handle throws ``ANIRA_ERROR_WRONG_CONTRACT``), and
``contract.kind()`` tells the two kinds apart; a setter of one kind on a contract of the other
throws ``ANIRA_ERROR_WRONG_CONTRACT`` too. ``anira::Contract`` is the ``std::variant`` of
``anira::Hard`` and ``anira::Async``, and the handle is minted from either.

.. _usage-host-blocks:

Host blocks
-----------

``host_block_min``, ``host_block_max`` and ``host_rate`` count in elements of the model's anchor
tensor (:ref:`usage-instances`): the block range in samples and the rate in samples per second for
an audio anchor. A contract file usually carries none; the host patches them in once it knows its
device (``hard_host_blocks``).

- ``host_block_min == host_block_max`` is a fixed block, at the lowest latency, for a host that
  never changes it.
- ``host_block_min`` below the maximum lets the host deliver any smaller block; the latency anira
  reserves covers every sequence of the range's blocks, those of a host that calls the blocks of
  one device period back to back included (:ref:`latency-sequences`, `#228
  <https://github.com/anira-project/anira/issues/228>`_): where an inference does not fit the
  smallest block's wait, the latency holds at least one hop and a whole ``host_block_max``. A
  plugin declares the range its host promises: JUCE's ``prepareToPlay`` names the largest block
  only (``hard_host_blocks(1, samplesPerBlock, sampleRate)``), CLAP's ``activate`` both ends.
- The blocks of a range: the two ends and every multiple of the range's quantum between them. The
  quantum is ``host_block_quantum`` where the contract declares one; else one anchor element, or
  ``host_block_min`` where that is smaller (:ref:`usage-fractional-blocks`). The blocks are counted
  from ``host_block_min``: a host that may pass a block below its announced minimum announces a
  smaller one (``host_block_min = 1``). One grid serves every figure: the latency and the inference
  slots, the inline load and its verdict, hybrid's figures and ``auto``'s time rule count exactly
  those blocks.
- The blocks are doubles, both 0 (unset) or both finite and above 0 with ``min <= max``; anything
  else is ``ANIRA_ERROR_INVALID_ARGUMENT``. Unset blocks are legal on the contract and refused at
  prepare (``ANIRA_ERROR_CONFIG``, "Hard host blocks missing"), as is a ``host_block_max`` above 2^48
  anchor elements, the most the latency calculation counts. ``host_block_max`` is also the most one
  call may carry: a Hard entry refuses a larger block.

.. _usage-flexible-windows:

Flexible windows and the anchor hops
------------------------------------

A flexible window (``window_min < window_max`` on a dynamic Time axis, declared or derived) is a
promise: the model runs any legal length per call. No host block pins it. One inference consumes
the same span of the stream on every tensor, so its lengths follow one **anchor hop**, the anchor
elements one inference consumes: the anchor, every Streamed tensor with a time ratio and every
flexible window advance that hop times their ratio (1/1 for a flexible window without one). The
**anchor hops** of a model are every hop that leaves each such tensor a legal window, and they
depend on the model alone:

- A time ratio ``num/den`` makes every anchor hop a multiple of ``den`` (reduced): the joint grid of
  the time ratios.
- Each window bounds the anchor hops, and a window quantum (:ref:`usage-windows`) keeps them where
  the window (the hop plus the overlap) is one of its multiples.
- A fixed anchor window is the only anchor hop.
- What no hop satisfies is ``ANIRA_ERROR_CONFIG``, naming the tensor, the hops it needs and the hops
  the tensors before it allow.
- A fixed window without a time ratio keeps its own hop; beside anchor hops that vary it has none to
  follow, and a Hard contract refuses it (``ANIRA_ERROR_CONFIG``, naming the tensor): declare its
  time ratio, or a fixed window on the anchor.

**Each call runs the largest legal windows its elements allow.** This is the rule of every Hard
session, with no setting to choose another; a fixed window is its case of one legal window, one
inference per hop. The anchor elements a call brings join those waiting; while at least the smallest
anchor hop waits, the call runs the largest legal anchor hop at or below what waits, one window
after the other, and fewer than the smallest wait for the next call. A small block accumulates:
under a window ``[64, 256]`` two blocks of 32 run as one window of 64. A large block splits: a block
of 512 runs as two windows of 256. A block between runs at once as one window of its own length.
Every inference runs at its own Time extent, on the window quantum's multiples, the overlap read
from the stream's history whatever the window before it. This holds under worker, inline and hybrid
execution, and a generator's windows follow the samples its pops ask for. The largest window a call
can hold is the largest legal one at or below the smallest anchor hop less one, the most that waits,
plus one block of ``host_block_max``. The engine's load record spans the windows from the smallest
to that one, and every chunk's buffers are built for it. The plan report's ``window`` of a flexible
slot is the smallest a call runs.

**Each window's inference time.** The warm-up measures a plan at three lengths, each a pass of the
contract's warm-up rule: the largest window a call runs first, which primes the engine's memory for
it, then the smallest legal window and the legal window nearest the middle of the two (none where no
legal window lies between them). An inference of the anchor's window :math:`L` is estimated on the
straight line through the two ends, exact where its time is an overhead plus a cost per element.
Where the middle point lies above that line by more than the warm-up's stability tolerance (20 % of
its own figure, at least one clock step), the estimate is the parabola through the three points: it
is concave then, and lies on or above the line over the whole range, closer to a time that grows
sublinearly. One formula covers both, :math:`T_{est}(L) = \max(\text{line}(L),
\text{parabola}(L))`, evaluated only between the smallest and the largest window, never
extrapolated. A time that bends more sharply than a parabola between the points (a cliff, such as a
cache size crossed) is underestimated, which shows as misses under the overload contract, and under
inline execution as a call that can overrun the host's period; a prepare never refuses a model for
being slow, a forced inline execution whose calls cannot fit their period excepted (below). The
plan row reports the three points, not the curve (``measured_low_window``,
``measured_mid_window``, ``measured_high_window`` and their ``measured_low_ms``,
``measured_mid_ms``, ``measured_high_ms``; :ref:`usage-plan-report`),
``budget_ms`` the largest window's figure under a measured budget and ``rt_factor`` the worst
window's time per hop period, and the prepare's log names each plan's estimate and why
(:doc:`../logging`). A fixed window measures its one window, as before.

**The latency, in plain words.** Hard reports one latency per session (``get_latency``), the delay
a host compensates once: every call is delivered at it, so it is the worst call's. Per-call windows
add to it in two ways:

- **What waits.** Elements a call cannot run as a legal window wait for the next call: a block
  below the smallest legal window, or what a split leaves below it (a block of 300 under
  ``[64, 256]`` runs 256 and leaves 44). The host may pass such a block at any time, so the latency
  counts the most that may wait, one less than the smallest anchor hop, in every call; nothing
  where no block of the contract's grid leaves an element waiting (below).
- **The inference.** Under worker and hybrid execution a window's result may come one or more calls
  after the call that formed it, and the latency adds those calls, every window's time taken as
  the largest the session's estimate gives a window the calls of a block hold (an explicit budget's
  figure without a measured one), over every block of the contract's grid and every sequence of
  them (:ref:`latency-sequences`). Inline execution runs every window inside its call and adds
  nothing here.

**No added latency**, the classic plugin mode, holds where both are nothing: inline execution, and
every host block a legal window (a block above the largest splitting into legal windows with
nothing left over). anira checks every block of the contract's grid: each must bring whole anchor
elements that its call's windows consume exactly from nothing waiting. Then no call of any
sequence of the blocks leaves an element waiting, each window is formed by the call that brings
its first element, and the latency counts nothing for what waits (an inline session reports 0).
This holds for any whole-element blocks over a smallest anchor hop of one element (a window from 1,
with no window quantum above 1 and no time ratio that makes the anchor hops coarser). Where one
block of the grid leaves elements waiting, the latency holds what may wait, one less than the
smallest anchor hop, in every call. Inline at 48 kHz, ``[64, 4096]`` reports 0 samples under blocks
of 64 to 512 on the quantum 64, every block a legal window, and 63 under blocks of 1 to 512 (a block
of 37 waits for the next call); ``[1, 4096]`` reports 0 under both. The example
``examples/minimal-inference/per-call-windows/`` runs the first (:ref:`examples-benchmarks`). A grid
of more than 2^20 blocks is not checked and counts what may wait.

**What prepare asks of the engines.** Every plan of a model with a flexible window runs on an engine
that takes each call at its own Time extent (``ANIRA_ENGINE_FLAG_DYNAMIC_TIME``: every built-in
engine on the CPU path of a native build, a registered engine that declares it). Under the default
candidate set a plan whose engine lacks it leaves the plan table; a named candidate without it, or a
table left empty, fails the prepare with ``ANIRA_ERROR_NOT_SUPPORTED``, naming the engine and the
tensor. A forced inline or hybrid execution runs the lengths on the driver thread and also needs the
engine's real-time promise (``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` beside it: no allocation, lock or
system call at any legal length after prepare, :ref:`engines-flags`); auto runs such a plan on the
inference threads. Under a forced inline execution (a forced hybrid that resolves to inline
included) every call's inferences, each at its window's estimate, must fit that call's period at
every block of the contract's grid, or the prepare fails with ``ANIRA_ERROR_NOT_SUPPORTED`` naming
the block: worker execution counts what the calls wait in its latency.
``anira_handler_add_variant`` asks the same of the plans it adds, under the execution the prepare
resolved: a slow one beside an inline stream, forced or chosen by auto, is refused, since an add
never builds the handler again as worker. A model whose export runs one length only
fails its load with ``ANIRA_ERROR_CONFIG``, naming the Time axes.

**When a model declares a fixed window.** A fixed window (``window_min = window_max``) is the one
legal length, which behaves as it always did on every engine: one inference per hop, whatever the
blocks (:doc:`../latency`). Declare one:

- for an engine without per-call lengths: a registered engine without
  ``ANIRA_ENGINE_FLAG_DYNAMIC_TIME``, a built-in engine on another provider than the CPU or under
  WebAssembly, an export of one length;
- for inline or hybrid execution on an engine without the real-time promise (every built-in
  engine), where a fixed window runs with a Warning; or keep the flexible window under worker
  execution;
- for a model that should run one length whatever the host's blocks.

A dynamic Time axis without a declared window derives the flexible window ``[1, unbounded]``
(:ref:`usage-windows`), so it needs per-call lengths too. Up to 3.0.0-alpha.5 prepare pinned a
flexible window to one length on any engine: the largest legal anchor hop at or below
``host_block_max``, else the smallest above it, plus the window's overlap (the ``window`` that
release's plan report showed). A model that relied on that declares that window as its fixed one:

.. code-block:: cpp

    // a model exported for 512 samples per inference
    spec.window(512, 512, 0);   // anira_tensor_spec_set_window(spec, 512, 512, 0)
                                // in the model file: "window": {"min": 512, "max": 512}

A model whose audio input is flexible and whose latent output runs at ``time_ratio(1, 2048)`` has
the anchor hops 2048, 4096, ...: it runs 2048 per inference under every block, and a call of a block
of 3000 holds up to 4096.

.. _usage-fractional-blocks:

Fractional blocks
-----------------

A model with no stream at the host rate (a control-rate model whose streams move one frame per 2048
audio samples) has an anchor whose block is a fraction of a sample. Anchor on a stream at the host
rate whenever the model has one; the fractional block is for the model that has none. Its host may
hold one block or vary it, as a plugin's does: a range of fractional blocks declares its quantum,
``host_block_quantum``, the finest step its blocks take (audio blocks of 1 to 512 samples are
anchor blocks of 1/2048 to 1/4 on the quantum 1/2048: a range from 64 audio samples has the
smallest block 1/32, yet 65/2048 occurs).

.. code-block:: cpp

    // audio blocks of 1 to max_block samples at sample_rate, a quantum of one audio sample
    const double sample = 1 / 2048.0;
    contract.hard_host_blocks(sample, max_block * sample, sample_rate * sample, sample);
    // or one block the host holds: contract.hard_host_blocks(block * sample, block * sample, ...)

    // per call: the whole frames accumulated from every audio sample so far
    audio_so_far += audio_block;                      // the call's block, 1 to max_block
    const int64_t moved = audio_so_far / 2048;        // floor(b_1 + ... + b_k)
    latent_in.shape[1] = params_out.shape[1] = moved - moved_so_far;   // 0 or 1
    moved_so_far = moved;
    anira_handler_process(handler, &latent_in, 0, &params_out, 0, &delivered);

anira takes each block as the rational it recovers from it (a relative tolerance of 1e-6: 1/3 and
1/4 exactly) and assumes the host moves a sample only once a whole one has accumulated: by its
``k``-th call, ``floor(b_1 + ... + b_k)`` samples of a stream, the blocks so far, which is
``floor(k * b)`` for a fixed block ``b`` and the same rule for a varying one. The latency is
computed for the sample arriving on the last call of its accumulation. ``ceil`` of
``host_block_max`` is the most one call may carry, on every Streamed slot: a call handed more is
refused with ``ANIRA_ERROR_INVALID_ARGUMENT`` before anything moves; a pop within the bound that
the stream cannot cover returns ``ANIRA_MISSED``.

Which blocks a range counts: its two ends, as they are, and every multiple of its quantum between
them (the multiples rule of a tensor's window quantum), on every path alike: the worker's latency
and inference slots, the inline load and its verdict, hybrid's delay and verdict, ``auto``'s time
rule.

- **A declared quantum** (``host_block_quantum``): its multiples. The ends need not be multiples:
  a quantum of 64 over 32 to 64 is the blocks 32 and 64 (40 is 32, 40 and 64), and a quantum at or
  above ``host_block_max``, of any size, leaves the two ends alone.
- **No quantum** (0, the default): one anchor element, or ``host_block_min`` where that is smaller.
  A range of whole samples counts every whole sample from its smallest block; a range from 1/32 of a
  frame counts the multiples of 1/32, and its prepare logs one Warning naming the step it assumed
  and ``host_block_quantum``. Streams faster than the anchor add no blocks: anchor on the stream at
  the host rate, or declare the quantum.

The default has a limit anira cannot see, since the host's rate is in neither the model nor the
contract: a host whose blocks are finer than a fractional minimum (the 64-sample host above, whose
range starts at 1/32 yet passes 65/2048) is under-counted. Such a host declares its quantum.

What the latency guarantees is the same with or without a quantum: every sequence of the range's
blocks, under a host that calls the blocks of one device period back to back as under one that
paces them (:ref:`latency-sequences`); inline, at the adaptation alone (:ref:`usage-execution`).

The quantum is in anchor elements, finite and above 0 (``ANIRA_ERROR_INVALID_ARGUMENT`` from the
setter, ``ANIRA_ERROR_JSON`` from a contract file), whatever the blocks; prepare refuses blocks
and a quantum, declared or the default, without a common denominator of at most 2^31 per hop, a
block or quantum too small to represent (below about 1e-6 of a hop), and a range whose largest
block is too large to count on that grid (``ANIRA_ERROR_CONFIG``). A fixed block, and two ends a
relative 1e-6 apart, ignore it.

A flexible window under a fractional block runs the windows its calls allow, as under any block: a
latent input ``[1, unbounded]`` under 0.25 runs on one frame every fourth call, the one element a
call can hold, and an output at ``time_ratio(2, 1)`` beside it gets a window of 2.

.. _usage-budget-warmup:

Budget and warm-up
------------------

The warm-up pass also measures the inference time; a measured budget is the maximum of its last
four inferences; under an explicit budget the timings are only reported.

.. code-block:: cpp

    using namespace std::chrono_literals;
    anira::Hard measured{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000};
    anira::Hard explicit_budget{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000,
                                .budget = 5ms,                        // a reproducible latency
                                .warmup = ANIRA_WARMUP_FIXED, .warmup_iterations = 8};

- **The budget** (``anira::Hard::budget``, an ``anira::Budget``) is measured by default
  (``anira::Budget{}``, ``Budget::measured()``, ``ANIRA_BUDGET_MEASURED``, a fresh C contract's). A
  ``std::chrono`` duration is an explicit budget (``ANIRA_BUDGET_EXPLICIT``): the worst-case time per
  inference at the window in use. ``budget.kind()`` / ``budget.value()`` read it back. An inference
  that exceeds the budget produces a dropout.
- **The pass** runs at ``prepare``, once the session is sized (for the explicit budget, or for one
  clock step under a measured one) and the registered engines and the processor are prepared:
  ordinary inferences of every plan, in
  table order, through the handler's session on the inference threads, each timed on the thread
  that runs it (the state's feed and capture, the processor's ``before_inference`` and
  ``after_inference``, the engine call; never ``pre_process``, ``post_process`` or the wait for a
  thread). The processor's own call of each of the two hooks is timed inside it as well, and the
  plan row reports them beside the whole (``before_inference_ms``, ``after_inference_ms``,
  ``hook_source``: :ref:`usage-plan-report`).
- **The warm-up modes:** ``ANIRA_WARMUP_UNTIL_STABLE`` (the default) stops at the first inference
  whose last four times lie within 20 % of their median, or within one clock step when that is more
  (a browser coarsens its clock), at most 32 (``ANIRA_WARMUP_OUTCOME_CAPPED`` then);
  ``ANIRA_WARMUP_FIXED`` runs ``warmup_iterations`` per plan (fewer than four put the cold start into
  the figure: take ``UNTIL_STABLE`` or five or more); ``ANIRA_WARMUP_NONE`` runs none and needs an
  explicit budget. A measured budget with
  ``NONE`` or ``FIXED`` 0 is ``ANIRA_ERROR_CONFIG``.
- **Per plan, the worst case:** under a measured budget every plan row takes its own figure
  (``anira_plan_info.budget_ms``, unrounded, without a margin) and the session runs the slowest
  plan's; where the calls vary in length, an estimate at or above every plan's at each window
  (:ref:`usage-flexible-windows`). The session is then sized again for it, which starts the
  stream over, so nothing of the pass reaches the stream or the declared state; when that changes
  the entry count, the registered engines and the processor are unprepared and prepared again with
  the final record.
- A measured latency depends on the machine and its load at the prepare; an explicit budget gives a
  reproducible one. A model too slow for the stream is not refused: the session is sized for one
  host block's burst, the stream misses blocks under the miss policy, and the plan's real-time
  verdict says so (:ref:`usage-plan-report`). The one exception is an inline execution of a
  flexible window whose calls cannot fit their period (:ref:`usage-flexible-windows`).
- The pass needs an inference thread in its loop, unless the handler runs inline (its pass runs on
  the preparing thread, :ref:`usage-execution`): a context without inference threads of its own
  needs a host thread in ``anira_inference_thread_run_loop`` (on the web, ``await context.ready()``
  first), else ``ANIRA_ERROR_INVALID_STATE``, as for an inference of the pass not complete within 10
  s (a hang guard). An inference of the pass that fails fails the prepare with
  ``ANIRA_ERROR_ENGINE`` naming the plan. anira's prepare never answers ``ANIRA_ERROR_DEADLINE`` (an
  Async job's error, :ref:`usage-async`) for a slow model. Apart from the pass, every executor of a
  built-in engine warms up over its own scratch when it is made (at load, or at an exclusive
  handler's prepare): one inference at the template's extents (two for LibTorch, whose graph
  executor profiles a method's first call and optimises at its second), and one more at the smallest
  extents for a model whose calls vary in length, which also checks at load that the model runs them
  (a static export fails the load there).

**The model's figure.** The inference time belongs to the model: the core keeps what every pass
measured, under either budget kind, keyed like its pool of loaded models (the engine, the provider
and its options, the model, its entry, its tensors at their windows, its instances), except that
a model given as bytes counts by a content hash of its bytes (two plugin instances borrowing one
embedded model are one model) and a registered engine by its id (``anira.v2.custom`` by its engine
object), plus the
processor's inference hooks (nothing for a processor without ``before_inference`` /
``after_inference``, else its id, ``anira_processor_desc.id`` / ``anira::Processor(id)``, else its
registration).

- A later prepare of the model, by another handler or the same one at another block size or rate,
  reuses the figure and runs no pass (``ANIRA_WARMUP_OUTCOME_REUSED``): identical plugins report
  identical latency, and a re-prepare is quick. A figure measured with a processor's inference
  hooks brings their two times along (``ANIRA_HOOK_SOURCE_REUSED``). A prepare whose every plan
  reuses its figure sizes
  the session once and needs no running inference thread. The real-time factor and verdict are
  still the contract's.
- A figure answers a warm-up at least as thorough: ``UNTIL_STABLE`` answers every one, ``FIXED n`` a
  ``FIXED m`` with ``m <= n``; a weaker one is measured again and replaced. Two prepares of one model
  on two threads measure it once; ``ANIRA_WARMUP_NONE`` neither measures nor reads it.
- The figures live as long as the core's state (until ``anira_release_core_if_idle``;
  ``anira_shutdown`` alone keeps them). An idle
  machine's figure can underestimate the time under later load (memory bandwidth, clock speed, SMT
  siblings); a marginal verdict's headroom is the margin for that, not a guarantee. Give a processor
  with inference hooks an id, so that identical plugins share the figure; registered engines of one
  id share it, however many objects the instances create (``anira.v2.custom`` excepted).

.. _usage-execution:

Where inference runs
--------------------

.. code-block:: cpp

    anira::Hard forced{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000};
    forced.execution = ANIRA_EXECUTION_INLINE;  // the inferences inside the process call

    anira::Hard pinned{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000};
    pinned.execution = ANIRA_EXECUTION_WORKER;  // on the inference threads, whatever is promised

    anira::Hard shared{.host_block_min = 2048, .host_block_max = 2048, .host_rate = 48000};
    shared.execution = ANIRA_EXECUTION_HYBRID;  // inline, a call's inferences shared with the inference threads

The **execution** (``execution``, ``hard_execution``; ``"execution"`` in the file,
``anira_contract_hard_set_execution``) says where a handler's inferences run. It is the handler's,
for every plan of its table, read at ``prepare`` and fixed until the next one. The default is
``ANIRA_EXECUTION_AUTO``, which takes inline only where the engines and hooks promised it and the
figures fit, and worker everywhere else: with the built-in engines, none of which promises
real-time safety, a handler that says nothing runs worker.

- ``ANIRA_EXECUTION_WORKER`` (``"worker"``): on the inference threads. A call forms its
  chunks and hands them over; the call whose block needs a chunk's samples collects it. The
  latency carries the queue term, one host block or more (:doc:`../latency`), sized for the
  budget and, once per call, an idle inference thread's worst pickup (:ref:`usage-pickup-margin`):
  a stateful handler's too.
- ``ANIRA_EXECUTION_INLINE`` (``"inline"``): on the **driver thread**, inside the Hard entry that
  completes the hop. The call forms its chunks (every ``pre_process`` first, as under worker), runs
  their inferences one after the other on an executor of the handler's own, then collects them
  and pops its block. The latency drops the queue term: a block of whole hops has none at all
  (block 512 over hop 512 at 48 kHz: 512 samples under worker at a 5 ms budget, 0 inline), a block
  of a fraction of a hop only the buffer adaptation's ``(q - 1) / q`` hops (128 over 512: 384
  samples). A block is delivered by the call that asks for it, so a varying block sequence never
  misses. The success path never waits and reads no clock; an inference that takes too long is the
  host's overrun, which anira does not see.
- ``ANIRA_EXECUTION_HYBRID`` (``"hybrid"``): inline, with a call that runs several inferences
  sharing them with the inference threads (below). Never chosen by ``auto``; natively
  only.
- ``ANIRA_EXECUTION_AUTO`` (``"auto"``, the default): the prepare chooses inline where every engine
  and hook promised real-time safety and every plan fits the host's callback, else worker
  (below). Set ``ANIRA_EXECUTION_WORKER`` to keep a handler on the inference threads whatever its
  engines promise (the 2.x class and the bundled benchmarks do).

What inline needs and changes:

- **No inference thread.** A context without inference threads of its own streams an inline handler;
  its prepare runs the warm-up pass on the thread that calls ``prepare``, on the handler's own
  executor, the processor's hooks included, and that figure stands in for the driver thread's. A
  prepare of inline handlers alone starts no inference thread. The ``_wait`` twins of an inline
  handler wait for nothing: they deliver the call's block at once, with or without an inference
  thread.
- **The promises.** The processor's ``before_inference`` and ``after_inference`` run on the driver
  thread, so a filled one needs its bit in ``realtime_phases`` (``ANIRA_ERROR_CONFIG`` naming the
  phase otherwise). The engine runs on the host's thread: one that does not set
  ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` (no built-in engine does) still runs inline when the
  contract forces it, with one Warning naming its plans at ``prepare`` and when an added variant
  brings such plans (``anira_handler_add_variant``), and its calls run outside RealtimeSanitizer's
  scope (:ref:`engines-flags`); a flexible window's plans are dropped or refused instead
  (:ref:`usage-flexible-windows`).
- **An executor of the handler's own.** The engine builds one for the handler
  (``ANIRA_PREPARE_OWN_EXECUTOR``) over a load without shared slots, so a worker and an
  inline handler of one stateless model load it twice. A stateless inline handler's engine is never
  reset; a stateful one's is reset at every stream start, as under worker.
- **The floating-point environment** is the host's: inline, the engine and the hooks run on the
  host's thread with its rounding and denormal mode (a host that sets flush-to-zero and
  denormals-are-zero keeps them set for the inference), where an inference thread runs with the
  default one. An output may therefore differ between the two executions in the denormal range;
  anira does not set or restore the mode on the driver thread.
- **The driver ratio** left to the execution resolves to 0.5 under inline (below), and the plan's
  verdict reads the **inline load** against it: the largest share of a host block's period the
  inferences that block completes take, over every block the contract allows. A range from 1
  sample makes that the inference time over one sample's period: at 48 kHz an inline plan is
  comfortable below 10.4 µs at the default ratio and not real-time from 20.8 µs, whatever the hop
  (:ref:`usage-plan-report`). ``get_execution()`` (``anira_handler_get_execution``), every plan
  row's ``execution`` and the plan line of the prepare's log say the mode.
- **Variants** work beside an inline stream as beside a worker one (:ref:`usage-variants`).
  ``set_plan``, ``set_variant`` and ``set_backend`` apply from the next chunk the driver thread
  forms, which the same call runs. ``add_variant`` loads, prepares and measures the new plans on
  the calling thread, needs no inference thread, and keeps the execution: its plans run inline
  too, and where ``auto`` chose inline, one Warning names a plan it would not have chosen inline
  for. ``remove_variant``
  waits for the one call that runs, and finds nothing in flight behind it
  (:ref:`usage-variant-set`).
- **On the web** the driver thread is the audio worklet: an audio node's render callback runs an
  inline handler's inferences, the prepare's warm-up pass runs on the page's main thread without
  a Worker, and only an engine of the module runs there (the built-in ONNX Runtime engine, a C
  engine compiled in). A JavaScript engine runs on the inference Workers alone (#259): a forced
  inline over one is ``ANIRA_ERROR_NOT_SUPPORTED`` at ``prepare``, ``add_variant`` refuses a
  variant with a plan on one beside any inline stream, forced or the one ``auto`` chose, with
  the same status, and ``auto`` keeps a handler with such a plan on worker (:ref:`web-inline`).

When inline is the wrong choice: the inference does not fit the host's callback (an overrun hits
the host's whole graph, and no miss policy fills it); the block is shorter than the hop (worker
spreads one hop's inference over several callbacks, inline puts all of it into the one that
completes the hop); the engine allocates or locks (most runtimes do, as built); the model needs
inferences in parallel (hybrid, below, answers that); the provider is a device (a GPU round trip
on the host's callback).

.. _usage-hybrid:

**Hybrid execution.** ``ANIRA_EXECUTION_HYBRID`` is inline for a call that runs one inference, and
shares a call that runs several (a block of 2048 over a hop of 512 completes four hops; where the
calls vary in length a call runs its windows, :ref:`usage-flexible-windows`) between the driver
thread and the inference threads:

- **The call.** Every ``pre_process`` of the call runs first, as under inline. Then every chunk but
  the first is offered to the inference threads on the session's ring of the run list, where they
  take it in the run list's order of priority and deadline among other handlers' chunks
  (:ref:`usage-contract-options`, ``scheduling``; an offer is due at the call's start plus the
  call's own share of the driver ratio, :ref:`latency-deadline`), and the driver thread claims the
  call's chunks in order and runs each one no inference thread has taken on the handler's own
  executor. An inference thread takes an offered chunk only if it can start at once, having
  claimed a free shared slot of the plan's model; otherwise it leaves the chunk to the driver
  thread. At the end of the call the driver thread takes back the offers no inference thread
  claimed, so no offer outlives its call. With every inference thread busy, a call is inline's
  work, and the driver thread runs all of it: a model that fits the host's callback only with the
  inference threads' help then overruns it, as a forced inline handler of that model would (the
  price of busy inference threads; nothing caps the call at the driver ratio's share).
- **The pooled model.** The plan runs on the model's ordinary load, a worker handler's, with its
  shared slots, and the engine builds one executor of its own beside them for the driver thread
  (``ANIRA_PREPARE_OWN_EXECUTOR``): a worker and a hybrid handler of one stateless model load
  it once. The engine's calls on its own executor and on the shared slots of one handler run at once
  (:ref:`engines-flags`).
- **The latency** is sized as a worker's (:doc:`../latency`) from the plan's figure, with the
  driver thread as one more parallel inference, ``k = 1 + min(shared slots, inference threads)``
  (``rt_parallel``), and the driver ratio as its wait share (0.5 when left to the execution). Each
  inference counts the figure, and a call once an idle inference thread's worst pickup, as a
  worker's does (:ref:`usage-pickup-margin`): the backoff schedule's longest sleep (0.1 ms; on
  Windows 0.5 ms, most of its timer's lateness counted) under the context's
  ``ANIRA_WAIT_SPIN_BACKOFF``, one wake from the thread group's semaphore (0.1 ms) under
  ``ANIRA_WAIT_BLOCKING``; the rest of a platform's lateness of a sleep (macOS's) is not in it.
  Where a call's batch fits the ratio's
  share of the call, the latency is inline's and every chunk is collected in its own call;
  otherwise it is larger by the whole calls the batch needs, and a chunk is collected that many
  calls later. A slow model costs latency, not misses. Over a block range the reported latency is
  the worst case; each call's delay comes from its own block. The figure is one inference at a
  time, as every pass measures it: ``k`` inferences at once on a machine with fewer free cores take
  longer each.
- **The wait.** After its own share, a call whose block is not deliverable waits for the oldest
  chunk in flight by the contract's ``driver_wait``, until its start plus ``driver_ratio`` times its
  block's period, and only until the block is deliverable; chunks it does not need are collected by
  later calls, except over a range whose calls collect what they submit, where it waits for its own
  chunks too, to the same deadline (:ref:`usage-wait`). A chunk not done by then is a miss
  (``on_miss``, ``ANIRA_MISSED``, not recorded in
  ``rt_error``), which with the latency sized as above only contention makes: an inference thread
  preempted, every slot busy. A hybrid call may read the clock (an inline one never does): once to
  date its offers and start its wait, at its start when a wait can come (it requests a Streamed
  output, and a chunk of an earlier call is in flight or the call shares its chunks), else when it
  offers its first chunk, and then in its wait, which runs outside RealtimeSanitizer's scope; a
  call that offers nothing and waits for nothing reads none. At a driver ratio of 0 it never
  waits. A call that requests no Streamed output never waits in an ordinary entry; the chunks the
  inference threads took are collected by later calls, with the Static outputs they capture. The
  ``_wait`` twins wait by the host's timeout instead of the ratio's deadline (a finite one by the
  block rule, ``ANIRA_WAIT_FOREVER`` for every chunk in flight).
- **The threads.** Offering chunks wakes an inference thread asleep on its group's semaphore under
  ``ANIRA_WAIT_BLOCKING``, the context's default natively: the call then posts that semaphore, a
  system call on the host's thread, as every worker submission does (``ANIRA_WAIT_SPIN_BACKOFF``
  posts nothing, :doc:`context`). The inference threads run at real-time priority (Linux: FIFO
  50; macOS and iOS: the time-constraint policy, :ref:`usage-thread-scheduling`): where ``k``
  exceeds the cores the host's audio thread does not need, they can preempt the driver thread
  inside its own call.
- **The verdict** is the worse of two: a worker's of ``k`` parallel inferences, ``rt_factor / k``
  against 0.75 and 1 (``NOT_REALTIME``: even ``k`` executors cannot keep up, the stream misses), and
  the inline verdict of the driver thread's share against the driver ratio: the largest share of a
  host block's period its ``ceil(c / k)`` inferences of a call of ``c`` hops (where the calls vary
  in length, ``c`` windows) and the pickup margin once take, the inferences at the figure, over every block the contract allows
  (comfortable below the ratio, marginal below 1, else the host's callback overruns). Over hop 512 at 48 kHz, blocks of 2048 and ``k = 4`` at the default ratio: a 5 ms
  inference is comfortable (share 0.12), a 30 ms one marginal (share 0.71, above the ratio, though
  its four parallel inferences keep up). The measurement record prints both loads, the largest
  delay of a call's batch in calls and the inline load, what the driver thread takes when no
  inference thread is free.
- **The promises** are inline's: a filled ``before_inference`` or ``after_inference`` needs its bit
  (they run on the driver thread, and on the inference threads at the same time), and an engine
  without ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` runs with the Warning.
- **The resolution.** A stateful model (``ANIRA_MODEL_STATEFUL`` or a declared State pair), a host
  block range in which no call runs two inferences (``host_block_max`` at most one hop, or where
  the calls vary in length one window: a flexible window from 1 runs every block of a range up to
  its largest as one), and a context that starts no inference threads of its own resolve a forced
  hybrid to inline, with an Info record naming why. On WebAssembly ``prepare`` refuses it (``ANIRA_ERROR_NOT_SUPPORTED``).
- **A removal** (``anira_handler_remove_variant``) waits for the variant's chunks in flight and for
  the call that runs; no offer of the variant is left behind that call, which took back every
  offer no inference thread claimed.

**What auto chooses.** ``ANIRA_EXECUTION_AUTO`` takes inline where it is safe on the host's thread
and fits its callback, worker everywhere else; it never refuses, and one Info record says what it
chose and why (:doc:`../logging`).

- **The promises,** read before anything loads: every plan's engine, the plans of every variant
  included, sets ``ANIRA_ENGINE_FLAG_REALTIME_SAFE`` (no built-in engine does, so a handler with a
  plan on one runs worker; on the web a JavaScript engine never counts, whatever flags it
  declared), and every filled inference hook has its bit in ``realtime_phases``
  (under auto a hook without it is no error). Without one the handler runs worker, and nothing is
  built inline.
- **The time rule:** every plan's inline load is below the driver ratio as inline resolves it
  (0.5 when left to the execution, so at an explicit 0 auto never takes inline). The figure is the
  plan's warm-up figure, the hooks included, or the explicit budget of a contract without a
  warm-up. Before anything is built every figure already known decides: the explicit budget, or a
  plan's inline figure in the core's figure index (any earlier inline prepare of the model and
  hooks); one that does not fit is worker, with nothing built inline, whatever the other plans'
  figures. Where every known figure fits and the index lacks some, the handler is built inline,
  its pass measures the missing figures on the preparing thread, and a plan that does not fit
  makes the prepare give that build back and build the handler once more, as worker, within the
  same call (pin worker, or give an explicit budget with ``ANIRA_WARMUP_NONE``, to spare the
  second build).
- **The whole block range counts,** ``host_block_min`` included: the inline load is the largest
  share of a block's period the inferences that block completes take, over every block from
  ``host_block_min`` to ``host_block_max``. The blocks of a range are those the worker's latency
  counts: the multiples of its quantum, the declared ``host_block_quantum`` or the default
  (:ref:`usage-fractional-blocks`); the two ends count as the blocks they are, a fractional one
  included. A range from 1 sample makes it the
  inference time over one sample's period, the inference time times the host rate, whatever the hop:
  at 48 kHz auto takes inline for a model below 10.4 µs at the default ratio, and an inline plan of
  20.8 µs or more is not real-time. Over hop 512 at 48 kHz and a 5 ms budget a fixed block of 512 is
  an inline load of 0.47 (inline), a range from 256 twice that (worker), a range from 1 sample 240
  (worker).

.. _usage-miss-policy:

Miss policy
-----------

A block whose inference has not completed when the host pops it is a **miss**: the entry returns
``ANIRA_MISSED`` (a success) with a delivered count of 0, and ``on_miss`` decides what the buffers
hold. The samples it stood in for are discarded when they arrive, never delivered late: a delivered
block is the stream at exactly its latency, and a host that stays ahead of the stream keeps
missing.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - ``on_miss``
     - A missed block, and a dropped hop
   * - ``ANIRA_MISS_BYPASS`` (default)
     - The block the same call pushed into the anchored input (``process`` or ``process_multi``
       carrying the anchored input's slot; a call on another slot, and a pop, deliver zeros). Needs
       an anchored input ring with the output's channel count and ring dtype: an output anchor, other
       channel counts or another ring dtype are ``ANIRA_ERROR_CONFIG`` at prepare. A dropped hop:
       the dropped input hop itself, at its position.
   * - ``ANIRA_MISS_HOLD_LAST``
     - The last block the output delivered (one block-sized buffer per channel, allocated at
       prepare). A dropped hop: the head of that block.
   * - ``ANIRA_MISS_ZEROS``
     - Silence, what the 2.x runtime did (the bundled RAVE encoder and decoder files use it).
   * - ``ANIRA_MISS_CALLBACK``
     - A function of the host fills it (below).

The policies speak about Streamed outputs; a Static output holds the handler's stored value on a
missed block too (:ref:`usage-static`).

**Dropped hops.** When every inference slot of the handler is still busy (an inference ran far
over its budget, the machine stalled), the hops a call completes get no inference: each one costs
exactly one hop of the policy's fill at its own stream position, behind the inferences submitted
before it. The stream stays on its hop grid and is back at its latency once the late inferences
are collected. ``rt_error`` reports a drop as ``ANIRA_ERROR_CAPACITY`` (:doc:`../logging`). A dropped
hop never reaches the model: a stateful model's state continues from the last hop it ran.

**The miss callback** is an ``anira_miss_fn``, set with ``anira_contract_hard_set_miss_fn(contract,
fn, user_data)`` (``Hard::miss_fn`` / ``miss_user_data``, ``ContractHandle::hard_miss_fn``); the
policy without a function is ``ANIRA_ERROR_CONFIG`` at prepare, and a contract file can say
``"on_miss": "callback"`` but not carry the function.

.. code-block:: c

    static anira_status ANIRA_CALL fade_out(anira_handler* handler,
                                            const anira_tensor* inputs, uint32_t num_inputs,
                                            const anira_tensor* outputs, uint32_t num_outputs,
                                            void* user_data) ANIRA_NONBLOCKING;

    anira_contract_hard_set_on_miss(contract, ANIRA_MISS_CALLBACK);
    anira_contract_hard_set_miss_fn(contract, fade_out, &my_state);   /* either order */

- **A missed block:** called once on the thread that called the entry, with one tensor per slot in
  slot order (the arrays the entry was handed): a slot the call did not carry, and every State slot,
  is an empty tensor (``shape[1] == 0``), a pop passes empty inputs, and a process form's input
  block is already pushed and intact. Fill every output whose ``shape[1]`` is above 0 and return
  ``ANIRA_OK``; any other status zero-fills them. The entry still returns ``ANIRA_MISSED``. Static
  output elements are filled with the stored value first, and the function may overwrite them.
- **A dropped hop:** called once per hop, at the drop, inside the entry whose call dropped it, with
  hop-shaped arrays: every Streamed input slot carries the dropped hop (``[channels, hop]`` of the
  ring dtype, packed, the handler's memory, valid for the call), every Streamed output slot a
  ``[channels, hop]`` tensor to fill, every other slot an empty tensor; a status other than
  ``ANIRA_OK`` places zeros. The entry's own return and counts are not touched by a hop; a
  function that must tell a hop from a block reads the flags (a hop's tensors are packed, without
  ``ANIRA_TENSOR_PLANAR``; a block's are the caller's own).
  The handler keeps the fills of the last ``ceil(latency / hop) + 2`` dropped hops and places an
  older one as zeros.
- The function is real-time code (no allocation, lock or system call), never calls a Hard entry,
  ``reset`` or ``prepare`` of the same handler, and outlives the prepared handler with its
  ``user_data``. Under clang it is declared ``ANIRA_NONBLOCKING`` itself, since the conversion to
  ``anira_miss_fn`` cannot add the attribute.

.. _usage-contract-options:

Driver ratio, ring dtypes, latencies, variant state, host domains, edge cost, scheduling
----------------------------------------------------------------------------------------

.. code-block:: cpp

    hard.driver_ratio = 0.5;                               // the driver thread may wait half a block
    hard.ring_dtypes = {{"audio_in", ANIRA_DTYPE_I16}};    // the host streams int16 into a float32 model
    hard.latencies = {{"audio_out", 4096}};                // the reported latency of this output
    hard.variant_state = ANIRA_VARIANT_STATE_KEEP;         // a switch to another variant keeps the state
    hard.edge_cost = ANIRA_EDGE_COPY;                      // no plan that crosses a domain
    hard.scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 60};  // below another handler's 80
    contract.host_domain("audio_in", ANIRA_DOMAIN_HOST);   // where the host end lives (both kinds)

- **Driver ratio** (``driver_ratio``, ``hard_driver_ratio``; ``"driver_ratio"`` in the file): the
  share of each host block's period the driver thread may spend on inference, running it or
  waiting for it, from 0 to 1. ``ANIRA_DRIVER_RATIO_AUTO``, the default (``"auto"`` in the file, or
  no key), is resolved by the prepare: to 0 under worker execution, to 0.5 under inline execution
  (:ref:`usage-execution`), where nothing waits and the ratio is the share of a block's period the
  inferences may take, and to 0.5 under hybrid execution, where it is the driver thread's wait and
  the latency's wait share (:ref:`hybrid execution <usage-hybrid>`). ``get_driver_ratio()``
  (``anira_handler_get_driver_ratio``) answers what the prepare resolved, the contract's getter what
  was set. Above 0 a worker handler's ordinary ``process`` and ``pop_data`` wait for a requested Streamed block up
  to that share of the call's own block's period, and the latency counts on that wait
  (:ref:`usage-ratio-wait`, :doc:`../latency`); a push, and a call that requests no Streamed output,
  never waits. The ratio is each handler's own: handlers that share a driver thread add up. A
  wait is for the call's own block alone (over a range whose calls collect what they submit, also
  for the inferences in flight, :ref:`usage-wait`), from the start of the call, by the contract's
  ``driver_wait`` (below). It replaces the alpha's ``wait_ratio`` and is the 2.x
  ``blocking_ratio``.
- **Driver wait** (``driver_wait``, ``hard_driver_wait``; ``"driver_wait"`` in the file:
  ``"blocking"`` or ``"spin_backoff"``): how the driver thread waits for a result, under a driver
  ratio above 0, in a ``_wait`` twin and in the warm-up pass (:ref:`usage-driver-wait`).
  ``ANIRA_WAIT_BLOCKING``, the default natively, spins through the backoff schedule's immediate
  and paused looks at the inference's completion word and then sleeps on its semaphore, in the
  operating system's own wait on Linux, Android and Apple platforms (a completion ends it at
  once, the deadline as late as the kernel's timer allows), on Windows on a high-resolution
  timer of the semaphore's, about half a millisecond past its deadline.
  ``ANIRA_WAIT_SPIN_BACKOFF`` polls the inference's completion word: natively behind the measured
  backoff, never sleeping past the deadline (on Windows its sleeps end on the session's
  high-resolution timer); on WebAssembly, where it is the default, in a busy loop, without a sleep
  and without a CPU pause hint. ``Hard{}`` leaves it unset
  (``std::nullopt``), which keeps the platform's default; ``hard()`` reads the stored one back.
  How the inference threads wait for work is the context's (:doc:`context`).
- **Ring dtypes** (``ring_dtypes``, ``hard_ring_dtype``): the element type of the host's samples per
  Streamed tensor, by canonical name, where it differs from the model's. Nothing converts: it needs
  a processor that converts (:ref:`usage-dtypes`).
- **Latencies** (``latencies``, ``hard_latency``): the stream latency of one output, in its samples,
  *replacing* the computed figure and priming its receive ring. ``ANIRA_ERROR_CONFIG`` at prepare
  below the model's internal latency, on an input, a Static output or an unknown name; above
  ``INT32_MAX`` the setter refuses it. Every output never named keeps the computed figure.
- **Variant state** (``variant_state``, ``hard_variant_state``; ``"variant_state"`` in the file):
  what the model's state is behind a switch to another variant of the inference stage.
  ``ANIRA_VARIANT_STATE_FRESH``, the default, starts the other variant from its initial state;
  ``ANIRA_VARIANT_STATE_KEEP`` hands it the state the stream holds. A backend switch inside one
  variant keeps the state under either value, and a handler over one variant never switches
  (:ref:`usage-variant-state`). A value ``anira_variant_state`` does not name is
  ``ANIRA_ERROR_INVALID_ARGUMENT`` at the setter.
- **Host domains** (``host_domain``, both kinds): where the host end of one tensor lives, by
  canonical name, ``ANIRA_DOMAIN_HOST`` for every tensor never named. The ring, the model tensor, the
  Static store, the state buffers and every processor phase live there, and the planner joins it to
  the engine's domain with an edge (the plan report's slot row: the host domain is an input's
  ``from_domain`` and an output's ``to_domain``, the engine's the other end; no edge where the two
  coincide). An unknown name is ``ANIRA_ERROR_CONFIG``; any domain but ``ANIRA_DOMAIN_HOST`` is
  ``ANIRA_ERROR_NOT_SUPPORTED`` in this pre-release.
- **Edge cost** (``edge_cost``, both kinds; ``contract.edge_cost(...)``): the worst edge class a plan
  may take for any slot (:ref:`usage-edges`). ``std::nullopt``, the default, is no limit, an unknown
  edge included (in C ``anira_contract_set_edge_cost(c, ANIRA_EDGE_UNKNOWN)``, and
  ``anira_contract_edge_cost`` answers ``ANIRA_EDGE_UNKNOWN`` while no limit is set). Every limit
  refuses an ``ANIRA_EDGE_UNKNOWN`` edge. At prepare a plan above the limit is dropped once its model
  has loaded (an Info record names each slot, its class, its mover and why), and the report holds
  the eligible plans alone; with none left prepare throws ``ANIRA_ERROR_EDGE_UNREACHABLE``. The
  session is then made again over the remaining plans, so no model loads twice (an exclusive
  session's own executor is made, and warmed up, a second time).
- **Scheduling** (``scheduling``, both kinds; ``contract.scheduling(...)``, C
  ``anira_contract_set_scheduling`` / ``anira_contract_scheduling``; a top-level ``"scheduling"`` in
  the file: ``{"policy": "realtime", "priority": 60}``, ``{"policy": "normal", "nice": 0}`` or
  ``{"policy": "auto"}``): the handler's scheduling class and its value, the order in which the
  inference threads take the chunks of the handlers of a process. ``ANIRA_SCHEDULING_REALTIME``
  with a priority from 1 to 99, the higher first and, within one priority, the chunk due first (a
  Hard chunk is due when the driver thread will collect it, :ref:`latency-deadline`);
  ``ANIRA_SCHEDULING_NORMAL`` with a nice value from -20 to 19, an Async contract's only: a Hard
  handler is always realtime, and a Hard contract refuses it with ``ANIRA_ERROR_CONFIG`` (in C, in
  the file and through both wrappers). ``ANIRA_SCHEDULING_AUTO`` with 0, the default, resolves once,
  at prepare, from the contract alone: a Hard handler runs at REALTIME 80, so two Hard handlers may
  differ (a main effect at 80, a meter at 60). One Info record of the prepare names the pair, and
  ``get_scheduling()`` (``anira_handler_get_scheduling``) answers it once the handler is prepared,
  AUTO and 0 before, as ``get_execution()`` does. The numbers order anira's own work only; neither
  reaches the kernel, and the inference threads' OS priority is the context's thread policy
  (:doc:`context`). A priority outside 1 to 99, a nice value outside -20 to 19 or a value other
  than 0 under AUTO is ``ANIRA_ERROR_INVALID_ARGUMENT`` (``ANIRA_ERROR_JSON`` in a file), and a
  refusal leaves the pair as it was. The run list orders by them (:doc:`../architecture`): of the
  handlers whose next chunk may start now, an inference thread takes the highest priority's first,
  within one priority the chunk due first, and handlers equal in both in turn. Under overload a
  higher-priority handler goes first, and a hop-64 handler's chunks that are due first are taken
  before a hop-4096 handler's pushed earlier; a running chunk is never interrupted. The whole order,
  its differences from ``SCHED_FIFO`` and what it does under overload are on :doc:`../scheduling`.

.. _usage-async:

Async
-----

An **Async** contract is for jobs without a real-time deadline, the offline posture: a host hands
anira a whole job and collects it by its ticket. A job of a model without a Streamed tensor is one
inference: its Buffer tensors are the whole tensors of the inference (a token sequence, an image, a
clip) beside its Static ones. A job of a model with a Streamed tensor is a whole stretch of the
stream, an audio file through a streaming effect, cut into windows (:ref:`usage-async-windows`).
The C entries are ``anira/abi/ticket.h``'s; the C++ ``Ticket`` and the jobs guide follow.

.. code-block:: c

    /* prepared under an Async contract; in and out are host tensors of the slots' specs */
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    anira_status status = anira_handler_submit(handler, &in, 1, &out, 1, NULL, -1.0, NULL, &ticket);
    /* ANIRA_ERROR_CAPACITY: every ticket is open (back-pressure); close one and submit again */
    anira_ticket_status ended = anira_handler_ticket_wait(handler, ticket, ANIRA_WAIT_FOREVER);
    /* ended: DONE, LATE, CANCELLED or FAILED (anira_handler_ticket_error says why) */
    anira_handler_ticket_close(handler, ticket);

    /* a batch of jobs: reap what ended, earliest end first, until none is left */
    while (jobs_left > 0 && anira_handler_wait_ended(handler, ANIRA_WAIT_FOREVER) == ANIRA_OK) {
        anira_ticket done[64];
        uint32_t n = 64;
        anira_handler_ended(handler, done, &n);   /* ANIRA_INCOMPLETE: more than 64, n counts them */
        for (uint32_t i = 0; i < n && i < 64; ++i) {
            /* read the job's outputs, then: */
            anira_handler_ticket_close(handler, done[i]);
            --jobs_left;
        }
    }

``anira_handler_submit`` is ``ANIRA_NONBLOCKING`` and thread-safe: any thread submits, a host's
audio thread included. It checks every tensor against its slot (the role, the dtype, the rank, the
extents, a Buffer's Time extent against its legal windows, the ``pad`` job option), claims a free
ticket and queues the job on the run list; the ticket names the job until the host closes it
(``anira_handler_ticket_close``). The accessors (``_ticket_status``, ``_ticket_info``,
``_ticket_error``, ``_ticket_user_data``, ``_ticket_input_released``, ``_ticket_output_ready``,
``_ticket_output_extent``), ``anira_handler_ticket_cancel`` and ``anira_handler_job_counts`` are
nonblocking too. A ticket a host closed answers ``ANIRA_ERROR_TICKET_STALE``. A job's tensor is
bound in place where the plan binds the slot in place (its slot row ``ANIRA_EDGE_ZERO_COPY``) and the
tensor is packed host memory on the plan's alignment, and no processor's ``before_inference`` (which
sees the inputs and may write them) stages every input; any other is staged (copied into the chunk's
storage and counted in ``anira_ticket_info``), and ``anira_handler_allocate_input`` and
``_allocate_output`` hand out tensors that conform. The memory of a job is borrowed: the host keeps
it valid until the job has ended, and a pending ticket whose job borrows host memory is not closed
(cancel it, then close it once it has ended). A handler prepared under an Async contract loads its
models apart from a Hard handler of the same model (an offline job never holds an instance a Hard
latency was sized for); Async handlers of one model share their load.

anira **ends** a ticket, the host **closes** it. Ended, the job's status is final, its outputs are
written and anira no longer touches the host's memory (the host calls a tensor's ``release`` itself
from then on; anira never calls it); closed, the ticket's slot is free for the next submit. The host
learns of an end by looking, by waiting, or by an optional wake:

- **Look:** ``anira_handler_ticket_status`` for one job; ``anira_handler_ended(handler, out,
  &count)`` for the open tickets whose jobs have ended, earliest end first, with the count protocol of
  the other list getters (``out`` NULL asks for the count; a short ``out`` answers
  ``ANIRA_INCOMPLETE`` with the count). A ticket stays listed until it is closed, so any thread may
  call it and two threads calling it see the same tickets; a reap loop progresses by closing what it
  read. Nonblocking, callback-safe.
- **Wait:** ``anira_handler_ticket_wait(handler, ticket, timeout_ms)`` for one job, answering its
  status (``ANIRA_TICKET_PENDING`` at the timeout); ``anira_handler_wait_ended(handler,
  timeout_ms)`` for any, level-triggered: it returns ``ANIRA_OK`` at once while an ended ticket is
  open and otherwise waits for an end (``ANIRA_TIMEOUT`` at the timeout), so no end is lost to a
  waiter that looked late; an ``ANIRA_OK`` may still find the list empty (another thread closed
  first), and the loop waits again. The timeout is the ``_wait`` twins' (0 or more milliseconds,
  ``ANIRA_WAIT_FOREVER``); a reaper that must stop while nothing is pending waits with a finite
  timeout and looks at its own stop between two waits. Natively a wait spins briefly, then sleeps
  on a semaphore of its own, which every end of the handler's jobs posts while it sleeps (up to 64
  threads sleep on one handler at once, more poll); on WebAssembly it polls, and a page's main
  thread must not wait. Refused from inside a chunk of the handler (an on_end wake, an engine's
  call, a processor's hook); never from another callback of anira, from a thread that pumps
  ``anira_inference_thread_execute``, or beside a prepare or a destroy of the handler.
- **Wake** (natively): ``anira_job_options_set_on_end(options, fn, user_data)`` calls ``fn(handler,
  ticket, status, user_data)`` once per job, behind its end, on the inference thread that ended it,
  one of the group that runs the handler's class (a job cancelled before it started, and one whose
  extension nothing consumes, end there too, never inside the submit). It is real-time code
  (``ANIRA_NONBLOCKING``; the callback-safe entries alone, ``anira_handler_ended`` and
  ``anira_handler_ticket_close`` among them); a control entry of the handler from inside it is
  refused (``ANIRA_ERROR_INVALID_STATE``; ``anira_handler_destroy`` does nothing), and so are the
  waits. What it is for is to wake someone: a CLAP plugin's ``host->request_callback()``, whose
  main-thread callback then calls ``anira_handler_ended`` and closes. A wake may still run when a
  look or a wait already saw its job's end: ``fn`` and what ``user_data`` points to stay valid until
  the handler's next prepare or its destroy returns. A job a prepare or a destroy cancels with no
  window of it in flight gets no wake (below). On WebAssembly ``set_on_end`` answers
  ``ANIRA_ERROR_NOT_SUPPORTED``.

A prepare or a destroy of the handler ends its jobs with no window in flight (queued, or a
Streamed job between two of its windows) ``ANIRA_TICKET_CANCELLED`` (with
``ANIRA_ERROR_INVALID_STATE``) without their wake, waits for the ones with a window in flight to end
(``CANCELLED`` too, their wakes on their inference threads before the call returns), and drops the
ticket table: the tickets do not outlive the session, and every one answers
``ANIRA_ERROR_TICKET_STALE`` after it. A host reaps what it wants before it prepares the handler
again, and one that waits for a wake per job it submitted stops waiting, once the call returns,
for the jobs it has seen no wake of.

An extension on a job's options that nothing consumes (``anira_job_options_set_ext``) fails the job,
never the submit: ``anira_handler_submit`` answers ``ANIRA_OK`` with the ticket, and the job ends
``ANIRA_TICKET_FAILED`` at its start, without an inference, on the inference thread that would have
run it (``anira_handler_ticket_error``: ``ANIRA_ERROR_EXTENSION_UNCONSUMED``), its wake there too;
until then the ticket is pending.

A stateful model's jobs run one at a time in submit order, and the job option
``anira_job_options_set_stream`` says where each one's declared state starts:
``ANIRA_JOB_STREAM_NEW``, the default, from zeros (the engine's own state and the processor's
``reset`` start over too); ``ANIRA_JOB_STREAM_CONTINUE`` with the state the handler's stream's
previous job left, the stream being the jobs from the latest ``NEW`` one on, in the order they
start. The choice is taken when a job starts, so a job cancelled before it ran, or one that failed
before its inference, leaves the stream as it was; the first job of a prepare continues nothing.
Without declared state the option changes nothing. A ``CONTINUE`` job of a model whose Streamed
anchor is an input carries the Streamed history too, so its windows span jobs
(:ref:`usage-async-continued`).

.. _usage-async-windows:

Streamed jobs: windows
~~~~~~~~~~~~~~~~~~~~~~

A job of a model with a Streamed tensor is a complete stretch of its stream: zero history before
its first element, zeros past its last. Every Streamed input is the stretch (never empty), every
Streamed output its destination or the empty tensor, each the anchor's extent by its time ratio,
rounded up (an analyser's output of one element per hop holds one per hop the job starts, the last
over the stream's tail and the zeros past it); a generator's anchor is its Streamed output, whose
destination sets the job's extent, and an analyser's Static output holds its last window's value. A
Buffer tensor beside a Streamed anchor is anira's, as a Static one: fed whole to every window, an
output taken from the last. anira cuts the stretch into windows:

- Every window but the last advances the anchor by the **largest legal hop** whose window (the hop
  plus the anchor's overlap) fits the effective maximum: the spec's window on its quantum's grid,
  capped by the contract's ``window_max``. The last window takes the next legal hop at or above what
  is left, the stream's zeros behind it. A fixed window cuts every job at its hop.
- A job whose stream fits one such window runs **in one shot**, at the next legal hop at or above
  it. The job option ``pad`` decides on the job's extent: one that is no legal hop is refused under
  ``ANIRA_PAD_REJECT`` (the default) and padded with zeros under ``ANIRA_PAD_ZEROS``. The tail
  flush's zeros never make a job of a legal extent illegal.
- **Head trim** (``anira_job_options_set_head_trim``): a Streamed output's destination holds its
  stream from the trim on; -1 drops the output's own latency (its spec's), so the output is aligned
  with the input. **Tail flush** (``anira_job_options_set_tail_flush``, on by default for a
  ``NEW`` job) runs the stream past the job's end until every trimmed destination is complete;
  without it a trimmed
  destination's tail is zeros, and a trim past the job's stream is refused. No trim and no flush
  give the raw stream, which a Hard handler of the same model delivers after its buffering latency.
- The windows of a job run in order: up to ``parallel`` at once for a stateless model, one at a time
  for a stateful one. ``anira_ticket_info`` counts them (``chunks``), those that ran
  (``chunks_done``) and the done prefix (``chunks_in_order``: the destination is final up to it). A
  cancel stops a job at its next window; the windows before it are written.

Each window is a **view** of the job's memory: in place where the plan binds the slot in place, the
tensor is packed, the window lies inside the job (an output's hop inside its destination, past the
trim, without an output overlap) and starts on the plan's boundary, and the window is one run of the
memory (``[1, T]``, an interleaved ``[T, C]``); otherwise staged, and counted per window. The first
window of an input with an overlap is staged (its history is zeros), and so is every window of a
planar or a channel-major ``[C, T]`` tensor. Under an unbounded ``window_max`` every job is one window
bound in place (pass-through: no overlap, no latency, no flush, no padding, no trim), and under the
edge cost ``ANIRA_EDGE_ZERO_COPY`` a job with a window that would be staged is refused at submit (and
a model whose every job would stage one at prepare: an input with an overlap). A processor's
``pre_process`` and ``post_process`` run under an Async contract too, on the inference thread, and
read the views (:ref:`usage-processing-async`).

.. code-block:: cpp

    anira::Async async{
        .deadline = std::chrono::milliseconds{40},   // per job, from its submit; none by default
        .on_late = ANIRA_LATE_DROP,                  // cancel a job past its deadline
        .parallel = 2,                               // at most two inferences at once
    };
    anira::ContractHandle contract(async);
    anira::Async back = contract.async();            // every field read back, to mint again

- **Deadline** (``deadline``; C ``anira_contract_async_set_deadline`` /
  ``anira_contract_async_deadline``, milliseconds, a negative value for none; ``"deadline_ms"``):
  the time a job has from its submit. ``std::nullopt``, the default, is none. A deadline above
  9223372036854 ms (about 292 years: the range of a signed 64-bit count of nanoseconds, which the
  read-back holds it in), a NaN or an infinite one is ``ANIRA_ERROR_INVALID_ARGUMENT``
  (``ANIRA_ERROR_JSON`` in a contract file).
- **Late policy** (``on_late``; ``"on_late"``: ``"finish"`` or ``"drop"``): ``ANIRA_LATE_FINISH``,
  the default, runs a job past its deadline to its end and ends it ``ANIRA_TICKET_LATE``;
  ``ANIRA_LATE_DROP`` cancels it at its next chunk boundary, or at admission when the plan's
  measured time says it cannot end in time (``ANIRA_TICKET_CANCELLED`` with
  ``ANIRA_ERROR_DEADLINE``).
- **Parallel** (``parallel``; ``"parallel"``): the most inferences of the handler that run at once.
  0, the default, is auto: the instance count of the load the handler runs on, so a stateless job's
  chunks fill every instance; a stateful handler runs one at a time. A value below auto leaves
  threads to everything else, an offline render beside a stream. On the threads that serve
  ``REALTIME`` work the Hard reserve bounds every Async handler's inferences together as well
  (:ref:`scheduling-reserve`).
- **Max tickets** (``max_tickets``; ``"max_tickets"``): the most tickets the handler holds open,
  from a job's submit to its ticket's close; a submit beyond it is ``ANIRA_ERROR_CAPACITY``. 0, the
  default, is auto: ``parallel + 1`` under a deadline, 64 without.
- **Window max** (``window_max``; C ``anira_contract_async_set_window_max`` /
  ``anira_contract_async_window_max``; ``"window_max"``): the host's limit on one inference of a
  job, what it can hold in memory, in Time-axis elements of the model's anchor tensor
  (:ref:`usage-instances`), from 1 to 2^53 - 1 (9007199254740991, which every read-back holds
  exactly, TypeScript's included). ``std::nullopt``, the default, is no limit (the C value
  ``ANIRA_UNBOUNDED``, ``"unbounded"`` in a file). A maximum only: the smallest window is the
  model's ``window_min``. Three limits meet in one inference: the model's in the tensor's window
  (:ref:`usage-windows`), the engine's, and the host's here; the effective window of one inference
  is the job's extent clamped to ``[window_min, min(the spec's window_max, this)]`` on the window
  quantum's grid. A Streamed job longer than that is cut into windows of at most that size (a
  10-minute file through a model with a 1 s cap runs as windows of at most 1 s); a Buffer job above
  it is refused. A limit of 0 or below, or above the bound, is ``ANIRA_ERROR_INVALID_ARGUMENT``
  (``ANIRA_ERROR_JSON`` in a contract file).
- **Edge cost** (``edge_cost``), as above.

``parallel``, ``max_tickets`` and the late policy are one C call,
``anira_contract_async_set_policy(contract, on_late, parallel, max_tickets)``, read back by
``anira_contract_async_policy(contract, &on_late, &parallel, &max_tickets)``; an auto value reads
0, as stored, and the prepare resolves it. ``contract.async()`` reads an Async handle back into
the aggregate, a loaded contract file's alike (the deadline rounded to the nanosecond, a negative
one and an unbounded ``window_max`` as ``std::nullopt``), and minting it gives an equal contract; a
Hard handle throws ``ANIRA_ERROR_WRONG_CONTRACT``, as the Async getters answer on a Hard contract.
On the web ``ContractHandle.async(anira, {deadlineMs, onLate, parallel, maxTickets, windowMax,
edgeCost})`` builds one (``asyncWindowMax`` patches the limit, ``undefined`` restoring none) and
``contract.async()`` reads it back into those options.

.. _usage-async-continued:

Continued streams
~~~~~~~~~~~~~~~~~

A ``CONTINUE`` job of a model whose Streamed anchor is an input continues the handler's stream
instead of being a stretch of its own: the stream's Streamed history (the overlap, and the elements
no window has used yet) carries across the boundary, so windows span jobs. An analyser on a host's
audio thread submits each callback's block so, and reads its results as the windows complete.

- **The copy at submit.** Each Streamed input slot has a ring, allocated at prepare from the
  effective maximum window, the overlap and ``parallel`` (``2 * parallel + 2`` of the anchor's
  largest hops). A continued job's Streamed inputs are copied into it at ``submit``, nonblocking
  and real-time safe: the host may reuse its buffer when ``submit`` returns
  (``anira_handler_ticket_input_released`` answers at once). A job's other inputs are borrowed as
  a ``NEW`` job's are, and a ``NEW`` job never touches the ring: it binds in place.
- **The windows.** The stream accumulates until the anchor's smallest legal hop, then runs windows
  of the largest legal hop while it holds one and one of the largest legal hop the rest holds,
  retaining the overlap; the rest is carried to the next job. A job may complete no window: it
  ends ``ANIRA_TICKET_DONE`` with no chunk (``anira_ticket_info.chunks`` 0) and an output extent
  of 0.
- **The ends.** The head trim applies at the stream's first job alone. A continued job flushes
  the tail only where its options ask (``anira_job_options_set_tail_flush``; unset, it does not):
  the stream's last job, possibly an empty one (its Streamed inputs empty), runs the rest and the
  flush as a ``NEW`` job runs its stretch, and ends the stream. A ``NEW`` job ends it too (it ran
  its stretch to its end): the next continued job starts a stream with zero history, while its
  declared state carries on from the job before it. Continued jobs of any sizes, the last
  flushing, make exactly what one ``NEW`` job over their concatenation makes.
- **The outputs.** A continued job's Streamed destination is a capacity: the outputs of the
  windows it completes go to its front, ``anira_handler_ticket_output_extent`` reads how many
  (at most the job's extent plus a hop, and the flush). A job whose windows would write more than
  a destination holds ends ``ANIRA_TICKET_FAILED`` with ``ANIRA_ERROR_CAPACITY`` (the needed
  extent in its error), nothing written; the stream goes on behind it.
- **Refused at submit,** no ticket: ``ANIRA_ERROR_CAPACITY`` while the ring holds what the jobs
  ahead still read (back-pressure: submit again once a job ended); ``ANIRA_ERROR_CONFIG`` under an
  unbounded effective window (there is no ring), under the edge cost ``ANIRA_EDGE_ZERO_COPY``, for
  a job longer than ``2 * parallel + 1`` of the anchor's largest hops, and for an extent off a
  Streamed input's time ratio; ``ANIRA_ERROR_CONCURRENT_CALL`` for a continued submit while
  another of the handler's runs (a stream is fed from one thread at a time).

In this pre-release ``anira_ticket_info.sequence`` and ``discontinuity`` stay 0, and a cancelled
or failed continued job leaves the stream as it is: its elements stay its successors' history.
