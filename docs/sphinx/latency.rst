Latency
=======

anira computes the latency of every session in closed form, together with the number of inference slots the session allocates and the sizes of its ring buffers. The calculation lives in ``anira::LatencyCalculator``; ``anira::HardStream``, the Hard stream's part of a session (``anira::SessionElement``), applies its result in ``prepare()`` (private classes of the scheduler, ``src/scheduler/``).

The model behind the formulas is the scheduler's actual worst case:

* every inference takes exactly the Hard contract's budget (where the calls vary in length, its window's estimate, :ref:`latency-window-time`),
* an inference thread that waits idle starts the job it is handed up to its worst pickup late (the session's pickup margin, :ref:`usage-pickup-margin`), and one that is busy starts its next job as soon as it is done,
* at most :math:`n` inferences run at once (the session's instances), in submission order,
* an inference is submitted by the host callback that completes its hop of input,
* results are collected once per callback, after a wait of up to ``driver_ratio`` block periods: under a ratio above 0 the ordinary ``process`` and ``pop_data`` wait that long for their block (:ref:`usage-ratio-wait`), and over a range whose calls collect what they submit for their own inferences too (:ref:`latency-sequences`), at 0 they collect what has completed,
* the host pushes and pops a sample only once a whole one has accumulated in its block, so that a block may be a fractional number of samples on a stream (see the note below),
* over a block range, the host calls the blocks of one device period back to back, in any order (a burst host, :ref:`latency-sequences`).

Quantities
----------

For a session with reference stream size :math:`R` (the hop of the model's anchor, :ref:`usage-flexible-windows`), host block :math:`B` (the contract's ``host_block_max``) and host rate :math:`f_s` (the contract's ``host_rate``), both stated in samples of the reference stream, the calculator derives:

.. list-table::
   :header-rows: 1
   :widths: 15 25 60

   * - Symbol
     - Value
     - Meaning
   * - :math:`\rho = p / q`
     - :math:`B / R`
     - the host block measured in hops, as a reduced fraction
   * - :math:`\kappa`
     - :math:`T f_s / (1000 R)`
     - the inference time :math:`T` (ms: the contract's explicit budget, or under a measured budget the slowest plan's warm-up figure; where the calls vary in length each window's, below) measured in hop periods
   * - :math:`\tau`
     - :math:`\kappa / \rho`
     - the inference time measured in host blocks
   * - :math:`\tau_\mu`
     - :math:`\kappa_\mu / \rho`, with :math:`\kappa_\mu = \mu f_s / (1000 R)`
     - the pickup margin :math:`\mu` (ms: an idle inference thread's worst pickup under the idle
       wait of the group that runs the work, :ref:`usage-pickup-margin`; 0 for an inline session)
       measured in host blocks
   * - :math:`\beta`
     - ``driver_ratio``, as the prepare resolved it
     - the fraction of a host block the ordinary entries wait for results (0 unless the contract sets it); the latency counts on that wait
   * - :math:`n`
     - the session's instances
     - the parallelism of the session: ``max_instances``, by default the thread count of the group
       that runs the work, and 1 for an exclusive (stateful) session
   * - :math:`G`
     - the grid's units per hop
     - the least common denominator of a range's blocks in hops (``host_block_min`` below ``host_block_max``): its two ends and the multiples of its quantum between them, :ref:`usage-fractional-blocks`
   * - :math:`d_m`
     - :math:`\max(0, \lceil (m+1)\tau + \tau_\mu - \beta \rceil)`
     - callbacks after submission at which the :math:`(m+1)`-th batch of :math:`n` inferences submitted together is collected

Buffer adaptation
-----------------

Repackaging a stream from host blocks of :math:`b` samples into model blocks of :math:`P` samples requires a delay. Rath and Geier [RG26]_ prove that the minimum delay for constant block sizes is

.. math::

   \Delta = P - \gcd(b, P).

In hop units the adaptation is :math:`1 - 1/q` for every stream at once, because :math:`\gcd(\rho P, P) = P / q` whenever the block :math:`\rho P` is a whole number of samples. If the host block may vary in size (``host_block_min`` below ``host_block_max``) or is a fractional number of samples on a stream, the worst case is :math:`P - 1` samples [RG26]_, section 5.

Inference-caused latency
------------------------

The receive ring of an output never runs dry if and only if its zero priming :math:`L` (in hops) covers, at every callback :math:`k`, the samples the host has popped minus the results that have been collected:

.. math::

   L \;\ge\; (k+1)\rho - C(k) \quad \text{for all } k,

where :math:`C(k)` is the number of inferences collected by callback :math:`k`. Inference :math:`j` is submitted at callback :math:`a_j = \lceil (j+1)/\rho \rceil - 1` (the last host block overlapping model block :math:`j`, the observation at the heart of [RG26]_), and with :math:`n` processors in submission order it finishes at :math:`F_j = \max(a_j + \tau_\mu, F_{j-n}) + \tau`: the pickup delays the start of a job that finds its processor idle, never that of a job queued behind the processor's last. By induction :math:`F_j` is the schedule without the pickup shifted by :math:`\tau_\mu`, so the pickup is counted once per call, not once per batch, and it costs no throughput. Unrolling the recursion gives

.. math::

   C(k) = \min_{m \ge 0} \left[ \lfloor \rho\,(k + 1 - d_m) \rfloor + m n \right],

and since :math:`(k+1)\rho - \lfloor \rho (k+1-d_m) \rfloor = \rho\, d_m + \mathrm{frac}(\rho (k + 1 - d_m))`, whose largest value over :math:`k` is :math:`\rho\, d_m + (q-1)/q`, the latency in hops is

.. math::

   \Lambda \;=\; \frac{q - 1}{q} \;+\; \max_{m \ge 0} \left[ \rho\, d_m - m n \right].

The first term is the buffer adaptation, the second the inference queue. The maximum exists if and only if :math:`\kappa < n`: every hop of audio brings :math:`\kappa` hop periods of inference work for :math:`n` processors, and beyond that the queue grows without bound (``LatencyCalculator::is_feasible`` is false, the handler's prepare logs a Warning that the inference threads cannot keep up, and the values describe one host block processed by idle inference threads). :math:`\kappa` is also the **real-time factor** a plan row reports (``anira_plan_info.rt_factor``, :ref:`usage-plan-report`), from the plan's own inference time, and :math:`\kappa / n` its load: below 0.75 comfortable, below 1 marginal, at 1 or more not real-time (the infeasible case here). Only batches with :math:`m < \rho / (n - \kappa)` can contribute, so the search is finite; in the common case :math:`\rho \lceil \tau \rceil \le n` the maximum is the first term, :math:`\rho \lceil \tau + \tau_\mu - \beta \rceil`. The pickup moves neither the feasibility nor the real-time factor and the load's verdict. It moves the latency only where :math:`T` lies within :math:`\mu` below an edge of some :math:`d_m`, and there by at most :math:`\lceil \tau_\mu \rceil` host blocks: one wherever the margin is no longer than a host block's period (blocks of 5 samples or more at 48 kHz, where the margin is 0.1 ms, 4.8 samples, under either wait strategy; of 24 or more under ``ANIRA_WAIT_SPIN_BACKOFF`` on Windows, 0.5 ms, 24 samples), more for shorter blocks.

The latency of output tensor :math:`i` in its own samples is :math:`P_i \Lambda`. It is the same number of hops for every output, and it is rounded down because the host pops whole samples only (``LatencyCalculator::get_output_latencies`` returns the unrounded value).

**Inline execution** (``ANIRA_EXECUTION_INLINE``, :ref:`usage-execution`) runs a call's inferences inside the call, before it collects, so every batch is collected by the callback that submitted it: :math:`d_m = 0`, and the latency is the buffer adaptation alone, :math:`\Lambda = (q-1)/q` hops for a fixed block (0 for a block of whole hops) and :math:`(G-1)/G` for a block range. The session is sized at an inference time of 0 and no pickup (no inference thread picks anything up), the calculator's instant case: :math:`S = \lceil \rho \rceil`. For one stream of hop :math:`P` under a block range the priming is :math:`\lfloor P (G-1)/G \rfloor` samples (:math:`P - 1` where the grid counts every sample of the stream, :math:`G = P`; 32 for a hop of 64 under a range of 32 to 64 on the quantum 64, :math:`G = 2`). Every block is a multiple of :math:`1/G` hops, so after any sequence of calls the host's position is :math:`x` hops with a fractional part of at most :math:`(G-1)/G`, :math:`\lfloor x \rfloor` hops went through the model within those calls, and the samples moved, :math:`\lfloor P x \rfloor`, exceed :math:`P \lfloor x \rfloor` by at most :math:`\lfloor P (G-1)/G \rfloor`: an inline handler never misses, whatever the block sequence.

**Hybrid execution** (``ANIRA_EXECUTION_HYBRID``, :ref:`its contract option <usage-hybrid>`) is this model with the driver thread as one more processor and its wait as :math:`\beta`: :math:`n = k = 1 + \min(\text{shared slots}, \text{inference threads})` (the plan row's ``rt_parallel``) and :math:`\beta` the resolved ``driver_ratio`` (0.5 when left to the execution). The driver thread and :math:`k - 1` inference threads run a call's chunks side by side, batch :math:`m` of a call (its chunks :math:`mk` to :math:`mk + k - 1`) is done at most :math:`(m+1)\tau + \tau_\mu` host blocks after the call (the pickup once, below), and it is collected :math:`d_m = \max(0, \lceil (m+1)\tau + \tau_\mu - \beta \rceil)` calls later, each batch's delay from its own call's block. Where every :math:`d_m` is 0 (a call's batch fits :math:`\beta` of the call) the latency is inline's; otherwise it is larger by :math:`\rho\, d_m` hops, the whole calls the batch needs, so a slow model costs latency, not misses. Example over hop 512 at 48 kHz, a block of 2048 and :math:`k = 4`: a 5 ms inference (:math:`\tau = 0.12`) gives inline's latency, 0 samples; a 30 ms one (:math:`\tau = 0.70`) one host block, 2048 samples. At run time nothing computes :math:`d_m`: a call whose block is not deliverable (over a range whose calls collect what they submit, :ref:`latency-sequences`, also one whose block is, while a chunk is in flight) waits for the oldest chunk in flight until its start plus :math:`\beta` times its own block's period, which follows any block sequence, and a chunk the block needs not done by then is a miss (only contention makes one). The inference time :math:`T` behind :math:`\tau` is the plan's figure, and the pickup :math:`\tau_\mu` is counted once per call, as under worker execution: an inference thread picks up a call's first chunk from idle and every later one behind its last. The driver thread's share of a block :math:`b` of :math:`c` hops (where the calls vary in length, :math:`c` windows, at most :math:`r` of the block: below) is :math:`(\lceil c/k \rceil \kappa + \kappa_\mu) R / b`, the share of the call's period from its start to its last batch's end; the largest share over the contract's blocks gives the largest :math:`d_m` (its batch delay, :math:`\max(0, \lceil \text{share} - \beta \rceil)`) and the verdict's second half (:ref:`hybrid execution <usage-hybrid>`). The session's slots :math:`S` (below) are the worker's at :math:`n = k`.

.. note::
    The Hard contract's host blocks may be fractional (``host_block_min`` and ``host_block_max`` are doubles, e.g. ``contract.hard_host_blocks(samples_per_block / 2048.0, samples_per_block / 2048.0, sample_rate / 2048.0)`` for a model whose anchor stream runs at one sample per 2048 host samples; the rate is in anchor samples per second as well). The host and that stream then exchange samples at a non-integer ratio, and anira assumes the worst case: after its :math:`k`-th call the host has moved (pushed, or popped) :math:`\lfloor k b \rfloor` samples of every stream whose block is :math:`b`, so one call carries :math:`\lfloor b \rfloor` or :math:`\lceil b \rceil` of them. For example, with a block of 0.25 samples of a control-rate stream, the handler receives one sample every four host calls, and the latency is calculated as if the sample is delivered during the fourth call. If your system always sends the sample at the first call, a lower latency is possible; declare it with ``anira_contract_hard_set_latency`` (the ``latencies`` of ``anira::Hard``). :math:`B` is the contract's ``host_block_max``, and :math:`\rho` the rational ``LatencyCalculator::rationalize`` recovers from it (a relative tolerance of :math:`10^{-6}` and a denominator of at most :math:`2^{20}`: 1/3 and 1/4 exactly). :math:`\lceil b \rceil` is also the most one call may carry: a Hard entry handed more on a stream, pushed or popped, is refused with ``ANIRA_ERROR_INVALID_ARGUMENT`` before anything moves, and a pop within it that the stream cannot cover is a miss (``ANIRA_MISSED``).

Inference slots
---------------

The same recursion bounds the number of inferences that are submitted but not yet collected right after the submissions of a callback, which is the number of thread-safe structures a session allocates:

.. math::

   S \;=\; \max_{m \ge 0} \left[ \lceil (d_m + 1)\rho \rceil - m n \right].

With a driver ratio that covers the inference time this is 1: the ordinary entry waits for the result in the callback that submitted it.

:math:`S` collects an inference at the end of the wait of the callback whose deadline its end meets. A callback returns once its block is deliverable, though, and one that needs nothing returns at once (a fractional block that brings no output sample), so an inference can outlast the callback that would have collected it. The inferences held right after a callback submitted its own lie after the last one the callback before needed: within the latency :math:`D` and one output sample :math:`1/P` of that callback's position, and the block of :math:`\rho` hops this one brought, each a hop. So the slots of a fixed contract of one window per hop are at least :math:`\lceil \rho + D + 1/P \rceil - 1` (the most over the Streamed outputs, since a call may pop one of them alone; :math:`D` in hops). That equals :math:`S` for one Streamed output with at least as many samples per hop as the block's denominator :math:`q` (every whole block), and is :math:`S + 1` at some fractional blocks, more where synchronizing several outputs raises their latencies: at half a sample per block, a one-sample inference, two at a time and a driver ratio of 1, the call between two windows needs nothing, and two windows are in flight where :math:`S` is 1 (#330). A fixed contract's flexible windows keep :math:`S`, which at some fractional blocks can be one short: the windows there are not one hop each, and counting them as hops would overstate the slots many times.

The session allocates twice this many structures. :cpp:func:`anira::InferenceHandler::reset` is wait-free: it does not wait for in-flight inferences but marks them stale, and each keeps its structure until its worker publishes completion. Meanwhile the fresh schedule needs :math:`S` structures of its own, so one pool drains while the other serves and a reset never drops a hop.

When the inference does not keep up
-----------------------------------

The latency holds while the inferences take at most the budget the contract states. When one runs far over it (a stalled machine, a model slower than declared), two things happen, and neither moves the stream:

- A block whose inference has not been collected when the host pops it is a **miss**: the entry returns ``ANIRA_MISSED`` with a count of ``0`` and the miss policy fills the block (:ref:`usage-miss-policy`). The late result is discarded when it arrives, and so is every other late sample: a delivered block is the stream at its latency, never late.
- A hop that finds every inference slot busy is **dropped**: it gets no inference and costs exactly one hop of the miss policy's fill at its own stream position, behind the inferences submitted before it; every other hop of the call is dropped the same way, so the input stays on its hop grid. ``rt_error`` reports ``ANIRA_ERROR_CAPACITY``.

Every hop of input therefore yields exactly one hop of output, in order: the model's result, or a fill. Once the late inferences are collected, the output is the model's at exactly the reported latency again.

An inference no call can deliver any more is **passed over**: when a block is missed, the inferences in flight whose every output sample the catch-up will discard (they stand for the missed blocks), and which no inference thread has started yet, complete as zeros without running. The host's output and statuses do not change: the miss was already reported, and those samples are never delivered, run or not; the engine just runs fewer inferences, and the site "inference passed over (its block already missed)" logs one Warning per prepare (:doc:`logging`). The inference threads then spend their time on inferences that can still be delivered, so a session that falls behind recovers sooner, and under a sustained overload sessions of one priority keep some blocks on time instead of all of them missing (the run list takes the inference due first, :doc:`architecture`; without the pass-over, the oldest inferences run first, each finishes too late, and every block of every session misses). The pass-over applies to a stateless model whose outputs all stream, under worker execution, without a processor that fills ``before_inference``, ``after_inference`` or ``post_process``. A stateful model runs every inference, in order, since its state carries from one to the next: under a sustained overload such a session can miss every block. A Static output reaches the host from every inference collected, late or not, and such a processor may carry what it saw of one inference into the next (an overlap buffer, a filter's history), so these sessions run every inference too. The site "inference passed over" logs one Warning per prepare (:doc:`logging`).

Adaptive buffer handling
------------------------

For hosts that may use smaller blocks than the contract's maximum (``host_block_min`` below ``host_block_max``), the host block may be any block of the range's grid: its two ends and every multiple of its quantum :math:`s` between them (anchor elements, :ref:`usage-fractional-blocks`), the declared ``host_block_quantum`` or, without one, one anchor element, or ``host_block_min`` where that is smaller. One grid serves every figure of the contract: the latency and the slots here, the inline load and its verdict, hybrid's share and delay and ``auto``'s time rule count exactly its blocks, and every figure counts them from ``host_block_min``. With :math:`G` the least common denominator of the blocks in hops, the blocks are :math:`j/G` hops: the smallest :math:`M`, the multiples :math:`j = kS` strictly between, and the largest :math:`X`, each a block of :math:`\rho' = j / G` hops with :math:`\tau' = \kappa / \rho'`. The calculator takes the worst case over the grid: the flexible-host adaptation :math:`(G-1)/G`, since sums of the blocks reach every position :math:`1/G` apart within a hop, plus the maximum over the blocks of the inference term and of the slot count. Both are increasing in :math:`j` on every interval of the multiples where :math:`\lceil (m+1)\tau' + \tau'_\mu - \beta \rceil` is a constant :math:`c` (:math:`\tau'_\mu = \kappa_\mu / \rho'`), so the maximum is attained at the last multiple of each interval, below :math:`((m+1)\kappa + \kappa_\mu) G / (c - 1 + \beta)`, and the remaining intervals are bounded by :math:`((m+1)\kappa + \kappa_\mu)\, c / (c - 1 + \beta)`. Only these breakpoints and the two ends are evaluated.

Note that a smaller host block can require *more* latency and more slots than the maximum block: a block slightly shorter than one inference time means that results arrive two callbacks after their submission instead of one.

A range of whole samples without a quantum counts every whole anchor sample from ``host_block_min`` (:math:`S = 1`, :math:`G = R`). A control-rate anchor at 1/2048 of the audio rate under audio blocks of 1 to 512 samples is the range 1/2048 to 512/2048, whose quantum is 1/2048 with or without a declaration: :math:`G = 2048 R`, every audio block of the range counted. A stream faster than the anchor adds no blocks: the grid is the anchor's, so a model anchored on a control-rate stream beside an audio one declares the audio sample as its quantum where its host's blocks are finer than its smallest block. The guarantee is the same either way: every block of the range held from call to call here, and every sequence of the blocks below (:ref:`latency-sequences`), where a range's figure may be larger.

Calls that vary in length
-------------------------

Every Hard session runs per-call windows (:ref:`usage-flexible-windows`), and its rule in plain words is: one latency per session, the worst call's, made of what may wait for the next call (fewer than the smallest legal anchor hop) and, under worker and hybrid execution, the calls an inference may take. No latency is added where neither happens: inline execution, and every host block a legal window. A fixed window is the case of one legal window and the closed forms above.

Where the model declares a flexible window, each call runs the largest legal windows its elements allow (:ref:`usage-flexible-windows`): fewer than the smallest legal anchor hop :math:`R` (the reference stream size above) wait for the next call, and a call forms windows of several lengths, so the closed forms' one inference per hop no longer counts them. The calculator counts windows instead, per block :math:`j/G` of the contract's grid as a constant block. A call forms at most :math:`r` windows (several of the largest a call holds, one between and, where the legal hops step by more than :math:`R`, the smallest ones their remainder still holds), and :math:`w` calls at most :math:`\min(w r, \lceil w j / G \rceil)`, since each window is at least :math:`R`; so the :math:`x` windows from one to another span at least :math:`g(x) = \max(\lceil x/r \rceil, \lfloor (x-1) G / j \rfloor + 1) - 1` calls. With every window's time :math:`\tau` the largest the session's estimate gives a window the band's calls can hold (:ref:`usage-flexible-windows`: the line or the curve through the window lengths the warm-up measured, under a measured budget one estimate at or above every plan's at each window, so that any plan may run any call; an explicit budget's figure for every window), a window is done at most :math:`\delta = \max_m [(m+1)\tau + \tau_\mu - g(mn + 1)]` blocks after its call, collected :math:`D = \max(0, \lceil \delta - \beta \rceil)` calls later, and the latency is

.. math::

   \Lambda = \frac{U - 1}{U} + \frac{D j}{G}

hops at the worst block, :math:`U = \operatorname{lcm}(G, R)` the units of a hop that count whole elements: what may wait, fewer than :math:`R` elements, and the :math:`D` blocks the host pops meanwhile. **Where nothing waits** the first term is 0: where every block of the grid brings whole elements and the windows its call forms of them, from nothing waiting, consume them exactly (each block a legal window, or a whole number of them; every block of the grid is checked, up to :math:`2^{20}` of them, beyond which the term stays), no call of any sequence of the blocks leaves an element waiting, by induction over the calls, and each window is formed by the call that brings its first element: :math:`\Lambda = D j / G`, and an inline session (:math:`D = 0`) has no latency at all. A smallest anchor hop of 1 is this case under any whole-element blocks; windows of 64 to 4096 are under blocks of 64 to 512 on the quantum 64, and not under blocks from 1, where a block of 37 waits for the next call and the latency holds 63 samples. The slots are :math:`\min((D+1) r, \lceil (D+1) j/G \rceil)`, the send rings one block and :math:`R - 1` elements, and the search over :math:`m` is finite while :math:`\tau \min(r, j/G) < n`. The bound covers constant blocks, and the next section every sequence of them; it is an upper bound, checked against an exact event simulation of the windows. Units past :math:`2^{48}` per hop are ``ANIRA_ERROR_CONFIG`` at prepare.

.. _latency-window-time:

Each window's inference time
----------------------------

Where the calls vary in length, :math:`T` is no longer one figure. An inference of the anchor's window :math:`L` takes :math:`T_{est}(L)`, estimated from the three window lengths the warm-up measured: the smallest legal window :math:`L_l`, the legal window nearest the middle :math:`L_m` and the largest a call runs :math:`L_h` (:ref:`usage-flexible-windows`):

.. math::

   T_{est}(L) = \max\bigl(\text{line}(L), \text{parabola}(L)\bigr), \qquad L_l \le L \le L_h,

the line through the two ends, exact where an inference costs an overhead plus a time per element, and the parabola through the three points, which counts only where the middle point lies above the line by more than the warm-up's stability tolerance: it is concave then, and on or above the line between the ends. Nothing is extrapolated outside the measured range. Every figure reads it: the queue's :math:`\kappa` per band of blocks (the largest the estimate gives a window the band's calls hold, above), the inline load as the sum of a call's windows' estimates, hybrid's share per window, and the real-time factor ``rt_factor`` as the worst window's time per hop period, usually the smallest window's, where an inference's overhead weighs most. Under a measured budget with several plans the session is sized for an estimate at or above every plan's at each window (the line through the larger figure at each end, with the larger bow), so that any plan may run any call. An explicit budget is one figure for every window.

**Its limit.** Three points describe a time that grows linearly or bends gently. A time that bends more sharply between them, a cliff such as a cache size crossed at some length, is underestimated there: an inference of such a length can take longer than the latency allows for, and it shows at run time as misses under the overload contract (*When the inference does not keep up*, above). Under inline execution nothing misses: the call that runs such a window takes longer than its estimate and can overrun the host's period, which the host sees and anira does not. A prepare never refuses a model for being slow (a forced inline execution's fit excepted), so a model with such a cliff declares what it knows: a fixed window, or an explicit budget at its slowest length.

**The plan row** reports the three points, not the curve: ``measured_low_window``, ``measured_mid_window`` and ``measured_high_window`` (the anchor's window, in anchor elements) with ``measured_low_ms``, ``measured_mid_ms`` and ``measured_high_ms`` (:ref:`usage-plan-report`). A fixed window reports its one window as both ends and no middle (0), a row without a measurement none. The curve follows from the points, and the prepare logs which estimate each plan uses and why (:doc:`logging`).

.. _latency-sequences:

Sequences of host blocks
------------------------

A range's host may pass its blocks in any order, and what a call needs depends on the calls before it (`#228 <https://github.com/anira-project/anira/issues/228>`_): a short block that completes a hop, followed at once by a long one, needs that hop's result sooner than any block held from call to call. The latency covers every sequence of the grid's blocks under a **burst host**: the blocks of one device period, at most ``host_block_max`` in all, are called at the period's start, each as soon as the call before it returned, and the next period starts the period's samples later (a DAW that splits its device buffer at automation points or loop ends). A **paced host**, each call one block's period after the one before, is the burst host with one block per period, so the figure covers it too, and constant blocks are one of its sequences.

The block patterns the figure covers, every block one of the grid's (the two ends of the range and the multiples of its quantum between them, :ref:`usage-host-blocks`):

* a constant block, held from call to call;
* any sequence of the grid's blocks, one per call, in any order: a short block that completes a hop followed by a long one included;
* a device period split into several calls (at automation points, loop ends, a CLAP host's events), at most ``host_block_max`` in all, called back to back at the period's start;
* a paced host, one block per period.

It does not cover a block off the grid: one below ``host_block_min`` or off the quantum (a host that passes such blocks declares a smaller ``host_block_min`` or its ``host_block_quantum``; a block above ``host_block_max`` is refused). Nor does it cover calls that run ahead of their samples' time, more than ``host_block_max`` within one device period, such as a render faster than real time: a call may then find a result not done, which misses under the overload contract unless the call waits for it (the ``_wait`` entries, :ref:`usage-wait`).

Counted in units of :math:`1/U` hops and of a hop's period (:math:`U = G`, or :math:`\operatorname{lcm}(G, R)` where the calls vary in length), a window is formed by a call that starts at most when the window's first element arrived plus the fewer than :math:`R` elements that waited before it, :math:`W = U - 1` units (:math:`W = 0` where nothing waits, above: the call that brings the window's first element forms it), and must be done when the first call that needs it has waited its own block's share :math:`\beta b`. Two cases decide:

* **Every call's windows end inside its own wait.** Where, at every block of the grid, the windows of one call, run from idle inference threads, end within :math:`\beta` of the call's block (in :math:`\lceil c/n \rceil` batches of the slowest it holds and one pickup, or at their own estimates one after the other where one inference runs at a time: the share hybrid's driver share forms), every call collects what it formed before it returns, the next finds the inference threads idle, and the adaptation alone holds every sequence, its latency and its slots. That needs each call to wait for its windows, not only for its block: a call of such a range waits until the windows it formed are collected, at most to its deadline, a block deliverable by then no miss (:ref:`usage-wait`). A call that returned once its block was deliverable would leave its later windows in flight: under a burst host the next call of its period starts at once and may need them within its own, shorter wait (windows of 8 + 3 i up to 38 elements, blocks of 48 to 128 on the quantum 16, a period of 80 and 48 at a stream's start: the first call needs nothing at the reported latency, and the second would miss), and the windows still held when a large block forms its own would pass the slots (#330). Inline execution, sized for no inference time, is always this case.
* **Otherwise** a later call of the window's own device period may need it at once, so the latency holds that period whole: :math:`\Lambda U \ge W + X` (where two blocks never fit in a period, :math:`2M > X`, only the call that formed the window can, up to the largest block whose wait the window outlasts). Where the window also outlasts a smallest block and its wait, a call of a later period may need it too, a period that starts at least :math:`M` after the window's call and no earlier than :math:`X` before the samples it brings:

  .. math::

     \Lambda U \;\ge\; W - 1 + \Omega + Q, \qquad \Omega = \begin{cases} X - \beta M & 2M \le X \\ (1 - \beta) X & \text{otherwise,} \end{cases}

  :math:`Q` the time the window and its pickup take beyond the stream's time of the windows queued ahead of it: of the queues whose end passes the wait, the first (each later window adds its time over :math:`n`, less than the time its elements bring, while the inference threads keep up). One window per hop queues on the lane of :math:`n` it falls to, :math:`Q = \kappa_\mu U + (m+1) \kappa U - m n U`; windows of their own lengths (D34) are bounded three ways and the least is taken: windows of the estimate's peak on the lanes, each window at its own estimate in submission order on the :math:`n` parallel inferences, and each call's windows at their sum.

The slots then cover every window formed after the first one not yet done at the last collection: at most :math:`(2X + \delta + U - 1)/U` windows, :math:`\delta` the longest a window takes from its submission to its end, and :math:`(2X + U - 1)/U` where :math:`\delta \le M`. The figure is checked against an exact time-based event simulation of both hosts (random sequences, the worst pattern of a window completed by a smallest block alone in its period followed by a full period, #228's pattern, and #294's control-rate case, which needs 2 samples where every block held from call to call needs 1).

For example, a fixed window of 512 at 48 kHz under blocks of 1 to 512, a 0.05 ms inference and the 0.1 ms pickup margin (7.2 samples in all): a hop that a 1-sample block completes can be needed 7 samples later by a full period of 512, so the latency is :math:`511 - 1 + 512 + 7.2`, 1030 samples, where every block held from call to call needs 1023. A plugin's range of 32 to 512 over a hop of 128 at the same times needs the period alone, :math:`127 + 512 = 639` samples, which the largest block held from call to call already needs.

.. _latency-deadline:

A chunk's deadline
------------------

A Hard chunk is due when the driver thread will collect it: the start of the first call that pops one of its samples, plus that call's wait share :math:`\beta b` (`#336 <https://github.com/anira-project/anira/issues/336>`_). Within one scheduling priority (:ref:`usage-contract-options`, ``scheduling``) the chunk due first is the one to run first. The deadline follows from the latency and the grid of blocks above, and the driver thread stamps it on each chunk as the call that forms it.

In anchor elements of the reference stream (the anchor): the call brings a block :math:`b` and ends the stream at :math:`P`; the chunk's window starts :math:`A` elements behind :math:`P` (the elements waiting as it forms, its own first among them). Where the reference stream is an input, or a generator's output, both are its own counts (its send ring and the call's count, the demand and the pop's request), so a second input the host feeds at another rate, or on another call, moves no deadline. Where it is an output of a session that inputs drive, it has no ring of its own: :math:`b` is the call's request on it (for a push, which carries none, the least its inputs' counts allow), and :math:`A` the range its inputs' rings allow. In the host model of the note above (every stream at the call's position, each count the floor of that position's), a count shows the position within :math:`p (1 - 1/d)` of it, :math:`p` the anchor elements per element of the input and :math:`d` the denominator of :math:`q/p`: exactly where the lattice's positions are whole elements of the input, within 63 for a control input of one value per 64 anchor elements on a lattice of 1. The reading takes that either way of the count, so that a host whose rounding of an input keeps its phase across a reset is read safely too (the latency itself counts every stream from the stream's start, so a host that keeps an output's phase across a reset is outside its model, and the deadline's). The inputs' ranges meet, and an input whose count shows every position pins it (one at the anchor's rate on a grid of whole elements); over a range the rule takes the earliest. A host that feeds an input ahead of the call's position is outside that model, as one that calls late is: where the inputs' ranges do not meet, the reading spans them all. The stream's outputs are primed with the latency, so a call needs the window once its block ends at least :math:`\Lambda^+` past the window's first element, :math:`\Lambda^+` the zeros an output's ring is primed with plus one sample, over the output's samples per anchor element (the least over the Streamed outputs; a sink's latency in elements plus one). The call that needs the window therefore ends at least :math:`g = \Lambda^+ - A` past this one. The host's next blocks are not known yet, so the deadline is the earliest any host of the grid may need the window, the burst host above, which bounds a paced one. Counted from the start of the forming call, at the host rate (the driver thread reads the clock for it once per call: at the start of a call that waits, else when the call hands its first chunk to the inference threads, so the deadlines of a call that does not wait count from a point its first chunk's pre-processing later):

* :math:`g \le 0`, the forming call needs it itself: :math:`\beta b`;
* :math:`b + \max(g, M) \le X`, a later call of the same device period may need it, at once after this call returns: :math:`\beta M`;
* otherwise a later period needs it, which starts no earlier than this call's block has passed and no earlier than one period before its needing call ends, on the lattice :math:`q` of the stream's positions (the greatest common divisor of the grid's blocks): :math:`b + q \lceil (g - X)^+ / q \rceil + \beta M`.

A fixed contract (:math:`M = X = b = q`) calls one block per period, each one block's period after the one before, so the third case alone holds and is exact under either host: :math:`\lceil g/b \rceil b + \beta b`. All of this holds in the latency's own model of the host's timing, in which no call starts later than its block's place in the stream: a call that starts late (callback jitter, other work ahead of it in the same device callback) moves the deadlines of the chunks it forms later by as much. A session of hop and block 4096 at 48 kHz, worker execution and one block of latency forms a chunk due one block's period later, 85.3 ms; a session of hop and block 64 forms one due 1.33 ms later, the one to run first. Where the calls vary in length each window is placed by its own :math:`A`, so the windows of a call's accumulation and split follow the same rule. Where the grid's blocks are fractional elements, a position may hold up to :math:`1 - 1/d` of an element beyond the whole elements a count of the reference stream itself shows (:math:`d` the denominator of :math:`q`, the same reading with :math:`p = 1`): the reading takes that either way of the count and the call's block that much smaller, and the rule takes the earliest over it, the fraction counted once. Over a range of :math:`A` the earliest is not always at its most: the rule falls from the forming call's own collection (:math:`g \le 0`, :math:`\beta b`) to a later call's of the same period (:math:`g` just past 0, :math:`\beta M`) and rises from there, so a range across :math:`g = 0` takes the later call's where the period has room for it. A hybrid call's offered chunks carry the call's own deadline, :math:`\beta b`; an inline call runs its chunks itself and stamps none.

The rule is checked against the time-based simulation of the latency's sequences: under both hosts, random and worst-pattern sequences, whole and fractional blocks and windows that vary per call, no window's deadline lies after the collection of the first call that needs it; it equals it for every window of a fixed contract and wherever the forming call needs its window itself; and for a range, the host that needs a window earliest (its needing call right behind the forming one, or the first period that can reach the window's lead) collects it exactly at the deadline.

Internal model latency
----------------------

Additional latency inherent to the model itself, such as look-ahead requirements or internal buffering (the output spec's ``latency``, ``TensorSpec::latency`` / ``anira_tensor_spec_set_latency``, in samples of that output), is added to every Streamed output after the calculation above.

Latency synchronization
-----------------------

When more than one Streamed output is present, their integer latencies :math:`L_i = \lfloor P_i \Lambda \rfloor` are raised so that the outputs stay coherent: every Streamed output is delayed by the same time. A delay of :math:`x` hops is a whole number of samples of every output, :math:`P_i x`, exactly when :math:`x` is a multiple of :math:`1/g`, with :math:`g = \gcd_i P_i` (Bézout). The outputs therefore meet at the least such delay at or above every :math:`L_i`, :math:`k/g` hops with

.. math::

   k = \max_i \left\lceil \frac{g L_i}{P_i} \right\rceil,

which is :math:`(P_i / g) \cdot k` samples of output :math:`i`, in exact integer arithmetic. A latency past what a ring counts, :math:`2^{32} - 1` samples of its output, computed or raised to the common delay, is ``ANIRA_ERROR_CONFIG`` at prepare. Outputs of equal hops are coherent at their own figure already (:math:`g = P`) and keep :math:`\lfloor P \Lambda \rfloor`; coprime hops (:math:`g = 1`) meet at a whole number of hops. For example, outputs of hops 2048 and 512 (:math:`g = 512`) with figures 2662 and 665 meet at :math:`k = 666`, i.e. 2664 and 666 samples, :math:`666/512` hops. Only Streamed outputs count: a Static or a State output beside a single Streamed one aligns nothing, and that Streamed output keeps its figure :math:`\lfloor P \Lambda \rfloor`. A stateful model with one audio output and its recurrent state as a State output (hop 2048, host block 512, 44.1 kHz, a 20 ms budget, an internal latency of 2224) reports :math:`1.25 \cdot 2048 + 2224 = 4784` samples, the inference queue's 1.25 hops unrounded.

The latency vector returned by :cpp:func:`anira::InferenceHandler::get_latencies` is index-aligned with the output tensor list. Outputs without a stream (a Static or a State output) carry no stream latency and always report ``0``. ``anira_handler_get_latencies`` is the same vector as a C array indexed by slot, one entry per output tensor of the model config's list (``0`` for a Static or a State output), and ``anira_handler_get_latency(h, slot)`` one entry of it.

Declaring the figure
--------------------

A host that needs another figure than the computed one declares it on the Hard contract, per streamed output and in samples of that output: ``anira_contract_hard_set_latency(contract, "audio_out", 4096)``, or ``"latencies": {"audio_out": 4096}`` in the contract file. The declared figure *replaces* everything above for that output (the buffer adaptation, the inference queue, the wait credit and the internal model latency): ``anira_handler_get_latency`` reports it, and the receive ring is primed to it: with the figure less the internal model latency in zeros, the model's own delay supplying the rest. Every output never named keeps its computed figure, and the synchronization above does not raise a declared one. A figure below the model's internal latency cannot be delivered and is ``ANIRA_ERROR_CONFIG`` at prepare, as is a name that is no streamed output. Declaring the same figure for every block size, or the figure of another stream, is how a host keeps its reported latency constant or aligns two streams.

Ring buffer sizes
-----------------

A send ring holds one host block plus the largest leftover the adaptation can leave behind, :math:`\lceil b \rceil + P - \gcd(\lceil b \rceil, P)` for a constant whole-sample block and :math:`\lceil b \rceil + P - 1` for a fractional or variable one, plus the history a receptive-field model peeks at. A receive ring holds one result per inference slot plus the latency priming, :math:`S P_i + L_i`.

These calculations count buffer sizes in samples of the *anchor tensor* of the model configuration — a streamable input for effects and analysers, the streamable output for a generator model with no streamable input (:ref:`usage-instances`).

The figure is the delay, in samples of each output, between a sample entering and its result leaving: for the first :math:`L_i` samples (the zero priming) ``process`` and ``pop_data`` deliver zeros.

.. _latency-measured:

A measured latency
------------------

Under a measured budget, the default, :math:`T` is the slowest plan's warm-up figure (where the calls vary in length, the estimate at each window covering every plan's, :ref:`latency-window-time`), so the latency depends on the machine and on its load at the prepare that measured it (a later prepare of the model reuses that figure, :ref:`usage-budget-warmup`): a DAW's delay compensation sees it differ per machine, as it already does per block size. An explicit budget gives a reproducible figure. Below the first :math:`T` at which a :math:`d_m` or :math:`S` steps, the latency and the entry count (the :math:`2S` structures, ``anira_handler_num_entries``) do not move with :math:`T`; a probe of the bundled models at 48 kHz, bisected, put those edges at the figures below, with the pickup margin of the default ``ANIRA_WAIT_BLOCKING`` (0.1 ms on every platform) counted. Each is an edge of a call's first batch (:math:`m = 0`), so it lies the margin below the edge of the time alone (5.354, 25.625, 7.125, 10.688 and 14.229 ms), as under ``ANIRA_WAIT_SPIN_BACKOFF``, whose margin is 0.1 ms too, except on Windows, where it lies 0.5 ms below it:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Configuration
     - latency flat below :math:`T`
     - entries flat below :math:`T`
   * - blocks 1..512, the CNN family, the RNN, RAVE
     - 5.254 ms
     - 25.525 ms
   * - blocks 1..512, the gain model, hybridnn
     - 5.254 ms
     - 7.025 ms
   * - the web, render quantum 128, burst 1024
     - 10.588 ms
     - 14.129 ms

The browser's clock resolution (5 µs in Chromium, 20 µs in Firefox) never moves a latency by a step: the warm-up's clock-step floor covers models that run in microseconds.

.. [RG26] Matthias Rath and Matthias Geier, "Minimum required delay for realtime block size adaptation in digital audio signal processing", Proceedings of the 20th Linux Audio Conference (LAC-26), Maynooth, 2026. `hal-05697688 <https://hal.science/hal-05697688v1>`_
