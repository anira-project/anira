Examples
========

The examples build with ``-DANIRA_WITH_EXAMPLES=ON`` (the benchmarks with
``-DANIRA_WITH_BENCHMARK=ON``); the web examples live in ``web/examples/``.

.. _examples-models:

The bundled models
------------------

Every bundled model ships a model file and a contract file next to its model directory
(``<model>.model.json``, ``<model>.contract.json``; :ref:`usage-json`), named for the examples and
the tests by ``extras/models/model_files.h``:

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Files (``extras/models/``)
     - Model, tensors
     - Runs with
   * - ``cnn/cnn``, ``medium_cnn``, ``small_cnn``
     - the steerable-nafx CNN in three sizes; one Streamed tensor each way
     - anira's default fill
   * - ``hybrid-nn/hybridnn``
     - GuitarLSTM; overlapping windows
     - ``HybridNNProcessor``
   * - ``stateful-rnn/rnn``
     - a stateful LSTM (``ANIRA_MODEL_STATEFUL``)
     - the default fill
   * - ``model-pool/gain``, ``stereo_gain``
     - SimpleGainNetwork, mono and stereo; the gain is a Static input
     - the default fill
   * - ``model-pool/stateful_accumulator``
     - StatefulAccumulatorNetwork, stereo, with a declared State pair (:ref:`usage-state`)
     - the default fill
   * - ``model-pool/stateful_accumulator_negated``, ``stateful_accumulator_mono``
     - the accumulator's negated twin (``processed_data = data - state_in[.., 0]``, the same
       tensors and the same state), a second variant of the accumulator's inference stage; and the
       accumulator's mono export, a model of another form. Both run under the accumulator's
       contract file
     - the default fill (model files only)
   * - ``model-pool/variant_gain_half``, ``variant_gain_double``, ``variant_gain_invert``
     - VariantGainNetwork: one architecture with three weights (``y = 0.5 x``, ``2 x``, ``-x`` on
       a mono stream), so three models of one form, the variants of one inference stage; one
       contract file for the three, ``variant_gain.contract.json`` (:ref:`usage-variants`)
     - the default fill
   * - ``model-pool/typed_gain_<dtype>``
     - TypedGainNetwork at ``int16``, ``int8`` and ``float16`` on every engine; the ``_unplanned``
       files run an ExecuTorch export whose I/O the memory plan leaves to the caller, bound in place
     - the default fill (model files only)
   * - ``model-pool/tiny_image``
     - TinyImageNetwork, an image model (ONNX Runtime only): a Buffer image ``[1, 3, 32, 32]`` in,
       a Buffer luma ``[1, 1, 16, 16]`` out, exact for 8-bit pixels; the contract file is an Async
       contract (:ref:`usage-async`)
     - the default fill
   * - ``third-party/ircam-acids/rave_funk_drum``, ``_encoder``, ``_decoder``
     - RAVE funk drum whole, as an encoder and as a decoder (LibTorch only; the encoder's and the
       decoder's contracts add ``"on_miss": "zeros"``)
     - the default fill

For the tests, ``model-pool/`` also holds an ONNX model per dtype anira names and a TFLite model with
quantised int8 I/O. The Hard contract files run the defaults (a measured budget, ``UNTIL_STABLE``), so
a model's latency depends on the machine (:ref:`latency-measured`); ``tiny_image.contract.json`` is
an Async contract on its defaults, which a handler prepares as it is (``handler.prepare(contract)``).
Every example loads a model in a few lines:

.. code-block:: cpp

    anira::ModelConfig model_config = anira::ModelConfig::from_file(k_cnn_model_json);
    anira::ContractHandle contract = anira::ContractHandle::from_file(k_cnn_contract_json);
    anira::Pipeline pipeline;
    pipeline.add_inference(model_config);
    anira::InferenceHandler handler(context, pipeline);

The files set no instance ceiling (the realtime threads' count, ``ANIRA_INSTANCES_AUTO``), and the
plugins set the realtime threads to ``ANIRA_THREADS_AUTO`` (the default, half the hardware threads).
Every plugin also carries the bypass engine of ``extras/models/BypassEngine.h``
(``org.anira.examples.bypass``, a custom engine that needs no model file and delays the input by the
latency anira reports) behind its "BYPASS" backend choice ("Bypassed" in the CLAP plugin). The one
place a model is built in code is the benchmark sweeps: ``CNNConfig.h``, ``HybridNNConfig.h`` and
``StatefulRNNConfig.h`` build the configurations with the hop, the batch count or the chunk
following the host buffer; a test keeps each builder equal to its file at the default size.

.. _examples-plugins:

The plugins
-----------

Both plugins declare the host's real block range on the Hard contract, since neither host promises a
fixed block: JUCE's ``prepareToPlay(sampleRate, samplesPerBlock)`` names the largest block only
(``hard_host_blocks(1, samplesPerBlock, sampleRate)``), CLAP's ``activate(sampleRate,
minFrameCount, maxFrameCount)`` both ends (``hard_host_blocks(max(1, minFrameCount), maxFrameCount,
sampleRate)``). anira sizes the latency for every sequence of block sizes of the range, a host that
splits one device buffer into several calls included (:ref:`latency-sequences`), which the plugins
report to the host (``setLatencySamples``, the CLAP latency extension) for compensation; a fixed
contract under a host that changes its block size would miss blocks instead.

Both offer as backends the engines this build compiled in (``anira::enabled_engines()``) that the
model file has an entry for, then the bypass, last. The default is ONNX Runtime where the build has
it; the JUCE plugin at ``MODEL_TO_USE=3`` defaults to LibTorch, since the stateful LSTM's ONNX
export starts every inference from a zero state. A backend whose engine cannot run the model on the machine (no plan in
the report) runs the bypass plan and says so.

Both act on the verdict of the plan they run (:ref:`usage-plan-report`): a ``NOT_REALTIME``
backend stays on the bypass plan until the user chooses "Try nonetheless", and an offline render is
never held.

**JUCE** (``examples/juce-audio-plugin/``, target ``anira-juce-plugin-example_VST3``):

- ``MODEL_TO_USE`` picks the model (``-DMODEL_TO_USE=2``, default 1):

  .. list-table::
     :header-rows: 1
     :widths: 10 90

     * - Value
       - Model
     * - 0
       - the steerable-nafx CNN
     * - 1
       - the same CNN with every file compiled into the plugin: the model file, the contract file
         and the four exports in JUCE's ``BinaryData``, the config from the embedded text
         (``ModelConfig::from_json``) and each entry's source swapped for the embedded file of its
         path's name (``set_model_bytes``, ``ANIRA_BYTES_BORROW``), so the plugin reads nothing
         from disk
     * - 2
       - GuitarLSTM with ``HybridNNProcessor``
     * - 3
       - the stateful LSTM
     * - 4, 5
       - SimpleGainNetwork, mono and stereo; the gain parameter is the Static input
         (``set_static_input``)
     * - 6
       - RAVE funk drum
     * - 7
       - RAVE as an encoder and a decoder handler; the decoder anchors on its audio output, so both
         handlers prepare with the host's block range and rate, and the latent frames pass from the encoder's ``pop_data`` to the decoder's ``push_data`` as one
         planar tensor
     * - 8
       - VariantGainNetwork: three models of one form (``y = 0.5 x``, ``2 x`` and ``-x``) as the
         variants of the one inference stage (``add_inference({half, twice, inverted}, {})``),
         which one handler loads and measures together; a "Model" parameter switches between them
         while audio runs (:ref:`usage-variants`)

- The "Backend Type" parameter stores its choice in an atomic and ``processBlock`` applies it: the
  plan that runs the chosen engine (``PlanReport::find``, then ``set_plan``).
- Value 8 has a second choice, the "Model" parameter (``HALF``, ``DOUBLE``, ``INVERT``: variants 0,
  1 and 2 of the stage), and ``processBlock`` applies each choice along its own axis of the one
  selection: ``set_backend`` moves to the chosen backend and keeps the variant, ``set_variant``
  moves to the chosen variant and keeps the backend. Both are real-time safe. The switch is
  seamless: the chunks in flight finish on their own plan, so the output changes one latency
  later, without a gap, and the latency stays. With "Dry/Wet" at 50 % the ``INVERT`` model cancels
  the dry signal. Every variant carries the bypass entry, so each has its "BYPASS" plan; the log
  and the verdict line show the first variant's row per backend (the three are one architecture).
- ``PluginEditor`` holds the parameters' controls, a verdict line and a "Try nonetheless" button,
  shown while the chosen backend waits, polling the processor at 4 Hz. ``prepareToPlay`` reads the
  row of each backend's plan and writes it to ``juce::Logger`` (value 7 both handlers' rows,
  keeping the worse verdict)
  ("anira: ONNX: budget X ms (measured X ms, median X ms, N warm-up inferences, stable); real-time
  factor F of n (load L): comfortable"). A ``NOT_REALTIME`` backend runs the BYPASS plan until the
  click, unless ``isNonRealtime()`` (a bounce runs it whatever the verdict); a marginal one plays,
  its line saying so. Per backend the processor keeps the worst verdict the user accepted, so a
  re-prepare asks again only when the verdict got worse.

**CLAP** (``examples/clap-audio-plugin/``, target ``anira-clap-demo``; ``anira-clap-demo.h/cpp``,
the entry point ``anira-clap-demo-pluginentry.cpp``):

- A third parameter, "Try nonetheless" (stepped, default off), kept as the user set it across
  activations.
- The ``clap.render`` extension: ``CLAP_RENDER_OFFLINE`` runs the chosen backend whatever its
  verdict.
- ``activate`` prints each backend's row and, while the parameter is off in a real-time render,
  that a ``NOT_REALTIME`` backend "stays Bypassed until 'Try nonetheless' is on".

.. _examples-benchmarks:

Benchmarks, minimal inference, C
--------------------------------

- ``examples/benchmark/`` (:doc:`benchmarking`), on the fixture of ``examples/benchmark/fixture/``,
  run as CTest tests (``ctest -R '^Benchmark' -j 1``): ``simple-benchmark`` (GuitarLSTM with
  ``HybridNNProcessor`` on ONNX Runtime), ``cnn-size-benchmark`` (the CNN's sizes on every engine of
  the build, the bypass engine as the baseline), ``advanced-benchmark`` (buffer sizes, models and
  engines, the ``ClearEngine`` of ``ClearEngine.h``, ``org.anira.examples.clear``, as the baseline of
  anira's own path). Each run's header says what prepare measured; nothing is held.
- ``examples/minimal-inference/<engine>/``: the minimal code per engine. Each reads the model path
  and the shapes from anira's model files (``minimal_model.h``, over the read-back getters) and
  drives the engine's own API, without the anira runtime. The ExecuTorch example does not link
  anira (anira embeds its own ExecuTorch runtime, which a second copy must stay isolated from) and
  spells the path and the shapes out.
- ``examples/minimal-inference/per-call-windows/`` (target ``minimal-per-call-windows``): per-call
  windows through the anira runtime (:ref:`usage-flexible-windows`), the case of no added latency.
  A model whose Time axis the call sets, with the flexible window ``[64, 4096]``, runs inline
  under host blocks of 64 to 512 samples on the quantum 64 at 48 kHz, on an engine of the
  example's own: a gain of 2 without a model file that promises per-call lengths and real-time
  safety, which inline execution of a flexible window needs and no built-in engine promises. Every
  block is a legal window, so each call runs one inference of its own block, nothing waits and the
  latency is 0. It streams the grid's blocks in any order, prints the windows each call ran and
  the warm-up's three points, and fails unless every block comes back at once, unchanged but
  for the gain; the examples legs of CI run it on Linux, macOS and Windows, shared and static.
- ``examples/minimal-inference/async-offline/`` (target ``minimal-async-offline``, built with
  LibTorch): an offline render under an Async contract (:ref:`usage-processing-jobs`). A whole
  buffer of 96000 samples through RAVE funk drum as one job, its windows run one at a time (a
  stateful model), the head trim ``-1`` dropping the model's 2048 samples of latency and the tail
  flush rendering the last ones. It prints the model's latency (its output spec's), the progress
  from the ticket's info while it waits and the windows anira staged (:ref:`usage-edges-jobs`), and
  fails unless the job ends ``DONE`` with every window done, every sample finite and the
  destination's last 2048 samples rendered (without the flush they stay zeros); the shared
  examples legs of CI run it (the static builds have no LibTorch).
- ``examples/minimal-inference/async-image/`` (target ``minimal-async-image``, built with ONNX
  Runtime): one image through TinyImageNetwork as one Buffer job (:ref:`usage-edges-jobs`), its
  tensors from ``allocate_input`` and ``allocate_output``, the destination in the model's output
  shape. It prints the plan's edge rows and the ticket's copy counts and fails unless the job
  staged no copy and the output equals the model's closed form; every examples leg of CI runs it.
- ``test/contracts/install/main_c.c`` (``consumer_c``): a C host against the installed package, a
  registered engine, a handler prepared on the defaults, every plan's figure, factor and verdict
  printed, one block through ``anira_handler_process``.

.. _examples-async:

Async: a continued stream
-------------------------

``examples/async-stream/`` (target ``async-stream``) feeds an Async handler a stream in blocks as
continued jobs (:ref:`usage-async-continued`). A level meter of the example's own (a window of 1024
samples, an overlap of 512, one RMS level per hop of 512; its engine needs no model file) renders a
file, here two seconds the example generates, twice: as one ``NEW`` job, and as continued jobs of
the block sizes a host passes (37 to 2048 samples, the contract's ``host_block_max``), submitted
through the nonblocking C entry from one reused buffer, the last flushing the stream's tail. One
loop submits the blocks and reaps the jobs that ended with ``ended()``, putting each job's levels
at its ticket's ``sequence``; the example prints a coarse meter and fails unless the two renders
are equal, level for level. The examples legs of CI run it on Linux, macOS and Windows, shared and
static, beside the per-call windows example.

.. _examples-web:

Web
---

``web/examples/model-file`` runs a bundled model file in the browser,
``web/examples/processor-and-engine`` a processor and an engine written in TypeScript
(:doc:`web-api/index`). After each prepare
both log every plan's row; on a live context a ``NOT_REALTIME`` plan holds the node
(``audioNode.hold(true)``) until a "Try nonetheless" button releases it, a marginal one shows a note,
and an offline render never holds.

Elsewhere
---------

`nn-inference-template <https://github.com/Torsion-Audio/nn-inference-template>`_ is a more elaborate
JUCE / VST3 plugin on anira, with a full GUI, parameter and state handling: a starting point for a
plugin of your own.
