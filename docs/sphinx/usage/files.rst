.. _usage-json:

The three files
===============

A deployment is three JSON documents with three lifetimes: the **model file** travels with the
model, the **contract file** names the run, the **context file** lives on the machine. Each is read
by a static loader of its handle; the model and context configs are written back by ``to_json()``.

.. code-block:: cpp

    try {
        anira::ModelConfig model = anira::ModelConfig::from_file("model.model.json");
        anira::ContractHandle contract = anira::ContractHandle::from_file("model.contract.json");
        anira::ContextConfig context = anira::ContextConfig::from_file("context.json");
        // from_json(text) for each; ModelConfig::from_json(text, base_dir) resolves relative paths
    } catch (const anira::Error& e) {
        std::fprintf(stderr, "%s\n", e.what());   // ANIRA_ERROR_JSON: "models[0].engine: ..."
    }

The loaders only translate (words to enums, numbers to numbers); every semantic check happens at
prepare, the same way for a file and for code, so a document that loads may still be refused there.
A failure is ``ANIRA_ERROR_JSON`` with the key path and the offending value
(``models[0].engine: "foo" is not one of ...``), or ``ANIRA_ERROR_NO_SUCH_FILE``. A key the loader
does not own is stored as an extension and fails prepare by name, so a typo never becomes a default.

The model file
--------------

.. code-block:: json

    {
      "models": [
        { "engine": "onnxruntime", "path": "model.onnx",
          "tensors": { "audio_in": "input.1", "mask_out": "output" } },
        { "engine": "libtorch", "path": "model.pt", "entry": { "name": "forward_streaming" } },
        { "engine": "executorch", "provider": "xnnpack", "path": "model_xnnpack.pte" }
      ],
      "default_engine": "onnxruntime",
      "default_provider": "cuda",
      "state": "stateless",
      "max_instances": 4,
      "inputs": [
        { "name": "audio_in", "dtype": "float32", "role": "streamed",
          "axes": [ ["batch", 1], ["channel", 2], ["time", "dynamic"] ],
          "window": { "min": 2048, "max": 8192 }, "overlap": 1024 }
      ],
      "outputs": [
        { "name": "mask_out", "role": "streamed",
          "axes": [ ["batch", 1], ["channel", 2], ["time", "dynamic"] ],
          "window": { "min": 2048, "max": 8192 }, "overlap": 1024, "latency": 512 }
      ]
    }

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning (:ref:`usage-models`)
   * - ``models[]``
     - One entry per export: ``engine`` (``onnxruntime``, ``executorch``, ``litert``, ``libtorch``,
       ``tflite``, or a custom engine's id), ``provider`` when pinned, ``path`` (relative to the
       file, or to ``base_dir`` for ``from_json``; required unless the custom engine declares
       ``ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL``), ``tensors`` (per canonical name, the export's name as a
       string, or ``{ "name": ..., "layout": [0, 2, 1] }`` with ``"insert"`` for a unit axis the spec
       lacks), ``entry`` (the entry point)
   * - ``inputs[]``, ``outputs[]``
     - The specs: ``name``, ``dtype`` (the words of :ref:`usage-dtypes`, default ``float32``),
       ``role`` (``streamed``, the default; ``static``, ``state``, ``buffer``), ``axes`` (``[tag, extent]``, an
       extent, ``"dynamic"`` (``ANIRA_DYNAMIC``) or ``"data_dependent"``
       (``ANIRA_DATA_DEPENDENT``)), ``window`` (``min``, ``max`` or ``"unbounded"``; optional on a
       Streamed tensor or a Buffer tensor with a Time axis, and written back only where declared),
       ``window_quantum`` (an integer, 0 or no key: none; :ref:`usage-windows`), ``overlap``
       (needs a ``window``; 0 on a Buffer), ``latency`` (outputs), ``time_ratio``,
       ``state_source`` (the input half of a State pair)
   * - ``default_engine``, ``default_provider``
     - The plan the handler starts on, spelled as an entry's ``engine`` and ``provider``; absent:
       plan 0
   * - ``state``, ``max_instances``, ``anchor``
     - ``"stateless"`` / ``"stateful"``; the instance ceiling (absent: ``ANIRA_INSTANCES_AUTO``); the
       anchor's canonical name (absent: the first Streamed input, else output, else the first
       Buffer input with a Time axis)

A model file describes one model. The variants of an inference stage are one model file each,
loaded into one ``ModelConfig`` each and handed to ``add_inference`` as a list
(:ref:`usage-variants`); a set of variants has no file form. The files of a stateless model's
variants spell the same ``max_instances``, or all leave it out (:ref:`usage-variant-form`).

The contract file
-----------------

One root, ``"hard"`` or ``"async"``; ``edge_cost``, ``scheduling`` and ``host_domains`` stand beside
either. The
defaults, spelled out (the bundled files spell the budget and the warm-up; the RAVE encoder and
decoder files add ``"on_miss": "zeros"``):

.. code-block:: json

    {
      "hard": {
        "budget": "measured",
        "warmup": "until_stable",
        "on_miss": "bypass",
        "variant_state": "fresh"
      }
    }

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Key
     - Meaning (:ref:`usage-contracts`)
   * - ``host_block_min``, ``host_block_max``, ``host_rate``
     - Optional, any number (a fractional block included): the blocks in anchor elements, the rate
       in anchor elements per second; a host patches them in with ``hard_host_blocks``
   * - ``host_block_quantum``
     - Optional, a number above 0, or 0 (none, also without the key): the quantum of the range,
       whose multiples between the two ends are its blocks, in anchor elements
       (:ref:`usage-fractional-blocks`)
   * - ``budget``
     - ``"measured"`` or ``{ "ms": 1.8 }``
   * - ``warmup``
     - ``"until_stable"``, ``"none"`` or ``{ "fixed": 8 }``
   * - ``on_miss``
     - ``"bypass"``, ``"hold_last"``, ``"zeros"`` or ``"callback"`` (the policy only: the function
       is set in code)
   * - ``variant_state``
     - ``"fresh"`` or ``"keep"``: the model's state behind a switch to another variant of the
       inference stage (:ref:`usage-variant-state`)
   * - ``execution``
     - ``"worker"``, ``"inline"``, ``"hybrid"`` or ``"auto"`` (the default, also without the
       key): where the handler's inferences run (:ref:`usage-execution`,
       :ref:`hybrid execution <usage-hybrid>`)
   * - ``driver_ratio``
     - A number from 0 to 1, or ``"auto"`` (the default, also without the key): the share of a
       host block the driver thread may spend on inference (:ref:`usage-contract-options`); the
       alpha's ``"wait_ratio"`` is refused, naming this key
   * - ``driver_wait``
     - ``"blocking"`` or ``"spin_backoff"`` (the words of the context's idle waits): how the
       driver thread waits for a result (:ref:`usage-driver-wait`, which lists the limits of a
       timed ``"blocking"`` wait); without the key the platform's default,
       ``"blocking"`` natively and ``"spin_backoff"`` on WebAssembly
   * - ``ring_dtypes``, ``latencies``
     - ``{ "audio_in": "int16" }``, ``{ "audio_out": 4096 }``, by canonical name
   * - ``async``
     - The root of an Async contract (:ref:`usage-async`): ``deadline_ms`` (a number, milliseconds
       from a job's submit, at most 9223372036854; a negative one or no key: none), ``on_late``
       (``"finish"`` or ``"drop"``), ``parallel`` and ``max_tickets`` (counts; 0 or no key: auto),
       ``window_max`` (an integer from 1 to 9007199254740991 in anchor elements, or
       ``"unbounded"``, also without the key), ``host_block_max`` (the longest continued job, an
       integer from 1 to 9007199254740991 in anchor elements; no key: none).
       ``ContractHandle::async()`` reads it back.
   * - ``edge_cost``
     - ``"zero_copy"``, ``"copy"``, ``"unified_transfer"`` or ``"dedicated_transfer"``; no key: no
       limit
   * - ``scheduling``
     - ``{ "policy": "realtime", "priority": 60 }`` (a priority from 1 to 99),
       ``{ "policy": "normal", "nice": 0 }`` (a nice value from -20 to 19; an Async contract's
       only: beside ``"hard"`` it is ``ANIRA_ERROR_CONFIG``) or ``{ "policy": "auto" }`` (the
       default, also without the key): the handler's scheduling class and value
       (:ref:`usage-contract-options`)
   * - ``host_domains``
     - ``{ "audio_in": "host" }``, the lower-case words of ``anira_domain``

The contract has no writer: write a ``{"hard": ...}`` or ``{"async": ...}`` file by hand from what
``ContractHandle::hard()`` or ``ContractHandle::async()`` reads back.

The context file
----------------

.. code-block:: json

    {
      "realtime_threads": 4,
      "realtime_idle_wait": "blocking",
      "realtime_thread_policy": { "priority": "realtime", "linux": { "fifo_priority": 4 } },
      "normal_threads": "shared",
      "log": { "level": "warning", "drain": "thread", "queue_capacity": 512, "drain_interval_ms": 10 },
      "provider_options": { "sets": [
        { "engine": "onnxruntime", "provider": "cuda", "options": { "device_id": "0" } }
      ] }
    }

The two thread groups (:ref:`usage-thread-groups`): ``realtime_threads`` and ``normal_threads`` (a
number, or ``"shared"`` for ``ANIRA_THREADS_SHARED``; absent: ``ANIRA_THREADS_AUTO``; ``0``: the
host brings its own threads) and ``realtime_idle_wait`` and ``normal_idle_wait`` (``"blocking"`` or
``"spin_backoff"``; absent: the platform's default, ``"blocking"`` natively and ``"spin_backoff"``
on WebAssembly), and ``realtime_thread_policy`` and ``normal_thread_policy``
(:ref:`usage-thread-scheduling`): ``"priority"`` (``"background"``, ``"low"``, ``"normal"``,
``"high"``, ``"very_high"`` or ``"realtime"``), ``"linux": {"fifo_priority", "nice"}`` and
``"apple": {"computation_ms", "constraint_ms", "period_ms", "relative_priority"}``, every key
left out AUTO; the writer writes the fields set alone. Both groups ``"shared"``, an idle wait or a
thread policy beside a ``"shared"`` group, and a policy ``anira_context_create`` refuses are
``ANIRA_ERROR_CONFIG``; the 3.0 alpha keys ``num_threads`` and ``wait_strategy`` are
``ANIRA_ERROR_JSON`` naming the new ones. Then the ``log`` block, the device blocks ``cuda``,
``gl``, ``vulkan``, ``metal``, ``d3d12`` and ``webgpu`` (which imply a device anira owns; a borrowed
handle is set in code, with the device setter after loading), and the ``provider_options`` extension
(:ref:`usage-context`). The 2.x top-level ``log_level`` is refused: write ``log.level``.

In C
----

The same three loaders: ``anira_model_config_from_json`` / ``anira_model_config_from_json_file``,
``anira_contract_from_json`` and ``anira_context_config_from_json``; the writers
``anira_model_config_to_json`` and ``anira_context_config_to_json`` take ``(buf, cap, out_len)`` and
return ``ANIRA_ERROR_BUFFER_TOO_SMALL`` with the length in ``out_len``, so call once with a NULL
buffer to size it. ``to_json()`` writes the version 3 spelling in a fixed key order.

.. note::
    The loaders read a 2.x document (``inference_config`` / ``context_config`` roots) too and
    upgrade it in memory (``ANIRA_SUCCESS_UPGRADED``, ``upgraded()``);
    ``ModelConfig::take_legacy_contract()`` hands out the Hard contract it held back.
    :ref:`migration-json` maps the keys.
