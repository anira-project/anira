Class ContractHandle
====================

A contract (``anira_contract``), the web twin of ``anira::ContractHandle``, from the same
``*.contract.json`` a native host loads (``await ContractHandle.fromUrl(anira, url)``) or built
field by field (``ContractHandle.hard(...)``); a Hard contract file may leave the host blocks to the
host (``hardHostBlocks``). ``edgeCost`` (or the ``edgeCost`` field of ``ContractHandle.hard``'s
options, the contract file's ``"edge_cost"``: ``"zero_copy"``, ``"copy"``,
``"unified_transfer"`` or ``"dedicated_transfer"``) is the worst edge class a plan may take for
any slot: prepare drops a plan above it, and every limit drops a plan with an
``ANIRA_EDGE_UNKNOWN`` edge (a device provider's, on the web). Left out, or ``edgeCost(undefined)``:
no limit, every edge admitted. ``hardVariantState`` (the ``variantState`` field of
``ContractHandle.hard``'s options, the contract file's ``"variant_state"``: ``"fresh"`` or
``"keep"``) is the model's state behind a switch to another variant of the inference stage:
``ANIRA_VARIANT_STATE_FRESH``, the default, starts the other variant from its initial state,
``ANIRA_VARIANT_STATE_KEEP`` hands it the state the stream holds (:ref:`usage-variant-state`).
``hardExecution`` (the ``execution`` field of ``ContractHandle.hard``'s options, the contract
file's ``"execution"``) is where the handler's inferences run: ``ANIRA_EXECUTION_WORKER`` on the
pool's Wasm Workers, ``ANIRA_EXECUTION_INLINE`` in the audio node's render callback in the audio
worklet, without a Worker; left out, ``ANIRA_EXECUTION_AUTO``, which the prepare resolves. A
forced inline over a JavaScript engine and ``ANIRA_EXECUTION_HYBRID`` are refused on the web
(:ref:`web-inline`).
``hardDriverRatio`` (the ``driverRatio`` field of ``ContractHandle.hard``'s options, the contract
file's ``"driver_ratio"``) is the share of each host block the driver thread may spend on
inference, from 0 to 1; left out, ``ANIRA_DRIVER_RATIO_AUTO``, which the prepare resolves
(:ref:`usage-contract-options`). ``hardDriverWait`` (the ``driverWait`` field, the contract file's
``"driver_wait"``) is how the driver thread waits for a result; left out, the module's default,
``ANIRA_WAIT_SPIN_BACKOFF``: the audio worklet and the page's main thread may not block, so an
``ANIRA_WAIT_BLOCKING`` set here spins all the same, with an Info record at prepare
(:ref:`usage-driver-wait`). ``hardHostBlockStep`` (the ``hostBlockStep`` field, the fourth
argument of ``hardHostBlocks``, the contract file's ``"host_block_step"``) is the step between two
blocks of the range, in anchor elements; left out, none is declared
(:ref:`usage-fractional-blocks`).

.. js:autoclass:: ContractHandle.ContractHandle
   :short-name:
   :members: fromUrl, fromJson, hard, hardHostBlocks, hardHostBlockStep, hardBudget, hardWarmup, hardExecution, hardDriverRatio, hardDriverWait, hardRingDtype, hardVariantState, edgeCost, native, destroy
