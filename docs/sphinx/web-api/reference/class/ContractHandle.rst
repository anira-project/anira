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
``hardDriverRatio`` (the ``driverRatio`` field of ``ContractHandle.hard``'s options, the contract
file's ``"driver_ratio"``) is the share of each host block the driver thread may spend on
inference, from 0 to 1; left out, ``ANIRA_DRIVER_RATIO_AUTO``, which the prepare resolves
(:ref:`usage-contract-options`).

.. js:autoclass:: ContractHandle.ContractHandle
   :short-name:
   :members: fromUrl, fromJson, hard, hardHostBlocks, hardBudget, hardWarmup, hardDriverRatio, hardRingDtype, hardVariantState, edgeCost, native, destroy
