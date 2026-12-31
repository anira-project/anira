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
inference Workers, ``ANIRA_EXECUTION_INLINE`` in the audio node's render callback in the audio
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
(:ref:`usage-driver-wait`). ``hardHostBlockQuantum`` (the ``hostBlockQuantum`` field, the fourth
argument of ``hardHostBlocks``, the contract file's ``"host_block_quantum"``) is the quantum of the
range, whose multiples between the two ends are its blocks, in anchor elements; left out, none is
declared and the range counts the multiples of one anchor element, or of ``hostBlockMin`` where
that is smaller (:ref:`usage-fractional-blocks`). ``scheduling`` (the ``scheduling`` field of either
kind's options, the contract file's ``"scheduling"``) is the handler's scheduling class and value, a
``Scheduling`` (``{ policy, value }``, the twin of ``anira::Scheduling``): ``ANIRA_SCHEDULING_REALTIME`` with a
priority from 1 to 99, ``ANIRA_SCHEDULING_NORMAL`` with a nice value from -20 to 19 (an Async
contract's only: a Hard contract throws ``ANIRA_ERROR_CONFIG``), or ``ANIRA_SCHEDULING_AUTO`` with
0, the default, which the prepare resolves (a Hard handler: ``REALTIME`` 80;
:js:meth:`InferenceHandler.getScheduling`, :ref:`usage-contract-options`).

``ContractHandle.async(anira, options)`` builds an Async contract from an ``AsyncContractOptions``
(``deadlineMs``, ``onLate``, ``parallel``, ``maxTickets``, ``windowMax``, ``hostBlockMax``,
``edgeCost``, ``scheduling``; the twin of ``anira::Async``, :ref:`usage-async`),
``asyncDeadline``, ``asyncPolicy``, ``asyncWindowMax`` and ``asyncHostBlockMax`` set it on a handle
(``windowMax``, the host's limit on one inference of a job, and ``hostBlockMax``, the longest
continued job, both in anchor elements, are numbers where the C entries take 64-bit integers,
bounded by ``Number.MAX_SAFE_INTEGER`` there too; ``undefined`` is no limit or none, and a value
that is no positive safe integer throws ``ANIRA_ERROR_INVALID_ARGUMENT``), and
a handle's ``async()`` reads an Async contract back into those options, a loaded file's alike:
``ContractHandle.async(anira, contract.async())`` gives an equal contract. A handler prepares
under an Async contract, whose jobs a page submits through the C entries in this pre-release (the
TypeScript ``Ticket`` comes later in M3); the Async calls on a Hard contract, and the Hard ones on an
Async contract, throw ``ANIRA_ERROR_WRONG_CONTRACT``.

.. js:autoclass:: ContractHandle.ContractHandle
   :short-name:
   :members: fromUrl, fromJson, hard, async, hardHostBlocks, hardHostBlockQuantum, hardBudget, hardWarmup, hardExecution, hardDriverRatio, hardDriverWait, hardRingDtype, hardVariantState, asyncDeadline, asyncPolicy, asyncWindowMax, asyncHostBlockMax, edgeCost, scheduling, native, destroy
