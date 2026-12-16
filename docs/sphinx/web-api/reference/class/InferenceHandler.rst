Class InferenceHandler
======================

One stream through a pipeline on a context's core, the web twin of ``anira::InferenceHandler``:
``prepare`` with a contract (a :js:class:`PlanReport` back), then stream through its audio node
(``createAudioNode``). ``setPlan``, ``setVariant`` and ``setBackend`` select the plan the next chunk
runs on and return the entry's status (an ``anira_status``), as the C++ members do; ``rtError``
returns the recorded one. ``addVariant`` and ``removeVariant`` change the variants of its
inference stage, also while the node streams (:ref:`usage-variants`). ``getDriverRatio`` answers
the driver ratio the last prepare resolved from its contract (:ref:`usage-contract-options`), and
``getExecution`` the execution it resolved, worker or inline (:ref:`web-inline`).

.. js:autoclass:: InferenceHandler.InferenceHandler
   :short-name:
   :members: create, prepare, planReport, numEntries, getLatency, getLatencies, setStaticInput,
             rtError, setPlan, getPlan, getDriverRatio, getExecution, setVariant, setBackend,
             addVariant,
             removeVariant, createAudioNode, native, destroy
