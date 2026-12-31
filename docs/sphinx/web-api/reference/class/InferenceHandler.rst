Class InferenceHandler
======================

One stream through a pipeline on a context's core, the web twin of ``anira::InferenceHandler``:
``prepare`` with a contract (a :js:class:`PlanReport` back), then stream through its audio node
(``createAudioNode``). ``setPlan``, ``setVariant`` and ``setBackend`` select the plan the next chunk
runs on and return the entry's status (an ``anira_status``), as the C++ members do; ``rtError``
returns the recorded one. ``addVariant`` and ``removeVariant`` change the variants of its
inference stage, also while the node streams (:ref:`usage-variants`). ``getDriverRatio`` answers
the driver ratio the last prepare resolved from its contract (:ref:`usage-contract-options`),
``getExecution`` the execution it resolved, worker or inline (:ref:`web-inline`), and
``getScheduling`` the scheduling class and value it resolved (a Hard handler's ``AUTO`` is
``REALTIME`` 80; ``AUTO`` and 0 while unprepared). Under an Async contract ``submit`` takes a job
from the page's main thread and hands out its :js:class:`Ticket`, whose ``done`` settles once the
job has ended; ``ended`` lists the ended tickets, ``jobCounts`` counts the jobs, and
``allocateInput``, ``allocateOutput`` and ``freeTensor`` hand out and take back the handler's own
:js:class:`Tensor` objects. Where the web differs from ``anira.hpp``: no ``wait_ended`` and no
``for_each_ended`` (the handler's end pump reads every job's end and closes its ticket), a
refused submit throws (``ANIRA_ERROR_CAPACITY`` for a full ticket table), and two checks the C
entries leave to the host: ``submit`` refuses another handler's tensor of ``allocateInput`` or
``allocateOutput`` (``ANIRA_ERROR_INVALID_ARGUMENT``), and ``destroy`` inside a callback of one of
the handler's control entries throws ``ANIRA_ERROR_INVALID_STATE`` and changes nothing.

.. js:autoclass:: InferenceHandler.InferenceHandler
   :short-name:
   :members: create, prepare, planReport, numEntries, getLatency, getLatencies, setStaticInput,
             rtError, setPlan, getPlan, getDriverRatio, getExecution, getScheduling, setVariant,
             setBackend,
             addVariant,
             removeVariant, submit, ended, jobCounts, allocateInput, allocateOutput, freeTensor,
             createAudioNode, native, destroy
