Class PlanReport
================

A plan report of a handler, the web twin of ``anira::PlanReport``: what
:js:meth:`InferenceHandler.prepare` and an audio node's ``prepare`` return, and what
:js:meth:`InferenceHandler.planReport` returns anew behind every
:js:meth:`InferenceHandler.addVariant` and :js:meth:`InferenceHandler.removeVariant` (a report
taken earlier keeps the rows it had). One plan per variant, model
entry and candidate that matched, its slots and the extensions it consumes; a dense plan index
is what :js:meth:`InferenceHandler.setPlan` takes, and :js:meth:`PlanReport.find` looks one up by
its variant, engine and provider (a ``PlanQuery``, ``anira::PlanQuery``), null where C++ returns an
empty optional. A slot row (``PlanSlot``) says where its edge takes the bytes (``edgeClass``, an
``anira_edge_class``) and who moves them (``movedBy``, an ``anira_mover_flags``: nobody, anira's own
code, or the engine's runtime), with ``reason`` saying why, and the window a Streamed slot runs at
(``window`` and ``hop``, a flexible window's the smallest a call runs; ``windowDerived`` where its
spec declared none and the window was derived from the Time axis); a plan row (``PlanInfo``) names the
memory its provider computes in (``memoryKind``, an ``anira_memory_kind``: unified on the CPU path,
unknown for a device provider, since a browser exposes no device's memory kind, so its slots read
``ANIRA_EDGE_UNKNOWN``), whether the plan still runs (``state``, an ``anira_plan_state``:
``ANIRA_PLAN_REMOVED`` for a plan of a removed variant, whose row keeps its index;
:ref:`usage-variant-set`), and what the processor's ``beforeInference`` and ``afterInference``
took of the plan's measured inference time (``beforeInferenceMs``, ``afterInferenceMs``, with
``hookSource``, an ``anira_hook_source``, saying where the two come from: this prepare's pass, the
model's reused figure, an estimate for a variant added at run time, or none;
:ref:`usage-plan-report`), where the plan's inferences run (``execution``, an
``anira_execution``: worker or inline, the handler's, as
:js:meth:`InferenceHandler.getExecution` answers it; :ref:`web-inline`), and the pickup margin its
latency is sized with (``pickupMarginMs``: an idle Worker's worst pickup for a worker plan, 0 for an
inline one; :ref:`usage-pickup-margin`), and the window lengths the warm-up measured with its figure
at each (``measuredLowWindow``, ``measuredMidWindow``, ``measuredHighWindow`` and
``measuredLowMs``, ``measuredMidMs``, ``measuredHighMs``: a fixed window's one window as both ends,
a flexible window's smallest, middle and largest, from which every window's time is estimated;
:ref:`usage-flexible-windows`).

.. js:autoclass:: PlanReport.PlanReport
   :short-name:
   :members: numPlans, plans, slots, extensions, find, native
