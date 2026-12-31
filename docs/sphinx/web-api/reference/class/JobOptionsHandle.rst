Class JobOptionsHandle
======================

An Async job's options (``anira_job_options``), the web twin of ``anira::JobOptionsHandle``, minted
from a ``JobOptions`` (``headTrim``, ``tailFlush``, ``pad`` and ``stream``, the library's defaults
where one is left out) for :js:meth:`InferenceHandler.submit`; build it once and reuse it across
submits. Where the web differs: no ``onEnd`` (WebAssembly refuses a wake in an inference Worker's
realm with ``ANIRA_ERROR_NOT_SUPPORTED``; the :js:class:`Ticket`'s ``done`` tells the page of the
end), a per-job extension is set as JSON alone (``extJson``), and the handle is destroyed with
``destroy()``.

.. js:autoclass:: JobOptions.JobOptionsHandle
   :short-name:
   :members: create, extJson, native, destroy
