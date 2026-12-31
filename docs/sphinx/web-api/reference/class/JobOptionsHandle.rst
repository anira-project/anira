Class JobOptionsHandle
======================

An Async job's options (``anira_job_options``), the web twin of ``anira::JobOptionsHandle``, minted
from a ``JobOptions`` (``headTrim``, ``tailFlush``, ``pad`` and ``stream``, the library's defaults
where one is left out) for :js:meth:`InferenceHandler.submit`; build it once and reuse it across
submits. A per-job extension is set typed, ``ext`` (the two kinds the submit consumes itself,
:js:class:`ext.JobVariant <JobVariant>` and :js:class:`ext.JobBackend <JobBackend>`, as ``anira::JobOptionsHandle::ext``
takes ``anira::ext::JobVariant`` and ``anira::ext::JobBackend``), or as JSON, ``extJson`` (any
kind). Where the web differs: no ``onEnd`` (WebAssembly refuses a wake in an inference Worker's
realm with ``ANIRA_ERROR_NOT_SUPPORTED``; the :js:class:`Ticket`'s ``done`` tells the page of the
end), and the handle is destroyed with ``destroy()``, which frees the records ``ext`` minted.
:ref:`web-jobs` shows them in use.

.. js:autoclass:: JobOptions.JobOptionsHandle
   :short-name:
   :members: create, ext, extJson, native, destroy
