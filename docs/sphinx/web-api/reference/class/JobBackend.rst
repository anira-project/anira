Class ext.JobBackend
====================

The "job_backend" kind on a job's options, the web twin of ``anira::ext::JobBackend``: the engine
and the provider one job runs on, whatever the handler's selection names, as
:js:meth:`InferenceHandler.setBackend` takes them, set with :js:meth:`JobOptionsHandle.ext`. The
package exports it in the ``ext`` namespace, as ``anira.hpp`` does. :ref:`web-jobs` shows it in
use.

.. js:autoclass:: ext.JobBackend
   :short-name:
   :members: backend
