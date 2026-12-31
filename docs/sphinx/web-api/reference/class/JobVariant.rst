Class ext.JobVariant
====================

The "job_variant" kind on a job's options, the web twin of ``anira::ext::JobVariant``: the variant
one job runs on, whatever the handler's selection names, set with
:js:meth:`JobOptionsHandle.ext` (``options.ext(new ext.JobVariant({ variant: 1 }))``). The package
exports it in the ``ext`` namespace, as ``anira.hpp`` spells it (the web spells the
two job kinds; a model entry's and a context's kinds come with their JSON files). :ref:`web-jobs` shows it in use.

.. js:autoclass:: ext.JobVariant
   :short-name:
   :members: variant
