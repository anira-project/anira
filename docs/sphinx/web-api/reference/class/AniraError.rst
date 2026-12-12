Class AniraError
================

A failed anira status (``status``) and the message of its ``anira_error``, the web twin of
``anira::Error``, thrown by every method of :js:class:`AniraBindings` whose entry fails, and so
by the typed layer over them. Four entries return their status instead, to a caller that reads
it: the handler's selection entries and ``anira_handler_rt_error``
(:js:meth:`InferenceHandler.setPlan`, :js:meth:`InferenceHandler.setVariant`,
:js:meth:`InferenceHandler.setBackend`, :js:meth:`InferenceHandler.rtError`).

.. js:autoclass:: AniraError.AniraError
   :short-name:
   :members:
