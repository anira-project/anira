Class Tensor
============

A host tensor (``anira_tensor``) over the module's heap, the web twin of ``anira::Tensor``:
``Tensor.allocate`` makes one of the package's (zeroed, its elements on a 64-byte boundary, so a
plan that binds the slot in place binds it without a copy), and
:js:meth:`InferenceHandler.allocateInput` and :js:meth:`InferenceHandler.allocateOutput` hand out
the handler's own. ``data()`` is a typed view of the elements as the memory is now, ``native()``
the record the raw entries take. Where the web differs: the memory is the module's heap, which
``destroy()`` frees (no RAII), deferred while a job borrows the tensor (until its
:js:class:`Ticket`'s ``done`` settles); a handler's tensor goes with the handler's next prepare or
its destroy.

.. js:autoclass:: Tensor.Tensor
   :short-name:
   :members: allocate, dtype, shape, elements, data, native, destroy
