Class AniraBindings
===================

The C ABI over one module instance, generated from ``abi/anira.yml`` into
``web/src/abi/bindings.ts``: one method per entry point under its C name
(``abi.anira_context_create(config)``), the out parameters returned, the ``anira_error`` made
by the binding and a failed status thrown as an :js:class:`AniraError`, strings in and out as
JS strings, ``anira_bool`` as ``boolean``, 64-bit integers as ``bigint``. An entry the registry
marks ``ts_returns_status`` returns its status as the C entry does and throws nothing:
``anira_handler_set_plan``, ``anira_handler_set_variant``, ``anira_handler_set_backend`` and
``anira_handler_rt_error``. The main instance's is ``anira.abi``. The entries themselves are
documented with the C headers (:doc:`../../../api/index`).

.. js:autoclass:: bindings.AniraBindings
   :short-name:
