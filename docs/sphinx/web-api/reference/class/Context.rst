Class Context
=============

A context and its thread groups, whose threads anira starts as Wasm Workers; the worker module
(``options.workerModule``) is the one web-only field of a context config. ``ready()`` resolves once
every Worker is inside its loop, and rejects once one failed its boot.

.. js:autoclass:: Context.Context
   :short-name:
   :members: create, numRealtimeThreads, numNormalThreads, ready, native, destroy
