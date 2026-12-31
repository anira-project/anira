Class Ticket
============

One Async job, the web twin of ``anira::Ticket``: what :js:meth:`InferenceHandler.submit` hands
out. ``status``, ``info`` (a ``TicketInfo``), ``error`` (a ``TicketError``), ``outputExtent``,
``inputReleased``, ``outputReady``, ``cancel`` and ``close`` answer as the C++ members do, a value
returned and a failure thrown as an ``AniraError``; ``cancel`` and ``close`` return their status.
Where the web differs: ``done``, a Promise of the job's final ``anira_ticket_status``, takes the
place of the blocking ``wait``, which the page's main thread may not do. The handler's end pump
settles it: it waits on the handler's end word (``anira_em_handler_end_word``) with
``Atomics.waitAsync``, which the inference Worker that ends a job moves and notifies, lists the
ended tickets, reads each job's record, closes its ticket and resolves ``done``; the Ticket answers
from that record from then on, and ``close`` lets go of it. The job borrows the
:js:class:`Tensor` objects its submit took until ``done`` settles. A prepare or a destroy of the
handler while the job is pending ends it with the ticket table: its end is never read, and
``done`` resolves ``ANIRA_TICKET_FAILED``, as ``anira::Ticket::wait`` answers for a ticket of a
dropped table.

.. js:autoclass:: Ticket.Ticket
   :short-name:
   :members: done, userData, native, status, info, error, outputExtent, inputReleased,
             outputReady, cancel, close
