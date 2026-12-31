.. _usage-processing:

Real-time processing
====================

In the host's audio callback every value crosses as an :cpp:class:`anira::Tensor`, a plain
descriptor of your memory: the audio blocks as planar tensors over the host's channel pointers,
built once at prepare, the Static values whole. The entries are ``noexcept`` and
``ANIRA_NONBLOCKING``: they never allocate or throw, and they wait only where the contract's
driver ratio asks for it (:ref:`usage-ratio-wait`).

.. code-block:: cpp

    // At prepare: the pointer array the tensor refers to, and the tensor over it
    std::array<float*, 2> channels{};
    anira::Tensor audio = anira::Tensor::from_host_planar<float>(
        std::span<float* const>(channels), std::array<int64_t, 2>{2, max_block});

    // The callback: store the pointers and the sample count, then process in place
    void process_block(float* const* audio_data, size_t num_samples) noexcept {
        channels = {audio_data[0], audio_data[1]};
        audio.shape[1] = static_cast<int64_t>(num_samples);
        size_t delivered = 0;
        const anira_status st = inference_handler.process(audio, 0, audio, 0, &delivered);
        // ANIRA_OK: num_samples delivered; ANIRA_MISSED: the miss policy filled the block
    }

.. _usage-slots:

Slots
-----

A tensor is addressed by its **slot**: its position in the model config's ``inputs`` or
``outputs`` list, counted from 0, whatever its role, State tensors included. Every entry, the
latency vector, the plan report and a processor's accessors use that one number. The two lists are
unrelated, so the single forms name a slot per side: a model with ``data`` at input 1 and
``processed_data`` at output 0 calls ``process(in, 1, out, 0)``. The role decides which entries take
a slot: a Streamed slot the block entries, a Static slot the two Static entries, a State slot none
(anira feeds it), a Buffer slot the Async contract's. A host that does not want to hard-code a slot
resolves it by name at setup, and reads its role from the plan report (``anira_plan_slot.role``).

.. _usage-host-tensors:

Host tensors
------------

A block is logically ``[channels, samples]`` (``[1, samples]`` for a spec without a Channel axis),
its sample count is ``shape[1]``, and its dtype must be the slot's ring dtype (the model's unless
the contract names another, :ref:`usage-dtypes`). The memory is host memory (``ANIRA_DOMAIN_HOST``
or ``ANIRA_DOMAIN_HOST_PINNED``), described one of three ways, and the two sides of a call may
differ:

- **Planar**, one pointer per channel (what JUCE and CLAP hand out): ``Tensor::from_host_planar``
  (``anira_tensor_init_host_planar``). The tensor borrows the pointer *array*, read at each call, so
  a host that rewrites the pointers in it per callback needs nothing else; a host whose array itself
  moves (``juce::AudioBuffer::getArrayOfWritePointers``) fills the tensor in the callback, which is
  legal there (a field fill, ``ANIRA_NONBLOCKING``):

  .. code-block:: cpp

      const int64_t shape[2] = {buffer.getNumChannels(), buffer.getNumSamples()};
      anira_tensor block;
      anira_tensor_init_host_planar(&block, buffer.getArrayOfWritePointers(),
                                    (uint32_t)buffer.getNumChannels(), ANIRA_DTYPE_F32, 2, shape);
      anira_handler_process(handler, &block, 0, &block, 0, NULL);

- **One block read by strides**, in elements: contiguous channels are ``{samples, 1}``, an
  interleaved block (miniaudio, most device callbacks) ``{1, channels}``, assigned on the record:

  .. code-block:: c

      const int64_t shape[2] = {2, (int64_t)frame_count};
      anira_tensor in, out;
      anira_tensor_init_host(&in, (void*)frames_in, ANIRA_DTYPE_F32, 2, shape);
      in.flags |= ANIRA_TENSOR_READ_ONLY;
      anira_tensor_init_host(&out, frames_out, ANIRA_DTYPE_F32, 2, shape);
      in.strides[0] = out.strides[0] = 1;
      in.strides[1] = out.strides[1] = 2;   /* the channel count */
      anira_handler_process(handler, &in, 0, &out, 0, &delivered);

- **One packed block**, all-zero strides (read as ``{samples, 1}``).

In place, for a model whose input and output blocks have the same shape, is the same tensor on both
sides; separate input and output are two tensors, the input's
over ``const float* const*`` with ``ANIRA_TENSOR_READ_ONLY``. anira writes the memory an output
names, never a descriptor, so the tensors are built once and reused. Every tensor of a call is
validated before anything moves, in the order rank, domain, flags, shape, dtype, memory, strides,
then the count against the block, the input before the output. A refusal writes no ring:

- ``ANIRA_ERROR_INVALID_ARGUMENT``: a rank other than 2 (which catches the zeroed record a refused
  factory leaves), a domain other than those two, ``READ_ONLY`` on an output, ``shape[0]`` other
  than the slot's channel count, a negative ``shape[1]``, and with ``shape[1]`` above 0: NULL memory,
  a plane count other than ``shape[0]``, a NULL plane, a negative stride, a stride of 0 on an axis longer than 1 (unless all are 0), a channel off
  the element size's alignment, or a ``shape[1]`` above one host block on the slot's stream (``ceil``
  of the block: a call carries one declared block at most);
- ``ANIRA_ERROR_NOT_SUPPORTED``: a flag bit this library does not know;
- ``ANIRA_ERROR_CONFIG``: a dtype other than the ring's (nothing converts; the log line names both
  remedies, :ref:`usage-dtypes`).

The memory is borrowed until the call returns; ``release``, ``manager_ctx`` and ``acquire`` are not
read. Under ``ANIRA_MISS_BYPASS``, input and output memory
that overlap under two different descriptions are undefined on a miss; the same tensor on both sides
is left where it is.

.. _usage-entries:

The entries
-----------

.. code-block:: cpp

    inference_handler.process(input, 0, output, 0, &delivered);   // one block in, one out
    inference_handler.push_data(input, 0);                       // decoupled: push ...
    inference_handler.pop_data(output, 0, &received);            // ... and pop, at most shape[1]
    inference_handler.process(inputs, outputs, delivered.data()); // one tensor per slot of each side

The block entries are ``[driver-thread]`` and ``ANIRA_NONBLOCKING``; ``process`` and ``pop_data``
wait for their block only under a driver ratio above 0 (:ref:`usage-ratio-wait`).

- ``process(in, in_slot, out, out_slot, &delivered)`` moves one block in and one out, of any size up
  to ``host_block_max``. The output tensor's ``shape[1]`` is the request.
- ``push_data`` and ``pop_data`` split the halves for hosts that produce and consume at different
  rates; call both from the same thread. ``push_data`` also collects finished inferences while the
  receive rings have room, so push-only use works for a model whose results leave through Static
  outputs; a Streamed output must still be popped (unread, its samples stay, anira stops collecting
  into the full ring and logs "Output stream not consumed").
- **The forms over every slot** (``process(inputs, outputs, delivered)``, ``push_data(inputs)``,
  ``pop_data(outputs, delivered)``; C ``_multi``) take exactly one tensor per slot of the model
  config's lists (``num_inputs`` / ``num_outputs`` are the lists' lengths): a Streamed slot's block,
  a Static slot's whole tensor, and an empty tensor (rank 1 or more, an extent of 0; its memory is
  not read, so NULL is legal) for a slot the call leaves out and at every State position, where
  anything else is ``ANIRA_ERROR_INVALID_ARGUMENT``. They are the sequence they abbreviate:
  ``set_static_input`` for every non-empty Static input, the stream over the Streamed slots,
  ``get_static_output`` for every non-empty Static output; every element is validated first.
- ``delivered`` is a nullable pure out parameter, written on every return: zeroed, then on
  ``ANIRA_OK`` the ``shape[1]`` of each Streamed output, and 0 on ``ANIRA_MISSED`` and on a failure.
  A carried Static output reports its element count on ``ANIRA_OK`` and on ``ANIRA_MISSED`` alike;
  a State slot always 0.

.. _usage-status:

Statuses and the real-time error
--------------------------------

Every entry returns an ``anira_status``: ``ANIRA_OK`` when the block was delivered in full;
``ANIRA_MISSED`` when its inference had not completed, a success whose buffers hold what the miss
policy chose (:ref:`usage-miss-policy`); or a failure, which pushes nothing and leaves every
delivered count 0. A refusal carries no
``anira_error``: the entry records the status in ``rt_error()`` (``anira_handler_rt_error``,
readable from any thread and any callback; cleared by ``prepare`` and ``reset``) and logs once
through the real-time queue (:ref:`logging-realtime`); a miss is not recorded.
``get_available_samples(slot, channel, &count)`` collects completed inferences and reports what
waits in an output ring (right after prepare, the latency).

The block entries, their ``_wait`` twins and ``get_available_samples`` read the handler's plan
table through a reader slot they hold until they return, so that a control thread can add or
remove a model variant while the stream runs (:ref:`usage-variant-set`). The handler has one such
slot: these entries are the driver thread's and never overlap on one handler, and a ``_wait`` twin
is a driver entry on whatever thread calls it, for the length of its wait. An entry that finds the
slot held, because a second thread drives the handler, returns ``ANIRA_ERROR_CONCURRENT_CALL``:
nothing moved, and the status is recorded in ``rt_error()`` and logged once, as a contract
violation.

.. _usage-static:

Static tensors
--------------

A Static tensor travels whole, in the spec's shape and dtype, any dtype, a Channel axis of any
extent included; one ``Tensor::from_host`` over the spec's extents builds it (all-zero strides are
packed row-major; other strides are read and written as given). The example's model has a
Streamed audio tensor at slot 0 of each side, a Static ``control`` input ``[1, 1, 4]`` at input slot
1 and a Static ``confidence`` output ``[1, 1, 1]`` at output slot 1:

.. code-block:: json

    {
      "inputs": [
        { "name": "audio_in", "axes": [["batch", 1], ["channel", 1], ["time", 2048]] },
        { "name": "control", "role": "static", "axes": [["batch", 1], ["channel", 1], ["any", 4]] }
      ],
      "outputs": [
        { "name": "audio_out", "axes": [["batch", 1], ["channel", 1], ["time", 2048]] },
        { "name": "confidence", "role": "static", "axes": [["batch", 1], ["channel", 1], ["any", 1]] }
      ]
    }

.. code-block:: cpp

    std::array<float, 4> control{};
    float confidence = 0.0F;
    const anira::Tensor control_tensor =
        anira::Tensor::from_host(control.data(), ANIRA_DTYPE_F32, std::array<int64_t, 3>{1, 1, 4});
    const anira::Tensor confidence_tensor =
        anira::Tensor::from_host(&confidence, ANIRA_DTYPE_F32, std::array<int64_t, 3>{1, 1, 1});

    void process_block(size_t num_samples, float gain, float threshold) noexcept {
        control = {gain, threshold, 0.0F, 0.0F};
        inference_handler.set_static_input(1, control_tensor);   // every inference from now on sees it
        audio.shape[1] = static_cast<int64_t>(num_samples);
        inference_handler.process(audio, 0, audio, 0);
        inference_handler.get_static_output(1, confidence_tensor); // the latest collected inference's
    }

- ``set_static_input(slot, tensor)`` stores an input in the handler's own store (sized and zeroed at
  create, untouched by prepare and reset); every inference submitted afterwards sees it whole
  (materialised when the chunk is formed), so a value set between two calls never tears.
- ``get_static_output(slot, tensor)`` reads the value the latest collected inference produced, all
  zeros before the first; a chunk that completed as zeros (dropped, or failed) captures nothing.
- Both are ``[thread-safe]`` and ``ANIRA_NONBLOCKING``, legal from create on (a value set before
  prepare survives it), from the callbacks of a prepare and of ``add_variant``, and beside the
  playing stream: a UI thread stores a parameter and reads a meter directly, while the audio
  thread processes. Neither allocates or locks, and the audio thread never waits for the other
  thread:

  - an input slot holds three buffers (the one the chunks read, the one a store writes, the one
    that changes hands), so the driver thread takes the value stored last without a wait and
    without a retry;
  - an output is written by the driver thread behind a sequence counter; a read on another thread
    that overlaps that write takes its copy again. It takes no lock and holds the driver thread
    up by nothing, but it has no fixed bound (it copies again for as long as captures land
    inside its copy), so it does not belong on a thread that can keep the driver thread from
    running, such as a real-time thread of higher priority on the same core.

- **One store of a slot at a time.** A ``set_static_input`` that meets another thread inside its
  store of the same slot stores nothing and returns ``ANIRA_ERROR_CONCURRENT_CALL``: a legal
  overlap, not recorded in ``rt_error()``; store again. Of two stores that do not overlap the later
  one wins. A ``_multi`` form that meets such a store leaves that element out and processes its
  block (the audio thread waits for no other writer); a host that carries a slot in its ``_multi``
  calls and stores it from a UI thread as well gets whichever came last.
- "Fits" is a check, never a clamp: another rank or extent is ``ANIRA_ERROR_INVALID_ARGUMENT``,
  another dtype ``ANIRA_ERROR_CONFIG``, ``ANIRA_TENSOR_PLANAR`` or an unknown flag
  ``ANIRA_ERROR_NOT_SUPPORTED``; a slot out of range or not Static, NULL or misaligned memory, a
  negative stride and ``READ_ONLY`` on the output are ``ANIRA_ERROR_INVALID_ARGUMENT``. Every refusal
  is recorded in ``rt_error()``.
- A single block form never names a Static slot (``ANIRA_ERROR_INVALID_ARGUMENT``). On a missed block
  a carried Static output holds the stored value under every policy; under ``ANIRA_MISS_CALLBACK``
  it is filled with the stored value first, and what the function writes reaches the caller's memory
  only, never the store. A Static output reports a latency of 0.

.. _usage-one-sided:

Generators and analysers
------------------------

Streams may sit on one side only, and the anchor resolves to that side.

- **A generator** has no Streamed input: each ``process`` or ``pop_data`` adds the requested sample
  count on the anchored output to the demand, and one inference is submitted per output hop
  demanded, capturing the Static values current at that call; ``push_data`` never submits.
  ``get_latency`` counts from the first pull after prepare or reset.

  .. code-block:: cpp

      parameter = frequency;
      inference_handler.set_static_input(0, parameter_tensor);   // captured at submission
      output.shape[1] = static_cast<int64_t>(num_samples);
      inference_handler.pop_data(output, 0);                      // submits on demand

- **An analyser** has no Streamed output: push the stream and read the latest result
  (``get_static_output``), which updates whenever results are collected (by any ``process``,
  ``push_data``, ``pop_data`` or ``get_available_samples``) and reads 0 before the first.

.. _usage-ratio-wait:

The driver ratio's wait
-----------------------

The contract's ``driver_ratio`` (:ref:`usage-contract-options`) is the share of each host block's
period the driver thread may spend waiting for inference. At 0, what ``ANIRA_DRIVER_RATIO_AUTO``
resolves to under worker execution, the block entries never wait: a block whose inference is not
done is a miss. A call reads the monotonic clock once, when it pushes its first chunk to the
inference threads, to date the chunks' deadlines (:ref:`latency-deadline`); a call that hands them
none reads none. An inline handler (``ANIRA_EXECUTION_INLINE``, :ref:`usage-execution`) never
waits whatever its ratio: its call runs the inferences it completes itself, before it collects, so
its block is never late, and its ``_wait`` twins wait for nothing either. A hybrid handler
(``ANIRA_EXECUTION_HYBRID``, :ref:`its contract option <usage-hybrid>`) waits by the same rule for
the chunks the inference threads took, and only when a wait can come (a chunk of an earlier call is
in flight, or the call shared its chunks): a call that runs everything itself and has nothing in
flight reads no clock; its ``_wait`` twins wait by their timeout instead of the ratio. Above 0, a
worker handler's ``process`` and ``pop_data`` (both forms) wait for the call's block when the call
requests a Streamed output, and the one clock read of the call is at its start, which the deadlines
of its chunks count from too:

- the deadline counts from the call's start: the ratio times the period of the call's own block, the
  ``shape[1]`` of the anchored tensor at ``host_rate``; a call that does not carry the anchored slot
  (a pop of an input-driven model, a ``_multi`` form that leaves it out) takes the block the last call
  that carried it moved, capped at ``host_block_max``. A host of 64-sample callbacks under a range up
  to 1024 waits a share of 64 samples, as the latency counts it;
- the wait ends as soon as the block is deliverable, by the rule of a ``_wait`` twin with a finite
  timeout (:ref:`usage-wait`), and over a range whose calls collect what they submit (below) once
  the call's own inferences are collected too; a block not done at the deadline is
  ``ANIRA_MISSED``, not recorded, and the next call discards its late samples;
- the latency is sized for that wait (:doc:`../latency`), so a block the inference completes within
  it is delivered, where at 0 the latency holds a block more;
- a call that requests no Streamed output (a push, a sink's ``process``, a ``_multi`` form that pops
  nothing) never waits; later calls collect its inferences, and only a ``_wait`` twin waits for it;
- the wait is made whether or not an inference thread is inside its loop, bounded by its deadline:
  a host thread that lends itself through ``anira_inference_thread_execute`` meanwhile can complete
  the inference. On a context that starts no inference threads of its own ``prepare`` logs a Warning
  for a ratio above 0; without a host thread that lends itself (``anira_inference_thread_run_loop``
  or ``anira_inference_thread_execute``) every block waits to its deadline and misses.

The entries keep ``ANIRA_NONBLOCKING``: setting a ratio above 0 is the host's decision to accept a
wait of that share of every block on its thread. The wait follows the contract's ``driver_wait``
(:ref:`usage-driver-wait`; on WebAssembly it polls the completion word in a busy loop, without a
CPU pause hint: the audio worklet and the main thread may not block), and the wait itself runs
outside RealtimeSanitizer's scope. So does one more step, at any ratio: under the context's
``ANIRA_WAIT_BLOCKING`` (the default natively, :ref:`usage-context`) a call that pushes chunks to
the run list wakes the inference threads asleep on their group's semaphore once, a system call on
the driver thread made only while one sleeps there (on Apple platforms one ``semaphore_signal``
per thread woken), outside the scope (the wake alone); under ``ANIRA_WAIT_SPIN_BACKOFF`` the
push makes no system call. Everything else of the call stays checked. The non-real-time
mode (``set_non_realtime``) is not this wait: there every collection waits for every inference,
and RealtimeSanitizer reports it inside a nonblocking entry. Each handler's ratio is its own:
several handlers on one driver thread may each spend their share of every block, and together
more than one period. The 2.x ``blocking_ratio`` is this ratio: the 2.x class's blocking
``process`` is the ordinary entry. On an audio thread such a wait is a priority inversion by
construction: the audio thread waits for an inference that only an inference thread, at a lower
priority (:ref:`troubleshooting-thread-order`), can complete, and a semaphore or a futex has no
owner to inherit the priority; only the ratio's share of the block bounds it.

.. _usage-wait:

The ``_wait`` twins
-------------------

``process_wait`` and ``pop_data_wait`` (each in both forms) wait for the block's inference by the
host's timeout instead of the driver ratio: ``timeout_ms >= 0`` milliseconds, or
``ANIRA_WAIT_FOREVER``. Any other negative value, and NaN, is ``ANIRA_ERROR_INVALID_ARGUMENT``,
recorded (the alpha's ``ANIRA_WAIT_CONTRACT`` is gone: the ordinary entry waits by the ratio). In C++
the timeout comes before the optional ``delivered``; the C twins (``anira_handler_process_wait``,
``_process_multi_wait``, ``_pop_data_wait``, ``_pop_data_multi_wait``) append it as the last
parameter.

What a twin waits for depends on its timeout:

- **A finite timeout** counts from the start of the call
  and waits only until the call's block is deliverable: until every requested Streamed output's ring
  holds the block, and the late samples a missed block before it left to discard. It does not wait
  for later inferences in flight: one done by the time the block is ready is collected by this
  call, one not done yet by a later call, and a Static output it captures arrives with the call
  that collects it.
- **A range whose calls collect what they submit**: where every call's inferences, run from idle
  inference threads, end inside the call's own wait at every block of the range, the latency and
  the inference slots count on each call collecting the inferences it submitted
  (:ref:`latency-sequences`). There a call with a finite timeout, and the ordinary entries under a
  driver ratio, also wait until those are collected, at most to the same deadline; a block
  deliverable when it passes is no miss; a pop after a push waits for what the push submitted. One
  that returned with its block would leave them to the next call, which under a burst host can
  start at once and need them within its own, shorter wait. Such a call spends some of its share on
  every call, not only on a late block. A call that requests no Streamed output still never waits
  in the ordinary entries.
- **A call that requests no Streamed output** (a sink's ``process``, a ``_multi`` form that pops
  nothing) has no block: with a finite timeout its twin waits until the inferences the call itself
  submitted are collected, so their Static outputs arrive with it. The ordinary entries never wait
  for such a call, whatever the driver ratio; later calls collect its inferences.
- **ANIRA_WAIT_FOREVER** collects every inference in flight, the call's own included, and returns
  with all of them: a deterministic stream for an offline render.

A twin waits for each inference on its completion word, by the contract's ``driver_wait``
(:ref:`usage-driver-wait`). A collection that does not wait reads the words alone and never touches
a semaphore.

They are ``[any-thread, blocking]``, not ``ANIRA_NONBLOCKING``: a wait on the real-time thread is
the host's decision, trading real-time safety for a smaller latency (on WebAssembly every wait
spins), and a priority inversion by construction: the audio thread waits for an inference only a
lower-priority inference thread can complete, which no priority inheritance helps (a semaphore or
a futex has no owner), so only the timeout bounds the wait. A block not completed at
the timeout is ``ANIRA_MISSED``; the next call discards its late samples before it delivers its own
block. Without an inference thread inside its loop (anira's, or a host
thread in ``anira_inference_thread_run_loop``; a host pumping ``execute`` does not count) a twin
does what the nonblocking entry does and returns ``ANIRA_ERROR_INVALID_STATE`` with the counts that
delivered. A push never waits.

.. _usage-driver-wait:

How the driver thread waits
---------------------------

Every wait of the driver thread for an inference follows the contract's ``driver_wait``
(``Hard::driver_wait``, ``hard_driver_wait``; ``"driver_wait"`` in the file,
:ref:`usage-contract-options`): the ordinary entries under a driver ratio above 0, the ``_wait``
twins, the 2.x class's ``set_non_realtime`` and deadline ``pop_data``, and the warm-up pass of a
``prepare`` and of an ``add_variant``, which wait on the thread that calls them.

- ``ANIRA_WAIT_BLOCKING``, the default natively: the thread spins through the backoff schedule's
  immediate and paused looks at the inference's completion word (:ref:`usage-backoff`; the idle
  inference threads' wait for work under ``ANIRA_WAIT_BLOCKING`` too), then registers as the
  inference's waiter and sleeps on its semaphore, which the inference thread releases when it
  completes the inference; the wait ends at the completion or at the deadline. A semaphore is
  released only for a registered waiter.
- ``ANIRA_WAIT_SPIN_BACKOFF``: the thread polls the inference's completion word with the backoff
  the idle inference threads use (:ref:`usage-backoff`), every sleep no longer than the time left
  to the deadline. No system call while the inference is about to complete, CPU instead. It
  notices a completion up to one sleep late, which costs the host's callback time and never a
  miss: the wait looks at the inference before it looks at the deadline
  (:ref:`usage-pickup-margin`).

A call that does not wait (a driver ratio of 0, a push, a call that requests no Streamed output)
reads the completion words alone and touches no semaphore, under either. ``driver_wait`` and the
context's idle waits are independent: a thread group's idle wait (``realtime_idle_wait(wait)``,
``normal_idle_wait(wait)``, :ref:`usage-thread-groups`) is how an idle inference thread waits for
work, and nothing else, so all four combinations work. Each slot
row of the plan report (``wait_strategy``, the plan line's ``wait``) says the handler's
``driver_wait`` as the prepare resolved it.

On WebAssembly the driver thread is the audio worklet or the page's main thread, and neither may
block: ``driver_wait`` defaults to ``ANIRA_WAIT_SPIN_BACKOFF`` there (a new contract and a contract
file without the key read it back, and TypeScript's ``driverWait`` left out sets nothing), a
``ANIRA_WAIT_BLOCKING`` the host sets resolves to it at prepare with an Info record, and a wait
polls the completion word in a busy loop, without a sleep and without a CPU pause hint (anira
issues none on WebAssembly).

What the waits cost where, as the backoff probe measured them (:ref:`usage-backoff`):

- **Linux, Android and Apple platforms:** a ``BLOCKING`` wait sleeps in the operating system's
  own wait (a futex, a Mach semaphore), which a completion ends at once; it ends at its deadline
  as late as the kernel's timer allows: about 50 µs on Linux outside the real-time class, and on
  Apple platforms one short sleep late, about 0.4 ms on the CI's macOS image (it sleeps 100 µs
  at a time, since the kernel stretches a longer Mach timeout far past its length, and wakes
  once per sleep while the wait lasts). On Linux arm64 the C++ library's timed semaphore wait,
  which anira used before #281, ended up to about half the wait late (0.6 ms on a 1 ms wait,
  7 ms on a 10 ms one, p99), and libc++'s, on Apple platforms, slept through a release
  (:ref:`the measurement <usage-semaphore-wait>`, ``src/utils/NativeSemaphore.h``).
- **Windows:** a plain sleep and a timed wait end at the next tick of the system's timer
  (15.6 ms), so anira's waits end on high-resolution waitable timers instead (#282): a
  ``SPIN_BACKOFF`` wait sleeps on its session's timer, made at the prepare, and a ``BLOCKING``
  wait's deadline is its semaphore's own timer, made with the chunk. Each ends about half a
  millisecond past its time, the timer's resolution (0.5 to 0.9 ms p99 on the CI's images), and
  a release wakes a ``BLOCKING`` waiter at once. Before Windows 10 1803 the timers are ordinary
  ones and end on the tick.
- **CPU:** a wait under either strategy spins through the schedule's first microseconds before it
  sleeps, so a wait of a few tens of microseconds is mostly spinning.

.. _usage-reset:

Resetting the stream
--------------------

``reset()`` (``anira_handler_reset``) re-anchors the stream on a transport jump or a restart: it
clears the rings, re-seeds the latency's zeros, and invalidates every inference dispatched so far
(their results are discarded and their structures reclaimed when they complete; a chunk still on
the session's ring of the run list is skipped by the thread that takes it, and a stateful
handler's go back to the pool at once while no thread holds the session). It is wait-free,
``ANIRA_NONBLOCKING`` for every configuration, a stateful one included, and clears ``rt_error()``.
Call it from the thread that drives the handler, never concurrently with ``prepare`` or destruction.
At the first chunk of the new stream, keyed on its generation:

- the declared state is zeroed (on the inference thread, so an inference in flight across the reset
  cannot seed the new stream);
- an exclusive handler's engine state is reset through the engine's ``reset``, on the inference
  thread right before the first ``process`` of the new stream (TensorFlow Lite's variable tensors, a
  registered engine's per-stream state); a stateless handler keeps nothing and is never reset;
- the processor's state is reset through its ``reset``, on the thread that runs ``pre_process``,
  before that chunk's ``pre_process``.

``reset`` does not wait for in-flight inferences: one may still run, a processor's hooks or a custom
engine included, after it returns. ``prepare`` drains them, for code that needs that guarantee. Until
they finish (at most one inference duration) their structures stay captive; fresh data that exhausts the rest (likely on a stateful
handler, whose pool is small) drops hops under the miss policy, and the stream recovers by itself.

.. _usage-processing-jobs:

Whole buffers: jobs
-------------------

A host that holds its data whole, an audio file to render or an image, does not stream it in
blocks: under an Async contract it hands anira the whole buffer as one **job** and collects it by
its ticket (:doc:`jobs`). Two examples show the two kinds of job in full, each the plain API in the
order a reader follows (:ref:`examples-benchmarks`).

**An offline render** (``examples/minimal-inference/async-offline/``): a whole buffer through a
streaming model, RAVE funk drum, as one job. Its tensors have the spec's rank, ``[1, 1, samples]``,
the destination as long as the input. anira cuts the job into the model's 2048-sample windows and
writes each window's output into the destination. The job holds the whole stream, so no buffering
latency is added; the head trim ``-1`` drops the model's own (the 2048 samples by which RAVE's
output lags its input), so output sample n answers input sample n, and the tail flush runs the
stream 2048 samples past the input's end, on zeros, so the destination's last 2048 samples are
rendered instead of left zeros (:ref:`usage-async-windows`). The host reads the progress from the
ticket while it waits:

.. code-block:: cpp

    handler.prepare(anira::Async{});
    const std::array<int64_t, 3> shape{1, 1, num_samples};
    const std::array<anira::Tensor, 1> inputs{
        anira::Tensor::from_host(input.data(), ANIRA_DTYPE_F32, shape)};
    const std::array<anira::Tensor, 1> outputs{
        anira::Tensor::from_host(output.data(), ANIRA_DTYPE_F32, shape)};
    const anira::JobOptionsHandle options(anira::JobOptions{.head_trim = {-1}, .tail_flush = true});

    anira::Ticket ticket;
    handler.submit(inputs, outputs, ticket, &options);
    anira_ticket_info info{};
    while (ticket.wait(50.0) == ANIRA_TICKET_PENDING) {
        ticket.info(info);   // the windows: chunks, chunks_done, chunks_in_order (final up to it)
        std::cout << "rendered " << info.chunks_in_order << " of " << info.chunks << " windows\n";
    }

**An image job** (``examples/minimal-inference/async-image/``): one image through an image model,
TinyImageNetwork (an RGB image ``[1, 3, 32, 32]`` in, its luma ``[1, 1, 16, 16]`` out), as one Buffer
job: one inference, its destination of the model's output shape. Its tensors come from
``allocate_input`` and ``allocate_output``, in the spec's shapes and bound in place, so the ticket
counts no copy (:ref:`usage-edges-jobs`).
