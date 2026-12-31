// Async jobs from a page (#362): the web package's submit, its Tickets and its end pump against
// the inference Workers of a context. A context of two Wasm Workers importing async-worker.js,
// whose engine scales its input by its model's weight (y = weight * x) and counts what it runs in
// a block of the page's in the module's memory (async-block.js), whose gate holds a job's
// inferences until the page opens it. Checked:
// - an offline render through Ticket.done: one Streamed job of a second of audio, cut into
//   windows of 128, awaited; its output the input times the weight, exactly, and its ticket
//   closed by the end pump;
// - a frame-sized Buffer job, as a renderer submits one: the handler's own tensors of an RGBA
//   frame of 160 x 90, submitted in one animation frame and looked at in the next ones until it
//   ended (its done awaited only behind the check, to let go of the tensors): one inference,
//   exact;
// - a job's own variant and backend (ext.JobVariant, ext.JobBackend on the job's options): each
//   runs on the plan its options name, the handler's selection unmoved;
// - cancel: under one inference at a time, a job held at its first window and a job queued
//   behind it, both cancelled: both end CANCELLED ("cancelled", ANIRA_OK), the held one behind
//   the window in flight, the queued one without an inference;
// - back-pressure: under two tickets a third submit throws ANIRA_ERROR_CAPACITY and takes no job;
//   once a job has ended it goes through;
// - the wake: a job whose gate the page opens once submit has returned (the end pump's wait is
//   armed inside submit), then the main thread does nothing but await its done: the pump's
//   Atomics.waitAsync is woken by the Worker's end ("ok"), no timer is set;
// - a normal group of its own (normalThreads 2, on a module of its own): its Workers start with
//   the context and ready() resolves only once they are in their loops, before any prepare; a
//   NORMAL handler's job runs to its end, and one under a contract deadline measures its plan on
//   the normal Workers at its prepare;
// - the loop counts, on a module of its own (realtimeThreads 0, normalThreads 1): ready() waits
//   for a thread of the page's of ANIRA_THREAD_REALTIME and for the normal Worker, and the three
//   counts (the groups' threads, every thread, those that take REALTIME work) read 1, 2 and 1;
// - stop() of a thread held inside its loop (last, on a module of its own): the Worker gets 5 s,
//   then is terminated, its loop counts dropped once and its exit marked; its destroy goes through;
// - NORMAL beside Hard, on another module whose context has one Worker: an Async handler's
//   NORMAL jobs and a Hard stream rendered offline through an audio node share it. The context
//   runs no normal thread (the web's default shares the realtime Workers), so the one Worker runs
//   both; jobs' inferences end between the stream's first and last, and both are exact. (The scheduler warns that the Async work takes the Worker the Hard
//   stream's reserve covers, where a live stream could miss; the offline node waits for each
//   inference.)
// The verdict is window.anira_test_result.
import {
  ANIRA_DTYPE_F32,
  ANIRA_THREAD_REALTIME,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  JobOptionsHandle,
  ModelConfig,
  Pipeline,
  Tensor,
  anira_engine,
  ext,
  anira_rt_verdict,
  anira_scheduling,
  anira_status,
  anira_ticket_status,
  anira_warmup_mode,
  heap,
} from '../../dist/index.js'
import { BLOCK, KIND_JOB, KIND_STREAM, entryBytes } from './async-block.js'

const RATE = 48000
const QUANTUM = 128
const ENGINE_ID = 'org.anira-test.async-scale'
const WORKER_MODULE = new URL('./async-worker.js', import.meta.url)
const { ANIRA_TICKET_DONE, ANIRA_TICKET_CANCELLED, ANIRA_TICKET_PENDING } =
  anira_ticket_status
const statusName = (status) =>
  Object.keys(anira_ticket_status).find((name) => anira_ticket_status[name] === status) ??
  `${status}`

const streamed = (name) => ({
  name,
  dtype: 'float32',
  role: 'streamed',
  axes: [
    ['batch', 1],
    ['channel', 1],
    ['time', QUANTUM],
  ],
  window: { min: QUANTUM, max: QUANTUM },
})
// An RGBA frame of 160 x 90, one inference per job.
const FRAME = [1, 4, 90, 160]
const frame = (name) => ({
  name,
  dtype: 'float32',
  role: 'buffer',
  axes: [
    ['batch', FRAME[0]],
    ['channel', FRAME[1]],
    ['height', FRAME[2]],
    ['width', FRAME[3]],
  ],
})

// Exact in float32 under every weight of the page (small whole numbers and halves), never zero.
const signal = (length, seed = 0) => {
  const samples = new Float32Array(length)
  for (let i = 0; i < length; i++)
    samples[i] = (2 * (((i + seed) * 37) % 255) - 255) / 512
  return samples
}
const worstError = (actual, expected) => {
  let worst = 0
  for (let i = 0; i < expected.length; i++) {
    worst = Math.max(worst, Math.abs(actual[i] - expected[i]))
  }
  return worst
}
const scaled = (samples, weight) => samples.map((x) => weight * x)
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
// Resolves once `done()` holds, polled every millisecond; throws after `timeoutMs`.
const until = async (done, what, timeoutMs = 10000) => {
  const deadline = performance.now() + timeoutMs
  while (!done()) {
    if (performance.now() > deadline)
      throw new Error(`${what}: not within ${timeoutMs} ms`)
    await delay(1)
  }
}

// What the page builds on one module's context: the engine's blocks and models, handlers, and
// stream tensors.
const helpersFor = (anira, context) => {
  const blocks = []
  return {
    /** A block of the module's memory the engine counts in (async-block.js), its gate open or shut. */
    block(open) {
      const address = anira.module._malloc(BLOCK.WORDS * 4)
      const words = () => heap(anira.module).HEAP32
      words().fill(0, address >>> 2, (address >>> 2) + BLOCK.WORDS)
      Atomics.store(words(), (address >>> 2) + BLOCK.GATE, open ? 1 : 0)
      blocks.push(address)
      return {
        address,
        read: (index) => Atomics.load(words(), (address >>> 2) + index),
        open: () => {
          Atomics.store(words(), (address >>> 2) + BLOCK.GATE, 1)
          Atomics.notify(words(), (address >>> 2) + BLOCK.GATE)
        },
      }
    },
    /** A model of the engine over `spec`'s tensors, its entry as async-block.js's entryBytes. */
    async model(spec, weight, { block = null, kind = KIND_JOB, sleepMs = 0 } = {}) {
      const config = await ModelConfig.fromJson(
        anira,
        JSON.stringify({
          models: [{ engine: ENGINE_ID }],
          inputs: [spec('in')],
          outputs: [spec('out')],
        })
      )
      const address = block === null ? 0 : block.address
      return config.setModelBytes(
        0,
        entryBytes({ weight, sleepMs, block: address, kind })
      )
    },
    handler(config, contract) {
      const pipeline = Pipeline.create(anira).addInference(config).addEngine(ENGINE_ID)
      try {
        const handler = InferenceHandler.create(context, pipeline)
        handler.prepare(contract)
        return handler
      } finally {
        pipeline.destroy()
      }
    },
    asyncHandler(config, options = {}) {
      const contract = ContractHandle.async(anira, options)
      try {
        return this.handler(config, contract)
      } finally {
        contract.destroy()
      }
    },
    /** A stream tensor [1, 1, samples.length] holding the samples. */
    input(samples) {
      const tensor = Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, samples.length])
      tensor.data().set(samples)
      return tensor
    },
    /** A zeroed stream tensor [1, 1, length], a job's output destination. */
    destination(length) {
      return Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, length])
    },
    release() {
      blocks.forEach((address) => anira.module._free(address))
    },
  }
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  const anira = await Anira.create()
  const context = Context.create(anira, {
    realtimeThreads: 2,
    workerModule: WORKER_MODULE,
  })
  await context.ready()
  const helpers = helpersFor(anira, context)

  // An offline render: submit, await done, read.
  {
    const config = await helpers.model(streamed, 2)
    const handler = helpers.asyncHandler(config)
    const samples = signal(RATE)
    const input = helpers.input(samples)
    const output = helpers.destination(samples.length)
    const file = { name: 'one second' }
    const ticket = handler.submit([input], [output], undefined, -1, file)
    const status = await ticket.done
    const info = ticket.info()
    const worst = worstError(output.data(), scaled(samples, 2))
    check(
      status === ANIRA_TICKET_DONE &&
        worst === 0 &&
        info.chunks === RATE / QUANTUM &&
        info.chunksDone === info.chunks &&
        ticket.userData === file &&
        handler.ended().length === 0 &&
        handler.jobCounts().open === 0,
      `an offline render through Ticket.done: one Streamed job of ${samples.length} samples ` +
        `ends ${statusName(status)} in ${info.chunksDone} of ${info.chunks} windows of ` +
        `${QUANTUM}, its output the input times 2 (worst error ${worst}), its userData the ` +
        `submit's, its ticket closed by the end pump (${handler.jobCounts().open} open, ` +
        `${handler.ended().length} listed); ${info.inputCopies} input and ` +
        `${info.outputCopies} output copies`
    )
    ticket.close()
    input.destroy()
    output.destroy()
    handler.destroy()
    config.destroy()
  }

  // A frame-sized Buffer job, as a renderer submits one: in one animation frame, looked at in
  // the next ones.
  {
    const config = await helpers.model(frame, 3)
    const handler = helpers.asyncHandler(config)
    const input = handler.allocateInput(0)
    const output = handler.allocateOutput(0)
    const pixels = signal(input.data().length, 7)
    const shapes = `${input.shape.join('x')} -> ${output.shape.join('x')}`
    const looked = await new Promise((resolve, reject) => {
      let ticket = null
      let frames = 0
      const timer = setTimeout(
        () => reject(new Error('the frame job: not within 10 s')),
        10000
      )
      const onFrame = () => {
        frames += 1
        if (ticket === null) {
          input.data().set(pixels)
          ticket = handler.submit([input], [output])
        } else if (ticket.status() !== ANIRA_TICKET_PENDING) {
          clearTimeout(timer)
          resolve({ ticket, frames })
          return
        }
        requestAnimationFrame(onFrame)
      }
      requestAnimationFrame(onFrame)
    })
    const status = looked.ticket.status()
    const info = looked.ticket.info()
    const worst = worstError(output.data(), scaled(pixels, 3))
    check(
      status === ANIRA_TICKET_DONE && worst === 0 && info.chunks === 1,
      `a frame-sized Buffer job (${shapes}, the handler's own tensors): submitted in an ` +
        `animation frame, seen ${statusName(status)} by a look ${looked.frames - 1} frames ` +
        `later, one inference (${info.chunks}), its output the frame times 3 (worst error ` +
        `${worst}); ${info.inputCopies} input and ${info.outputCopies} output copies`
    )
    await looked.ticket.done
    looked.ticket.close()
    handler.freeTensor(input)
    handler.freeTensor(output)
    handler.destroy()
    config.destroy()
  }

  // A job's own variant and backend (ext.JobVariant, ext.JobBackend): variant 0 has a plan on
  // each of two engines (the same code under two ids, weights 2 and 5), variant 1 one on the
  // first (weight 3). The handler's selection is plan 0, variant 0 on the first engine; a job
  // whose options name variant 1, and one whose options name the second engine, run there
  // instead, and the selection does not move.
  {
    const ENGINE_B = 'org.anira-test.async-scale-b'
    const bothEngines = await ModelConfig.fromJson(
      anira,
      JSON.stringify({
        models: [{ engine: ENGINE_ID }, { engine: ENGINE_B }],
        inputs: [streamed('in')],
        outputs: [streamed('out')],
      })
    )
    bothEngines.setModelBytes(0, entryBytes({ weight: 2 }))
    bothEngines.setModelBytes(1, entryBytes({ weight: 5 }))
    const third = await helpers.model(streamed, 3)
    const pipeline = Pipeline.create(anira)
      .addInference([bothEngines, third])
      .addEngine(ENGINE_ID)
      .addEngine(ENGINE_B)
    const contract = ContractHandle.async(anira)
    const handler = InferenceHandler.create(context, pipeline)
    handler.prepare(contract)
    pipeline.destroy()
    contract.destroy()
    const ownVariant = JobOptionsHandle.create(anira).ext(
      new ext.JobVariant({ variant: 1 })
    )
    const ownBackend = JobOptionsHandle.create(anira).ext(
      new ext.JobBackend({
        backend: { engine: anira_engine.ANIRA_ENGINE_CUSTOM, engineId: ENGINE_B },
      })
    )
    const samples = signal(4 * QUANTUM, 11)
    const runs = [
      ['the selection', undefined, 2],
      ['ext.JobVariant 1', ownVariant, 3],
      [`ext.JobBackend ${ENGINE_B}`, ownBackend, 5],
    ]
    const outcomes = []
    for (const [what, options, weight] of runs) {
      const input = helpers.input(samples)
      const output = helpers.destination(samples.length)
      const ticket = handler.submit([input], [output], options)
      const status = await ticket.done
      const worst = worstError(output.data(), scaled(samples, weight))
      outcomes.push({ what, status, worst, weight, plan: ticket.info().plan })
      ticket.close()
      input.destroy()
      output.destroy()
    }
    // A variant without a plan refuses the submit, and no job is made.
    const noVariant = JobOptionsHandle.create(anira).ext(
      new ext.JobVariant({ variant: 5 })
    )
    let refusal = null
    const before = handler.jobCounts().submitted
    const refusedInput = helpers.input(samples)
    const refusedOutput = helpers.destination(samples.length)
    try {
      handler.submit([refusedInput], [refusedOutput], noVariant)
    } catch (error) {
      refusal = error
    }
    refusedInput.destroy()
    refusedOutput.destroy()
    noVariant.destroy()
    const refused =
      refusal instanceof AniraError &&
      refusal.status === anira_status.ANIRA_ERROR_NOT_FOUND &&
      handler.jobCounts().submitted === before
    const selection = handler.getPlan()
    check(
      outcomes.every((o) => o.status === ANIRA_TICKET_DONE && o.worst === 0) &&
        refused &&
        selection === 0,
      `a job's own variant and backend: ` +
        outcomes
          .map(
            (o) =>
              `${o.what} ran plan ${o.plan}, times ${o.weight} (worst error ${o.worst})`
          )
          .join('; ') +
        `; ext.JobVariant 5, which has no plan, refuses the submit (${refusal?.message}); ` +
        `the handler's selection stays plan ${selection}`
    )
    ownVariant.destroy()
    ownBackend.destroy()
    handler.destroy()
    third.destroy()
    bothEngines.destroy()
  }

  // Cancel: a job held at its first window and a job queued behind it.
  {
    const gate = helpers.block(false)
    const config = await helpers.model(streamed, 2, { block: gate })
    const handler = helpers.asyncHandler(config, { parallel: 1 })
    const length = 10 * QUANTUM
    const inputs = [helpers.input(signal(length, 1)), helpers.input(signal(length, 2))]
    const outputs = [helpers.destination(length), helpers.destination(length)]
    const held = handler.submit([inputs[0]], [outputs[0]])
    const queued = handler.submit([inputs[1]], [outputs[1]])
    await until(() => gate.read(BLOCK.AT_GATE) === 1, 'the first job at the gate')
    const cancels = [held.cancel(), queued.cancel()]
    gate.open()
    const statuses = await Promise.all([held.done, queued.done])
    const infos = [held.info(), queued.info()]
    const whys = [held.error(), queued.error()]
    check(
      cancels.every((s) => s === anira_status.ANIRA_OK) &&
        statuses.every((s) => s === ANIRA_TICKET_CANCELLED) &&
        infos[0].chunksDone === 1 &&
        infos[1].chunksDone === 0 &&
        gate.read(BLOCK.JOB_CALLS) === 1 &&
        // The host's cancel: ANIRA_OK with "cancelled" (anira_handler_ticket_error).
        whys.every(
          (why) => why.status === anira_status.ANIRA_OK && why.message === 'cancelled'
        ),
      `cancel: a job held at its first window and one queued behind it (one inference at a ` +
        `time), cancel answering ${cancels.join(' and ')}, end ` +
        `${statuses.map(statusName).join(' and ')}, the held one behind its window in flight ` +
        `(${infos[0].chunksDone} of ${infos[0].chunks} windows), the queued one without an ` +
        `inference (${infos[1].chunksDone}; ${gate.read(BLOCK.JOB_CALLS)} inference in all); ` +
        `why: ${whys.map((why) => `${why.status} "${why.message}"`).join(' and ')}`
    )
    held.close()
    queued.close()
    inputs.concat(outputs).forEach((tensor) => tensor.destroy())
    handler.destroy()
    config.destroy()
  }

  // Back-pressure: two tickets at most.
  {
    const gate = helpers.block(false)
    const config = await helpers.model(streamed, 2, { block: gate })
    const handler = helpers.asyncHandler(config, { maxTickets: 2, parallel: 1 })
    const length = 2 * QUANTUM
    const samples = [signal(length, 3), signal(length, 4), signal(length, 5)]
    const inputs = samples.map((s) => helpers.input(s))
    const outputs = samples.map(() => helpers.destination(length))
    const tickets = [0, 1].map((i) => handler.submit([inputs[i]], [outputs[i]]))
    let refusal = null
    try {
      handler.submit([inputs[2]], [outputs[2]])
    } catch (error) {
      refusal = error
    }
    const counts = handler.jobCounts()
    gate.open()
    const first = await tickets[0].done
    tickets.push(handler.submit([inputs[2]], [outputs[2]]))
    const statuses = [first, ...(await Promise.all(tickets.slice(1).map((t) => t.done)))]
    const worst = Math.max(
      ...samples.map((s, i) => worstError(outputs[i].data(), scaled(s, 2)))
    )
    check(
      refusal instanceof AniraError &&
        refusal.status === anira_status.ANIRA_ERROR_CAPACITY &&
        counts.open === 2 &&
        counts.refused === 1 &&
        statuses.every((s) => s === ANIRA_TICKET_DONE) &&
        worst === 0,
      `back-pressure: with two tickets open a third submit throws ` +
        `${refusal instanceof AniraError ? refusal.message : refusal} (${counts.open} open, ` +
        `${counts.refused} refused); once a job ended it goes through, and all three end ` +
        `${statuses.map(statusName).join(', ')} (worst error ${worst})`
    )
    tickets.forEach((t) => t.close())
    inputs.concat(outputs).forEach((tensor) => tensor.destroy())
    handler.destroy()
    config.destroy()
  }

  // The wake: the gate opened once submit has returned, then nothing but the await.
  {
    const gate = helpers.block(false)
    const config = await helpers.model(streamed, 2, { block: gate })
    const handler = helpers.asyncHandler(config)
    const samples = signal(QUANTUM, 6)
    const input = helpers.input(samples)
    const output = helpers.destination(QUANTUM)
    // What the end pump's waits answered, and the timers set, while the page awaited.
    const hasWaitAsync = typeof Atomics.waitAsync === 'function'
    const waitAsync = Atomics.waitAsync
    const setTimer = window.setTimeout
    const answers = []
    let timers = 0
    if (hasWaitAsync) {
      Atomics.waitAsync = (...args) => {
        const result = waitAsync(...args)
        if (result.async) result.value.then((answer) => answers.push(answer))
        else answers.push(`${result.value} at once`)
        return result
      }
    }
    window.setTimeout = (...args) => {
      timers += 1
      return setTimer(...args)
    }
    let status
    try {
      const ticket = handler.submit([input], [output])
      gate.open()
      status = await ticket.done
    } finally {
      window.setTimeout = setTimer
      if (hasWaitAsync) Atomics.waitAsync = waitAsync
    }
    const worst = worstError(output.data(), scaled(samples, 2))
    check(
      hasWaitAsync &&
        answers.length === 1 &&
        answers[0] === 'ok' &&
        timers === 0 &&
        status === ANIRA_TICKET_DONE &&
        worst === 0,
      `the wake: a job settles ${statusName(status)} (worst error ${worst}) while the page ` +
        `awaits its done and does nothing else: ` +
        (hasWaitAsync
          ? `the end pump's Atomics.waitAsync, armed inside submit, answered ` +
            `${JSON.stringify(answers)}; ${timers} timers set`
          : `this browser has no Atomics.waitAsync (the end pump looked on ${timers} timers)`)
    )
    input.destroy()
    output.destroy()
    handler.destroy()
    config.destroy()
  }

  // A normal group of its own, on a module of its own (which group is shared is the first
  // context's, per module): its Workers start with the context, and ready() awaits them, so a
  // NORMAL handler's prepare finds them in their loops.
  {
    const NORMAL_THREADS = 2
    const normalAnira = await Anira.create()
    const normalContext = Context.create(normalAnira, {
      realtimeThreads: 1,
      normalThreads: NORMAL_THREADS,
      workerModule: WORKER_MODULE,
    })
    const atCreate = normalContext.numNormalThreads()
    // A limit, so that a ready() that never resolves fails this check by name.
    let readyError = null
    try {
      await normalContext.ready(10000)
    } catch (error) {
      readyError = error
    }
    const inLoop = normalAnira.abi.anira_em_inference_threads_in_loop()
    const normal = helpersFor(normalAnira, normalContext)
    const config = await normal.model(streamed, 2)
    const handler = normal.asyncHandler(config)
    const samples = signal(4 * QUANTUM, 9)
    const input = normal.input(samples)
    const output = normal.destination(samples.length)
    const status = await handler.submit([input], [output]).done
    const worst = worstError(output.data(), scaled(samples, 2))
    const scheduling = handler.getScheduling()
    // A NORMAL handler under a contract deadline measures its fixed-shape plan at the prepare, on
    // the normal Workers (#355's pass): they are in their loops once ready() resolved.
    const frameConfig = await normal.model(frame, 3)
    let measured = null
    let passError = null
    try {
      const timed = normal.asyncHandler(frameConfig, {
        deadlineMs: 1000,
        scheduling: { policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: 0 },
      })
      measured = timed.planReport().plans()[0].rtVerdict
      timed.destroy()
    } catch (error) {
      passError = error
    }
    frameConfig.destroy()
    check(
      passError === null && measured !== anira_rt_verdict.ANIRA_RT_UNMEASURED,
      `a NORMAL handler under a contract deadline on the normal group of its own prepares, its ` +
        `plan measured on the normal Workers (verdict ${measured}` +
        `${passError === null ? '' : `; ${passError}`})`
    )
    check(
      readyError === null &&
        atCreate === NORMAL_THREADS &&
        inLoop === 1 + NORMAL_THREADS &&
        scheduling.policy === anira_scheduling.ANIRA_SCHEDULING_NORMAL &&
        status === ANIRA_TICKET_DONE &&
        worst === 0,
      `a normal group of its own (normalThreads ${NORMAL_THREADS}): ${atCreate} normal ` +
        `threads from the context's creation on, ${inLoop} of ${1 + NORMAL_THREADS} Workers in ` +
        `their loops once ready() resolved (${readyError === null ? 'it did' : readyError}), ` +
        `before any prepare; a NORMAL handler's job ` +
        `(scheduling policy ${scheduling.policy}) ends ${statusName(status)} (worst error ` +
        `${worst})`
    )
    input.destroy()
    output.destroy()
    handler.destroy()
    config.destroy()
    normal.release()
    normalContext.destroy()
  }

  // The three loop counts, on a module of its own whose REALTIME work runs on the page's own
  // threads (realtimeThreads 0) beside a normal group of one: ready() waits for a thread of the
  // page's of ANIRA_THREAD_REALTIME and for the normal Worker, the one not standing in for the
  // other; then the groups' count is the normal Worker, the count of every thread in its loop
  // both, and the count of those that take REALTIME work the page's thread.
  {
    const pageAnira = await Anira.create()
    const pageContext = Context.create(pageAnira, {
      realtimeThreads: 0,
      normalThreads: 1,
      workerModule: WORKER_MODULE,
    })
    const { abi } = pageAnira
    // The normal Worker in its loop first, so that without a thread of the page's every count
    // is known: the groups' 1, every thread 1, those that take REALTIME work 0.
    await until(() => abi.anira_em_group_threads_in_loop() === 1, 'the normal Worker')
    const before = [
      abi.anira_em_group_threads_in_loop(),
      abi.anira_em_inference_threads_in_loop(),
      abi.anira_em_realtime_work_threads_in_loop(),
    ]
    let withoutPageThread = null
    try {
      await pageContext.ready(100)
    } catch (error) {
      withoutPageThread = error
    }
    const thread = abi.anira_inference_thread_create(
      pageContext.native(),
      ANIRA_THREAD_REALTIME
    )
    abi.anira_inference_thread_start(thread)
    let readyError = null
    try {
      await pageContext.ready(10000)
    } catch (error) {
      readyError = error
    }
    const groups = abi.anira_em_group_threads_in_loop()
    const all = abi.anira_em_inference_threads_in_loop()
    const realtimeWork = abi.anira_em_realtime_work_threads_in_loop()
    check(
      before.join() === '1,1,0' &&
        withoutPageThread instanceof Error &&
        withoutPageThread.message.includes(
          "1 of the thread groups' 1 Workers in their loops, and threads in their loops that " +
            'take REALTIME work: 0'
        ) &&
        readyError === null &&
        groups === 1 &&
        all === 2 &&
        realtimeWork === 1,
      `the loop counts under realtimeThreads 0 and normalThreads 1: without a thread of the ` +
        `page's the counts read ${before.join(', ')} and ready() refuses ` +
        `(${withoutPageThread?.message}); with one of ` +
        `ANIRA_THREAD_REALTIME it resolves (${readyError === null ? 'it did' : readyError}), ` +
        `the groups' threads in their loops ${groups} (the normal Worker), every thread ${all}, ` +
        `those that take REALTIME work ${realtimeWork} (the page's)`
    )
    abi.anira_inference_thread_stop(thread)
    abi.anira_inference_thread_destroy(thread)
    pageContext.destroy()
  }

  // NORMAL beside Hard: another module whose context has one Worker, which the stream and the
  // jobs share.
  {
    const QUANTA = 375
    const JOBS = 4
    const STREAM_WEIGHT = 0.5
    const sharedAnira = await Anira.create()
    const sharedContext = Context.create(sharedAnira, {
      realtimeThreads: 1,
      workerModule: WORKER_MODULE,
    })
    await sharedContext.ready()
    const shared = helpersFor(sharedAnira, sharedContext)
    const counts = shared.block(true)
    const streamConfig = await shared.model(streamed, STREAM_WEIGHT, {
      block: counts,
      kind: KIND_STREAM,
    })
    // Each job inference sleeps a tenth of a millisecond: the jobs' 1500 inferences take some
    // 150 ms on the one Worker, the render's 375 a few tens.
    const jobConfig = await shared.model(streamed, 2, { block: counts, sleepMs: 0.1 })
    const hard = ContractHandle.hard(sharedAnira, {
      hostBlockMin: QUANTUM,
      hostBlockMax: QUANTUM,
      hostRate: RATE,
      budgetMs: 2,
      warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
    })
    const stream = shared.handler(streamConfig, hard)
    hard.destroy()
    const jobs = shared.asyncHandler(jobConfig)
    const frames = QUANTA * QUANTUM
    const audio = new OfflineAudioContext(1, frames, RATE)
    const audioNode = await stream.createAudioNode(audio, { waitMs: 500 })
    const samples = signal(frames, 8)
    const buffer = audio.createBuffer(1, frames, RATE)
    buffer.copyToChannel(samples, 0)
    const source = new AudioBufferSourceNode(audio, { buffer })
    source.connect(audioNode.node).connect(audio.destination)
    source.start(0)
    const length = QUANTA * QUANTUM
    const jobSamples = Array.from({ length: JOBS }, (_, i) => signal(length, 10 + i))
    const jobInputs = jobSamples.map((s) => shared.input(s))
    const jobOutputs = jobSamples.map(() => shared.destination(length))
    const tickets = jobInputs.map((input, i) => jobs.submit([input], [jobOutputs[i]]))
    const rendered = (await audio.startRendering()).getChannelData(0)
    const statuses = await Promise.all(tickets.map((t) => t.done))
    const latency = stream.getLatency()
    let streamWorst = 0
    for (let i = 0; i + latency < frames; i++) {
      streamWorst = Math.max(
        streamWorst,
        Math.abs(rendered[i + latency] - STREAM_WEIGHT * samples[i])
      )
    }
    const jobWorst = Math.max(
      ...jobSamples.map((s, i) => worstError(jobOutputs[i].data(), scaled(s, 2)))
    )
    const atFirst = counts.read(BLOCK.JOBS_AT_FIRST_STREAM_CALL)
    const atLast = counts.read(BLOCK.JOBS_AT_LAST_STREAM_CALL)
    const scheduling = jobs.getScheduling()
    // No thread but the context's one Worker runs an inference (no normal thread, one realtime
    // Worker); that the two kinds took turns on it is what the jobs' inferences that ended
    // between the stream's first and last say.
    check(
      scheduling.policy === anira_scheduling.ANIRA_SCHEDULING_NORMAL &&
        sharedContext.numNormalThreads() === 0 &&
        sharedContext.numRealtimeThreads() === 1 &&
        atLast > atFirst &&
        statuses.every((s) => s === ANIRA_TICKET_DONE) &&
        jobWorst === 0 &&
        streamWorst === 0 &&
        stream.rtError() === anira_status.ANIRA_OK,
      `NORMAL beside Hard: ${JOBS} NORMAL jobs (scheduling policy ${scheduling.policy}) and a ` +
        `Hard stream on a context of ${sharedContext.numRealtimeThreads()} Worker and ` +
        `${sharedContext.numNormalThreads()} normal threads: of the jobs' ` +
        `${counts.read(BLOCK.JOB_CALLS)} inferences ${atLast - atFirst} ended between the ` +
        `stream's first and last of its ${counts.read(BLOCK.STREAM_CALLS)} (${atFirst} before ` +
        `its first); the jobs end ${statuses.map(statusName).join(', ')} (worst error ` +
        `${jobWorst}), the stream renders exact (worst error ${streamWorst}, rtError ` +
        `${stream.rtError()})`
    )
    tickets.forEach((t) => t.close())
    jobInputs.concat(jobOutputs).forEach((tensor) => tensor.destroy())
    audioNode.destroy()
    jobs.destroy()
    stream.destroy()
    jobConfig.destroy()
    streamConfig.destroy()
    shared.release()
    sharedContext.destroy()
  }

  // stop() of a thread held inside its loop (#355): a thread of the page's runs a job whose
  // inference waits at a shut gate (up to 30 s); anira_inference_thread_stop gives the Worker 5 s
  // to leave its loop, then terminates it, drops its loop counts once and marks it exited, and its
  // destroy goes through. Last on the page: the job died with its Worker and never ends, so the
  // handler (whose destroy would wait for it) and this module are left as they are.
  {
    const stopAnira = await Anira.create()
    const stopContext = Context.create(stopAnira, {
      realtimeThreads: 0,
      workerModule: WORKER_MODULE,
    })
    const { abi } = stopAnira
    const thread = abi.anira_inference_thread_create(
      stopContext.native(),
      ANIRA_THREAD_REALTIME
    )
    abi.anira_inference_thread_start(thread)
    await stopContext.ready(10000)
    const held = helpersFor(stopAnira, stopContext)
    const gate = held.block(false)
    const config = await held.model(streamed, 2, { block: gate })
    const handler = held.asyncHandler(config)
    handler.submit([held.input(signal(QUANTUM, 12))], [held.destination(QUANTUM)])
    await until(() => gate.read(BLOCK.AT_GATE) === 1, 'the job inside the engine')
    const counts = () => [
      abi.anira_em_inference_threads_in_loop(),
      abi.anira_em_realtime_work_threads_in_loop(),
    ]
    const before = counts()
    const stopFrom = performance.now()
    abi.anira_inference_thread_stop(thread)
    const stoppedAfter = performance.now() - stopFrom
    const after = counts()
    const exited = abi.anira_inference_thread_has_exited(thread)
    let destroyError = null
    try {
      abi.anira_inference_thread_destroy(thread)
    } catch (error) {
      destroyError = error
    }
    check(
      before.join() === '1,1' &&
        after.join() === '0,0' &&
        exited &&
        destroyError === null &&
        stoppedAfter >= 5000 &&
        stoppedAfter < 20000,
      `stop() of a thread held inside its loop: returned after ${stoppedAfter.toFixed(0)} ms ` +
        `(5 s to leave, then terminated), the loop counts (every thread, REALTIME work) ` +
        `${before.join(', ')} before and ${after.join(', ')} after, exited ${exited}, its ` +
        `destroy ${destroyError === null ? 'went through' : `threw ${destroyError}`}`
    )
  }

  helpers.release()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
