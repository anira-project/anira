// Async jobs from a page (#362): the web package's submit, its Tickets and its end pump against
// the inference Workers of a context. The pool is two Wasm Workers importing async-worker.js,
// whose engine scales its input by its model's weight (y = weight * x) and counts what it runs in
// a block of the page's in the module's memory (async-block.js), whose gate holds a job's
// inferences until the page opens it. Checked:
// - an offline render through Ticket.done: one Streamed job of a second of audio, cut into
//   windows of 128, awaited; its output the input times the weight, exactly, and its ticket
//   closed by the end pump;
// - a frame-sized Buffer job, as a renderer submits one: the handler's own tensors of an RGBA
//   frame of 160 x 90, submitted in one animation frame and looked at (never awaited) in the next
//   ones until it ended: one inference, exact;
// - cancel: under one inference at a time, a job held at its first window and a job queued
//   behind it, both cancelled: both end CANCELLED, the held one behind the window in flight, the
//   queued one without an inference;
// - back-pressure: under two tickets a third submit throws ANIRA_ERROR_CAPACITY and takes no job;
//   once a job has ended it goes through;
// - the wake: a job of 50 ms while the main thread does nothing but await its done: the end pump's
//   Atomics.waitAsync, armed before the job ended, is what the Worker's end wakes (where the
//   browser has Atomics.waitAsync; else the pump's timer settles it);
// - NORMAL beside Hard: an Async handler's NORMAL jobs on the Workers that run a Hard stream,
//   rendered offline through an audio node: the context runs no normal thread (the web's default
//   shares the realtime Workers), the jobs wait until the stream's 16th inference opens their
//   gate and then run between the stream's first and last inferences, and both are exact. (The
//   scheduler warns that the Async work takes one of the Workers the Hard stream's reserve
//   covers, where a live stream could miss; the offline node waits for each inference.)
// The verdict is window.anira_test_result.
import {
  ANIRA_DTYPE_F32,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  Tensor,
  anira_scheduling,
  anira_status,
  anira_ticket_status,
  anira_warmup_mode,
  heap,
} from '../../dist/index.js'
import { BLOCK, KIND_JOB, KIND_STREAM } from './async-block.js'

const RATE = 48000
const QUANTUM = 128
const ENGINE_ID = 'org.anira-test.async-scale'
const WORKER_MODULE = new URL('./async-worker.js', import.meta.url)
const { ANIRA_TICKET_DONE, ANIRA_TICKET_CANCELLED } = anira_ticket_status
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
const kindNames = (bits) =>
  [
    bits & (1 << KIND_STREAM) ? 'the stream' : null,
    bits & (1 << KIND_JOB) ? 'jobs' : null,
  ]
    .filter(Boolean)
    .join(' and ')

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  const anira = await Anira.create()
  const context = Context.create(anira, {
    realtimeThreads: 2,
    workerModule: WORKER_MODULE,
  })
  await context.ready()

  // A block of the module's memory the engine counts in (async-block.js), its gate open or shut.
  const blocks = []
  const block = (open) => {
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
  }
  // Resolves once `done()` holds, polled every millisecond; throws after `timeoutMs`.
  const until = async (done, what, timeoutMs = 10000) => {
    const deadline = performance.now() + timeoutMs
    while (!done()) {
      if (performance.now() > deadline)
        throw new Error(`${what}: not within ${timeoutMs} ms`)
      await delay(1)
    }
  }
  // A model of the engine: its entry's bytes are the weight, the sleep, the block and the kind
  // (async-worker.js).
  const model = async (
    spec,
    weight,
    { at = null, kind = KIND_JOB, sleepMs = 0, opensAt = 0 } = {}
  ) => {
    const config = await ModelConfig.fromJson(
      anira,
      JSON.stringify({
        models: [{ engine: ENGINE_ID }],
        inputs: [spec('in')],
        outputs: [spec('out')],
      })
    )
    const bytes = new ArrayBuffer(20)
    const view = new DataView(bytes)
    view.setFloat32(0, weight, true)
    view.setFloat32(4, sleepMs, true)
    view.setUint32(8, at === null ? 0 : at.address, true)
    view.setUint32(12, kind, true)
    view.setUint32(16, opensAt, true)
    return config.setModelBytes(0, new Uint8Array(bytes))
  }
  const handlerOf = (config, contract) => {
    const pipeline = Pipeline.create(anira).addInference(config).addEngine(ENGINE_ID)
    try {
      const handler = InferenceHandler.create(context, pipeline)
      handler.prepare(contract)
      return handler
    } finally {
      pipeline.destroy()
    }
  }
  const asyncHandler = (config, options = {}) => {
    const contract = ContractHandle.async(anira, options)
    try {
      return handlerOf(config, contract)
    } finally {
      contract.destroy()
    }
  }
  const streamTensor = (samples) => {
    const tensor = Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, samples.length])
    tensor.data().set(samples)
    return tensor
  }
  const emptyLike = (length) => Tensor.allocate(anira, ANIRA_DTYPE_F32, [1, 1, length])

  // An offline render: submit, await done, read.
  {
    const config = await model(streamed, 2)
    const handler = asyncHandler(config)
    const samples = signal(RATE)
    const input = streamTensor(samples)
    const output = emptyLike(samples.length)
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
  // the next ones, never awaited.
  {
    const config = await model(frame, 3)
    const handler = asyncHandler(config)
    const input = handler.allocateInput(0)
    const output = handler.allocateOutput(0)
    const pixels = signal(input.data().length, 7)
    const shapes = `${input.shape.join('x')} -> ${output.shape.join('x')}`
    const ended = await new Promise((resolve, reject) => {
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
        } else if (ticket.status() !== anira_ticket_status.ANIRA_TICKET_PENDING) {
          clearTimeout(timer)
          resolve({ ticket, frames })
          return
        }
        requestAnimationFrame(onFrame)
      }
      requestAnimationFrame(onFrame)
    })
    const status = ended.ticket.status()
    const info = ended.ticket.info()
    const worst = worstError(output.data(), scaled(pixels, 3))
    check(
      status === ANIRA_TICKET_DONE && worst === 0 && info.chunks === 1,
      `a frame-sized Buffer job (${shapes}, the handler's own tensors): submitted in an ` +
        `animation frame, seen ${statusName(status)} by a look ${ended.frames - 1} frames later, ` +
        `one inference (${info.chunks}), its output the frame times 3 (worst error ${worst}); ` +
        `${info.inputCopies} input and ${info.outputCopies} output copies`
    )
    await ended.ticket.done
    ended.ticket.close()
    handler.freeTensor(input)
    handler.freeTensor(output)
    handler.destroy()
    config.destroy()
  }

  // Cancel: a job held at its first window and a job queued behind it.
  {
    const gate = block(false)
    const config = await model(streamed, 2, { at: gate })
    const handler = asyncHandler(config, { parallel: 1 })
    const length = 10 * QUANTUM
    const inputs = [streamTensor(signal(length, 1)), streamTensor(signal(length, 2))]
    const outputs = [emptyLike(length), emptyLike(length)]
    const held = handler.submit([inputs[0]], [outputs[0]])
    const queued = handler.submit([inputs[1]], [outputs[1]])
    await until(() => gate.read(BLOCK.AT_GATE) === 1, 'the first job at the gate')
    const cancels = [held.cancel(), queued.cancel()]
    gate.open()
    const statuses = await Promise.all([held.done, queued.done])
    const heldInfo = held.info()
    const queuedInfo = queued.info()
    const why = queued.error()
    check(
      cancels.every((s) => s === anira_status.ANIRA_OK) &&
        statuses.every((s) => s === ANIRA_TICKET_CANCELLED) &&
        heldInfo.chunksDone === 1 &&
        queuedInfo.chunksDone === 0 &&
        gate.read(BLOCK.JOB_CALLS) === 1 &&
        // The host's cancel: ANIRA_OK with "cancelled" (anira_handler_ticket_error).
        why.status === anira_status.ANIRA_OK &&
        why.message === 'cancelled',
      `cancel: a job held at its first window and one queued behind it (one inference at a ` +
        `time) end ${statuses.map(statusName).join(' and ')}, the held one behind its window ` +
        `in flight (${heldInfo.chunksDone} of ${heldInfo.chunks} windows), the queued one ` +
        `without an inference (${queuedInfo.chunksDone}; ${gate.read(BLOCK.JOB_CALLS)} ` +
        `inference in all); why: ${why.message}`
    )
    held.close()
    queued.close()
    inputs.concat(outputs).forEach((tensor) => tensor.destroy())
    handler.destroy()
    config.destroy()
  }

  // Back-pressure: two tickets at most.
  {
    const gate = block(false)
    const config = await model(streamed, 2, { at: gate })
    const handler = asyncHandler(config, { maxTickets: 2, parallel: 1 })
    const length = 2 * QUANTUM
    const samples = [signal(length, 3), signal(length, 4), signal(length, 5)]
    const inputs = samples.map(streamTensor)
    const outputs = samples.map(() => emptyLike(length))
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

  // The wake: the main thread awaits a job of 50 ms and does nothing else.
  {
    const SLEEP_MS = 50
    const config = await model(streamed, 2, { sleepMs: SLEEP_MS })
    const handler = asyncHandler(config)
    const samples = signal(QUANTUM, 6)
    const input = streamTensor(samples)
    const output = emptyLike(QUANTUM)
    // What the end pump's waits answered, and the timers the page set, while it awaited.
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
    const startedAt = performance.now()
    try {
      status = await handler.submit([input], [output]).done
    } finally {
      window.setTimeout = setTimer
      if (hasWaitAsync) Atomics.waitAsync = waitAsync
    }
    const elapsed = performance.now() - startedAt
    const worst = worstError(output.data(), scaled(samples, 2))
    const woken = hasWaitAsync
      ? answers.length === 1 && answers[0] === 'ok' && timers === 0
      : timers > 0
    check(
      status === ANIRA_TICKET_DONE && worst === 0 && elapsed >= SLEEP_MS && woken,
      `the wake: a job of ${SLEEP_MS} ms settles ${statusName(status)} after ` +
        `${elapsed.toFixed(1)} ms while the page awaits its done and does nothing else ` +
        (hasWaitAsync
          ? `(the end pump's Atomics.waitAsync answered ${JSON.stringify(answers)}, ` +
            `${timers} timers set)`
          : `(no Atomics.waitAsync in this browser: the end pump looked on ${timers} timers)`)
    )
    input.destroy()
    output.destroy()
    handler.destroy()
    config.destroy()
  }

  // NORMAL beside Hard: the jobs on the Workers of a Hard stream rendered offline.
  {
    const QUANTA = 375
    const JOBS = 4
    const STREAM_WEIGHT = 0.5
    const OPENS_AT = 16
    const shared = block(false)
    const streamConfig = await model(streamed, STREAM_WEIGHT, {
      at: shared,
      kind: KIND_STREAM,
      opensAt: OPENS_AT,
    })
    const jobConfig = await model(streamed, 2, { at: shared })
    const hard = ContractHandle.hard(anira, {
      hostBlockMin: QUANTUM,
      hostBlockMax: QUANTUM,
      hostRate: RATE,
      budgetMs: 2,
      warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
    })
    const stream = handlerOf(streamConfig, hard)
    hard.destroy()
    const jobs = asyncHandler(jobConfig)
    const frames = QUANTA * QUANTUM
    const audio = new OfflineAudioContext(1, frames, RATE)
    const audioNode = await stream.createAudioNode(audio, { waitMs: 500 })
    const samples = signal(frames, 8)
    const buffer = audio.createBuffer(1, frames, RATE)
    buffer.copyToChannel(samples, 0)
    const source = new AudioBufferSourceNode(audio, { buffer })
    source.connect(audioNode.node).connect(audio.destination)
    source.start(0)
    // The jobs wait at the gate until the stream's 16th inference opens it.
    const length = 50 * QUANTUM
    const jobSamples = Array.from({ length: JOBS }, (_, i) => signal(length, 10 + i))
    const jobInputs = jobSamples.map(streamTensor)
    const jobOutputs = jobSamples.map(() => emptyLike(length))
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
    const atFirst = shared.read(BLOCK.JOBS_AT_FIRST_STREAM_CALL)
    const atLast = shared.read(BLOCK.JOBS_AT_LAST_STREAM_CALL)
    const workers = shared.read(BLOCK.WORKERS)
    const kinds = Array.from({ length: workers }, (_, i) =>
      shared.read(BLOCK.WORKER_KINDS + i)
    )
    const scheduling = jobs.getScheduling()
    check(
      scheduling.policy === anira_scheduling.ANIRA_SCHEDULING_NORMAL &&
        context.numNormalThreads() === 0 &&
        workers <= context.numRealtimeThreads() &&
        atFirst === 0 &&
        atLast > 0 &&
        statuses.every((s) => s === ANIRA_TICKET_DONE) &&
        jobWorst === 0 &&
        streamWorst === 0 &&
        stream.rtError() === anira_status.ANIRA_OK,
      `NORMAL beside Hard: ${JOBS} NORMAL jobs (scheduling ${scheduling.policy}, ` +
        `${context.numNormalThreads()} normal threads) on the ${workers} of ` +
        `${context.numRealtimeThreads()} Workers that ran the Hard stream's ` +
        `${shared.read(BLOCK.STREAM_CALLS)} inferences (per Worker, the kinds it ran: ` +
        `${kinds.map(kindNames).join('; ')}), ${atLast - atFirst} of their ${shared.read(BLOCK.JOB_CALLS)} ` +
        `inferences between the stream's first and last; the jobs end ` +
        `${statuses.map(statusName).join(', ')} (worst error ${jobWorst}), the stream renders ` +
        `exact (worst error ${streamWorst}, rtError ${stream.rtError()})`
    )
    tickets.forEach((t) => t.close())
    jobInputs.concat(jobOutputs).forEach((tensor) => tensor.destroy())
    audioNode.destroy()
    jobs.destroy()
    stream.destroy()
    jobConfig.destroy()
    streamConfig.destroy()
  }

  blocks.forEach((address) => anira.module._free(address))
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
