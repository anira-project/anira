// A JavaScript callback that returns a Promise fails its call: anira cannot wait for it (the C
// call returns before it settles, and an inference Worker's event loop does not run), and an
// `async` method that never awaits returns one as well. promise-worker.js defines two engines
// on the Workers' registry, each 2 * x: one with an asynchronous init, which the Worker's boot
// awaits, and a synchronous process; one whose process is an `async` method that writes its
// output and never awaits. promise-worklet.js defines a processor whose preProcess is such a
// method around anira's default body, and this page one whose prepare is and one whose init
// is. Each runs in a Hard handler on a context of one Worker, so one scope runs each callback,
// rendered through the handler's node in an OfflineAudioContext:
//
// 1. the asynchronous init: the render is 2 * x after the latency, rtError() ANIRA_OK;
// 2. the asynchronous process: every inference fails, the render is silent, rtError()
//    ANIRA_ERROR_ENGINE, and one record of the log names the engine;
// 3. the asynchronous preProcess, in the audio worklet: every chunk fails, the render is
//    silent, rtError() ANIRA_ERROR_UNKNOWN (the status of a throw), one record names the
//    processor;
// 4. the asynchronous prepare, and the asynchronous init, on the main thread: the handler's
//    prepare throws ANIRA_ERROR_UNKNOWN, and one record names the processor.
//
// The verdict is window.anira_test_result.
import {
  ANIRA_EM_PROCESSOR_HOOK_INIT,
  ANIRA_EM_PROCESSOR_HOOK_PRE,
  ANIRA_EM_PROCESSOR_HOOK_PREPARE,
  ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_status,
  anira_warmup_mode,
  defineProcessor,
} from '../../dist/index.js'

const RATE = 48000
const QUANTUM = 128
const QUANTA = 16
const ASYNC_INIT = 'org.anira-test.async-init'
const ASYNC_PROCESS = 'org.anira-test.async-process'
const ASYNC_PRE = 'org.anira-test.async-pre'
const ASYNC_PREPARE = 'org.anira-test.async-prepare'
const ASYNC_INIT_PROCESSOR = 'org.anira-test.async-init-processor'
const WORKLET_MODULE = new URL('./promise-worklet.js', import.meta.url)

// The main thread runs a processor's prepare and init: this scope defines a processor whose
// prepare is an `async` method and one whose init is.
defineProcessor(ASYNC_PREPARE, () => ({
  async prepare() {},
}))
defineProcessor(ASYNC_INIT_PROCESSOR, () => ({
  async init() {},
}))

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

// Exact in float32 when doubled, never zero.
const samples = new Float32Array(QUANTA * QUANTUM)
for (let i = 0; i < samples.length; i++) samples[i] = (2 * ((i * 37) % 255) - 255) / 512

// A handler of the context over `engine`, with the JavaScript processor `processor` and its
// hook bits if given; not prepared.
const handlerOf = async (anira, context, engine, processor) => {
  const model = await ModelConfig.fromJson(
    anira,
    JSON.stringify({
      models: [{ engine }], // no path: the engine needs no model
      inputs: [streamed('in')],
      outputs: [streamed('out')],
    })
  )
  const pipeline = Pipeline.create(anira)
    .addInference(model)
    .addEngine(engine, { flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL })
  if (processor) pipeline.addProcessor(processor.name, { phases: processor.phases })
  const handler = InferenceHandler.create(context, pipeline)
  pipeline.destroy()
  model.destroy()
  return handler
}

// Renders the samples through a node of the handler; the processors of the worklet's phases
// come from WORKLET_MODULE.
const render = async (handler) => {
  const audio = new OfflineAudioContext(1, samples.length, RATE)
  const audioNode = await handler.createAudioNode(audio, {
    waitMs: 2000,
    workletModules: [WORKLET_MODULE],
  })
  const buffer = audio.createBuffer(1, samples.length, RATE)
  buffer.copyToChannel(samples, 0)
  const source = new AudioBufferSourceNode(audio, { buffer })
  source.connect(audioNode.node).connect(audio.destination)
  source.start(0)
  const rendered = (await audio.startRendering()).getChannelData(0)
  audioNode.destroy()
  return rendered
}

const doubled = (rendered, latency) => {
  for (let i = 0; i + latency < rendered.length; i++) {
    if (rendered[i + latency] !== 2 * samples[i]) return false
  }
  return latency < rendered.length
}

const silent = (rendered) => rendered.every((x) => x === 0)

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })

  const anira = await Anira.create()
  // Every record of every scope: a Worker's and the worklet's come through the real-time
  // queue, which this thread drains.
  const records = []
  anira.setLogSink((record) => {
    records.push(record)
    console.log(`[anira ${record.group}] ${record.message}`)
  })
  // The records that name `name` as a callback that returned a Promise, every queue drained.
  const promised = (name) => {
    anira.drainLog()
    return records.filter(
      ({ message }) => message.includes(`'${name}'`) && message.includes('a Promise')
    )
  }

  // One Worker: each engine runs in one scope, which logs its Promise once.
  const context = Context.create(anira, {
    realtimeThreads: 1,
    workerModule: new URL('./promise-worker.js', import.meta.url),
  })
  await context.ready()
  const contract = ContractHandle.hard(anira, {
    hostBlockMin: QUANTUM,
    hostRate: RATE,
    budgetMs: 2,
    warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
  })

  // 1. An engine's asynchronous init, awaited by the Worker's boot.
  {
    const handler = await handlerOf(anira, context, ASYNC_INIT)
    handler.prepare(contract)
    const latency = handler.getLatency()
    const rendered = await render(handler)
    const rtError = handler.rtError()
    check(
      doubled(rendered, latency) && rtError === anira_status.ANIRA_OK,
      `an engine whose init is asynchronous runs once the Worker's boot awaited it: the ` +
        `render is 2 * x after ${latency} samples (${doubled(rendered, latency)}), ` +
        `rtError() ${rtError}`
    )
    check(
      promised(ASYNC_INIT).length === 0,
      `no record names the engine whose init is asynchronous ` +
        `(${promised(ASYNC_INIT).length})`
    )
    handler.destroy()
  }

  // 2. An engine's asynchronous process, on the Worker.
  {
    const handler = await handlerOf(anira, context, ASYNC_PROCESS)
    handler.prepare(contract)
    const rendered = await render(handler)
    const rtError = handler.rtError()
    const named = promised(ASYNC_PROCESS)
    check(
      silent(rendered) && rtError === anira_status.ANIRA_ERROR_ENGINE,
      `an engine whose process returns a Promise fails every inference, although it wrote ` +
        `its output: the render is silent (${silent(rendered)}), rtError() ${rtError} ` +
        `(ANIRA_ERROR_ENGINE ${anira_status.ANIRA_ERROR_ENGINE})`
    )
    check(
      named.length === 1 &&
        named[0].message.includes('its process;') &&
        named[0].message.includes('M4'),
      `one record names the engine, for ${QUANTA} failed inferences: ` +
        `${named.map(({ message }) => message).join(' | ') || 'none'}`
    )
    handler.destroy()
  }

  // 3. A processor's asynchronous preProcess, in the audio worklet.
  {
    const handler = await handlerOf(anira, context, ASYNC_INIT, {
      name: ASYNC_PRE,
      phases: ANIRA_EM_PROCESSOR_HOOK_PRE,
    })
    handler.prepare(contract)
    const rendered = await render(handler)
    const rtError = handler.rtError()
    const named = promised(ASYNC_PRE)
    check(
      silent(rendered) && rtError === anira_status.ANIRA_ERROR_UNKNOWN,
      `a processor whose preProcess returns a Promise fails every chunk: the render is ` +
        `silent (${silent(rendered)}), rtError() ${rtError} (ANIRA_ERROR_UNKNOWN ` +
        `${anira_status.ANIRA_ERROR_UNKNOWN}, the status of a throw)`
    )
    check(
      named.length === 1 &&
        named[0].message.includes('its preProcess;') &&
        named[0].message.includes('M4'),
      `one record names the processor, for ${QUANTA} failed chunks: ` +
        `${named.map(({ message }) => message).join(' | ') || 'none'}`
    )
    handler.destroy()
  }

  // 4. A processor's asynchronous prepare, and another's asynchronous init, on this thread.
  for (const [name, method, phases] of [
    [ASYNC_PREPARE, 'prepare', ANIRA_EM_PROCESSOR_HOOK_PREPARE],
    [ASYNC_INIT_PROCESSOR, 'init', ANIRA_EM_PROCESSOR_HOOK_INIT],
  ]) {
    const handler = await handlerOf(anira, context, ASYNC_INIT, { name, phases })
    let thrown = null
    try {
      handler.prepare(contract)
    } catch (error) {
      thrown = error
    }
    const named = promised(name)
    check(
      thrown instanceof AniraError && thrown.status === anira_status.ANIRA_ERROR_UNKNOWN,
      `a processor whose ${method} returns a Promise fails the handler's prepare: ` +
        `${thrown?.status} (${thrown?.message})`
    )
    check(
      named.length === 1 && named[0].message.includes(`its ${method};`),
      `one record names the processor and its ${method}: ` +
        `${named.map(({ message }) => message).join(' | ') || 'none'}`
    )
    handler.destroy()
  }

  contract.destroy()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
