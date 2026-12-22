// A failed boot of the inference Workers, and a slow one (#247). A Worker imports its context's
// worker module and awaits its engines' init before its loop; when either fails it records the
// failure (anira_em_inference_thread_boot_failure) and enters its loop all the same.
// Context.ready() rejects with what it recorded as soon as it is there, and a prepare on the
// context is refused with the same text, until the context (the last one) is destroyed and the
// pool stopped. Four contexts, one after the other, each destroyed before the next:
//
// 1. boot-failure-init-worker.js, an engine whose init rejects: ready() rejects with an
//    AniraError naming the worker module, the engine and the init's error; a prepare is refused
//    with it, with or without a warm-up; destroying the context forgets it.
// 2. boot-failure-import-worker.js, a module that throws at its import: ready() rejects naming
//    the module and its error.
// 3. boot-slow-worker.js, an engine whose init takes 11 s: ready() (no time limit) resolves
//    after it, and the handler prepares and warms up on the Workers.
// 4. boot-truncated-worker.js, the ONNX Runtime Web engine whose model URL the test server cuts
//    short once (run.mjs): the engine fetches it again, ready() resolves, the handler prepares
//    and warms up on it; the server saw the URL twice.
//
// The verdict is window.anira_test_result.
import {
  ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
  AniraError,
  Anira,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_status,
  anira_warmup_mode,
} from '../../dist/index.js'
import { ONNXRUNTIME_WEB_ENGINE_ID } from '../../dist/engines/onnxruntime-web.js'

const QUANTUM = 128
const THREADS = 2
const SLOW_INIT_MS = 11000
const TRUNCATED_ONNX =
  '/__truncate-once/extras/models/model-pool/example-models/SimpleGainNetwork/models/' +
  'simple_gain_network_mono.onnx'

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

const requests = async (pathname) =>
  (await (await fetch('/__requests')).json())[pathname] ?? 0

// A model config over a JavaScript engine that needs no model file.
const engineModel = (anira, engine) =>
  ModelConfig.fromJson(
    anira,
    JSON.stringify({
      models: [{ engine }],
      inputs: [streamed('in')],
      outputs: [streamed('out')],
    })
  )

// A handler over `model` on `engine`, prepared under `contractOptions`: the handler, or the
// AniraError the prepare threw (the handler destroyed then).
const prepareOn = (anira, context, model, engine, flags, contractOptions = {}) => {
  const pipeline = Pipeline.create(anira).addInference(model).addEngine(engine, { flags })
  const contract = ContractHandle.hard(anira, {
    hostBlockMin: QUANTUM,
    hostRate: 48000,
    ...contractOptions,
  })
  const handler = InferenceHandler.create(context, pipeline)
  try {
    handler.prepare(contract)
    return { handler, report: handler.planReport() }
  } catch (error) {
    handler.destroy()
    return { error }
  } finally {
    pipeline.destroy()
    contract.destroy()
  }
}

// What ready() did: 'resolved', or the error it rejected with, and the time it took.
const readyOf = async (context) => {
  const started = performance.now()
  try {
    await context.ready()
    return { resolved: true, ms: performance.now() - started }
  } catch (error) {
    return { error, ms: performance.now() - started }
  }
}

// 1. An engine's init rejects.
const initRejects = async (anira, check, workerModule) => {
  const engine = 'org.anira-test.failing-init'
  const recorded =
    `the inference Worker module ${workerModule} failed its boot: the JavaScript engine ` +
    `'${engine}' failed its init: TypeError: the model download was cut short (test)`
  const model = await engineModel(anira, engine)
  const context = Context.create(anira, { threads: THREADS, workerModule })
  try {
    const ready = await readyOf(context)
    check(
      ready.error instanceof AniraError &&
        ready.error.status === anira_status.ANIRA_ERROR_INVALID_STATE &&
        ready.error.message === `anira: ${recorded}`,
      `an engine whose init rejects: ready() rejects with an AniraError naming the module, ` +
        `the engine and the error (${ready.error?.message ?? 'resolved'})`
    )
    for (const [what, options] of [
      ['with the default warm-up', {}],
      ['without a warm-up', { budgetMs: 2, warmup: anira_warmup_mode.ANIRA_WARMUP_NONE }],
    ]) {
      const { error, handler } = prepareOn(
        anira,
        context,
        model,
        engine,
        ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
        options
      )
      handler?.destroy()
      check(
        error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_INVALID_STATE &&
          error.message.includes(recorded),
        `a prepare ${what} is refused with ANIRA_ERROR_INVALID_STATE and the recorded text ` +
          `(${error?.message ?? 'prepared'})`
      )
    }
    check(
      anira.abi.anira_em_inference_thread_boot_failure() === recorded,
      'anira_em_inference_thread_boot_failure returns the same text'
    )
  } finally {
    context.destroy()
    model.destroy()
  }
  check(
    anira.abi.anira_em_inference_thread_boot_failure() === null,
    'destroying the context (the pool stopped) forgets the failure'
  )
}

// 2. The worker module throws at its import.
const importThrows = async (anira, check, workerModule) => {
  const context = Context.create(anira, { threads: THREADS, workerModule })
  try {
    const ready = await readyOf(context)
    const message = ready.error?.message ?? ''
    check(
      ready.error instanceof AniraError &&
        message.startsWith(
          `anira: the inference Worker module ${workerModule} failed to load: `
        ) &&
        message.includes('this worker module throws at its import (test)'),
      `a module that throws at its import: ready() rejects naming the module and its error ` +
        `(${message || 'resolved'})`
    )
  } finally {
    context.destroy()
  }
}

// 3. An engine's init takes 11 s.
const slowInit = async (anira, check, workerModule) => {
  const engine = 'org.anira-test.slow-init'
  const model = await engineModel(anira, engine)
  const context = Context.create(anira, { threads: THREADS, workerModule })
  try {
    const ready = await readyOf(context)
    check(
      ready.resolved && ready.ms >= SLOW_INIT_MS - 100,
      `an engine whose init takes ${SLOW_INIT_MS / 1000} s: ready() resolves after it ` +
        `(${(ready.ms / 1000).toFixed(1)} s${ready.error ? `, ${ready.error.message}` : ''})`
    )
    const { error, handler, report } = prepareOn(
      anira,
      context,
      model,
      engine,
      ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL
    )
    const row = report?.plans()[0]
    handler?.destroy()
    check(
      handler !== undefined && row?.warmupIterations > 0,
      `and the handler prepares, its warm-up measured on the Workers ` +
        `(${error?.message ?? `${row?.warmupIterations} warm-up inferences`})`
    )
  } finally {
    context.destroy()
    model.destroy()
  }
}

// 4. The engine's model download is cut short once.
const downloadCutShort = async (anira, check, workerModule) => {
  const model = await ModelConfig.fromUrl(anira, './ort-gain.model.json', {
    fetchModel: () => false, // the engine runs its own model
  })
  const context = Context.create(anira, { threads: 1, workerModule })
  try {
    const ready = await readyOf(context)
    check(
      ready.resolved,
      `a model download cut short once: the engine fetches it again and ready() resolves ` +
        `(${ready.error?.message ?? 'resolved'})`
    )
    const seen = await requests(TRUNCATED_ONNX)
    check(
      seen === 2,
      `the server saw the model's URL twice, the first response cut short (${seen})`
    )
    const { error, handler, report } = prepareOn(
      anira,
      context,
      model,
      ONNXRUNTIME_WEB_ENGINE_ID,
      0
    )
    const row = report?.plans()[0]
    handler?.destroy()
    check(
      handler !== undefined && row?.warmupIterations > 0,
      `and the handler prepares, its warm-up run by the engine on the Worker ` +
        `(${error?.message ?? `${row?.warmupIterations} warm-up inferences`})`
    )
  } finally {
    context.destroy()
    model.destroy()
  }
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  const anira = await Anira.create()
  anira.setLogSink(() => {})
  // One scenario after the other, each context destroyed before the next is created; one that
  // throws is a failed check, and the next runs all the same.
  for (const [scenario, file] of [
    [initRejects, './boot-failure-init-worker.js'],
    [importThrows, './boot-failure-import-worker.js'],
    [slowInit, './boot-slow-worker.js'],
    [downloadCutShort, './boot-truncated-worker.js'],
  ]) {
    try {
      await scenario(anira, check, new URL(file, import.meta.url).href)
    } catch (error) {
      check(false, `${scenario.name} threw: ${error}`)
    }
  }
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
