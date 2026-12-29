// A failed boot of the inference Workers, and a slow one (#247). A Worker imports its context's
// worker module and awaits its engines' init before its loop; when either fails it records the
// failure (anira_em_inference_thread_boot_failure) and enters its loop all the same.
// Context.ready() rejects with what it recorded as soon as it is there, and a prepare of a session
// on the inference threads is refused with the same text, until the context (the last one) is
// destroyed and the thread groups stopped. Contexts one after the other, each destroyed before the
// next:
//
// 1. boot-failure-init-worker.js, an engine whose init rejects: ready() rejects with an
//    AniraError naming the worker module, the engine and the init's error; a prepare is refused
//    with it, with or without a warm-up, while an inline session (the bundled gain model on the
//    module's own ONNX Runtime engine) prepares beside the record; destroying the context forgets
//    it. Handed back, the failure is logged nowhere: no console message carries it once each
//    Worker wrote a marker after the bootstrap handled the failure (boot-failure-init-worker.js).
// 2. boot-failure-import-worker.js, a module that throws at its import: ready() rejects naming
//    the module and its error. (The bootstrap reports a failed import and a failed init through
//    one function, whose silence 1 checks; a module whose import failed runs nothing afterwards
//    that could write a marker, so its console is not read here.)
// 3. boot-failure-timed-worker.js on two Workers that fail 300 ms apart with texts of their own:
//    the record keeps the first, also once the second Worker failed and entered its loop.
// 4. The same module on one Worker, its context destroyed while the engine's init waits: the
//    stop cancels the boot, and the failure that follows records nothing.
// 5. The same module failing with a text longer than the record (1023 bytes) whose last
//    character would straddle the end: the record is cut before that character, never inside it.
// 6. boot-slow-worker.js, an engine whose init takes 11 s: ready() (no time limit) resolves
//    after it, and the handler prepares and warms up on the Workers.
// 7. boot-truncated-worker.js, the ONNX Runtime Web engine whose model URL the test server cuts
//    short once (run.mjs): the engine fetches it again, ready() resolves, the handler prepares
//    and warms up on it; the server saw the URL twice. The retry's Warning record is the
//    Worker's own, and reaches the console once, from the Worker, in each state of the page's
//    log: with a sink of the page's own (the Worker's registry writes it, consoleLogSink; the
//    page's sink never gets it), with none (setLogSink(null): the platform sink writes it), and
//    with the console sink (setLogSink()). One context per state, each a URL of its own.
// 8. boot-unregistered-log-worker.js, with a sink of the page's own: a record the Worker logs
//    while its scope has no registry reaches the Worker's console once, as the platform sink
//    writes it, and never the page's sink.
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
  anira_execution,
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

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// The bytes of `text` in UTF-8, as the record holds it.
const utf8Bytes = (text) => new TextEncoder().encode(text).length

// A word of the module's memory for the timed worker module's counter, zeroed; freed by `free`.
const counterOn = (anira) => {
  const address = anira.module._malloc(4)
  Atomics.store(new Int32Array(anira.memory.buffer), address >> 2, 0)
  return {
    address,
    value: () => Atomics.load(new Int32Array(anira.memory.buffer), address >> 2),
    free: () => anira.module._free(address),
  }
}

// Poll `condition` every 10 ms for at most `ms`: whether it held.
// The console messages of the page and its Workers (run.mjs) once `count` Workers wrote `marker`:
// a Worker's messages reach the test in the order it wrote them, so whatever it wrote before its
// marker is among them. Throws after 30 s without the markers.
const consoleAfter = async (marker, count = 1) => {
  const deadline = performance.now() + 30000
  for (;;) {
    const messages = await anira_test_console()
    const markers = messages.filter(({ worker, text }) => worker && text === marker)
    if (markers.length >= count) return messages
    if (performance.now() > deadline) {
      throw new Error(
        `${markers.length} of ${count} Workers wrote '${marker}' within 30 s`
      )
    }
    await sleep(10)
  }
}

const within = async (ms, condition) => {
  const deadline = performance.now() + ms
  while (!condition()) {
    if (performance.now() > deadline) return false
    await sleep(10)
  }
  return true
}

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
  const context = Context.create(anira, { realtimeThreads: THREADS, workerModule })
  try {
    const ready = await readyOf(context)
    check(
      ready.error instanceof AniraError &&
        ready.error.status === anira_status.ANIRA_ERROR_INVALID_STATE &&
        ready.error.message === `anira: ${recorded}`,
      `an engine whose init rejects: ready() rejects with an AniraError naming the module, ` +
        `the engine and the error (${ready.error?.message ?? 'resolved'})`
    )
    // Handed back, so logged nowhere (logging.rst, "The rule"): no console message carries it,
    // read once every Worker wrote its marker after the bootstrap handled the failure.
    const logged = (
      await consoleAfter('anira-test: the failed boot was handled', THREADS)
    ).filter(({ text }) => text.includes(recorded))
    check(
      logged.length === 0,
      `and no console message carries the failure (${JSON.stringify(logged)})`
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
    // An inline session runs no inference on the Workers: it prepares beside the record, its
    // warm-up on this thread.
    const gain = await ModelConfig.fromUrl(
      anira,
      new URL('../../extras/models/model-pool/gain.model.json', import.meta.url)
    )
    const pipeline = Pipeline.create(anira).addInference(gain)
    const contract = ContractHandle.hard(anira, {
      hostBlockMin: QUANTUM,
      hostRate: 48000,
      execution: anira_execution.ANIRA_EXECUTION_INLINE,
    })
    const inline = InferenceHandler.create(context, pipeline)
    let inlineError = null
    try {
      inline.prepare(contract)
    } catch (error) {
      inlineError = error
    }
    check(
      inlineError === null &&
        inline.getExecution() === anira_execution.ANIRA_EXECUTION_INLINE &&
        inline.planReport().plans()[0].warmupIterations > 0 &&
        anira.abi.anira_em_inference_thread_boot_failure() === recorded,
      `an inline session prepares while the failure is recorded, its warm-up on this thread ` +
        `(${inlineError?.message ?? 'prepared'})`
    )
    inline.destroy()
    contract.destroy()
    pipeline.destroy()
    gain.destroy()
  } finally {
    context.destroy()
    model.destroy()
  }
  check(
    anira.abi.anira_em_inference_thread_boot_failure() === null,
    'destroying the context (the thread groups stopped) forgets the failure'
  )
}

// 2. The worker module throws at its import.
const importThrows = async (anira, check, workerModule) => {
  const context = Context.create(anira, { realtimeThreads: THREADS, workerModule })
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

// 3. Two Workers fail with texts of their own, 300 ms apart: the first record stays.
const firstFailureStays = async (anira, check, workerModule) => {
  const counter = counterOn(anira)
  const url = `${workerModule}?counter=${counter.address}&step=300`
  const context = Context.create(anira, { realtimeThreads: 2, workerModule: url })
  try {
    const first =
      `the inference Worker module ${url} failed its boot: the JavaScript engine ` +
      "'org.anira-test.timed-failure' failed its init: Worker 0 failed its init (test)"
    const ready = await readyOf(context)
    check(
      ready.error?.message === `anira: ${first}`,
      `two Workers fail: ready() rejects with the first failure (${ready.error?.message})`
    )
    const bothFailed = await within(5000, () => {
      return counter.value() === 2 && anira.abi.anira_em_inference_threads_in_loop() === 2
    })
    check(
      bothFailed && anira.abi.anira_em_inference_thread_boot_failure() === first,
      `once the second Worker failed with its own text and entered its loop, the record is the ` +
        `first's (both failed: ${bothFailed}; ` +
        `${anira.abi.anira_em_inference_thread_boot_failure()})`
    )
  } finally {
    context.destroy()
    counter.free()
  }
}

// 4. A boot cancelled by the stop records nothing when its init then fails.
const cancelledRecordsNothing = async (anira, check, workerModule) => {
  const counter = counterOn(anira)
  const url = `${workerModule}?counter=${counter.address}&step=400`
  const context = Context.create(anira, { realtimeThreads: 1, workerModule: url })
  const inInit = await within(5000, () => counter.value() === 1)
  context.destroy() // the thread groups stop while the engine's init waits: the boot is cancelled
  await sleep(1500) // the init fails 400 ms after it began, the Worker finishes its boot
  check(
    inInit && anira.abi.anira_em_inference_thread_boot_failure() === null,
    `a boot the stop cancelled records nothing when its init then fails (in its init: ` +
      `${inInit}; ${anira.abi.anira_em_inference_thread_boot_failure()})`
  )
  counter.free()
}

// 5. A text longer than the record is cut at a character's boundary.
const longFailureCut = async (anira, check, workerModule) => {
  const RECORD = 1023 // bytes of text the record holds before its NUL
  const textOf = (url, pad, long) =>
    `the inference Worker module ${url} failed its boot: the JavaScript engine ` +
    "'org.anira-test.timed-failure' failed its init: Worker 0 failed its init (test)" +
    `${'x'.repeat(pad)}${'€'.repeat(long)}`
  // The ASCII padding that leaves 1 byte of the record to a three-byte character: the cut falls
  // inside it unless it keeps to the boundary. The URL's length does not depend on the pad digit.
  const urlOf = (pad) => `${workerModule}?pad=${pad}&long=400`
  const head = utf8Bytes(textOf(urlOf(0), 0, 0))
  const pad = (((RECORD - head - 1) % 3) + 3) % 3
  const url = urlOf(pad)
  const full = textOf(url, pad, 400)
  const kept = head + pad + 3 * Math.floor((RECORD - head - pad) / 3)
  const context = Context.create(anira, { realtimeThreads: 1, workerModule: url })
  try {
    const ready = await readyOf(context)
    const recorded = anira.abi.anira_em_inference_thread_boot_failure() ?? ''
    check(
      ready.error?.message === `anira: ${recorded}` &&
        utf8Bytes(full) > RECORD &&
        (RECORD - head - pad) % 3 === 1 &&
        utf8Bytes(recorded) === kept &&
        full.startsWith(recorded) &&
        !recorded.includes('\uFFFD'),
      `a ${utf8Bytes(full)}-byte failure is cut to ${utf8Bytes(recorded)} bytes (want ${kept}, ` +
        `the last whole character within ${RECORD}), a prefix of the text without a broken ` +
        `character`
    )
  } finally {
    context.destroy()
  }
}

// 6. An engine's init takes 11 s.
const slowInit = async (anira, check, workerModule) => {
  const engine = 'org.anira-test.slow-init'
  const model = await engineModel(anira, engine)
  const context = Context.create(anira, { realtimeThreads: THREADS, workerModule })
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

// 7. The engine's model download is cut short once, the page's log in `state`.
const downloadCutShort = async (anira, check, workerModule, state) => {
  const pageRecords = []
  if (state === 'a sink of its own')
    anira.setLogSink((record) => pageRecords.push(record))
  else if (state === 'no sink') anira.setLogSink(null)
  else anira.setLogSink()
  const query = `?log=${state.replaceAll(' ', '-')}`
  const truncated = TRUNCATED_ONNX + query
  const model = await ModelConfig.fromUrl(anira, './ort-gain.model.json', {
    fetchModel: () => false, // the engine runs its own model
  })
  const context = Context.create(anira, {
    realtimeThreads: 1,
    workerModule: workerModule + query,
  })
  try {
    const ready = await readyOf(context)
    check(
      ready.resolved,
      `${state}: a model download cut short once: the engine fetches it again and ready() ` +
        `resolves (${ready.error?.message ?? 'resolved'})`
    )
    const seen = await requests(truncated)
    check(
      seen === 2,
      `${state}: the server saw the model's URL twice, the first response cut short (${seen})`
    )
    // The retry's warning, one record of the Worker's: on the console once, at warning level,
    // from the Worker, in the format of the sink that wrote it; read once the Worker wrote its
    // marker after the engine's init.
    const retry = `onnxruntime-web: fetching ${truncated} failed (attempt 1 of 4`
    const written = (
      await consoleAfter(`anira-test: the engine of ${query} is initialised`)
    ).filter(({ text }) => text.includes(retry))
    const format = state === 'no sink' ? '[warn][native][anira.web] ' : '[anira.web] '
    check(
      written.length === 1 &&
        written[0].worker &&
        written[0].type === 'warning' &&
        written[0].text.startsWith(format + retry),
      `${state}: the retry's warning reaches the Worker's console once, as ` +
        `"${format}onnxruntime-web: ..." (${JSON.stringify(written)})`
    )
    check(
      !pageRecords.some(({ message }) => message.includes(retry)),
      `${state}: the page's sink never gets the Worker's record ` +
        `(${pageRecords.length} records)`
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
      `${state}: and the handler prepares, its warm-up run by the engine on the Worker ` +
        `(${error?.message ?? `${row?.warmupIterations} warm-up inferences`})`
    )
  } finally {
    context.destroy()
    model.destroy()
    anira.setLogSink(() => {})
  }
}

// 8. A record of a Worker whose scope has no registry, with a sink of the page's own.
const unregisteredLog = async (anira, check, workerModule) => {
  const pageRecords = []
  anira.setLogSink((record) => pageRecords.push(record))
  const context = Context.create(anira, { realtimeThreads: 1, workerModule })
  try {
    const ready = await readyOf(context)
    check(ready.resolved, `ready() resolves (${ready.error?.message ?? 'resolved'})`)
    const message = 'a record of a scope without a registry (test)'
    const written = (await consoleAfter('anira-test: logged without a registry')).filter(
      ({ text }) => text.includes(message)
    )
    check(
      written.length === 1 &&
        written[0].worker &&
        written[0].type === 'warning' &&
        written[0].text === `[warn][native][anira.test] ${message}`,
      `a record of a Worker whose scope has no registry reaches the Worker's console once, as ` +
        `the platform sink writes it (${JSON.stringify(written)})`
    )
    check(
      !pageRecords.some((record) => record.message === message),
      `and the page's sink never gets it (${pageRecords.length} records)`
    )
  } finally {
    context.destroy()
    anira.setLogSink(() => {})
  }
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  const anira = await Anira.create()
  anira.setLogSink(() => {})
  // One scenario after the other, each context destroyed before the next is created; one that
  // throws is a failed check, and the next runs all the same.
  for (const [scenario, file, ...rest] of [
    [initRejects, './boot-failure-init-worker.js'],
    [importThrows, './boot-failure-import-worker.js'],
    [firstFailureStays, './boot-failure-timed-worker.js'],
    [cancelledRecordsNothing, './boot-failure-timed-worker.js'],
    [longFailureCut, './boot-failure-timed-worker.js'],
    [slowInit, './boot-slow-worker.js'],
    [downloadCutShort, './boot-truncated-worker.js', 'a sink of its own'],
    [downloadCutShort, './boot-truncated-worker.js', 'no sink'],
    [downloadCutShort, './boot-truncated-worker.js', 'the console sink'],
    [unregisteredLog, './boot-unregistered-log-worker.js'],
  ]) {
    try {
      await scenario(anira, check, new URL(file, import.meta.url).href, ...rest)
    } catch (error) {
      check(false, `${scenario.name}${rest.length ? ` (${rest})` : ''} threw: ${error}`)
    }
  }
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
