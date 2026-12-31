// The warm-up on the web: the pool's Workers start with the context, and a prepare whose contract
// warms up (the library's default: a measured budget, UNTIL_STABLE) runs its pass on them, so it
// needs them in their loops. Before context.ready() the prepare is refused with INVALID_STATE
// naming it; after it, the pass reaches a JavaScript engine on its Worker (four inferences or
// more). An engine that sleeps 1.5 hop periods per call on a pool of one prepares all the same,
// not real-time by its report, and an offline render through it completes: nothing in anira
// gates it. A JavaScript processor's beforeInference, which runs on the Worker inside the
// inference, is timed on its own: the plan row reports what it took beside the whole, none
// without a processor, and a variant added under it carries that time as an estimate. A fixed
// window's row reports its one window as both measured points. The verdict is
// window.anira_test_result.
import {
  ANIRA_EM_PROCESSOR_HOOK_BEFORE,
  ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_hook_source,
  anira_rt_verdict,
  anira_status,
  anira_warmup_outcome,
} from '../../dist/index.js'

const QUANTUM = 128
const RATE = 48000
const QUANTA = 32
const COPY = 'org.anira-test.warmup-copy'
const SLOW = 'org.anira-test.warmup-slow'
// The processor of warmup-worker.js, whose beforeInference sleeps 3 ms on the Worker. The row
// must report 2 ms at least: the margin is for the browser's coarsened clock and timer.
const HOOK = 'org.anira-test.warmup-hook'
const HOOK_FLOOR_MS = 2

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

const modelOf = (anira, engine) =>
  ModelConfig.fromJson(
    anira,
    JSON.stringify({
      models: [{ engine }],
      inputs: [streamed('in')],
      outputs: [streamed('out')],
    })
  )

const handlerOf = (anira, context, model, engine) => {
  const pipeline = Pipeline.create(anira)
    .addInference(model)
    .addEngine(engine, { flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL })
  const handler = InferenceHandler.create(context, pipeline)
  pipeline.destroy()
  return handler
}

// The library's defaults: the budget the warm-up pass measures, UNTIL_STABLE.
const defaults = (anira) =>
  ContractHandle.hard(anira, { hostBlockMin: QUANTUM, hostRate: RATE })

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  const anira = await Anira.create()
  anira.setLogSink(() => {})
  const workerModule = new URL('./warmup-worker.js', import.meta.url)
  const copyModel = await modelOf(anira, COPY)
  const slowModel = await modelOf(anira, SLOW)

  // The Workers start with the context but enter their loops only once this thread yields.
  const context = Context.create(anira, { realtimeThreads: 1, workerModule })
  const early = handlerOf(anira, context, copyModel, COPY)
  const contract = defaults(anira)
  let thrown = null
  try {
    early.prepare(contract)
  } catch (error) {
    thrown = error
  }
  check(
    thrown instanceof AniraError &&
      thrown.status === anira_status.ANIRA_ERROR_INVALID_STATE &&
      thrown.message.includes('await context.ready()'),
    `a warm-up before the Workers run is refused, naming ready() (${thrown?.message})`
  )
  early.destroy()

  await context.ready()
  const copy = handlerOf(anira, context, copyModel, COPY)
  const [copyPlan] = copy.prepare(contract).plans()
  check(
    copyPlan.warmupIterations >= 4 &&
      (copyPlan.warmupOutcome === anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_STABLE ||
        copyPlan.warmupOutcome === anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_CAPPED) &&
      copyPlan.measuredMs > 0 &&
      copyPlan.budgetMs === copyPlan.measuredMs,
    `after ready() the pass reached the JavaScript engine on its Worker: ` +
      `${copyPlan.warmupIterations} inferences, budget ${copyPlan.budgetMs.toFixed(4)} ms`
  )
  check(
    copyPlan.measuredLowWindow === QUANTUM &&
      copyPlan.measuredMidWindow === 0 &&
      copyPlan.measuredHighWindow === QUANTUM &&
      copyPlan.measuredLowMs === copyPlan.measuredMs &&
      copyPlan.measuredMidMs === 0 &&
      copyPlan.measuredHighMs === copyPlan.measuredMs,
    `a fixed window's row reports its one window as both measured points and no middle: ` +
      `${copyPlan.measuredLowWindow} / ${copyPlan.measuredMidWindow} / ` +
      `${copyPlan.measuredHighWindow}, ${copyPlan.measuredHighMs.toFixed(4)} ms`
  )
  check(
    copyPlan.hookSource === anira_hook_source.ANIRA_HOOK_SOURCE_NONE &&
      copyPlan.beforeInferenceMs === 0 &&
      copyPlan.afterInferenceMs === 0,
    `a pipeline without a processor reports no hook time (source ${copyPlan.hookSource}, ` +
      `${copyPlan.beforeInferenceMs} / ${copyPlan.afterInferenceMs} ms)`
  )
  copy.destroy()

  const slow = handlerOf(anira, context, slowModel, SLOW)
  const [slowPlan] = slow.prepare(contract).plans()
  check(
    slowPlan.rtVerdict === anira_rt_verdict.ANIRA_RT_NOT_REALTIME &&
      slowPlan.rtFactor >= 1.5 &&
      slowPlan.rtParallel === 1,
    `an engine of 1.5 hop periods per call prepares, not real-time: factor ` +
      `${slowPlan.rtFactor.toFixed(2)} of ${slowPlan.rtParallel}`
  )
  const audio = new OfflineAudioContext(1, QUANTUM * QUANTA, RATE)
  const audioNode = await slow.createAudioNode(audio, { waitMs: 1000 })
  const tone = new Float32Array(QUANTUM * QUANTA).fill(0.25)
  const buffer = audio.createBuffer(1, tone.length, RATE)
  buffer.copyToChannel(tone, 0)
  const source = new AudioBufferSourceNode(audio, { buffer })
  source.connect(audioNode.node).connect(audio.destination)
  source.start(0)
  const rendered = (await audio.startRendering()).getChannelData(0)
  const latency = slow.getLatency()
  check(
    latency < rendered.length && rendered[rendered.length - 1] === 0.25,
    `an offline render through it completes, ungated (latency ${latency})`
  )
  audioNode.destroy()
  slow.destroy()

  // The copy model again, under the processor whose beforeInference sleeps on the Worker: the
  // pass times the hook's own call inside each inference, and the row reports it beside the
  // whole, which holds it. The processor fills no afterInference, which reads 0.
  const hookedPipeline = Pipeline.create(anira)
    .addInference(copyModel)
    .addEngine(COPY, { flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL })
    .addEngine(SLOW, { flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL })
    .addProcessor(HOOK, { phases: ANIRA_EM_PROCESSOR_HOOK_BEFORE, realtimePhases: 0 })
  const hooked = InferenceHandler.create(context, hookedPipeline)
  hookedPipeline.destroy()
  const [hookedPlan] = hooked.prepare(contract).plans()
  check(
    hookedPlan.hookSource === anira_hook_source.ANIRA_HOOK_SOURCE_MEASURED &&
      hookedPlan.beforeInferenceMs >= HOOK_FLOOR_MS &&
      hookedPlan.afterInferenceMs === 0 &&
      hookedPlan.measuredMs >= hookedPlan.beforeInferenceMs,
    `the pass timed the processor's beforeInference on its Worker: ` +
      `${hookedPlan.beforeInferenceMs.toFixed(3)} ms of ${hookedPlan.measuredMs.toFixed(3)} ms ` +
      `(source ${hookedPlan.hookSource}, afterInference ${hookedPlan.afterInferenceMs} ms)`
  )

  // A variant added to it: the add's pass does not call the processor, so the new row carries
  // the hook's time of the prepare as an estimate, inside its measured time.
  hooked.addVariant(slowModel)
  const addedPlan = hooked.planReport().plans()[1]
  check(
    addedPlan !== undefined &&
      addedPlan.hookSource === anira_hook_source.ANIRA_HOOK_SOURCE_ESTIMATED &&
      addedPlan.beforeInferenceMs === hookedPlan.beforeInferenceMs &&
      addedPlan.afterInferenceMs === 0 &&
      addedPlan.measuredMs > addedPlan.beforeInferenceMs &&
      addedPlan.budgetMs === addedPlan.measuredMs &&
      addedPlan.measuredHighMs === addedPlan.measuredMs,
    `an added variant's row carries the hook's time as an estimate: ` +
      `${addedPlan?.beforeInferenceMs.toFixed(3)} ms of ${addedPlan?.measuredMs.toFixed(3)} ms ` +
      `(source ${addedPlan?.hookSource})`
  )
  hooked.destroy()
  contract.destroy()
  copyModel.destroy()
  slowModel.destroy()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
