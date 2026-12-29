// Inline execution on the web (#271): the bundled gain model (extras/models/model-pool/
// gain.model.json) on the module's own ONNX Runtime engine, forced inline over the render
// quantum, on a context without a pool. No Worker exists: the prepare's warm-up pass runs on this
// thread inside prepare, without context.ready(), and the OfflineAudioContext renders through the
// handler's audio node, whose render callback (the driver thread, in the audio worklet) runs each
// inference inside the process call that completes its hop and never waits (waitMs 0, the
// ordinary entry). A JavaScript processor's beforeInference halves the model's input
// (inline-processor.js), which inline runs where the inference runs: in the worklet, and for the
// pass on this thread, so the processor is defined in both scopes and promises the phase. The
// output is the input halved and times the Static gain, exactly, at the inline latency, the hop
// less the quantum (no queue term); getExecution() and every row's execution say INLINE, the row's
// hook times are the pass's, and its verdict is the inline one. Then the refusals as the
// TypeScript layer passes them on: a variant on a JavaScript
// engine added to the inline handler and a forced inline over a JavaScript engine (#259), and a
// forced hybrid (#260), are ANIRA_ERROR_NOT_SUPPORTED, naming the engine and hybrid, and auto
// runs the JavaScript engine on worker, whatever flags it declared.
// The verdict is window.anira_test_result.
import {
  ANIRA_EM_PROCESSOR_HOOK_BEFORE,
  ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
  ANIRA_ENGINE_FLAG_REALTIME_SAFE,
  ANIRA_PHASE_BIT,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_engine,
  anira_execution,
  anira_hook_source,
  anira_phase,
  anira_rt_verdict,
  anira_status,
  anira_warmup_mode,
  anira_warmup_outcome,
} from '../../dist/index.js'
// Defines the processor on this thread's registry, for the pass inside prepare.
import './inline-processor.js'

const RATE = 48000
const QUANTUM = 128
const QUANTA = 64
const HOP = 512 // the gain model's window, one inference per four quanta
const GAIN = 0.5
const PROCESSOR = 'org.anira-test.inline-half'
const JS_ENGINE_ID = 'org.anira-test.inline-js-gain'
const MODELS = '../../extras/models/model-pool/'

// The status and message of what `call` throws, or null.
const refusalOf = (call) => {
  try {
    call()
  } catch (error) {
    return error instanceof AniraError
      ? { status: error.status, message: error.message }
      : { status: null, message: String(error) }
  }
  return null
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })

  const anira = await Anira.create()
  const { abi } = anira
  anira.setLogSink((record) => console.log(`[anira ${record.group}] ${record.message}`))

  // No pool: inline needs no Worker, and nothing here ever awaits context.ready().
  const context = Context.create(anira, { realtimeThreads: 0 })
  const model = await ModelConfig.fromUrl(
    anira,
    new URL(`${MODELS}gain.model.json`, import.meta.url)
  )
  // The JavaScript engine has no entry in the gain model, so no plan of the prepare is its; a
  // variant added later names it.
  const pipeline = Pipeline.create(anira)
    .addInference(model)
    .addProcessor(PROCESSOR, {
      phases: ANIRA_EM_PROCESSOR_HOOK_BEFORE,
      realtimePhases: ANIRA_PHASE_BIT(anira_phase.ANIRA_PHASE_BEFORE_INFERENCE),
    })
    .addEngine(JS_ENGINE_ID, {
      flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE,
    })
  // The measured budget and the UNTIL_STABLE warm-up, the defaults: the pass runs at prepare.
  const contract = ContractHandle.hard(anira, {
    hostBlockMin: QUANTUM,
    hostRate: RATE,
    execution: anira_execution.ANIRA_EXECUTION_INLINE,
  })
  const handler = InferenceHandler.create(context, pipeline)
  const report = handler.prepare(contract)
  const latency = handler.getLatency()
  check(
    handler.getExecution() === anira_execution.ANIRA_EXECUTION_INLINE,
    `the handler runs inline (getExecution ${handler.getExecution()})`
  )
  check(
    handler.getDriverRatio() === 0.5,
    `the driver ratio left out resolves to 0.5 under inline (${handler.getDriverRatio()})`
  )
  check(
    latency === HOP - QUANTUM,
    `the inline latency is the hop less the quantum, no queue term (${latency})`
  )
  const plans = report.plans()
  check(plans.length >= 1, `the report has ${plans.length} plan(s)`)
  for (const [index, plan] of plans.entries()) {
    check(
      plan.engine === anira_engine.ANIRA_ENGINE_ONNXRUNTIME &&
        plan.execution === anira_execution.ANIRA_EXECUTION_INLINE &&
        plan.rtParallel === 1,
      `plan ${index}: the module's ONNX Runtime engine, execution ${plan.execution}, ` +
        `${plan.rtParallel} inference at a time`
    )
    check(
      plan.warmupIterations >= 1 &&
        plan.warmupOutcome !== anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_NONE &&
        plan.measuredMs > 0,
      `plan ${index}: the warm-up pass ran on this thread inside prepare, without a Worker: ` +
        `${plan.warmupIterations} inferences, measured ${plan.measuredMs.toFixed(3)} ms`
    )
    check(
      plan.hookSource === anira_hook_source.ANIRA_HOOK_SOURCE_MEASURED,
      `plan ${index}: the pass timed the processor's beforeInference on this thread ` +
        `(${plan.beforeInferenceMs.toFixed(3)} ms, source ${plan.hookSource})`
    )
    // The inline load of a fixed block of a quarter hop: four times the real-time factor,
    // against the driver ratio.
    const load = (plan.rtFactor * HOP) / QUANTUM
    const verdict =
      load >= 1
        ? anira_rt_verdict.ANIRA_RT_NOT_REALTIME
        : load >= 0.5
          ? anira_rt_verdict.ANIRA_RT_MARGINAL
          : anira_rt_verdict.ANIRA_RT_COMFORTABLE
    check(
      plan.rtVerdict === verdict,
      `plan ${index}: the inline verdict ${plan.rtVerdict} from the inline load ` +
        `${load.toFixed(4)} against the driver ratio 0.5`
    )
    check(
      plan.pickupMarginMs === 0,
      `plan ${index}: an inline plan is sized for no pickup (pickupMarginMs ${plan.pickupMarginMs})`
    )
  }

  const audio = new OfflineAudioContext(1, QUANTUM * QUANTA, RATE)
  const audioNode = await handler.createAudioNode(audio, {
    params: [1],
    workletModules: [new URL('./inline-processor.js', import.meta.url)],
  })
  audioNode.params.get(1).value = GAIN
  const samples = new Float32Array(QUANTUM * QUANTA)
  for (let i = 0; i < samples.length; i++)
    samples[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / RATE)
  const input = audio.createBuffer(1, samples.length, RATE)
  input.copyToChannel(samples, 0)
  const source = new AudioBufferSourceNode(audio, { buffer: input })
  source.connect(audioNode.node).connect(audio.destination)
  source.start(0)
  const rendered = (await audio.startRendering()).getChannelData(0)
  let wrong = -1
  for (let i = 0; i < rendered.length && wrong < 0; i++) {
    const want = i < latency ? 0 : 0.5 * GAIN * samples[i - latency]
    if (rendered[i] !== want) wrong = i
  }
  const energy = rendered.reduce((sum, x) => sum + x * x, 0)
  check(energy > 1, `the node rendered audio (energy ${energy.toFixed(2)})`)
  check(
    wrong < 0,
    `the output is the input halved by the processor's beforeInference in the worklet and times the ` +
      `Static gain ${GAIN}, exactly, after ${latency} samples, every quantum its own ` +
      `inferences' block (${wrong < 0 ? 'every sample' : `sample ${wrong}: ${rendered[wrong]}`})`
  )
  check(
    handler.rtError() === anira_status.ANIRA_OK,
    `no real-time error (${handler.rtError()})`
  )
  check(
    context.numRealtimeThreads() === 0 && abi.anira_em_inference_threads_in_loop() === 0,
    'no Worker ran: the inferences ran in the audio worklet and, for the pass, on this thread'
  )
  audioNode.destroy()

  // A variant on a JavaScript engine joins no inline handler (#259): addVariant refuses it,
  // naming the engine and, the inline being forced here, worker or auto as the remedy, and the
  // handler keeps what it had.
  const FORCED_REMEDY = 'use ANIRA_EXECUTION_WORKER, or ANIRA_EXECUTION_AUTO'
  const gainJson = await (
    await fetch(new URL(`${MODELS}gain.model.json`, import.meta.url))
  ).json()
  const jsVariant = await ModelConfig.fromJson(
    anira,
    JSON.stringify({ ...gainJson, models: [{ engine: JS_ENGINE_ID }] })
  )
  const added = refusalOf(() => handler.addVariant(jsVariant))
  jsVariant.destroy()
  check(
    added?.status === anira_status.ANIRA_ERROR_NOT_SUPPORTED &&
      added.message.includes(JS_ENGINE_ID) &&
      added.message.includes(FORCED_REMEDY),
    `a forced-inline handler's addVariant of a JavaScript engine's model is ` +
      `ANIRA_ERROR_NOT_SUPPORTED, naming the engine and worker or auto as the remedy ` +
      `(${added?.message})`
  )
  check(
    handler.planReport().numPlans() === plans.length &&
      handler.getExecution() === anira_execution.ANIRA_EXECUTION_INLINE,
    'the refused add leaves the handler as it was'
  )

  // A forced hybrid is refused on the web (#260).
  const hybrid = refusalOf(() =>
    handler.prepare(contract.hardExecution(anira_execution.ANIRA_EXECUTION_HYBRID))
  )
  check(
    hybrid?.status === anira_status.ANIRA_ERROR_NOT_SUPPORTED &&
      hybrid.message.includes('hybrid'),
    `a forced hybrid is ANIRA_ERROR_NOT_SUPPORTED (${hybrid?.message})`
  )
  handler.destroy()
  pipeline.destroy()
  contract.destroy()
  model.destroy()

  // A JavaScript engine under inline (#259): refused when forced, worker under auto, whatever
  // flags it declared. Nothing loads or runs, so no worker module defines it.
  const jsModel = await ModelConfig.fromJson(
    anira,
    JSON.stringify({
      models: [{ engine: JS_ENGINE_ID }],
      inputs: [
        {
          name: 'in',
          dtype: 'float32',
          role: 'streamed',
          axes: [
            ['batch', 1],
            ['channel', 1],
            ['time', QUANTUM],
          ],
        },
      ],
      outputs: [
        {
          name: 'out',
          dtype: 'float32',
          role: 'streamed',
          axes: [
            ['batch', 1],
            ['channel', 1],
            ['time', QUANTUM],
          ],
        },
      ],
    })
  )
  const jsPipeline = Pipeline.create(anira)
    .addInference(jsModel)
    .addEngine(JS_ENGINE_ID, {
      flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE,
    })
  const jsHandler = InferenceHandler.create(context, jsPipeline)
  const jsContract = ContractHandle.hard(anira, {
    hostBlockMin: QUANTUM,
    hostRate: RATE,
    budgetMs: 0.1,
    warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
    execution: anira_execution.ANIRA_EXECUTION_INLINE,
  })
  const forced = refusalOf(() => jsHandler.prepare(jsContract))
  check(
    forced?.status === anira_status.ANIRA_ERROR_NOT_SUPPORTED &&
      forced.message.includes(JS_ENGINE_ID) &&
      forced.message.includes('execution inline (ANIRA_EXECUTION_INLINE)') &&
      forced.message.includes(FORCED_REMEDY),
    `a forced inline over a JavaScript engine is ANIRA_ERROR_NOT_SUPPORTED, naming the engine ` +
      `and worker or auto as the remedy (${forced?.message})`
  )
  jsHandler.prepare(jsContract.hardExecution(anira_execution.ANIRA_EXECUTION_AUTO))
  check(
    jsHandler.getExecution() === anira_execution.ANIRA_EXECUTION_WORKER &&
      jsHandler
        .planReport()
        .plans()
        .every((plan) => plan.execution === anira_execution.ANIRA_EXECUTION_WORKER),
    'auto runs the JavaScript engine on worker, though it declared ANIRA_ENGINE_FLAG_REALTIME_SAFE'
  )
  // A worker plan carries the pickup margin of an idle Worker, 0.1 ms on the web.
  const margins = jsHandler
    .planReport()
    .plans()
    .map((plan) => plan.pickupMarginMs)
  check(
    margins.length >= 1 && margins.every((margin) => margin === 0.1),
    `a worker plan is sized for an idle Worker's pickup of 0.1 ms (pickupMarginMs ${margins})`
  )
  jsHandler.destroy()
  jsPipeline.destroy()
  jsContract.destroy()
  jsModel.destroy()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
