// Configs once (D6): a bundled model config and its contract, loaded on the web as a native host
// loads them. extras/models/model-pool/gain.model.json and gain.contract.json are fetched as they
// are in the repository (run.mjs serves extras/models next to the package); ModelConfig.fromUrl
// fetches the model file of every entry whose engine this module has compiled in (the ONNX
// Runtime entry: simple_gain_network_mono.onnx, relative to the config) and attaches it as bytes,
// and leaves the others (LibTorch, TFLite, LiteRT, ExecuTorch) unfetched. The handler runs the
// entry on the module's built-in ONNX Runtime engine, on a pool of one Wasm Worker (no worker
// module: the built-in engine needs no JavaScript), streamed through the handler's audio node in
// an OfflineAudioContext with the Static gain as its AudioParam. The output must be the input
// times the gain after the handler's latency. The verdict is window.anira_test_result.
import {
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_budget_kind,
  anira_edge_class,
  anira_engine,
  anira_late_policy,
  anira_rt_verdict,
  anira_status,
  anira_warmup_outcome,
} from '../../dist/index.js'

const RATE = 48000
const QUANTUM = 128
const QUANTA = 64
const GAIN = 0.5
const MODELS = '../../extras/models/model-pool/'

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })

  const anira = await Anira.create()
  const { abi } = anira
  anira.setLogSink((record) => console.log(`[anira ${record.group}] ${record.message}`))

  const model = await ModelConfig.fromUrl(
    anira,
    new URL(`${MODELS}gain.model.json`, import.meta.url)
  )
  const entries = abi.anira_model_config_model_count(model.native())
  const entryOf = (engine) =>
    [...Array(entries).keys()].find(
      (i) => abi.anira_model_config_model_engine(model.native(), i).engine === engine
    )
  const onnx = entryOf(anira_engine.ANIRA_ENGINE_ONNXRUNTIME)
  check(
    onnx !== undefined &&
      abi.anira_model_config_model_path(model.native(), onnx) === null,
    `the ONNX Runtime entry (${onnx} of ${entries}) carries its fetched bytes`
  )
  const libtorch = entryOf(anira_engine.ANIRA_ENGINE_LIBTORCH)
  check(
    libtorch !== undefined &&
      abi.anira_model_config_model_path(model.native(), libtorch) !== null,
    'an entry of an engine this module lacks keeps its path, unfetched'
  )
  // The file leaves the host blocks to the host: the render quantum at the context's rate.
  const contract = (
    await ContractHandle.fromUrl(
      anira,
      new URL(`${MODELS}gain.contract.json`, import.meta.url)
    )
  ).hardHostBlocks(QUANTUM, QUANTUM, RATE)
  check(
    abi.anira_contract_hard_budget(contract.native()).kind ===
      anira_budget_kind.ANIRA_BUDGET_MEASURED,
    'the contract file is read as written (the measured budget)'
  )
  // An Async contract reads back through the module's getters, from its JSON text as from
  // ContractHandle.async, and minting what async() answers gives an equal contract; the Hard
  // contract's read-back is WRONG_CONTRACT.
  const asyncFile = ContractHandle.fromJson(
    anira,
    '{"async": {"deadline_ms": 33.3, "on_late": "drop", "parallel": 2, "max_tickets": 3,' +
      ' "window_max": 48000}, "edge_cost": "zero_copy"}'
  )
  const loaded = asyncFile.async()
  asyncFile.destroy()
  check(
    loaded.deadlineMs === 33.3 &&
      loaded.onLate === anira_late_policy.ANIRA_LATE_DROP &&
      loaded.parallel === 2 &&
      loaded.maxTickets === 3 &&
      loaded.windowMax === 48000 &&
      loaded.edgeCost === anira_edge_class.ANIRA_EDGE_ZERO_COPY,
    `an Async contract file reads back as written (${JSON.stringify(loaded)})`
  )
  const minted = ContractHandle.async(anira, loaded)
  const again = minted.async()
  minted.destroy()
  check(
    JSON.stringify(again) === JSON.stringify(loaded),
    `minting the read-back gives an equal Async contract (${JSON.stringify(again)})`
  )
  let wrong = undefined
  try {
    contract.async()
  } catch (error) {
    wrong = error
  }
  check(
    wrong instanceof AniraError &&
      wrong.status === anira_status.ANIRA_ERROR_WRONG_CONTRACT,
    `a Hard contract's async() throws WRONG_CONTRACT (${wrong})`
  )
  // The module's deadline rule: past 9223372036854 ms (the range of a 64-bit count of
  // nanoseconds) and NaN are refused, the bound itself taken.
  const bounded = ContractHandle.async(anira)
  const refusalOf = (deadlineMs) => {
    try {
      bounded.asyncDeadline(deadlineMs)
    } catch (error) {
      return error instanceof AniraError ? error.status : `${error}`
    }
    return anira_status.ANIRA_OK
  }
  const past = refusalOf(9223372036855)
  const nan = refusalOf(Number.NaN)
  const atBound = refusalOf(9223372036854)
  // The module's window_max rule: a positive count of anchor elements; 0 is refused, and
  // undefined restores no limit.
  let zeroLimit = anira_status.ANIRA_OK
  try {
    bounded.asyncWindowMax(0)
  } catch (error) {
    zeroLimit = error instanceof AniraError ? error.status : `${error}`
  }
  bounded.asyncWindowMax(4096)
  const limited = bounded.async().windowMax
  bounded.asyncWindowMax(undefined)
  const unlimited = bounded.async().windowMax
  // The module's host_block_max rule: a positive count of anchor elements; 0 is refused, and
  // undefined restores none.
  let zeroBlock = anira_status.ANIRA_OK
  try {
    bounded.asyncHostBlockMax(0)
  } catch (error) {
    zeroBlock = error instanceof AniraError ? error.status : `${error}`
  }
  bounded.asyncHostBlockMax(1024)
  const blocked = bounded.async().hostBlockMax
  bounded.asyncHostBlockMax(undefined)
  const unblocked = bounded.async().hostBlockMax
  bounded.destroy()
  check(
    past === anira_status.ANIRA_ERROR_INVALID_ARGUMENT &&
      nan === anira_status.ANIRA_ERROR_INVALID_ARGUMENT &&
      atBound === anira_status.ANIRA_OK,
    `the module refuses a deadline past the bound and NaN, and takes the bound (${past}, ${nan}, ${atBound})`
  )
  check(
    zeroLimit === anira_status.ANIRA_ERROR_INVALID_ARGUMENT &&
      limited === 4096 &&
      unlimited === undefined,
    `the module refuses a window_max of 0, keeps 4096 and restores no limit (${zeroLimit}, ${limited}, ${unlimited})`
  )
  check(
    zeroBlock === anira_status.ANIRA_ERROR_INVALID_ARGUMENT &&
      blocked === 1024 &&
      unblocked === undefined,
    `the module refuses a host_block_max of 0, keeps 1024 and restores none (${zeroBlock}, ${blocked}, ${unblocked})`
  )

  // The file's warm-up runs at prepare on the pool's Workers, which start with the context:
  // ready() before the prepare.
  const context = Context.create(anira, { realtimeThreads: 1 })
  await context.ready()
  const pipeline = Pipeline.create(anira).addInference(model)
  const handler = InferenceHandler.create(context, pipeline)
  const report = handler.prepare(contract)
  const latency = handler.getLatency()
  check(
    true,
    `the handler prepared on the built-in ONNX Runtime engine (latency ${latency})`
  )
  for (const plan of report.plans()) {
    check(
      plan.warmupIterations >= 1 &&
        plan.warmupOutcome !== anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_NONE &&
        plan.measuredMs > 0 &&
        plan.medianMs > 0 &&
        plan.medianMs <= plan.measuredMs,
      `the plan's warm-up ran on the Workers: ${plan.warmupIterations} inferences, measured ` +
        `${plan.measuredMs.toFixed(3)} ms (median ${plan.medianMs.toFixed(3)} ms)`
    )
    const load = plan.rtFactor / plan.rtParallel
    const verdict =
      load >= 1
        ? anira_rt_verdict.ANIRA_RT_NOT_REALTIME
        : load >= 0.75
          ? anira_rt_verdict.ANIRA_RT_MARGINAL
          : anira_rt_verdict.ANIRA_RT_COMFORTABLE
    check(
      plan.rtFactor > 0 && plan.rtParallel === 1 && plan.rtVerdict === verdict,
      `its real-time factor ${plan.rtFactor.toFixed(3)} of ${plan.rtParallel} gives the ` +
        `verdict ${plan.rtVerdict}`
    )
  }

  const audio = new OfflineAudioContext(1, QUANTUM * QUANTA, RATE)
  const audioNode = await handler.createAudioNode(audio, { params: [1], waitMs: 500 })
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
  let worst = 0
  for (let i = latency; i < rendered.length; i++) {
    worst = Math.max(worst, Math.abs(rendered[i] - GAIN * samples[i - latency]))
  }
  const energy = rendered.reduce((sum, x) => sum + x * x, 0)
  check(energy > 1, `the node rendered audio (energy ${energy.toFixed(2)})`)
  check(
    worst < 1e-6,
    `the output is the input times the Static gain ${GAIN} after ${latency} samples ` +
      `(worst error ${worst})`
  )

  audioNode.destroy()
  handler.destroy()
  pipeline.destroy()
  contract.destroy()
  model.destroy()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
