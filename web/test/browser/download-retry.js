// The downloads of ModelConfig.fromUrl and ContractHandle.fromUrl are tried again (#247), each
// retry a Warning record through anira's log. run.mjs serves a path under /__truncate-once/ cut
// short at its first request (its whole Content-Length, half of the bytes, then the connection
// closed): the bundled stereo gain config, the model file it names (relative to it, so under the
// same prefix) and its contract. Each is fetched twice and the load succeeds; the page's log sink
// (anira.setLogSink) receives one Warning in the group anira.web per retry, naming the URL and the
// attempt, and the console sees none of its own. The handler then prepares on the module's own
// ONNX Runtime engine over the downloaded model, its warm-up running it. The verdict is
// window.anira_test_result.
import {
  Anira,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_budget_kind,
  anira_engine,
  anira_log_level,
} from '../../dist/index.js'

const RATE = 48000
const QUANTUM = 128
const PREFIX = '/__truncate-once/extras/models/model-pool/'
const CONFIG = `${PREFIX}stereo_gain.model.json`
const MODEL = `${PREFIX}example-models/SimpleGainNetwork/models/simple_gain_network_stereo.onnx`
const CONTRACT = `${PREFIX}stereo_gain.contract.json`

const requests = async () => await (await fetch('/__requests')).json()

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })

  const anira = await Anira.create()
  const { abi } = anira
  const records = []
  anira.setLogSink((record) => records.push(record))
  // A console.warn of the download's own would bypass the sink.
  const consoleWarnings = []
  const consoleWarn = console.warn
  console.warn = (...args) => {
    consoleWarnings.push(args.join(' '))
    consoleWarn.apply(console, args)
  }

  const model = await ModelConfig.fromUrl(anira, CONFIG)
  const entries = abi.anira_model_config_model_count(model.native())
  const onnx = [...Array(entries).keys()].find(
    (i) =>
      abi.anira_model_config_model_engine(model.native(), i).engine ===
      anira_engine.ANIRA_ENGINE_ONNXRUNTIME
  )
  check(
    onnx !== undefined &&
      abi.anira_model_config_model_path(model.native(), onnx) === null,
    "ModelConfig.fromUrl loads the config and attaches the ONNX entry's bytes"
  )
  const contract = (await ContractHandle.fromUrl(anira, CONTRACT)).hardHostBlocks(
    QUANTUM,
    QUANTUM,
    RATE
  )
  check(
    abi.anira_contract_hard_budget(contract.native()).kind ===
      anira_budget_kind.ANIRA_BUDGET_MEASURED,
    'ContractHandle.fromUrl loads the contract as written'
  )
  const counts = await requests()
  for (const url of [CONFIG, MODEL, CONTRACT]) {
    check(
      counts[url] === 2,
      `${url} was fetched twice, the first response cut short (${counts[url]})`
    )
  }

  const origin = globalThis.location.origin
  for (const url of [CONFIG, MODEL, CONTRACT]) {
    const retries = records.filter(
      (record) =>
        record.level === anira_log_level.ANIRA_LOG_WARNING &&
        record.group === 'anira.web' &&
        record.message.startsWith(
          `anira: fetching ${origin}${url} failed (attempt 1 of 4: `
        )
    )
    check(
      retries.length === 1,
      `one Warning record in anira.web through the log sink for the retry of ${url} ` +
        `(${retries.length})`
    )
  }
  const own = consoleWarnings.filter((line) => line.includes('fetching'))
  check(own.length === 0, `no console.warn of the download's own (${own.length})`)
  console.warn = consoleWarn

  // The downloaded model runs: a prepare whose warm-up runs it on the realtime thread's Worker.
  const context = Context.create(anira, { realtimeThreads: 1 })
  await context.ready()
  const pipeline = Pipeline.create(anira).addInference(model)
  const handler = InferenceHandler.create(context, pipeline)
  let error = null
  try {
    handler.prepare(contract)
  } catch (thrown) {
    error = thrown
  }
  const row = error === null ? handler.planReport().plans()[0] : undefined
  check(
    row?.warmupIterations > 0,
    `the handler prepares on the downloaded model, its warm-up running it ` +
      `(${error?.message ?? `${row?.warmupIterations} warm-up inferences`})`
  )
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
