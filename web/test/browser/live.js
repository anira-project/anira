// A live AudioContext (Chromium only: headless Firefox keeps a live context suspended, it has no
// audio output to run against). A live context renders each device callback as a burst of render
// quanta back to back (the browser test runs Chromium on its fake output, run.mjs: callbacks of
// 481 frames, four quanta of 128; a sound card's callback is often 2048 frames, 16 quanta), so a
// handler must be prepared for blocks up to that burst for its inferences to keep up.
// measureRenderGeometry measures it; the test's oracle is Chromium's baseLatency (its callback
// buffer, in whole quanta), read here and never by the library. The bundled gain config
// (extras/models/model-pool/gain.model.json, the built-in ONNX Runtime engine) is prepared at the
// measured geometry with the miss policy ZEROS, a tone streams through the handler's audio node,
// and a tap after the node counts the quanta that are all zero (a missed quantum: the tone never
// is) once the stream has started. Expected: 0.
// A node at that geometry whose first quanta the audio thread renders while the call that made
// it has not returned (the page stalls the main thread there) streams as well. While the first
// stream runs: a load processor that is not anira's spins in every call and stalls in every
// 16th, and the probe must measure the device's burst or more; then a second node whose JavaScript
// processor spins 8 ms per inference streams too. Held by the page, that node is silent and its
// processor does not run; held by the probe (measureRenderGeometry's `hold`), the processor does
// not run from the probe's hold to its release, the probe measures the device's burst (unheld,
// logged), and the node streams again behind it. Then a node streaming at host_block_max = one
// quantum (which misses where the burst exceeds its latency) is re-prepared mid-stream through
// audioNode.prepare to a host_block_max past that latency: a plain handler.prepare is refused
// meanwhile, the output goes on, the latency read back changes, and no quantum misses after the
// re-prepare. Last, contexts
// created with renderSizeHint 256, 480, 2047 and "hardware" where the browser takes it: the quantum
// is the size, the burst the device's, and a node at that geometry misses no quantum. The verdict
// is window.anira_test_result.
//
// What the page may ask of a live context: its callbacks are the machine's, and one that comes
// late is followed closely by the next. The probe then counts both as one run, so a measurement
// is the device's burst or more, never less, and the page compares with its oracle by measuring
// until one is it (untilDevice below). A stream sees the same callbacks: a late one and the next
// render back to back, more quanta in a row than its handler was prepared for, so a stream that
// missed a quantum is counted again where its tap saw such a run, and only there (countOnTime).
// What the page asks of the hold are counts, which no callback's time changes: the quanta that
// were silent and the calls of the node's processor.
//
// The oracle describes a device that asks for its callbacks one by one, a period apart: Chromium's
// fake output (--disable-audio-output, which run.mjs passes; also what a machine without a sound
// card gets). A real device may hand the browser its callbacks in bunches of two or three, every
// time, which baseLatency does not say: the probe then reports what the device does (headless
// Chromium on an ALSA card, callbacks of 481 frames: 1024 to 1536 frames in every measurement),
// and the comparisons with the oracle fail there by design of the oracle, not of the probe.
import {
  ANIRA_EM_PROCESSOR_HOOK_PRE,
  ANIRA_EM_PROCESSOR_HOOK_PREPARE,
  ANIRA_EM_PROCESSOR_HOOK_UNPREPARE,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_miss_policy,
  anira_status,
  defineProcessor,
  heap,
  measureRenderGeometry,
  anira_budget_kind,
  anira_warmup_mode,
} from '../../dist/index.js'

const MODELS = '../../extras/models/model-pool/'
const LOAD_PROCESSOR = 'org.anira-test.load'
// The tap counts from this many seconds after the node starts, for this many seconds.
const SETTLE_S = 0.75
const MEASURE_S = 2
// A held node's quanta are counted for this many seconds.
const HELD_S = 0.25
// The measurements a comparison with the oracle may take (untilDevice), and the counts of a
// stream that must miss nothing (countOnTime).
const MEASURE_TRIES = 8
const COUNT_TRIES = 4

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// The test's oracle of a Chromium context's burst: its baseLatency (the callback buffer over the
// rate) in whole quanta.
const burstOf = (context, quantum) =>
  Math.ceil((context.baseLatency * context.sampleRate) / quantum - 1e-9) * quantum

// The probe against the oracle. A live context's callbacks come when the browser and the
// machine let them. After a callback that came late the next one follows closely, and the probe,
// which takes the longest run of back-to-back calls it saw, counts both as one run: more than
// the device's burst, never less (renderGeometry.ts, runGap: "the errors left are long ones").
// By runGap's rule, late enough is a third of what the period has beyond a quantum: 2.5 ms at
// 128-frame quanta and 1.6 ms at 256 for callbacks of 10 ms. A context with nothing on its
// audio thread does that too (headless Chromium, callbacks of 10 ms: one window in forty on an
// idle machine, one in eight confined to four busy cores), and nothing the page can see tells
// such a window from another: its longest gap between two calls is a millisecond or two over
// the period, as in many windows the probe measures exactly. So one measurement proves "the
// device's burst or more", and a comparison measures until one is the device's burst, at most
// MEASURE_TRIES times. A measurement below the device's burst is never taken again, and the
// burst of every measurement is reported. What this cannot see is a probe that reports too
// much in some windows for another reason; the arithmetic of the runs is pinned on recorded
// times in test/render-geometry.test.ts. `measure` makes one measurement.
const untilDevice = async (device, measure) => {
  const bursts = []
  let geometry
  do {
    geometry = await measure()
    bursts.push(geometry.burst)
  } while (geometry.burst > device && bursts.length < MEASURE_TRIES)
  return { geometry, bursts, exact: geometry.burst === device }
}

// A stream at the measured geometry against "no quantum misses". Its handler is prepared for
// blocks up to `burst` frames, the device's burst: the quanta of one callback. A callback that
// comes late renders back to back with the next, a run of more quanta than that: the host broke
// the handler's contract, and the stream may miss a quantum there (on four busy cores the silent
// quanta of such counts lay inside runs of 1024 and 2432 frames for a burst of 512; a callback 8
// ms late, followed 2 ms later by the next, is one of them). The stream's tap reports the
// longest run of back-to-back quanta it saw (calls less than half a period apart). So a count
// with a missed quantum is taken again when that run was longer than `burst`, at most
// COUNT_TRIES counts in all; a miss without one stands, and so does a miss in the last count.
// Every count left behind is reported with its longest run. `run` is a stream at `burst`.
const countOnTime = async (run, burst) => {
  const leftBehind = []
  let counts = await run.count()
  while (
    counts.zeros > 0 &&
    counts.longestRun > burst &&
    leftBehind.length < COUNT_TRIES - 1
  ) {
    leftBehind.push(`${counts.zeros} missed in a run of ${counts.longestRun}`)
    counts = await run.count()
  }
  const rule = `a count is taken again after a run longer than the burst ${burst}`
  const longest =
    counts.zeros > 0 ? `, the longest run ${counts.longestRun} frames (${rule})` : ''
  const again =
    leftBehind.length > 0 ? `; counted again after ${leftBehind.join(', ')}` : ''
  return {
    ...counts,
    missed: `${counts.zeros} of ${counts.blocks} quanta missed${longest}${again}`,
  }
}

// The page's half of the load processor (load-processor.js has the audio thread's): its prepare
// makes the int32 the audio thread counts its pre_process calls in and hands it out as the
// handler's `prepared` pointer; unprepare frees it. The counters of every prepare, newest last.
const loadCounters = []
defineProcessor(LOAD_PROCESSOR, ({ module }) => ({
  prepare(_prepareInfo, outPrepared) {
    const counter = module._malloc(4)
    if (counter === 0) return anira_status.ANIRA_ERROR_OUT_OF_MEMORY
    heap(module).HEAP32[counter >>> 2] = 0
    heap(module).HEAPU32[outPrepared >>> 2] = counter
    loadCounters.push(counter)
    return anira_status.ANIRA_OK
  },
  unprepare(prepared) {
    module._free(prepared)
  },
}))

// Counts the all-zero quanta of its input between two frame marks (set by a message, in
// frames from the tap's start), and the longest run of back-to-back quanta with a quantum
// between the marks: calls less than the message's mergeMs apart (the scope's millisecond
// clock) are one run. Answers a message without marks with the counts.
const TAP = `registerProcessor('anira-test-tap', class extends AudioWorkletProcessor {
  constructor() {
    super()
    this.from = Infinity
    this.to = Infinity
    this.mergeMs = 0
    this.frame = 0
    this.blocks = 0
    this.zeros = 0
    this.last = 0
    this.run = 0
    this.longestRun = 0
    this.port.onmessage = (event) => {
      if (event.data) {
        this.from = this.frame + event.data.afterFrames
        this.to = this.from + event.data.forFrames
        this.mergeMs = event.data.mergeMs
        this.blocks = 0
        this.zeros = 0
        this.longestRun = 0
      } else {
        this.port.postMessage({
          blocks: this.blocks,
          zeros: this.zeros,
          longestRun: this.longestRun,
        })
      }
    }
  }
  process(inputs) {
    const channel = inputs[0] && inputs[0][0]
    const frames = channel ? channel.length : 128
    const now = Date.now()
    if (this.last === 0 || now - this.last >= this.mergeMs) this.run = 0
    this.last = now
    this.run += frames
    if (this.frame >= this.from && this.frame < this.to) {
      this.blocks++
      if (!channel || channel.every((x) => x === 0)) this.zeros++
      this.longestRun = Math.max(this.longestRun, this.run)
    }
    this.frame += frames
    return true
  }
})
// Load on the audio thread, as a model's JavaScript processor puts there: every call spins for a
// moment, and every 16th call for longer (once per callback where a callback is 16 quanta, as a
// processor's pre_process that unfolds an inference's input stalls; every fourth callback on the
// browser test's four quanta). A message stops it.
registerProcessor('anira-test-load', class extends AudioWorkletProcessor {
  constructor(options) {
    super()
    this.spinMs = options.processorOptions.spinMs
    this.stallMs = options.processorOptions.stallMs
    this.calls = 0
    this.stopped = false
    this.port.onmessage = () => (this.stopped = true)
  }
  process() {
    if (this.stopped) return false
    this.calls++
    const end = Date.now() + (this.calls % 16 === 0 ? this.stallMs : this.spinMs)
    let x = 0
    while (Date.now() < end) x += Math.sqrt(x + 1)
    return true
  }
})`

// A stream through the gain config at `geometry`: the handler, its node, a tone and the tap; with
// `load`, the pipeline carries load-processor.js's processor, which spins on the audio thread once
// per inference, and `calls` reads how often it ran. With `stallMs`, the main thread spins that
// long behind the construction of every AudioWorkletNode while createAudioNode runs (the module's
// glue constructs the node through the global name), so the audio thread renders the node's
// first quanta before the library's call that made it has returned. `count` has the tap count
// the quanta of `measureS` seconds, from `settleS` seconds after the call on, and the silent ones
// among them.
const stream = async (anira, audio, geometry, { load = false, stallMs = 0 } = {}) => {
  const context = Context.create(anira, { realtimeThreads: 1 })
  const model = await ModelConfig.fromUrl(
    anira,
    new URL(`${MODELS}gain.model.json`, import.meta.url)
  )
  const contract = (
    await ContractHandle.fromUrl(
      anira,
      new URL(`${MODELS}gain.contract.json`, import.meta.url)
    )
  )
    .hardHostBlocks(geometry.quantum, geometry.burst, audio.sampleRate)
    // Pinned: the explicit budget without a warm-up (the page prepares before its Workers run).
    .hardBudget(anira_budget_kind.ANIRA_BUDGET_EXPLICIT, 5)
    .hardWarmup(anira_warmup_mode.ANIRA_WARMUP_NONE)
  anira.abi.anira_contract_hard_set_on_miss(
    contract.native(),
    anira_miss_policy.ANIRA_MISS_ZEROS
  )
  const pipeline = Pipeline.create(anira).addInference(model)
  if (load) {
    pipeline.addProcessor(LOAD_PROCESSOR, {
      phases:
        ANIRA_EM_PROCESSOR_HOOK_PRE |
        ANIRA_EM_PROCESSOR_HOOK_PREPARE |
        ANIRA_EM_PROCESSOR_HOOK_UNPREPARE,
    })
  }
  const handler = InferenceHandler.create(context, pipeline)
  handler.prepare(contract)
  // The counter this prepare's processor counts in (the node never prepares the handler again).
  const counter = load ? loadCounters[loadCounters.length - 1] : 0
  const calls = () => Atomics.load(heap(anira.module).HEAP32, counter >>> 2)
  pipeline.destroy()
  await context.ready()

  const NativeNode = globalThis.AudioWorkletNode
  if (stallMs > 0) {
    globalThis.AudioWorkletNode = class extends NativeNode {
      constructor(...args) {
        super(...args)
        const end = performance.now() + stallMs
        while (performance.now() < end) {
          // spin: the audio thread renders meanwhile
        }
      }
    }
  }
  let audioNode
  try {
    audioNode = await handler.createAudioNode(audio, {
      params: [1],
      workletModules: load ? [new URL('./load-processor.js', import.meta.url)] : [],
    })
  } finally {
    globalThis.AudioWorkletNode = NativeNode
  }
  audioNode.params.get(1).value = 1
  const tap = new AudioWorkletNode(audio, 'anira-test-tap')
  const tone = new OscillatorNode(audio, { frequency: 440 })
  const level = new GainNode(audio, { gain: 0.25 })
  tone.connect(level).connect(audioNode.node).connect(tap).connect(audio.destination)
  tone.start()
  const count = async (settleS = SETTLE_S, measureS = MEASURE_S) => {
    tap.port.postMessage({
      afterFrames: settleS * audio.sampleRate,
      forFrames: measureS * audio.sampleRate,
      // Half a device callback's period: calls closer than that are one run.
      mergeMs: (audio.baseLatency * 1000) / 2,
    })
    await delay((settleS + measureS + 0.25) * 1000)
    return new Promise((resolve) => {
      tap.port.onmessage = (event) => resolve(event.data)
      tap.port.postMessage(null)
    })
  }
  const stop = () => {
    tone.stop()
    tone.disconnect()
    audioNode.node.disconnect()
    tap.disconnect()
    audioNode.destroy()
    handler.destroy()
    contract.destroy()
    model.destroy()
    context.destroy()
  }
  return { handler, audioNode, contract, calls, count, stop }
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })

  const audio = new AudioContext({ sampleRate: 48000 })
  await audio.resume()
  check(audio.state === 'running', `the live context runs (${audio.state})`)
  await audio.audioWorklet.addModule(
    URL.createObjectURL(new Blob([TAP], { type: 'text/javascript' }))
  )

  const anira = await Anira.create()
  anira.setLogSink(() => {}) // the misses of the one-quantum run warn; not shown
  const stopLogPump = anira.startLogPump()

  // The geometry, measured. The oracle is Chromium's baseLatency, its callback buffer, in whole
  // quanta: read here in the test only, the library never reads it.
  const quantum = audio.renderQuantumSize > 0 ? audio.renderQuantumSize : 128
  const device = burstOf(audio, quantum)
  const started = performance.now()
  const idle = await untilDevice(device, () => measureRenderGeometry(audio))
  const tookMs = (performance.now() - started).toFixed(0)
  const geometry = idle.geometry
  check(
    geometry.quantum === quantum && idle.exact,
    `measureRenderGeometry, idle: quantum ${geometry.quantum} (renderQuantumSize ` +
      `${audio.renderQuantumSize ?? 'absent'}), burst ${idle.bursts.join(', ')}, the device's ` +
      `${device} (baseLatency ${audio.baseLatency}), in ${tookMs} ms`
  )

  // At the measured geometry: no quantum misses once the stream runs.
  const sized = await stream(anira, audio, geometry)
  const counts = await countOnTime(sized, geometry.burst)
  check(
    counts.blocks > 0 && counts.zeros === 0,
    `at quantum ${geometry.quantum}, burst ${geometry.burst}: ${counts.missed} ` +
      `(latency ${sized.handler.getLatency()})`
  )

  // A node whose first quanta the audio thread rendered while the call that made it had not
  // returned yet (stallMs): it streams. A node whose first quantum found it not yet open would
  // have told the browser to drop its processor, and every quantum after would be silent.
  const early = await stream(anira, audio, geometry, { stallMs: 100 })
  const earlyCounts = await early.count()
  check(
    earlyCounts.blocks > 0 && earlyCounts.zeros < earlyCounts.blocks,
    `a node rendered 100 ms before the call that made it returned streams: ` +
      `${earlyCounts.zeros} of ${earlyCounts.blocks} quanta silent (a dropped node: all)`
  )
  early.stop()

  // The probe beside load that is not anira's (nothing to hold): a load processor spins in
  // every call and stalls once per 16. The runs then show late calls inside them, which split
  // at a fixed gap gave a burst of 15 quanta of 16; the probe must not report less than the
  // device's burst.
  for (const [spinMs, stallMs] of [
    [0.3, 4],
    [0.8, 8],
  ]) {
    const load = new AudioWorkletNode(audio, 'anira-test-load', {
      numberOfInputs: 0,
      processorOptions: { spinMs, stallMs },
    })
    const muted = new GainNode(audio, { gain: 0 })
    load.connect(muted).connect(audio.destination)
    await delay(200)
    const bursts = []
    for (let k = 0; k < 3; k++) bursts.push((await measureRenderGeometry(audio)).burst)
    load.port.postMessage('stop')
    load.disconnect()
    muted.disconnect()
    check(
      bursts.every((b) => b >= device),
      `loaded (${spinMs} ms per call, ${stallMs} ms every 16th, a node streaming): the probe ` +
        `measures ${bursts.join(', ')} frames, never below the device's ${device}`
    )
  }

  // The load in an anira node, held: a node whose JavaScript processor spins 8 ms per inference
  // (one every 512 frames: about one per callback of the browser test's 481 frames, four per
  // callback of 2048) streams beside the first. Unheld the probe sees that load (its figure is
  // logged), and the processor runs all the while.
  const loaded = await stream(anira, audio, geometry, { load: true })
  await delay(300)
  let ranBefore = loaded.calls()
  const unheld = (await measureRenderGeometry(audio)).burst
  const ranUnheld = loaded.calls() - ranBefore
  // Held by the page, the node is silent and leaves its handler alone. The tap starts counting
  // behind the hold, so every quantum it counts is silent; the processor runs once more at most,
  // for the quantum that was in flight when the hold began.
  loaded.audioNode.hold(true)
  ranBefore = loaded.calls()
  const quiet = await loaded.count(0, HELD_S)
  const ranHeld = loaded.calls() - ranBefore
  loaded.audioNode.hold(false)
  check(
    quiet.blocks > 0 && quiet.zeros === quiet.blocks && ranHeld <= 1 && ranUnheld > 2,
    `a node with a processor spinning 8 ms per inference, held: ${quiet.zeros} of ` +
      `${quiet.blocks} quanta silent, the processor ran ${ranHeld} time(s) meanwhile ` +
      `(${ranUnheld} times during the unheld measurement before)`
  )
  // Held by the probe: measureRenderGeometry holds both nodes for the whole measurement and
  // releases them behind it. The probe is handed the loaded node behind an object that reads the
  // processor's calls right behind the probe's hold and right before its release: once more at
  // most between the two, as above. A probe that does not hold the node, or holds and never
  // releases it, leaves no such count ("no hold and release"). And the probe measures the
  // device's burst.
  const ranMeasuring = []
  const heldProbe = await untilDevice(device, async () => {
    let before = null
    let ran = null
    const loadedAsHeld = {
      hold(on) {
        if (on) {
          loaded.audioNode.hold(true)
          before = loaded.calls()
        } else {
          if (before !== null) ran = loaded.calls() - before
          loaded.audioNode.hold(false)
        }
      },
    }
    const measured = await measureRenderGeometry(audio, {
      hold: [sized.audioNode, loadedAsHeld],
    })
    ranMeasuring.push(ran)
    return measured
  })
  check(
    heldProbe.exact && ranMeasuring.every((ran) => ran !== null && ran <= 1),
    `both nodes held by the probe: it measures ${heldProbe.bursts.join(', ')} frames, the ` +
      `device's ${device}; the processor's calls from the probe's hold to its release: ` +
      `${ranMeasuring.map((ran) => ran ?? 'no hold and release').join(', ')} ` +
      `(unheld: ${unheld} frames)`
  )
  // Released, the loaded node streams again: the tap hears the tone, and the processor runs.
  ranBefore = loaded.calls()
  const resumed = await loaded.count()
  const ranResumed = loaded.calls() - ranBefore
  check(
    resumed.blocks > 0 && resumed.zeros < resumed.blocks && ranResumed > 2,
    `the held nodes stream again after the probe (${resumed.blocks} quanta counted, ` +
      `${resumed.zeros} silent under the processor's load, which ran ${ranResumed} times)`
  )
  loaded.stop()
  sized.stop()

  // A node at host_block_max = one quantum, re-prepared mid-stream at a host_block_max past its latency.
  // It misses only where the burst exceeds its latency (a device buffer of 2048 frames against
  // the latency of 128/128; not the browser test's burst of 512, where the demo is skipped).
  const small = await stream(anira, audio, { quantum, burst: quantum })
  const before = await small.count()
  const latencyBefore = small.handler.getLatency()
  if (geometry.burst > latencyBefore) {
    check(
      before.zeros > 0,
      `at host_block_max ${quantum}: ${before.zeros} of ${before.blocks} quanta missed (burst ` +
        `${geometry.burst} > latency ${latencyBefore})`
    )
  } else {
    check(
      true,
      `at host_block_max ${quantum}: the miss demo skipped, the burst ${geometry.burst} is within ` +
        `the latency ${latencyBefore} (${before.zeros} of ${before.blocks} quanta missed)`
    )
  }
  let refused = null
  try {
    small.handler.prepare(small.contract)
  } catch (error) {
    refused = error
  }
  check(
    refused instanceof AniraError &&
      refused.status === anira_status.ANIRA_ERROR_INVALID_STATE,
    `a plain handler.prepare is refused while the node streams (${refused?.message})`
  )
  // Four bursts, doubled until past the latency before: the latency covers host_block_max, so it
  // changes.
  let hostBlockMax = 4 * geometry.burst
  while (hostBlockMax <= latencyBefore) hostBlockMax *= 2
  small.contract.hardHostBlocks(geometry.quantum, hostBlockMax, audio.sampleRate)
  const held = performance.now()
  small.audioNode.prepare(small.contract)
  const heldMs = performance.now() - held
  const after = await small.count()
  const latencyAfter = small.handler.getLatency()
  check(
    after.blocks > 0 && after.zeros === 0,
    `re-prepared mid-stream through the node to host_block_max ${hostBlockMax}: ${after.zeros} of ` +
      `${after.blocks} quanta missed after`
  )
  check(
    latencyAfter > latencyBefore,
    `the latency read back changed: ${latencyBefore} -> ${latencyAfter} samples (the node ` +
      `held off ${heldMs.toFixed(1)} ms, ~${Math.ceil((heldMs / 1000) * audio.sampleRate)} ` +
      `frames of silence)`
  )
  small.stop()

  // Contexts of another render size, where the browser takes renderSizeHint: 256 and 480 frames
  // (480 is no power of two: the browser test's callback of 481 frames renders one of them, and
  // two back to back once every 480 callbacks: a burst of 960 no window of the probe shows, which
  // it takes from the frames per callback; a callback of 2048 renders 4 or 5), 2047 (larger than
  // the browser test's callback: a quantum every four or five callbacks, a burst of 2047; one
  // frame short of a callback of 2048 it is the 480 case again, a burst of 4094), and
  // "hardware", the size the browser deems best (Chromium: 128; renderQuantumSize is 0 until the
  // context runs).
  for (const hint of [256, 480, 2047, 'hardware']) {
    const sizedContext = new AudioContext({ sampleRate: 48000, renderSizeHint: hint })
    if (sizedContext.renderQuantumSize === undefined) {
      check(true, `renderSizeHint ${hint}: not supported by this browser, skipped`)
      await sizedContext.close()
      continue
    }
    await sizedContext.resume()
    await sizedContext.audioWorklet.addModule(
      URL.createObjectURL(new Blob([TAP], { type: 'text/javascript' }))
    )
    const size = sizedContext.renderQuantumSize
    const expected = burstOf(sizedContext, size)
    const sizedProbe = await untilDevice(expected, () =>
      measureRenderGeometry(sizedContext)
    )
    const g = sizedProbe.geometry
    check(
      g.quantum === size && (hint === 'hardware' || size === hint) && sizedProbe.exact,
      `renderSizeHint ${hint}: quantum ${g.quantum} (renderQuantumSize ${size}), burst ` +
        `${sizedProbe.bursts.join(', ')}, the device's ${expected}`
    )
    const run = await stream(anira, sizedContext, g)
    const c = await countOnTime(run, g.burst)
    check(
      c.blocks > 0 && c.zeros === 0,
      `renderSizeHint ${hint}: a node at quantum ${size}, burst ${g.burst}: ${c.missed}`
    )
    run.stop()
    await sizedContext.close()
  }

  stopLogPump()
  await audio.close()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
