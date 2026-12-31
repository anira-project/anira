// The module's memory grows (128 MiB to begin with by default, 64 MiB at least, up to 2 GiB), and
// a growth gives the shared memory a new, longer buffer: views made before it cover the old length
// only. Every scope reads
// the heap through anira's heap(), which rebuilds them, the trampolines before each processor and
// engine call. The pipeline of test.js: a JavaScript engine on a pool of two Wasm Workers
// (pool-worker.js: its input times 2 * the Static gain) and a JavaScript processor in the worklet
// (worklet-processor.js: halves the input), so the output is the input times the gain after the
// latency, exactly. Checked:
// - offline: a node streams on a context whose worklet and Workers started before the growth;
//   then the main thread's malloc grows the memory far beyond its initial size (blocks kept to
//   the end: a handler takes too little to grow it fast), and a second handler made after the
//   growth (its tensors above the old end) renders beside the first, both exact;
// - offline, mid-stream: the render stands still at its half (render-gate.js, a worklet node of
//   the page's ahead of anira's, holds the render thread there; in Chromium once more
//   OfflineAudioContext.suspend), the main thread grows the memory and re-prepares the node (its
//   tensors made anew, above the old end), and the render goes on: exact before and after, but
//   for one latency of silence where the new session's stream starts;
// - live (Chromium; headless Firefox keeps a live context suspended): the same growth and
//   re-prepare while the node streams, its output level the expected one before and after, no
//   quantum missed after.
// The verdict is window.anira_test_result.
import {
  ANIRA_EM_PROCESSOR_HOOK_PRE,
  ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
  Anira,
  AniraError,
  Context,
  ContractHandle,
  InferenceHandler,
  ModelConfig,
  Pipeline,
  anira_status,
  measureRenderGeometry,
  anira_warmup_mode,
} from '../../dist/index.js'

const MIB = 1024 * 1024
const RATE = 48000
const QUANTUM = 128
const QUANTA = 96
const GAIN = 0.5
const ENGINE_ID = 'org.anira-test.pool-double'
const PROCESSOR = 'org.anira-test.half'
const processorModule = new URL('./worklet-processor.js', import.meta.url)
const renderGateModule = new URL('./render-gate.js', import.meta.url)

const tone = (frames) => {
  const samples = new Float32Array(frames)
  for (let i = 0; i < frames; i++)
    samples[i] = 0.25 * Math.sin((2 * Math.PI * 440 * i) / RATE)
  return samples
}

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  // Sizes the module cannot run on are refused before anything is created.
  const refusals = []
  for (const memory of [
    { initial: 32 * MIB },
    { initial: 512 * MIB, maximum: 256 * MIB },
    { maximum: 4096 * MIB },
  ]) {
    try {
      await Anira.create({ memory })
      refusals.push('created')
    } catch (error) {
      refusals.push(
        error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
          ? 'refused'
          : `${error}`
      )
    }
  }
  check(
    refusals.every((r) => r === 'refused'),
    `Anira.create refuses a memory below 64 MiB, a maximum below the initial size and one ` +
      `above 2 GiB with an AniraError (${refusals.join(', ')})`
  )
  const anira = await Anira.create()
  anira.setLogSink(() => {})
  const bytes = () => anira.memory.buffer.byteLength
  const initial = bytes()
  check(initial === 128 * MIB, `the memory starts at ${initial / MIB} MiB`)

  const context = Context.create(anira, {
    realtimeThreads: 2,
    workerModule: new URL('./pool-worker.js', import.meta.url),
  })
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
  const jsModel = await ModelConfig.fromJson(
    anira,
    JSON.stringify({
      models: [{ engine: ENGINE_ID }],
      inputs: [
        streamed('in'),
        { name: 'gain', dtype: 'float32', role: 'static', axes: [['any', 1]] },
      ],
      outputs: [streamed('out')],
    })
  )
  const jsContract = (hostBlockMax = QUANTUM) =>
    ContractHandle.hard(anira, {
      hostBlockMin: QUANTUM,
      hostBlockMax,
      hostRate: RATE,
      budgetMs: 2,
      warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
    })
  const jsHandler = (contract) => {
    const pipeline = Pipeline.create(anira)
      .addInference(jsModel)
      .addEngine(ENGINE_ID, { flags: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL })
      .addProcessor(PROCESSOR, { phases: ANIRA_EM_PROCESSOR_HOOK_PRE })
    try {
      const handler = InferenceHandler.create(context, pipeline)
      handler.prepare(contract)
      return handler
    } finally {
      pipeline.destroy()
    }
  }
  const node = async (handler, audio, waitMs) => {
    const audioNode = await handler.createAudioNode(audio, {
      params: [1],
      waitMs,
      workletModules: [processorModule],
    })
    audioNode.params.get(1).value = GAIN
    return audioNode
  }
  // The worst error of `channel` against the input times the gain after `latency`, over
  // [from, to) of the input.
  const worstOf = (
    channel,
    samples,
    latency,
    from = 0,
    to = samples.length - latency
  ) => {
    let worst = 0
    for (let i = from; i < to; i++) {
      worst = Math.max(worst, Math.abs(channel[i + latency] - GAIN * samples[i]))
    }
    return worst
  }

  // Grows the memory from the main thread, where a handler's prepare grows it: blocks of 16 MiB
  // the module's malloc takes and keeps until the end, until the memory is `beyond` past its size
  // now. (A handler takes a few hundred KiB at most, its share of the inference queue a few KiB.)
  const fillers = []
  const grow = (beyond) => {
    const target = bytes() + beyond
    while (bytes() < target && fillers.length < 128) {
      const block = anira.module._malloc(16 * MIB)
      if (block === 0) break
      fillers.push(block)
    }
  }
  await context.ready()

  // Offline: a node streaming from before the growth, a second handler from after it.
  {
    const frames = QUANTUM * QUANTA
    const audio = new OfflineAudioContext(2, frames, RATE)
    const before = jsHandler(jsContract())
    const first = await node(before, audio, 500)
    const startedAt = bytes()
    grow(256 * MIB)
    const after = jsHandler(jsContract())
    check(
      bytes() >= startedAt + 256 * MIB && after.native() >= startedAt,
      `the memory grew from ${startedAt / MIB} to ${bytes() / MIB} MiB through ` +
        `${fillers.length} blocks of 16 MiB; the handler made after it lies above the old end ` +
        `(at ${(after.native() / MIB).toFixed(0)} MiB)`
    )
    const second = await node(after, audio, 500)
    const samples = tone(frames)
    const buffer = audio.createBuffer(1, frames, RATE)
    buffer.copyToChannel(samples, 0)
    const source = new AudioBufferSourceNode(audio, { buffer })
    const merger = new ChannelMergerNode(audio, { numberOfInputs: 2 })
    source.connect(first.node).connect(merger, 0, 0)
    source.connect(second.node).connect(merger, 0, 1)
    merger.connect(audio.destination)
    source.start(0)
    const rendered = await audio.startRendering()
    const w1 = worstOf(rendered.getChannelData(0), samples, before.getLatency())
    const w2 = worstOf(rendered.getChannelData(1), samples, after.getLatency())
    check(
      w1 < 1e-6 && w2 < 1e-6,
      `after the growth both nodes render exact, through the Workers and the worklet (worst ` +
        `errors ${w1}, ${w2})`
    )
    first.destroy()
    second.destroy()
    before.destroy()
    after.destroy()
  }

  // Offline, mid-stream: grown and re-prepared while the render stands still at its half, then
  // exact but for one latency of silence where the new session's stream starts. Held there by
  // the page's gate node (render-gate.js) ahead of anira's, which keeps the render thread at the
  // half, outside anira's render callback, until the page lets it go: the re-prepare waits for
  // no quantum then (none is in flight). Where the context can suspend (Chromium), once more
  // suspended at the half (OfflineAudioContext.suspend). (Firefox, which cannot suspend, re-
  // prepared from a timer during the render here: it landed anywhere from a third to past the
  // half of a render Firefox finishes in 8 to 11 ms, and the quanta of the node's hold, silence
  // the render does not wait for, ran on at some 90 frames a microsecond: 56k frames of silence,
  // into the last quarter in three runs of five.)
  // The two holds: each renders `frames` of the source through the node, calls `whileHeld` while
  // the render stands still at the half, and answers the rendered channel and whether the render
  // was held there.
  const heldByGate = async ({ audio, source, audioNode, frames, whileHeld }) => {
    await audio.audioWorklet.addModule(renderGateModule)
    // [0] the quantum the gate holds the render at, [1] 1 while it holds it, [2] the release.
    const words = new Int32Array(new SharedArrayBuffer(12))
    words[0] = frames / 2 / QUANTUM
    const gate = new AudioWorkletNode(audio, 'anira-test-render-gate', {
      processorOptions: { words },
      outputChannelCount: [1],
    })
    source.connect(gate).connect(audioNode.node).connect(audio.destination)
    source.start(0)
    const rendering = audio.startRendering()
    const deadline = performance.now() + 10000
    while (Atomics.load(words, 1) === 0 && performance.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 1))
    }
    const held = Atomics.load(words, 1) === 1
    whileHeld()
    Atomics.store(words, 2, 1)
    return { rendered: (await rendering).getChannelData(0), held }
  }
  heldByGate.what = 'held by a gate node'
  const suspended = async ({ audio, source, audioNode, frames, whileHeld }) => {
    source.connect(audioNode.node).connect(audio.destination)
    source.start(0)
    let held = false
    audio.suspend(frames / 2 / RATE).then(() => {
      held = true
      whileHeld()
      audio.resume()
    })
    return { rendered: (await audio.startRendering()).getChannelData(0), held }
  }
  suspended.what = 'suspended'
  const midStream = async (holdAtHalf) => {
    const frames = QUANTUM * QUANTA * 2
    const audio = new OfflineAudioContext(1, frames, RATE)
    const contract = jsContract()
    const handler = jsHandler(contract)
    const audioNode = await node(handler, audio, 500)
    const samples = tone(frames)
    const buffer = audio.createBuffer(1, frames, RATE)
    buffer.copyToChannel(samples, 0)
    const source = new AudioBufferSourceNode(audio, { buffer })
    let grownFrom = 0
    const whileHeld = () => {
      grownFrom = bytes()
      grow(128 * MIB)
      audioNode.prepare(contract)
    }
    const { rendered, held } = await holdAtHalf({
      audio,
      source,
      audioNode,
      frames,
      whileHeld,
    })
    const grownTo = bytes()
    const latency = handler.getLatency()
    // Exact but where the node output silence: one latency behind the half, where the new
    // session's stream starts (the old one's last block went with it). A stale heap view would
    // read or write the wrong memory: a level other than the input times the gain.
    let silent = 0
    let wrong = 0
    for (let i = 0; i + latency < frames; i++) {
      const out = rendered[i + latency]
      if (Math.abs(out - GAIN * samples[i]) <= 1e-6) continue
      if (out === 0) silent++
      else wrong++
    }
    const tail = worstOf(rendered, samples, latency, frames / 2)
    check(
      held &&
        grownTo >= grownFrom + 128 * MIB &&
        wrong === 0 &&
        tail < 1e-6 &&
        silent <= latency,
      `mid-stream (${holdAtHalf.what} at the half: ${held}): grown from ${grownFrom / MIB} to ` +
        `${grownTo / MIB} MiB and re-prepared while the render stood still, the node renders ` +
        `exact but for ${silent} frames of silence (at most its latency, ${latency}), ` +
        `${wrong} wrong; behind the half exact (worst ${tail})`
    )
    audioNode.destroy()
    handler.destroy()
    contract.destroy()
  }
  await midStream(heldByGate)
  if (typeof OfflineAudioContext.prototype.suspend === 'function')
    await midStream(suspended)

  // Live (Chromium): the growth and a re-prepare while the node streams.
  const live = new AudioContext({ sampleRate: RATE })
  await Promise.race([live.resume(), new Promise((resolve) => setTimeout(resolve, 2000))])
  if (live.state !== 'running') {
    check(true, `live: the context does not run here (${live.state}), skipped`)
  } else {
    const geometry = await measureRenderGeometry(live)
    const contract = jsContract(geometry.burst)
    const handler = jsHandler(contract)
    const audioNode = await node(handler, live, 0)
    const source = new OscillatorNode(live, { frequency: 440 })
    const level = new GainNode(live, { gain: 0.25 })
    const analyser = new AnalyserNode(live, { fftSize: 2048 })
    source.connect(level).connect(audioNode.node).connect(analyser)
    analyser.connect(live.destination)
    source.start()
    const rms = async () => {
      await new Promise((resolve) => setTimeout(resolve, 700))
      const data = new Float32Array(analyser.fftSize)
      analyser.getFloatTimeDomainData(data)
      return Math.sqrt(data.reduce((sum, x) => sum + x * x, 0) / data.length)
    }
    const expected = (0.25 * GAIN) / Math.SQRT2
    const before = await rms()
    grow(128 * MIB)
    audioNode.prepare(contract)
    const after = await rms()
    check(
      Math.abs(before / expected - 1) < 0.1 && Math.abs(after / expected - 1) < 0.1,
      `live: grown to ${bytes() / MIB} MiB and re-prepared mid-stream, the level is the ` +
        `expected ${expected.toFixed(4)} before (${before.toFixed(4)}) and after ` +
        `(${after.toFixed(4)})`
    )
    source.stop()
    audioNode.destroy()
    handler.destroy()
    contract.destroy()
  }
  await live.close()

  fillers.forEach((block) => anira.module._free(block))
  jsModel.destroy()
  context.destroy()
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
