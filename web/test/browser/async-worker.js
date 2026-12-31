// The worker module of async.html: every inference Worker of the page's contexts imports it before
// its loop. One JavaScript engine, y = weight * x over the whole output (a Streamed window and a
// Buffer frame alike), whose model entry's bytes (async-block.js's ENTRY) say what else an
// inference does, so that the page sees what its Workers run and holds a job where it needs to:
// it sleeps first for the entry's milliseconds (Atomics.wait, which a Worker may call); and with
// the address of a block of the page's, it counts in the block what kind of model's inference
// ran on which Worker (async-block.js's BLOCK), and a job's inference waits while the block's
// gate is shut.
import { anira_status, defineEngine, engineTensors, heap } from '../../dist/scope.js'
import { BLOCK, ENTRY, KIND_JOB, KIND_STREAM } from './async-block.js'

// A job's inference held longer than this fails instead of hanging the page.
const GATE_TIMEOUT_MS = 30000
const sleeper = new Int32Array(new SharedArrayBuffer(4))

defineEngine('org.anira-test.async-scale', (env) => {
  // This Worker's place among the Workers of each block it ran an inference of.
  const places = new Map()
  return {
    load(info) {
      const bytes = info.modelBytes
      if (bytes === null || bytes.length < ENTRY.BYTES)
        throw new Error(
          `the async-scale engine: an entry without its ${ENTRY.BYTES} bytes`
        )
      const view = new DataView(bytes.buffer, bytes.byteOffset, ENTRY.BYTES)
      const weight = view.getFloat32(ENTRY.WEIGHT, true)
      const sleepMs = view.getFloat32(ENTRY.SLEEP_MS, true)
      const block = view.getUint32(ENTRY.BLOCK, true) >>> 2
      const kind = view.getUint32(ENTRY.KIND, true)
      const word = (index) => block + index
      // Counts the inference on this Worker's place: its first of the block claims one.
      const mark = (words) => {
        if (!places.has(block))
          places.set(block, Atomics.add(words, word(BLOCK.WORKERS), 1))
        Atomics.or(words, word(BLOCK.WORKER_KINDS + places.get(block)), 1 << kind)
      }
      const waitAtGate = (words) => {
        if (Atomics.load(words, word(BLOCK.GATE)) !== 0) return true
        Atomics.add(words, word(BLOCK.AT_GATE), 1)
        const deadline = Date.now() + GATE_TIMEOUT_MS
        while (Atomics.load(words, word(BLOCK.GATE)) === 0 && Date.now() < deadline) {
          Atomics.wait(words, word(BLOCK.GATE), 0, 50)
        }
        Atomics.sub(words, word(BLOCK.AT_GATE), 1)
        return Atomics.load(words, word(BLOCK.GATE)) !== 0
      }
      return {
        process(ctx) {
          if (block !== 0) {
            const words = heap(env.module).HEAP32
            mark(words)
            if (kind === KIND_STREAM) {
              const calls = Atomics.add(words, word(BLOCK.STREAM_CALLS), 1) + 1
              const jobs = Atomics.load(words, word(BLOCK.JOB_CALLS))
              if (calls === 1)
                Atomics.store(words, word(BLOCK.JOBS_AT_FIRST_STREAM_CALL), jobs)
              Atomics.store(words, word(BLOCK.JOBS_AT_LAST_STREAM_CALL), jobs)
            } else if (!waitAtGate(words)) {
              return anira_status.ANIRA_ERROR_INVALID_STATE
            }
          }
          if (sleepMs > 0) Atomics.wait(sleeper, 0, 0, sleepMs)
          const { inputs, outputs } = engineTensors(env, ctx)
          const input = inputs[0]?.f32
          const output = outputs[0]?.f32
          if (!input || !output) return anira_status.ANIRA_ERROR_NOT_SUPPORTED
          for (let i = 0; i < output.length; i++) output[i] = weight * input[i]
          // Counted once the output is written: a count the page reads is an inference done.
          if (block !== 0 && kind === KIND_JOB) {
            Atomics.add(heap(env.module).HEAP32, word(BLOCK.JOB_CALLS), 1)
          }
          return anira_status.ANIRA_OK
        },
      }
    },
  }
})
