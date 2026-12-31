// What async.html and its Workers (async-worker.js) share: the layout of the engine's model entry,
// the kinds of model it runs, and the words of the page's block in the module's memory, which the
// engine counts in and whose gate holds a job's inferences.

/** A job's model: its inferences wait while the block's gate is shut. */
export const KIND_JOB = 0
/** A Hard stream's model: its inferences never wait. */
export const KIND_STREAM = 1

// The model entry's bytes (little-endian): the weight (float32), the milliseconds an inference
// sleeps first (float32, 0 for none), the address of the page's block in the module's memory
// (uint32, 0 for none) and the model's kind (uint32).
export const ENTRY = { WEIGHT: 0, SLEEP_MS: 4, BLOCK: 8, KIND: 12, BYTES: 16 }

/** The model entry's bytes for the engine (async-worker.js). */
export const entryBytes = ({ weight, sleepMs = 0, block = 0, kind = KIND_JOB }) => {
  const bytes = new ArrayBuffer(ENTRY.BYTES)
  const view = new DataView(bytes)
  view.setFloat32(ENTRY.WEIGHT, weight, true)
  view.setFloat32(ENTRY.SLEEP_MS, sleepMs, true)
  view.setUint32(ENTRY.BLOCK, block, true)
  view.setUint32(ENTRY.KIND, kind, true)
  return new Uint8Array(bytes)
}

// The block's words (int32): the gate (shut while 0), the jobs' inferences waiting at it now, the
// stream's inferences, the jobs' inferences done, the jobs' inferences done at the stream's first
// inference and at its latest one, the Workers that ran an inference of the block, and from
// WORKER_KINDS each such Worker's kinds (bit 1 << kind), in the order they first ran one.
export const BLOCK = {
  GATE: 0,
  AT_GATE: 1,
  STREAM_CALLS: 2,
  JOB_CALLS: 3,
  JOBS_AT_FIRST_STREAM_CALL: 4,
  JOBS_AT_LAST_STREAM_CALL: 5,
  WORKERS: 6,
  WORKER_KINDS: 8,
  WORDS: 16,
}
