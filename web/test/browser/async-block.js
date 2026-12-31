// What async.html and its Workers (async-worker.js) share: the kinds of the engine's models and
// the words of the page's block in the module's memory, which the engine counts in and whose gate
// holds a job's inferences.

/** A job's model: its inferences wait while the block's gate is shut, and are counted. */
export const KIND_JOB = 0
/** A Hard stream's model: never waits, counted, and opens the gate at a given inference. */
export const KIND_STREAM = 1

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
