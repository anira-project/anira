// A worker module of boot-failure.html: an engine whose init fails after a wait, with a text of
// its own per Worker. The page passes in the module URL's query the byte address of a counter in
// the module's shared memory (counter; none: every Worker is number 0), a step in milliseconds
// (step), a number of ASCII characters (pad) and of three-byte characters (long) to append. Each
// Worker takes the next number n from the counter, waits (n + 1) × step ms and throws
// "Worker n failed its init (test)" followed by the padding.
import { defineEngine } from '../../dist/scope.js'

const query = new URL(import.meta.url).searchParams
const counter = Number(query.get('counter') ?? 0)
const step = Number(query.get('step') ?? 0)
const pad = Number(query.get('pad') ?? 0)
const long = Number(query.get('long') ?? 0)

defineEngine('org.anira-test.timed-failure', (env) => ({
  async init() {
    const n =
      counter === 0
        ? 0
        : Atomics.add(new Int32Array(env.module.wasmMemory.buffer), counter >> 2, 1)
    await new Promise((resolve) => setTimeout(resolve, (n + 1) * step))
    throw new Error(
      `Worker ${n} failed its init (test)${'x'.repeat(pad)}${'€'.repeat(long)}`
    )
  },
  load: () => ({ process: () => {} }),
}))
