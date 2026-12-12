// The worker module of warmup.html: every inference Worker of the page's contexts imports it
// before its loop. Two JavaScript engines on the Worker's registry: a copy, and a slow copy that
// first sleeps 1.5 hop periods of 128 samples at 48 kHz (Atomics.wait, which a Worker may call),
// so its real-time factor is 1.5 or more by construction. And a JavaScript processor whose
// beforeInference, the phase that runs on the Worker inside the inference, sleeps 3 ms: a hook
// whose time the two clock readings anira takes around it see from below.
import {
  anira_status,
  defineEngine,
  defineProcessor,
  engineTensors,
} from '../../dist/scope.js'

const HOP_PERIOD_MS = (1000 * 128) / 48000
const HOOK_SLEEP_MS = 3
const sleeper = new Int32Array(new SharedArrayBuffer(4))

const copy = (env, ctx) => {
  const { inputs, outputs } = engineTensors(env, ctx)
  if (!inputs[0]?.f32 || !outputs[0]?.f32) return anira_status.ANIRA_ERROR_NOT_SUPPORTED
  outputs[0].f32.set(inputs[0].f32)
  return anira_status.ANIRA_OK
}

defineEngine('org.anira-test.warmup-copy', (env) => ({
  load: () => ({
    process: (ctx) => copy(env, ctx),
  }),
}))

defineEngine('org.anira-test.warmup-slow', (env) => ({
  load: () => ({
    process(ctx) {
      Atomics.wait(sleeper, 0, 0, 1.5 * HOP_PERIOD_MS)
      return copy(env, ctx)
    },
  }),
}))

defineProcessor('org.anira-test.warmup-hook', () => ({
  beforeInference() {
    Atomics.wait(sleeper, 0, 0, HOOK_SLEEP_MS)
    return anira_status.ANIRA_OK
  },
}))
