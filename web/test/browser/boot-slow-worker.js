// A worker module of boot-failure.html: a copy engine whose init takes 11 s, longer than the
// 10 s ready() used to give up after, as the init of an engine that downloads a large model on
// a slow connection does.
import { anira_status, defineEngine, engineTensors } from '../../dist/scope.js'

const SLOW_INIT_MS = 11000

defineEngine('org.anira-test.slow-init', (env) => ({
  async init() {
    await new Promise((resolve) => setTimeout(resolve, SLOW_INIT_MS))
  },
  load: () => ({
    process(ctx) {
      const { inputs, outputs } = engineTensors(env, ctx)
      if (!inputs[0]?.f32 || !outputs[0]?.f32)
        return anira_status.ANIRA_ERROR_NOT_SUPPORTED
      outputs[0].f32.set(inputs[0].f32)
      return anira_status.ANIRA_OK
    },
  }),
}))
