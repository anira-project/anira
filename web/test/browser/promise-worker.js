// The worker module of promise.html: every inference Worker of the context's pool imports it
// before its loop. Two JavaScript engines, each writing 2 * its input into its output. The
// first has an asynchronous init, which the Worker's boot awaits before the loop, and a
// synchronous process that runs only once the init resolved. The second has an `async` process
// that writes its output and never awaits: it returns a Promise, which anira cannot wait for,
// so its every inference fails.
import { anira_status, defineEngine, engineTensors } from '../../dist/scope.js'

const twice = (env, ctx) => {
  const { inputs, outputs } = engineTensors(env, ctx)
  const [input] = inputs
  const [output] = outputs
  if (!input?.f32 || !output?.f32) return anira_status.ANIRA_ERROR_NOT_SUPPORTED
  for (let i = 0; i < output.elements; i++) output.f32[i] = 2 * input.f32[i]
  return anira_status.ANIRA_OK
}

defineEngine('org.anira-test.async-init', (env) => {
  let ready = false
  return {
    async init() {
      await new Promise((resolve) => setTimeout(resolve, 20))
      ready = true
    },
    load: () => ({
      process: (ctx) =>
        ready ? twice(env, ctx) : anira_status.ANIRA_ERROR_INVALID_STATE,
    }),
  }
})

defineEngine('org.anira-test.async-process', (env) => ({
  load: () => ({
    async process(ctx) {
      return twice(env, ctx)
    },
  }),
}))
