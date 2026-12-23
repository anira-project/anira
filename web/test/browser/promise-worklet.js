// The worklet module of promise.html: a JavaScript processor whose preProcess is an `async`
// method around anira's default body. It pops the hop and never awaits, so it returns a
// Promise, which anira cannot wait for: its every preProcess fails.
import { defineProcessor } from '../../dist/scope.js'

defineProcessor('org.anira-test.async-pre', ({ module }) => ({
  async preProcess(ctx) {
    return module._anira_processor_default_pre_process(ctx)
  },
}))
