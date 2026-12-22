// A worker module of boot-failure.html: an engine whose init fails, as one whose model download
// gave up does. Each Worker's boot fails, and the Worker records it before it enters its loop.
import { defineEngine } from '../../dist/scope.js'

defineEngine('org.anira-test.failing-init', () => ({
  async init() {
    await new Promise((resolve) => setTimeout(resolve, 20))
    throw new TypeError('the model download was cut short (test)')
  },
  load: () => ({ process: () => {} }),
}))
