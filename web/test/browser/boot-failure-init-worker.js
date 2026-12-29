// A worker module of boot-failure.html: an engine whose init fails, as one whose model download
// gave up does. Each Worker's boot fails, and the Worker records it before it enters its loop.
//
// Then a marker on the Worker's console, written after the bootstrap handled the failure and
// before the Worker enters its loop: the page reads the console once every Worker wrote it, and
// a Worker's messages reach the test in the order it wrote them. The bootstrap awaits the boot as
// Promise.resolve(registry.boot(Module)).catch(failed); handed a thenable, it attaches failed to a
// promise of its own, which the thenable rejects here. That queues failed first, the marker's
// microtask right after it, and the Worker's entry into its loop only once failed returned.
import { defineEngine, scopeRegistry } from '../../dist/scope.js'

defineEngine('org.anira-test.failing-init', () => ({
  async init() {
    await new Promise((resolve) => setTimeout(resolve, 20))
    throw new TypeError('the model download was cut short (test)')
  },
  load: () => ({ process: () => {} }),
}))

const registry = scopeRegistry()
const boot = registry.boot.bind(registry)
registry.boot = (module) => ({
  then: (resolve, reject) =>
    boot(module).then(resolve, (error) => {
      reject(error)
      queueMicrotask(() => console.info('anira-test: the failed boot was handled'))
    }),
})
