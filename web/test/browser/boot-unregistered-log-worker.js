// A worker module of boot-failure.html: an engine whose init logs one Warning record through
// anira_log while the scope's registry is out of the way, so that the log hook finds no registry
// in the scope, as in a Worker whose module defined nothing or that has no module (anira's own
// code logs nothing there that is not a real-time record, which the main thread drains). Then a
// marker: a Worker's console messages reach the test in the order it wrote them, so the marker
// comes after whatever the log call wrote.
import { anira_log_level, defineEngine } from '../../dist/scope.js'

const REGISTRY = Symbol.for('anira.registry')

defineEngine('org.anira-test.unregistered-log', (env) => ({
  init() {
    const registry = globalThis[REGISTRY]
    delete globalThis[REGISTRY]
    try {
      env.abi.anira_log(
        anira_log_level.ANIRA_LOG_WARNING,
        'anira.test',
        'a record of a scope without a registry (test)'
      )
    } finally {
      globalThis[REGISTRY] = registry
    }
    console.info('anira-test: logged without a registry')
  },
  load: () => ({ process: () => {} }),
}))
