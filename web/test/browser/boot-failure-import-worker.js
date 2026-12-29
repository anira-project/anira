// A worker module of boot-failure.html that throws while it is evaluated: its import fails in
// every Worker, and no engine of it is defined.
import { defineEngine } from '../../dist/scope.js'

defineEngine('org.anira-test.never-defined', () => ({
  load: () => ({ process: () => {} }),
}))
throw new Error('this worker module throws at its import (test)')
