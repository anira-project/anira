// The scope registry (src/registry.ts): the keys names cross the C ABI as, the dispatch of the
// trampolines' calls to the processors and engines a scope defined, the boot an inference
// Worker awaits, an engine's loaded models (one object per model and scope, built by the
// engine's load at the scope's first call for the model and destroyed once the model is
// unloaded), and the failure of a call whose method returned a Promise. The module instance is
// a stand-in with the few exports the registry reads.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { AbiModule } from '../src/abi/bindings'
import { anira_log_level, anira_phase, anira_status } from '../src/abi/enums'
import { anira_log_record } from '../src/abi/layout'
import { consoleLogSink } from '../src/log'
import { Registry, keyOf, type Engine, type EngineLoadInfo } from '../src/registry'

const fakeModule = () =>
  ({
    _anira_processor_default_pre_process: () => 41,
    _anira_processor_default_post_process: () => 42,
    UTF8ToString: () => 'org.example.missing',
  }) as unknown as AbiModule

test('keyOf is FNV-1a over the name, unsigned, the same in every scope', () => {
  assert.equal(keyOf(''), 0x811c9dc5)
  assert.equal(keyOf('a'), 0xe40c292c)
  assert.equal(keyOf('org.anira-test.pool-double'), keyOf('org.anira-test.pool-double'))
  assert.notEqual(keyOf('org.example.a'), keyOf('org.example.b'))
  assert.ok(keyOf('org.example.a') >= 0)
})

test('two names with one key are refused; the same name may be defined again', () => {
  // An FNV-1a 32 collision, found by a brute-force search over 'org.example.stage-<n>' (the
  // names are only strings: a collision is what the test needs).
  const first = 'org.example.stage-241438'
  const second = 'org.example.stage-2235000'
  assert.equal(keyOf(first), keyOf(second))
  const registry = new Registry()
  const key = registry.defineProcessor(first, () => ({}))
  assert.throws(
    () => registry.defineProcessor(second, () => ({})),
    (error: Error) => error.message.includes(first) && error.message.includes(second)
  )
  assert.throws(
    () => {
      registry.defineEngine(first, () => ({ load: () => ({ process: () => {} }) }))
      registry.defineEngine(second, () => ({ load: () => ({ process: () => {} }) }))
    },
    (error: Error) => error.message.includes(first) && error.message.includes(second)
  )
  assert.equal(
    registry.defineProcessor(first, () => ({})),
    key
  )
})

test('a processor is built once per scope and runs the phases it has', () => {
  const registry = new Registry()
  const module = fakeModule()
  let built = 0
  const calls: string[] = []
  const key = registry.defineProcessor('org.example.processor', () => {
    built++
    return {
      prepare: () => {
        calls.push('prepare')
      },
      beforeInference: () => anira_status.ANIRA_ERROR_ENGINE,
      release: () => {
        calls.push('release')
      },
    }
  })
  const p = anira_phase
  assert.equal(
    registry.processor(module, key, p.ANIRA_PHASE_PREPARE, 0, 0),
    anira_status.ANIRA_OK
  )
  // No preProcess / postProcess: anira's default bodies.
  assert.equal(registry.processor(module, key, p.ANIRA_PHASE_PRE_PROCESS, 0, 0), 41)
  assert.equal(registry.processor(module, key, p.ANIRA_PHASE_POST_PROCESS, 0, 0), 42)
  assert.equal(
    registry.processor(module, key, p.ANIRA_PHASE_BEFORE_INFERENCE, 0, 0),
    anira_status.ANIRA_ERROR_ENGINE
  )
  assert.equal(
    registry.processor(module, key, p.ANIRA_PHASE_RELEASE, 0, 0),
    anira_status.ANIRA_OK
  )
  assert.deepEqual(calls, ['prepare', 'release'])
  assert.equal(built, 1)
  // After its release the next call builds the processor anew.
  registry.processor(module, key, p.ANIRA_PHASE_PREPARE, 0, 0)
  assert.equal(built, 2)
})

// The module's memory as the engine trampoline's calls see it: anira's record of a loaded
// model (src/platform/emscripten/em_hooks.cpp, EngineModel: the row, the bytes, their size, the
// path, the serial) wherever a test writes one, and the list of the loaded models' serials an
// unload hands over. Inference Workers share it; each has a registry of its own.
const sharedMemory = (bytes = 256) => {
  const memory = new ArrayBuffer(bytes)
  const words = new Uint32Array(memory)
  const module = {
    HEAPU8: new Uint8Array(memory),
    HEAPU32: words,
    HEAPU64: new BigUint64Array(memory),
    UTF8ToString: (ptr: number) => (ptr === PATH ? 'model.onnx' : ''),
  } as unknown as AbiModule
  const p = anira_phase
  return {
    memory,
    module,
    /** Writes a loaded model's record at `at`. */
    record: (
      at: number,
      model: { row?: number; bytes?: number[]; path?: boolean },
      serial: number
    ) => {
      const data = model.bytes ?? []
      new Uint8Array(memory).set(data, at + 24)
      words.set(
        [
          model.row ?? 0,
          data.length > 0 ? at + 24 : 0,
          data.length,
          model.path ? PATH : 0,
          serial,
        ],
        at / 4
      )
      return at
    },
    infer: (registry: Registry, key: number, record: number) =>
      registry.engine(module, key, p.ANIRA_PHASE_INFERENCE, 0, record, 0),
    reset: (registry: Registry, key: number, record: number) =>
      registry.engine(module, key, p.ANIRA_PHASE_RESET, 0, record, 0),
    /** What an inference thread does behind an unload: the serials of the models loaded now. */
    unload: (registry: Registry, stillLoaded: number[]) => {
      words.set(stillLoaded, LIVE / 4)
      return registry.engine(module, 0, p.ANIRA_PHASE_UNLOAD, LIVE, stillLoaded.length, 0)
    },
  }
}
// Where the stand-in keeps a path's text and the list of loaded serials.
const PATH = 200
const LIVE = 208

// An engine that says what it does: every load, every call and every destroy, by the first
// byte of the model the object was loaded from.
const tellingEngine =
  (log: string[], scope = '') =>
  (): Engine => ({
    load(info: EngineLoadInfo): Engine.Loaded {
      const model = info.modelBytes![0]
      log.push(`${scope}load ${model}`)
      return {
        process: () => void log.push(`${scope}process ${model}`),
        reset: () => void log.push(`${scope}reset ${model}`),
        destroy: () => void log.push(`${scope}destroy ${model}`),
      }
    },
  })

test('an engine is built and initialised at the boot, before its first call', async () => {
  const registry = new Registry()
  const { module, record, infer } = sharedMemory()
  let initialised = false
  const key = registry.defineEngine('org.example.engine', () => ({
    async init() {
      await new Promise((resolve) => setTimeout(resolve, 5))
      initialised = true
    },
    load: () => ({
      process: () =>
        initialised ? anira_status.ANIRA_OK : anira_status.ANIRA_ERROR_ENGINE,
    }),
  }))
  await registry.boot(module)
  assert.equal(infer(registry, key, record(16, {}, 1)), anira_status.ANIRA_OK)
})

// A failed init fails the Worker's boot (em_worker.cpp records the boot's error, which
// Context.ready() and a prepare report), naming the engine; the other engines' inits still run to
// their end, and the failed engine's load, which the Worker's loop would reach for every call,
// throws the init's error instead of running the engine's own load on an engine never
// initialised.
test('an engine whose init fails makes the boot reject naming it, and its load throws the cause', async () => {
  const registry = new Registry()
  const { module, record, infer } = sharedMemory()
  const cause = new TypeError(
    'Content-Length header of network response exceeds response Body'
  )
  let loads = 0
  const failing = registry.defineEngine('org.example.failing', () => ({
    async init() {
      throw cause
    },
    load: () => {
      loads++
      return { process: () => anira_status.ANIRA_OK }
    },
  }))
  let slowInitialised = false
  const slow = registry.defineEngine('org.example.slow', () => ({
    async init() {
      await new Promise((resolve) => setTimeout(resolve, 20))
      slowInitialised = true
    },
    load: () => ({ process: () => anira_status.ANIRA_OK }),
  }))
  await assert.rejects(registry.boot(module), (error: Error) => {
    assert.equal(
      error.message,
      "the JavaScript engine 'org.example.failing' failed its init: TypeError: " +
        'Content-Length header of network response exceeds response Body'
    )
    assert.equal(error.cause, cause)
    return true
  })
  assert.equal(slowInitialised, true, "the other engine's init ran to its end first")
  assert.throws(
    () => infer(registry, failing, record(16, {}, 1)),
    (error: Error) => {
      assert.equal(
        error.message,
        "the JavaScript engine 'org.example.failing' failed its init in this inference " +
          'Worker: TypeError: Content-Length header of network response exceeds response Body'
      )
      assert.equal(error.cause, cause)
      return true
    }
  )
  assert.equal(loads, 0, "the engine's own load is never reached")
  assert.equal(infer(registry, slow, record(64, {}, 2)), anira_status.ANIRA_OK)
})

test('a factory that throws fails the boot the same way', async () => {
  const registry = new Registry()
  const { module } = sharedMemory()
  registry.defineEngine('org.example.unbuildable', () => {
    throw new Error('no GPU')
  })
  await assert.rejects(
    registry.boot(module),
    /^Error: the JavaScript engine 'org.example.unbuildable' failed its init: no GPU$/
  )
})

// Two engines fail: the boot names the one defined first, though the other failed earlier, and
// each failed engine's load throws its own init's error.
test('of two failed inits the boot names the engine defined first, not the one that failed first', async () => {
  const registry = new Registry()
  const { module, record, infer } = sharedMemory()
  const late = new Error('the first engine failed late')
  const early = new Error('the second engine failed early')
  const first = registry.defineEngine('org.example.first', () => ({
    async init() {
      await new Promise((resolve) => setTimeout(resolve, 30))
      throw late
    },
    load: () => ({ process: () => anira_status.ANIRA_OK }),
  }))
  const second = registry.defineEngine('org.example.second', () => ({
    async init() {
      throw early
    },
    load: () => ({ process: () => anira_status.ANIRA_OK }),
  }))
  await assert.rejects(registry.boot(module), (error: Error) => {
    assert.equal(
      error.message,
      "the JavaScript engine 'org.example.first' failed its init: the first engine failed late"
    )
    assert.equal(error.cause, late)
    return true
  })
  assert.throws(
    () => infer(registry, first, record(16, {}, 1)),
    (error: Error) => error.cause === late
  )
  assert.throws(
    () => infer(registry, second, record(64, {}, 2)),
    (error: Error) =>
      error.cause === early &&
      error.message ===
        "the JavaScript engine 'org.example.second' failed its init in this inference Worker: " +
          'the second engine failed early'
  )
})

test("an engine's load receives its model entry at the first call for the model, once", () => {
  // Row 2 with four bytes and no path, serial 1; row 0 with a path and no bytes, serial 2.
  const { memory, record, infer } = sharedMemory()
  const first = record(16, { row: 2, bytes: [1, 2, 3, 4] }, 1)
  const second = record(64, { row: 0, path: true }, 2)
  const registry = new Registry()
  const seen: EngineLoadInfo[] = []
  const processed: number[] = []
  const key = registry.defineEngine('org.example.loads', () => ({
    load(info: EngineLoadInfo) {
      seen.push(info)
      return {
        process: () => {
          processed.push(info.row)
        },
      }
    },
  }))
  assert.equal(infer(registry, key, first), anira_status.ANIRA_OK)
  assert.equal(infer(registry, key, first), anira_status.ANIRA_OK)
  assert.equal(seen.length, 1, 'one load for one loaded model')
  assert.equal(seen[0].row, 2)
  assert.deepEqual([...seen[0].modelBytes!], [1, 2, 3, 4])
  assert.equal(seen[0].modelBytes!.buffer, memory, 'a view of the shared memory, no copy')
  assert.equal(seen[0].modelPath, null)
  assert.equal(infer(registry, key, second), anira_status.ANIRA_OK)
  assert.equal(seen.length, 2, 'another loaded model is another load')
  assert.equal(seen[1].modelBytes, null)
  assert.equal(seen[1].modelPath, 'model.onnx')
  assert.deepEqual(processed, [2, 2, 0], 'each call ran on the object of its own model')
})

test('a model is loaded once per scope, and a switch between loaded models loads nothing', () => {
  // Two Workers over one memory, each with its registry; two loaded models. The stream goes
  // to and fro between the models, its chunks on whichever Worker takes them.
  const { record, infer, reset } = sharedMemory()
  const a = record(16, { bytes: [7] }, 1)
  const b = record(64, { bytes: [9] }, 2)
  const log: string[] = []
  const workers = ['w0 ', 'w1 '].map((scope) => {
    const registry = new Registry()
    const key = registry.defineEngine('org.example.models', tellingEngine(log, scope))
    return { registry, key }
  })
  // Each chunk by its Worker and its model.
  const models: Record<string, number> = { a, b }
  for (const [worker, model] of '0a 0a 0b 1b 0a 1a 0b 1b 1a 0a'.split(' ')) {
    const { registry, key } = workers[Number(worker)]
    assert.equal(infer(registry, key, models[model]), anira_status.ANIRA_OK)
  }
  // A model first met by a reset is loaded by it, as by an inference.
  const c = record(112, { bytes: [11] }, 3)
  assert.equal(reset(workers[1].registry, workers[1].key, c), anira_status.ANIRA_OK)
  assert.equal(
    log.filter((line) => line.includes('load')).join(', '),
    'w0 load 7, w0 load 9, w1 load 9, w1 load 7, w1 load 11',
    'each Worker loads each model at its own first call for it and never again'
  )
  assert.equal(
    log.filter((line) => !line.includes('load')).join(', '),
    'w0 process 7, w0 process 7, w0 process 9, w1 process 9, w0 process 7, ' +
      'w1 process 7, w0 process 9, w1 process 9, w1 process 7, w0 process 7, w1 reset 11',
    'every call ran on the object of its own model, in its own scope'
  )
})

test('an unload destroys the object of every model that is no longer loaded, once', () => {
  const { record, infer, unload } = sharedMemory()
  const a = record(16, { bytes: [7] }, 1)
  const b = record(64, { bytes: [9] }, 2)
  const log: string[] = []
  const registry = new Registry()
  const key = registry.defineEngine('org.example.models', tellingEngine(log))
  // An engine whose objects have nothing to release has no destroy.
  const plain = registry.defineEngine('org.example.plain', () => ({
    load: () => ({ process: () => void log.push('plain') }),
  }))
  const c = record(112, {}, 3)
  infer(registry, key, a)
  infer(registry, key, b)
  infer(registry, plain, c)
  // Nothing was unloaded as far as this scope's models go: nothing is destroyed.
  assert.equal(unload(registry, [1, 2, 3, 4]), anira_status.ANIRA_OK)
  assert.deepEqual(log, ['load 7', 'process 7', 'load 9', 'process 9', 'plain'])
  // The first model and the plain engine's are unloaded; the second stays and is not loaded
  // again by its next call.
  unload(registry, [2])
  infer(registry, key, b)
  assert.deepEqual(log.slice(5), ['destroy 7', 'process 9'])
  // The same list again releases nothing twice.
  unload(registry, [2])
  assert.deepEqual(log.slice(7), [])
  // A scope that leaves its loop: no model is loaded as far as it goes.
  unload(registry, [])
  unload(registry, [])
  assert.deepEqual(log.slice(7), ['destroy 9'])
  // A registry that built nothing has nothing to release.
  assert.equal(unload(new Registry(), []), anira_status.ANIRA_OK)
})

test('a model whose record lies where the record of an unloaded one lay is a new object', () => {
  // What a handler destroyed, or a variant removed, leaves behind: the next model's record is
  // allocated at the freed address. The serial tells the two apart; the address does not.
  const { record, infer, reset, unload } = sharedMemory()
  const log: string[] = []
  const registry = new Registry()
  const key = registry.defineEngine('org.example.models', tellingEngine(log))
  const RECORD = 16
  record(RECORD, { bytes: [7] }, 1)
  infer(registry, key, RECORD)
  infer(registry, key, RECORD)
  // Unloaded, and the scope told so; another model's record at the same address.
  unload(registry, [])
  record(RECORD, { bytes: [9] }, 2)
  infer(registry, key, RECORD)
  // And once more before the scope looked: the call comes first, then the release of the old.
  record(RECORD, { bytes: [11] }, 3)
  reset(registry, key, RECORD)
  infer(registry, key, RECORD)
  unload(registry, [3])
  assert.equal(
    log.join(', '),
    'load 7, process 7, process 7, destroy 7, load 9, process 9, ' +
      'load 11, reset 11, process 11, destroy 9'
  )
})

test('a load that fails is tried again at the next call; a destroy that throws stops nothing', () => {
  const { record, infer, unload } = sharedMemory()
  const a = record(16, { bytes: [7] }, 1)
  const b = record(64, { bytes: [9] }, 2)
  const registry = new Registry()
  let attempts = 0
  const destroyed: number[] = []
  const key = registry.defineEngine('org.example.fails-once', () => ({
    load(info: EngineLoadInfo): Engine.Loaded {
      if (++attempts === 1) throw new Error('the model does not load')
      const model = info.modelBytes![0]
      return {
        process: () => {},
        destroy() {
          destroyed.push(model)
          if (model === 7) throw new Error('the release failed')
        },
      }
    },
  }))
  // The trampoline catches the throw and fails the call; the next call loads.
  assert.throws(() => infer(registry, key, a), /the model does not load/)
  assert.equal(infer(registry, key, a), anira_status.ANIRA_OK)
  assert.equal(attempts, 2)
  infer(registry, key, b)
  assert.throws(() => unload(registry, []), /the release failed/)
  assert.deepEqual(
    destroyed,
    [7, 9],
    'the object behind the one that threw is destroyed too'
  )
  assert.equal(unload(registry, []), anira_status.ANIRA_OK)
  assert.deepEqual(destroyed, [7, 9])

  // A load that returns nothing built nothing that could run the inference.
  const nothing = registry.defineEngine('org.example.returns-nothing', () => ({
    load: () => undefined as unknown as Engine.Loaded,
  }))
  assert.throws(() => infer(registry, nothing, a), /load returned no object/)
})

// What a scope writes into the real-time log queue (`anira_log_rt`, through the bindings: the
// strings on the stack), as the main thread's drain delivers it: the stand-in module's records.
const loggingInto = (module: AbiModule) => {
  const strings: string[] = []
  const records: {
    level: number
    group: string
    message: string
    arg0: number
    arg1: number
  }[] = []
  Object.assign(module, {
    stackSave: () => 0,
    stackRestore: () => {},
    // A string's address is its place in `strings`, from 1.
    stringToUTF8OnStack: (text: string) => strings.push(text),
    _anira_log_rt: (
      level: number,
      group: number,
      message: number,
      arg0: number,
      arg1: number
    ) =>
      records.push({
        level,
        group: strings[group - 1],
        message: strings[message - 1],
        arg0,
        arg1,
      }),
  })
  return records
}

test('a processor method that returns a Promise fails its call, with one record naming it', () => {
  const module = fakeModule()
  const records = loggingInto(module)
  const registry = new Registry()
  // Every phase that answers with a status, each an `async` method that never awaits: it
  // returns its status inside a Promise, which anira cannot read.
  const key = registry.defineProcessor('org.example.async', () => ({
    async preProcess() {
      return anira_status.ANIRA_OK
    },
    async postProcess() {},
    async beforeInference() {},
    async afterInference() {},
    async prepare() {},
    async init() {},
  }))
  const p = anira_phase
  const phases = [
    [p.ANIRA_PHASE_PRE_PROCESS, 'preProcess'],
    [p.ANIRA_PHASE_POST_PROCESS, 'postProcess'],
    [p.ANIRA_PHASE_BEFORE_INFERENCE, 'beforeInference'],
    [p.ANIRA_PHASE_AFTER_INFERENCE, 'afterInference'],
    [p.ANIRA_PHASE_PREPARE, 'prepare'],
    [p.ANIRA_PHASE_INIT, 'init'],
  ] as const
  for (const [phase] of phases) {
    // The status a throw gets from the trampoline (em_hooks.cpp, k_processor_thrown).
    assert.equal(
      registry.processor(module, key, phase, 0, 0),
      anira_status.ANIRA_ERROR_UNKNOWN
    )
  }
  assert.deepEqual(
    records.map(({ message }) => message.split(': ')[1]),
    phases.map(
      ([, method]) =>
        `the JavaScript processor 'org.example.async', its ${method}; phase, status`
    ),
    'one record per method, each naming the processor and its method'
  )
  for (const [i, [phase]] of phases.entries()) {
    const record = records[i]
    assert.equal(record.level, anira_log_level.ANIRA_LOG_ERROR)
    assert.equal(record.group, 'anira.web')
    // The reason first, so a long name cuts only the tail.
    assert.match(
      record.message,
      /^asynchronous JavaScript callbacks are not supported until M4, so a Promise fails its call \(remove the async\): /
    )
    assert.equal(record.arg0, phase)
    assert.equal(record.arg1, anira_status.ANIRA_ERROR_UNKNOWN)
  }
  // Every later Promise fails its call as well, and logs nothing more.
  for (const [phase] of phases) {
    assert.equal(
      registry.processor(module, key, phase, 0, 0),
      anira_status.ANIRA_ERROR_UNKNOWN
    )
  }
  assert.equal(records.length, phases.length)

  // Any object with a `then` is a Promise to anira; a status in a number is read as before.
  const thenable = registry.defineProcessor('org.example.thenable', () => ({
    beforeInference: () => ({ then() {} }) as unknown as number,
    afterInference: () => anira_status.ANIRA_ERROR_CONFIG,
    prepare: () => {},
  }))
  assert.equal(
    registry.processor(module, thenable, p.ANIRA_PHASE_BEFORE_INFERENCE, 0, 0),
    anira_status.ANIRA_ERROR_UNKNOWN
  )
  assert.equal(
    registry.processor(module, thenable, p.ANIRA_PHASE_AFTER_INFERENCE, 0, 0),
    anira_status.ANIRA_ERROR_CONFIG
  )
  assert.equal(
    registry.processor(module, thenable, p.ANIRA_PHASE_PREPARE, 0, 0),
    anira_status.ANIRA_OK
  )
  assert.equal(records.length, phases.length + 1)
  assert.match(records.at(-1)!.message, /'org\.example\.thenable', its beforeInference;/)

  // reset, unprepare and release answer with no status: a Promise of theirs is not read, and
  // the call succeeds without a record.
  let released = false
  const quiet = registry.defineProcessor('org.example.async-lifecycle', () => ({
    async reset() {},
    async unprepare() {},
    async release() {
      released = true
    },
  }))
  for (const phase of [
    p.ANIRA_PHASE_RESET,
    p.ANIRA_PHASE_UNPREPARE,
    p.ANIRA_PHASE_RELEASE,
  ]) {
    assert.equal(registry.processor(module, quiet, phase, 0, 0), anira_status.ANIRA_OK)
  }
  assert.ok(released)
  assert.equal(records.length, phases.length + 1)
})

test("an engine's process that returns a Promise fails its inference; an async init still runs", async () => {
  const { module, record, infer, reset } = sharedMemory()
  const records = loggingInto(module)
  const registry = new Registry()
  let initialised = false
  // The boot awaits an engine's init, so it may be asynchronous; its process may not.
  const asyncInit = registry.defineEngine('org.example.async-init', () => ({
    async init() {
      await new Promise((resolve) => setTimeout(resolve, 5))
      initialised = true
    },
    load: () => ({
      process: () =>
        initialised ? anira_status.ANIRA_OK : anira_status.ANIRA_ERROR_INVALID_STATE,
    }),
  }))
  const asyncProcess = registry.defineEngine('org.example.async-process', () => ({
    load: () => ({
      async process() {
        return anira_status.ANIRA_OK
      },
      // An engine's reset answers with no status: its Promise is not read.
      async reset() {},
    }),
  }))
  await registry.boot(module)
  // A loaded model of each engine.
  assert.equal(infer(registry, asyncInit, record(16, {}, 1)), anira_status.ANIRA_OK)
  const asyncModel = record(64, {}, 2)
  assert.equal(reset(registry, asyncProcess, asyncModel), anira_status.ANIRA_OK)
  assert.equal(infer(registry, asyncProcess, asyncModel), anira_status.ANIRA_ERROR_ENGINE)
  assert.equal(infer(registry, asyncProcess, asyncModel), anira_status.ANIRA_ERROR_ENGINE)
  assert.equal(records.length, 1, 'one record for the engine, the first time')
  assert.equal(records[0].level, anira_log_level.ANIRA_LOG_ERROR)
  assert.match(
    records[0].message,
    /^asynchronous JavaScript callbacks are not supported until M4.*: the JavaScript engine 'org\.example\.async-process', its process; phase, status$/
  )
  assert.equal(records[0].arg0, anira_phase.ANIRA_PHASE_INFERENCE)
  assert.equal(records[0].arg1, anira_status.ANIRA_ERROR_ENGINE)
})

test("an engine's query answers with the mask of its usable providers", () => {
  const { module, memory } = sharedMemory()
  const registry = new Registry()
  const seen: number[] = []
  const key = registry.defineEngine('org.example.query', () => ({
    load: () => ({ process: () => {} }),
    query(initInfo: number) {
      seen.push(initInfo)
      return 0b101n
    },
  }))
  const mask = new BigUint64Array(memory, 48, 1)
  mask[0] = ~0n & 0xffffffffffffffffn
  assert.equal(
    registry.engine(module, key, anira_phase.ANIRA_PHASE_QUERY, 24, 48, 0),
    anira_status.ANIRA_OK
  )
  assert.deepEqual(seen, [24])
  assert.equal(mask[0], 0b101n)
  // An engine without a query leaves the mask as it arrived: every provider usable.
  const silent = registry.defineEngine('org.example.no-query', () => ({
    load: () => ({ process: () => {} }),
  }))
  mask[0] = 0xffn
  registry.engine(module, silent, anira_phase.ANIRA_PHASE_QUERY, 24, 48, 0)
  assert.equal(mask[0], 0xffn)
})

test('a key nobody defined, and two names of one key, are refused', () => {
  const registry = new Registry()
  assert.throws(
    () => registry.engine(fakeModule(), 7, anira_phase.ANIRA_PHASE_INFERENCE, 0, 0, 1),
    /org\.example\.missing/
  )
  // An engine call always carries its loaded model's record.
  const key = registry.defineEngine('org.example.defined', () => ({
    load: () => ({ process: () => {} }),
  }))
  assert.throws(
    () => registry.engine(fakeModule(), key, anira_phase.ANIRA_PHASE_INFERENCE, 0, 0, 0),
    /without its loaded model's record/
  )
  assert.throws(() =>
    registry.processor(fakeModule(), 7, anira_phase.ANIRA_PHASE_PREPARE, 0, 0)
  )
  registry.defineProcessor('org.example.same', () => ({}))
  // Defining the same name again replaces the factory.
  registry.defineProcessor('org.example.same', () => ({}))
})

// The log hook hands a record to the registry of the scope that logs it. Anira.setLogSink() turns
// the hook on and the platform sink off on every thread and sets the main thread's sink alone: an
// inference Worker's or the worklet's registry keeps its own, consoleLogSink by default, so what
// such a thread logs itself reaches its console once; a scope that sets null drops it.
test("a scope's registry writes the records it is handed to the console unless its sink is set", (t) => {
  const buffer = new ArrayBuffer(1 << 12)
  const strings: Record<number, string> = { 1024: 'anira.web', 2048: 'a warning' }
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAPU32: new Uint32Array(buffer),
    HEAPU64: new BigUint64Array(buffer),
    UTF8ToString: (ptr: number) => strings[ptr] ?? '',
  } as unknown as AbiModule
  const RECORD = 64
  const f = anira_log_record.fields
  module.HEAPU32[(RECORD + f.level.offset) >>> 2] = anira_log_level.ANIRA_LOG_WARNING
  module.HEAPU32[(RECORD + f.group.offset) >>> 2] = 1024
  module.HEAPU32[(RECORD + f.message.offset) >>> 2] = 2048
  const warn = t.mock.method(console, 'warn', () => {})

  const registry = new Registry()
  assert.equal(registry.logSink, consoleLogSink)
  registry.log(module, RECORD)
  assert.deepEqual(
    warn.mock.calls.map((call) => call.arguments),
    [['[anira.web] a warning']]
  )

  registry.logSink = null
  registry.log(module, RECORD)
  assert.equal(warn.mock.callCount(), 1, 'a null sink drops the record')
})
