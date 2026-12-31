// The selection on the web (src/InferenceHandler.ts), the twins of
// anira::InferenceHandler::set_plan, set_variant and set_backend: setPlan and setVariant hand
// their index to anira_handler_set_plan and anira_handler_set_variant, setBackend writes the
// anira_backend_id anira_handler_set_backend reads on the stack (the wasm32 layout of the C
// record; a field left out is any engine or any provider) and restores the stack. Each returns
// the C status, as the C++ members do, and throws nothing: ANIRA_ERROR_NOT_FOUND when the pair
// has no plan, ANIRA_ERROR_INVALID_ARGUMENT for a backend against the pair rule,
// ANIRA_ERROR_CONCURRENT_CALL beside another call. rtError returns the recorded status the same
// way. getDriverRatio answers what anira_handler_get_driver_ratio answers, as
// anira::InferenceHandler::get_driver_ratio does, getExecution what
// anira_handler_get_execution answers, as anira::InferenceHandler::get_execution does, and
// getScheduling the pair anira_handler_get_scheduling writes, as
// anira::InferenceHandler::get_scheduling does. A stand-in module.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_DRIVER_RATIO_AUTO,
  anira_engine,
  anira_execution,
  anira_provider,
  anira_scheduling,
  anira_status,
} from '../src/abi/enums'
import type { Context } from '../src/Context'
import { InferenceHandler } from '../src/InferenceHandler'
import type { Pipeline } from '../src/Pipeline'

type Backend = {
  structSize: number
  engine: number
  provider: number
  engineId: string | null
  providerId: string | null
}

// A module whose stack grows down from the end of a 64 KiB heap; the three selection entries
// record what they were handed and answer with `status`, which anira_handler_rt_error returns
// too. Nothing a thrown AniraError would read (UTF8ToString, anira_status_string) is there.
const fakes = (status: () => number = () => anira_status.ANIRA_OK) => {
  const buffer = new ArrayBuffer(65536)
  const u8 = new Uint8Array(buffer)
  const u32 = new Uint32Array(buffer)
  let sp = buffer.byteLength
  const text = (ptr: number) => {
    if (ptr === 0) return null
    let end = ptr
    while (u8[end] !== 0) end++
    return new TextDecoder().decode(u8.subarray(ptr, end))
  }
  const plans: [number, number][] = []
  const variants: [number, number][] = []
  const backends: Backend[] = []
  const ratioReads: number[] = []
  let driverRatio: number = ANIRA_DRIVER_RATIO_AUTO
  const executionReads: number[] = []
  let execution: number = anira_execution.ANIRA_EXECUTION_AUTO
  const schedulingReads: number[] = []
  let scheduling = { policy: anira_scheduling.ANIRA_SCHEDULING_AUTO, value: 0 }
  const i32 = new Int32Array(buffer)
  const module = {
    HEAPU8: u8,
    HEAPU32: u32,
    HEAP32: i32,
    stackSave: () => sp,
    stackRestore: (to: number) => {
      sp = to
    },
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~15),
    stringToUTF8OnStack: (s: string) => {
      const bytes = new TextEncoder().encode(s)
      sp = (sp - bytes.length - 1) & ~15
      u8.set(bytes, sp)
      u8[sp + bytes.length] = 0
      return sp
    },
    _anira_handler_create: (_context: number, _pipeline: number, out: number) => {
      u32[out >>> 2] = 55
      return anira_status.ANIRA_OK
    },
    _anira_handler_set_plan: (handler: number, plan: number) => {
      plans.push([handler, plan])
      return status()
    },
    _anira_handler_set_variant: (handler: number, variant: number) => {
      variants.push([handler, variant])
      return status()
    },
    _anira_handler_set_backend: (_handler: number, backend: number) => {
      backends.push({
        structSize: u32[backend >>> 2],
        engine: u32[(backend + 4) >>> 2],
        provider: u32[(backend + 8) >>> 2],
        engineId: text(u32[(backend + 12) >>> 2]),
        providerId: text(u32[(backend + 16) >>> 2]),
      })
      return status()
    },
    _anira_handler_rt_error: (_handler: number) => status(),
    _anira_handler_get_driver_ratio: (handler: number) => {
      ratioReads.push(handler)
      return driverRatio
    },
    _anira_handler_get_execution: (handler: number) => {
      executionReads.push(handler)
      return execution
    },
    _anira_handler_get_scheduling: (handler: number, policy: number, value: number) => {
      schedulingReads.push(handler)
      u32[policy >>> 2] = scheduling.policy
      i32[value >>> 2] = scheduling.value
      return anira_status.ANIRA_OK
    },
  }
  const abi = new AniraBindings(module as unknown as AbiModule)
  const handler = InferenceHandler.create(
    { abi, native: () => 1 } as unknown as Context,
    { native: () => 2, inputSpecs: () => [] } as unknown as Pipeline
  )
  return {
    handler,
    plans,
    variants,
    backends,
    ratioReads,
    executionReads,
    resolve: (ratio: number) => {
      driverRatio = ratio
    },
    resolveExecution: (resolved: number) => {
      execution = resolved
    },
    schedulingReads,
    resolveScheduling: (resolved: { policy: number; value: number }) => {
      scheduling = resolved
    },
    stack: () => sp,
  }
}

test('getDriverRatio answers what anira_handler_get_driver_ratio answers', () => {
  const { handler, ratioReads, resolve } = fakes()
  assert.equal(handler.getDriverRatio(), ANIRA_DRIVER_RATIO_AUTO, 'unprepared: AUTO')
  resolve(0.5)
  assert.equal(handler.getDriverRatio(), 0.5, 'what the prepare resolved')
  assert.deepEqual(ratioReads, [55, 55], 'the handler is the C one')
})

test('getExecution answers what anira_handler_get_execution answers', () => {
  const { handler, executionReads, resolveExecution } = fakes()
  assert.equal(
    handler.getExecution(),
    anira_execution.ANIRA_EXECUTION_AUTO,
    'unprepared: AUTO, nothing resolved'
  )
  resolveExecution(anira_execution.ANIRA_EXECUTION_INLINE)
  assert.equal(
    handler.getExecution(),
    anira_execution.ANIRA_EXECUTION_INLINE,
    'what the prepare resolved'
  )
  assert.deepEqual(executionReads, [55, 55], 'the handler is the C one')
})

test('getScheduling answers the pair anira_handler_get_scheduling writes and restores the stack', () => {
  const { handler, schedulingReads, resolveScheduling, stack } = fakes()
  const before = stack()
  assert.deepEqual(
    handler.getScheduling(),
    { policy: anira_scheduling.ANIRA_SCHEDULING_AUTO, value: 0 },
    'unprepared: AUTO, nothing resolved'
  )
  resolveScheduling({ policy: anira_scheduling.ANIRA_SCHEDULING_REALTIME, value: 80 })
  assert.deepEqual(
    handler.getScheduling(),
    { policy: anira_scheduling.ANIRA_SCHEDULING_REALTIME, value: 80 },
    'what the prepare resolved'
  )
  // A nice value is signed: the pair reads it as the C entry wrote it.
  resolveScheduling({ policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: -5 })
  assert.deepEqual(handler.getScheduling(), {
    policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL,
    value: -5,
  })
  assert.deepEqual(schedulingReads, [55, 55, 55], 'the handler is the C one')
  assert.equal(stack(), before, 'the out-parameters are given back')
})

test('setPlan and setVariant hand their index to the C entry; setBackend writes the backend record it reads; each returns ANIRA_OK', () => {
  const { handler, plans, variants, backends, stack } = fakes()
  const before = stack()
  assert.equal(handler.setPlan(3), anira_status.ANIRA_OK)
  assert.deepEqual(plans, [[55, 3]])
  assert.equal(handler.setVariant(1), anira_status.ANIRA_OK)
  assert.deepEqual(variants, [[55, 1]])

  assert.equal(
    handler.setBackend({ engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME }),
    anira_status.ANIRA_OK
  )
  assert.deepEqual(backends[0], {
    structSize: 20,
    engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME,
    provider: anira_provider.ANIRA_PROVIDER_NONE,
    engineId: null,
    providerId: null,
  })
  assert.equal(
    handler.setBackend({
      engine: anira_engine.ANIRA_ENGINE_CUSTOM,
      engineId: 'org.example.double',
      provider: anira_provider.ANIRA_PROVIDER_CUSTOM,
      providerId: 'org.example.npu',
    }),
    anira_status.ANIRA_OK
  )
  assert.deepEqual(backends[1], {
    structSize: 20,
    engine: anira_engine.ANIRA_ENGINE_CUSTOM,
    provider: anira_provider.ANIRA_PROVIDER_CUSTOM,
    engineId: 'org.example.double',
    providerId: 'org.example.npu',
  })
  assert.equal(handler.setBackend({}), anira_status.ANIRA_OK)
  assert.deepEqual(backends[2], {
    structSize: 20,
    engine: anira_engine.ANIRA_ENGINE_NONE,
    provider: anira_provider.ANIRA_PROVIDER_NONE,
    engineId: null,
    providerId: null,
  })
  assert.equal(stack(), before, 'the stack is restored')
})

test('a refused selection returns the status of its C entry and throws nothing', () => {
  // Every failure a selection entry returns: a refusal the caller reads, and the one it
  // answers by calling again (ANIRA_ERROR_CONCURRENT_CALL).
  const refusals = [
    anira_status.ANIRA_ERROR_NOT_FOUND,
    anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
    anira_status.ANIRA_ERROR_CONFIG,
    anira_status.ANIRA_ERROR_NOT_PREPARED,
    anira_status.ANIRA_ERROR_CONCURRENT_CALL,
  ]
  for (const refusal of refusals) {
    const { handler, plans, variants, backends, stack } = fakes(() => refusal)
    const before = stack()
    assert.equal(handler.setPlan(9), refusal)
    assert.equal(handler.setVariant(7), refusal)
    assert.equal(
      handler.setBackend({
        engine: anira_engine.ANIRA_ENGINE_CUSTOM,
        engineId: 'org.example.double',
      }),
      refusal
    )
    assert.equal(stack(), before, 'the stack is restored behind a refused setBackend')
    // The C entries were reached: the status is theirs, not one made in TypeScript.
    assert.deepEqual(plans, [[55, 9]])
    assert.deepEqual(variants, [[55, 7]])
    assert.equal(backends.length, 1)
    assert.equal(handler.rtError(), refusal, 'rtError returns the recorded status')
  }
})

test('a selection that met another call is made again and returns ANIRA_OK then', () => {
  const answers = [anira_status.ANIRA_ERROR_CONCURRENT_CALL, anira_status.ANIRA_OK]
  const { handler, variants } = fakes(() => answers.shift() as number)
  // The retry of a caller, spelled as it would write it: no try, no catch.
  let status = handler.setVariant(2)
  if (status === anira_status.ANIRA_ERROR_CONCURRENT_CALL) status = handler.setVariant(2)
  assert.equal(status, anira_status.ANIRA_OK)
  assert.deepEqual(variants, [
    [55, 2],
    [55, 2],
  ])
})
