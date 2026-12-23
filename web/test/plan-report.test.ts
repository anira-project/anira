// PlanReport.find (src/PlanReport.ts): the anira_plan_query it writes on the stack (the wasm32
// layout of the C record), the defaults of the fields left out, and the answers: an index, null
// for a miss (ANIRA_ERROR_NOT_FOUND), a refused query thrown. A stand-in module and binding.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { AniraBindings } from '../src/abi/bindings'
import {
  ANIRA_VARIANT_ANY,
  anira_edge_class,
  anira_engine,
  anira_execution,
  anira_hook_source,
  anira_memory_kind,
  anira_plan_state,
  anira_provider,
  anira_rt_verdict,
  anira_status,
  anira_warmup_outcome,
} from '../src/abi/enums'
import { AniraError } from '../src/AniraError'
import { PlanReport } from '../src/PlanReport'

type Query = {
  structSize: number
  variant: number
  backendSize: number
  engine: number
  provider: number
  engineId: string | null
  providerId: string | null
}

// A module whose stack grows down from the end of a 64 KiB heap, and a binding that reads the
// query back the way anira_plan_report_find does and answers with `answer`.
const fakes = (answer: (q: Query) => number) => {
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
  const queries: Query[] = []
  const module = {
    HEAPU8: u8,
    HEAP32: new Int32Array(buffer),
    HEAPU32: u32,
    HEAPF32: new Float32Array(buffer),
    HEAPF64: new Float64Array(buffer),
    HEAP64: new BigInt64Array(buffer),
    HEAPU64: new BigUint64Array(buffer),
    stackSave: () => sp,
    stackRestore: (to: number) => (sp = to),
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~15),
    stringToUTF8OnStack: (s: string) => {
      const bytes = new TextEncoder().encode(s)
      sp = (sp - bytes.length - 1) & ~15
      u8.set(bytes, sp)
      u8[sp + bytes.length] = 0
      return sp
    },
    UTF8ToString: (ptr: number) => text(ptr) ?? '',
  }
  const abi = {
    module,
    anira_plan_report_find: (_report: number, q: number) => {
      const query: Query = {
        structSize: u32[q >>> 2],
        variant: u32[(q + 4) >>> 2],
        backendSize: u32[(q + 8) >>> 2],
        engine: u32[(q + 12) >>> 2],
        provider: u32[(q + 16) >>> 2],
        engineId: text(u32[(q + 20) >>> 2]),
        providerId: text(u32[(q + 24) >>> 2]),
      }
      queries.push(query)
      return answer(query)
    },
  } as unknown as AniraBindings
  return { report: new PlanReport(abi, 1024), queries, stack: () => sp }
}

test('find writes the query the C entry reads, every field left out matching every plan', () => {
  const { report, queries, stack } = fakes(() => 3)
  const before = stack()
  assert.equal(report.find(), 3)
  assert.equal(stack(), before, 'the stack is restored')
  assert.deepEqual(queries[0], {
    structSize: 28,
    variant: ANIRA_VARIANT_ANY,
    backendSize: 20,
    engine: anira_engine.ANIRA_ENGINE_NONE,
    provider: anira_provider.ANIRA_PROVIDER_NONE,
    engineId: null,
    providerId: null,
  })
  assert.equal(
    report.find({
      variant: 0,
      engine: anira_engine.ANIRA_ENGINE_CUSTOM,
      engineId: 'org.example.double',
      provider: anira_provider.ANIRA_PROVIDER_CUSTOM,
      providerId: 'org.example.npu',
    }),
    3
  )
  assert.deepEqual(queries[1], {
    structSize: 28,
    variant: 0,
    backendSize: 20,
    engine: anira_engine.ANIRA_ENGINE_CUSTOM,
    provider: anira_provider.ANIRA_PROVIDER_CUSTOM,
    engineId: 'org.example.double',
    providerId: 'org.example.npu',
  })
})

test('a miss is null; a refused query throws; an unprepared report is refused', () => {
  const miss = fakes(() => {
    throw new AniraError(
      anira_status.ANIRA_ERROR_NOT_FOUND,
      'anira_plan_report_find: no plan'
    )
  })
  assert.equal(miss.report.find({ engine: anira_engine.ANIRA_ENGINE_TFLITE }), null)
  const refused = fakes(() => {
    throw new AniraError(anira_status.ANIRA_ERROR_INVALID_ARGUMENT, 'the pair rule')
  })
  assert.throws(
    () => refused.report.find({ engine: anira_engine.ANIRA_ENGINE_CUSTOM }),
    (error: AniraError) => error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
  )
  let calls = 0
  const unprepared = new PlanReport(
    { module: {}, anira_plan_report_find: () => calls++ } as unknown as AniraBindings,
    0
  )
  assert.throws(
    () => unprepared.find(),
    (error: AniraError) => error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
  )
  assert.equal(calls, 0, 'refused before the C entry')
})

test('a slot row reads the mover beside the class and the window in its tail, at the wasm32 offsets of anira_plan_slot', () => {
  const buffer = new ArrayBuffer(65536)
  const u32 = new Uint32Array(buffer)
  const i64 = new BigInt64Array(buffer)
  let next = 1024
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAPU32: u32,
    HEAP64: i64,
    _malloc: (bytes: number) => {
      const at = next
      next += (bytes + 15) & ~15
      return at
    },
    _free: () => {},
    UTF8ToString: () => '',
  }
  const strides: number[] = []
  const abi = {
    module,
    anira_plan_report_slots: (
      _report: number,
      _plan: number,
      _inputs: boolean,
      stride: number,
      count: number,
      out: number
    ) => {
      strides.push(stride)
      u32[count >>> 2] = 1
      if (out === 0) return anira_status.ANIRA_OK
      u32[(out + 20) >>> 2] = anira_edge_class.ANIRA_EDGE_DEDICATED_TRANSFER
      u32[(out + 56) >>> 2] = 2 // moved_by: ANIRA_MOVER_ENGINE
      u32[(out + 60) >>> 2] = 1 // window_derived
      i64[(out + 64) >>> 3] = 15380n // window
      i64[(out + 72) >>> 3] = 2048n // hop
      return anira_status.ANIRA_OK
    },
  } as unknown as AniraBindings
  const [row] = new PlanReport(abi, 1024).slots(0, true)
  assert.deepEqual(strides, [80, 80], 'the caller passes its sizeof as the stride')
  assert.equal(row.edgeClass, anira_edge_class.ANIRA_EDGE_DEDICATED_TRANSFER)
  assert.equal(row.movedBy, 2)
  assert.equal(row.windowDerived, true)
  assert.equal(row.window, 15380)
  assert.equal(row.hop, 2048)
})

test('a plan row reads the memory kind, the state, the hook times, the execution, the pickup margin and the measured points in its tail, at the wasm32 offsets of anira_plan_info', () => {
  const buffer = new ArrayBuffer(65536)
  const u32 = new Uint32Array(buffer)
  let next = 1024
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAPU32: u32,
    HEAPF64: new Float64Array(buffer),
    HEAP64: new BigInt64Array(buffer),
    _malloc: (bytes: number) => {
      const at = next
      next += (bytes + 15) & ~15
      return at
    },
    _free: () => {},
    UTF8ToString: () => '',
  }
  const strides: number[] = []
  const abi = {
    module,
    anira_plan_report_plans: (
      _report: number,
      stride: number,
      count: number,
      out: number
    ) => {
      strides.push(stride)
      u32[count >>> 2] = 2
      if (out === 0) return anira_status.ANIRA_OK
      // The second row: a plan of a removed variant. Its state is the word at 96, behind
      // reserved2 at 92; a reader one word off would see the marker instead.
      const second = out + stride
      u32[(second + 4) >>> 2] = 1
      u32[(second + 92) >>> 2] = 0xdead
      u32[(second + 96) >>> 2] = anira_plan_state.ANIRA_PLAN_REMOVED
      u32[(second + 100) >>> 2] = 0xdead
      u32[(out + 44) >>> 2] = anira_memory_kind.ANIRA_MEMORY_DEDICATED
      // The warm-up and real-time fields of the tail, at their wasm32 offsets.
      const f64 = new Float64Array(buffer)
      u32[(out + 48) >>> 2] = 6
      f64[(out + 56) >>> 3] = 1.842
      f64[(out + 64) >>> 3] = 1.701
      u32[(out + 72) >>> 2] = anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_STABLE
      u32[(out + 76) >>> 2] = 4
      f64[(out + 80) >>> 3] = 0.17
      u32[(out + 88) >>> 2] = anira_rt_verdict.ANIRA_RT_COMFORTABLE
      // The hook fields behind the state: the two times at 104 and 112, their source at 120,
      // behind reserved3 at 100, which a reader one word off would see; the execution at 124,
      // then the pickup margin's double at 128, and behind it the measured points: three
      // int64_t windows at 136, 144 and 152 and their doubles at 160, 168 and 176, which end
      // the record, the next row's struct_size right behind it. The first row a fixed window's
      // one point (no middle), the second a flexible window's three.
      u32[(out + 100) >>> 2] = 0xdead
      f64[(out + 104) >>> 3] = 0.804
      f64[(out + 112) >>> 3] = 0.203
      u32[(out + 120) >>> 2] = anira_hook_source.ANIRA_HOOK_SOURCE_MEASURED
      u32[(out + 124) >>> 2] = anira_execution.ANIRA_EXECUTION_INLINE
      f64[(out + 128) >>> 3] = 0
      const i64 = new BigInt64Array(buffer)
      i64[(out + 136) >>> 3] = 512n
      i64[(out + 152) >>> 3] = 512n
      f64[(out + 160) >>> 3] = 1.842
      f64[(out + 176) >>> 3] = 1.842
      i64[(second + 136) >>> 3] = 64n
      i64[(second + 144) >>> 3] = 2080n
      i64[(second + 152) >>> 3] = 4096n
      f64[(second + 160) >>> 3] = 0.125
      f64[(second + 168) >>> 3] = 1.5
      f64[(second + 176) >>> 3] = 2.25
      f64[(second + 104) >>> 3] = 0.75
      f64[(second + 112) >>> 3] = 0.25
      u32[(second + 120) >>> 2] = anira_hook_source.ANIRA_HOOK_SOURCE_ESTIMATED
      u32[(second + 124) >>> 2] = anira_execution.ANIRA_EXECUTION_WORKER
      f64[(second + 128) >>> 3] = 0.1
      return anira_status.ANIRA_OK
    },
  } as unknown as AniraBindings
  const [plan, removed] = new PlanReport(abi, 1024).plans()
  assert.deepEqual(strides, [184, 184], 'the caller passes its sizeof as the stride')
  assert.equal(plan.state, anira_plan_state.ANIRA_PLAN_READY)
  assert.equal(removed.variant, 1, 'the second row starts one stride behind the first')
  assert.equal(removed.state, anira_plan_state.ANIRA_PLAN_REMOVED)
  assert.equal(plan.memoryKind, anira_memory_kind.ANIRA_MEMORY_DEDICATED)
  assert.equal(plan.warmupIterations, 6)
  assert.equal(plan.measuredMs, 1.842)
  assert.equal(plan.medianMs, 1.701)
  assert.equal(plan.warmupOutcome, anira_warmup_outcome.ANIRA_WARMUP_OUTCOME_STABLE)
  assert.equal(plan.rtParallel, 4)
  assert.equal(plan.rtFactor, 0.17)
  assert.equal(plan.rtVerdict, anira_rt_verdict.ANIRA_RT_COMFORTABLE)
  assert.equal(plan.beforeInferenceMs, 0.804)
  assert.equal(plan.afterInferenceMs, 0.203)
  assert.equal(plan.hookSource, anira_hook_source.ANIRA_HOOK_SOURCE_MEASURED)
  assert.equal(removed.beforeInferenceMs, 0.75)
  assert.equal(removed.afterInferenceMs, 0.25)
  assert.equal(removed.hookSource, anira_hook_source.ANIRA_HOOK_SOURCE_ESTIMATED)
  assert.equal(plan.execution, anira_execution.ANIRA_EXECUTION_INLINE)
  assert.equal(removed.execution, anira_execution.ANIRA_EXECUTION_WORKER)
  assert.equal(plan.pickupMarginMs, 0, 'an inline plan picks up nothing')
  assert.equal(removed.pickupMarginMs, 0.1)
  // A fixed window's one point, both ends, no middle; a flexible window's three.
  assert.equal(plan.measuredLowWindow, 512)
  assert.equal(plan.measuredMidWindow, 0)
  assert.equal(plan.measuredHighWindow, 512)
  assert.equal(plan.measuredLowMs, 1.842)
  assert.equal(plan.measuredMidMs, 0)
  assert.equal(plan.measuredHighMs, 1.842)
  assert.equal(removed.measuredLowWindow, 64)
  assert.equal(removed.measuredMidWindow, 2080)
  assert.equal(removed.measuredHighWindow, 4096)
  assert.equal(removed.measuredLowMs, 0.125)
  assert.equal(removed.measuredMidMs, 1.5)
  assert.equal(removed.measuredHighMs, 2.25)
})
