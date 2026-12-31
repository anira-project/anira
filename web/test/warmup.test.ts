// The warm-up on the web (src/ContractHandle.ts, src/Context.ts), anira::Hard's twin:
// ContractHandle.hard without budgetMs asks for the measured budget and, without warmup, for
// UNTIL_STABLE, as the library's defaults; budgetMs is an explicit budget, warmup and
// warmupIterations reach the setter as given; hardBudget and hardWarmup set them on a handle
// afterwards. Context.ready() waits for every Worker of both thread groups and, without one, for
// one thread in its loop, and rejects with a Worker's recorded boot failure. Stand-in modules with
// the few exports the calls make.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_NICE_AUTO,
  ANIRA_THREADS_AUTO,
  ANIRA_THREADS_SHARED,
  anira_budget_kind,
  anira_status,
  anira_thread_priority,
  anira_wait_strategy,
  anira_warmup_mode,
} from '../src/abi/enums'
import { AniraError } from '../src/AniraError'
import { Context, type ContextOptions } from '../src/Context'
import { ContractHandle } from '../src/ContractHandle'

const contractFakes = () => {
  const budgets: [number, number][] = []
  const warmups: [number, number][] = []
  const buffer = new ArrayBuffer(1 << 16)
  let sp = buffer.byteLength
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAPU32: new Uint32Array(buffer),
    stackSave: () => sp,
    stackRestore: (value: number) => {
      sp = value
    },
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~7),
    UTF8ToString: () => '',
    _anira_status_string: () => 0,
    _anira_contract_create_hard: (_a: number, _b: number, _c: number, out: number) => {
      module.HEAPU32[out >>> 2] = 77
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_budget: (_contract: number, kind: number, ms: number) => {
      budgets.push([kind, ms])
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_warmup: (
      _contract: number,
      mode: number,
      iterations: number
    ) => {
      warmups.push([mode, iterations])
      return anira_status.ANIRA_OK
    },
    _anira_contract_destroy: () => {},
  }
  return { abi: new AniraBindings(module as unknown as AbiModule), budgets, warmups }
}

test("a Hard contract takes the library's defaults: measured, UNTIL_STABLE", () => {
  const { abi, budgets, warmups } = contractFakes()
  ContractHandle.hard({ abi }, { hostBlockMin: 128, hostRate: 48000 }).destroy()
  assert.deepEqual(budgets, [[anira_budget_kind.ANIRA_BUDGET_MEASURED, 0]])
  assert.deepEqual(warmups, [[anira_warmup_mode.ANIRA_WARMUP_UNTIL_STABLE, 0]])
})

test('budgetMs is an explicit budget, and the warm-up options reach the setter as given', () => {
  const { abi, budgets, warmups } = contractFakes()
  ContractHandle.hard(
    { abi },
    {
      hostBlockMin: 128,
      hostRate: 48000,
      budgetMs: 2,
      warmup: anira_warmup_mode.ANIRA_WARMUP_FIXED,
      warmupIterations: 3,
    }
  ).destroy()
  assert.deepEqual(budgets, [[anira_budget_kind.ANIRA_BUDGET_EXPLICIT, 2]])
  assert.deepEqual(warmups, [[anira_warmup_mode.ANIRA_WARMUP_FIXED, 3]])

  ContractHandle.hard(
    { abi },
    {
      hostBlockMin: 128,
      hostRate: 48000,
      budgetMs: 5,
      warmup: anira_warmup_mode.ANIRA_WARMUP_NONE,
    }
  ).destroy()
  assert.deepEqual(warmups[1], [anira_warmup_mode.ANIRA_WARMUP_NONE, 0])
})

test('hardBudget and hardWarmup set the budget and the warm-up of a handle', () => {
  const { abi, budgets, warmups } = contractFakes()
  const contract = ContractHandle.hard({ abi }, { hostBlockMin: 128, hostRate: 48000 })
  assert.equal(contract.hardBudget(anira_budget_kind.ANIRA_BUDGET_EXPLICIT, 5), contract)
  assert.equal(contract.hardWarmup(anira_warmup_mode.ANIRA_WARMUP_NONE), contract)
  contract.hardBudget(anira_budget_kind.ANIRA_BUDGET_MEASURED)
  contract.hardWarmup(anira_warmup_mode.ANIRA_WARMUP_FIXED, 4)
  assert.deepEqual(budgets.slice(1), [
    [anira_budget_kind.ANIRA_BUDGET_EXPLICIT, 5],
    [anira_budget_kind.ANIRA_BUDGET_MEASURED, 0],
  ])
  assert.deepEqual(warmups.slice(1), [
    [anira_warmup_mode.ANIRA_WARMUP_NONE, 0],
    [anira_warmup_mode.ANIRA_WARMUP_FIXED, 4],
  ])
  contract.destroy()
})

// A context over a module whose realtime threads are `pool`, whose normal threads are `normal`,
// whose groups' threads in their loops are `inLoop()` (the threads in their loops that take
// REALTIME work, the page's own included, are `realtimeWork()`: the groups' ones unless it says
// otherwise) and whose recorded boot failure is `bootFailure()`, created with
// `options` (`realtimeThreads: pool` unless they say otherwise); every call of a thread group's
// count or idle wait setter lands in `setThreads` as [the setter, its value], every thread policy
// in `policies` as [the setter, its record's fields].
const contextOn = (
  pool: number,
  inLoop: () => number,
  options: ContextOptions = { realtimeThreads: pool },
  setThreads: Array<[string, number]> = [],
  normal: number | (() => number) = 0,
  policies: Array<[string, number[]]> = [],
  bootFailure: () => string | null = () => null,
  realtimeWork: () => number = inLoop
) => {
  const buffer = new ArrayBuffer(1 << 16)
  let sp = buffer.byteLength
  // An anira_thread_policy the setter receives: its fields in record order.
  const policy = (at: number): number[] => [
    module.HEAPU32[at >>> 2],
    module.HEAPU32[(at + 4) >>> 2],
    module.HEAP32[(at + 8) >>> 2],
    module.HEAP32[(at + 12) >>> 2],
    module.HEAPF64[(at + 16) >>> 3],
    module.HEAPF64[(at + 24) >>> 3],
    module.HEAPF64[(at + 32) >>> 3],
    module.HEAP32[(at + 40) >>> 2],
  ]
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAP32: new Int32Array(buffer),
    HEAPU32: new Uint32Array(buffer),
    HEAPF64: new Float64Array(buffer),
    stackSave: () => sp,
    stackRestore: (value: number) => {
      sp = value
    },
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~7),
    UTF8ToString: (ptr: number) => (ptr === FAILURE ? (bootFailure() ?? '') : ''),
    _anira_status_string: () => 0,
    _anira_context_config_create: (out: number) => {
      module.HEAPU32[out >>> 2] = 11
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_realtime_threads: (_config: number, count: number) => {
      setThreads.push(['realtime_threads', count])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_realtime_idle_wait: (_config: number, wait: number) => {
      setThreads.push(['realtime_idle_wait', wait])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_normal_threads: (_config: number, count: number) => {
      setThreads.push(['normal_threads', count])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_normal_idle_wait: (_config: number, wait: number) => {
      setThreads.push(['normal_idle_wait', wait])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_realtime_thread_policy: (_config: number, at: number) => {
      policies.push(['realtime_thread_policy', policy(at)])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_normal_thread_policy: (_config: number, at: number) => {
      policies.push(['normal_thread_policy', policy(at)])
      return anira_status.ANIRA_OK
    },
    _anira_context_config_set_log_drain: () => anira_status.ANIRA_OK,
    _anira_context_config_destroy: () => {},
    _anira_context_create: (_config: number, out: number) => {
      module.HEAPU32[out >>> 2] = 22
      return anira_status.ANIRA_OK
    },
    _anira_context_destroy: () => {},
    _anira_num_realtime_threads: () => pool,
    _anira_num_normal_threads: () => (typeof normal === 'function' ? normal() : normal),
    _anira_em_group_threads_in_loop: () => inLoop(),
    _anira_em_realtime_work_threads_in_loop: () => realtimeWork(),
    _anira_em_inference_thread_boot_failure: () => (bootFailure() === null ? 0 : FAILURE),
  }
  const abi = new AniraBindings(module as unknown as AbiModule)
  return Context.create({ abi }, options)
}
// Where the stand-in's recorded boot failure lies.
const FAILURE = 4096

// Context.create calls a thread group's setter per field it is given, as anira::ContextConfig's
// builder does, and nothing for a field left out (the config keeps its own: ANIRA_THREADS_AUTO and
// the platform's idle wait). 'auto' and 'shared' are the two sentinels.
test('Context.create sets each thread group field it is given, and nothing else', () => {
  const calls: Array<[string, number]> = []
  contextOn(2, () => 2, { realtimeThreads: 2 }, calls)
  contextOn(
    3,
    () => 3,
    {
      realtimeThreads: 'auto',
      realtimeIdleWait: anira_wait_strategy.ANIRA_WAIT_BLOCKING,
      normalThreads: 'shared',
    },
    calls
  )
  contextOn(1, () => 1, {}, calls)
  contextOn(
    1,
    () => 1,
    { normalThreads: 4, normalIdleWait: anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF },
    calls
  )
  assert.deepEqual(calls, [
    ['realtime_threads', 2],
    ['realtime_threads', ANIRA_THREADS_AUTO],
    ['realtime_idle_wait', anira_wait_strategy.ANIRA_WAIT_BLOCKING],
    ['normal_threads', ANIRA_THREADS_SHARED],
    ['normal_threads', 4],
    ['normal_idle_wait', anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF],
  ])
})

// The thread policies reach their setters as anira_thread_policy records on the stack, a field
// left out as AUTO (the nice as ANIRA_NICE_AUTO), and a context without them calls neither setter.
test('Context.create hands each thread policy over as its record', () => {
  const policies: Array<[string, number[]]> = []
  contextOn(
    1,
    () => 1,
    {
      realtimeThreadPolicy: {
        priority: anira_thread_priority.ANIRA_THREAD_PRIORITY_LOW,
        linuxNice: -3,
        appleRelativePriority: -2,
      },
      normalThreadPolicy: {
        priority: anira_thread_priority.ANIRA_THREAD_PRIORITY_BACKGROUND,
        linuxFifoPriority: 0,
      },
    },
    [],
    0,
    policies
  )
  contextOn(1, () => 1, {}, [], 0, policies)
  contextOn(
    1,
    () => 1,
    {
      realtimeThreadPolicy: {
        priority: anira_thread_priority.ANIRA_THREAD_PRIORITY_REALTIME,
        linuxFifoPriority: 9,
        appleComputationMs: 2.5,
        appleConstraintMs: 5,
        applePeriodMs: 10,
      },
    },
    [],
    0,
    policies
  )
  assert.deepEqual(policies, [
    ['realtime_thread_policy', [48, 2, 0, -3, 0, 0, 0, -2]],
    ['normal_thread_policy', [48, 1, 0, ANIRA_NICE_AUTO, 0, 0, 0, 0]],
    ['realtime_thread_policy', [48, 6, 9, ANIRA_NICE_AUTO, 2.5, 5, 10, 0]],
  ])
})

test('ready() waits for every Worker of the realtime threads', async () => {
  let inLoop = 0
  const context = contextOn(2, () => inLoop)
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(resolved, false, 'no Worker in its loop')
  inLoop = 1
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(resolved, false, 'one of two')
  inLoop = 2
  await ready
  assert.equal(resolved, true)
})

// A context with Workers in both groups (one realtime, two normal): ready() counts them all.
test('ready() waits for the Workers of both thread groups', async () => {
  let inLoop = 0
  const context = contextOn(1, () => inLoop, { realtimeThreads: 1 }, [], 2)
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  inLoop = 2
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(resolved, false, 'two of three')
  inLoop = 3
  await ready
  assert.equal(resolved, true)
})

test('without threads of its own, ready() waits for one thread of the page in its loop', async () => {
  let pageThreads = 0
  const context = contextOn(
    0,
    () => 0,
    { realtimeThreads: 0 },
    [],
    0,
    [],
    () => null,
    () => pageThreads
  )
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(resolved, false, 'no thread runs: a warm-up could not run')
  pageThreads = 1
  await ready
  assert.equal(resolved, true)
  await assert.rejects(
    contextOn(0, () => 0).ready(50),
    /^Error: anira: the inference threads did not start in time: 0 of the thread groups' 0 Workers in their loops, and threads in their loops that take REALTIME work: 0 \(one needed: under realtimeThreads 0 one of the page's own, of ANIRA_THREAD_REALTIME\), after 50 ms$/
  )
})

// Normal threads of their own beside no realtime ones (realtimeThreads 0): the normal Workers in
// their loops take no REALTIME work, so a Hard warm-up could not run yet; one of the page's own
// threads of ANIRA_THREAD_REALTIME in its loop can.
test('normal Workers alone do not make ready(): one thread takes REALTIME work', async () => {
  let inLoop = 0
  let realtimeWork = 0
  const context = contextOn(
    0,
    () => inLoop,
    { realtimeThreads: 0 },
    [],
    2,
    [],
    () => null,
    () => realtimeWork
  )
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  inLoop = 2
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(
    resolved,
    false,
    'both normal Workers in their loops, none takes REALTIME work'
  )
  realtimeWork = 1
  await ready
  assert.equal(resolved, true)
})

// The page's own thread of ANIRA_THREAD_REALTIME in its loop, beside a normal group of its own
// (realtimeThreads 0, normalThreads 1): it is not one of the group's Workers, so ready() waits for
// the normal Worker too.
test("the page's own thread does not stand in for a Worker of the groups", async () => {
  let groupsInLoop = 0
  const context = contextOn(
    0,
    () => groupsInLoop,
    { realtimeThreads: 0 },
    [],
    1,
    [],
    () => null,
    () => 1
  )
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(
    resolved,
    false,
    "the page's thread in its loop, the normal Worker not yet"
  )
  groupsInLoop = 1
  await ready
  assert.equal(resolved, true)
})

// A later context grows a group while ready() waits (a normal group of 2 joins one realtime
// Worker): ready() reads the groups' sizes at each look, so it waits for the new Workers too.
test("ready() reads the groups' sizes at each look", async () => {
  let inLoop = 0
  let normal = 0
  const context = contextOn(
    1,
    () => inLoop,
    { realtimeThreads: 1 },
    [],
    () => normal
  )
  let resolved = false
  const ready = context.ready(2000).then(() => (resolved = true))
  normal = 2
  inLoop = 1
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(
    resolved,
    false,
    'the realtime Worker in its loop, the two normal ones not'
  )
  inLoop = 3
  await ready
  assert.equal(resolved, true)
})

// The context destroyed while ready() waits: the wait ends with an Error, not a poll forever.
test('destroy() ends a waiting ready()', async () => {
  const context = contextOn(2, () => 0)
  const ready = context.ready()
  context.destroy()
  await assert.rejects(
    ready,
    /^Error: anira: the context was destroyed while ready\(\) waited/
  )
})

// The time limit is the caller's: the rejection says how many Workers reached their loops of how
// many, and after how long.
test('ready(timeoutMs) rejects after the limit, saying how many Workers are in their loops', async () => {
  await assert.rejects(
    contextOn(3, () => 1).ready(40),
    /^Error: anira: the inference threads did not start in time: 1 of the thread groups' 3 Workers in their loops, and threads in their loops that take REALTIME work: 1 \(one needed: under realtimeThreads 0 one of the page's own, of ANIRA_THREAD_REALTIME\), after 40 ms$/
  )
})

// A Worker records a failed boot (its module's import, an engine's init) and enters its loop all
// the same: ready() rejects with what it recorded as soon as it is there, whether the other
// Workers are in their loops yet or not, and whatever the count says.
test('ready() rejects with the recorded boot failure as soon as there is one', async () => {
  const MESSAGE =
    'the inference Worker module https://example.org/worker.js failed its boot: the ' +
    "JavaScript engine 'org.example.engine' failed its init: TypeError: network error"
  let failure: string | null = null
  const context = contextOn(
    2,
    () => 0,
    { realtimeThreads: 2 },
    [],
    0,
    [],
    () => failure
  )
  let settled = false
  const ready = context.ready().finally(() => (settled = true))
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(settled, false, 'no Worker in its loop and no failure: still waiting')
  failure = MESSAGE
  await assert.rejects(ready, (error: AniraError) => {
    assert.ok(error instanceof AniraError)
    assert.equal(error.status, anira_status.ANIRA_ERROR_INVALID_STATE)
    assert.equal(error.message, `anira: ${MESSAGE}`)
    return true
  })
  // Every Worker in its loop, one of them failed: rejected too, not resolved.
  await assert.rejects(
    contextOn(
      2,
      () => 2,
      { realtimeThreads: 2 },
      [],
      0,
      [],
      () => MESSAGE
    ).ready(),
    /failed its init: TypeError: network error/
  )
})
