// The edge cost of a contract on the web (src/ContractHandle.ts), anira::Hard::edge_cost's twin:
// HardContractOptions.edgeCost reaches anira_contract_set_edge_cost with the class as given, a
// contract that leaves it out keeps the library's default, no limit (the setter is never called),
// and ContractHandle.edgeCost sets it on a handle afterwards, undefined restoring no limit
// (ANIRA_EDGE_UNKNOWN to the C entry). The state of a variant switch, anira::Hard::variant_state's
// twin, the same way: HardContractOptions.variantState reaches
// anira_contract_hard_set_variant_state as given, a contract that leaves it out keeps the
// library's default, fresh (the setter is never called), and ContractHandle.hardVariantState
// sets it on a handle. The driver ratio, anira::Hard::driver_ratio's twin, too: left out it stays
// ANIRA_DRIVER_RATIO_AUTO (the setter is never called), given it reaches
// anira_contract_hard_set_driver_ratio as given, and ContractHandle.hardDriverRatio sets it on a
// handle. The driver's wait, anira::Hard::driver_wait's twin, likewise: left out it stays the
// module's default, ANIRA_WAIT_SPIN_BACKOFF (the setter is never called), given it reaches
// anira_contract_hard_set_driver_wait as given, and ContractHandle.hardDriverWait sets it on a
// handle. The execution, anira::Hard::execution's twin, likewise: left out it stays the library's
// default, ANIRA_EXECUTION_AUTO (the setter is never called), each of the four values reaches
// anira_contract_hard_set_execution as given, and ContractHandle.hardExecution sets it on a
// handle. The quantum of the range, anira::Hard::host_block_quantum's twin, likewise: left out
// none is declared (the setter is never called), given it reaches
// anira_contract_hard_set_host_block_quantum as given, ContractHandle.hardHostBlockQuantum sets it
// on a handle, and hardHostBlocks sets it after the blocks when it is given, as the four-argument
// anira::ContractHandle::hard_host_blocks does. An Async contract, anira::Async's twin:
// ContractHandle.async reaches the deadline's setter only when it is given and the policy's always,
// asyncDeadline and asyncPolicy set them on a handle, and async() reads the contract back into
// options that mint an equal contract (anira::ContractHandle::async()); on a Hard contract each
// throws WRONG_CONTRACT. The host's limit on one inference, anira::Async::window_max's twin, the
// same way: left out, no limit (the setter is never called), given, it reaches
// anira_contract_async_set_window_max as a 64-bit integer, undefined restores ANIRA_UNBOUNDED,
// and a fractional one throws INVALID_ARGUMENT before the C entry. The scheduling class, common to
// both kinds as the edge cost: left out, AUTO (the setter is never called), given, it reaches
// anira_contract_set_scheduling, async() reads it back, and a Hard contract refuses NORMAL with
// CONFIG. A stand-in module with the few exports the contract calls.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_DRIVER_RATIO_AUTO,
  anira_edge_class,
  anira_execution,
  anira_late_policy,
  anira_scheduling,
  anira_status,
  anira_variant_state,
  anira_wait_strategy,
} from '../src/abi/enums'
import { AniraError } from '../src/AniraError'
import { ContractHandle } from '../src/ContractHandle'

const fakes = () => {
  const costs: [number, number][] = []
  const states: [number, number][] = []
  const ratios: [number, number][] = []
  const waits: [number, number][] = []
  const executions: [number, number][] = []
  const calls: string[] = []
  const destroyed: number[] = []
  // The host blocks the stand-in stores (min, max, rate), as anira_contract_create_hard does.
  const blocks = [0, 0, 0]
  // The Async contract the stand-in stores (handle 78; 77 is the Hard one), with the library's
  // defaults and its rules: the Async entries are WRONG_CONTRACT on the Hard handle, an on_late
  // the enum does not name INVALID_ARGUMENT; the edge cost is common to both kinds.
  const HARD = 77
  const ASYNC = 78
  const asyncFields = {
    deadlineMs: -1,
    onLate: 0,
    parallel: 0,
    maxTickets: 0,
    windowMax: -1n,
    hostBlockMax: 0n,
  }
  const edgeCosts = new Map<number, number>()
  // The scheduling pair per handle, with the library's rule: AUTO takes 0, REALTIME a priority from
  // 1 to 99, NORMAL a nice value from -20 to 19 and only on the Async handle (CONFIG on the Hard
  // one); a refusal leaves the pair.
  const schedulings = new Map<number, { policy: number; value: number }>()
  const auto = { policy: anira_scheduling.ANIRA_SCHEDULING_AUTO, value: 0 }
  const buffer = new ArrayBuffer(1 << 16)
  const u8 = new Uint8Array(buffer)
  let sp = buffer.byteLength
  const module = {
    HEAPU8: u8,
    HEAP32: new Int32Array(buffer),
    HEAPU32: new Uint32Array(buffer),
    HEAPF64: new Float64Array(buffer),
    HEAP64: new BigInt64Array(buffer),
    stackSave: () => sp,
    stackRestore: (value: number) => {
      sp = value
    },
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~7),
    UTF8ToString: () => '',
    _anira_status_string: () => 0,
    _anira_contract_create_hard: (
      min: number,
      max: number,
      rate: number,
      out: number
    ) => {
      blocks.splice(0, 3, min, max, rate)
      module.HEAPU32[out >>> 2] = 77
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_budget: () => anira_status.ANIRA_OK,
    _anira_contract_hard_set_warmup: () => anira_status.ANIRA_OK,
    _anira_contract_set_edge_cost: (contract: number, worstAllowed: number) => {
      costs.push([contract, worstAllowed])
      edgeCosts.set(contract, worstAllowed)
      return anira_status.ANIRA_OK
    },
    _anira_contract_edge_cost: (contract: number) =>
      edgeCosts.get(contract) ?? anira_edge_class.ANIRA_EDGE_UNKNOWN,
    _anira_contract_set_scheduling: (contract: number, policy: number, value: number) => {
      calls.push(`scheduling ${contract} ${policy} ${value}`)
      const legal =
        (policy === anira_scheduling.ANIRA_SCHEDULING_AUTO && value === 0) ||
        (policy === anira_scheduling.ANIRA_SCHEDULING_REALTIME &&
          value >= 1 &&
          value <= 99) ||
        (policy === anira_scheduling.ANIRA_SCHEDULING_NORMAL &&
          value >= -20 &&
          value <= 19)
      if (policy === anira_scheduling.ANIRA_SCHEDULING_NORMAL && contract === HARD)
        return anira_status.ANIRA_ERROR_CONFIG
      if (!legal) return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      schedulings.set(contract, { policy, value })
      return anira_status.ANIRA_OK
    },
    _anira_contract_scheduling: (contract: number, policy: number, value: number) => {
      const stored = schedulings.get(contract) ?? auto
      module.HEAPU32[policy >>> 2] = stored.policy
      module.HEAP32[value >>> 2] = stored.value
      return anira_status.ANIRA_OK
    },
    // Each create is a fresh contract on the one handle: the defaults again.
    _anira_contract_create_async: (out: number) => {
      Object.assign(asyncFields, {
        deadlineMs: -1,
        onLate: 0,
        parallel: 0,
        maxTickets: 0,
        windowMax: -1n,
        hostBlockMax: 0n,
      })
      edgeCosts.delete(ASYNC)
      schedulings.delete(ASYNC)
      module.HEAPU32[out >>> 2] = ASYNC
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_set_deadline: (contract: number, deadlineMs: number) => {
      calls.push(`deadline ${contract} ${deadlineMs}`)
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      // The library's rule: finite and at most the range of a 64-bit count of nanoseconds.
      if (!Number.isFinite(deadlineMs) || deadlineMs > 9223372036854) {
        return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      }
      asyncFields.deadlineMs = deadlineMs
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_set_policy: (
      contract: number,
      onLate: number,
      parallel: number,
      maxTickets: number
    ) => {
      calls.push(`policy ${contract} ${onLate} ${parallel} ${maxTickets}`)
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      if (onLate !== 0 && onLate !== 1) return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      Object.assign(asyncFields, { onLate, parallel, maxTickets })
      return anira_status.ANIRA_OK
    },
    // The library's rule: a positive count up to 2^53 - 1, or ANIRA_UNBOUNDED (-1).
    _anira_contract_async_set_window_max: (contract: number, windowMax: bigint) => {
      calls.push(`window_max ${contract} ${windowMax}`)
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      if ((windowMax <= 0n && windowMax !== -1n) || windowMax > 9007199254740991n)
        return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      asyncFields.windowMax = windowMax
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_window_max: (contract: number, windowMax: number) => {
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      module.HEAP64[windowMax >>> 3] = asyncFields.windowMax
      return anira_status.ANIRA_OK
    },
    // The library's rule: a count up to 2^53 - 1, 0 for none.
    _anira_contract_async_set_host_block_max: (
      contract: number,
      hostBlockMax: bigint
    ) => {
      calls.push(`host_block_max ${contract} ${hostBlockMax}`)
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      if (hostBlockMax < 0n || hostBlockMax > 9007199254740991n)
        return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      asyncFields.hostBlockMax = hostBlockMax
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_host_block_max: (contract: number, hostBlockMax: number) => {
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      module.HEAP64[hostBlockMax >>> 3] = asyncFields.hostBlockMax
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_deadline: (contract: number, deadlineMs: number) => {
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      module.HEAPF64[deadlineMs >>> 3] = asyncFields.deadlineMs
      return anira_status.ANIRA_OK
    },
    _anira_contract_async_policy: (
      contract: number,
      onLate: number,
      parallel: number,
      maxTickets: number
    ) => {
      if (contract !== ASYNC) return anira_status.ANIRA_ERROR_WRONG_CONTRACT
      module.HEAPU32[onLate >>> 2] = asyncFields.onLate
      module.HEAPU32[parallel >>> 2] = asyncFields.parallel
      module.HEAPU32[maxTickets >>> 2] = asyncFields.maxTickets
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_variant_state: (contract: number, state: number) => {
      states.push([contract, state])
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_driver_ratio: (contract: number, ratio: number) => {
      ratios.push([contract, ratio])
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_driver_wait: (contract: number, wait: number) => {
      waits.push([contract, wait])
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_execution: (contract: number, execution: number) => {
      executions.push([contract, execution])
      return anira_status.ANIRA_OK
    },
    _anira_contract_hard_set_host_blocks: (
      contract: number,
      min: number,
      max: number,
      rate: number
    ) => {
      calls.push(`blocks ${contract} ${min} ${max} ${rate}`)
      blocks.splice(0, 3, min, max, rate)
      return anira_status.ANIRA_OK
    },
    // The library's rule: a quantum that is not finite, or below 0, is refused.
    _anira_contract_hard_set_host_block_quantum: (contract: number, quantum: number) => {
      calls.push(`quantum ${contract} ${quantum}`)
      return Number.isFinite(quantum) && quantum >= 0
        ? anira_status.ANIRA_OK
        : anira_status.ANIRA_ERROR_INVALID_ARGUMENT
    },
    _anira_contract_hard_host_blocks: (
      _contract: number,
      min: number,
      max: number,
      rate: number
    ) => {
      module.HEAPF64[min >>> 3] = blocks[0]
      module.HEAPF64[max >>> 3] = blocks[1]
      module.HEAPF64[rate >>> 3] = blocks[2]
      return anira_status.ANIRA_OK
    },
    _anira_contract_destroy: (contract: number) => {
      destroyed.push(contract)
    },
  }
  return {
    abi: new AniraBindings(module as unknown as AbiModule),
    HARD,
    ASYNC,
    destroyed,
    costs,
    states,
    ratios,
    waits,
    executions,
    calls,
  }
}

test("a Hard contract's host block quantum reaches the setter; left out, none is declared", () => {
  const { abi, calls } = fakes()
  const options = {
    hostBlockMin: 1 / 2048,
    hostBlockMax: 512 / 2048,
    hostRate: 48000 / 2048,
  }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(calls, [], 'no quantum: the setter is not called')

  const contract = ContractHandle.hard(
    { abi },
    { ...options, hostBlockQuantum: 1 / 2048 }
  )
  assert.deepEqual(calls, [`quantum 77 ${1 / 2048}`])
  assert.equal(contract.hardHostBlockQuantum(0), contract)
  assert.deepEqual(calls[1], 'quantum 77 0')
  assert.equal(contract.hardHostBlocks(1, 512, 48000), contract)
  assert.deepEqual(
    calls.slice(2),
    ['blocks 77 1 512 48000'],
    'without a quantum: the blocks alone'
  )
  contract.hardHostBlocks(32, 64, 48000, 64)
  assert.deepEqual(
    calls.slice(3),
    ['blocks 77 32 64 48000', 'quantum 77 64'],
    'with a quantum: the blocks, then the quantum, which may be as wide as the range'
  )
  assert.throws(() => contract.hardHostBlocks(1, 2, 44100, -4), AniraError)
  assert.deepEqual(
    calls.slice(5),
    ['blocks 77 1 2 44100', 'quantum 77 -4', 'blocks 77 32 64 48000'],
    'a refused quantum puts the blocks back: the four-argument form is atomic'
  )
  contract.destroy()
})

test("a Hard contract's execution reaches the setter; left out, AUTO stays", () => {
  const { abi, executions } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(executions, [], 'no execution: the setter is not called, AUTO stays')
  assert.equal(
    anira_execution.ANIRA_EXECUTION_AUTO,
    0,
    "the library's default, the C enum's zero"
  )

  const values = [
    anira_execution.ANIRA_EXECUTION_WORKER,
    anira_execution.ANIRA_EXECUTION_INLINE,
    anira_execution.ANIRA_EXECUTION_AUTO,
    anira_execution.ANIRA_EXECUTION_HYBRID,
  ]
  for (const execution of values) {
    ContractHandle.hard({ abi }, { ...options, execution }).destroy()
  }
  assert.deepEqual(
    executions,
    values.map((execution) => [77, execution]),
    'each of the four values as given'
  )
  const contract = ContractHandle.hard({ abi }, options)
  assert.equal(contract.hardExecution(anira_execution.ANIRA_EXECUTION_INLINE), contract)
  assert.deepEqual(executions[4], [77, anira_execution.ANIRA_EXECUTION_INLINE])
  contract.destroy()
})

test("a Hard contract's driver ratio reaches the setter; left out, AUTO stays", () => {
  const { abi, ratios } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(ratios, [], 'no driver ratio: the setter is not called')
  assert.equal(ANIRA_DRIVER_RATIO_AUTO, -1, "the library's default, as the C define")

  const contract = ContractHandle.hard({ abi }, { ...options, driverRatio: 0.5 })
  assert.deepEqual(ratios, [[77, 0.5]])
  assert.equal(contract.hardDriverRatio(ANIRA_DRIVER_RATIO_AUTO), contract)
  assert.deepEqual(ratios[1], [77, ANIRA_DRIVER_RATIO_AUTO])
  contract.destroy()
})

test("a Hard contract's driver wait reaches the setter; left out, the module's default stays", () => {
  const { abi, waits } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(
    waits,
    [],
    'no driver wait: the setter is not called, SPIN_BACKOFF stays'
  )

  const contract = ContractHandle.hard(
    { abi },
    { ...options, driverWait: anira_wait_strategy.ANIRA_WAIT_BLOCKING }
  )
  assert.deepEqual(waits, [[77, anira_wait_strategy.ANIRA_WAIT_BLOCKING]])
  assert.equal(
    contract.hardDriverWait(anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF),
    contract
  )
  assert.deepEqual(waits[1], [77, anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF])
  contract.destroy()
})

test("a Hard contract's variant state reaches the setter; left out, fresh stays", () => {
  const { abi, states } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(states, [], 'no variant state: the setter is not called')
  assert.equal(anira_variant_state.ANIRA_VARIANT_STATE_FRESH, 0, "the library's default")

  const contract = ContractHandle.hard(
    { abi },
    { ...options, variantState: anira_variant_state.ANIRA_VARIANT_STATE_KEEP }
  )
  assert.deepEqual(states, [[77, anira_variant_state.ANIRA_VARIANT_STATE_KEEP]])
  assert.equal(
    contract.hardVariantState(anira_variant_state.ANIRA_VARIANT_STATE_FRESH),
    contract
  )
  assert.deepEqual(states[1], [77, anira_variant_state.ANIRA_VARIANT_STATE_FRESH])
  contract.destroy()
})

test("a Hard contract's edge cost reaches the setter; left out, no limit stays", () => {
  const { abi, costs } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(costs, [], 'no edge cost: the setter is not called')

  const contract = ContractHandle.hard(
    { abi },
    { ...options, edgeCost: anira_edge_class.ANIRA_EDGE_COPY }
  )
  assert.deepEqual(costs, [[77, anira_edge_class.ANIRA_EDGE_COPY]])
  assert.equal(contract.edgeCost(anira_edge_class.ANIRA_EDGE_ZERO_COPY), contract)
  assert.deepEqual(costs[1], [77, anira_edge_class.ANIRA_EDGE_ZERO_COPY])
  contract.edgeCost(undefined)
  assert.deepEqual(
    costs[2],
    [77, anira_edge_class.ANIRA_EDGE_UNKNOWN],
    'undefined: no limit'
  )
  contract.destroy()
})

test("an Async contract's fields reach the setters; left out, the library's defaults stay", () => {
  const { abi, calls, costs, ASYNC } = fakes()
  ContractHandle.async({ abi }).destroy()
  assert.deepEqual(
    calls,
    [`policy ${ASYNC} 0 0 0`],
    'no deadline: its setter is not called; FINISH and auto parallel and max_tickets'
  )
  assert.deepEqual(costs, [], 'no edge cost: the setter is not called')

  const contract = ContractHandle.async(
    { abi },
    {
      deadlineMs: 16.6,
      onLate: anira_late_policy.ANIRA_LATE_DROP,
      parallel: 2,
      maxTickets: 3,
      windowMax: 48000,
      hostBlockMax: 1024,
      edgeCost: anira_edge_class.ANIRA_EDGE_COPY,
    }
  )
  assert.deepEqual(calls.slice(1), [
    `deadline ${ASYNC} 16.6`,
    `policy ${ASYNC} ${anira_late_policy.ANIRA_LATE_DROP} 2 3`,
    `window_max ${ASYNC} 48000`,
    `host_block_max ${ASYNC} 1024`,
  ])
  assert.deepEqual(costs, [[ASYNC, anira_edge_class.ANIRA_EDGE_COPY]])
  assert.equal(contract.asyncDeadline(undefined), contract)
  assert.equal(calls[5], `deadline ${ASYNC} -1`, 'undefined: none')
  assert.equal(contract.asyncPolicy(anira_late_policy.ANIRA_LATE_FINISH, 1, 4), contract)
  assert.equal(calls[6], `policy ${ASYNC} ${anira_late_policy.ANIRA_LATE_FINISH} 1 4`)
  assert.equal(contract.asyncWindowMax(undefined), contract)
  assert.equal(calls[7], `window_max ${ASYNC} -1`, 'undefined: no limit, ANIRA_UNBOUNDED')
  assert.equal(contract.asyncHostBlockMax(undefined), contract)
  assert.equal(calls[8], `host_block_max ${ASYNC} 0`, 'undefined: none, 0')
  for (const refused of [0, -1, 1.5, Number.MAX_SAFE_INTEGER + 2]) {
    assert.throws(
      () => contract.asyncHostBlockMax(refused),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
      `host_block_max ${refused}`
    )
  }
  assert.deepEqual(
    calls.slice(9),
    [`host_block_max ${ASYNC} -1`, `host_block_max ${ASYNC} -1`],
    'a maximum not above 0 reaches the C entry as -1, which refuses it; no BigInt holds the rest'
  )
  contract.destroy()
})

test('an Async contract reads back into its options, and minting them gives an equal contract', () => {
  const { abi } = fakes()
  const options = {
    deadlineMs: 33.3,
    onLate: anira_late_policy.ANIRA_LATE_DROP,
    parallel: 2,
    maxTickets: 3,
    windowMax: 4096,
    hostBlockMax: 1024,
    edgeCost: anira_edge_class.ANIRA_EDGE_ZERO_COPY,
    scheduling: { policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: -5 },
  }
  const contract = ContractHandle.async({ abi }, options)
  const back = contract.async()
  assert.deepEqual(back, options)
  contract.destroy()
  const again = ContractHandle.async({ abi }, back)
  assert.deepEqual(again.async(), options, 'minted from the read-back: the same contract')
  again.destroy()

  // The defaults read back with every field present: none and no limit as undefined, auto as 0.
  const offline = ContractHandle.async({ abi })
  assert.deepEqual(offline.async(), {
    deadlineMs: undefined,
    onLate: anira_late_policy.ANIRA_LATE_FINISH,
    parallel: 0,
    maxTickets: 0,
    windowMax: undefined,
    hostBlockMax: undefined,
    edgeCost: undefined,
    scheduling: { policy: anira_scheduling.ANIRA_SCHEDULING_AUTO, value: 0 },
  })
  offline.destroy()
})

// The scheduling class, anira::Hard::scheduling's and anira::Async::scheduling's twin: left out
// it stays AUTO (the setter is never called), given it reaches anira_contract_set_scheduling as
// given, ContractHandle.scheduling sets it on a handle of either kind, and a Hard contract refuses
// NORMAL with CONFIG (a Hard handler is always REALTIME), destroying the handle it made.
test("a contract's scheduling reaches the setter; left out, AUTO stays; a Hard contract refuses NORMAL", () => {
  const { abi, calls, destroyed, HARD, ASYNC } = fakes()
  const options = { hostBlockMin: 128, hostRate: 48000, budgetMs: 2 }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(calls, [], 'no scheduling: the setter is not called')

  const realtime = { policy: anira_scheduling.ANIRA_SCHEDULING_REALTIME, value: 60 }
  const hard = ContractHandle.hard({ abi }, { ...options, scheduling: realtime })
  assert.deepEqual(calls, [
    `scheduling ${HARD} ${anira_scheduling.ANIRA_SCHEDULING_REALTIME} 60`,
  ])
  assert.equal(
    hard.scheduling({ policy: anira_scheduling.ANIRA_SCHEDULING_AUTO, value: 0 }),
    hard
  )
  const config = (call: () => unknown) =>
    assert.throws(
      call,
      (error: unknown) =>
        error instanceof AniraError && error.status === anira_status.ANIRA_ERROR_CONFIG
    )
  config(() =>
    hard.scheduling({ policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: 0 })
  )
  hard.destroy()
  const before = destroyed.length
  config(() =>
    ContractHandle.hard(
      { abi },
      {
        ...options,
        scheduling: { policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: 0 },
      }
    )
  )
  assert.deepEqual(
    destroyed.slice(before),
    [HARD],
    'no handle leaks from a refused field'
  )
  assert.throws(
    () =>
      ContractHandle.hard(
        { abi },
        { ...options, scheduling: { ...realtime, value: 100 } }
      ),
    (error: unknown) =>
      error instanceof AniraError &&
      error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
    'a priority above 99'
  )

  const normal = { policy: anira_scheduling.ANIRA_SCHEDULING_NORMAL, value: 5 }
  const async = ContractHandle.async({ abi }, { scheduling: normal })
  assert.deepEqual(async.async().scheduling, normal)
  assert.equal(async.scheduling(realtime), async)
  assert.deepEqual(async.async().scheduling, realtime)
  assert.equal(calls[calls.length - 1], `scheduling ${ASYNC} ${realtime.policy} 60`)
  async.destroy()
})

test("an Async contract's read-back and setters on a Hard contract throw WRONG_CONTRACT", () => {
  const { abi } = fakes()
  const hard = ContractHandle.hard({ abi }, { hostBlockMin: 128, hostRate: 48000 })
  const wrong = (call: () => unknown) =>
    assert.throws(
      call,
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_WRONG_CONTRACT
    )
  wrong(() => hard.async())
  wrong(() => hard.asyncDeadline(5))
  wrong(() => hard.asyncPolicy(anira_late_policy.ANIRA_LATE_FINISH, 0, 0))
  wrong(() => hard.asyncWindowMax(4096))
  hard.destroy()
})

test('an Async contract whose field is refused throws and destroys the handle it made', () => {
  const { abi, destroyed, ASYNC } = fakes()
  assert.throws(
    () => ContractHandle.async({ abi }, { onLate: 7 }),
    (error: unknown) =>
      error instanceof AniraError &&
      error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
  )
  assert.deepEqual(destroyed, [ASYNC], 'no handle leaks from a refused field')
})

test('an Async deadline past the bound, NaN or infinite throws INVALID_ARGUMENT and leaves the stored one', () => {
  const { abi, destroyed, ASYNC } = fakes()
  const invalid = (call: () => unknown) =>
    assert.throws(
      call,
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
    )
  invalid(() => ContractHandle.async({ abi }, { deadlineMs: 1e13 }))
  assert.deepEqual(destroyed, [ASYNC], 'the refused contract is destroyed')
  const contract = ContractHandle.async({ abi }, { deadlineMs: 40 })
  invalid(() => contract.asyncDeadline(Number.NaN))
  invalid(() => contract.asyncDeadline(Number.POSITIVE_INFINITY))
  invalid(() => contract.asyncDeadline(9223372036855))
  assert.equal(contract.async().deadlineMs, 40, 'the refusals left the deadline')
  assert.equal(
    contract.asyncDeadline(9223372036854),
    contract,
    'the bound itself is taken'
  )
  contract.destroy()
})

test('an Async window_max of 0, below 0 or fractional throws INVALID_ARGUMENT and leaves the stored one', () => {
  const { abi, calls, destroyed, ASYNC } = fakes()
  const invalid = (call: () => unknown) =>
    assert.throws(
      call,
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
    )
  invalid(() => ContractHandle.async({ abi }, { windowMax: 0 }))
  assert.deepEqual(destroyed, [ASYNC], 'the refused contract is destroyed')
  const contract = ContractHandle.async({ abi }, { windowMax: 512 })
  invalid(() => contract.asyncWindowMax(-3))
  // No limit is spelled undefined: -1 (ANIRA_UNBOUNDED as a number) is refused like 0, and
  // reaches the C entry as 0.
  invalid(() => contract.asyncWindowMax(-1))
  assert.equal(calls[calls.length - 1], `window_max ${ASYNC} 0`)
  const before = calls.length
  invalid(() => contract.asyncWindowMax(1.5))
  invalid(() => contract.asyncWindowMax(Number.NaN))
  // Past Number.MAX_SAFE_INTEGER a number is no exact integer, and 2^64 + 4096 would wrap to 4096
  // at the i64 boundary: refused before the C entry.
  invalid(() => contract.asyncWindowMax(2 ** 53))
  invalid(() => contract.asyncWindowMax(2 ** 64 + 4096))
  assert.equal(
    calls.length,
    before,
    'a fractional, NaN or unsafe limit never reaches the C entry'
  )
  assert.equal(contract.async().windowMax, 512, 'the refusals left the limit')
  // The bound itself is taken, and reads back exactly, so it mints again.
  contract.asyncWindowMax(Number.MAX_SAFE_INTEGER)
  const largest = contract.async()
  assert.equal(largest.windowMax, Number.MAX_SAFE_INTEGER)
  const again = ContractHandle.async({ abi }, largest)
  assert.equal(again.async().windowMax, Number.MAX_SAFE_INTEGER)
  again.destroy()
  contract.destroy()
})
