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
// handle. The step between two blocks of the range, anira::Hard::host_block_step's twin,
// likewise: left out none is declared (the setter is never called), given it reaches
// anira_contract_hard_set_host_block_step as given, ContractHandle.hardHostBlockStep sets it on a
// handle, and hardHostBlocks sets it after the blocks when it is given, as the four-argument
// anira::ContractHandle::hard_host_blocks does. A stand-in module with the few exports the
// contract calls.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_DRIVER_RATIO_AUTO,
  anira_edge_class,
  anira_execution,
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
  // The host blocks the stand-in stores (min, max, rate), as anira_contract_create_hard does.
  const blocks = [0, 0, 0]
  const buffer = new ArrayBuffer(1 << 16)
  const u8 = new Uint8Array(buffer)
  let sp = buffer.byteLength
  const module = {
    HEAPU8: u8,
    HEAPU32: new Uint32Array(buffer),
    HEAPF64: new Float64Array(buffer),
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
    // The library's rule: a step wider than a stored range is refused.
    _anira_contract_hard_set_host_block_step: (contract: number, step: number) => {
      calls.push(`step ${contract} ${step}`)
      return blocks[0] < blocks[1] && step > blocks[1] - blocks[0]
        ? anira_status.ANIRA_ERROR_INVALID_ARGUMENT
        : anira_status.ANIRA_OK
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
    _anira_contract_destroy: () => {},
  }
  return {
    abi: new AniraBindings(module as unknown as AbiModule),
    costs,
    states,
    ratios,
    waits,
    executions,
    calls,
  }
}

test("a Hard contract's host block step reaches the setter; left out, none is declared", () => {
  const { abi, calls } = fakes()
  const options = {
    hostBlockMin: 1 / 2048,
    hostBlockMax: 512 / 2048,
    hostRate: 48000 / 2048,
  }
  ContractHandle.hard({ abi }, options).destroy()
  assert.deepEqual(calls, [], 'no step: the setter is not called')

  const contract = ContractHandle.hard({ abi }, { ...options, hostBlockStep: 1 / 2048 })
  assert.deepEqual(calls, [`step 77 ${1 / 2048}`])
  assert.equal(contract.hardHostBlockStep(0), contract)
  assert.deepEqual(calls[1], 'step 77 0')
  assert.equal(contract.hardHostBlocks(1, 512, 48000), contract)
  assert.deepEqual(
    calls.slice(2),
    ['blocks 77 1 512 48000'],
    'without a step: the blocks alone'
  )
  contract.hardHostBlocks(64, 512, 48000, 64)
  assert.deepEqual(
    calls.slice(3),
    ['blocks 77 64 512 48000', 'step 77 64'],
    'with a step: the blocks, then the step'
  )
  assert.throws(() => contract.hardHostBlocks(1, 2, 44100, 4), AniraError)
  assert.deepEqual(
    calls.slice(5),
    ['blocks 77 1 2 44100', 'step 77 4', 'blocks 77 64 512 48000'],
    'a refused step puts the blocks back: the four-argument form is atomic'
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
