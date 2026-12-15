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
// handle. A stand-in module with the few exports the contract calls.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_DRIVER_RATIO_AUTO,
  anira_edge_class,
  anira_status,
  anira_variant_state,
} from '../src/abi/enums'
import { ContractHandle } from '../src/ContractHandle'

const fakes = () => {
  const costs: [number, number][] = []
  const states: [number, number][] = []
  const ratios: [number, number][] = []
  const buffer = new ArrayBuffer(1 << 16)
  const u8 = new Uint8Array(buffer)
  let sp = buffer.byteLength
  const module = {
    HEAPU8: u8,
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
    _anira_contract_destroy: () => {},
  }
  return { abi: new AniraBindings(module as unknown as AbiModule), costs, states, ratios }
}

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
