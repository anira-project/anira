// Anira.create's first step (src/isolation.ts): a page that is not cross-origin isolated
// (crossOriginIsolated false) is refused with an AniraError that says what the page needs; where
// the property is undefined (Node, a scope without the notion) or true nothing is checked.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { anira_status } from '../src/abi/enums'
import { AniraError } from '../src/AniraError'
import { requireCrossOriginIsolation } from '../src/isolation'

test('a scope without crossOriginIsolated is not checked', () => {
  assert.doesNotThrow(() => requireCrossOriginIsolation({}))
  assert.equal(
    (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated,
    undefined
  )
  assert.doesNotThrow(() => requireCrossOriginIsolation(), 'Node: the default scope')
})

test('an isolated page passes', () => {
  assert.doesNotThrow(() => requireCrossOriginIsolation({ crossOriginIsolated: true }))
})

test('a page that is not isolated is refused with ANIRA_ERROR_NOT_SUPPORTED, naming the remedy', () => {
  assert.throws(
    () => requireCrossOriginIsolation({ crossOriginIsolated: false }),
    (error: unknown) => {
      assert.ok(error instanceof AniraError)
      assert.equal(error.status, anira_status.ANIRA_ERROR_NOT_SUPPORTED)
      for (const part of [
        'not cross-origin isolated',
        'Cross-Origin-Opener-Policy: same-origin',
        'Cross-Origin-Embedder-Policy: require-corp',
        'coi-serviceworker',
        'window.coi = { coepCredentialless: () => false }',
      ]) {
        assert.ok(error.message.includes(part), part)
      }
      return true
    }
  )
})
