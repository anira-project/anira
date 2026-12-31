// The continuity of an engine call's chunk (D32), the twin of anira::EngineContext::continuity():
// engineContinuity reads anira_engine_ctx.sequence and the ANIRA_ENGINE_CALL_DISCONTINUITY bit of
// its flags, whatever other bits the flags carry.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_ENGINE_CALL_DISCONTINUITY,
  ANIRA_ENGINE_CALL_OWN_EXECUTOR,
} from '../src/abi/enums'
import { anira_engine_ctx } from '../src/abi/layout'
import { engineContinuity, type ScopeEnv } from '../src/registry'

test("an engine call's continuity reads the context's sequence and its break bit", () => {
  const buffer = new ArrayBuffer(256)
  const words = new Uint32Array(buffer)
  const module = {
    HEAPU8: new Uint8Array(buffer),
    HEAPU32: words,
  } as unknown as AbiModule
  const env = { module } as unknown as ScopeEnv
  const ctx = 64
  const f = anira_engine_ctx.fields
  words[(ctx + f.sequence.offset) >>> 2] = 41
  words[(ctx + f.flags.offset) >>> 2] = ANIRA_ENGINE_CALL_OWN_EXECUTOR
  assert.deepEqual(engineContinuity(env, ctx), { sequence: 41, discontinuity: false })
  words[(ctx + f.flags.offset) >>> 2] =
    ANIRA_ENGINE_CALL_OWN_EXECUTOR | ANIRA_ENGINE_CALL_DISCONTINUITY
  assert.deepEqual(engineContinuity(env, ctx), { sequence: 41, discontinuity: true })
})
