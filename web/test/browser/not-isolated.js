// A page the test server serves without the COOP/COEP headers (run.mjs), so it is not
// cross-origin isolated: Anira.create refuses it at once with an AniraError that says what the
// page needs (the two headers, coi-serviceworker where a host cannot set them, require-corp for
// Safari), before it makes the module's shared memory, whose first message to a Worker a browser
// would refuse later (Safari: "DataCloneError: The object can not be cloned"). The verdict is
// window.anira_test_result.
import { Anira, AniraError, anira_status } from '../../dist/index.js'

const run = async () => {
  const checks = []
  const check = (ok, what) => checks.push({ ok: Boolean(ok), what })
  check(globalThis.crossOriginIsolated === false, 'the page is not cross-origin isolated')
  let error = null
  try {
    await Anira.create()
  } catch (thrown) {
    error = thrown
  }
  const message = error?.message ?? ''
  check(
    error instanceof AniraError &&
      error.status === anira_status.ANIRA_ERROR_NOT_SUPPORTED,
    `Anira.create refuses with an AniraError, ANIRA_ERROR_NOT_SUPPORTED (${error ?? 'created'})`
  )
  check(
    message.includes('not cross-origin isolated') &&
      message.includes('Cross-Origin-Opener-Policy: same-origin') &&
      message.includes('Cross-Origin-Embedder-Policy: require-corp') &&
      message.includes('coi-serviceworker') &&
      message.includes('window.coi = { coepCredentialless: () => false }'),
    'the message names the headers, coi-serviceworker and its configuration for Safari'
  )
  return { checks }
}

run()
  .then((result) => (window.anira_test_result = result))
  .catch(
    (error) => (window.anira_test_result = { error: `${error}\n${error?.stack ?? ''}` })
  )
