import { anira_status } from './abi/enums'
import { AniraError } from './AniraError'

/**
 * Throw an `AniraError` (`ANIRA_ERROR_NOT_SUPPORTED`) when `scope` is a page that is not
 * cross-origin isolated (`crossOriginIsolated` is false): anira shares its memory with its
 * Workers and its audio worklet, which a browser allows only on such a page. Where the property
 * is undefined (Node, which has no such notion) nothing is checked. `Anira.create` calls it first.
 */
export const requireCrossOriginIsolation = (
  scope: { crossOriginIsolated?: boolean } = globalThis as {
    crossOriginIsolated?: boolean
  }
): void => {
  if (scope.crossOriginIsolated !== false) return
  throw new AniraError(
    anira_status.ANIRA_ERROR_NOT_SUPPORTED,
    'anira: Anira.create: this page is not cross-origin isolated (crossOriginIsolated is ' +
      'false), and anira shares its memory with its Workers and its audio worklet, which ' +
      'a browser allows only on such a page. Serve the page with the headers ' +
      'Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: ' +
      'require-corp. On a host that cannot set headers (GitHub Pages) register ' +
      'coi-serviceworker; Safari does not support COEP credentialless, which ' +
      'coi-serviceworker sends by default to every browser but Chrome and Firefox, so ' +
      'configure it for require-corp before it loads: ' +
      'window.coi = { coepCredentialless: () => false }'
  )
}
