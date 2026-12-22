/**
 * A thrown value as one line of text: an Error's message, after its name unless that is the plain
 * `Error` ("TypeError: Failed to fetch", "AbortError: ..."), else `String(error)`.
 *
 * The bootstrap of an inference Worker (`anira_em_js_boot_worker` in
 * src/platform/emscripten/em_worker.cpp, an EM_JS body that cannot import this module) renders
 * the error of a failed boot the same way, so a recorded boot failure and the registry's
 * messages read alike: change the two together.
 */
export const errorText = (error: unknown): string =>
  error instanceof Error
    ? error.name === 'Error'
      ? error.message
      : `${error.name}: ${error.message}`
    : String(error)
