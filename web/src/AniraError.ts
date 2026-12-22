/**
 * A failed anira status and the message of its `anira_error` (or the status text), the web twin
 * of `anira::Error`: the same `status` field.
 */
export class AniraError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'AniraError'
    this.status = status
  }
}

/**
 * A thrown value as one line of text: an Error's message, after its name unless that is the plain
 * `Error` ("TypeError: Failed to fetch", "AbortError: ..."), else `String(error)`.
 */
export const errorText = (error: unknown): string =>
  error instanceof Error
    ? error.name === 'Error'
      ? error.message
      : `${error.name}: ${error.message}`
    : String(error)
