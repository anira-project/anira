// Every download the package makes goes through here: a model config's and a contract's JSON
// (`ModelConfig.fromUrl`, `ContractHandle.fromUrl`), the model files `ModelConfig` attaches, and
// the ONNX Runtime Web engine's model (fetched in its init, or synchronously at a Worker's load).
// The retry policy is `download`'s; its numbers live here, in the user guides and in the
// CHANGELOG, and the callers' TSDoc points to the guide.
import { errorText } from './errorText'
import type { Fetcher } from './ModelConfig'

/**
 * How a download speaks: `label` starts every message of it ("anira", "onnxruntime-web"), and
 * `warn` writes a retry's warning, one line, one record (`logWarning(abi)`, log.ts).
 */
export type DownloadLog = { label: string; warn: (message: string) => void }

/** The waits before the second, third and fourth attempt of a download, in milliseconds. */
export const DOWNLOAD_RETRY_DELAYS_MS: readonly number[] = [500, 1000, 2000]

/** Whether a failed status is worth another attempt: 408, 429 and every 5xx. */
const transient = (status: number): boolean =>
  status === 408 || status === 429 || (status >= 500 && status <= 599)

/** The Error of a status no other attempt can change. */
const finalStatus = (log: DownloadLog, href: string, status: number): Error =>
  new Error(`${log.label}: fetching ${href} failed: HTTP ${status}`)

/**
 * After failed attempt `attempt` of `delaysMs.length + 1`: the wait before the next one, warned
 * once through `log.warn`; past the last, the Error naming the URL, the attempts and the last
 * cause (its `cause`).
 */
const retryDelay = (
  log: DownloadLog,
  href: string,
  attempt: number,
  delaysMs: readonly number[],
  cause: unknown
): number => {
  const attempts = delaysMs.length + 1
  if (attempt >= attempts) {
    throw new Error(
      `${log.label}: fetching ${href} failed after ${attempts} attempts: ${errorText(cause)}`,
      { cause }
    )
  }
  const delay = delaysMs[attempt - 1]
  log.warn(
    `${log.label}: fetching ${href} failed (attempt ${attempt} of ${attempts}: ` +
      `${errorText(cause)}); trying again in ${delay} ms`
  )
  return delay
}

/**
 * The bytes at `url`, read with `fetcher` (default `globalThis.fetch`). An attempt that fails on
 * its way (the request or the body read throws: a network error, a body shorter than its
 * Content-Length) or with a status a server answers for a passing condition (408, 429, 5xx) is
 * made again, 4 attempts in all, 0.5, 1 and 2 s apart (`DOWNLOAD_RETRY_DELAYS_MS`); any other
 * status (a 404) is final at once. Each retry is one warning through `log.warn`, never a console
 * call of its own: `logWarning(abi)` writes a Warning record through anira's log, which a
 * download on the main thread reports through the page's sink (`anira.setLogSink`, else the
 * console), and one inside an inference Worker on that Worker's console, or through the sink its
 * module sets with `scopeRegistry().logSink`. After the last attempt it throws an Error naming
 * the URL, the number of attempts and the last cause (its `cause`). `log.label` starts every
 * message ("anira", "onnxruntime-web").
 */
export const download = async (
  url: string | URL,
  log: DownloadLog,
  fetcher: Fetcher = globalThis.fetch,
  delaysMs: readonly number[] = DOWNLOAD_RETRY_DELAYS_MS
): Promise<Uint8Array> => {
  const href = String(url)
  for (let attempt = 1; ; attempt++) {
    let cause: unknown
    let response: Response | null = null
    try {
      response = await fetcher(url)
      if (response.ok) return new Uint8Array(await response.arrayBuffer())
    } catch (error) {
      cause = error // the request or the body read failed on its way
    }
    if (response !== null && !response.ok) {
      if (!transient(response.status)) throw finalStatus(log, href, response.status)
      cause = new Error(`HTTP ${response.status}`)
    }
    const delay = retryDelay(log, href, attempt, delaysMs, cause)
    await new Promise((resolve) => setTimeout(resolve, delay))
  }
}

/**
 * `download` for an inference Worker whose event loop does not run (its C loop blocks): a
 * synchronous request, which a Worker may make, and the waits with `Atomics.wait`, which a
 * Worker may call. `url` is absolute.
 */
export const downloadSync = (
  url: string,
  log: DownloadLog,
  delaysMs: readonly number[] = DOWNLOAD_RETRY_DELAYS_MS
): Uint8Array => {
  for (let attempt = 1; ; attempt++) {
    let cause: unknown
    const request = new XMLHttpRequest()
    let sent = false
    try {
      request.open('GET', url, false)
      request.responseType = 'arraybuffer'
      request.send()
      sent = true
    } catch (error) {
      cause = error // the request failed on its way (a synchronous request throws for it)
    }
    if (sent) {
      const status = request.status
      if (status >= 200 && status < 300)
        return new Uint8Array(request.response as ArrayBuffer)
      if (status !== 0 && !transient(status)) throw finalStatus(log, url, status)
      cause = new Error(status === 0 ? 'the request did not complete' : `HTTP ${status}`)
    }
    const delay = retryDelay(log, url, attempt, delaysMs, cause)
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, delay)
  }
}
