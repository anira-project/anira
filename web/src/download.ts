// Every download the package makes goes through here: a model config's and a contract's JSON
// (`ModelConfig.fromUrl`, `ContractHandle.fromUrl`), the model files `ModelConfig` attaches, and
// the ONNX Runtime Web engine's model (fetched in its init, or synchronously at a Worker's load).
// An attempt that fails on its way (the request or the body read throws: a network error, a body
// shorter than its Content-Length) or with a status a server answers for a passing condition (408,
// 429, 5xx) is made again, 4 attempts in all, 0.5, 1 and 2 s apart, each retry warned on the
// console; any other status (a 404) is final at once.
import { errorText } from './AniraError'
import type { Fetcher } from './ModelConfig'

/** The waits before the second, third and fourth attempt of a download, in milliseconds. */
export const DOWNLOAD_RETRY_DELAYS_MS: readonly number[] = [500, 1000, 2000]

/** Whether a failed status is worth another attempt: 408, 429 and every 5xx. */
const transient = (status: number): boolean =>
  status === 408 || status === 429 || (status >= 500 && status <= 599)

/** The Error of a status no other attempt can change. */
const finalStatus = (label: string, href: string, status: number): Error =>
  new Error(`${label}: fetching ${href} failed: HTTP ${status}`)

/**
 * After failed attempt `attempt` of `delaysMs.length + 1`: the wait before the next one, warned
 * once; past the last, the Error naming the URL, the attempts and the last cause (its `cause`).
 */
const retryDelay = (
  label: string,
  href: string,
  attempt: number,
  delaysMs: readonly number[],
  cause: unknown
): number => {
  const attempts = delaysMs.length + 1
  if (attempt >= attempts) {
    throw new Error(
      `${label}: fetching ${href} failed after ${attempts} attempts: ${errorText(cause)}`,
      { cause }
    )
  }
  const delay = delaysMs[attempt - 1]
  console.warn(
    `${label}: fetching ${href} failed (attempt ${attempt} of ${attempts}: ` +
      `${errorText(cause)}); trying again in ${delay} ms`
  )
  return delay
}

/**
 * The bytes at `url`, read with `fetcher` (default `globalThis.fetch`) and tried again as the
 * file comment says. `label` starts every message ("anira", "onnxruntime-web").
 */
export const download = async (
  url: string | URL,
  label: string,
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
      if (!transient(response.status)) throw finalStatus(label, href, response.status)
      cause = new Error(`HTTP ${response.status}`)
    }
    const delay = retryDelay(label, href, attempt, delaysMs, cause)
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
  label: string,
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
      if (status !== 0 && !transient(status)) throw finalStatus(label, url, status)
      cause = new Error(status === 0 ? 'the request did not complete' : `HTTP ${status}`)
    }
    const delay = retryDelay(label, url, attempt, delaysMs, cause)
    Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, delay)
  }
}
