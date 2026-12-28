// Every download of the package (src/download.ts): an attempt that fails on its way (the request
// or the body read throws: a network error, a body shorter than its Content-Length) or with 408,
// 429 or a 5xx is made again, 4 attempts in all, each retry warned once through the caller's warn
// (logWarning: a Warning record through anira's log, never the console directly); any other
// status is final at once; after the last attempt the Error names the URL, the attempts and the
// last cause. The fetch and the synchronous request are stand-ins, and the waits are 0 here
// (the package's are 0.5, 1 and 2 s).
import assert from 'node:assert/strict'
import { test, type TestContext } from 'node:test'
import { anira_log_level } from '../src/abi/enums'
import { DOWNLOAD_RETRY_DELAYS_MS, download, downloadSync } from '../src/download'
import { logWarning } from '../src/log'

const URL_ = 'https://example.org/models/rave.onnx'
const NO_WAIT = [0, 0, 0]
const BYTES = [1, 2, 3, 4]

// What Firefox throws from a body read when the connection ends before Content-Length bytes
// (Chromium: "TypeError: network error").
const truncated = () =>
  new TypeError('Content-Length header of network response exceeds response Body')

/** A response whose body read throws, as a truncated one's does. */
const cutShort = (): Response =>
  ({
    ok: true,
    status: 200,
    arrayBuffer: () => Promise.reject(truncated()),
  }) as unknown as Response

/** A fetch that answers attempt k with `answers[k]` (a Response, or an error it throws). */
const fakeFetch = (answers: Array<Response | Error | (() => Response)>) => {
  const calls: string[] = []
  const fetcher = async (input: string | URL): Promise<Response> => {
    calls.push(String(input))
    const answer = answers[Math.min(calls.length - 1, answers.length - 1)]
    if (answer instanceof Error) throw answer
    return typeof answer === 'function' ? answer() : answer
  }
  return { fetcher, calls }
}

const ok = () => new Response(new Uint8Array(BYTES))
const status = (code: number) => () => new Response(null, { status: code })

// The warn the caller passes, and the console, which no retry may reach by itself.
const warnings = (t: TestContext) => {
  const console_ = t.mock.method(console, 'warn', () => {})
  t.after(() => assert.equal(console_.mock.callCount(), 0, 'no console.warn of its own'))
  return t.mock.fn((_message: string) => {})
}

test('the waits between the attempts are 0.5, 1 and 2 s: 4 attempts in all', () => {
  assert.deepEqual(DOWNLOAD_RETRY_DELAYS_MS, [500, 1000, 2000])
})

test('logWarning writes a Warning record in the group anira.web through anira_log', (t) => {
  const anira_log = t.mock.fn((_level: number, _group: string, _message: string) => {})
  logWarning({ anira_log })('anira: fetching x failed (attempt 1 of 4: HTTP 503)')
  assert.deepEqual(
    anira_log.mock.calls.map((call) => call.arguments),
    [
      [
        anira_log_level.ANIRA_LOG_WARNING,
        'anira.web',
        'anira: fetching x failed (attempt 1 of 4: HTTP 503)',
      ],
    ]
  )
})

test('a body cut short is fetched again, and the second attempt is the result', async (t) => {
  const warn = warnings(t)
  const { fetcher, calls } = fakeFetch([cutShort, ok])
  const bytes = await download(URL_, { label: 'anira', warn }, fetcher, NO_WAIT)
  assert.deepEqual([...bytes], BYTES)
  assert.equal(calls.length, 2)
  assert.equal(warn.mock.callCount(), 1)
  assert.equal(
    warn.mock.calls[0].arguments[0],
    `anira: fetching ${URL_} failed (attempt 1 of 4: TypeError: Content-Length header of ` +
      'network response exceeds response Body); trying again in 0 ms'
  )
})

test('a request that throws is made again', async (t) => {
  const warn = warnings(t)
  const { fetcher, calls } = fakeFetch([new TypeError('Failed to fetch'), ok])
  assert.deepEqual(
    [...(await download(URL_, { label: 'anira', warn }, fetcher, NO_WAIT))],
    BYTES
  )
  assert.equal(calls.length, 2)
})

test('503, 408 and 429 are tried again', async (t) => {
  const warn = warnings(t)
  for (const code of [503, 408, 429, 500]) {
    const { fetcher, calls } = fakeFetch([status(code), ok])
    assert.deepEqual(
      [...(await download(URL_, { label: 'anira', warn }, fetcher, NO_WAIT))],
      BYTES
    )
    assert.equal(calls.length, 2, `${code}: two attempts`)
  }
  assert.match(String(warn.mock.calls[0].arguments[0]), /attempt 1 of 4: HTTP 503\)/)
})

test('404 (and any other status) is final at once', async (t) => {
  const warn = warnings(t)
  for (const code of [404, 403, 401, 400]) {
    const { fetcher, calls } = fakeFetch([status(code), ok])
    await assert.rejects(
      download(URL_, { label: 'onnxruntime-web', warn }, fetcher, NO_WAIT),
      new RegExp(`^Error: onnxruntime-web: fetching ${URL_} failed: HTTP ${code}$`)
    )
    assert.equal(calls.length, 1, `${code}: one attempt`)
  }
  assert.equal(warn.mock.callCount(), 0)
})

test('after the last attempt the error names the URL, the attempts and the last cause', async (t) => {
  const warn = warnings(t)
  const last = truncated()
  const { fetcher, calls } = fakeFetch([
    new TypeError('Failed to fetch'),
    status(502),
    cutShort,
    () => ({ ...cutShort(), arrayBuffer: () => Promise.reject(last) }) as Response,
  ])
  await assert.rejects(
    download(new URL(URL_), { label: 'anira', warn }, fetcher, NO_WAIT),
    (error: Error) => {
      assert.equal(
        error.message,
        `anira: fetching ${URL_} failed after 4 attempts: TypeError: Content-Length header of ` +
          'network response exceeds response Body'
      )
      assert.equal(error.cause, last)
      return true
    }
  )
  assert.equal(calls.length, 4)
  assert.equal(warn.mock.callCount(), 3, 'one warning per retry')
  assert.match(String(warn.mock.calls[1].arguments[0]), /attempt 2 of 4: HTTP 502\)/)
})

// The synchronous request of a Worker whose event loop does not run (the ONNX Runtime Web
// engine's load of a path). A stand-in XMLHttpRequest answers each attempt; Atomics.wait waits
// 0 ms.
const fakeXhr = (t: TestContext, answers: Array<number | Error>) => {
  let attempts = 0
  class FakeXMLHttpRequest {
    status = 0
    response: ArrayBuffer | null = null
    responseType = ''
    open(method: string, url: string, async: boolean) {
      assert.deepEqual([method, url, async], ['GET', URL_, false])
    }
    send() {
      const answer = answers[Math.min(attempts++, answers.length - 1)]
      if (answer instanceof Error) throw answer
      this.status = answer
      if (answer === 200) this.response = new Uint8Array(BYTES).buffer
    }
  }
  const scope = globalThis as unknown as { XMLHttpRequest?: unknown }
  scope.XMLHttpRequest = FakeXMLHttpRequest
  t.after(() => delete scope.XMLHttpRequest)
  return () => attempts
}

test('the synchronous request is made again after a throw or a 5xx, and a 404 is final', (t) => {
  const warn = warnings(t)
  let attempts = fakeXhr(t, [
    new Error('NetworkError: A network error occurred.'),
    503,
    200,
  ])
  assert.deepEqual(
    [...downloadSync(URL_, { label: 'onnxruntime-web', warn }, NO_WAIT)],
    BYTES
  )
  assert.equal(attempts(), 3)
  assert.equal(warn.mock.callCount(), 2)

  attempts = fakeXhr(t, [404, 200])
  assert.throws(
    () => downloadSync(URL_, { label: 'onnxruntime-web', warn }, NO_WAIT),
    new RegExp(`^Error: onnxruntime-web: fetching ${URL_} failed: HTTP 404$`)
  )
  assert.equal(attempts(), 1)

  attempts = fakeXhr(t, [0])
  assert.throws(
    () => downloadSync(URL_, { label: 'onnxruntime-web', warn }, NO_WAIT),
    (error: Error) =>
      error.message ===
        `onnxruntime-web: fetching ${URL_} failed after 4 attempts: the request did not ` +
          'complete' && attempts() === 4
  )
})
