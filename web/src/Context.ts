import type { AniraBindings } from './abi/bindings'
import {
  ANIRA_THREADS_AUTO,
  anira_log_drain,
  anira_status,
  anira_wait_strategy,
} from './abi/enums'
import { AniraError } from './AniraError'
import type { WithAbi } from './ModelConfig'

/** The fields of a context `Context.create` sets; the rest keep their defaults. */
export type ContextOptions = {
  /**
   * The pool: this many inference threads, which anira starts as Wasm Workers; `'auto'` for half
   * the cores (`ANIRA_THREADS_AUTO`). Default the context config's, as natively:
   * `ANIRA_THREADS_AUTO` (or the `json`'s value).
   */
  threads?: number | 'auto'
  /**
   * `anira_wait_strategy`, how an idle inference thread waits for work. Applies with `threads`
   * only: it is the second argument of `anira_context_config_set_threads`, as of
   * `anira::ContextConfig::threads(n, wait)`, and neither C nor C++ sets the wait alone. Without
   * `threads` it is not read, and the config keeps its own strategy (the `json`'s, or the web's
   * default). With `threads`, default the web's, `ANIRA_WAIT_SPIN_BACKOFF`; an
   * `ANIRA_WAIT_BLOCKING` resolves to it at create (a Wasm Worker parks on a wake word either way).
   */
  wait?: anira_wait_strategy
  /**
   * The ES module every inference Worker imports before its loop: the JavaScript engines (and
   * the Worker-side phases of processors) it defines with `defineEngine` / `defineProcessor` from
   * `@anira-project/anira/scope`. Omitted: none (the module's built-in engines need none).
   */
  workerModule?: string | URL
  /** `anira_log_level`; default the library's (warnings). */
  logLevel?: number
  /** A context config's JSON text (`anira_context_config_from_json`) the fields above amend. */
  json?: string
}

const pageUrl = (): string | undefined =>
  (globalThis as { location?: { href: string } }).location?.href

/**
 * A context (`anira_context`), the web twin of `anira::Context`: the core the handlers run on
 * and its pool of inference threads, Wasm Workers on the web. Where the web differs: the
 * options are the context config's fields in one object (`anira::ContextConfig` on the C++
 * side), the worker module is a web-only field, the log is drained by the host
 * (`ANIRA_LOG_DRAIN_MANUAL`: `anira.startLogPump()`), the pool's Workers start with the context
 * and `ready()` waits for them, since they enter their loops only once the main thread yields, and
 * the context is destroyed with `destroy()`.
 */
export class Context {
  readonly abi: AniraBindings
  private readonly context: number

  private constructor(abi: AniraBindings, context: number) {
    this.abi = abi
    this.context = context
  }

  static create(anira: WithAbi, options: ContextOptions = {}): Context {
    const { abi } = anira
    const config =
      options.json === undefined
        ? abi.anira_context_config_create()
        : abi.anira_context_config_from_json(options.json)
    try {
      // Unset, the config's own: ANIRA_THREADS_AUTO, the native default (one config for both).
      // Set, with the wait strategy anira::ContextConfig::threads takes: the caller's, or the
      // platform's default, ANIRA_WAIT_SPIN_BACKOFF on the web.
      const threads = options.threads
      if (threads !== undefined) {
        abi.anira_context_config_set_threads(
          config,
          threads === 'auto' ? ANIRA_THREADS_AUTO : threads,
          options.wait ?? anira_wait_strategy.ANIRA_WAIT_SPIN_BACKOFF
        )
      }
      abi.anira_context_config_set_log_drain(
        config,
        anira_log_drain.ANIRA_LOG_DRAIN_MANUAL,
        10
      )
      if (options.logLevel !== undefined) {
        abi.anira_context_config_set_log_level(config, options.logLevel)
      }
      if (options.workerModule !== undefined) {
        abi.anira_em_context_config_set_worker_module(
          config,
          new URL(options.workerModule, pageUrl()).href
        )
      }
      return new Context(abi, abi.anira_context_create(config))
    } finally {
      abi.anira_context_config_destroy(config)
    }
  }

  /**
   * The size of the core's inference thread pool (`anira_num_inference_threads`; the free
   * function `anira::num_inference_threads()` in C++, a member here, where the module is
   * reached through a context).
   */
  numInferenceThreads(): number {
    return this.abi.anira_num_inference_threads()
  }

  /**
   * Resolve once every inference thread of the pool is inside its loop, and at least one: the
   * pool starts with the context, but a Wasm Worker enters its loop only after this thread yields
   * and imports its module first. A context without a pool (`threads: 0`) resolves once one of
   * the page's own threads is. Await it before a prepare whose contract warms up (the default:
   * its pass runs on the Workers, else `ANIRA_ERROR_INVALID_STATE`) and before a render that waits
   * for its inferences (an `OfflineAudioContext`).
   *
   * The wait includes the boot of every Worker: the import of the worker module and the `init`
   * of each JavaScript engine it defines, a model the engine downloads there included (the ONNX
   * Runtime Web engine's `model`), so it has no time limit unless `timeoutMs` gives one; then it
   * rejects with an `Error` once that many milliseconds passed. It rejects with an `AniraError`
   * (`ANIRA_ERROR_INVALID_STATE`) once a Worker recorded a failed boot
   * (`anira_em_inference_thread_boot_failure`), which it does when that Worker's boot has ended:
   * at once for a module that fails its import, and for a failed engine `init` only after every
   * engine `init` of that Worker has ended. The message names the worker module and, when an
   * engine's `init` threw, the engine, with the original error. A prepare on the context is then
   * refused with the same message, until the context (the last one) is destroyed.
   */
  async ready(timeoutMs?: number): Promise<void> {
    const deadline = timeoutMs === undefined ? Infinity : performance.now() + timeoutMs
    const wanted = Math.max(this.numInferenceThreads(), 1)
    while (true) {
      // The count first: a Worker records its failure before it enters its loop, so the
      // failure of every Worker counted is read below.
      const inLoop = this.abi.anira_em_inference_threads_in_loop()
      const failure = this.abi.anira_em_inference_thread_boot_failure()
      if (failure !== null) {
        throw new AniraError(anira_status.ANIRA_ERROR_INVALID_STATE, `anira: ${failure}`)
      }
      if (inLoop >= wanted) return
      if (performance.now() > deadline) {
        throw new Error(
          `anira: the inference Workers did not start in time: ${inLoop} of ${wanted} in ` +
            `their loops after ${timeoutMs} ms`
        )
      }
      await new Promise((resolve) => setTimeout(resolve, 5))
    }
  }

  /** The `anira_context*` the raw entries take. */
  native(): number {
    return this.context
  }

  /** Destroy the context; the last one stops the pool. */
  destroy(): void {
    this.abi.anira_context_destroy(this.context)
  }
}
