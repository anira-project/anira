import type { AniraBindings } from './abi/bindings'
import {
  ANIRA_THREADS_AUTO,
  ANIRA_THREADS_SHARED,
  anira_log_drain,
  anira_wait_strategy,
} from './abi/enums'
import type { WithAbi } from './ModelConfig'

/**
 * A thread group's count (`anira::ContextConfig::realtime_threads` / `normal_threads`): this many
 * threads, which anira starts as Wasm Workers; `'auto'` for `ANIRA_THREADS_AUTO`, `'shared'` for
 * `ANIRA_THREADS_SHARED` (the group's work runs on the other group's threads), 0 for none (the
 * page brings its own: `anira_inference_thread_create`).
 */
export type ThreadCount = number | 'auto' | 'shared'

const threadCount = (count: ThreadCount): number =>
  count === 'auto'
    ? ANIRA_THREADS_AUTO
    : count === 'shared'
      ? ANIRA_THREADS_SHARED
      : count

/** The fields of a context `Context.create` sets; the rest keep their defaults. */
export type ContextOptions = {
  /**
   * The realtime threads, which run REALTIME work, every Hard handler's: `'auto'` for half the
   * cores. Default the context config's, as natively: `ANIRA_THREADS_AUTO` (or the `json`'s
   * value). A prepare grows the group to the largest count among the live contexts; a group never
   * shrinks while it runs.
   */
  realtimeThreads?: ThreadCount
  /**
   * `anira_wait_strategy`, how an idle realtime thread waits for work: the web's default,
   * `ANIRA_WAIT_SPIN_BACKOFF`, unless set; an `ANIRA_WAIT_BLOCKING` resolves to it at create (a
   * Wasm Worker parks on a wake word either way). Refused at create for a group set to `'shared'`.
   */
  realtimeIdleWait?: anira_wait_strategy
  /**
   * The normal threads, which run NORMAL work (the Async contract's background jobs). Default the
   * context config's: `ANIRA_THREADS_AUTO`, which is `'shared'` on the web (a Worker has no OS
   * class to tell the groups apart). Both groups `'shared'` is refused at create.
   */
  normalThreads?: ThreadCount
  /**
   * How an idle normal thread waits for work, as `realtimeIdleWait`. Refused at create for
   * `normalThreads: 'shared'`; under the default `'auto'`, which is `'shared'` on the web, it is
   * accepted and without effect (one context file serves the web and native hosts).
   */
  normalIdleWait?: anira_wait_strategy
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
 * A context (`anira_context`), the web twin of `anira::Context`: the core the handlers run on and
 * its two groups of inference threads, Wasm Workers on the web. Where the web differs: the options
 * are the context config's fields in one object (`anira::ContextConfig` on the C++ side), the
 * worker module is a web-only field, the log is drained by the host (`ANIRA_LOG_DRAIN_MANUAL`:
 * `anira.startLogPump()`), the Workers of the group that runs REALTIME work (the realtime threads,
 * or the normal threads under `realtimeThreads: 'shared'`) start with the context and `ready()`
 * waits for them, since they enter their loops only once the main thread yields, and the context is
 * destroyed with `destroy()`.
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
      // A setter per fact, as anira::ContextConfig's; unset, the config's own (ANIRA_THREADS_AUTO
      // and the platform's idle wait, the native defaults: one config for both).
      if (options.realtimeThreads !== undefined) {
        abi.anira_context_config_set_realtime_threads(
          config,
          threadCount(options.realtimeThreads)
        )
      }
      if (options.realtimeIdleWait !== undefined) {
        abi.anira_context_config_set_realtime_idle_wait(config, options.realtimeIdleWait)
      }
      if (options.normalThreads !== undefined) {
        abi.anira_context_config_set_normal_threads(
          config,
          threadCount(options.normalThreads)
        )
      }
      if (options.normalIdleWait !== undefined) {
        abi.anira_context_config_set_normal_idle_wait(config, options.normalIdleWait)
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
   * The realtime threads anira runs (`anira_num_realtime_threads`; the free function
   * `anira::num_realtime_threads()` in C++, a member here, where the module is reached through a
   * context). On the web the group that runs REALTIME work starts with the context.
   */
  numRealtimeThreads(): number {
    return this.abi.anira_num_realtime_threads()
  }

  /**
   * The normal threads anira runs (`anira_num_normal_threads`, `anira::num_normal_threads()`):
   * none under the web's default `'shared'`.
   */
  numNormalThreads(): number {
    return this.abi.anira_num_normal_threads()
  }

  /**
   * Resolve once every inference thread of the thread groups is inside its loop, and at least one:
   * the group that runs REALTIME work starts with the context, but a Wasm Worker enters its loop
   * only after this thread yields and imports its module first. A context without threads of its
   * own (`realtimeThreads: 0`) resolves once one of the page's own threads is. Await it before a
   * prepare whose contract warms up (the default: its pass runs on the Workers, else
   * `ANIRA_ERROR_INVALID_STATE`) and before a render that waits for its inferences (an
   * `OfflineAudioContext`).
   */
  async ready(timeoutMs = 10000): Promise<void> {
    const deadline = performance.now() + timeoutMs
    const wanted = Math.max(this.numRealtimeThreads() + this.numNormalThreads(), 1)
    while (this.abi.anira_em_inference_threads_in_loop() < wanted) {
      if (performance.now() > deadline) {
        throw new Error('anira: the inference Workers did not start in time')
      }
      await new Promise((resolve) => setTimeout(resolve, 5))
    }
  }

  /** The `anira_context*` the raw entries take. */
  native(): number {
    return this.context
  }

  /** Destroy the context; the last one stops the thread groups. */
  destroy(): void {
    this.abi.anira_context_destroy(this.context)
  }
}
