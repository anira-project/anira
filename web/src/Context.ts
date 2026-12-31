import { type AniraBindings, heap } from './abi/bindings'
import {
  ANIRA_NICE_AUTO,
  ANIRA_THREADS_AUTO,
  ANIRA_THREADS_SHARED,
  anira_log_drain,
  anira_status,
  anira_thread_priority,
  anira_wait_strategy,
} from './abi/enums'
import { AniraError } from './AniraError'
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

/**
 * A thread group's OS policy (`anira::ThreadPolicy`, `anira_thread_policy`): a level and the Linux
 * and Apple fields that refine it, every field left out AUTO. Accepted and without effect in the
 * browser (a Wasm Worker has no OS priority), and refused at create as natively (a value out of its
 * range, a field the level does not read, a realtime level not above the normal level, a policy on
 * a group set to `'shared'`), so one context serves the web and native hosts.
 */
export type ThreadPolicy = {
  /** `anira_thread_priority`; `ANIRA_THREAD_PRIORITY_AUTO` (the default) for the group's own. */
  priority?: anira_thread_priority
  /** Linux and Android, REALTIME only: the SCHED_FIFO priority, 1 to 99; 0 for the default, 4. */
  linuxFifoPriority?: number
  /** Linux and Android: the level's nice, -20 to 19; left out for the level's own. */
  linuxNice?: number
  /** Apple platforms, REALTIME only: the time constraint's computation, 0.05 to 50 ms. */
  appleComputationMs?: number
  /** Apple platforms, REALTIME only: the constraint, from the computation to 4294 ms. */
  appleConstraintMs?: number
  /** Apple platforms, REALTIME only: the period, 0 (the default, aperiodic) to 4294 ms. */
  applePeriodMs?: number
  /** Apple platforms, the levels below REALTIME: the QoS relative priority, -15 to 0. */
  appleRelativePriority?: number
}

// anira_thread_policy on wasm32 (anira/abi/config.h): struct_size, priority, linux_fifo_priority,
// linux_nice, the three Apple times, apple_relative_priority, reserved.
const THREAD_POLICY = {
  size: 48,
  priority: 4,
  linuxFifoPriority: 8,
  linuxNice: 12,
  appleComputationMs: 16,
  appleConstraintMs: 24,
  applePeriodMs: 32,
  appleRelativePriority: 40,
}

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
   * The realtime threads' OS policy (`anira::ContextConfig::realtime_thread_policy`): checked at
   * create and without effect in the browser.
   */
  realtimeThreadPolicy?: ThreadPolicy
  /**
   * The normal threads' OS policy (`anira::ContextConfig::normal_thread_policy`): checked at
   * create and without effect in the browser.
   */
  normalThreadPolicy?: ThreadPolicy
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

// One anira_thread_policy record on the stack for the call `set` makes with it.
const withPolicy = (
  abi: AniraBindings,
  policy: ThreadPolicy,
  set: (record: number) => void
): void => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const at = m.stackAlloc(THREAD_POLICY.size)
    const { HEAP32, HEAPU32, HEAPF64 } = heap(m)
    HEAPU32.fill(0, at >>> 2, (at + THREAD_POLICY.size) >>> 2)
    HEAPU32[at >>> 2] = THREAD_POLICY.size
    HEAPU32[(at + THREAD_POLICY.priority) >>> 2] =
      policy.priority ?? anira_thread_priority.ANIRA_THREAD_PRIORITY_AUTO
    HEAP32[(at + THREAD_POLICY.linuxFifoPriority) >>> 2] = policy.linuxFifoPriority ?? 0
    HEAP32[(at + THREAD_POLICY.linuxNice) >>> 2] = policy.linuxNice ?? ANIRA_NICE_AUTO
    HEAPF64[(at + THREAD_POLICY.appleComputationMs) >>> 3] =
      policy.appleComputationMs ?? 0
    HEAPF64[(at + THREAD_POLICY.appleConstraintMs) >>> 3] = policy.appleConstraintMs ?? 0
    HEAPF64[(at + THREAD_POLICY.applePeriodMs) >>> 3] = policy.applePeriodMs ?? 0
    HEAP32[(at + THREAD_POLICY.appleRelativePriority) >>> 2] =
      policy.appleRelativePriority ?? 0
    set(at)
  } finally {
    m.stackRestore(sp)
  }
}

const pageUrl = (): string | undefined =>
  (globalThis as { location?: { href: string } }).location?.href

/**
 * A context (`anira_context`), the web twin of `anira::Context`: the core the handlers run on and
 * its two groups of inference threads, Wasm Workers on the web. Where the web differs: the options
 * are the context config's fields in one object (`anira::ContextConfig` on the C++ side), the
 * worker module is a web-only field, the log is drained by the host (`ANIRA_LOG_DRAIN_MANUAL`:
 * `anira.startLogPump()`), the Workers of every group with threads of its own (the realtime
 * threads, and the normal threads under a `normalThreads` count) start with the context and
 * `ready()` waits for them, since they enter their loops only once the main thread yields, and the
 * context is destroyed with `destroy()`.
 */
export class Context {
  readonly abi: AniraBindings
  private readonly context: number
  /** Set by `destroy()`: a `ready()` waiting then stops. */
  private destroyed = false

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
      if (options.realtimeThreadPolicy !== undefined) {
        withPolicy(abi, options.realtimeThreadPolicy, (policy) =>
          abi.anira_context_config_set_realtime_thread_policy(config, policy)
        )
      }
      if (options.normalThreadPolicy !== undefined) {
        withPolicy(abi, options.normalThreadPolicy, (policy) =>
          abi.anira_context_config_set_normal_thread_policy(config, policy)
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
   * The realtime threads anira runs (`anira_num_realtime_threads`; the free function
   * `anira::num_realtime_threads()` in C++, a member here, where the module is reached through a
   * context). On the web a group with threads of its own starts with the context.
   */
  numRealtimeThreads(): number {
    return this.abi.anira_num_realtime_threads()
  }

  /**
   * The normal threads anira runs (`anira_num_normal_threads`, `anira::num_normal_threads()`):
   * none under the web's default `'shared'`; under a `normalThreads` count, that many from the
   * context's creation on (their Workers boot then, the worker module's engines included, whether
   * or not a NORMAL handler comes).
   */
  numNormalThreads(): number {
    return this.abi.anira_num_normal_threads()
  }

  /**
   * Resolve once every thread of the thread groups is inside its loop
   * (`anira_em_group_threads_in_loop`), and at least one thread that takes REALTIME work
   * (`anira_em_realtime_work_threads_in_loop`): every group with threads of its own starts with
   * the context (a normal group of its own too), but a Wasm Worker enters its loop only after
   * this thread yields and imports its module first. Under `realtimeThreads: 0` the REALTIME work
   * runs on the page's own threads: it resolves once one of them of `ANIRA_THREAD_REALTIME` is in
   * its loop too, so a page there that runs NORMAL work alone (no Hard handler) does not await
   * it. Await it before a prepare whose contract warms up (the default: its pass runs on the
   * Workers, else `ANIRA_ERROR_INVALID_STATE`) and before a render that waits for its inferences
   * (an `OfflineAudioContext`). The groups' sizes are read at each look, so Workers a later
   * context adds are waited for too; `destroy()` meanwhile ends the wait with an `Error`.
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
    while (true) {
      if (this.destroyed) {
        throw new Error(
          'anira: the context was destroyed while ready() waited for its Workers'
        )
      }
      const wanted = this.numRealtimeThreads() + this.numNormalThreads()
      // The counts first: a Worker records its failure before it enters its loop, so the
      // failure of every Worker counted is read below.
      const inLoop = this.abi.anira_em_group_threads_in_loop()
      const realtimeWork = this.abi.anira_em_realtime_work_threads_in_loop()
      const failure = this.abi.anira_em_inference_thread_boot_failure()
      if (failure !== null) {
        throw new AniraError(anira_status.ANIRA_ERROR_INVALID_STATE, `anira: ${failure}`)
      }
      if (inLoop >= wanted && realtimeWork >= 1) return
      if (performance.now() > deadline) {
        throw new Error(
          `anira: the inference threads did not start in time: ${inLoop} of the thread ` +
            `groups' ${wanted} Workers in their loops, and threads in their loops that take ` +
            `REALTIME work: ${realtimeWork} (one needed: under realtimeThreads 0 one of the ` +
            `page's own, of ANIRA_THREAD_REALTIME), after ${timeoutMs} ms`
        )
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
    this.destroyed = true
    this.abi.anira_context_destroy(this.context)
  }
}
