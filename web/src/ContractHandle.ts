import type { AniraBindings } from './abi/bindings'
import {
  ANIRA_UNBOUNDED,
  anira_budget_kind,
  anira_edge_class,
  anira_late_policy,
  anira_status,
  anira_warmup_mode,
} from './abi/enums'
import { AniraError } from './AniraError'
import { download } from './download'
import { logWarning } from './log'
import type { Fetcher, WithAbi } from './ModelConfig'

/**
 * A handler's scheduling class and its value, the web's `anira::Scheduling`
 * (`anira_contract_set_scheduling`, the contract file's `"scheduling"`): the order in which the
 * inference Workers take the chunks of the handlers of a page, never an OS priority.
 * `ANIRA_SCHEDULING_REALTIME` with a priority from 1 to 99 (the higher first; within one priority
 * the chunk whose deadline comes first), `ANIRA_SCHEDULING_NORMAL` with a nice value from -20 to
 * 19 (an Async contract's only: a Hard contract refuses it with `ANIRA_ERROR_CONFIG`; a weighted
 * fair share of the threads' time by nice as the kernel weighs it), or
 * `ANIRA_SCHEDULING_AUTO` with 0, which prepare resolves (a Hard handler: `REALTIME` 80;
 * `InferenceHandler.getScheduling` answers the pair).
 */
export type Scheduling = {
  /** An `anira_scheduling` value. */
  policy: number
  /** The priority under `REALTIME`, the nice value under `NORMAL`, 0 under `AUTO`. */
  value: number
}

/**
 * The fields of a Hard contract `ContractHandle.hard` sets, the web's `anira::Hard`: the same
 * fields (camelCase) and the same defaults (a measured budget, the `UNTIL_STABLE` warm-up), with
 * the budget in milliseconds (`std::chrono` on the C++ side).
 */
export type HardContractOptions = {
  /**
   * The smallest block a process call passes, in elements of the model's anchor tensor (samples
   * for an audio anchor).
   */
  hostBlockMin: number
  /** The largest; default `hostBlockMin` (a fixed block, the render quantum). */
  hostBlockMax?: number
  /**
   * The quantum of the range, in elements of the anchor tensor
   * (`anira::Hard::host_block_quantum`, `anira_contract_hard_set_host_block_quantum`): the
   * range's blocks are its two ends and every multiple of `hostBlockQuantum` between them, and
   * the latency, the inline load and auto's time rule count exactly those. The ends need not be
   * multiples. For a range of fractional blocks: audio blocks of 1 to 512 samples on a
   * control-rate anchor at 1/2048 of the audio rate are `hostBlockMin: 1 / 2048`,
   * `hostBlockMax: 512 / 2048`, `hostBlockQuantum: 1 / 2048`. Left out (the default), none is
   * declared and no setter is called: one anchor element, or `hostBlockMin` where that is smaller
   * (prepare logs a Warning then; a host with finer blocks declares them). A fixed block ignores
   * it.
   */
  hostBlockQuantum?: number
  /**
   * The anchor's elements per second the host runs at (the context's sample rate for an audio
   * anchor).
   */
  hostRate: number
  /**
   * The inference budget in milliseconds (`ANIRA_BUDGET_EXPLICIT`, `anira::Hard::budget` from a
   * duration): how long an inference may take before its block is late, a reproducible latency.
   * Left out (the default), the budget the warm-up pass measures (`ANIRA_BUDGET_MEASURED`): the
   * slowest plan's figure (where the calls vary in length, an estimate at or above every plan's at
   * each window), a latency that depends on the machine. The warm-up pass also measures
   * the inference time; a measured budget is the maximum of its last four inferences; under an
   * explicit budget the timings are only reported.
   */
  budgetMs?: number
  /**
   * The warm-up pass at prepare (`anira_warmup_mode`, `anira::Hard::warmup`): `ANIRA_WARMUP_UNTIL_STABLE`
   * (the default) until the last four inference times agree, `ANIRA_WARMUP_FIXED` with
   * `warmupIterations`, `ANIRA_WARMUP_NONE` (an explicit budget only). A prepare that warms up a
   * worker handler needs the inference Workers running: `await context.ready()` first. An inline
   * handler's pass runs on the main thread inside `prepare` and needs no Worker (`execution`).
   */
  warmup?: number
  /** `ANIRA_WARMUP_FIXED`'s count (`anira::Hard::warmup_iterations`); default 0. */
  warmupIterations?: number
  /**
   * Where the handler's inferences run (`anira::Hard::execution`,
   * `anira_contract_hard_set_execution`; an `anira_execution` value), the handler's for every
   * plan, read at prepare. `ANIRA_EXECUTION_WORKER`: on the inference Workers.
   * `ANIRA_EXECUTION_INLINE`: on the driver thread, inside the process call that completes the
   * hop (an audio node's render callback in the audio worklet), on an executor of the handler's
   * own, with the latency's queue term dropped; it needs no Worker, and its prepare's warm-up
   * pass runs on the page's main thread, inside `prepare`, without `context.ready()`. A plan on
   * a JavaScript engine cannot run there (its engine lives in the Workers' realms alone): a
   * forced inline is refused at prepare with `ANIRA_ERROR_NOT_SUPPORTED`, naming the engine. A
   * JavaScript processor is allowed, its hooks running in the scope that runs each phase.
   * `ANIRA_EXECUTION_HYBRID` (natively only): refused at prepare on the web with
   * `ANIRA_ERROR_NOT_SUPPORTED`. Left out (the default): `ANIRA_EXECUTION_AUTO`, and no setter
   * is called: the prepare chooses inline where every plan's engine and every filled inference
   * hook promise real-time safety and every plan's inline load is below the driver ratio,
   * worker otherwise; a JavaScript engine never counts as promising here, whatever flags it
   * declared (`InferenceHandler.getExecution` and every row's `PlanInfo.execution` answer what
   * it resolved to).
   */
  execution?: number
  /**
   * The share of each host block's period the driver thread may spend on inference, running it
   * or waiting for it (`anira::Hard::driver_ratio`, `anira_contract_hard_set_driver_ratio`): a
   * share from 0 to 1. Under worker execution a process call that requests a Streamed block
   * waits for it (over a range whose calls collect what they submit, for the inferences in flight
   * too) up to that share of the call's block, and the latency is sized for that wait;
   * under inline execution nothing waits, and a plan is comfortable while its inferences take
   * less than that share of a block's period (`PlanInfo.rtVerdict`). Left out (the default):
   * `ANIRA_DRIVER_RATIO_AUTO`, and no setter is called; the prepare resolves it with the
   * execution, to 0 under worker and to 0.5 under inline (`InferenceHandler.getDriverRatio`
   * answers what it resolved to).
   */
  driverRatio?: number
  /**
   * How the driver thread waits for a result (`anira::Hard::driver_wait`,
   * `anira_contract_hard_set_driver_wait`; an `anira_wait_strategy` value): under a driver ratio
   * above 0, in the `_wait` entries and in the warm-up pass. Left out (the default): the
   * module's default, `ANIRA_WAIT_SPIN_BACKOFF`, and no setter is called. On the web the driver
   * thread (the audio worklet, the page's main thread) may not block, so every such wait spins:
   * an `ANIRA_WAIT_BLOCKING` set here resolves to `ANIRA_WAIT_SPIN_BACKOFF` at prepare, with an
   * Info record. The inference threads' wait for work is the context's.
   */
  driverWait?: number
  /**
   * The ring dtype per Streamed tensor by canonical name (`anira::Hard::ring_dtypes`,
   * `anira_contract_hard_set_ring_dtype`; the spec's dtype for every tensor not named): the
   * element type of the host's samples, set only where it differs from the model's, and then a
   * processor that converts goes with it (nothing in anira converts). An audio node streams
   * float32: a model of another dtype behind one names `ANIRA_DTYPE_F32` here.
   */
  ringDtypes?: Record<string, number>
  /**
   * The state of a variant switch (`anira::Hard::variant_state`,
   * `anira_contract_hard_set_variant_state`; an `anira_variant_state` value): what the model's
   * state is when `setPlan` moves the stream to a plan of another variant of the inference
   * stage. `ANIRA_VARIANT_STATE_FRESH` (the default, also when left out): the new variant starts
   * from its initial state, the declared State pairs at zeros and its engine reset ahead of the
   * first inference formed on it. `ANIRA_VARIANT_STATE_KEEP`: it continues from the state the
   * stream holds. A plan switch inside one variant always keeps the state.
   */
  variantState?: number
  /**
   * The worst edge class a plan may take for any slot (`anira::Hard::edge_cost`,
   * `anira_contract_set_edge_cost`; an `anira_edge_class` value): prepare drops a plan above
   * it. A class of the cost scale is a limit: `ANIRA_EDGE_DEDICATED_TRANSFER` admits every known
   * edge, `ANIRA_EDGE_UNIFIED_TRANSFER` crossings between the CPU and a device within unified
   * memory only (no bus), `ANIRA_EDGE_COPY` no crossing between domains, `ANIRA_EDGE_ZERO_COPY`
   * no copy at all, and every limit refuses an `ANIRA_EDGE_UNKNOWN` edge (a device provider's
   * on the web, which exposes no memory kind). Left out (the default): no limit, every edge
   * admitted, an unknown one included.
   */
  edgeCost?: number
  /**
   * The handler's scheduling class and value (`anira::Hard::scheduling`,
   * `anira_contract_set_scheduling`; see `Scheduling`): `REALTIME` with a priority from 1 to 99,
   * so that two Hard handlers may differ (a main effect at 80, a meter at 60). A Hard handler is
   * always `REALTIME`: `NORMAL` throws an `AniraError` with `ANIRA_ERROR_CONFIG`. Left out (the
   * default): `AUTO`, and no setter is called; the prepare resolves it to `REALTIME` 80.
   */
  scheduling?: Scheduling
}

/**
 * The fields of an Async contract, the web's `anira::Async`: what `ContractHandle.async` sets and
 * what a handle's `async()` reads back, the same fields (camelCase) and the same defaults, with
 * the deadline in milliseconds (`std::chrono` on the C++ side). Jobs without a real-time
 * deadline, the offline posture; a handler prepares under one, whose jobs the TypeScript layer
 * does not submit yet in this pre-release (the C entries do).
 */
export type AsyncContractOptions = {
  /**
   * The per-job deadline in milliseconds, the clock starting at submit
   * (`anira::Async::deadline`, `anira_contract_async_set_deadline`, the contract file's
   * `"deadline_ms"`), at most 9223372036854 (about 292 years); a larger one, a NaN or an infinite
   * one throws an `AniraError` with `ANIRA_ERROR_INVALID_ARGUMENT`. Left out (the default): none,
   * the offline posture. A deadline also warms the handler's fixed-shape plans up at prepare (each
   * plan row then reports one window's figure and its verdict against this deadline).
   */
  deadlineMs?: number
  /**
   * What a job past its deadline does (`anira::Async::on_late`; an `anira_late_policy` value),
   * under either scheduling class: `ANIRA_LATE_FINISH` (the default, also when left out) runs it
   * to its end, which judges it DONE or LATE; `ANIRA_LATE_DROP` cancels it at its first chunk
   * boundary past the deadline (CANCELLED with `ANIRA_ERROR_DEADLINE`; a job whose last window
   * ends past it is LATE), and at admission: a job whose plan has a figure (the warm-up's under a
   * contract deadline) is cancelled before its first window when now + figure * ceil(windows /
   * parallel) lies past its deadline.
   */
  onLate?: number
  /**
   * The most inferences of the handler that run at once (`anira::Async::parallel`,
   * `anira_contract_async_set_policy`, the contract file's `"parallel"`): 0 (the default, also
   * when left out) is auto, the instance count of the load the handler runs on; a stateful
   * handler runs one at a time. On the threads that serve REALTIME work the Hard reserve bounds
   * every Async handler's inferences together as well: those threads minus the parallel
   * inferences of the prepared Hard handlers that use them, at least one.
   */
  parallel?: number
  /**
   * The most tickets the handler holds open, from submit to close (`anira::Async::max_tickets`,
   * `anira_contract_async_set_policy`, the contract file's `"max_tickets"`): 0 (the default, also
   * when left out) is auto, `parallel + 1` under a deadline and 64 without.
   */
  maxTickets?: number
  /**
   * The host's limit on one inference of a job, in Time-axis elements of the model's anchor
   * tensor (`anira::Async::window_max`, `anira_contract_async_set_window_max`, the contract
   * file's `"window_max"`), an integer from 1 to `Number.MAX_SAFE_INTEGER` (2^53 - 1, the C
   * entry's bound too, so every stored limit reads back exactly): a Streamed job is cut into
   * windows of at most the smaller of the spec's window maximum and this, a Buffer job above it
   * is refused. Left out (the default): no limit (`ANIRA_UNBOUNDED` to the C entry); 0, a
   * negative value (-1 included), a fractional one and one above the bound throw an `AniraError`
   * with `ANIRA_ERROR_INVALID_ARGUMENT`. A number, where the C entry takes a 64-bit integer.
   */
  windowMax?: number
  /**
   * The host's block maximum (`anira::Async::host_block_max`,
   * `anira_contract_async_set_host_block_max`, the contract file's `"host_block_max"`): the
   * longest continued job (`ANIRA_JOB_STREAM_CONTINUE`) the host feeds its stream with, in
   * Time-axis elements of the model's anchor tensor, an integer from 1 to
   * `Number.MAX_SAFE_INTEGER`. The stream's ring holds it beside 2 * parallel + 2 of the anchor's
   * largest hops. Left out (the default): none (0 to the C entry); 0, a negative, a fractional
   * value and one above the bound throw an `AniraError` with `ANIRA_ERROR_INVALID_ARGUMENT`.
   */
  hostBlockMax?: number
  /**
   * The worst edge class a plan may take for any slot, as `HardContractOptions.edgeCost`
   * (`anira::Async::edge_cost`). Left out (the default): no limit.
   */
  edgeCost?: number
  /**
   * The handler's scheduling class and value (`anira::Async::scheduling`; see `Scheduling`).
   * Left out (the default): `AUTO`, which the prepare resolves to `REALTIME` 50 under a deadline
   * and to `NORMAL` 0 without one.
   */
  scheduling?: Scheduling
}

/**
 * A contract (`anira_contract`), the web twin of `anira::ContractHandle`: the host's terms for a
 * handler's prepare, from the same `*.contract.json` a native host loads or built field by
 * field (`ContractHandle.hard`, `ContractHandle.async`). A Hard contract file may leave the host
 * blocks to the host (the bundled `extras/models` ones do): `hardHostBlocks` gives the host
 * blocks and the host rate the audio context runs at. `async()` reads an Async contract back into
 * its options, as `anira::ContractHandle::async()` does. Where the web differs: `fromUrl` fetches
 * the file (`from_file` reads a path), and the handle is destroyed with `destroy()` after the
 * prepare that takes it (no RAII).
 */
export class ContractHandle {
  readonly abi: AniraBindings
  private readonly contract: number

  private constructor(abi: AniraBindings, contract: number) {
    this.abi = abi
    this.contract = contract
  }

  /**
   * Fetch and parse a `*.contract.json` (`anira_contract_from_json`). A download that fails is
   * tried again (the web guide "Custom Inference Engines", section "ONNX Runtime Web", states
   * when and how often).
   */
  static async fromUrl(
    anira: WithAbi,
    url: string | URL,
    fetcher: Fetcher = globalThis.fetch
  ): Promise<ContractHandle> {
    const contractUrl = new URL(
      url,
      (globalThis as { location?: { href: string } }).location?.href
    )
    const json = new TextDecoder().decode(
      await download(
        contractUrl,
        { label: 'anira', warn: logWarning(anira.abi) },
        fetcher
      )
    )
    return ContractHandle.fromJson(anira, json)
  }

  /** Parse a contract's JSON text (`anira_contract_from_json`). */
  static fromJson(anira: WithAbi, json: string): ContractHandle {
    return new ContractHandle(anira.abi, anira.abi.anira_contract_from_json(json))
  }

  /** A Hard contract (`anira_contract_create_hard`) with the given fields. */
  static hard(anira: WithAbi, options: HardContractOptions): ContractHandle {
    const { abi } = anira
    const contract = new ContractHandle(
      abi,
      abi.anira_contract_create_hard(
        options.hostBlockMin,
        options.hostBlockMax ?? options.hostBlockMin,
        options.hostRate
      )
    )
    try {
      // The library's defaults where the options leave a field out, as anira::Hard's.
      if (options.hostBlockQuantum !== undefined)
        contract.hardHostBlockQuantum(options.hostBlockQuantum)
      if (options.budgetMs === undefined) {
        contract.hardBudget(anira_budget_kind.ANIRA_BUDGET_MEASURED)
      } else {
        contract.hardBudget(anira_budget_kind.ANIRA_BUDGET_EXPLICIT, options.budgetMs)
      }
      contract.hardWarmup(
        options.warmup ?? anira_warmup_mode.ANIRA_WARMUP_UNTIL_STABLE,
        options.warmupIterations ?? 0
      )
      if (options.execution !== undefined) contract.hardExecution(options.execution)
      if (options.driverRatio !== undefined) contract.hardDriverRatio(options.driverRatio)
      if (options.driverWait !== undefined) contract.hardDriverWait(options.driverWait)
      for (const [canonical, dtype] of Object.entries(options.ringDtypes ?? {})) {
        contract.hardRingDtype(canonical, dtype)
      }
      if (options.variantState !== undefined)
        contract.hardVariantState(options.variantState)
      if (options.edgeCost !== undefined) contract.edgeCost(options.edgeCost)
      if (options.scheduling !== undefined) contract.scheduling(options.scheduling)
    } catch (error) {
      contract.destroy()
      throw error
    }
    return contract
  }

  /**
   * An Async contract (`anira_contract_create_async`) with the given fields, the twin of
   * `anira::ContractHandle(anira::Async{...})`; the library's defaults where the options leave a
   * field out. `ContractHandle.async(anira, contract.async())` gives an equal contract.
   */
  static async(anira: WithAbi, options: AsyncContractOptions = {}): ContractHandle {
    const { abi } = anira
    const contract = new ContractHandle(abi, abi.anira_contract_create_async())
    try {
      if (options.deadlineMs !== undefined) contract.asyncDeadline(options.deadlineMs)
      contract.asyncPolicy(
        options.onLate ?? anira_late_policy.ANIRA_LATE_FINISH,
        options.parallel ?? 0,
        options.maxTickets ?? 0
      )
      if (options.windowMax !== undefined) contract.asyncWindowMax(options.windowMax)
      if (options.hostBlockMax !== undefined) contract.asyncHostBlockMax(options.hostBlockMax)
      if (options.edgeCost !== undefined) contract.edgeCost(options.edgeCost)
      if (options.scheduling !== undefined) contract.scheduling(options.scheduling)
    } catch (error) {
      contract.destroy()
      throw error
    }
    return contract
  }

  /**
   * Patch a Hard contract's host blocks (`anira_contract_hard_set_host_blocks`): the smallest and
   * largest block in elements of the model's anchor tensor and the host rate, the anchor's
   * elements per second (a block may be fractional). What the host provides carries the host
   * prefix (`hostBlockMin`, `hostBlockMax`, `hostRate`). With `hostBlockQuantum`, the quantum of
   * the range too; a refusal of either leaves the host blocks and the quantum as they were (the
   * four-argument `anira::ContractHandle::hard_host_blocks`).
   */
  hardHostBlocks(
    hostBlockMin: number,
    hostBlockMax: number,
    hostRate: number,
    hostBlockQuantum?: number
  ): this {
    // Store the new blocks, and put the old ones back where the quantum is refused.
    const old =
      hostBlockQuantum === undefined
        ? undefined
        : this.abi.anira_contract_hard_host_blocks(this.contract)
    this.abi.anira_contract_hard_set_host_blocks(
      this.contract,
      hostBlockMin,
      hostBlockMax,
      hostRate
    )
    if (hostBlockQuantum !== undefined && old !== undefined) {
      try {
        this.hardHostBlockQuantum(hostBlockQuantum)
      } catch (error) {
        this.abi.anira_contract_hard_set_host_blocks(
          this.contract,
          old.host_block_min,
          old.host_block_max,
          old.host_rate
        )
        throw error
      }
    }
    return this
  }

  /**
   * The quantum of this Hard contract's range (`anira_contract_hard_set_host_block_quantum`,
   * `anira::ContractHandle::hard_host_block_quantum`), whatever the host blocks; 0 declares none.
   * See `HardContractOptions.hostBlockQuantum`.
   */
  hardHostBlockQuantum(hostBlockQuantum: number): this {
    this.abi.anira_contract_hard_set_host_block_quantum(this.contract, hostBlockQuantum)
    return this
  }

  /**
   * The per-inference budget of this Hard contract (`anira_contract_hard_set_budget`,
   * `anira::ContractHandle::hard_budget`): `ANIRA_BUDGET_MEASURED`, what the warm-up pass
   * measures, or `ANIRA_BUDGET_EXPLICIT` with `explicitMs`.
   */
  hardBudget(kind: number, explicitMs = 0): this {
    this.abi.anira_contract_hard_set_budget(this.contract, kind, explicitMs)
    return this
  }

  /**
   * The warm-up pass of this Hard contract (`anira_contract_hard_set_warmup`,
   * `anira::ContractHandle::hard_warmup`): an `anira_warmup_mode`, with `ANIRA_WARMUP_FIXED`'s
   * count.
   */
  hardWarmup(mode: number, iterations = 0): this {
    this.abi.anira_contract_hard_set_warmup(this.contract, mode, iterations)
    return this
  }

  /**
   * Where the inferences of a handler prepared under this Hard contract run
   * (`anira_contract_hard_set_execution`, `anira::ContractHandle::hard_execution`): an
   * `anira_execution`; see `HardContractOptions.execution`.
   */
  hardExecution(execution: number): this {
    this.abi.anira_contract_hard_set_execution(this.contract, execution)
    return this
  }

  /**
   * The driver ratio of this Hard contract (`anira_contract_hard_set_driver_ratio`,
   * `anira::ContractHandle::hard_driver_ratio`): `ANIRA_DRIVER_RATIO_AUTO` or a share from 0 to
   * 1; see `HardContractOptions.driverRatio`.
   */
  hardDriverRatio(ratio: number): this {
    this.abi.anira_contract_hard_set_driver_ratio(this.contract, ratio)
    return this
  }

  /**
   * How the driver thread of this Hard contract waits (`anira_contract_hard_set_driver_wait`,
   * `anira::ContractHandle::hard_driver_wait`): an `anira_wait_strategy`; see
   * `HardContractOptions.driverWait`.
   */
  hardDriverWait(wait: number): this {
    this.abi.anira_contract_hard_set_driver_wait(this.contract, wait)
    return this
  }

  /**
   * The ring dtype of one tensor under this Hard contract, by canonical name
   * (`anira_contract_hard_set_ring_dtype`, `anira::ContractHandle::hard_ring_dtype`): the
   * element type the host's samples of that tensor carry and its ring holds as is; the spec's
   * dtype for every tensor never set. Nothing converts: a name that is no Streamed tensor is
   * `ANIRA_ERROR_CONFIG` at prepare, and so is a ring dtype that differs from the spec's dtype
   * unless a processor of the pipeline fills the phase that moves that ring and converts.
   */
  hardRingDtype(canonical: string, dtype: number): this {
    this.abi.anira_contract_hard_set_ring_dtype(this.contract, canonical, dtype)
    return this
  }

  /**
   * The state of a variant switch under this Hard contract
   * (`anira_contract_hard_set_variant_state`, `anira::ContractHandle::hard_variant_state`): an
   * `anira_variant_state`, `ANIRA_VARIANT_STATE_FRESH` (the library's default) or
   * `ANIRA_VARIANT_STATE_KEEP`; see `HardContractOptions.variantState`.
   */
  hardVariantState(state: number): this {
    this.abi.anira_contract_hard_set_variant_state(this.contract, state)
    return this
  }

  /**
   * The per-job deadline of this Async contract in milliseconds
   * (`anira_contract_async_set_deadline`, `anira::ContractHandle::async_deadline`); `undefined`
   * restores none. See `AsyncContractOptions.deadlineMs`.
   */
  asyncDeadline(deadlineMs: number | undefined): this {
    this.abi.anira_contract_async_set_deadline(this.contract, deadlineMs ?? -1)
    return this
  }

  /**
   * The scheduling policy of this Async contract (`anira_contract_async_set_policy`,
   * `anira::ContractHandle::async_policy`): an `anira_late_policy`, `parallel` and `maxTickets`,
   * 0 for auto. See `AsyncContractOptions`.
   */
  asyncPolicy(onLate: number, parallel: number, maxTickets: number): this {
    this.abi.anira_contract_async_set_policy(this.contract, onLate, parallel, maxTickets)
    return this
  }

  /**
   * The host's limit on one inference of a job under this Async contract, in anchor elements
   * (`anira_contract_async_set_window_max`, `anira::ContractHandle::async_window_max`);
   * `undefined` restores no limit (`ANIRA_UNBOUNDED`), which no number spells: -1 is refused
   * like 0. See `AsyncContractOptions.windowMax`.
   */
  asyncWindowMax(windowMax: number | undefined): this {
    // A fractional or non-finite value, and one past Number.MAX_SAFE_INTEGER (the C entry's bound,
    // which a number above it could wrap past at the i64 boundary), is refused as the C entry
    // refuses 0: INVALID_ARGUMENT.
    if (windowMax !== undefined && !Number.isSafeInteger(windowMax)) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira_contract_async_set_window_max: a window_max is a positive integer of at most ${Number.MAX_SAFE_INTEGER}, got ${windowMax}`
      )
    }
    // A limit not above 0 reaches the C entry as 0, which it refuses: ANIRA_UNBOUNDED (-1) is
    // spelled undefined here, as std::nullopt in anira::Async.
    this.abi.anira_contract_async_set_window_max(
      this.contract,
      windowMax === undefined ? ANIRA_UNBOUNDED : BigInt(windowMax > 0 ? windowMax : 0)
    )
    return this
  }

  /**
   * The host's block maximum under this Async contract, the longest continued job, in anchor
   * elements (`anira_contract_async_set_host_block_max`,
   * `anira::ContractHandle::async_host_block_max`); `undefined` restores none (0 to the C entry),
   * which no number spells: 0 is refused. See `AsyncContractOptions.hostBlockMax`.
   */
  asyncHostBlockMax(hostBlockMax: number | undefined): this {
    // A fractional or non-finite value, and one past Number.MAX_SAFE_INTEGER, is refused as the
    // C entry refuses a negative one: INVALID_ARGUMENT.
    if (hostBlockMax !== undefined && !Number.isSafeInteger(hostBlockMax)) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira_contract_async_set_host_block_max: a host_block_max is a positive integer of at most ${Number.MAX_SAFE_INTEGER}, got ${hostBlockMax}`
      )
    }
    // A maximum not above 0 reaches the C entry as -1, which it refuses: none (the C entry's 0) is
    // spelled undefined here, as std::nullopt in anira::Async.
    this.abi.anira_contract_async_set_host_block_max(
      this.contract,
      hostBlockMax === undefined ? 0n : BigInt(hostBlockMax > 0 ? hostBlockMax : -1)
    )
    return this
  }

  /**
   * The Async contract this handle holds, read back into its options
   * (`anira_contract_async_deadline`, `anira_contract_async_policy`,
   * `anira_contract_async_window_max`, `anira_contract_async_host_block_max`,
   * `anira_contract_edge_cost`, `anira_contract_scheduling`;
   * `anira::ContractHandle::async()`), a loaded one alike: every field present, an auto
   * `parallel` or `maxTickets` as 0, an auto `scheduling` as `AUTO` and 0, and `deadlineMs`,
   * `windowMax`, `hostBlockMax` and `edgeCost` `undefined` for none, no limit (`ANIRA_UNBOUNDED`),
   * none (0) and no limit.
   * Passing it to `ContractHandle.async` gives an equal contract. Throws an `AniraError` with
   * `ANIRA_ERROR_WRONG_CONTRACT` on a Hard contract.
   */
  async(): AsyncContractOptions {
    const deadlineMs = this.abi.anira_contract_async_deadline(this.contract)
    const policy = this.abi.anira_contract_async_policy(this.contract)
    const windowMax = this.abi.anira_contract_async_window_max(this.contract)
    const hostBlockMax = this.abi.anira_contract_async_host_block_max(this.contract)
    const edgeCost = this.abi.anira_contract_edge_cost(this.contract)
    return {
      deadlineMs: deadlineMs < 0 ? undefined : deadlineMs,
      onLate: policy.on_late,
      parallel: policy.parallel,
      maxTickets: policy.max_tickets,
      windowMax: windowMax === ANIRA_UNBOUNDED ? undefined : Number(windowMax),
      hostBlockMax: hostBlockMax === 0n ? undefined : Number(hostBlockMax),
      edgeCost: edgeCost === anira_edge_class.ANIRA_EDGE_UNKNOWN ? undefined : edgeCost,
      scheduling: this.abi.anira_contract_scheduling(this.contract),
    }
  }

  /**
   * The handler's scheduling class and value, on either contract kind
   * (`anira_contract_set_scheduling`, `anira::ContractHandle::scheduling`; see `Scheduling`):
   * `{ policy: ANIRA_SCHEDULING_AUTO, value: 0 }` restores `AUTO`. A refusal leaves the pair as
   * it was: `NORMAL` on a Hard contract throws an `AniraError` with `ANIRA_ERROR_CONFIG`, a value
   * outside the policy's range one with `ANIRA_ERROR_INVALID_ARGUMENT`.
   */
  scheduling(scheduling: Scheduling): this {
    this.abi.anira_contract_set_scheduling(
      this.contract,
      scheduling.policy,
      scheduling.value
    )
    return this
  }

  /**
   * The worst edge class a plan may take for any slot, on either contract kind
   * (`anira_contract_set_edge_cost`, `anira::ContractHandle::edge_cost`; an `anira_edge_class`
   * value): prepare drops a plan with a slot above it, any limit a plan with an
   * `ANIRA_EDGE_UNKNOWN` edge, and refuses with `ANIRA_ERROR_EDGE_UNREACHABLE` when no plan
   * remains. `undefined` restores no limit (`ANIRA_EDGE_UNKNOWN` to the C entry).
   */
  edgeCost(worstAllowed: number | undefined): this {
    this.abi.anira_contract_set_edge_cost(
      this.contract,
      worstAllowed ?? anira_edge_class.ANIRA_EDGE_UNKNOWN
    )
    return this
  }

  /** The `anira_contract*` the raw entries take. */
  native(): number {
    return this.contract
  }

  destroy(): void {
    this.abi.anira_contract_destroy(this.contract)
  }
}
