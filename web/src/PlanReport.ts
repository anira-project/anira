import { type AniraBindings, heap } from './abi/bindings'
import { AniraError } from './AniraError'
import {
  ANIRA_VARIANT_ANY,
  anira_engine,
  anira_provider,
  anira_status,
} from './abi/enums'

/**
 * What `PlanReport.find` looks for (`anira_plan_query`, as `anira::PlanQuery`): every field
 * names one property the plan must have; a field left out matches every plan.
 */
export type PlanQuery = {
  /** The variant index of the inference stage; any variant when left out. */
  variant?: number
  /** `anira_engine`; any engine when left out; `ANIRA_ENGINE_CUSTOM` beside `engineId`. */
  engine?: number
  /** The registered id of a custom engine (`engine` `ANIRA_ENGINE_CUSTOM`). */
  engineId?: string
  /** `anira_provider`; any provider when left out; `ANIRA_PROVIDER_CUSTOM` beside `providerId`. */
  provider?: number
  /** The name of a custom provider (`provider` `ANIRA_PROVIDER_CUSTOM`). */
  providerId?: string
}

/**
 * The backend fields of a `PlanQuery` (`anira::PlanQuery::Backend`): what
 * `InferenceHandler.setBackend` takes, an engine and a provider, each exact or left out.
 */
export type PlanQueryBackend = Omit<PlanQuery, 'variant'>

/** One plan of a report (`anira_plan_info`): the engine and provider it runs on, its budget. */
export type PlanInfo = {
  /**
   * The variant the plan runs: its index in the list `Pipeline.addInference` took, or the one
   * `InferenceHandler.addVariant` returned.
   */
  variant: number
  /** `anira_engine`; `ANIRA_ENGINE_CUSTOM` beside `engineId`. */
  engine: number
  /** `anira_provider`; `ANIRA_PROVIDER_CUSTOM` beside `providerId`. */
  provider: number
  /** The registered name of a custom engine, null for a built-in one. */
  engineId: string | null
  /**
   * The per-inference budget of this plan, in milliseconds: what the warm-up pass measured for it
   * under a measured budget, the contract's figure under an explicit one. For a flexible window,
   * whose calls vary in length, under a measured budget the estimate at the largest window a call
   * runs, `measuredHighMs`.
   */
  budgetMs: number
  /**
   * The `ANIRA_ENGINE_FLAG_*` promises of the plan's engine: a custom engine's descriptor's; 0 for
   * a built-in engine on the web (natively, every built-in engine sets
   * `ANIRA_ENGINE_FLAG_DYNAMIC_TIME` on the CPU path; no probe ran them under WebAssembly).
   */
  engineFlags: number
  /** The name of the plan's custom provider, null for one the enum names. */
  providerId: string | null
  /**
   * `anira_memory_kind`: the physical memory the plan's provider computes in, the fact a
   * device provider's slot classes follow. `ANIRA_MEMORY_UNIFIED` on a provider that runs
   * over host memory; on the web every device provider's is `ANIRA_MEMORY_UNKNOWN` (a
   * browser exposes no memory kind), its slots `ANIRA_EDGE_UNKNOWN`.
   */
  memoryKind: number
  /**
   * The inferences the warm-up pass ran for this plan at this prepare, for a flexible window every
   * measured length's pass together; 0 without a pass.
   */
  warmupIterations: number
  /**
   * The maximum of the pass's last four inference times in milliseconds, each timed on the
   * Worker that ran it (under inline execution on the page's main thread, which runs the pass
   * inside `prepare`: its figure stands in for the audio worklet's); for a flexible window the
   * pass at the largest window a call runs (`measuredHighMs`); 0 without a pass.
   */
  measuredMs: number
  /** The median of the same times; 0 without a pass. */
  medianMs: number
  /** `anira_warmup_outcome`: how the pass ended (`ANIRA_WARMUP_OUTCOME_NONE` without one). */
  warmupOutcome: number
  /**
   * The inferences of the session that run at once (1 for an exclusive session and under inline
   * execution).
   */
  rtParallel: number
  /**
   * The real-time factor: the plan's inference time (`measuredMs`, else `budgetMs`) over the
   * anchor's hop period; the plan keeps up while `rtFactor / rtParallel` stays below 1. For a
   * flexible window the worst over the windows its calls run, each window's time estimated from
   * the measured points (usually at the smallest window, where an inference's overhead weighs
   * most).
   */
  rtFactor: number
  /**
   * `anira_rt_verdict`: comfortable below a load of 0.75, marginal below 1, else not real-time;
   * under inline execution the inline load, the largest share of a host block's period the
   * inferences that block completes take on the driver thread, comfortable below the resolved
   * driver ratio (`InferenceHandler.getDriverRatio`), marginal below 1, else not real-time (the
   * audio thread's render overruns); `ANIRA_RT_UNMEASURED` without a measurement. An estimate at
   * prepare; an offline render is never gated by it.
   */
  rtVerdict: number
  /**
   * `anira_plan_state`: `ANIRA_PLAN_READY`, or `ANIRA_PLAN_REMOVED` for a plan of a variant
   * `InferenceHandler.removeVariant` took out, whose row stays at its index with what it said.
   */
  state: number
  /**
   * What the processor's own `beforeInference` took inside the inferences `measuredMs` is taken
   * from, in milliseconds: the maximum of the hook's call over the same last four inferences,
   * timed on the Worker around the call, as the clock gave it (a browser coarsens it: a hook
   * faster than one step reads 0). `measuredMs` is at least this figure and at least
   * `afterInferenceMs`, and not always their sum: the three are maxima of possibly different
   * inferences. 0 wherever `hookSource` is `ANIRA_HOOK_SOURCE_NONE`. `preProcess` and
   * `postProcess` run on the audio thread, outside the inference time, and are in no figure of
   * the row.
   */
  beforeInferenceMs: number
  /** The same for the processor's own `afterInference`. */
  afterInferenceMs: number
  /**
   * `anira_hook_source`: where `beforeInferenceMs` and `afterInferenceMs` come from.
   * `ANIRA_HOOK_SOURCE_MEASURED`: the pass of this prepare timed them; `ANIRA_HOOK_SOURCE_REUSED`:
   * they came with the model's figure, which an earlier prepare measured with the same hooks;
   * `ANIRA_HOOK_SOURCE_ESTIMATED`: a plan `InferenceHandler.addVariant` brought, whose pass does
   * not call the processor (per hook the largest time the handler's ready plans report, with
   * `measuredMs` and `medianMs` the engine's pass plus both); `ANIRA_HOOK_SOURCE_NONE`: the row
   * has none (no processor, a processor that fills neither hook, or no measurement).
   */
  hookSource: number
  /**
   * `anira_execution`: where this plan's inferences run since the last prepare,
   * `ANIRA_EXECUTION_WORKER` (on the inference Workers) or `ANIRA_EXECUTION_INLINE` (on the
   * driver thread, inside the process call that completes the hop), never `ANIRA_EXECUTION_AUTO`,
   * which the prepare resolved (`HardContractOptions.execution`). The handler's, the same in
   * every row of a report and what `InferenceHandler.getExecution` answers; a plan
   * `InferenceHandler.addVariant` adds carries it, and a removed plan's row keeps what it said.
   */
  execution: number
  /**
   * The pickup margin the plan's latency is sized with, in milliseconds: under
   * `ANIRA_EXECUTION_WORKER` an idle Worker's worst pickup under the idle wait of the thread group
   * that runs the work (`ANIRA_WAIT_SPIN_BACKOFF` on the web), which the latency counts once per
   * call as a delay of a job's start beside the inference time; 0 under `ANIRA_EXECUTION_INLINE`,
   * whose process call runs its inferences itself. It costs no throughput: `rtFactor` and the
   * verdict leave it out. The handler's, the same in every row of a report; a plan
   * `InferenceHandler.addVariant` adds carries it, and a removed plan's row keeps what it said.
   */
  pickupMarginMs: number
  /**
   * The smallest window the warm-up measured, the anchor's window in anchor elements: for a
   * flexible window, whose calls vary in length, the smallest legal window; for a fixed window its
   * one window, which `measuredHighWindow` repeats; 0 without a measurement. Every window's
   * inference time is estimated from the measured points: the line through the low and the high
   * point, or where the middle point lies above it by more than the warm-up's stability tolerance
   * (20 % of `measuredMidMs`, at least one step of the clock) the parabola through all three, only
   * inside [`measuredLowWindow`,
   * `measuredHighWindow`]. The prepare's log says which.
   */
  measuredLowWindow: number
  /**
   * The middle window the warm-up measured: for a flexible window the legal window nearest the
   * middle of the two ends; 0 for a fixed window, for a flexible one without a legal window
   * between its ends, and without a measurement.
   */
  measuredMidWindow: number
  /**
   * The largest window the warm-up measured: for a flexible window the largest window a call runs,
   * measured first; for a fixed window its one window; 0 without a measurement.
   */
  measuredHighWindow: number
  /** What the warm-up measured at `measuredLowWindow`, in milliseconds; 0 without that point. */
  measuredLowMs: number
  /** What the warm-up measured at `measuredMidWindow`, in milliseconds; 0 without that point. */
  measuredMidMs: number
  /**
   * What the warm-up measured at `measuredHighWindow`, in milliseconds: `measuredMs`; 0 without a
   * measurement.
   */
  measuredHighMs: number
}

/** One slot of a plan (`anira_plan_slot`): the edge its tensor takes into the engine. */
export type PlanSlot = {
  slot: number
  /** True for an input slot. */
  isInput: boolean
  /**
   * `anira_domain` where the data enters the slot's edge and where it leaves it: the host's
   * side first for an input, the engine's for an output.
   */
  fromDomain: number
  toDomain: number
  /** `anira_edge_class`: where the edge taken moves the slot's bytes. */
  edgeClass: number
  allocateClass: number
  /**
   * `anira_wait_strategy`: how the driver thread waits for a completion on this edge, the
   * handler's `driverWait` as the prepare resolved it (always `ANIRA_WAIT_SPIN_BACKOFF` on the
   * web).
   */
  waitStrategy: number
  recipe: string | null
  /** Why the edge is what it is; who moves the bytes is `movedBy`. */
  reason: string | null
  /** `anira_role`. */
  role: number
  /** `anira_binding`. */
  binding: number
  /** `anira_dtype` of the slot's spec: the model tensor's. */
  dtype: number
  /** `anira_dtype` of the slot's ring (the host end of a Streamed tensor), 0 without one. */
  ringDtype: number
  /**
   * `anira_mover_flags` bits: who executes the slot's moves, an OR of `ANIRA_MOVER_ANIRA` (anira's own
   * code: an engine adapter's copy) and `ANIRA_MOVER_ENGINE` (the engine's runtime);
   * `ANIRA_MOVER_NONE` on a zero-copy edge.
   */
  movedBy: number
  /**
   * True where the slot's window was derived, its Streamed or Buffer spec declaring none (no
   * `"window"` in the model file): from a fixed Time extent the window of that extent, from a
   * dynamic one a flexible window, a Streamed one reported at the smallest anchor hop. False for a
   * declared window and for a slot without one.
   */
  windowDerived: boolean
  /**
   * The window the slot runs at, in elements along its Time axis per inference (a flexible one
   * the smallest a call runs; for a Buffer slot under Async its effective maximum); 0 for a slot
   * without a window (Static, State, a Buffer without a Time axis or with a data-dependent one).
   */
  window: number
  /**
   * The elements the slot advances per inference, its window less the overlap; 0 for a slot that
   * never advances (Static, State, Buffer).
   */
  hop: number
}

/** One extension a plan consumes (`anira_plan_ext`). */
export type PlanExtension = {
  /** Its index in the plan's extension list. */
  index: number
  host: string | null
  /** The extension kind, its registered reverse-URI name. */
  kind: string | null
  consumer: string | null
}

// The wasm32 layouts of the three Tier-2 rows (anira/abi/handler.h): 4-byte pointers, the
// double of anira_plan_info at 24, its memory_kind in the tail at 44, the warm-up and
// real-time fields behind it (the doubles at 56, 64 and 80), the state at 96 (behind
// reserved2 at 92, with reserved3 at 100) and the hook fields behind that (the two doubles at
// 104 and 112, their source at 120, the execution at 124, the pickup margin's double at 128) and
// the measured points behind them (three int64_t windows at 136, 144 and 152, their three
// doubles at 160, 168 and 176, which end the record), the two int64_t of anira_plan_slot's tail at
// 64 and 72. The rows are enumerated
// at these strides (the entries take the caller's element size and write the fields the stride
// covers).
const PLAN_INFO = {
  size: 184,
  variant: 4,
  engine: 8,
  provider: 12,
  engineId: 16,
  budgetMs: 24,
}
const PLAN_INFO_TAIL = {
  engineFlags: 32,
  providerId: 40,
  memoryKind: 44,
  warmupIterations: 48,
  measuredMs: 56,
  medianMs: 64,
  warmupOutcome: 72,
  rtParallel: 76,
  rtFactor: 80,
  rtVerdict: 88,
  state: 96,
  beforeInferenceMs: 104,
  afterInferenceMs: 112,
  hookSource: 120,
  execution: 124,
  pickupMarginMs: 128,
  measuredLowWindow: 136,
  measuredMidWindow: 144,
  measuredHighWindow: 152,
  measuredLowMs: 160,
  measuredMidMs: 168,
  measuredHighMs: 176,
}
const PLAN_SLOT = {
  size: 80,
  slot: 4,
  isInput: 8,
  fromDomain: 12,
  toDomain: 16,
  edgeClass: 20,
  allocateClass: 24,
  waitStrategy: 28,
  recipe: 32,
  reason: 36,
  role: 40,
  binding: 44,
  dtype: 48,
  ringDtype: 52,
  movedBy: 56,
  windowDerived: 60,
  window: 64,
  hop: 72,
}
const PLAN_EXT = { size: 20, index: 4, host: 8, kind: 12, consumer: 16 }

/** An int64_t field of a row, as a number (every one a row holds is far below 2^53). */
const i64 = (m: AniraBindings['module'], row: number, offset: number) =>
  Number(heap(m).HEAP64[(row + offset) >>> 3])
// anira_plan_query and the anira_backend_id it holds at 8.
const PLAN_QUERY = { size: 28, variant: 4, backend: 8 }
const BACKEND_ID = { size: 20, engine: 4, provider: 8, engineId: 12, providerId: 16 }

/** @internal The bytes of an `anira_backend_id` record on wasm32. */
export const BACKEND_ID_SIZE = BACKEND_ID.size

/**
 * @internal Writes an `anira_backend_id` at `at` from the backend fields of a query, a field
 * left out as `ANIRA_ENGINE_NONE` / `ANIRA_PROVIDER_NONE` (any). The two ids are C strings the
 * caller placed (0 for none), which live as long as the record is read.
 */
export function writeBackendId(
  u32: Uint32Array,
  at: number,
  backend: PlanQueryBackend,
  engineId: number,
  providerId: number
): void {
  u32[at >>> 2] = BACKEND_ID.size
  u32[(at + BACKEND_ID.engine) >>> 2] = backend.engine ?? anira_engine.ANIRA_ENGINE_NONE
  u32[(at + BACKEND_ID.provider) >>> 2] =
    backend.provider ?? anira_provider.ANIRA_PROVIDER_NONE
  u32[(at + BACKEND_ID.engineId) >>> 2] = engineId
  u32[(at + BACKEND_ID.providerId) >>> 2] = providerId
}

/**
 * A plan report of a handler (`anira_plan_report`): one plan per variant, model entry and
 * candidate that matched, in plan order, with its slots and the extensions it consumes; what
 * `InferenceHandler.prepare` returns, as `anira::PlanReport` of `anira.hpp`. A view: it reads
 * the handler's report at every call, valid until the handler's next prepare or its destroy. A
 * plan is a dense index below `numPlans()`, what `InferenceHandler.setPlan` takes. A handler
 * makes a new report at every prepare and at every `InferenceHandler.addVariant` and
 * `removeVariant` that succeeds, and leaves the earlier ones of that prepare as they were: a
 * `PlanReport` taken before such a call keeps reading the rows it had, and
 * `InferenceHandler.planReport()` returns the newest.
 */
export class PlanReport {
  readonly abi: AniraBindings
  private readonly report: number

  constructor(abi: AniraBindings, report: number) {
    this.abi = abi
    this.report = report
  }

  /**
   * The number of plans, the rows of removed variants included
   * (`anira_plan_report_num_plans`).
   */
  numPlans(): number {
    return this.abi.anira_plan_report_num_plans(this.report)
  }

  /**
   * One row per plan, in plan order (`anira_plan_report_plans`). A plan keeps its index between
   * two prepares: `InferenceHandler.addVariant` appends rows, and `removeVariant` leaves the
   * rows of the variant it takes out where they are, their `state` `ANIRA_PLAN_REMOVED`
   * (`ANIRA_PLAN_READY` for every plan that runs). A prepare numbers the plans anew.
   */
  plans(): PlanInfo[] {
    return this.rows(
      PLAN_INFO.size,
      (count, out) =>
        this.abi.anira_plan_report_plans(this.report, PLAN_INFO.size, count, out),
      (m, row) => ({
        variant: heap(m).HEAPU32[(row + PLAN_INFO.variant) >>> 2],
        engine: heap(m).HEAPU32[(row + PLAN_INFO.engine) >>> 2],
        provider: heap(m).HEAPU32[(row + PLAN_INFO.provider) >>> 2],
        engineId: this.text(heap(m).HEAPU32[(row + PLAN_INFO.engineId) >>> 2]),
        budgetMs: heap(m).HEAPF64[(row + PLAN_INFO.budgetMs) >>> 3],
        engineFlags: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.engineFlags) >>> 2],
        providerId: this.text(heap(m).HEAPU32[(row + PLAN_INFO_TAIL.providerId) >>> 2]),
        memoryKind: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.memoryKind) >>> 2],
        warmupIterations: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.warmupIterations) >>> 2],
        measuredMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.measuredMs) >>> 3],
        medianMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.medianMs) >>> 3],
        warmupOutcome: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.warmupOutcome) >>> 2],
        rtParallel: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.rtParallel) >>> 2],
        rtFactor: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.rtFactor) >>> 3],
        rtVerdict: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.rtVerdict) >>> 2],
        state: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.state) >>> 2],
        beforeInferenceMs:
          heap(m).HEAPF64[(row + PLAN_INFO_TAIL.beforeInferenceMs) >>> 3],
        afterInferenceMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.afterInferenceMs) >>> 3],
        hookSource: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.hookSource) >>> 2],
        execution: heap(m).HEAPU32[(row + PLAN_INFO_TAIL.execution) >>> 2],
        pickupMarginMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.pickupMarginMs) >>> 3],
        measuredLowWindow: i64(m, row, PLAN_INFO_TAIL.measuredLowWindow),
        measuredMidWindow: i64(m, row, PLAN_INFO_TAIL.measuredMidWindow),
        measuredHighWindow: i64(m, row, PLAN_INFO_TAIL.measuredHighWindow),
        measuredLowMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.measuredLowMs) >>> 3],
        measuredMidMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.measuredMidMs) >>> 3],
        measuredHighMs: heap(m).HEAPF64[(row + PLAN_INFO_TAIL.measuredHighMs) >>> 3],
      })
    )
  }

  /** The input (`inputs` true) or output slots of one plan, in tensor order. */
  slots(plan: number, inputs: boolean): PlanSlot[] {
    const u32 = (m: AniraBindings['module'], row: number, offset: number) =>
      heap(m).HEAPU32[(row + offset) >>> 2]
    return this.rows(
      PLAN_SLOT.size,
      (count, out) =>
        this.abi.anira_plan_report_slots(
          this.report,
          plan,
          inputs,
          PLAN_SLOT.size,
          count,
          out
        ),
      (m, row) => ({
        slot: u32(m, row, PLAN_SLOT.slot),
        isInput: u32(m, row, PLAN_SLOT.isInput) !== 0,
        fromDomain: u32(m, row, PLAN_SLOT.fromDomain),
        toDomain: u32(m, row, PLAN_SLOT.toDomain),
        edgeClass: u32(m, row, PLAN_SLOT.edgeClass),
        allocateClass: u32(m, row, PLAN_SLOT.allocateClass),
        waitStrategy: u32(m, row, PLAN_SLOT.waitStrategy),
        recipe: this.text(u32(m, row, PLAN_SLOT.recipe)),
        reason: this.text(u32(m, row, PLAN_SLOT.reason)),
        role: u32(m, row, PLAN_SLOT.role),
        binding: u32(m, row, PLAN_SLOT.binding),
        dtype: u32(m, row, PLAN_SLOT.dtype),
        ringDtype: u32(m, row, PLAN_SLOT.ringDtype),
        movedBy: u32(m, row, PLAN_SLOT.movedBy),
        windowDerived: u32(m, row, PLAN_SLOT.windowDerived) !== 0,
        window: i64(m, row, PLAN_SLOT.window),
        hop: i64(m, row, PLAN_SLOT.hop),
      })
    )
  }

  /** The extensions one plan consumes (`anira_plan_report_exts`). */
  extensions(plan: number): PlanExtension[] {
    return this.rows(
      PLAN_EXT.size,
      (count, out) =>
        this.abi.anira_plan_report_exts(this.report, plan, PLAN_EXT.size, count, out),
      (m, row) => ({
        index: heap(m).HEAPU32[(row + PLAN_EXT.index) >>> 2],
        host: this.text(heap(m).HEAPU32[(row + PLAN_EXT.host) >>> 2]),
        kind: this.text(heap(m).HEAPU32[(row + PLAN_EXT.kind) >>> 2]),
        consumer: this.text(heap(m).HEAPU32[(row + PLAN_EXT.consumer) >>> 2]),
      })
    )
  }

  /**
   * The first plan, in plan order, that has every property the query names
   * (`anira_plan_report_find`, as `anira::PlanReport::find`; a row marked `ANIRA_PLAN_REMOVED`
   * is skipped): the index `InferenceHandler.setPlan` takes, or null when no plan has them
   * (where C++ returns an empty optional). Allocates nothing on the heap. A query against the
   * pair rule (`ANIRA_ENGINE_CUSTOM` without `engineId`, an id beside a built-in value) throws
   * an AniraError.
   */
  find(query: PlanQuery = {}): number | null {
    if (this.report === 0) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        'anira: the plan report of a handler that is not prepared'
      )
    }
    const m = this.abi.module
    const sp = m.stackSave()
    try {
      const engineId =
        query.engineId === undefined ? 0 : m.stringToUTF8OnStack(query.engineId)
      const providerId =
        query.providerId === undefined ? 0 : m.stringToUTF8OnStack(query.providerId)
      const q = m.stackAlloc(PLAN_QUERY.size)
      const u32 = heap(m).HEAPU32
      u32[q >>> 2] = PLAN_QUERY.size
      u32[(q + PLAN_QUERY.variant) >>> 2] = query.variant ?? ANIRA_VARIANT_ANY
      writeBackendId(u32, q + PLAN_QUERY.backend, query, engineId, providerId)
      try {
        return this.abi.anira_plan_report_find(this.report, q)
      } catch (error) {
        if (
          error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_NOT_FOUND
        ) {
          return null
        }
        throw error
      }
    } finally {
      m.stackRestore(sp)
    }
  }

  /** The `anira_plan_report*` the raw entries take (0 for a handler that is not prepared). */
  native(): number {
    return this.report
  }

  private text(ptr: number): string | null {
    return ptr === 0 ? null : this.abi.module.UTF8ToString(ptr)
  }

  // An enumeration: the count first (out NULL), then the rows at `stride`, read before the
  // buffer is freed.
  private rows<T>(
    stride: number,
    call: (count: number, out: number) => number,
    read: (m: AniraBindings['module'], row: number) => T
  ): T[] {
    if (this.report === 0) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        'anira: the plan report of a handler that is not prepared'
      )
    }
    const m = this.abi.module
    const count = m._malloc(4)
    if (count === 0) throw new RangeError('anira: out of memory for a plan report')
    try {
      heap(m).HEAPU32[count >>> 2] = 0
      call(count, 0)
      const n = heap(m).HEAPU32[count >>> 2]
      if (n === 0) return []
      const out = m._malloc(n * stride)
      if (out === 0) throw new RangeError('anira: out of memory for a plan report')
      try {
        heap(m).HEAPU8.fill(0, out, out + n * stride)
        for (let i = 0; i < n; i++) heap(m).HEAPU32[(out + i * stride) >>> 2] = stride
        call(count, out)
        const written = Math.min(heap(m).HEAPU32[count >>> 2], n)
        const result: T[] = []
        for (let i = 0; i < written; i++) result.push(read(m, out + i * stride))
        return result
      } finally {
        m._free(out)
      }
    } finally {
      m._free(count)
    }
  }
}
