import { type AniraBindings, heap } from './abi/bindings'
import { ANIRA_DTYPE_F32, anira_domain, anira_status } from './abi/enums'
import { anira_tensor } from './abi/layout'
import { AniraError } from './AniraError'
import { createAudioNode, type AniraAudioNode, type AudioNodeOptions } from './AudioNode'
import type { Context } from './Context'
import type { ContractHandle, Scheduling } from './ContractHandle'
import type { JobOptionsHandle } from './JobOptions'
import type { ModelConfig } from './ModelConfig'
import type { Pipeline } from './Pipeline'
import {
  BACKEND_ID_SIZE,
  PlanReport,
  writeBackendId,
  type PlanQueryBackend,
} from './PlanReport'
import { staticInputBytes, type InputSpec } from './staticInput'
import { Tensor, type TensorSession } from './Tensor'
import { EndPump, listEnded } from './EndPump'
import { Ticket } from './Ticket'

/**
 * A handler's job counts since its prepare (`anira_handler_job_counts`, the web's
 * `anira_job_counts`, camelCase): every submit that took a job, every one refused, the tickets
 * open now and the jobs pending now, and the ended jobs by status.
 */
export type JobCounts = {
  submitted: number
  refused: number
  open: number
  pending: number
  done: number
  late: number
  cancelled: number
  failed: number
}

// anira_job_counts on wasm32: nine 32-bit fields (a Tier-2 record; test/abi/em_jobs.c pins them).
const JOB_COUNTS_FIELDS = [
  'submitted',
  'refused',
  'open',
  'pending',
  'done',
  'late',
  'cancelled',
  'failed',
] as const
const JOB_COUNTS_SIZE = 4 * (1 + JOB_COUNTS_FIELDS.length)

/**
 * A handler (`anira_handler`): one stream through a pipeline on a context's core, the web twin
 * of `anira::InferenceHandler` of `anira.hpp`, member for member (camelCase for snake_case).
 * Prepare it with a contract (a `PlanReport` back), then stream through it with an audio node
 * (`createAudioNode`). Where the web differs: the Hard process, push and pop forms are the audio
 * node's (`createAudioNode`: the C render callback calls them on the audio thread), a failed
 * `setStaticInput` throws an `AniraError` where `set_static_input` returns its status (`setPlan`,
 * `setVariant`, `setBackend` and `rtError` return theirs, as in C++), and the handler is
 * destroyed with `destroy()` (no RAII): its audio nodes first, then the handler. `prepare`,
 * `addVariant`, `removeVariant`, `destroy` and the `prepare` of an audio node of
 * `createAudioNode` are the handler's control entries: each runs on the main thread and blocks
 * it until it is done. `addVariant` and `removeVariant` are made to
 * run while an audio node streams through the handler (the worklet's render callback is the
 * driver thread); `prepare` is refused then.
 *
 * Under an Async contract the handler takes jobs from the main thread: `submit` hands out a
 * `Ticket` per job, whose `done` settles once the job has ended; `ended` lists the ended
 * tickets, `jobCounts` counts, and `allocateInput` and `allocateOutput` hand out the handler's
 * own tensors, which bind in place. Where the web differs from `anira.hpp`: no `wait_ended` and
 * no `for_each_ended` (the page's main thread may not block, and the handler's end pump reads
 * every job's end itself: it waits on the handler's end word with `Atomics.waitAsync`, lists
 * the ended tickets, closes them and settles their `done`; see `Ticket`); a refused submit
 * throws an `AniraError` (`ANIRA_ERROR_CAPACITY` for a full ticket table, the back-pressure:
 * await a `done` and submit again) where `submit` returns its status; `submit` refuses another
 * handler's tensor of `allocateInput` or `allocateOutput`, which `anira_handler_submit` only
 * documents (its handler's prepare and destroy free it without waiting for this handler's jobs);
 * and `destroy()` inside a callback of the handler's own control entry throws, where the C entry
 * does nothing (the package would otherwise take a live handler for destroyed) or, from a
 * processor's `release`, destroys the handler twice.
 */
export class InferenceHandler {
  readonly abi: AniraBindings
  private readonly handler: number
  /** The model's input specs (the same in every variant), which `setStaticInput` writes in. */
  private readonly inputs: readonly InputSpec[]
  /** The end pump of the package's submits, made by the first. */
  private pump: EndPump | null = null
  /**
   * The session the tensors of `allocateInput` and `allocateOutput` belong to, which a prepare
   * that releases it and the destroy end for all of them at once (`releaseSession`).
   */
  private session: TensorSession = { live: true }
  /** The session's tensors not given back with `freeTensor` yet. */
  private readonly allocated = new Set<Tensor>()
  /** The control entries of this handler on the stack now (`control`). */
  private controlDepth = 0

  private constructor(abi: AniraBindings, handler: number, inputs: readonly InputSpec[]) {
    this.abi = abi
    this.handler = handler
    this.inputs = inputs
  }

  /** `anira_handler_create`: copies the pipeline, which can be destroyed right after. */
  static create(context: Context, pipeline: Pipeline): InferenceHandler {
    return new InferenceHandler(
      context.abi,
      context.abi.anira_handler_create(context.native(), pipeline.native()),
      pipeline.inputSpecs()
    )
  }

  /**
   * `anira_handler_prepare`: copies the contract, which can be destroyed right after, and
   * returns the plan report of this prepare (`planReport()`). Refused while an audio node streams
   * through the handler: re-prepare through the node (`audioNode.prepare(contract)`).
   *
   * A prepare ends every job of the handler's ticket table, as `anira.hpp`'s does (the queued
   * ones `CANCELLED` without a wake, the running ones waited for), and drops the table: the end
   * pump reads the ends it can first, and the `done` of every job still open behind the call
   * resolves `ANIRA_TICKET_FAILED` (its end is never read); await the jobs first. The tensors of
   * `allocateInput` and `allocateOutput` go with the session (their `data()` throws) from the
   * start of the call (the C entry frees them before a JavaScript processor's `prepare` and the
   * inline warm-up's hooks run), also behind a refused prepare that released it; one refused
   * before it touched the session keeps both.
   */
  prepare(contract: ContractHandle): PlanReport {
    this.settleEnded()
    // The session's tensors end before the C call: it frees them before it runs the processor's
    // prepare and the inline warm-up's hooks, which may not read them. A refusal that kept the
    // session gives them back below.
    const session = this.session
    session.live = false
    let released = true
    try {
      this.control(() => this.abi.anira_handler_prepare(this.handler, contract.native()))
    } catch (error) {
      // A refusal that released the session leaves the handler unprepared; one ahead of it
      // (a TypeScript throw, a call from inside a callback) leaves the Async session answering.
      released = this.readJobCounts() === null
      throw error
    } finally {
      // The session's tensors first, so that a deferred destroy behind a job's give-back never
      // calls into the released session.
      if (released) {
        this.releaseSession()
      } else {
        session.live = true
      }
      this.pump?.forgetGone()
    }
    return this.planReport()
  }

  /**
   * The newest report (`anira_handler_plan_report`): the one of the last prepare, or the one a
   * later `addVariant` or `removeVariant` published; a view until the next prepare. A
   * `PlanReport` taken earlier keeps the rows it had: read this again behind either call.
   */
  planReport(): PlanReport {
    return new PlanReport(this.abi, this.abi.anira_handler_plan_report(this.handler))
  }

  /** The entries a prepared handler holds in flight at once (`anira_handler_num_entries`). */
  numEntries(): number {
    return this.abi.anira_handler_num_entries(this.handler)
  }

  /** The latency of output `slot` in samples (`anira_handler_get_latency`). */
  getLatency(slot = 0): number {
    return this.abi.anira_handler_get_latency(this.handler, slot)
  }

  /**
   * The latency of every output slot in samples, in slot order, 0 for one that is not Streamed
   * (`anira_handler_get_latencies`).
   */
  getLatencies(): number[] {
    const m = this.abi.module
    const count = m._malloc(4)
    if (count === 0) throw new RangeError('anira: out of memory for the latencies')
    try {
      heap(m).HEAPU32[count >>> 2] = 0
      this.abi.anira_handler_get_latencies(this.handler, count, 0)
      const n = heap(m).HEAPU32[count >>> 2]
      if (n === 0) return []
      const out = m._malloc(n * 4)
      if (out === 0) throw new RangeError('anira: out of memory for the latencies')
      try {
        this.abi.anira_handler_get_latencies(this.handler, count, out)
        return Array.from(heap(m).HEAPU32.subarray(out >>> 2, (out >>> 2) + n))
      } finally {
        m._free(out)
      }
    } finally {
      m._free(count)
    }
  }

  /**
   * Write a Static input whole from the main thread (`anira_handler_set_static_input`), in the
   * spec's dtype and extents: a typed array of the spec's element type, any `ArrayBufferView` of
   * exactly the spec's bytes, or plain numbers in the spec's order, converted to its element
   * type. For a handler no audio node drives (an audio node serves its Static inputs itself: its
   * AudioParams and its own `setStaticInput`). Legal beside a running stream: the thread that
   * drives the handler takes the value stored last and never waits for this store.
   */
  setStaticInput(slot: number, values: ArrayBufferView | ArrayLike<number>): void {
    const spec = this.inputs[slot]
    if (spec === undefined) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira: setStaticInput: no input slot ${slot}`
      )
    }
    const bytes = staticInputBytes(spec, values)
    const m = this.abi.module
    const shapeBytes = spec.shape.length * 8
    const block = m._malloc(bytes.length + 8 + shapeBytes + anira_tensor.size)
    if (block === 0) throw new RangeError('anira: out of memory for a Static input')
    try {
      // The data at the block's start (malloc's alignment covers every element size), then
      // the shape (int64) and the record.
      const data = block
      heap(m).HEAPU8.set(bytes, data)
      const shape = (data + bytes.length + 7) & ~7
      spec.shape.forEach(
        (extent, i) => (heap(m).HEAP64[(shape >>> 3) + i] = BigInt(extent))
      )
      const tensor = shape + shapeBytes
      this.abi.anira_tensor_init_host(tensor, data, spec.dtype, spec.shape.length, shape)
      this.abi.anira_handler_set_static_input(this.handler, slot, tensor)
    } finally {
      m._free(block)
    }
  }

  /**
   * The last real-time failure recorded on the handler, `ANIRA_OK` for none since the last
   * prepare or reset (`anira_handler_rt_error`): returned, as the C++ member returns it, never
   * thrown.
   */
  rtError(): number {
    return this.abi.anira_handler_rt_error(this.handler)
  }

  /**
   * Select the plan the next chunk runs on, a dense index of the report
   * (`anira_handler_set_plan`), and return the entry's status, an `anira_status`, as
   * `anira::InferenceHandler::set_plan` does: `ANIRA_OK`, or the refusal, with the selection as
   * it was; never thrown. The row of a removed variant (`ANIRA_PLAN_REMOVED`) is
   * `ANIRA_ERROR_NOT_FOUND`, an index out of range `ANIRA_ERROR_CONFIG` and a handler that is
   * not prepared `ANIRA_ERROR_NOT_PREPARED`, each in `rtError()` too. Like `setVariant` and
   * `setBackend` it returns `ANIRA_ERROR_CONCURRENT_CALL`, with nothing in `rtError()`, while
   * another call of the three is inside the handler in another scope (a Worker or the worklet
   * beside the main thread): call again.
   */
  setPlan(plan: number): number {
    return this.abi.anira_handler_set_plan(this.handler, plan)
  }

  /** The selected plan (`anira_handler_get_plan`). */
  getPlan(): number {
    return this.abi.anira_handler_get_plan(this.handler)
  }

  /**
   * The driver ratio the last prepare resolved from its contract (`anira_handler_get_driver_ratio`,
   * as `anira::InferenceHandler::get_driver_ratio`): `HardContractOptions.driverRatio`, or what
   * `ANIRA_DRIVER_RATIO_AUTO` resolved to; `ANIRA_DRIVER_RATIO_AUTO` while unprepared.
   */
  getDriverRatio(): number {
    return this.abi.anira_handler_get_driver_ratio(this.handler)
  }

  /**
   * Where the last prepare runs the handler's inferences (`anira_handler_get_execution`, as
   * `anira::InferenceHandler::get_execution`): `ANIRA_EXECUTION_WORKER` on the inference
   * Workers or `ANIRA_EXECUTION_INLINE` in the process call on the driver thread (an audio
   * node's render callback), never `ANIRA_EXECUTION_AUTO` once prepared, which the prepare
   * resolved, and never `ANIRA_EXECUTION_HYBRID` on the web; what every row of the plan report
   * says (`PlanInfo.execution`). `ANIRA_EXECUTION_AUTO`, nothing resolved, while unprepared, as
   * `getDriverRatio` answers `ANIRA_DRIVER_RATIO_AUTO`.
   */
  getExecution(): number {
    return this.abi.anira_handler_get_execution(this.handler)
  }

  /**
   * The scheduling class and value the last prepare resolved from its contract
   * (`anira_handler_get_scheduling`, as `anira::InferenceHandler::get_scheduling`):
   * `HardContractOptions.scheduling`, or what `AUTO` resolved to (a Hard handler:
   * `ANIRA_SCHEDULING_REALTIME`, priority 80), never `AUTO` once prepared; `AUTO` and 0, nothing
   * resolved, while unprepared, as `getExecution` answers `ANIRA_EXECUTION_AUTO`.
   */
  getScheduling(): Scheduling {
    return this.abi.anira_handler_get_scheduling(this.handler)
  }

  /**
   * Select the variant the next chunk runs, on the backend that runs now
   * (`anira_handler_set_variant`, as `anira::InferenceHandler::set_variant`): the plan of `variant`
   * (its position in the list `Pipeline.addInference` took) on the selected plan's engine and
   * provider. One axis of the selection moves, the other stays. Returns the entry's status, an
   * `anira_status`, never thrown: `ANIRA_ERROR_NOT_FOUND`, with the selection as it was and the
   * status in `rtError()`, when the variant has no plan on that backend, or was removed;
   * `ANIRA_ERROR_NOT_PREPARED` and `ANIRA_ERROR_CONCURRENT_CALL` as `setPlan`. What the switch
   * does to the model's state is the contract's (`HardContractOptions.variantState`).
   */
  setVariant(variant: number): number {
    return this.abi.anira_handler_set_variant(this.handler, variant)
  }

  /**
   * Select the backend the next chunk runs on, for the variant that runs now
   * (`anira_handler_set_backend`, as `anira::InferenceHandler::set_backend`): the first plan of
   * the selected plan's variant with every property `backend` names, an engine and a provider,
   * each exact or left out, as `PlanReport.find` reads them
   * (`handler.setBackend({ engine: anira_engine.ANIRA_ENGINE_ONNXRUNTIME })`). Returns the
   * entry's status, an `anira_status`, never thrown. With the selection as it was and the status
   * in `rtError()`: `ANIRA_ERROR_NOT_FOUND` when the variant has no plan there, and
   * `ANIRA_ERROR_INVALID_ARGUMENT` for a backend against the pair rule (`ANIRA_ENGINE_CUSTOM`
   * without `engineId`, an id beside a built-in value). `ANIRA_ERROR_NOT_PREPARED` and
   * `ANIRA_ERROR_CONCURRENT_CALL` as `setPlan`. A backend switch inside one variant keeps the
   * model's state.
   */
  setBackend(backend: PlanQueryBackend): number {
    const m = this.abi.module
    const sp = m.stackSave()
    try {
      const engineId =
        backend.engineId === undefined ? 0 : m.stringToUTF8OnStack(backend.engineId)
      const providerId =
        backend.providerId === undefined ? 0 : m.stringToUTF8OnStack(backend.providerId)
      const record = m.stackAlloc(BACKEND_ID_SIZE)
      writeBackendId(heap(m).HEAPU32, record, backend, engineId, providerId)
      return this.abi.anira_handler_set_backend(this.handler, record)
    } finally {
      m.stackRestore(sp)
    }
  }

  /**
   * Add a model of the stage's form to the handler (`anira_handler_add_variant`, as
   * `anira::InferenceHandler::add_variant`) and return its variant index (`PlanInfo.variant`,
   * what `setVariant` takes): the next one of the inference stage, which no variant of the
   * handler had before. A control entry like `prepare`: it runs on the main thread and blocks
   * it. Unlike `prepare` it is legal while an audio node streams through the handler, and the
   * stream keeps playing.
   *
   * On an unprepared handler the variant joins the handler's copy of the pipeline, and the next
   * prepare builds it. On a prepared handler the model is validated under the contract of the
   * last prepare, and its plans are built and measured beside the stream, in a session of their
   * own: the models load, and the contract's warm-up pass runs for every new plan without a
   * stored figure, on the inference Workers, which it shares with the stream meanwhile (a
   * JavaScript engine's `load` and `process` run there for the new model between the calls for
   * the playing one). The call blocks the main thread for all of it, as long as a prepare does
   * for those plans; a pass needs the Workers in their loops (`await context.ready()` first, as
   * before a prepare). An add keeps the handler's execution: beside an inline stream
   * (`getExecution()`) the new plans run inline too, their pass runs on the main thread itself
   * and needs no Worker, and a variant with a plan on a JavaScript engine is refused (such an
   * engine runs on the Workers alone). It then appends the plans behind the existing ones and
   * publishes a new report: read `planReport()` again (a `PlanReport` taken earlier keeps the
   * rows it had). A
   * plan keeps its index between two prepares; a prepare numbers the plans anew and keeps the
   * variants' indices. The selection, the latency (`getLatency`) and `numEntries()` do not
   * change: `setVariant` or `setPlan` selects the new variant, and what the switch does to the
   * model's state is the contract's (`HardContractOptions.variantState`).
   *
   * The processor is not called: it is not prepared again (every variant has the same shapes)
   * and no phase of it runs for the build, so the pass of an added plan measures the engine
   * alone. The plan's figure is that time plus the times the processor's `beforeInference` and
   * `afterInference` took at the last prepare (per hook the largest the handler's ready plans
   * report): `PlanInfo.measuredMs` and `medianMs` carry the sum, `beforeInferenceMs` and
   * `afterInferenceMs` the two times, and `hookSource` reads `ANIRA_HOOK_SOURCE_ESTIMATED`. The
   * estimate is exact unless a hook takes longer for one variant or backend than for another;
   * the next prepare measures the whole. An internal latency other than the
   * reported one and an inference time above the budget the stream is sized for are one warning
   * each, never a refusal. The model is copied: `model` can be destroyed right after.
   *
   * A refused call throws an `AniraError` with the status and the reason and leaves the handler
   * as it was (nothing is published, everything the call built is released):
   * `ANIRA_ERROR_CONFIG` for a rule the model breaks, a form other than the handler's (the
   * message names the variant, the slot and the property; a model of another form is another
   * handler) or a variant without a plan; on a prepared handler also what a load failed with
   * (`ANIRA_ERROR_NO_SUCH_FILE`, `ANIRA_ERROR_MODEL_LOAD`, `ANIRA_ERROR_ENGINE`),
   * `ANIRA_ERROR_EDGE_UNREACHABLE` when no plan of the variant is within the contract's edge
   * cost, `ANIRA_ERROR_INVALID_STATE` when the warm-up finds no Worker inside its loop, and
   * `ANIRA_ERROR_NOT_SUPPORTED` for a variant with a plan on a JavaScript engine beside an inline
   * stream (the message names the plan, the engine and the remedy).
   * `ANIRA_ERROR_INVALID_STATE` too when called from inside a callback of a control entry of
   * this handler (a JavaScript processor's `prepare`).
   */
  addVariant(model: ModelConfig): number {
    return this.control(() =>
      this.abi.anira_handler_add_variant(this.handler, model.native())
    )
  }

  /**
   * Remove a variant from the handler and free what only it held
   * (`anira_handler_remove_variant`, as `anira::InferenceHandler::remove_variant`). A control
   * entry like `addVariant`: it runs on the main thread and blocks it, and it is legal while an
   * audio node streams through the handler. On an unprepared handler the variant leaves the
   * handler's copy of the pipeline. On a prepared handler its plans leave the table: their rows
   * stay at their indices, marked `ANIRA_PLAN_REMOVED` (`PlanInfo.state`) in a new report (read
   * `planReport()` again; a `PlanReport` taken earlier keeps the rows it had);
   * `PlanReport.find`, `setVariant` and `setBackend` skip them, and `setPlan` on one returns
   * `ANIRA_ERROR_NOT_FOUND`. The call then waits until the render quantum the worklet is inside
   * has returned and until the variant's inferences in flight have ended, without a timeout
   * (their chunks are delivered; a node that is not rendering holds nothing back), and releases
   * the models: a model no other plan of any handler runs is unloaded. It returns when the
   * module's memory is released; what a JavaScript engine loaded for the model in the Workers
   * (its `Engine.Loaded` objects) is destroyed by each Worker at its next look at the run list, at
   * once for a parked one, which this call does not wait for.
   *
   * The variant's index is never given out again (`addVariant` continues behind the highest
   * index the stage has had); a later prepare keeps the indices of the variants that remain and
   * numbers the plans anew, without the removed rows. `numEntries()` and the latency do not
   * change before the next prepare, also when the removed variant had the largest internal
   * latency. Read `getPlan()` again: a selection of one of the variant's plans that raced the
   * call was moved to the first ready plan.
   *
   * A refused call throws an `AniraError` and changes nothing: `ANIRA_ERROR_NOT_FOUND` for an
   * index that names no variant of the handler, or one that was removed;
   * `ANIRA_ERROR_INVALID_STATE` for the last variant the handler has, for the variant of the
   * selected plan (select a plan of another variant first: `setVariant`), and when called from
   * inside a callback of a control entry of this handler.
   */
  removeVariant(variant: number): void {
    this.control(() => this.abi.anira_handler_remove_variant(this.handler, variant))
  }

  /**
   * Submit a job (`anira_handler_submit`, as `anira::InferenceHandler::submit`) and return its
   * `Ticket`, whose `done` settles once the job has ended (see `Ticket`). One tensor per slot of
   * each of the model's lists, as the C entry takes them: a Buffer input's whole tensor, a Static
   * input's value, a Streamed input's stretch, and per output its destination; `null` for the
   * empty tensor (a State slot's, a Static input that takes the stored value, an output the job
   * discards). `options` are a `JobOptionsHandle`'s (left out: the defaults); `deadlineMs` is
   * absolute in `anira_now_ms`, negative (the default) for the contract's; `jobUserData` is any
   * value, which `Ticket.userData` gives back. The job borrows the tensors until `done` settles:
   * a `Tensor.destroy()` meanwhile waits for it. A tensor another handler's `allocateInput` or
   * `allocateOutput` made is refused (`ANIRA_ERROR_INVALID_ARGUMENT`, naming the slot): that
   * handler's prepare and destroy free it without waiting for this handler's jobs. Legal from
   * the page's main thread (`ANIRA_NONBLOCKING` in C).
   *
   * A refused submit throws an `AniraError`, where `anira.hpp`'s returns its status, and leaves
   * no job: `ANIRA_ERROR_CAPACITY` for a full ticket table (the back-pressure: await a `done` and
   * submit again), and the C entry's refusals (`ANIRA_ERROR_NOT_PREPARED` before a prepare,
   * `ANIRA_ERROR_WRONG_CONTRACT` for a handler prepared under a Hard contract,
   * `ANIRA_ERROR_CONFIG` for a tensor its slot does not take, naming the slot, and the rest
   * `anira_handler_submit` lists). The tensors are checked slot by slot before anything is
   * submitted, each refusal naming its slot: a destroyed `Tensor` (or one whose handler's session
   * went) first, `ANIRA_ERROR_INVALID_STATE`, then another handler's, as above.
   */
  submit(
    inputs: readonly (Tensor | null)[],
    outputs: readonly (Tensor | null)[],
    options?: JobOptionsHandle,
    deadlineMs = -1,
    jobUserData?: unknown
  ): Ticket {
    const tensors = [...inputs, ...outputs]
    // Every tensor checked before anything is submitted, slot by slot: live, and no other
    // handler's.
    const records = tensors.map((tensor, i) => {
      if (tensor === null) return 0
      const slot = i < inputs.length ? `input ${i}` : `output ${i - inputs.length}`
      let record: number
      try {
        record = tensor.native()
      } catch (error) {
        if (!(error instanceof AniraError)) throw error
        throw new AniraError(
          error.status,
          `anira: InferenceHandler.submit: ${slot}: ${error.message}`
        )
      }
      const maker = tensor.handlerOf()
      if (maker !== null && maker !== this.handler) {
        throw new AniraError(
          anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
          `anira: InferenceHandler.submit: ${slot}: the tensor is another handler's ` +
            "(its allocateInput or allocateOutput), which that handler's prepare and destroy " +
            "free without waiting for this handler's jobs"
        )
      }
      return record
    })
    const m = this.abi.module
    const sp = m.stackSave()
    let value: number
    try {
      // The C entry copies the descriptors: one array of them on the stack, inputs first.
      const array = m.stackAlloc(Math.max(tensors.length, 1) * anira_tensor.size)
      const emptyShape = m.stackAlloc(8)
      heap(m).HEAP64[emptyShape >>> 3] = 0n
      records.forEach((record, i) => {
        const at = array + i * anira_tensor.size
        if (record === 0) {
          this.abi.anira_tensor_init_host(at, 0, ANIRA_DTYPE_F32, 1, emptyShape)
        } else {
          heap(m).HEAPU8.copyWithin(at, record, record + anira_tensor.size)
        }
      })
      value = this.abi.anira_handler_submit(
        this.handler,
        array,
        inputs.length,
        array + inputs.length * anira_tensor.size,
        outputs.length,
        options?.native() ?? 0,
        deadlineMs,
        0
      )
    } finally {
      m.stackRestore(sp)
    }
    const borrowed = tensors.filter((tensor): tensor is Tensor => tensor !== null)
    for (const tensor of borrowed) tensor.borrow()
    const ticket = new Ticket(
      this.abi,
      this.handler,
      value,
      inputs.length,
      outputs.length,
      borrowed,
      jobUserData
    )
    this.pump ??= new EndPump(this.abi, this.handler)
    this.pump.track(ticket)
    return ticket
  }

  /**
   * The open tickets whose jobs have ended, earliest end first (`anira_handler_ended`, as
   * `anira::InferenceHandler::ended`): their values, as `Ticket.native()` gives them. A ticket
   * stays listed until it is closed; the end pump closes those of the package's submits once it
   * has read them (behind their `done`), so the list holds them only meanwhile, and the tickets of
   * jobs a page submitted through the raw C entry until it closes them. Returned where the C++
   * member fills a span.
   */
  ended(): number[] {
    return listEnded(this.abi, this.handler)
  }

  /**
   * The handler's job counts since its prepare (`anira_handler_job_counts`, as
   * `anira::InferenceHandler::job_counts`); all 0 before an Async prepare.
   */
  jobCounts(): JobCounts {
    // Not prepared under an Async contract: the zeros the C++ member answers.
    return (
      this.readJobCounts() ??
      (Object.fromEntries(JOB_COUNTS_FIELDS.map((field) => [field, 0])) as JobCounts)
    )
  }

  /**
   * A tensor of the handler's for input `slot` (`anira_handler_allocate_input`, as
   * `anira::InferenceHandler::allocate_input`): host memory of anira's, zeroed, packed, on the
   * plans' alignment, which every plan binds in place. `shape` left out for the spec's own (a
   * slot whose Time axis the job sets needs one). The handler keeps it until `freeTensor` (or
   * its `destroy()`), its next prepare or its destroy. Throws an `AniraError` with the entry's
   * status and message.
   */
  allocateInput(
    slot: number,
    domain: number = anira_domain.ANIRA_DOMAIN_HOST,
    shape?: readonly number[]
  ): Tensor {
    return this.allocate(true, slot, domain, shape)
  }

  /** As `allocateInput`, for output `slot` (`anira_handler_allocate_output`). */
  allocateOutput(
    slot: number,
    domain: number = anira_domain.ANIRA_DOMAIN_HOST,
    shape?: readonly number[]
  ): Tensor {
    return this.allocate(false, slot, domain, shape)
  }

  /**
   * Give back a tensor `allocateInput` or `allocateOutput` made (`anira_handler_free_tensor`, as
   * `anira::InferenceHandler::free_tensor`): its `destroy()`, deferred while a job borrows it.
   * Returns `ANIRA_OK`, or `ANIRA_ERROR_INVALID_ARGUMENT` for a tensor this handler did not make,
   * one freed or destroyed before, and one that went with its session, never thrown.
   */
  freeTensor(tensor: Tensor): number {
    if (!this.allocated.has(tensor) || !tensor.ownedBy(this.handler)) {
      return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
    }
    this.allocated.delete(tensor)
    tensor.destroy()
    return anira_status.ANIRA_OK
  }

  /**
   * A Wasm Audio Worklet node that streams through this handler (`createAudioNode`). Prepare the
   * handler with the geometry `measureRenderGeometry` measures on the context first: a handler
   * whose `host_block_max` is below the context's burst misses quanta live.
   */
  async createAudioNode(
    audioContext: BaseAudioContext,
    options: AudioNodeOptions = {}
  ): Promise<AniraAudioNode> {
    const node = await createAudioNode(
      this,
      audioContext,
      this.handler,
      this.inputs,
      options
    )
    // The node's prepare is a control entry of this handler: destroy() inside its callbacks
    // refuses, as the C entry does.
    return { ...node, prepare: (contract) => this.control(() => node.prepare(contract)) }
  }

  /** The `anira_handler*` the raw entries take. */
  native(): number {
    return this.handler
  }

  /**
   * `anira_handler_destroy`. It ends every job (the queued ones `CANCELLED` without a wake, the
   * running ones waited for): the end pump reads the ends it can first, and the `done` of every
   * job still open behind the call resolves `ANIRA_TICKET_FAILED`. The tensors of
   * `allocateInput` and `allocateOutput` go with the handler, from the start of the call (a
   * JavaScript processor's `release` may not read them). Called from inside a callback of this
   * handler's control entries (a JavaScript processor's hook on the main thread: `prepare`,
   * `addVariant`, `removeVariant`, the `prepare` of an audio node of `createAudioNode`, and this
   * destroy, its processor's `release` included), it throws an `AniraError` with `ANIRA_ERROR_INVALID_STATE` and changes
   * nothing, where the C entry does nothing or, from `release`, would destroy the handler twice.
   */
  destroy(): void {
    if (this.controlDepth > 0) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_STATE,
        'anira: InferenceHandler.destroy: called from inside a callback of a control entry of ' +
          'this handler; nothing is destroyed'
      )
    }
    this.settleEnded()
    // The armed wait ends while the end word is still the handler's.
    this.pump?.halt()
    // The session's tensors end before the C call, which frees them before its processor's
    // release runs.
    this.releaseSession()
    this.control(() => this.abi.anira_handler_destroy(this.handler))
    this.pump?.forgetAll()
  }

  private allocate(
    input: boolean,
    slot: number,
    domain: number,
    shape: readonly number[] | undefined
  ): Tensor {
    const m = this.abi.module
    const record = m._malloc(anira_tensor.size)
    if (record === 0) throw new RangeError('anira: out of memory for a tensor record')
    heap(m).HEAPU8.fill(0, record, record + anira_tensor.size)
    const sp = m.stackSave()
    try {
      const extents = shape ?? []
      const at = extents.length === 0 ? 0 : m.stackAlloc(extents.length * 8)
      extents.forEach((extent, i) => (heap(m).HEAP64[(at >>> 3) + i] = BigInt(extent)))
      const entry = input
        ? this.abi.anira_handler_allocate_input.bind(this.abi)
        : this.abi.anira_handler_allocate_output.bind(this.abi)
      entry(this.handler, slot, domain, extents.length, at, record)
    } catch (error) {
      m._free(record)
      throw error
    } finally {
      m.stackRestore(sp)
    }
    const tensor = Tensor.ofHandler(this.abi, this.handler, this.session, record)
    this.allocated.add(tensor)
    return tensor
  }

  /** The ends the pump can read now, ahead of a call that drops the ticket table. */
  private settleEnded(): void {
    try {
      this.pump?.settleEnded()
    } catch {
      // Not prepared under an Async contract: no table to read.
    }
  }

  /**
   * `anira_handler_job_counts`'s record, or null where the C entry refuses: no Async session
   * answers (the handler unprepared, or prepared under a Hard contract).
   */
  private readJobCounts(): JobCounts | null {
    const m = this.abi.module
    const sp = m.stackSave()
    try {
      const at = m.stackAlloc(JOB_COUNTS_SIZE)
      heap(m).HEAPU32.fill(0, at >>> 2, (at >>> 2) + 1 + JOB_COUNTS_FIELDS.length)
      heap(m).HEAPU32[at >>> 2] = JOB_COUNTS_SIZE
      try {
        this.abi.anira_handler_job_counts(this.handler, at)
      } catch {
        return null
      }
      return Object.fromEntries(
        JOB_COUNTS_FIELDS.map((field, i) => [field, heap(m).HEAPU32[(at >>> 2) + 1 + i]])
      ) as JobCounts
    } finally {
      m.stackRestore(sp)
    }
  }

  /** A control entry's call, counted: `destroy()` inside one of its callbacks refuses. */
  private control<T>(call: () => T): T {
    ++this.controlDepth
    try {
      return call()
    } finally {
      --this.controlDepth
    }
  }

  /**
   * The session went (a prepare that released it, the destroy), and its tensors' elements with
   * it: every tensor of it at once, one `freeTensor` let go of while a job borrows it included.
   */
  private releaseSession(): void {
    this.session.live = false
    this.session = { live: true }
    this.allocated.clear()
  }
}
