import { type AniraBindings, heap } from './abi/bindings'
import { anira_status, anira_ticket_status } from './abi/enums'
import { anira_error, anira_sync_token } from './abi/layout'
import { AniraError } from './AniraError'
import type { Tensor } from './Tensor'

/**
 * What `anira_handler_ticket_info` reports of one job, the web's `anira_ticket_info` (camelCase,
 * the times in `anira_now_ms`; a time not reached yet, or no deadline, is negative).
 */
export type TicketInfo = {
  /** The `anira_ticket_status`, as `status()` answers it. */
  status: number
  /** The dense index of the plan the job runs on. */
  plan: number
  /** The inferences the job makes, its windows: 1 for a job without a Streamed slot. */
  chunks: number
  /** The job's inferences that have completed. */
  chunksDone: number
  /** The done prefix: every inference up to this count has completed. */
  chunksInOrder: number
  /** The input tensors anira staged, counted per inference and slot. */
  inputCopies: number
  /** The output tensors anira staged, counted the same way. */
  outputCopies: number
  submitMs: number
  startMs: number
  endMs: number
  deadlineMs: number
  /** The index of the job's first window in its stream. */
  sequence: number
  /** 1 where the stream's windows broke before this job. */
  discontinuity: number
}

/**
 * Why a job ended `ANIRA_TICKET_CANCELLED` or `ANIRA_TICKET_FAILED` (`anira_handler_ticket_error`,
 * an `anira_error`): the status and the message; `ANIRA_OK` and an empty message for a job that
 * is pending or ended `DONE` or `LATE`.
 */
export type TicketError = { status: number; message: string }

// anira_ticket_info on wasm32 (a Tier-2 record: abi/layout-0.txt does not list it; the node gate
// test/abi/em_jobs.c pins these offsets, so a field that moves fails that build first).
const TICKET_INFO = {
  size: 72,
  status: 4,
  plan: 8,
  chunks: 12,
  chunksDone: 16,
  chunksInOrder: 20,
  inputCopies: 24,
  outputCopies: 28,
  submitMs: 32,
  startMs: 40,
  endMs: 48,
  deadlineMs: 56,
  sequence: 64,
  discontinuity: 68,
} as const

/** What the end pump read of a job before it closed the job's ticket. @internal */
export type Ended = {
  status: number
  info: TicketInfo
  error: TicketError
  /** Per output slot: its extent, or the refusal the accessor threw. */
  extents: (number | AniraError)[]
  /** Per output slot: whether it is written. */
  ready: boolean[]
}

/**
 * One Async job, the web twin of `anira::Ticket` (`InferenceHandler.submit` hands it out):
 * `status()`, `info()`, `error()`, `outputExtent(slot)`, `inputReleased(slot)`,
 * `outputReady(slot)`, `cancel()` and `close()`, member for member (camelCase).
 *
 * Where the web differs:
 *
 * - `done` in place of `wait()`. The page's main thread may not block: `done` is a Promise that
 *   resolves with the job's final `anira_ticket_status` (`DONE`, `LATE`, `CANCELLED`, `FAILED`)
 *   once the handler's end pump has read the job's end. The pump waits on the handler's end word
 *   (`anira_em_handler_end_word`) with `Atomics.waitAsync`, which the inference Worker that ends
 *   a job notifies; it then lists the ended tickets (`anira_handler_ended`), reads each job's
 *   record, closes its ticket and resolves its Promise (see `EndPump`). No thread blocks, and
 *   where `Atomics.waitAsync` exists no timer polls (an engine without it is looked at once per
 *   millisecond while a Ticket is open).
 * - The pump closes. Behind `done` the ticket's C slot is free again, and the Ticket answers
 *   every accessor from the record the pump read: the status, `info()`, `error()`, the output
 *   extents and the ready outputs. `close()` lets go of that record (the accessors answer stale
 *   from then on); it is never needed to free anything.
 * - The tensors. The job borrows the `Tensor`s its submit took until `done` settles: a
 *   `Tensor.destroy()` meanwhile is deferred until then.
 * - `userData` is any JavaScript value, kept here (the C job's pointer is 0).
 * - A failed accessor throws an `AniraError` (`ANIRA_ERROR_TICKET_STALE` for a closed ticket),
 *   as the package's calls do; `status()` answers `ANIRA_TICKET_FAILED` then, as the C entry
 *   does, and `cancel()` and `close()` return their status, never thrown.
 * - A prepare or a destroy of the handler while the job is pending ends it with the handler's
 *   ticket table (a queued job CANCELLED without a wake, a running one waited for): its end is
 *   never read, so `done` resolves with `ANIRA_TICKET_FAILED`, as `anira::Ticket::wait` answers
 *   for a ticket of a dropped table, and the accessors answer stale; a page that wants every
 *   job's status awaits its jobs before either.
 */
export class Ticket {
  /** The job's final status, once the end pump has read its end. */
  readonly done: Promise<number>
  /** The submit's `jobUserData`. */
  readonly userData: unknown
  private readonly abi: AniraBindings
  private readonly handler: number
  private readonly ticket: number
  private readonly numInputs: number
  private readonly numOutputs: number
  private readonly borrowed: readonly Tensor[]
  private ended: Ended | null = null
  private closed = false
  private gone = false
  private resolveDone!: (status: number) => void

  /** @internal */
  constructor(
    abi: AniraBindings,
    handler: number,
    ticket: number,
    numInputs: number,
    numOutputs: number,
    borrowed: readonly Tensor[],
    userData: unknown
  ) {
    this.abi = abi
    this.handler = handler
    this.ticket = ticket
    this.numInputs = numInputs
    this.numOutputs = numOutputs
    this.borrowed = borrowed
    this.userData = userData
    this.done = new Promise<number>((resolve) => {
      this.resolveDone = resolve
    })
  }

  /**
   * The ticket's value (`anira_ticket`), what the raw entries take. Close the Ticket with
   * `close()`, never with `anira_handler_ticket_close`: the end pump would list its job no more,
   * and its `done` would wait for the handler's next prepare or destroy.
   */
  native(): number {
    return this.ticket
  }

  /**
   * `anira_handler_ticket_status`: `ANIRA_TICKET_PENDING` until anira ends the job, then its
   * final status; `ANIRA_TICKET_FAILED` for a closed ticket and one whose table went.
   */
  status(): number {
    if (this.closed || this.gone) return anira_ticket_status.ANIRA_TICKET_FAILED
    if (this.ended !== null) return this.ended.status
    return this.abi.anira_handler_ticket_status(this.handler, this.ticket)
  }

  /** `anira_handler_ticket_info`: the job's status, plan, progress, staged copies and times. */
  info(): TicketInfo {
    this.checkOpen('info')
    if (this.ended !== null) return { ...this.ended.info }
    return readInfo(this.abi, this.handler, this.ticket)
  }

  /** `anira_handler_ticket_error`: why the job ended `CANCELLED` or `FAILED`. */
  error(): TicketError {
    this.checkOpen('error')
    if (this.ended !== null) return { ...this.ended.error }
    return readError(this.abi, this.handler, this.ticket)
  }

  /**
   * `anira_handler_ticket_output_extent`: the Time extent output `slot` holds once the job ended
   * `DONE` or `LATE` (a data-dependent output's: the extent the model made). An output that is
   * not written (the job pending, or ended `CANCELLED` or `FAILED`) throws an `AniraError` with
   * `ANIRA_PENDING`, the status `anira::Ticket::output_extent` returns for it.
   */
  outputExtent(slot: number): number {
    this.checkOpen('outputExtent')
    if (this.ended !== null) {
      const extent = this.ended.extents[slot]
      if (extent === undefined) throw slotError('outputExtent', slot)
      if (extent instanceof AniraError) throw extent
      return extent
    }
    return readExtent(this.abi, this.handler, this.ticket, slot)
  }

  /**
   * `anira_handler_ticket_input_released`: whether anira reads input `slot` no more (every input
   * of an ended job). The web's memory is host memory: the C entry's token is always
   * `ANIRA_SYNC_NONE`, and this answers the boolean alone.
   */
  inputReleased(slot: number): boolean {
    this.checkOpen('inputReleased')
    if (this.ended !== null) {
      if (slot < 0 || slot >= this.numInputs) throw slotError('inputReleased', slot)
      return true
    }
    return syncQuery(this.abi, (token) =>
      this.abi.anira_handler_ticket_input_released(this.handler, this.ticket, slot, token)
    )
  }

  /**
   * `anira_handler_ticket_output_ready`: whether output `slot` is written (never for a job that
   * ended `CANCELLED` or `FAILED`). The boolean alone, as `inputReleased`.
   */
  outputReady(slot: number): boolean {
    this.checkOpen('outputReady')
    if (this.ended !== null) {
      const ready = this.ended.ready[slot]
      if (ready === undefined) throw slotError('outputReady', slot)
      return ready
    }
    return syncQuery(this.abi, (token) =>
      this.abi.anira_handler_ticket_output_ready(this.handler, this.ticket, slot, token)
    )
  }

  /**
   * `anira_handler_ticket_cancel`: the job ends `ANIRA_TICKET_CANCELLED` at its next chunk
   * boundary; a running inference finishes, and a job whose every inference has completed by
   * then ends `ANIRA_TICKET_DONE` all the same; an ended job is untouched. Returns the entry's
   * status, as `anira::Ticket::cancel` does, never thrown: `ANIRA_OK` (also for an ended job),
   * `ANIRA_ERROR_TICKET_STALE` for a closed ticket and one whose table went.
   */
  cancel(): number {
    if (this.closed || this.gone) return anira_status.ANIRA_ERROR_TICKET_STALE
    if (this.ended !== null) return anira_status.ANIRA_OK
    try {
      return this.abi.anira_handler_ticket_cancel(this.handler, this.ticket)
    } catch (error) {
      if (error instanceof AniraError) return error.status
      throw error
    }
  }

  /**
   * Let go of the job, never cancelling it: the accessors answer stale from then on. A pending
   * job is detached: the end pump still reads its end (and `done` still settles), and gives its
   * tensors back then. Returns `ANIRA_OK`, or `ANIRA_ERROR_TICKET_STALE` for a ticket closed
   * before and one whose table went, never thrown.
   */
  close(): number {
    if (this.closed || this.gone) return anira_status.ANIRA_ERROR_TICKET_STALE
    this.closed = true
    return anira_status.ANIRA_OK
  }

  /**
   * The end pump read the job's end: the record it read, its ticket closed behind it, the
   * tensors given back, `done` resolved. @internal
   */
  settle(ended: Ended): void {
    this.ended = ended
    for (const tensor of this.borrowed) tensor.giveBack()
    this.resolveDone(ended.status)
  }

  /**
   * The job's end can no longer be read: its handler's ticket table went (a prepare or a
   * destroy, behind which every job of the table has ended), or its record could not be read.
   * The tensors given back, `done` resolved with `ANIRA_TICKET_FAILED`, the accessors stale.
   * @internal
   */
  forget(): void {
    this.gone = true
    for (const tensor of this.borrowed) tensor.giveBack()
    this.resolveDone(anira_ticket_status.ANIRA_TICKET_FAILED)
  }

  /** Reads the job's record (the C ticket still open). @internal */
  read(): Ended {
    const extents: (number | AniraError)[] = []
    const ready: boolean[] = []
    for (let slot = 0; slot < this.numOutputs; ++slot) {
      try {
        extents.push(readExtent(this.abi, this.handler, this.ticket, slot))
      } catch (error) {
        if (!(error instanceof AniraError)) throw error
        extents.push(error)
      }
      ready.push(
        syncQuery(this.abi, (token) =>
          this.abi.anira_handler_ticket_output_ready(
            this.handler,
            this.ticket,
            slot,
            token
          )
        )
      )
    }
    return {
      status: this.abi.anira_handler_ticket_status(this.handler, this.ticket),
      info: readInfo(this.abi, this.handler, this.ticket),
      error: readError(this.abi, this.handler, this.ticket),
      extents,
      ready,
    }
  }

  private checkOpen(what: string): void {
    if (this.closed || this.gone) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_TICKET_STALE,
        `anira: Ticket.${what}: the ticket was closed, its handler was prepared again or ` +
          'destroyed, or its record could not be read (its C ticket closed through the raw entry)'
      )
    }
  }
}

const readInfo = (abi: AniraBindings, handler: number, ticket: number): TicketInfo => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const at = m.stackAlloc(TICKET_INFO.size)
    heap(m).HEAPU8.fill(0, at, at + TICKET_INFO.size)
    heap(m).HEAPU32[at >>> 2] = TICKET_INFO.size
    abi.anira_handler_ticket_info(handler, ticket, at)
    const u32 = (offset: number) => heap(m).HEAPU32[(at + offset) >>> 2]
    const f64 = (offset: number) => heap(m).HEAPF64[(at + offset) >>> 3]
    return {
      status: u32(TICKET_INFO.status),
      plan: u32(TICKET_INFO.plan),
      chunks: u32(TICKET_INFO.chunks),
      chunksDone: u32(TICKET_INFO.chunksDone),
      chunksInOrder: u32(TICKET_INFO.chunksInOrder),
      inputCopies: u32(TICKET_INFO.inputCopies),
      outputCopies: u32(TICKET_INFO.outputCopies),
      submitMs: f64(TICKET_INFO.submitMs),
      startMs: f64(TICKET_INFO.startMs),
      endMs: f64(TICKET_INFO.endMs),
      deadlineMs: f64(TICKET_INFO.deadlineMs),
      sequence: u32(TICKET_INFO.sequence),
      discontinuity: u32(TICKET_INFO.discontinuity),
    }
  } finally {
    m.stackRestore(sp)
  }
}

const readError = (abi: AniraBindings, handler: number, ticket: number): TicketError => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const at = m.stackAlloc(anira_error.size)
    heap(m).HEAPU8.fill(0, at, at + anira_error.size)
    abi.anira_handler_ticket_error(handler, ticket, at)
    return {
      status: heap(m).HEAP32[(at + anira_error.fields.status.offset) >>> 2],
      message: m.UTF8ToString(
        at + anira_error.fields.message.offset,
        anira_error.fields.message.size
      ),
    }
  } finally {
    m.stackRestore(sp)
  }
}

/**
 * `anira_handler_ticket_output_extent` with its status: the binding answers a written value and
 * throws a negative status, so its `ANIRA_PENDING` (an output not written) would read as an
 * extent of 0. Throws an `AniraError` for any status but `ANIRA_OK`.
 */
const readExtent = (
  abi: AniraBindings,
  handler: number,
  ticket: number,
  slot: number
): number => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const at = m.stackAlloc(8)
    heap(m).HEAPU32.fill(0, at >>> 2, (at >>> 2) + 2)
    const status = m._anira_handler_ticket_output_extent(handler, ticket, slot, at)
    if (status === anira_status.ANIRA_OK) return heap(m).HEAPU32[at >>> 2]
    throw new AniraError(
      status,
      status === anira_status.ANIRA_PENDING
        ? `anira: Ticket.outputExtent: output ${slot} is not written`
        : `anira_handler_ticket_output_extent: ${statusText(abi, status)}`
    )
  } finally {
    m.stackRestore(sp)
  }
}

/** The text of a status (`anira_status_string`). */
const statusText = (abi: AniraBindings, status: number): string =>
  abi.module.UTF8ToString(abi.module._anira_status_string(status) >>> 0)

/** An entry that answers `ANIRA_OK` (true) or `ANIRA_PENDING` (false) into a sync token. */
const syncQuery = (abi: AniraBindings, call: (token: number) => number): boolean => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const token = m.stackAlloc(anira_sync_token.size)
    heap(m).HEAPU8.fill(0, token, token + anira_sync_token.size)
    return call(token) === anira_status.ANIRA_OK
  } finally {
    m.stackRestore(sp)
  }
}

const slotError = (what: string, slot: number) =>
  new AniraError(
    anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
    `anira: Ticket.${what}: no slot ${slot}`
  )
