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

/** What the end pump read of a job before it closed the job's ticket. */
type Ended = {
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
 *   record, closes its ticket and resolves its Promise. No thread blocks and no timer polls.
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
 *   never read, and `done` rejects with an `AniraError` (`ANIRA_ERROR_TICKET_STALE`); a page
 *   that awaits its jobs awaits them before either. A Promise nobody awaits does not report the
 *   rejection.
 */
export class Ticket {
  /** The job's final status, once the end pump has read its end. */
  readonly done: Promise<number>
  /** The submit's `userData`. */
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
  private rejectDone!: (error: AniraError) => void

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
    this.done = new Promise<number>((resolve, reject) => {
      this.resolveDone = resolve
      this.rejectDone = reject
    })
    // A page that never awaits a Ticket whose table went is not told about it as an unhandled
    // rejection; one that awaits it still sees the rejection.
    this.done.catch(() => {})
  }

  /** The ticket's value (`anira_ticket`), what the raw entries take. */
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
   * boundary; a running inference finishes; an ended job is untouched. Returns the entry's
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
   * The handler's ticket table went (a prepare or a destroy) before the job's end was read:
   * the tensors given back (every job of the table has ended), `done` rejected. @internal
   */
  forget(reason: string): void {
    this.gone = true
    for (const tensor of this.borrowed) tensor.giveBack()
    this.rejectDone(new AniraError(anira_status.ANIRA_ERROR_TICKET_STALE, reason))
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
        `anira: Ticket.${what}: the ticket was closed, or its handler was prepared again or ` +
          'destroyed'
      )
    }
  }
}

/**
 * The handler's end pump (D20): the open Tickets of the package's submits, and one
 * `Atomics.waitAsync` on the handler's end word, armed while any is open (one armed before the
 * last of them settled stays until the word next moves: a pending Promise, nothing more; the
 * timer of an engine without `Atomics.waitAsync` stops at once). Each wake lists the
 * ended tickets (`anira_handler_ended`), reads the record of each of its own, closes the C
 * ticket and settles the Ticket; tickets a host submitted through the raw C entry are left to
 * it. The word is read before the list, so an end that comes between the two moves the word
 * past the value the wait compares against: none is lost. @internal
 */
export class EndPump {
  private readonly abi: AniraBindings
  private readonly handler: number
  private readonly word: number
  private readonly open = new Map<number, Ticket>()
  private armed = false
  private stopped = false

  constructor(abi: AniraBindings, handler: number) {
    this.abi = abi
    this.handler = handler
    this.word = abi.anira_em_handler_end_word(handler)
  }

  /** A Ticket of the package's submit: read its end once it ends. */
  track(ticket: Ticket): void {
    this.open.set(ticket.native(), ticket)
    this.arm()
  }

  /**
   * Settle every open Ticket whose job has ended, now. The handler's `prepare` and `destroy`
   * call it first. A job whose record cannot be read (its ticket closed through the raw C entry
   * meanwhile) is forgotten, its `done` rejected, and the others are read all the same. Throws
   * only when the list itself is refused (the handler is no longer prepared under an Async
   * contract).
   */
  reap(): void {
    if (this.open.size === 0) return
    for (const value of listEnded(this.abi, this.handler)) {
      const ticket = this.open.get(value)
      if (ticket === undefined) continue
      this.open.delete(value)
      let ended: ReturnType<Ticket['read']>
      try {
        ended = ticket.read()
        this.abi.anira_handler_ticket_close(this.handler, value)
      } catch (error) {
        ticket.forget(`anira: the end of the job could not be read: ${String(error)}`)
        continue
      }
      ticket.settle(ended)
    }
  }

  /**
   * Behind a prepare of the handler: the Tickets whose table went (the C entry answers no longer
   * for them) are forgotten. A prepare refused before it released the session keeps them.
   */
  afterPrepare(): void {
    for (const [value, ticket] of [...this.open]) {
      try {
        this.abi.anira_handler_ticket_user_data(this.handler, value)
      } catch {
        this.open.delete(value)
        ticket.forget(
          "anira: the handler was prepared again before the job's end was read: its ticket " +
            'went with the ticket table'
        )
      }
    }
  }

  /**
   * Before the handler's destroy: no wait armed from now on, and the armed one woken while the
   * word is still the handler's, so that it ends instead of waiting on freed memory.
   */
  halt(): void {
    this.stopped = true
    if (this.armed) Atomics.notify(heap(this.abi.module).HEAP32, this.word >>> 2)
  }

  /**
   * Behind the handler's destroy, which ended every job: every open Ticket forgotten, its
   * tensors given back.
   */
  forgetAll(): void {
    for (const ticket of this.open.values()) {
      ticket.forget(
        "anira: the handler was destroyed before the job's end was read: its ticket went " +
          'with the ticket table'
      )
    }
    this.open.clear()
  }

  private arm(): void {
    if (this.armed || this.stopped || this.open.size === 0) return
    const view = heap(this.abi.module).HEAP32
    const index = this.word >>> 2
    // The word first, then the list: an end behind the read moves the word past `seen`.
    const seen = Atomics.load(view, index)
    try {
      this.reap()
    } catch (error) {
      // A refused list: the handler is no longer prepared under an Async contract, and its
      // prepare or destroy forgets the Tickets. Anything else (no memory for the list) is tried
      // again on a timer, since an end that already moved the word may be the last one.
      if (!(error instanceof AniraError)) setTimeout(() => this.arm(), RETRY_MS)
      return
    }
    if (this.open.size === 0) return
    let ended: Promise<unknown>
    try {
      ended = endOf(view, index, seen, () => this.stopped || this.open.size === 0)
    } catch {
      // A wait the engine refused at once: a look on a timer instead.
      setTimeout(() => this.arm(), RETRY_MS)
      return
    }
    this.armed = true
    void ended.then(() => {
      this.armed = false
      this.arm()
    })
  }
}

/** How long the pump waits before it tries a refused list or wait again, in milliseconds. */
const RETRY_MS = 10

/**
 * Resolves once the word at `index` is no longer `seen`: one `Atomics.waitAsync`. A word that
 * changed before the wait resolves through a task (a timer), so that a pump whose every pass
 * finds a new end still yields to the page's event loop. An engine without `Atomics.waitAsync`
 * looks once per millisecond on a timer, until the word changes or `cancelled` holds.
 */
const endOf = (
  view: Int32Array,
  index: number,
  seen: number,
  cancelled: () => boolean
): Promise<unknown> => {
  const waitAsync = (
    Atomics as {
      waitAsync?: (
        view: Int32Array,
        index: number,
        value: number
      ) => { async: boolean; value: Promise<string> | string }
    }
  ).waitAsync
  if (typeof waitAsync === 'function') {
    const result = waitAsync(view, index, seen)
    if (result.async) return result.value as Promise<string>
    return new Promise<void>((resolve) => setTimeout(resolve, 0))
  }
  return new Promise<void>((resolve) => {
    const look = () =>
      cancelled() || Atomics.load(view, index) !== seen ? resolve() : setTimeout(look, 1)
    setTimeout(look, 1)
  })
}

/** `anira_handler_ended`: the open tickets whose jobs have ended, earliest end first. */
export const listEnded = (abi: AniraBindings, handler: number): number[] => {
  const m = abi.module
  const sp = m.stackSave()
  try {
    const count = m.stackAlloc(4)
    heap(m).HEAPU32[count >>> 2] = 0
    abi.anira_handler_ended(handler, 0, count)
    const n = heap(m).HEAPU32[count >>> 2]
    if (n === 0) return []
    const out = m._malloc(n * 4)
    if (out === 0) throw new RangeError('anira: out of memory for the ended tickets')
    try {
      heap(m).HEAPU32[count >>> 2] = n
      abi.anira_handler_ended(handler, out, count)
      const written = Math.min(n, heap(m).HEAPU32[count >>> 2])
      return Array.from(heap(m).HEAPU32.subarray(out >>> 2, (out >>> 2) + written))
    } finally {
      m._free(out)
    }
  } finally {
    m.stackRestore(sp)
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
        : `anira_handler_ticket_output_extent: ${m.UTF8ToString(m._anira_status_string(status) >>> 0)}`
    )
  } finally {
    m.stackRestore(sp)
  }
}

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
