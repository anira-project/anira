import { type AniraBindings, heap } from './abi/bindings'
import { AniraError } from './AniraError'
import type { Ended, Ticket } from './Ticket'

/**
 * The handler's end pump (D20), what `InferenceHandler` keeps for its submits in place of the
 * blocking waits of `anira.hpp`: the open Tickets of the package's submits, and one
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
  /** A retry timer is pending (one at a time, whatever fails meanwhile). */
  private retrying = false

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
   * between the list and the read) is forgotten (its `done` resolved `ANIRA_TICKET_FAILED`), and
   * the others are read all the same; one closed through it before the list is listed no more,
   * and waits for the handler's next prepare or destroy (`Ticket.native` says so). Throws only
   * when the list itself is refused (the handler is no longer prepared under an Async contract)
   * or cannot be made (no memory).
   */
  settleEnded(): void {
    if (this.open.size === 0) return
    for (const value of listEnded(this.abi, this.handler)) {
      const ticket = this.open.get(value)
      if (ticket === undefined) continue
      this.open.delete(value)
      let ended: Ended
      try {
        ended = ticket.read()
        this.abi.anira_handler_ticket_close(this.handler, value)
      } catch {
        ticket.forget()
        continue
      }
      ticket.settle(ended)
    }
  }

  /**
   * Behind a prepare of the handler: the Tickets whose table went (the C entry answers no longer
   * for them) are forgotten, as `anira::detail::JobKeeper::forget_gone` lets go of its records.
   * A prepare refused before it released the session keeps them.
   */
  forgetGone(): void {
    for (const [value, ticket] of [...this.open]) {
      try {
        this.abi.anira_handler_ticket_user_data(this.handler, value)
      } catch {
        this.open.delete(value)
        ticket.forget()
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
    for (const ticket of this.open.values()) ticket.forget()
    this.open.clear()
  }

  private arm(): void {
    if (this.armed || this.stopped || this.open.size === 0) return
    const view = heap(this.abi.module).HEAP32
    const index = this.word >>> 2
    // The word first, then the list: an end behind the read moves the word past `seen`.
    const seen = Atomics.load(view, index)
    try {
      this.settleEnded()
    } catch (error) {
      // A refused list: the handler is no longer prepared under an Async contract, and its
      // prepare or destroy forgets the Tickets. Anything else (no memory for the list) is tried
      // again on a timer, since an end that already moved the word may be the last one.
      if (!(error instanceof AniraError)) this.retry()
      return
    }
    if (this.open.size === 0) return
    let ended: Promise<unknown>
    try {
      ended = endOf(view, index, seen, () => this.stopped || this.open.size === 0)
    } catch {
      // A wait the engine refused at once: a look on a timer instead.
      this.retry()
      return
    }
    this.armed = true
    void ended.then(() => {
      this.armed = false
      this.arm()
    })
  }

  /** One timer that arms again, whatever failed meanwhile. */
  private retry(): void {
    if (this.retrying) return
    this.retrying = true
    setTimeout(() => {
      this.retrying = false
      this.arm()
    }, RETRY_MS)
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
