// Async jobs from a page (src/InferenceHandler.ts, src/Ticket.ts, src/Tensor.ts,
// src/JobOptions.ts), the web twins of anira::InferenceHandler::submit, anira::Ticket,
// anira::JobOptionsHandle and the tensors: submit hands the job to the C entry and returns a
// Ticket whose done settles once a Worker has ended the job; the handler's end pump waits on its
// end word with Atomics.waitAsync (one wait armed per handler), lists the ended tickets, reads
// each job's record, closes its ticket and resolves done; the job borrows its tensors until then.
// A stand-in module whose job table lies in shared memory, and a node worker_threads Worker that
// runs the jobs as an inference Worker does: it doubles each job's input into its output, ends the
// job, then increments the end word and notifies it. The C side of the word (that an inference
// Worker's end moves and notifies it, ended behind it, on_end refused) is the node gate
// test/abi/em_jobs.c's.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Worker } from 'node:worker_threads'
import { AniraBindings, type AbiModule } from '../src/abi/bindings'
import {
  ANIRA_DTYPE_F32,
  anira_engine,
  anira_job_stream,
  anira_pad_policy,
  anira_provider,
  anira_status,
  anira_ticket_status,
} from '../src/abi/enums'
import { AniraError } from '../src/AniraError'
import type { Context } from '../src/Context'
import type { ContractHandle } from '../src/ContractHandle'
import { InferenceHandler } from '../src/InferenceHandler'
import { JobBackend, JobVariant } from '../src/ext'
import { JobOptionsHandle } from '../src/JobOptions'
import type { ModelConfig } from '../src/ModelConfig'
import type { Pipeline } from '../src/Pipeline'
import { Tensor } from '../src/Tensor'

const HANDLER = 55
const ELEMENTS = 4
// The shared layout of the stand-in: the end word, the word that wakes the Worker (a submit, a
// gate change, the quit), the Worker's gate, the quit flag, the count of ends, then the slots.
const L = {
  WORD: 64,
  SUBMIT: 68,
  GATE: 72,
  QUIT: 76,
  ORDER: 80,
  SLOTS: 256,
  SLOT: 32,
  MAX: 8,
  HEAP: 4096,
}
// A slot: state (0 free, 1 pending, 2 ended), status, input, output, elements, cancel, end
// order, generation.
const STATE = 0
const STATUS = 4
const INPUT = 8
const OUTPUT = 12
const COUNT = 16
const CANCEL = 20
const ORDER = 24
const GENERATION = 28

// The Worker: asleep on the submit word; while its gate is open it runs every pending slot
// (doubles the input, or skips a cancelled one), ends it, then moves the end word and notifies.
const WORKER = `
const { workerData } = require('node:worker_threads')
const { buffer, L } = workerData
const i32 = new Int32Array(buffer)
const f32 = new Float32Array(buffer)
const at = (byte) => byte >>> 2
for (;;) {
  const seen = Atomics.load(i32, at(L.SUBMIT))
  if (Atomics.load(i32, at(L.QUIT)) !== 0) break
  if (Atomics.load(i32, at(L.GATE)) !== 0) {
    for (let slot = 0; slot < L.MAX; ++slot) {
      const s = L.SLOTS + slot * L.SLOT
      if (Atomics.load(i32, at(s)) !== 1) continue
      const cancelled = Atomics.load(i32, at(s + 20)) !== 0
      if (!cancelled) {
        const input = i32[at(s + 8)]
        const output = i32[at(s + 12)]
        for (let k = 0; k < i32[at(s + 16)]; ++k) f32[at(output) + k] = 2 * f32[at(input) + k]
      }
      i32[at(s + 4)] = cancelled ? 3 : 1
      i32[at(s + 24)] = Atomics.add(i32, at(L.ORDER), 1) + 1
      Atomics.store(i32, at(s), 2)
      Atomics.add(i32, at(L.WORD), 1)
      Atomics.notify(i32, at(L.WORD))
    }
  }
  Atomics.wait(i32, at(L.SUBMIT), seen)
}
`

const stand = () => {
  const buffer = new SharedArrayBuffer(1 << 20)
  const u8 = new Uint8Array(buffer)
  const i32 = new Int32Array(buffer)
  const u32 = new Uint32Array(buffer)
  let sp = buffer.byteLength
  let brk = L.HEAP
  const freed = new Set<number>()
  const calls: string[] = []
  let generation = 1
  let full = false
  // A prepare refused ahead of the session ('keep') or after it released it ('release').
  let refusePrepare: 'keep' | 'release' | null = null
  // Whether an Async session answers (job counts, the ticket entries).
  let prepared = true
  let failMalloc = 0
  // The ticket whose record the info entry refuses (its read fails), and what a control entry
  // runs inside it (a JavaScript processor's callback: the prepare's, the variant entries', and
  // the destroy's release, behind its drop), named by the entry.
  let failInfoOf = 0
  let onCallback: ((entry: string) => void) | null = null
  let nextHandler = HANDLER
  const text = (ptr: number) => {
    let end = ptr
    while (u8[end] !== 0) end++
    return new TextDecoder().decode(u8.slice(ptr, end))
  }
  const slotOf = (ticket: number) => ticket & 0xffff
  const slotAt = (slot: number) => L.SLOTS + slot * L.SLOT
  const field = (slot: number, offset: number) =>
    Atomics.load(i32, (slotAt(slot) + offset) >>> 2)
  // A ticket names its slot's job while the slot holds that generation and is not free.
  const live = (ticket: number) =>
    ticket !== 0 &&
    slotOf(ticket) < L.MAX &&
    field(slotOf(ticket), STATE) !== 0 &&
    field(slotOf(ticket), GENERATION) === ticket >>> 16
  const wake = () => {
    Atomics.add(i32, L.SUBMIT >>> 2, 1)
    Atomics.notify(i32, L.SUBMIT >>> 2)
  }
  // The table a prepare or a destroy drops: every job ended without a wake, every slot free.
  const drop = () => {
    for (let slot = 0; slot < L.MAX; ++slot)
      Atomics.store(i32, (slotAt(slot) + STATE) >>> 2, 0)
    ++generation
  }
  const module = {
    HEAPU8: u8,
    HEAP32: i32,
    HEAPU32: u32,
    HEAPF32: new Float32Array(buffer),
    HEAPF64: new Float64Array(buffer),
    HEAP64: new BigInt64Array(buffer),
    HEAPU64: new BigUint64Array(buffer),
    stackSave: () => sp,
    stackRestore: (to: number) => {
      sp = to
    },
    stackAlloc: (bytes: number) => (sp = (sp - bytes) & ~15),
    stringToUTF8OnStack: (value: string) => {
      const bytes = new TextEncoder().encode(`${value}\0`)
      sp = (sp - bytes.length) & ~15
      u8.set(bytes, sp)
      return sp
    },
    lengthBytesUTF8: (value: string) => new TextEncoder().encode(value).length,
    UTF8ToString: (ptr: number) => (ptr === 0 ? 'the status text' : text(ptr)),
    _malloc: (bytes: number) => {
      if (failMalloc > 0) {
        --failMalloc
        return 0
      }
      const at = (brk + 63) & ~63
      brk = at + bytes
      return at
    },
    _free: (ptr: number) => {
      freed.add(ptr)
    },
    _anira_status_string: () => 0,
    _anira_tensor_init_host: (
      record: number,
      data: number,
      dtype: number,
      ndim: number,
      shape: number
    ) => {
      u8.fill(0, record, record + 216)
      u32[(record + 4) >>> 2] = dtype
      u32[(record + 8) >>> 2] = ndim
      for (let axis = 0; axis < ndim; ++axis) {
        module.HEAP64[((record + 16) >>> 3) + axis] = module.HEAP64[(shape >>> 3) + axis]
      }
      u32[(record + 152) >>> 2] = data
    },
    _anira_handler_create: (_context: number, _pipeline: number, out: number) => {
      u32[out >>> 2] = nextHandler++
      return anira_status.ANIRA_OK
    },
    _anira_handler_prepare: () => {
      calls.push('prepare')
      onCallback?.('prepare')
      if (refusePrepare === 'keep') return anira_status.ANIRA_ERROR_INVALID_STATE
      drop()
      if (refusePrepare === 'release') {
        prepared = false
        return anira_status.ANIRA_ERROR_CONFIG
      }
      prepared = true
      return anira_status.ANIRA_OK
    },
    _anira_handler_plan_report: () => 0,
    _anira_handler_destroy: () => {
      calls.push('destroy')
      drop()
      onCallback?.('release')
    },
    _anira_handler_add_variant: (_handler: number, _model: number, out: number) => {
      calls.push('add_variant')
      onCallback?.('add_variant')
      u32[out >>> 2] = 1
      return anira_status.ANIRA_OK
    },
    _anira_handler_remove_variant: () => {
      calls.push('remove_variant')
      onCallback?.('remove_variant')
      return anira_status.ANIRA_OK
    },
    _anira_em_handler_end_word: () => L.WORD,
    _anira_handler_submit: (
      _handler: number,
      inputs: number,
      numInputs: number,
      outputs: number,
      numOutputs: number,
      options: number,
      deadline: number,
      _userData: number,
      out: number
    ) => {
      calls.push(`submit ${numInputs} ${numOutputs} options ${options}`)
      calls.push(`deadline ${deadline}`)
      let slot = 0
      while (slot < L.MAX && field(slot, STATE) !== 0) ++slot
      if (full || slot === L.MAX) return anira_status.ANIRA_ERROR_CAPACITY
      const s = slotAt(slot)
      i32[(s + INPUT) >>> 2] = u32[(inputs + 152) >>> 2]
      i32[(s + OUTPUT) >>> 2] = u32[(outputs + 152) >>> 2]
      i32[(s + COUNT) >>> 2] = Number(module.HEAP64[(inputs + 16) >>> 3])
      i32[(s + STATUS) >>> 2] = anira_ticket_status.ANIRA_TICKET_PENDING
      i32[(s + CANCEL) >>> 2] = 0
      i32[(s + GENERATION) >>> 2] = generation
      Atomics.store(i32, (s + STATE) >>> 2, 1)
      u32[out >>> 2] = (generation << 16) | slot
      wake()
      return anira_status.ANIRA_OK
    },
    _anira_handler_ticket_status: (_handler: number, ticket: number) =>
      live(ticket)
        ? field(slotOf(ticket), STATUS)
        : anira_ticket_status.ANIRA_TICKET_FAILED,
    _anira_handler_ticket_info: (_handler: number, ticket: number, out: number) => {
      if (!live(ticket) || ticket === failInfoOf)
        return anira_status.ANIRA_ERROR_TICKET_STALE
      u32[(out + 4) >>> 2] = field(slotOf(ticket), STATUS)
      u32[(out + 12) >>> 2] = 1
      u32[(out + 16) >>> 2] = field(slotOf(ticket), STATE) === 2 ? 1 : 0
      module.HEAPF64[(out + 48) >>> 3] = field(slotOf(ticket), STATE) === 2 ? 12.5 : -1
      return anira_status.ANIRA_OK
    },
    _anira_handler_ticket_error: (_handler: number, ticket: number, out: number) => {
      if (!live(ticket)) return anira_status.ANIRA_ERROR_TICKET_STALE
      const cancelled =
        field(slotOf(ticket), STATUS) === anira_ticket_status.ANIRA_TICKET_CANCELLED
      i32[out >>> 2] = anira_status.ANIRA_OK
      u8.set(new TextEncoder().encode(cancelled ? 'cancelled\0' : '\0'), out + 8)
      return anira_status.ANIRA_OK
    },
    _anira_handler_ticket_output_extent: (
      _handler: number,
      ticket: number,
      _slot: number,
      out: number
    ) => {
      if (!live(ticket)) return anira_status.ANIRA_ERROR_TICKET_STALE
      // The C entry's answer for an output that is not written.
      if (field(slotOf(ticket), STATUS) !== anira_ticket_status.ANIRA_TICKET_DONE) {
        return anira_status.ANIRA_PENDING
      }
      u32[out >>> 2] = ELEMENTS
      return anira_status.ANIRA_OK
    },
    _anira_handler_ticket_output_ready: (_handler: number, ticket: number) =>
      !live(ticket)
        ? anira_status.ANIRA_ERROR_TICKET_STALE
        : field(slotOf(ticket), STATUS) === anira_ticket_status.ANIRA_TICKET_DONE
          ? anira_status.ANIRA_OK
          : anira_status.ANIRA_PENDING,
    _anira_handler_ticket_input_released: (_handler: number, ticket: number) =>
      !live(ticket)
        ? anira_status.ANIRA_ERROR_TICKET_STALE
        : field(slotOf(ticket), STATE) === 2
          ? anira_status.ANIRA_OK
          : anira_status.ANIRA_PENDING,
    _anira_handler_ticket_user_data: (_handler: number, ticket: number) =>
      live(ticket) ? anira_status.ANIRA_OK : anira_status.ANIRA_ERROR_TICKET_STALE,
    _anira_handler_ticket_cancel: (_handler: number, ticket: number) => {
      if (!live(ticket)) return anira_status.ANIRA_ERROR_TICKET_STALE
      Atomics.store(i32, (slotAt(slotOf(ticket)) + CANCEL) >>> 2, 1)
      return anira_status.ANIRA_OK
    },
    _anira_handler_ticket_close: (_handler: number, ticket: number) => {
      calls.push(`close ${ticket}`)
      if (!live(ticket)) return anira_status.ANIRA_ERROR_TICKET_STALE
      Atomics.store(i32, (slotAt(slotOf(ticket)) + STATE) >>> 2, 0)
      return anira_status.ANIRA_OK
    },
    _anira_handler_ended: (_handler: number, out: number, count: number) => {
      const ended: number[] = []
      for (let slot = 0; slot < L.MAX; ++slot) {
        if (field(slot, STATE) === 2) ended.push(slot)
      }
      ended.sort((a, b) => field(a, ORDER) - field(b, ORDER))
      const tickets = ended.map((slot) => (field(slot, GENERATION) << 16) | slot)
      const capacity = u32[count >>> 2]
      u32[count >>> 2] = tickets.length
      if (out !== 0)
        tickets.slice(0, capacity).forEach((t, i) => (u32[(out >>> 2) + i] = t))
      return out !== 0 && capacity < tickets.length
        ? anira_status.ANIRA_INCOMPLETE
        : anira_status.ANIRA_OK
    },
    _anira_handler_job_counts: (_handler: number, out: number) => {
      if (!prepared) return anira_status.ANIRA_ERROR_NOT_PREPARED
      let pending = 0
      for (let slot = 0; slot < L.MAX; ++slot) pending += field(slot, STATE) === 1 ? 1 : 0
      u32[(out + 16) >>> 2] = pending
      return anira_status.ANIRA_OK
    },
    _anira_handler_allocate_input: (
      _handler: number,
      _slot: number,
      _domain: number,
      ndim: number,
      shape: number,
      out: number
    ) => {
      const data = module._malloc(ELEMENTS * 4)
      const extent = ndim === 0 ? BigInt(ELEMENTS) : module.HEAP64[shape >>> 3]
      const at = module._malloc(8)
      module.HEAP64[at >>> 3] = extent
      module._anira_tensor_init_host(out, data, ANIRA_DTYPE_F32, 1, at)
      return anira_status.ANIRA_OK
    },
    _anira_handler_allocate_output: (...args: number[]) =>
      module._anira_handler_allocate_input(
        args[0],
        args[1],
        args[2],
        args[3],
        args[4],
        args[5]
      ),
    _anira_handler_free_tensor: (_handler: number, record: number) => {
      calls.push(`free_tensor ${u32[(record + 152) >>> 2]}`)
      u8.fill(0, record, record + 216)
      return anira_status.ANIRA_OK
    },
    _anira_job_options_create: (out: number) => {
      u32[out >>> 2] = 900
      return anira_status.ANIRA_OK
    },
    _anira_job_options_set_head_trim: (
      _options: number,
      count: number,
      trims: number
    ) => {
      const values = Array.from(
        module.HEAP64.subarray(trims >>> 3, (trims >>> 3) + count)
      )
      calls.push(`head_trim ${values.join(',')}`)
      return anira_status.ANIRA_OK
    },
    _anira_job_options_set_tail_flush: (_options: number, flag: number) => {
      calls.push(`tail_flush ${flag}`)
      return anira_status.ANIRA_OK
    },
    _anira_job_options_set_pad: (_options: number, pad: number) => {
      calls.push(`pad ${pad}`)
      // A policy anira_pad_policy does not name.
      return pad > 1 ? anira_status.ANIRA_ERROR_INVALID_ARGUMENT : anira_status.ANIRA_OK
    },
    _anira_job_options_set_stream: (_options: number, stream: number) => {
      calls.push(`stream ${stream}`)
      return anira_status.ANIRA_OK
    },
    _anira_job_options_set_ext_json: (_options: number, kind: number, json: number) => {
      calls.push(`ext_json ${text(kind)} ${text(json)}`)
      return anira_status.ANIRA_OK
    },
    // The record as the C entry reads it on wasm32 (test/abi/em_jobs.c pins the offsets): the
    // header, then the variant and its reserved word, or the backend id. A variant above 9 is
    // refused, as a short header would be.
    _anira_job_options_set_ext: (_options: number, ext: number) => {
      const word = (at: number) => u32[(ext + at) >>> 2]
      const kind = text(word(8))
      const fields =
        kind === 'job_variant'
          ? `variant ${word(12)} ${word(16)}`
          : `backend ${word(12)} ${word(16)} ${word(20)} ` +
            `${word(24) === 0 ? '-' : text(word(24))} ${word(28) === 0 ? '-' : text(word(28))}`
      calls.push(`ext ${kind} ${word(0)} ${word(4)} ${fields} @${ext}`)
      return kind === 'job_variant' && word(12) > 9
        ? anira_status.ANIRA_ERROR_INVALID_ARGUMENT
        : anira_status.ANIRA_OK
    },
    _anira_job_options_set_on_end: () => {
      calls.push('on_end')
      return anira_status.ANIRA_ERROR_NOT_SUPPORTED
    },
    _anira_job_options_destroy: () => {
      calls.push('options destroy')
    },
  }
  const abi = new AniraBindings(module as unknown as AbiModule)
  const anira = { abi }
  const createHandler = () =>
    InferenceHandler.create(
      { abi, native: () => 1 } as unknown as Context,
      { native: () => 2, inputSpecs: () => [] } as unknown as Pipeline
    )
  const handler = createHandler()
  const worker = new Worker(WORKER, { eval: true, workerData: { buffer, L } })
  const gate = (open: boolean) => {
    Atomics.store(i32, L.GATE >>> 2, open ? 1 : 0)
    wake()
  }
  const quit = async () => {
    Atomics.store(i32, L.QUIT >>> 2, 1)
    wake()
    await worker.terminate()
  }
  const contract = { native: () => 3 } as unknown as ContractHandle
  return {
    anira,
    abi,
    handler,
    contract,
    gate,
    quit,
    freed,
    calls,
    endWord: () => Atomics.load(i32, L.WORD >>> 2),
    setFull: (value: boolean) => {
      full = value
    },
    refusePrepare: (how: 'keep' | 'release' | null) => {
      refusePrepare = how
    },
    failMallocs: (count: number) => {
      failMalloc = count
    },
    failInfoOf: (ticket: number) => {
      failInfoOf = ticket
    },
    onCallback: (hook: ((entry: string) => void) | null) => {
      onCallback = hook
    },
    createHandler,
    stack: () => sp,
  }
}

/** A tensor of ELEMENTS floats, value, value + 1, ... */
const tensorOf = (anira: { abi: AniraBindings }, value: number) => {
  const tensor = Tensor.allocate(anira, ANIRA_DTYPE_F32, [ELEMENTS])
  const data = tensor.data() as Float32Array
  for (let i = 0; i < ELEMENTS; ++i) data[i] = value + i
  return tensor
}

/** Whether `promise` is still pending after the event loop ran a while. */
const pending = async (promise: Promise<unknown>) => {
  const marker = Symbol('pending')
  const raced = await Promise.race([
    promise.then(
      () => 'settled',
      () => 'settled'
    ),
    new Promise((resolve) => setTimeout(() => resolve(marker), 50)),
  ])
  return raced === marker
}

test("a job's done settles with its status once a Worker ended it, its outputs written", async () => {
  const s = stand()
  try {
    const input = tensorOf(s.anira, 1)
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    const before = s.stack()
    const ticket = s.handler.submit([input], [output], undefined, -1, { id: 'first' })
    assert.equal(s.stack(), before, 'the stack is restored')
    assert.deepEqual(ticket.userData, { id: 'first' })
    assert.equal(ticket.status(), anira_ticket_status.ANIRA_TICKET_PENDING)
    assert.ok(
      await pending(ticket.done),
      'nothing settles while the Worker holds the job'
    )
    assert.equal(s.endWord(), 0)

    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.equal(s.endWord(), 1, 'the Worker moved the end word once')
    assert.deepEqual(Array.from(output.data()), [2, 4, 6, 8])
    // The pump read the record and closed the ticket: the Ticket answers from the record.
    assert.ok(s.calls.includes(`close ${ticket.native()}`))
    assert.deepEqual(s.handler.ended(), [], 'nothing ended is left open')
    assert.equal(ticket.status(), anira_ticket_status.ANIRA_TICKET_DONE)
    assert.equal(ticket.info().status, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.equal(ticket.info().endMs, 12.5)
    assert.deepEqual(ticket.error(), { status: anira_status.ANIRA_OK, message: '' })
    assert.equal(ticket.outputExtent(0), ELEMENTS)
    assert.equal(ticket.outputReady(0), true)
    assert.equal(ticket.inputReleased(0), true)
    assert.equal(ticket.cancel(), anira_status.ANIRA_OK, 'an ended job is untouched')
    assert.equal(ticket.close(), anira_status.ANIRA_OK)
    assert.equal(ticket.close(), anira_status.ANIRA_ERROR_TICKET_STALE)
    assert.equal(ticket.status(), anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.throws(
      () => ticket.info(),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_TICKET_STALE
    )
  } finally {
    await s.quit()
  }
})

test('many jobs settle behind one Atomics.waitAsync armed at a time, each its own output', async () => {
  const s = stand()
  const waitAsync = (Atomics as unknown as { waitAsync: typeof Atomics.waitAsync })
    .waitAsync
  let armed = 0
  let most = 0
  ;(Atomics as unknown as { waitAsync: unknown }).waitAsync = (
    ...args: Parameters<typeof Atomics.waitAsync>
  ) => {
    const result = waitAsync(...args)
    if (result.async) {
      most = Math.max(most, ++armed)
      void result.value.then(() => --armed)
    }
    return result
  }
  try {
    const jobs = Array.from({ length: 6 }, (_, job) => {
      const input = tensorOf(s.anira, 10 * (job + 1))
      const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
      return {
        output,
        ticket: s.handler.submit([input], [output]),
        value: 10 * (job + 1),
      }
    })
    s.gate(true)
    const statuses = await Promise.all(jobs.map((job) => job.ticket.done))
    assert.deepEqual(
      statuses,
      jobs.map(() => anira_ticket_status.ANIRA_TICKET_DONE)
    )
    for (const job of jobs) {
      assert.deepEqual(
        Array.from(job.output.data()),
        [0, 1, 2, 3].map((i) => 2 * (job.value + i))
      )
    }
    assert.equal(s.endWord(), jobs.length)
    assert.equal(most, 1, 'one wait armed per handler')
  } finally {
    ;(Atomics as unknown as { waitAsync: unknown }).waitAsync = waitAsync
    await s.quit()
  }
})

test("a tensor's destroy waits for the end of the job that borrows it", async () => {
  const s = stand()
  try {
    const input = tensorOf(s.anira, 1)
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    const record = output.native()
    const ticket = s.handler.submit([input], [output])
    output.destroy()
    input.destroy()
    assert.throws(
      () => output.data(),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_STATE
    )
    assert.throws(
      () => s.handler.submit([input], [output]),
      AniraError,
      'nor submitted again'
    )
    assert.ok(!s.freed.has(record), 'not freed while the job may write it')
    s.gate(true)
    await ticket.done
    assert.ok(s.freed.has(record), 'freed once the end was read')
  } finally {
    await s.quit()
  }
})

test('a cancelled job settles CANCELLED, why in its error', async () => {
  const s = stand()
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    assert.equal(ticket.cancel(), anira_status.ANIRA_OK)
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_CANCELLED)
    assert.deepEqual(ticket.error(), {
      status: anira_status.ANIRA_OK,
      message: 'cancelled',
    })
    assert.equal(ticket.outputReady(0), false)
    // The C entry's ANIRA_PENDING, which the binding alone would read as an extent of 0.
    assert.throws(
      () => ticket.outputExtent(0),
      (error: unknown) =>
        error instanceof AniraError && error.status === anira_status.ANIRA_PENDING,
      'no extent of an output not written'
    )
  } finally {
    await s.quit()
  }
})

test('a Ticket closed while its job is pending still has its end read, its tensors given back', async () => {
  const s = stand()
  try {
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    const record = output.native()
    const ticket = s.handler.submit([tensorOf(s.anira, 1)], [output])
    assert.equal(ticket.close(), anira_status.ANIRA_OK)
    output.destroy()
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.ok(
      s.calls.includes(`close ${ticket.native()}`),
      'the pump closed the C ticket'
    )
    assert.ok(s.freed.has(record))
  } finally {
    await s.quit()
  }
})

test('a prepare drops the open tickets: their done answers FAILED, their tensors go back', async () => {
  const s = stand()
  try {
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    const record = output.native()
    const ticket = s.handler.submit([tensorOf(s.anira, 1)], [output])
    output.destroy()
    s.handler.prepare(s.contract)
    // Its end is never read: FAILED, as anira::Ticket::wait answers for a dropped table's.
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.throws(
      () => ticket.info(),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_TICKET_STALE
    )
    assert.ok(s.freed.has(record), 'the job ended with the table: its tensors are free')
    assert.equal(ticket.status(), anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.equal(ticket.cancel(), anira_status.ANIRA_ERROR_TICKET_STALE)
  } finally {
    await s.quit()
  }
})

test("a handler's destroy ends its pump's wait and answers FAILED for what is open", async () => {
  const s = stand()
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.handler.destroy()
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.deepEqual(s.calls.slice(-1), ['destroy'])
  } finally {
    await s.quit()
  }
})

test('a full ticket table throws ANIRA_ERROR_CAPACITY and borrows nothing', async () => {
  const s = stand()
  try {
    s.setFull(true)
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    const record = output.native()
    assert.throws(
      () => s.handler.submit([tensorOf(s.anira, 1)], [output]),
      (error: unknown) =>
        error instanceof AniraError && error.status === anira_status.ANIRA_ERROR_CAPACITY
    )
    output.destroy()
    assert.ok(s.freed.has(record), 'a refused submit left the tensor free at once')
  } finally {
    await s.quit()
  }
})

test('null is the empty tensor of a slot', async () => {
  const s = stand()
  try {
    const records: number[] = []
    const init = s.abi.module._anira_tensor_init_host.bind(s.abi.module)
    ;(
      s.abi.module as unknown as { _anira_tensor_init_host: unknown }
    )._anira_tensor_init_host = (...args: Parameters<typeof init>) => {
      records.push(args[3], Number(s.abi.module.HEAP64[args[4] >>> 3]))
      return init(...args)
    }
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1), null],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    // tensorOf's and the output's allocate, then the empty one: rank 1, extent 0.
    assert.deepEqual(records.slice(-2), [1, 0])
    assert.ok(s.calls.includes('submit 2 1 options 0'))
    s.gate(true)
    await ticket.done
  } finally {
    await s.quit()
  }
})

test("JobOptionsHandle mints the options with the library's defaults and has no onEnd", () => {
  const s = stand()
  void s.quit()
  const defaults = JobOptionsHandle.create(s.anira)
  assert.deepEqual(s.calls, [
    'tail_flush 1',
    `pad ${anira_pad_policy.ANIRA_PAD_REJECT}`,
    `stream ${anira_job_stream.ANIRA_JOB_STREAM_NEW}`,
  ])
  defaults.destroy()
  defaults.destroy()
  s.calls.length = 0
  const options = JobOptionsHandle.create(s.anira, {
    headTrim: [-1, 3],
    tailFlush: false,
    pad: anira_pad_policy.ANIRA_PAD_ZEROS,
    stream: anira_job_stream.ANIRA_JOB_STREAM_CONTINUE,
  }).extJson('org.example.thing', '{"a": 1}')
  assert.deepEqual(s.calls, [
    'head_trim -1,3',
    'tail_flush 0',
    `pad ${anira_pad_policy.ANIRA_PAD_ZEROS}`,
    `stream ${anira_job_stream.ANIRA_JOB_STREAM_CONTINUE}`,
    'ext_json org.example.thing {"a": 1}',
  ])
  assert.ok(!s.calls.includes('on_end'), 'no wake in a Worker realm')
  assert.equal(options.native(), 900)
  options.destroy()
  assert.equal(s.calls.at(-1), 'options destroy')
})

test("the handler's own tensors: allocate, free, and gone with a prepare", async () => {
  const s = stand()
  try {
    const input = s.handler.allocateInput(0)
    assert.equal(input.dtype, ANIRA_DTYPE_F32)
    assert.deepEqual(input.shape, [ELEMENTS])
    ;(input.data() as Float32Array).set([1, 2, 3, 4])
    const output = s.handler.allocateOutput(0, undefined, [ELEMENTS])
    const elementsOf = (tensor: Tensor) =>
      s.abi.module.HEAPU32[(tensor.native() + 152) >>> 2]
    const inputElements = elementsOf(input)
    const outputElements = elementsOf(output)
    const ticket = s.handler.submit([input], [output])
    s.gate(true)
    await ticket.done
    assert.deepEqual(Array.from(output.data()), [2, 4, 6, 8])
    assert.equal(s.handler.freeTensor(output), anira_status.ANIRA_OK)
    assert.ok(
      s.calls.includes(`free_tensor ${outputElements}`),
      'handed back to the handler'
    )
    assert.equal(s.handler.freeTensor(output), anira_status.ANIRA_ERROR_INVALID_ARGUMENT)
    const foreign = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [1])
    assert.equal(s.handler.freeTensor(foreign), anira_status.ANIRA_ERROR_INVALID_ARGUMENT)
    const destroyed = s.handler.allocateOutput(0)
    destroyed.destroy()
    assert.equal(
      s.handler.freeTensor(destroyed),
      anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
      "one the page destroyed is no longer the handler's to free"
    )
    s.handler.prepare(s.contract)
    assert.throws(() => input.data(), AniraError, 'gone with the prepare')
    input.destroy()
    assert.ok(
      !s.calls.includes(`free_tensor ${inputElements}`),
      'a tensor the prepare took is not handed back to the handler'
    )
  } finally {
    await s.quit()
  }
})

test("a handler's tensor freed while a job borrows it never reaches the destroyed handler", async () => {
  const s = stand()
  try {
    const output = s.handler.allocateOutput(0)
    const elements = s.abi.module.HEAPU32[(output.native() + 152) >>> 2]
    const ticket = s.handler.submit([tensorOf(s.anira, 1)], [output])
    assert.equal(
      s.handler.freeTensor(output),
      anira_status.ANIRA_OK,
      'deferred: borrowed'
    )
    assert.ok(
      !s.calls.includes(`free_tensor ${elements}`),
      'not handed back while borrowed'
    )
    s.handler.destroy()
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.ok(
      !s.calls.slice(s.calls.indexOf('destroy')).includes(`free_tensor ${elements}`),
      'the released session took it: no call into the destroyed handler'
    )
  } finally {
    await s.quit()
  }
})

test('a prepare refused before it touched the session keeps its tickets and tensors', async () => {
  const s = stand()
  try {
    const input = s.handler.allocateInput(0)
    const ticket = s.handler.submit(
      [input],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [4])]
    )
    s.refusePrepare('keep')
    assert.throws(() => s.handler.prepare(s.contract), AniraError)
    assert.equal(input.data().length, ELEMENTS, 'the tensor still lives')
    s.gate(true)
    assert.equal(
      await ticket.done,
      anira_ticket_status.ANIRA_TICKET_DONE,
      'the ticket too'
    )
    // One that released the session takes both.
    const held = s.handler.allocateInput(0)
    s.refusePrepare('release')
    assert.throws(() => s.handler.prepare(s.contract), AniraError)
    assert.throws(() => held.data(), AniraError, 'gone with the released session')
  } finally {
    await s.quit()
  }
})

test('a list the pump could not read is read again, the end not lost', async () => {
  const s = stand()
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    // The list's buffer is refused once, when the Worker's end wakes the pump.
    s.failMallocs(1)
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
  } finally {
    await s.quit()
  }
})

test('without Atomics.waitAsync the pump looks on a timer, which a destroy stops', async () => {
  const s = stand()
  const atomics = Atomics as unknown as { waitAsync?: unknown; load: typeof Atomics.load }
  const waitAsync = atomics.waitAsync
  const load = Atomics.load
  let loads = 0
  delete atomics.waitAsync
  atomics.load = ((...args: Parameters<typeof Atomics.load>) => {
    ++loads
    return load(...args)
  }) as typeof Atomics.load
  try {
    const first = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.gate(true)
    assert.equal(await first.done, anira_ticket_status.ANIRA_TICKET_DONE)
    s.gate(false)
    const second = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.handler.destroy()
    assert.equal(await second.done, anira_ticket_status.ANIRA_TICKET_FAILED)
    await new Promise((resolve) => setTimeout(resolve, 20))
    const after = loads
    await new Promise((resolve) => setTimeout(resolve, 30))
    assert.equal(loads, after, 'no look after the destroy')
  } finally {
    atomics.waitAsync = waitAsync
    atomics.load = load
    await s.quit()
  }
})

test("the pump leaves a raw C entry's ticket to the page, which ended() lists until it closes it", async () => {
  const s = stand()
  try {
    const input = tensorOf(s.anira, 1)
    const output = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])
    // A job submitted through the raw C entry, beside one of the package's.
    const raw = s.abi.anira_handler_submit(
      s.handler.native(),
      input.native(),
      1,
      output.native(),
      1,
      0,
      -1,
      0
    )
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 2)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.deepEqual(s.handler.ended(), [raw], 'ended and open: the page closes it')
    assert.ok(!s.calls.includes(`close ${raw}`), 'the pump did not close it')
    s.abi.anira_handler_ticket_close(s.handler.native(), raw)
    assert.deepEqual(s.handler.ended(), [])
  } finally {
    await s.quit()
  }
})

test('a record the pump cannot read forgets that ticket, and the others settle', async () => {
  const s = stand()
  try {
    const first = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    const second = s.handler.submit(
      [tensorOf(s.anira, 2)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.failInfoOf(first.native())
    s.gate(true)
    assert.equal(await first.done, anira_ticket_status.ANIRA_TICKET_FAILED)
    assert.equal(await second.done, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.throws(() => first.info(), AniraError, 'the forgotten Ticket answers stale')
  } finally {
    await s.quit()
  }
})

test('a wait the engine refuses at once is tried again on a timer', async () => {
  const s = stand()
  const atomics = Atomics as unknown as { waitAsync: typeof Atomics.waitAsync }
  const waitAsync = atomics.waitAsync
  let refused = 0
  atomics.waitAsync = ((...args: Parameters<typeof Atomics.waitAsync>) => {
    if (refused++ === 0) throw new TypeError('refused once')
    return waitAsync(...args)
  }) as typeof Atomics.waitAsync
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
    assert.ok(refused >= 2, 'the wait was tried again')
  } finally {
    atomics.waitAsync = waitAsync
    await s.quit()
  }
})

test('jobCounts answers zeros where no Async session answers', async () => {
  const s = stand()
  try {
    s.refusePrepare('release')
    assert.throws(() => s.handler.prepare(s.contract), AniraError)
    assert.deepEqual(s.handler.jobCounts(), {
      submitted: 0,
      refused: 0,
      open: 0,
      pending: 0,
      done: 0,
      late: 0,
      cancelled: 0,
      failed: 0,
    })
  } finally {
    await s.quit()
  }
})

test('Tensor.allocate refuses what it cannot hold, and puts the elements on 64 bytes', async () => {
  const s = stand()
  try {
    const refused = (shape: number[], dtype = ANIRA_DTYPE_F32) =>
      assert.throws(
        () => Tensor.allocate(s.anira, dtype, shape),
        (error: unknown) =>
          error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `[${shape}] of dtype ${dtype}`
      )
    refused([-1])
    refused([1.5])
    refused([1, 1, 1, 1, 1, 1, 1, 1, 1])
    refused([4], 0)
    for (const extents of [[1], [3], [5, 7]]) {
      const tensor = Tensor.allocate(s.anira, ANIRA_DTYPE_F32, extents)
      const elements = s.abi.module.HEAPU32[(tensor.native() + 152) >>> 2]
      assert.equal(elements % 64, 0, `[${extents}]: the elements on a 64-byte boundary`)
      assert.ok(
        Array.from(tensor.data()).every((value) => value === 0),
        'zeroed'
      )
      tensor.destroy()
    }
  } finally {
    await s.quit()
  }
})

test("a settled ticket's accessors refuse a slot it does not have", async () => {
  const s = stand()
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.gate(true)
    await ticket.done
    const noSlot = (error: unknown) =>
      error instanceof AniraError &&
      error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT
    assert.throws(() => ticket.outputExtent(1), noSlot)
    assert.throws(() => ticket.outputReady(1), noSlot)
    assert.throws(() => ticket.inputReleased(1), noSlot)
    assert.equal(ticket.inputReleased(0), true)
  } finally {
    await s.quit()
  }
})

test('submit hands its options and its deadline to the C entry', async () => {
  const s = stand()
  try {
    const options = JobOptionsHandle.create(s.anira, {
      pad: anira_pad_policy.ANIRA_PAD_ZEROS,
    })
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])],
      options,
      123.5
    )
    assert.ok(s.calls.includes(`submit 1 1 options ${options.native()}`))
    assert.ok(s.calls.includes('deadline 123.5'))
    s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    assert.ok(s.calls.includes('deadline -1'), "the contract's deadline by default")
    options.destroy()
    s.gate(true)
    await ticket.done
  } finally {
    await s.quit()
  }
})

// The typed extensions mint the C records the submit reads (as anira::JobOptionsHandle::ext),
// kept until destroy(), which frees them.
test('JobOptionsHandle.ext mints the job_variant and job_backend records and keeps them', async () => {
  const s = stand()
  try {
    const options = JobOptionsHandle.create(s.anira)
    options.ext(new JobVariant({ variant: 2 })).ext(
      new JobBackend({
        backend: { engine: anira_engine.ANIRA_ENGINE_CUSTOM, engineId: 'org.example.b' },
      })
    )
    const records = s.calls.filter((call) => call.startsWith('ext '))
    assert.equal(records.length, 2)
    assert.match(records[0], /^ext job_variant 20 1 variant 2 0 @\d+$/)
    assert.match(
      records[1],
      new RegExp(
        `^ext job_backend 32 1 backend 20 ${anira_engine.ANIRA_ENGINE_CUSTOM} ` +
          `${anira_provider.ANIRA_PROVIDER_NONE} org.example.b - @\\d+$`
      )
    )
    const addresses = records.map((call) => Number(call.split('@')[1]))
    assert.ok(
      addresses.every((at) => !s.freed.has(at)),
      'kept while the handle lives'
    )
    assert.throws(
      () => options.ext({ variant: 1 } as unknown as JobVariant),
      TypeError,
      'a plain object is neither class'
    )
    // A refused record is freed at once, never kept.
    assert.throws(() => options.ext(new JobVariant({ variant: 12 })), AniraError)
    const refused = Number(
      s.calls
        .filter((c) => c.startsWith('ext '))
        .at(-1)!
        .split('@')[1]
    )
    assert.ok(s.freed.has(refused), 'the refused record freed')
    options.destroy()
    assert.ok(
      addresses.every((at) => s.freed.has(at)),
      'freed by destroy()'
    )
  } finally {
    await s.quit()
  }
})

test('JobOptionsHandle destroys its record when a field is refused', () => {
  const s = stand()
  void s.quit()
  assert.throws(() => JobOptionsHandle.create(s.anira, { pad: 7 }), AniraError)
  assert.equal(s.calls.at(-1), 'options destroy')
})

test("another handler's tensor is refused at submit", async () => {
  const s = stand()
  try {
    const other = s.createHandler()
    assert.notEqual(other.native(), s.handler.native())
    const foreign = other.allocateOutput(0)
    const before = s.calls.length
    assert.throws(
      () => s.handler.submit([tensorOf(s.anira, 1)], [foreign]),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_ARGUMENT &&
        error.message.includes('output 0'),
      "its prepare and destroy would not wait for this handler's job"
    )
    assert.ok(!s.calls.slice(before).some((call) => call.startsWith('submit')))
    // Slot by slot: a destroyed input ahead of the foreign output is the refusal.
    const destroyed = tensorOf(s.anira, 1)
    destroyed.destroy()
    assert.throws(
      () => s.handler.submit([destroyed], [foreign]),
      (error: unknown) =>
        error instanceof AniraError &&
        error.status === anira_status.ANIRA_ERROR_INVALID_STATE &&
        error.message.includes('input 0'),
      'the destroyed input first'
    )
    // Its own handler takes it.
    const ticket = other.submit([tensorOf(s.anira, 1)], [foreign])
    s.gate(true)
    assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
  } finally {
    await s.quit()
  }
})

test("a destroy from inside a callback of the handler's prepare throws and changes nothing", async () => {
  const s = stand()
  try {
    const ticket = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    let refusal: unknown = null
    s.onCallback(() => {
      try {
        s.handler.destroy()
      } catch (error) {
        refusal = error
      }
    })
    s.handler.prepare(s.contract)
    assert.ok(
      refusal instanceof AniraError &&
        refusal.status === anira_status.ANIRA_ERROR_INVALID_STATE,
      'the destroy refused'
    )
    assert.ok(!s.calls.includes('destroy'), 'no C destroy')
    s.onCallback(null)
    assert.equal(
      await ticket.done,
      anira_ticket_status.ANIRA_TICKET_FAILED,
      "the prepare's own drop, nothing of the destroy"
    )
    const next = s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
    )
    s.gate(true)
    assert.equal(
      await next.done,
      anira_ticket_status.ANIRA_TICKET_DONE,
      'the handler and its pump run on'
    )
  } finally {
    await s.quit()
  }
})

test('jobCounts reads the C record', async () => {
  const s = stand()
  try {
    s.handler.submit(
      [tensorOf(s.anira, 1)],
      [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [4])]
    )
    assert.equal(s.handler.jobCounts().pending, 1)
    assert.equal(s.handler.jobCounts().done, 0)
  } finally {
    await s.quit()
  }
})

test("a destroy from inside the variant entries' callbacks and the destroy's release throws", async () => {
  const s = stand()
  try {
    const refused: string[] = []
    const tried = new Set<string>()
    s.onCallback((entry) => {
      // Once per entry: a destroy the release let through would run the release again.
      if (tried.has(entry)) return
      tried.add(entry)
      try {
        s.handler.destroy()
      } catch (error) {
        if (
          error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_INVALID_STATE
        ) {
          refused.push(entry)
        }
      }
    })
    s.handler.addVariant({ native: () => 4 } as unknown as ModelConfig)
    s.handler.removeVariant(1)
    assert.deepEqual(refused, ['add_variant', 'remove_variant'])
    assert.ok(!s.calls.includes('destroy'), 'no C destroy from either')
    s.handler.destroy()
    assert.deepEqual(refused, ['add_variant', 'remove_variant', 'release'])
    assert.equal(
      s.calls.filter((call) => call === 'destroy').length,
      1,
      "one C destroy: the release's own refused"
    )
  } finally {
    await s.quit()
  }
})

test("a handler's tensors are gone inside the callbacks of its prepare and its destroy", async () => {
  const s = stand()
  try {
    const seen: string[] = []
    let current = s.handler.allocateInput(0)
    s.onCallback((entry) => {
      try {
        current.data()
        seen.push(`${entry}: live`)
      } catch (error) {
        if (
          error instanceof AniraError &&
          error.status === anira_status.ANIRA_ERROR_INVALID_STATE
        ) {
          seen.push(`${entry}: gone`)
        }
      }
    })
    s.handler.prepare(s.contract)
    current = s.handler.allocateInput(0)
    s.handler.destroy()
    assert.deepEqual(seen, ['prepare: gone', 'release: gone'])
  } finally {
    await s.quit()
  }
})

test('failures while a retry is pending share its one timer', async () => {
  const s = stand()
  const atomics = Atomics as unknown as { waitAsync: typeof Atomics.waitAsync }
  const waitAsync = atomics.waitAsync
  let refusing = true
  atomics.waitAsync = ((...args: Parameters<typeof Atomics.waitAsync>) => {
    if (refusing) throw new TypeError('refused')
    return waitAsync(...args)
  }) as typeof Atomics.waitAsync
  const timeout = globalThis.setTimeout
  let retries = 0
  globalThis.setTimeout = ((handler: () => void, ms?: number) => {
    if (ms === 10) ++retries
    return timeout(handler, ms)
  }) as unknown as typeof setTimeout
  try {
    // Each submit arms, and each wait is refused at once.
    const tickets = [1, 2, 3].map((value) =>
      s.handler.submit(
        [tensorOf(s.anira, value)],
        [Tensor.allocate(s.anira, ANIRA_DTYPE_F32, [ELEMENTS])]
      )
    )
    assert.equal(retries, 1, 'one timer for three refused waits')
    refusing = false
    s.gate(true)
    for (const ticket of tickets) {
      assert.equal(await ticket.done, anira_ticket_status.ANIRA_TICKET_DONE)
    }
  } finally {
    atomics.waitAsync = waitAsync
    globalThis.setTimeout = timeout
    await s.quit()
  }
})
