import { type AniraBindings, heap } from './abi/bindings'
import { anira_job_stream, anira_pad_policy } from './abi/enums'
import { JobBackend, JobVariant } from './ext'
import type { WithAbi } from './ModelConfig'
import { writeBackendId } from './PlanReport'

// anira_ext_job_variant and anira_ext_job_backend on wasm32, which the package writes (Tier-2
// records: test/abi/em_jobs.c pins them): the header (struct_size, version, kind), then the
// variant and a reserved word, or the backend (an anira_backend_id, which writeBackendId writes).
const EXT_HEADER = { structSize: 0, version: 4, kind: 8 }
const EXT_JOB_VARIANT = { size: 20, variant: 12, reserved: 16 }
const EXT_JOB_BACKEND = { size: 32, backend: 12 }

/**
 * The frame-invariant half of an Async job's options, the web's `anira::JobOptions`: the same
 * fields (camelCase) and the same defaults, which `JobOptionsHandle.create` mints into an
 * `anira_job_options`. Where the web differs: no `onEnd` (`anira_job_options_set_on_end` answers
 * `ANIRA_ERROR_NOT_SUPPORTED` on WebAssembly: a wake in an inference Worker's realm cannot settle
 * the page's Promise); a job's end reaches the page through `Ticket.done` instead.
 */
export type JobOptions = {
  /**
   * Elements to drop at the head of each output, one per output of the handler's model, -1 for
   * that output's own latency (`anira_job_options_set_head_trim`). Left out or empty (the
   * default): no trim, the raw stream.
   */
  headTrim?: readonly number[]
  /**
   * Whether the job's tail is flushed through the model (`anira_job_options_set_tail_flush`):
   * on, the job's stream runs past its end on zeros for as many anchor elements as the largest
   * head trim of a Streamed output takes, so that every trimmed destination is complete; off, it
   * runs the job's own extent, and a destination's tail past what its windows wrote is zeros.
   * Default true.
   */
  tailFlush?: boolean
  /**
   * What a job whose extent is no legal window does (`anira_job_options_set_pad`; an
   * `anira_pad_policy`): `ANIRA_PAD_REJECT`, the default, refuses it at submit, `ANIRA_PAD_ZEROS`
   * pads it with zeros.
   */
  pad?: number
  /**
   * Where the job's declared state starts (`anira_job_options_set_stream`; an
   * `anira_job_stream`): `ANIRA_JOB_STREAM_NEW`, the default, from zeros;
   * `ANIRA_JOB_STREAM_CONTINUE` with the state the handler's stream's previous job left, a
   * stateful model's jobs starting one at a time in submit order.
   */
  stream?: number
}

/**
 * An `anira_job_options` minted from a `JobOptions`, the web twin of `anira::JobOptionsHandle`,
 * for `InferenceHandler.submit`. Build it once and reuse it across submits; the submit reads it
 * during the call. A per-job extension is set typed (`ext`: the two kinds the submit consumes,
 * `ext.JobVariant` and `ext.JobBackend`) or as JSON (`extJson`, any kind). Where the web differs:
 * the handle is destroyed with `destroy()` (no RAII), which frees the records `ext` minted.
 */
export class JobOptionsHandle {
  readonly abi: AniraBindings
  private options: number
  /** The records `ext` minted, which the C entry borrows: freed by `destroy()`. */
  private readonly kept: number[] = []

  private constructor(abi: AniraBindings, options: number) {
    this.abi = abi
    this.options = options
  }

  /**
   * `anira_job_options_create` with `options` set; the library's defaults where a field is left
   * out. A refused field throws an `AniraError` (the handle is destroyed first).
   */
  static create(anira: WithAbi, options: JobOptions = {}): JobOptionsHandle {
    const { abi } = anira
    const handle = new JobOptionsHandle(abi, abi.anira_job_options_create())
    try {
      const trims = options.headTrim ?? []
      if (trims.length > 0) {
        const m = abi.module
        const sp = m.stackSave()
        try {
          const at = m.stackAlloc(trims.length * 8)
          trims.forEach((trim, i) => (heap(m).HEAP64[(at >>> 3) + i] = BigInt(trim)))
          abi.anira_job_options_set_head_trim(handle.options, trims.length, at)
        } finally {
          m.stackRestore(sp)
        }
      }
      abi.anira_job_options_set_tail_flush(handle.options, options.tailFlush ?? true)
      abi.anira_job_options_set_pad(
        handle.options,
        options.pad ?? anira_pad_policy.ANIRA_PAD_REJECT
      )
      abi.anira_job_options_set_stream(
        handle.options,
        options.stream ?? anira_job_stream.ANIRA_JOB_STREAM_NEW
      )
    } catch (error) {
      handle.destroy()
      throw error
    }
    return handle
  }

  /**
   * A per-job extension as JSON (`anira_job_options_set_ext_json`), copied: `kind` names the
   * extension kind, `json` is the extension object as JSON text. One that nothing consumes fails
   * the job, never the submit (its `Ticket` ends `ANIRA_TICKET_FAILED`,
   * `ANIRA_ERROR_EXTENSION_UNCONSUMED`).
   */
  extJson(kind: string, json: string): this {
    this.abi.anira_job_options_set_ext_json(this.options, kind, json)
    return this
  }

  /**
   * A per-job extension of a kind the submit consumes itself (`anira_job_options_set_ext`, as
   * `anira::JobOptionsHandle::ext`): an `ext.JobVariant` or an `ext.JobBackend`, which choose the
   * job's plan (`options.ext(new ext.JobVariant({ variant: 1 }))`). The C entry borrows the record
   * until the submits that read the options have returned, so the handle keeps the record it
   * mints (the value, the kind and the ids copied into the module's memory) until `destroy()`; a
   * second value of a kind replaces the first for the submits after it. A refused one throws an
   * `AniraError`; a value of neither class throws a `TypeError`. A job variant or backend without
   * a plan refuses the submit (`ANIRA_ERROR_NOT_FOUND`), and so does a backend against the pair
   * rule (`ANIRA_ERROR_INVALID_ARGUMENT`), not this call.
   */
  ext(value: JobVariant | JobBackend): this {
    // The kind's record: its name, its size, the strings it points at, and its payload's writer.
    const minted =
      value instanceof JobVariant
        ? {
            kind: 'job_variant',
            size: EXT_JOB_VARIANT.size,
            ids: [] as (string | undefined)[],
            write: (u32: Uint32Array, record: number) => {
              u32[(record + EXT_JOB_VARIANT.variant) >>> 2] = value.variant
              u32[(record + EXT_JOB_VARIANT.reserved) >>> 2] = 0
            },
          }
        : value instanceof JobBackend
          ? {
              kind: 'job_backend',
              size: EXT_JOB_BACKEND.size,
              ids: [value.backend.engineId, value.backend.providerId],
              write: (u32: Uint32Array, record: number, idsAt: number[]) =>
                writeBackendId(
                  u32,
                  record + EXT_JOB_BACKEND.backend,
                  value.backend,
                  idsAt[0],
                  idsAt[1]
                ),
            }
          : null
    if (minted === null) {
      throw new TypeError(
        'anira: JobOptionsHandle.ext takes an ext.JobVariant or an ext.JobBackend (extJson ' +
          'sets any other kind)'
      )
    }
    const m = this.abi.module
    const encoder = new TextEncoder()
    const nulTerminated = (text: string) => encoder.encode(`${text}\0`)
    const kind = nulTerminated(minted.kind)
    const idTexts = minted.ids.map((id) => (id === undefined ? null : nulTerminated(id)))
    const size = minted.size
    const total = idTexts.reduce((sum, id) => sum + (id?.length ?? 0), size + kind.length)
    const record = m._malloc(total)
    if (record === 0) throw new RangeError('anira: out of memory for a job extension')
    // The record first, the strings behind it: the kind, then the ids (0 for an id left out).
    const bytes = heap(m).HEAPU8
    bytes.fill(0, record, record + size)
    let at = record + size
    const place = (encoded: Uint8Array | null) => {
      if (encoded === null) return 0
      const where = at
      bytes.set(encoded, where)
      at += encoded.length
      return where
    }
    const kindAt = place(kind)
    const idsAt = idTexts.map(place)
    const u32 = heap(m).HEAPU32
    u32[(record + EXT_HEADER.structSize) >>> 2] = size
    u32[(record + EXT_HEADER.version) >>> 2] = 1
    u32[(record + EXT_HEADER.kind) >>> 2] = kindAt
    minted.write(u32, record, idsAt)
    try {
      this.abi.anira_job_options_set_ext(this.options, record)
    } catch (error) {
      m._free(record)
      throw error
    }
    this.kept.push(record)
    return this
  }

  /** The `anira_job_options*` the raw entries take. */
  native(): number {
    return this.options
  }

  /** `anira_job_options_destroy`, then the records `ext` minted are freed. */
  destroy(): void {
    if (this.options === 0) return
    this.abi.anira_job_options_destroy(this.options)
    this.options = 0
    for (const record of this.kept) this.abi.module._free(record)
    this.kept.length = 0
  }
}
