import { type AniraBindings, heap } from './abi/bindings'
import { anira_job_stream, anira_pad_policy } from './abi/enums'
import type { WithAbi } from './ModelConfig'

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
 * during the call. Where the web differs: the handle is destroyed with `destroy()` (no RAII), and
 * a per-job extension is set as JSON alone (`extJson`; the typed `ext` of `anira.hpp` has no web
 * spelling yet).
 */
export class JobOptionsHandle {
  readonly abi: AniraBindings
  private options: number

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

  /** The `anira_job_options*` the raw entries take. */
  native(): number {
    return this.options
  }

  destroy(): void {
    if (this.options === 0) return
    this.abi.anira_job_options_destroy(this.options)
    this.options = 0
  }
}
