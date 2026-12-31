import { type AniraBindings, heap } from './abi/bindings'
import { anira_status } from './abi/enums'
import { anira_tensor } from './abi/layout'
import { AniraError } from './AniraError'
import { dtypeBytes, typedView, type TypedArray } from './dtype'
import type { WithAbi } from './ModelConfig'

// The boundary a host tensor's elements start on: the plans' default buffer alignment
// (engine::Loaded::k_default_buffer_alignment), so that a plan that binds a slot in place binds
// the tensor without a staged copy.
const DATA_ALIGNMENT = 64

/**
 * Who frees a tensor's elements: the package (`Tensor.allocate`, one heap block with the
 * record), or the handler whose `allocateInput` or `allocateOutput` made them (its
 * `anira_handler_free_tensor`, its next prepare or its destroy).
 */
type Owner = { kind: 'heap' } | { kind: 'handler'; handler: number }

/**
 * A host tensor (`anira_tensor`) over the module's heap, the web twin of `anira::Tensor`: its
 * elements in the shared memory, which the page reads and writes through `data()` and a job
 * reads or writes through `native()`. `Tensor.allocate` makes one of the package's (zeroed, its
 * elements on a 64-byte boundary, so a plan that binds the slot in place binds it without a
 * copy); `InferenceHandler.allocateInput` and `allocateOutput` hand out the handler's own.
 *
 * Where the web differs: `anira::Tensor` is the C descriptor over memory the host owns, and the
 * host frees that memory itself; here the memory is the module's heap, and `destroy()` frees it
 * (no RAII). A job borrows the tensors its submit took until the end pump has read its end
 * (`Ticket.done` settled): a `destroy()` meanwhile is deferred until then, so the page never
 * frees memory a job still reads or writes. A handler's tensor goes with the handler's next
 * prepare or its destroy, as the C entry says: `data()` throws from then on.
 */
export class Tensor {
  readonly abi: AniraBindings
  /** The element type, an `anira_dtype`. */
  readonly dtype: number
  /** The extents. */
  readonly shape: readonly number[]
  /** The number of elements: the product of the extents. */
  readonly elements: number
  private record: number
  private readonly elementsAt: number
  private readonly owner: Owner
  private borrows = 0
  private destroyRequested = false
  private gone = false

  private constructor(
    abi: AniraBindings,
    record: number,
    elementsAt: number,
    dtype: number,
    shape: readonly number[],
    owner: Owner
  ) {
    this.abi = abi
    this.record = record
    this.elementsAt = elementsAt
    this.dtype = dtype
    this.shape = shape
    this.elements = shape.reduce((product, extent) => product * extent, 1)
    this.owner = owner
  }

  /**
   * A tensor of `dtype` (an `anira_dtype`) and `shape` on the module's heap, its elements zeroed
   * and on a 64-byte boundary (`anira_tensor_init_host` over them). An extent is an integer of 0
   * or more, at most `ANIRA_MAX_RANK` (8) of them; anything else throws an `AniraError` with
   * `ANIRA_ERROR_INVALID_ARGUMENT`, and a heap that cannot hold it a `RangeError`. Free it with
   * `destroy()`.
   */
  static allocate(anira: WithAbi, dtype: number, shape: readonly number[]): Tensor {
    const { abi } = anira
    const extents = checkedShape(shape)
    const bytes =
      extents.reduce((product, extent) => product * extent, 1) * dtypeBytes(dtype)
    if (!Number.isFinite(bytes) || bytes < 0) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira: Tensor.allocate: dtype ${dtype} names no element type`
      )
    }
    const m = abi.module
    // The record first (malloc's alignment covers its 8), the elements behind it on the
    // 64-byte boundary.
    const block = m._malloc(anira_tensor.size + DATA_ALIGNMENT + bytes)
    if (block === 0) throw new RangeError('anira: out of memory for a tensor')
    const elementsAt =
      (block + anira_tensor.size + DATA_ALIGNMENT - 1) & ~(DATA_ALIGNMENT - 1)
    heap(m).HEAPU8.fill(0, elementsAt, elementsAt + bytes)
    const sp = m.stackSave()
    try {
      const shapeAt = m.stackAlloc(Math.max(extents.length, 1) * 8)
      extents.forEach(
        (extent, i) => (heap(m).HEAP64[(shapeAt >>> 3) + i] = BigInt(extent))
      )
      abi.anira_tensor_init_host(block, elementsAt, dtype, extents.length, shapeAt)
    } finally {
      m.stackRestore(sp)
    }
    if (heap(m).HEAPU32[(block + anira_tensor.fields.dtype.offset) >>> 2] === 0) {
      m._free(block)
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira: Tensor.allocate: dtype ${dtype} names no element type`
      )
    }
    return new Tensor(abi, block, elementsAt, dtype, extents, { kind: 'heap' })
  }

  /**
   * The tensor a handler's `anira_handler_allocate_input` or `_output` wrote into `record` (a
   * heap block of the package's, `anira_tensor.size` bytes): its dtype, shape and elements read
   * back from the record. The package's `InferenceHandler` alone makes these.
   * @internal
   */
  static ofHandler(abi: AniraBindings, handler: number, record: number): Tensor {
    const m = heap(abi.module)
    const dtype = m.HEAPU32[(record + anira_tensor.fields.dtype.offset) >>> 2]
    const ndim = m.HEAPU32[(record + anira_tensor.fields.ndim.offset) >>> 2]
    const shape: number[] = []
    for (let axis = 0; axis < ndim; ++axis) {
      shape.push(
        Number(m.HEAP64[((record + anira_tensor.fields.shape.offset) >>> 3) + axis])
      )
    }
    // The pointer's low 4 bytes on wasm32 (an 8-byte ANIRA_PTR slot).
    const elementsAt = m.HEAPU32[(record + anira_tensor.fields.handle.offset) >>> 2]
    return new Tensor(abi, record, elementsAt, dtype, shape, { kind: 'handler', handler })
  }

  /**
   * A typed view of the elements as the memory is now (the view of each dtype `typedView`
   * names: float16 and bfloat16 as their 16-bit words, bool8 as bytes). Take a new one after
   * any call that may grow the memory: a view made before a growth covers the old buffer.
   * Throws an `AniraError` with `ANIRA_ERROR_INVALID_STATE` once the tensor was destroyed, or
   * once the handler that made it was prepared again or destroyed.
   */
  data(): TypedArray {
    this.checkLive('data')
    const view = typedView(
      heap(this.abi.module).HEAPU8.buffer,
      this.elementsAt,
      this.dtype,
      this.elements
    )
    if (view === null) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
        `anira: Tensor.data: dtype ${this.dtype} has no typed view`
      )
    }
    return view
  }

  /**
   * The `anira_tensor*` the raw entries take. Throws as `data()` does once the tensor is gone.
   */
  native(): number {
    this.checkLive('native')
    return this.record
  }

  /**
   * Free the tensor: its heap block, or, for a handler's, `anira_handler_free_tensor`. Deferred
   * while a job borrows it (until the end pump has read that job's end); a second call does
   * nothing.
   */
  destroy(): void {
    if (this.destroyRequested) return
    this.destroyRequested = true
    if (this.borrows === 0) this.free()
  }

  /**
   * Whether the handler's tensor `handler` made this one (`InferenceHandler.freeTensor`).
   * @internal
   */
  ownedBy(handler: number): boolean {
    return this.owner.kind === 'handler' && this.owner.handler === handler
  }

  /** A job took the tensor (its submit checked it live): a destroy waits for `giveBack`. @internal */
  borrow(): void {
    ++this.borrows
  }

  /** The job's end was read (or its ticket table is gone). @internal */
  giveBack(): void {
    if (this.borrows > 0) --this.borrows
    if (this.borrows === 0 && this.destroyRequested) this.free()
  }

  /**
   * The handler that made the tensor was prepared again or destroyed, which freed its elements:
   * the record alone is left, which `destroy()` frees. @internal
   */
  forget(): void {
    this.gone = true
    if (this.borrows === 0 && this.destroyRequested) this.free()
  }

  private free(): void {
    if (this.record === 0) return
    const record = this.record
    this.record = 0
    if (this.owner.kind === 'handler' && !this.gone) {
      // The handler's entry zeroes the record; a refusal (a prepare took the tensor meanwhile)
      // leaves nothing of the handler's to free.
      try {
        this.abi.anira_handler_free_tensor(this.owner.handler, record)
      } catch {
        // gone with the handler's prepare
      }
    }
    this.gone = true
    this.abi.module._free(record)
  }

  private checkLive(what: string): void {
    if (this.record === 0 || this.gone || this.destroyRequested) {
      throw new AniraError(
        anira_status.ANIRA_ERROR_INVALID_STATE,
        `anira: Tensor.${what}: the tensor was destroyed, or its handler was prepared again`
      )
    }
  }
}

/** The extents of a shape, checked: integers of 0 or more, at most ANIRA_MAX_RANK of them. */
const checkedShape = (shape: readonly number[]): number[] => {
  if (
    shape.length > 8 ||
    !shape.every((extent) => Number.isSafeInteger(extent) && extent >= 0)
  ) {
    throw new AniraError(
      anira_status.ANIRA_ERROR_INVALID_ARGUMENT,
      `anira: Tensor.allocate: [${shape.join(', ')}] is no shape (at most 8 integer extents, ` +
        'each 0 or more)'
    )
  }
  return [...shape]
}
