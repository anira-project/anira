// ONNX Runtime Web as a JavaScript engine of anira, for an inference Worker's module:
//
//   import { defineEngine } from '@anira-project/anira/scope'
//   import { ONNXRUNTIME_WEB_ENGINE_ID, onnxRuntimeWeb } from '@anira-project/anira/engines/onnxruntime-web'
//   defineEngine(ONNXRUNTIME_WEB_ENGINE_ID, onnxRuntimeWeb({ model: new URL('./model.onnx', import.meta.url) }))
//
// It loads onnxruntime-web's wasm module in each Worker and calls its C API synchronously from
// the Worker's loop, mirroring the built-in ONNX Runtime engine (src/engines/OnnxRuntimeAdapter.cpp):
// one session per loaded model (its load creates it, the model's unload releases it), and per
// call one ORT tensor per model tensor, of the tensor's dtype (the spec's: every dtype anira
// names, as ONNX's element type), shaped by the session's metadata (a single dynamic dimension
// resolved from the element count), the outputs copied into the call's tensors. The data is
// copied both ways: anira's module and onnxruntime-web's are two wasm memories.
// The module's own ONNX Runtime ("engine": "onnxruntime") needs none of this; this engine is for a
// page that wants onnxruntime-web's build, or more than one thread per inference (`numThreads`),
// which the module's own engine cannot have: the module starts no pthread.
import {
  ANIRA_DTYPE_BF16,
  ANIRA_DTYPE_BOOL8,
  ANIRA_DTYPE_F16,
  ANIRA_DTYPE_F32,
  ANIRA_DTYPE_F64,
  ANIRA_DTYPE_I16,
  ANIRA_DTYPE_I32,
  ANIRA_DTYPE_I64,
  ANIRA_DTYPE_I8,
  ANIRA_DTYPE_U8,
  anira_status,
} from '../abi/enums'
import { dtypeBytes } from '../dtype'
import { type DownloadLog, download, downloadSync } from '../download'
import { logWarning } from '../log'
import {
  engineTensors,
  type Engine,
  type EngineFactory,
  type EngineLoadInfo,
  type ScopeEnv,
} from '../registry'

// onnxruntime-web does not expose this factory in its package `exports`; the package's Vite config
// aliases the specifier to node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs.
import ortWasmFactory from 'onnxruntime-web/ort-wasm-simd-threaded.mjs'

// The id lives in a module of its own, which the root entry re-exports without this engine.
export { ONNXRUNTIME_WEB_ENGINE_ID, ONNXRUNTIME_WEB_ENGINE_EDGES } from './ids'

export type OnnxRuntimeWebOptions = {
  /**
   * The model: a URL the engine fetches in its init, or the bytes. The engine then holds one
   * session of its own from its init for its Worker's life, and every loaded model of the
   * engine runs on it, whatever its entry names. Default: each loaded model is its own
   * session, created from the model entry (its bytes, which `ModelConfig.fromUrl` attached on
   * the main thread, so the model is fetched once; or its path, fetched synchronously by the
   * Worker, absolute or relative to the module's glue) and released when the model is unloaded.
   * A fetch that fails is tried again (the web guide "Custom Inference Engines", section "ONNX
   * Runtime Web", states when and how often). A model the init cannot fetch fails the init, and
   * `Context.ready()` rejects with the error, naming the engine.
   */
  model?: string | URL | Uint8Array
  /**
   * The intra-op threads one inference runs on: the inference Worker's own thread and
   * `numThreads - 1` threads of onnxruntime-web's, Workers that its module starts in the
   * engine's init, before the inference Worker's loop, and that every session of the Worker
   * shares (the environment's global pool). Default 1: no Worker of onnxruntime-web's. More
   * than 1 shortens one inference where anira's inference threads cannot run several at once:
   * a stateful model (a declared state pair), whose inferences run one after another, or one
   * large model on one handler. Each inference Worker's runtime starts its own threads, so the
   * cores used are the pool's size times this count. One count per worker module: the engines a
   * Worker defines share its runtime, and an engine whose count differs from the one the runtime
   * started with fails its init.
   */
  numThreads?: number
  /**
   * Inferences the engine runs over zeros of the model's input shapes right after it creates a
   * session (a dynamic extent taken as 1), so the stream's first inferences do not pay
   * onnxruntime-web's first-run setup. Default 0. anira's warm-up (a contract's
   * `"warmup": { "fixed": n }`) runs on its built-in engines only; a JavaScript engine warms
   * itself. With `model` the session, and so the warm-up, comes in the engine's init, before
   * the inference Worker's loop; over a model entry it comes with the entry's load, at the
   * Worker's first call for that model.
   */
  warmup?: number
}

/** The ONNX Runtime Web wasm module's C API, as far as the engine calls it. */
interface OrtWasmModule {
  _OrtInit(numThreads: number, loggingLevel: number): number
  _OrtCreateSessionOptions(...args: number[]): number
  _OrtReleaseSessionOptions(handle: number): number
  _OrtCreateSession(
    modelData: number,
    modelDataLength: number,
    sessionOptions: number
  ): number
  _OrtReleaseSession(handle: number): number
  _OrtGetInputOutputCount(
    session: number,
    inputCount: number,
    outputCount: number
  ): number
  _OrtGetInputOutputMetadata(
    session: number,
    index: number,
    name: number,
    meta: number
  ): number
  _OrtCreateTensor(...args: number[]): number
  _OrtReleaseTensor(handle: number): number
  _OrtRun(...args: number[]): number
  _OrtGetTensorData(...args: number[]): number
  _OrtGetLastError(code: number, message: number): void
  _OrtCreateRunOptions(...args: number[]): number
  _OrtReleaseRunOptions(handle: number): number
  _OrtFree(ptr: number): number
  _malloc(size: number): number
  _free(ptr: number): void
  stackSave(): number
  stackRestore(ptr: number): void
  stackAlloc(size: number): number
  setValue(ptr: number, value: number, type: string): void
  getValue(ptr: number, type: string): number
  UTF8ToString(ptr: number): string
  HEAPU8: Uint8Array
  HEAP32: Int32Array
  HEAPU32: Uint32Array
  PTR_SIZE: number
}

/** A model tensor as the session's metadata describes it, with its ONNX element type. */
type TensorMeta = { namePtr: number; dims: number[]; onnxType: number }

// ONNX's element type (TensorProto.DataType, what _OrtCreateTensor takes) of each dtype anira
// names.
const ONNX_TYPES = new Map<number, number>([
  [ANIRA_DTYPE_F32, 1],
  [ANIRA_DTYPE_U8, 2],
  [ANIRA_DTYPE_I8, 3],
  [ANIRA_DTYPE_I16, 5],
  [ANIRA_DTYPE_I32, 6],
  [ANIRA_DTYPE_I64, 7],
  [ANIRA_DTYPE_BOOL8, 9],
  [ANIRA_DTYPE_F16, 10],
  [ANIRA_DTYPE_F64, 11],
  [ANIRA_DTYPE_BF16, 16],
])

/** The anira dtype of an ONNX element type; undefined for one anira does not name. */
const dtypeOfOnnx = (onnxType: number): number | undefined =>
  [...ONNX_TYPES].find(([, type]) => type === onnxType)?.[0]

/** The bytes of one input of a run, the tensor's dtype and the dims it is shaped by. */
type RunInput = { bytes: Uint8Array; dtype: number; dims: number[] }

// One ORT runtime per scope, shared by the scope's engines, with the thread count it started with.
let ortRuntime: { module: Promise<OrtWasmModule>; numThreads: number } | null = null

// onnxruntime-web's module with `numThreads - 1` Workers of its own, started before the factory
// resolves (its glue loads itself into each, by its import.meta.url), and its environment, whose
// global intra-op pool of `numThreads` threads every session of the runtime runs on.
const startRuntime = async (numThreads: number): Promise<OrtWasmModule> => {
  const ort = (await ortWasmFactory({ numThreads })) as OrtWasmModule
  if (ort._OrtInit(numThreads, 3) !== 0)
    throw new Error('onnxruntime-web: _OrtInit failed')
  return ort
}

// A model file read on an inference Worker whose event loop does not run (its C loop blocks):
// a synchronous request, which a Worker may make, tried again as every download of the package
// is (download.ts), each retry warned through `log`. Absolute, or relative to the module's glue.
const fetchSync = (log: DownloadLog, path: string): Uint8Array =>
  downloadSync(new URL(path, globalThis.location.href).href, log)

// The model of `options.model`, fetched in the engine's init (tried again as every download of
// the package is, download.ts, each retry warned through `log`) unless it is the bytes.
const readModel = async (
  log: DownloadLog,
  model: string | URL | Uint8Array
): Promise<Uint8Array> => (model instanceof Uint8Array ? model : download(model, log))

/** Replace a single dynamic dim (-1) by what the element count leaves for it. */
const resolveDims = (dims: number[], elements: number): number[] => {
  const dynamic = dims.filter((d) => d === -1).length
  if (dynamic === 0) return dims
  if (dynamic > 1)
    throw new Error('onnxruntime-web: at most one dynamic dimension is supported')
  const fixed = dims.reduce((product, d) => (d === -1 ? product : product * d), 1)
  return dims.map((d) => (d === -1 ? Math.floor(elements / fixed) : d))
}

/**
 * One session of onnxruntime-web: a loaded model of the engine in one Worker. Created from the
 * model's bytes (copied into ORT's own heap, a separate module); `destroy` gives the session,
 * its run options and the names of its tensors back to ORT.
 */
class OnnxRuntimeWebLoaded implements Engine.Loaded {
  private readonly env: ScopeEnv
  private readonly ort: OrtWasmModule
  private session = 0
  private runOptions = 0
  private inputs: TensorMeta[] = []
  private outputs: TensorMeta[] = []

  constructor(env: ScopeEnv, ort: OrtWasmModule, bytes: Uint8Array, warmup: number) {
    this.env = env
    this.ort = ort
    const sessionOptions = ort._OrtCreateSessionOptions(99, 1, 1, 0, 0, 0, 0, 3, 0, 0)
    if (sessionOptions === 0)
      throw new Error('onnxruntime-web: _OrtCreateSessionOptions failed')
    const data = ort._malloc(bytes.length)
    ort.HEAPU8.set(bytes, data)
    this.session = ort._OrtCreateSession(data, bytes.length, sessionOptions)
    ort._free(data)
    ort._OrtReleaseSessionOptions(sessionOptions)
    if (this.session === 0) {
      throw new Error(`onnxruntime-web: _OrtCreateSession failed: ${this.lastError()}`)
    }
    // From here on a throw gives back what was created: nobody holds the object yet.
    try {
      this.runOptions = ort._OrtCreateRunOptions(2, 0, 0, 0)
      const sp = ort.stackSave()
      const counts = ort.stackAlloc(2 * ort.PTR_SIZE)
      const word = ort.PTR_SIZE === 4 ? 'i32' : 'i64'
      ort._OrtGetInputOutputCount(this.session, counts, counts + ort.PTR_SIZE)
      const numInputs = Number(ort.getValue(counts, word))
      const numOutputs = Number(ort.getValue(counts + ort.PTR_SIZE, word))
      ort.stackRestore(sp)
      this.metadata(this.inputs, 0, numInputs)
      this.metadata(this.outputs, numInputs, numOutputs)
      this.warmUp(warmup)
    } catch (error) {
      this.destroy()
      throw error
    }
  }

  /** The session, its run options and its tensors' names (ORT allocated them) go back to ORT. */
  destroy(): void {
    const ort = this.ort
    for (const meta of [...this.inputs, ...this.outputs]) ort._OrtFree(meta.namePtr)
    this.inputs = []
    this.outputs = []
    if (this.runOptions !== 0) ort._OrtReleaseRunOptions(this.runOptions)
    this.runOptions = 0
    if (this.session !== 0) ort._OrtReleaseSession(this.session)
    this.session = 0
  }

  // `iterations` runs over zeros of the inputs' shapes (a dynamic extent taken as 1) and the
  // model's element types.
  private warmUp(iterations: number): void {
    if (iterations === 0) return
    const inputs = this.inputs.map((meta): RunInput => {
      const dims = meta.dims.map((d) => (d < 0 ? 1 : d))
      const elements = dims.reduce((product, d) => product * d, 1)
      const dtype = dtypeOfOnnx(meta.onnxType)
      if (dtype === undefined) {
        throw new Error(
          `onnxruntime-web: warm-up: the model's input is of ONNX element type ` +
            `${meta.onnxType}, which anira names no dtype for`
        )
      }
      return { bytes: new Uint8Array(elements * dtypeBytes(dtype)), dtype, dims }
    })
    for (let k = 0; k < iterations; k++) {
      if (!this.run(inputs, () => {})) {
        throw new Error(`onnxruntime-web: warm-up run failed: ${this.lastError()}`)
      }
    }
  }

  process(ctx: number): number {
    const ort = this.ort
    if (this.session === 0) return anira_status.ANIRA_ERROR_INVALID_STATE
    const { inputs, outputs } = engineTensors(this.env, ctx)
    const unsupported = (t: { data: unknown; dtype: number }) =>
      t.data === null || !ONNX_TYPES.has(t.dtype)
    if (inputs.some(unsupported) || outputs.some(unsupported)) {
      return anira_status.ANIRA_ERROR_NOT_SUPPORTED // packed host tensors alone
    }
    // The spec's dtype must be the model's element type, as the built-in engine checks at load.
    const differs = (t: { dtype: number }, meta: TensorMeta | undefined) =>
      meta !== undefined && ONNX_TYPES.get(t.dtype) !== meta.onnxType
    if (
      inputs.some((t, i) => differs(t, this.inputs[i])) ||
      outputs.some((t, i) => differs(t, this.outputs[i]))
    ) {
      return anira_status.ANIRA_ERROR_CONFIG
    }
    const ok = this.run(
      inputs.slice(0, this.inputs.length).map((input, i) => ({
        bytes: new Uint8Array(
          input.data!.buffer,
          input.data!.byteOffset,
          input.elements * dtypeBytes(input.dtype)
        ),
        dtype: input.dtype,
        dims: resolveDims(this.inputs[i].dims, input.elements),
      })),
      (results) => {
        const P = ort.PTR_SIZE
        for (let i = 0; i < Math.min(outputs.length, results.length); i++) {
          if (results[i] === 0) continue
          const info = ort.stackAlloc(4 * P)
          ort._OrtGetTensorData(results[i], info, info + P, info + 2 * P, info + 3 * P)
          const data = Number(ort.getValue(info + P, '*'))
          const out = outputs[i].data!
          new Uint8Array(out.buffer, out.byteOffset, out.byteLength).set(
            new Uint8Array(ort.HEAPU8.buffer, data, out.byteLength)
          )
        }
      }
    )
    return ok ? anira_status.ANIRA_OK : anira_status.ANIRA_ERROR_ENGINE
  }

  // One _OrtRun: each input's bytes copied into ORT's heap as a tensor of its dtype's ONNX
  // element type shaped `dims`, the output tensors handed to `read` before they are released.
  // False when ORT fails.
  private run(inputs: RunInput[], read: (results: number[]) => void): boolean {
    const ort = this.ort
    const tensors: number[] = []
    const buffers: number[] = []
    const P = ort.PTR_SIZE
    const sp = ort.stackSave()
    try {
      for (const input of inputs) {
        const bytes = input.bytes.byteLength
        const data = ort._malloc(Math.max(bytes, 1))
        buffers.push(data)
        ort.HEAPU8.set(input.bytes, data)
        const dims = input.dims
        const shape = ort.stackAlloc(dims.length * P)
        dims.forEach((d, k) => ort.setValue(shape + k * P, d, P === 4 ? 'i32' : 'i64'))
        const tensor = ort._OrtCreateTensor(
          ONNX_TYPES.get(input.dtype)!,
          data,
          bytes,
          shape,
          dims.length,
          1
        )
        if (tensor === 0) return false
        tensors.push(tensor)
      }
      const inNames = ort.stackAlloc(this.inputs.length * P)
      const inValues = ort.stackAlloc(this.inputs.length * P)
      const outNames = ort.stackAlloc(this.outputs.length * P)
      const outValues = ort.stackAlloc(this.outputs.length * P)
      this.inputs.forEach((meta, i) => {
        ort.setValue(inNames + i * P, meta.namePtr, '*')
        ort.setValue(inValues + i * P, tensors[i] ?? 0, '*')
      })
      this.outputs.forEach((meta, i) => {
        ort.setValue(outNames + i * P, meta.namePtr, '*')
        ort.setValue(outValues + i * P, 0, '*')
      })
      const failed = ort._OrtRun(
        this.session,
        inNames,
        inValues,
        this.inputs.length,
        outNames,
        this.outputs.length,
        outValues,
        this.runOptions
      )
      const results = this.outputs.map((_, i) =>
        Number(ort.getValue(outValues + i * P, '*'))
      )
      try {
        if (failed !== 0) return false
        read(results)
        return true
      } finally {
        for (const result of results) if (result !== 0) ort._OrtReleaseTensor(result)
      }
    } finally {
      for (const tensor of tensors) ort._OrtReleaseTensor(tensor)
      for (const data of buffers) ort._free(data)
      ort.stackRestore(sp)
    }
  }

  private lastError(): string {
    const ort = this.ort
    const sp = ort.stackSave()
    const out = ort.stackAlloc(2 * ort.PTR_SIZE)
    ort._OrtGetLastError(out, out + ort.PTR_SIZE)
    const message = Number(ort.getValue(out + ort.PTR_SIZE, '*'))
    ort.stackRestore(sp)
    return message ? ort.UTF8ToString(message) : ''
  }

  // Appends the metadata of `count` tensors from `start` on to `into`: each name is the
  // object's from there (destroy frees it), also when a later tensor throws.
  private metadata(into: TensorMeta[], start: number, count: number): void {
    const ort = this.ort
    const P = ort.PTR_SIZE
    for (let i = 0; i < count; i++) {
      const sp = ort.stackSave()
      const out = ort.stackAlloc(2 * P)
      if (ort._OrtGetInputOutputMetadata(this.session, start + i, out, out + P) !== 0) {
        ort.stackRestore(sp)
        throw new Error(`onnxruntime-web: no metadata for tensor ${start + i}`)
      }
      const namePtr = Number(ort.getValue(out, '*'))
      const meta = Number(ort.getValue(out + P, '*'))
      ort.stackRestore(sp)
      const dims: number[] = []
      if (ort.HEAP32[meta >> 2] !== 0) {
        const n = ort.HEAPU32[(meta >> 2) + 1]
        for (let d = 0; d < n; d++) {
          // Two arrays of n entries: the symbolic names, then the numeric extents.
          const symbolic = Number(ort.getValue(meta + 8 + d * P, '*'))
          dims.push(
            symbolic !== 0 ? -1 : Number(ort.getValue(meta + 8 + (d + n) * P, '*'))
          )
        }
      }
      // The first word: the ONNX element type (0 for a value that is no tensor).
      const onnxType = ort.HEAP32[meta >> 2]
      ort._OrtFree(meta)
      into.push({ namePtr, dims, onnxType })
    }
  }
}

class OnnxRuntimeWebEngine implements Engine {
  private readonly env: ScopeEnv
  private readonly options: OnnxRuntimeWebOptions
  private ort: OrtWasmModule | null = null
  /** The session over `options.model`, the engine's for its Worker's life; null without one. */
  private own: OnnxRuntimeWebLoaded | null = null
  /** How its downloads speak: each retry a Warning record through `env`'s module. */
  private readonly downloadLog: DownloadLog

  constructor(env: ScopeEnv, options: OnnxRuntimeWebOptions) {
    this.env = env
    this.options = options
    this.downloadLog = { label: 'onnxruntime-web', warn: logWarning(env.abi) }
  }

  async init(): Promise<void> {
    const numThreads = this.options.numThreads ?? 1
    if (!Number.isInteger(numThreads) || numThreads < 1) {
      throw new Error(
        `onnxruntime-web: numThreads must be a whole number of at least 1, not ${numThreads}`
      )
    }
    const warmup = this.options.warmup ?? 0
    if (!Number.isInteger(warmup) || warmup < 0) {
      throw new Error(
        `onnxruntime-web: warmup must be a whole number of at least 0, not ${warmup}`
      )
    }
    if (ortRuntime !== null && ortRuntime.numThreads !== numThreads) {
      throw new Error(
        `onnxruntime-web: this Worker's runtime runs ${ortRuntime.numThreads} thread(s); an ` +
          `engine of the same worker module asked for ${numThreads}`
      )
    }
    const bytes = this.options.model
      ? await readModel(this.downloadLog, this.options.model)
      : null
    ortRuntime ??= { module: startRuntime(numThreads), numThreads }
    this.ort = await ortRuntime.module
    if (bytes) this.own = new OnnxRuntimeWebLoaded(this.env, this.ort, bytes, warmup)
  }

  /**
   * One loaded model: a session of its own, created from the entry's bytes (copied into ORT's
   * own heap, a separate module) or its fetched path, and released by the object's `destroy`
   * when the model is unloaded. With an explicit `model` every loaded model runs on the
   * engine's own session instead, which no unload releases.
   */
  load(info: EngineLoadInfo): Engine.Loaded {
    if (!this.ort) throw new Error('onnxruntime-web: load before the engine initialised')
    const own = this.own
    if (own) return { process: (ctx) => own.process(ctx) }
    const bytes =
      info.modelBytes ??
      (info.modelPath !== null ? fetchSync(this.downloadLog, info.modelPath) : null)
    if (!bytes) {
      throw new Error(
        `onnxruntime-web: model entry ${info.row} has neither bytes nor a path, and no ` +
          'model was given to onnxRuntimeWeb()'
      )
    }
    return new OnnxRuntimeWebLoaded(this.env, this.ort, bytes, this.options.warmup ?? 0)
  }
}

/**
 * The factory of `defineEngine` for an ONNX Runtime Web engine: a session per loaded model,
 * over the model entries it runs (the default), or one session over `options.model`.
 */
export const onnxRuntimeWeb =
  (options: OnnxRuntimeWebOptions = {}): EngineFactory =>
  (env) =>
    new OnnxRuntimeWebEngine(env, options)
