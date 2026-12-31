import { type AniraBindings, heap } from './abi/bindings'
import { ANIRA_PHASE_BIT, anira_phase } from './abi/enums'
import type { InputSpec } from './staticInput'
import { BUNDLED_ENGINE_EDGES } from './engines/ids'
import type { ModelConfig, WithAbi } from './ModelConfig'
import { keyOf } from './registry'

/**
 * How a JavaScript engine passes its slots to its runtime, as the plan report states it
 * (`anira_engine_edge`, `anira::EngineEdge`): where the bytes go (`edgeClass`, an
 * `anira_edge_class`) and why. The engine's code moves whatever moves, so its rows read
 * `ANIRA_MOVER_ENGINE` for any class but `ANIRA_EDGE_ZERO_COPY`.
 */
export type EngineEdge = {
  edgeClass: number
  reason?: string
}

/**
 * A JavaScript engine's edge statements per direction (`EngineOptions.edge`): `inputs` for
 * every input slot, `outputs` for every output slot; a direction left out keeps the provider
 * rule of that direction (zero-copy on the CPU path). Per direction where the C++
 * `anira::Engine::Loaded::edge(is_input, slot, provider_rule)` is per slot: the web's
 * difference, since the main thread states it at `addEngine`, before the model is known (the
 * engine itself runs in the inference Workers).
 */
export type EngineEdges = {
  inputs?: EngineEdge
  outputs?: EngineEdge
}

/** A JavaScript engine of the pipeline (`addEngine`, `anira_em_pipeline_add_js_engine`). */
export type EngineOptions = {
  /**
   * `ANIRA_ENGINE_FLAG_*`: the engine's promises (`ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL` for an
   * engine that reads no model file of the config). Default none.
   */
  flags?: number
  /** `ANIRA_EM_ENGINE_HOOK_*` beyond process (`ANIRA_EM_ENGINE_HOOK_RESET`). Default none. */
  hooks?: number
  /**
   * How the engine passes its slots to its runtime (`anira::Engine::Loaded::edge`, the
   * descriptor's `edge`), per direction (`EngineEdges`): the engine runs in the inference
   * Workers, so the main thread states it here, once for every input and once for every
   * output, where the plan report is built. An engine that copies the slots into host memory of
   * its own says `ANIRA_EDGE_COPY`; one that reads its inputs in place but copies its outputs
   * says so per direction. Default: the statements of an engine the package ships, by its id
   * (`ONNXRUNTIME_WEB_ENGINE_ID`: `ONNXRUNTIME_WEB_ENGINE_EDGES`, a copy within host memory each
   * way), else none, the provider rule (zero-copy on the CPU path). A given `edge` replaces the
   * default whole: a direction it leaves out is the provider rule's.
   */
  edge?: EngineEdges
}

// anira_engine_edge on wasm32 (anira/abi/engine.h): struct_size, edge_class, reason;
// test/abi/em_pool.c pins it (docs/anira-v3-architecture.md invariant 11).
const ENGINE_EDGE = { size: 12, edgeClass: 4, reason: 8 }

/** The JavaScript processor of the pipeline (`anira_em_pipeline_add_js_processor`). */
export type ProcessorOptions = {
  /**
   * The phases that cross into JavaScript, an OR of `ANIRA_EM_PROCESSOR_HOOK_*` bits, each
   * `1 << ANIRA_PHASE_*` (the index space of `anira::Processor::k_*`, plus the lifecycle phases a
   * C++ processor fills as members: prepare, release, reset, unprepare, init).
   */
  phases: number
  /**
   * The processor's real-time promise per phase (`anira::Processor::realtime_phases`), stated:
   * an OR of `ANIRA_PHASE_BIT(phase)` over the hooks of pre_process, post_process,
   * before_inference, after_inference and reset that allocate nothing, lock nothing and block on
   * nothing. A Hard contract requires the bit of every pre_process, post_process and reset hook,
   * which run on the audio thread, and inline execution (`HardContractOptions.execution`) the bit
   * of a before_inference and an after_inference hook too, which run there under it; under the
   * default, auto, such a hook without its bit keeps the handler on worker. Default: the first
   * three bits (the C++ default promises nothing; the web's differs because its usual processor
   * is a JavaScript hook on the audio thread).
   */
  realtimePhases?: number
}

// The default promise of a JavaScript processor: the three phases a Hard contract runs on the
// audio thread.
const DEFAULT_REALTIME_PHASES =
  ANIRA_PHASE_BIT(anira_phase.ANIRA_PHASE_PRE_PROCESS) |
  ANIRA_PHASE_BIT(anira_phase.ANIRA_PHASE_POST_PROCESS) |
  ANIRA_PHASE_BIT(anira_phase.ANIRA_PHASE_RESET)

/**
 * A pipeline (`anira_pipeline`), the web twin of `anira::Pipeline`, one member per C entry:
 * `addInference` (the inference stage over model configs), `addProcessor` (the custom stage, a
 * JavaScript processor) and `addEngine` (a JavaScript engine the model entries name by id),
 * which the scopes that run them define under the same name (`defineProcessor`,
 * `defineEngine`). Where the web differs: a processor and an engine are named, their code living
 * in each realm that runs them (`add_processor` and `add_engine` take the objects in C++), and
 * the pipeline is destroyed with `destroy()` once the handlers exist (a handler copies it).
 */
export class Pipeline {
  readonly abi: AniraBindings
  private readonly pipeline: number
  private specs: InputSpec[] = []

  private constructor(abi: AniraBindings, pipeline: number) {
    this.abi = abi
    this.pipeline = pipeline
  }

  static create(anira: WithAbi): Pipeline {
    return new Pipeline(anira.abi, anira.abi.anira_pipeline_create())
  }

  /**
   * The inference stage over `models`, one model or several variants, on the default
   * candidates: every engine of the build and every registered engine, on the CPU. Variants
   * are models of one form that differ in what they compute (other weights, another training
   * of one architecture) and in nothing the stream can see: one handler loads and measures
   * them together and runs them in one stream, the plan table spans them in this order
   * (`PlanInfo.variant` is the position here), and `setPlan` switches between them while audio
   * runs. That every variant has the form of the first is checked when the handler is created
   * and when it is prepared (an `AniraError` with `ANIRA_ERROR_CONFIG` naming the variant,
   * the slot and the property). A handler's variants also change after its creation:
   * `InferenceHandler.addVariant` and `removeVariant`, on a prepared handler while its stream
   * plays.
   */
  addInference(models: ModelConfig | ModelConfig[]): this {
    const list = Array.isArray(models) ? models : [models]
    const m = this.abi.module
    const variants = m._malloc(list.length * 4)
    if (variants === 0) throw new RangeError('anira: out of memory for the variants')
    try {
      list.forEach((model, i) => (heap(m).HEAPU32[(variants >>> 2) + i] = model.native()))
      this.abi.anira_pipeline_add_inference(this.pipeline, variants, list.length, 0, 0)
    } finally {
      m._free(variants)
    }
    this.specs = list.length > 0 ? list[0].inputSpecs() : []
    return this
  }

  /**
   * @internal The input specs of the inference stage (the first variant's, which every variant
   * has): what a handler's Static inputs take.
   */
  inputSpecs(): InputSpec[] {
    return this.specs
  }

  /** A JavaScript engine under its reverse-URI `id`, which the model entries name. */
  addEngine(id: string, options: EngineOptions = {}): this {
    const m = this.abi.module
    const sp = m.stackSave()
    try {
      const stated = options.edge ?? BUNDLED_ENGINE_EDGES[id]
      // One anira_engine_edge record on the stack per stated direction, NULL for none.
      const record = (edge: EngineEdge | undefined): number => {
        if (edge === undefined) return 0
        const reason = edge.reason === undefined ? 0 : m.stringToUTF8OnStack(edge.reason)
        const at = m.stackAlloc(ENGINE_EDGE.size)
        const u32 = heap(m).HEAPU32
        u32[at >>> 2] = ENGINE_EDGE.size
        u32[(at + ENGINE_EDGE.edgeClass) >>> 2] = edge.edgeClass
        u32[(at + ENGINE_EDGE.reason) >>> 2] = reason
        return at
      }
      const inputs = record(stated?.inputs)
      const outputs = record(stated?.outputs)
      this.abi.anira_em_pipeline_add_js_engine(
        this.pipeline,
        id,
        keyOf(id),
        options.hooks ?? 0,
        options.flags ?? 0,
        inputs,
        outputs
      )
    } finally {
      m.stackRestore(sp)
    }
    return this
  }

  /** The pipeline's one JavaScript processor, under `name`. */
  addProcessor(name: string, options: ProcessorOptions): this {
    this.abi.anira_em_pipeline_add_js_processor(
      this.pipeline,
      keyOf(name),
      options.phases,
      options.realtimePhases ?? DEFAULT_REALTIME_PHASES
    )
    return this
  }

  /** The `anira_pipeline*` the raw entries take. */
  native(): number {
    return this.pipeline
  }

  destroy(): void {
    this.abi.anira_pipeline_destroy(this.pipeline)
  }
}
