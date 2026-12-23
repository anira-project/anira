// The light entry for the code of an inference Worker's module and an audio worklet's module
// (`@anira-project/anira/scope`): the registry its processors and engines are defined on, the
// console sink its log writes to by default (to keep, or to replace through
// `scopeRegistry().logSink`), the typed C ABI, the enums and the record layouts, and nothing that
// loads the module or touches a window. The main entry re-exports all of it.
export * from './registry'
export { consoleLogSink } from './log'
export type { TypedArray } from './dtype'
export { AniraBindings, type AbiModule, heap } from './abi/bindings'
export * from './abi/enums'
export * as layout from './abi/layout'
export { AniraError } from './AniraError'
export { ONNXRUNTIME_WEB_ENGINE_ID, ONNXRUNTIME_WEB_ENGINE_EDGES } from './engines/ids'
