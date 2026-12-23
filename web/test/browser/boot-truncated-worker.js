// A worker module of boot-failure.html: the ONNX Runtime Web engine with a model of its own,
// fetched in its init from a URL whose first response the test server cuts short (run.mjs,
// /__truncate-once/: a Content-Length of the whole file, half of it, then the connection
// closed). The engine's download tries again, and the second response is whole. The module's own
// query goes on the model's URL, so each context of the page cuts a file of its own short.
import {
  ONNXRUNTIME_WEB_ENGINE_ID,
  onnxRuntimeWeb,
} from '../../dist/engines/onnxruntime-web.js'
import { defineEngine } from '../../dist/scope.js'

const TRUNCATED_ONNX =
  '/__truncate-once/extras/models/model-pool/example-models/SimpleGainNetwork/models/' +
  'simple_gain_network_mono.onnx'

defineEngine(
  ONNXRUNTIME_WEB_ENGINE_ID,
  onnxRuntimeWeb({ model: TRUNCATED_ONNX + new URL(import.meta.url).search })
)
