// A worker module of boot-failure.html: the ONNX Runtime Web engine with a model of its own,
// fetched in its init from a URL whose first response the test server cuts short (run.mjs,
// /__truncate-once/: a Content-Length of the whole file, half of it, then the connection
// closed). The engine's download tries again, and the second response is whole. The module's own
// query goes on the model's URL, so each context of the page cuts a file of its own short. Once
// the engine's init is done the Worker writes a marker naming the query on its console, after the
// retry's warning (a Worker's messages reach the test in the order it wrote them).
import {
  ONNXRUNTIME_WEB_ENGINE_ID,
  onnxRuntimeWeb,
} from '../../dist/engines/onnxruntime-web.js'
import { defineEngine } from '../../dist/scope.js'

const TRUNCATED_ONNX =
  '/__truncate-once/extras/models/model-pool/example-models/SimpleGainNetwork/models/' +
  'simple_gain_network_mono.onnx'

const query = new URL(import.meta.url).search
const factory = onnxRuntimeWeb({ model: TRUNCATED_ONNX + query })

defineEngine(ONNXRUNTIME_WEB_ENGINE_ID, (env) => {
  const engine = factory(env)
  const init = engine.init.bind(engine)
  engine.init = async () => {
    await init()
    console.info(`anira-test: the engine of ${query} is initialised`)
  }
  return engine
})
