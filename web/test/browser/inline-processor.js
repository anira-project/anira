// The JavaScript processor of inline.html, defined in both scopes that run its beforeInference
// under inline execution: the page's main thread (inline.js imports this module), whose warm-up
// pass inside prepare runs it, and the audio worklet (the node's workletModules), whose render
// callback runs it before each inference of the quantum that completes a hop. It halves the
// model's input in place, so the output shows that it ran before every inference. The tensor
// record it reads into is allocated once per scope, when the registry builds the processor.
import { anira_status, defineProcessor, heap, layout } from '../../dist/scope.js'

defineProcessor('org.anira-test.inline-half', ({ abi, module }) => {
  const tensor = module._malloc(layout.anira_tensor.size)
  return {
    beforeInference(ctx) {
      if (
        module._anira_processor_input_tensor(ctx, 0, tensor) !== anira_status.ANIRA_OK
      ) {
        return anira_status.ANIRA_ERROR_INVALID_ARGUMENT
      }
      const data = abi.anira_tensor_data_f32(tensor) >>> 2
      const count = abi.anira_tensor_num_elements(tensor)
      const f32 = heap(module).HEAPF32
      for (let i = 0; i < count; i++) f32[data + i] *= 0.5
      return anira_status.ANIRA_OK
    },
  }
})
