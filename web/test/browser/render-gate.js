// A worklet module of growth.html: a plain AudioWorkletProcessor, no anira, that passes its input
// through and at one quantum holds the render thread until the page lets it go. Put ahead of an
// anira node, it stops an offline render between two quanta, outside every anira callback, so
// that the page can change the node while the render stands still: what
// OfflineAudioContext.suspend does in Chromium, which Firefox does not have. Its
// processorOptions.words is an Int32Array over a SharedArrayBuffer: [0] the quantum to hold the
// render at, [1] 1 while it holds it, [2] the page's release (1).

// A page that never releases the render fails it instead of hanging it.
const HOLD_TIMEOUT_MS = 30000

registerProcessor(
  'anira-test-render-gate',
  class extends AudioWorkletProcessor {
    constructor(options) {
      super()
      this.words = options.processorOptions.words
      this.quantum = 0
    }

    process(inputs, outputs) {
      const words = this.words
      if (this.quantum === Atomics.load(words, 0)) {
        Atomics.store(words, 1, 1)
        const deadline = Date.now() + HOLD_TIMEOUT_MS
        while (Atomics.load(words, 2) === 0 && Date.now() < deadline) {
          // the render stands still
        }
        Atomics.store(words, 1, 0)
      }
      this.quantum += 1
      const [input] = inputs
      const [output] = outputs
      for (let channel = 0; channel < output.length; channel++) {
        if (input[channel]) output[channel].set(input[channel])
      }
      return true
    }
  }
)
