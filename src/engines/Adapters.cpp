#include "Adapters.h"

#include <anira/abi/enums.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "Adapter.h"

namespace anira::engine {

std::shared_ptr<BuiltinEngine> make_builtin_engine(anira_engine engine) {
    switch (engine) {
#ifdef USE_LIBTORCH
        case ANIRA_ENGINE_LIBTORCH: return make_libtorch_engine();
#endif
#ifdef USE_ONNXRUNTIME
        case ANIRA_ENGINE_ONNXRUNTIME: return make_onnxruntime_engine();
#endif
#ifdef USE_TFLITE
        case ANIRA_ENGINE_TFLITE: return make_tflite_engine();
#endif
#ifdef USE_LITERT
        case ANIRA_ENGINE_LITERT: return make_litert_engine();
#endif
#ifdef USE_EXECUTORCH
        case ANIRA_ENGINE_EXECUTORCH: return make_executorch_engine();
#endif
        default: return nullptr;
    }
}

std::shared_ptr<Loaded> make_builtin_loaded(const std::shared_ptr<BuiltinEngine>& engine) {
    if (engine == nullptr) { return nullptr; }
    switch (engine->kind()) {
#ifdef USE_LIBTORCH
        case ANIRA_ENGINE_LIBTORCH: return make_libtorch_loaded(engine);
#endif
#ifdef USE_ONNXRUNTIME
        case ANIRA_ENGINE_ONNXRUNTIME: return make_onnxruntime_loaded(engine);
#endif
#ifdef USE_TFLITE
        case ANIRA_ENGINE_TFLITE: return make_tflite_loaded(engine);
#endif
#ifdef USE_LITERT
        case ANIRA_ENGINE_LITERT: return make_litert_loaded(engine);
#endif
#ifdef USE_EXECUTORCH
        case ANIRA_ENGINE_EXECUTORCH: return make_executorch_loaded(engine);
#endif
        default: return nullptr;  // an object of an engine this build does not carry
    }
}

std::vector<ProviderInfo> builtin_providers(anira_engine engine) {
    const std::shared_ptr<BuiltinEngine> object = make_builtin_engine(engine);
    if (object == nullptr) { return {}; }  // not in this build: no provider at all
    return object->providers();
}

uint32_t builtin_flags(anira_engine engine, anira_provider provider) noexcept {
    // An adapter that earns a flag gets it here, for its engine and provider. None promises
    // real-time safety (issues #273 to #277 say what each would have to change). Every built-in
    // engine runs a call at its own Time extent (ANIRA_ENGINE_FLAG_DYNAMIC_TIME) on the CPU path
    // of a native build, the path the probes of test_engine_extents ran (#322): ONNX Runtime,
    // LibTorch and ExecuTorch without allocating more for a new length, TensorFlow Lite and LiteRT
    // re-planning at every change of length (so never with the real-time promise beside it, D33).
    // Their other providers, and the WebAssembly build, earn it when a probe runs them there.
#if defined(__EMSCRIPTEN__)
    static_cast<void>(engine);
    static_cast<void>(provider);
    return 0;
#else
    if (provider != ANIRA_PROVIDER_CPU) { return 0; }
    switch (engine) {
        case ANIRA_ENGINE_ONNXRUNTIME:
        case ANIRA_ENGINE_LIBTORCH:
        case ANIRA_ENGINE_TFLITE:
        case ANIRA_ENGINE_LITERT:
        case ANIRA_ENGINE_EXECUTORCH: return ANIRA_ENGINE_FLAG_DYNAMIC_TIME;
        default: return 0;
    }
#endif
}

}  // namespace anira::engine
