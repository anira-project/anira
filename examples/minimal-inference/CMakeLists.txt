if(ANIRA_WITH_LIBTORCH)
    add_subdirectory(libtorch)
endif()
if(ANIRA_WITH_TFLITE)
    add_subdirectory(tensorflow-lite)
endif()
if(ANIRA_WITH_LITERT)
    add_subdirectory(litert)
endif()
if(ANIRA_WITH_EXECUTORCH)
    add_subdirectory(executorch)
endif()
if(ANIRA_WITH_ONNXRUNTIME)
    add_subdirectory(onnxruntime)
endif()
# The anira runtime with an engine of the example's own: per-call windows under a Hard contract,
# inline, with no added latency. Every build has it.
add_subdirectory(per-call-windows)
# The anira runtime under an Async contract, each over a bundled model of one engine: a whole
# buffer through RAVE funk drum as one job (LibTorch), and one image through TinyImageNetwork as
# one job, bound in place (ONNX Runtime).
if(ANIRA_WITH_LIBTORCH)
    add_subdirectory(async-offline)
endif()
if(ANIRA_WITH_ONNXRUNTIME)
    add_subdirectory(async-image)
endif()
