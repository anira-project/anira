# The root of the model tree at run time (extras/CMakeLists.txt): the examples load the
# configuration files extras/models/model_files.h names, and spell any other path relative to it.
add_compile_definitions(ANIRA_EXTRAS_MODELS_DIR="${ANIRA_EXTRAS_MODELS_DIR}")


if(ANIRA_WITH_BENCHMARK)
    add_subdirectory(benchmark)
endif()

if(ANIRA_WITH_EXAMPLES)
    add_subdirectory(minimal-inference)
    # Continued streams of an Async handler: a file fed in blocks as continued jobs, on an engine
    # of the example's own. Every build has it.
    add_subdirectory(async-stream)
    add_subdirectory(juce-audio-plugin)
    add_subdirectory(clap-audio-plugin)
endif()