cmake_minimum_required(VERSION 3.16)
project(minimal-async-image C CXX)

set(CMAKE_CXX_STANDARD 20)

add_executable(minimal-async-image
  minimal-async-image.cpp
)

# This example runs the anira runtime alone: anira loads TinyImageNetwork through its own ONNX
# Runtime engine, so the example links anira and no engine target (the model is ONNX-only, so the
# example is built where ONNX Runtime is).
target_link_libraries(minimal-async-image
  anira::anira
)

if (MSVC)
    foreach(DLL ${ANIRA_SHARED_LIBS_WIN})
        add_custom_command(TARGET minimal-async-image
                PRE_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${DLL}
                $<TARGET_FILE_DIR:minimal-async-image>)
    endforeach()
endif (MSVC)
