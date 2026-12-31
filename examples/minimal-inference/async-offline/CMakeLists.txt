cmake_minimum_required(VERSION 3.16)
project(minimal-async-offline C CXX)

set(CMAKE_CXX_STANDARD 20)

add_executable(minimal-async-offline
  minimal-async-offline.cpp
)

# This example runs the anira runtime alone: anira loads RAVE funk drum through its own LibTorch
# engine, so the example links anira and no engine target (the model is LibTorch-only, so the
# example is built where LibTorch is).
target_link_libraries(minimal-async-offline
  anira::anira
)

if (MSVC)
    foreach(DLL ${ANIRA_SHARED_LIBS_WIN})
        add_custom_command(TARGET minimal-async-offline
                PRE_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${DLL}
                $<TARGET_FILE_DIR:minimal-async-offline>)
    endforeach()
endif (MSVC)
