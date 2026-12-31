cmake_minimum_required(VERSION 3.16)
project(async-stream C CXX)

set(CMAKE_CXX_STANDARD 20)

add_executable(async-stream
  async-stream.cpp
)

# This example runs the anira runtime alone: its engine is a custom one of its own, so it needs
# no engine target and no model file, and it builds and runs with any set of backends.
target_link_libraries(async-stream
  anira::anira
)

if (MSVC)
    foreach(DLL ${ANIRA_SHARED_LIBS_WIN})
        add_custom_command(TARGET async-stream
                PRE_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${DLL}
                $<TARGET_FILE_DIR:async-stream>)
    endforeach()
endif (MSVC)
