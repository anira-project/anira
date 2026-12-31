project(anira-tests VERSION ${PROJECT_VERSION})


# Sets the cpp language minimum
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)


# The root of the model tree at run time (extras/CMakeLists.txt); every model path the tests
# spell is relative to it, and extras/models/model_files.h names the configuration files.
add_compile_definitions(ANIRA_EXTRAS_MODELS_DIR="${ANIRA_EXTRAS_MODELS_DIR}")


# Windows: anira's DLL (anira-<ABI major>.dll) and the runtime DLLs are searched next to the executable. Every test
# binary of this directory is built into the same directory, so one target copies them there
# once and each binary depends on it; a PRE_BUILD copy per binary had parallel links race on
# the same file ("Permission denied"). Only when there are DLLs (a fully static build has none).
if (MSVC AND ANIRA_SHARED_LIBS_WIN)
    get_property(_anira_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    if (_anira_multi_config)
        set(_anira_test_bin_dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
    else ()
        set(_anira_test_bin_dir "${CMAKE_CURRENT_BINARY_DIR}")
    endif ()
    add_custom_target(anira_test_runtime_dlls
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_anira_test_bin_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ANIRA_SHARED_LIBS_WIN}
                "${_anira_test_bin_dir}"
        COMMENT "Copying the runtime DLLs next to the test binaries"
        VERBATIM)
    # The list names files the build makes, not only prebuilt ones: anira's DLL and
    # gtest's DLLs as $<TARGET_FILE:...>. The copy waits for every target that
    # builds one (the per-binary copy ran after its binary's own link dependencies).
    if (BUILD_SHARED_LIBS)
        add_dependencies(anira_test_runtime_dlls anira)
    endif ()
    foreach (_anira_dll IN LISTS ANIRA_SHARED_LIBS_WIN)
        if (_anira_dll MATCHES "^\\$<TARGET_FILE:(.+)>$")
            set(_anira_dll_target "${CMAKE_MATCH_1}")
            get_target_property(_anira_aliased "${_anira_dll_target}" ALIASED_TARGET)
            if (_anira_aliased)
                set(_anira_dll_target "${_anira_aliased}")
            endif ()
            get_target_property(_anira_imported "${_anira_dll_target}" IMPORTED)
            if (NOT _anira_imported)
                add_dependencies(anira_test_runtime_dlls "${_anira_dll_target}")
            endif ()
        endif ()
    endforeach ()
    unset(_anira_dll)
    unset(_anira_dll_target)
    unset(_anira_aliased)
    unset(_anira_imported)
    unset(_anira_multi_config)
    unset(_anira_test_bin_dir)
endif ()

# One test binary per component, mirroring the source tree: test/<dir> covers
# src/<dir> and include/anira/<dir>, and the root files cover the root units. The
# test_* naming is load-bearing: it is what the shared ci-actions mobile runners
# auto-discover.
#
# anira_add_test_binary(<target> [WHITE_BOX] <sources>...). A black-box binary links
# anira::anira and sees what a consumer sees: the public headers and the library's exports. A
# WHITE_BOX binary reads anira's private classes, so it links the library's objects
# (anira_objects, CMakeLists.txt) instead, with the private headers under src/ on its include
# path and ANIRA_STATIC defined (the C entries are linked in, never imported).
function(anira_add_test_binary TARGET)
    cmake_parse_arguments(PARSE_ARGV 1 arg "WHITE_BOX" "" "")
    # support/CoreReclaim.cpp releases the context core after the binary's last test,
    # so the immortal-by-design core is not reported as a leak under LeakSanitizer.
    add_executable(${TARGET} ${arg_UNPARSED_ARGUMENTS} "${CMAKE_CURRENT_SOURCE_DIR}/support/CoreReclaim.cpp")
    if(arg_WHITE_BOX)
        target_link_libraries(${TARGET} anira_objects gtest_main)
        target_compile_definitions(${TARGET} PRIVATE ANIRA_STATIC)
        target_include_directories(${TARGET} PRIVATE "${anira_SOURCE_DIR}/src")
    else()
        target_link_libraries(${TARGET} anira::anira gtest_main)
    endif()

    if(TANH_OPERATING_SYSTEM MATCHES "^(Android|iOS)$")
        # On mobile the test binary runs on a device/emulator/simulator, reached over a
        # single adb/simctl invocation. Per-test registration is wrong here: gtest_discover_tests
        # would have to run the cross-built binary on the host just to enumerate the cases
        # (impossible), and even if it could, each case would re-spawn the target. Register
        # one CTest entry per binary that runs it in a single on-device launch.
        add_test(NAME ${TARGET} COMMAND ${TARGET})
    else()
        # One CTest entry per gtest, so ctest runs them all in parallel. Every test
        # carries its binary name as a label for component selection
        # (ctest -L test_scheduler). Every leg runs the full suite.
        #
        # PRE_TEST: ctest enumerates the binaries one after another when it starts,
        # instead of one post-build step per target that Ninja runs in parallel. CMake
        # 4.4.0's post-build discovery writes every target's --gtest_list_tests JSON to
        # the same file (the per-target hash is taken from an empty name; CMake issue
        # 27972, fixed in 4.4.1), so with the four binaries linking within the same
        # second a neighbour's fopen truncated a list between its writer's exit and
        # CMake's read, and the build failed with "Syntax error: value, object or array
        # expected" (Homebrew CMake 4.4.0 on the macOS runners; test_utils,
        # test_engines and test_scheduler each hit it). Serial discovery has no such
        # window on any CMake version.
        gtest_discover_tests(${TARGET}
            DISCOVERY_MODE PRE_TEST
            DISCOVERY_TIMEOUT 90
            PROPERTIES LABELS ${TARGET})
    endif()

    if (TARGET anira_test_runtime_dlls)
        add_dependencies(${TARGET} anira_test_runtime_dlls)
    endif ()
endfunction()

# The partition of the test suite for the 3.x cut-over (decision 22 of the M2 plan): every TU
# targets one API and moves once.
#   (a) through anira/compat/v2.hpp, the 2.x source-compatible face over the C ABI:
#       test_InferenceHandlerApi, test_OneSidedStreaming (PR 8).
#   (b) rewritten on anira/anira.hpp: test_InferenceHandler (PR 10, with the extras as Processors).
#   (c) white-box over the private headers (WHITE_BOX: the library's objects, the src include
#       directory): test_scheduler, test_engines, test_utils, plus
#       test_OneSidedStreamingInternals (the struct-pool cases of test_OneSidedStreaming on the
#       2.x session, PR 8), and test_abi, whose suites read the C handler's internals
#       (handler_support.h) beside its C entries (PR 12).
#   (d) retired with their subject: test_Bridge (PR 10, with the bridge; what the C prepare
#       owns is in test_Prepare), test_HighPriorityThread (PR 12); with the 2.x configuration
#       types of the core (PR 10b): test_JsonConfigLoader and its Errors suite, test_CoreConfig,
#       test_InferenceConfig, test_PrePostProcessor, test_Buffer, test_HelperFunctions, and the
#       2.x configuration comparison of test_Translate, which is test_Validate now (what the
#       validator derives, which the session reads).
#   (e) test_EngineLinkage: the configure-time linkage rule at run time, over the C entry
#       anira_enabled_engines and the ANIRA_STATIC a static anira gives its consumers (PR 12;
#       the USE_* switches no longer reach a consumer).
# No suite drives a 2.x session any more (PR 10b): the 2.x handler and the 2.x objects of the
# white-box suites left the tests, the arms of test_abi check the 3.x side against closed
# forms, and the session runs on the 3.x configuration.

anira_add_test_binary(test_utils WHITE_BOX
	utils/test_Backoff.cpp
	utils/test_HighResolutionTimer.cpp
	utils/test_ContentHash.cpp
	utils/test_RingBuffer.cpp
	utils/test_Semaphore.cpp
	utils/test_Logger.cpp
)
# The native semaphore (src/utils/NativeSemaphore.h) exists where it backs anira::Semaphore.
if(TANH_OPERATING_SYSTEM MATCHES "^(Linux|Android|macOS|iOS|Windows)$")
    target_sources(test_utils PRIVATE utils/test_NativeSemaphore.cpp)
endif()
# test_Logger reads its C handlers white-box through test/abi/handler_support.h, which includes
# the private headers.

anira_add_test_binary(test_scheduler WHITE_BOX
	scheduler/test_ChunkDeadline.cpp
	scheduler/test_PlanSwitch.cpp
	scheduler/test_PlanSlot.cpp
	scheduler/test_ConcurrentLifecycle.cpp
	scheduler/test_ContextConfigMismatch.cpp
	scheduler/test_CopyPathOracle.cpp
	scheduler/test_CompletionWord.cpp
	scheduler/test_CoreLifecycle.cpp
	scheduler/test_CreateSessionFailure.cpp
	scheduler/test_FallbackPaths.cpp
	scheduler/test_InferenceManager.cpp
	scheduler/test_RunListSessions.cpp
	scheduler/test_InferenceThread.cpp
	scheduler/test_Actor.cpp
	scheduler/test_HardShares.cpp
	scheduler/test_JobStream.cpp
	scheduler/test_JobTable.cpp
	scheduler/test_Reserve.cpp
	scheduler/test_RunList.cpp
	scheduler/test_RunLists.cpp
	scheduler/test_LatencyCalculator.cpp
	scheduler/test_OneSidedStreamingInternals.cpp
	scheduler/test_Overload.cpp
	scheduler/test_ProcessorPooling.cpp
	scheduler/test_SessionElement.cpp
	scheduler/test_StatefulOrdering.cpp
	scheduler/test_TensorStems.cpp
	scheduler/test_TensorRun.cpp
	scheduler/test_TimeEstimate.cpp
	scheduler/test_UnitProtocol.cpp
	scheduler/test_Wait.cpp
	scheduler/test_Warmup.cpp
)
# The C handler's body (src/capi/handler.h: the session a handler prepared, its ports) and the
# engine room (src/engines/Adapter.h) the suites read white-box.

# The backoff probe (scheduler/backoff_probe.cpp): what a schedule of src/utils/Backoff.h gives
# and costs on the machine it runs on, as a CSV. A measurement, not a test, so no ctest entry:
# contributing/testing.rst says how to run it, and the dispatch of build_benchmark.yml runs it on
# the CI's images. White-box like test_scheduler (the library's objects, the private headers).
# Desktop only: the mobile and WebAssembly runners start the test binaries alone.
if(NOT TANH_OPERATING_SYSTEM MATCHES "^(Android|iOS|Emscripten)$")
    add_executable(anira_backoff_probe scheduler/backoff_probe.cpp)
    target_link_libraries(anira_backoff_probe anira_objects)
    target_compile_definitions(anira_backoff_probe PRIVATE ANIRA_STATIC)
    target_include_directories(anira_backoff_probe PRIVATE "${anira_SOURCE_DIR}/src")
    if (TARGET anira_test_runtime_dlls)
        add_dependencies(anira_backoff_probe anira_test_runtime_dlls)
    endif ()
    # The real-time harness (scheduler/realtime_harness.cpp): how many blocks a host paced at its
    # device period misses, and how long its calls take, through the public API alone (it builds
    # against 3.0.0-alpha.5 too, for #338's comparison). A measurement as the probe is, no ctest
    # entry: contributing/testing.rst says how to run it.
    add_executable(anira_realtime_harness scheduler/realtime_harness.cpp)
    target_link_libraries(anira_realtime_harness anira::anira)
    if (TARGET anira_test_runtime_dlls)
        add_dependencies(anira_realtime_harness anira_test_runtime_dlls)
    endif ()
endif()

anira_add_test_binary(test_platform WHITE_BOX
	platform/test_MemoryOrder.cpp
	platform/test_MemoryProbe.cpp
)
# The unified-memory probe (src/platform/memory_probe.h) on the machine the suite runs on, and
# whether that machine keeps the C++ memory model for the binary's code (test_MemoryOrder.cpp).

anira_add_test_binary(test_engines WHITE_BOX
	engines/test_Adapter.cpp
	engines/test_ExecuTorchModelFunction.cpp
	engines/test_AdapterExecuTorch.cpp
	engines/test_AdapterLibTorch.cpp
	engines/test_DescriptorAdapter.cpp
)
# The engine room (src/engines/Adapter.h and the adapters) for test_Adapter.
# test_AdapterLibTorch looks OpenBLAS up with dlsym; glibc before 2.34 keeps it in libdl
# (the plain signature, as anira_add_test_binary links the target).
if(TANH_BINARY_FORMAT STREQUAL "ELF")
	target_link_libraries(test_engines ${CMAKE_DL_LIBS})
endif()

anira_add_test_binary(test_handler
	contracts/test_EngineLinkage.cpp
	test_InferenceHandler.cpp
	test_InferenceHandlerApi.cpp
	test_OneSidedStreaming.cpp
)
# test_InferenceHandler reads its reference WAV files with tanh-lib's WavReader: the binary links
# anira's own copy of tanh-lib's core, anira_tanh_core (thl::anira; this build tree only), being
# one of anira's own tests. A host links its own tanh-lib.
target_link_libraries(test_handler anira_tanh_core)

# The C ABI (include/anira/abi/, src/capi/): version negotiation, status text, the
# exception firewall and the log entries. test/abi/ also holds the ABI gates.
anira_add_test_binary(test_abi WHITE_BOX
	abi/test_Version.cpp
	abi/test_Error.cpp
	abi/test_Firewall.cpp
	abi/test_Log.cpp
	abi/test_Handles.cpp
	abi/test_ReadBack.cpp
	abi/test_ExtRegistry.cpp
	abi/test_Json.cpp
	abi/test_JsonUpgrade.cpp
	abi/test_anira_hpp.cpp
	abi/test_Validate.cpp
	abi/test_ExtrasFixtures.cpp
	abi/test_Extras.cpp
	abi/test_Context.cpp
	abi/test_Thread.cpp
	abi/test_Handler.cpp
	abi/test_HandlerControl.cpp
	abi/test_HandlerCopyOracle.cpp
	abi/test_HandlerStatic.cpp
	abi/test_HandlerTensor.cpp
	abi/test_HandlerWait.cpp
	abi/test_DriverRatio.cpp
	abi/test_Execution.cpp
	abi/test_Scheduling.cpp
	abi/test_Hybrid.cpp
	abi/test_DriverWait.cpp
	abi/test_InstanceDispatch.cpp
	abi/test_PlanTable.cpp
	abi/test_Prepare.cpp
	abi/test_RtError.cpp
	abi/test_Processor.cpp
	abi/test_Engine.cpp
	abi/test_CallWindows.cpp
	abi/test_Estimate.cpp
	abi/test_EngineRealtime.cpp
	abi/test_MemoryKind.cpp
	abi/test_State.cpp
	abi/test_Variants.cpp
	abi/test_VariantSet.cpp
	abi/test_Dtypes.cpp
	abi/test_Tensor.cpp
	abi/test_Compat.cpp
	abi/test_Jobs.cpp
	abi/test_JobDeadlines.cpp
	abi/test_JobAdmission.cpp
	abi/test_JobAccounting.cpp
	abi/test_JobWindows.cpp
	abi/test_OfflineOracle.cpp
	abi/test_JobSelection.cpp
	abi/test_JobVariantChange.cpp
	abi/test_anira_hpp_jobs.cpp
)
# capi_internal.h (the firewall probe), the generated tables under src/capi/ and the C handler's
# body (handler_support.h).
add_subdirectory(abi)

# What a call allocates and what an allocation that fails does to it: a control entry's
# (anira_handler_add_variant, anira_handler_remove_variant), a Hard entry's (none) and the run
# list's add and removal (scheduler/test_RunListAllocation.cpp), the Hard reserve's re-prepare and
# a host thread's destroy that warns (abi/test_ReserveAllocation.cpp), and a log record's dispatch
# to the sinks (utils/test_LogSinkAllocation.cpp). An
# executable of its own: support/allocation_probe.cpp replaces
# the global operator new and operator delete, to count the requests of a call and to make the
# n-th one fail, which no other test should run under.
# White-box, so the library's objects are part of the executable and their allocations go
# through the replaced operators whatever the linkage of libanira (a shared libanira's would
# only on ELF, through interposition, and never across a DLL boundary). Built where that was
# run or its standard library was:
#   - Linux and macOS (libstdc++, and libc++ on Linux);
#   - not on Windows: MSVC's containers allocate in constructors, a debug build's (a container
#     proxy) inside noexcept ones, where a request that fails terminates before the library
#     under test is asked anything; the suite was not run there;
#   - not on Android, iOS and Emscripten, whose runners start the binaries they are told by
#     name (.github/workflows/build_test_mobile.yml) and were not run either;
#   - not under ThreadSanitizer or LeakSanitizer, whose static runtimes define these operators
#     themselves and do not link with a second definition. AddressSanitizer (which finds the
#     leaks too), UBSan and RealtimeSanitizer builds have it.
if(TANH_OPERATING_SYSTEM MATCHES "^(Linux|macOS)$" AND NOT ANIRA_WITH_TSAN AND NOT ANIRA_WITH_LSAN)
    anira_add_test_binary(test_allocation WHITE_BOX
        abi/test_VariantSetAllocation.cpp
        abi/test_HardEntryAllocation.cpp
        abi/test_ReserveAllocation.cpp
        scheduler/test_RunListAllocation.cpp
        utils/test_LogSinkAllocation.cpp
        support/allocation_probe.cpp
    )
endif()

# What the driver thread reads of the clock (abi/test_DriverClock.cpp, #267): an executable of
# its own, because support/clock_probe.cpp defines clock_gettime and gettimeofday, which count
# every call per thread and forward to the C library's. ELF symbol interposition binds the whole
# process's calls to them, the C++ runtime's included; ENABLE_EXPORTS puts them into the dynamic
# symbol table, so that a shared library's call binds to them too, and dlsym(RTLD_NEXT) finds the
# C library's. White-box like test_abi (the run of abi/realtime_run.h reads the C handler's body
# through handler_support.h). Built:
#   - on Linux alone: the interposition is ELF's and glibc's; elsewhere the inline path's proof is
#     a stream chunk's timing flag (abi/test_Execution.cpp);
#   - not under AddressSanitizer or ThreadSanitizer, whose runtimes define clock_gettime
#     themselves (ThreadSanitizer's gettimeofday too; LLVM 20's), nor under LeakSanitizer, which
#     was not tried. RealtimeSanitizer's runtime defines neither, and its leg runs the suite.
if(TANH_OPERATING_SYSTEM STREQUAL "Linux" AND NOT ANIRA_WITH_ASAN AND NOT ANIRA_WITH_TSAN
   AND NOT ANIRA_WITH_LSAN)
    anira_add_test_binary(test_clock WHITE_BOX
        abi/test_DriverClock.cpp
        support/clock_probe.cpp
    )
    set_target_properties(test_clock PROPERTIES ENABLE_EXPORTS ON)
    target_link_libraries(test_clock ${CMAKE_DL_LIBS})
endif()

# What each built-in engine's runtime does with a Time extent that changes per call and with an
# output whose extent the model decides (engines/extent_probe.h, #322), and what anira's adapter
# over it adds where the adapter sets ANIRA_ENGINE_FLAG_DYNAMIC_TIME (#323): an executable of its own,
# because support/malloc_probe.cpp defines the C library's allocation entries (malloc and its
# siblings), which count every request of the process while a probe counts and forward to glibc's
# own allocator; ELF symbol interposition binds every runtime's shared library to them
# (ENABLE_EXPORTS puts them into the dynamic symbol table). The probes ask the runtimes themselves
# through their own APIs, so the binary links every engine's anira::<engine> target for its headers,
# as a consumer whose own code calls an engine does (anira_link_backends' list), beside the
# library's objects (WHITE_BOX: the same closure of engine libraries as test_engines). Built:
#   - on Linux alone: the interposition is ELF's and the forwarding glibc's (__libc_malloc);
#   - not under AddressSanitizer, ThreadSanitizer, LeakSanitizer or RealtimeSanitizer, whose
#     runtimes define the allocation entries themselves (and their trees carry no engine or not
#     all of them).
if(TANH_OPERATING_SYSTEM STREQUAL "Linux" AND NOT ANIRA_WITH_ASAN AND NOT ANIRA_WITH_TSAN
   AND NOT ANIRA_WITH_LSAN AND NOT ANIRA_WITH_RTSAN)
    anira_add_test_binary(test_engine_extents WHITE_BOX
        engines/test_ExtentsOnnxRuntime.cpp
        engines/test_ExtentsLibTorch.cpp
        engines/test_ExtentsLiteRt.cpp
        engines/test_ExtentsTFLite.cpp
        engines/test_ExtentsExecuTorch.cpp
        support/malloc_probe.cpp
        support/test_MallocProbe.cpp
    )
    set_target_properties(test_engine_extents PROPERTIES ENABLE_EXPORTS ON)
    # anira_link_backends' engines, in the plain signature anira_add_test_binary links with.
    foreach(_anira_engine onnxruntime tflite litert executorch libtorch)
        string(TOUPPER "${_anira_engine}" _anira_engine_upper)
        if(ANIRA_WITH_${_anira_engine_upper})
            target_link_libraries(test_engine_extents anira::${_anira_engine})
        endif()
    endforeach()
    unset(_anira_engine)
    unset(_anira_engine_upper)
endif()

# Host-shaped library-unload test: a plugin-like module embedding anira is dlopen'ed,
# driven and dlclose'd by an executable that does not link anira. It proves that no
# anira thread survives the unload (and that the library really gets unmapped). Not
# on mobile (no dlopen story on device) and not under RTSan (the module inherits
# -fsanitize=realtime but an executable without the runtime cannot load it).
# Not under ASan/TSan/LSan either: the suite's premise is that the library's memory goes
# away underneath code that may still touch it — LeakedThreadCrashesOnUnload leaks a
# thread on purpose, dlcloses the module and asserts the leaked thread dies on the freed
# queue. A sanitizer diagnoses exactly that and fails the run. The unload contract is
# covered on the uninstrumented build_test legs.
if(NOT TANH_OPERATING_SYSTEM MATCHES "^(Android|iOS|Emscripten)$"
   AND NOT ANIRA_WITH_RTSAN AND NOT ANIRA_WITH_ASAN AND NOT ANIRA_WITH_TSAN AND NOT ANIRA_WITH_LSAN)
    add_subdirectory(contracts/unload)
endif()

# Installed-package smoke test: install anira to a throwaway prefix and build +
# run the downstream find_package(anira) consumers of test/install against it —
# anira alone, and an engine-calling consumer that links anira::onnxruntime (plus
# the negative check that the engine header is unreachable without it). Only
# meaningful when install targets exist, so gate on ANIRA_WITH_INSTALL (needs both
# that and ANIRA_WITH_TESTS). This is the only coverage for the install/export path.
if(ANIRA_WITH_INSTALL)
    add_test(NAME InstallConsumer
        COMMAND ${CMAKE_COMMAND}
            -DANIRA_BUILD_DIR=${CMAKE_BINARY_DIR}
            -DCONSUMER_SRC=${CMAKE_CURRENT_SOURCE_DIR}/contracts/install
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/install-test
            -DGENERATOR=${CMAKE_GENERATOR}
            -DBUILD_TYPE=$<CONFIG>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/contracts/install/run-install-test.cmake)
    # RESOURCE_LOCK: installs from the build tree — see anira_header_isolation.
    set_tests_properties(InstallConsumer PROPERTIES TIMEOUT 600 RESOURCE_LOCK anira_build_tree)
endif()
