# engine/src/glimmer/CMakeLists.txt - Unified Muse-Glimmer 1.5 GGUF + DFlash-2 engine (strata-glimmer)
if(STRATA_ENABLE_HIP)
  set(_glimmer_sources hip/glimmer_hip.cu)
  set_source_files_properties(hip/glimmer_hip.cu PROPERTIES LANGUAGE HIP)
else()
  set(_glimmer_sources glimmer_engine.cu nc_kquant_kernels.cu)
endif()

add_executable(strata-glimmer glimmer_main.cpp glimmer_vision.cpp ${_glimmer_sources})
strata_utf8_manifest(strata-glimmer)
target_include_directories(strata-glimmer PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/include
)
target_compile_options(strata-glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ON)
if(STRATA_GLIMMER_AVX2)
  if(MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
target_link_libraries(strata-glimmer PRIVATE strata_quant strata_artifact Threads::Threads)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata-glimmer PRIVATE strata_hip_runtime)
  target_compile_definitions(strata-glimmer PRIVATE STRATA_GLIMMER_HIP)
  option(STRATA_MUSE_CPU_FFN "Enable AVX2/OpenMP Muse decode on Linux x86-64" OFF)
  if(STRATA_MUSE_CPU_FFN)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    add_library(glimmer_cpu_ffn STATIC hip/muse_cpu.cpp)
    target_compile_options(glimmer_cpu_ffn PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(strata-glimmer PRIVATE glimmer_cpu_ffn)
    target_compile_definitions(strata-glimmer PRIVATE STRATA_MUSE_CPU_FFN)
  endif()
else()
  target_link_libraries(strata-glimmer PRIVATE strata_kernels CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt)
endif()
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS)
  add_executable(glimmer_unit_tests
    tests/glimmer_unit_tests.cu
    glimmer_vision.cpp
    nc_kquant_kernels.cu
  )
  strata_utf8_manifest(glimmer_unit_tests)
  target_include_directories(glimmer_unit_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(glimmer_unit_tests PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(glimmer_unit_tests PRIVATE
    strata_kernels
    strata_quant
    strata_artifact
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
  if(MSVC)
    target_link_options(glimmer_unit_tests PRIVATE /STACK:33554432)
  endif()
  set_target_properties(glimmer_unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME glimmer_unit_tests COMMAND glimmer_unit_tests)
  set_tests_properties(glimmer_unit_tests PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(STRATA_ENABLE_HIP AND STRATA_BUILD_TESTS)
  set(_glimmer_tests sampling prefix tier protocol)
  if(STRATA_MUSE_CPU_FFN)
    list(APPEND _glimmer_tests cpu_ffn)
  endif()
  foreach(test IN LISTS _glimmer_tests)
    add_executable(glimmer_${test}_test ../../tests/muse_${test}.cpp)
    target_include_directories(glimmer_${test}_test PRIVATE ../../include)
    target_compile_options(glimmer_${test}_test PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)
    add_test(NAME glimmer_${test} COMMAND glimmer_${test}_test)
  endforeach()
  set_tests_properties(glimmer_protocol PROPERTIES
    PASS_REGULAR_EXPRESSION "DONE 16 32 125[.]0 500[.]0 length 7 11 19")
  if(STRATA_MUSE_CPU_FFN)
    target_compile_options(glimmer_cpu_ffn_test PRIVATE -mavx2 -mfma -mf16c)
    target_link_libraries(glimmer_cpu_ffn_test PRIVATE OpenMP::OpenMP_CXX)
    set_tests_properties(glimmer_cpu_ffn PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  endif()
endif()
