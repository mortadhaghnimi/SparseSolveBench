option(SPARSE_ENABLE_CUDA "Enable CUDA/cuSPARSE backends when the toolkit is available" ON)
option(SPARSE_ENABLE_OPENMP "Enable OpenMP CPU SpMV when the compiler supports it" ON)
option(SPARSE_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(SPARSE_BUILD_TESTS "Build C++ correctness tests" ON)
option(SPARSE_BUILD_BENCHMARK "Build the standalone SpMV benchmark" ON)

set(SPARSE_HAS_CUDA OFF)
set(SPARSE_HAS_OPENMP OFF)

find_package(Git QUIET)
set(SPARSE_GIT_COMMIT "unknown")
set(SPARSE_GIT_DIRTY "unknown")
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse HEAD
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE SPARSE_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  execute_process(
    COMMAND ${GIT_EXECUTABLE} status --porcelain
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    OUTPUT_VARIABLE SPARSE_GIT_STATUS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(SPARSE_GIT_STATUS STREQUAL "")
    set(SPARSE_GIT_DIRTY "clean")
  else()
    set(SPARSE_GIT_DIRTY "dirty")
  endif()
endif()

if(SPARSE_ENABLE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    set(SPARSE_HAS_OPENMP ON)
    message(STATUS "OpenMP found: building cpu_openmp_compute")
  else()
    message(STATUS "OpenMP not found: CPU-only serial paths remain available")
  endif()
endif()

if(SPARSE_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(SPARSE_HAS_CUDA ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
      # Default fat binary for the requested study GPUs:
      # 75 = Turing / RTX 8000, 80 = A100, 90 = H100.
      # Override at configure time, for example -DCMAKE_CUDA_ARCHITECTURES=90.
      set(CMAKE_CUDA_ARCHITECTURES 75 80 90)
    endif()
    string(REPLACE ";" "," SPARSE_CUDA_ARCHITECTURES_STRING "${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "CUDA toolkit found: building GPU SpMV backends")
    message(STATUS "CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(STATUS "CUDA compiler not found: building CPU-only C++ library")
  endif()
else()
  message(STATUS "SPARSE_ENABLE_CUDA=OFF: building CPU-only C++ library")
endif()

add_library(sparse_cpu
  src/matrix_market.cpp
  src/host_info.cpp
)
target_include_directories(sparse_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(sparse_cpu PUBLIC cxx_std_17)
target_compile_definitions(sparse_cpu PUBLIC
  SPARSE_GIT_COMMIT="${SPARSE_GIT_COMMIT}"
  SPARSE_GIT_DIRTY="${SPARSE_GIT_DIRTY}"
)
if(CMAKE_BUILD_TYPE)
  target_compile_definitions(sparse_cpu PUBLIC SPARSE_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
else()
  target_compile_definitions(sparse_cpu PUBLIC SPARSE_BUILD_TYPE="unspecified")
endif()
if(WIN32)
  target_link_libraries(sparse_cpu PUBLIC advapi32)
endif()
if(SPARSE_HAS_OPENMP)
  target_link_libraries(sparse_cpu PUBLIC OpenMP::OpenMP_CXX)
  target_compile_definitions(sparse_cpu PUBLIC SPARSE_HAS_OPENMP=1)
endif()
if(SPARSE_ENABLE_SANITIZERS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sparse_cpu PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(sparse_cpu PUBLIC -fsanitize=address,undefined)
  else()
    message(WARNING "Sanitizers requested but this compiler is not configured for ASan/UBSan")
  endif()
endif()

if(SPARSE_HAS_CUDA)
  add_library(sparse_cuda
    cuda/src/cuda_spmv.cu
    cuda/src/cusparse_spmv.cu
    cuda/src/cuda_runtime_info.cu
  )
  target_include_directories(sparse_cuda
    PUBLIC
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/cuda/include
      ${CMAKE_CURRENT_SOURCE_DIR}/cuda/src
  )
  target_compile_features(sparse_cuda PUBLIC cxx_std_17)
  set_target_properties(sparse_cuda PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION OFF
  )
  target_compile_definitions(sparse_cuda PUBLIC
    SPARSE_HAS_CUDA=1
    SPARSE_CUDA_ARCHITECTURES="${SPARSE_CUDA_ARCHITECTURES_STRING}"
  )
  target_link_libraries(sparse_cuda PUBLIC sparse_cpu CUDA::cudart CUDA::cusparse)
  add_library(sparse_spmv ALIAS sparse_cuda)
else()
  target_sources(sparse_cpu PRIVATE src/backend_cpu.cpp)
  add_library(sparse_spmv ALIAS sparse_cpu)
endif()

if(SPARSE_BUILD_TESTS)
  enable_testing()
  add_executable(sparse_cpu_tests tests/test_cpu.cpp bench/cpu_benchmark.cpp)
  target_link_libraries(sparse_cpu_tests PRIVATE sparse_spmv)
  target_include_directories(sparse_cpu_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
    ${CMAKE_CURRENT_SOURCE_DIR}/bench)
  target_compile_definitions(sparse_cpu_tests PRIVATE
    SPARSE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    SPARSE_MATRIX_DIR="${CMAKE_SOURCE_DIR}/data/matrices")
  add_test(NAME sparse_cpu_tests COMMAND sparse_cpu_tests)

  add_executable(sparse_gpu_tests tests/test_gpu.cpp)
  target_link_libraries(sparse_gpu_tests PRIVATE sparse_spmv)
  target_include_directories(sparse_gpu_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(sparse_gpu_tests PRIVATE
    SPARSE_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
    SPARSE_MATRIX_DIR="${CMAKE_SOURCE_DIR}/data/matrices")
  if(SPARSE_HAS_CUDA)
    target_compile_definitions(sparse_gpu_tests PRIVATE SPARSE_HAS_CUDA=1)
    target_include_directories(sparse_gpu_tests PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cuda/include)
  endif()
  add_test(NAME sparse_gpu_tests COMMAND sparse_gpu_tests)
  set_tests_properties(sparse_gpu_tests PROPERTIES SKIP_RETURN_CODE 77)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME generate_spmv_kernels_check
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/generate_spmv_kernels.py
              --output ${CMAKE_CURRENT_SOURCE_DIR}/cuda/src/generated_spmv.cuh --check
    )
  endif()
endif()

if(SPARSE_BUILD_BENCHMARK)
  add_executable(spmv_benchmark
    bench/spmv_benchmark.cpp
    bench/cpu_benchmark.cpp
  )
  target_include_directories(spmv_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bench)
  target_compile_definitions(spmv_benchmark PRIVATE
    SPARSE_MATRIX_DIR="${CMAKE_SOURCE_DIR}/data/matrices")
  target_link_libraries(spmv_benchmark PRIVATE sparse_spmv)
  if(SPARSE_HAS_CUDA)
    target_sources(spmv_benchmark PRIVATE bench/gpu_benchmark.cu)
    target_compile_definitions(spmv_benchmark PRIVATE SPARSE_HAS_CUDA=1)
    target_include_directories(spmv_benchmark PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/cuda/include
      ${CMAKE_CURRENT_SOURCE_DIR}/cuda/src)
    set_target_properties(spmv_benchmark PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
endif()
