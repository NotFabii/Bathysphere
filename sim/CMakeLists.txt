cmake_minimum_required(VERSION 3.24)
project(bathysphere_sim LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_CUDA_ARCHITECTURES)
  # Ampere, Ada, Hopper, Blackwell (consumer)
  set(CMAKE_CUDA_ARCHITECTURES 86 89 90 120)
endif()

# Without FMA contraction the results do not depend on how the compiler shapes the code (bit-stable builds,
# CPU == GPU). With BSIM_FMAD=ON the kernel is ~4-7 % faster.
option(BSIM_FMAD "Allow FMA contraction in the kernels" OFF)

add_library(bathysphere_sim SHARED capi/bathysphere_sim.cu host/arena_host.cpp)
set_source_files_properties(host/arena_host.cpp PROPERTIES LANGUAGE CXX)
target_compile_options(bathysphere_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
if(NOT BSIM_FMAD)
  target_compile_options(bathysphere_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
endif()
set_target_properties(bathysphere_sim PROPERTIES CUDA_RUNTIME_LIBRARY Static)

# The library is placed next to the Python package so that `import bathysphere` finds it.
set_target_properties(bathysphere_sim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../bathysphere/lib
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../bathysphere/lib
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/../bathysphere/lib
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/../bathysphere/lib)
