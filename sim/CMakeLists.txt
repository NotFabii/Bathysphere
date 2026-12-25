cmake_minimum_required(VERSION 3.24)
# GPU architectures. Default: "native" = only the GPU(s) in this machine (fast build, needs a GPU at build time).
# Must be set before project(): project() would otherwise fill in the compiler default (sm_52) and this default
# would never apply. For a library that runs on many GPUs (takes about 4 min) pass
#   -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"   (build.ps1 -Arch all / build.sh -DCMAKE_CUDA_ARCHITECTURES=...)
# 75 Turing (RTX 20), 86 Ampere (RTX 30, A10/A40), 89 Ada (RTX 40, L4/L40), 90 Hopper (H100/H200),
# 100 Blackwell datacenter (B200/GB200), 120 Blackwell consumer (RTX 50, RTX PRO 6000; needs CUDA >= 12.8).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(eclipse_sim LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Without FMA contraction the results do not depend on how the compiler shapes the code (bit-stable builds,
# CPU == GPU). With ESIM_FMAD=ON the kernel is ~4-7 % faster.
option(ESIM_FMAD "Allow FMA contraction in the kernels" OFF)

add_library(eclipse_sim SHARED capi/eclipse_sim.cu host/arena_host.cpp)
set_source_files_properties(host/arena_host.cpp PROPERTIES LANGUAGE CXX)
target_compile_options(eclipse_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
                       $<$<COMPILE_LANGUAGE:CUDA>:--threads=6>)     # compiles for several architectures at the same time
if(NOT ESIM_FMAD)
  target_compile_options(eclipse_sim PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)
endif()
set_target_properties(eclipse_sim PROPERTIES CUDA_RUNTIME_LIBRARY Static)

# The library is placed next to the Python package so that `import eclipse_rl` finds it.
set_target_properties(eclipse_sim PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../eclipse_rl/lib
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../eclipse_rl/lib
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/../eclipse_rl/lib
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/../eclipse_rl/lib)
