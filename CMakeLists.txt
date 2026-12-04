cmake_minimum_required(VERSION 3.18)
project(qldpc VERSION 0.2.0 LANGUAGES CXX)

set(QLDPC_CUDA "AUTO" CACHE STRING "Build the CUDA backend: ON, OFF or AUTO")
set_property(CACHE QLDPC_CUDA PROPERTY STRINGS AUTO ON OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Real code for Volta, Ampere and Hopper (what nv-qldpc-decoder ships), plus
# PTX for newer GPUs. Override with -DCMAKE_CUDA_ARCHITECTURES=native etc.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70-real 80-real 90)
endif()

set(use_cuda OFF)
if(QLDPC_CUDA STREQUAL "ON")
  enable_language(CUDA)
  set(use_cuda ON)
elseif(QLDPC_CUDA STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(use_cuda ON)
  endif()
endif()

set(sources src/bp_cpu.cpp src/osd.cpp src/relay.cpp src/decoder.cpp src/stream.cpp src/capi.cpp)
if(use_cuda)
  list(APPEND sources src/bp_cuda.cu)
  set(CMAKE_CUDA_STANDARD 17)
endif()

add_library(qldpc SHARED ${sources})
target_include_directories(qldpc PUBLIC include PRIVATE src)
# Rounding is part of the decoder's behaviour: products and sums must not be
# fused into FMAs except where the code asks for std::fma.
if(NOT MSVC)
  target_compile_options(qldpc PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
endif()
find_package(Threads REQUIRED)
target_link_libraries(qldpc PRIVATE Threads::Threads)
if(use_cuda)
  target_compile_definitions(qldpc PRIVATE QLDPC_HAVE_CUDA)
endif()

# The Python package loads the library from its own directory: for a plain
# CMake build it is written into python/qldpc/; a pip build (scikit-build)
# installs it into the wheel's qldpc/ package instead.
if(SKBUILD)
  install(TARGETS qldpc LIBRARY DESTINATION qldpc RUNTIME DESTINATION qldpc)
  install(FILES python/qldpc/__init__.py python/qldpc/stream.py DESTINATION qldpc)
else()
  set_target_properties(qldpc PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/qldpc)
endif()

message(STATUS "qldpc: CUDA backend ${use_cuda}")
