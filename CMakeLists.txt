cmake_minimum_required(VERSION 3.18)
project(qldpc VERSION 0.1.0 LANGUAGES CXX)

set(QLDPC_CUDA "AUTO" CACHE STRING "Build the CUDA backend: ON, OFF or AUTO")
set_property(CACHE QLDPC_CUDA PROPERTY STRINGS AUTO ON OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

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

set(sources src/bp_cpu.cpp src/osd.cpp src/decoder.cpp src/capi.cpp)
if(use_cuda)
  list(APPEND sources src/bp_cuda.cu)
  set(CMAKE_CUDA_STANDARD 17)
endif()

add_library(qldpc SHARED ${sources})
target_include_directories(qldpc PUBLIC include PRIVATE src)
find_package(Threads REQUIRED)
target_link_libraries(qldpc PRIVATE Threads::Threads)
if(use_cuda)
  target_compile_definitions(qldpc PRIVATE QLDPC_HAVE_CUDA)
endif()

# The Python package loads the library from its own directory.
set_target_properties(qldpc PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/qldpc)

message(STATUS "qldpc: CUDA backend ${use_cuda}")
