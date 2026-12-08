
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
option(SPCONV_USE_HIP "build for AMD GPUs (ROCm)" OFF)
if(SPCONV_USE_HIP)
  cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
  project(SpconvExample LANGUAGES CXX HIP VERSION 0.1)
else()
  project(SpconvExample LANGUAGES CXX CUDA VERSION 0.1)
endif()

set(CUMM_DISABLE_CMAKE_INSTALL ON CACHE BOOL "enable X functionality" FORCE)

if(SPCONV_USE_HIP)
  # the generated sources take cumm's headers from CUMM_INCLUDE_PATH: the
  # include directory of the ROCm build of cumm that generated them
  if(NOT CUMM_INCLUDE_PATH)
    message(FATAL_ERROR "SPCONV_USE_HIP needs CUMM_INCLUDE_PATH, the include directory of the ROCm build of cumm")
  endif()
else()
  add_subdirectory(cumm)
endif()
add_subdirectory(spconv)

if(SPCONV_USE_HIP)
  # main.cu uses SimpleExternalSpconvMatmul (cuBLASLt), which isn't
  # generated for ROCm
  message(STATUS "ROCm: building libspconv only, not the example")
  return()
endif()

add_executable(main main.cu)
# SPCONV2_INCLUDE_PATH come from spconv/CMakeLists.txt
target_include_directories(main PRIVATE ${SPCONV2_INCLUDE_PATH})
target_link_libraries(main spconv cumm::cumm)
