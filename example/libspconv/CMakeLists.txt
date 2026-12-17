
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
  find_package(hip REQUIRED)
else()
  add_subdirectory(cumm)
endif()
add_subdirectory(spconv)

add_executable(main main.cu)
# SPCONV2_INCLUDE_PATH come from spconv/CMakeLists.txt
target_include_directories(main PRIVATE ${SPCONV2_INCLUDE_PATH})
if(SPCONV_USE_HIP)
  set_source_files_properties(main.cu PROPERTIES LANGUAGE HIP)
  set_target_properties(main PROPERTIES HIP_STANDARD 17)
  target_include_directories(main PRIVATE ${CUMM_INCLUDE_PATH} ${CUMM_INCLUDE_PATH}/tensorview/hip/shim)
  target_compile_definitions(main PRIVATE TV_ENABLE_HARDWARE_ACC)
  target_link_libraries(main spconv hip::host)
  if(WIN32)
    # Windows finds a DLL next to the executable, not by a run path
    set_target_properties(spconv PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  endif()
else()
  target_link_libraries(main spconv cumm::cumm)
endif()
