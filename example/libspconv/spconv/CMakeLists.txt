cmake_minimum_required(VERSION 3.20)

option(SPCONV_USE_HIP "build the generated sources for AMD GPUs (ROCm)" OFF)
if(SPCONV_USE_HIP)
  cmake_minimum_required(VERSION 3.21)
  project(spconv LANGUAGES CXX HIP)
else()
  project(spconv LANGUAGES CXX CUDA)
endif()
include_directories(include)

add_subdirectory(src)
if(SPCONV_USE_HIP)
  # written by python -m spconv.gencode with a ROCm build of cumm
  include(src/spconv_hip.cmake)
endif()
# tell parent spconv2 include path.
set(SPCONV2_INCLUDE_PATH ${${PROJECT_NAME}_SOURCE_DIR}/include PARENT_SCOPE)

install (TARGETS spconv
         ARCHIVE DESTINATION lib
         LIBRARY DESTINATION lib
         RUNTIME DESTINATION bin)



