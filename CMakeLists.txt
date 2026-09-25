# sharp: CPU-only sharpness / focus features with runtime ISA dispatch (scalar, AVX2, AVX-512).
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release
#   ctest --test-dir build
#
# Options:
#   SHARP_WITH_TURBOJPEG (ON)  link libjpeg-turbo 3 (turbojpeg) for the JPEG / CR3 front ends
#   SHARP_BUILD_CLI (ON)       build the sharp_cli tool
#   SHARP_BUILD_TESTS (ON)     build the test executable
cmake_minimum_required(VERSION 3.16)
project(sharp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SHARP_WITH_TURBOJPEG "link turbojpeg for the JPEG / CR3 front ends" ON)
option(SHARP_BUILD_CLI "build sharp_cli" ON)
option(SHARP_BUILD_TESTS "build the tests" ON)

set(SHARP_X86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|amd64|i[3-6]86|x86)")
  set(SHARP_X86 ON)
endif()

set(SHARP_SOURCES src/sharp.cpp src/kernels_scalar.cpp)
if(SHARP_X86)
  list(APPEND SHARP_SOURCES src/kernels_avx2.cpp src/kernels_avx512.cpp)
endif()

add_library(sharp SHARED ${SHARP_SOURCES})
target_include_directories(sharp PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)
target_compile_definitions(sharp PRIVATE SHARP_BUILD=1)
if(SHARP_X86)
  target_compile_definitions(sharp PRIVATE SHARP_HAVE_X86=1)
endif()

# Per-path flags. No fused multiply-add anywhere: the SIMD paths use separate mul / add
# intrinsics and the scalar path must not contract either, so element-wise results match bit for bit.
if(MSVC)
  target_compile_options(sharp PRIVATE /O2 /fp:precise /EHsc)
  if(SHARP_X86)
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  endif()
else()
  target_compile_options(sharp PRIVATE -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra)
  if(SHARP_X86)
    # the scalar unit stays at the baseline (x86-64 SSE2) so it runs on any CPU
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mbmi;-mbmi2;-mpopcnt;-mno-avx512f")
    set_source_files_properties(src/kernels_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mpopcnt;-mfma;-mbmi;-mbmi2")
  endif()
endif()

find_package(Threads REQUIRED)
target_link_libraries(sharp PRIVATE Threads::Threads)

if(SHARP_WITH_TURBOJPEG)
  find_path(TURBOJPEG_INCLUDE_DIR turbojpeg.h HINTS ENV TURBOJPEG_ROOT PATH_SUFFIXES include)
  find_library(TURBOJPEG_LIBRARY NAMES turbojpeg turbojpeg-static HINTS ENV TURBOJPEG_ROOT PATH_SUFFIXES lib lib64)
  if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    target_include_directories(sharp PRIVATE ${TURBOJPEG_INCLUDE_DIR})
    target_link_libraries(sharp PRIVATE ${TURBOJPEG_LIBRARY})
    target_compile_definitions(sharp PRIVATE SHARP_WITH_TURBOJPEG=1)
    message(STATUS "sharp: turbojpeg ${TURBOJPEG_LIBRARY}")
  else()
    message(WARNING "sharp: turbojpeg not found; JPEG / CR3 front ends disabled (set TURBOJPEG_ROOT)")
  endif()
endif()

if(SHARP_BUILD_CLI)
  add_executable(sharp_cli cli/sharp_cli.cpp)
  target_link_libraries(sharp_cli PRIVATE sharp Threads::Threads)
  if(NOT MSVC)
    target_compile_options(sharp_cli PRIVATE -O2 -Wall)
  endif()
endif()

if(SHARP_BUILD_TESTS)
  enable_testing()
  add_executable(sharp_test tests/sharp_test.cpp)
  target_link_libraries(sharp_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(sharp_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME sharp_test COMMAND sharp_test)
endif()
