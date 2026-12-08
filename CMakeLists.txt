# SPDX-License-Identifier: GPL-3.0-or-later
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
cmake_minimum_required(VERSION 3.24)
project(sharp CXX)

# imgcore: the shared thread pool, ISA detection and FP helper, pinned to a commit.
# -DFETCHCONTENT_SOURCE_DIR_IMGCORE=<path> builds against a local checkout.
include(FetchContent)
set(IMGCORE_GIT_TAG "bec5728bcc1299c776de3eadaacd711f862ecc71" CACHE STRING "imgcore commit to build against")
FetchContent_Declare(imgcore
  GIT_REPOSITORY https://github.com/magpie-image-viewer/imgcore.git
  GIT_TAG ${IMGCORE_GIT_TAG})
FetchContent_MakeAvailable(imgcore)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  # C++17 default (A/B 2026-10-24 found no C++23 speed gain); override with -DCMAKE_CXX_STANDARD=N.
  set(CMAKE_CXX_STANDARD 17)
endif()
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
set(SHARP_NEON OFF)
option(SHARP_WASM_SIMD "Emscripten: the measurement kernels with WebAssembly SIMD128 (needs -msimd128; OFF: scalar)" ON)
if(EMSCRIPTEN)
  # WebAssembly: the Emscripten toolchain reports an x86 processor, but there are no AVX units; the scalar path, or
  # with SHARP_WASM_SIMD the SIMD128 measurement kernels (kernels_wasm128*.cpp) in its place
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "(x86_64|AMD64|amd64|i[3-6]86|x86)")
  set(SHARP_X86 ON)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(SHARP_NEON ON) # NEON is part of the AArch64 baseline: no extra compile options
endif()

# kernels_<isa>_dbg.cpp: the debug kernel (sharp_measure_debug_*), kernels_<isa>_mask.cpp and _mask_dbg.cpp: the
# mask kernel (sharp_measure_mask_*), each in a unit of its own, so the normal kernel compiles exactly as without them
set(SHARP_SOURCES src/measure.cpp src/model.cpp src/cr3.cpp src/jpeg.cpp src/measure_mask.cpp src/api_measure.cpp src/api_stats.cpp src/tone.cpp
    src/blur.cpp src/grain.cpp src/jpeg_luma_core.cpp src/api_jpeg_luma.cpp src/kernels_scalar.cpp src/kernels_scalar_dbg.cpp
    src/kernels_scalar_mask.cpp src/kernels_scalar_mask_dbg.cpp src/subject_finder.cpp src/subject_hybrid.cpp src/subject_run.cpp src/subject_dfx.cpp src/api_subject.cpp
    src/occluder.cpp src/rawfeat.cpp src/rawnoise.cpp src/rawsteep.cpp src/rawcross.cpp src/rawedge.cpp src/greendetail.cpp src/rawcutoff.cpp src/bandladder.cpp src/heatbox.cpp src/heatedge.cpp src/heatgreen.cpp src/rawfeat_scalar.cpp src/rawcross_scalar.cpp src/rawedge_scalar.cpp src/denoise.cpp src/denoise_scalar.cpp
    src/track.cpp src/crawl.cpp src/defocus.cpp src/motion.cpp src/klt_core.cpp src/api_klt.cpp src/pdiff_core.cpp src/api_pdiff.cpp src/pdiff_assoc.cpp
    src/vecops_scalar.cpp src/ptrack_core.cpp src/api_ptrack.cpp src/ptrack_ops_scalar.cpp
    src/eye.cpp src/patch.cpp src/submeasure.cpp
    src/matchpart.cpp src/fusion.cpp src/emptytarget.cpp src/rawob.cpp)
# rawfeat_<isa>.cpp: the RAW luminance features' transforms (vendored pocketfft, src/third_party/pocketfft)
# vecops_<isa>.cpp: the image-map kernels (Defocus Map), bit-identical on every path (src/vecops.h)
set(SHARP_AVX2_UNITS src/kernels_avx2.cpp src/kernels_avx2_dbg.cpp src/kernels_avx2_mask.cpp src/kernels_avx2_mask_dbg.cpp
    src/rawfeat_avx2.cpp src/rawcross_avx2.cpp src/rawedge_avx2.cpp src/denoise_avx2.cpp src/vecops_avx2.cpp src/ptrack_ops_avx2.cpp)
set(SHARP_AVX512_UNITS src/kernels_avx512.cpp src/kernels_avx512_dbg.cpp src/kernels_avx512_mask.cpp
    src/kernels_avx512_mask_dbg.cpp src/rawfeat_avx512.cpp src/rawcross_avx512.cpp src/rawedge_avx512.cpp src/denoise_avx512.cpp src/vecops_avx512.cpp src/ptrack_ops_avx512.cpp)
set(SHARP_NEON_UNITS src/vecops_neon.cpp)
set(SHARP_WASM128_UNITS src/kernels_wasm128.cpp src/kernels_wasm128_dbg.cpp src/kernels_wasm128_mask.cpp
    src/kernels_wasm128_mask_dbg.cpp)
# The ISA units come after the baseline units. A function with external linkage that several units emit
# (a COMDAT symbol: an inline function, or a template instantiation such as std::vector<float>::_M_default_append,
# which the ISA namespaces cannot rename) is merged into one copy, and the linkers keep the first one in link
# order, so the copy of a baseline unit, which runs on any CPU, and not that of an AVX unit, whose AVX code a
# baseline caller would execute on a CPU without AVX. The language does not promise this, so the test
# isa_symbols (tests/check_isa_symbols.py) checks the linked library: every function that units of several ISA
# levels define holds only instructions of the lowest level, and no function holds an FMA instruction.
if(SHARP_X86)
  list(APPEND SHARP_SOURCES ${SHARP_AVX2_UNITS} ${SHARP_AVX512_UNITS})
elseif(SHARP_NEON)
  list(APPEND SHARP_SOURCES ${SHARP_NEON_UNITS})
elseif(EMSCRIPTEN AND SHARP_WASM_SIMD)
  list(APPEND SHARP_SOURCES ${SHARP_WASM128_UNITS})
endif()

add_library(sharp SHARED ${SHARP_SOURCES})
target_include_directories(sharp PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> PRIVATE src)
target_compile_definitions(sharp PRIVATE SHARP_BUILD=1)
option(SHARP_SUBJ_TUNE "subject finder tuning hooks (SHARP_SUBJ overrides, sharp_subject_rgb_feat)" OFF)
if(SHARP_SUBJ_TUNE)
  target_compile_definitions(sharp PRIVATE SHARP_SUBJ_TUNE=1)
endif()
if(SHARP_X86)
  target_compile_definitions(sharp PRIVATE SHARP_HAVE_X86=1)
elseif(SHARP_NEON)
  target_compile_definitions(sharp PRIVATE SHARP_HAVE_NEON=1)
elseif(EMSCRIPTEN AND SHARP_WASM_SIMD)
  target_compile_definitions(sharp PRIVATE SHARP_HAVE_WASM128=1)
  set_source_files_properties(${SHARP_WASM128_UNITS} PROPERTIES COMPILE_OPTIONS "-msimd128;-ffp-contract=off")
endif()

# Per-path flags. The paths agree within a tolerance, not bit for bit. The AVX-512 unit's options are
# a cache variable (SHARP_AVX512_OPTS). Measured on Zen 5 (Ryzen AI 7 PRO 350, single thread, 453 crops):
# -march=znver5 or -march=znver4 -mtune=znver5 with -ffp-contract=fast gave no speedup over these
# generic AVX-512 flags (5.6 vs 5.3-5.6 ms/frame, within noise), and 256-bit vectors on the same unit
# (-DSHARP_AVX512_YMM=1) were about 6 % slower in every stage, so the default stays generic 512-bit,
# which also runs on Zen 4 and Intel AVX-512 CPUs.
# No floating-point contraction (fusing a * b + c into an FMA) on any compiler: it would change results between
# the paths and against numpy. imgcore_strict_fp sets GCC and Clang -ffp-contract=off and MSVC /fp:precise (plus
# /clang:-ffp-contract=off for clang-cl). MSVC does not contract from Visual Studio 2022 (17.0) on; older versions
# could under /arch:AVX2, so the ISA units also say #pragma fp_contract(off) (src/fpcontract.h).
imgcore_library_defaults(sharp)
imgcore_strict_fp(sharp)
# the public headers include imgcore/imgcore.h (ic_status, ic_image, ic_box), so users of sharp need its include path
target_link_libraries(sharp PUBLIC imgcore::imgcore)
if(MSVC)
  target_compile_options(sharp PRIVATE /O2 /EHsc)
  if(MSVC_VERSION GREATER_EQUAL 1920) # /Zc:lambda needs Visual Studio 2019 or newer
    target_compile_options(sharp PRIVATE /Zc:lambda)
  endif()
  if(SHARP_X86)
    set_source_files_properties(${SHARP_AVX2_UNITS} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${SHARP_AVX512_UNITS} PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  endif()
else()
  target_compile_options(sharp PRIVATE -O3 -fno-math-errno -Wall -Wextra)
  if(SHARP_X86)
    # the scalar unit stays at the baseline (x86-64 SSE2) so it runs on any CPU
    # -mfma only lets the compiler use the FMA instructions; -ffp-contract=off, repeated after the unit's own
    # options (which come last on the command line), keeps it from fusing a product and a sum even when
    # SHARP_AVX512_OPTS asks for it, so every path rounds every product (the isa_symbols test checks the binary).
    set_source_files_properties(${SHARP_AVX2_UNITS} PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mfma;-mbmi;-mbmi2;-mpopcnt;-mno-avx512f;-ffp-contract=off")
    set(SHARP_AVX512_OPTS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mpopcnt;-mfma;-mbmi;-mbmi2" CACHE STRING "compile options of the AVX-512 unit")
    set_source_files_properties(${SHARP_AVX512_UNITS} PROPERTIES COMPILE_OPTIONS "${SHARP_AVX512_OPTS};-ffp-contract=off")
  endif()
endif()
# The vendored pocketfft header trips GCC's -Wmaybe-uninitialized (false positives in its multi-axis
# iterators); silence that one warning for the units that include it.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_property(SOURCE src/rawfeat_scalar.cpp src/rawfeat_avx2.cpp src/rawfeat_avx512.cpp
               src/rawcross_scalar.cpp src/rawcross_avx2.cpp src/rawcross_avx512.cpp
               src/denoise_scalar.cpp src/denoise_avx2.cpp src/denoise_avx512.cpp src/motion.cpp
               src/klt_core.cpp src/api_klt.cpp src/pdiff_core.cpp src/api_pdiff.cpp src/pdiff_assoc.cpp src/matchpart.cpp src/emptytarget.cpp src/bandladder.cpp src/heatbox.cpp
               APPEND PROPERTY COMPILE_OPTIONS -Wno-maybe-uninitialized)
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
  # debug API: bit-identical to the normal call on every ISA path, buffers consistent with the features.
  # Real frames: -DSHARP_TEST_MANIFEST=frames.csv (path, af_box[, iso] columns; needs turbojpeg).
  set(SHARP_TEST_MANIFEST "" CACHE FILEPATH "manifest CSV of CR3 frames for debug_test_real (optional)")
  add_executable(debug_test tests/debug_test.cpp)
  target_link_libraries(debug_test PRIVATE sharp)
  if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    target_compile_definitions(debug_test PRIVATE SHARP_TEST_TURBOJPEG)
    target_include_directories(debug_test PRIVATE ${TURBOJPEG_INCLUDE_DIR})
    target_link_libraries(debug_test PRIVATE ${TURBOJPEG_LIBRARY})
  endif()
  if(NOT MSVC)
    target_compile_options(debug_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME debug_test COMMAND debug_test)
  # Subject mode: the seeded subject finder and the mask-aware features
  add_executable(subject_mode_test tests/subject_mode_test.cpp)
  target_link_libraries(subject_mode_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(subject_mode_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME subject_mode_test COMMAND subject_mode_test)
  # robustness of the C ABI: thread safety (run under -fsanitize=thread too) and hostile inputs
  add_executable(robust_test tests/robust_test.cpp)
  target_link_libraries(robust_test PRIVATE sharp Threads::Threads)
  if(NOT MSVC)
    target_compile_options(robust_test PRIVATE -O2 -Wall)
  endif()
  foreach(sec threads jpeg cr3 nan api nomem)
    add_test(NAME robust_test_${sec} COMMAND robust_test ${sec})
    set_tests_properties(robust_test_${sec} PROPERTIES TIMEOUT 300)
  endforeach()
  add_test(NAME robust_test_jpeg_turbo COMMAND robust_test jpeg)
  set_tests_properties(robust_test_jpeg_turbo PROPERTIES ENVIRONMENT "SHARP_JPEG=turbo")
  # the subject finder's max-flow (header only) against a reference max-flow, and graph reuse
  add_executable(maxflow_test tests/maxflow_test.cpp)
  if(NOT MSVC)
    target_compile_options(maxflow_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME maxflow_test COMMAND maxflow_test)
  # the burst tracker's template search: found where cut, hostile arguments (run under the sanitizers too)
  add_executable(track_test tests/track_test.cpp)
  target_link_libraries(track_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(track_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME track_test COMMAND track_test)
  # the Crawl Tracker step: a subject crawled from an offset box, hostile arguments (run under the sanitizers too)
  add_executable(crawl_test tests/crawl_test.cpp)
  target_link_libraries(crawl_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(crawl_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME crawl_test COMMAND crawl_test)
  # the Defocus Cue: bit-identity without a cue, a sharp subject on a blurred same-colour background, hostile arguments
  add_executable(defocus_cue_test tests/defocus_cue_test.cpp)
  target_link_libraries(defocus_cue_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(defocus_cue_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME defocus_cue_test COMMAND defocus_cue_test)
  # Block Vectors: a known background shift and a held subject are recovered, flipped and wide strides agree, hostile arguments
  add_executable(motion_test tests/motion_test.cpp)
  target_link_libraries(motion_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(motion_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME motion_test COMMAND motion_test)
  # Point Trails and Motion Blobs: a large pan, a subject held still by the pan, a still background, hostile arguments
  add_executable(klt_test tests/klt_test.cpp)
  target_link_libraries(klt_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(klt_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME klt_test COMMAND klt_test)
  # Point Runner: a shifted texture is followed by H3, M2 and LF; every ISA path and a threaded run give the same points
  add_executable(ptrack_test tests/ptrack_test.cpp)
  target_link_libraries(ptrack_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(ptrack_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME ptrack_test COMMAND ptrack_test)
  # Pan Diff Blobs: a panned burst with a held subject and a moving object, ids, target track, hostile arguments
  add_executable(pdiff_test tests/pdiff_test.cpp)
  target_link_libraries(pdiff_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(pdiff_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME pdiff_test COMMAND pdiff_test)
  # RAW luminance features against a direct full-resolution DFT, on every ISA path
  add_executable(rawfeat_test tests/rawfeat_test.cpp)
  target_link_libraries(rawfeat_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(rawfeat_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME rawfeat_test COMMAND rawfeat_test)
  # RAW denoiser: perfect reconstruction, a direct-DFT check of the pooled statistics, ISA and thread agreement
  add_executable(denoise_test tests/denoise_test.cpp)
  target_link_libraries(denoise_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(denoise_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME denoise_test COMMAND denoise_test)
  # RAW Split-Green Steepness prototype: noise-unbiased edge steepness
  add_executable(rawsteep_test tests/rawsteep_test.cpp)
  target_link_libraries(rawsteep_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(rawsteep_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME rawsteep_test COMMAND rawsteep_test)
  # RAW Edge Gated Cross (Spike S2)
  add_executable(rawcross_test tests/rawcross_test.cpp)
  target_link_libraries(rawcross_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(rawcross_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME rawcross_test COMMAND rawcross_test)
  # RAW Edge Width
  add_executable(rawedge_test tests/rawedge_test.cpp)
  target_link_libraries(rawedge_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(rawedge_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME rawedge_test COMMAND rawedge_test)
  # Green Detail
  add_executable(greendetail_test tests/greendetail_test.cpp)
  target_link_libraries(greendetail_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(greendetail_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME greendetail_test COMMAND greendetail_test)
  # Spectral Cutoff
  add_executable(rawcutoff_test tests/rawcutoff_test.cpp)
  target_link_libraries(rawcutoff_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(rawcutoff_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME rawcutoff_test COMMAND rawcutoff_test)
  # Part Match (Burst Registration matcher)
  add_executable(matchpart_test tests/matchpart_test.cpp)
  target_link_libraries(matchpart_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(matchpart_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME matchpart_test COMMAND matchpart_test)
  # Band Ladder
  add_executable(bandladder_test tests/bandladder_test.cpp)
  target_link_libraries(bandladder_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(bandladder_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME bandladder_test COMMAND bandladder_test)
  # Heat Box maps
  add_executable(heatbox_test tests/heatbox_test.cpp)
  target_link_libraries(heatbox_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(heatbox_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME heatbox_test COMMAND heatbox_test)
  # Heat exports: RAW Edge Width and Green Detail
  foreach(heat_t heatedge_test heatgreen_test)
    add_executable(${heat_t} tests/${heat_t}.cpp)
    target_link_libraries(${heat_t} PRIVATE sharp)
    if(NOT MSVC)
      target_compile_options(${heat_t} PRIVATE -O2 -Wall)
    endif()
    add_test(NAME ${heat_t} COMMAND ${heat_t})
  endforeach()
  # Bird Eye & Rigid Head Tracker
  add_executable(eye_test tests/eye_test.cpp)
  target_link_libraries(eye_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(eye_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME eye_test COMMAND eye_test)
  # Generic Landmark / Patch Tracker
  add_executable(patch_test tests/patch_test.cpp)
  target_link_libraries(patch_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(patch_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME patch_test COMMAND patch_test)
  # Subject Measure kernels (include/sharp/submeasure.h)
  add_executable(submeasure_test tests/submeasure_test.cpp)
  target_link_libraries(submeasure_test PRIVATE sharp Threads::Threads)
  if(NOT MSVC)
    target_compile_options(submeasure_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME submeasure_test COMMAND submeasure_test)
  # Fusion Score and weights math (include/sharp/fusion.h)
  add_executable(fusion_test tests/fusion_test.cpp)
  target_link_libraries(fusion_test PRIVATE sharp)
  if(NOT MSVC)
    target_compile_options(fusion_test PRIVATE -O2 -Wall)
  endif()
  add_test(NAME fusion_test COMMAND fusion_test)
  # image-map kernels (src/vecops.h) on every ISA path against the scalar code, bit for bit; `isa_test bench`
  # times them. The kernels are internal, so the test compiles the library's vecops units itself (the source
  # properties above give them the same per-unit options).
  set(SHARP_VECOPS_UNITS src/vecops_scalar.cpp)
  if(SHARP_X86)
    list(APPEND SHARP_VECOPS_UNITS src/vecops_avx2.cpp src/vecops_avx512.cpp)
  elseif(SHARP_NEON)
    list(APPEND SHARP_VECOPS_UNITS src/vecops_neon.cpp)
  endif()
  add_executable(isa_test tests/isa_test.cpp ${SHARP_VECOPS_UNITS})
  target_include_directories(isa_test PRIVATE src)
  target_link_libraries(isa_test PRIVATE sharp)
  if(SHARP_X86)
    target_compile_definitions(isa_test PRIVATE SHARP_HAVE_X86=1)
  elseif(SHARP_NEON)
    target_compile_definitions(isa_test PRIVATE SHARP_HAVE_NEON=1)
  endif()
  if(MSVC)
    target_compile_options(isa_test PRIVATE /O2 /fp:precise /EHsc)
  else()
    target_compile_options(isa_test PRIVATE -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra)
  endif()
  add_test(NAME isa_test COMMAND isa_test)
  # the linked library: no AVX copy of a COMDAT function on a baseline path, no FMA instruction (GCC / Clang
  # on x86-64 with binutils or LLVM objdump and nm; skipped when a tool is missing)
  if(SHARP_X86 AND NOT MSVC)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND AND CMAKE_OBJDUMP AND CMAKE_NM)
      file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/sharp_objects_$<CONFIG>.txt CONTENT "$<TARGET_OBJECTS:sharp>")
      add_test(NAME isa_symbols
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_isa_symbols.py $<TARGET_FILE:sharp>
                       @${CMAKE_CURRENT_BINARY_DIR}/sharp_objects_$<CONFIG>.txt --nm ${CMAKE_NM} --objdump ${CMAKE_OBJDUMP})
      set_tests_properties(isa_symbols PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  # every public header compiles alone, as C99 and as C++17 (a C compiler is taken from CC or `cc`; skipped when missing)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME headers_alone
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_headers.py ${CMAKE_CURRENT_SOURCE_DIR}/include
                     --imgcore-include $<TARGET_PROPERTY:imgcore::imgcore,INTERFACE_INCLUDE_DIRECTORIES>
                     --cxx ${CMAKE_CXX_COMPILER})
    set_tests_properties(headers_alone PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  if(SHARP_TEST_MANIFEST AND TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    add_test(NAME debug_test_real COMMAND debug_test)
    set_tests_properties(debug_test_real PROPERTIES ENVIRONMENT "SHARP_TEST_MANIFEST=${SHARP_TEST_MANIFEST}")
  endif()
  if(TURBOJPEG_INCLUDE_DIR AND TURBOJPEG_LIBRARY)
    # the luma crop decoder against turbojpeg (built from source: its functions are internal)
    add_executable(jpeg_test tests/jpeg_test.cpp src/jpeg_luma_core.cpp src/api_jpeg_luma.cpp)
    target_include_directories(jpeg_test PRIVATE include src ${TURBOJPEG_INCLUDE_DIR})
    target_link_libraries(jpeg_test PRIVATE ${TURBOJPEG_LIBRARY} imgcore::imgcore)
    if(NOT MSVC)
      target_compile_options(jpeg_test PRIVATE -O2 -Wall)
    endif()
    # sharp_jpeg_decode against turbojpeg used directly
    add_executable(jpeg_decode_test tests/jpeg_decode_test.cpp)
    target_include_directories(jpeg_decode_test PRIVATE ${TURBOJPEG_INCLUDE_DIR})
    target_link_libraries(jpeg_decode_test PRIVATE sharp ${TURBOJPEG_LIBRARY})
    if(NOT MSVC)
      target_compile_options(jpeg_decode_test PRIVATE -O2 -Wall)
    endif()
    add_test(NAME jpeg_decode_test COMMAND jpeg_decode_test)
    add_test(NAME jpeg_decode_test_turbo COMMAND jpeg_decode_test)
    set_tests_properties(jpeg_decode_test_turbo PROPERTIES ENVIRONMENT "SHARP_JPEG=turbo")
    foreach(n 1 2 3 4)
      add_test(NAME jpeg_test_chains${n} COMMAND jpeg_test)
      set_tests_properties(jpeg_test_chains${n} PROPERTIES ENVIRONMENT "SHARP_JPEG_CHAINS=${n}")
    endforeach()
  endif()
endif()
