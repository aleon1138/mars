cmake_minimum_required(VERSION 3.18)
project(mars LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# --- Python + pybind11 -------------------------------------------------------
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# --- CUDA (auto-detected) ----------------------------------------------------
# The GPU kernels build into a static lib, and marslib.so links it.
# USE_CUDA is a tri-state cache string:
#   AUTO  (default) Build the kernels when CMake finds both a working CUDA
#         compiler (nvcc) and an NVIDIA GPU (`nvidia-smi -L` lists one).
#         Otherwise build CPU-only. NOCUDA=1 in the environment skips the
#         probe, so `NOCUDA=1 pip install .` and `NOCUDA=1 make` give a
#         CPU-only build.
#   ON    Require the kernels: -DUSE_CUDA=ON (`make cuda`), or
#         `pip install . -C cmake.define.USE_CUDA=ON` for a wheel. The
#         configure fails if nvcc is missing. Use ON to build a GPU wheel on a
#         machine without a GPU.
#   OFF   Never build them. NOCUDA=1 under AUTO means the same. An explicit
#         ON or OFF wins over the environment variable.
# The decision goes into the plain boolean MARS_CUDA, and every if() below
# tests it. CMake treats "AUTO" as a true constant, so never write
# if(USE_CUDA).
set(USE_CUDA "AUTO" CACHE STRING "Build CUDA orthonormalize kernels: AUTO, ON or OFF")
set_property(CACHE USE_CUDA PROPERTY STRINGS AUTO ON OFF)

string(TOUPPER "${USE_CUDA}" _use_cuda)
set(_cuda_auto OFF)   # under AUTO a missing piece means CPU-only, not an error
set(_cuda_skip "")    # why CUDA is off (empty = build it)
if(_use_cuda STREQUAL "AUTO")
    set(_cuda_auto ON)
    set(_nocuda "$ENV{NOCUDA}")
    if(_nocuda)
        set(_cuda_skip "NOCUDA=${_nocuda} in the environment")
    endif()
elseif(NOT _use_cuda)
    set(_cuda_skip "USE_CUDA=${USE_CUDA}")
endif()

# Record whether the caller pinned CMAKE_CUDA_ARCHITECTURES. This must happen
# before any CUDA probe, because a probe can set the variable silently.
if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_archs_pinned ON)
else()
    set(_archs_pinned OFF)
endif()

# Probe for the compiler (and, under AUTO, for a GPU) without enabling the
# language. A miss then gives a report instead of a failed configure.
if(NOT _cuda_skip)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        set(_cuda_skip "no working CUDA compiler (nvcc) found")
    elseif(_cuda_auto)
        find_program(MARS_NVIDIA_SMI nvidia-smi HINTS /usr/lib/wsl/lib)
        mark_as_advanced(MARS_NVIDIA_SMI)
        set(_smi_rc 1)
        set(_smi_out "")
        if(MARS_NVIDIA_SMI)
            execute_process(COMMAND "${MARS_NVIDIA_SMI}" -L
                RESULT_VARIABLE _smi_rc OUTPUT_VARIABLE _smi_out ERROR_QUIET)
        endif()
        string(REGEX MATCHALL "GPU [0-9]+:" _gpus "${_smi_out}")
        if(NOT _smi_rc EQUAL 0 OR NOT _gpus)
            set(_cuda_skip "no NVIDIA GPU visible to nvidia-smi")
        endif()
    endif()
endif()

# Default targets: 75 = RTX 2080 Ti (dev), 120 = RTX PRO 6000 Blackwell
# (research server). The list is trimmed to what this nvcc can emit (sm_120
# needs CUDA >= 12.8), so an older toolkit builds what it can and does not
# fail. To pin a single target, pass -DCMAKE_CUDA_ARCHITECTURES=...
# An explicit value is never trimmed.
# Set the default BEFORE enable_language(CUDA). Enabling the language sets
# CMAKE_CUDA_ARCHITECTURES from the GPU of the build host, and after that a
# `NOT DEFINED` default never fires.
if(NOT _cuda_skip AND NOT _archs_pinned)
    set(CMAKE_CUDA_ARCHITECTURES "75;120")
    execute_process(COMMAND "${CMAKE_CUDA_COMPILER}" --list-gpu-code
        RESULT_VARIABLE _rc OUTPUT_VARIABLE _codes ERROR_QUIET)
    if(_rc EQUAL 0)
        string(REGEX MATCHALL "sm_[0-9]+[a-z]?" _codes "${_codes}")
        set(_archs "")
        foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
            if("sm_${_a}" IN_LIST _codes)
                list(APPEND _archs "${_a}")
            endif()
        endforeach()
        if(_archs)
            set(CMAKE_CUDA_ARCHITECTURES "${_archs}")
        else()
            set(_cuda_skip "${CMAKE_CUDA_COMPILER} can emit neither sm_75 nor sm_120")
        endif()
    endif()
endif()

if(NOT _cuda_skip)
    set(MARS_CUDA ON)
    message(STATUS "CUDA: building the GPU kernels (USE_CUDA=${USE_CUDA}, "
                   "CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES})")
elseif(_cuda_auto OR NOT _use_cuda)
    set(MARS_CUDA OFF)
    message(STATUS "CUDA: ${_cuda_skip} -- CPU-only build")
else()
    message(FATAL_ERROR
        "USE_CUDA=${USE_CUDA} but ${_cuda_skip}. Install the CUDA Toolkit (or "
        "point CUDACXX at nvcc), pin -DCMAKE_CUDA_ARCHITECTURES=<arch>, or "
        "build CPU-only with -DUSE_CUDA=OFF (NOCUDA=1 under the default AUTO).")
endif()

if(MARS_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    add_library(mars_cuda STATIC cuda/orthonormalize.cu cuda/hinge_sweep.cu
                          cuda/linear_cache.cu)
    set_target_properties(mars_cuda PROPERTIES
        POSITION_INDEPENDENT_CODE ON)   # linked into a shared object (marslib.so)
    target_include_directories(mars_cuda PRIVATE "${CMAKE_SOURCE_DIR}")  # kernels.h
    # mars_cuda must NOT inherit mars_common, because nvcc rejects
    # -march=native. Pass -fvisibility=hidden to the host compiler instead, so
    # the symbols stay hidden like in the rest of the project.
    target_compile_options(mars_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fvisibility=hidden>)
    target_link_libraries(mars_cuda PRIVATE CUDA::cublas CUDA::cudart)

    # Standalone orthonormalize microbench: CPU vs GPU at a pre-built basis.
    # It is a plain perf tool with no Eigen or GTest. `make configure-cuda`
    # builds it.
    add_executable(bench_ortho tests/bench_ortho.cc kernels.cc)
    target_link_libraries(bench_ortho PRIVATE mars_common mars_cuda CUDA::cudart)
    target_include_directories(bench_ortho PRIVATE "${CMAKE_SOURCE_DIR}")
endif()

# Only the C++ unit tests use Eigen3, as the correctness oracle. The shipped
# library is Eigen-free. find_package(Eigen3) sits in the BUILD_TESTING block
# below, so a library or wheel build does not need Eigen.

# --- OpenMP ------------------------------------------------------------------
# On macOS, link Homebrew's libomp statically into marslib.so. The OpenMP
# runtime then stays private to this extension. This avoids the crash
# "OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
# initialized". The crash happens when another extension in the same Python
# interpreter (numpy/scipy/sklearn/...) loads its own libomp.dylib first. The
# two-level namespace of macOS and the project-wide -fvisibility=hidden keep
# the static OMP inside marslib.so.
#
# On Linux, find_package(OpenMP) is fine. The system loader resolves a single
# OMP runtime for the whole process, so no conflict occurs.
add_library(mars_openmp INTERFACE)
if(APPLE)
    if(NOT DEFINED OpenMP_ROOT)
        execute_process(
            COMMAND brew --prefix libomp
            OUTPUT_VARIABLE _brew_libomp
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_brew_libomp AND IS_DIRECTORY "${_brew_libomp}")
            set(OpenMP_ROOT "${_brew_libomp}")
        endif()
    endif()
    find_library(LIBOMP_STATIC NAMES libomp.a HINTS "${OpenMP_ROOT}/lib")
    find_path(LIBOMP_INCLUDE NAMES omp.h     HINTS "${OpenMP_ROOT}/include")
    if(NOT LIBOMP_STATIC OR NOT LIBOMP_INCLUDE)
        message(FATAL_ERROR
            "libomp.a / omp.h not found under '${OpenMP_ROOT}'. "
            "Install with 'brew install libomp' or pass "
            "-DOpenMP_ROOT=<prefix> to cmake.")
    endif()
    target_compile_options(mars_openmp INTERFACE -Xpreprocessor -fopenmp)
    target_include_directories(mars_openmp INTERFACE "${LIBOMP_INCLUDE}")
    target_link_options(mars_openmp INTERFACE
        "LINKER:-force_load,${LIBOMP_STATIC}")
else()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(mars_openmp INTERFACE OpenMP::OpenMP_CXX)
endif()

# --- Shared compile/link settings -------------------------------------------
add_library(mars_common INTERFACE)
target_compile_features(mars_common INTERFACE cxx_std_17)
target_compile_options(mars_common INTERFACE -O3 -Wall -march=native -fvisibility=hidden)
target_compile_definitions(mars_common INTERFACE NDEBUG)
target_link_libraries(mars_common INTERFACE mars_openmp)
# On x86 macOS, -march=native does not imply -mfma, so add it explicitly.
if(APPLE AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    target_compile_options(mars_common INTERFACE -mfma)
endif()

# --- pybind11 module ---------------------------------------------------------
pybind11_add_module(marslib marslib.cc marsalgo.cc kernels.cc)
target_link_libraries(marslib PRIVATE mars_common)
if(MARS_CUDA)
    target_link_libraries(marslib PRIVATE mars_cuda)
    target_compile_definitions(marslib PRIVATE MARS_USE_CUDA)
endif()

# A standalone dev build puts marslib*.so next to mars.py, so `import marslib`
# works from the source tree. scikit-build-core sets SKBUILD when it drives
# the build. Then the file stays in the build dir, and the install() rule puts
# it in the wheel.
if(NOT DEFINED SKBUILD)
    set_target_properties(marslib PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

install(TARGETS marslib LIBRARY DESTINATION .)
install(FILES mars.py DESTINATION .)

# --- C++ unit tests (opt-in) -------------------------------------------------
option(BUILD_TESTING "Build C++ unit tests" OFF)
if(BUILD_TESTING)
    # The kernel and algorithm tests check against Eigen as the oracle. Only
    # the tests need it. The library itself is Eigen-free.
    find_package(Eigen3 3.3 CONFIG QUIET)
    if(NOT Eigen3_FOUND)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(EIGEN3 IMPORTED_TARGET eigen3)
        endif()
    endif()
    if(NOT Eigen3_FOUND AND NOT EIGEN3_FOUND)
        message(FATAL_ERROR
            "Eigen3 not found (required for the unit tests). Install eigen3 "
            "(e.g. apt install libeigen3-dev, brew install eigen) or set "
            "Eigen3_DIR / CMAKE_PREFIX_PATH.")
    endif()

    find_package(GTest REQUIRED)
    find_package(Threads REQUIRED)
    add_executable(unittest tests/unittest.cc tests/test_kernels.cc
                            marsalgo.cc kernels.cc)

    # CPU microbench for append() and the eval() hinge sweep at a pre-grown
    # basis, with no Eigen or GTest. The source has a usage comment.
    add_executable(bench_sweep tests/bench_sweep.cc marsalgo.cc kernels.cc)
    target_link_libraries(bench_sweep PRIVATE mars_common)
    if(MARS_CUDA)
        # `bench_sweep ... cuda` times the GPU eval() against the CPU one.
        target_link_libraries(bench_sweep PRIVATE mars_cuda CUDA::cudart)
        target_compile_definitions(bench_sweep PRIVATE MARS_USE_CUDA)
    endif()
    target_compile_definitions(unittest PRIVATE EIGEN_DONT_PARALLELIZE)
    target_link_libraries(unittest PRIVATE
        mars_common GTest::gtest GTest::gtest_main Threads::Threads)
    if(Eigen3_FOUND)
        target_link_libraries(unittest PRIVATE Eigen3::Eigen)
    else()
        target_link_libraries(unittest PRIVATE PkgConfig::EIGEN3)
    endif()

    # The CUDA tests check the GPU orthonormalize against the same Eigen oracle
    # and against the CPU kernel. They check the GPU hinge sweep against the
    # CPU MarsAlgo::eval(). The host compiler builds them, because they call
    # only the mars::cuda::* host API and MarsAlgo. They link the CUDA static
    # lib.
    if(MARS_CUDA)
        add_executable(test_cuda tests/test_cuda.cc marsalgo.cc kernels.cc)
        target_include_directories(test_cuda PRIVATE "${CMAKE_SOURCE_DIR}")
        target_compile_definitions(test_cuda PRIVATE MARS_USE_CUDA)
        target_link_libraries(test_cuda PRIVATE
            mars_common mars_cuda CUDA::cudart
            GTest::gtest GTest::gtest_main Threads::Threads)
        if(Eigen3_FOUND)
            target_link_libraries(test_cuda PRIVATE Eigen3::Eigen)
        else()
            target_link_libraries(test_cuda PRIVATE PkgConfig::EIGEN3)
        endif()
    endif()
endif()
