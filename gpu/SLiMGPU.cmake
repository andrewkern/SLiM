# Included from the directory that creates slim. This keeps the source-specific
# SIMD flags on the Eidos translation units for both executables.
if(CMAKE_VERSION VERSION_LESS 3.18)
    message(FATAL_ERROR "BUILD_SLIM_GPU requires CMake 3.18 or newer")
endif()
cmake_policy(VERSION 3.18)
if(PARALLEL OR CMAKE_CXX_FLAGS MATCHES "-fopenmp")
    message(FATAL_ERROR "slim_gpu uses the serial SLiM engine. Configure with PARALLEL=OFF.")
endif()

# Keep nvcc and SLiM on the same host toolchain unless explicitly overridden.
if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND NOT DEFINED ENV{CUDAHOSTCXX})
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "CUDA architectures for slim_gpu")
endif()
enable_language(CUDA)

option(SLIM_GPU_TIMING "Instrument the single-generation GPU paths and disable resident loops" OFF)
option(SLIM_GPU_GAMETES "Count mutation and crossover draws during GPU timing" OFF)
if(SLIM_GPU_GAMETES AND NOT SLIM_GPU_TIMING)
    message(FATAL_ERROR "SLIM_GPU_GAMETES requires SLIM_GPU_TIMING=ON")
endif()

# The normal slim target and all of its dependents keep their usual class
# layouts. Compile every slim_gpu C++ source with the same mutation-run layout.
add_library(slim_cuda STATIC gpu/batch.cu gpu/spatial/ordered/ranges.cu
    gpu/spatial/ordered/interaction.cu gpu/spatial/raster.cu)
add_executable(slim_gpu ${SLIM_SOURCES})
target_include_directories(slim_gpu PRIVATE ${GSL_INCLUDES}
    "${PROJECT_SOURCE_DIR}/core" "${PROJECT_SOURCE_DIR}/eidos" "${PROJECT_SOURCE_DIR}")
target_compile_definitions(slim_gpu PRIVATE SLIMPROFILING=0 SLIM_USE_CUDA SLIM_GPU_RUN_CACHE)
target_link_libraries(slim_gpu PRIVATE gsl eidos_zlib tables slim_cuda)
if(SLIM_GPU_TIMING)
    target_compile_definitions(slim_gpu PRIVATE SLIM_GPU_TIMING)
    target_compile_definitions(slim_cuda PRIVATE SLIM_GPU_TIMING)
else()
    target_compile_definitions(slim_gpu PRIVATE SLIM_GPU_RESIDENT)
endif()
if(SLIM_GPU_GAMETES)
    target_compile_definitions(slim_gpu PRIVATE SLIM_GPU_GAMETES)
endif()
install(TARGETS slim_gpu RUNTIME DESTINATION bin)
install(FILES gpu/wf_loop.py gpu/spatial_replicates.py gpu/wf_example.slim
              tests/gpu/wf_sexual.slim tests/gpu/nonwf_sexual.slim
        DESTINATION share/slim/gpu)

# Opt in with a separate install prefix for workflows that invoke "slim".
# The normal installation always leaves bin/slim owned by the CPU target.
install(PROGRAMS "$<TARGET_FILE:slim_gpu>" DESTINATION bin RENAME slim
        COMPONENT slim-gpu EXCLUDE_FROM_ALL)

# The checks compile the production device routines directly. They are
# available on demand and do not need a second SLiM or the stock archive.
add_executable(slim_gpu_check_alias EXCLUDE_FROM_ALL tests/gpu/check_wf_alias.cu)
target_link_libraries(slim_gpu_check_alias PRIVATE gsl)
add_executable(slim_gpu_check_spatial_order EXCLUDE_FROM_ALL tests/gpu/check_spatial_order.cu)
add_executable(slim_gpu_check_spatial_format EXCLUDE_FROM_ALL tests/gpu/check_spatial_format.cu)
add_executable(slim_gpu_check_product EXCLUDE_FROM_ALL tests/gpu/check_wf_product.cu)
add_executable(slim_gpu_alias_probe EXCLUDE_FROM_ALL benchmarks/gpu/alias_probe.cu)
target_link_libraries(slim_gpu_alias_probe PRIVATE gsl)
foreach(target slim_cuda slim_gpu_check_alias slim_gpu_check_spatial_order slim_gpu_check_spatial_format slim_gpu_check_product slim_gpu_alias_probe)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/gpu")
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 14 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
endforeach()

# Copy only numeric data into device constant tables. Keep a single source
# for Gaussian acceptance thresholds and fail visibly if the GSL layout changes.
set(gausszig "${PROJECT_SOURCE_DIR}/gsl/randist/gausszig.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${gausszig}")
file(READ "${gausszig}" gaussian_source)
foreach(table ktab wtab ytab)
    string(REGEX MATCH "${table}\\[128\\][ \t\n]*=[ \t\n]*[{]([^}]+)[}]" match "${gaussian_source}")
    set(${table} "${CMAKE_MATCH_1}")
    string(REPLACE "," ";" values "${${table}}")
    list(LENGTH values length)
    if(NOT length EQUAL 128)
        message(FATAL_ERROR "Expected 128 values for ${table} in ${gausszig}")
    endif()
endforeach()
string(REGEX MATCH "#define[ \t]+PARAM_R[ \t]+([0-9.]+)" radius "${gaussian_source}")
set(tailStart "${CMAKE_MATCH_1}")
if(NOT tailStart)
    message(FATAL_ERROR "Expected PARAM_R in ${gausszig}")
endif()
configure_file(gpu/spatial/ziggurat.cuh.in gpu/spatial_ziggurat.h @ONLY)
