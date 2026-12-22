# Mirror the relative paths of launchers, models and benchmarks. The harness
# can be installed from a CPU-only checkout without configuring CUDA.
set(WF_TOOL_DIR "share/slim/wf-equivalence")
install(PROGRAMS tests/gpu/slim-wf-compare
        DESTINATION bin COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES tests/gpu/WF_EQUIVALENCE.md tests/gpu/requirements-wf.txt
              tests/gpu/fuzz_wf.py tests/gpu/wf_suites.py tests/gpu/wf_fuzz_models.py
              tests/gpu/wf_fluctuating.slim tests/gpu/wf_two_pop.slim tests/gpu/wf_multi_pop.slim
              tests/gpu/nonwf_overlap.slim tests/gpu/nonwf_spatial.slim tests/gpu/wf_transitions.slim
              tests/gpu/spatial_queries.slim tests/gpu/check_spatial_queries.py
              tests/gpu/spatial_cases.py tests/gpu/check_wf_models.py tests/gpu/stock_cache.py
              tests/gpu/validate_merge.py tests/gpu/verify_gametes.py
              tests/gpu/verify_parents.py tests/gpu/verify_resident.py
        DESTINATION "${WF_TOOL_DIR}/tests/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES gpu/wf_loop.py gpu/spatial_replicates.py gpu/wf_example.slim gpu/SPATIAL.md gpu/WF_LOOP.md
        DESTINATION "${WF_TOOL_DIR}/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES benchmarks/gpu/selection.slim benchmarks/gpu/end_to_end.py
              benchmarks/gpu/spatial_benchmark.py benchmarks/gpu/spatial_summary.py
              benchmarks/gpu/compare_gpu_timings.py
        DESTINATION "${WF_TOOL_DIR}/benchmarks/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)

option(TEST_WF_EQUIVALENCE "Register the WF comparison harness tests with CTest" OFF)
if(TEST_WF_EQUIVALENCE)
  find_program(WF_PYTHON python3)
  if(NOT WF_PYTHON)
    message(FATAL_ERROR "TEST_WF_EQUIVALENCE requires Python 3")
  endif()
  add_test(NAME testWFEquivalence COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_wf_equivalence.py")
  add_test(NAME testSpatialLoop COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_spatial_loop.py")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_VERSION VERSION_LESS "3.15")
    add_test(NAME testWFInstall COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_install.py"
             "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}")
  endif()
endif()

# Configuring on a build host does not require access to a CUDA device.
if(BUILD_SLIM_GPU)
  option(TEST_SLIM_GPU "Build and run the on-device CUDA checks with CTest" OFF)
  if(TEST_SLIM_GPU)
    set_target_properties(slim_gpu_check_alias slim_gpu_check_spatial_format
                          PROPERTIES EXCLUDE_FROM_ALL FALSE)
    foreach(n 100 1025 10000 100000)
      add_test(NAME testGPUAlias${n} COMMAND slim_gpu_check_alias --population ${n} --fuzz 64 35000)
      set_tests_properties(testGPUAlias${n} PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device)
    endforeach()
    add_test(NAME testGPUSpatialFormat COMMAND slim_gpu_check_spatial_format)
    set_tests_properties(testGPUSpatialFormat PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device)
  endif()
endif()
