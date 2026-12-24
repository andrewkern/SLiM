# Mirror the relative paths of launchers, models and benchmarks. The harness
# can be installed from a CPU-only checkout without configuring CUDA.
set(WF_TOOL_DIR "share/slim/wf-equivalence")
install(PROGRAMS tests/gpu/slim-wf-compare
        DESTINATION bin COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES tests/gpu/WF_EQUIVALENCE.md tests/gpu/requirements-wf.txt
              tests/gpu/fuzz_wf.py tests/gpu/wf_suites.py tests/gpu/wf_fuzz_models.py
              tests/gpu/wf_fluctuating.slim tests/gpu/wf_two_pop.slim tests/gpu/wf_multi_pop.slim
              tests/gpu/nonwf_overlap.slim tests/gpu/nonwf_spatial.slim tests/gpu/nonwf_bounded.slim
              tests/gpu/wf_transitions.slim
              tests/gpu/nonwf_sexual.slim tests/gpu/wf_sexual.slim tests/gpu/sex_cases.py
              tests/gpu/check_sex_boundaries.py tests/gpu/check_cli.py
              tests/gpu/spatial_queries.slim tests/gpu/check_spatial_queries.py
              tests/gpu/spatial_cases.py tests/gpu/check_wf_models.py tests/gpu/stock_cache.py
              tests/gpu/validate_merge.py tests/gpu/verify_gametes.py
              tests/gpu/verify_parents.py tests/gpu/verify_resident.py
              tests/gpu/catalog_common.py tests/gpu/tree_compare.py
              tests/gpu/recipe_suite.py tests/gpu/recipe_python.py tests/gpu/recipe_inputs.py
              tests/gpu/requirements-recipes.txt tests/gpu/RECIPES.md
              tests/gpu/stdpopsim_suite.py tests/gpu/stdpopsim_cases.py tests/gpu/stdpopsim_worker.py
              tests/gpu/configure_stdpopsim.py tests/gpu/stdpopsim_slim6.patch
              tests/gpu/requirements-stdpopsim.txt tests/gpu/STDPOPSIM.md
        DESTINATION "${WF_TOOL_DIR}/tests/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(DIRECTORY QtSLiM/recipes
        DESTINATION "${WF_TOOL_DIR}/QtSLiM" COMPONENT wf-equivalence EXCLUDE_FROM_ALL
        FILES_MATCHING PATTERN "*.txt" PATTERN "*.py")
install(FILES gpu/wf_loop.py gpu/spatial_replicates.py gpu/wf_example.slim gpu/SPATIAL.md gpu/WF_LOOP.md
        DESTINATION "${WF_TOOL_DIR}/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES benchmarks/gpu/selection.slim benchmarks/gpu/end_to_end.py
              benchmarks/gpu/spatial_benchmark.py benchmarks/gpu/spatial_summary.py
              benchmarks/gpu/spatial_standard.py
              benchmarks/gpu/compare_gpu_timings.py benchmarks/gpu/recipe_census.py
        DESTINATION "${WF_TOOL_DIR}/benchmarks/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)

option(TEST_WF_EQUIVALENCE "Register the WF comparison harness tests with CTest" OFF)
if(TEST_WF_EQUIVALENCE)
  find_program(WF_PYTHON python3)
  if(NOT WF_PYTHON)
    message(FATAL_ERROR "TEST_WF_EQUIVALENCE requires Python 3")
  endif()
  add_test(NAME testWFEquivalence COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_wf_equivalence.py")
  add_test(NAME testRecipeEquivalence COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_recipe_suite.py")
  add_test(NAME testStdpopsimEquivalence COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_stdpopsim_suite.py")
  add_test(NAME testSpatialLoop COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/test_spatial_loop.py")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_VERSION VERSION_LESS "3.15")
    add_test(NAME testWFInstall COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_install.py"
             "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}")
  endif()
endif()

# Configuring on a build host does not require access to a CUDA device.
if(BUILD_SLIM_GPU)
  option(TEST_SLIM_GPU "Build and run the on-device CUDA checks with CTest" OFF)
  if(TEST_WF_EQUIVALENCE AND NOT SLIM_GPU_TIMING AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(wf_cli_check "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_cli.py"
        "$<TARGET_FILE:${TARGET_NAME_SLIM}>" "$<TARGET_FILE:slim_gpu>")
    add_test(NAME testGPUCommandLineCPU COMMAND ${wf_cli_check}
             --install "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}")
    add_test(NAME testGPUSLiM COMMAND slim_gpu -testSLiM)
    add_test(NAME testGPUEidos COMMAND slim_gpu -testEidos)
    # Both -testSLiM processes read and write tempdir()/slim_trees_test.trees.
    set_tests_properties(testSLiM testGPUSLiM PROPERTIES RESOURCE_LOCK slim_tree_test)
    if(TEST_SLIM_GPU)
      add_test(NAME testGPUCommandLine COMMAND ${wf_cli_check} --device)
      add_test(NAME testGPUSexBoundaries COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_sex_boundaries.py"
               "$<TARGET_FILE:${TARGET_NAME_SLIM}>" "$<TARGET_FILE:slim_gpu>")
      set_tests_properties(testGPUCommandLine testGPUSexBoundaries PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device)
      if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(resident_suites sex tally)
        if(SIMD_TIER_FLAGS_X86)
          list(APPEND resident_suites bounded)
        endif()
        foreach(suite IN LISTS resident_suites)
          add_test(NAME testGPUResident_${suite} COMMAND "${WF_PYTHON}" "${CMAKE_CURRENT_LIST_DIR}/check_resident.py"
                   "$<TARGET_FILE:${TARGET_NAME_SLIM}>" "$<TARGET_FILE:slim_gpu>" ${suite})
          set_tests_properties(testGPUResident_${suite} PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device SKIP_RETURN_CODE 77)
        endforeach()
      endif()
    endif()
  endif()
  if(TEST_SLIM_GPU)
    set_target_properties(slim_gpu_check_alias slim_gpu_check_spatial_format slim_gpu_check_spatial_order slim_gpu_check_product
                          PROPERTIES EXCLUDE_FROM_ALL FALSE)
    foreach(n 100 1025 10000 100000)
      add_test(NAME testGPUAlias${n} COMMAND slim_gpu_check_alias --population ${n} --fuzz 64 35000)
      set_tests_properties(testGPUAlias${n} PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device)
    endforeach()
    add_test(NAME testGPUSpatialFormat COMMAND slim_gpu_check_spatial_format)
    add_test(NAME testGPUSpatialOrder COMMAND slim_gpu_check_spatial_order)
    add_test(NAME testGPUWFProduct COMMAND slim_gpu_check_product)
    set_tests_properties(testGPUSpatialFormat testGPUSpatialOrder testGPUWFProduct PROPERTIES LABELS gpu RESOURCE_LOCK cuda_device)
  endif()
endif()
