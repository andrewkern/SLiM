# Keep the relative paths used by the source-tree scripts and models.
set(WF_TOOL_DIR "share/slim/wf-equivalence")
set(WF_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")
install(PROGRAMS "${WF_SOURCE_DIR}/slim-wf-compare"
        DESTINATION bin COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES "${WF_SOURCE_DIR}/../selection.slim"
              "${WF_SOURCE_DIR}/WF_EQUIVALENCE.md"
              "${WF_SOURCE_DIR}/requirements-wf.txt"
        DESTINATION "${WF_TOOL_DIR}" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)
install(FILES "${WF_SOURCE_DIR}/fuzz_wf.py"
              "${WF_SOURCE_DIR}/wf_suites.py"
              "${WF_SOURCE_DIR}/wf_fuzz_models.py"
              "${WF_SOURCE_DIR}/wf_fluctuating.slim"
              "${WF_SOURCE_DIR}/wf_two_pop.slim"
              "${WF_SOURCE_DIR}/wf_multi_pop.slim"
              "${WF_SOURCE_DIR}/nonwf_overlap.slim"
              "${WF_SOURCE_DIR}/nonwf_spatial.slim"
              "${WF_SOURCE_DIR}/spatial_queries.slim"
              "${WF_SOURCE_DIR}/check_spatial_queries.py"
              "${WF_SOURCE_DIR}/spatial_benchmark.py"
              "${WF_SOURCE_DIR}/spatial_cases.py"
              "${WF_SOURCE_DIR}/spatial_replicates.py"
              "${WF_SOURCE_DIR}/spatial_summary.py"
              "${WF_SOURCE_DIR}/SPATIAL.md"
              "${WF_SOURCE_DIR}/compare_gpu_timings.py"
              "${WF_SOURCE_DIR}/check_wf_models.py"
              "${WF_SOURCE_DIR}/stock_cache.py"
              "${WF_SOURCE_DIR}/wf_loop.py"
        DESTINATION "${WF_TOOL_DIR}/gpu" COMPONENT wf-equivalence EXCLUDE_FROM_ALL)

option(TEST_WF_EQUIVALENCE "Register the WF comparison harness tests with CTest" OFF)
if(TEST_WF_EQUIVALENCE)
  find_program(WF_PYTHON python3)
  if(NOT WF_PYTHON)
    message(FATAL_ERROR "TEST_WF_EQUIVALENCE requires Python 3")
  endif()
  add_test(NAME testWFEquivalence COMMAND "${WF_PYTHON}" "${WF_SOURCE_DIR}/test_wf_equivalence.py")
  add_test(NAME testSpatialLoop COMMAND "${WF_PYTHON}" "${WF_SOURCE_DIR}/test_spatial_loop.py")
endif()
