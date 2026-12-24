# Where SLiM enters the GPU paths

The [CMake target](../SLiMGPU.cmake) controls which hooks compile.
The [runtime](../common/runtime.h) checks device availability. WF and
spatial loops share [model eligibility checks](eligibility.h).
Only the CUDA target includes these headers.

## Keeping the upstream interface

SLiM owns command parsing, usage and version text, diagnostics, Eidos
signatures and script execution. Keep the entry points shared. Put
accelerator policy and tracing in `gpu/`. In particular, avoid setting
process environment variables to turn on GPU stages. Eidos can launch
other programs that inherit them.

When updating to a new SLiM version, build both serial targets from the
same checkout. Run the [command-line checks](../../tests/gpu/WF_EQUIVALENCE.md#command-line-compatibility)
with the device hidden and available, then the paired model suites with an
independent stock build of that version. Use the upstream executable as the
reference for new options and errors. Keep private diagnostics in the
[developer tools](../wf_loop.py).

## Integration points

| SLiM source | Entry point and responsibility |
| --- | --- |
| [main.cpp](../../core/main.cpp) | `main` starts the [CUDA runtime](../batch.cu) after the syntax-check exit. The optional [spatial replicate stream](../spatial/spatial_replicates.h) starts it once per process. |
| [community.cpp](../../core/community.cpp) | `_RunOneTickWF` [restores deferred state](state.h) before scripts that can see it. [Size and migration events](../wf/deme_events.h) can run during demographic batches. `_RunOneTickNonWF` asks a [spatial tick](community.h) to handle stages 1 through 5. |
| [population.cpp](../../core/population.cpp) | [Resident WF entry](../wf/resident.inc) handles a complete cohort before the per-sex loop. [Parent draws](../wf/parents.inc), `HaplosomeCrossed` and the [tally hooks](population.h) handle ordinary generation paths. |
| [individual.cpp](../../core/individual.cpp) | `DemandPhenotype_SUBPOP` dispatches the [diploid merge](../fitness/hook.inc) after SLiM determines which values are stale. |
| [subpopulation.cpp](../../core/subpopulation.cpp) | `UpdateFitness` and `UpdateWFFitnessBuffers` consume [device fitness](../fitness/direct.inc) and [prepare the parent table](parent_table.h). `ReproduceSubpopulation` can batch [spatial reproduction](../spatial/spatial_reproduce.inc). |
| [interaction_type.cpp](../../core/interaction_type.cpp) | Periodic grids and [ordered range queries](../spatial/ordered/cache.h) use the snapshot from `evaluate()`. SLiM invalidates both caches. |
| [interaction_type.h](../../core/interaction_type.h) | The [spatial schedule](../spatial/spatial_schedule.h) reads the mating and density constraints and calls SLiM's k-d tree routines for exact nearest-male ties. |
| [log_file.cpp](../../core/log_file.cpp) | [Spatial columns](../spatial/spatial_log.h) answer supported reads and restore the cohort before unknown expressions. SLiM still writes the row. |
| [spatial_map.cpp](../../core/spatial_map.cpp), [Image](../../eidos/eidos_class_Image.cpp) | [Raster conversion](../spatial/raster.cu) handles large image channels and map matrices. [Large page hints](../common/large_pages.h) apply to large Eidos float and tree buffers. |
| [species.cpp](../../core/species.cpp) | `WF_GenerateOffspring` attempts the [demographic loop](../wf/demes.h) before visiting subpopulations separately. The [recorder dispatch](simplify.inc) and [table helpers](trees.h) handle sorting, simplified ancestry, deferred row counts and output. |

## State ownership

* **WF** — [The loop](../wf/wf_loop.h) can hold a cohort across ticks.
  A script that can read the population needs the current state. The
  hook flushes the generation and tree window and invalidates the inheritance
  map. A transition to ordinary reproduction also restores flat run lists.
  [Resize helpers](resize.h) update the changing sex boundary and new
  individuals and supply empty runs when SLiM changes its subdivision.
  The [deme layout](../wf/deme_layout.h) tracks parental ranges separately
  from the new generation. A split in `late()` needs the
  [previous generation's parent tables](parent_table.h). For recognized
  [splits](split.h) Eidos performs the sampling and CUDA appends the
  selected runs. A [terminal sample export](../wf/sample_export.h)
  can publish the last cohort without rebuilding unobserved haplosomes.
  The final weight checks still run at shutdown.
* **Spatial nonWF** — [The schedule](../spatial/spatial_schedule.h)
  checks the active callbacks and events. Supported read-only late events
  can [observe the cohort](../spatial/spatial_observe.h) directly. When
  an operation requires host objects, [the resident state](../spatial/spatial_host.h)
  restores them before SLiM resumes.
* **Tree recording** — [The tree window](../trees/window.cuh) can buffer
  several generations. The adaptive schedule counts virtual rows as well
  as materialized rows. Tree output must use the current live order and
  preserve node IDs and parent references. For large spatial exports
  [the writer](tree_output.h) can stream raw edge and index columns
  through tskit on Linux with glibc. Other exports materialize the
  columns before calling tskit.

The class-layout guards in [MutationRun](../../core/mutation_run.h),
[Haplosome](../../core/haplosome.h), [Individual](../../core/individual.h)
and [Species](../../core/species.h) must agree across every translation
unit in `slim_gpu`. Set these flags on the target. A global C++ flag would
also change the CPU build.

## Working on a hook

Keep device code in the corresponding feature directory. Prefer ordinary
functions for host logic. An `.inc` file can use a method's locals when
the entry point depends on a private template specialization or must
resume an existing loop. CMake tracks the included files as dependencies.

Use [parsed patterns](../common/eidos_pattern.h) for recognizable
operations. Bind local names with `bindVar`, validate scalar values
and object types, and require `done()` on every statement list.
Failed matches leave the bindings unchanged. Validate the complete
schedule before committing random draws. Check per-tick trait flags
only after SLiM has prepared trait calculations.

Run the [comparison harness](../../tests/gpu/WF_EQUIVALENCE.md) after
changes. Include both an eligible model and one that exits the GPU
path. Check the next random draws and recorded tables as well as the
printed population. The separate `SLIM_GPU_TIMING` build measures
individual stages and disables resident loops.
