# GPU-resident WF generations

The opt-in loop keeps the parent and child haplosomes, mutation lists,
allele counts, registry, fitness vector and sampling table on one GPU
between eligible WF ticks. It can also retain the current genealogy across
scheduled simplifications. The normal SLiM build and its defaults are unchanged.
See [measurements and validation](../results/gpu_wf_loop/README.md).

## Build and run

Start in the repository root with a serial Release build. The executable
specializes its arrays and launch sizes to one diploid population size.
The example targets an A100 with CUDA on PATH. Use `--nvcc` to specify
another compiler path. The build script generates instrumented copies of
the affected translation units in the output directory.

```sh
g=simd_benchmarks/wf_scaling/gpu
work=$(mktemp -d)
cmake -G "Unix Makefiles" -S . -B "$work/base" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS=-DSLIM_GPU_RUN_CACHE
cmake --build "$work/base" --target slim -j 12
python3 "$g/build.py" "$work/base" "$work/wf" --population 100000 --arch sm_80
export CUDA_VISIBLE_DEVICES=1
python3 "$g/wf_loop.py" "$work/wf/slim_gpu" -s 41 "$g/wf_example.slim"
python3 "$g/wf_loop.py" "$work/wf/slim_gpu" -s 41 \
    -d "TREE_PATH='$work/final.trees'" "$g/wf_example.slim"
```

The [example](wf_example.slim) defaults to 100,000 diploids and runs
5,000 ticks. Its final `first()` reads the completed generation after the
5,000th fitness update. Setting `TREE_PATH` enables tree recording.
Pass `-d N=10000` to use a 10,000-diploid build. For a custom script,
disable mutation-run experiments with
`initializeSLiMOptions(doMutationRunExperiments=F)` in `initialize()`.

[wf_loop.py](wf_loop.py) sets the CUDA feature flags for one process.
It clears inherited `SLIM_GPU*` settings so a previous diagnostic cannot
silently change the run. Pass launcher options before the executable and
SLiM options after it. `--loop-depth 1` through `--loop-depth 10` caps the
number of generations in a graph. The default is two. `--check-loop` and
`--check-trees` are expensive validation modes. The older `build.py --profile`
instruments individual host stages and disables loop entry. Use the
normal build and `end_to_end.py --tree-timing` for loop timings.

## What remains on the host

SLiM still controls ticks, scripts, mutation objects, the stock random
stream and tskit output. It prepares sparse event commands while CUDA
executes preceding generations. Variable-length samplers, mutation type
and effect draws still use SLiM's bundled implementations. Registry
retirement mirrors losses and fixations on the host. Site, derived-state
and mutation metadata remain host owned. This is a hybrid simulator.

The tested scope is one species, one hermaphroditic subpopulation, one
diploid autosome, one mutation run per haplosome and an implicit
multiplicative fitness trait with unit offset. The population must match
the compiled size. The current builder accepts 1 through 100,000 diploids.
The model must allow incidental selfing, use the ordinary crossover model,
stack mutations and convert fixed mutations to substitutions. Explicit
pedigree tracking, callbacks, scripted effect distributions, active
logging, migration, clonal reproduction and specified selfing fractions
exclude the resident loop. See [eligibility](parents.inc) and [event
guards](gametes.inc) for the exact checks.

The loop materializes the population before `first()`, `early()` and
`late()` scripts and resumes from a subsequent eligible fitness batch.
Frequent scripts reduce the benefit. Unsupported epochs can still use
the prior CUDA path or ordinary SLiM. A model that never enters the loop
can finish successfully. Check the counters to establish coverage.

## Device and host boundaries

1. [Entry](wf_step.inc) imports shared run ranges from the ordinary
   CUDA fitness batch and seeds the first sampling table with SLiM's
   final parent weights. Those weights include any scripted scaling.
2. [Draw planning](wf_draws.inc) uses a [CUDA lookahead](wf_events.cuh)
   over every possible PCG alignment. A span contains a PCG checkpoint
   and strand bits for up to 32 children. Single-event positions on a
   uniform map can be decoded on CUDA. Ambiguous cases and additional
   events use the original sampler at the original stream position.
3. Each [CUDA graph](wf_graph.cuh) selects parents, applies sparse
   [gamete edits](wf_edit.cuh), counts distinct runs and alleles, retires
   lost and fixed alleles, evaluates diploid fitness and builds the next
   parent table. Its kernels consume the preceding generation's device
   output. The graph has no host nodes or host transfers between steps.
4. The [sampling table](wf_alias.cuh) reproduces the bundled GSL's
   ordered binary64 sum and two stack-pop orders. At up to 1,024 diploids,
   one CUDA block fits both stacks in shared memory and one lane makes
   the ordered decisions. Larger populations use parallel prefix sums
   on exactly representable deficits and surpluses. Other distributions
   use the same serial subtractions on the GPU.
5. [Registry compaction](wf_registry.cuh) preserves SLiM's swap/pop order.
   [Retirement](wf_retire.inc) replays sparse changes at their original
   ticks. Fixed alleles act as identities until compaction removes them.
   The host defers ID reuse until those edits and all stack reads finish.
6. A group can queue up to ten ticks. Bounds on the run arena, registry
   growth, scheduled simplification and SLiM's optimization sweeps can
   shorten it. A group drain copies change masks, mutation stack replies
   and summary counters. The population stays resident through a drain.
   [Restoration](wf_restore.inc) rebuilds shared runs and fitness for host
   access and invalidates the old maps.
7. With recording enabled, [resident simplification](wf_record.inc)
   compacts parent links, propagates ancestry and retains node and edge
   columns on the GPU. Unsupported windows, including remembered samples,
   use the existing materialization path. Output always materializes the
   tables. This preserves SLiM's adaptive simplification schedule.

## Diagnostics

The `WF_LOOP` line on stderr reports cumulative counters before
`first()` events. [Report](wf_loop.py) names the fields in order.
`resident_steps` counts device generations and `longest_residency` counts
consecutive device generations between host restorations. `max_pending`
is the largest group before registry retirement and `longest_graph` is
the largest single graph launch. These measure different boundaries.
`serial_alias` counts tables that used sequential pairing on the device.
That includes every table at N ≤ 1,024 and the fallback at larger sizes.
`WF_POSITIONS` counts simple mutation and crossover positions decoded by
CUDA. `WF_RECORDS` counts resident simplifications and `WF_SIMPLIFY`
reports all CUDA successes and all simplification calls.

The [end-to-end runner](end_to_end.py) uses fresh processes, records
these counters in CSV and checks stdout and tree tables against stock.
It needs the Python `tskit` package. For a small regression test, build
an executable for 1,000 diploids and run the
[transition model](wf_transitions.slim) with ordinary stock SLiM at
`$stock`. Choose an available CPU number.

```sh
python3 "$g/build.py" "$work/base" "$work/small" --population 1000
python3 "$g/end_to_end.py" "$stock" "$work/small/slim_gpu" "$work/transitions.csv" \
    --cpu 54 --population 1000 --loop-transitions --check-trees --loop-depth 10
```

The transition test changes maps, size, selfing, fixation policy and
fitness scaling. It checks full population dumps across repeated exits
and re-entry. See the [test and timing commands](../results/gpu_wf_loop/README.md)
for larger models, saved stock runs and the standalone alias check.
