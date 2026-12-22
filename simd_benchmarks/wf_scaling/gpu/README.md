# Experimental CUDA acceleration for SLiM

[Build once](WF_LOOP.md#build-and-run) and run the same `slim_gpu` executable
at any supported population size. The SLiM model determines the size of each
deme and can change it during a run. The [resident WF loop](WF_LOOP.md)
accelerates eligible periods between size changes. The [spatial nonWF
loop](SPATIAL.md) handles local mating, inheritance, crowding, survival and
tree recording for a periodic 2D habitat. Its population can change on
every tick. Other eligible fitness batches use each call's actual counts.
See the [WF speedups over stock](../results/gpu_wf_current/README.md)
and the [side-by-side WF and spatial figure](../results/gpu_wf_current/wf_spatial_speedup.svg)
for single simulations at 100 to 200,000 diploids with tree recording off and on.
For earlier measurements see the [profiles and paired timings](../results/gpu_runtime_tuning/README.md),
[runtime-size checks](../results/gpu_runtime/README.md) and
[earlier WF measurements](../results/gpu_wf_sparse/README.md).

Use [the comparison harness](WF_EQUIVALENCE.md) after changes to the GPU
build. The `--fast` preset runs 12 comparisons at N = 1,000. Use
`--suite runtime` to exercise resizing and variable candidate counts.
The [full results](../results/gpu_wf_fuzz/README.md) also cover
[two migrating populations](wf_two_pop.slim), [three to five demes](wf_multi_pop.slim),
and leaving and re-entering the resident loop. The separate `--suite nonwf`
checks [overlapping generations](nonwf_overlap.slim) and a
[2D spatial habitat](nonwf_spatial.slim) with local mating and dispersal.
Use `--suite spatial` for 112 comparisons of resident ticks, host handoffs
and unsupported callbacks. See the [spatial timings](../results/gpu_spatial_loop/README.md)
for single simulations and batches of independent seeds. The
[earlier speedup figure and spatial timings](../results/gpu_spatial/README.md)
compare both WF and 2D nonWF simulations with stock SLiM at 100 to 100,000
diploids, with tree recording off and on.

See the [GPU mutation-run reference counts and timings](../results/gpu_run_counts/README.md).

See the [CUDA parent draws and 100k timings](../results/gpu_parent_draws/README.md).

See the [GPU parent lookup and reproduction results](../results/gpu_reproduction/README.md).

See the [GPU ancestry scheduler and 100k timings](../results/gpu_ancestry/README.md).

See the [CUDA site sort and 100k simplification results](../results/gpu_radix_sites/README.md).

See the [batched mutation recorder and matched 100k timings](../results/gpu_mutation_events/README.md).

See the [buffered WF tree recorder and 100k results](../results/gpu_window/README.md).

See the [100,000-diploid fallback investigation](../results/gpu_100k/README.md).

See the [1543fcb8 timing results and stock archive instructions](../results/gpu_release/README.md).

See [CUDA tree recording and WF simplification](TREES.md) for the recording benchmarks.
See [fresh simulations with and without tree recording](END_TO_END.md)
and the [fast resident WF pipeline](FAST.md) for matched stock comparisons.

This builds a local benchmark executable, leaving the normal CMake targets
free of CUDA dependencies. The build script inserts [hook.inc](hook.inc)
into a temporary copy of the subpopulation phenotype loop. It reuses the
other objects and compiler flags from a current serial Linux Release build
with Unix Makefiles. Tested with GCC 11.4, CUDA 12.2 and an A100 PCIe 80 GB.

See [persistent run storage and GPU reference tallying](RESIDENT.md)
for the second experiment, its additional build flag and measurements.

See the [current pipeline profile](PIPELINE.md) and [earlier GPU-only profile](PROFILE.md).

See the [GPU fitness filtering experiment](FITNESS.md) and the opt-in
[inheritance map experiment](INHERITANCE.md).
See [batched parent sampling](PARENTS.md) and [GPU gathering of inherited runs](TOKENS.md) for the latest benchmarks.
See [GPU gamete construction and deferred installation](GAMETES.md) for the four-way comparison.
See [keeping edited mutation lists on the GPU](RESIDENT_EDITS.md) for the next comparison.

## Scope

The experimental hooks assume serial execution. The fitness hook expects
a complete mutation registry at evaluation, one diploid autosome, one
multiplicative trait, no active mutation-effect callbacks and 32-bit
positions. It recalculates only the individuals marked by SLiM and leaves
valid cached phenotypes untouched. The filtered path expects one mutation
run per haplosome. The original unfiltered path supports up to 16.
The highest mutation index must be below 2²⁰ at entry, and at most two
million new mutation indices can be staged per fitness batch. Unsupported
batches use SLiM's CPU implementation. The [resident loop](WF_LOOP.md#what-remains-on-the-host)
has additional eligibility checks. The tested scenarios cover a subset
of SLiM's model configurations.

In the original fitness-only configuration, each tick the host refreshes a mutation table indexed by SLiM mutation
index, packs nonneutral index lists once per cached run, and sends offsets
for each diploid. Hash collisions cause extra copies. A CUDA thread per
individual multiplies effects in order, checks mutation identity within
same-position groups, and returns one double. The CPU handles offspring,
bookkeeping, callbacks and random draws. In the original configuration only the buffers persist across
generations. Unset both environment variables to disable the hook.
Setting SLIM_GPU_VERIFY also recalculates each eligible phenotype on the CPU
and aborts on a bit mismatch. Verification is excluded from performance data.

## Reproduce

Start at the repository root. The replay tools accept two CPU binaries
for historical comparisons. Both slots below use the stock CPU algorithm.
The second slot, labeled `optimized` in historical CSVs, uses the CPU
executable from the build with GPU run handles enabled.
Select available hardware for the two example CPU numbers and GPU index.

```sh
d=simd_benchmarks/wf_scaling
export CUDA_VISIBLE_DEVICES=1
work=$(mktemp -d)
cmake -G "Unix Makefiles" -S . -B "$work/base" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/base" --target slim -j 12
cmake -G "Unix Makefiles" -S . -B "$work/resident" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-DSLIM_GPU_RUN_CACHE
cmake --build "$work/resident" --target slim -j 12
python3 "$d/gpu/build.py" "$work/base" "$work/cuda" --nvcc nvcc --arch sm_80
a="$work/base/slim"
i="$work/resident/slim"
g="$work/cuda/slim_gpu"
SLIM_GPU=1 SLIM_GPU_VERIFY=1 python3 "$d/validate_merge.py" "$a" "$g"
python3 "$d/gpu/snapshots.py" "$a" "$i" "$work"
python3 "$d/gpu/replay.py" "$a" "$i" "$g" "$work" "$work/compact_2n.csv" --cpu 55
python3 "$d/gpu/replay.py" "$a" "$i" "$g" "$work" "$work/compact_8n.csv" --cpu 55 --late
SLIM_GPU=1 taskset -c 29 "$g" -s 51 "$d/long.slim" > "$work/gpu.log" 2> "$work/cost.log"
taskset -c 29 "$i" -s 51 "$d/long.slim" > "$work/cpu.log"
python3 "$d/gpu/summary.py" "$work"/compact_*.csv --continuous "$work/cpu.log" "$work/gpu.log" "$work/continuous.csv"
```

The replay script restores each snapshot in a late event, resets the seed,
and disables mutation-run experiments. It requires a complete set of 400
timed GPU batches following the initialization batch and checks final counts
and the next random variate. The continuous run includes initialization and
normal mutation-run tuning. Check the diagnostic batch progression in
`cost.log` for CPU fallbacks.
