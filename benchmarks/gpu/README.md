# GPU benchmarks

Start with the [build guide](../../gpu/README.md) and the
[stock comparison harness](../../tests/gpu/WF_EQUIVALENCE.md).
Use the same serial stock executable, script, settings and seed for
every comparison. The tools validate archived input keys and outputs
outside the timed interval. Each standalone timing includes startup,
CUDA initialization, simulation, final output and shutdown.

## Results

* [Current speedups for WF, periodic and bounded spatial nonWF](results/gpu_wf_current/README.md)
* [Bounded spatial models from kr-colab, inputs and resident execution](results/spatial_standard/README.md)
* [Migrating populations, selection and whole human chromosome 21](results/gpu_migration/README.md)
* [Separate-sex WF and sex-specific dispersal in 2D](results/gpu_sexes/README.md)
* [Manual recipes and stdpopsim models](results/gpu_catalogs/README.md)
* [Spatial nonWF simulations and batches](results/gpu_spatial_loop/README.md)
* [Equivalence matrix](results/gpu_wf_fuzz/README.md) and [runtime sizes](results/gpu_runtime/README.md)
* [Paired GPU builds](results/gpu_runtime_tuning/README.md) and [resident WF profiles](results/gpu_wf_sparse/README.md)

## Time a simulation

Run from the repository root. Set `stock` to a serial reference
executable and choose an available logical CPU and GPU. The original
reference binary was built at `e32a30e7`. Changing the reference binary
changes the archive key. Keep its binary and results together.

```sh
d=benchmarks/gpu
cache="$d/.stock-cache"
stock="$cache/slim"
gpu=build/gpu/slim_gpu
out=$(mktemp -d)
cpu=17
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1

python3 "$d/end_to_end.py" "$stock" "$gpu" "$out/wf.csv" \
    --population 10000 --cpu "$cpu" --steps 5000 --seeds 41 42 \
    --resident-loop --require-full-fitness --require-records \
    --reuse-stock "$cache/runs"
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$out/spatial.csv" \
    --population 10000 --cpu "$cpu" --seeds 41 42 \
    --reuse-stock "$cache/spatial-scaling"
```

Both commands test recording off and on. On a new machine, supply your
own `stock` path and use `--save-stock` for the first run. Switch to
`--reuse-stock` to require existing references. The cache is local and
ignored by Git. If an earlier checkout has an archive under
`simd_benchmarks/wf_scaling/.stock-cache`, set `cache` to that directory.

For a change to the GPU implementation, [compare two builds](../../tests/gpu/WF_EQUIVALENCE.md#matched-timing-runs)
in alternating order with [compare_gpu_timings.py](compare_gpu_timings.py).
Use [the spatial guide](../../gpu/SPATIAL.md#verify-and-time) for independent
replicates in a single process. A batch pays for CUDA startup only once.

For separate sexes, add `--sexual weighted` or `--sexual neutral` to
`end_to_end.py`. Both select the resident loop and check its parent
sampler. Pass `--sexual` to `spatial_benchmark.py` for the model with
female reproduction and different dispersal distances for daughters
and sons. The [paired measurements](results/gpu_sexes/README.md) give
commands for all three runs.

## Profiling

Use `--tree-timing` or `--trace-batches` with
[the launcher](../../gpu/wf_loop.py) to see resident work. The
[CUPTI collector](../../gpu/WF_LOOP.md#device-activity) measures individual
kernels and transfers. Keep profiling and throughput measurements separate.

For the older single-generation pipeline, use a separate build directory.
`SLIM_GPU_TIMING` disables the resident loops and prints `STAGES`, `DETAIL`,
`PIPE` and `KERNEL`. `SLIM_GPU_GAMETES` adds mutation and breakpoint counts.

```sh
cmake -S . -B build/gpu-timing -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DSLIM_GPU_TIMING=ON -DSLIM_GPU_GAMETES=ON
cmake --build build/gpu-timing --target slim_gpu -j 12
python3 gpu/wf_loop.py build/gpu-timing/slim_gpu \
    -s 51 -d N=1000 -d BURN=20 -d STEPS=100 benchmarks/gpu/selection.slim \
    2>"$out/stages.log"
```

## Earlier experiments

The [history](history) and [results](results) directories preserve
measurements and experiment-specific commands. Use the cited revision
to reproduce an old executable. Revision `8133b588` contains the last
pre-reorganization layout and build script. Current builds use CMake.

| Topic | Notes and measurements |
| --- | --- |
| Fitness | [Filtering](history/FITNESS.md), [persistent runs](history/RESIDENT.md), [reference counts](results/gpu_run_counts/README.md) |
| Reproduction | [Inheritance](history/INHERITANCE.md), [parent draws](results/gpu_parent_draws/README.md), [sampling](history/PARENTS.md), [run gathering](history/TOKENS.md), [gametes](history/GAMETES.md), [resident edits](history/RESIDENT_EDITS.md) |
| Trees | [Recording](history/TREES.md), [tree windows](results/gpu_window/README.md), [mutation events](results/gpu_mutation_events/README.md), [site sorting](results/gpu_radix_sites/README.md), [ancestry](results/gpu_ancestry/README.md) |
| Profiling | [First profile](history/PROFILE.md), [pipeline](history/PIPELINE.md), [spatial reproduction](results/gpu_spatial_10k/README.md) |
| Timing | [End to end](history/END_TO_END.md), [fast pipeline](history/FAST.md), [100k fallback](results/gpu_100k/README.md), [stock archive](results/gpu_release/README.md) |
