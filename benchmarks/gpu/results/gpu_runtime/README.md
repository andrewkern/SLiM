# Population size at runtime

One [CUDA executable](../../../../gpu/WF_LOOP.md#build-and-run) ran every WF
and nonWF comparison here. SLiM sets the population sizes through the
model. The fitness hook also handles variable candidate counts and
partial recalculation. The resident generation loop accelerates eligible
single-deme WF intervals. Migration, spatial interactions and nonWF
reproduction stay on the host.

## What changed

| Model over 140 ticks | Earlier GPU batches | Runtime GPU batches |
|---|---:|---:|
| Two demes that exchange sizes | 183 | 280 |
| Four demes, two temporarily reduced | 488 | 560 |
| Spatial nonWF at target N = 100,000 | 1 | 140 |

Each batch evaluates one deme at one tick. The
[earlier WF runs](../gpu_wf_fuzz/README.md) and
[spatial runs](../gpu_spatial/README.md) used size-specific executables. The
[new comparisons](runtime.csv) require one batch for every eligible
deme, including observations during size changes.

In all 76 [single-deme resize audits](coverage.csv), the new executable
kept more generations on the GPU. Across those audits, resident steps
rose from 2,628 to 3,884, an increase of 48%. We matched each audit to
its archived stock reference by model, seed and recording setting.
These totals measure coverage. Elapsed time appears below.

In the [recorded spatial replay](spatial.csv) at N = 100,000, seed 42,
the largest group contained 206,412 candidates. CUDA recomputed 88,207
to 103,206 phenotypes per tick. In 139 of the 140 ticks, some candidates
already had a valid phenotype. This replay checked coverage separately
from the [spatial timings](#spatial-nonwf-performance).

## Size changes in one simulation

Two models in the [runtime suite](../../../../tests/gpu/WF_EQUIVALENCE.md#testing-runtime-sizes)
hold each size for 12 ticks. One ordinary fitness batch seeds each
interval. CUDA handles the next 11 generations at that size. Both
models check that SLiM sees the right genomes, fitness and
random stream after the GPU releases the population.

| Diploid counts in order | Seed batches | Resident generations |
|---|---:|---:|
| 127 → 1,025 → 16,385 → 33,001 → 1,023 → 1,024 → 1 → 127 | 8 | 88 |
| 16,384 → 131,073 → 10,000 → 16,384 | 4 | 44 |

Counts stop at the final observation in `first()`. The suite also
covers scattered invalidations, changes to two and four demes, and
overlapping generations in a periodic 2D habitat. All 28 comparisons
passed in normal and audit modes with tree recording off and on.

A [third WF model](../../../../tests/gpu/wf_fluctuating.slim) takes no population
size argument. It draws a size from the SLiM random stream for each of
32 ticks, observes the last new population at tick 33 and runs the next
15 generations on the GPU. [All 12 runs](fluctuating.csv) at seeds 41,
42 and 7301 matched stock, spanning 191 to 38,252 diploids.

Seed 7301 exposed one uninitialized X coordinate in a nonspatial
individuals table. [Stock writes three coordinates](../../../../core/species.cpp)
even for that model. Its [release constructor](../../../../core/individual.cpp)
leaves them unset. All 12,464,940 coordinate
values in 814 archived nonspatial WF files we checked were zero. The [GPU constructor](../../../../core/individual.cpp)
now initializes all three fields at construction, before any script
assignments. The recorded case passed in both execution modes with
two different allocator fill patterns. The comparison still checks
all coordinates. A stock run containing uninitialized values other than
zero could differ.

The [eight-interval controls](controls.csv) matched stock with CUDA disabled,
fitness alone, filtered fitness, GPU parents without residency, automatic
graph depth, the older span scanner and host tree records. The nonresident
parent audit checked 579,843 pairs per recording setting.

## WF performance

We timed 5,000-tick [WF simulations](../../../../tests/gpu/wf_fuzz_models.py) with
selection and recombination. Each row covers 16 pairs on one A100. We
ran eight pairs on [CPU 157](timings.csv) and repeated them on
[CPU 33](timings_repeat.csv), where the host was less busy. Each series
repeated seeds 41 and 42 four times each. We alternated which GPU
executable ran first. Each process started fresh. The wall times in
seconds include startup and final tree output when enabled.

The arrows show the mean wall time for the
[old size-specific build](../gpu_wf_sparse/builds.csv) at `1a3cec56`,
then the new runtime build. The median change uses the percentage
difference within each pair. Negative values mean the new build finished
sooner. The last column divides the archived stock mean by the
[new build's mean across both series](wf_summary.csv).

| N | Trees | Stock | CPU 157, old → new | CPU 33, old → new | Median change | Stock / new |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | Off | 0.095 | 1.756 → 1.720 | 0.660 → 0.671 | -2.4% | 0.08× |
| 100 | On | 0.331 | 1.809 → 1.996 | 0.847 → 0.864 | +1.4% | 0.23× |
| 1,000 | Off | 0.958 | 1.935 → 1.771 | 0.942 → 0.937 | +0.0% | 0.71× |
| 1,000 | On | 3.473 | 2.281 → 2.268 | 1.266 → 1.268 | +0.5% | 1.96× |
| 10,000 | Off | 14.496 | 1.875 → 1.473 | 1.031 → 1.030 | -3.6% | 11.58× |
| 10,000 | On | 49.344 | 2.676 → 2.410 | 1.642 → 1.644 | -2.5% | 24.35× |
| 100,000 | Off | 485.453 | 4.578 → 4.463 | 2.903 → 2.933 | -1.1% | 131.27× |
| 100,000 | On | 898.975 | 8.196 → 8.251 | 5.376 → 5.846 | +3.7% | 127.54× |

At N = 100,000, mean elapsed time across the two series went from
3.74 to 3.70 seconds with recording off and from 6.79 to 7.05 seconds
with recording on. The recorded slowdown was 0.7% on CPU 157 and
8.7% on CPU 33, or 3.9% across both. Every timing run completed 4,999
resident generations after one ordinary fitness batch.

At N = 100 with recording on, the runtime build averaged 10.3% longer
in the first series and 2.1% longer in the second. Stock finished sooner
than either GPU build at this size. Load varied during both series.
The stock times come from [one archived run per seed](../gpu_wf_sparse/README.md).
Only the two GPU builds ran under matched conditions. The stock ratios
also reflect differences in system load.

## Spatial nonWF performance

We ran the [periodic 2D model](../../../../tests/gpu/nonwf_spatial.slim) for 140
ticks. Each row averages [two fresh GPU pairs](spatial_timings.csv),
one for each of seeds 41 and 42. Each pair ran on the same logical CPU
and GPU. We reversed order across seeds and recording settings. The
coverage diagnostics were disabled during timing. Every run matched
its archived stock output, including the tree tables when recorded.

| N | Trees | Stock (s) | Size-specific (s) | Runtime (s) | Time change | Stock / runtime |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | Off | 0.112 | 0.624 | 0.743 | +19.2% | 0.15× |
| 100 | On | 0.124 | 0.678 | 0.728 | +7.3% | 0.17× |
| 1,000 | Off | 1.133 | 2.358 | 2.477 | +5.1% | 0.46× |
| 1,000 | On | 1.232 | 2.470 | 2.534 | +2.6% | 0.49× |
| 10,000 | Off | 13.661 | 22.806 | 23.145 | +1.5% | 0.59× |
| 10,000 | On | 14.994 | 23.960 | 23.848 | -0.5% | 0.63× |
| 100,000 | Off | 289.841 | 284.219 | 290.198 | +2.1% | 1.00× |
| 100,000 | On | 321.634 | 340.178 | 368.207 | +8.2% | 0.87× |

At N = 100,000 the new implementation took 2.1% longer with recording
off and 8.2% longer with recording on than the earlier implementation.
Both seeds were slower at this size. The changes were +1.7% and +2.5%
off, and +11.2% and +5.6% on. The extra GPU fitness coverage did not
produce a speedup in this model. Mating, dispersal, local competition
and tree simplification still run on the CPU. With only two pairs per
setting and variable host load, these differences are uncertain.

The stock column uses the same eight [historical stock
times](../gpu_spatial/timings.csv) per setting as the
[original figure](../gpu_spatial/README.md). In the new CSV,
`stock_archive_s` is the mean of four runs per seed. `stock_s` is the
specific stock run used for output validation, repeat 3. Machine load
differed between the stock and GPU measurements. The two fresh GPU
columns are the more direct comparison for the cost of handling
variable population sizes.

The three smaller sizes and the 100,000-diploid run with seed 41 and
recording off used CPU 147 and GPU 0. The corresponding recorded pair
used CPU 218 and GPU 1. Seed 42 at 100,000 ran on CPU 100 and GPU 2.
The [full coverage check](spatial.csv) used CPU 96 and GPU 2.

## Validation

The [full WF suite](wf.csv) matched stock on all 2,866 comparisons
with identical settings and all 80 comparisons with padded stock
references. The 24 initial sizes ranged from 1 to 100,000. The suite
included 1,473 recorded comparisons and 183,486 individually
audited resident generations. The [fast suite](../../../../tests/gpu/WF_EQUIVALENCE.md#quick-start)
passed all 12 comparisons.

The comparison runner requires byte-identical stdout. For recorded
simulations it compares the encoded tskit tables in order, including metadata and
excluding provenance. The files can have different UUIDs. The 80 padded
comparisons are reported separately because [short chromosomes can crash
stock with padding disabled](../gpu_wf_fuzz/README.md#short-chromosomes).
Suites overlap, so their totals should not be added.

* The [nonWF suite](nonwf.csv) passed all 24 comparisons. Each simulation
  used 140 ordinary GPU batches.
* [Eight extra resize audits](resize.csv) started at N = 16,385, 100,000,
  131,073 and 200,003. All passed with tree recording off and on.
* The [standalone parent sampler](alias.csv) matched the bundled GSL
  for 15,179 weight vectors across 43 sizes from 1 to 1,000,003. The
  largest sampler test evaluated a table of weights in isolation.
* Compute Sanitizer reported no memory, initialization or synchronization
  errors in the recorded eight-interval test. The race check reported
  zero hazards on a recorded 127 → 1,025 → 128 run. With CUDA disabled,
  all 37,372 SLiM checks and 7,602 Eidos checks passed. All 23 tests of
  the comparison and spatial timing tools passed.

## Reproduce

Use a serial build with `-DSLIM_GPU_RUN_CACHE` and [build the GPU
executable once](../../../../gpu/WF_LOOP.md#build-and-run). These tests used
CUDA 12.2, A100 PCIe 80 GB GPUs, AMD EPYC 7742 CPUs and tskit 1.0.1.
The stock reference is SLiM 6.0.1 at `e32a30e7`. The SHA-256 digests identify the exact executables.

| Build | SHA-256 |
|---|---|
| Stock | `a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f` |
| Runtime GPU | `c9a0334ac139d55ff8640bf4bd48de34a48289f41d679d253f6c9eb8a984479e` |

The commands use local paths on the development host. In a fresh
checkout, set `stock` and `gpu` to the two executables and choose an
available CPU and GPU. The comparison suite saves missing references.
For the timing commands below, use `--save-stock` in place of
`--reuse-stock` with a new archive directory on the first run.

```sh
d=benchmarks/gpu
stock="$d/.stock-cache/slim"
gpu="build/gpu/slim_gpu"
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
for suite in fast runtime nonwf full; do
    python3 "tests/gpu/fuzz_wf.py" "$stock" "$gpu" "$out/$suite" \
        --suite "$suite" --stock-cache "$d/.stock-cache"
done
python3 "tests/gpu/fuzz_wf.py" "$stock" "$gpu" "$out/resize" \
    --scenario resident --population 16385 100000 131073 200003 \
    --start 9 --cases 1 --mode audit --timeout 900 --stock-cache "$d/.stock-cache"
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$out/spatial.csv" \
    --cpu 96 --record on --seeds 42 --diagnostics \
    --reuse-stock "$d/.stock-cache/spatial-scaling"
```

The timing example runs each model once per seed, size and recording
setting. For paired repeats use new output names and alternate which
GPU build runs first.

```sh
for n in 100 1000 10000 100000; do
    python3 "$d/end_to_end.py" "$stock" "$gpu" "$out/wf-$n.csv" \
        --population "$n" --cpu 157 --steps 5000 --seeds 41 42 \
        --resident-loop --require-records --reuse-stock "$d/.stock-cache/runs"
done
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$out/spatial-times.csv" \
    --cpu 96 --first-repeat 3 --seeds 41 42 \
    --reuse-stock "$d/.stock-cache/spatial-scaling"
```

For an individual example without an N parameter, the following command
prints batch sizes to standard error and writes the population to a file.

```sh
python3 "gpu/wf_loop.py" --trace-batches "$gpu" -s 7301 \
    -d RECORD=F "tests/gpu/wf_fluctuating.slim" > "$out/observations.txt"
```

For the standalone sampler, use the [build command](../gpu_wf_loop/README.md#reproduce)
once, then pass N as an argument. This example uses Bash.

```bash
while IFS=, read -r n _; do
    build/gpu/slim_gpu_check_alias --population "$n" --fuzz 64 35000
done < <(tail -n +2 "$d/results/gpu_runtime/alias.csv")
```
