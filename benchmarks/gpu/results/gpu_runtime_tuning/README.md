# Timing the runtime-size GPU build

At 100,000 diploids with tree recording, the tuned executable finished
the 5,000-tick WF example in **5.783 seconds**. The N-specific build took
5.791 seconds and the previous runtime build took 6.054 seconds.
The 4.6% penalty for choosing the cohort size at runtime has effectively
disappeared. Compared with the N-specific build, the tuned mean was 0.1%
faster with recording and 0.4% slower without it. Median paired changes
favored the tuned build by 1.2% and 0.1% respectively.

At the same target N, the periodic 2D nonWF example finished **4.23× faster**
than its N-specific build with recording and **4.57× faster** without it.

The same [tuned executable](../../../../gpu/WF_LOOP.md) ran every size in both
models. The N-specific column uses [archived binaries](../gpu_wf_sparse/builds.csv)
from `1a3cec56`. Runtime is the previous single executable at `16fa95d8`.
All three columns are mean wall times in seconds, including startup,
final output and exit. Change compares the tuned mean with the N-specific
mean. Median compares the two times within each matched group first.
Negative percentages mean shorter runs. Stock speedups use archived
reference timings from different runs on the same machine.

## WF with selection and recombination

| N | Trees | N-specific | Runtime | Tuned | Change | Median | Stock / tuned |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 100 | Off | 0.636 | 0.646 | 0.616 | -3.1% | -3.3% | 0.15× |
| 100 | On | 0.827 | 0.833 | 0.812 | -1.9% | -2.2% | 0.41× |
| 1,000 | Off | 0.945 | 0.956 | 0.927 | -1.9% | -2.6% | 1.03× |
| 1,000 | On | 1.291 | 1.304 | 1.268 | -1.8% | -1.9% | 2.74× |
| 10,000 | Off | 0.980 | 0.993 | 0.981 | +0.1% | +0.6% | 14.77× |
| 10,000 | On | 1.585 | 1.619 | 1.587 | +0.1% | +0.6% | 31.08× |
| 100,000 | Off | 2.996 | 3.015 | 3.008 | +0.4% | -0.1% | 161.37× |
| 100,000 | On | 5.791 | 6.054 | 5.783 | -0.1% | -1.2% | 155.46× |

Each row covers 24 groups of three fresh processes. Each process completed
4,999 resident steps after one ordinary GPU fitness batch. The
[full timing data](timings.csv) include all runs, execution order and CPU
time. The [per-series results](series.csv) show variation between CPUs.
At N = 100,000 the tuned binary beat the N-specific binary in 13 of 24
groups without recording and 19 of 24 with recording. Treat differences
of a few percent cautiously on this shared host. At 100,000 the two
series had recorded mean changes of −1.4% and +0.9% relative to the
N-specific build. The paired medians were −1.2% and −1.1%.

### Where the time went

The first uninstrumented 100,000-diploid comparison showed a 1.7%
recorded slowdown in six pairs. The [previous experiment](../gpu_runtime/README.md#wf-performance)
had measured 3.9%. In the initial recorded profile, the inclusive
`parents` stage rose from 2.370 to 2.608 seconds. It includes drawing
events, entering the generation graph and opening tree windows.
The summed durations of CUDA kernels and copies increased by
21 ms. The runtime build spent 5.87% of sampled user cycles in
`Population::EvolveSubpopulation` itself and another 0.96% in
`inheritance`, up from 3.08% and 0.00% in the N-specific build. The percentages
include inlined work and exclude calls to other functions.

The [window code](../../../../gpu/trees/window_begin.inc) was looking up cohort size
repeatedly and materializing consecutive node and pedigree IDs. It now
keeps explicit IDs for imported individuals and computes consecutive IDs
when needed after resident simplification. The [graph](../../../../gpu/wf/wf_graph.cuh)
captures the current size in kernel parameters. A size change invalidates
the graph, even if capacity can be reused. One upload carries the
descriptors and variable-length arrays for a whole graph. Mean host-to-device
copy count with recording fell from 11,290 to 6,291 per run. The total
volume stayed at 947.3 MB. Combining transfers saves calls while
moving the same data.

In the tuned build, sparse event handling accounted for
41.5% of sampled user cycles without trees and
23.8% with trees. In the recorded profile,
`parents` fell from 3.117 to 2.870 seconds. The N-specific build took
2.918 seconds in that stage. Of the tuned time, 1.812 seconds went
to `draws`. Resident simplification and recording averaged 1.664 seconds
in `resident_records`. The table shows selected CUDA activities
in milliseconds per recorded simulation.

| CUDA activity | N-specific | Runtime | Tuned |
|:---|---:|---:|---:|
| Diploid fitness | 527.8 | 529.2 | 525.5 |
| Warp ancestry sweep | 509.1 | 508.5 | 508.7 |
| Allele tally | 312.8 | 310.1 | 311.3 |
| Run histogram | 214.4 | 219.7 | 213.2 |
| Ordered sum of fitness | 162.7 | 169.0 | 168.9 |
| Host to device copies | 90.0 | 83.3 | 79.5 |
| Device to host copies | 77.2 | 77.4 | 77.2 |

The [CPU percentages](cpu.csv) use `perf` cycles in user mode, weighted
by sample period. They include driver work. The [stage timers](stages.csv)
are nested. [CUPTI activity](activities.csv) sums concurrent kernels
and copies, including operations inside graphs. These durations overlap.
We kept profiling separate from all wall-clock comparisons. Compare
times within each profiling series. Absolute times varied with host load
between the initial and final series.

### Startup and the generation loop

The [diagnostic replay](phases.csv) timestamps two existing markers on
stderr. Startup ends after the first GPU batch. The loop interval ends
at the final `WF_LOOP` marker. Exit includes the final script and output.
The table gives means in milliseconds across 12 groups at each setting.
We ran this replay separately from the validation sweeps. Across 216
processes, time to the first batch averaged 398 ms with a standard
deviation of 56 ms. In an [earlier replay](phases_during_validation.csv)
alongside validation on other GPUs, it averaged 825 ms with a standard
deviation of 373 ms.
The [individual diagnostic timings](phase_runs.csv) include startup,
the loop interval and exit for each of the three builds.

| N | Trees | Tuned startup | N-specific loop | Runtime loop | Tuned loop | Tuned exit |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | Off | 366 | 243 | 253 | 211 | 154 |
| 100 | On | 368 | 484 | 484 | 458 | 161 |
| 1,000 | Off | 413 | 541 | 526 | 495 | 152 |
| 1,000 | On | 373 | 937 | 945 | 876 | 173 |
| 10,000 | Off | 428 | 576 | 678 | 581 | 184 |
| 10,000 | On | 432 | 1392 | 1326 | 1360 | 281 |

At N = 10,000, the median paired difference in the loop interval was
−4.8 ms without recording and +2.6 ms with recording. For comparison,
the middle half of startup differences spanned −11.0 to +33.6 ms without
recording and −40.5 to +9.0 ms with it. The small mean gap at this size
in the main comparison cannot be attributed reliably to one phase.

For N up to 1,024, a graph now groups up to five generations. The
[sampler](../../../../gpu/wf/wf_alias.cuh) unrolls four dependent stack operations
at a time, retaining GSL's pop order and binary64 arithmetic. It
shortened the loop in 21 of 24 [N = 1,000 diagnostic pairs](sampler.csv).
In 16 separate wall-time pairs per setting, its median change was
−2.2% without recording and −3.0% with it. The unrecorded mean changed by
+1 ms. Startup and exit can outweigh small loop changes. Stock remains
faster for very small simulations.

## Spatial nonWF with overlapping generations

| Target N | Trees | N-specific | Runtime | Tuned | Change | Median | Stock / tuned |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 100 | Off | 0.514 | 0.533 | 0.483 | -6.1% | -6.2% | 0.23× |
| 100 | On | 0.511 | 0.533 | 0.488 | -4.6% | -4.6% | 0.25× |
| 1,000 | Off | 1.969 | 1.980 | 0.733 | -62.8% | -62.4% | 1.55× |
| 1,000 | On | 1.973 | 2.158 | 0.882 | -55.3% | -55.3% | 1.40× |
| 10,000 | Off | 18.111 | 19.006 | 4.213 | -76.7% | -76.7% | 3.24× |
| 10,000 | On | 19.382 | 18.941 | 4.726 | -75.6% | -75.6% | 3.17× |
| 100,000 | Off | 253.545 | 259.455 | 55.539 | -78.1% | -78.1% | 5.22× |
| 100,000 | On | 265.194 | 268.984 | 62.693 | -76.4% | -76.4% | 5.13× |

The [model](../../../../tests/gpu/nonwf_spatial.slim) runs for 140 ticks. The number
of adults and newborns varies. Each row has two groups of three builds,
one per seed. We reversed the order between seeds and recording settings.

In the previous runtime build, k-d tree median selection, unit-strength
density queries and single-neighbor searches accounted for 70.0% of
sampled user cycles with recording and 73.7% without it. The [periodic grid](../../../../gpu/spatial/spatial.cuh)
now computes counts and nearest neighbors in two kernels per snapshot.
It serves repeated queries from the positions frozen by `evaluate()`.
In the recorded 100,000 run the two kernels took 115.3 ms summed
over 279 grid builds. SLiM still handles the reproduction script,
offspring construction, dispersal and survival. The reproduction callback
and crossed-offspring functions accounted for 8.7% and 9.6% of sampled
user cycles respectively.

The grid applies to a [restricted set of periodic 2D queries](../../../../gpu/WF_LOOP.md#periodic-2d-interactions).
Exact distance ties defer to SLiM's traversal order. Non-unit strengths
and partial receiver lists use the original density calculation.
Interaction callbacks and unsupported geometries also keep the
original query paths. These speedups apply to this particular model
and density. Other nonWF models may spend little time on these queries.

## Development measurements

[Individual trials](trials.csv) used the same scripts, seeds and stock
checks. They ran at different times and system loads. Compare each row
within its pair of builds. The measured savings are not additive.

* `initial` compares the N-specific and previous runtime builds.
  `cache_cohort_size` moved repeated size lookups out of the tree-window
  loop. In eight recorded 100,000 pairs it reduced mean time by 5.3%.
  `cache_and_capture` also passed the size directly to graph kernels.
* `implicit_ids` added the consecutive-ID representation and cached
  widths at the restoration and site-writing boundaries. At 100,000,
  mean time fell 5.9% in eight pairs. In the six where the other hardware
  thread on the same core differed by less than ten percentage points
  of busy time, the reduction was 2.1%.
* `single_upload` combined input transfers with graph depth held fixed.
  Its largest mean improvement was 1.4% at 100 diploids. `depth_5`
  then compared five steps with two at the two smallest sizes.
* `split_candidates`, `parallel_sampler` and `early_replies` tested
  separating simple events, using the large-cohort sampler at 1,000,
  and issuing reply copies earlier. We dropped all three. The alternative
  sampler increased wall time by 29–38% at 1,000.
* `grid` compares the N-specific build with the first version of the
  combined density and nearest-neighbor grid. In the two 100,000 pairs,
  mean times fell from 260.87 to 55.81 seconds without recording and
  from 263.64 to 73.20 with it.

The [preceding complete comparison](before_unroll.csv) and its
[measurements](before_unroll_pairs.csv) used the same four sizes,
two CPUs and seeds as the final WF comparison. The last change only
affected the small sampler. Across those earlier 24 triples at 100,000,
recorded means were 6.88, 7.11 and 6.77 seconds for the N-specific,
runtime and revised builds respectively. The differences in absolute
time between series show the sensitivity to machine load.

## Validation

Each timing used the archived stock script, command-line arguments and
seed. We verified stdout bytes, including the random stream probes,
and compared the tskit tables with encoded metadata and row order intact.
Only provenance was excluded from the table comparison. The WF model
also reports every final cached fitness value. The spatial model reports
ordered coordinates and demographic observations.

[Validation totals](validation.csv) and the [WF sweep by size](wf.csv)
cover the same tuned binary. All 2,946 comparisons in the full suite
passed across 24 population sizes. Of those, 1,473 included tree recording.
There were 2,866 identical-settings comparisons. The remaining 80 used
[stock's default mutation-run padding](../../../../tests/gpu/WF_EQUIVALENCE.md#choose-coverage)
to avoid a known short-chromosome stock crash. The fast, runtime and
nonWF suites overlap other checks, so their counts should be read
separately. Resizing tests reached 200,003 diploids. The standalone
parent sampler reproduced all 15,179 GSL tables at 43 sizes.

The [spatial query test](../../../../tests/gpu/spatial_queries.slim) covered ties,
seams, exact cutoffs, repeated and reordered receivers, distinct demes,
moving individuals, re-evaluation, non-unit strength, callbacks and
constraints. The [recorded spatial audit](spatial_audit.csv) at seed 41 covered
28,514,006 density results, 14,207,008 mate queries and 14,306,998
fitness updates. At every tick the number of candidates agreed with the
saved stock run. In audit mode, eligible answers are checked against the
original k-d tree queries. The [randomized sweep](../../../../tests/gpu/WF_EQUIVALENCE.md#more-populations-and-overlapping-generations)
compared 1,728 grids covering 85,056 focal positions.
The focused WF and spatial cases also passed Compute Sanitizer memory,
initialization, synchronization and race checks.

## Reproduction

These measurements used NVIDIA A100 PCIe 80 GB GPUs, AMD EPYC 7742
processors, CUDA 12.2 and tskit 1.0.1. [Build identifiers](builds.csv)
list the SHA-256 digests of the compared binaries, including stock SLiM
6.0.1 at `e32a30e7`. Each comparison was pinned to one logical CPU.
WF used GPU 0 and CPUs 2 and 84 in separate series. Population size
decreased in the first series and increased in the second. Each series
repeated seeds 41 and 42 six times. We used all six execution orders twice
per setting. WF profiles used CPU 41 on GPU 0. Spatial comparisons
and profiles used CPU 220 on GPU 2 without recording
and CPU 215 on GPU 1 with recording.

[Summary](summary.csv) reports means, paired medians and win counts.
`after_q1_pct` and `after_q3_pct` bound the middle 50% of paired WF changes
relative to the N-specific build. We omit quartiles for two spatial pairs.
In the timing files, `*_cpu_s` combines user and system CPU time.
`*_sibling_busy` is the fraction of non-idle scheduler ticks on the
sibling thread during that process, where available. The stock speedups
divide unchanged [WF](../gpu_runtime/timings.csv) and
[spatial](../gpu_runtime/spatial_timings.csv) reference means by the
tuned means. Those historical timings used different machine loads.
The WF archive has one timing per seed and the spatial archive has
four per seed. The spatial validation uses repeat 3.

Follow the [build instructions](../../../../gpu/WF_LOOP.md#build-and-run)
for the revised executable. The commands assume a saved `16fa95d8`
executable and a directory of `1a3cec56` executables arranged by N.
The [archive instructions](../gpu_runtime/README.md#reproduce)
describe how to generate missing references. The example uses Bash.

```bash
d=benchmarks/gpu
previous_builds="simd_benchmarks/wf_scaling/gpu/build"
stock="$d/.stock-cache/slim"
specific="$previous_builds/1a3cec56"
previous="$previous_builds/16fa95d8/slim_gpu"
gpu="build/gpu/slim_gpu"
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1
args=(--reuse-stock "$d/.stock-cache" --build specific "$specific"
      --build runtime "$previous" --build tuned "$gpu")
CUDA_VISIBLE_DEVICES=0 python3 "$d/compare_gpu_timings.py" "$stock" "$out/first.csv" \
    "${args[@]}" --cpu 2 --population 100000 10000 1000 100 --repeats 6
CUDA_VISIBLE_DEVICES=0 python3 "$d/compare_gpu_timings.py" "$stock" "$out/second.csv" \
    "${args[@]}" --cpu 84 --repeats 6
CUDA_VISIBLE_DEVICES=2 python3 "$d/compare_gpu_timings.py" "$stock" "$out/off.csv" \
    "${args[@]}" --cpu 220 --model spatial --record off --population 100000 10000 1000 100
CUDA_VISIBLE_DEVICES=1 python3 "$d/compare_gpu_timings.py" "$stock" "$out/on.csv" \
    "${args[@]}" --cpu 215 --model spatial --record on --population 100000 10000 1000 100
CUDA_VISIBLE_DEVICES=2 python3 "$d/compare_gpu_timings.py" "$stock" "$out/markers.csv" \
    "${args[@]}" --cpu 220 --population 10000 1000 100 --repeats 6 --split-wf
```

The [timing script](../../compare_gpu_timings.py) writes one row per
process. [timings.csv](timings.csv) groups three adjacent processes into one row.
For profiles, use the [CUPTI collector](../../../../gpu/WF_LOOP.md#device-activity)
and `--tree-timing`. Use `perf record -e cycles:u -F 499` for WF and
`-F 199` for spatial.
[Comparison commands](../../../../tests/gpu/WF_EQUIVALENCE.md) describe the full,
runtime, nonWF and quick validation suites.
