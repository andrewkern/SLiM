# Buffered GPU recording for 100,000 WF diploids

This is an opt-in extension of the [CUDA WF benchmark](../../gpu/TREES.md).
It uses the same selection, recombination and mutation model, automatic
simplification schedule, seeds 41 and 42, and 5,000 ticks from fresh
populations. Each GPU time includes startup and final tree output.
Stock times come from the [saved stock runs](../gpu_100k/README.md).
The GPU runs overlapped on A100 PCIe devices 1 and 2 and CPU cores 54
and 56. Timings on the shared host vary. Speedups divide the mean stock
time by the mean GPU time.

## Recorded end-to-end results

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100,000 | On | 898.975 | 85.438 | 10.52× | 10.95×, 10.14× |

The [final build](n100000.csv) completed all 5,000 GPU fitness batches
and 243 CUDA simplifications per seed. The previous [immediate recorder](../gpu_100k/resized.csv)
averaged 195.96 s with recording. The [first buffered build](w1.csv)
averaged 77.46 s. An experimental [CUDA site sort](w2.csv) averaged
77.91 s and was removed. The final build includes additional bounds checks.
The spread between runs illustrates shared-host timing variability.

In the [500-tick profile](pilot_profile.csv), immediate node and edge
recording took 2.34 and 6.26 s respectively. Buffering took 0.28 s
plus 0.75 s to materialize rows. Simplification itself fell from 5.54
to 2.21 s. These pilot timings exclude external Python process overhead
and use nested timers.

## Checks

The runner compared stdout including all cached fitness values and 16
subsequent random draws, and checked final tskit tables including encoded
metadata, excluding provenance. All comparisons passed. The [100k audit](audit100k.csv)
compared 12 CUDA simplifications against tskit and reduced 40,800,000
pending rows to 5,625,129 before simplification. Additional 10k checks
covered [high recombination, stacks and script boundaries](stress.csv),
[ancestry-only recording with unary individuals](ancestry.csv),
[explicit pedigrees](explicit.csv) and a [5,000-tick control](regular.csv).
Those three stress cases checked 18, 19 and 18 simplifications, respectively.
Use a 10k executable with --record-only --window-stress --check-trees
and --steps 210 --seeds 41 for the first case. Use --steps 211 --seeds 42
and --ancestry-only for the second. Replace --window-stress with
--window --stress for explicit pedigree fallback.

## How it works

* The [recorder](../../gpu/window_edges.inc) buffers up to 32 generations
  of source indices and crossover positions. It preserves multiple
  breakpoints as explicit intervals. Mutation rows use temporary node IDs.
  Pending node and edge counts still contribute to SLiM's adaptive schedule.
* At simplification a [CUDA reverse traversal](../../gpu/window.cuh) keeps
  current samples, mutation nodes, crossover endpoints and ancestors with
  multiple surviving children. It bypasses single-child links only when
  they cover the full chromosome. A prefix sum assigns IDs in the original
  order and remaps pending mutation references.
* The [writer](../../gpu/window_write.inc) builds the retained tskit rows
  before the existing marginal ancestry merge. Script boundaries, a full
  buffer and departures from the eligible path flush all rows. User-enabled
  pedigrees use the prior recorder to maintain reproductive output and
  grandparent IDs. This path is specific to the serial fixed-size WF
  benchmark with one autosome, one subpopulation and no reproduction callbacks.
* A larger position lookup table avoids hash collisions that forced
  unnecessary downloads of inherited mutation lists. Exact stack checks
  still run on potential matches.

## Reproduction

Build with [build.py](../../gpu/build.py) using the serial Release cache
configuration and `--population 100000`. From the repository root set
GPU_BINARY to that executable and run

```sh
d=simd_benchmarks/wf_scaling
a=$d/.stock-cache
CUDA_VISIBLE_DEVICES=1 python3 "$d/gpu/end_to_end.py" "$a/slim" "$GPU_BINARY" \
  /tmp/window.csv --cpu 54 --population 100000 --record-only --window \
  --require-full-fitness --reuse-stock "$a/runs"
python3 "$d/gpu/end_to_end_summary.py" /tmp/window.csv
```

Use `--tree-timing` to report nested wall times. Parents include per-generation
recording. Simplify includes table operations, which include edge sorting,
pruning and ancestry propagation. Writing buffered rows is timed separately.
Use `--check-trees` for per-simplification tskit comparisons on the compacted
input. The final stock comparisons also check the compaction itself.
