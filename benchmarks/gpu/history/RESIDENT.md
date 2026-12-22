# Persistent GPU mutation runs and mutation reference counts

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


This experiment extends the [compact CUDA benchmark](../../../gpu/README.md). Both paths
remain opt-in. Use the serial, single-autosome N = 10,000 WF model. The
regular SLiM build has no CUDA dependency or extra run fields.

The timings below are historical. The original trials included a CPU
merge optimization in the host code that is excluded from this GPU branch.
Rebuild and rerun before attributing these timings to the current source.

## Direct comparison at 80,000 generations

In a [separate matched trial](../results/optimization/resident_comparison.csv),
the combined prototype ran **2.63× faster than stock**, 2.09× faster than
the optimized CPU and 1.38× faster than the previous CUDA executable.

| Build | Whole-generation time |
|---|---:|
| Stock CPU | 9.78 ms |
| Optimized CPU | 7.76 ms |
| Previous compact CUDA executable | 5.12 ms |
| Persistent fitness and GPU tally | 3.71 ms |

This comparison used the original compact executable from the previous
experiment, with no extra run fields. The host was pinned to CPU 55 and CUDA
ran on GPU 1. The replay method is described below. The command was interrupted after two
complete seeds. The third ran separately with the same settings. All
repetitions are included. Speedups over stock ranged from 2.57× to 2.72×
by seed. These measurements cover steady-state replays only.

## Four-way comparison

![Seed-level gains for persistent storage and GPU tallying](../results/optimization/resident.png)

| Snapshot | Compact CUDA | Persistent fitness | GPU tally | Both |
|---|---:|---:|---:|---:|
| [20,000 generations](../results/optimization/resident_2n.csv) | 3.20 ms | 3.04 ms (1.05×) | 2.90 ms (1.10×) | 2.84 ms (1.13×) |
| [80,000 generations](../results/optimization/resident_8n.csv) | 5.55 ms | 5.01 ms (1.11×) | 4.31 ms (1.30×) | 4.25 ms (1.31×) |

All four modes used the same executable with the benchmark fields compiled
in. Compact CUDA rebuilds fitness lists each tick. The tally column uses
compact fitness and **persistent all-mutation lists** for GPU counting.
The fitness-only column keeps CPU counting. The combined mode improved
over compact CUDA on all three seeds at both ages. Its additional advantage
over tally alone was small and inconsistent. Tallying and persistence
interact, so the two individual speedups do not multiply.

These are whole-generation wall times for 400-generation replays after
restoring each snapshot, excluding startup. Four rotated orders per seed
on seeds 41–43 give 12 timed trials per mode and age. Times are means of
per-seed medians. Speedups are geometric means of within-seed ratios.
Mutation-run experiments were disabled. The two windows ran concurrently
on separate A100 PCIe 80 GB GPUs with different host cores (2N on GPU 2,
CPU 29 and 8N on GPU 1, CPU 55). Compare modes **within each row**.
Shared host load, three seeds and short windows limit precision.

### What changed at 8N

* Median fitness packing fell from 0.850 to 0.491 ms with persistence alone.
  Fitness traffic fell from 0.818 to 0.440 MB per generation, including
  initial values, assignments, effect table and results. Fitness hit rate
  was 97.98% of all lookups, including repeats within a tick.
* The combined mode reused 84.04% of distinct nonempty tally lists across
  ticks. Tally packing took 0.107 ms and the round trip took 0.241 ms.
  The tally added 0.549 MB per generation. Total traffic increased even
  though fewer fitness IDs crossed the bus.
* The tally arena periodically uploads every active run again. A useful
  next test would recycle storage for dead runs individually and measure
  the resulting packing cost and latency spikes.

### Correctness

Verification recomputes each eligible fitness result on CPU and compares
its bits, and independently counts every mutation reference from the CPU
lists, including neutral mutations. The six verification replays covered
24 million timed diploids. Every mode matched final counts and the next
RNG draw. In a separate 2,600-generation continuation of seed 41 after
80,000 generations, the fitness arena reached generation 2 and the tally
arena reached generation 30 by the 2,400-generation diagnostic. The CPU
and GPU outputs matched across 24,687,564 bytes including fitness samples,
the final population and 16 RNG draws. All five constructed models also
matched stock output, including CPU fallback cases.

## Design

* The benchmark build attaches two 64-bit handles to each MutationRun.
  Each holds an offset and an arena generation. Recycling a run, modifying
  it or removing fixed mutations invalidates both handles. Rebuilding the
  nonneutral cache also invalidates the fitness handle. The effect table
  still refreshes every generation, including after mutation index reuse.
* Fitness stores ordered nonneutral mutation IDs on the device. Each
  generation the host copies newly encountered lists into a contiguous
  staging buffer, then transfers the new segment and diploid offsets.
  Repeated references to the same run reuse its offset immediately.
* Reference tallying uses separate lists containing **all** mutation IDs.
  SLiM still counts run users on the CPU. The [tally hook](../../../gpu/fitness/tally.inc)
  sends one descriptor per nonempty run with positive use count. A warp
  walks each list and atomically adds the run's use count to each index.
  The host receives the dense counts before fixation and loss processing.
  The existing population-wide CPU scan handles unsupported batches.
* Each path uses a 64 MiB device arena, plus scratch and pinned staging
  buffers. The arena resets when the next maximum-size batch might not
  fit. Incrementing its generation invalidates all previous offsets at
  once. A partial pack that falls back to CPU also resets its arena.
  Batch limits are two million IDs for fitness, eight million IDs and
  320,000 run descriptors for tallying, and 65,536 mutation table slots.
  This design trades periodic full uploads for simple reclamation.

## Reproduce

Start with the CPU binaries and six snapshots from the [original
benchmark](../../../gpu/README.md). Build all C++ objects with the same layout flag
in a separate directory. Select a free GPU and an available CPU core.

```sh
d=simd_benchmarks/wf_scaling
python3 "$d/gpu/build.py" "$work/resident" "$work/accelerator" --nvcc nvcc
g="$work/accelerator/slim_gpu"
export CUDA_VISIBLE_DEVICES=1
python3 "$d/gpu/replay.py" "$a" "$i" "$g" "$work" "$work/resident_2n.csv" --cpu 29 --resident
python3 "$d/gpu/replay.py" "$a" "$i" "$g" "$work" "$work/resident_8n.csv" --cpu 55 --resident --late
python3 "$d/gpu/replay.py" "$a" "$i" "$g" "$work" "$work/resident_comparison.csv" --cpu 55 --resident --late --previous "$work/cuda/slim_gpu"
python3 "$d/gpu/resident_summary.py" "$work"/resident_*.csv
python3 "$d/gpu/verify_resident.py" "$i" "$g" "$work"
SLIM_GPU=1 SLIM_GPU_PERSIST=1 SLIM_GPU_TALLY=1 SLIM_GPU_VERIFY=1 python3 "$d/validate_merge.py" "$a" "$g"
```

Setting SLIM_GPU enables fitness offload. SLIM_GPU_PERSIST adds persistent
fitness lists. SLIM_GPU_TALLY independently enables reference tallying
with persistent all-mutation lists. SLIM_GPU_VERIFY enables CPU comparisons.
Unset flags to turn them off. The builder uses temporary copies of
individual.cpp and population.cpp, so changes to the dispatch code may
require updating the insertion points.
