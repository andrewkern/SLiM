# Where the GPU WF pipeline spends time

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


Measured [the token path](TOKENS.md) at 60e18ebc with N = 10,000,
selection and recombination. Three seeds (41–43), three repetitions per
seed and 400 timed generations per run gave 3,600 generations per window
for each build. The host was shared. CUDA initialization and snapshot
loading precede the timed window. All runs matched the corresponding
stock controls in the parent experiment for mutation count, selected
count and next uniform draw.

| Window | Release ms/gen | Instrumented ms/gen | Offspring | Fitness | Registry | Other |
|---|---:|---:|---:|---:|---:|---:|
| 20k | 1.573 | 1.864 | 42.8% | 31.5% | 19.6% | 6.2% |
| 80k | 1.953 | 2.178 | 43.9% | 29.5% | 21.6% | 5.0% |

Release times are means of per-seed medians. Shares divide mean stage
times by mean wall time in the same instrumented runs. Other includes
script events, swaps, between-stage work and diagnostic output. The two
builds ran separately on A100 PCIe device 2, CPU 29. Use release times
for throughput. The diagnostic build includes per-event timers, CUDA
events and logging. Differences between builds also reflect host load.

![Selected intervals](../results/pipeline/pipeline.png)

## What stands out

* Only 396 of 20,000 gametes per batched generation had mutations or
  crossovers. Their handling grew from 260 to 383 µs, accounting for
  39% of the 314 µs difference between instrumented windows. This covers
  parent lookup for those gametes, recording patches and the stock
  HaplosomeCrossed path after drawing event counts. The rest of the draw
  loop includes initializing children and the cost of reading timers.
* At 80k the parent CUDA kernel took 11 µs and installing the results
  in CPU haplosomes took 216 µs. GSL setup cost another 210 µs during
  fitness calculation. The [exact CUDA table prototype](TOKENS.md) was
  slower than host GSL.
* GPU tallying took 147 µs, exceeding the 103 µs fitness kernel interval
  including filtering. The three kernel intervals together were 12.0%
  of wall time. Transfer, launch, synchronization and timer overhead
  accounted for 10.9%. These event intervals do not measure GPU utilization.
* An independent [host cycle sample](../results/pipeline/host.csv) of
  the release executable attributed 22.8% to EvolveSubpopulation, 16.4%
  to the CUDA driver, 15.6% to HaplosomeCrossed and 9.1% to GSL setup.
  This used perf record at 997 Hz with cycles:u and a monotonic clock,
  device 1, CPU 55 and 2,600 generations after late seed 41. The sample
  window used the final sample as an approximate end and trimmed 0.2 s
  from each edge. Host cycle shares overlap the wall-time intervals.

## Reproduction

Follow the [GPU build instructions](RESIDENT.md) to create a release
binary g and a second binary timed with --profile. Set a to stock SLiM
and work to the snapshot directory. Run from the repository root.
The [summary](../results/pipeline/summary.csv) contains disjoint parts
within each stage. Exclude Total and Instrumented wall when summing parts.

```bash
d=simd_benchmarks/wf_scaling
r="$d/results/pipeline"
mkdir -p "$r"
export CUDA_VISIBLE_DEVICES=2
for age in 8n 2n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$timed" "$work" "$r/stages_$age.csv" --cpu 29 --candidate tokens --stages --pipeline --measure 3 $late
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$r/release_$age.csv" --cpu 29 --candidate tokens --measure 3 $late
done
python3 "$d/gpu/pipeline_summary.py" "$r"
python3 "$d/gpu/pipeline_plot.py" "$r"
```
