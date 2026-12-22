# GPU fitness filtering

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


These opt-in experiments extend the [GPU-only profile](PROFILE.md) on
the serial single-autosome benchmark with N = 10,000, one multiplicative
trait, no callbacks, one run per haplosome and fixed run subdivision.
They leave the standard CPU executable unchanged.

## Reusing the tally inputs

The original fitness hook scans the nonneutral lists constructed by SLiM
and uploads selected IDs separately. With SLIM_GPU_FILTER enabled, SLiM
uses its existing main-buffer regime. The GPU reuses the full lists in
the tally arena, including neutral mutations. The fitness pass refreshes
positions, effects and neutrality from the registry. Runs changed after
tallying, for example by fixation removal, are appended before fitness.

A warp filters each distinct list in order with ballot and population
count operations. Output occupies the corresponding interval in separate
device memory. Each haplosome sends a 16-bit local slot. Filtering every
generation avoids a stale selection mask when an effect changes. This
mode rebuilds slot numbers every tick, so hits in the CSV measure reuse
within the fitness batch. They cannot be compared directly with the
original persistent fitness hit rate.

| Snapshot | Previous GPU | GPU filtering | Paired speedup | Seed range |
|---|---:|---:|---:|---:|
| [20k](../results/fitness/filter_2n.csv) | 3.13 ms | 2.71 ms | 1.16× | 1.14–1.17× |
| [80k](../results/fitness/filter_8n.csv) | 3.49 ms | 2.84 ms | 1.23× | 1.18–1.26× |

At 80k, input packing fell from 0.377 to 0.219 ms per generation and
fitness traffic from 438 to 295 kB. The device round trip was similar
(0.171 versus 0.175 ms). These are within-session comparisons of whole
simulations with persistent GPU tallying and fitness enabled in both arms.

### Fitness stage

Separate instrumented runs measured the following means in ms/generation.

| Snapshot | Previous fitness | Filtered fitness | Fitness share before → after | New offspring share |
|---|---:|---:|---:|---:|
| 20k | [0.970](../results/fitness/base_stage_2n.csv) | [0.656](../results/fitness/filter_stage_2n.csv) | 36.7% → 31.3% | 49.7% |
| 80k | [1.435](../results/fitness/base_stage_8n.csv) | [0.779](../results/fitness/filter_stage_8n.csv) | 36.9% → 26.6% | 53.7% |

The diagnostic ran once per seed on core 29, baseline first. The fitness
CUDA event includes filtering. Offspring times also varied with host load,
so use the alternating comparisons above for the end-to-end gains.

## Method and reproduction

All comparisons use snapshots after 20k and 80k generations, three seeds
(41–43), 400 timed generations and four alternating repetitions per mode
and seed. Each experiment includes its own control. Compare within pairs
because absolute timings vary on the shared host. The two windows used
A100 PCIe devices 2 and 1, with CPU cores 29 and 55 respectively. Times
are means of per-seed medians. Speedups are geometric means of paired
ratios. Verification runs and CUDA initialization are excluded. Raw CSV
rows with repetition zero are controls for correctness.

Start with the [GPU build and snapshots](RESIDENT.md). Rebuild the
benchmark executable after changing the hooks. Choose available devices.

```sh
d=simd_benchmarks/wf_scaling
export CUDA_VISIBLE_DEVICES=1
python3 "$d/gpu/build.py" "$work/resident" "$work/accelerator"
g="$work/accelerator/slim_gpu"
python3 "$d/gpu/build.py" "$work/resident" "$work/timed" --profile
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    mode=filter
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$work/${mode}_$age.csv" --candidate "$mode" --cpu 55 $late
    python3 "$d/gpu/fitness_summary.py" "$work/${mode}_$age.csv"
    python3 "$d/gpu/replay.py" "$a" "$a" "$work/timed/slim_gpu" "$work" "$work/base_stage_$age.csv" --stages --cpu 55 $late
    python3 "$d/gpu/replay.py" "$a" "$a" "$work/timed/slim_gpu" "$work" "$work/filter_stage_$age.csv" --stages --candidate filter --cpu 55 $late
done
python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate filter --production-path
```

For the filtering path alone, set SLIM_GPU, SLIM_GPU_PERSIST,
SLIM_GPU_TALLY and SLIM_GPU_FILTER to 1.
The ordinary SLiM executable does not interpret these experimental flags.

## Where fitness time goes

A separate diagnostic replay used GPU 2 and core 29 for both windows,
one 400-generation run per seed. The times below are means in microseconds
per generation. Percentages use the fitness stage in the same replay.

| Work | [20k](../results/fitness/detail_2n.csv) | [80k](../results/fitness/detail_8n.csv) | 80k share |
|---|---:|---:|---:|
| Trait preparation | 14.2 | 13.8 | 1.6% |
| Registry and effect setup | 43.4 | 47.6 | 5.5% |
| Run packing and initial phenotype gather | 196.0 | 189.4 | 22.1% |
| GPU filtering | 13.8 | 15.8 | 1.8% |
| GPU diploid merge interval | 64.0 | 88.8 | 10.3% |
| Copies, launch, synchronization and timing | 122.9 | 120.2 | 14.0% |
| Write back phenotypes | 48.9 | 48.9 | 5.7% |
| Other phenotype work | 51.6 | 53.2 | 6.2% |
| Conversion to cached fitness | 47.6 | 45.0 | 5.2% |
| Build parent sampling table | 204.5 | 210.4 | 24.5% |
| Other fitness buffer work | 24.4 | 23.4 | 2.7% |
| Remaining stage overhead | 2.1 | 2.5 | 0.3% |
| **Total fitness** | **833.6** | **859.1** | **100%** |

Fitness took 24.8% and 24.3% of wall time in these instrumented runs.
The parent table timer covers GSL discrete distribution setup for this
hermaphroditic WF model. Parent draws occur later during reproduction.
The merge interval subtracts the filtering event from the combined CUDA
event. The rest of the round trip includes host overhead and timer costs,
so it cannot yield a pure transfer bandwidth. The script subtracts nested
intervals to avoid double counting. Rounding and host load affect estimates.

Run the filtered stage commands above with the current profiling build,
then summarize with the following command.

```sh
python3 "$d/gpu/fitness_breakdown.py" "$work/filter_stage_2n.csv" "$work/filter_stage_8n.csv"
```
