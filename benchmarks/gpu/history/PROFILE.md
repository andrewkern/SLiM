# GPU-only WF profile at N = 10,000

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


This profile measures the GPU branch at b4aadc14 with the stock CPU merge.
The [model](../long.slim) has one 1 Mb autosome, mutation and recombination
rates of 10⁻⁸ per base, and 30% deleterious mutations. Fitness and reference
tallying both use persistent GPU lists.

## Matched whole-generation timings

| Snapshot | Stock CPU | GPU | Paired gain | Seed range |
|---|---:|---:|---:|---:|
| [20,000 generations](../results/gpu_profile/paired_2n.csv) | 7.14 ms | 3.10 ms | 2.32× | 2.11–2.43× |
| [80,000 generations](../results/gpu_profile/paired_8n.csv) | 11.45 ms | 4.57 ms | 2.52× | 2.41–2.75× |

Stock and GPU runs used the same CPU core (55), with an A100 PCIe 80 GB
for GPU runs. Each snapshot ran four times per mode, alternating order,
for 400 generations after restore. Startup and verification are excluded.
Means of per-seed medians and geometric means of paired speedups use
three seeds (41–43). These are the same population snapshots as the
previous experiment. They disable adaptive run tuning and reset the RNG.
The 80,000-generation snapshot files were originally generated with the
earlier CPU experiment. Both measured executables use stock CPU arithmetic.
Separate verification runs recomputed all fitness outputs and mutation
counts on CPU. All paired runs agreed on final counts and next RNG draw.

## Stage and kernel times

| Share of profiled wall time | After 20k | After 80k |
|---|---:|---:|
| Offspring generation | 45.8% | 44.7% |
| Fitness | 37.4% | 37.4% |
| Mutation registry | 15.1% | 16.0% |
| Other | 1.7% | 1.9% |

The [timers](../results/gpu_profile/summary.csv) use a separate diagnostic
executable and one replay per seed. Wall times on the shared host vary,
so shares use the corresponding instrumented run as denominator. CUDA
events around the kernels are nested inside these stages. At 8N the
fitness kernel took 0.088 ms and tally kernel 0.149 ms, together 6.5% of
3.62 ms per profiled generation. Fitness input packing alone took 0.384 ms.
Even eliminating both kernel times entirely would give about 1.07× in
this profile if all other costs stayed fixed.

A [separate counter pass](../results/gpu_profile/count_8n.csv) classified
24 million gametes per window by the draws in HaplosomeCrossed. At both
ages 98.020% drew neither event, 0.983% drew mutations only, 0.987% drew
breakpoints only and 0.010% drew both. The windows reuse the same RNG
seeds. These percentages measure frequency, not the cost of each case.

## Continuous simulation

![Continuous timing and stage shares](../results/gpu_profile/profile.png)

Seed 51 ran 102,000 generations from an empty population in 344.3 seconds
on CPU 29 and A100 2 with normal mutation-run tuning and host cycle
sampling. The timed interval includes initialization of the GPU context
during the simulation. All 51 [block ends](../results/gpu_profile/continuous.csv)
matched the earlier stock run on total and selected mutation counts.
A slowdown around generations 28k–50k affected both packing and other work.
The host was shared and the cause was not isolated. Do not compare this
single trajectory to historical runs on different cores for a speedup.

The [host profile](../results/gpu_profile/hotspots.csv) uses period-weighted
user cycles sampled at 499 Hz. The perf trace contained 171,694 samples.
Window boundaries use the last sample aligned to the final simulation
marker with a 0.2 s trim on each end. These exclusive percentages include
host time waiting on CUDA. They cannot be added to the stage percentages.

| Host symbol or group | Full run | Last 22k generations |
|---|---:|---:|
| HaplosomeCrossed | 28.2% | 27.9% |
| Fitness batch hook inside DemandPhenotype_SUBPOP | 14.5% | 14.3% |
| GSL discrete sampling and table setup | 13.6% | 13.8% |
| Nonneutral list construction | 8.6% | 10.5% |
| CUDA driver | 7.2% | 8.1% |

## Next experiment

Test batched inheritance of unchanged parental runs in the GPU prototype.
Keep parent draws, strand choice and event draws in CPU order. Use the
existing CPU path for eventful gametes. For the rest, try feeding compact
parent run handles directly to the GPU fitness batch, measuring CPU
materialization and synchronization as part of the trial. SLiM already
shares run pointers for unchanged copies. A second representation can
lose time if the host still has to traverse all the same objects.

In the sampled binary, perf annotate attributed 33.5% of the crossing
function's period to a load in the region corresponding to
[parent metadata access](../../../core/population.cpp#L3335). Instruction
sampling can skid. Measure that access separately before assuming its
cost is removable. A useful control is to time just the unchanged and
eventful paths on sampled gametes. Test for identical RNG continuation,
fitness and complete population output.

## Reproduction

Use the builds and snapshots in [RESIDENT.md](RESIDENT.md) with the
GPU-only branch. Run regular and diagnostic builds separately. Choose an
available GPU and CPU cores. The second CPU slot is unused in paired
and stages mode. Run from the repository root.

```sh
raw="$work/profile"
mkdir -p "$raw"
d=simd_benchmarks/wf_scaling
g="$work/accelerator/slim_gpu"
export CUDA_VISIBLE_DEVICES=1
python3 "$d/gpu/build.py" "$work/resident" "$work/timed" --profile
python3 "$d/gpu/build.py" "$work/resident" "$work/count" --profile --gametes
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$raw/paired_$age.csv" --cpu 55 --paired $late
    python3 "$d/gpu/replay.py" "$a" "$a" "$work/timed/slim_gpu" "$work" "$raw/stages_$age.csv" --cpu 55 --stages $late
    python3 "$d/gpu/replay.py" "$a" "$a" "$work/count/slim_gpu" "$work" "$raw/count_$age.csv" --cpu 55 --stages --gametes $late
done
CUDA_VISIBLE_DEVICES=2 SLIM_GPU=1 SLIM_GPU_PERSIST=1 SLIM_GPU_TALLY=1 \
    perf record -o "$raw/gpu.data" -k mono -F 499 -e cycles:u -- \
    taskset -c 29 "$g" -s 51 "$d/long.slim" > "$raw/gpu.log" 2> "$raw/gpu.err"
python3 "$d/gpu/profile_summary.py" "$raw" "$raw" --continuous
perf annotate --stdio -i "$raw/gpu.data" --symbol 'Population::HaplosomeCrossed<false, false>'
```
