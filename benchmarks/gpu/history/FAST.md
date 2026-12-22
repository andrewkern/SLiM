# CUDA WF throughput at N = 10,000

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


The opt-in fast path extends [resident edits](RESIDENT_EDITS.md). It is scoped
to the serial [selection and recombination model](../selection.slim) with a
single run per haplosome and mutation-run experiments disabled. The ordinary
SLiM build is unchanged.

## Matched replays

| Snapshot | Stock ms/gen | GPU 23c4767b ms/gen | Fast ms/gen | vs prior GPU | vs stock | Per-seed speedups vs stock |
|---|---:|---:|---:|---:|---:|---|
| [20k](../results/gpu_target/fast_2n.csv) | 9.239 | 1.647 | 0.839 | 1.96× | 10.77× | 9.80×, 12.69×, 10.04× |
| [80k](../results/gpu_target/fast_8n.csv) | 10.451 | 1.573 | 0.918 | 1.71× | 11.34× | 10.09×, 12.70×, 11.38× |

The [replay](../replay.py) starts each simulation from the same saved population,
resets the seed and times 400 generations. The window excludes startup,
loading, CUDA initialization and snapshot creation. Three rotations per
seed (41–43) put each build first, second and third. Each window contains
nine measurements per build. Times are means of within-seed medians.
Speedups are geometric means of ratios of those medians. This shared host
used A100 PCIe 80 GB devices 0 and 2 with CPU cores 56 and 29 respectively.
Timing varies with host load, seed and snapshot age.

## Measurements during development

Each row compares a change with the preceding build in [short paired runs](../results/gpu_target/pilots.csv).
The first two rows use seed 41. Later rows use one rotation per seed.
These small comparisons guided development. Their ratios should not be
multiplied together since the host load varied across runs.

| Step | Change | 20k vs prior | 80k vs prior |
|---|---|---:|---:|
| stripe | Spread frequent allele updates over 32 tally counters per ID and reduce | 1.00× | 1.13× |
| direct | Feed GPU fitness into parental weights and defer individual writes | 1.33× | 1.15× |
| packed | Pack the GPU alias table in GSL order and inline the shared Eidos uniform draw | 1.08× | 1.10× |
| stream | Read parent tokens directly and queue the parent upload with edits | 1.03× | 1.02× |
| merge | Consume shared leading IDs together in the diploid merge | 1.06× | 1.08× |
| early | Launch fitness during registry maintenance | 1.10× | 0.94× |
| wide | Increase GPU storage and adjust donor stack updates | 1.02× | 1.01× |
| async | Queue pinned transfers and wait separately for counts, fitness and parent results | 1.07× | 1.02× |

## Execution and checks

The [direct path](../../../gpu/fitness/direct.inc) requires a fixed unit offset and one unscaled
multiplicative trait. It defers individual initialization until the flat
generation is restored. [GPU table packing](../../../gpu/fitness/packed.inc) preserves GSL's
normalization, pop order and thresholds on the host. Stock code retains
a usable table. Parent selection on the GPU consumes the same uniforms.
The merge scans equal-position stacks when the leading IDs differ.

[Early fitness](../../../gpu/fitness/early.inc) uses the full ranges committed by tally. It
refreshes newly appended registry entries and submits a device calculation
while SLiM processes reference counts. Scripts, deduplication, fixation and
arena resets drain pending work before conventional access. The two device
arenas grow from 64 to 256 MiB each. The striped tally uses up to 8 MiB of
counter storage. Profiling builds serialize the early fitness and parent
launches to keep kernel event attribution unambiguous. Use release wall
times to assess throughput. In overlapping mode stage counters charge
submission and waits to the calling stages.

Every timed run matched the stock mutation count, selected count and
next random draw for its seed and age. Separate 2,600-generation runs from
the 80k snapshots matched stock byte for byte on fitness sampled every
100 ticks, the final population dump and the next 16 random draws.
The output sizes were 24,687,564, 31,568,604 and 27,558,307 bytes.
Stacked mutations, forced fixation and script reads matched 1,810,227
bytes. High recombination with incidental selfing allowed and rejected
matched 566,533 and 576,227 bytes respectively.

## Reproduction

Use the [cache-enabled build](RESIDENT.md) for both GPU executables.
Set a to stock, previous to 23c4767b, g to the new release binary and
work to the directory containing the six snapshots.

```bash
d=simd_benchmarks/wf_scaling/gpu
CUDA_VISIBLE_DEVICES=0 python3 "$d/replay.py" "$a" "$a" "$g" "$work" "$work/fast_2n.csv" --cpu 56 --candidate tokens --inherit resident --fast --previous "$previous" --race 3
CUDA_VISIBLE_DEVICES=2 python3 "$d/replay.py" "$a" "$a" "$g" "$work" "$work/fast_8n.csv" --cpu 29 --candidate tokens --inherit resident --fast --previous "$previous" --race 3 --late
python3 "$d/race_summary.py" "$work/fast_2n.csv" "$work/fast_8n.csv"
python3 "$d/verify_gametes.py" "$a" "$g" --fast
python3 "$d/verify_parents.py" "$a" "$g" --fast
for seed in 41 42 43; do
    python3 "$d/verify_resident.py" "$a" "$g" "$work" --candidate tokens --inherit resident --fast --production-path --seed "$seed"
done
```

The two windows ran concurrently on separate GPUs. The release candidate
adds SLIM_GPU_STRIPED, SLIM_GPU_DIRECT, SLIM_GPU_PACKED, SLIM_GPU_WIDE
and SLIM_GPU_OVERLAP to the resident environment. Verification also sets
SLIM_GPU_CHECK_PACKED to compare each packed table with GSL.
