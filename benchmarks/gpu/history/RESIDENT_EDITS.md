# Keeping edited mutation lists on the GPU

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


Enable `SLIM_GPU_RESIDENT_EDITS=1` with both [gamete options](GAMETES.md)
on the serial, one-run WF benchmark. The standard SLiM build is unchanged.

The assembly kernel writes into unused space in the full-list tally arena.
Only lengths return immediately. A device-only run stores its length and
offset in the existing cache handle until the CPU needs its IDs. Tally,
fitness filtering and subsequent edits consume those ranges directly.
A multi-event CPU fallback restores the two input runs on demand. Scripts,
fixation removal, deduplication and arena rollover restore the live lists
in bulk. Marking each scheduled run avoids duplicate copies across shared
haplosomes. Audit mode reads the IDs eagerly for independent comparison.

## N = 10,000 with selection and recombination

| Snapshot | GPU 49b6d76e ms/gen | Resident ms/gen | Speedup over prior GPU | Tally traffic kB/gen before → after |
|---|---:|---:|---:|---:|
| [20k](../results/resident_edits/resident_2n.csv) | 1.367 | 1.318 | 1.037× | 294 → 65 |
| [80k](../results/resident_edits/resident_8n.csv) | 1.873 | 1.610 | 1.163× | 538 → 114 |

Each seed (41–43) ran four alternating pairs of 400 generations on a shared
host. The 20k runs used A100 PCIe 0 and core 56, the 80k runs A100 PCIe 2
and core 29. Times are means of seed medians. Speedups are geometric means
of within-seed ratios. Individual ratios ranged from 1.02–1.07× and
1.11–1.20× respectively. The single stock control per seed gives rough
speedups of 4.67× and 6.79×. Host load varied, so use matched pairs for
comparisons. Release timings preceded the addition of transfer counters.

Separate 80k profiles on GPU 1 and core 55 ran [combined](../results/resident_edits/stages_combined.csv)
then [resident](../results/resident_edits/stages_resident.csv) once per seed.
The edit batch fell from 215 to 62 µs/gen, including a kernel that took
17 and 18 µs/gen respectively. Restoration costs appear in the requesting
stage. The instrumented totals were close (2.01 and 1.99 ms/gen). The
resident draw loop took 552 µs/gen, including 188 µs of event handling.

## Correctness

All three 2,600-generation production continuations matched stock byte
for byte on sampled fitness, final population output and the next 16
random draws (24,687,564, 31,568,604 and 27,558,307 bytes). Through parent
batch 2,500 across the three seeds, 2,953,713 edits stayed on device.
Restoration copied 143 million IDs out of 1,271 million reserved slots.
Reservations include unused crossover space. The script, stacking,
fixation, high-recombination and selfing fallback tests also matched.

## Reproduction

Use the [cache-enabled build](RESIDENT.md) and set a, previous, g and work
to stock SLiM, the 49b6d76e GPU binary, the new GPU binary and the snapshot
directory. Set cpu and CUDA_VISIBLE_DEVICES for the host.

```bash
d=simd_benchmarks/wf_scaling/gpu
python3 "$d/verify_gametes.py" "$a" "$g"
python3 "$d/verify_parents.py" "$a" "$g" --resident-edits
for seed in 41 42 43; do
    python3 "$d/verify_resident.py" "$a" "$g" "$work" --candidate tokens --inherit resident --production-path --seed "$seed"
done
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/replay.py" "$a" "$a" "$g" "$work" "$work/resident_$age.csv" --cpu "$cpu" --candidate tokens --inherit resident --previous "$previous" $late
done
python3 "$d/fitness_summary.py" "$work/resident_2n.csv" "$work/resident_8n.csv"
```
