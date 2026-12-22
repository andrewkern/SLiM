# Persistent GPU inheritance maps

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


This opt-in serial WF experiment extends [GPU filtering](FITNESS.md).
The [batched parent sampler](PARENTS.md) builds on these maps and recovers the cost of recording inheritance.

## What moves to the GPU

Two device arrays indexed by haplosome hold the current and previous
selected-list ranges. In the simple, single-source, callback-free crossing
loop, SLiM draws parents, strands and events in the original order. The CPU
still constructs all offspring and owns the full genetic state. It records
a 16-bit source for each unchanged gamete. For mutations and crossovers
it sends a replacement range referring to the completed CPU run in the
tally arena. Only replacement runs need filtering on a reuse tick.

The CUDA fitness kernel gathers parent ranges and writes child ranges in
one pass, then performs the ordered diploid merge. No additional launch
is required. A miss in the fitness statistics counts a distinct freshly
filtered run. Hits include direct inheritance and duplicate replacements.

Reuse requires consecutive fitness ticks, a complete stream of 20,000
instructions, one species, one subpopulation, a fixed single run per
haplosome and the same arena generation. Scripts, fixation removal and
run uniquing invalidate the mapping. Missing instructions trigger a full
pack. The normal benchmark limitations on traits and callbacks still apply.

## Measurements

N = 10,000, A100 PCIe, seeds 41–43, four alternating 400-generation
repetitions per seed on core 29 against the executable from 084908dc.
Times are means of seed medians in ms per generation. Slowdowns use
geometric means of paired ratios.

| Snapshot | Filter only | Map | Slowdown | Packing before → after |
|---|---:|---:|---:|---:|
| [20k](../results/inheritance/map_2n.csv) | 2.848 | 2.994 | 5.1% | 0.238 → 0.098 |
| [80k](../results/inheritance/map_8n.csv) | 3.233 | 3.386 | 4.7% | 0.252 → 0.110 |

[Separate stage timings](../results/inheritance/stages_8n.csv) on core 55
ran the filter and map builds in that order for each seed. Mean fitness
fell from 0.984 to 0.837 ms. Offspring generation rose from 2.128 to
2.550 ms. These diagnostic times include host scheduling noise. They
locate the regression but cannot isolate the cost of individual instructions.

The 2,600-generation continuations from 80k matched stock output for all
three seeds with verification disabled (24,687,564, 31,568,604 and
27,558,307 bytes). The seed 41 pedigree replay also matched 29,207,581
bytes including sampled parent IDs. It checked the selected sequence of
each mapped haplosome against the full tally list, compared CPU phenotypes
bitwise and checked mutation counts. At batch 2400, 45,286,407 of 48
million haplosomes had reused the previous map. The comparison includes
fitness checkpoints, final population output and 16 subsequent uniforms.
It does not establish equality of every internal RNG state.

## Reproduce

Follow [the filtered build instructions](FITNESS.md). Set previous to
the earlier release executable and g to the newly built executable.
For a stage profile use the corresponding --profile builds as timed_old
and timed_new.

```sh
export CUDA_VISIBLE_DEVICES=2
for seed in 41 42 43; do
    python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate map --production-path --seed "$seed"
    python3 "$d/gpu/replay.py" "$a" "$a" "$timed_old" "$work" "$work/stage_${seed}_filter.csv" --cpu 55 --stages --late --seed "$seed" --candidate filter
    python3 "$d/gpu/replay.py" "$a" "$a" "$timed_new" "$work" "$work/stage_${seed}_map.csv" --cpu 55 --stages --late --seed "$seed" --candidate map
done
python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate map --parents
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$work/map_$age.csv" --cpu 29 --candidate map --previous "$previous" $late
    python3 "$d/gpu/fitness_summary.py" "$work/map_$age.csv"
done
```

For manual runs, add SLIM_GPU_MAP=1 to the four filtering flags.
