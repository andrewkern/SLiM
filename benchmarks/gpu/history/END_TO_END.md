# Whole-process WF timings with and without tree recording

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


The [runner](../end_to_end.py) starts a new serial SLiM process for each
measurement. It creates a population at tick 1 and stops at the beginning
of tick 5,001. Both builds use the [selection model](../selection.slim)
with a 1 Mb chromosome, mutation and recombination rates of 10⁻⁸, 70%
neutral and 30% deleterious mutations, and mutation-run experiments
disabled. Both retain neutral mutations when tree recording is enabled.

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100 | Off | 0.107 | 1.051 | 0.10× | 0.10×, 0.10× |
| 100 | On | 0.476 | 1.157 | 0.41× | 0.35×, 0.49× |
| 1,000 | Off | 1.051 | 1.320 | 0.80× | 0.88×, 0.70× |
| 1,000 | On | 3.108 | 4.084 | 0.76× | 0.75×, 0.78× |
| 10,000 | Off | 11.727 | 3.550 | 3.30× | 3.20×, 3.40× |
| 10,000 | On | 48.818 | 46.704 | 1.05× | 1.00×, 1.10× |

Times are arithmetic means for seeds 41 and 42. The ratio divides the
mean stock time by the mean GPU time. Above 1× favors the GPU branch.
The last column compares each matched seed in order. These are two
measurements per configuration on a shared host.

The wall clock runs from launching taskset and SLiM to process exit,
including CUDA startup, all generations, final reporting, and, when
recording, default simplification and writing the tree sequence to a
temporary file. Build time, reading the file back and output validation
are excluded. For each N and recording mode the two builds ran sequentially
on the same core, in opposite orders across the two seeds. Separate
population sizes could run concurrently.

[Raw timings for 100](../results/end_to_end/n100.csv),
[1,000](../results/end_to_end/n1000.csv) and [10,000](../results/end_to_end/n10000.csv)
include only pairs that passed validation. The builds produced identical
stdout including mutation counts, all final cached fitness values and
16 subsequent uniform draws. All six recorded pairs also had equal tree
sequence tables, including encoded metadata and excluding provenance.
An initial attempt to decode the SLiM metadata with the Python wrappers
failed. The reported timings are from complete reruns using the low-level
tskit comparison on encoded metadata.

## Interpretation

The [snapshot benchmark](FAST.md) measures 400 generations after 20k or
80k generations of population history. Here all runs start with empty
genomes. Stock spends less time traversing mutation lists early in the
simulation. GPU setup and per-tick transfers count toward the total.

Tree recording enables pedigree tracking. The [specialized parent
loop](../../../gpu/wf/parents.inc) excludes that configuration. The GPU still handles
fitness and mutation tallies, while stock SLiM creates the offspring and
records their ancestry. The CSV batch columns report the last periodic
counter printed for each stage. A zero indicates no marker was seen.
In particular the tally and parent markers can lag the final tick.

## Reproduction

Use the [serial stock and cache-enabled Release builds](../../../gpu/README.md#reproduce)
and Python with tskit (tested with 1.0.2). One GPU executable
can run the entire series. The tested
host used NVIDIA A100 PCIe 80 GB GPUs. The 100 and 10,000 runs used GPU 0
and core 56. The 1,000 runs used GPU 1 and core 55.

```sh
g=simd_benchmarks/wf_scaling/gpu
python3 "$g/build.py" "$work/resident" "$work/gpu"
for n in 100 1000 10000; do
    cpu=56
    device=0
    if [ "$n" = 1000 ]; then cpu=55; device=1; fi
    CUDA_VISIBLE_DEVICES=$device python3 "$g/end_to_end.py" "$work/base/slim" \
        "$work/gpu/slim_gpu" "$work/n$n.csv" --population "$n" --cpu "$cpu"
done
python3 "$g/end_to_end_summary.py" "$work/n100.csv" "$work/n1000.csv" "$work/n10000.csv"
```
