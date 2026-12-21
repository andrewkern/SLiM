# WF CUDA measurements for 1543fcb8

The [fixed-size WF benchmark](../../gpu/TREES.md) uses one autosome, selection
and recombination in a serial Release build. CUDA handles the bounded WF
ancestry propagation. The CPU still handles scheduling, pruning, metadata
and output. This experiment uses an opt-in executable.

## Fresh populations

Times include initialization, 5,000 ticks and final output. Each pair used
the same CPU core, alternating build order for seeds 41 and 42. The three
sizes ran on separate A100 PCIe GPUs (0, 1, 2) and cores (56, 55, 29)
respectively on a shared machine. Speedup divides mean stock time by mean GPU
time. These measurements all used live stock processes.

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100 | Off | 0.095 | 1.096 | 0.09× | 0.10×, 0.07× |
| 100 | On | 0.331 | 1.328 | 0.25× | 0.24×, 0.26× |
| 1,000 | Off | 0.958 | 1.310 | 0.73× | 0.75×, 0.71× |
| 1,000 | On | 3.473 | 2.929 | 1.19× | 1.20×, 1.17× |
| 10,000 | Off | 14.496 | 3.738 | 3.88× | 4.35×, 3.38× |
| 10,000 | On | 49.344 | 15.463 | 3.19× | 3.22×, 3.16× |

See [100](n100.csv), [1,000](n1000.csv) and [10,000](n10000.csv) for
raw timings and simplification counts. Standard output matched for all
12 pairs, including the cached fitness vector and 16 subsequent draws.
All six recorded pairs had equal final tskit tables excluding provenance.

Four additional validation runs at N = 10,000 checked all 129 CUDA
simplifications against tskit. These cover [high recombination and mutation
stacks](stress.csv), [ancestry only](ancestry.csv), [500 ticks](normal.csv)
and [1,200 ticks](extended.csv). Their times include validation overhead.
Gamete and parent checks and the seed 41 resident continuation also passed
byte comparisons.

## Mature populations at N = 10,000 without recording

| Snapshot tick | Stock ms/gen | GPU 23c4767b ms/gen | GPU 1543fcb8 ms/gen | vs prior GPU | vs stock |
|---:|---:|---:|---:|---:|---:|
| [20,000](fast_2n.csv) | 6.655 | 1.347 | 0.740 | 1.82× | 8.98× |
| [80,000](fast_8n.csv) | 9.219 | 1.489 | 0.834 | 1.79× | 11.00× |

Each seed (41–43) used three rotated build orders, timing 400 generations
after restoration. The table reports means of seed medians and geometric
means of within-seed speedups, using GPUs 0 and 1 and cores 56 and 55.
Mutation counts, selected counts and the next random draw agreed in each
group. Shared-host timing varies between runs.

## Reusing stock locally

The ignored directory `simd_benchmarks/wf_scaling/.stock-cache` holds the
stock executable, the previous GPU executable for three-way races, six
snapshots and the stock process archives. The tracked CSVs keep the timings
available in other checkouts. Stock executable SHA-256 is
`a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f`.

From the repository root, set GPU_BINARY to the candidate built for
N = 10,000. These commands use the archived stock results.

```sh
d=simd_benchmarks/wf_scaling
a=$d/.stock-cache
CUDA_VISIBLE_DEVICES=2 python3 "$d/gpu/end_to_end.py" "$a/slim" "$GPU_BINARY" /tmp/fresh.csv \
  --population 10000 --cpu 29 --simplify --reuse-stock "$a/runs"
CUDA_VISIBLE_DEVICES=0 python3 "$d/gpu/replay.py" "$a/slim" "$a/slim" "$GPU_BINARY" \
  "$a/snapshots" /tmp/mature.csv --cpu 56 --candidate tokens --inherit resident \
  --fast --previous "$a/gpu-23c4767b" --race 3 --reuse-stock "$a/runs"
```

Add `--late` for 80,000 ticks. For the smaller fresh runs change the
population and binary together. Reuse requires matching executable bytes,
simulation script, arguments, repetition and any snapshot contents. It
checks tree file hashes and fails on missing records. The CSV stock_source
column identifies archived comparisons. Host load can change, so an
archived ratio has different timing conditions from a live pair. Use
`--save-stock` with a fresh directory to archive a new cohort.
