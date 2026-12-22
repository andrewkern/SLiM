# 2D spatial nonWF speedup over stock SLiM

The GPU build took roughly four times as long as stock at N = 100.
By N = 10,000 both builds took about the same time. At N = 100,000, the
mean speedups were **1.04× with tree recording off** and **1.03× with recording on**.
The larger runs show no clear acceleration for this spatial model.

![WF speedup rises to about 200× while spatial nonWF levels off near 1×](slim_gpu_speedup.png)

## End-to-end wall times

Each row summarizes eight [paired runs](timings.csv) over 140 ticks.
A speedup above 1× means the GPU build finished sooner.

| Target N | Trees | Stock (s) | GPU build (s) | Stock / GPU | Paired range |
|---:|:---|---:|---:|---:|---:|
| 100 | Off | 0.1120 | 0.4541 | 0.247× | 0.242–0.255× |
| 100 | On | 0.1239 | 0.4857 | 0.255× | 0.222–0.268× |
| 1,000 | Off | 1.1328 | 1.4859 | 0.762× | 0.747–0.767× |
| 1,000 | On | 1.2323 | 1.5278 | 0.807× | 0.802–0.813× |
| 10,000 | Off | 13.6610 | 14.1201 | 0.967× | 0.950–0.975× |
| 10,000 | On | 14.9939 | 14.7296 | 1.018× | 1.013–1.024× |
| 100,000 | Off | 289.8406 | 279.7846 | 1.036× | 0.934–1.190× |
| 100,000 | On | 321.6336 | 311.6184 | 1.032× | 0.720–1.642× |

Host load rose during the first recorded 100,000-diploid comparisons.
The first two pairs, run in opposite orders, gave 0.72× and 1.64×.
We kept both and completed four repeats per seed at every size.
At 100,000 the median of the individual paired ratios was 1.006× with
recording off and 1.021× with it on. The figure divides mean stock time by
mean GPU time. Slow runs can shift that estimate.

## Why the spatial runs approach parity

The binaries used for this figure required the pre-selection population
to match the compiled size exactly. Only tick 1 matched in these runs.
The [runtime-size implementation](../gpu_runtime/README.md) subsequently
removed this restriction. Its coverage is reported separately.
Adults and newborns compete together on subsequent ticks. At a target of
100,000, the candidate count ranged from 176,415 to 206,540 after tick 1.
Mating, dispersal and density calculations ran on the CPU.

[Separate recording diagnostics](coverage.csv) for seed 42 found nine
simplifications at each size. CUDA sorted edges nine times at N = 1,000,
10,000 and 100,000, and zero times at 100. The [CUDA edge sorter](../../../../gpu/integration/trees.h)
requires at least 4,096 rows. The [GPU simplifier](../../../../gpu/trees/wf_tables.inc)
requires WF, so all 36 simplifications used the CPU. These instrumented
replays are excluded from the timing table.

## Equivalence to stock

The GPU and stock processes produced identical stdout in all 64 pairs.
All 32 recorded pairs matched in the encoded tree tables and metadata,
excluding provenance. The checks ran after timing. The final XY coordinates
also matched the individual locations in the first stock tree file for
each seed and size.

## What was measured

The [2D nonWF model](../../../../tests/gpu/nonwf_spatial.slim) starts with N diploids on a
periodic unit square. Parents mate locally, offspring disperse and local
density affects survival. N is a target. The number of survivors varies.
The interaction radius is 2/√N in these runs, keeping the expected neighborhood
size approximately constant. The chromosome is 1 Mb. The mutation and
recombination rates are 2 × 10⁻⁸ and 10⁻⁸ per base, respectively. Recording
uses a 17-tick simplification interval.

The [runner](../../spatial_benchmark.py) holds the model defaults fixed
across sizes. The [compatibility suite](../gpu_wf_fuzz/README.md#spatial-nonwf)
varies genetic rates and simplification intervals. It checks equivalence across a wider set of model parameters.

Each fresh process includes startup, simulation, four snapshots and final
output, including a tree file when enabled. Both members of each pair ran in
sequence on the same CPU. Order alternated by seed, repeat and recording
setting. We averaged wall times within each seed and divided mean stock time
by mean GPU time, weighting seeds 41 and 42 equally. The range gives the
smallest and largest individual paired ratios.

The serial reference was SLiM 6.0.1 at `e32a30e7` with SHA-256
`a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f`.
The [GPU binaries](../gpu_wf_sparse/builds.csv) are from `1a3cec56`.
Each used one A100 PCIe 80 GB. The host has two AMD EPYC 7742 processors.
All three smaller sizes ran on CPU 20 and GPU 0. At N = 100,000 the first,
second and fourth repeats used CPU 81 and GPU 1 for seed 41 and CPU 86 and
GPU 2 for seed 42. The third repeat used CPU 20 and GPU 0 for both seeds.
Independent pairs could run concurrently on separate devices.

The [WF panel](../gpu_wf_sparse/README.md) keeps its original 5,000-tick
measurements and archived stock times. The spatial panel uses the 140-tick
model and fresh pairs. The dashed line marks equal wall time. Both panels
share logarithmic axes. Compare each GPU run with its own stock baseline.
The panels differ in workload and duration, which matters for process startup.

## Reproduce

From the repository root, use Python 3.11 or newer, Matplotlib and
[tskit](../../../../tests/gpu/requirements-wf.txt). To redraw from the saved data, run

```sh
d=benchmarks/gpu
out=$(mktemp -d)
python3 "$d/wf_stock_speedup_plot.py" "$out"
python3 "tests/gpu/test_spatial_benchmark.py"
```

Open `slim_gpu_speedup.svg` directly in a browser. Hover over a marker for
both wall times, the speedup and, for the spatial panel, the paired range.

To remeasure, [build](../../../../gpu/WF_LOOP.md#build-and-run) one executable
and set `gpu` to its path. To reproduce the historical data, set `gpu`
to the directory of archived builds instead. Choose a local CPU and GPU. The following
example runs pairs sequentially on one device and archives all stock outputs.
Use a new directory for fresh measurements. To replay the GPU build against
existing references, replace `--save-stock` with `--reuse-stock` and use the
same cache and repeat numbers. Choose a new output CSV for each invocation.

```sh
stock="$d/.stock-cache/slim"
gpu="build/gpu/slim_gpu"
cache="$out/stock"
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$out/timings.csv" \
    --cpu 20 --repeats 4 --save-stock "$cache"
python3 "$d/wf_stock_speedup_plot.py" "$out" --spatial "$out/timings.csv"
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$out/coverage.csv" \
    --cpu 20 --seeds 42 --record on --diagnostics --reuse-stock "$cache"
```

For separate runs, pass all timing CSVs to `--spatial`. Use `--first-repeat`
to continue a series in a new file. Keep diagnostic CSVs separate.
The archived stock runs for this measurement are in the local directory
`benchmarks/gpu/.stock-cache/spatial-scaling`.
