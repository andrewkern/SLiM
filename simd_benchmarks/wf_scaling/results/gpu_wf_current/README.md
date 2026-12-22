# Nonspatial Wright–Fisher speedup

At N = 100,000 the GPU build ran the 5,000-tick WF example **209× faster
than stock with tree recording off and 205× faster with it on**. At
N = 200,000 the speedups were **229× and 238×**. At N = 100, serial
SLiM finished sooner in both settings.

![GPU speedup for a single 5,000-tick WF simulation](wf_speedup.svg)

[Side by side with spatial nonWF](wf_spatial_speedup.svg) ·
[Mean times and ranges](summary.csv) · [Individual processes](timings.csv)

| Diploids | Stock off, s | GPU off, s | Speedup | Stock on, s | GPU on, s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.095 | 0.577 | 0.16× | 0.331 | 0.762 | 0.43× |
| 1,000 | 0.958 | 0.838 | 1.1× | 3.473 | 1.143 | 3.0× |
| 10,000 | 14.496 | 0.924 | 15.7× | 49.344 | 1.465 | 33.7× |
| 50,000 | 147.488 | 1.374 | 107× | 329.562 | 2.583 | 128× |
| 75,000 | 256.904 | 1.784 | 144× | 549.278 | 3.471 | 158× |
| 100,000 | 485.453 | 2.325 | 209× | 898.975 | 4.390 | 205× |
| 200,000 | 941.657 | 4.110 | 229× | 1,946.836 | 8.177 | 238× |

These speedups compare the GPU branch with stock SLiM. In the
[paired comparison with the previous GPU build](../gpu_spatial_loop/README.md#comparison-with-the-previous-gpu-build),
the spatial changes affected WF wall time by less than 1% in both
settings at N = 100,000.

## What was timed

The [WF benchmark](../../gpu/wf_fuzz_models.py) runs one fixed diploid
population on a 1 Mb autosome. It uses the [selection model](../../selection.slim)
with mutation and recombination rates of 10⁻⁸ per base per tick. New
mutations are 70% neutral and 30% deleterious with a gamma distribution
of mean −0.01 and shape 0.2. Dominance is 0.5. Mutation-run experiments
are off. Recorded runs include neutral mutations.

Each [timing](../../gpu/end_to_end.py) spans one process from launch to
exit, including CUDA startup, 5,000 fitness updates, output and any tree
file write. The clock stops before validation. Each GPU run matched
stock stdout, including mutation counts, all final fitness values and
the next 16 uniform draws. Recorded runs matched the encoded tskit tables
including metadata, ignoring provenance. The first fitness update seeded
one uninterrupted interval of 4,999 [resident steps](../../gpu/WF_LOOP.md).

Each point divides mean stock wall time by mean GPU wall time. We used
seeds 41 and 42 with one stock reference and four fresh GPU processes per
seed, size and tree setting. Each stock time occurs four times in the
CSV. The shading spans the eight individual stock/GPU ratios. Hovering
over a mark in a standalone SVG shows both times and the range.

We reused the 16 stock references from [the previous comparison](../gpu_runtime_tuning/README.md)
for N = 100, 1,000, 10,000 and 100,000, measured December 20, 2026.
The other 12 references and all 112 GPU timings were collected December
22, 2026. Stock and GPU runs used the same shared AMD EPYC 7742 host
at different times and on different logical CPUs. The CSV reports both
CPU IDs. Several stock jobs ran concurrently on separate cores. GPU
timings ran one at a time on CPU 17 and one NVIDIA A100 PCIe 80 GB.
CPU load and startup variation affect the ratios.

The [two-panel figure](wf_spatial_speedup.svg) uses the same log scale
for both models. The [spatial measurements](../gpu_spatial_loop/README.md)
cover single 140-tick runs at the same starting sizes. In the spatial
model the number of individuals changes over time. Each panel compares
GPU and stock times for its own model. The spatial panel includes all
[94 single-run measurements](../gpu_spatial_loop/timings.csv).

## Reproduce

From the repository root, rebuild both SVGs and the WF summary using
Python 3.9 or later. This step needs only the two timing CSVs and the
Python standard library.

```sh
python3 simd_benchmarks/wf_scaling/results/gpu_wf_current/plot.py
```

The same GPU executable ran all sizes. It contains the [spatial
loop](../../gpu/SPATIAL.md) and WF code from `25ff3988`. Stock was serial
SLiM 6.0.1 at `e32a30e7`. The WF comparisons used tskit 1.0.2.

| Executable | SHA-256 |
|---|---|
| Stock | `a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f` |
| GPU | `ee21e30636aca024529258bf044f12280dfc894dd73eab3957cc279aac8f7a3d` |

To collect a fresh series, [build the executable once](../../gpu/WF_LOOP.md#build-and-run).
The Bash example uses the local [stock archive](../gpu_release/README.md)
and writes to a new directory. Adjust the paths, CPU and GPU for another
host. If starting with an empty archive, put the serial binary at
`$cache/slim` and replace `--reuse-stock` with `--save-stock` on the
first pass through each size.

```bash
set -e
d=simd_benchmarks/wf_scaling
g="$d/gpu"
z="$d/results/gpu_wf_current"
cache="$d/.stock-cache"
out=$(mktemp -d)
cpu=17
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
sizes=(100 1000 10000 50000 75000 100000 200000)
for repeat in 1 2 3 4; do
    if (( repeat % 2 )); then
        seeds=(41 42)
        order=("${sizes[@]}")
    else
        seeds=(42 41)
        order=(200000 100000 75000 50000 10000 1000 100)
    fi
    for n in "${order[@]}"; do
        python3 "$g/end_to_end.py" "$cache/slim" "$g/build/runtime/slim_gpu" \
            "$out/wf-$n-$repeat.csv" --population "$n" --steps 5000 --cpu "$cpu" \
            --seeds "${seeds[@]}" --resident-loop --require-records \
            --require-full-fitness --reuse-stock "$cache/runs"
    done
done
python3 "$z/collect.py" "$out" "$cache" --cpu "$cpu" --device "$CUDA_VISIBLE_DEVICES" \
    --population "${sizes[@]}" --out "$out/timings.csv"
```

[The collector](collect.py) checks the archived command, script, binary,
stdout and tree digests against the saved references and pairs the times.
To refresh the figures, review the new CSV, put it beside [plot.py](plot.py)
as `timings.csv`, and run the plot command again.
