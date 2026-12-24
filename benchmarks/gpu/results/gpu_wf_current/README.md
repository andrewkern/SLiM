# GPU speedup over serial SLiM

At 100,000 diploids and 5,000 ticks, the WF model took **2.20 s without
tree recording** and **3.95 s with recording**. Serial stock took 485.45 s
and 898.98 s. At 100 diploids, stock finished sooner in both settings.
The bounded models cover a different range of interactions and outputs.
For example, tripling the mosquito carrying capacity increased the speedup
from 59.2× to 228.3×.

![WF and periodic spatial scaling with recording off and on, followed by eight bounded spatial comparisons](wf_spatial_speedup.svg)

[Seconds and speedups](summary.csv) · [Individual process times](timings.csv) ·
[Build identifiers](builds.json) · [WF figure](wf_speedup.svg)

## Reading the figure

Each mark compares the **same script, inputs, arguments and seed** on
serial SLiM 6.0.1 (`e32a30e7`) and the CUDA build (`eeee7b1f`).
The upper panels share a logarithmic axis. A line extending left of 1×
means stock was faster. The lower panel uses a linear axis and shows the
tree setting used by each recipe. Hover over a mark in the SVG to see
seconds and the range of individual speedups.

* [Nonspatial WF](../../../../tests/gpu/wf_fuzz_models.py) keeps N fixed
  for 5,000 ticks. Its [1 Mb autosome](../../selection.slim) has selection,
  mutation and recombination. Mutation-run experiments are off.
* [Periodic 2D nonWF](../../../../tests/gpu/nonwf_spatial.slim) starts at
  N and runs for 140 ticks with nearest-neighbor mating, dispersal, and
  density-dependent survival. Both scaling models use seven sizes from
  100 to 200,000 and run with tree recording both off and on.
* [Bounded 2D nonWF](../../spatial_standard.py) uses the six
  [kr-colab models](https://github.com/kr-colab/spatial_sims_standard/tree/011c968cc75bfc1c1f1d3b8c9139f18a4968c848)
  and two mosquito variants. The [input notes](../spatial_standard/README.md#inputs-and-reproduction)
  describe habitat scaling, the SLiM 6 spelling of haplosomes, and the
  240-tick pika output schedule. The timings here use fresh processes
  from the pushed build.

## Measurement and validation

The benchmark ran on an AMD EPYC 7742 host. Each GPU process used
one pinned logical CPU and one NVIDIA A100 80 GB PCIe. We used the
ordinary executable without profiling or stage flags. Wall time
includes startup, CUDA initialization, simulation, all output and exit.
Input preparation, archive verification and comparison happen outside
the timer. One launch overlapped another compute job on its GPU. We
reran it and excluded the overlapping time.

The 36 settings use seeds 41 and 42. For each seed we averaged the
available stock times and took the median of three fresh GPU processes.
Each reported time averages the two seed estimates. Speedup divides
the stock time by the GPU time. Shading spans the six ratios of the
corresponding seed's mean stock time to each GPU time. It shows
variation across launches.

Of 120 distinct stock runs, 118 came from verified archives. The two
new references complete seed 42 at N = 200,000 for periodic nonWF.
The archive includes four stock repeats per seed for periodic N = 100,
1,000, 10,000 and 100,000 and one per seed elsewhere. Hardware placement
and host load varied. These measurements compare each model to stock.
The Pikas measurement illustrates the sensitivity to placement. The main
run took 2.56 s (90.8×). On the original card and core, four additional
launches of the same executable averaged 2.25 s (103.1×). We alternated
them with four runs of the earlier build, which averaged 2.10 s. The two
builds had identical CPU instructions and CUDA binaries. All eight control
runs matched stock and are separate from the plotted data.

All 216 timed GPU runs matched the corresponding standard output,
standard error and ordinary output files byte for byte. The 120 GPU
tree files passed the [tree comparator](../../../../tests/gpu/tree_compare.py),
including raw tables, indexes and stable provenance. Whole-file bytes can
vary with file UUIDs, timestamps, resource use and executable paths.

## Reproduce

From the repository root, rebuild the figures and summary with Python
3.9 or later. This step only reads the checked-in data.

```sh
z=benchmarks/gpu/results/gpu_wf_current
python3 "$z/plot.py"
```

For new timings, install the [test dependencies](../../../../tests/gpu/requirements-wf.txt)
and set `stock` to the independent serial binary and `source` to a local
checkout of the kr-colab repository containing the pinned revision.
Choose a free GPU, a logical CPU, a writable cache and a new output
directory. Keep the device available throughout the run. The collector
uses existing verified references and saves missing ones. A new cache
requires time for all the serial simulations.

```sh
z=benchmarks/gpu/results/gpu_wf_current
cache=benchmarks/gpu/.stock-cache
out=$(mktemp -d)/results
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
python3 "$z/collect.py" "$stock" build/gpu/slim_gpu "$out" \
    --cpu 87 --source "$source" --cache "$cache" --hardware "NVIDIA A100"
python3 "$z/plot.py" "$out"
```

Use `--bounded-stock DIR` to read a complete set of reference runs
previously saved by `spatial_standard.py`. The collector checks their
input and output hashes. A cache mismatch stops the comparison.
