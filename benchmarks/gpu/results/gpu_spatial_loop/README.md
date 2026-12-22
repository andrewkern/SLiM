# Periodic 2D nonWF performance

**A single 140-tick run starting at N = 100,000 averaged 264× stock
without tree recording and 224× with it.** At N = 10,000, a fresh
process averaged 29×. At that size, 64 independent runs sharing a
CUDA context achieved **299× and 242×** including startup, output and exit.

![Spatial speedups in individual runs and batches](speedup.svg)

## One simulation per process

The [original 2D model](../../../../tests/gpu/nonwf_spatial.slim) has a 1 Mb chromosome,
selection, recombination, nearest-neighbor mating, Gaussian dispersal
and density-dependent survival. N sets the starting size. At N = 100,000
there were up to 206,540 candidates competing after births. The simulation
writes four full snapshots with coordinates, ages, alleles and fitness,
then samples both random streams. Recorded runs also write a tree sequence.

| Starting N | Trees | Stock, s | GPU, s | Stock / GPU | Individual range |
|---:|:---|---:|---:|---:|---:|
| 100 | Off | 0.112 | 0.436 | 0.26× | 0.23–0.28× |
| 100 | On | 0.124 | 0.446 | 0.28× | 0.25–0.30× |
| 1,000 | Off | 1.133 | 0.467 | 2.43× | 2.18–2.79× |
| 1,000 | On | 1.232 | 0.463 | 2.66× | 2.45–2.89× |
| 10,000 | Off | 13.661 | 0.478 | 28.6× | 25.8–30.0× |
| 10,000 | On | 14.994 | 0.522 | 28.7× | 25.2–30.2× |
| 50,000 | Off | 118.284 | 0.733 | 161× | 147–182× |
| 50,000 | On | 118.269 | 0.877 | 135× | 124–155× |
| 75,000 | Off | 173.740 | 0.865 | 201× | 173–232× |
| 75,000 | On | 203.280 | 1.026 | 198× | 175–233× |
| 100,000 | Off | 289.841 | 1.099 | 264× | 174–364× |
| 100,000 | On | 321.634 | 1.434 | 224× | 153–250× |
| 200,000 | Off | 564.711 | 1.584 | 356× | 344–378× |
| 200,000 | On | 598.735 | 2.453 | 244× | 238–248× |

The [individual measurements](timings.csv) at N = 100, 1,000, 10,000
and 100,000 use all 64 [archived stock runs](../gpu_spatial/timings.csv),
including the fastest and slowest pairs. At these sizes each row
covers four repeats of seeds 41 and 42. At N = 50,000 and 75,000 we
ran both seeds, each with three GPU launches and one stock reference.
At N = 200,000 we used the same design with seed 41 alone. All ratios
divide mean stock wall time by mean GPU wall time for the same
workload. Shading in the chart spans the individual process ratios.
N = 75,000 averaged 201× and 198×. The first size tested to clear
200× on average with both settings was 100,000. Host load varied.
At N = 100,000 with recording, the stock times span 228–358 s and
GPU times span 1.39–1.49 s. Individual comparisons can fall below
200× even when the average clears it.

## How many short runs cover startup?

For a single 140-tick run at N = 10,000, 200× requires just 68 ms
without trees or 75 ms with them. The [CUDA startup probe](startup.csv)
spent 218–286 ms in its first runtime call, `cudaFree(nullptr)`,
before running a kernel. Even when another process held a context on
the same device, a fresh process took 259–284 ms for that call. The
probe's total wall time also includes allocating and releasing 1 MiB
each of device and pinned host memory.

One process can run many independent simulations in sequence. Each
gets a fresh community, seed, ID counters, output directory and files.

At N = 10,000, 32 was the smallest batch size tested that exceeded
200× in every repeat with both settings.

| Seeds | GPU processes per setting | Trees off, s | Speedup | Trees on, s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 0.590 | 46× | 0.674 | 44× |
| 4 | 3 | 0.667 | 106× | 0.778 | 98× |
| 8 | 3 | 0.874 | 173× | 1.015 | 161× |
| 16 | 3 | 1.380 | 215× | 1.688 | 191× |
| 32 | 3 | 2.007 | 300× | 2.878 | 229× |
| 64 | 3 | 4.163 | 299× | 5.643 | 242× |

Each group starts at seed 41. [Two-seed measurements](pairs.csv) use one
GPU process per setting. The [4 to 32 seed batches](batch_sizes.csv)
and [64 seed batches](batch.csv) use three each. At 64 seeds the archived
serial processes totaled 1,243.19 s without trees or 1,365.16 s with
trees. The GPU process took 4.163 s or 5.643 s on average, including
initialization and shutdown. All three 64-seed batches exceeded 200×
in each setting. Batch wall time appears on each job row and counts
once per process. Loading the stock archive and checking results happen
outside the timers.

The wider set of stock runs averaged 19.42 s and 21.33 s per seed.
The historical two-seed comparison averaged 13.66 s and 14.99 s.
The seeds and host load differ. Use the stock references paired with
each job. The single-run harness captures stdout through pipes. In batch
mode the GPU worker writes the same output to per-job files.

For on-demand submissions, [response times](stream.csv) include the delay
from submitting one seed until its output directory is ready. The first
request also includes launching the Python CLI. In two 18-job processes
using seeds 41–56 followed by 41 and 42 again, the first responses took
435 ms and 479 ms. Subsequent requests averaged 56 ms and 67 ms.
The timing table and chart use whole processes.

## Longer simulations starting at N = 10,000

| Ticks | Trees | Stock, s | GPU, s | Stock / GPU | Individual range |
|---:|:---|---:|---:|---:|---:|
| 1,000 | Off | 156.76 | 0.756 | 207× | 188–219× |
| 1,000 | On, explicit Z | 179.09 | 1.098 | 163× | 154–184× |
| 2,200 | Off | 707.48 | 1.751 | 404× | 389–423× |
| 2,200 | On, explicit Z | 690.50 | 2.413 | 286× | 270–312× |
| 2,200 | On, allocator control | 714.79 | 2.234 | 320× | 285–343× |

[Long runs](long.csv) use three fresh GPU processes per setting and one
stock reference, seed 41. The live population grows to 15,428 at tick
1,000 and 45,047 at tick 2,200. These results reflect both the longer
duration and the changing population.

**Unused Z in stock output.** In the unmodified long recorded runs,
stdout matched but strict table equality failed. The only differences
were the unused Z coordinate of 2,629 individuals at 1,000 ticks and
25,663 at 2,200. Two independent stock launches at 2,200 ticks differed
in 4,251 Z entries. The [diagnostic comparisons](z_diagnostics.csv)
preserve those failures. They are excluded from all speedups.

The [stock constructor](../../../../core/individual.cpp#L101) leaves unused
coordinates uninitialized in ordinary builds. [Tree output](../../../../core/species.cpp#L9577)
serializes all three. The GPU build initializes unused coordinates to zero.
For the plotted long-run comparison, both builds set `p1.individuals.z = 0.0`
immediately before export. This can force a GPU-to-host handoff.
The allocator control instead runs the unchanged model with
`MALLOC_PERTURB_=255` on both builds, using a separate stock cache.
Both controls passed with all location columns included.

## Where the speedup comes from

The [previous GPU version](../gpu_runtime_tuning/README.md) accelerated
spatial queries. Reproduction still invoked Eidos once per adult. At
N = 10,000, that meant about 1.42 million callbacks in 140 ticks.
The [resident loop](../../../../gpu/SPATIAL.md) keeps survivors, mutations,
positions and ancestry on the device. It batches pairing, dispersal,
inheritance, competition, fitness and survival while maintaining SLiM's
draw order. The host resolves exceptional draws and runs other script
events. Snapshots can read the device state directly.

The [coverage traces](coverage.csv) show 139 resident steps per run
after initialization, 140 density grids, 139 mate grids and zero
restores across all seven starting sizes. Every recorded trace includes
nine resident simplifications. The same binary runs each size.

In the [N = 10,000 instrumented runs](stages.csv), median warm time
was 65.2 ms without recording and 90.2 ms with recording. The table
uses jobs 2–16 from a separate trace for each setting. The
[N = 100,000 traces](stages_100k.csv) used a fresh process per setting,
seed 42, with stdout redirected to a file. Timers are inclusive. Work
overlaps and the tree writer can trigger a simplification.

| Stage, ms | 10k off | 10k on | 100k off | 100k on |
|:---|---:|---:|---:|---:|
| Initial tick including any CUDA startup | 4.4 | 6.1 | 444.9 | 470.7 |
| Reproduction draws | 12.2 | 12.4 | 123.8 | 135.6 |
| Device update through survival and allele counts | 15.3 | 16.5 | 68.6 | 89.8 |
| Queue next mating and event scan | 6.5 | 6.6 | 7.5 | 7.2 |
| Late readouts | 8.9 | 9.0 | 114.4 | 115.2 |
| Simplification | — | 10.3 | — | 68.7 |
| Tree file output | — | 7.6 | — | 149.3 |

The initial tick in job 1 of the 10k traces took 314 ms without
recording and 306 ms with recording. Including the first job and process
shutdown is especially important when comparing small batches.

### Comparison with the previous GPU build

The [paired build measurements](builds.csv) use seeds 41 and 42, CPU 20
and GPU 0. For each seed and recording setting both builds wrote to
files. We reversed their order between seeds and between settings.
Both passed the same stock output checks. The single-run comparison
above captures output through pipes, so its absolute times differ.

| Model | Starting N | Trees | Previous GPU, s | New GPU, s | Previous / new |
|:---|---:|:---|---:|---:|---:|
| Spatial, 140 ticks | 10,000 | Off | 5.776 | 0.518 | 11.1× |
| Spatial, 140 ticks | 10,000 | On | 6.759 | 0.572 | 11.8× |
| Spatial, 140 ticks | 100,000 | Off | 47.262 | 0.786 | 60.1× |
| Spatial, 140 ticks | 100,000 | On | 66.727 | 1.045 | 63.9× |
| WF, 5,000 ticks | 10,000 | Off | 0.995 | 0.947 | 1.05× |
| WF, 5,000 ticks | 10,000 | On | 1.481 | 1.522 | 0.97× |
| WF, 5,000 ticks | 100,000 | Off | 2.727 | 2.747 | 0.99× |
| WF, 5,000 ticks | 100,000 | On | 5.241 | 5.195 | 1.01× |

At N = 100,000 both WF timings changed by less than 1%. This small
sample cannot resolve changes of a few percent.

## Validation and reproduction

All reported timings passed comparison with archived stock stdout
and, for recorded runs, every tskit table except provenance. This
includes the inactive Z coordinate, mutation stacks, node IDs,
pedigrees and XY positions. The spatial model prints full-precision
locations, fitness values and samples from both random streams.

The [spatial suite](spatial.csv) exercises 28 models in fast and audit
modes with both recording settings. It checks continuous device
execution, handoffs and re-entry, unsupported callbacks, stacked
mutations, changes in rates, and remembered samples. In audit mode,
SLiM replays the random draws, tskit independently checks each
resident simplification and the final population returns to the host.
NVIDIA Compute Sanitizer reported no bounds, initialization or
synchronization errors at N = 10,000 with recording. Its race checker
reported zero hazards on the 127-individual no-edit model.

The [randomized runs](random.csv) added 34 models spanning eight
starting sizes from 100 to 10,000. We varied seeds, mutation rates,
recombination rates and simplification intervals. All 68 fast runs
stayed on the device for 139 ticks. Their 68 audit counterparts ran
the host loop to compare each GPU fitness value to SLiM's own result.
Run the [comparison package](../../../../tests/gpu/WF_EQUIVALENCE.md) from the
repository root to reproduce both groups.

```sh
d=benchmarks/gpu
check=$(mktemp -d)
python3 "tests/gpu/fuzz_wf.py" "$d/.stock-cache/slim" "build/gpu/slim_gpu" \
    "$check/small" --stock-cache "$d/.stock-cache" --scenario spatial \
    --seed 35497 --cases 5 --population 100 255 512 1025 2048 4095
python3 "tests/gpu/fuzz_wf.py" "$d/.stock-cache/slim" "build/gpu/slim_gpu" \
    "$check/medium" --stock-cache "$d/.stock-cache" --scenario spatial \
    --seed 35497 --cases 2 --population 8191 10000
```

The separate numerical test compared the GPU text writer against
`snprintf` at 9, 17 and 18 significant digits. All 2,363,510 supported
values matched, including the lengths computed by the first pass.
Another 24,780 inputs correctly selected the host formatter.
[Instructions for the standalone test](../../../../gpu/SPATIAL.md#check-the-output-formatter)
include the CUDA build command.

Neighbor queries matched stock on 439 grids for each of seeds 41, 42
and 7001. Two batches of 21 jobs changed N, rates and tree recording
within a process, then repeated earlier seeds. All matched their
individual stock processes. Three streamed jobs from the installed
package also passed with repeated seeds.

The [suite summaries](validation.csv) cover the same executable at
every size. All 2,946 comparisons in the full WF suite passed, with
1,473 recorded. The 80 short-chromosome comparisons use stock's
default mutation-run padding to avoid a known crash. The other 2,866
WF comparisons use matching settings. Suites overlap. The output
fingerprint for each suite is a SHA-256 over its sorted results,
including case, family, seed, N, tree setting, mode, stock padding
and stdout hash. The final full WF set agreed with the earlier
independent sweep on all those fields.

SLiM's 37,372 built-in checks and Eidos' 7,602 checks passed, as did
35 Python tests and both comparison-package CTest targets. The suite
summaries used Python 3.12.8 with tskit 1.0.2. The spatial benchmark
timings used Python 3.10.20 with tskit 1.0.1.

The timings used serial Release builds on an AMD EPYC 7742 host with
NVIDIA A100 PCIe 80 GB GPUs. Each process was pinned to one CPU and
used one GPU. Each spatial speedup pairs GPU and stock on the same
logical CPU. We kept traces and audits separate from the wall times.
The [shared-host pilot](shared.csv) ran alongside validation on a
second GPU, before the buffer-padding fix. It is separate from the
table and chart.

| Executable | SHA-256 |
|:---|:---|
| Stock SLiM 6.0.1, e32a30e7 | a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f |
| Previous GPU, c2aba855 | 4dfd2d5f434b5c53d9a3cf889aa063e526b792b0da5bae5ea381717228dab4ef |
| GPU, built on c2aba855 | ee21e30636aca024529258bf044f12280dfc894dd73eab3957cc279aac8f7a3d |
| Pilot | 6fb7ba1afde1e0e97d10df87edf5d1a2f0b1706aedd2676e9de2ac574f6fc59d |

See the [build and benchmark instructions](../../../../gpu/SPATIAL.md).
From the repository root, verify the saved data, inspect the ratios
and reproduce the SVG with the following commands.

```sh
d=benchmarks/gpu
r=$d/results/gpu_spatial_loop
python3 "$r/verify.py"
python3 "$r/verify.py" --cache "$d/.stock-cache"  # with the original archive
python3 "$d/spatial_summary.py" "$r"/{timings,pairs,batch_sizes,batch,long,shared}.csv
MPLBACKEND=Agg python3 "$r/plot.py"
```
