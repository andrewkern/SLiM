# Sparse events in the GPU-resident WF loop

At 100,000 diploids, the [new loop](../../../../gpu/WF_LOOP.md) completed the
5,000-tick benchmark **2.09× faster without tree recording and 2.03×
faster with recording** than the previous GPU executable. These figures
compare mean wall times from fresh processes. The twofold target applies
to this population size and model. Startup and dispatch limit the benefit
at small N.

![Paired speedups at four population sizes with recording off and on](paired.png)

## End-to-end times

| Diploids | Trees | Stock (s) | Previous GPU (s) | New GPU (s) | Previous / new | Stock / new |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | Off | 0.095 | 1.118 | 0.925 | 1.21× | 0.10× |
| 100 | On | 0.331 | 1.335 | 1.143 | 1.17× | 0.29× |
| 1,000 | Off | 0.958 | 1.477 | 1.250 | 1.18× | 0.77× |
| 1,000 | On | 3.473 | 2.065 | 1.619 | 1.28× | 2.15× |
| 10,000 | Off | 14.496 | 1.679 | 1.336 | 1.26× | 10.85× |
| 10,000 | On | 49.344 | 2.793 | 2.198 | 1.27× | 22.45× |
| 100,000 | Off | 485.453 | 5.121 | 2.445 | 2.09× | 198.57× |
| 100,000 | On | 898.975 | 9.469 | 4.656 | 2.03× | 193.09× |

The [paired runs](timings.csv) behind the [plot](../../wf_speedup_plot.py) compare `e57ad275` and `1a3cec56` on one
A100 PCIe 80 GB, GPU 0, with the simulator pinned to CPU 20.
[Executable hashes](builds.csv) identify the exact builds. The baseline
matches the [previous comparison suite](../gpu_wf_fuzz/builds.csv).
Each trial includes process startup, CUDA initialization, simulation,
final output and exit. Python checks the results outside the timer.
The trials use the default graph depths, with audits and profiling off.

The [model](../../../../tests/gpu/wf_fuzz_models.py) uses the [selection
parameters](../../selection.slim) on one 1 Mb diploid autosome. The
per-base mutation and recombination rates are both 10⁻⁸. Mutations
are 70% neutral and 30% gamma distributed with mean −0.01 and shape 0.2.
Dominance is 0.5. The single, fixed-size WF deme starts empty of
mutations. Both executables disable mutation-run experiments.

Each of two series alternated the build order, reversing it between seeds
41 and 42 and on every repeat. Each series has four repeats per seed at
N = 100,000 and two per seed at the smaller sizes. The first series
overlapped validation on other GPUs. The second ran after those jobs
finished. The host was shared. We include every timed pair, including a
slow pair in the first series. The table divides arithmetic means,
weighting the seeds equally. The [archived stock runs](../gpu_100k/README.md)
supply a single wall time and reference output per size, recording setting
and seed. The repeated stock values in the CSV refer to the same runs.
The stock speedups are historical comparisons.

Variation at N = 100,000

| Trees | First series | Second series | Median pair | Range of pairs | Pairs ≥ 2× |
|:---|---:|---:|---:|---:|---:|
| Off | 2.00× | 2.20× | 2.16× | 1.59–2.29× | 15/16 |
| On | 2.08× | 1.98× | 2.02× | 1.83–2.25× | 8/16 |

A separate [earlier series](timings_9da2d2bd.csv) on CPU 29 and GPU 1
measured 2.23× off and 2.13× on at N = 100,000. That
[build](builds_9da2d2bd.csv), `9da2d2bd`, predates the one-time
initialization of unused event buffer slots. These earlier times are
excluded from the table.

## Controls

The [control runs](controls.csv) used the same final executable and
model at N = 100,000. Each of four blocks ran all four configurations
in a different order on CPU 20 and GPU 0. Each configuration ran twice per seed and
recording setting. The times below are means within that experiment.

| Configuration | Recording off (s) | Recording on (s) |
|:---|---:|---:|
| Default | 2.739 | 5.390 |
| `--legacy-spans` | 4.512 | 7.274 |
| `--eager-mutations` | 3.354 | 6.900 |
| Both controls | 5.278 | 8.877 |

The earlier scan required 34,854,468 RNG spans at seed 41 and 34,862,467
at seed 42. The new scan uses **4,999 checkpoints**, one per resident
generation. CUDA reconstructs parent draws and strand refills from those
checkpoints and a list of extra draws at events. SLiM still controls
random draws for variable-length samplers. The host reserves mutation
IDs in stock order and constructs the surviving objects at a host
boundary. The controls interact because deferral also allows CUDA to
resolve eligible mutation types.

All timed runs stayed resident for 4,999 consecutive generations.
At N = 100,000 with recording enabled, CUDA handled all 243
simplifications for each seed. Of these, 242 kept the genealogy on
the device. The final output brings the tables back to the host.
The new code sorts each new cohort of edges ahead of the previous
records. Buffered mutation rows count toward the adaptive simplification
schedule before the host writes them to the tables.

## Profile

Separate runs measured seed 41 at N = 100,000 on CPU 20 and GPU 0.
The [user-space CPU samples](cpu.csv) came from `perf` at 990 Hz.
[Stage timers](stages.csv) include nested work and synchronization.
Nsight Systems recorded [kernel times](kernels.csv),
[transfers](transfers.csv) and [graph counts](graphs.csv). The host
and CUDA streams overlap, so these times cannot be added to obtain
elapsed time.

* [Processing candidate events](../../../../gpu/wf/wf_sparse.inc) accounted for
  44.69% of CPU samples with recording off and 22.29% with it on.
  The entire draw stage took 1.08 s off and 1.11 s on.
* With recording, resident tree processing took 1.45 s. The two CUDA
  ancestry sweeps took 0.60 s combined, including 0.51 s in the
  warp-based sweep.
* Fitness evaluation took 0.52 s of GPU time with either setting.
  The 9,998 launches include a guarded second pass that returns
  immediately when no selected allele has fixed. Fitness overlaps the
  histogram and allele tally, which together took about 0.52 s.
* Each of the 4,999 graph launches executed 19 kernels without a copy
  inside the graph. Outside the graphs, the recorded run transferred
  923 MB to the device and 1,138 MB to the host.

## Validation

Every timed run matched the archived mutation count, selected count,
ordered vector of individual fitnesses at 17 significant digits, and
next 16 random draws. For recorded runs, the comparison checked encoded
tskit tables, including row order and metadata, excluding provenance.
A file UUID can also differ. Those checks establish equality for the
tested data, without implying identical whole-file bytes or a guarantee
for untested models.

* The [full WF suite](validation.csv) matched 2,866 comparisons with the
  same settings and 80 short-chromosome controls across 24 sizes. Of
  2,946 comparisons, 1,473 recorded trees. The audits verified 182,187
  resident generations. The [80 controls](../gpu_wf_fuzz/README.md#short-chromosomes)
  use stock's default mutation-run padding for 2–9 base chromosomes
  because unpadded stock crashes there. The GPU runs without padding.
* The suite exposed stale cached fitness in an intermediate build when a
  selected mutation fixed in the last generation before a read. All 22
  previously failing comparisons passed after changing the order of
  operations. The GPU now repeats the ordered fitness product when a
  selected fixation changes the effects, before building the next parent
  table. The [replay commands](../../../../tests/gpu/WF_EQUIVALENCE.md#checking-cached-fitness-at-fixation)
  cover three of these models.
* [Three continuations](continuations.csv) at N = 10,000 started at tick
  80,000. Their 2,600-tick outputs matched stock byte for byte in production
  and audit modes, with 26 resident intervals each. The
  [transition and stress models](models.csv) cover script boundaries,
  changing maps, allele stacks, remembered ancestors and ancestry-only
  recording. All four timing controls also passed a 500-tick recorded
  audit at N = 10,000.
* The [parent sampler](alias.csv) matched bundled GSL on 108,647 weight
  vectors across 23 sizes. This includes the previous 102,000 random
  vectors plus 289 fixed checks at each size, including 128 new tests
  for a single fractional deficit. The comparison checked the ordered
  sum, every alias index and each binary64 threshold across 942,831,056
  columns.
* The installed 12-case fast check and all 16 exploratory [nonWF
  comparisons](nonwf.csv) passed. The resident loop targets one eligible
  WF population. The multiple-deme and nonWF checks test compatibility
  and fallback behavior. These timings describe the single-deme WF case.
* A separate clean Release build passed the recorded 5,000-tick audit at
  N = 100,000, seed 41 and the default graph depth of one. The suite
  benchmark uses depth two. With acceleration disabled, 37,372 SLiM
  and 7,602 Eidos checks passed. CUDA Compute Sanitizer reported no
  memory, synchronization or race errors on the recorded uniform model
  at N = 1,025. Its initialization check passed that model and four
  additional cases covering fixation, changing maps, remembered samples
  and restart.

## Reproduce

The two archived revisions below used one executable per target N.
For the [runtime-size build](../gpu_runtime/README.md), follow the
[build instructions](../../../../gpu/WF_LOOP.md#build-and-run) once and pass
the same executable at all sizes.
The local example uses archived stock references and the matching
executables saved under `gpu/build`. These are machine-local files.
On a new machine use `--save-stock` for the first timing run per model
and seed and `--reuse-stock` for subsequent runs. The
[comparison guide](../../../../tests/gpu/WF_EQUIVALENCE.md) describes how to fill
a new suite cache with `--stock-cache`.

From the repository root, choose a local core and device. This Bash
example runs one series at N = 100,000. Repeat for the second series.
For the three smaller sizes use two repeats per seed.

```bash
set -e
d=benchmarks/gpu
previous_builds="simd_benchmarks/wf_scaling/gpu/build"
a="$d/.stock-cache"
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
n=100000
for rep in 1 2 3 4; do
    for seed in 41 42; do
        builds=(e57ad275 1a3cec56)
        if (( (rep + seed) % 2 )); then builds=(1a3cec56 e57ad275); fi
        for rev in "${builds[@]}"; do
            python3 "$d/end_to_end.py" "$a/slim" "$previous_builds/$rev/$n/slim_gpu" \
                "$out/$n-$rep-$seed-$rev.csv" --population "$n" --cpu 20 \
                --seeds "$seed" --resident-loop --require-full-fitness \
                --require-records --reuse-stock "$a/runs"
        done
    done
done
```

Add `--legacy-spans`, `--eager-mutations` or both to the final build
for the controls. To regenerate the figure from the checked-in data,
run `python3 "$d/wf_speedup_plot.py"` with Matplotlib installed.
To plot speedup over serial stock alongside the
[2D spatial nonWF results](../gpu_spatial/README.md), run
`python3 "$d/wf_stock_speedup_plot.py" "$out"`. This writes
`slim_gpu_speedup.png` and a scalable `slim_gpu_speedup.svg`.
Run verification separately from timings. The
following commands use existing stock results only.

```bash
for suite in fast full nonwf; do
    python3 "tests/gpu/fuzz_wf.py" "$a/slim" "$previous_builds/1a3cec56" "$out/$suite" \
        --cpu 20 --suite "$suite" --reuse-stock "$a"
done
```

Build [check_wf_alias.cu](../../../../tests/gpu/check_wf_alias.cu) as shown in
the [original instructions](../gpu_wf_loop/README.md#reproduce).
For each N in [alias.csv](alias.csv), pass `--fuzz` followed by
`random_vectors` and `first_seed` from that row.
