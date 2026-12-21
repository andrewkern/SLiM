# GPU-resident WF generation loop

The [loop](../../gpu/WF_LOOP.md) ran the [selection and recombination
model](../../selection.slim) for 5,000 ticks, with a 1 Mb diploid autosome
and mutation-run experiments disabled. At 100,000 diploids with tree
recording, the average whole process took **9.66 s**, down from **40.95 s**
on the previous GPU branch. Each run used one A100 PCIe 80 GB.

## End-to-end wall time

| Diploids | Recording | Stock (s) | ae0729b6 (s) | Resident loop (s) | Prior GPU / loop | Stock / loop |
|---:|:---|---:|---:|---:|---:|---:|
| 100 | Off | 0.095 | — | 0.740 | — | 0.13× |
| 100 | On | 0.331 | — | 0.973 | — | 0.34× |
| 1,000 | Off | 0.958 | — | 1.029 | — | 0.93× |
| 1,000 | On | 3.473 | — | 1.495 | — | 2.32× |
| 10,000 | Off | 14.496 | 2.956 | 1.251 | 2.36× | 11.58× |
| 10,000 | On | 49.344 | 5.552 | 2.125 | 2.61× | 23.22× |
| 100,000 | Off | 485.453 | 26.098 | 5.434 | 4.80× | 89.33× |
| 100,000 | On | 898.975 | 40.950 | 9.665 | 4.24× | 93.02× |

The [raw timings](timings.csv) include startup, CUDA initialization,
simulation, final output and process exit. The stock wall times and
expected outputs came from the [stock archive](../gpu_100k/README.md).
Each archived number is a single run for that seed and arm. It appears
twice in the CSV because the GPU measurements were repeated. The table
uses ratios of mean wall times with equal weight for each seed.

The previous executable used the [CUDA parent sampler](../gpu_parent_draws/README.md)
with `--window`. Each GPU build ran twice per seed, in opposite orders.
Seed 41 used CPU 54 and GPU 1, seed 42 used CPU 56 and GPU 2. The smaller
100 and 1,000 trials used CPU 57 and GPU 0 for the resident loop alone.
The trials ran concurrently on a shared host. The GPU data are matched
within each size and seed. Stock timings came from earlier sessions, so
load and CPU placement can affect the ratios. At small N, process startup
and dispatch cost can outweigh the work saved.

A separate [clean Release rebuild](clean.csv) averaged 5.45 s off
and 9.30 s on at N = 100k. It reproduced the output and every residence
counter from the paired trials. The executable also passed the built-in
SLiM and Eidos tests with acceleration disabled in the benchmark build.

Every timed run matched the archived mutation counts, the final vector
of individual fitnesses at 17 significant digits and the next 16 random
draws. All recorded runs matched the encoded tskit tables with provenance
excluded. File UUIDs and provenance can differ. The benchmark does not
assert identical bytes for the entire `.trees` file.

## Residence

At 100k, one initial fitness pass seeded the device and 4,999 consecutive
generations consumed device state without materializing the population.
The graph depth was two. At seed 41 with recording, 2,785 graph launches
and 1,283 registry drains served those generations. In the same run,
242 scheduled simplifications retained nodes and edges on device. CUDA
also handled the final simplification after host materialization for output.
In both modes, [Nsight graph tracing](graphs.csv) counted 84,983 kernel
calls in graph nodes, 17 per resident generation. No copies were
attributed to graph nodes. Transfers occur outside the graph.
The last tree sequence contained 388,906 nodes, 477,422 edges and 30,145
trees. Sampling the separate [example](../../gpu/WF_LOOP.md) with
`nvidia-smi` gave process peaks of 2,250 MiB off and 2,970 MiB on.
These samples are specific to seed 41 and can miss short allocation peaks.

## Older populations

For N = 10,000, the [replay runner](../../gpu/replay.py) loaded saved
populations and timed 400 generations without tree recording. These
windows exclude process startup, snapshot loading and CUDA initialization.
Each contained 399 consecutive resident steps after a seed generation.

| Snapshot age | Stock ms/gen | ae0729b6 ms/gen | Loop ms/gen | Prior GPU / loop | Stock / loop |
|---:|---:|---:|---:|---:|---:|
| [20,000](replay_20k.csv) | 6.655 | 0.607 | 0.241 | 2.51× | 27.67× |
| [80,000](replay_80k.csv) | 9.219 | 0.624 | 0.276 | 2.26× | 33.26× |

The [summary tool](../../gpu/race_summary.py) takes the median of three
rotations within each seed, then the arithmetic mean of times and
geometric mean of ratios over seeds 41, 42 and 43. CPU 56 and GPU 2 ran the
GPU processes. Stock used the corresponding saved windows. Each replay
checks mutation counts and the next random draw. The [longer checks](continuations.csv)
compare the full populations.

## Profiles

Separate profiles used N = 100,000 and seed 41. The [CPU samples](cpu.csv)
use `perf record -e cpu-clock:u -F 499`. The [stage times](stages.csv)
include nested timers and host waits. With recording on, reproduction
took 5.01 s including 3.88 s preparing draws and events. Resident
simplification took 2.50 s including 0.46 s for mutation tracking and
0.31 s for site emission. Registry retirement took 1.20 s across all
callers. The host still handles variable-length event draws and SLiM
object bookkeeping.

Nsight Systems traced [kernel calls](kernels.csv) and [copies](transfers.csv)
with CUDA graph node tracing. The recording run spent 948 ms in the two
ancestry propagation kernels, 277 ms counting alleles and 221 ms computing
diploid fitness. Ten of the 4,999 parent tables consumed in that run needed
the device-side serial fallback. The fallback kernel is launched every
step and returns immediately for an ordinary table. Host-to-device and
device-to-host traffic totaled 2.17 GB and 1.28 GB with recording, or
1.80 GB and 0.82 GB without. GPU work overlaps host work. Adding profile
components will overstate the cost.

The [development trials](pilots.csv) measured major changes at seed 41
with diagnostic timers. Host load varied significantly, especially during
trial 8. An order-balanced test of that trial on the same host gave
36.16 and 30.90 s with host materialization against 17.66 and 16.36 s
with resident records. The trials include two discarded experiments.
The final configuration keeps the conservative capacity bound and uses
eight tally counters per ID for long runs with small registries.

At N = 1,000 and seed 41, the general sampler needed 4,185 sequential
GPU pairings over 4,999 tables. For N ≤ 1,024, the final sampler places
both stacks in shared memory and builds the whole table with one kernel.
In [separate trials](small.csv) using both orders and both seeds, this
reduced mean N = 1,000 wall time from 1.558 to 1.195 s with recording off
and from 2.117 to 1.650 s with recording on. At N = 100 the changes were
smaller and varied by seed. Both sizes still favor stock with recording off.

## Independent checks

* [Full audits and boundary cases](validation.csv) used separate runs
  from the timed ones. Over seeds 41 and 42, both arms at all four sizes
  checked 79,984 resident generations. Checks cover PCG event skips, decoded
  positions, ordered fitness totals, every GSL threshold and alias,
  every selected parent haplosome and registry order at each drain.
  The recorded runs checked all 1,949 simplifications against tskit,
  including 486 at 100k.
  A shorter 100k test also exercised ten generations in a single graph.
* The [small-model matrix](models.csv) compared complete output, including
  population dumps, with stock. It exercised different maps, zero events,
  multi-allelic sites, dense crossovers, zero parental weights, reseeding,
  long windows and recording without mutations. The registry growth case
  emitted 118,331 mutation rows before its first resident simplification,
  exceeding the initial 65,536 slots. It stayed resident for all 41 steps.
  A separate [transition test](../../gpu/wf_transitions.slim) exercised
  resizing, selfing, conversion policy and individual fitness scaling.
  These tests exposed a restart bug that was fixed by seeding the first
  table from SLiM's final parent weights after scaling.
* [Long continuations](continuations.csv) ran 2,600 ticks from each
  80k snapshot, with and without checks. All six matched the corresponding
  stock stdout byte for byte, including whole-population dumps, fitness
  checkpoints and future draws. Each mode encountered 52 fixations.
* The [standalone sampler](alias.csv) matched all 2,261 weight vectors
  across 14 population sizes. Seven came from simulation dumps. The
  synthetic cases include exact donor exhaustion, repeated ties, zero
  weights, subnormals and abrupt exponent changes. Compute Sanitizer
  found no shared-memory hazards at 1, 257, 1,000 and 1,024 columns. The 10k
  fixation test passed both memcheck and initcheck with recording on.
  The 100-diploid recorded fixation test also passed racecheck,
  synccheck and initcheck with graph depth ten.

One additional eight-base stress model with per-base mutation rate 0.08
and recombination rate 0.12 crashed the archived **stock** executable in
`Individual::_IncorporateEffects_Diploid` before the first dump. Stock
failed at N = 100 and 1,000, with recording off and on. Equivalence is
unverified for that case. The matrix includes the 16-base version with
both rates unchanged and the eight-base version with recombination off.
The [follow-up tests](../gpu_wf_fuzz/README.md#short-chromosomes)
identified the crossover error and checked the corrected GPU build
against stock with its default mutation-run padding.

## Reproduce

Follow the [build instructions](../../gpu/WF_LOOP.md) with a separate
output directory per N. Each command uses the binary for its stated
population. These examples assume the local stock archive. On another
machine, supply a matching serial stock build and use `--save-stock`
with a fresh directory on the first run of each new model. Keep
`--reuse-stock` on subsequent runs. Choose CPU and CUDA device IDs
available on the host.

```sh
d=simd_benchmarks/wf_scaling
g="$d/gpu"
a="$d/.stock-cache"
export CUDA_VISIBLE_DEVICES=1
python3 "$g/end_to_end.py" "$a/slim" "$work/wf/slim_gpu" "$work/time.csv" \
    --population 100000 --cpu 54 --resident-loop --require-full-fitness \
    --require-records --seeds 41 42 --reuse-stock "$a/runs"
python3 "$g/end_to_end_summary.py" "$work/time.csv"
python3 "$g/end_to_end.py" "$a/slim" "$work/wf/slim_gpu" "$work/audit.csv" \
    --population 100000 --cpu 54 --check-loop --check-trees --require-records \
    --require-full-fitness --require-resident-edges --require-radix-sites \
    --seeds 41 42 --reuse-stock "$a/runs"
python3 "$g/check_wf_models.py" "$a/slim" "$work/small/slim_gpu" "$work/models.csv" \
    --population 1000 --cpu 54 --seed 619 --reuse-stock "$a/runs"
```

The 100-diploid models used seed 631. For the previous GPU control,
run the same end-to-end timing command with the ae0729b6 executable,
using `--window` in place of `--resident-loop --require-records`.
The [snapshot tools](../../gpu/FAST.md) use 10,000-diploid executables.
With the current one at `$current` and ae0729b6 at `$previous`, run
the following. Add `--late` to the replay to select the 80k snapshots.

```sh
python3 "$g/replay.py" "$a/slim" "$a/slim" "$current" "$a/snapshots" "$work/replay.csv" \
    --cpu 54 --resident-loop --previous "$previous" --reuse-stock "$a/runs"
python3 "$g/race_summary.py" "$work/replay.csv"
python3 "$g/verify_resident.py" "$a/slim" "$current" "$a/snapshots" \
    --cpu 54 --resident-loop --seed 41 --reuse-stock "$a/runs"
```

The standalone alias check reads optional binary files of N doubles per
weight vector. The original version ran 161 generated cases without files.
The [current version](../gpu_wf_sparse/README.md#validation) runs 289. In Bash, use
the CMake build's bundled GSL include paths and static library.

```bash
read -ra includes <<<"$(sed -n 's/^CXX_INCLUDES = //p' "$work/base/CMakeFiles/slim.dir/flags.make")"
nvcc -O3 -arch=sm_80 -std=c++14 "${includes[@]}" -DSLIM_GPU_POPULATION=100000 \
    "$g/check_wf_alias.cu" "$work/base/libgsl.a" -o "$work/check_alias"
"$work/check_alias"
```
