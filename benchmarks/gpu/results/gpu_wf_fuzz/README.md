# Randomized WF comparisons with stock SLiM

The [packaged comparison runner](../../../../tests/gpu/WF_EQUIVALENCE.md) replays
this matrix with `--suite full`. Use `--fast` for twelve short cases.
These archived results predate [runtime population sizes](../gpu_runtime/README.md).
The updated executable covers resized demes and nonWF candidate batches
that the original size-specific builds skipped.

**All 2,866 WF comparisons with identical simulation settings matched stock**
after correcting a [short-chromosome crossover error](#short-chromosomes)
in the generated GPU build. Half had tree recording enabled. The tests
covered 24 compiled population sizes from 1 through 100,000 diploids
and audited 182,187 resident generations including the padding checks.

| Test | Stock references | GPU comparisons |
|---|---:|---:|
| [One-deme models](cases.csv) | 1,232 | 2,464 |
| [Two-deme histories, 140 ticks](migration.csv) | 152 | 304 |
| [Two-deme histories, 5,000 ticks](long.csv) | 12 | 24 |
| [Three to five demes, 140 ticks](demes.csv) | 18 | 36 |
| [Original benchmark, 5,000 ticks](long.csv) | 8 | 8 |
| [Short chromosomes, 10, 11 and 16 bases](short.csv) | 30 | 30 |
| **Total with identical settings** | **1,452** | **2,866** |

Another 80 comparisons at lengths 2–9 passed using padded stock runs.
The original unpadded stock executable can crash at these lengths.
These totals exclude the [24 nonspatial](#nonwf-overlapping-generations)
and [12 spatial](#spatial-nonwf) nonWF comparisons, repeat runs, harness
controls and the separate GSL sampler checks.
Agreement is specific to the tested models and seeds.

The [runner](../../../../tests/gpu/fuzz_wf.py) compares the CUDA WF build on `gpu`
with an independent serial SLiM 6.0.1 binary from `e32a30e7`. The GPU
builds use `06e1585c` with the short-chromosome fix in `b99b4676`.
Tests used A100 PCIe 80 GB GPUs, Python 3.12.8 and tskit 1.0.2.

The original replay at `45965170` covered 2,910 comparisons using 1,514
archived stock outputs. The three additional demographic histories bring
the full WF plan to 2,946 comparisons using 1,532 archived outputs.
The installed command reproduced the result files for all 36 additional
WF comparisons and the 24 separate nonWF probes from cached stock outputs.

## Fast regression check

The [12 fast comparisons](fast.csv) took a median **9.42 seconds** with
fresh stock and **7.97 seconds** with cached stock. These are wall times
for the complete installed command, including Python startup, CUDA startup,
six tree comparisons and writing results.

The [timings](fast_timings.csv) include six pairs after the other SLiM
runs finished (`other_slim_runs=0`) and four earlier pairs with other
SLiM jobs on separate GPUs. The medians above use the six pairs.
The command used GPU 1, CPU 67 and one thread each for OpenBLAS and OpenMP.
Pair order alternated. Fresh runs wrote new caches. Cached runs reused
the first cache in their group. All 20 result files were byte-identical.
The results also matched a new build of both executables from source.

Run `--fast --list` to see the scenarios, seed identifiers and recording
settings. The [guide](../../../../tests/gpu/WF_EQUIVALENCE.md) includes the build and
install commands and how to replay one case.

## Two migrating populations

The [standalone model](../../../../tests/gpu/wf_two_pop.slim) defaults to **1,000
diploids per deme**, a 1 Mb autosome, selection, recombination and
asymmetric migration. The rates reverse at tick 50. The
[generator](../../../../tests/gpu/wf_fuzz_models.py) varies the seed, migration,
mutation and recombination rates, simplification interval and CUDA graph
depth. The same index and N share these draws across histories.

| History | Seeds at N = 1,000 | Seeds at N = 10,000 | Ordinary CUDA fitness batches per run | Resident generations |
|---|---:|---:|---:|---:|
| `two`, both demes stay at N | 16 | 8 | 280 | 0 |
| `mixed`, one deme changes size | 16 | 12 | 183 | 0 |
| `split`, one deme before and after gene flow | 16 | 8 | 127 | 75 |

All 304 comparisons passed at 140 ticks. Each seed has two recording
settings and two GPU modes. The [migration results](migration.csv) count
individuals marked as migrants at ticks 24, 50, 86 and 141. The totals
cover only those four observations. Both demes received migrants in
every trajectory.

* The resident generation loop supports one deme at a time. With two
  demes, ordinary CUDA fitness applies independently to each deme matching
  the compiled N. Audits of `two` and `mixed` also compare each GPU
  phenotype with the scalar calculation.
* In `mixed`, the alternate size is N/2, N−1, N+1 or 1.5N. The second
  deme changes at tick 2, the two sizes swap at 51, and both are N from
  tick 99. This exercises CPU and GPU fitness calculation in the same generation.
* In `split`, 22 resident generations precede the split at tick 24.
  A pulse from p2 into p1 at tick 85 precedes removal of p2 at tick 86.
  The loop resumes for 53 generations. All five observations of the
  resident step count must match 22, 22, 22, 22 and 75.

## Three to five migrating populations

All [36 comparisons](demes.csv) passed. The [model](../../../../tests/gpu/wf_multi_pop.slim)
uses selection, recombination and migration for 140 ticks. Each history
ran with two seeds at N = 1,000 and one at N = 10,000 **per deme**, with
recording off and on, in production and audit modes. Each seed and N use
the same mutation, recombination and migration parameters across histories.

| Scenario | History | Ordinary CUDA fitness batches per run |
|---|---|---:|
| `three` | Migration between neighbors reverses direction at tick 50 | 420 |
| `four` | Two pairs of demes exchange migrants. The last two halve in size on ticks 50–85 | 488 |
| `five` | Four demes exchange migrants with p1. A one-tick pulse sends additional migrants from p5 to p2 | 700 |

Every deme received migrants in the four snapshots combined. At tick 86,
p2 contained 574 and 559 migrants at N = 1,000 and 5,963 at N = 10,000 in
the five-deme runs. These totals include migrants from the hub.
The resident WF loop stayed off. The four-deme runs had 72 fewer CUDA
fitness batches than 4 × 140 because two demes were below the compiled
size for 36 ticks. The audits checked 9,648 CUDA fitness batches in total.
CUDA handled all 141 simplifications in the recorded audit runs.

## NonWF overlapping generations

The [nonWF model](../../../../tests/gpu/nonwf_overlap.slim) passed all
[24 comparisons](nonwf.csv) across both recording settings and GPU modes.
The model introduces a deleterious mutation on one haplosome of every
other founder. It then uses sexual reproduction, recombination, mutation
and viability selection. Newborns and older survivors coexist. The checks
include the ages and cached fitnesses of survivors at ticks 24, 50, 86
and 140. The two reproductive rules share a seed and rate parameters.

* In `overlap` each parent produces one offspring and density regulates
  survival. Only the initial pre-selection population matched the CUDA
  build size. The GPU fitness path ran at tick 1.
* In `fixed_cohort` births fill the pre-selection cohort back to N each
  tick. Survival probabilities are scaled by 0.5. The first batch ran on
  CUDA and the first decline occurred at tick 2, at both build sizes.

A [diagnostic replay](nonwf_trace.csv) at N = 1,000 counted successful
ordinary fitness batches in [the CUDA hook](../../../../gpu/fitness/hook.inc) and exits
at the [cached phenotype check](../../../../gpu/fitness/filter.inc). Both rules ran one
CUDA fitness batch per simulation. The fixed cohort encountered a cached
phenotype on every subsequent tick, so all 139 batches fell back. The
ordinary executable reports the first decline only. The diagnostic
counts come from a temporary build with extra logging.

The nonWF runs did not enter the resident WF loop. The recorded audits
used CUDA for 121 edge sorts. All 122 simplifications used the fallback
path. These comparisons establish agreement for the two tested histories
and give no estimate of a nonWF speedup.

## Spatial nonWF

The [2D model](../../../../tests/gpu/nonwf_spatial.slim) passed [12 comparisons](spatial.csv)
against the same serial stock binary with the [sparse GPU builds](../gpu_wf_sparse/builds.csv)
from `1a3cec56`. The installed command reproduced all 12 results from
cached stock outputs. Each row combines fast and audit runs for one
recording setting. The two N = 1,000 cases are part of `--suite nonwf`.
The N = 10,000 case runs separately using `--scenario spatial`.

Individuals start uniformly distributed on a periodic unit square. Each
parent crosses with its nearest neighbor within a radius of 2/√N, skipping
reproduction if no mate is in range. Offspring move independently in X
and Y with Gaussian displacement of standard deviation one quarter of
that radius. The model then recomputes local density for viability selection.

| Target N | Case | Survivors at observations | XY pairs checked | Births crossing a boundary | Final tree locations |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0 | 998–1,087 | 4,156 | 3,475 | 1,020 |
| 1,000 | 1 | 1,002–1,078 | 4,119 | 3,507 | 1,033 |
| 10,000 | 0 | 10,117–10,300 | 40,872 | 11,181 | 10,204 |

The ordered coordinates matched at all four observations with recording
off and on. In a separate check, the 12,257 final XY pairs also matched
the individual locations in the three recorded stock tree sequences.
The GPU builds matched the encoded tables except for provenance. Only
the first pre-selection population matched the compiled size in these
runs. CUDA fitness ran then and tree simplification used the fallback.
The [spatial timing study](../gpu_spatial/README.md) measures this model
through N = 100,000 with fixed genetic rates.

## What the comparison checks

A [case](cases.csv) is one stock process identified by the model, seed
and recording flag. Its `fast` and `audit` columns report two separate
GPU comparisons with that stock output. Counts in each row refer to
one audit run. Across these 1,384 cases the audit checked 105,295
resident generations. CUDA handled 9,551 of 9,624 simplifications,
including 7,512 with ancestry resident on the device.

Generated scripts print full population dumps, mutation
IDs in registry order, counts, effect sizes and cached fitness at 17
significant digits, substitution IDs and fixation ticks. The last probes
consume 64 uniform and 32 integer random draws. The comparison requires
identical stdout and a completion marker.

For recorded models the runner loads both files with tskit and compares
the encoded tables, including row order and metadata. It ignores
provenance. File UUIDs can differ. Audits additionally check parent
sampling against bundled GSL, the random stream, registry maintenance
and CUDA simplification. Path counters reject unexpected fallback.

The one-deme cases cover 16 families including rate maps and gaps,
stacking, dense crossovers, forced fixation, fitness scaling, resizing,
selfing, remembered samples, effect changes, zero rates, reseeding,
long intervals between observations and selection of varying strength.
The [controls](controls.csv) change individual values or simulate missing
results in a real comparison at N = 100. Provenance alone may differ.
Changing a fitness value, a future draw or one node flag must fail.

The isolated [parent sampler](../../../../tests/gpu/check_wf_alias.cu) also matched
bundled GSL on [105,703 weight vectors](alias.csv) at 23 sizes. This
includes 102,000 randomized vectors and the 161 existing checks per
size. Comparisons cover the ordered sum and all 868,577,744 alias indices
and binary64 thresholds. The `serial` column counts sequential pairing
on the GPU.

## Short chromosomes

A separate stress test reproduced the earlier [eight-base stock
failure](../gpu_wf_loop/README.md#independent-checks). With mutation-run
experiments explicitly off, per-base mutation rate 0.08 and recombination
rate 0.12, unmodified stock crashed at N = 100 for every length from 2
through 9 and seeds 631–634 with recording off. At 8 bases and seed 631
the original GPU executable completed with incorrect fitness values.

The host's `Population::HaplosomeCrossed()` adds a final breakpoint at
the last mutation-run position plus ten. For an 8-base run that is
position 17, which maps to run index 2. After completing run 0 the copy
loop can then access index 1 of a one-element array. This happens in
host reproduction before CUDA takes over. The [guard in HaplosomeCrossed](../../../../core/population.cpp)
now places the breakpoint one past the final run, so its index is exactly
the run count. The CPU path and archived reference executable retain their original behavior.

The [separate checks](short.csv) cover 110 runs at lengths 2–11 and 16
with recording off and on. They use seeds 631–634 at N = 100 and seed
619 at N = 1,000. The 30 cases of length 10 or greater use identical
settings. For the 80 shorter cases, the stock reference keeps default
padding, which allocates one 1,024-base run and automatically disables
experiments. The GPU model uses the unpadded length. An independent
diagnostic stock build checked the array bound before copying in both
crossover loops. With padding disabled it agreed with all 110 reference
outputs and all 55 recorded tree tables. Both copy loops reached the
guard at lengths below ten and neither did at longer lengths.
Crashes are excluded from the match counts.

## Longer checks

The [5,000-tick tests](long.csv) extend the three migration histories
at N = 1,000 per deme with indices 0 and 1 from master 7301. The final
observation moves to tick 5,001. All 24 comparisons matched. The
equal-size tests ran 10,000 ordinary GPU fitness batches each, and the
unequal-size tests ran 9,903 each. After the split and removal, each
run completed another 4,913 consecutive resident generations.

The same file includes the [original selection benchmark](../../selection.slim)
at N = 10,000 and 100,000 with seeds 41 and 42 and recording both off
and on. These runs use the [end-to-end audit](../../end_to_end.py).
The empty `fast` column indicates that only the audit ran for this
benchmark. It checks the final mutation counts, all individual fitnesses,
future random draws and the recorded tables. Its output is less extensive
than the population dumps in the randomized comparisons. Audit runtimes
are unsuitable for measuring speedup.

## Reproduce

On the original host, replay the WF matrix from the stock cache.
Use `--stock-cache` in place of `--reuse-stock` to generate missing entries
when upgrading from a previous version.

```sh
d=benchmarks/gpu
python3 "tests/gpu/fuzz_wf.py" "$d/.stock-cache/slim" "build/gpu/slim_gpu" \
    "$(mktemp -d)/full" --suite full --reuse-stock "$d/.stock-cache"
```

For just the new histories, use the following commands. Each output
directory contains one row per GPU comparison. The published CSVs combine
the production and audit rows for each stock reference.

```sh
d=benchmarks/gpu
a="$d/.stock-cache"
work=$(mktemp -d)
for suite in demes nonwf; do
    python3 "tests/gpu/fuzz_wf.py" "$a/slim" "build/gpu/slim_gpu" "$work/$suite" \
        --suite "$suite" --stock-cache "$a"
done
for scenario in three four five nonwf spatial; do
    cases=1
    if [ "$scenario" = nonwf ]; then cases=2; fi
    python3 "tests/gpu/fuzz_wf.py" "$a/slim" "build/gpu/slim_gpu" "$work/large-$scenario" \
        --scenario "$scenario" --population 10000 --cases "$cases" --stock-cache "$a"
done
```

### Individual cohorts

Follow the [build instructions](../../../../gpu/WF_LOOP.md#build-and-run) once
for all sizes. These commands use the local, ignored build and stock
directories. On a new machine, point the commands at your serial stock
and CUDA executables and use `--save-stock` with a fresh archive on
the first run. Reuse requires the same binary digest, script, arguments
and recording flag. Choose an available CPU and GPU.

```sh
d=benchmarks/gpu
a="$d/.stock-cache"
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=1
for scenario in two mixed split; do
    python3 "tests/gpu/fuzz_wf.py" "$a/slim" "build/gpu/slim_gpu" "$work/$scenario" \
        --population 1000 --cpu 54 --scenario "$scenario" --cases 16 \
        --reuse-stock "$a/fuzz-06e1585c"
    python3 "tests/gpu/fuzz_wf.py" "$a/slim" "build/gpu/slim_gpu" "$work/long-$scenario" \
        --population 1000 --cpu 54 --scenario "$scenario" --cases 2 \
        --steps 5000 --timeout 300 --reuse-stock "$a/fuzz-long-06e1585c"
done
for n in 10000 100000; do
    python3 "$d/end_to_end.py" "$a/slim" "build/gpu/slim_gpu" "$work/$n.csv" \
        --population "$n" --cpu 54 --seeds 41 42 --check-loop --check-trees \
        --require-records --require-full-fitness --reuse-stock "$a/runs"
done
python3 "tests/gpu/fuzz_wf.py" "$a/slim" "build/gpu/slim_gpu" "$work/one" \
    --population 100 --cpu 54 --seed 7301 --start 5 --cases 1 \
    --reuse-stock "$a/fuzz-06e1585c"
python3 "tests/gpu/check_wf_models.py" "$a/slim" "build/gpu/slim_gpu" "$work/short.csv" \
    --population 100 --cpu 54 --seed 631 --short \
    --reuse-stock "$a/fuzz-short-06e1585c"
```

To replay one row from `cases.csv`, set `--seed` to `master`, `--start`
to `index`, `--cases 1`, `--population` to `N` and `--scenario` to the
listed history. The generator derives the SLiM seed and model from these
values. Select one arm with `--record on` or `--record off` and one mode
with `--mode fast` or `--mode audit`. Each output directory must be new.
The runner writes `config.json`, `results.csv` and, on a mismatch, a
`failures/` directory with a model, parameters, outputs and available trees.

All cohorts start at index zero. Master 7301 covers the demographic
histories above and 16 one-deme cases at each of the [24 build sizes](builds.csv),
extended to 48 at N = 100, 32 at 1,000 and 24 at 10,000. Master 51719
adds 64 one-deme cases at N = 100, 48 at 1,000 and 32 each at 33 and 1,025.

Build the [standalone sampler](../gpu_runtime/README.md) once.
Run `build/gpu/slim_gpu_check_alias --population "$n" --fuzz 1000 1059000` to compare
the first thousand generated vectors plus the fixed checks. The
[current sampler test](../gpu_wf_sparse/README.md#validation) includes
128 additional checks for a total of 289 fixed vectors. To
reproduce an individual randomized vector at zero-based offset j, use
count 1 and first seed 1059000 + j.
