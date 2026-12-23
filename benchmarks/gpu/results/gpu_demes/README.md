# Migration and growth in recorded WF simulations

**24.21× stock for the two multi-population workflows, up from 4.91×.**
OutOfAfrica and AmericanAdmixture took a combined 34.46 seconds across
three seeds each. The [previous GPU build](../gpu_sexes/README.md#stdpopsim)
took 169.83 seconds and the saved stock references took 834.42 seconds.
The SLiM subprocess alone improved from 5.15× to **34.67×** stock.

## Unscaled human simulations

These stdpopsim models use a 100 kb contig, Q = 1, a 0.1 N burn-in,
tree recording and seeds 41, 42 and 7301. Workflow time covers
`engine.simulate()`, including script generation, SLiM startup, tree
output, recapitation, simplification and neutral mutation overlay.
The last column compares the SLiM executables alone.

| Model | Stock workflow | Previous GPU | Final GPU | Workflow speedup | SLiM speedup |
|---|---:|---:|---:|---:|---:|
| OutOfAfrica_3G09 | 148.31 s | 34.15 s | 5.95 s | **24.92×** | 33.11× |
| AmericanAdmixture_4B18 | 129.83 s | 22.46 s | 5.54 s | **23.45×** | 36.67× |
| Africa_1B08 | 212.01 s | 3.27 s | 2.58 s | 82.25× | 98.70× |
| Africa_1B08 with Gamma_K17 | 257.32 s | 5.16 s | 5.76 s | 44.71× | 52.61× |
| **All four** | **186.87 s** | **16.26 s** | **4.95 s** | **37.71×** | **49.73×** |

Each row shows the mean over seeds of the [per-seed timings](medians.csv).
For the final binary, take the median of three repeats per seed and timing
column. Stock and the previous GPU comparison use one archived time per
seed. Speedups divide summed stock seconds by summed GPU seconds. The
four-model workflow speedup was previously 11.49×. Across all 12 pairs
the new GPU workflow took 59.46 seconds, down from 195.11 seconds.

The machine was shared. The three complete passes measured 29.22×,
32.54× and 41.23× stock. Pooling all repeats gives 33.63×. The
[36 individual runs](stdpopsim.csv) retain the two slower OutOfAfrica
SLiM runs of 13.10 and 13.84 seconds. The three trials of a seed use the
same inputs and stock reference.

**All 36 comparisons matched** on generated scripts, commands, stdout,
diagnostics after separating GPU counters, ordered raw and final tree
tables, stable provenance and sampled variants. These comparisons use
`MALLOC_PERTURB_=255` in both arms. File UUIDs, timestamps, resource
usage and the executable path can differ. The comparison checks data
equivalence and separately records literal file equality.

## What changed

The [profile of the previous build](../gpu_sexes/STDPOPSIM_PROFILE.md)
found that ordinary SLiM reproduction took over after population splits.
The [demographic loop](../../../../gpu/WF_LOOP.md#migration-and-growth)
now keeps neutral, separate-sex WF reproduction and ancestry on the GPU
through migration and growth. It preserves stock's destination, sex and
source order. SLiM draws the migrant counts and evaluates each growth
formula in Eidos. CUDA resolves the mother, father and inherited strand
for each gamete across batches of up to 32 generations.

The two target models have no forward mutations. They add neutral
mutations in Python after SLiM exits. A migrating population with
selection or forward mutations still uses ordinary reproduction.
Both single-population histories are included as controls. Gamma_K17
uses the existing fitness-weighted sampler.

| Model | GPU generations | With configured migration | With a size change | Births |
|---|---:|---:|---:|---:|
| OutOfAfrica_3G09 | 9,530 / 9,530 | 5,600 | 849 | 140,494,230 |
| AmericanAdmixture_4B18 | 6,651 / 6,651 | 2,040 | 920 | 111,753,043 |

Counts are per seed and exclude the initialization tick. Migration and
resizing can overlap. A simulation can restore its tables at a script
boundary and still run the next reproduction step on the GPU.

## Isolating the costs

The [two-population control](../gpu_sexes/stdpopsim_epoch.slim) holds
12,300 and 2,100 diploids at constant sizes. The [measurements](epochs.csv)
time 1,000 generations after 100 warmup ticks, before file output.
All 1,000 generations now use resident reproduction. Times are means
over the same three seeds on CPU 88 and GPU 2.

| Migration per direction | Previous GPU | Fixed-size support | Final GPU | Previous / final |
|---|---:|---:|---:|---:|
| None | 3.687 s | 0.139 s | 0.116 s | 31.9× |
| 0.00025 | 3.456 s | 0.140 s | 0.114 s | 30.3× |

The [incremental replays](stages.csv) use the saved generated SLiM
scripts on CPU 88 and GPU 1. The table gives total SLiM wall seconds
for six replays, including startup and raw tree output. All six
replays at every stage matched stock stdout, ordered raw tree tables
and stable provenance. These runs shared the machine with other jobs.
In particular, the last two builds differed in the initialization of
discarded edges and offset bookkeeping. The timing difference between
them should not be attributed to those fixes.

| Cumulative change | OutOfAfrica | AmericanAdmixture | Total |
|---|---:|---:|---:|
| Previous GPU | 196.29 | 183.16 | 379.45 |
| Fixed-size demes and migrant groups | 45.59 | 50.62 | 96.20 |
| Keep ancestry through scheduled growth | 21.23 | 22.80 | 44.03 |
| Resize only changed individuals and support subdivided runs | 14.21 | 17.16 | 31.37 |
| Keep trees through run tuning and filter parent rejections in parallel | 13.67 | 15.41 | 29.08 |
| Final build | 9.12 | 10.02 | 19.13 |

### Selected single-population control

Gamma_K17 went from 5.16 to 5.76 seconds per workflow in the main
comparison. In [paired replays](africa-paired.csv) with stock's
adaptive mutation-run tuning enabled, the number of resident generations
varied. At seed 41, the previous binary completed 7,091 generations in
the weighted loop and the new binary completed 6,580. At seed 42 both
completed 7,091. The rest used ordinary reproduction.

To hold residency constant, a [second control](gamma-fixed.csv)
added `initializeSLiMOptions(doMutationRunExperiments=F)` to the generated
script for both GPU builds. Each ran 7,586 weighted generations. Across
nine paired runs per build with alternating order, SLiM averaged 2.96
seconds on the previous build and 3.00 seconds on the new one. The two
builds matched each other's stdout and tree tables. Their data tables
matched the original stock runs after excluding provenance, which records
the change to the script. This control suggests that time spent outside
the weighted loop matters and leaves the main comparison unchanged.

### Larger populations

A [separate stress test](large_deme.slim) exposed an expensive fallback
when a batch had more than 64 possible PCG32 rejections. An ordered
parallel filter now selects those candidates. Only candidate decisions
need to be checked serially. The [single-run timings](large_deme.csv)
include startup and shutdown with recording off. Each row adds a
second deme of 7,013 diploids. The script probes migrant counts and
both random streams after 64 generations. SLiM also reproduces in
the terminal tick. This small test used seed 41, tree-stage timers
on the GPU builds, and no CPU pinning.

| First deme | Stock | Before filter | With filter |
|---|---:|---:|---:|
| 100,000 | 3.91 s | 9.98 s | 0.77 s |
| 500,000 | 31.23 s | 43.36 s | 1.46 s |
| 1,000,000 | 56.95 s | 85.47 s | 2.24 s |

The probes matched stock in every row. The [optional stress audit](../../../../tests/gpu/check_sex_boundaries.py)
also compares each sampled parent against SLiM for a window with
100,000 and 7,013 individuals. The unrecorded test is a check of draw
throughput. The main workflow timings above include full tree recording.

## Broader compatibility checks

The [standard catalog](../../../../tests/gpu/STDPOPSIM.md) uses seed 41,
10 kb and case-specific scaling. It covers 34 demographic histories
and 12 cases with a distribution of fitness effects. These smaller tests
often finish too quickly to amortize device setup.

| Allocation setting | Raw tables | Final tables | Sampled variants | Strict passes | Workflow speedup on passes |
|---|---:|---:|---:|---:|---:|
| [Zero-filled control](catalog-controlled.csv) | 46/46 | 46/46 | 46/46 | 46/46 | 2.42× |
| [Default](catalog-default.csv) | 42/46 | 44/46 | 46/46 | 42/46 | 1.53× |

In the control, 20 of 46 workflows were faster than stock and the median
speedup was 0.70×. Thirty models entered the demographic loop and 13 used
it with migration. The default-allocator results exclude four failures
from the speed calculation. Each difference was confined to unused
location values in nonspatial simulations. The same four models had the
same counts of differing coordinates in the earlier comparison.
The stock references and failure classifications are preserved. See
[the comparison rules](../../../../tests/gpu/STDPOPSIM.md).

The [equivalence suites](../../../../tests/gpu/WF_EQUIVALENCE.md)
passed all 464 comparisons, including 176 separate-sex tests with and
without recording. CUDA memcheck, initcheck and racecheck each passed
on growth, dense recombination, growth with a nonuniform crossover map,
and a split with a migration pulse. Initcheck had previously detected
partially written discarded edges. The simplifier now initializes each
complete row before filtering.

## Repeating the measurements

Use the [stdpopsim setup instructions](../../../../tests/gpu/STDPOPSIM.md)
and the serial Release build. Set `stock` to the stock SLiM 6 executable.
The following uses a new directory and saves the stock reference in
the first pass. To reuse an existing reference, supply `--reuse-stock`
in the first pass as well.

```sh
. build/stdpopsim/bin/activate
gpu="$PWD/build/gpu/slim_gpu"
compare=tests/gpu/slim-wf-compare
out=$(mktemp -d)
export MALLOC_PERTURB_=255
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for seed in 41 42 7301; do
    for group in multi africa; do
        models=HomSap.OutOfAfrica_3G09,HomSap.AmericanAdmixture_4B18
        cpu=91
        export CUDA_VISIBLE_DEVICES=2
        if [ "$group" = africa ]; then
            models=HomSap.Africa_1B08,HomSap.Africa_1B08.Gamma_K17
            if [ "$seed" = 41 ]; then
                cpu=85
                export CUDA_VISIBLE_DEVICES=1
            fi
        fi
        set -- --suite stdpopsim --only "$models" --seed "$seed" --cpu "$cpu" \
            --stdpopsim-scale 1 --stdpopsim-length 100000 --timeout 10800
        ref="$out/first-$group-$seed"
        "$compare" "$stock" "$gpu" "$ref" "$@"
        for repeat in 2 3; do
            "$compare" "$stock" "$gpu" "$out/repeat-$repeat-$group-$seed" "$@" \
                --reuse-stock "$ref"
        done
    done
done
"$compare" "$stock" "$gpu" "$out/check" --suite sex --stock-cache "$out/stock"
python3 tests/gpu/check_sex_boundaries.py "$stock" "$gpu" --stress
```

The machine had AMD EPYC 7742 CPUs and NVIDIA A100 PCIe 80 GB GPUs.
The measured runs used the same logical CPU as each stock reference,
CPU 91 with GPU 2 except for the two Africa models at seed 41 on CPU 85
with GPU 1. The [binary hashes](builds.csv) identify stock at `e32a30e7`,
the previous GPU binary at `7a4dd71b`, and each intermediate and final
GPU build. The [original profiling notes](../gpu_sexes/STDPOPSIM_PROFILE.md)
give the procedure for the two-deme warmup experiments.
