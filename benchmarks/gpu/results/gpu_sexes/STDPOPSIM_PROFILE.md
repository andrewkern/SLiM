# Why stdpopsim averages 11.49× on the GPU branch

This profile covers `7a4dd71b`. The [follow-up](../gpu_demes/README.md)
implements and measures both changes proposed here.

**Population splits move reproduction back to the CPU.** The [unscaled
benchmark](stdpopsim.csv) took 2,242.41 s on stock and 195.11 s on the
GPU build. Out of Africa and American Admixture accounted for **87.0%**
of GPU workflow time. Even making both single-population histories free
would raise the overall speedup to only 13.20×. Removing all time outside
the GPU executable would give 12.39×.

| Human model | Workflow speedup | Total GPU workflow | Share of births after split | Share of tick time after split |
|---|---:|---:|---:|---:|
| Africa_1B08 | 64.88× | 9.80 s | — | — |
| Africa_1B08 with Gamma_K17 | 49.88× | 15.48 s | — | — |
| OutOfAfrica_3G09 | 4.34× | 102.43 s | 68.2% | 95.0% |
| AmericanAdmixture_4B18 | 5.78× | 67.39 s | 45.0% | 91.0% |

Workflow times and ratios use the original totals over seeds 41, 42
and 7301, 100 kb, Q = 1 and 0.1 N burn-in. The last two columns come
from [separate profiling runs](stdpopsim_stages.csv) of the same scripts.
All 12 replays matched the saved stock stdout, ordered raw tree tables
and stable provenance.

## Where simulation time goes

In Out of Africa the first children with two populations appear at tick
3,932. In American Admixture they appear at tick 4,613. Across all seeds
the two models then produced **438,166,629 offspring in 22,920 ticks**.
None of those ticks used resident WF reproduction. Together they took
93.4% of the two histories' profiled tick time.

| Stage after the split | Share of elapsed tick time |
|---|---:|
| CPU loop over offspring, including inheritance and recording at birth | 75.45% |
| Tree simplification, including host table work | 12.38% |
| Mutation registry maintenance | 4.37% |
| Generation swap | 3.74% |
| Script events, including population resizing | 2.32% |
| Fitness | 0.08% |
| Other work including final output | 1.66% |

The [resident loop](../../../../gpu/wf/resident.inc#L23-L42) requires a
single population, no migrant sources, matching parent and child sizes
and a stable sex partition. The [ordinary WF path](../../../../core/population.cpp#L2840-L2977)
draws counts by sex and source, then selects both parents and constructs
and records each child on the CPU. Both multi-population scripts are
neutral during SLiM execution.

All 1,437 simplifications in the multi-population intervals used CUDA.
Zero used the [resident tree recorder](../../../../gpu/trees/wf_record.inc#L1-L10).
Consequently SLiM still appended nodes and edges at birth and compacted
tables on the host. Filtering the node table alone took 6.53% of tick time
after the split, included in the 12.38% above.

CPU sampling corroborates the stage timers. In independent seed 41 runs,
`HaplosomeCrossed`, `MungeIndividualCrossed_1CH_A` and
`EvolveSubpopulation` together accounted for 49.7% of user CPU samples
in Out of Africa and 49.5% in American Admixture. Recording new individuals
and haplosomes and appending tskit node and edge rows added 21.8% and
19.6%, respectively. These are self samples from
`perf record -F 799 -e cpu-clock:u`. They measure user CPU time.

## Isolating the effect of a split

The [control](stdpopsim_epoch.slim) keeps 14,400 diploids, separate sexes,
tree recording and the Out of Africa recombination rate. It uses a single
mutation run and measures 1,000 generations after 100 warm-up generations.
Each timing is a mean over [three seeds](stdpopsim_epoch.csv) with the
same GPU executable. Startup and final tree output are outside the interval.

| Configuration | Resident generations | GPU 1, CPU 213 | GPU 2, CPU 88 |
|---|---:|---:|---:|
| One population | 1,000 | 0.185 s | 0.136 s |
| One population, resident loop disabled | 0 | 3.858 s | 3.525 s |
| Two populations of 12,300 and 2,100, no migration | 0 | 4.345 s | 3.687 s |
| Same two populations with migration at 0.00025 in each direction | 0 | 3.998 s | 3.456 s |

Splitting the population alone reproduced the slowdown. The two
single-population configurations produced matching tree tables and
stable provenance at each seed. GPU 2 reproduced all 12 GPU 1 results.

The CSV also retains a separate seed 41 check of the shell commands
below. That check took 2.73 s for one population and 4.68–4.84 s for
the three other configurations. GPU 1 showed 100% utilization shortly
afterward. Its counters and simulation results were unchanged. These
four extra runs are outside the two three-seed means.

SLiM's adaptive mutation-run experiments also interrupted residency.
One-population ticks with multiple mutation runs accounted for 8.4%
of tick time across all 12 profiles. In a separate seed 41 test,
`initializeSLiMOptions(doMutationRunExperiments=F)` raised resident
coverage to 7,586 of 7,588 ticks in both Africa histories. In the other
histories it recovered 480 and 490 single-population ticks, respectively,
and zero ticks after a split. These modified scripts matched the stock
tree tables excluding provenance. The extra initialization call changed
the script provenance and console output.

## Where to start

1. Support fixed-size populations with migration in the neutral,
   separate-sex loop and tree recorder. Two-population intervals alone
   accounted for 260 million births and 48.5% of time after the split.
   Preserve stock's ordering by destination, sex and source, and its
   random draws for migrant counts. Track the population ID of each
   new node and the origin of each parental haplosome.
2. Support changing cohort sizes and the scheduled size updates in
   `late()`. Intervals with three or four populations took the other
   51.5%. The scripts grow the European and Asian populations every
   generation while the African population stays fixed. American
   Admixture adds a fourth population near the end.

## Measurement notes

The diagnostic build used the serial Release objects at `7a4dd71b`
and private copies of the community, population and species translation
units with nested steady-clock timers. No CUDA synchronization was added.
The timers measured exclusive host wall time including waits. The split
is by population count immediately before offspring generation. The
change in `generationLoop().steps` identified resident ticks. The
`host_offspring_loop_s` column covers the separate-sex crossing loop.
The remaining reproduction stage is in `other_reproduction_s`. Columns
starting with `of_simplification_` are subsets of `simplification_s`.

The profiles used CPU 88 and GPU 2. All tests used `MALLOC_PERTURB_=255`
on the shared EPYC 7742 and A100 host. Host load and adaptive tuning
varied between runs. Use the original workflow runs for speedups and
the diagnostic runs for time shares. In a separate seed 41 repeat,
CPU reproduction took 69.5% of time after the split in Out of Africa
and 72.5% in American Admixture. Both replays matched stock.

To reproduce the fixed-size control, run from the repository root on
an available GPU. Use a separate working directory for each run.

```sh
root=$PWD
out=$(mktemp -d)
export MALLOC_PERTURB_=255
for seed in 41 42 7301; do
    for mode in one one_loop_off two two_migration; do
        work="$out/$mode.$seed"
        mkdir "$work"
        cp "$root/benchmarks/gpu/results/gpu_sexes/stdpopsim_epoch.slim" "$work/epoch.slim"
        demes=1
        migration=F
        set -- "$root/build/gpu/slim_gpu"
        case "$mode" in
            one_loop_off) set -- env -u SLIM_GPU_LOOP "$@" ;;
            two) demes=2 ;;
            two_migration) demes=2; migration=T ;;
        esac
        (cd "$work" && python3 "$root/gpu/wf_loop.py" "$@" -s "$seed" \
            -d DEMES="$demes" -d MIGRATE="$migration" epoch.slim >out 2>err)
        grep '^MEASURED' "$work/out"
    done
done
```
