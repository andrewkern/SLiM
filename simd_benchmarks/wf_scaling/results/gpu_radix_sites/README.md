# CUDA radix sorting during WF simplification

The [previous build](../gpu_mutation_events/README.md) already radix-sorted
edges. It also asked tskit to sort all sites and mutations and deduplicate
sites before determining which mutations would survive.

The new path reuses the CUDA edge-sort workspace after ancestry mapping.
A stable 32-bit position sort preserves original site order for duplicate
positions. Lost mutations use the largest unsigned key. The CPU resolves
ties within an original site using input mutation times, node times and
IDs, then rewrites just the surviving rows and their derived-state bytes.
This eliminates two general-purpose sorts and a separate deduplication pass.
The timing comparison measures the combined change.

## End-to-end times

100,000 WF diploids, 5,000 ticks, selection, recombination and tree recording
including startup and final output. Seed 41 ran the candidate first on A100
device 1 and CPU 54. Seed 42 ran the previous build first on device 2 and
CPU 56. The two pairs ran concurrently on a shared host.

| Build | Seed 41 (s) | Seed 42 (s) | Mean (s) | Stock / GPU |
|---|---:|---:|---:|---:|
| [Archived stock](../gpu_100k/README.md) | 874.29 | 923.66 | 898.98 | |
| [89fef6e5](before.csv) | 68.35 | 74.41 | 71.38 | 12.59× |
| [CUDA site sorting](after.csv) | 61.59 | 67.04 | 64.31 | 13.98× |

Mean wall time fell 9.9%. Both seeds completed all 5,000 GPU fitness
batches and 243 CUDA simplifications. The runner checked exact stdout
including fitness and subsequent random draws, and compared tree tables
including encoded metadata while ignoring provenance.

## Stage measurements

The [separate profiles](profile.csv) ran in the order below on A100 device
0 and CPU 57 with seed 41. These nested times are in seconds. Simplification
includes tables, and tables includes the ancestry adapter. Writing buffered
rows precedes the simplification timer.

| Build | Wall | Parents | Simplification | Tables | Ancestry |
|---|---:|---:|---:|---:|---:|
| Radix | 88.59 | 30.59 | 23.49 | 15.51 | 11.81 |
| 89fef6e5 | 76.34 | 22.42 | 28.91 | 23.09 | 11.07 |
| Radix repeat | 62.05 | 20.49 | 18.63 | 13.32 | 10.40 |

The first candidate profile took longer overall than the baseline despite
faster simplification. Parent production alone varied by over eight seconds.
The two-seed end-to-end comparison above excludes all profiling runs.

## Scope and checks

The optimization requires the single-chromosome buffered WF path with
integer coordinates, grouped mutations, known times, null mutation parents,
empty site ancestral states and empty site and mutation metadata. Other
inputs use tskit site handling. If CUDA declines after ordering was deferred,
the adapter sorts and deduplicates before calling the fallback simplifier.

With `--check-trees`, the reference copy goes through tskit site sorting,
deduplication and simplification. The [100k audit](audit100k.csv) checked
12 simplifications. The [10k stress test](stress.csv) and [tskit site
control](control.csv) each checked 18, including deep mutation stacks.
[Ancestry only](ancestry.csv) and [explicit pedigrees](explicit.csv)
checked 19 and 18. The [10k full-length control](regular.csv) ran with
recording off and on.

Use the [buffered recorder instructions](../gpu_window/README.md) with a
100k binary for the full run. Add `--require-radix-sites` for a diagnostic
run that requires at least one use of the new path. Use `--stock-sites`
to keep tskit site handling. For the 10k stress comparison, use a 10k
binary with `--window-stress --record-only --check-trees --steps 210 --seeds 41 --require-deep-stack`
and either diagnostic option.
