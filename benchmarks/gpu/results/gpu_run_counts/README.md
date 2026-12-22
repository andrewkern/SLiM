# GPU reference counts for inherited mutation runs

## Scope

This extends the [parent sampler](../gpu_parent_draws/README.md) for the
serial, single-autosome WF benchmark. The [previous profile](../gpu_profile_ae0729b6/README.md)
identified a CPU scan of all child haplosomes to count references followed
by another scan to prepare the CUDA mutation tally.

The [CUDA code](../../../../gpu/fitness/run_counts.cuh) copies the current pool's opaque
run identities into pinned memory and indexes them by exact pointer equality
on device. Pool positions can change after reclamation. The index lasts one
generation. A thread per unedited child reads its selected parent's token,
increments that pool entry's count and supplies the full range of mutation
IDs, including neutral IDs, once per run. Only counts come back to the CPU.
This adds a pool upload and count download while removing the inherited
weighted-run upload.

The [host](../../../../gpu/fitness/run_counts.inc) checks that the pool still matches,
installs the counts in SLiM's own runs and adds one reference per edited
gamete. The public increment loop compiles to one store per entry with
the release GCC build. [Mutation tallying](../../../../gpu/fitness/tally.inc) appends
one range per nonempty edited gamete after the inherited ranges. The GPU
adds integer contributions even when edits share a run. SLiM retains
its original freeing order. Deep-stack reads use the opposite end of the
device scratch array to preserve the inherited ranges.

The previous path handles unavailable device inputs, zero queued edits,
oversized or changed pools, missing tokens and invalidated generations.
The tally falls back to packing live runs on arena rollover.

## Timings

The [selection and recombination model](../../selection.slim) ran for
5,000 ticks at N = 100,000 on two A100s. Seed 41 ran on GPU 1 and
CPU 54, seed 42 on GPU 2 and CPU 56. The first round ran the
[candidate](after.csv) first for seed 41 and [ae0729b6](before.csv)
first for seed 42. The second round reversed the order for both
[the candidate](repeat_after.csv) and [ae0729b6](repeat_before.csv).
The runner required all 5,000 GPU fitness batches, all 243 CUDA
simplifications with recording and evidence of GPU counts for the
candidate. Its 5,000th tally marker reported 4,992 accelerated batches
in every run. Stock outputs and times came from the [archive](../gpu_100k/README.md).

| Recording | Round | Previous (s) | New (s) |
|---|---|---:|---:|
| On | 1 | 54.76 | 56.64 |
| On | 2 | 49.57 | 48.71 |
| On | Both | 52.16 | 52.67 |
| Off | 1 | 39.38 | 37.87 |
| Off | 2 | 37.28 | 34.99 |
| Off | Both | 38.33 | 36.43 |

These are whole-process means. The recorded result changed sign between
rounds. With recording off the two seeds disagreed about the direction
in both rounds. Host load varied substantially during the tests. The
measurements do not establish a consistent end-to-end speedup.

## CPU measurements

Separate Linux perf runs sampled user CPU time at 499 Hz on GPU 0 and
CPU 57 with recording enabled, seed 41. They used the same new binary,
first [forcing host counts](profile_host.csv) and then [enabling CUDA](profile_gpu.csv).
[Estimated CPU self time](profile.csv) in reference counting fell from
3.71 to 1.26 s and in mutation tally preparation from 4.24 to 0.96 s.
These functions exclude the extra work in reproduction.

A [separate recorded run](adjacent_run.csv) alternated implementations
within consecutive tick pairs in a temporary diagnostic build. For even
tick t from 2 to 4998 the high bit of (t / 2 × 2654435761) modulo 2³² chose
which path went first. The odd tick used the other path. Both used the
same live population. All 2,499 pairs are included, including four pairs
in which the GPU arm did not use the accelerated tally.

[Thread CPU seconds](adjacent.csv) include three intervals, measured with
CLOCK_THREAD_CPUTIME_ID. The first begins just after buildGametes and
ends on return from resolveParents, including submission and synchronization
of the new kernels. The others cover the reference-count step and mutation
tally through finishTally, including early fitness submission.

| Stage | Host counts (s) | CUDA counts (s) |
|---|---:|---:|
| Parent completion | 0.536 | 0.710 |
| Reference counts | 1.869 | 0.726 |
| Mutation tally | 2.362 | 0.740 |
| Total | 4.766 | 2.177 |

The combined intervals took less CPU time in the GPU arm in 2,492 pairs.
The 54.3% reduction applies only to these intervals. Thread CPU time excludes
time descheduled or asleep. The ticks in a pair are adjacent generations,
so their event lists can differ.

## Within-process wall time

A [second diagnostic run](wall_run.csv) on GPU 1 and CPU 55 used the same
pair schedule with CLOCK_MONOTONIC. The [three intervals](adjacent_wall.csv)
totalled 4.045 s for host counting and 1.810 s for GPU counting. The
[whole-generation intervals](generations.csv) ran from the end of
buildGametes to the same point in the next tick, including profiling output
and waits. Ticks 2 through 4,999 yielded 2,499 complete pairs. These
measurements exclude startup and final output.

| Intervals | Pairs | Host (s) | GPU (s) | Reduction |
|---|---:|---:|---:|---:|
| All | 2,499 | 25.585 | 24.360 | 4.8% |
| Neither tick simplified | 2,257 | 16.415 | 14.916 | 9.1% |

The GPU arm was faster in 2,206 pairs. Of the measured intervals, 119
host and 123 GPU intervals included simplification. This is evidence for
a gain within generations on this workload. The whole-process comparisons
above remain sensitive to machine load.

## Validation

Use the [window build instructions](../gpu_window/README.md) with
`--window --require-full-fitness`. The runner accepts one of these options.

* `--require-run-counts` checks for at least one accelerated tally through
  the last 100-tally marker. RUN_COUNTS is the cumulative number at that point.
* `--check-run-counts` also checks each pool count against the previous
  scan of child pointers, then independently repacks and retallies the
  full pool on the GPU, comparing every mutation count.
* `--host-run-counts` retains the former CPU scans as a control.

The [100k audit](audit100k.csv) checked counts and compared all 12 CUDA
simplifications with tskit. The [10k stress case](stress.csv) exercised
high recombination, deep stacks and script access. The [10k full run](regular.csv)
checked 4,999 accelerated tallies per recording mode. [Ancestry-only](ancestry.csv)
and [explicit pedigree](explicit.csv) tests exercised fallback.
The [full recorded 100k audit](full_check.csv) used seed 41 and checked
4,992 accelerated batches through the 5,000th tally. All runs matched the
archived stock stdout exactly, including cached fitness and subsequent RNG
draws. Recorded runs also matched the encoded tree tables excluding provenance.
