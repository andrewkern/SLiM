# Keeping WF ancestry scheduling on CUDA

## End-to-end timings

The [recorded WF workload](../gpu_radix_sites/README.md) uses 100,000
diploids, selection, recombination and 5,000 ticks. These wall times include
startup and final tree output. Seed 41 ran on A100 device 1 and CPU 54.
Seed 42 ran on device 2 and CPU 56 concurrently. The first round ran
d7926822 first on seed 41 and the candidate first on seed 42. The repeat
reversed both orders. The stock times are [archived](../gpu_100k/README.md).

| Round | d7926822 (s) | New (s) | Stock / new |
|---|---:|---:|---:|
| First | [81.58](before.csv) | [61.33](after.csv) | 14.66× |
| Reversed | [61.55](repeat-before.csv) | [51.69](repeat-after.csv) | 17.39× |
| Mean | 71.56 | 56.51 | 15.91× |

The archived stock mean is 898.98 s. All timed GPU runs completed 5,000
fitness batches and 243 GPU simplifications. The observed mean wall time
fell 21.0% across four comparisons. Both baseline processes in the first
round took over 80 seconds on this shared host, so the combined reduction
may overstate the improvement. The reversed round alone showed a
16.0% reduction.

## Where the time went

[Stage times](stages.csv) are nested host measurements in seconds. The
baseline breakdown used temporary timers around the calls in simplifyWF.
The CPU dependency schedule took 1.37 s. GPU indexing, merging, mutation
mapping and the result wait took 7.16 s. Upload and download within
simplifyWF took 0.28 s and 0.21 s. The earlier edge sort, including both
transfers, took 1.72 s, and host pruning took 1.27 s.

1. Keep sorted edge columns on CUDA. Count dependencies for every edge
   whose child also has children. When the last dependency completes, put
   that parent in the next queue. Kernel boundaries separate levels and
   the host checks for termination every 16 levels. The GPU can ignore
   branches with no contributing descendants during the sweep. This
   avoids the separate CPU pruning pass, two CPU walks over the edges,
   the download of sorted columns and the upload of packed edges and
   parent order. The two-seed mean simplification time went from 18.87 s
   on [d7926822](profile-before.csv) to 14.50 s with [device queues](profile-scheduler.csv).
2. Inspect incoming spans only when a unary lineage needs a root decision.
   Cache that decision until the next incoming boundary. Keep the first
   and last contributing labels to avoid revisiting child spans when
   one or two contribute. A diagnostic build counted up to 4,428 incoming
   edge visits for a single parent before this change. On device 0 and
   CPU 57, seed 41, the new sweep ran first, then the queue-only version.
   Ancestry fell from 9.09 to 4.37 s and simplification from 14.61 to
   10.11 s. These times include the device edge sort within ancestry.
   Writing buffered rows took another 3.44 s on the final build.

## Validation and reproduction

Use the [buffered WF build and runner](../gpu_window/README.md). The new
scheduler is enabled with `--window` on eligible single-chromosome WF
tables with at least 4,096 edges. Use `--require-resident-edges` to enable
timers and check for a successful resident simplification. Use
`--host-schedule` for the host pruning and scheduling control. Both
use the updated sweep.

The runner checks exact stdout including cached fitness and subsequent RNG
draws, plus encoded tree tables excluding provenance. With `--check-trees`
the reference copy uses the complete sorted edge set and tskit simplification.
The [100k audit](audit100k.csv) checked 12 simplifications in 210 ticks.
The 10k [stress case](default.csv) and [CPU scheduler control](host.csv)
checked 18 each. The [ancestry-only](ancestry.csv) and [explicit pedigree](explicit.csv)
tests checked 19 and 18. The [10k full run](regular.csv) covered recording
both off and on. A temporary [fallback test](fallback.csv) forced simplifyWF
to return false after every second queue traversal, before committing host
output. All nine CUDA and nine tskit calls together matched the stock final
trees. The injected failures are absent from the benchmark build.
