# Recorded WF wall-time profile for b424ecf0

The [clean runs](rebench.csv) used the committed 100,000-diploid window
build for 5,000 ticks with recording, selection and recombination.
The mean was 84.007 s against 898.975 s from the archived stock runs,
or 10.70×. The per-seed ratios were 10.29× and 11.12×.
Device 1 and CPU 54 ran seed 41, and device 2 and CPU 56 ran seed 42
concurrently on a shared host. The executable arguments match the
[parent report](../README.md), with one seed per invocation.

## Time by stage

The [instrumented runs](profile.csv) used the same seeds and devices.
Temporary host scopes in the generated benchmark sources used the existing
TreeClock timer and preserved CUDA overlap. Wall times include transfers
and waits where they occurred. The [nested timers](timers.csv) are
inclusive. Only the following top-level breakdown is additive.

| Stage | Mean seconds | Share |
|---|---:|---:|
| Offspring production | 31.00 | 37.05% |
| Tree maintenance | 30.75 | 36.75% |
| Mutation registry | 10.84 | 12.96% |
| Fitness stage | 9.61 | 11.49% |
| Other including startup and output | 1.46 | 1.75% |
| Total | 83.66 | 100% |

* Offspring production included 24.76 s in the two-gamete draw loop,
  2.06 s buffering tree links, 1.42 s finishing edits and 1.02 s resolving
  parents. These are host scopes. Parent upload and GPU work overlap edits.
* Tree maintenance included 27.73 s in simplification after buffering.
  The ancestry adapter used 10.97 s including 9.13 s for simplifyWF
  (host scheduling, transfers, CUDA merge and edge squashing).
  Table sorting took 7.49 s including 1.69 s for edge sorting. Site
  deduplication took 2.54 s. Writing buffered rows took 3.32 s including
  0.26 s for compactWindow. Writes can also occur at script boundaries.
* Registry maintenance included 3.83 s for tally, 2.87 s for run usage
  and 1.99 s for deduplication. Tally includes early fitness submission.
* The fitness stage included 6.50 s building the GSL-compatible alias table.
  Waiting for previously submitted fitness results took 0.020 s. This
  measures exposed wait time only.

## Draw-loop sample

A [separate seed 41 run](events41.csv) on GPU 0 and CPU 57 timed event
handlers every 13th tick starting at tick 3. In [the sample](events.csv)
event0, event1 and event2 represent mutation-only, crossover-only and
joint events. Event3 (fallback) and event4 (mutation recording) are
nested. Scaling sampled times by 13 estimates 13.68 s, 5.91 s and 0.18 s
respectively within the 26.86 s draw loop. About 5.95 s was in recordEdit
for mutations. The residual includes routine random draws, loop overhead
and sampling error. Instrumentation adds overhead, so these estimates
should guide experiments rather than predict gains.

All five GPU processes matched archived stdout and final tree tables
excluding provenance. Each completed 5,000 GPU fitness batches and
243 CUDA simplifications. Stock was never rerun.
