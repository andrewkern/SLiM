# GPU parent lookup during WF reproduction

## Measurements

The [selection and recombination workload](../../selection.slim) used
100,000 diploids, 5,000 ticks and seeds 41 and 42. Times include startup,
output and exit. The stock results come from the [archive](../gpu_100k/README.md).
Seed 41 ran on A100 device 1 and CPU 54, seed 42 concurrently on device 2
and CPU 56. The candidate ran first for seed 41 and last for seed 42.
Each process used a fresh population. The host was shared.

| Recording | Stock (s) | [83c6f043](before.csv) (s) | [New](after.csv) (s) | Wall time saved | Stock / new |
|---|---:|---:|---:|---:|---:|
| On | 898.98 | 53.44 | 46.86 | 12.3% | 19.19× |
| Off | 485.45 | 40.88 | 32.46 | 20.6% | 14.95× |

## What changed

* The [window recorder](../../../../gpu/trees/window.cuh) copies parent slots directly
  from the device sampler before fitness can overwrite them. Only sparse
  breakpoint records are uploaded. Multi-event gametes retain the CPU's
  source index. At flush, the final cohort's source indices and the
  window's pedigree IDs reconstruct immediate parent IDs.
* The [fitness and assembly kernels](../../../../gpu/batch.cu) share the full
  mutation range through the selected list's start offset and a separate
  length that includes neutral mutations. For eligible gametes the CPU
  queues a child slot, breakpoint and mutation. CUDA resolves the parent
  ranges and allocates exactly the inherited length plus any insertion.
  Offsets are internal to the arena and may vary with warp order. Mutation
  order within each run is preserved.
* SLiM still draws random numbers and creates mutations in stock order.
  A conservative bound using the largest mapped run keeps the host lookup
  active near arena limits. Complex gametes retain stock handling. Deep
  stacks are gathered from the assembled child, skipping the new mutation
  when reconstructing inherited alleles.

## Intermediate profiles

The [window-only experiment](window.csv) and [matched control](window-before.csv)
used tree timers. Time buffering parent links fell from 2.11 to 0.26 s
on average. The [first version with device lookup](lookup.csv) averaged
46.91 s against [55.62 s](lookup-before.csv) with recording on and timers off.
That pair reversed the order above. The final version also uses device lookup
without recording and copies the allocation counter back with the edit results.

In a [separate seed 41 profile](stages.csv) on device 0 and CPU 57, the first
device lookup version ran before the baseline. Total reproduction fell from
23.82 to 18.50 s, including a draw loop that fell from 17.71 to 14.67 s.
Temporary timers also sampled event handling every 13th tick starting at
tick 3. Sampled values are raw accumulated seconds, nested within draws.
Both instrumentation overhead and shared-host variation affect these times.

## Verification

The runner checks exact stdout including cached fitness and subsequent
random draws. Recorded outputs also match all encoded tree tables except
provenance. The [100k audit](audit100k.csv) compared 12 CUDA simplifications
with tskit. The 10k [stacking and crossover test](stress.csv) and
[host lookup control](host-inputs.csv) checked 18 each. The [ancestry-only](ancestry.csv)
and [explicit pedigree](explicit.csv) cases checked 19 and 18 respectively.
The [10k full run](regular.csv) covered both recording modes.

Use the [window build instructions](../gpu_window/README.md) with
`--window --require-full-fitness` and omit `--record-only` to run both arms.
Add `--require-device-inputs` for a diagnostic run that checks use of GPU
parent ranges. DEVICE_INPUTS reports device lookups and total queued edits
through the last 100-batch marker. It excludes CPU fallback gametes.
Use `--host-inputs` to force the host lookup while retaining sparse windows.

In the [100k coverage run](coverage.csv), seed 41 reported 19,306,639 GPU
lookups out of 19,306,639 queued edits through batch 4,900 in each recording
mode. Reproduction took 14.89 s with recording and 13.08 s without it.
All final 100k runs completed 5,000 fitness batches and each recorded run
completed all 243 CUDA simplifications.
