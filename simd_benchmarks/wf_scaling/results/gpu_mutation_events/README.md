# Batched mutation recording in the CUDA WF benchmark

The [buffered tree recorder](../gpu_window/README.md) now uses the insertion
point found during CUDA gamete assembly to identify mutations inherited at
the new mutation's position. The warp returns either an empty marker, one
mutation index, or a marker for multiple inherited mutations. Only that last
case needs a gather of the inherited runs for recording. The host appends
site and mutation columns in child order, interleaving rows already recorded
by stock for exceptional gametes. SLiM still draws the random numbers,
creates mutations and updates the registry on the CPU.

The second change puts edited run pointers directly into the flat generation
buffer after parent resolution. The existing flush installs them on child
objects before scripts need access. Both changes apply to eligible buffered
WF generations with mutation recording and implicit pedigrees.

## End-to-end measurements

The workload used 100,000 diploids, 5,000 ticks, selection, recombination
and tree recording. Wall time includes startup and final tree output.
Seed 41 ran on A100 device 1 and CPU 54, seed 42 on device 2 and CPU 56.
Each pair ran concurrently across seeds. Stock times come from the
[archive](../gpu_100k/README.md). Speedups divide mean wall times.

| Round | Build | Seed 41 (s) | Seed 42 (s) | Mean (s) | Stock / GPU |
|---|---|---:|---:|---:|---:|
| Both | Stock | 874.29 | 923.66 | 898.98 | |
| 1 | [b424ecf0](first-before.csv) | 80.24 | 99.46 | 89.85 | 10.01× |
| 1 | [Batched recording](batched.csv) | 75.98 | 72.62 | 74.30 | 12.10× |
| 2 | [b424ecf0](before.csv) | 87.70 | 83.61 | 85.66 | 10.50× |
| 2 | [Batched recording and direct patches](after.csv) | 69.71 | 74.09 | 71.90 | 12.50× |

The first round ran the candidate first for seed 41 and last for seed 42.
The second reversed that order. Both rounds used the same committed baseline.
The final build cut mean wall time by 16.1% in round 2. The shared host
showed substantial timing variation, so the difference between rounds does
not isolate the benefit of direct patches.

A separate [seed 41 profile](profile.csv) ran the final build then b424ecf0
on GPU 0 and CPU 57 with `--tree-timing`. Reproduction fell from 31.56 to
22.41 s, including 0.75 s for batched mutation row preparation and append.
Of 9,997,957 rows, 100,829 came from CPU fallback. GPU edits found 202
single inherited alleles and no deeper stacks. Simplification took 27.92 s
on the new build, plus 3.34 s for writing buffered rows. Stage times are
nested. The mutation timer excludes GPU lookup and CPU mutation creation.

## Validation

The runner checks exact stdout including cached fitness and subsequent RNG
draws. It compares final tree tables including metadata, ignoring provenance.
The [100k audit](audit100k.csv) also checked all 12 simplifications against
tskit. The [10k stress test](stress.csv) checked 18 simplifications, including
script boundaries and forced fixation. Of 41,320 mutation rows in batches,
23,751 came from CPU fallback. GPU edits encountered 240 single inherited
alleles and two deeper stacks. The [ancestry-only](ancestry.csv) and
[explicit pedigree](explicit.csv) tests checked another 19 and 18
simplifications. The [10k control](regular.csv) ran 5,000 ticks with recording
both off and on. The stress test also passed with the [scalar recorder](scalar.csv)
and with [overlap disabled](no-overlap.csv) by unsetting SLIM_GPU_OVERLAP
before launching the executable.

## Reproduction

Use the [window instructions](../gpu_window/README.md) with the appropriate
population-specific binary. The new path is enabled by default with
`--window --record-only`. Add `--scalar-states` for the original recorder.
With `--tree-timing`, the STATE_ROWS columns after seed and recording flag
give total rows in batches, edits with one inherited allele, edits with
multiple inherited alleles, and fallback rows. To exercise deep stacks use
the 10k binary with the following options.

```sh
--population 10000 --record-only --window-stress --check-trees --require-deep-stack --steps 210 --seeds 41
```
