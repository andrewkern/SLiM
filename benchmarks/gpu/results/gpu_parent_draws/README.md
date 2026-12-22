# CUDA parent draws in WF reproduction

## Measurements

The [selection and recombination model](../../selection.slim) ran for 5,000
ticks with 100,000 diploids. Stock times and expected outputs came from the
[archive](../gpu_100k/README.md). The comparison against a4101b77 used
two concurrent A100s on a shared host. Seed 41 ran the candidate first
on GPU 1 and CPU 54. Seed 42 ran the control first on GPU 2 and CPU 56.
Times include startup, output and exit.

| Recording | Stock (s) | [a4101b77](before.csv) (s) | [CUDA draws](after.csv) (s) | Wall time saved | Stock / new |
|---|---:|---:|---:|---:|---:|
| On | 898.98 | 47.64 | 43.77 | 8.1% | 20.54× |
| Off | 485.45 | 31.74 | 29.30 | 7.7% | 16.57× |

Both seeds improved in both modes. Each GPU run completed 5,000 fitness
batches and each recorded run used CUDA for all 243 simplifications.

The [separate profiles](profile.csv) use tree timers with recording on.
The first implementation advanced past both parents and stepped through
two event draws in sequence. Across the same two seeds, draw time fell
from 12.73 to 10.37 s but wall time changed from 50.47 to 50.28 s.
The final implementation uses independent jumps. On GPU 0 and CPU 57
with seed 41, the host control ran first. Draw time fell from 17.48 to
12.32 s within reproduction, which fell from 21.81 to 16.74 s. Draw time
includes event processing. These diagnostic runs were slower overall
than the timed comparison above.

## Draw order

For a child with no mutations or crossovers and two available strand bits,
SLiM consumes four PCG outputs. The first two select parents, then one per
gamete determines whether any events occur. The [host loop](../../../../gpu/wf/parent_pairs.inc)
saves the initial 128-bit state in the space previously occupied by two
doubles. It computes states three and four directly from that checkpoint.
The integer comparison uses the inclusive zero-event threshold on the
same 53-bit grid as Eidos.

If a strand bit refill or an event is possible, the loop resumes immediately
after the two parent draws and uses SLiM's usual gamete routines. That keeps
variable-length draws interleaved in their original order. A CPU fallback
needing the selected parent can regenerate its uniform from the checkpoint.

The [parent kernel](../../../../gpu/batch.cu) regenerates the two parent uniforms
from the checkpoint during alias sampling. This path requires device parent
ranges and single mutation and recombination maps. The host still generates
uniforms for other batches. The implementation depends on the bundled
pcg64_fast engine, its post-step output and Eidos's strand bit sentinel.

## Verification

Use the [window build instructions](../gpu_window/README.md) with
`--window --require-full-fitness` and both recording modes. For diagnostics,
`--host-parent-draws` selects the previous loop and `--check-parent-draws`
compares both CUDA uniforms for each replayed child against the CPU generator.
The check includes a device readback and is excluded from the timed comparison.

The [100k audit](audit100k.csv) checked 20,900,000 pairs over 210 ticks
and 12 simplifications against tskit. At 10k, the [full runs](regular.csv)
checked 49,990,000 pairs per recording mode and the [stacked mutation and
crossover test](stress.csv) checked 2,070,000 pairs. The [ancestry-only](ancestry.csv)
and [explicit pedigree](explicit.csv) controls exercised the host path.
All comparisons require exact stdout and, when recording, equal encoded
tree tables excluding provenance.
