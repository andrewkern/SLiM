# CUDA construction of gametes and deferred haplosome updates

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


These opt-in extensions to the [token sampler](TOKENS.md) address the
two high-cost parts of [offspring generation](PIPELINE.md). The standard
SLiM targets are unchanged. Both switches require the token path.

## Results at N = 10,000

| Execution mode | [20k ms/gen](../results/gametes/gametes_2n.csv) | Speedup | [80k ms/gen](../results/gametes/gametes_8n.csv) | Speedup |
|---|---:|---:|---:|---:|
| GPU baseline 60e18ebc | 1.570 | 1.00× | 1.695 | 1.00× |
| GPU construction only | 1.542 | 1.02× | 1.639 | 1.03× |
| Deferred installation only | 1.341 | 1.17× | 1.498 | 1.13× |
| Both | 1.295 | 1.21× | 1.406 | 1.21× |

The three seed speedups for both switches ranged from 1.18 to 1.25×
at 20k and 1.20 to 1.22× at 80k. Each of seeds 41–43 ran four rotated
repetitions of all four modes after verification and stock controls
(repetition zero). Each replay timed 400 generations after restoration.
Times are means of per-seed medians. Speedups are geometric means of
per-seed ratios. The 20k and 80k runs used A100 PCIe devices 0 and 2
with cores 56 and 29 respectively. The host was shared.

Separate diagnostic runs at 80k compared the [baseline](../results/gametes/stages_baseline.csv)
and [combined](../results/gametes/stages_combined.csv) paths once per seed
in that order on GPU 1, core 55. Timers and CUDA events affect these numbers.

| Interval | Baseline µs/gen | Combined µs/gen |
|---|---:|---:|
| Offspring stage | 947 | 676 |
| Draw loop including immediate event work | 636 | 375 |
| New edit batch including copies and CPU list updates | — | 183 |
| CUDA assembly kernel within the edit batch | — | 16 |
| Install inherited runs or update the flat view | 220 | 5 |
| Registry stage | 438 | 362 |
| Count run uses within registry stage | 80 | 27 |
| Fitness stage | 592 | 582 |

Intervals are nested. Restoration when scripts or registry operations
need the objects is charged to the requesting stage. The CSV bytes field
covers the fitness pass only. Event batches also transfer descriptors,
lengths and a reserved ID span for the edited runs. The kernel accounts
for about 9% of this new batch time. Avoiding the return and subsequent
upload of edited IDs is a candidate for further work.

## Scope and ownership

* **SLIM_GPU_EDITS** queues one mutation, one breakpoint, or one of each.
  [Preparation](../../../gpu/wf/gametes.inc) preserves stock strand, event count, position
  and effect draws and registry insertion order. The GPU reads the parents'
  complete ID lists from the tally arena. One warp per edit locates the
  prefix and suffix at the breakpoint, inserts a new mutation after any
  equal-position stack and writes an ordered list. [Completion](../../../gpu/wf/finish_gametes.inc)
  bulk-loads that list into an allocated SLiM run. The host still owns
  changed runs for registry maintenance, output and fallback.
* **SLIM_GPU_FLAT** lets the pinned array returned by the parent sampler
  serve as the current generation's run references. Changed gametes
  replace their entries. The serial usage tally walks this array directly.
  Eventful parents expose their two runs on demand. The whole array is
  installed before scripts, fixation removal, deduplication or stock
  fallback. The array of individual pointers follows the WF vector swap
  and is consumed before the next parent kernel overwrites the pinned buffer.
* Both paths target the serial fixed-size, single-autosome benchmark with
  one run per haplosome, ordinary stacking, no scripted effects or biological
  callbacks and no explicit cloning, selfing or migration. Incidental
  selfing is allowed. The queue holds 2,048 edits and reserves up to
  1,048,576 IDs. Multiple mutations, multiple breakpoints, missing arena
  entries and excess work use the existing crossing code. The fallback
  decision precedes position and effect draws.

## Differential tests

The combined production path matched stock SLiM across 24,687,564,
31,568,604 and 27,558,307 bytes over three 2,600-generation continuations
from 80k. Checks included cached fitness samples, full final population
output and subsequent random draws. In the first 2,500 batched generations
of each continuation, CUDA constructed 983,845/988,818, 983,955/989,020
and 985,913/990,780 eventful gametes. All 7,500 batches deferred installation.

The six short audit replays compared each GPU edit against an independent
ordered CPU scan, checked parent identities, selected lists, tally counts
and fitness bits. Auditing materializes the view during fitness. A separate
test without audit mode matched 1,810,227 bytes in each of the three
modes on a short chromosome with stacked mutations, forced fixation and
population reads in first, early and late scripts. High recombination,
selfing rejection and the five existing merge regression models passed.

## Reproduction

Follow the [build instructions](RESIDENT.md). Set previous to the
60e18ebc GPU binary, g to this release build, a to stock SLiM, and work
to the snapshot directory. Select a GPU and CPU core for this host.

```bash
d=simd_benchmarks/wf_scaling
r="$work/gametes"
mkdir -p "$r"
python3 "$d/gpu/verify_gametes.py" "$a" "$g"
python3 "$d/gpu/verify_parents.py" "$a" "$g" --inherit
for seed in 41 42 43; do
    python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate tokens --inherit combined --production-path --seed "$seed"
done
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$r/gametes_$age.csv" --cpu "$cpu" --candidate tokens --inherit all --previous "$previous" $late
done
python3 "$d/gpu/gamete_summary.py" "$r"
```

For diagnostics use a --profile build and replay with --candidate tokens
--stages --pipeline --late. Add --inherit combined for the new path.
