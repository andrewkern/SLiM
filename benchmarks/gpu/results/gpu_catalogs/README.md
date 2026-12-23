# Stock SLiM and the GPU build on published models

**We stopped the parity sweep early on December 22, 2026 (Pacific time).**
The completed comparisons gave us enough evidence to choose the next
GPU development target. **Support separate sexes in the GPU-resident
Wright–Fisher generation loop.** Of 47 generated stdpopsim scripts, 42
enable separate sexes, including all 19 human cases. The loop tested
here excluded them. In the four unscaled human examples the GPU build was
**2.09× faster** end to end across three seeds with matched memory
initialization. The SLiM subprocess alone sped up by 2.11×, so little of
the remaining time is in the Python wrapper.

We stopped the paired GPU reruns of manual recipes **18.4-I and 18.4-II**,
both stock runs of **CanFam.EarlyWolfAdmixture_6F14** and an additional
stock replay of **20.6**. The original 20.6 comparison finished. Cancelled
jobs contribute no pass, failure or speedup. We did not run the planned
stage-by-stage profile, so the time attributable to reproduction is
still unmeasured.

**Parity is incomplete.** Of 211 manual pairs that ran to completion
without errors, 209 matched on observable output. A final-state check
reduced that to 208. Across the 46 completed stdpopsim cases and three
seeds, sampled variants matched in all 138 pairs. Both raw and returned
tree tables matched in 123. The other 15 differed only in unused
coordinates. All 138 matched with controlled allocation.

### Follow-up experiment

The [separate-sex results](../gpu_sexes/README.md) cover the new
implementation. They include `HomSap.Africa_1B08` with and without
`Gamma_K17`, two histories with multiple populations and the shorter
catalog. The measurements below preserve the original comparison.

## Timings

| Seed 41, same CPU for both runs | Matches | Stock | GPU build | Total speedup | Median speedup | Faster |
|---|---:|---:|---:|---:|---:|---:|
| [Short recipes](recipes_fast.csv) | 16/16 | 10.70 s | 20.03 s | 0.53× | 0.41× | 1 |
| [Standalone recipes](recipes_standard.csv) | 123/123 | 684.40 s | 774.09 s | 0.88× | 0.63× | 11 |
| [Full sweep, direct SLiM scripts](recipes.csv) | 200/203 | 10,106.23 s | 10,292.11 s | 0.98× | 0.70× | 30 |
| [Short stdpopsim workflows](stdpopsim_fast.csv) | 6/6 | 3.85 s | 5.30 s | 0.73× | 0.67× | 1 |
| [stdpopsim, SLiM process](stdpopsim.csv) | 42/46 | 66.54 s | 48.86 s | 1.36× | 0.61× | 12 |
| [stdpopsim, complete simulation](stdpopsim.csv) | 42/46 | 73.05 s | 55.41 s | 1.32× | 0.71× | 12 |

Only matches contribute time. Total speedup divides the sum of stock
times by the sum of GPU times. The median weights each model equally.
The short versions are subsets of the longer plans, timed separately.
The last two rows time the same models at different stages. Of the 13
matching stdpopsim workflows that took stock at least one second, the
GPU build was faster on 11. It was faster on one of the 29 shorter ones.

![Stock runtime versus GPU speedup for standalone recipes and stdpopsim](speedups.svg)

Both axes are logarithmic. Above 1× the GPU build finished first.
Point titles in the [SVG](speedups.svg) give the case ID and both runtimes.
Rebuild with `python3 plot.py` in this directory.

## Manual recipes

The [recipe harness](../../../../tests/gpu/RECIPES.md) inventories
all 223 files in `QtSLiM/recipes`. There are 212 SLiM scripts, ten
Python companions and a README. Two Python scripts invoke SLiM themselves
with seed zero. Eight prepare inputs or analyze results. We keep those
eight for compatibility testing and omit their speedups.

The [full inventory](recipes.csv) records 220 completed comparisons,
two cancellations and the README. Nine pairs produced the same error
on both builds. Of the 211 successful pairs, 197 matched stdout and
output files byte for byte, 12 more matched after comparing tree tables,
and two differed (15.8 and 20.6). Only 25 matched every byte including
stderr. Of 55 cases with no informative output, 54 passed additional
state checks. The exception, 17.11, is excluded from speedups. The
full-sweep timing row covers the 203 successful direct SLiM scripts,
excluding all Python companions from that row.

The [untimed population census](../../recipe_census.py) covered 171 WF
and 41 nonWF scripts. In 170 of the 212 scripts the population totaled
at most 1,000 at the end of tick one. The median was 500 in WF and
275 in nonWF. This counts individuals across species and subpopulations.
For example, recipe 17.15 starts with one founder and then grows.

The standalone subset covers 103 WF and 20 nonWF examples. All 123
matched on stdout and model output, including 117 byte matches and six
tree table matches. The GPU build was slower on all 53 cases with stock
times below a second. The largest speedup was 3.01× on 17.15, a spatial
nonWF model with periodic boundaries. The GPU handled 544 of the 545
reported simplifications in this subset. All 123 matched again within
the full sweep, with 888.65 s on stock and 1,002.59 s on the GPU build
(0.89×).

### Why the full recipe sweep finished near 1×

Of the 200 timed direct scripts, 161 started with at most 1,000
individuals, and the median was 500. Running each recipe in a fresh
process makes startup expensive for short simulations. The 139 cases
that took stock under ten seconds accounted for 124 of the 186 extra
seconds on the GPU build. The 15 longest cases consumed 82.7% of stock
time and collectively finished within 0.2% of stock.

| Stock runtime | Recipes | GPU faster | Stock | GPU build | Total speedup |
|---|---:|---:|---:|---:|---:|
| Under 1 s | 65 | 2 | 21.75 s | 65.16 s | 0.33× |
| 1 to under 10 s | 74 | 8 | 257.81 s | 338.39 s | 0.76× |
| 10 to under 100 s | 46 | 17 | 1,472.47 s | 1,520.52 s | 0.97× |
| 100 s and above | 15 | 3 | 8,354.21 s | 8,368.03 s | 1.00× |

Long runs can still send tiny batches to the GPU. Recipe 19.5 simulated
ten individuals for ten million ticks. Its [mutation tally timer](../../../../gpu/fitness/tally.inc)
recorded 397 s from submission through completion across ten million
calls. The GPU build took 622 s overall and stock took 200 s.
Recipe 5.3.4 had 37,500 individuals split into 75 populations of 500.
It issued over 675,000 ordinary fitness batches and ran at 0.60×.

Coverage also mattered. Recipe 18.11 generated about 20 million new
nodes between simplifications (10,000 diploids over 1,000 ticks).
That exceeds the [GPU table limit](../../../../gpu/trees/wf_tables.inc#L4)
of 16,777,216 rows. All 50 simplifications fell back to the host
and the run achieved 0.95×. The aggregate hides large offsets between
models. Recipe 19.11 alone saved 1,204 s while 19.5 and 9.11 together
cost an extra 832 s.

### Separate checks

The [diagnostic comparisons](recipe_checks.csv) keep every rerun
separate from the original. The seven examples that require SLiMgui
(10.7, 13.5, 13.6, 13.7, 13.15, 14.14 and 15.15) all matched when we
skipped plotting. This tests the simulation and its outputs only.
Recipe 15.6 stopped on extinction at seed 41 and matched at seed 42.
Recipe 18.2 requires a single root in every interval. It matched when
we extended its input producer, 18.1, from 5,000 to 20,000 ticks.

The `terminal_state` probes add final binary populations including
substitutions, plus the next eight random draws. These cover scripts
that otherwise print only a startup banner, four headless variants and
an input producer. End ticks and random draws matched on all 60 probes.
Population files matched on 59. The only exception was 17.11, with two
different bytes out of 767,464. A second probe found nine differing
bytes in the same file. Stock alone also produced different snapshots.

The `trait_state` probes compared the final population separately from
printed traits. In 15.8 the two simulations reached extinction at cycle
10,013 and the final populations and next draws matched. The ordinary
pair disagreed on 77 lines of phenotype summaries, starting at cycle 225
with means of 0.168276 and 0.168277. In 15.15 the probe found differences
in two log records despite identical final populations and draws. These
remain strict failures. The `fixed_trait_state` probes of 13.10, 15.8,
15.15 and 17.11 all matched.

Recipe **20.6** shows why the comparison treats small differences as
failures. At tick 249 the two mean host phenotypes printed as
−0.0000706364 and −0.0000706365. Population counts first differed
at tick 7,000 and diverged through tick 10,000. With mutation-run
tuning disabled in both species, all 10,000 log rows matched byte for
byte. The controlled result does not replace the original run.

The [completed trajectories](host_parasitoid.csv) include a second
stock run. It differed from the first in 11 log rows but agreed on
population counts at every tick.

| Recipe 20.6 at tick 10,000 | Hosts | Parasitoids |
|---|---:|---:|
| Stock, default | 21,908 | 8,880 |
| Stock replay, default | 21,908 | 8,880 |
| GPU build, default | 19,739 | 888 |
| Both builds, fixed mutation runs | 21,908 | 8,880 |

The [stock replays](stock_replays.csv) record hashes of the observables
that varied at a fixed seed. For 20.6, records marked `first 1100 ticks`
cover the header and the first 1,100 ticks so they can be compared with
shorter stock runs. Other hashes cover the complete named outputs.
Each of 13.10, 15.8, 15.15, 17.11 and 20.6 produced more than one
result with stock alone. SLiM uses elapsed time to choose mutation-run
partitions. Changing a partition can change the order of floating-point
sums in trait calculations. The separate fixed-run control disables
these experiments with `initializeSLiMOptions(doMutationRunExperiments=F)`.

## stdpopsim

The [stdpopsim harness](../../../../tests/gpu/STDPOPSIM.md) runs the
same local installation twice. An explicit path selects stock and the
configured default selects the GPU build. The pinned upstream engine
targets SLiM 5. Both arms use the same [SLiM 6 adapter](../../../../tests/gpu/stdpopsim_slim6.patch)
for metadata and neutral mutation overlay.

The shorter plan covers 34 demographic histories and all 12 catalog
distributions of fitness effects. Use the per-model scaling factors in
the CSV, a 10 kb contig and a burn-in of 0.1 N. The sampling plan requests
two individuals per available present-day population or the catalog
times for an ancient-only model. Scaling can collapse nearby events.
These settings test software consistency and make no claim about the
accuracy of a rescaled demographic history.

| Default allocation, shorter plan | Raw trees | Returned trees | Both | Selected cases |
|---|---:|---:|---:|---:|
| [Seed 41](stdpopsim.csv) | 42/46 | 44/46 | 42/46 | 12/12 |
| [Seed 42](stdpopsim_repeats.csv) | 42/46 | 43/46 | 42/46 | 12/12 |
| [Seed 7301](stdpopsim_repeats.csv) | 39/46 | 43/46 | 39/46 | 12/12 |

All 138 pairs agreed on ordered sample IDs, sequence length, site
positions, alleles and genotypes.

All failures above were confined to the location column of the
individuals table in nonspatial models. At seed 41 the affected histories
were DroMel OutOfAfrica, HomSap AmericanAdmixture, PapuansOutOfAfrica
and AshkSub. The [individual constructor](../../../../core/individual.cpp#L106)
initializes these unused coordinates in CUDA and leak-checking builds.
The [tree writer](../../../../core/species.cpp#L9644) saves all three axes.
Three of the four [stock versus stock replays](stdpopsim_stock_replays.csv)
also differed in the stored values of unused coordinates at the same seed.
The diagnostic replaces just that column in a temporary copy and
requires every other column, the location offsets and stable provenance
to agree. The original comparison remains a failure.

With glibc allocation filling enabled for both builds, all **138/138**
pairs matched both tree sequences across the same seeds. The
[repeats](stdpopsim_repeats.csv) label these controls `zero-standard`
(seed 41), `zero-42` and `zero-7301`. The four early diagnostic repeats
in [stdpopsim_checks.csv](stdpopsim_checks.csv) are separate from that count.

### Which models can use the resident loop?

The `separate_sexes` column in the [catalog](stdpopsim.csv) records
whether the generated script calls `initializeSex()`. All 12 animal
species do so. The five exceptions are the four Arabidopsis cases and
the rice case.

At seed 41 the GPU build reported 3,909 accelerated simplifications out
of 3,909 calls in the 46 shorter models. Of those 46 scripts, 41 enable separate sexes.
Four of the other five set the SLiM mutation rate to zero and add neutral
mutations during postprocessing. At the time of this sweep the resident
loop required a hermaphroditic population with non-neutral fitness effects.

We checked the other five scripts with [untimed GPU batch traces](stdpopsim_trace.csv)
at all three seeds. All 15 replays matched the saved GPU stdout and raw
tree tables. None emitted a `WF_COHORT` entry. The selected Arabidopsis
model ran 82 ordinary GPU fitness batches per seed. The `WF_LOOP` counter
in the original runs covers only startup because the scripts have a
single `first()` event at tick one.

To repeat a trace, set `work` to a saved candidate's `work` directory,
set `gpu` to the absolute path of the candidate executable, and run the
following from the repository root. Use the archived seed.

```sh
trace=$(mktemp -d)
driver="$PWD/gpu/wf_loop.py"
cp "$work/model.slim" "$trace/"
(cd "$trace" && python3 "$driver" --trace-batches "$gpu" -s 41 model.slim >out 2>err)
grep -E '^(WF_COHORT|FITNESS_BATCH) ' "$trace/err"
```

### Unscaled 100 kb runs

The [larger runs](stdpopsim_checks.csv) use Q = 1 for three seeds.
With default allocation, the sample variants matched in **12/12** pairs,
the returned tables in **4/12**, and the raw tables in **0/12**. All
differences were confined to unused coordinates. At seed 41, both
Africa histories had identical returned tables. The three- and
four-population histories retained six and nine differing coordinates,
respectively. In the separate glibc control, setting
`MALLOC_PERTURB_=255` for both arms produced **four complete matches**.
The table below uses only the seed 41 controls. Memory initialization can
change runtimes, so compare within each pair.

| HomSap history | Final diploids | Stock workflow | GPU workflow | Workflow speedup | SLiM speedup |
|---|---:|---:|---:|---:|---:|
| Africa_1B08 | 25,636 | 143.87 s | 78.35 s | 1.84× | 1.84× |
| Africa_1B08 with Gamma_K17 | 25,636 | 205.03 s | 92.53 s | 2.22× | 2.23× |
| OutOfAfrica_3G09 | 96,117 | 135.59 s | 57.03 s | 2.38× | 2.41× |
| AmericanAdmixture_4B18 | 149,338 | 111.15 s | 54.50 s | 2.04× | 2.08× |
| **Total** | | **595.64 s** | **282.41 s** | **2.11×** | **2.13×** |

Final diploids are half the number of sample nodes in the raw tree
sequence, before stdpopsim reduces it to the requested sample.

The same controls matched on both additional seeds. For all **12/12**
controlled runs, stock took 2,242.41 s and the GPU build took 1,072.69 s
for a **2.09×** workflow speedup. Across the three seeds, total workflow
speedups were 2.11×, 2.07× and 2.09×. The individual ratios ranged from
1.84× to 2.38×. The SLiM subprocess alone was 2.11× faster in aggregate.

## Measurement and exactness

The test host used AMD EPYC 7742 CPUs and NVIDIA A100 80 GB PCIe GPUs.
The timing tables above use sequential pairs on one logical CPU with
one visible GPU. Different jobs could run concurrently. These are
single-run observations per case and seed. Small timing differences
can reflect other activity on the host.

Recipe timings include startup, device initialization, simulation, output
and exit. For stdpopsim, `slim_s` measures the SLiM subprocess and
`workflow_s` measures `engine.simulate()`, including generation of the
script, recapitation, simplification and mutation overlay. The CSV also
reports whole Python process times, including imports and saving results.

An exact output check requires successful exits, identical stdout and
identical ordinary output files. Tree sequences require equality of
all data tables, metadata, reference sequence and stable provenance.
File UUIDs, provenance timestamps, executable names and process resource
statistics may vary. The comparison separates recognized GPU counters
and memory reporting from diagnostics. Columns ending in `_exact`
preserve the literal byte checks, including stderr. Matching an error
on both sides earns no pass or speedup.

| Reproducibility | Value |
|---|---|
| Checkout | `gpu` at `286c8f80` |
| GPU build | CMake Release, CUDA architecture 80, built before the reorganization was committed, so `slim_gpu -v` reports `8133b588` |
| SLiM | 6.0.1, serial reference from `e32a30e7` |
| Stock SHA-256 | `a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f` |
| GPU SHA-256 | `1d7cbe7fe51840ec62f392ac92cd05d46cd7923c3d05dd8388b4f5fd162c833a` |
| stdpopsim | `3a163f49e055fddd2ac57806534e7709aab87982`, local adapter on both arms |
| Python | 3.12.8 with [recipe](../../../../tests/gpu/requirements-recipes.txt) or [stdpopsim](../../../../tests/gpu/requirements-stdpopsim.txt) dependencies |
