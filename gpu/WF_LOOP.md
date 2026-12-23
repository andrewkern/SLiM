# GPU-resident WF generations

The serial CUDA build keeps the parent and child haplosomes, mutation lists,
allele counts, registry, fitness vector and sampling table on one GPU
between eligible WF ticks. It can also retain the current genealogy across
scheduled simplifications. The normal SLiM build and its defaults are unchanged.
See the [profile and timing comparison](../benchmarks/gpu/results/gpu_runtime_tuning/README.md),
[validation across sizes](../benchmarks/gpu/results/gpu_runtime/README.md),
[earlier paired measurements](../benchmarks/gpu/results/gpu_wf_sparse/README.md) and the
[original resident loop](../benchmarks/gpu/results/gpu_wf_loop/README.md).

## Build and run

Start in the repository root. One executable accepts different
population sizes, including changes within a simulation. The example
uses CMake 3.18 or newer, an A100 and `nvcc` on PATH. See the
[build guide](README.md#build-and-run) for other toolchains.

```sh
g=gpu
work=$(mktemp -d)
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu --target slim_gpu -j 12
gpu=build/gpu/slim_gpu
export CUDA_VISIBLE_DEVICES=0
"$gpu" -s 41 -d N=1000 "$g/wf_example.slim"
"$gpu" -s 41 \
    -d "TREE_PATH='$work/final.trees'" "$g/wf_example.slim"
```

The [example](wf_example.slim) defaults to 100,000 diploids and runs
5,000 ticks. Its final `first()` reads the completed generation after the
5,000th fitness update. Setting `TREE_PATH` enables tree recording.
The first command overrides N to 1,000 and the second uses the default.
`N` is a constant in this example. Arbitrary scripts need no such variable.
For a custom script with forward mutations, one way to keep a single
mutation run is to set `initializeSLiMOptions(doMutationRunExperiments=F)`
in `initialize()`. The [multi-deme loops](#migration-and-growth) can keep
running during these experiments with the default setting.

For diagnostics only, [wf_loop.py](wf_loop.py) enables developer
reports and explicitly selects the production stages for one process.
It clears inherited `SLIM_GPU*` settings so a previous diagnostic cannot
silently change the run. Pass launcher options before the executable and
SLiM options after it. `--loop-depth 1` through `--loop-depth 10` caps the
number of generations in a graph. The default is five for N ≤ 1,024,
two for N from 1,025 through 32,767 and one for N ≥ 32,768.
`--check-loop` and
`--check-trees` are expensive validation modes. The separate `-DSLIM_GPU_TIMING=ON` build
instruments individual host stages and disables loop entry. Use the
normal build and `wf_loop.py --tree-timing` for individual stage times
or `end_to_end.py --tree-timing` for a stock comparison.

## Changing population size

The [ordinary fitness hook](fitness/hook.inc) reads the number of individuals
SLiM presents for evaluation. It counts which ones need new phenotypes
using SLiM’s recalculation flags. A cohort of adults and newborns can
therefore have a different active count every tick. A dense
suffix uses a pointer into SLiM's array. Scattered individuals are packed
in their original order. Only active individuals receive results.

Pass `--trace-batches` before the executable in [wf_loop.py](wf_loop.py)
to see `FITNESS_BATCH tick candidates active` and `WF_COHORT tick N` on
standard error. Each cohort line marks entry into a resident interval.
The [runtime suite](../tests/gpu/WF_EQUIVALENCE.md#testing-runtime-sizes) checks these
counts against model observations and expected transitions.

For separate sexes, `WF_RESTORE tick steps females uniform` identifies the
length of each interval, the total female count and the parent sampling
method at handoff. In one deme the female count is the first male index.
A change to the sex ratio can require a new CUDA graph even when N stays
constant.

A complete, eligible single-deme WF batch can seed a fixed-width interval.
Its diploid count fixes the parent table length and twice that count
gives the width of the inheritance and tree records. Before changing
width the host drains work, writes pending tree records and invalidates
the old parent map. The first ordinary fitness batch at the new size
seeds the next interval. [CUDA graphs](wf/wf_graph.cuh) capture the cohort
size as a kernel argument and are recaptured on a width change even
if existing allocations are large enough.

The host and device buffers grow on demand. Launches, copies, random draws
and tree offsets use live counts. A capacity larger than the cohort never
creates extra parents or consumes extra random numbers. The [sampler](wf/wf_alias.cuh)
selects a CUDA block width at runtime and processes successive groups of
tiles for N above 131,072. The [event scanner](wf/wf_sparse.inc) refills a
bounded lookahead when needed. At a combined mutation and crossover
rate of 0.35 per gamete, over half the diploid offspring have an event
on average. The [draw loop](wf/wf_draws.inc) can use a checkpoint for
each parent pair at these rates. See [whole chromosomes](#whole-chromosomes)
for the two dense sampling paths.

The [fitness hook](fitness/hook.inc) limits entry
to the resident WF path so indexing a 32-generation tree window stays
within signed 32-bit bounds. The [mutation staging limits](README.md#scope)
and available host and device memory can constrain a run much earlier.
The resize tests reach 131,073 diploids. The optional
[separate-sex stress check](../tests/gpu/check_sex_boundaries.py)
audits neutral sampling at 1,000,001 diploids. The million-entry alias
sampler check tests weights alone.

## Separate sexes

[wf_sexual.slim](../tests/gpu/wf_sexual.slim) uses `initializeSex()` and
an autosome. Pass `-d MALE_FRACTION=0.3` to change the starting sex ratio,
`-d NEUTRAL=T` to use equal parent probabilities, or `-d RECORD=T` to write
`final.trees`. Sex-specific dispersal is a separate
[spatial nonWF operation](SPATIAL.md#daughters-and-sons).

SLiM produces daughters first and sons second. Each diploid gets a
maternal then a paternal gamete. With no migration, cloning or callbacks,
the child sex boundary consumes no random number. The GPU submits the
two groups together and chooses the parents from distinct ranges.

* With selection, each range has a [GSL-compatible table](wf/wf_alias.cuh).
  The GPU resolves the father's alias in the male table before adding
  the first male index. Both draws consume the same PCG64 stream as stock.
* When SLiM uses unit fitness for every individual, the
  [host importer](wf/wf_host_seed.inc) can start without a fitness
  batch. [Uniform draws](wf/wf_uniform.cuh) reproduce the separate PCG32
  stream. CUDA finds potential interval rejections in parallel, resolves
  them in order and accounts for any extra draws. PCG64 then supplies only
  strand refills and gamete events. With an empty mutation registry and
  a zero mutation rate, the graph skips the mutation tallies as well.

The `WF_SEX weighted uniform` line at simulation end counts completed
separate-sex generations in each mode. It includes work after the last
`first()` observation. An audit replays every parent draw against the
corresponding GSL table or SLiM interval sampler and checks the final
random streams. Use `--suite sex` in the [comparison harness](../tests/gpu/WF_EQUIVALENCE.md).

## Migration and growth

The [resident WF loop](wf/resident.inc) can evolve migrating or isolated
populations together, including forward mutations, selection and tree
recording. It handles both hermaphrodites and separate sexes. The
[deme layout](wf/deme_layout.h) packs individuals in SLiM's population
order, keeping the old parent offsets and new offspring offsets separate.
This matters even at constant total N when two populations trade sizes.

* The host draws migrant counts using stock GSL in destination order,
  separately for daughters and sons where applicable. Each multinomial
  comes before that group's parent and gamete draws. The
  [sparse schedule](wf/wf_sparse.inc) accounts for these intervening
  draws, including groups with no crossovers or mutations.
* The GPU selects both parents from the assigned source population. It
  [builds the sampling tables together](wf/wf_samplers.cuh), one per
  source and parental sex. Each table keeps its own GSL normalization
  and local alias indices. Uniform sampling uses the source's own PCG32
  rejection limit. Mutations retain the source population ID, and the
  destination receives the offspring's migrant flag.
* A change in offspring counts drains the preceding batch. The transition
  draws from the old tables and builds the next tables at the new sizes.
  Stable generations share a CUDA graph. The mutation registry, allele
  counts and tree window span the whole species.

The [demographic loop](wf/demes.h) supports one or more populations of
separate-sex diploids, with or without tree recording. It requires a single
nonspatial WF species, one autosome, a shared crossover map, uniform unit
fitness, an empty mutation registry and zero forward mutation rate. Both
sexes must be present in every source and destination. This includes
neutral stdpopsim models that add mutations in Python after SLiM finishes.

SLiM draws migrant counts separately for daughters and sons in each
destination. The [host draw stream](wf/deme_draws.h) interleaves those
GSL draws with recombination and strand choice in stock order. The
[CUDA parent sampler](wf/deme_parents.cuh) packs up to 32 generations
into one batch. It finds possible PCG32 interval rejections in parallel,
then checks the candidates in draw order against the correct source
and sex. The final parent indices and crossover positions feed the
[tree window](trees/window.cuh) directly. Generation offsets and population
ranges keep ancestry and birth metadata aligned as deme sizes change.
With recording off, only the random streams and observable individual
state need to survive the batch.

Eidos still executes every event. [Demographic scripts](wf/deme_events.h)
can change population sizes and migration rates in `first()`, `early()`
and `late()` without materializing the population. This includes the
exponential growth formula, admixture pulses and optional source logging
used in generated stdpopsim scripts. The next reproduction checks the
updated rates and draws source counts in stock order.
The check inspects the logging function body. Reading haplosomes,
removing a population or running an unrecognized script restores the
pending state.

For a supported [late split](integration/split.h) in a selected model,
SLiM samples founders using the preceding generation's parent tables.
The GPU copies the chosen individuals' current haplosome ranges into
the new deme. The [tree recorder](trees/wf_split.cuh) preserves the
unsimplified prefix and the order of the new nodes. Other splits use
the [host handoff](wf/wf_restore.inc), including the previous sampling
tables. When SLiM [changes its mutation-run subdivision](integration/resize.h),
the host resizes its run buffers while the GPU keeps ordered mutation
lists. At handoff the lists are partitioned using the current run boundaries.

`WF_DEMES generations resized migration births` reports completed
generations using the deme layout, changes to the sizes or sex partitions,
generations with a configured migration source and total diploid births.
The layout can cover a single population during mutation-run experiments.
In separate-sex models the same generations also count toward `WF_SEX`.
A generation can count toward both resize and migration totals. See
[selected migration timings](../benchmarks/gpu/results/gpu_migration/README.md)
and [neutral demographic timings](../benchmarks/gpu/results/gpu_demes/README.md).

## Whole chromosomes

Increasing sequence length changes both the number of recombination
breakpoints and the cost of inheriting an entire mutation list. The
[chr21 comparisons](../benchmarks/gpu/results/gpu_migration/README.md)
use the same executable and launch flags as the short-contig tests.

* With no forward mutations, [crossover lookahead](wf/dense_crossovers.cuh)
  calculates how many PCG64 draws would follow each possible starting
  offset. It composes groups of seven and then 63 gametes, the number
  of strand choices per random word. The [host](wf/crossover_stream.h)
  follows those offsets around the intervening migrant draws. CUDA
  reconstructs the accepted breakpoints, including coincident draws.
  Ambiguous counts and rejections return to SLiM's sampler.
* With selection, [CUDA](wf/wf_dense.cuh) predicts counts, positions,
  mutation types and eligible gamma draws on uniform maps. The
  [host](wf/wf_dense.inc) consumes only predictions on the actual RNG
  path. It handles exceptions with GSL, including rejection sampling,
  and uses the same host power function as GSL when the gamma shape is
  below one. The dense path requires at least 256 diploids, the deme
  layout and the resident mutation pool. Each of the two event rates
  must be at most 2 per gamete and their sum at least 0.35.
* For long runs with frequent edits the [inheritance kernels](wf/wf_edit.cuh)
  write a new generation to a second bank. The source stays intact until
  the host has processed mutation stacks. When all alleles are selected,
  the full and selected lists share storage. A neutral birth or a return
  to appending edits restores two lists. With `--trace-batches`,
  `WF_RUN_LISTS 1` and `WF_RUN_LISTS 2` report transitions between these
  representations.
* The [fitness merge](wf/wf_product.cuh) assigns 16 lanes to a diploid.
  They rank two ordered stretches of mutations, keeping one lane of
  lookahead per strand to catch stacks across tile boundaries. Lane zero
  multiplies up to 30 effects in stock order. Stacked positions use the
  unrestricted merge. In parallel the [allele tally](wf/wf_loop.cuh)
  examines 512 haplosomes. Seeing both a carrier and a noncarrier proves
  the allele remains polymorphic. The full population supplies exact
  counts for every unresolved allele before any loss or fixation.
* A supported [terminal sample export](wf/sample_export.h) publishes
  pedigree, ancestry and surviving mutations before Eidos writes the
  tables. After `sim.simulationFinished()` the executable checks final
  weights in every deme, including parents of each sex that contributed
  no offspring. The trace records `WF_SAMPLE_EXPORT tick` and
  `WF_FINAL_WEIGHTS N`. Reading genotypes, continuing the simulation or
  asking for an unsimplified export restores the population as usual.

The signed 32-bit run offsets still bound the number of mutation slots
in a bank. The number of diploids alone does not determine whether a
run fits. Sequence length, mutation density, segregation time, peak
growth and the tables retained between simplifications all affect memory.

## What remains on the host

SLiM controls ticks, scripts, the stock random stream and tskit output.
The host prepares sparse event commands while CUDA executes preceding
generations. It handles unresolved random draws, runs the original
samplers when required and mirrors registry changes. For eligible mixtures of neutral and selected
mutation types, it reserves slots and permanent IDs immediately and
constructs the surviving mutation objects at the next host boundary.
Site, derived-state and mutation metadata remain host owned.

The fixed-width loop supports one species, one subpopulation, one
diploid autosome, one mutation run per haplosome and an implicit
multiplicative fitness trait with unit offset. The fixed-width loop requires
equal parent and offspring counts for that generation, including equal
counts within each sex. Both parent pools must be nonempty in a sexual
model. Sex chromosomes and sex-specific genetic maps use the ordinary
path. Hermaphrodites must allow incidental selfing.
The model must use the ordinary crossover model,
stack mutations and convert fixed mutations to substitutions. Explicit
pedigree tracking, callbacks, scripted effect distributions, active
logging, migration, clonal reproduction and specified selfing fractions
exclude the fixed-width loop. See [eligibility](wf/resident.inc) for the
exact checks. The [deme layout](#migration-and-growth) also supports
multiple mutation runs and changing population sizes.

The fixed-width loop materializes the population before `first()`, `early()` and
`late()` scripts and resumes at an eligible generation. A late event
whose only statement is a provably false `if (integerConstant >= literal)`
without an `else` still runs in Eidos and can leave the population resident.
This covers the disabled verbosity checks in generated stdpopsim models.
Frequent scripts reduce the benefit. Unsupported epochs can still use
the prior CUDA path or ordinary SLiM. A model that never enters the loop
can finish successfully. Check the counters to establish coverage.

## Device and host boundaries

1. [Entry](wf/wf_step.inc) imports shared run ranges from the ordinary
   CUDA fitness batch or [directly from the host](wf/wf_host_seed.inc).
   The first sampling tables use SLiM's final parent weights.
2. [Draw planning](wf/wf_draws.inc) uses a [CUDA lookahead](wf/wf_events.cuh)
   over the PCG stream. When the combined per-gamete mutation and
   crossover rate is at most 0.03, a [sparse scan](wf/wf_sparse.inc) sends
   one RNG checkpoint per generation and records extra draws at each
   edit. The GPU [reconstructs](wf/wf_timeline.cuh) every parent draw and
   strand refill. It prefetches the next page while the host processes
   the current one. Higher rates use checkpoints for up to 32 children
   at a time. CUDA can resolve single-event positions on uniform maps
   and mutation types for eligible mixtures of up to 16 types. Ambiguous
   events and overflowing pages use the stock sampler at the original
   stream position.
3. Each [CUDA graph](wf/wf_graph.cuh) selects parents, applies sparse
   [gamete edits](wf/wf_edit.cuh), counts distinct runs and alleles, retires
   lost and fixed alleles, evaluates diploid fitness and builds the next
   parent table. Its kernels consume the preceding generation's device
   output. The graph has no host nodes or host transfers between steps.
   Fitness calculation overlaps allele counting. If a selected allele
   fixes, its effect becomes neutral and the GPU repeats the ordered
   product before using any weights to build the sampling table.
4. The [sampling table](wf/wf_alias.cuh) reproduces the bundled GSL's
   ordered binary64 sum and two stack-pop orders. When the largest
   table in a batch has at most 1,024 entries,
   one CUDA block fits both stacks in shared memory and one lane makes
   the ordered decisions. Larger populations use parallel prefix sums
   on exactly representable deficits and surpluses. A single fractional
   deficit can often be resolved by [replaying the affected donors](wf/wf_residual.cuh).
   Other distributions use GSL's serial subtraction order on the GPU.
   A block stages both stacks in tiles, carrying the unresolved donor
   or deficit into the next tile and writing finished columns in parallel.
5. [Registry compaction](wf/wf_registry.cuh) preserves SLiM's swap/pop order.
   [Retirement](wf/wf_retire.inc) replays sparse changes at their original
   ticks. Fixed alleles act as identities until compaction removes them.
   The host defers ID reuse until those edits and all stack reads finish.
6. A group can queue up to ten ticks. Bounds on the run arena, registry
   growth, scheduled simplification and SLiM's optimization sweeps can
   shorten it. Each graph uses one pinned upload for all of its
   step descriptors and variable-length event arrays. Each step has one
   reply with a removal mask and any mutation stacks. A group drain collects the
   replies and summary counters. The population stays resident through a drain.
   [Restoration](wf/wf_restore.inc) rebuilds shared runs and fitness for host
   access and invalidates the old maps.
7. With recording enabled, [resident simplification](trees/wf_record.inc)
   compacts parent links, propagates ancestry and retains node and edge
   columns on the GPU. The new parents sort before the edges from the
   previous simplification. The first imported cohort keeps explicit
   node and pedigree IDs. After a resident simplification the current
   cohort occupies consecutive rows. The recorder derives those IDs
   from the first row when needed. The [warp sweep](trees/wf_warp.cuh)
   processes up to 32 outgoing edges in parallel. [Wider families](trees/wf_wide.cuh)
   use an entire thread block. For large, complete ancestry windows a
   [device queue](trees/wf_queue.cuh) releases each parent as soon as all
   its children finish. Workers that run out of work can yield their
   tickets and resume in another launch. The final sort preserves edge
   order. Buffered sites count toward SLiM's adaptive schedule even when
   their mutations are lost. Unsupported windows, including remembered
   samples, use the existing materialization path. Output materializes
   the tables.

## Periodic 2D interactions

The same executable accelerates the
[2D nonWF model](../tests/gpu/nonwf_spatial.slim). The [resident spatial loop](SPATIAL.md)
keeps eligible overlapping generations on the GPU, including the
surviving parents, offspring and genealogy. Its `SPATIAL_STEP` count
is separate from `WF_LOOP`.

Individual queries can still use CUDA when SLiM interprets the reproduction
script. On the first eligible query after `evaluate()`, a
[CUDA grid](spatial/spatial.cuh) computes neighbor counts and the nearest
individual within the interaction radius for each focal individual.
Further queries use the same [snapshot](spatial/spatial.h) until SLiM invalidates
or replaces it. Moving an individual alone leaves that snapshot intact.

Both axes must be periodic. The radius must be positive and smaller
than half either extent. Only same-deme queries without active interaction
callbacks qualify. The grid serves single-receiver `nearestNeighbors()`
calls with count one and `totalOfNeighborStrengths()` calls on the
whole ordered deme with fixed unit strength and no constraints.
Exact nearest-distance ties use SLiM's k-d tree traversal order.
Other queries follow SLiM's existing path. The distance calculation
uses separate binary64 products and sums. The grid is disabled for
host builds defining `__FAST_MATH__` or `__FMA__`.

## Diagnostics

For live counts, pass `--trace-batches` to [wf_loop.py](wf_loop.py)
before the executable name. Direct invocations keep these counters quiet.
`FITNESS_BATCH tick candidates active` reports each ordinary CUDA fitness
call. `WF_COHORT tick N` reports entry into each resident interval. In a
resident interval the subsequent fitness evaluations stay on the device.
`SPATIAL_GRID counts N` or `SPATIAL_GRID nearest N` identifies the
first query that built each spatial grid. The
[spatial checks](../tests/gpu/WF_EQUIVALENCE.md#more-populations-and-overlapping-generations)
audit neighbor counts and individual identities against SLiM.

With the diagnostic launcher, `WF_LOOP` on stderr reports cumulative counters before
`first()` events. [Report](wf_loop.py) names the fields in order.
`resident_steps` counts device generations and `longest_residency` counts
consecutive device generations between host restorations. `max_pending`
is the largest group before registry retirement and `longest_graph` is
the largest single graph launch. These measure different boundaries.
`serial_alias` counts tables that used sequential pairing on the device.
That includes every table at N ≤ 1,024 and the fallback at larger sizes.
`WF_POSITIONS` counts simple mutation and crossover positions decoded by
CUDA. `WF_RECORDS` counts resident simplifications and `WF_SIMPLIFY`
reports all CUDA successes and all simplification calls.

The `rng_spans` counter includes each single-checkpoint generation as
one span. With `--check-loop`, SLiM independently replays count, position,
type and effect draws for the sparse scan, checks the final RNG and strand
buffer, then checks the parent table and selected slots against GSL.
`--check-trees` includes all pending mutation rows in its tskit reference,
including those that have no living descendants.

The [end-to-end runner](../benchmarks/gpu/end_to_end.py) uses fresh processes, records
these counters in CSV and checks stdout and tree tables against stock.
It needs the Python `tskit` package. Its `--legacy-spans` control uses
the earlier CUDA scan even at low rates. Use `--host-scan` for a scalar
scan instead. The independent `--eager-mutations` control constructs
each mutation object at birth. These options enable the resident loop.
See the [control measurements](../benchmarks/gpu/results/gpu_wf_sparse/README.md#controls).

### Device activity

The optional [CUPTI collector](../benchmarks/gpu/cuda_activity.cpp) profiles the normal
executable, including work inside CUDA graphs. This example uses the
CUDA 12.2 headers and library in a Linux toolkit. Set `cuda` to the
directory containing `include/cupti.h` and `lib/libcupti.so`.

```sh
cuda="$(dirname "$(dirname "$(command -v nvcc)")")/targets/x86_64-linux"
c++ -std=c++14 -O2 -fPIC -shared -I"$cuda/include" benchmarks/gpu/cuda_activity.cpp \
    -L"$cuda/lib" -Wl,-rpath,"$cuda/lib" -lcupti -o "$work/activity.so"
CUDA_INJECTION64_PATH="$work/activity.so" SLIM_CUDA_ACTIVITY="$work/activity.tsv" \
    python3 "$g/wf_loop.py" --tree-timing "$gpu" -s 41 \
    -d "TREE_PATH='$work/profile.trees'" "$g/wf_example.slim" 2>"$work/stages.log"
```

Use a fresh TSV path for each process. The collector reports cumulative
nanoseconds, call counts and bytes copied. `Copy1`, `Copy2` and `Copy8`
are host to device, device to host and device to device, respectively.
The `TREE_TIME` lines in `stages.log` give a stage name and seconds.
Stage times include nested stages and concurrent activities can overlap.
Collect end-to-end wall times in separate runs with the profiler disabled.

### Transition tests

Reuse the same executable for the [transition model](../tests/gpu/wf_transitions.slim)
at 1,000 diploids and the runtime-size suite. Set the serial stock path in
`$stock`. Choose an available CPU number.

```sh
python3 tests/gpu/fuzz_wf.py "$stock" "$gpu" "$work/runtime" --suite runtime
python3 benchmarks/gpu/end_to_end.py "$stock" "$gpu" "$work/transitions.csv" \
    --cpu 54 --population 1000 --loop-transitions --check-trees --loop-depth 10
```

The transition test changes maps, size, selfing, fixation policy and
fitness scaling. It checks full population dumps across repeated exits
and re-entry. See the [test and timing commands](../benchmarks/gpu/results/gpu_wf_loop/README.md)
for larger models, saved stock runs and the standalone alias check.

## Comparing with stock

The [comparison guide](../tests/gpu/WF_EQUIVALENCE.md) includes the packaged command,
the 12-case `--fast` check and the full regression suite.

[fuzz_wf.py](../tests/gpu/fuzz_wf.py) compares the same model and seed on serial stock
SLiM and the GPU executable. By default it runs with recording off and on,
each in normal and audit modes. It checks the population, mutation order,
fitness, future random draws and encoded tree tables, excluding provenance.
It saves the model, definitions and both outputs if a comparison fails.

The [two-population model](../tests/gpu/wf_two_pop.slim) starts with 1,000 diploids per
deme. After the initial fitness batches, both demes reproduce together
on the GPU. The `two` scenario maintains both demes.
In `mixed` they trade sizes. In `split` the second deme splits off at tick
24 and disappears after an admixture pulse, exercising resident re-entry.
Pass `--steps 5000` to extend a two-population run beyond the default
140 ticks. This leaves the split, migration and resizing schedule intact.

Use the same executable and a fresh output directory. A single
case index covers both recording modes and both GPU modes.

```sh
python3 tests/gpu/fuzz_wf.py "$stock" "$gpu" "$work/migration" \
    --population 1000 --cpu 54 --scenario two --cases 1
```

See the [full matrix and replay commands](../benchmarks/gpu/results/gpu_wf_fuzz/README.md)
for the parameter ranges, archive location and short-chromosome regression.
