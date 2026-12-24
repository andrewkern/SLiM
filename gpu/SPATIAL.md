# Spatial nonWF simulations on the GPU

The same serial `slim_gpu` executable runs WF simulations, the
[periodic example](../tests/gpu/nonwf_spatial.slim) and
[bounded habitats](#bounded-habitats). SLiM selects the eligible
operations at run time. The population size can change every tick.

## Run the example

From the source root, [build the serial executable](WF_LOOP.md#build-and-run).
Use the regular CUDA build. Enabling `SLIM_GPU_TIMING` omits the
resident spatial loop. Run the script directly with SLiM's usual options.

```sh
build/gpu/slim_gpu -s 41 -d N=10000 -d FINAL_TICK=140 tests/gpu/nonwf_spatial.slim
```

For a separate diagnostic run with tree recording and device counters,
choose an available GPU. Give each recorded run its own directory
because the model writes `final.trees` in its working directory.

```sh
d=$PWD/benchmarks/gpu
g=$PWD/gpu
tests=$PWD/tests/gpu
gpu=$PWD/build/gpu/slim_gpu
stock=$d/.stock-cache/slim
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
mkdir "$work/single"
(cd "$work/single" && python3 "$g/wf_loop.py" --trace-batches "$gpu" \
    -s 41 -d N=10000 -d RECORD=T -d FINAL_TICK=140 "$tests/nonwf_spatial.slim" \
    >stdout 2>stderr)
grep -c '^SPATIAL_STEP ' "$work/single/stderr"
```

The example has a 1 Mb chromosome, three mutation types, selection,
recombination, nearest-neighbor mating and Gaussian dispersal. The
interaction radius is `min(0.45, 2/sqrt(N))`. The first tick initializes
the population. A fully accelerated 140-tick run then reports 139
`SPATIAL_STEP` lines. The model emits full state, coordinates and fitness
at ticks 24, 50, 86 and the last tick. It also prints the number of births
that crossed a boundary and samples from both RNG streams.

## Daughters and sons

Use [nonwf_sexual.slim](../tests/gpu/nonwf_sexual.slim) for separate sexes.
`DAUGHTER_SD` and `SON_SD` control the standard deviation **along each
axis** in habitat units. The example uses a periodic unit square.
This run gives sons four times the dispersal scale of daughters.

```sh
build/gpu/slim_gpu -s 41 -d N=10000 \
    -d DAUGHTER_SD=0.002 -d SON_SD=0.008 tests/gpu/nonwf_sexual.slim
```

Each surviving female has at most one birth per tick. She chooses the
nearest male within `MATE_RADIUS` and skips reproduction if none is
available. After `addCrossed()` assigns the offspring's sex, the model
draws independent displacements from the mother's position and wraps
both axes. All adults and offspring compete together after dispersal.
The defaults are `DAUGHTER_SD=RADIUS/8`, `SON_SD=RADIUS/2` and
`MATE_RADIUS=RADIUS`. Either scale can be zero. The two radii can differ.

```eidos
2: first() { i2.evaluate(p1); }
reproduction(NULL, "F") {
    mate = i2.nearestInteractingNeighbors(individual, 1);
    if (!size(mate)) return;
    offspring = subpop.addCrossed(individual, mate);
    sigma = (offspring.sex == "F") ? DAUGHTER_SD else SON_SD;
    pos = individual.spatialPosition + rnorm(2, 0.0, sigma);
    offspring.setSpatialPosition(subpop.pointPeriodic(pos));
}
```

Use `initializeSex()` and set the mate interaction's exerting sex
with `i2.setConstraints("exerter", sex="M")`. The receiver constraint
can be female or unspecified. Use a separate unconstrained interaction
for density. The [expression check](spatial/spatial_plan.h) accepts
the sex test above or a test for `"M"`, either directly inside `rnorm()`
or assigned to a local immediately beforehand. Each scale can be a
numeric constant or the quotient of two constants and must lie between
zero and the shorter habitat extent. A common scale also works.
Other conditions, such as a test on the mother's sex or age constraints
on mates, return the callback to Eidos.

The GPU maintains SLiM's ordering of adult females, daughters, adult
males and sons for survival, while tree records follow birth order.
If two males tie for nearest, the host uses the XY snapshot and SLiM's
k-d tree to resolve the tie. Genotypes and genealogy stay resident.
See the [stock comparisons](../benchmarks/gpu/results/gpu_sexes/README.md)
for realized displacements and timings.

## Independent seeds

For many independent seeds, run one process per model and parameter set.

```sh
python3 "$g/spatial_replicates.py" "$gpu" "$tests/nonwf_spatial.slim" "$work/jobs" \
    -d N=10000 -d RECORD=T -d FINAL_TICK=140 --cpu 20 --seeds $(seq 41 104)
```

Jobs run in order. Each gets a new Community, seed, ID counters, constants
and working directory, e.g. `jobs/1-41/` with `stdout`, `stderr` and any
model files. The CUDA context and scratch buffers persist. Use a new output
directory, self-contained nonWF scripts and nonnegative 63-bit seeds.
Relative input paths resolve inside each job directory. A failing job
stops the batch. Add `--trace` for per-job diagnostics or `--check-trees`
for independent tree checks.

For adaptive runs on Linux, use `--stdin-seeds` in place of `--seeds`.
Write one seed per line. Each reply gives the absolute job directory and
the worker's elapsed seconds, separated by a tab. You can inspect the
output and choose another seed while the same process keeps its CUDA
context. Closing the input ends the worker. The first job pays for CUDA
initialization. The per-job time excludes time waiting for input and
final process shutdown.

```sh
printf '41\n42\n41\n' | python3 "$g/spatial_replicates.py" \
    "$gpu" "$tests/nonwf_spatial.slim" "$work/stream" --stdin-seeds \
    -d N=10000 -d RECORD=T -d FINAL_TICK=140 --cpu 20
```

In Python, `spatial_replicates.stream(binary, model_bytes, output_dir,
seed_iterator, defines)` yields `(path, seconds)` before requesting the next
seed. Wrap it in `contextlib.closing` when you might stop early. The wrapper
uses a private pipe for requests. No other process needs to stay running.

## What can stay on the device

The schedule matches operations in the parsed Eidos expressions.
Local names, object IDs, filenames and seeds can change. The following
conditions describe the periodic loop. Both loops check the active
callbacks on every tick.

* One deme in periodic XY space, a single diploid autosome
  with one mutation run, a direct multiplicative fitness trait and no
  custom selection, interaction or survival callbacks. Disable mutation
  run experiments. Use a fixed unit-strength interaction without constraints
  and a positive radius smaller than half either extent.
* A single `first()` evaluates the mating interaction on adults. In a
  hermaphroditic population each adult looks up one nearest neighbor.
  With separate sexes only females search for mates, as described
  [above](#daughters-and-sons). Skip an empty result, cross with the
  mate and displace the offspring with `rnorm(2, 0.0, sigma)` and
  `pointPeriodic()`. The wrap counter is optional.
* A single `early()` evaluates all candidates, computes
  `(1.0 + interaction.totalOfNeighborStrengths(animals)) / (PI * radius^2)`
  and sets fitness scaling to capacity divided by this density. The
  extinction guard and candidate count in the example are optional.
* With tree recording, use a fixed simplification interval. Remembered
  samples, coalescence checks, unsupported table layouts or a large
  pending genealogy can require host execution. Some late readouts,
  including the example's `outputFull()`, can read device state directly.

The grid uses separate binary64 products and additions. Exact ties defer
to SLiM's k-d tree order. The shuffle and draw code preserves the serial
PCG streams, including strand refills, rejected draws and isolated adults.
For sparse events CUDA identifies candidate mutations, crossovers and
Gaussian rejections. The host resolves their order and uses SLiM's samplers
for exceptional draws. More complex rates can use host draws while
inheritance, fitness and survivor selection stay on the GPU. Both
paths apply the child's dispersal scale and periodic wrapping on CUDA.

Survivors keep their relative order, ages, mutations and pedigree links.
Fixed mutations honor each type's conversion policy. The recorder retains
sampled ancestors across simplifications and exports live individuals,
node IDs and edge indexes. SLiM and tskit finish the output. An unsupported
event can restore the cohort, resume ordinary Eidos execution and return
to CUDA on a later tick. The query grid and fitness batches can also run
independently during host ticks. Available GPU memory, the number of
mutations, retained ancestry and the peak candidate count limit scale.

## Bounded habitats

The [bounded example](../tests/gpu/nonwf_bounded.slim) uses a shifted
rectangle, separate sexes and an age-dependent habitat map. It prints
population state and future random numbers at ticks 7 and 14. With
`RECORD=T` it also writes `final.trees` in the current directory.

```sh
build/gpu/slim_gpu -s 84001 -d N=8303 -d AGE=T -d RECORD=F tests/gpu/nonwf_bounded.slim
```

The bounded loop recognizes the following combination of operations.

* A single nonperiodic XY deme has at least 4,096 individuals at entry,
  one diploid autosome, one mutation run and no new mutations. One
  segregating allele can affect survival or Poisson fecundity. Loss,
  fixation and restart logic can return the population to SLiM.
* `first()` evaluates a Gaussian mating interaction, optionally after
  reflecting adult movement. A reproduction callback draws one partner
  by strength and, on success, calls `addCrossed()` with a Poisson count.
  With separate sexes, only females reproduce and only males supply mates.
* `early()` can disperse newborns with reprising boundaries and set
  survival from `localPopulationDensity()`. A spatial map and a time
  series can restrict survival to a temperature range.
* In the age-structured variant, newborns use `sampleNearbyPoint()`
  with a normal kernel truncated at three standard deviations. Adults
  move independently. Mating and competition have distinct age limits.
  The map can be static or vary seasonally. This path accepts up to 256
  distinct nonnegative values and requires interpolation to be off.

The weighted loop requires x86-64 glibc, the Eidos AVX2+FMA tier and
round-to-nearest.
Compiling the general host code with fast math or FMA enabled disables
ordered queries. The GPU preserves SLiM's k-d traversal order, including
the boundary between vector and scalar Gaussian evaluations in each row.
A rejected movement batch is replayed from the original random state
before any change to the population.

Only complete, recognized statement sequences are eligible. An extra
draw, a different kernel or a custom callback can return execution to
Eidos. Supported log columns and position files can read resident values.
Other observations restore the population before Eidos reads it. Ordinary
host ticks can still batch ordered neighbor searches on the GPU.

## Verify and time

Install the [comparison dependencies](../tests/gpu/requirements-wf.txt).
Set `stock` to your serial stock executable. For the optional CMake
package, set `g`, `tests` and `d` to the corresponding `gpu`, `tests/gpu`
and `benchmarks/gpu` directories under `share/slim/wf-equivalence`.
Use a writable directory for the cache.

```sh
python3 "$tests/fuzz_wf.py" "$stock" "$gpu" "$work/check" --suite spatial \
    --stock-cache "$d/.stock-cache"
python3 "$tests/fuzz_wf.py" "$stock" "$gpu" "$work/check-sex" --suite sex \
    --stock-cache "$d/.stock-cache"
python3 "$tests/fuzz_wf.py" "$stock" "$gpu" "$work/check-bounded" --suite bounded \
    --stock-cache "$d/.stock-cache"
python3 "$tests/check_spatial_queries.py" "$stock" "$gpu" --stress
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$work/sexual.csv" \
    --sexual --cpu 20 --population 1000 10000 100000 --seeds 41 42 \
    --save-stock "$work/stock-sex"
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$work/single.csv" \
    --cpu 20 --population 100 1000 10000 100000 --seeds 41 42 \
    --save-stock "$work/stock"
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$work/coverage.csv" \
    --cpu 20 --population 100 1000 10000 100000 --seeds 41 42 \
    --reuse-stock "$work/stock" --diagnostics
python3 "$d/spatial_benchmark.py" "$stock" "$gpu" "$work/batch.csv" \
    --cpu 20 --population 10000 --seeds $(seq 41 104) --batch \
    --save-stock "$work/batch-stock"
python3 "$d/spatial_summary.py" "$work/single.csv" "$work/batch.csv"
```

Use `--reuse-stock` with the same cache on later runs. Both recording
settings are tested unless you specify `--record on` or `--record off`.
Use `--steps` for a longer model. Standalone wall times include process
startup, CUDA initialization, all output and shutdown. Each batch has
one startup. Divide the sum of its independent stock times by **one**
`batch_wall_s` value. This total repeats on each row. The per-job
`job_s` omits shared process overhead and the first job pays CUDA setup.
Stock uses captured stdout. Batch jobs write it to individual files.
Checking the outputs and loading saved references happen outside the timers.
The summary reports mean times per process, the ratio of total stock to
total GPU time, and the lowest and highest individual process ratios.

The checker compares all stdout and all tskit tables except provenance.
Stock SLiM can serialize uninitialized values for the unused Z coordinate
of 2D individuals. A Z difference still fails the check. To test this
separately use `--initialize-z` with a new reference cache. It sets
`p1.individuals.z = 0.0` on **both** builds just before tree output and may
require a final host restoration. No columns are dropped.

## Check the output formatter

The standalone CUDA test compares the writer's length and text with
`snprintf` for 9, 17 and 18 significant digits. It includes powers of ten,
halfway cases, changes of exponent, signed zero and out-of-range values
that must go to the host writer. Run it from the development checkout
using the same build directory as `slim_gpu`.

```sh
cmake --build build/gpu --target slim_gpu_check_spatial_format
build/gpu/slim_gpu_check_spatial_format
```

## Reading a trace

Use `wf_loop.py --trace-batches --tree-timing` for a separate diagnostic
run. `SPATIAL_GRID` records queries, `SPATIAL_STEP` records completed
device ticks, `SPATIAL_RESTORE` marks handoffs to SLiM, `SPATIAL_RECORDS`
reports resident simplifications and `SPATIAL_COMPACT` reports mutation
storage compactions. `TREE_TIME` intervals include nested timers and
overlapped work, so their sum can exceed wall time. The spatial suite
checks 28 models with both tree settings in fast and audit modes. It
requires the expected path for each model, including deliberate handoffs
and an unsupported reproduction block.

For bounded models, `SPATIAL_BOUNDED` counts resident ticks and
`SPATIAL_BROODS` identifies GPU brood draws. `SPATIAL_RETRY_MOVEMENT`
marks rejected movement batches. `SPATIAL_RANGES` identifies ordered
queries made during ordinary SLiM execution.

For separate sexes, `SPATIAL_SEX` reports tick, female adults before
reproduction, daughters born, surviving females, whether the sparse
draw path ran and whether CUDA shuffled callback order. `SPATIAL_TIES`
reports the tick and number of ambiguous mate choices resolved by SLiM.
