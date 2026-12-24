# Checking the CUDA WF build against stock SLiM

Run **`--fast` after a change**. It compares 12 short, deterministic
simulations at 1,000 diploids per deme. Six record trees. The production
GPU path runs once per case. The runner compares its output with a
separate serial stock executable at the same seed. A mismatch, incomplete
run, unexpected fallback or invalid reference returns a nonzero exit code.

## Quick start

These examples start in the SLiM source root. Use Linux with `taskset`,
a compatible CUDA device and Python 3.11 or newer. For tree comparisons,
install the tested tskit version in your Python environment.

```sh
d=benchmarks/gpu
g=tests/gpu
python3 -m pip install -r "$g/requirements-wf.txt"
python3 "$g/fuzz_wf.py" --fast --list
```

Set `stock` to your serial reference executable and `gpu` to one
`slim_gpu` executable. The same file runs every population size. Choose
an available GPU. The first invocation saves missing stock results.
Later invocations with the same cache only rerun the GPU comparisons.

```sh
stock="$d/.stock-cache/slim"
gpu=build/gpu/slim_gpu
export CUDA_VISIBLE_DEVICES=0
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/fast" \
    --fast --stock-cache "$d/.stock-cache"
```

The local paths above are examples for an existing development checkout.
Executables and reference caches are machine-local. See below for a
clean build. Use a **new output directory** for each invocation. Both
executables run on the first available CPU by default. Override it with
`--cpu NUMBER`.

## Choose coverage

For the bundled manual examples, see the separate [recipe guide](RECIPES.md).
`--suite recipes-fast` runs 16 examples. `--suite recipes-standard`
expands coverage to 123 examples. `--suite recipes` includes the
entire catalog, with per-recipe timings, output files and Python analyses.
These examples use their own model settings and selection options.

The [stdpopsim catalog](STDPOPSIM.md) adds 35 demographic histories and
12 selection cases. Follow the separate virtual environment setup to run
`--suite stdpopsim-fast`, `--suite stdpopsim-standard` or `--suite stdpopsim`.
Each case compares both the SLiM output and the tree sequence returned
by the Python API. All catalog plans support `--list` without installation.

| Option | GPU comparisons | Starting N per deme | Coverage |
|---|---:|---|---|
| `--fast` or `--suite fast` | 12 | 1,000 | 12 distinct models, one recording setting each |
| `--suite smoke` | 16 | 1,000 | Dense crossovers and three two-deme histories, both recording settings and both GPU modes |
| `--suite standard` | 88 | 1,000 | All 16 single-deme families and two seeds per two-deme history, both settings and modes |
| `--suite runtime` | 28 | 127, 1,000, 16,384, 21,680 | Growth and contraction in the same process, unequal demes, overlapping generations and 2D space |
| `--suite demes` | 24 | 1,000 | Three, four and five demes, two seeds per history, both settings and modes |
| `--suite full` | 2,866 + 80 padded | 24 sizes | The WF matrix, including `demes`, three more histories at N = 10,000, 5,000-tick runs and short chromosomes |
| `--suite nonwf` | 24 | 1,000 | Two nonspatial models and a 2D spatial model, two seeds each, both recording settings and GPU modes |
| `--suite spatial` | 112 | 127–1,025 | 28 periodic nonWF models, both recording settings, fast and audit |
| `--suite bounded` | 40 | 8,303 | 10 bounded spatial models, both recording settings, fast and audit |
| `--suite sex` | 292 | 2–65,537 | 60 separate-sex WF models and 13 periodic nonWF models, both recording settings, fast and audit |

The fast set covers strong selection, hotspots, mutation stacking,
high crossover rates, forced fixation, fitness scaling, changing maps,
resizing with selfing, remembered samples, steady migration, unequal deme
sizes and a split followed by admixture and removal. The cases span
42–140 ticks. `wf_suites.py` fixes each model, seed and recording setting.
Add `--list` to see the case IDs, families, recording settings and GPU modes
without running simulations. Use `--list-sizes` to print the initial N values.

`--fast` selects models. `--mode fast` alone keeps the selected model set
and disables internal audits. `--mode audit` adds internal checks of the
active CUDA paths. `--record on`, `--record off` and `--record both`
override the plan. For example, `--fast --mode audit --record both`
runs 24 comparisons. `--record off` and plan inspection work without tskit.

The migrating WF models require one initial fitness batch per deme and
resident reproduction through changes in migration rates and deme sizes.
The split case checks residency before the split, during 61 generations
of migration and after removal. With recording enabled the runner compares the encoded
tskit tables, including metadata, row order and edge indexes. It ignores provenance and
file UUIDs. The output comparison covers the population dumps, mutation
registry and counts, cached fitness and future random draws emitted by
each model. The original benchmark emits counts, fitness and RNG probes.

The full plan reports 80 references for 2–9 base chromosomes separately.
Those use stock's default mutation-run padding to avoid a known stock
crash with padding disabled. The GPU executable runs the unpadded model.
The full plan uses audit-only runs for the short tests and benchmark,
matching the original study. Standalone GSL sampler tests are separate.

## Separate sexes

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/sex" \
    --suite sex --stock-cache "$d/.stock-cache"
```

[sex_cases.py](sex_cases.py) varies the [WF](wf_sexual.slim) and
[2D nonWF](nonwf_sexual.slim) examples. In addition to comparing stdout,
random draws and recorded tables, the suite checks the sex partition at
each census. A match on the wrong execution path fails the test.

* WF cases exercise weighted and uniform parent draws, a single mother
  or father, skewed ratios, dense maps, resizing, changing ratios,
  active observations and re-entry after host execution. Sex-specific
  genetic maps, cloning and an X chromosome must stay out of the loop.
* Neutral demographic cases test two-way and complete migration,
  independent demes, a split, a pulse and removal. They vary crossover
  maps, simplification intervals and population sizes. Short intervals
  test adjacent cohorts with different widths. Long intervals cross
  the 32-generation window boundary. The tests require uninterrupted
  execution through eligible size changes and handoffs at live
  observations, including a logging helper that reads individuals.
* Migrating populations with forward mutations cover uniform and weighted
  sampling, complete source replacement, mixed table sizes, mutation
  stacks, and growth with an unchanged total population size. The
  selected split cases check the weights used to choose founders during
  `late()`. Probes include per-deme fitness and mutation counts, the
  mutation source population, sex boundaries and migrant flags. Full-length
  chromosome cases stress dense crossover sampling, long fitness merges
  and queued ancestry. The suite checks the transition to a filtered
  list after a neutral birth, interrupted batches, splits, and terminal
  sample export with and without a live mutation read.
* Spatial cases cover either sex dispersing farther, equal scales,
  zero displacement, tied mates, different mating and density radii,
  callback order and changing positions on the host. Testing the
  mother's sex or filtering mates by age must hand control to Eidos.
* The two-tick `dispersal_distances` case keeps all founders and newborns
  alive. With recording enabled it checks parent identities and measures
  the shortest periodic displacement from each mother. The CSV gives
  counts and per-axis RMS for daughters and sons. A 6% tolerance applies
  only to this sampling check. The stock comparison still requires exact
  positions and table entries.

[check_sex_boundaries.py](check_sex_boundaries.py) checks the error
stock raises when either sex loses all fitness on the last WF tick or
inside a batch, including a deme that contributes no parents. The last
tick can include a terminal tree sequence export. It also tests
single-sex nonWF populations with zero births. Run it with the same two executable paths. CTest includes it
when both test options are enabled in a release build with resident loops.
Add `--stress` to audit six neutral generations with singleton parent
pools and a large case at 1,000,001 diploids. The large case omits the
full population dump and checks each parent choice and both RNG streams.
The stress check also tests ordered parent rejections over a 32-generation
window of migrating demes with 100,000 and 7,013 individuals. With forward
mutations it checks uniform and weighted draws as the first deme shrinks
to 50,003 and the second grows to 100,011.

## Testing runtime sizes

Run the suite with the same executable used for `--fast`.

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/runtime" \
    --suite runtime --stock-cache "$d/.stock-cache"
```

The two resize models hold each size for 12 ticks and simplify every
seven ticks when recording. One goes from 127 through 1,025, 16,385,
33,001, 1,023, 1,024 and 1, then returns to 127. The other grows from
16,384 to 131,073, shrinks to 10,000 and returns to 16,384. The runner
checks stock population counts, cached fitness, mutation state, RNG
probes, final genomes and recorded tables. It also requires resident
execution for 11 generations at each size, with the correct cohort width
on every entry.

A [third WF model](wf_fluctuating.slim) chooses a new size using SLiM's
random stream on each of the first 32 ticks. It receives no `N` argument.
Seed 7301 starts at 21,680. The runner verifies all 32 target sizes
against the actual counts in the next generation. A final observation
in `first()` at tick 33 causes a fresh fitness batch. The last 15
generations must run on the GPU at the final size. This case checks
the recorded locations as part of the full individuals table.

The remaining cases check both demes when they trade
sizes, a four-deme bottleneck, and nonWF populations before selection.
The `invalidate` model changes two nonadjacent adults' genomes with
recording off. With recording on, SLiM prohibits those changes, so the
model precomputes two nonadjacent newborn phenotypes. The runner checks
that the batch contains exactly the number of newborns plus two or minus
two respectively, after the first tick.

For archived runs only, the other suites still accept a directory with
`<N>/slim_gpu` subpaths. This selects the old size-specific coverage
expectations. Always pass the actual executable for current builds.

## Checking cached fitness at fixation

Three cases in the full suite fix selected alleles in the last generation
before a fitness read. They expose an ordering error even when the final
genomes and future RNG draws match. A fixed allele must stop contributing
to the fitness of that generation. Repeat these checks at N = 1 and N = 1,025 with both recording settings and both GPU modes.

```sh
for case_id in resident-n1-s7301-i5-t100 resident-n1025-s7301-i4-t100 \
               resident-n1025-s7301-i13-t101; do
    python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/fixation" \
        --suite full --only "$case_id" --stock-cache "$d/.stock-cache"
done
```

## More populations and overlapping generations

Use the same stock and GPU executables and cache as above.

```sh
for suite in demes nonwf; do
    python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/$suite" \
        --suite "$suite" --stock-cache "$d/.stock-cache"
done
```

The `three` scenario reverses migration along a line of three demes.
`four` halves two deme sizes for 36 ticks and then restores them.
`five` connects four demes through a hub and sends an extra migration
pulse from p5 into p2. Each starts with N diploids **per deme**.
The runner checks the size of each deme at four snapshots, the initial
fitness batches and resident migration and resize counts. The migrant columns sum the
observations at those snapshots. `pulse_migrants_p2` counts all migrants
in p2 at tick 86, including those from the hub.

The nonWF tests use sexual reproduction and overlapping generations.
For `--scenario nonwf`, each parent produces one offspring at even case
indices and density regulates survival around N. At odd indices births
refill the population to N before viability selection.

For `--scenario spatial`, individuals mate with their nearest neighbor
within a fixed radius on a periodic unit square. Offspring disperse in
both dimensions before local density affects survival. Spatial case
`i` shares its seed and genetic rates with nonspatial cases `2*i` and
`2*i+1`. To run just the two spatial cases in the suite, use

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/spatial" \
    --scenario spatial --cases 2 --stock-cache "$d/.stock-cache"
```

The spatial checks compare ordered X and Y coordinates at 17 significant
digits at ticks 24, 50, 86 and the final tick. Each survivor must have
one position inside the square and both axes must show variation.
`xy_positions` counts positions across the four observations.
`wrapped_births` counts offspring that crossed a periodic boundary
before selection over the whole run. At least one must do so.

The dedicated `--suite spatial` varies genetic rates and distributions,
dispersal, callback order, mutation stacking, fixation policy, observations
and tree exports. It tests changes to the habitat, rates, output size
and remembered samples. It checks that eligible reproduction steps stay on the
GPU, that host events allow re-entry and that an unsupported callback
runs in SLiM. Audit mode for **this suite** replays draws with the serial
samplers, flushes the final cohort and checks simplifications with tskit.

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/spatial" \
    --suite spatial --stock-cache "$d/.stock-cache"
```

The runtime build must also report the density grid at each tick and
the adult mate grid before each subsequent round of reproduction.
`gpu_density_grids` and `gpu_mate_grids` count those builds. In audit
mode for `--suite nonwf` the harness sets `SLIM_GPU_VERIFY` to check the accelerated counts
and selected individuals against SLiM's own k-d tree queries.

The following focused test prints and checks individual queries in
both execution modes. It covers ties, coincident points, periodic
boundaries, changes to the radius, re-evaluation and separate snapshots
for two demes. The second command runs a larger sweep of 432 grids per
seed with uniform, rounded and coincident positions.

```sh
python3 "$g/check_spatial_queries.py" "$stock" "$gpu"
python3 "$g/check_spatial_queries.py" "$stock" "$gpu" --stress --seeds 3191 41 42 513012
```

For all three models, the runner checks that newborns and older individuals coexist.
Each tick must have a CUDA fitness batch with the exact pre-selection
count observed by stock. `ordinary_gpu_fitness` counts batches.
`partial_batches` counts batches that reused some cached phenotypes.
`min_active` and `max_active` describe the number actually recomputed.
`max_candidates` gives the largest pre-selection population. The WF
loop fields stay empty because nonWF ticks do not emit that report.
`spatial_steps`, `spatial_restores`, `spatial_simplified` and
`spatial_compactions` measure the resident nonWF path. See the spatial
[guide](../../gpu/SPATIAL.md) for timing both
single runs and batches against archived stock references.

## Bounded habitats

The [bounded loop](../../gpu/SPATIAL.md#bounded-habitats) requires
the AVX2+FMA Eidos tier. The [fixture](nonwf_bounded.slim) and its
[variants](spatial_cases.py) use a shifted rectangle, non-default object
IDs and a small map generated in Eidos.

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/bounded" \
    --suite bounded --stock-cache "$d/.stock-cache"
```

Eligible cases must execute all 14 ticks in the resident loop and
restore the population at ticks 7 and 14. The harness compares positions,
ages, parental ages, cached fitness, map values and subsequent random
draws. It checks tree tables when recording is on. The position-file
case also reads an earlier log entry at full precision. Audit mode uses
host draws. A forced retry checks that discarding a movement batch
preserves both the population and the random stream.

Three deliberate changes exercise fallback. An extra draw, mismatched
dispersal radius or reused local variable must leave the callback with
Eidos. Ordered neighbor queries must still run on the GPU.

## Replaying and expanding tests

`results.csv` contains one row per comparison or failed stock run.
`config.json` records the selection, executable hashes, CPU and GPU.
`summary.json` separates ordinary and padded comparisons and reports elapsed
seconds. For each failure the runner saves the script, arguments, diagnostic,
available process output and any tree files under `failures/`. Missing or
damaged references stop a strict replay with a `stock_error` diagnostic.
Replay a row by its `case_id` using the same suite, recording flag and mode.

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/one" \
    --fast --only resident-n1000-s7301-i15-t101 --stock-cache "$d/.stock-cache"
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/new" \
    --scenario resident --seed 95174 --cases 16 --population 1000 \
    --stock-cache "$d/.stock-cache"
```

Without a suite, `--scenario resident` cycles through the single-deme
families. Select `two`, `mixed` or `split` for two demes, `three`, `four`
or `five` for larger networks, or `nonwf`, `invalidate` or `spatial` for
overlapping generations.
Use `--steps` to change the default 140 ticks. The demographic events
require at least 99 ticks for `mixed`, 88 for `split` and 87 for the other
histories. The generator seed, index and N
determine the model independently of run order. To repeat a custom case,
set `--seed` to the `master` column and `--start` to the `case` column,
then use `--cases 1` with the original scenario and size.

Omit cache flags for a live comparison. `--save-stock DIR` requires
new entries. `--reuse-stock DIR` requires existing matching entries.
`--stock-cache DIR` permits both. Keys include the reference executable
digest, script, arguments and recording flag. Changing the GPU binary
preserves the reference. Keep the cache when switching GPU revisions.

## Build from source

Use a serial Release build of the stock revision you want to compare
against. The original reference revision was `e32a30e7`. Use the native
GPU target in the current source tree. The example targets an A100
and assumes CMake 3.18 or newer and `nvcc` on PATH.

```sh
work=$(mktemp -d)
mkdir "$work/stock-src"
git archive e32a30e7 | tar -xf - -C "$work/stock-src"
cmake -S "$work/stock-src" -B "$work/stock" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/stock" --target slim -j 12
stock="$work/stock/slim"

g=tests/gpu
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build "$work/build" --target slim_gpu -j 12
gpu="$work/build/slim_gpu"
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$work/fast" --fast --stock-cache "$work/cache"
```

Replace `--fast` with `--suite full` in the comparison command for the
complete matrix. Use `--population 100 1000` with
`--suite full` to select just those sizes. Full stock runs at 100,000
diploids can take many minutes each.

## Optional installation and tests

Install the comparison tool separately from the simulators. The
`wf-equivalence` component ships the companion modules, model files,
spatial checks and timing scripts under `share/slim/wf-equivalence`.
The `tests/gpu` subdirectory contains this guide, `requirements-wf.txt`,
and the models. The optional component leaves normal SLiM installs unchanged.

```sh
cmake -S . -B "$work/tools" -DTEST_WF_EQUIVALENCE=ON
ctest --test-dir "$work/tools" -R '^(testWFEquivalence|testSpatialLoop|testWFInstall)$' --output-on-failure
cmake --install "$work/tools" --component wf-equivalence --prefix "$work/prefix"
"$work/prefix/bin/slim-wf-compare" "$stock" "$gpu" "$work/installed-test" \
    --fast --reuse-stock "$work/cache"
```

The CTest checks run without CUDA. They verify the generated stock
inputs against the published keys, exercise comparison and archive
failures, and check the spatial batch and streaming protocols.
On Linux with CMake 3.15 or newer, `testWFInstall` installs into a
temporary directory and compares the installed plans with the source
plans from outside the checkout. The
tree-specific checks require tskit. Run `python3 "$g/test_wf_equivalence.py"`
and `python3 "$g/test_spatial_loop.py"` for the same checks directly.
When extending the model generator, keep old seeds reproducible and
add a distinct case or generator version for new behavior.

## Command-line compatibility

[check_cli.py](check_cli.py) runs the serial targets from the same release
build without the Python launcher or stage settings. You can also supply an
independent stock binary from the same SLiM release. It compares exit codes,
stdout and stderr for command help, version, invalid options, syntax checks,
files, stdin, Eidos errors, progress display, memory and timing output,
WF and spatial nonWF simulations. It ignores the compilation clock, Git
commit hash and measured resource values. With tskit installed it compares recorded tables,
both edge indexes and stable provenance. Both processes use
`MALLOC_PERTURB_=255` for this case because stock serializes unused
nonspatial coordinates.

```sh
python3 tests/gpu/check_cli.py build/gpu/slim build/gpu/slim_gpu
python3 tests/gpu/check_cli.py build/gpu/slim build/gpu/slim_gpu --device
```

The first command hides CUDA and checks CPU fallback. The second runs
plain commands with CUDA visible, then repeats representative cases with
only tracing enabled to require positive GPU generation and simplification
counts. A quiet CPU fallback cannot pass the device check.

In a regular release build with `BUILD_SLIM_GPU=ON` and
`TEST_WF_EQUIVALENCE=ON`, CTest also checks the standalone `slim-gpu`
install in a temporary prefix (`testGPUCommandLineCPU`) and runs both
built-in self-tests through the accelerated executable. Add
`TEST_SLIM_GPU=ON` to include `testGPUCommandLine` on a device.
Run `ctest --test-dir build/gpu -R testGPUCommandLine --output-on-failure`
to check just the interface.

## On-device checks

The optional GPU CTest group checks the GSL parent sampler at four
population sizes and the spatial output formatter at three precisions.
The [diploid product check](check_wf_product.cu) compares the tiled
merge with the scalar device merge bit for bit, including stacked ties,
empty runs and incomplete warps. It also checks the sampled allele tally
against known losses, fixations and polymorphisms.
The [ordered interaction check](check_spatial_order.cu) compares
k-d tree order and scalar Gaussian weights with the host. Set
`SLIM_GPU_EXHAUSTIVE=1` for the full grid of binary32 exponents.
The GPU build also checks separate-sex boundaries, first-generation
WF entry and error handling. A short excerpt of recipe 15.9 checks
that SLiM times its own mutation tally for explicit traits and that a
fixed partition still allows a GPU tally. On compatible Linux hosts
CTest runs the bounded suite with recording off in fast mode.
Configure on a machine with the CUDA toolkit and run CTest with a GPU.
The device tests share a CTest resource lock.

```sh
cmake -S . -B build/gpu -DBUILD_SLIM_GPU=ON -DTEST_SLIM_GPU=ON -DTEST_WF_EQUIVALENCE=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu --target slim slim_gpu slim_gpu_check_alias \
    slim_gpu_check_spatial_format slim_gpu_check_spatial_order slim_gpu_check_product -j 12
ctest --test-dir build/gpu -L gpu --output-on-failure
```

## Matched timing runs

`compare_gpu_timings.py` runs two or three GPU builds on the same logical
CPU. Each process starts fresh. After the timer stops, the runner checks
the exact stdout bytes, the first CUDA fitness batch, resident WF coverage
and, when enabled, all tree tables except provenance.
The CSV records build hashes, elapsed times,
CPU times and the execution order. Use the same archive for each build.

```sh
export CUDA_VISIBLE_DEVICES=0
python3 "$d/compare_gpu_timings.py" "$stock" "$work/wf-times.csv" \
    --build before "$previous" --build after "$gpu" --cpu 2 \
    --reuse-stock "$d/.stock-cache" --population 1000 100000 --repeats 3
```

Here `previous` is a second GPU executable or a directory containing
`<N>/slim_gpu` builds. For three builds, supply `--build` three times.
With two seeds and three repeats, each of the six orders occurs once
per size and recording setting. The default WF workload runs for
5,000 ticks at seeds 41 and 42. Add `--split-wf` in a separate diagnostic
run to timestamp the first GPU batch and the end of the resident loop.
The first interval includes process startup and CUDA initialization.
The last interval includes the final script, any tree output and exit.

Set `--model spatial` for the periodic 140-tick nonWF model. The runner
expects archived WF references under `runs` and spatial references under
`spatial-scaling` in the supplied cache. It uses spatial repeat 3 by
default. Use `--spatial-reference` to select another saved repeat.
To make those references, use `--save-stock` with `end_to_end.py` or
`spatial_benchmark.py` in the source tree. The installed timing script
is in `share/slim/wf-equivalence/benchmarks/gpu`. The models are in
`share/slim/wf-equivalence/tests/gpu`.
