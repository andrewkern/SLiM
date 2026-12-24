# Testing SLiM with the manual recipes

[recipes-fast](recipe_suite.py) is the regression set. It runs 16 short SLiM
examples that produce population samples, logs, sequences, or trees at seed
41. The set covers changes in population size, migration, multiple
chromosomes, restarts, quantitative traits, mortality, pedigree logs,
nonWF reproduction, spatial boundaries, tree recording and multispecies
models. It needs no external recipe data, R or GUI.

`recipes-standard` expands this set to 123 independent SLiM examples
with observable output. It skips scripts that need other files, plotting
or external programs, the longest examples and known unstable cases.
Both sets use the original population sizes and durations. Use
`recipes` to inspect every file, including the diagnostic cases below.

Run from the repository root with a serial reference in `$stock`. Both
executables must be built from compatible SLiM versions. Use Python 3.12
on Linux with `taskset` and a CUDA device. The optional CMake
[wf-equivalence component](WF_EQUIVALENCE.md#optional-installation-and-tests)
also installs the scripts and the corresponding recipe directory.

```sh
python3 -m venv build/recipes-env
. build/recipes-env/bin/activate
python -m pip install -r tests/gpu/requirements-recipes.txt
compare=tests/gpu/slim-wf-compare
gpu=build/gpu/slim_gpu
out=$(mktemp -d)
"$compare" "$stock" "$gpu" "$out/quick" --suite recipes-fast
"$compare" "$stock" "$gpu" "$out/standard" --suite recipes-standard
```

To inspect the full catalog without a device or third-party packages,
use `"$compare" --suite recipes --list`. Supply `--only` with a comma-separated
list of IDs to select specific entries. A Roman numeral distinguishes
variants of a section. Dependencies are included in execution order.

```sh
"$compare" --suite recipes --only 14.3-II,18.8-III --list
"$compare" "$stock" "$gpu" "$out/trees" --suite recipes --only 18.3-II,18.5-I
"$compare" "$stock" "$gpu" "$out/recheck" --suite recipes-fast --reuse-stock "$out/quick"
```

Cached outputs include the VCF file date. For comparisons across days,
rerun VCF-producing examples with a fresh reference to keep the headers
in the byte comparison.

```sh
"$compare" "$stock" "$gpu" "$out/vcf" --suite recipes-standard --only 8.3.7,19.4
```

## Complete catalog

The [source folder](../../QtSLiM/recipes) has 212 SLiM models, ten Python
companions and one README. The plan accounts for all 223 files. The README
has no execution or timing. The Python examples include two which invoke
`slim` on PATH, two which make input trees, and six analyses. The runner
puts the corresponding binary first on PATH for each nested process.
Each consumer reads the outputs of its own side. A failed producer blocks
its dependents. The full suite includes long simulations. Allow hours,
keep the output directory on a filesystem with free space, and consider
selecting individual cases during development.

Six input files are missing from the source checkout. The following
optional download reads the [recipe archive](https://benhaller.com/slim/SLiM_Recipes.zip)
and the [19.12 inputs](https://benhaller.com/slim/recipe_19_12_files.zip).
It checks the SHA-256 of each input before writing. Pass `--archives DIR`
instead to read already downloaded ZIPs. Use the checked-in models for
all comparisons. Recipe 14.7 also requires a working Rscript with PNG
support. Use the recipe requirements in place of requirements-wf.txt.
The Python examples need SLiM 6 metadata support in tskit and pyslim.

```sh
python tests/gpu/recipe_inputs.py build/recipe-data
"$compare" "$stock" "$gpu" "$out/all" --suite recipes --recipe-data build/recipe-data
```

For a separate census, run the following after a comparison. It replays
the stock SLiM scripts through the end of tick one and reports the total
number of individuals across demes and species. This count can differ
from the peak population or the size of any one GPU batch.

```sh
python benchmarks/gpu/recipe_census.py "$stock" "$out/all" > "$out/all/census.csv"
```

Both processes run from private directories. The harness localizes Eidos
scratch paths for checkpoints, temporary CSVs and a PNG. It resolves Rscript
from PATH when the two hard-coded locations in 14.7 are absent. Recipe 14.5
requires an externally supplied mutation rate, so the driver passes
`-d mu=1e-7`. Neither population sizes nor run lengths change by default.
The default seed is 41. Use `--seed` to change it. Some recipes set their
own seed, including the two Python drivers which explicitly pass zero.
The [Python wrapper](recipe_python.py) seeds Python and the two unseeded
msprime ancestry calls. It captures plot displays as PNGs under Agg.
The original files stay untouched.

### Additional checks

These runs are separate so that a model requiring a change can never
silently replace an original in the comparison.

```sh
"$compare" "$stock" "$gpu" "$out/gui" --suite recipes --recipe-headless \
    --only 10.7,13.5,13.6,13.7,13.15,14.14,15.15
"$compare" "$stock" "$gpu" "$out/retry" --suite recipes --only 15.6 --seed 42
"$compare" "$stock" "$gpu" "$out/roots" --suite recipes --only 18.2 --recipe-extended
"$compare" "$stock" "$gpu" "$out/state" --suite recipes --only 4.1,6.1-I,17.14 --recipe-state
"$compare" "$stock" "$gpu" "$out/traits" --suite recipes --recipe-headless \
    --only 13.10,15.8,15.15,20.6 --recipe-fixed-runs
```

* Seven examples call SLiMgui unconditionally. The headless variant returns
  before drawing in those callbacks. A command-line run cannot test GUI rendering.
* At seed 41, 15.6 stops on extinction. A second seed checks a completed run.
* In models using `initializeTrait()`, `--recipe-fixed-runs` adds
  `doMutationRunExperiments=F` to the SLiM initialization options.
  The default tuning depends on elapsed time and can change the order
  of floating-point sums even between stock runs with identical seeds.
  Use this separate control to diagnose differences. The original
  comparison still requires exact output with the original settings.
* 18.2 asserts one root in every interval. The original 5,000-tick 18.1
  does not guarantee this. The extended variant gives 18.1 20,000 ticks
  and leaves the assertion and Python analysis unchanged.
* A quiet simulation can match just the startup banner. For those cases,
  `--recipe-state` adds an observer at the last scheduled tick to serialize
  every species, including substitutions, and print the next eight random
  draws. It also saves the tree sequence for 18.11. For 9.4, 14.14 and
  15.8 the observer also handles a stop before the scheduled end, such
  as extinction. An early exit that misses the observer fails the check.
  The two end ticks, `draws_exact` and `snapshots_exact` distinguish a
  different printed statistic from a change in the serialized population
  or the next random draws. State probes have no speedup.

The summary lists all matching SLiM scripts with only a banner or no
output. To probe those cases as a separate batch, use the original
run's seed and settings. This example uses the defaults.

```sh
quiet=$(python -c 'import json, sys; print(",".join(json.load(sys.stdin)["quiet_cases"]))' < "$out/all/summary.json")
if test -n "$quiet"; then
    "$compare" "$stock" "$gpu" "$out/quiet" --suite recipes --only "$quiet" \
        --recipe-state --recipe-data build/recipe-data
fi
```

## Results

Each run creates a new output directory with a plan in `config.json`,
a row per file in `results.csv`, a `summary.json`, and both sets of raw
artifacts under `runs/ID/{stock,gpu}`. Inputs, scripts, executables and
outputs are fingerprinted. The harness can reuse a prior successful stock
run with matching inputs from `--reuse-stock PREVIOUS_OUT`. Reuse checks
hashes and preserves the earlier elapsed time. For fresh performance
measurements run both sides on the same machine without cache reuse.

* `byte_match` requires successful exits, identical stdout and identical
  generated files. `stderr_exact` reports literal stderr equality separately.
  For the diagnostic check, remove only recognized GPU counter lines and
  ignore memory usage numbers for the two nested drivers using `-m`.
  All other warnings and errors are compared. The raw streams remain on disk.
* `tables_match` means one or more tree files differed at the byte level.
  tskit must match every data table, metadata and reference sequence.
  Provenance timestamps, resource usage and executable paths can differ.
  The remaining provenance records are compared. Plain-text checkpoints
  with a .trees extension still require identical bytes.
* `same_error`, `mismatch`, `error`, `blocked` and `incomplete` receive
  no speedup. Any of them makes the command exit nonzero after the remaining
  independent cases. Do not count two instances of the same error as a pass.

The ratio is stock wall time divided by candidate wall time, including
startup, CUDA initialization and output. The driver alternates launch order
and pins both executables to the same CPU. `--timeout` is in seconds per
process. The default is four hours, or twelve hours for plans containing
18.4-I or 18.4-II. Pure Python steps have no GPU speedup.
Only successful direct SLiM pairs enter the timing summary.
`gpu_simplifications` and `simplifications` give the last reported counts
of accelerated and total tree simplifications. `markers` lists observed
GPU diagnostics. The presence of a counter alone cannot establish which
operations used the GPU. The suite measures the production GPU-enabled
executable, including its ordinary CPU fallback paths.
