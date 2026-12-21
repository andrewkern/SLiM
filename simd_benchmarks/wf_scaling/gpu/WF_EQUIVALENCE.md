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
d=simd_benchmarks/wf_scaling
g="$d/gpu"
python3 -m pip install -r "$g/requirements-wf.txt"
python3 "$g/fuzz_wf.py" --fast --list
```

Set `stock` to your serial reference executable. Set `gpu` to a single
N = 1,000 `slim_gpu` or a directory containing `1000/slim_gpu`. Choose
an available GPU. The first invocation saves missing stock results.
Later invocations with the same cache only rerun the GPU comparisons.

```sh
stock="$d/.stock-cache/slim"
gpu="$g/build"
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

| Option | GPU comparisons | Required builds | Coverage |
|---|---:|---|---|
| `--fast` or `--suite fast` | 12 | 1,000 | 12 distinct models, one recording setting each |
| `--suite smoke` | 16 | 1,000 | Dense crossovers and three two-deme histories, both recording settings and both GPU modes |
| `--suite standard` | 88 | 1,000 | All 16 single-deme families and two seeds per two-deme history, both settings and modes |
| `--suite demes` | 24 | 1,000 | Three, four and five demes, two seeds per history, both settings and modes |
| `--suite full` | 2,866 + 80 padded | 24 sizes | The WF matrix, including `demes`, three more histories at N = 10,000, 5,000-tick runs and short chromosomes |
| `--suite nonwf` | 24 | 1,000 | Two nonspatial models and a 2D spatial model, two seeds each, both recording settings and GPU modes |

The fast set covers strong selection, hotspots, mutation stacking,
high crossover rates, forced fixation, fitness scaling, changing maps,
resizing with selfing, remembered samples, steady migration, unequal deme
sizes and a split followed by admixture and removal. The cases span
42–140 ticks. `wf_suites.py` fixes each model, seed and recording setting.
Add `--list` to see the case IDs, families, recording settings and GPU modes
without running simulations. Use `--list-sizes` to print only the required N values.

`--fast` selects models. `--mode fast` alone keeps the selected model set
and disables internal audits. `--mode audit` adds internal checks of the
active CUDA paths. `--record on`, `--record off` and `--record both`
override the plan. For example, `--fast --mode audit --record both`
runs 24 comparisons. `--record off` and plan inspection work without tskit.

With multiple demes the resident generation loop pauses. Ordinary CUDA fitness
can process each deme of the compiled size. The split case checks both
exit and re-entry. With recording enabled the runner compares the encoded
tskit tables, including metadata and row order. It ignores provenance and
file UUIDs. The output comparison covers the population dumps, mutation
registry and counts, cached fitness and future random draws emitted by
each model. The original benchmark emits counts, fitness and RNG probes.

The full plan reports 80 references for 2–9 base chromosomes separately.
Those use stock's default mutation-run padding to avoid a known stock
crash with padding disabled. The GPU executable runs the unpadded model.
The full plan uses audit-only runs for the short tests and benchmark,
matching the original study. Standalone GSL sampler tests are separate.

## Checking cached fitness at fixation

Three cases in the full suite fix selected alleles in the last generation
before a fitness read. They expose an ordering error even when the final
genomes and future RNG draws match. A fixed allele must stop contributing
to the fitness of that generation. Use builds for N = 1 and N = 1,025
to repeat these checks with both recording settings and both GPU modes.

```sh
for case_id in resident-n1-s7301-i5-t100 resident-n1025-s7301-i4-t100 \
               resident-n1025-s7301-i13-t101; do
    python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$(mktemp -d)/fixation" \
        --suite full --only "$case_id" --stock-cache "$d/.stock-cache"
done
```

## More populations and overlapping generations

Use the same stock executable, N = 1,000 GPU build and cache as above.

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
The runner checks the size of each deme at four snapshots and the total
number of ordinary CUDA fitness batches. The migrant columns sum the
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

For all three models, the runner checks that newborns and older individuals coexist.
It records when fitness first used CUDA, when a batch was first declined,
and how often the pre-selection size equalled N. The WF loop fields stay
empty because nonWF ticks do not emit that report. These checks establish
compatibility for the tested models. They do not measure nonWF speedup.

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
or `five` for larger networks, or `nonwf` or `spatial` for overlapping generations.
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
against. The original reference revision was `e32a30e7`. Build the GPU
base separately. The example targets an A100 and assumes `nvcc` is on PATH.

```sh
work=$(mktemp -d)
mkdir "$work/stock-src"
git archive e32a30e7 | tar -xf - -C "$work/stock-src"
cmake -S "$work/stock-src" -B "$work/stock" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/stock" --target slim -j 12
stock="$work/stock/slim"

cmake -G "Unix Makefiles" -S . -B "$work/base" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-DSLIM_GPU_RUN_CACHE
cmake --build "$work/base" --target slim -j 12
gpu="$work/build"
for n in $(python3 "$g/fuzz_wf.py" --fast --list-sizes); do
    python3 "$g/build.py" "$work/base" "$gpu/$n" --population "$n" --arch sm_80
done
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$work/fast" --fast --stock-cache "$work/cache"
```

Replace `--fast` with `--suite full` in the build loop and comparison
command for the complete matrix. Use `--population 100 1000` with
`--suite full` to select just those sizes. Full stock runs at 100,000
diploids can take many minutes each.

## Optional installation and tests

Install the comparison tool separately from the simulators. The
`wf-equivalence` component ships the companion modules, model files,
this guide and the Python dependency file under
`share/slim/wf-equivalence`. It does not change normal SLiM installs.

```sh
cmake -S . -B "$work/tools" -DTEST_WF_EQUIVALENCE=ON
ctest --test-dir "$work/tools" -R '^testWFEquivalence$' --output-on-failure
cmake --install "$work/tools" --component wf-equivalence --prefix "$work/prefix"
"$work/prefix/bin/slim-wf-compare" "$stock" "$gpu" "$work/installed-test" \
    --fast --reuse-stock "$work/cache"
```

The CTest check runs without CUDA. It verifies the generated stock
inputs against the published keys and exercises comparison and archive
failures. Its tree-specific checks require tskit. Run
`python3 "$g/test_wf_equivalence.py"` for the same checks directly.
When extending the model generator, keep old seeds reproducible and
add a distinct case or generator version for new behavior.
