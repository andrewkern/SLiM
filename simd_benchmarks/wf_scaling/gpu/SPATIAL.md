# GPU generations in a periodic 2D habitat

Use the same serial `slim_gpu` build for WF simulations and the
[spatial nonWF example](nonwf_spatial.slim). Its population size is set
at run time. Newborns compete with older individuals and the number of
survivors varies from tick to tick. The GPU path is opt-in.

## Run the example

From the source root, build a serial Release executable as described
in `WF_LOOP.md` with `-DSLIM_GPU_RUN_CACHE`. Use the regular CUDA build
for these tests. The separate `build.py --profile` build instruments the
host stages and omits the resident spatial loop. Choose an available GPU
and a CPU in your affinity mask. Give each recorded run its own directory
because the model writes `final.trees` in its working directory.

```sh
d=$PWD/simd_benchmarks/wf_scaling
g=$d/gpu
gpu=$g/build/runtime/slim_gpu
stock=$d/.stock-cache/slim
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES=0
mkdir "$work/single"
(cd "$work/single" && python3 "$g/wf_loop.py" --trace-batches "$gpu" \
    -s 41 -d N=10000 -d RECORD=T -d FINAL_TICK=140 "$g/nonwf_spatial.slim" \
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

For many independent seeds, run one process per model and parameter set.

```sh
python3 "$g/spatial_replicates.py" "$gpu" "$g/nonwf_spatial.slim" "$work/jobs" \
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
    "$gpu" "$g/nonwf_spatial.slim" "$work/stream" --stdin-seeds \
    -d N=10000 -d RECORD=T -d FINAL_TICK=140 --cpu 20
```

In Python, `spatial_replicates.stream(binary, model_bytes, output_dir,
seed_iterator, defines)` yields `(path, seconds)` before requesting the next
seed. Wrap it in `contextlib.closing` when you might stop early. The wrapper
uses a private pipe for requests. No other process needs to stay running.

## What can stay on the device

The runner recognizes operations in the parsed Eidos expressions. It does
not require a particular filename, local variable names, seed or N.
The supported structure is intentionally narrow.

* One hermaphroditic deme in periodic XY space, a single diploid autosome
  with one mutation run, a direct multiplicative fitness trait and no
  custom selection, interaction or survival callbacks. Disable mutation
  run experiments. Use a fixed unit-strength interaction without constraints
  and a positive radius smaller than half either extent.
* A single `first()` evaluates the interaction on adults. Each adult
  looks up one nearest neighbor, skips an empty result, crosses with
  that mate and displaces the offspring with `rnorm(2, 0.0, sigma)` and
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
inheritance, fitness and survivor selection stay on the GPU.

Survivors keep their relative order, ages, mutations and pedigree links.
Fixed mutations honor each type's conversion policy. The recorder retains
sampled ancestors across simplifications and exports live individuals,
node IDs and edge indexes. SLiM and tskit finish the output. An unsupported
event can restore the cohort, resume ordinary Eidos execution and return
to CUDA on a later tick. The query grid and fitness batches can also run
independently during host ticks. Available GPU memory, the number of
mutations, retained ancestry and the peak candidate count limit scale.

## Verify and time

Install the comparison dependencies from `requirements-wf.txt`. In the
optional CMake package set `g` to the installed `share/slim/wf-equivalence/gpu`
directory and supply local executables and a writable cache.

```sh
python3 "$g/fuzz_wf.py" "$stock" "$gpu" "$work/check" --suite spatial \
    --stock-cache "$d/.stock-cache"
python3 "$g/check_spatial_queries.py" "$stock" "$gpu" --stress
python3 "$g/spatial_benchmark.py" "$stock" "$gpu" "$work/single.csv" \
    --cpu 20 --population 100 1000 10000 100000 --seeds 41 42 \
    --save-stock "$work/stock"
python3 "$g/spatial_benchmark.py" "$stock" "$gpu" "$work/coverage.csv" \
    --cpu 20 --population 100 1000 10000 100000 --seeds 41 42 \
    --reuse-stock "$work/stock" --diagnostics
python3 "$g/spatial_benchmark.py" "$stock" "$gpu" "$work/batch.csv" \
    --cpu 20 --population 10000 --seeds $(seq 41 104) --batch \
    --save-stock "$work/batch-stock"
python3 "$g/spatial_summary.py" "$work/single.csv" "$work/batch.csv"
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
after building `slim_gpu`. Use the same GPU architecture and directory
containing the generated `spatial_ziggurat.h`.

```sh
src=$PWD/simd_benchmarks/wf_scaling/gpu
nvcc -O3 -arch=sm_80 -std=c++14 -I "$src/build/runtime" \
    "$src/check_spatial_format.cu" -o "$work/check-spatial-format"
"$work/check-spatial-format"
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
