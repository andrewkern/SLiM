# Running SLiM on NVIDIA GPUs

`slim_gpu` runs your existing SLiM scripts with the usual command-line
options. It uses CUDA automatically where supported.

## Quickstart

On Linux, you’ll need an NVIDIA GPU, the CUDA toolkit, a compatible C++
compiler, Git and CMake 3.18 or newer. Check that `nvidia-smi` lists your
GPU and `nvcc --version` prints the CUDA compiler version.

**1. Get the GPU branch.** If you already have it, start at step 2 in
the repository root.

```sh
git clone --branch gpu https://github.com/andrewkern/slim.git
cd slim
```

**2. Build SLiM.** Copy the whole block. The first line detects the
architecture of the first GPU listed by `nvidia-smi`.

```sh
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build build/gpu --parallel 8
```

**3. Check that the GPU works.** Run the bundled example with 1,000
diploids and tracing enabled for this command only.

```sh
SLIM_GPU_TRACE_BATCHES=1 build/gpu/slim_gpu -s 41 -d N=1000 gpu/wf_example.slim
```

* A line starting with **`WF_LOOP 4999`** confirms that 4,999 generations
  ran on the GPU.
* `N=1000 mutations=295 selected=71` is the expected result for seed 41.
  If you see this result without `WF_LOOP`, [check for CPU fallback](#execution-and-diagnostics).

**4. Run your own model.** Replace `my_model.slim` with the path to your
script. Keep your usual SLiM arguments and leave tracing off.

```sh
build/gpu/slim_gpu -s 41 my_model.slim
```

[Installation](#using-the-command-name-slim) · [Model coverage](#scope) ·
[Diagnostics](#execution-and-diagnostics) · [Performance](#performance) ·
[Compare with stock](#check-a-change) · [Source map](#source-map)

## Build and run

The quickstart builds the serial CPU simulator `slim`, the accelerated
simulator `slim_gpu` and the `eidos` interpreter. Run them directly from
`build/gpu` without installing them or using Python. One build handles
different population sizes.

* To build only the accelerator, add `--target slim_gpu` to the build
  command. Keep `PARALLEL=OFF` (the default).
* If CMake cannot find `nvcc`, add `-DCMAKE_CUDA_COMPILER=/path/to/nvcc`
  when configuring.
* To target a different GPU or build on a machine without one, skip
  the `arch=...` line and give CMake the target compute capability
  without the decimal point. For example, use
  `-DCMAKE_CUDA_ARCHITECTURES=80` for an A100 (8.0). We tested GCC 11
  and CUDA 12.2 on Linux.

### More examples

The [WF example](wf_example.slim) simulates a 1 Mb autosome for 5,000
ticks. Its default population is 100,000 diploids. The following run
uses the script's `N` and `TREE_PATH` constants to change the population
size and enable tree recording.

```sh
work=$(mktemp -d)
build/gpu/slim_gpu -s 41 -d N=10000 -d "TREE_PATH='$work/wf.trees'" gpu/wf_example.slim
```

The examples below print population state, so the commands save stdout
in the directory created above. The tree example and the separate-sex WF
example emit SLiM's usual warnings about recording neutral mutations and
calling `outputFull()` early in a tick, respectively.

```sh
build/gpu/slim_gpu -s 41 -d N=1000 tests/gpu/wf_sexual.slim > "$work/wf.txt"
build/gpu/slim_gpu -s 41 -d N=10000 -d DAUGHTER_SD=0.002 -d SON_SD=0.008 \
    tests/gpu/nonwf_sexual.slim > "$work/periodic.txt"
build/gpu/slim_gpu -s 84001 -d N=8303 -d AGE=T -d RECORD=F \
    tests/gpu/nonwf_bounded.slim > "$work/bounded.txt"
```

### Using the command name `slim`

The standard install keeps both names. After a full build, the command
below puts `slim`, `slim_gpu` and `eidos` in `build/gpu/local/bin` and
installs three examples and two Python helpers in `build/gpu/local/share/slim/gpu`.

```sh
cmake --install build/gpu --prefix "$PWD/build/gpu/local"
```

For a workflow that calls `slim` by name, install the `slim-gpu`
component in a **separate prefix**. It writes `bin/slim`. The following
`PATH` change lasts for one command and leaves your stock install intact.

```sh
prefix="$PWD/build/gpu/accelerated"
cmake --install build/gpu --component slim-gpu --prefix "$prefix"
PATH="$prefix/bin:$PATH" slim -s 41 -d N=1000 gpu/wf_example.slim
```

## Scope

SLiM checks eligibility as the simulation runs. A resident loop keeps
the population and its ancestry on the GPU between eligible ticks.
When Eidos needs the current state, SLiM restores it on the CPU. A
later tick can resume acceleration. Frequent callbacks or observations
can reduce the benefit.

| Model | What CUDA can do | Example |
| --- | --- | --- |
| [Wright–Fisher](WF_LOOP.md) | Diploid fitness, parent choice, inheritance, mutation, recombination and tree simplification. Includes [separate sexes](WF_LOOP.md#separate-sexes) and [migration and growth](WF_LOOP.md#migration-and-growth). | [Separate sexes](../tests/gpu/wf_sexual.slim) |
| [Periodic 2D nonWF](SPATIAL.md#what-can-stay-on-the-device) | Nearest-neighbor mating, density regulation, selection, tree recording and [sex-specific Gaussian dispersal](SPATIAL.md#daughters-and-sons). | [Daughters and sons](../tests/gpu/nonwf_sexual.slim) |
| [Bounded 2D nonWF](SPATIAL.md#bounded-habitats) | Gaussian mate choice, Poisson offspring counts, adult movement, density-dependent survival, age constraints and habitat maps. | [Age and habitat](../tests/gpu/nonwf_bounded.slim) |

The [WF checks](WF_LOOP.md#what-remains-on-the-host) cover autosomal
models. Sex chromosomes, scripted effects and custom callbacks can
prevent entry. The spatial loops recognize specific sequences of Eidos
operations. The bounded loop requires at least 4,096 individuals at
entry and no new mutations. Its ordered Gaussian calculations require
x86-64 glibc, the Eidos AVX2+FMA tier and round-to-nearest.

Outside a resident loop, individual fitness batches and spatial queries
can still run on CUDA. The [diploid fitness batch](fitness/hook.inc)
expects one autosome, one multiplicative trait, a complete registry,
32-bit positions and no active mutation-effect callbacks. It evaluates
only individuals marked by SLiM. The filtered path expects one mutation
run per haplosome and the unfiltered path supports up to 16. The highest
mutation index must be below 2²⁰ at batch entry and each batch stages at
most two million new mutation indices. The [multi-deme WF loop](WF_LOOP.md#whole-chromosomes)
can import parental runs directly and has separate storage limits.

## Execution and diagnostics

After loading the script, `slim_gpu` checks for a visible CUDA device
and a compatible kernel image. If either is unavailable, it quietly uses
the CPU. A CUDA error after the GPU takes ownership of simulation state
stops the run. Replaying part of a tick could repeat user code or
consume random numbers twice.

Set `SLIM_GPU_TRACE_BATCHES=1` for one run as in the [quickstart](#quickstart).
If the device check fails, stderr reports `CUDA unavailable, using SLiM
CPU paths`. Check `nvidia-smi` and the architecture selected at
[build time](#build-and-run). With CUDA available, the counters on stderr
show which parts of your model ran on the GPU.

* The first number after `WF_LOOP` counts resident generations.
  `WF_RECORDS` counts resident tree simplifications.
* `SPATIAL_STEP` marks a resident spatial tick. `SPATIAL_BOUNDED` identifies
  the bounded loop. `FITNESS_BATCH` and `SPATIAL_GRID` identify individual
  operations that can run outside the loops.

Use the [diagnostic launcher](wf_loop.py) for stage timings. The
[WF](WF_LOOP.md#diagnostics) and [spatial](SPATIAL.md#reading-a-trace)
timers can overlap. Measure overall performance with tracing off.
The separate `SLIM_GPU_TIMING=ON` build disables resident loops.

```sh
python3 gpu/wf_loop.py --tree-timing build/gpu/slim_gpu -s 41 gpu/wf_example.slim
```

## Performance

[End-to-end results](../benchmarks/gpu/results/gpu_wf_current/README.md)
on one NVIDIA A100 PCIe 80 GB and one AMD EPYC 7742 CPU thread include
startup, tree output when enabled and shutdown. The reference is serial
SLiM 6.0.1. Both scaling models below start at N = 100,000.

| Model | Ticks | Trees | Serial SLiM | `slim_gpu` | Speedup |
| --- | ---: | :---: | ---: | ---: | ---: |
| WF with selection and recombination | 5,000 | Off | 485.45 s | 2.20 s | 221× |
| WF with selection and recombination | 5,000 | On | 898.98 s | 3.95 s | 227× |
| Periodic 2D nonWF | 140 | Off | 289.84 s | 0.83 s | 350× |
| Periodic 2D nonWF | 140 | On | 321.63 s | 1.10 s | 294× |

The [eight bounded habitat runs](../benchmarks/gpu/results/gpu_wf_current/summary.csv)
ranged from 59× to 228× at their respective densities and durations.
The [summary figure](../benchmarks/gpu/results/gpu_wf_current/wf_spatial_speedup.svg)
shows how speedup changes with population size. CUDA startup can dominate
short runs. For many independent spatial seeds, [reuse the CUDA context](SPATIAL.md#independent-seeds).

See [benchmarking](../benchmarks/gpu/README.md) for timing commands,
[whole chromosome 21](../benchmarks/gpu/results/gpu_migration/README.md)
for migrating populations and [separate-sex results](../benchmarks/gpu/results/gpu_sexes/README.md)
for WF parent sampling and spatial dispersal.

## Check a change

Run these checks from the repository root on Linux with `taskset` and
Python 3.11 or newer. Install the [tree comparison dependency](../tests/gpu/requirements-wf.txt)
in a Python environment. The first interface check hides the GPU to test
CPU fallback. The second requires a working device and verifies that
CUDA actually ran.

```sh
python3 -m pip install -r tests/gpu/requirements-wf.txt
python3 tests/gpu/check_cli.py build/gpu/slim build/gpu/slim_gpu
python3 tests/gpu/check_cli.py build/gpu/slim build/gpu/slim_gpu --device
tests/gpu/slim-wf-compare build/gpu/slim build/gpu/slim_gpu "$(mktemp -d)/fast" --fast
```

The [fast suite](../tests/gpu/WF_EQUIVALENCE.md#quick-start) runs 12
seeded comparisons against the serial executable from this build. Six
record trees. For an independent reference, replace `build/gpu/slim`
with [a serial stock build](../tests/gpu/WF_EQUIVALENCE.md#build-from-source)
of the same SLiM version. The harness checks simulation output, raw tree
tables and both edge indexes. File UUIDs, timestamps and run-specific
provenance can differ even when the simulation results agree.

Replace `--fast` with `--suite full` for the WF matrix,
`--suite runtime` for resizing, `--suite demes`
for three to five populations, `--suite sex` for both separate-sex loops,
or `--suite spatial` and `--suite bounded` for the two spatial suites.
See [all suites and installation](../tests/gpu/WF_EQUIVALENCE.md),
[manual recipes](../tests/gpu/RECIPES.md) and the
[stdpopsim catalog](../tests/gpu/STDPOPSIM.md).

## Source map

| Directory | What lives there |
| --- | --- |
| [common](common) | Host/device data types, buffers, run storage and deferred mutation objects |
| [fitness](fitness) | Diploid mutation merge, filtering, reference counts and fitness batches |
| [wf](wf) | Parent sampling, recombination, inheritance, registry updates and the resident generation loop |
| [spatial](spatial) | Schedule recognition, neighbor queries, reproduction, survival and spatial output |
| [trees](trees) | Tree recording, sorting, simplification and restoration of tskit tables |
| [integration](integration) | Host code for entering and leaving the GPU paths from SLiM |
| [tests/gpu](../tests/gpu) | Models, comparison harness and standalone CUDA checks |
| [benchmarks/gpu](../benchmarks/gpu) | Timing tools, profilers, measurements and figures |

[SLiMGPU.cmake](SLiMGPU.cmake) builds the `slim_cuda` static library.
[batch.cu](batch.cu) owns the runtime and includes the shared
[WF kernels](wf/kernels.cuh) and spatial loop. The bounded
[interactions](spatial/ordered/interaction.cu),
[range queries](spatial/ordered/ranges.cu) and [raster conversions](spatial/raster.cu)
compile separately. CUDA stays behind C++ declarations. CMake extracts
three numeric tables from the bundled GSL Gaussian sampler.

The CPU and GPU targets compile the same `core/*.cpp` sources directly.
Search for `SLIM_USE_CUDA` for the calls into the GPU implementation.
Small `.inc` files also run inside methods that need local variables,
templates or SLiM's private state. The GPU target alone defines
`SLIM_GPU_RUN_CACHE` for cached run handles and `SLIM_GPU_RESIDENT` for
the production loops. [Integration notes](integration/README.md) map
the call sites and explain when deferred state becomes visible to Eidos.
