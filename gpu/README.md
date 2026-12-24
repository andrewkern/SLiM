# Experimental CUDA acceleration for SLiM

Run `slim_gpu` with the same command line and Eidos script you use with
serial `slim`. The two executables share SLiM's parser, help, script API,
warnings and output formats. Eligible [Wright–Fisher](WF_LOOP.md) and
[spatial nonWF](SPATIAL.md) operations use CUDA automatically. A single
binary handles different population sizes. No launcher, Python installation
or GPU-specific script definitions are required.

## Build and run

Start at the repository root. The example uses CMake 3.18 or newer, a
CUDA toolkit with `nvcc` on PATH, and an NVIDIA A100. Choose the CUDA
architecture for your device. We tested GCC 11 and CUDA 12.2 on Linux.

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu --target slim slim_gpu -j 12
build/gpu/slim_gpu -s 41 -d N=1000 gpu/wf_example.slim
build/gpu/slim_gpu -s 41 -d N=1000 tests/gpu/wf_sexual.slim
build/gpu/slim_gpu -s 41 -d N=10000 \
    -d DAUGHTER_SD=0.002 -d SON_SD=0.008 tests/gpu/nonwf_sexual.slim
```

Use `-DCMAKE_CUDA_COMPILER=/path/to/nvcc` when the toolkit is outside
PATH. The GPU target uses the serial engine. Keep `PARALLEL=OFF`.
`BUILD_SLIM_GPU` defaults to `OFF`. A default configure needs no CUDA
toolkit and produces the ordinary CPU executables. In a combined build,
`slim` keeps its original class layouts and link dependencies.

`cmake --install build/gpu --prefix "$prefix"` installs the executables
under `bin` and the launchers and all three examples under `share/slim/gpu`.
To install just the comparison tools, see the
[optional component](../tests/gpu/WF_EQUIVALENCE.md#optional-installation-and-tests).

### Using the command name `slim`

For scripts that invoke `slim` by name, install just the accelerator
into a **separate prefix**. This component writes `bin/slim`, so choose
a directory separate from your stock installation. Here the PATH change
lasts for one command.

```sh
prefix="$PWD/build/gpu/accelerated"
cmake --install build/gpu --component slim-gpu --prefix "$prefix"
PATH="$prefix/bin:$PATH" slim -s 41 -d N=1000 tests/gpu/wf_sexual.slim
```

### Execution and diagnostics

The production build checks for a usable CUDA device and a compatible
kernel image after loading the script. If either is missing it runs on
the CPU without adding a warning. SLiM also runs unsupported operations
on the CPU. CUDA startup and data movement can outweigh the benefit on
short runs. Errors after the GPU has taken ownership of state stop the
run. Retrying a partially executed tick could repeat user code or
consume random numbers twice.

A normal run leaves stdout and stderr to SLiM. Build timestamps, execution
times, memory use and the executable path in tree provenance describe
the actual run. For development, the optional [diagnostic launcher](wf_loop.py)
enables internal counters. Its options precede the executable name.

```sh
python3 gpu/wf_loop.py --trace-batches build/gpu/slim_gpu -s 41 tests/gpu/wf_sexual.slim
```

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

## Scope

The diploid fitness path expects one autosome, one multiplicative trait,
no active mutation-effect callbacks, a complete registry and positions
that fit in 32 bits. It recalculates only the individuals SLiM marks
for evaluation. The filtered path expects one mutation run per haplosome.
The original unfiltered path supports up to 16. The highest mutation
index must be below 2²⁰ at entry. A fitness batch stages at most two
million new mutation indices. Unsupported batches use SLiM's CPU code.
For explicitly defined traits, mutation-run experiments time SLiM's
own tally. Changing the run boundaries can affect floating-point sums.

The [multi-deme WF loop](WF_LOOP.md#whole-chromosomes) can import
the parental runs directly. Its dynamically sized registry and run
banks have their own limits. In particular the ordinary batch's entry
limit does not cap the number of live IDs in a resident generation.

The [WF eligibility checks](WF_LOOP.md#what-remains-on-the-host) and
[spatial eligibility checks](SPATIAL.md#what-can-stay-on-the-device)
are more restrictive. The diagnostic launcher also accepts `--tree-timing`
for individual stages. Run timing comparisons without tracing.

The WF loop supports [separate parent pools](WF_LOOP.md#separate-sexes)
for both fitness-weighted and neutral autosomal models. [Migration and
growth](WF_LOOP.md#migration-and-growth) can stay resident with selection,
forward mutation, recombination and tree recording. See the
[migration and chromosome 21 comparisons](../benchmarks/gpu/results/gpu_migration/README.md).
The periodic nonWF loop supports [sex-specific offspring dispersal](SPATIAL.md#daughters-and-sons).
The [bounded loop](SPATIAL.md#bounded-habitats) supports Gaussian mate
choice, density-dependent survival, dispersal and selected habitat maps.
See the [sex-specific](../benchmarks/gpu/results/gpu_sexes/README.md)
and [bounded spatial](../benchmarks/gpu/results/spatial_standard/README.md) comparisons.

## Check a change

First check the [command line](../tests/gpu/WF_EQUIVALENCE.md#command-line-compatibility)
against the CPU target from the same build. For model comparisons,
supply a serial stock executable in `$stock` and install the
[Python dependencies](../tests/gpu/requirements-wf.txt) for tree checks.

```sh
tests/gpu/slim-wf-compare "$stock" build/gpu/slim_gpu "$(mktemp -d)/fast" --fast
```

The [comparison harness](../tests/gpu/WF_EQUIVALENCE.md) runs 12 quick
cases. Use `--suite full` for the larger WF matrix, `--suite runtime`
for resizing and `--suite spatial` for spatial generations and handoffs.
Use `--suite sex` to check both separate-sex loops, including realized
displacements, tree tables and the CUDA paths taken.
The [manual recipe suites](../tests/gpu/RECIPES.md) compare stock and GPU
output files and elapsed time for 16 short examples, 123 standalone
simulations or the full catalog.
The [stdpopsim suites](../tests/gpu/STDPOPSIM.md) compare generated Eidos,
raw SLiM output and postprocessed trees for 14 species.
See [benchmarking](../benchmarks/gpu/README.md) for timing and profiling.
The [summary figure](../benchmarks/gpu/results/gpu_wf_current/wf_spatial_speedup.svg)
compares WF and periodic nonWF scaling with tree recording off and on.
Its third panel shows times and speedups for eight bounded spatial cases.
