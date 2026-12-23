# Experimental CUDA acceleration for SLiM

One serial `slim_gpu` executable runs [Wright–Fisher](WF_LOOP.md) and
[spatial nonWF](SPATIAL.md) models at different population sizes.
SLiM still parses the model, runs Eidos scripts and handles unsupported
operations on the CPU. The launcher enables the GPU paths for one process.

## Build and run

Start at the repository root. The example uses CMake 3.18 or newer, a
CUDA toolkit with `nvcc` on PATH, and an NVIDIA A100. Choose the CUDA
architecture for your device. We tested GCC 11 and CUDA 12.2 on Linux.

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu --target slim slim_gpu -j 12
python3 gpu/wf_loop.py build/gpu/slim_gpu -s 41 -d N=1000 gpu/wf_example.slim
python3 gpu/wf_loop.py build/gpu/slim_gpu -s 41 -d N=1000 tests/gpu/wf_sexual.slim
python3 gpu/wf_loop.py build/gpu/slim_gpu -s 41 -d N=10000 \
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

[SLiMGPU.cmake](SLiMGPU.cmake) builds [batch.cu](batch.cu) as the
`slim_cuda` static library. The kernels share buffers and inline helpers
in one CUDA translation unit. The host code sees ordinary C++ declarations
in [common/batch.h](common/batch.h). CMake copies three numeric tables
from the bundled GSL Gaussian sampler into a build-directory header.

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

The [multi-deme WF loop](WF_LOOP.md#whole-chromosomes) can import
the parental runs directly. Its dynamically sized registry and run
banks have their own limits. In particular the ordinary batch's entry
limit does not cap the number of live IDs in a resident generation.

The [WF eligibility checks](WF_LOOP.md#what-remains-on-the-host) and
[spatial eligibility checks](SPATIAL.md#what-can-stay-on-the-device)
are more restrictive. Use `--trace-batches` and `--tree-timing` before
the executable path to inspect what ran on the device. Run timing
comparisons without tracing.

The WF loop supports [separate parent pools](WF_LOOP.md#separate-sexes)
for both fitness-weighted and neutral autosomal models. [Migration and
growth](WF_LOOP.md#migration-and-growth) can stay resident with selection,
forward mutation, recombination and tree recording. See the
[migration and chromosome 21 comparisons](../benchmarks/gpu/results/gpu_migration/README.md).
The periodic nonWF loop supports [sex-specific offspring dispersal](SPATIAL.md#daughters-and-sons).
See the [paired checks and timings](../benchmarks/gpu/results/gpu_sexes/README.md).

## Check a change

Supply a serial stock executable in `$stock` and install the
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
The [paired figure](../benchmarks/gpu/results/gpu_wf_current/wf_spatial_speedup.svg)
shows the measured speedups for both models with tree recording off and on.
