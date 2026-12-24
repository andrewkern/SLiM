# SLiM with CUDA acceleration

This fork adds an experimental CUDA executable, `slim_gpu`, to
[SLiM](https://github.com/MesserLab/SLiM), the individual-based
evolutionary simulator. It runs the same Eidos scripts with the same
command-line options as serial `slim`. Eligible Wright–Fisher (WF) and
spatial nonWF simulations use an NVIDIA GPU automatically.

[Build and run](#build-and-run) · [Model coverage](gpu/README.md#scope) ·
[Benchmarks](benchmarks/gpu/results/gpu_wf_current/README.md) ·
[Compare with stock](gpu/README.md#check-a-change)

## Build and run

Use the [`gpu` branch](https://github.com/andrewkern/slim/tree/gpu) of
this fork, CMake 3.18 or newer and a CUDA toolkit with `nvcc` on your
`PATH`. Run these commands from the repository root. The example targets
an NVIDIA A100. Set `CMAKE_CUDA_ARCHITECTURES` for your GPU.

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SLIM_GPU=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/gpu --parallel 12
build/gpu/slim_gpu -s 41 gpu/wf_example.slim
```

The [example](gpu/wf_example.slim) runs 100,000 diploids with selection,
mutation and recombination. Change the population size without recompiling
by passing `-d N=10000` before the script name.

For your own model, replace `slim` with `build/gpu/slim_gpu` in your usual
command. If your workflow calls `slim` by name, you can
[install the accelerator as `slim`](gpu/README.md#using-the-command-name-slim).

The build also produces the serial CPU executable `build/gpu/slim`.
CUDA is opt-in at build time and applies to the command-line simulator.
The default build and SLiMgui remain CPU-only.

## Performance

On one A100, the 5,000-tick WF benchmark at N = 100,000 with tree
recording took **3.95 s with CUDA and 898.98 s with serial SLiM** (227×).
The same model at N = 100 ran faster on the CPU. These measurements
include startup, simulation, output and shutdown.

[![GPU speedup over serial SLiM by population size and tree recording for WF and periodic 2D nonWF models, plus eight bounded habitat comparisons](benchmarks/gpu/results/gpu_wf_current/wf_spatial_speedup.svg)](benchmarks/gpu/results/gpu_wf_current/README.md)

[Times and speedups](benchmarks/gpu/results/gpu_wf_current/summary.csv) ·
[Models, hardware and validation](benchmarks/gpu/results/gpu_wf_current/README.md) ·
[Reproduce the measurements](benchmarks/gpu/results/gpu_wf_current/README.md#reproduce)

## Will my model use the GPU?

SLiM can keep [WF generations](gpu/WF_LOOP.md) and certain
[2D spatial nonWF models](gpu/SPATIAL.md) on the GPU across ticks.
Other scripts can still accelerate individual operations such as
diploid fitness calculations and neighbor searches. Eidos runs on the
CPU. If a compatible device is unavailable, `slim_gpu` quietly runs on
the CPU.

In the [benchmark suite](benchmarks/gpu/results/gpu_wf_current/README.md#measurement-and-validation),
all 216 GPU runs matched serial SLiM's text and ordinary file output.
All 120 recorded tree sequences matched on tables, edge indexes and
stable provenance. For a new model, [check GPU use](gpu/README.md#execution-and-diagnostics)
and [compare seeded results with serial SLiM](tests/gpu/README.md).

## Upstream SLiM and SLiMgui

SLiM is developed by Benjamin C. Haller and Philipp W. Messer at the
[Messer Lab](https://messerlab.org/). The [SLiM website](https://messerlab.org/slim/)
provides the manual, official releases and SLiMgui for macOS, Linux and
Windows. For upstream development and installation instructions, see
[MesserLab/SLiM](https://github.com/MesserLab/SLiM). The experimental
CUDA executable is built from this fork.

## License

Copyright (c) 2016-2025 Benjamin C. Haller.  All rights reserved.

SLiM is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

SLiM is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with SLiM.  If not, see [http://www.gnu.org/licenses/](http://www.gnu.org/licenses/).
