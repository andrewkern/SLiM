# Spatial nonWF at N = 10,000

**Reproduction took 62–64% of elapsed time.** The GPU already computes
neighbors in batches. The [2D periodic model](../../../../tests/gpu/nonwf_spatial.slim)
still runs the six statements of `reproduction()` once for each adult.
There were 1.421 million calls in 140 ticks. Nearly every adult produced
an offspring. The run evaluated density for 2.851 million candidates,
including newborns.

The uninstrumented GPU binary at `c2aba855` averaged **3.944 s** without
tree recording and **4.721 s** with it. Each mean covers six fresh processes
with seeds 41 and 42. The ranges were 3.774–4.065 s and 4.649–4.812 s.
These timings include initialization, four snapshots, final output and exit.

## Where time went

Each column uses six separate runs with stage timers. Shares divide
mean stage time by mean elapsed time in those runs. The first density grid
is separated from early events so that the rows are disjoint.
See [all stages and ranges](summary.csv) and [per-run times](stages.csv).

| Stage | Trees off, ms | Share | Trees on, ms | Share |
|---|---:|---:|---:|---:|
| Generate offspring | 2,557 | 63.6% | 2,906 | 62.2% |
| Late events and output | 529 | 13.2% | 560 | 12.0% |
| First grid including CUDA startup | 262 | 6.5% | 265 | 5.7% |
| Tick advance and periodic tree maintenance | <1 | <0.1% | 244 | 5.2% |
| Fitness | 201 | 5.0% | 204 | 4.4% |
| Remaining early events including density regulation | 133 | 3.3% | 137 | 2.9% |
| Survival | 99 | 2.4% | 106 | 2.3% |
| Merge, registry, first events and remaining process time | 241 | 6.0% | 254 | 5.4% |
| **Total** | **4,022** | | **4,675** | |

The four `inspectSurvivors()` ticks (24, 50, 86, 140) account for over
99.9% of late-event time. They include formatting coordinates and fitness,
`outputFull()` and, when enabled, the final tree output. Production scripts
that omit these diagnostics will have a different distribution.

Recording added 653 ms in the stage runs. Generating offspring accounted
for 348 ms of this difference and periodic maintenance for another 244 ms.
Across eight scheduled simplifications and the one at final output,
`SimplifyAllTreeSequences` took 259 ms. This includes 205 ms in
`_SimplifyTreeSequence`, including 28 ms sorting edges. These nested
measurements overlap with maintenance and late events.

## Inside reproduction

The [callback samples](callbacks.csv) cover 266,358 calls **per recording
setting**. These are shares of sampled callback time and approximate
nanoseconds per callback, averaged over six runs. Each row includes the
Eidos work needed to execute those statements.

| Callback work | Trees off | ns | Trees on | ns |
|---|---:|---:|---:|---:|
| Read position, draw displacement, add vectors | 22.4% | 387 | 20.0% | 403 |
| Check bounds and count wraps | 7.1% | 123 | 6.7% | 134 |
| Wrap and set offspring position | 12.4% | 214 | 10.7% | 217 |
| Assign offspring from `addCrossed()` | 25.2% | 435 | 32.7% | 659 |
| Request nearest mate | 14.4% | 249 | 13.1% | 263 |
| Check for an empty result | 5.8% | 100 | 5.2% | 104 |
| Enter and leave callback | 12.7% | 220 | 11.7% | 236 |

Dispersal and position handling together cost **41.9% / 37.4%** of
callback time. The largest single statement is `addCrossed()`, which
cost about 224 ns more per call with recording. Mate lookup and its
guard together cost 20.2% / 18.2%. Group totals use unrounded values.

[CPU profiles](cpu.csv) of the normal binary corroborate this.
`Species::nonWF_GenerateOffspring` appeared in 75.4% / 71.9% of sampled
user cycles. Within that function, Eidos symbols accounted for
**53.7% / 49.9%** of cycles at the leaf of the stack. The self time
of `EidosInterpreter::Evaluate_Call` alone was 12.0% / 10.2%.
The native `ExecuteMethod_addCrossed` implementation and its callees
took 17.4% / 23.6% of reproduction cycles, including 5.5% / 8.1%
in `HaplosomeCrossed` and its callees. The percentages for native
functions and callback statements measure overlapping work.

The 278 warm grid requests together took **61 / 62 ms** of wall
time, including transfers and synchronization. Adult queries used
19 / 20 ms and density queries used 41 / 42 ms. These times are
already in reproduction and early events. [CUPTI](cuda.csv) measured
24.1 ms of device execution across all 279 spatial index builds and
neighbor searches per run. The 140 fitness kernel launches totaled
0.79 / 0.82 ms. Device durations exclude CPU setup and can overlap
other work.

**Next experiment.** Reduce the number of interpreted calls per parent.
Use the existing batched mate results and test a specialized path for
the crossing and dispersal statements. Keep parent order, skipped
births, interleaved random draws and wrapping counts identical. Compare
snapshots, final RNG probes and tree tables before measuring speed.
Even removing the entire warm grid cost would save about 1.5% here.

## How the measurements were made

- The [binaries](builds.csv) used a serial Release build on an AMD
  EPYC 7742 with CPU 220 and GPU 2 (A100 PCIe 80 GB, CUDA 12.2).
  The runtime binary matches the [previous timing series](../gpu_runtime_tuning/README.md).
  The [run log](runs.csv) contains all 92 processes. `record=1` enables trees.
- The main `matched` series used each permutation of normal, stage-timed
  and callback-sampled binaries once per recording setting. The CPU's
  sibling was busy about 5% of the time in normal runs. Earlier
  `plain` runs averaged 7.28 / 8.51 s with the sibling nearly fully
  occupied. The separate `stages` runs still attributed 66.2% / 64.3%
  to reproduction. These earlier series are excluded from the table.
- Every run matched the cached stock stdout byte for byte for its seed
  and recording setting. All 46 recorded runs matched stock tree
  tables including row order and metadata, ignoring provenance. The
  stock cache key includes the script, binary hash, command arguments
  and repeat count. Checks used [fuzz_wf.py](../../../../tests/gpu/fuzz_wf.py).
- The primary CPU and CUDA series are `stacks2` and `cuda2`, four runs
  per setting each. The earlier `stack` and `cuda` runs are retained
  separately. CPU data use `perf record -e cycles:u -F 499 --no-buildid
  --call-graph dwarf,8192` on the normal binary and `perf script --no-inline
  -F period,ip,sym,dso`, weighted by sample period. Inclusive percentages
  count each symbol at most once per stack. The primary series captured
  7,557 / 8,740 samples. GPU data use the
  [CUDA activity collector](../../../../gpu/WF_LOOP.md#device-activity).

### Repeat the stage and callback probes

These one-off probes used the pre-reorganization source layout. To
reproduce them, use a checkout of `8133b588` and follow that revision's
`simd_benchmarks/wf_scaling/gpu/WF_LOOP.md` through the build step.
Keep `work` set. The [historical probe builder](probe_nonwf.py) depends
on files generated by the old build. Its timing boundaries assume one
active species and the six statements of this model. Run these commands
from that checkout. For profiling the current build, see the
[benchmark guide](../../README.md#profiling).

```sh
g="$PWD/simd_benchmarks/wf_scaling/gpu"
p="$g/../results/gpu_spatial_10k"
python3 "$p/probe_nonwf.py" "$work/base" "$g" "$work/wf" "$work/probe"
python3 "$p/probe_nonwf.py" "$work/base" "$g" "$work/wf" "$work/sample" --statements
export CUDA_VISIBLE_DEVICES=2
mkdir "$work/run"
cd "$work/run"
taskset -c 220 python3 "$g/wf_loop.py" --tree-timing --trace-batches \
    "$work/probe/slim_gpu" -s 41 -d N=10000 -d RECORD=T -d FINAL_TICK=140 \
    < "$g/nonwf_spatial.slim" > stdout 2> stages.log
```

Use a fresh run directory for each trial. Substitute `sample/slim_gpu`
for statement timings or `wf/slim_gpu` without the two tracing flags for
the normal run. Repeat with `RECORD=F` and seed 42. The reported wall
times use the launcher environment directly via `wf_loop.environment()`
and time the child process from launch through exit.

Each `NONWF_NS` line gives the tick followed by ten intervals in
nanoseconds, in order from `first_s` through `tick_end_s` in
[stages.csv](stages.csv). Subtract the first `GRID_NS` duration from
early events and report it separately. The residual beyond those ten
intervals is `outside_s`. Each `GRID_NS` records the query kind, size
and elapsed nanoseconds from answer allocation through the blocking copy.

The [callback sampler](sample_callback.h) selects about one in 32
invocations using a deterministic counter independent of SLiM's RNG.
It skips the first invocation per tick, which populates the mate cache.
`CALLBACK_NS` gives the interval index, hit count and total nanoseconds.
Intervals 0 and 7 cover entry and exit, with the six statements in script
order between them. Subtract hits times the mean cost of an empty timing
interval from each total before normalizing. The `CALLBACK_CLOCK` line
reports the calibration count and elapsed nanoseconds, about 32 ns per
interval over 32,768 intervals. Raw percentages are included for comparison.
