# WF profile after CUDA parent draws

Commit ae0729b6, 100,000 diploids, 5,000 ticks, seed 41. The
[window benchmark](../gpu_parent_draws/README.md) ran with and without
tree recording on a shared A100 host. Both profilers used separate processes,
with some runs concurrent. Each run matched archived stock stdout and
recorded tree tables excluding provenance, completed all fitness batches
and used CUDA for all 243 simplifications when recording.

## Where to look next

* [Weighted parent table](../../../../gpu/fitness/packed.inc) took most of the CPU time
  inside UpdateWFFitnessBuffers. Its serial donor loop alone took about
  4.85 CPU seconds with recording and 4.82 without. It updates a donor
  weight, then uses that result to select the next donor. Changing pairing
  order can change selected parents even with identical random uniforms.
  Test any candidate with SLIM_GPU_CHECK_PACKED against GSL.
* The two population tally functions took about 4.41 CPU seconds with
  recording and 4.44 without. The first zeros run use counts and increments
  them through the flat pointer array. The second walks the pool and packs
  runs for the [device tally](../../../../gpu/fitness/tally.inc). Investigate retaining
  run counts on device alongside the existing inheritance map.
* Recorded runs also pay for node compaction. The CPU spent about 2.52 s
  inside tsk_node_table_keep_rows alone. The largest GPU kernel was
  [wfAdvance](../../../../gpu/trees/wf_simplify.cuh) at 2.21 s across 14,208 launches.
  The fitness kernel used 0.25 s. The largest repeated upload was the
  3,000,008-byte parent buffer, about 15 GB across 4,999 generations.

## Measurement notes

[Process times](perf_runs.csv) include Linux perf recording on CPU 54,
GPU 1. The [wall timers](timers.csv) nest draws and mutation states inside
parents. The window write triggered before simplification runs outside its
timer. Tables, ancestry and resident sort are nested inside simplify.

[CPU self samples](cpu.csv) use cpu-clock:u at 499 Hz with 4096-byte DWARF
stack capture, perf report --no-children and a 0.25% cutoff. Unresolved
hex symbols are omitted. CPU seconds use the reported share of sampled
user CPU time (41.21 s on and 27.13 s off). [Parent table estimates](alias.csv)
use instruction shares from perf annotate in UpdateWFFitnessBuffers.
Sampling skid and rounding limit precision. The donor loop spans offsets
0x440 through 0x4b7 in this binary.

[Nsight Systems 2025.1](trace_runs.csv) ran separately on CPU 56 and GPU 2
with CUDA tracing, CPU sampling and context switches disabled. Launch,
tracing and SQLite export inflate process times. Use the [unprofiled
comparison](../gpu_parent_draws/after.csv) for speedups. [Duration sums](cuda.csv)
use CUDA activity timestamps. Runtime calls can include GPU work and waits.
Kernel, transfer, runtime and CPU times overlap and cannot be added.
[Frequent transfers](copies.csv) group by direction and byte count, ranked
by summed duration. Directions 1, 2 and 8 mean host to device, device to
host and device to device. [Blocking API calls](blocking.csv) match cudaMemcpy
to device activity by correlation ID. Time before a copy includes submission
and earlier queued work. It cannot all be attributed to idle waiting.
