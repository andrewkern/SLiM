# N = 100,000 WF timings

Fresh 5,000-tick [selection and recombination](../../end_to_end.py)
runs with the 100,000-diploid CUDA build. Stock and GPU processes ran on
separate cores with overlapping execution on a shared host. All timings
were freshly measured and archived before comparing outputs. The
[CSV](n100000.csv) lists CPU cores and A100 PCIe device numbers.
Speedups divide mean stock wall time by mean GPU wall time.

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100,000 | Off | 485.453 | 58.528 | 8.29× | 8.77×, 7.84× |
| 100,000 | On | 898.975 | 634.637 | 1.42× | 1.50×, 1.34× |

The [initial recorded seed 41 run](contended.csv) received about 25% CPU
on core 30 before moving to 56. Its 1,206.74 seconds are excluded. Both
reported recorded GPU runs used core 54 and device 1.

All stdout comparisons and final tree table comparisons excluding provenance
passed. The [210-tick audit](audit.csv) also checked 12 GPU simplifications
against tskit. Both recorded runs used CUDA for all 243 simplifications,
but periodic GPU fitness and parent batch markers ended at 1,400 and 1,300.
Without recording the GPU
fitness counter reached 5,000 for both seeds.

## Why batching stopped

The [old capacity traces](fallback.log) reproduce the first missed tick.
The periodic batch counters round down to the previous multiple of 100.

| Seed | First declined fitness tick | Highest allocated mutation index | Registry size at tally |
|---:|---:|---:|---:|
| 41 | 1,500 | 65,617 | 27,687 |
| 42 | 1,352 | 65,538 | 27,253 |

Tree recording can retain lost mutations until simplification sweeps the
references in [species.cpp](../../../../core/species.cpp). For seed 41 at
tick 1,500 the unrecorded registry also contained 27,687 mutations, but
the highest index was 27,686. [MutationBlock](../../../../core/mutation_block.h)
tracks the largest index ever allocated. Reusing or releasing indices leaves
that value unchanged.

Both [tally](../../../../gpu/fitness/tally.inc) and [fitness](../../../../gpu/fitness/hook.inc) guarded
their arrays at 65,536 entries. Once that threshold was reached, tally
restored the host representation and fitness stopped preparing the next
generation's parent map. Tree simplification has independent eligibility.

The new shared capacity is the larger of 65,536 and twice the build's
diploid count. At N = 100,000 this provides 200,000 slots. The CPU fallback
still protects both arrays if a longer run or higher mutation rate exceeds
that capacity. The extra striped tally counters are needed only for tables
with at most 8,192 entries.

To check the full run from the repository root with the local stock archive,
set GPU_BINARY to the rebuilt N = 100,000 executable and run

```sh
d=benchmarks/gpu
a=$d/.stock-cache
python3 "$d/end_to_end.py" "$a/slim" "$GPU_BINARY" /tmp/check-100k.csv \
  --population 100000 --cpu 54 --simplify --reuse-stock "$a/runs" \
  --trace-fallback --require-full-fitness
```

## Measurements with resized tables

[Raw results](resized.csv) reuse the original stock archive. GPU runs used
A100 device 0 on core 57 without recording and devices 1 and 2 on cores 54
and 56 with recording for seeds 41 and 42 respectively. The recorded runs
overlapped. Shared-host load differed between experiments. The unrecorded
control also sped up, so timing changes cannot all be attributed to the fix.

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100,000 | Off | 485.453 | 42.046 | 11.55× | 11.80×, 11.29× |
| 100,000 | On | 898.975 | 195.962 | 4.59× | 4.55×, 4.62× |

The [new traces](resized.log) show peak allocated indices of 77,312 and
77,413 with recording. Both trace files prefix each line with seed and
recording flag. All four simulations completed 5,000 GPU fitness batches,
matched stock stdout and, when recording, matched final tree tables
excluding provenance. Each recorded run accelerated 243 of 243 simplifications.
The [separate audit](auditfix.csv) checked 12 simplifications against tskit.
