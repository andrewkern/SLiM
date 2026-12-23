# GPU reproduction with separate sexes

At 100,000 diploids, the [periodic 2D model](../../../../tests/gpu/nonwf_sexual.slim)
took **1.27 s with tree recording**, down from 46.49 s on the previous GPU
build and 117.10 s on stock SLiM. The [WF loop](../../../../gpu/WF_LOOP.md#separate-sexes)
now samples mothers and fathers separately with either fitness weights or
uniform probabilities. Across 12 unscaled human stdpopsim comparisons, the
end-to-end speedup rose from **2.09× to 11.49×**.

The [follow-up measurements](../gpu_demes/README.md) cover GPU reproduction
through migration and growth. The timings below describe the earlier build.

## Population size and recording

Each cell shows the ratio of mean stock wall time to mean GPU wall time.
Both include process startup, device setup, all output and shutdown.
Values below 1× favor stock. Compare the two recording modes within a
model. WF and nonWF simulate different numbers of generations and births.

| Model | Initial diploids | Trees off | Trees on |
|---|---:|---:|---:|
| [WF with selection](wf.csv) | 1,000 | 0.23× | 0.95× |
| | 10,000 | 2.60× | 10.25× |
| | 100,000 | **43.12×** | **66.50×** |
| [WF neutral](wf.csv) | 1,000 | 0.15× | 0.85× |
| | 10,000 | 1.45× | 10.24× |
| | 100,000 | **31.60×** | **56.42×** |
| [2D nonWF with sex-specific dispersal](spatial.csv) | 1,000 | 1.32× | 1.41× |
| | 10,000 | 14.28× | 14.11× |
| | 100,000 | **117.89×** | **92.20×** |

The fixed-size WF runs use the [selection benchmark](../../selection.slim)
with a 1 Mb autosome and per-base mutation and recombination rates of
10⁻⁸. The selected model assigns 30% of mutations to a gamma distribution.
The neutral model retains both mutation types with zero effect. At the
observation after 1,000 generations, all 999 generations after the
initial weighted fitness batch were resident. The neutral model ran all
1,000 on the GPU. All scheduled simplifications used CUDA.

In the [spatial model](../../../../gpu/SPATIAL.md#daughters-and-sons),
each female crosses with her nearest male within the mating radius.
Displacement from the mother has per-axis standard deviation one eighth
of the interaction radius for daughters and one half for sons. The
population varies with density and survival. A separate trace for each
size, seed and recording mode verified 139 resident steps after setup,
zero host restorations and nine resident simplifications when recording.

The [two-seed batches](spatial_batch.csv) share one CUDA startup per
size and recording mode. At N = 100,000 the two simulations together
took 1.264 s with recording off and 1.622 s with recording on, giving
181.18× and 144.41× the throughput of two standalone stock runs. All
12 jobs matched their standalone reference outputs. This was one batch
per setting. Both rows in each batch share the same process wall time.

### What matched

* All 108 timed GPU launches across 36 reference configurations matched
  stdout and, when enabled, the ordered tree tables excluding provenance.
  The two seeds were 41 and 42. Each reference configuration used one
  stock measurement and three fresh GPU processes. The CSVs retain
  the individual times and stdout hashes. The earlier GPU run in
  `spatial.csv` used the same references.
* The [separate-sex suite](checks.csv) passed 120/120 comparisons across
  17 WF and 13 spatial models. It tests both recording settings and
  both fast and audit modes, including expected exits from the loop.
  The fast, standard, runtime, spatial, nonWF and additional-deme
  regression suites passed 288/288 more comparisons.
* An independent birth check kept all 10,001 founders and 4,986 offspring
  alive and reconstructed displacements from the recorded parent links.
  After periodic wrapping, per-axis RMS was **0.001946 for 2,531 daughters**
  and **0.007765 for 2,455 sons**, with target standard deviations 0.002
  and 0.008. All coordinates matched stock exactly.
* The [boundary checks](../../../../tests/gpu/check_sex_boundaries.py)
  matched stock's first zero-fitness error for each sex. Single-sex
  nonWF cohorts produced no births. A six-generation audit at 1,000,001
  diploids checked each neutral parent draw and the subsequent random
  streams. It used no mutations or crossovers.
* NVIDIA Compute Sanitizer reported zero errors or race hazards on
  short recorded runs of `weighted_unequal`, `uniform_no_edits`,
  `uniform_mutations`, `daughters_near`, `coincident_sons` and `dense_sex`
  with memcheck, initcheck and racecheck.

## stdpopsim

The [unscaled comparison](stdpopsim.csv) uses a 100 kb contig, 0.1 N
burn-in and seeds 41, 42 and 7301. The stock references and previous
GPU times come from the [earlier study](../gpu_catalogs/README.md#unscaled-100-kb-runs).
All 12 pairs used `MALLOC_PERTURB_=255` in both arms. All matched generated
scripts, stdout, diagnostics after separating GPU counters, raw and
processed tree tables, stable provenance and sampled variants.

| Human history | Stock workflow | GPU workflow | Workflow speedup | SLiM speedup | Resident WF steps / ticks |
|---|---:|---:|---:|---:|---:|
| Africa_1B08 | 212.01 s | 3.27 s | **64.88×** | 74.60× | 7,096 / 7,588 |
| Africa_1B08 with Gamma_K17 | 257.32 s | 5.16 s | **49.88×** | 60.46× | 7,091–7,191 / 7,588 |
| OutOfAfrica_3G09 | 148.31 s | 34.15 s | **4.34×** | 4.47× | 2,630–3,449 / 9,531 |
| AmericanAdmixture_4B18 | 129.83 s | 22.46 s | **5.78×** | 6.24× | 4,120 / 6,652 |

Times are means per seed. Across all four histories, total workflow time
fell from 2,242.41 s on stock to 195.11 s. The SLiM subprocess alone was
12.30× faster. Workflow time covers `engine.simulate()`, including script
generation, recapitation and neutral overlay. Only eligible single-deme
epochs stay resident. Migration, population changes and active scripts
can force host execution. SLiM's adaptive mutation-run tuning can
change how many ticks use a single run.

The [per-generation profile](STDPOPSIM_PROFILE.md) traces the slowdown
to CPU reproduction after population splits. These generations accounted
for 93% of the simulation time in the two multi-population histories.

The [shorter catalog](stdpopsim_scaled.csv) uses seed 41, 10 kb and the
per-case scaling factors in the CSV. Of 46 models, 37 reported separate-sex
resident generations. Both runs used CUDA for 3,909 of 3,909 simplifications.

| Allocation | Raw tables | Returned tables | Variants | Workflow speedup | Cases faster |
|---|---:|---:|---:|---:|---:|
| Default | 42/46 | 44/46 | 46/46 | 1.66× | 15/42 |
| Zero-filled control | 46/46 | 46/46 | 46/46 | 2.00× | 19/46 |

Only strict matches count toward speedups. The four default failures were
`DroMel.OutOfAfrica_2L06`, `HomSap.AmericanAdmixture_4B18`,
`HomSap.PapuansOutOfAfrica_10J19` and `HomSap.AshkSub_7G19`. Differences
were confined to unused nonspatial coordinates, as in the previous
study. The [comparison rules](../../../../tests/gpu/STDPOPSIM.md#interpreting-the-results)
retain those failures. File UUIDs, timing and provenance timestamps
can differ even on a table match.

## Reproducing the measurements

Run from the repository root with the [serial CUDA build](../../../../gpu/README.md)
and the [comparison environment](../../../../tests/gpu/WF_EQUIVALENCE.md).
Choose an available CPU and GPU. Use the [stdpopsim instructions](../../../../tests/gpu/STDPOPSIM.md)
for the catalog and unscaled histories.

```sh
stock=benchmarks/gpu/.stock-cache/slim
gpu=build/gpu/slim_gpu
out=$(mktemp -d)
cpu=85
export CUDA_VISIBLE_DEVICES=1
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/check" --suite sex --cpu "$cpu"
python3 tests/gpu/check_sex_boundaries.py "$stock" "$gpu" --stress
for n in 1000 10000 100000; do
    for mode in weighted neutral; do
        python3 benchmarks/gpu/end_to_end.py "$stock" "$gpu" "$out/wf-$n-$mode.csv" \
            --population "$n" --steps 1000 --sexual "$mode" --cpu "$cpu" \
            --seeds 41 42 --require-full-fitness --save-stock "$out/stock-wf"
    done
done
python3 benchmarks/gpu/spatial_benchmark.py "$stock" "$gpu" "$out/xy.csv" \
    --population 1000 10000 100000 --sexual --cpu "$cpu" --seeds 41 42 \
    --save-stock "$out/stock-xy"
python3 benchmarks/gpu/spatial_benchmark.py "$stock" "$gpu" "$out/trace.csv" \
    --population 1000 10000 100000 --sexual --cpu "$cpu" --seeds 41 42 \
    --reuse-stock "$out/stock-xy" --diagnostics
python3 benchmarks/gpu/spatial_benchmark.py "$stock" "$gpu" "$out/batch.csv" \
    --population 1000 10000 100000 --sexual --cpu "$cpu" --seeds 41 42 \
    --reuse-stock "$out/stock-xy" --batch
```

For the three GPU repeats, use new output CSV names and switch
`--save-stock` to `--reuse-stock`. The measured reference directories on
the development host are `build/sex/stock-wf-sex` and
`build/sex/stock-spatial-sex`. They remain outside version control.

Measurements used an AMD EPYC 7742, an NVIDIA A100 80 GB PCIe, serial
Release binaries and tskit 1.0.4. Each CPU/GPU pair used the same logical
CPU. Other jobs could run simultaneously. The archived stock and GPU
timings were collected at different times. Startup and host load matter,
particularly for subsecond simulations. The CSVs preserve all repeats.

| Executable | SHA-256 |
|---|---|
| Stock at `e32a30e7` | `a631aba1938f1c3abbdca88bf2453cfd7fbac331634ac36b397b80837456441f` |
| Previous spatial GPU build | `1d7cbe7fe51840ec62f392ac92cd05d46cd7923c3d05dd8388b4f5fd162c833a` |
| GPU build with separate sexes | `e3541ec3cb6e3bfd5a1b2478da95796d80974626a847e2eb8f8804b707e10d36` |
