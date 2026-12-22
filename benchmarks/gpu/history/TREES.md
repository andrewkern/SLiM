# GPU inheritance and tree simplification for serial WF

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


This opt-in path extends the [fast GPU benchmark](FAST.md) to the
single-autosome, fixed-size WF model. Automatic simplification retains
SLiM's default schedule. The production CMake targets are unchanged.

## End-to-end results with tree recording

| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |
|---:|---|---:|---:|---:|---|
| 100 | On | 0.514 | 1.661 | 0.31× | 0.30×, 0.32× |
| 1,000 | On | 4.488 | 3.156 | 1.42× | 1.48×, 1.35× |
| 10,000 | On | 74.911 | 21.703 | 3.45× | 3.43×, 3.48× |

Times include initialization, 5,000 ticks from a new population and the
final tree file. The [runner](../end_to_end.py) uses seeds 41 and 42 with
opposite build orders on the same CPU core per pair. Ratios divide mean
stock wall time by mean GPU wall time. These are small samples on a shared
host. Stock timings varied substantially between experiments. Compare each
candidate to its paired stock runs. For instance, the [earlier recording
experiment](END_TO_END.md) measured 48.82 seconds for stock at 10,000.

Raw results cover [100](../results/trees/n100.csv),
[1,000](../results/trees/n1000.csv) and [10,000](../results/trees/n10000.csv)
diploids. They used A100 PCIe devices 0, 1 and 2, with cores 56, 55 and 29
respectively. Batch counters are periodic log markers. Simplification
counts are exact.

## How it works

* The specialized parent loop also accepts the WF pedigree and tree
  specialization with a fixed unit offset. [Node records](../../../gpu/trees/tree_nodes.inc)
  use contiguous pedigree IDs and paired metadata. The
  [edge writer](../../../gpu/trees/tree_edges.inc) consumes the GPU source indices, assigns
  parentage and reproductive output and merges multi-crossover fallback
  edges in child order. The [mutation recorder](../../../gpu/trees/tree_edits.inc) uses the
  inherited strand and reverse stack order for existing alleles at a site.
* [CUDA radix sorting](../../../gpu/trees/tree_sort.cuh) orders edges by parent time, parent
  ID, child ID and left coordinate. With buffered WF recording and
  at least 4,096 edges, sorted columns stay on the GPU. Each parent
  waits for its child edges, then enters the next CUDA queue. Branches
  with no sample ancestry contribute no labels. The [host pruning
  pass](../../../gpu/trees/tree_prune.inc) and CPU scheduler remain available as a control.
  See [measurements and validation](../results/gpu_ancestry/README.md).
* The [WF simplifier](../../../gpu/trees/wf_simplify.cuh) schedules independent parents by
  dependency depth. CUDA sweeps marginal intervals, propagates ancestry
  labels, retains coalescences, samples, input roots and requested unary
  individuals, remaps mutations and squashes adjacent edges. Input roots
  preserve tskit's separate edge-flush boundary.
* With buffered recording, [eligible sites](../../../gpu/trees/wf_sites.inc) can skip the
  initial tskit sort and deduplication. After mapping mutations, the
  GPU performs a stable radix sort on integer positions, putting lost
  mutations last. The [host writer](../../../gpu/trees/wf_emit_sites.inc) restores tskit's
  order within each original site, merges equal positions and emits
  surviving states. See the [100k results](../results/gpu_radix_sites/README.md).
* The CPU performs SLiM's shared node and individual table
  updates. It also runs file output and provenance handling. The GPU
  replaces the ancestry merge inside the simplification call.
* The [table adapter](../../../gpu/trees/wf_tables.inc) accepts integer coordinates, one
  chromosome, no edge metadata and SLiM's WF simplification flags. Inputs
  above 2²² nodes, edges or mutations (2²⁴ for builds above 10,000 diploids),
  dependency depths above 2,048 and
  workspace overflows use the [tskit fallback](../../../gpu/trees/tree_simplify.inc).
  The benchmark requires the serial GPU build and the eligibility
  conditions in [FAST.md](FAST.md). Performance on other models is unknown.

## Validation and intermediate measurements

Stock and GPU stdout matched, including final fitness values, mutation
counts and subsequent RNG draws. The runner compared all encoded final
tree tables except provenance. The [additional audits](../results/trees/audits.csv)
compared the GPU output at each accelerated simplification with a tskit
copy of the same sorted and pruned input. All 129 comparisons passed.
They include repeated positions, forced fixation, high recombination,
pedigree reads, remembered ancestors, explicit simplification, and an
ancestry-only case retaining unary individuals. Audit times include both
implementations and are excluded from speedup estimates.

The [500-tick pilots](../results/trees/pilots.csv) measured each change
on seed 41. The first recording implementation still spent much of its time
sorting and simplifying. Over 5,000 ticks, [batched recording and CPU
simplification on compacted tables](../results/trees/hybrid.csv) averaged
26.81 seconds versus 65.02 seconds stock. [CUDA ancestry propagation before
GPU edge squashing](../results/trees/before_squash.csv) averaged 23.14
versus 80.27 seconds stock. Squashing on device let all 18 calls in the
high-recombination stress test fit the output buffer, up from 6.

## Reproduction

Start with the [stock and cache-enabled Release builds](../../../gpu/README.md#reproduce).
The runner requires tskit (tested with Python tskit 1.0.2). The option
`--simplify` enables `SLIM_GPU_TREES`, `SLIM_GPU_PRUNE`, `SLIM_GPU_COMPACT`
and `SLIM_GPU_SIMPLIFY` in addition to the fast resident settings.
`--check-trees` adds the per-call tskit comparison.

```sh
g=simd_benchmarks/wf_scaling/gpu
python3 "$g/build.py" "$work/resident" "$work/tree"
for n in 100 1000 10000; do
    case "$n" in
        100) device=0; cpu=56 ;;
        1000) device=1; cpu=55 ;;
        10000) device=2; cpu=29 ;;
    esac
    CUDA_VISIBLE_DEVICES=$device python3 "$g/end_to_end.py" "$work/base/slim" \
        "$work/tree/slim_gpu" "$work/n$n.csv" --population "$n" --cpu "$cpu" \
        --record-only --simplify
done
python3 "$g/end_to_end_summary.py" "$work/n100.csv" "$work/n1000.csv" "$work/n10000.csv"
python3 "$g/end_to_end.py" "$work/base/slim" "$work/tree/slim_gpu" \
    "$work/check.csv" --population 10000 --cpu 29 --record-only --check-trees \
    --stress --steps 210 --seeds 41
```
