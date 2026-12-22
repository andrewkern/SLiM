# Batched parent choice with persistent GPU inheritance

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


For the current buffered WF implementation, see [CUDA parent draws](../results/gpu_parent_draws/README.md)
and [GPU parent lookup during gamete assembly](../results/gpu_reproduction/README.md).

This opt-in benchmark combines [persistent mappings](INHERITANCE.md) with
[batched reproduction](../../../gpu/wf/parents.inc). It targets serial WF, N = 10,000,
one autosome with one run, a fixed individual trait offset and a single
hermaphroditic subpopulation. Standard SLiM builds have no CUDA dependency.

## Preserving the trajectory

The existing GSL preprocessing constructs the weighted parent table on
the CPU. The new loop draws both GSL uniforms for each child, then draws
the strand and joint mutation and breakpoint counts for each gamete in
stock order. If a gamete has events, the CPU resolves its parent immediately
and calls the original crossover and mutation code with the strand and
counts already supplied. This consumes variable numbers of draws before
the next gamete. Ordinary copies can wait until the batch is complete.

The CUDA kernel takes 20,000 uniforms and the original GSL alias table.
For uniform u, column c = floor(u N), GSL's Knuth convention selects c
when u < F[c] and A[c] otherwise. A selected parent index plus strand
identifies one source haplosome. This is a sparse gather with one index
per gamete. The CPU uses the returned indices for ordinary copies, and
the GPU fitness pass [inherits ranges](../../../gpu/fitness/filter.inc) for unchanged gametes.
Eventful gametes keep their CPU-generated runs. The GPU resolves their
indices too so verification can check the complete batch.

The sampler requires the specialized crossing loop without callbacks,
migration, pedigree tracking, tree recording, spatial data, selfing
rejection, nucleotide context, DSBs or uniform r = 0.5. It also requires
a current weighted table and a valid map from the previous tick. Outside
those conditions the original reproduction loop runs. The other GPU
benchmark restrictions and fallbacks still apply.

## Measurements

The control was the filtered GPU executable from 084908dc. For each seed
41–43, four alternating pairs measured 400 generations each. The table
shows means of seed medians in ms per generation and geometric means of
paired speedups. These measure the complete change, including the new
host loop, GPU alias lookup and persistent inheritance together.

| Snapshot | Filter | Batched | Speedup | Per-seed range |
|---|---:|---:|---:|---:|
| [20k](../results/inheritance/parents_2n.csv) | 2.515 | 2.036 | 1.23× | 1.14–1.31× |
| [80k](../results/inheritance/parents_8n.csv) | 3.007 | 2.565 | 1.17× | 1.16–1.18× |

A100 PCIe devices 0 and 2 used cores 56 and 29 respectively. The host
was shared. Repetition zero contains verification and stock controls.
The CSV bytes column covers fitness transfers only. An additional parent
batch sends 340 kB of uniforms, flags and table data and returns 40 kB of
indices on this 64-bit host. Its cost is included in wall time.

[Separate 80k profiles](../results/inheritance/parents_stages_8n.csv) ran
the two builds in order for each seed on device 2, core 29. Mean offspring
time fell from 1.815 to 1.564 ms and fitness from 0.886 to 0.740 ms.
The GSL setup inside fitness took 0.211 and 0.214 ms respectively.

## Correctness and reproduction

With verification disabled, the 2,600-generation continuations from 80k
matched stock output for seeds 41, 42 and 43 across 24,687,564, 31,568,604
and 27,558,307 bytes respectively. This covers periodic cached fitness,
final population text and 16 subsequent uniforms. The verification arm of
each short replay additionally checks all source indices against the CPU
alias formula, selected lists, phenotype bits and mutation counts.
These checks sample RNG continuation without comparing internal state.

Start with [the filtered build instructions](FITNESS.md). Use the previous
release as previous, the current GPU executable as g and stock SLiM as a.
Set CUDA_VISIBLE_DEVICES and cpu for the current host.

```sh
python3 "$d/gpu/verify_parents.py" "$a" "$g"
for seed in 41 42 43; do
    python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate parents --production-path --seed "$seed"
done
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$work/parents_$age.csv" --cpu "$cpu" --candidate parents --previous "$previous" $late
    python3 "$d/gpu/fitness_summary.py" "$work/parents_$age.csv"
done
```

For stage profiles follow the inheritance example with candidate parents
in place of map. For manual runs add SLIM_GPU_MAP=1 and SLIM_GPU_PARENTS=1
to the four filter flags. SLIM_GPU_VERIFY=1 adds expensive diagnostics.
