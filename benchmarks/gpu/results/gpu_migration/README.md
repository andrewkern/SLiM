# Migrating populations and whole human chromosome 21

These [same-core replays](chr21_pinned.csv) measure the SLiM executable
from launch through exit, including CUDA setup, the full forward simulation,
simplification and writing the raw trees. Each GPU launch used the original
script and the CPU of the corresponding stock reference, on a host with
AMD EPYC 7742 CPUs and an NVIDIA A100 PCIe 80 GB. The runs used the full
46,709,983 bp chromosome, tree recording, separate sexes, variable population
sizes, migration, a burn-in of 0.1 N and no population scaling. The ratios
below are medians of the paired times over seeds 41, 42 and 7301.

| History | Neutral | Gamma_K17 |
|---|---:|---:|
| AmericanAdmixture_4B18 | 132.3× | 188.7× |
| OutOfAfrica_3G09 | 162.1× | 190.9× |

The default allocator can leave unused nonspatial individual coordinates
uninitialized on both stock and GPU builds. The strict raw-table comparison
flags those differences. The ratios are timing diagnostics. The harness
requires table agreement before reporting a strict speedup.

## What changed on the GPU

The [resident WF loop](../../../../gpu/WF_LOOP.md#whole-chromosomes)
now handles migrating populations with nonuniform parental fitness. It
tracks female and male parent distributions for each source, retains
ancestry across changes in deme size and supports eligible late splits.
Eidos still executes the demographic events.

* CUDA predicts recombination and mutation events ahead of the random
  stream. The host follows the draws in SLiM order and calls the original
  sampler on exceptions. The selected path includes gamma effects.
* Two banks hold successive generations of long mutation lists. When
  every allele is selected, the full list also serves as the fitness list.
  A neutral allele triggers separate storage again.
* Sixteen lanes merge a diploid's ordered mutations. One lane multiplies
  the effects in stock order. A short sample can prove an allele is
  polymorphic. The full tally resolves every uncertain loss or fixation.
* In large, highly recombinant windows, a completed family releases its
  parents into a GPU queue. Workers can advance independent lineages
  without waiting for every family at the same depth.
* When a final sample and export have no later genotype reads, the
  engine publishes the individuals, pedigree and tree tables, validates
  the final sex-specific weights and avoids rebuilding all host genomes.

### Device cost

[Instrumented seed-41 replays](chr21_gpu_profile.csv) sampled process
memory every 80 ms using `nvidia-smi`. The peaks below are lower bounds
on instantaneous usage. They include CUDA allocations and workspace.

| Human history | Neutral | Gamma_K17 |
|---|---:|---:|
| American admixture | 10,392 MiB | 26,738 MiB |
| Out of Africa | 7,960 MiB | 26,388 MiB |

The American admixture peak fell from 50,828 MiB in the development
build with independent list storage and two multiplicity buffers to
39,780 MiB with a shared scratch buffer and 26,738 MiB with shared
mutation lists. These are observations for this chromosome and seed.
Segregating mutations, growth and retained genealogy all affect capacity.

In selected runs, preparing random draws took 24.7 s for American
admixture and 34.7 s for Out of Africa. The corresponding tree-record
timers measured 14.0 and 14.5 s. These are **inclusive host timers**.
For example, `parents` contains `draws`. CUDA can run asynchronously.
The intervals overlap and cannot be added. The benchmark ratios come
from separate runs with these timers off.

## Standalone three-deme benchmark

A separate [three-deme model](three_demes.slim) runs 1,000 generations
of migration over a 100 kb autosome. It includes forward neutral
mutations in both treatments, asymmetric migration, unequal sex ratios,
and a final read of fitness, mutation counts, migrant flags and both
random streams. All [24 comparisons](three_demes.csv) matched stdout
and, when recorded, the complete tree tables. Entries are medians of
stock time divided by GPU-build time over seeds 42, 7301 and 7302.

| Total diploids | Neutral, trees off | Neutral, trees on | Gamma, trees off | Gamma, trees on |
|---:|---:|---:|---:|---:|
| 10,000 | 1.3× | 9.7× | 1.5× | 8.0× |
| 100,000 | 36.7× | 89.2× | 40.7× | 79.8× |

Run [collect.py](collect.py) with independent stock and GPU executables,
an available CPU and the [tree comparison dependencies](../../../../tests/gpu/requirements-wf.txt).
For example, from the repository root on Linux, run

    python3 benchmarks/gpu/results/gpu_migration/collect.py build/gpu/slim build/gpu/slim_gpu three_demes.csv --cpu 26
