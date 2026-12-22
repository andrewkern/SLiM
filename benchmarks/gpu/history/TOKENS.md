# GPU gathering of inherited mutation runs

> Historical experiment. Commands use the layout preserved at `8133b588`.
> See the [current build and timing guide](../README.md) for this checkout.


This builds on [batched parent choice](PARENTS.md) in commit 77651420.
Use the same serial WF benchmark restrictions. Set SLIM_GPU_TOKENS=1 in
addition to the parent sampler flags. The standard SLiM build is unchanged.

## Data flow

During fitness calculation each device map retains an opaque identity for
each haplosome's mutation run. The identity is the address of a live host
run, represented by uintptr_t. Only the CPU dereferences it. These values
are process-local and never serialized. Invalidation of the inheritance
map also invalidates the identities.

The parent kernel selects an index, stores it in device memory and gathers
the corresponding identity. The CPU receives contiguous identities for
20,000 gametes. Ordinary copies install that run directly in the single
child run slot. Mutations and crossovers retain their stock CPU-generated
runs. Verification independently compares every ordinary identity against
the parent object's run before using it.

The next fitness pass uploads a child index and replacement slot for
each eventful gamete. The filter kernel applies these patches before the
fitness kernel consumes the slots. Rebuilds and generations with stock
parent sampling still upload a full slot array. Verification additionally
downloads all source indices to compare against the GSL alias formula.

## Alias preprocessing experiment

[The standalone CUDA probe](../alias_probe.cu) uses one warp, two opposing
stacks in shared memory and the same order of additions and deficit updates
as the bundled GSL. It parallelizes classification and the final threshold
transform. The probe compares every alias and double threshold bitwise on
10,000 real fitness weights from each late snapshot before timing 200 builds.

[Results](../results/tokens/alias.csv) on A100 PCIe device 0 and core 56
averaged 1,176 µs for the CUDA kernel and 184 µs for GSL including release
of the table. This GPU implementation was 6.4 times slower even with all
transfers excluded. The simulation continues to use GSL preprocessing.

Run from the repository root with a serial Makefiles build in b. The
commands assume Bash, the original stock executable in a and the snapshot
directory in work.

```bash
d=simd_benchmarks/wf_scaling
read -ra includes <<<"$(sed -n 's/^CXX_INCLUDES = //p' "$b/CMakeFiles/slim.dir/flags.make")"
nvcc -O3 -arch=sm_80 -std=c++14 "${includes[@]}" "$d/gpu/alias_probe.cu" "$b/libgsl.a" -o "$work/alias_probe"
python3 "$d/gpu/alias_inputs.py" "$a" "$work" > "$work/weights"
"$work/alias_probe" < "$work/weights"
```

## Matched simulations

N = 10,000 with selection and recombination, seeds 41–43, 400 generations
per replay. The control is the executable from 77651420. Each seed ran
four alternating pairs. Times are means of per-seed medians and speedups
are geometric means of per-seed ratios. Repetition zero is excluded.

| Snapshot | Parent sampler | GPU gather | Speedup | Seed range |
|---|---:|---:|---:|---:|
| [20k](../results/tokens/tokens_2n.csv) | 2.890 ms | 2.288 ms | 1.23× | 1.08–1.38× |
| [80k](../results/tokens/tokens_8n.csv) | 2.557 ms | 2.273 ms | 1.12× | 1.02–1.18× |

The two windows used A100 PCIe devices 0 and 2 with cores 56 and 29
respectively. Absolute timings varied substantially on the shared host.
Compare builds within each window. [Diagnostic profiles](../results/tokens/stages_8n.csv)
ran each build once per late seed, control first, on device 0 and core 56.
Offspring generation showed the largest decrease on all three seeds.
Its mean fell from 1.872 to 1.152 ms, fitness from 0.772 to 0.712 ms
and registry maintenance from 0.649 to 0.557 ms. Use the alternating
comparisons for whole-run speed estimates.

The bytes column measures fitness transfers. At 80k these fell from
277.6 to 243.9 kB per generation. Narrowing the alias indices to 16 bits
reduces parent input from 340 to 280 kB. Parent output grows from 40 to
160 kB on this 64-bit machine. Together the two stages transfer about
684 kB on a batched tick versus 658 kB previously, excluding tally traffic.
The benefit comes with extra traffic and avoids scattered CPU reads of
parent objects. The measurements include both changes.

With verification disabled all three 2,600-generation continuations
matched stock output (24,687,564, 31,568,604 and 27,558,307 bytes).
This checks sampled fitness, final population and subsequent uniforms.
The six short verification runs additionally audited source indices,
run identities, selected lists, phenotype bits and mutation counts.
High recombination, selfing rejection and the five merge regression
models also matched stock.

Follow [the sampler setup](PARENTS.md) with previous pointing to
77651420 and g pointing to this build. Set CUDA_VISIBLE_DEVICES and cpu
for the machine. For stage profiles run each --profile executable with
--stages, --late and --seed, omitting --previous and using candidate
parents for the control and tokens for the new executable.

```bash
python3 "$d/gpu/verify_parents.py" "$a" "$g" --tokens
for seed in 41 42 43; do
    python3 "$d/gpu/verify_resident.py" "$a" "$g" "$work" --candidate tokens --production-path --seed "$seed"
done
for age in 2n 8n; do
    late=""
    if [ "$age" = 8n ]; then late=--late; fi
    python3 "$d/gpu/replay.py" "$a" "$a" "$g" "$work" "$work/tokens_$age.csv" --cpu "$cpu" --candidate tokens --previous "$previous" $late
    python3 "$d/gpu/fitness_summary.py" "$work/tokens_$age.csv"
done
```
