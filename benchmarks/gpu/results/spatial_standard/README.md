# Bounded spatial nonWF benchmarks

One release build of `slim_gpu` ran all eight configurations of the
[six kr-colab models](https://github.com/kr-colab/spatial_sims_standard/tree/011c968cc75bfc1c1f1d3b8c9139f18a4968c848).
The first five models record tree sequences. The mosquito model writes
logs and positions. Its last two rows change one parameter at a time.

| Model | Founders | Ticks | Serial stock (s) | GPU (s) | Speedup |
|:--|--:|--:|--:|--:|--:|
| Local density | 78,125 | 1,000 | 213.63 | 1.281 | 166.7× |
| Mate choice | 100,000 | 600 | 182.09 | 1.343 | 135.6× |
| Adult movement | 50,000 | 1,000 | 131.82 | 1.110 | 118.7× |
| Spatial sweep | 50,000 | 800 | 146.09 | 1.124 | 130.0× |
| Pikas | 66,414 | 240 | 232.36 | 2.000 | 116.2× |
| Mosquito | 19,320 | 1,000 | 54.42 | 0.860 | 63.3× |
| Mosquito, longer | 19,320 | 2,000 | 96.60 | 1.338 | 72.2× |
| Mosquito, higher density | 57,960 | 1,000 | 387.34 | 1.604 | 241.5× |

[Per-seed timings and checks](pairs.csv) give the three GPU wall times,
their median, and the archived serial SLiM 6.0.1 time at `e32a30e7`.
Each table entry averages the two seed values (41 and 42). Speedup
divides the stock mean by the GPU mean. These are end-to-end times on
one pinned AMD EPYC 7742 logical CPU and an NVIDIA A100 80 GB PCIe.
They include process startup, CUDA initialization, output and exit.
The [runner](../../spatial_standard.py) prepares inputs and compares
outputs outside the timer. We excluded runs that shared the timing
core with a comparison process or the card with another compute job.
Two seeds give a limited view of variation between simulations.

## What matched

All 48 timed runs matched their references. Standard output, standard
error, logs and coordinates matched byte for byte. The 36 tree files
passed the [table comparison](../../../../tests/gpu/tree_compare.py),
including indexes, metadata and stable provenance. File UUIDs, timestamps,
resource use and the executable path can differ. `files_exact` describes
whole-file bytes. A false value here reflects a tree file.

The final four columns come from separate `--trace` runs. Each model
entered the [bounded loop](../../../../gpu/SPATIAL.md#bounded-habitats)
on every simulated tick. A resident tick can still use host operations.
For instance, each spatial sweep restored the population once and SLiM
handled one of its 14 simplifications.

## Inputs and reproduction

The runner reads the pinned revision from a local Git checkout, applies
the same inputs to both binaries, and verifies their hashes. It sets
habitat size and duration for the first four examples. Adult movement
uses `SV=0.3`. The sweep uses the SLiM 6 spelling `.haplosomes` for
`.genomes`. Pikas retains the original temperature series and draws,
moving only the final output and stop event to tick 240. The default
mosquito model runs unchanged. Its two variants set `RUNTIME=2000` and
`K=0.006`, respectively. Abundance can change after founding.

Set `source` to the kr-colab checkout, `stock` to the independent serial
executable and `cpu` to an available core. Select a free GPU and install
the [test dependencies](../../../../tests/gpu/requirements-wf.txt).
Run from the SLiM source root in a shell with Bash arrays.

```bash
out=$(mktemp -d)
run=(python3 benchmarks/gpu/spatial_standard.py "$source" "$stock" build/gpu/slim_gpu)
settings=(--cpu "$cpu" --seeds 41 42 --models density_78k mate_100k movement_50k
          sweep_50k pikas_240 mosquito mosquito_2000 mosquito_58k)
"${run[@]}" "$out/first" "${settings[@]}"
for pass in second third; do
    "${run[@]}" "$out/$pass" "${settings[@]}" --reuse-stock "$out/first"
done
"${run[@]}" "$out/trace" "${settings[@]}" --trace
```
