# Comparing GPU SLiM with stock

[Full guide and installation](WF_EQUIVALENCE.md) ·
[Manual recipes](RECIPES.md) ·
[stdpopsim catalog](STDPOPSIM.md) ·
[Catalog results](../../benchmarks/gpu/results/gpu_catalogs/README.md) ·
[Separate-sex results](../../benchmarks/gpu/results/gpu_sexes/README.md) ·
[Build the GPU executable](../../gpu/README.md) ·
[Timing tools](../../benchmarks/gpu/README.md)

Run from the repository root with a serial reference executable in
`$stock` and the Python packages in [requirements-wf.txt](requirements-wf.txt).

```sh
gpu=build/gpu/slim_gpu
out=$(mktemp -d)
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/fast" --fast
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/sex" --suite sex
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/spatial" --suite spatial
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/bounded" --suite bounded
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/examples" --suite recipes-fast
```

Each run writes a plan, results and failure artifacts to a new directory.
Run `tests/gpu/slim-wf-compare --suite full --list` to inspect coverage
without a GPU. [wf_suites.py](wf_suites.py) selects the scenarios,
[wf_fuzz_models.py](wf_fuzz_models.py), [spatial_cases.py](spatial_cases.py)
and [sex_cases.py](sex_cases.py)
generate the scripts, and [stock_cache.py](stock_cache.py) validates
the archived references.

The [separate-sex checks](WF_EQUIVALENCE.md#separate-sexes) cover
weighted and neutral parent draws, female-only reproduction, mate
choice and different dispersal distances for daughters and sons.

The [bounded habitat checks](WF_EQUIVALENCE.md#bounded-habitats) use
a small in-memory map, age constraints and forced host handoffs. They
require a compatible Eidos SIMD tier and no external model data.

The [manual examples](RECIPES.md) have their own
[Python requirements](requirements-recipes.txt). Use `--suite recipes-fast`
for 16 short comparisons or `--suite recipes-standard` for 123 standalone
simulations with observable results. Use `--suite recipes --list` to see
the complete catalog and its Python companion scripts.

The [stdpopsim suites](STDPOPSIM.md) compare generated scripts, raw SLiM
trees and processed trees. Run the
[local environment setup](STDPOPSIM.md#setup) once. Use
`--suite stdpopsim-fast` for six short pairs, `--suite stdpopsim-standard`
for 46 pairs, or `--suite stdpopsim` to include the long unscaled case.

## Focused checks

These smaller checks isolate an individual operation or transition.
The last one requires saved [late snapshots](../../benchmarks/gpu/snapshots.py)
and a reference cache.

```sh
SLIM_GPU=1 SLIM_GPU_VERIFY=1 python3 tests/gpu/validate_merge.py "$stock" "$gpu"
python3 tests/gpu/verify_parents.py "$stock" "$gpu" --fast
python3 tests/gpu/verify_gametes.py "$stock" "$gpu" --fast
python3 tests/gpu/check_spatial_queries.py "$stock" "$gpu" --stress
python3 tests/gpu/check_sex_boundaries.py "$stock" "$gpu"
cache=benchmarks/gpu/.stock-cache
python3 tests/gpu/verify_resident.py "$stock" "$gpu" "$cache/snapshots" \
    --cpu 18 --resident-loop --seed 41 --reuse-stock "$cache/runs"
```

The [on-device checks](WF_EQUIVALENCE.md#on-device-checks) exercise
the GSL alias table, diploid merge, spatial output formatting and
ordered neighbor searches without a stock binary.
The CTest harness checks can run on a CPU-only machine. To include
the plot tests, install Matplotlib and run
`python3 -m unittest discover -s tests/gpu`.
