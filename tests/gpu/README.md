# Comparing GPU SLiM with stock

[Full guide and installation](WF_EQUIVALENCE.md) ·
[Build the GPU executable](../../gpu/README.md) ·
[Timing tools](../../benchmarks/gpu/README.md)

Run from the repository root with a serial reference executable in
`$stock` and the Python packages in [requirements-wf.txt](requirements-wf.txt).

```sh
gpu=build/gpu/slim_gpu
out=$(mktemp -d)
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/fast" --fast
tests/gpu/slim-wf-compare "$stock" "$gpu" "$out/spatial" --suite spatial
```

Each run writes a plan, results and failure artifacts to a new directory.
Run `tests/gpu/slim-wf-compare --suite full --list` to inspect coverage
without a GPU. [wf_suites.py](wf_suites.py) selects the scenarios,
[wf_fuzz_models.py](wf_fuzz_models.py) and [spatial_cases.py](spatial_cases.py)
generate the scripts, and [stock_cache.py](stock_cache.py) validates
the archived references.

## Focused checks

These smaller checks isolate an individual operation or transition.
The last one requires saved [late snapshots](../../benchmarks/gpu/snapshots.py)
and a reference cache.

```sh
SLIM_GPU=1 SLIM_GPU_VERIFY=1 python3 tests/gpu/validate_merge.py "$stock" "$gpu"
python3 tests/gpu/verify_parents.py "$stock" "$gpu" --fast
python3 tests/gpu/verify_gametes.py "$stock" "$gpu" --fast
python3 tests/gpu/check_spatial_queries.py "$stock" "$gpu" --stress
cache=benchmarks/gpu/.stock-cache
python3 tests/gpu/verify_resident.py "$stock" "$gpu" "$cache/snapshots" \
    --cpu 18 --resident-loop --seed 41 --reuse-stock "$cache/runs"
```

The [on-device checks](WF_EQUIVALENCE.md#on-device-checks) exercise
the GSL alias table and spatial output formatting without a stock binary.
The CTest harness checks can run on a CPU-only machine. To include
the plot tests, install Matplotlib and run
`python3 -m unittest discover -s tests/gpu`.
