# Checking SLiM with the stdpopsim catalog

Run [stdpopsim](https://github.com/popsim-consortium/stdpopsim/tree/3a163f49e055fddd2ac57806534e7709aab87982)
twice for each case, using the same Python installation, model, scaling
factor and seed. Compare the generated Eidos, the SLiM process output,
the original tree sequence and the tree sequence returned by
`engine.simulate()` after recapitation, simplification and mutation overlay.

## Setup

Use Linux, Python 3.12, Git, GNU patch, taskset, and a CUDA device. From
the repository root, set `stock` to the independent serial SLiM 6.0
executable. See the [GPU build instructions](../../gpu/README.md).

```sh
g=tests/gpu
gpu=build/gpu/slim_gpu
python3 -m venv build/stdpopsim
. build/stdpopsim/bin/activate
python -m pip install -r "$g/requirements-stdpopsim.txt"
python "$g/configure_stdpopsim.py" "$gpu"
python -c 'import stdpopsim as s; print(s.get_engine("slim").slim_path())'
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 "$g/slim-wf-compare" "$stock" "$gpu" "$out/quick" --suite stdpopsim-fast
```

The pinned upstream engine targets SLiM 5. The [local patch](stdpopsim_slim6.patch)
targets 6.0.x. It handles SLiM 6's combined JSON and binary top-level
metadata, allocates neutral IDs from the SLiM mutation list, uses
`msprime.SLiMv6MutationModel` and supplies the new records with
`pyslim.add_mutation_metadata()`. Its optional capture hook retains the
generated files and measures the actual SLiM subprocess.

[Configuration](configure_stdpopsim.py) requires a dedicated virtual
environment and checks the engine source before patching it. It links
`$VIRTUAL_ENV/bin/slim_gpu` to the given executable and copies the production
[GPU settings](../../gpu/wf_loop.py) into that stdpopsim package. Repeat
configuration after moving the GPU executable or changing those settings.
The configured environment defaults to the GPU build for ordinary
stdpopsim use. An explicit `slim_path` or `SLIM` can still select stock.
Deactivate the environment to return to your usual installation.

The worker clears inherited `SLIM` and `SLIM_GPU*` overrides. Stock gets
an explicit path. The candidate uses the installation's default. The
worker verifies the actual executable path before accepting either result.
The comparison component installs the same code under
`share/slim/wf-equivalence/tests/gpu` and the command under `bin`.

## Choosing cases

| Suite | Pairs | Purpose |
|---|---:|---|
| `stdpopsim-fast` | 6 | Short models with one to three present-day populations, migration, splits and selection |
| `stdpopsim-standard` | 46 | 34 demographic models plus one test for each of the 12 catalog distributions of fitness effects |
| `stdpopsim` | 47 | All 35 demographic models across 14 species plus the 12 selection cases |

The extra case in the full suite is `CanFam.EarlyWolfAdmixture_6F14`.
Its migration fraction of 0.99 rules out integer rescaling above 1.
Allow many hours per engine. The default timeout is one hour per
process, or 24 hours for plans containing this model. Override it with
`--timeout SECONDS`.

```sh
compare=tests/gpu/slim-wf-compare
"$compare" --suite stdpopsim --list
"$compare" "$stock" "$gpu" "$out/catalog" --suite stdpopsim-standard
"$compare" "$stock" "$gpu" "$out/replay" --suite stdpopsim-fast --reuse-stock "$out/quick"
```

The unscaled 100 kb comparison covers one population with and without
selection, three populations and four populations. Run the default
allocation and the separate glibc control in different output directories.
Some default comparisons exit nonzero due to unused coordinates, as
described below. Pass `--seed 42` or `--seed 7301` with new directories
to reproduce the additional seeds.

```sh
large=HomSap.Africa_1B08,HomSap.Africa_1B08.Gamma_K17,HomSap.OutOfAfrica_3G09,HomSap.AmericanAdmixture_4B18
"$compare" "$stock" "$gpu" "$out/large" --suite stdpopsim --only "$large" \
    --stdpopsim-scale 1 --stdpopsim-length 100000 --timeout 10800
MALLOC_PERTURB_=255 "$compare" "$stock" "$gpu" "$out/large-control" \
    --suite stdpopsim --only "$large" --stdpopsim-scale 1 --stdpopsim-length 100000 --timeout 10800
```

[Case definitions](stdpopsim_cases.py) fix the scaling factor for each
test. The defaults use a 10 kb generic contig, the model's mutation and
recombination rates where available, 0.1 N generations of burn-in and
seed 41. Sample two individuals per available present-day population.
The ancient-only model uses the catalog sampling times. Selection cases
apply one species-specific DFE to the entire contig. Neutral mutations
are normally added by msprime after SLiM exits.

These are software regression settings. Scaling can merge nearby events,
truncate growth phases or change the effects of selection. Both sides
receive the same inputs. A match says nothing about how well a scaled
model approximates the unscaled population history. Inspect the retained
warnings before interpreting any model. The flags `--seed`,
`--stdpopsim-scale`, `--stdpopsim-burn-in` and `--stdpopsim-length`
override defaults. Use `--only` to restrict costly overrides to chosen cases.

## Interpreting the results

Each new output directory contains `config.json`, `results.csv`,
`summary.json`, and a `runs/CASE_ID/{stock,gpu}` archive. Each arm's
`work` directory has `model.slim`, `slim.stdout`, `slim.stderr`,
`timing.json`, `raw.trees` and `final.trees`. Parent Python stdout and
stderr are captured separately. The command exits nonzero if any case
fails. Use `--reuse-stock` for regression testing. Replay checks the
parameters, package versions, binary, worker, adapter and saved output hashes.
Use a fresh pair for performance results.

* `tables_match` requires identical generated script bytes, command
  arguments, SLiM stdout, Python streams and diagnostics after separating
  recognized CUDA counters. Both tree files must match in all data tables,
  metadata, reference sequence and stable provenance. File UUIDs,
  provenance timestamps, SLiM resource usage and the executable name
  may differ. The CSV also reports literal file and stderr equality.
* `final_variants_match` compares the ordered sample IDs, sequence length,
  site positions, alleles and genotypes in the returned sample. This
  additional check cannot turn a failed table comparison into a pass.
* `location_mismatch` is a strict failure. The diagnosis requires a
  nonspatial model and proves that replacing only the location column in
  an in-memory diagnostic copy makes the tables equal. Original files
  remain unchanged. Stock release builds can serialize uninitialized
  coordinates. On glibc, prefix the command with `MALLOC_PERTURB_=255`
  to test both processes with zero-filled allocations as a separate
  control. Always keep the default result and timing separate.
* Other differences are `mismatch`. Errors and timeouts cannot pass.
  Only full matches contribute speedups. `slim_speedup` measures stock
  runtime divided by GPU-build runtime from subprocess launch to exit,
  including device setup. `workflow_speedup` uses the entire
  `engine.simulate()` call. The CSV also gives fresh Python process
  durations including imports and saving the final trees. The driver
  alternates launch order and pins both arms to the same CPU.
* `gpu_simplifications` counts accelerated tree simplifications out of
  `simplifications` total calls. A successful run can use the CPU paths.
  The `wf_sex_weighted` and `wf_sex_uniform` CSV fields count completed
  separate-sex generations by parent sampler. They come from the
  `WF_SEX` diagnostic at simulation end. Older binaries report only
  `WF_LOOP` before `first()` events. These generated scripts have just
  one such event at startup. To check loop entry separately, replay a
  copy of the generated script with
  [batch tracing](../../gpu/WF_LOOP.md#changing-population-size).
  Each `WF_COHORT` line marks the start of a resident interval.
* The [demographic loop](../../gpu/WF_LOOP.md#migration-and-growth)
  also reports `wf_deme_steps`, `wf_resize_steps`, `wf_migration_steps`
  and `wf_deme_births`. These count completed generations, generations
  with a size change, generations with configured migration and births
  across all populations. The first count is part of `wf_sex_uniform`.
  Resizing and migration can occur in the same generation.
