"""Compare SLiM and stdpopsim outputs from the same catalog inputs."""
from collections import Counter
import csv
from dataclasses import asdict, replace
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys

from catalog_common import diagnostics, environment, launch, validate_options, validate_run
import configure_stdpopsim
import stdpopsim_cases
from stock_cache import digest
from tree_compare import differing_unused_coordinates, equivalent_trees


WORKER = Path(__file__).resolve().with_name("stdpopsim_worker.py")
PACKAGES = ("stdpopsim", "msprime", "tskit", "pyslim", "numpy", "demes")
FIELDS = ("case_id species model dfe scale length burn_in seed result ticks raw_samples raw_mutations "
          "final_samples final_mutations script_exact command_match stdout_exact stderr_exact "
          "diagnostics_match python_stdout_exact python_stderr_exact raw_tables_match final_tables_match "
          "final_variants_match raw_bytes_exact final_bytes_exact raw_unused_coordinates final_unused_coordinates "
          "stock_slim_s gpu_slim_s slim_speedup "
          "stock_workflow_s gpu_workflow_s workflow_speedup stock_process_s gpu_process_s "
          "stock_cpu gpu_cpu device markers gpu_simplifications simplifications wf_sex_weighted wf_sex_uniform "
          "wf_deme_steps wf_resize_steps wf_migration_steps wf_deme_births "
          "script_sha256 detail").split()


def run_one(case, arm, binary, args, packages):
    directory = args.out / "runs" / case.name / arm
    (directory / "work").mkdir(parents=True)
    # Never inherit a caller's overrides. The venv supplies production flags
    # when its default executable is invoked. Stock receives no GPU settings.
    env = environment(False)
    env.pop("SLIM", None)
    command = ["taskset", "-c", str(args.cpu), sys.executable, str(WORKER),
               json.dumps(asdict(case)), arm, str(binary), str(args.seed)]
    info = dict(case=asdict(case), arm=arm, seed=args.seed, cpu=args.cpu,
                device=env.get("CUDA_VISIBLE_DEVICES") if arm == "gpu" else None,
                binary_sha256=digest(binary), worker_sha256=digest(WORKER),
                engine_sha256=configure_stdpopsim.PATCHED, packages=packages)
    return launch(directory, info, command, env, args.timeout, args.reuse_stock)


def validate_overlay(case, timing, path):
    """Check the SLiM 6 adaptation independently of pairwise equality."""
    import tskit
    ts = tskit.load(path)
    metadata = ts.metadata
    if metadata["SLiM"]["tick"] != timing["ticks"] * case.scale:
        raise ValueError(f"Incorrect rescaled tick in {path}")
    dfes = metadata["stdpopsim"]["DFEs"]
    if not dfes or dfes[-1]["id"] != "recapitation" or (case.dfe and not any(d["id"] == case.dfe for d in dfes)):
        raise ValueError(f"Missing DFE metadata in {path}")
    types = {i for d in dfes for mt in d["mutation_types"] for i in mt["slim_mutation_type_id"]}
    entries = metadata["SLiM_mutation_list"]
    mutations = {m["mutation_id"]: m for m in entries}
    if len(mutations) != len(entries) or any(m["mutation_type"] not in types for m in entries):
        raise ValueError(f"Duplicate mutation ID or unknown type in {path}")
    for mutation in ts.mutations():
        ids = mutation.metadata["slim_ids"]
        if (not ids or mutation.derived_state not in ("A", "C", "G", "T")
                or any(i not in mutations or mutations[i]["nucleotide"] not in range(4) for i in ids)):
            raise ValueError(f"Invalid SLiM 6 mutation record at row {mutation.id} in {path}")


def sampled_variants_match(stock, gpu):
    """Check what users observe in the sample, even if the full tables differ."""
    import numpy as np
    import tskit
    a, b = tskit.load(stock), tskit.load(gpu)
    if (a.sequence_length != b.sequence_length or a.num_sites != b.num_sites
            or not np.array_equal(a.samples(), b.samples())):
        return False
    return all(x.site.position == y.site.position and x.alleles == y.alleles
               and np.array_equal(x.genotypes, y.genotypes)
               for x, y in zip(a.variants(), b.variants(), strict=True))


def compare(case, runs):
    a, b = (runs / case.name / arm for arm in ("stock", "gpu"))
    left, right = (json.loads((d / "run.json").read_text()) for d in (a, b))
    if (left["case"] != asdict(case) or left["arm"] != "stock" or right["arm"] != "gpu"
            or left["binary_sha256"] == right["binary_sha256"]):
        raise ValueError("Expected a stock and a GPU run of the requested case")
    for key in ("case", "seed", "worker_sha256", "engine_sha256", "packages", "malloc_perturb"):
        if left.get(key) != right.get(key):
            raise ValueError(f"Different {key} between runs")
    row = dict(case_id=case.name, **asdict(case), seed=left["seed"], stock_cpu=left["cpu"],
               gpu_cpu=right["cpu"], device=right["device"], stock_process_s=left["wall_s"],
               gpu_process_s=right["wall_s"])
    failures = []
    for directory, meta in ((a, left), (b, right)):
        if meta["timeout"]:
            failures.append(f"{meta['arm']} timeout")
        elif meta["returncode"] != 0:
            lines = (directory / "stderr").read_text(errors="replace").splitlines()
            failures.append(f"{meta['arm']} exited {meta['returncode']} " + (lines[-1] if lines else ""))
    if failures:
        return dict(row, result="error", detail="; ".join(failures))
    s, g = a / "work", b / "work"
    stock, gpu = (json.loads((d / "timing.json").read_text()) for d in (s, g))
    for arm, run in (("stock", stock), ("gpu", gpu)):
        if run["exit"] or not (0 < run["slim_s"] <= run["workflow_s"]):
            raise ValueError(f"Invalid {arm} run")
    expected = ["-s", str(left["seed"]), "model.slim"]
    ref, _ = diagnostics(s / "slim.stderr", gpu=False, nested=False)
    candidate, counters = diagnostics(g / "slim.stderr", gpu=True, nested=False)
    checks = dict(script_exact=digest(s / "model.slim") == digest(g / "model.slim"),
                  command_match=stock["command"][1:] == gpu["command"][1:] == expected,
                  stdout_exact=digest(s / "slim.stdout") == digest(g / "slim.stdout"),
                  diagnostics_match=ref == candidate,
                  python_stdout_exact=digest(a / "stdout") == digest(b / "stdout"),
                  python_stderr_exact=digest(a / "stderr") == digest(b / "stderr"))
    row.update(stderr_exact=digest(s / "slim.stderr") == digest(g / "slim.stderr"),
               script_sha256=digest(s / "model.slim"), **counters)
    for stage in ("raw", "final"):
        name = stage + ".trees"
        row[stage + "_bytes_exact"] = digest(s / name) == digest(g / name)
        match = equivalent_trees(s / name, g / name)
        checks[stage + "_tables_match"] = match
        row[stage + "_unused_coordinates"] = 0 if match else differing_unused_coordinates(s / name, g / name)
    checks["final_variants_match"] = sampled_variants_match(s / "final.trees", g / "final.trees")
    row.update(checks)
    for directory, timing in ((s, stock), (g, gpu)):
        validate_overlay(case, timing, directory / "final.trees")
    failures = [key for key, passed in checks.items() if not passed]
    for key in ("ticks", "raw_samples", "raw_mutations", "final_samples", "final_mutations"):
        row[key] = stock[key]
        if stock[key] != gpu[key]:
            failures.append(key)
    for stage in ("slim", "workflow"):
        seconds = stage + "_s"
        row["stock_" + seconds] = stock[seconds]
        row["gpu_" + seconds] = gpu[seconds]
        if not failures:
            row[stage + "_speedup"] = stock[seconds] / gpu[seconds]
    result = "tables_match"
    if failures:
        result = "mismatch"
        locations = {f"{stage}_tables_match" for stage in ("raw", "final")
                     if row[stage + "_unused_coordinates"]}
        if set(failures) == locations:
            result = "location_mismatch"
    return dict(row, result=result, detail=", ".join(failures))


def summary(rows):
    passed = [r for r in rows if r["result"] == "tables_match"]
    completed = [r for r in rows if r["result"] in ("tables_match", "location_mismatch", "mismatch")]
    stats = dict(success=len(passed) == len(rows), entries=len(rows),
                 results=dict(Counter(r["result"] for r in rows)),
                 raw_matches=sum(r["raw_tables_match"] for r in completed),
                 final_matches=sum(r["final_tables_match"] for r in completed),
                 final_variant_matches=sum(r["final_variants_match"] for r in completed),
                 wf_sex_weighted=sum(r["wf_sex_weighted"] for r in completed),
                 wf_sex_uniform=sum(r["wf_sex_uniform"] for r in completed),
                 wf_deme_steps=sum(r["wf_deme_steps"] for r in completed),
                 wf_resize_steps=sum(r["wf_resize_steps"] for r in completed),
                 wf_migration_steps=sum(r["wf_migration_steps"] for r in completed),
                 wf_deme_births=sum(r["wf_deme_births"] for r in completed),
                 gpu_simplifications=sum(r["gpu_simplifications"] for r in completed),
                 simplifications=sum(r["simplifications"] for r in completed))
    if passed:
        for stage in ("slim", "workflow"):
            stock = sum(r["stock_" + stage + "_s"] for r in passed)
            gpu = sum(r["gpu_" + stage + "_s"] for r in passed)
            ratios = [r[stage + "_speedup"] for r in passed]
            stats[stage] = dict(n=len(passed), stock_s=stock, gpu_s=gpu, total_speedup=stock / gpu,
                                median_speedup=statistics.median(ratios), faster=sum(x > 1 for x in ratios))
    return stats


def run_plan(plan, args, packages):
    rows = []
    with (args.out / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        writer.writeheader()
        for i, case in enumerate(plan):
            print(f"{i + 1}/{len(plan)} {case.name}", flush=True)
            pair = (("stock", args.stock), ("gpu", args.gpu))
            try:
                for arm, binary in pair if i % 2 == 0 else reversed(pair):
                    run_one(case, arm, binary, args, packages)
                row = compare(case, args.out / "runs")
            except (OSError, ValueError, ImportError, KeyError) as exc:
                row = dict(case_id=case.name, **asdict(case), seed=args.seed, result="error", detail=str(exc))
            print(case.name, row["result"], row["detail"], flush=True)
            rows.append(row)
            writer.writerow(row)
            out.flush()
    return rows


def main(parser, args):
    validate_options(parser, args)
    try:
        plan = stdpopsim_cases.select(args.only, fast=args.suite == "stdpopsim-fast",
                                      standard=args.suite == "stdpopsim-standard")
    except ValueError as exc:
        parser.error(str(exc))
    settings = {}
    for key in ("scale", "length", "burn_in"):
        value = getattr(args, "stdpopsim_" + key)
        if value is not None:
            if not math.isfinite(value) or value < (0 if key == "burn_in" else 1):
                parser.error(f"Invalid stdpopsim {key}")
            settings[key] = value
    plan = [replace(c, **settings) for c in plan]
    if any(c.species == "CanFam" and c.scale > 1 for c in plan):
        parser.error("CanFam's migration fraction requires scale 1. Use stdpopsim-standard for rescaled runs")
    if args.list:
        print("Cases", len(plan))
        print("case_id scale length burn_in")
        for case in plan:
            print(case.name, case.scale, case.length, case.burn_in)
        return 0
    sha, other = validate_run(parser, args, 86400 if any(c.species == "CanFam" for c in plan) else 3600)
    try:
        configure_stdpopsim.check_install(args.gpu)
        packages = {p: importlib.metadata.version(p) for p in PACKAGES}
        import stdpopsim
        stdpopsim_cases.verify_catalog(stdpopsim.all_species())
    except (ValueError, OSError, ImportError) as exc:
        parser.error(f"{exc}. See STDPOPSIM.md for venv setup")
    args.out.mkdir(parents=True)
    config = dict(vars(args), plan=[asdict(c) for c in plan], packages=packages,
                  stock_sha256=sha, gpu_sha256=other, device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  engine_sha256=configure_stdpopsim.PATCHED, malloc_perturb=os.environ.get("MALLOC_PERTURB_"))
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    stats = summary(run_plan(plan, args, packages))
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Final", stats)
    return int(not stats["success"])
