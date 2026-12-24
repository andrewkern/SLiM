#!/usr/bin/env python3
"""Compare the CUDA WF build with serial SLiM, including optional nonWF models."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import re
import shutil
import subprocess
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))

import stock_cache
from tree_compare import raw_tables, same_edge_indexes
import wf_loop
import wf_suites
import sex_cases
from wf_fuzz_models import MULTI_DEMES, NONWF, RESIZE_PATHS, RESIZE_PERIOD

try:
    import tskit
    TREE_ERRORS = (OSError, ValueError, tskit.FileFormatError, tskit.LibraryError)
except ImportError:
    tskit = None  # Plan inspection and unrecorded runs need only the standard library.


def tables(path):
    return raw_tables(tskit.load(path))


def tree_difference(expected, actual):
    for name in ("nodes", "edges", "sites", "mutations", "individuals", "populations", "migrations"):
        a, b = getattr(expected, name), getattr(actual, name)
        if not a.equals(b):
            if a.num_rows != b.num_rows:
                return f"{name} row count differs, stock {a.num_rows} GPU {b.num_rows}"
            message = f"{name} content differs at equal row count {a.num_rows}"
            if name == "individuals" and a.num_rows and a.location.size == b.location.size == 3 * a.num_rows:
                # Stock writes all three coordinates even in 2D. Expose
                # differences on unused axes without relaxing equality.
                import numpy as np
                ends = np.arange(a.num_rows + 1) * 3
                if np.array_equal(a.location_offset, ends) and np.array_equal(b.location_offset, ends):
                    diff = a.location.view(np.uint64) != b.location.view(np.uint64)
                    x, y, z = diff.reshape(-1, 3).sum(axis=0)
                    message += f" (location differences X={x}, Y={y}, Z={z})"
            return message
    return "Tree sequence metadata or sequence length differs"


def first_difference(a, b):
    offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    start = max(0, offset - 35)
    return (f"line {a.count(chr(10), 0, offset)+1} offset {offset} "
            f"stock {a[start:offset+45]!r} GPU {b[start:offset+45]!r}")


BATCH_FIELDS = ("ordinary_gpu_fitness", "partial_batches", "min_active", "max_active", "max_candidates")
GRID_FIELDS = ("gpu_density_grids", "gpu_mate_grids", "spatial_steps", "spatial_restores",
               "spatial_simplified", "spatial_compactions")


def fitness_batches(stderr):
    """Return (tick, individuals presented, phenotypes actually recomputed)."""
    return [tuple(map(int, row)) for row in
            re.findall(r"^FITNESS_BATCH (\d+) (\d+) (\d+)$", stderr, re.M)]


def spatial_grids(stderr):
    return [(kind, int(size)) for kind, size in
            re.findall(r"^SPATIAL_GRID (counts|nearest) (\d+)$", stderr, re.M)]


def grid_coverage(candidates, stderr, mate_ticks=None):
    """The periodic model evaluates adults first, then adults and their offspring."""
    grids = iter(spatial_grids(stderr))
    for tick, n in candidates:
        if n <= 1:
            continue
        if tick > 1 and (mate_ticks is None or tick in mate_ticks):
            kind, adults = next(grids, (None, 0))
            # Each adult produces at most one child. Isolated adults skip reproduction.
            if kind != "nearest" or not adults <= n <= 2 * adults:
                return f"Expected a CUDA mate grid at tick {tick} for {n} candidates"
        if next(grids, None) != ("counts", n):
            return f"Expected a CUDA density grid at tick {tick} for {n} candidates"
    if next(grids, None) is not None:
        return "Unexpected extra CUDA grid after the last density query"
    return ""


def counters(stderr, *, nonwf=False):
    counts = re.findall(r"^WF_SIMPLIFY (\d+) (\d+)$", stderr, re.M)
    records = re.findall(r"^WF_RECORDS (\d+) ", stderr, re.M)
    trees = dict(resident_simplified=int(records[-1]) if records else 0,
                 gpu_simplified=int(counts[-1][0]) if counts else 0,
                 simplified=int(counts[-1][1]) if counts else 0)
    if nonwf:
        grids = Counter(kind for kind, _ in spatial_grids(stderr))
        if grids:
            trees.update(gpu_density_grids=grids["counts"], gpu_mate_grids=grids["nearest"],
                         spatial_steps=stderr.count("SPATIAL_STEP "),
                         spatial_restores=stderr.count("SPATIAL_RESTORE "),
                         spatial_simplified=stderr.count("SPATIAL_RECORDS "),
                         spatial_compactions=stderr.count("SPATIAL_COMPACT "))
        # The default marker is sampled. Only an explicit trace provides totals.
        batches = fitness_batches(stderr)
        if batches:
            active = [a for _, _, a in batches]
            trees.update(ordinary_gpu_fitness=len(batches),
                         partial_batches=sum(a < n for _, n, a in batches),
                         min_active=min(active), max_active=max(active),
                         max_candidates=max(n for _, n, _ in batches))
        first = re.search(r"^GPU 1 tick (\d+) entries ", stderr, re.M)
        declined = re.search(r"^FITNESS_DECLINED (\d+) ", stderr, re.M)
        return dict(first_gpu_fitness_tick=int(first[1]) if first else None,
                    first_declined_tick=int(declined[1]) if declined else None,
                    gpu_edge_sorts=len(re.findall(r"^TREE_TIME sort ", stderr, re.M)), **trees)
    stats = wf_loop.report(stderr)
    return dict(steps=stats.resident_steps, verified=stats.verified_generations,
                ordinary_gpu_fitness=stats.seed_fitness_batches,
                entries=stats.entries_to_loop, longest=stats.longest_residency,
                graph=stats.longest_graph, fixed=stats.fixations, serial=stats.serial_alias,
                **trees)


def spatial_observations(samples, stdout):
    """Require one in-bounds XY pair per survivor and exercise periodic dispersal."""
    snapshots = re.findall(r"^XY (\d+) (.+)$", stdout, re.M)
    if [int(t) for t, _ in snapshots] != [s[0] for s in samples]:
        raise ValueError("Missing spatial observations")
    for (tick, total, _, _), (_, values) in zip(samples, snapshots):
        coords = list(map(float, values.split()))
        if len(coords) != 2 * total:
            raise ValueError(f"Expected {total} XY pairs at tick {tick}")
        if not all(0.0 <= x <= 1.0 for x in coords):
            raise ValueError(f"Position outside the unit square at tick {tick}")
        for axis in (coords[::2], coords[1::2]):
            if total > 1 and min(axis) == max(axis):
                raise ValueError(f"No variation along a spatial axis at tick {tick}")
    wrapped = re.findall(r"^WRAPPED_BIRTHS (\d+)$", stdout, re.M)
    if len(wrapped) != 1 or not int(wrapped[0]):
        raise ValueError("No observed births across a periodic boundary")
    return dict(xy_positions=sum(s[1] for s in samples), wrapped_births=int(wrapped[0]))


def size_observations(stdout, label):
    return [tuple(map(int, row)) for row in re.findall(rf"^{label} (\d+) (\d+)$", stdout, re.M)]


def observations(trial, stdout):
    """Validate the demographic events independently of matching stdout."""
    if trial.scenario == "bounded":
        states = size_observations(stdout, "STATE")
        if [t for t, _ in states] != [7, trial.case.ticks] or min(n for _, n in states) < 4096:
            raise ValueError("Expected two large survivor cohorts across the mid-run handoff")
        return dict(min_survivors=min(n for _, n in states), max_survivors=max(n for _, n in states))
    if trial.sex_path:
        sex_cases.check_censuses(stdout)
    ticks = [24, 50, 86, trial.case.ticks if trial.is_nonwf else trial.case.ticks + 1]
    if trial.is_nonwf:
        if trial.case.family == sex_cases.DISTANCE_PROBE:
            ticks = [trial.case.ticks]
        candidates = re.findall(r"^CANDIDATES (\d+) (\d+)$", stdout, re.M)
        if [int(t) for t, size in candidates] != list(range(1, trial.case.ticks + 1)):
            raise ValueError("Missing pre-selection population counts")
        samples = [tuple(map(int, row)) for row in
                   re.findall(r"^SURVIVORS (\d+) (\d+) (\d+) (\d+)$", stdout, re.M)]
        if [s[0] for s in samples] != ticks:
            raise ValueError("Missing survivor observations")
        if not any(0 < young < total and age > 0 for _, total, young, age in samples):
            raise ValueError("No simultaneous newborn and older survivors")
        matching = sum(int(size) == trial.n for t, size in candidates)
        if trial.case.family == "fixed_cohort" and matching != trial.case.ticks:
            raise ValueError("The fixed pre-selection cohort changed size")
        result = dict(matching_size_ticks=matching,
                      min_survivors=min(s[1] for s in samples), max_survivors=max(s[1] for s in samples),
                      oldest_age=max(s[3] for s in samples))
        if trial.scenario == "spatial":
            result.update(spatial_observations(samples, stdout))
        return result
    if trial.scenario == "fluctuating":
        targets = size_observations(stdout, "TARGET")
        if ([t for t, _ in targets] != list(range(1, 33)) or targets[0][1] != trial.n
                or any(n == m for (_, n), (_, m) in zip(targets, targets[1:]))
                or targets != size_observations(stdout, "SIZE")):
            raise ValueError("Missing or incorrect random population sizes")
        return {}
    if trial.scenario == "runtime":
        expected = [(RESIZE_PERIOD * (i + 1) + 1, n) for i, n in enumerate(RESIZE_PATHS[trial.index])]
        observed = size_observations(stdout, "COHORT")
        if observed != expected:
            raise ValueError(f"Expected cohorts {expected}, saw {observed}")
        return {}
    if trial.scenario not in MULTI_DEMES:
        return {}
    count = MULTI_DEMES[trial.scenario]
    parts = re.split(r"^SNAP (\d+)$", stdout, flags=re.M)
    if list(map(int, parts[1::2])) != ticks:
        raise ValueError("Missing deme observations")
    totals = Counter()
    for tick, part in zip(ticks, parts[2::2]):
        rows = [tuple(map(int, row)) for row in re.findall(r"^DEME (\d+) (\d+) (\d+)$", part, re.M)]
        sizes = [trial.n] * count
        if count == 4 and tick == 86:
            sizes[2:] = [trial.n // 2 if trial.n > 1 else 2] * 2
        if [(p, size) for p, size, migrants in rows] != list(enumerate(sizes, 1)):
            raise ValueError(f"Expected deme sizes {sizes} at tick {tick}, got {rows}")
        for p, size, migrants in rows:
            totals[f"migrants_p{p}"] += migrants
            if count == 5 and tick == 86 and p == 2:
                totals["pulse_migrants_p2"] = migrants
    return totals


def coverage(trial, mode, record, result, stderr, *, legacy=False, stdout=None):
    case = trial.case
    if trial.scenario == "bounded":
        steps = [int(t) for t in re.findall(r"^SPATIAL_BOUNDED (\d+) ", stderr, re.M)]
        if trial.spatial_path == "fallback":
            if steps:
                return "Unexpected resident execution of an unsupported callback"
            return "" if "SPATIAL_RANGES " in stderr else "Missing ordered range queries during fallback"
        restores = [int(t) for t in re.findall(r"^SPATIAL_RESTORE (\d+) ", stderr, re.M)]
        if steps != list(range(1, case.ticks + 1)) or restores != [7, case.ticks]:
            return f"Expected bounded execution with two handoffs, got steps {steps}, restores {restores}"
        if case.family == "retry_movement" and mode == "fast" and "SPATIAL_RETRY_MOVEMENT " not in stderr:
            return "Missing forced movement retry"
        if ("SPATIAL_BROODS " in stderr) != (mode == "fast"):
            return "Unexpected source for the brood draws"
        return ""
    if trial.is_nonwf:
        if result["first_gpu_fitness_tick"] != 1:
            return "Missing initial CUDA fitness batch at the target size"
        if record and not result["simplified"]:
            return "Missing tree simplification diagnostics"
        if not legacy and stdout is not None:
            expected = [tuple(map(int, row)) for row in re.findall(r"^CANDIDATES (\d+) (\d+)$", stdout, re.M)]
            batches = fitness_batches(stderr)
            if len(batches) != case.ticks or len(expected) != case.ticks:
                return f"Expected CUDA fitness on all {case.ticks} ticks, saw {len(batches)} batches"
            for (tick, n), (observed, count, active) in zip(expected, batches):
                if (tick, n) != (observed, count) or not 0 < active <= count:
                    return f"Expected tick {tick} and {n} candidates, saw tick {observed}, {active} of {count}"
                if trial.scenario == "invalidate" and tick > 1:
                    recompute = n // 2 + (-2 if record else 2)
                    if active != recompute:
                        return f"Expected {recompute} active phenotypes at tick {tick}, saw {active}"
            if trial.scenario == "spatial":
                steps = [int(t) for t in re.findall(r"^SPATIAL_STEP (\d+) ", stderr, re.M)]
                restored = [int(t) for t in re.findall(r"^SPATIAL_RESTORE (\d+) ", stderr, re.M)]
                # Constrained nearest-male queries are executed by stock
                # whenever the resident loop declines the callback.
                problem = grid_coverage(expected, stderr, set(steps) if trial.sex_path else None)
                if problem or not trial.spatial_path:
                    return problem
                if trial.sex_path:
                    problem = sex_cases.spatial_coverage(trial, mode, steps, restored, stderr)
                    if problem:
                        return problem
                if steps != sorted(set(steps)) or any(t < 2 or t > case.ticks for t in steps):
                    return "Duplicate, unordered or out-of-range resident tick"
                if trial.spatial_path == "resident":
                    if steps != list(range(2, case.ticks + 1)) or any(t < case.ticks for t in restored):
                        return f"Expected continuous spatial execution, {len(steps)} steps, restores {restored}"
                    if mode == "audit" and not restored:
                        return "Missing final spatial audit restore"
                    if record and not result.get("spatial_simplified"):
                        return "No resident spatial simplification"
                elif trial.spatial_path == "remember" and record:
                    if steps != list(range(2, 30)) or restored != [29]:
                        return "Expected a host handoff at the remembered sample on tick 29"
                elif trial.spatial_path in ("resume", "remember"):
                    if not steps or not any(t < steps[-1] for t in restored):
                        return "Missing a spatial restore followed by resumed GPU execution"
                elif trial.spatial_path == "fallback" and steps:
                    return "Unexpected resident execution of an unsupported callback"
        return ""
    steps = result["steps"]
    if result["verified"] != (steps if mode == "audit" else 0):
        return "Incomplete resident audit"
    if trial.sex_path:
        return sex_cases.wf_coverage(trial, result, stderr, record, mode)
    if trial.scenario in ("runtime", "fluctuating"):
        if trial.scenario == "fluctuating":
            # The last first() observation at tick 33 invalidates the
            # parent map once more, then the final size remains resident.
            targets = size_observations(stdout, "TARGET")
            if len(targets) != 32:
                return "Missing random population sizes"
            last = targets[-1][1]
            batches = targets + [(33, last)]
            expected = [(34, last)]
        else:
            # One ordinary seed batch starts each constant-size interval.
            sizes = RESIZE_PATHS[trial.index]
            batches = [(RESIZE_PERIOD * i + 1, n) for i, n in enumerate(sizes)]
            expected = [(tick + 1, n) for tick, n in batches]
        starts = size_observations(stderr, "WF_COHORT")
        # Ignore a trailing batch after simulationFinished() in the
        # final first() block. It follows the observed generations.
        seeds = [row for row in fitness_batches(stderr) if row[0] <= case.ticks]
        if seeds != [(tick, n, n) for tick, n in batches]:
            return f"Expected full CUDA batches at {batches}, saw {seeds}"
        if starts != expected or steps != case.ticks - len(batches):
            return f"Expected resident cohorts {expected}, saw {starts} and {steps} resident steps"
    elif trial.scenario in ("two", "mixed") or trial.scenario in MULTI_DEMES:
        count = MULTI_DEMES.get(trial.scenario, 2)
        if legacy:
            # The archived per-N binaries skipped resized demes.
            missed = {"mixed": 97, "four": 2 * 36}.get(trial.scenario, 0)
            expected = count * case.ticks - missed
            if steps or result["ordinary_gpu_fitness"] != expected:
                return f"Expected {expected} CUDA fitness batches and no resident steps"
        else:
            # Tick one seeds the samplers. Observations hand off the live
            # population, then the next reproduction can resume immediately.
            totals = re.findall(r"^WF_DEMES (\d+) (\d+) (\d+) (\d+)$", stderr, re.M)
            resized = {"mixed": 3, "four": 2}.get(trial.scenario, 0)
            if steps != case.ticks - 1 or result["ordinary_gpu_fitness"] != count or len(totals) != 1:
                return f"Expected {count} seed fitness batches and {case.ticks - 1} resident generations"
            done, changes, migrating, births = map(int, totals[0])
            if done not in (steps, steps + 1) or migrating != done or changes != resized or births < count * done:
                return f"Incomplete migration or size changes {totals}"
    elif case.family == "split":
        # The five first() observations bracket the split and removal.
        samples = [int(x) for x in re.findall(r"^WF_LOOP (\d+) ", stderr, re.M)]
        if legacy:
            if (samples != [22, 22, 22, 22, 22 + case.ticks - 87] or result["entries"] != 2 or
                    result["ordinary_gpu_fitness"] != 127):
                return f"Expected residency only before and after migration, saw {samples}"
        elif (samples != [22, 47, 83, 83, case.ticks - 4] or result["ordinary_gpu_fitness"] != 5 or
              not re.search(rf"^WF_DEMES 61 0 61 {122 * trial.n}$", stderr, re.M)):
            return f"Expected 61 migrating generations between split and removal, saw {samples}"
    elif trial.scenario == "short":
        if steps != 156:
            return f"Expected 156 resident generations, saw {steps}"
    elif trial.scenario == "benchmark":
        report = wf_loop.report(stderr)
        if (steps != case.ticks - 1 or report.entries_to_loop != 1 or not report.graph_launches or
                report.seed_fitness_batches + report.resident_fitness_batches != case.ticks):
            return f"Interrupted benchmark loop {report}"
        if record and not (result["resident_simplified"] and result["gpu_simplified"]):
            return "Expected resident tree simplification"
    elif not steps:
        return "No resident steps"
    return ""


def intermediate_trees(case):
    return ("middle.trees",) if case.family in ("deme_neutral_chr21", "deme_neutral_split_prefix") else ()


def invoke(args, gpu, trial, record, mode, path):
    path.mkdir()
    case = trial.case
    stock = mode == "stock"
    audit = mode == "audit"
    env = ({k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")} if stock
           else wf_loop.environment(check=audit, check_trees=audit, depth=case.depth,
                                    tree_timing=trial.is_nonwf or case.family == "deme_neutral_deep",
                                    trace_batches=trial.is_nonwf or bool(trial.sex_path) or
                                    trial.scenario in ("runtime", "fluctuating")))
    if not stock and trial.is_nonwf:
        env["SLIM_GPU_TRACE_FALLBACK"] = "1"
    if mode == "fast" and case.family == "retry_movement":
        env["SLIM_GPU_TEST_MOVEMENT_RETRY"] = "1"
    if audit and trial.spatial_path:
        # Keep this suite on the device through each independent tskit
        # cross-check. Replay every gamete and displacement in stock order.
        env["SLIM_GPU_HOST_SPATIAL_DRAWS"] = "1"
        env["SLIM_GPU_FLUSH_ON_EXIT"] = "1"
    elif audit and (trial.is_nonwf or (getattr(args, "legacy_builds", False) and
                    (trial.scenario in ("two", "mixed") or trial.scenario in MULTI_DEMES))):
        # Ordinary phenotype verification disables resident reproduction.
        # Current WF builds use the resident scalar audit above instead.
        env["SLIM_GPU_VERIFY"] = "1"
    cmd = ["taskset", "-c", str(args.cpu), args.stock if stock else gpu, *trial.arguments(record)]
    script = trial.stock_script if stock else case.script
    try:
        run, _ = stock_cache.run(args, cmd, script, env, stock=stock, cwd=path, trees=record,
                                 timeout=args.timeout, legacy=trial.archive, extra_trees=intermediate_trees(case),
                                 complete=lambda proc: not issue(proc, trial))
    except subprocess.TimeoutExpired as exc:
        run = subprocess.CompletedProcess(cmd, None, (exc.stdout or b"").decode(errors="replace"),
                                          (exc.stderr or b"").decode(errors="replace"))
    return run


def issue(run, trial):
    if run.returncode is None:
        return "timeout"
    if run.returncode < 0:
        return f"signal_{-run.returncode}"
    if run.returncode:
        return f"exit_{run.returncode}"
    # Preserve the exact scripts used for the published references.
    if trial.scenario == "short":
        if "#OUT: 160 160 A\n" not in run.stdout or len(run.stdout.rstrip().rsplit("\n", 1)[-1].split()) != 64:
            return "incomplete"
    elif trial.scenario == "benchmark":
        tail = run.stdout.rstrip().rsplit("\n", 3)
        if (len(tail) != 4 or not re.fullmatch(r"END \d+ \d+", tail[-3]) or
                len(tail[-2].split()) != trial.n or len(tail[-1].split()) != 16):
            return "incomplete"
    elif run.stdout.rstrip().rsplit("\n", 1)[-1] != "COMPLETE":
        return "incomplete"
    return ""


def save_failure(path, root, trial, runs, row, detail):
    case = trial.case
    dest = root / "failures" / f"{trial.name}-r{row['record']}-{row['mode']}"
    dest.mkdir(parents=True)
    (dest / "model.slim").write_text(case.script)
    if trial.padded:
        (dest / "stock.slim").write_text(trial.stock_script)
    info = dict(row, defines=case.defines, arguments=trial.arguments(row["record"]), detail=detail)
    (dest / "failure.json").write_text(json.dumps(info, indent=2) + "\n")
    for mode, run in runs.items():
        (dest / f"{mode}.stdout").write_text(run.stdout)
        (dest / f"{mode}.stderr").write_text(run.stderr)
        tree = path / mode / "final.trees"
        if tree.is_file():
            shutil.copyfile(tree, dest / f"{mode}.trees")
        for name in intermediate_trees(case):
            if (path / mode / name).is_file():
                shutil.copyfile(path / mode / name, dest / f"{mode}.{name}")
    print(dest, row["result"], detail[:240], flush=True)


def compare(args, gpu, trial, record, directory):
    case = trial.case
    row = dict(N=trial.n, case=trial.index, family=case.family, seed=case.seed, record=int(record),
               depth=case.depth, ticks=case.ticks, mode="stock", master=trial.master,
               scenario=trial.scenario, case_id=trial.name, stock_padding=int(trial.padded))
    try:
        ref = invoke(args, gpu, trial, record, "stock", directory / "stock")
    except (OSError, ValueError) as exc:
        # An inaccessible reference or corrupted archive is a setup error.
        # Report the specific case and stop before starting more processes.
        row["result"] = "stock_error"
        save_failure(directory, args.out, trial, {}, row, str(exc))
        yield row
        return
    failed = issue(ref, trial)
    if failed:
        row["result"] = "stock_" + failed
        save_failure(directory, args.out, trial, {"stock": ref}, row, ref.stderr[-600:])
        yield row
        return
    try:
        row.update(observations(trial, ref.stdout))
    except ValueError as exc:
        row["result"] = "stock_coverage"
        save_failure(directory, args.out, trial, {"stock": ref}, row, str(exc))
        yield row
        return
    if record:
        try:
            expected = {name: tables(directory / "stock" / name)
                        for name in (*intermediate_trees(case), "final.trees")}
            if case.family == sex_cases.DISTANCE_PROBE:
                # The full table comparison below requires every one of
                # the same locations and parent links in the GPU result.
                row.update(sex_cases.distances(directory / "stock/final.trees", trial.n))
        except TREE_ERRORS as exc:
            row["result"] = "stock_invalid_trees"
            save_failure(directory, args.out, trial, {"stock": ref}, row, str(exc))
            yield row
            return
    row["stdout_sha256"] = hashlib.sha256(ref.stdout.encode()).hexdigest()
    for mode in trial.modes(args.mode):
        run = invoke(args, gpu, trial, record, mode, directory / mode)
        result = dict(row, mode=mode)
        failed = issue(run, trial)
        detail = run.stderr[-600:]
        if failed:
            failed = "gpu_" + failed
        else:
            try:
                result.update(counters(run.stderr, nonwf=trial.is_nonwf))
            except (TypeError, ValueError) as exc:
                failed, detail = "missing_report", str(exc)
            if ref.stdout != run.stdout:
                failed, detail = "stdout", first_difference(ref.stdout, run.stdout)
            elif record:
                try:
                    for name, reference in expected.items():
                        actual = tables(directory / mode / name)
                        if not reference.equals(actual, ignore_provenance=True):
                            failed, detail = "trees", f"{name}: {tree_difference(reference, actual)}"
                            break
                        if not same_edge_indexes(reference, actual):
                            failed, detail = "trees", f"{name}: edge indexes differ"
                            break
                except TREE_ERRORS as exc:
                    failed, detail = "invalid_trees", str(exc)
            if not failed:
                legacy = getattr(args, "legacy_builds", False)
                problem = coverage(trial, mode, record, result, run.stderr, legacy=legacy, stdout=ref.stdout)
                if problem:
                    failed, detail = "coverage", problem
        result["result"] = failed or "ok"
        if failed:
            save_failure(directory, args.out, trial, {"stock": ref, mode: run}, result, detail)
        yield result


def select_trials(parser, args):
    if args.population is not None:
        if len(set(args.population)) != len(args.population) or not all(n > 0 for n in args.population):
            parser.error("Population sizes must be positive and distinct")
    if args.suite:
        if any(value is not None for value in (args.seed, args.start, args.cases, args.scenario, args.steps)):
            parser.error("Use --population or --only to filter a fixed suite. Omit --suite for custom models.")
        trials = list(wf_suites.suite(args.suite))
        if args.population:
            missing = set(args.population) - {trial.n for trial in trials}
            if missing:
                parser.error(f"Sizes absent from {args.suite}: {sorted(missing)}")
            trials = [trial for trial in trials if trial.n in args.population]
        if args.only:
            trials = [trial for trial in trials if trial.name == args.only]
            if not trials:
                parser.error(f"No matching case in this selection: {args.only}")
        return trials

    if args.only:
        parser.error("Use --only with a named suite")
    args.scenario = args.scenario or "resident"
    if args.population is None:
        args.population = [100 if args.scenario == "resident" else 1000]
    if args.scenario == "resident" and args.steps is not None:
        parser.error("The resident generator chooses a duration for each model")
    if args.steps is None:
        args.steps = 140
    minimum = {"mixed": 99, "split": 88}.get(args.scenario, 87)
    if args.steps < minimum:
        parser.error(f"Use at least {minimum} ticks to finish the {args.scenario} observations")
    args.seed = 7301 if args.seed is None else args.seed
    args.start = 0 if args.start is None else args.start
    args.cases = 16 if args.cases is None else args.cases
    if args.cases < 1 or args.start < 0:
        parser.error("Use a positive case count and nonnegative start")
    return [wf_suites.randomized(args.scenario, n, args.seed, i, args.steps)
            for i in range(args.start, args.start + args.cases) for n in args.population]


def main(argv=None):
    start_time = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path, nargs="?", help="serial stock executable")
    parser.add_argument("gpu", type=Path, nargs="?", help="one slim_gpu executable for all sizes, or a legacy <N>/slim_gpu directory")
    parser.add_argument("out", type=Path, nargs="?", help="new directory for results and failure artifacts")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--suite", choices=(*wf_suites.SUITES, "recipes", "recipes-fast", "recipes-standard",
                                            "stdpopsim", "stdpopsim-fast", "stdpopsim-standard"),
                        help="WF and spatial models, manual recipes or the stdpopsim catalog")
    preset.add_argument("--fast", dest="suite", action="store_const", const="fast",
                        help="12 diverse short comparisons at N=1000, equivalent to --suite fast")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--list", action="store_true", help="show the plan without running SLiM or requiring binaries")
    preview.add_argument("--list-sizes", action="store_true", help="print just the population sizes in the plan")
    parser.add_argument("--only", metavar="CASE_ID", help="select a case ID, or comma-separated IDs in catalog suites")
    parser.add_argument("--population", type=int, nargs="+", help="diploids per deme or size filter for --suite")
    parser.add_argument("--cpu", type=int, help="CPU for both binaries (default first available)")
    parser.add_argument("--mode", choices=["both", "fast", "audit"],
                        help="GPU execution mode, fast disables internal audits without reducing the model set")
    parser.add_argument("--record", choices=["both", "off", "on"],
                        help="override the recording settings in the plan")
    parser.add_argument("--timeout", type=int,
                        help="seconds per process (WF default 120, full 1800, catalogs use longer limits)")
    custom = parser.add_argument_group("custom models without --suite")
    custom.add_argument("--seed", type=int, help="generator seed (default 7301), or catalog seed (default 41)")
    custom.add_argument("--start", type=int, help="first case index (default 0)")
    custom.add_argument("--cases", type=int, help="case count per population (default 16)")
    custom.add_argument("--scenario", choices=("resident", *wf_suites.HISTORIES, *MULTI_DEMES, *NONWF),
                        help="single deme (default), migrating demes, or nonWF with or without 2D space")
    custom.add_argument("--steps", type=int, help="duration of demographic models in ticks (default 140)")
    stock_cache.add_options(parser, incremental=True)
    recipes = parser.add_argument_group("manual examples with --suite recipes")
    recipes.add_argument("--recipe-data", type=Path, help="directory prepared by recipe_inputs.py")
    recipes.add_argument("--recipe-headless", action="store_true", help="skip unguarded SLiMgui plotting calls")
    recipes.add_argument("--recipe-extended", action="store_true", help="run 18.1 for 20000 ticks for 18.2's single-root assertion")
    recipes.add_argument("--recipe-state", action="store_true",
                         help="instrument selected SLiM recipes for terminal populations and random draws")
    recipes.add_argument("--recipe-fixed-runs", action="store_true",
                         help="disable timing-based mutation-run tuning in initializeTrait() models")
    catalog = parser.add_argument_group("stdpopsim catalog settings")
    catalog.add_argument("--stdpopsim-scale", type=int, help="override each model's SLiM rescaling factor")
    catalog.add_argument("--stdpopsim-length", type=int, help="override the contig length in bases")
    catalog.add_argument("--stdpopsim-burn-in", type=float, help="override the burn-in in units of N generations")
    args = parser.parse_args(argv)
    is_stdpopsim = (args.suite or "").startswith("stdpopsim")
    if not is_stdpopsim and any(v is not None for v in
                                (args.stdpopsim_scale, args.stdpopsim_length, args.stdpopsim_burn_in)):
        parser.error("Use --stdpopsim-* options with a stdpopsim suite")
    if args.suite in ("recipes", "recipes-fast", "recipes-standard"):
        import recipe_suite
        return recipe_suite.main(parser, args)
    if args.recipe_data or args.recipe_headless or args.recipe_extended or args.recipe_state or args.recipe_fixed_runs:
        parser.error("Use --recipe-* options with --suite recipes")
    if is_stdpopsim:
        import stdpopsim_suite
        return stdpopsim_suite.main(parser, args)
    trials = select_trials(parser, args)
    populations = sorted({trial.n for trial in trials})
    if args.list_sizes:
        print(*populations)
        return 0
    if args.mode is None:
        args.mode = "fast" if args.suite == "fast" else "both"
    plan = Counter()
    references = 0
    recorded = 0
    for trial in trials:
        records = trial.records(args.record)
        modes = trial.modes(args.mode)
        references += len(records)
        recorded += sum(records) * len(modes)
        plan["padded" if trial.padded else "same_settings"] += len(records) * len(modes)
    planned = dict(stock_runs=references, same_settings=plan["same_settings"],
                   padded=plan["padded"], recorded_comparisons=recorded)
    print("Population sizes", *populations)
    print("Planned", planned, flush=True)
    if args.list:
        print("Models", dict(Counter(trial.case.family for trial in trials)))
        print("case_id family record mode")
        try:
            for trial in trials:
                recordings = ",".join("on" if r else "off" for r in trial.records(args.record))
                print(trial.name, trial.case.family, recordings, ",".join(trial.modes(args.mode)))
        except BrokenPipeError:
            return 0  # A reader such as head finished early.
        return 0

    if not (args.stock and args.gpu and args.out):
        parser.error("Supply STOCK GPU OUT, or use --list to inspect the plan")
    if recorded and tskit is None:
        parser.error("Install Python tskit to compare tree tables, or use --record off")
    if not hasattr(os, "sched_getaffinity") or not shutil.which("taskset"):
        parser.error("Running simulations requires Linux with taskset")
    available = os.sched_getaffinity(0)
    if args.cpu is None:
        args.cpu = min(available)
    if args.cpu not in available:
        parser.error("CPU unavailable to this process")
    if args.timeout is None:
        args.timeout = 1800 if args.suite == "full" else 120
    if args.timeout < 1:
        parser.error("Use a positive timeout")
    args.stock = args.stock.resolve()
    args.legacy_builds = args.gpu.is_dir()
    if args.legacy_builds and args.suite == "runtime":
        parser.error("The runtime suite requires one slim_gpu executable for all sizes")
    builds = {n: (args.gpu / str(n) / "slim_gpu" if args.gpu.is_dir() else args.gpu).resolve()
              for n in populations}
    for path in [args.stock, *set(builds.values())]:
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"Missing executable {path}")
    digests = {path: stock_cache.digest(path) for path in set(builds.values())}
    metadata = dict(vars(args), population=populations, gpu_device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    stock_sha256=stock_cache.digest(args.stock), tskit_version=getattr(tskit, "__version__", None),
                    gpu_sha256={n: digests[path] for n, path in builds.items()}, planned=planned)
    if metadata["stock_sha256"] in metadata["gpu_sha256"].values():
        parser.error("Use an independent serial stock binary as the reference")
    if args.out.exists():
        parser.error(f"Choose a new output directory, {args.out} exists")
    args.out.mkdir(parents=True)
    print("Results", args.out.resolve(), flush=True)
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    fields = ("case_id master scenario N case family seed record depth ticks mode result stock_padding "
              "steps verified entries longest graph fixed serial resident_simplified gpu_simplified "
              "simplified stdout_sha256 ordinary_gpu_fitness").split()
    if any(t.scenario in MULTI_DEMES for t in trials):
        fields.extend("migrants_p1 migrants_p2 migrants_p3 migrants_p4 migrants_p5 pulse_migrants_p2".split())
    if any(t.is_nonwf for t in trials):
        fields.extend(BATCH_FIELDS[1:])
        fields.extend(("matching_size_ticks min_survivors max_survivors oldest_age "
                       "first_gpu_fitness_tick first_declined_tick gpu_edge_sorts").split())
    if any(t.scenario in ("spatial", "bounded") for t in trials):
        fields.extend(("xy_positions", "wrapped_births", *GRID_FIELDS))
    if any(t.case.family == sex_cases.DISTANCE_PROBE for t in trials):
        fields.extend(sex_cases.DISTANCE_FIELDS)
    counts = Counter()
    passed = Counter()
    with (args.out / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fields, lineterminator="\n")
        writer.writeheader()
        for i, trial in enumerate(trials, 1):
            for record in trial.records(args.record):
                with tempfile.TemporaryDirectory() as tmp:
                    for row in compare(args, builds[trial.n], trial, record, Path(tmp)):
                        counts[row["result"]] += 1
                        if row["result"] == "ok":
                            passed["padded" if trial.padded else "same_settings"] += 1
                        writer.writerow(row)
                        out.flush()
                if counts["stock_error"]:
                    break
            if counts["stock_error"]:
                break
            if i % 8 == 0:
                print(f"Through model {i}/{len(trials)}", dict(counts), flush=True)
    success = counts["ok"] == sum(plan.values()) and set(counts) == {"ok"}
    summary = dict(success=success, planned=planned, passed=dict(passed), results=dict(counts),
                   elapsed_s=round(time.perf_counter() - start_time, 3))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Final", summary)
    return int(not success)


if __name__ == "__main__":
    try:
        status = main()
        sys.stdout.flush()
    except BrokenPipeError:
        # Plan listings are often piped to head.
        if "--list" not in sys.argv:
            raise
        sys.stdout = None
        status = 0
    raise SystemExit(status)
