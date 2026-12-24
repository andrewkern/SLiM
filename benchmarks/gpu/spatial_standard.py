#!/usr/bin/env python3
"""Time a bounded set of kr-colab/spatial_sims_standard models on two serial SLiM builds."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/gpu"))
import catalog_common
import recipe_suite
import stock_cache

REVISION = "011c968cc75bfc1c1f1d3b8c9139f18a4968c848"
# Script, Eidos constants. Keep the model's own output, restart and fixation rules.
MODELS = {
    "minimal": ("minimal.slim", ()),
    "movement": ("adult_movement/adult_movement.slim", ("SV=0.3",)),
    "mate_choice": ("mate_choice/mate_choice.slim", ()),
    "map": ("maps/simple_map.slim", ()),
    "spatial_selection": ("selection/spatial_selection.slim", ("RUNTIME=200",)),
    "nonspatial_selection": ("selection/nonspatial_selection.slim", ("RUNTIME=200",)),
    "monarchs": ("case_studies/monarchs/monarchs.slim", ()),
    "minimal_large": ("minimal.slim", ("WIDTH=50.0", "HEIGHT=50.0")),
}
SCALED = {
    "density_78k": ("minimal.slim", ("WIDTH=125.0", "HEIGHT=125.0", "RUNTIME=1000")),
    "mate_100k": ("mate_choice/mate_choice.slim", ("WIDTH=100.0", "HEIGHT=100.0", "RUNTIME=600")),
    "sweep_50k": ("selection/spatial_selection.slim", ("WIDTH=100.0", "HEIGHT=100.0", "RUNTIME=800")),
    "movement_50k": ("adult_movement/adult_movement.slim",
                     ("WIDTH=100.0", "HEIGHT=100.0", "SV=0.3", "RUNTIME=1000")),
}
MODELS.update(SCALED)
MOSQUITO = {"mosquito": (), "mosquito_58k": ("K=0.006",),
            "mosquito_2000": ("RUNTIME=2000",),
            "mosquito_readback": (), "mosquito_unequal": ("SV=750.0",)}
READBACK = {"mosquito_readback", "mosquito_unequal"}
MODELS["sweep_fecundity"] = ("selection/spatial_selection.slim",
                            ("WIDTH=40.0", "HEIGHT=40.0", "RUNTIME=76", "S_FEC=0.5", "H_FEC=0.8",
                             "S_MOR=0.0", "RESTART=F"))
for name, constants in MOSQUITO.items():
    MODELS[name] = ("case_studies/mosquito/mosquito.slim", constants)
NO_TREES = {"map", "monarchs", *MOSQUITO}
MODELS["pikas_240"] = ("case_studies/pikas/pikas.slim", ())
IMAGES = {"map": "practice_maps/mountain_height.png",
          "pikas_240": "elevation_map.png", **dict.fromkeys(MOSQUITO, "river_greyscale.png")}


def read_source(source, path):
    """Use the same upstream blob even if the caller has local edits."""
    return subprocess.check_output(["git", "-C", source, "show", f"{REVISION}:{path}"])


def observe_spatial_state(script):
    """Force periodic handoffs to Eidos, including an older log row and all pixels."""
    if script.count(b"log.addCycle();") != 1 or script.count(b"RUNTIME late()") != 1:
        raise ValueError("Unexpected setup for the spatial readback test")
    script = script.replace(b"logInterval=1", b"logInterval=4")
    script = script.replace(b"log.addCycle();",
                            b'defineGlobal("TEST_LOG", log); log.addCycle();')
    return script.replace(b"RUNTIME late()", b"""c(26,75) late() {
    catn("READBACK " + community.tick);
    catn(format("%.17g", TEST_LOG.getValue("juveniles_density")));
    catn(p1.individuals.age);
    catn(format("%.17g", p1.individuals.meanParentAge));
    catn(format("%.17g", p1.individuals.spatialPosition));
    catn(format("%.17g", p1.cachedFitness(NULL)));
    catn(format("%.17g", RIVER.mapValue(p1.individuals.spatialPosition)));
    if (community.tick == 75)
        catn(format("%.17g", RIVER.gridValues()));
    catn(format("%.17g", runif(16)));
}
76 late()""")


def prepare(source, name, directory, ticks=None):
    relative, constants = MODELS[name]
    script = Path(relative)
    work = directory / "work"
    work.mkdir(parents=True)
    original = read_source(source, script)
    data = observe_spatial_state(original) if name in READBACK else original
    if ticks and name in SCALED:
        constants = tuple(f"RUNTIME={ticks}" if s.startswith("RUNTIME=") else s
                          for s in constants)
    if ticks and name in MOSQUITO:
        # Preserve the coordinate log schedule even for prefixes shorter than RECORDTIME.
        if data.count(b"RUNTIME late()") != 1:
            raise ValueError("Unexpected mosquito output block")
        data = data.replace(b"RUNTIME late()", f"{ticks} late()".encode())
    if relative.startswith("selection/"):
        if data.count(b".genomes") != 2:
            raise ValueError(f"Unexpected SLiM 4 script {relative}")
        data = data.replace(b".genomes", b".haplosomes")
    if name == "pikas_240":
        # Preserve the 1,400-entry temperature series and all original RNG draws.
        # The unmodified final tick indexes a vector one element past its end.
        end = b"BURNIN + RUNTIME late()"
        if data.count(end) != 1:
            raise ValueError("Unexpected pika output block")
        data = data.replace(end, f"BURNIN + {ticks or 240} late()".encode())
    (work / script.name).write_bytes(data)
    if name in IMAGES:
        image = IMAGES[name]
        (work / image).parent.mkdir(exist_ok=True)
        (work / image).write_bytes(read_source(source, script.parent / image))
    inputs = {str(p.relative_to(work)): stock_cache.digest(p)
              for p in work.rglob("*") if p.is_file()}
    return script.name, constants, inputs, hashlib.sha256(original).hexdigest()


def run(args, name, seed, arm, directory):
    script, constants, inputs, digest = prepare(args.source, name, directory, args.ticks)
    binary = args.stock if arm == "stock" else args.gpu
    cmd = [str(binary), "-s", str(seed)]
    for expression in constants:
        cmd.extend(["-d", expression])
    cmd.append(script)
    # Native CLI, without the development launcher's environment.
    env = catalog_common.environment(False)
    for key in ("CUDA_INJECTION64_PATH", "SLIM_CUDA_ACTIVITY"):
        env.pop(key, None)
    if arm != "stock" and args.force_movement_retry:
        env["SLIM_GPU_TEST_MOVEMENT_RETRY"] = "1"
    if arm == "trace":
        env.update(SLIM_GPU_TRACE_BATCHES="1", SLIM_GPU_TRACE_FALLBACK="1")
        if args.activity:
            env.update(CUDA_INJECTION64_PATH=str(args.activity),
                       SLIM_CUDA_ACTIVITY=str(directory / "activity.tsv"))
    info = dict(model=name, arm=arm, seed=seed, cpu=args.cpu,
                device=env.get("CUDA_VISIBLE_DEVICES") if arm != "stock" else None,
                source_sha256=digest, inputs=inputs, command=cmd,
                binary_sha256=stock_cache.digest(binary))
    return catalog_common.launch(directory, info, cmd, env, args.timeout, args.reuse_stock)


def compare(name, seed, folder, runs, ticks=None):
    a, b = folder / "stock", folder / "gpu"
    first = "cached stock" if "reused" in runs.get("stock", {}) else next(iter(runs))
    row = dict(model=name, seed=seed, first=first, stock_s="", gpu_s="", speedup="",
               stdout_exact="", stderr_exact="", files_exact="", trees="", restarts="", result="")
    for arm, run in runs.items():
        row[arm + "_s"] = run["wall_s"]
        if run["returncode"] or run["timeout"]:
            row["result"] = arm + (" timeout" if run["timeout"] else " exit " + str(run["returncode"]))
            return row
    stock, gpu = runs["stock"], runs["gpu"]
    if (stock["inputs"] != gpu["inputs"] or stock["command"][1:] != gpu["command"][1:]
            or stock["malloc_perturb"] != gpu["malloc_perturb"]):
        raise ValueError("Different arguments, inputs or allocator settings")
    out = (a / "stdout").read_bytes()
    row.update(stdout_exact=out == (b / "stdout").read_bytes(),
               stderr_exact=(a / "stderr").read_bytes() == (b / "stderr").read_bytes(),
               restarts=out.count(b"LOST -- RESTARTING"))
    reference = recipe_suite.outputs(a / "work", stock)
    candidate = recipe_suite.outputs(b / "work", gpu)
    exact, _, problem = recipe_suite.compare_files(reference, candidate)
    row.update(files_exact=exact, trees=sum(f.endswith(".trees") for f in reference))
    if name not in NO_TREES and f"out_{seed}.trees" not in reference:
        problem = problem or "missing final trees"
    if name == "pikas_240":
        if f"sim.cycle: {ticks or 240},".encode() not in out or out.count(b"sim.cycle: ") != (ticks or 240):
            problem = "incomplete pika run"
    elif b"End of simulation (" not in out:
        problem = "incomplete or extinct"
    if name in READBACK and (out.count(b"READBACK 26\n") != 1 or out.count(b"READBACK 75\n") != 1):
        problem = "missing spatial readback"
    if not row["stdout_exact"] or not row["stderr_exact"]:
        problem = problem or "different stdout or stderr"
    row["result"] = problem or "ok"
    if not problem:
        row["speedup"] = row["stock_s"] / row["gpu_s"]
    return row


def trace_counts(name, seed, directory, info, activity):
    log = (directory / "stderr").read_bytes()
    status = "ok"
    if info["timeout"] or info["returncode"]:
        status = "timeout" if info["timeout"] else f"exit {info['returncode']}"
    elif b"CUDA unavailable" in log:
        status = "CUDA unavailable"
    # The last WF_SIMPLIFY line gives cumulative counts, also for nonWF.
    reports = re.findall(rb"^WF_SIMPLIFY (\d+) (\d+)$", log, re.M)
    gpu, total = map(int, reports[-1]) if reports else (0, 0)
    counts = dict(model=name, seed=seed, result=status, gpu_simplifications=gpu, simplifications=total)
    for key in ("SPATIAL_STEP", "SPATIAL_GRID", "FITNESS_BATCH", "SPATIAL_BOUNDED",
                "SPATIAL_RANGES", "SPATIAL_BROODS", "SPATIAL_RETRY_MOVEMENT", "SPATIAL_RESTORE"):
        counts[key.lower()] = len(re.findall(b"^" + key.encode() + b" ", log, re.M))
    if activity:
        counts.update(kernel_calls=0, kernel_ns=0, copy_ns=0, copy_bytes=0)
        path = directory / "activity.tsv"
        if status == "ok":
            with path.open() as f:
                data = csv.DictReader(f, delimiter="\t")
                if data.fieldnames != ["duration_ns", "calls", "bytes", "name"]:
                    raise ValueError(f"Invalid CUPTI log {path}")
                for row in data:
                    if row["name"].startswith("Copy"):
                        counts["copy_ns"] += int(row["duration_ns"])
                        counts["copy_bytes"] += int(row["bytes"])
                    else:
                        counts["kernel_ns"] += int(row["duration_ns"])
                        counts["kernel_calls"] += int(row["calls"])
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "stock", "gpu", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(SCALED))
    parser.add_argument("--timeout", type=int, default=600, help="seconds per invocation")
    parser.add_argument("--reuse-stock", type=Path)
    parser.add_argument("--trace", action="store_true", help="separate diagnostic runs, no timing comparison")
    parser.add_argument("--activity", type=Path, help="optional CUPTI collector for --trace")
    parser.add_argument("--force-movement-retry", action="store_true",
                        help="force rejection before committing movement in the mosquito_readback diagnostic")
    parser.add_argument("--ticks", type=int, help="measure a prefix of the scaled or case study runs")
    args = parser.parse_args()
    for key in ("source", "stock", "gpu", "out", "activity", "reuse_stock"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    if args.force_movement_retry and args.models != ["mosquito_readback"]:
        parser.error("Use --force-movement-retry with --models mosquito_readback")
    if args.ticks is not None and READBACK.intersection(args.models):
        parser.error("The spatial readback tests use a fixed 76-tick schedule")
    if args.activity and (not args.trace or not args.activity.is_file()):
        parser.error("Supply a compiled activity collector with --trace")
    if args.ticks is not None and (not 11 <= args.ticks <= 240 or any(
            name not in SCALED and name not in MOSQUITO and name != "pikas_240" for name in args.models)):
        parser.error("Use a prefix of 11..240 ticks with scaled or case study runs")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.models)) != len(args.models):
        parser.error("Use distinct seeds and model names")
    if args.trace and args.reuse_stock:
        parser.error("Diagnostic runs do not use a stock reference")
    if args.out.exists() or args.timeout < 1 or args.cpu not in os.sched_getaffinity(0):
        parser.error("Supply a fresh output directory, allowed CPU and positive timeout")
    if any(not 0 <= seed < (1 << 63) for seed in args.seeds):
        parser.error("Supply nonnegative signed 64-bit seeds")
    for binary in (args.stock, args.gpu):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Missing executable {binary}")
    if not args.trace and any(name not in NO_TREES for name in args.models):
        try:
            import tskit  # noqa: F401
        except ImportError:
            parser.error("Install tskit to compare the recorded tree sequences")
    if args.stock.samefile(args.gpu) or stock_cache.digest(args.stock) == stock_cache.digest(args.gpu):
        parser.error("Use independent binaries")
    if subprocess.run(["git", "-C", args.source, "cat-file", "-e", REVISION]).returncode:
        parser.error(f"Missing spatial_sims_standard revision {REVISION}")
    os.sched_setaffinity(0, {args.cpu})
    args.out.mkdir(parents=True)
    config = dict(vars(args), source_revision=REVISION, gpu_device=os.getenv("CUDA_VISIBLE_DEVICES"))
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    slow = set()
    success = True
    writer = None
    report = args.out / ("trace.csv" if args.trace else "pairs.csv")
    with report.open("w", newline="") as f:
        for i, seed in enumerate(args.seeds):
            for j, name in enumerate(args.models):
                if name in slow:
                    continue
                folder = args.out / "runs" / f"{name}-{seed}"
                order = ("stock", "gpu") if (i+j) % 2 == 0 else ("gpu", "stock")
                runs = {}
                for arm in (("trace",) if args.trace else order):
                    info = run(args, name, seed, arm, folder / arm)
                    runs[arm] = info
                    print(name, seed, arm, round(info["wall_s"], 3), info["returncode"], flush=True)
                    if info["timeout"]:
                        slow.add(name)
                        success = False
                        break
                    if info["returncode"]:
                        success = False
                if args.trace:
                    row = trace_counts(name, seed, folder / "trace", runs["trace"], args.activity)
                    if row["result"] == "ok" and name in READBACK and row["spatial_bounded"] != 76:
                        row["result"] = "incomplete resident coverage"
                    if args.force_movement_retry and row["result"] == "ok" and not row["spatial_retry_movement"]:
                        row["result"] = "no movement retries"
                else:
                    row = compare(name, seed, folder, runs, args.ticks)
                if writer is None:
                    writer = csv.DictWriter(f, row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(row["result"], row.get("speedup", ""), flush=True)
                success &= row["result"] == "ok"
    return int(not success)


if __name__ == "__main__":
    sys.exit(main())
