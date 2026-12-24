"""Time the standard WF, periodic and bounded models with the ordinary SLiM CLI."""
import argparse
import csv
import json
from hashlib import sha256
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / folder) for folder in ("tests/gpu", "benchmarks/gpu")]
import catalog_common
import spatial_benchmark
import spatial_standard
import stock_cache
import tree_compare
from wf_fuzz_models import benchmark_script

SIZES = (100, 1000, 10000, 50000, 75000, 100000, 200000)
BOUNDED = {
    # Display label, founders, ticks. Model inputs live in spatial_standard.py.
    "density_78k": ("Local density", 78125, 1000),
    "mate_100k": ("Mate choice", 100000, 600),
    "movement_50k": ("Adult movement", 50000, 1000),
    "sweep_50k": ("Spatial sweep", 50000, 800),
    "pikas_240": ("Pikas", 66414, 240),
    "mosquito": ("Mosquito", 19320, 1000),
    "mosquito_2000": ("Mosquito, longer run", 19320, 2000),
    "mosquito_58k": ("Mosquito, higher density", 57960, 1000),
}
FIELDS = ("model", "N", "ticks", "record", "seed", "engine", "repeat", "wall_s", "trees", "stdout_sha256")


def scaling(args, model, n, seed, record, directory):
    spatial = model == "periodic"
    if spatial:
        trial = spatial_benchmark.trial_for_size(spatial_benchmark.MODEL.read_text(), n, seed, 140)
        script, options = trial.case.script, trial.arguments(record)
    else:
        script = benchmark_script(5000)
        options = ["-s", str(seed), "-d", f"N={n}", "-d", "RECORD=" + ("T" if record else "F")]
    fields = (model, n, 140 if spatial else 5000, int(record), seed)
    cache = args.cache / ("spatial-scaling" if spatial else "runs")
    archive = SimpleNamespace(save_stock=None, reuse_stock=None, stock_cache=cache)
    env = catalog_common.environment(False)
    # One stock launch suffices for a new reference. Include all consecutive
    # repeats if a previous spatial campaign archived more than one.
    count = 1
    if spatial:
        key = dict(binary=stock_cache.digest(args.stock), arguments=options, script=script, trees=record)
        while (cache / stock_cache.archive_key(dict(key, rep=count+1))).is_dir():
            count += 1
    for engine, repeats, binary in (("stock", range(1, count+1), args.stock), ("gpu", range(1, 4), args.gpu)):
        for rep in repeats:
            work = directory / f"{engine}-{rep}"
            work.mkdir()
            command = ["taskset", "-c", str(args.cpu), binary, *options]
            proc, seconds = stock_cache.run(archive, command, script, env, stock=engine == "stock",
                                             cwd=work, trees=record, rep=rep if spatial else None)
            tree = work / "final.trees"
            if proc.returncode or not proc.stdout or tree.is_file() != record:
                raise RuntimeError(f"Incomplete run {fields} {engine} {rep}\n{proc.stderr[-500:]}")
            if engine == "stock" and rep == 1:
                reference, first_tree = proc, tree
            elif (proc.stdout != reference.stdout or proc.stderr != reference.stderr or
                  (record and not tree_compare.equivalent_trees(first_tree, tree))):
                raise ValueError(f"Output mismatch {fields} {engine} {rep}")
            yield (*fields, engine, rep, f"{seconds:.9f}", int(record), sha256(proc.stdout.encode()).hexdigest())


def bounded(args, model, seed, directory):
    label, n, ticks = BOUNDED[model]
    name = f"{model}-{seed}"
    folder = args.cache / "bounded"
    # The external runner validates cached inputs, arguments, binaries and outputs.
    config = SimpleNamespace(**vars(args), ticks=None, force_movement_retry=False, timeout=3600,
                             reuse_stock=args.bounded_stock)
    if not config.reuse_stock and (folder / "runs" / name / "stock").exists():
        config.reuse_stock = folder
    origin = directory / name if config.reuse_stock else folder / "runs" / name
    ref = spatial_standard.run(config, model, seed, "stock", origin / "stock")
    if ref["returncode"] or ref["timeout"]:
        raise RuntimeError(f"Incomplete reference {name}")
    for rep in range(1, 4):
        work = directory / str(rep) / name
        candidate = spatial_standard.run(config, model, seed, "gpu", work / "gpu")
        # Reuse the validated reference, including large unsimplified trees.
        (work / "stock").symlink_to((origin / "stock").resolve(), target_is_directory=True)
        pair = spatial_standard.compare(model, seed, work, dict(stock=ref, gpu=candidate))
        if pair["result"] != "ok":
            raise ValueError(f"{name} repeat {rep}: {pair['result']}")
        fields = (label, n, ticks, int(bool(pair["trees"])), seed)
        checks = (pair["trees"], ref["files"]["stdout"])
        if rep == 1:
            yield (*fields, "stock", 1, f"{ref['wall_s']:.9f}", *checks)
        yield (*fields, "gpu", rep, f"{candidate['wall_s']:.9f}", *checks)


def builds(stock, gpu, hardware):
    def describe(binary):
        version, commit = subprocess.check_output([binary, "-v"], text=True).splitlines()[:2]
        return dict(version=version.split(",")[0], commit=commit.split()[-1], sha256=stock_cache.digest(binary))
    return dict(stock=describe(stock), gpu=describe(gpu), hardware=hardware)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("stock", "gpu", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--hardware", default="", help="Short GPU label for the figure")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True, help="Local spatial_sims_standard checkout")
    parser.add_argument("--bounded-stock", type=Path, help="Existing spatial_standard.py reference directory")
    args = parser.parse_args()
    args.stock, args.gpu = args.stock.resolve(), args.gpu.resolve()
    if subprocess.run(["git", "-C", args.source, "cat-file", "-e", spatial_standard.REVISION]).returncode:
        parser.error(f"Missing spatial_sims_standard revision {spatial_standard.REVISION}")
    info = builds(args.stock, args.gpu, args.hardware)
    if info["stock"]["sha256"] == info["gpu"]["sha256"]:
        parser.error("Use independent executables")
    os.sched_setaffinity(0, {args.cpu})
    args.out.mkdir(parents=True)
    (args.out / "builds.json").write_text(json.dumps(info, indent=2) + "\n")
    with (args.out / "timings.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for seed in (41, 42):
            for model, n, record in product(("wf", "periodic"), SIZES, (False, True)):
                with tempfile.TemporaryDirectory() as tmp:
                    writer.writerows(scaling(args, model, n, seed, record, Path(tmp)))
                stream.flush()
            for model in BOUNDED:
                with tempfile.TemporaryDirectory() as tmp:
                    writer.writerows(bounded(args, model, seed, Path(tmp)))
                stream.flush()


if __name__ == "__main__":
    main()
