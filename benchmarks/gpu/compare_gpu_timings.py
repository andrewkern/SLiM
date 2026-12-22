"""Time two or three GPU builds in rotating order against a saved stock reference."""
import argparse
import csv
import hashlib
from itertools import permutations
import os
from pathlib import Path
import sys
import resource
import subprocess
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/gpu"))

import fuzz_wf
import spatial_benchmark
import stock_cache
import wf_loop
from wf_fuzz_models import Case, benchmark_script
from wf_suites import Trial


def order(builds, seed, repeat, record, seeds, repeats):
    # All six permutations occur before any repeats. In a shorter study
    # reverse the order between seeds and between recording settings.
    if len(builds) == 3 and len(seeds) * repeats >= 6:
        i = (repeat - 1) * len(seeds) + seeds.index(seed) + 3 * record
        return list(permutations(builds))[i % 6]
    if (repeat - 1 + seeds.index(seed) + record) % 2:
        return tuple(reversed(builds))
    return tuple(builds)


def measure(cpu, binary, trial, record, split):
    cmd = ["taskset", "-c", str(cpu), binary, *trial.arguments(record)]
    env = wf_loop.environment()
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        with (path / "stdout").open("wb") as stdout, (path / "stderr").open("wb") as stderr:
            script = trial.case.script.encode()
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            start = time.perf_counter()
            if split:
                # Observe the existing, flushed markers in a separate replay.
                first = last = None
                with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=stdout, stderr=subprocess.PIPE,
                                      cwd=path, env=env) as proc:
                    proc.stdin.write(script)
                    proc.stdin.close()
                    for line in proc.stderr:
                        if line.startswith(b"GPU 1 tick 1 "):
                            first = time.perf_counter()
                        elif line.startswith(b"WF_LOOP "):
                            last = time.perf_counter()
                        stderr.write(line)
            else:
                proc = subprocess.run(cmd, input=script, stdout=stdout, stderr=stderr, cwd=path, env=env)
            end = time.perf_counter()
            after = resource.getrusage(resource.RUSAGE_CHILDREN)

        log = (path / "stderr").read_text()
        if proc.returncode:
            raise RuntimeError(f"{binary} exited with {proc.returncode}\n{log[-1200:]}")
        times = dict(wall_s=end - start, user_s=after.ru_utime - before.ru_utime,
                     system_s=after.ru_stime - before.ru_stime)
        if trial.is_nonwf:
            if fuzz_wf.counters(log, nonwf=True)["first_gpu_fitness_tick"] != 1:
                raise ValueError(f"Missing initial CUDA fitness batch for {binary}")
        else:
            report = wf_loop.report(log)
            if (report.resident_steps != trial.case.ticks - 1 or report.entries_to_loop != 1
                    or report.seed_fitness_batches != 1):
                raise ValueError(f"Unexpected resident coverage for {binary} {report}")
        if split:
            if first is None or last is None or not start <= first <= last <= end:
                raise ValueError(f"Missing or unordered GPU markers for {binary}")
            times.update(first_batch_s=first - start, loop_s=last - first, exit_s=end - last)
        trees = fuzz_wf.tables(path / "final.trees") if record else None
        return (path / "stdout").read_bytes(), trees, {k: f"{v:.6f}" for k, v in times.items()}


def compare(args, n, seed, repeat, record):
    if args.model == "spatial":
        trial = spatial_benchmark.trial_for_size(spatial_benchmark.MODEL.read_text(), n, seed, 140)
        archive, reference = "spatial-scaling", args.spatial_reference
    else:
        trial = Trial("benchmark", n, seed, 0, Case("benchmark", seed, 2, 5000, benchmark_script(5000)))
        archive, reference = "runs", None

    cmd = ["taskset", "-c", str(args.cpu), args.stock, *trial.arguments(record)]
    with tempfile.TemporaryDirectory() as path:
        ref, seconds = stock_cache.run(args, cmd, trial.case.script, os.environ, stock=True,
                                       cwd=path, trees=record, rep=reference, legacy=archive)
        expected = ref.stdout.encode()
        trees = fuzz_wf.tables(Path(path) / "final.trees") if record else None

    builds = {name: src / str(n) / "slim_gpu" if src.is_dir() else src for name, src in args.build}
    for index, name in enumerate(order(builds, seed, repeat, record, args.seeds, args.repeats), 1):
        binary = builds[name]
        stdout, observed, times = measure(args.cpu, binary, trial, record, args.split_wf)
        if stdout != expected:
            raise ValueError(f"{binary} " + fuzz_wf.first_difference(ref.stdout, stdout.decode()))
        if record and not trees.equals(observed, ignore_provenance=True):
            raise ValueError(f"{binary} " + fuzz_wf.tree_difference(trees, observed))
        print(n, seed, repeat, int(record), name, times["wall_s"], "matched", flush=True)
        yield dict(model=args.model, N=n, ticks=trial.case.ticks, record=int(record), seed=seed,
                   repeat=repeat, core=args.cpu, device=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                   position=index, build=name, reference_s=seconds, **times,
                   stdout_sha256=hashlib.sha256(stdout).hexdigest(), binary_sha256=stock_cache.digest(binary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("out", type=Path, help="new CSV for individual measurements")
    parser.add_argument("--build", nargs=2, action="append", required=True, metavar=("NAME", "PATH"),
                        help="repeat for each binary or legacy directory with N/slim_gpu entries")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--reuse-stock", type=Path, required=True, help="archive root, including runs and spatial-scaling")
    parser.add_argument("--model", choices=("wf", "spatial"), default="wf")
    parser.add_argument("--spatial-reference", type=int, default=3, help="archived spatial repeat to validate against")
    parser.add_argument("--population", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--record", choices=("both", "on", "off"), default="both")
    parser.add_argument("--split-wf", action="store_true", help="observe WF startup and loop markers for diagnostics")
    args = parser.parse_args()
    if len(args.build) not in (2, 3) or len(dict(args.build)) != len(args.build):
        parser.error("Pass two or three builds with distinct names")
    if args.split_wf and args.model != "wf":
        parser.error("--split-wf requires the WF model")
    if args.repeats < 1 or min(args.population) < 1:
        parser.error("Choose positive sizes and repeats")
    if len(set(args.population)) != len(args.population) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct sizes and distinct seeds")
    if args.record != "off" and fuzz_wf.tskit is None:
        parser.error("Install tskit for tree comparisons")
    args.save_stock = None
    args.stock = args.stock.resolve()
    args.build = [(name, Path(src).resolve(strict=True)) for name, src in args.build]
    recordings = (False, True) if args.record == "both" else (args.record == "on",)
    with args.out.open("x", newline="") as output:
        writer = None
        for n in args.population:
            for repeat in range(1, args.repeats + 1):
                for seed in args.seeds:
                    for record in recordings:
                        for row in compare(args, n, seed, repeat, record):
                            if writer is None:
                                writer = csv.DictWriter(output, fieldnames=list(row), lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
                            output.flush()


if __name__ == "__main__":
    main()
