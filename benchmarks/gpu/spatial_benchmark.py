"""Compare stock and GPU wall times on the periodic 2D nonWF model, one run or one batch at a time."""
import argparse
import csv
import hashlib
import itertools
import os
from pathlib import Path
import sys
import resource
import subprocess
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/gpu"))

import fuzz_wf
import spatial_replicates
import stock_cache
import wf_loop
from spatial_cases import FINAL_EXPORT, INITIALIZE_Z
from wf_fuzz_models import Case
from wf_suites import Trial


MODEL = (Path(__file__).resolve().parents[2] / "tests/gpu/nonwf_spatial.slim")
DIAGNOSTIC_FIELDS = (
    "N", "ticks", "seed", "record", "core", "device", "matching_size_ticks",
    "first_gpu_fitness_tick", "gpu_edge_sorts", "gpu_simplified", "simplified",
    *fuzz_wf.BATCH_FIELDS, *fuzz_wf.GRID_FIELDS, "nodes", "edges", "stdout_sha256",
)


def trial_for_size(script, n, seed, ticks, *, sexual=False):
    # The comparison suite varies genetic rates and simplification intervals
    # with N. Use the model defaults at every size for a scaling experiment.
    case = Case("spatial_2d", seed, 2, ticks, script, (f"FINAL_TICK={ticks}",))
    if sexual:
        return Trial("spatial", n, seed, 0, case, spatial_path="resident", sex_path="sparse")
    return Trial("spatial", n, seed, 0, case)


def run(args, trial, record, rep, build, directory):
    stock = build == "stock"
    if stock:
        binary = args.stock
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    else:
        binary = args.gpu / str(trial.n) / "slim_gpu" if args.gpu.is_dir() else args.gpu
        env = wf_loop.environment(trace_batches=args.diagnostics, tree_timing=args.diagnostics)
        if args.diagnostics:
            env["SLIM_GPU_TRACE_FALLBACK"] = "1"
    cmd = ["taskset", "-c", str(args.cpu), binary, *trial.arguments(record)]
    print(f"N={trial.n} seed={trial.case.seed} trees={int(record)} rep={rep} {build}", flush=True)
    directory.mkdir()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    proc, wall = stock_cache.run(
        args, cmd, trial.case.script, env, stock=stock, cwd=directory, trees=record, rep=rep,
        complete=lambda proc: not fuzz_wf.issue(proc, trial))
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    failed = fuzz_wf.issue(proc, trial)
    if failed:
        raise RuntimeError(f"{build} {failed}: {proc.stderr[-1200:]}")
    if not args.diagnostics:
        print(f"  {wall:.6f} s", flush=True)
    return proc, {f"{build}_s": f"{wall:.6f}",
                  f"{build}_cpu_s": "" if stock and args.reuse_stock else f"{cpu:.6f}"}


def verify(args, trial, record, row, stock_proc, gpu_proc, reference, candidate):
    # Compare complete outputs after both timers have stopped.
    stdout = stock_proc.stdout
    if stdout != gpu_proc.stdout:
        raise ValueError(fuzz_wf.first_difference(stdout, gpu_proc.stdout))
    row.update(fuzz_wf.observations(trial, stdout))
    row["stdout_sha256"] = hashlib.sha256(stdout.encode()).hexdigest()
    counters = fuzz_wf.counters(gpu_proc.stderr, nonwf=True)
    row["first_gpu_fitness_tick"] = counters["first_gpu_fitness_tick"]
    failure = fuzz_wf.coverage(trial, "fast", record and args.diagnostics, counters, gpu_proc.stderr,
                               legacy=args.gpu.is_dir(), stdout=stdout if args.diagnostics else None)
    if failure:
        raise ValueError(failure)
    if record:
        stock = fuzz_wf.tables(reference / "final.trees")
        gpu = fuzz_wf.tables(candidate / "final.trees")
        if not stock.equals(gpu, ignore_provenance=True):
            raise ValueError(fuzz_wf.tree_difference(stock, gpu))
        row.update(nodes=stock.nodes.num_rows, edges=stock.edges.num_rows)
    else:
        row.update(nodes="", edges="")
    return counters


def batch(args, trials, record, rep, directory):
    """Run one series of independent GPU simulations, checking each against its own stock process."""
    first = trials[0]
    parameters = first.arguments(record)[2:]  # Each seed is supplied in the manifest.
    if parameters[::2] != ["-d"] * (len(parameters) // 2) or any(
            t.case.script != first.case.script or t.arguments(record)[2:] != parameters for t in trials):
        raise ValueError("Batch mode expects model definitions after the seed")
    jobs = directory / "gpu"
    seeds = [trial.case.seed for trial in trials]
    wall, times = spatial_replicates.run(args.gpu, first.case.script.encode(), jobs, seeds,
                                        parameters[1::2], cpu=args.cpu)
    if len(times) != len(trials):
        raise ValueError("Missing GPU replicate")
    rows = []
    for i, (trial, elapsed) in enumerate(zip(trials, times), 1):
        seed = trial.case.seed
        candidate = jobs / f"{i}-{seed}"
        gpu = subprocess.CompletedProcess([args.gpu], 0, (candidate / "stdout").read_text(),
                                          (candidate / "stderr").read_text())
        reference = directory / f"stock-{i}"
        stock, timing = run(args, trial, record, rep, "stock", reference)
        row = dict(N=trial.n, ticks=trial.case.ticks, record=int(record), seed=seed,
                   repeat=rep, core=args.cpu, device=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                   reused_stock=int(bool(args.reuse_stock)), job=i, jobs=len(trials),
                   batch_wall_s=f"{wall:.9f}", job_s=f"{elapsed:.9f}", **timing)
        verify(args, trial, record, row, stock, gpu, reference, candidate)
        rows.append(row)
    return rows


def pair(args, trial, record, rep, directory):
    # Reverse the order across consecutive seeds, repeats and recording settings.
    order = ("stock", "gpu") if (trial.case.seed + rep + int(record)) % 2 == 0 else ("gpu", "stock")
    row = dict(N=trial.n, ticks=trial.case.ticks, record=int(record), seed=trial.case.seed,
               repeat=rep, core=args.cpu, device=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
               first=order[0], reused_stock=int(bool(args.reuse_stock)))
    results, timings = {}, {}
    for build in order:
        results[build], timings[build] = run(args, trial, record, rep, build, directory / build)
    row.update(timings["stock"])
    row.update(timings["gpu"])

    counters = verify(args, trial, record, row, results["stock"], results["gpu"],
                      directory / "stock", directory / "gpu")
    if args.diagnostics:
        # Instrumented replays measure coverage and must stay out of timing plots.
        row.update(counters)
        return {field: row.get(field, "") for field in DIAGNOSTIC_FIELDS}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("gpu", type=Path, help="slim_gpu executable or directory containing legacy N/slim_gpu builds")
    parser.add_argument("out", type=Path, help="new timing or diagnostic CSV")
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--population", type=int, nargs="+", default=[100, 1000, 10000, 100000])
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--first-repeat", type=int, default=1)
    parser.add_argument("--record", choices=("both", "on", "off"), default="both")
    parser.add_argument("--sexual", action="store_true",
                        help="use nearest-male mating and sex-specific offspring dispersal")
    parser.add_argument("--diagnostics", action="store_true",
                        help="trace CUDA coverage separately from the timed comparison")
    parser.add_argument("--initialize-z", action="store_true",
                        help="set unused Z to zero in both scripts before exporting all three coordinates")
    parser.add_argument("--batch", action="store_true",
                        help="run each list of seeds in a single GPU process, including startup in the total")
    stock_cache.add_options(parser)
    args = parser.parse_args()
    if args.steps <= 86 or args.repeats < 1 or args.first_repeat < 1:
        parser.error("The model needs at least 87 ticks and positive repeat numbers")
    if any(n <= 0 for n in args.population):
        parser.error("Population size must be positive")
    if len(set(args.population)) != len(args.population) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct sizes and distinct seeds")
    if args.record != "off" and fuzz_wf.tskit is None:
        parser.error("Install tskit for recorded comparisons")
    if args.batch and any(not 0 <= s < 2**63 for s in args.seeds):
        parser.error("Batch mode uses nonnegative 63-bit seeds")
    if args.batch and (args.diagnostics or args.gpu.is_dir()):
        parser.error("Batch timing requires a runtime-size executable without diagnostics")
    args.stock, args.gpu = args.stock.resolve(), args.gpu.resolve()
    script = (MODEL.with_name("nonwf_sexual.slim") if args.sexual else MODEL).read_text()
    if args.initialize_z:
        if script.count(FINAL_EXPORT) != 1:
            parser.error("Missing unique tree export in the spatial model")
        script = script.replace(FINAL_EXPORT, INITIALIZE_Z)
    repeats = range(args.first_repeat, args.first_repeat + args.repeats)
    with args.out.open("x", newline="") as stream:
        writer = None
        for rep, n in itertools.product(repeats, args.population):
            trials = [trial_for_size(script, n, s, args.steps, sexual=args.sexual) for s in args.seeds]
            groups = [trials] if args.batch else [[t] for t in trials]
            for group in groups:
                for record in group[0].records(args.record):
                    with tempfile.TemporaryDirectory() as tmp:
                        if args.batch:
                            rows = batch(args, group, record, rep, Path(tmp))
                        else:
                            rows = [pair(args, group[0], record, rep, Path(tmp))]
                    if args.initialize_z:
                        for row in rows:
                            row["initialize_z"] = 1
                    if args.sexual:
                        for row in rows:
                            row["control"] = "sexual-explicit-z" if args.initialize_z else "sexual"
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                        writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    if args.diagnostics:
                        row = rows[0]
                        print(f"  verified {row['spatial_steps'] or 0} resident steps, "
                              f"{row['spatial_restores'] or 0} host restores, "
                              f"{row['spatial_simplified'] or 0} resident simplifications, "
                              f"{row['gpu_edge_sorts']} separate CUDA edge sorts", flush=True)
                    else:
                        stock = sum(float(r["stock_s"]) for r in rows)
                        gpu = float(rows[0]["batch_wall_s" if args.batch else "gpu_s"])
                        print(f"  verified {stock / gpu:.4f}x ({stock:.6f} s / {gpu:.6f} s)", flush=True)


if __name__ == "__main__":
    main()
