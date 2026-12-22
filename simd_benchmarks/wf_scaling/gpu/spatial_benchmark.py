"""Time fresh stock and GPU processes on the periodic 2D nonWF comparison model."""
import argparse
import csv
import hashlib
import itertools
import os
from pathlib import Path
import resource
import tempfile

import fuzz_wf
import stock_cache
import wf_loop
from wf_fuzz_models import Case
from wf_suites import Trial


MODEL = Path(__file__).with_name("nonwf_spatial.slim")
DIAGNOSTIC_FIELDS = (
    "N", "ticks", "seed", "record", "core", "device", "matching_size_ticks",
    "first_gpu_fitness_tick", "gpu_edge_sorts", "gpu_simplified", "simplified",
    *fuzz_wf.BATCH_FIELDS, *fuzz_wf.GRID_FIELDS, "nodes", "edges", "stdout_sha256",
)


def trial_for_size(script, n, seed, ticks):
    # The comparison suite varies genetic rates and simplification intervals
    # with N. Use the model defaults at every size for a scaling experiment.
    case = Case("spatial_2d", seed, 2, ticks, script, (f"FINAL_TICK={ticks}",))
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

    # Compare complete outputs after both timers have stopped.
    stdout = results["stock"].stdout
    if stdout != results["gpu"].stdout:
        raise ValueError(fuzz_wf.first_difference(stdout, results["gpu"].stdout))
    row.update(fuzz_wf.observations(trial, stdout))
    row["stdout_sha256"] = hashlib.sha256(stdout.encode()).hexdigest()
    counters = fuzz_wf.counters(results["gpu"].stderr, nonwf=True)
    row["first_gpu_fitness_tick"] = counters["first_gpu_fitness_tick"]
    failure = fuzz_wf.coverage(trial, "fast", record and args.diagnostics, counters, results["gpu"].stderr,
                               legacy=args.gpu.is_dir(), stdout=stdout if args.diagnostics else None)
    if failure:
        raise ValueError(failure)
    if record:
        stock = fuzz_wf.tables(directory / "stock/final.trees")
        gpu = fuzz_wf.tables(directory / "gpu/final.trees")
        if not stock.equals(gpu, ignore_provenance=True):
            raise ValueError(fuzz_wf.tree_difference(stock, gpu))
        row.update(nodes=stock.nodes.num_rows, edges=stock.edges.num_rows)
    else:
        row.update(nodes="", edges="")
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
    parser.add_argument("--diagnostics", action="store_true",
                        help="trace CUDA coverage separately from the timed comparison")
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
    args.stock, args.gpu = args.stock.resolve(), args.gpu.resolve()
    script = MODEL.read_text()
    repeats = range(args.first_repeat, args.first_repeat + args.repeats)
    with args.out.open("x", newline="") as stream:
        writer = None
        for rep, n, seed in itertools.product(repeats, args.population, args.seeds):
            trial = trial_for_size(script, n, seed, args.steps)
            for record in trial.records(args.record):
                with tempfile.TemporaryDirectory() as tmp:
                    row = pair(args, trial, record, rep, Path(tmp))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                if args.diagnostics:
                    print(f"  verified {row['gpu_edge_sorts']} CUDA edge sorts", flush=True)
                else:
                    print(f"  verified {float(row['stock_s']) / float(row['gpu_s']):.4f}x", flush=True)


if __name__ == "__main__":
    main()
