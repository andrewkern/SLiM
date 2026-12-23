"""Time three migrating demes and check the full output against the stock archive."""
import argparse
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tests/gpu"), str(ROOT / "gpu")]
import stock_cache
from tree_compare import equivalent_trees
import wf_loop


def compare(args, n, seed, neutral, record):
    script = (HERE / "three_demes.slim").read_text()
    flags = ["-s", str(seed), "-d", f"N={n}", "-d", f"FINAL_TICK={args.steps+1}",
             "-d", f"RECORD={'T' if record else 'F'}", "-d", f"NEUTRAL={'T' if neutral else 'F'}", "model.slim"]
    times = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, binary in (("stock", args.stock), ("gpu", args.gpu)):
            wd = Path(tmp) / name
            wd.mkdir()
            (wd / "model.slim").write_text(script)
            env = wf_loop.environment() if name == "gpu" else {
                k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
            env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MALLOC_PERTURB_="255")
            cmd = ["taskset", "-c", str(args.cpu), binary.resolve(), *flags]
            run, wall = stock_cache.run(args, cmd, script, env, stock=name == "stock", cwd=wd,
                                        trees=record, complete=lambda p: "COMPLETE" in p.stdout.splitlines())
            if run.returncode or "COMPLETE" not in run.stdout.splitlines():
                raise RuntimeError(f"{name} failed for {flags}\n{run.stderr[-900:]}")
            times.append(wall)
            if name == "stock":
                expected = run.stdout
                continue
            if run.stdout != expected:
                raise ValueError(f"Different stdout for {flags}")
            if record and not equivalent_trees(wd.parent / "stock/final.trees", wd / "final.trees"):
                raise ValueError(f"Different tree tables or stable provenance for {flags}")
            steps = wf_loop.report(run.stderr).resident_steps
            totals = re.findall(r"^WF_DEMES (\d+) (\d+) (\d+) (\d+)$", run.stderr, re.M)
            if not args.allow_fallback:
                if steps != args.steps - int(not neutral) or len(totals) != 1:
                    raise ValueError(f"Missing resident generations for {flags}")
                done, resized, migrating, births = map(int, totals[0])
                if done not in (steps, steps + 1) or resized or migrating != done or births != done * n:
                    raise ValueError(f"Unexpected deme counters {totals} for {flags}")
    return [n, args.steps, seed, "neutral" if neutral else "gamma", int(record), *times,
            times[0] / times[1], steps, sha256(expected.encode()).hexdigest()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock", type=Path)
    p.add_argument("gpu", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cpu", type=int, required=True)
    p.add_argument("--population", type=int, nargs="+", default=[10000, 100000],
                   help="total diploids, divided 40/35/25 percent")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 7301, 7302])
    p.add_argument("--allow-fallback", action="store_true", help="also accept previous GPU revisions")
    stock_cache.add_options(p, incremental=True)
    args = p.parse_args()
    if args.steps < 2 or any(n < 20 or n % 20 for n in args.population):
        p.error("Use at least two generations and a multiple of 20 for the 40/35/25 percent split")
    if stock_cache.digest(args.stock) == stock_cache.digest(args.gpu):
        p.error("Use independent stock and GPU executables")
    with args.out.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("N", "steps", "seed", "fitness", "record", "stock_s", "gpu_s",
                         "speedup", "resident_steps", "stdout_sha256"))
        for seed in args.seeds:
            for n in args.population:
                for neutral in (False, True):
                    for record in (True, False):
                        row = compare(args, n, seed, neutral, record)
                        writer.writerow(row)
                        out.flush()
                        print(*row[:9], flush=True)


if __name__ == "__main__":
    main()
