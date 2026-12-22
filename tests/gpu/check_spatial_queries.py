"""Compare individual periodic neighbor queries with an independent serial SLiM."""
import argparse
import os
from pathlib import Path
import sys
import subprocess
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))

import fuzz_wf
import wf_loop


STRESS_SIZES = (2, 3, 4, 8, 9, 10, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 129, 257)


def check(stock, gpu, seed, stress=False):
    script = Path(__file__).with_name("spatial_queries.slim").read_text()
    options = ["-s", str(seed)]
    if stress:
        options.extend(["-d", "GRID_SIZES=c(" + ",".join(map(str, STRESS_SIZES)) + ")"])

    def run(binary, env):
        with tempfile.TemporaryDirectory() as folder:
            p = subprocess.run([str(binary.resolve()), *options], text=True, input=script,
                               capture_output=True, cwd=folder, env=env, timeout=120)
        if p.returncode or not p.stdout.endswith("COMPLETE\n"):
            raise RuntimeError(f"{binary} failed for seed {seed}\n{p.stderr[-1200:]}")
        return p

    clean = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
    reference = run(stock, clean)
    if stress:
        # Six radii and four position distributions per population.
        expected = [("counts", n) for n in STRESS_SIZES for _ in range(6 * 4)]
    else:
        # Moving individuals alone keeps the old grid for each deme.
        # Each re-evaluation must create a new one.
        expected = [("counts", 16), ("nearest", 257), ("counts", 16)] + [("counts", 257)] * 4
    for audit in (False, True):
        env = wf_loop.environment(trace_batches=True)
        if audit:
            env["SLIM_GPU_VERIFY"] = "1"
        result = run(gpu, env)
        if result.stdout != reference.stdout:
            raise ValueError(f"seed {seed}, audit {audit}, " +
                             fuzz_wf.first_difference(reference.stdout, result.stdout))
        observed = fuzz_wf.spatial_grids(result.stderr)
        if observed != expected:
            raise ValueError(f"Expected grids {expected}, saw {observed}")
    print(f"Seed {seed} matched in normal and audit modes across {len(expected)} grids")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 7001])
    parser.add_argument("--stress", action="store_true",
                        help="sweep 18 sizes, six radii and four position distributions")
    args = parser.parse_args()
    if args.stock.samefile(args.gpu):
        parser.error("Choose an independent stock executable")
    for seed in args.seeds:
        check(args.stock, args.gpu, seed, args.stress)
