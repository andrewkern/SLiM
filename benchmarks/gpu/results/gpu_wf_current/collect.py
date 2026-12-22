"""Assemble fresh end_to_end.py runs with the matching saved stock references."""
import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests/gpu"))
import stock_cache
from wf_fuzz_models import benchmark_script

HERE = Path(__file__).resolve().parent


def reference(cache, binary, script, n, seed, record):
    args = ["-s", str(seed), "-d", f"N={n}", "-d", "RECORD=" + ("T" if record else "F")]
    key = dict(binary=binary, arguments=args, script=script, rep=None, trees=bool(record))
    directory = cache / "runs" / stock_cache.archive_key(key)
    data = json.loads((directory / "result.json").read_text())
    sha = hashlib.sha256(data["stdout"].encode()).hexdigest()
    if data["key"] != key or data.get("stdout_sha256", sha) != sha:
        raise ValueError(f"Inconsistent stock reference in {directory}")
    if record and stock_cache.digest(directory / "final.trees") != data["tree_sha256"]:
        raise ValueError(f"Tree archive mismatch in {directory}")
    return dict(stock_core=data["cpu"], stock_s=f"{data['wall_s']:.6f}", stdout_sha256=sha,
                stock_tree_sha256=data.get("tree_sha256", ""))


def collect(raw, cache, sizes, core, device):
    if len(set(sizes)) != len(sizes):
        raise ValueError("Each population size must appear once")
    binary = stock_cache.digest(cache / "slim")
    script = benchmark_script(5000)
    fields = ("generations", "mutations", "selected", "nodes", "edges", "trees")
    counters = ("fitness_batches", "resident_steps", "entries_to_loop", "seed_fitness_batches",
                "resident_simplifications", "gpu_simplifications", "simplifications")
    for n in sorted(sizes):
        refs = {(s, r): reference(cache, binary, script, n, s, r)
                for s, r in product((41, 42), (0, 1))}
        for repeat in range(1, 5):
            path = raw / f"wf-{n}-{repeat}.csv"
            with path.open(newline="") as f:
                pairs = list(csv.DictReader(f))
            if len(pairs) != 8:
                raise ValueError(f"Incomplete comparison in {path}")
            for (seed, record), ref in refs.items():
                pair = {r["build"]: r for r in pairs
                        if (int(r["N"]), int(r["seed"]), int(r["record"])) == (n, seed, record)}
                if pair.keys() != {"stock", "gpu"}:
                    raise ValueError(f"Missing pair for seed={seed}, recording={record} in {path}")
                stock, gpu = pair["stock"], pair["gpu"]
                # A first pass with --save-stock labels the new reference as live.
                # Its saved wall time must match exactly just as for --reuse-stock.
                if stock["wall_s"] != ref["stock_s"] or any(stock[k] != gpu[k] for k in fields):
                    raise ValueError(f"Inconsistent comparison in {path}")
                yield dict(N=n, record=record, seed=seed, repeat=repeat, core=core, device=device,
                           gpu_s=gpu["wall_s"], **{k: gpu[k] for k in fields + counters}, **ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--population", type=int, nargs="+", required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "timings.csv")
    args = parser.parse_args()
    rows = list(collect(args.raw, args.cache, args.population, args.cpu, args.device))
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Checked {len(rows)} GPU runs against {len(rows)//4} stock references")


if __name__ == "__main__":
    main()
