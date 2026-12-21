"""Print paired wall times and whole-process speedups as a Markdown table."""
import csv
import sys
from pathlib import Path
from statistics import mean

print("| Diploids | Recording | Stock (s) | GPU (s) | Stock / GPU | Per-seed ratios |")
print("|---:|---|---:|---:|---:|---|")
for path in sys.argv[1:]:
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    if len({(r["N"], r["generations"]) for r in rows}) != 1:
        raise ValueError(f"Expected one population size and duration in {path}")
    n = int(rows[0]["N"])
    seeds = sorted({int(r["seed"]) for r in rows})
    for record in sorted({r["record"] for r in rows}):
        pairs = []
        for seed in seeds:
            trial = [r for r in rows if int(r["seed"]) == seed and r["record"] == record]
            if sorted(r["build"] for r in trial) != ["gpu", "stock"]:
                raise ValueError(f"Incomplete or duplicate pair in {path}")
            for key in ("mutations", "selected", "nodes", "edges", "trees"):
                if trial[0][key] != trial[1][key]:
                    raise ValueError(f"Different {key} at seed {seed}")
            times = {r["build"]:float(r["wall_s"]) for r in trial}
            pairs.append((times["stock"],times["gpu"]))
        stock, gpu = map(mean, zip(*pairs))
        ratios = ", ".join(f"{a/b:.2f}×" for a,b in pairs)
        label = "On" if record == "1" else "Off"
        print(f"| {n:,} | {label} | {stock:.3f} | {gpu:.3f} | {stock/gpu:.2f}× | {ratios} |")
