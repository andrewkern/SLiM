"""Summarize verified spatial_benchmark CSVs. Count each GPU process once."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import fmean


def seconds(value):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError("Expected positive finite times")
    return value


def summaries(rows):
    """Group like workloads, preserving the startup cost of every batch."""
    processes = defaultdict(list)
    for row in rows:
        if not row.get("stock_s") or not (row.get("batch_wall_s") or row.get("gpu_s")):
            raise ValueError("Expected timings from spatial_benchmark.py")
        if not row.get("stdout_sha256") or row.get("first_gpu_fitness_tick") != "1":
            raise ValueError("Missing verified output or initial GPU fitness marker")
        jobs = int(row["jobs"]) if row.get("batch_wall_s") else 1
        if jobs < 1 or (row.get("batch_wall_s") and row.get("gpu_s")):
            raise ValueError("Invalid job count or conflicting GPU timers")
        control = row.get("control") or ("explicit-z" if row.get("initialize_z") == "1" else "default")
        group = (int(row["N"]), int(row["ticks"]), int(row["record"]), control,
                 "batch" if row.get("batch_wall_s") else "single", jobs)
        seed = None if row.get("batch_wall_s") else int(row["seed"])
        processes[group, row.get("gpu_run"), int(row["repeat"]), seed].append(row)
    if not processes:
        raise ValueError("No timings")

    measured = defaultdict(list)
    for (group, *_), batch in processes.items():
        jobs = group[-1]
        if len(batch) != jobs or len({int(r["seed"]) for r in batch}) != jobs:
            raise ValueError("Incomplete process or duplicate seed")
        if batch[0].get("batch_wall_s"):
            if sorted(int(r["job"]) for r in batch) != list(range(1, jobs + 1)):
                raise ValueError("Missing or duplicate batch job")
            walls = {seconds(r["batch_wall_s"]) for r in batch}
            if len(walls) != 1:
                raise ValueError("Batch rows disagree on total wall time")
            wall = walls.pop()
        else:
            wall = seconds(batch[0]["gpu_s"])
        stock = sum(seconds(r["stock_s"]) for r in batch)
        measured[group].append((stock, wall))

    for group, times in sorted(measured.items()):
        stock, gpu = map(fmean, zip(*times))
        yield (*group, len(times), stock, gpu, stock/gpu,
               min(a/b for a, b in times), max(a/b for a, b in times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.timings:
        print(path)
        print("N  ticks  trees  control  mode  jobs  processes  stock_s  gpu_s  speedup  min  max")
        with path.open(newline="") as f:
            for *fields, stock, gpu, ratio, low, high in summaries(csv.DictReader(f)):
                print(*fields, f"{stock:.6f} {gpu:.6f} {ratio:.2f} {low:.2f} {high:.2f}")


if __name__ == "__main__":
    main()
