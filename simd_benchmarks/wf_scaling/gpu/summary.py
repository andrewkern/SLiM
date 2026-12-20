"""Summarize matched replays or a continuous side-by-side trial."""
import argparse
import csv
from pathlib import Path
from statistics import fmean, geometric_mean, median


def replay(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    seeds = sorted(set(r["seed"] for r in rows))
    timings = {}
    for build in ("original", "optimized", "gpu"):
        times = []
        for seed in seeds:
            values = [float(r["wall_s"])*1000/400 for r in rows
                      if r["seed"] == seed and r["build"] == build]
            assert len(values) == 3
            times.append(median(values))
        timings[build] = times
    print(path)
    for build, times in timings.items():
        ratio = geometric_mean(t/g for t, g in zip(times, timings["gpu"]))
        print(f"{build:10} {fmean(times):.3f} ms/gen    GPU speedup {ratio:.3f}x")
    gpu = [r for r in rows if r["build"] == "gpu"]
    for col, scale, unit in [("packing_s", 1000, "ms"), ("device_roundtrip_s", 1000, "ms"),
                             ("scatter_s", 1000, "ms"), ("bytes", 1e-6, "MB")]:
        value = median(float(r[col]) for r in gpu)*scale/400
        print(f"{col:20} {value:.3f} {unit}/gen")


def continuous(cpu, gpu, dest):
    def load(path):
        return [line.split()[1:] for line in path.read_text().splitlines()
                if line.startswith("BLOCK ")]
    a, b = load(cpu), load(gpu)
    assert len(a) == len(b) == 52
    with dest.open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["tick", "optimized_wall_s", "gpu_wall_s", "optimized_cpu_s",
                         "gpu_cpu_s", "mutations", "selected"])
        for i, (x, y) in enumerate(zip(a, b)):
            if x[0] != y[0] or int(x[0]) != 2000*i or x[3:] != y[3:]:
                raise ValueError(f"Trial mismatch at block {i}")
            writer.writerow([x[0], x[1], y[1], x[2], y[2], *x[3:]])
    for i, j in [(0, 1), (10, 11), (40, 51), (0, 51)]:
        x, y = [float(v[j][1])-float(v[i][1]) for v in (a, b)]
        print(f"{2000*i+1}-{2000*j} optimized {x:.3f}s GPU {y:.3f}s speedup {x/y:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", type=Path, nargs="*")
    parser.add_argument("--continuous", nargs=3, type=Path, metavar=("CPU_LOG", "GPU_LOG", "CSV"))
    args = parser.parse_args()
    for path in args.replays:
        replay(path)
    if args.continuous:
        continuous(*args.continuous)
