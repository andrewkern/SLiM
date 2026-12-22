"""Report rotated GPU/stock runs with equal weight for each snapshot seed."""
import csv
import sys
from statistics import geometric_mean, mean, median

for path in sys.argv[1:]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    ages = {r["warmup"] for r in rows}
    if len(ages) != 1:
        raise ValueError(f"Expected one snapshot age in {path}")
    speeds, gains = [], []
    times = {key: [] for key in ("original", "baseline", "resident")}
    seeds = sorted({r["seed"] for r in rows})
    reps = max(int(r["rep"]) for r in rows)
    for seed in seeds:
        trial = [r for r in rows if r["seed"] == seed]
        if len({(r["mutations"], r["selected"], r["next_rng"]) for r in trial}) != 1:
            raise ValueError(f"Trajectory mismatch for {seed}")
        for key in times:
            subset = [r for r in trial if r["build"] == key]
            if sorted(int(r["rep"]) for r in subset) != list(range(1, reps+1)):
                raise ValueError(f"Missing or duplicate runs for {key} seed {seed}")
            times[key].append(median(float(r["wall_s"])*1000/400 for r in subset))
        speeds.append(times["original"][-1]/times["resident"][-1])
        gains.append(times["baseline"][-1]/times["resident"][-1])
    print(path, len(seeds), "seeds", reps, "reps", *(f"{mean(t):.3f}" for t in times.values()),
          "ms/gen (stock, prior, candidate)", f"{geometric_mean(gains):.3f}x prior",
          f"{geometric_mean(speeds):.3f}x stock", [round(x, 2) for x in speeds])
