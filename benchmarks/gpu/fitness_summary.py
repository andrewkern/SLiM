"""Summarize matched GPU comparisons for the fitness experiments."""
import csv
from pathlib import Path
import sys
from statistics import fmean, geometric_mean, median

for filename in sys.argv[1:]:
    with Path(filename).open() as f:
        rows = list(csv.DictReader(f))
    print(filename)
    for seed in ("41", "42", "43"):
        trial = [r for r in rows if r["seed"] == seed]
        assert len({(r["mutations"], r["selected"], r["next_rng"]) for r in trial}) == 1
    models = sorted(set(r["build"] for r in rows if r["rep"] != "0"))
    assert len(models) == 2
    times = []
    for m in models:
        subset = [r for r in rows if r["build"] == m]
        def per_seed(key):
            values = []
            for s in ("41", "42", "43"):
                data = [r for r in subset if r["seed"] == s]
                assert sorted(int(r["rep"]) for r in data) == [1,2,3,4]
                values.append(median(float(r[key]) for r in data)/400)
            return values
        times.append(per_seed("wall_s"))
        print(m, "mean of seed medians per generation")
        for k in ("wall_s","packing_s","device_roundtrip_s","scatter_s","bytes"):
            print(k, round(fmean(per_seed(k))*(1e-3 if k=="bytes" else 1000), 4),
                  "kB" if k=="bytes" else "ms")
    gains = [a/b for a,b in zip(*times)]
    print("speedup", round(geometric_mean(gains),4), "per seed", [round(g,4) for g in gains])
