"""Compare four rotating inheritance modes against the committed token build."""
import csv
from pathlib import Path
from statistics import fmean, geometric_mean, median
import sys

folder = Path(sys.argv[1])
modes = ("baseline", "flat", "edits", "combined")
for age in ("2n", "8n"):
    with (folder/f"gametes_{age}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 54
    times = {mode: [] for mode in modes}
    for seed in ("41", "42", "43"):
        group = [row for row in rows if row["seed"] == seed]
        assert {row["build"] for row in group if row["rep"] == "0"} == {"original", "verify"}
        assert len({(r["mutations"], r["selected"], r["next_rng"]) for r in group}) == 1
        for mode in modes:
            sample = [r for r in group if r["build"] == mode]
            assert sorted(r["rep"] for r in sample) == list("1234")
            times[mode].append(median(float(r["wall_s"]) for r in sample)*1000/400)
    for mode, values in times.items():
        gains = [a/b for a,b in zip(times["baseline"], values)]
        print(age, mode, f"{fmean(values):.4f} ms", f"{geometric_mean(gains):.4f}x",
              "by seed", *(round(x, 4) for x in gains))
