"""Report exclusive fitness times for 400-generation filtered --stages replays."""
import csv
import statistics
import sys


def report(path):
    with open(path, newline="") as source:
        rows = list(csv.DictReader(source))
    if len({row["build"] for row in rows}) != 1 or any(row["build"] not in ("filter", "map", "parents", "tokens") for row in rows):
        raise ValueError("Expected filtered stage replays")
    t = {k[:-2]: statistics.fmean(float(r[k]) for r in rows) * 1e6 / 400
         for k in rows[0] if k.endswith("_s")}
    parts = {
        "Trait preparation": t["prepare"],
        "Registry and effect setup": t["effect_table"],
        "Run packing and phenotype gather": t["packing"] - t["effect_table"],
        "GPU filtering": t["filter_kernel"],
        "GPU merge interval": t["fitness_kernel"] - t["filter_kernel"],
        "Copies, launch, sync and timing": t["device_roundtrip"] - t["fitness_kernel"],
        "Phenotype scatter": t["scatter"],
        "Other phenotype work": t["demand"] - t["packing"] - t["device_roundtrip"] - t["scatter"],
        "Fitness conversion": t["convert"],
        "Parent sampling table": t["lookup"],
        "Other buffer work": t["buffers"] - t["lookup"],
        "Remaining stage overhead": t["fitness"] - t["prepare"] - t["demand"] - t["convert"] - t["buffers"],
    }
    print(path, len(rows), "runs")
    for name, value in parts.items():
        print(f"{name:35} {value:6.1f} us {value/t['fitness']:6.1%} of fitness")
    print(f"Fitness {t['fitness']:.1f} us of {t['wall']:.1f} us per tick ({t['fitness']/t['wall']:.1%})")


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(filename)
