"""Summarize 400-generation --pipeline replays alongside separate release runs."""
import csv
from pathlib import Path
from statistics import fmean, median
import sys


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(folder, age):
    runs = read(folder / f"release_{age}.csv")
    stages = read(folder / f"stages_{age}.csv")
    controls = read(folder.parent / "inheritance" / f"parents_{age}.csv")
    seeds = ("41", "42", "43")
    for rows in (runs, stages):
        assert sorted((r["seed"], r["rep"]) for r in rows) == [(s, i) for s in seeds for i in "123"]
        assert all(r["build"] == "tokens" for r in rows)
    for seed in seeds:
        matched = [r for r in runs + stages + controls if r["seed"] == seed]
        assert any(r["build"] == "original" for r in matched)
        assert len({(r["warmup"], r["mutations"], r["selected"], r["next_rng"]) for r in matched}) == 1
    release = [median(float(r["wall_s"]) for r in runs if r["seed"] == s)*2500 for s in seeds]
    t = {k[:-2]: fmean(float(r[k]) for r in stages)*2500 for k in stages[0] if k.endswith("_s")}
    events = sum(t[k] for k in ("mutation", "crossover", "combined"))
    count = sum(float(r[k+"_count"]) for r in stages for k in ("mutation", "crossover", "combined"))
    batched = sum(float(r["parent_batches"]) for r in stages)
    print(f"{age} release {fmean(release):.1f} us, seed range {min(release):.1f}–{max(release):.1f}")
    print(f"{batched:.0f} batches, {count/batched:.1f} eventful gametes/batch ({count/batched/20000:.2%})")
    totals = {"offspring": t["offspring"], "fitness": t["fitness"], "registry": t["registry"]}
    totals["other"] = t["wall"] - sum(totals.values())
    parts = {
        "offspring": {
            "Draws and child initialization": t["draw_loop"]-events,
            "Mutation only": t["mutation"],
            "Crossover only": t["crossover"],
            "Mutation and crossover": t["combined"],
            "Parent input packing": t["parent_pack"],
            "GPU parent kernel": t["parent_kernel"],
            "Parent round trip overhead": t["parent_trip"]-t["parent_kernel"],
            "Install runs": t["install"],
        },
        "fitness": {
            "GSL parent table": t["lookup"],
            "Pack runs, phenotypes and effects": t["packing"],
            "GPU filter": t["filter_kernel"],
            "GPU merge interval": t["fitness_kernel"]-t["filter_kernel"],
            "Fitness round trip overhead": t["device_roundtrip"]-t["fitness_kernel"],
            "Phenotype writeback": t["scatter"],
            "Convert to fitness": t["convert"],
        },
        "registry": {
            "Count run uses": t["usage"],
            "Pack tally": t["tally_pack"],
            "GPU tally": t["tally_kernel"],
            "Tally round trip overhead": t["tally_device"]-t["tally_kernel"],
            "Reclaim runs": t["reclaim"],
            "Mutation removal": t["removal"],
            "Deduplicate runs": t["unique"],
        },
    }
    def row(stage, name, value):
        return [age, stage, name, round(value, 2), round(100*value/t["wall"], 2)]
    yield row("all", "Instrumented wall", t["wall"])
    for stage, total in totals.items():
        yield row(stage, "Total", total)
        if stage in parts:
            bucket = parts[stage]
            bucket["Remaining"] = total - sum(bucket.values())
            for name, value in bucket.items():
                yield row(stage, name, value)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = [row for age in ("2n", "8n") for row in summarize(folder, age)]
    with (folder/"summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["age", "stage", "part", "us_per_generation", "percent_wall"])
        writer.writerows(rows)
