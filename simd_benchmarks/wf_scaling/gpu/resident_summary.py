"""Summarize the four CUDA modes, with seeds as the unit of comparison."""
import argparse
import csv
from pathlib import Path
from statistics import fmean, median, geometric_mean


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    print(path)
    times = {}
    comparison = any(r["build"] == "original" for r in rows)
    modes = ("original", "optimized", "gpu", "both") if comparison else ("gpu", "persist", "tally", "both")
    for mode in modes:
        subset = [r for r in rows if r["build"] == mode]
        times[mode] = []
        for seed in ("41", "42", "43"):
            trials = [r for r in subset if r["seed"] == seed]
            assert sorted(int(r["rep"]) for r in trials) == [1, 2, 3, 4]
            times[mode].append(median(float(r["wall_s"])*1000/400 for r in trials))

        def component(key, scale=1000):
            if not subset[0][key]:
                return "-"
            value = median(float(r[key]) for r in subset)*scale/400
            return f"{value:.3f}"

        ratios = [a/b for a, b in zip(times[modes[0]], times[mode])]
        print(f"{mode:8} {fmean(times[mode]):.3f} ms/gen  {geometric_mean(ratios):.3f}x",
              "per seed", *(f"{r:.3f}x" for r in ratios))
        if not subset[0]["packing_s"]:
            continue
        print("         fitness pack/device/scatter ms", component("packing_s"),
              component("device_roundtrip_s"), component("scatter_s"), "MB", component("bytes", 1e-6))
        if subset[0]["tally_hits"]:
            print("         tally pack/device ms", component("tally_pack_s"),
                  component("tally_device_s"), "MB", component("tally_bytes", 1e-6))
        for prefix in ("", "tally_"):
            if subset[0][prefix+"hits"]:
                hits, misses = [sum(int(r[prefix+k]) for r in subset) for k in ("hits", "misses")]
                print(f"         {prefix or 'fitness_'}hits {hits/(hits+misses):.2%}")

    if comparison:
        for mode in modes[:-1]:
            gain = geometric_mean(a/b for a, b in zip(times[mode], times["both"]))
            print(f"Combined vs {mode}: {gain:.3f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", type=Path)
    for path in parser.parse_args().replays:
        summarize(path)
