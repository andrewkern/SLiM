"""Summarize paired replays, WF timers and host perf samples from the GPU branch."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import fmean, geometric_mean, median
import subprocess


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def replays(raw, out):
    summary = []
    for age in ("2n", "8n"):
        with (raw/f"paired_{age}.csv").open() as f:
            runs = list(csv.DictReader(f))
        with (raw/f"stages_{age}.csv").open() as f:
            stages = list(csv.DictReader(f))
        if len(stages) != 3 or len(runs) != 27:
            raise ValueError("Expected three complete seeds")
        pairs = []
        for seed in ("41", "42", "43"):
            trial = [r for r in runs if r["seed"] == seed]
            profile, = [r for r in stages if r["seed"] == seed]
            if len({(r["mutations"], r["selected"], r["next_rng"]) for r in trial+[profile]}) != 1:
                raise ValueError(f"Replay mismatch at {age} seed {seed}")
            times = []
            for mode in ("original", "both"):
                values = [float(r["wall_s"])*2.5 for r in trial if r["build"] == mode]
                assert len(values) == 4
                times.append(median(values))
            pairs.append(times)
        ratios = [a/b for a, b in pairs]
        row = dict(age=age, stock_ms=fmean(a for a,b in pairs), gpu_ms=fmean(b for a,b in pairs),
                   speedup=geometric_mean(ratios), minimum=min(ratios), maximum=max(ratios))
        for key in stages[0]:
            if key.endswith("_s"):
                row["profile_"+key[:-2]+"_ms"] = fmean(float(r[key])*2.5 for r in stages)
        summary.append({k:round(v, 6) if isinstance(v, float) else v for k,v in row.items()})
    write(out/"summary.csv", summary)


def samples(path):
    cmd = ["perf", "script", "-i", path, "-F", "time,period,ip,sym,dso"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as p:
        for line in p.stdout:
            fields = line.split(maxsplit=3)
            if len(fields) < 4:
                continue
            t, period, ip, rest = fields
            name, _, lib = rest.strip().rpartition(" (")
            if "libcuda.so" in lib:
                name = "CUDA driver"
            elif name.startswith("0x") or not name:
                name = "unresolved"
            yield float(t.rstrip(":")), int(period), name
        if p.wait():
            raise RuntimeError("perf script failed")


def continuous(raw, out):
    log = [s.split() for s in (raw/"gpu.log").read_text().splitlines() if s.startswith("BLOCK ")]
    assert [int(r[1]) for r in log] == list(range(0,102001,2000))
    costs = {0: [0.0]*6}
    for line in (raw/"gpu.err").read_text().splitlines():
        parts = line.split()
        if not parts or parts[0] not in ("COST", "TALLY") or int(parts[1]) % 2000:
            continue
        tick = int(parts[1])
        row = costs.setdefault(tick, [None]*6)
        if parts[0] == "COST":
            row[:3] = map(float, parts[2:5])
        else:
            assert int(parts[2]) == tick
            row[3:5] = map(float, parts[3:5])
            row[5] = float(parts[5])
    blocks = []
    for a,b in zip(log, log[1:]):
        tick = int(b[1])
        diff = [(y-x)/2 for x,y in zip(costs[tick-2000], costs[tick])]
        blocks.append(dict(tick=tick, wall_ms=(float(b[2])-float(a[2]))/2,
                           cpu_ms=(float(b[3])-float(a[3]))/2, mutations=b[4], selected=b[5],
                           fit_pack_ms=diff[0], fit_trip_ms=diff[1], fit_scatter_ms=diff[2],
                           tally_pack_ms=diff[3], tally_trip_ms=diff[4], tally_MB=diff[5]/1e9))
    write(out/"continuous.csv", blocks)
    perf = list(samples(raw/"gpu.data"))
    offset = perf[-1][0]-float(log[-1][2])
    rows = []
    for window, lo, hi in [("early",0,1),("2N",10,11),("late",40,51),("full",0,51)]:
        begin, end = float(log[lo][2])+offset+.2, float(log[hi][2])+offset-.2
        total = Counter()
        for t, period, name in perf:
            if begin <= t < end:
                total[name] += period
        for name, weight in total.most_common(25):
            rows.append(dict(window=window, symbol=name, cycles=weight,
                             percent=round(100*weight/sum(total.values()),3)))
    write(out/"hotspots.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    replays(args.raw, args.out)
    if args.continuous:
        continuous(args.raw, args.out)
