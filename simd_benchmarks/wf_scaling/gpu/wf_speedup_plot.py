"""Plot every paired end-to-end timing relative to the previous GPU build."""
import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "results" / "gpu_wf_sparse"
with (folder / "timings.csv").open() as source:
    rows = list(csv.DictReader(source))

sizes = sorted({int(r["N"]) for r in rows})
ratios = [float(r["baseline_s"]) / float(r["gpu_s"]) for r in rows]
low = min(0.75, math.floor(4 * min(ratios)) / 4)
high = max(2.25, math.ceil(4 * max(ratios)) / 4)
ink, gray = "#15344a", "#53677b"
fig, ax = plt.subplots(figsize=(10, 4.7))
fig.subplots_adjust(left=.206, right=.88, top=.764, bottom=.188)
fig.text(.04, .91, "WF speedup over the previous GPU build", weight="bold", color=ink, size=16)
fig.text(.04, .852, "5,000 ticks  /  A100 PCIe 80 GB  /  Seeds 41 and 42", color=gray, size=10)
ax.set(xlim=(low - .055, high + .055), ylim=(-.5, 2 * len(sizes) - .5))
ticks = [i / 4 for i in range(round(low * 4), round(high * 4) + 1)]
ax.set_xticks(ticks, [f"{v:g}×" for v in ticks])
ax.tick_params(axis="x", length=0, labelsize=9, colors=gray, pad=7)
ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.grid(axis="x", color="#e5eaee", lw=.8)
ax.axvline(1, color=gray, lw=1)
ax.axvline(2, color=ink, lw=1.3, ls="--")
ax.text(2, 1.035, "2× target", transform=ax.get_xaxis_transform(), color=ink, size=9, ha="center")
for x, header in [(-.245, "Diploids"), (-.106, "Trees"), (1.037, "Overall")]:
    ax.text(x, 1.035, header, transform=ax.transAxes, size=9, color=gray)

for i, n in enumerate(sizes):
    y = 2 * (len(sizes) - i) - 1
    label = ax.get_yaxis_transform()
    ax.text(-.245, y - .5, f"{n:,}", transform=label, weight="bold", va="center", color=ink)
    if i:
        ax.axhline(y + .5, xmin=-.245, xmax=1.11, clip_on=False, color="#ebeff3", lw=1)
    for record, name, color in [(0, "Off", "#14689a"), (1, "On", "#af4b12")]:
        pairs = [r for r in rows if int(r["N"]) == n and int(r["record"]) == record]
        overall = mean(float(r["baseline_s"]) for r in pairs) / mean(float(r["gpu_s"]) for r in pairs)
        level = y - record
        ax.text(-.106, level, name, transform=label, color=color, va="center")
        ax.text(1.037, level, f"{overall:.2f}×", transform=label, color=color, va="center", weight="bold")
        # Put the two series on opposite sides of the pooled estimate.
        for series, side in [("1", 1), ("2", -1)]:
            group = [r for r in pairs if r["series"] == series]
            for j, r in enumerate(group):
                offset = side * (.205 + .16 * (j + .5) / len(group))
                ratio = float(r["baseline_s"]) / float(r["gpu_s"])
                ax.plot(ratio, level + offset, "o", color=color, alpha=.52, ms=4.6, mew=0)
        ax.plot(overall, level, "D", ms=8, color=color, mec="white", mew=1.1)

fig.text(.04, .049, "Dots show pairs in the first (upper) and second (lower) series. Diamonds show the ratio of mean times.",
         color=gray, size=9.5)
fig.savefig(folder / "paired.png", dpi=160)
