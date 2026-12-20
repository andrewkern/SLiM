"""Plot seed-level gains with identical CUDA controls in each replay window."""
import csv
from pathlib import Path
from statistics import geometric_mean, median

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parents[1] / "results" / "optimization"
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.5, 3.55))
fig.subplots_adjust(left=.21, bottom=.25, right=.97, top=.74, wspace=.11)
fig.suptitle("Speedup over compact CUDA fitness    /    N = 10,000", x=.04, y=.96,
             ha="left", color="#172f44", fontsize=15, weight="bold")
for ax, age in zip(axes, [2, 8]):
    with (folder/f"resident_{age}n.csv").open() as f:
        rows = list(csv.DictReader(f))
    values = {mode: [median(float(r["wall_s"]) for r in rows
                            if r["build"] == mode and r["seed"] == str(seed))
                     for seed in range(41, 44)] for mode in ("gpu", "persist", "tally", "both")}
    ax.axvline(1, color="#657380", lw=1.2, ls="--")
    for y, mode, color in [(2, "persist", "#225886"), (1, "tally", "#bc5017"), (0, "both", "#01836e")]:
        gains = [a/b for a, b in zip(values["gpu"], values[mode])]
        mean = geometric_mean(gains)
        ax.plot([min(gains), max(gains)], [y, y], color=color, lw=1.4)
        ax.scatter(gains, [y]*3, s=38, facecolor="white", edgecolor=color, zorder=3)
        ax.scatter(mean, y, marker="D", s=48, color=color, zorder=4)
        ax.text(mean, y+.21, f"{mean:.2f}×", ha="center", color=color, weight="bold")
    ax.set(title=f"After {age*10000:,} generations", xlim=(.94, 1.44), ylim=(-.48, 2.65))
    ax.set_yticks([2, 1, 0], ["Persistent fitness", "GPU tally", "Both"])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e0e6eb", lw=.65)
    ax.set_axisbelow(True)
fig.text(.04, .055, "Circles show the three seed medians relative to the control. Diamonds show their geometric mean.", fontsize=9)
fig.savefig(folder/"resident.png", dpi=160)
