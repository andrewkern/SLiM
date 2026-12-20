"""Plot mutually exclusive parts of the token pipeline from summary.csv."""
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
with (folder/"summary.csv").open() as f:
    rows = list(csv.DictReader(f))
groups = [
    ("Mutation and crossover handling", ["Mutation only", "Crossover only", "Mutation and crossover"]),
    ("Random draws and child setup", ["Draws and child initialization"]),
    ("Install inherited runs", ["Install runs"]),
    ("Parent lookup and transfers", ["Parent input packing", "GPU parent kernel", "Parent round trip overhead"]),
    ("Build GSL parent table", ["GSL parent table"]),
    ("Fitness kernel and filtering", ["GPU filter", "GPU merge interval"]),
    ("Fitness transfer and sync overhead", ["Fitness round trip overhead"]),
    ("GPU mutation tally", ["GPU tally"]),
    ("Count run uses", ["Count run uses"]),
    ("Tally transfer and sync overhead", ["Tally round trip overhead"]),
]
fig, ax = plt.subplots(figsize=(10, 6.3))
fig.subplots_adjust(left=.34, right=.95, top=.81, bottom=.15)
for age, dy, color in [("2n", -.17, "#92afca"), ("8n", .17, "#006b63")]:
    data = {r["part"]: float(r["us_per_generation"]) for r in rows if r["age"] == age}
    values = [sum(data[k] for k in keys) for _, keys in groups]
    bars = ax.barh([i+dy for i in range(len(groups))], values, height=.30, color=color,
                   label="20k generations" if age == "2n" else "80k generations")
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=9, color="#21364b")
ax.set_yticks(range(len(groups)), [name for name, _ in groups])
ax.invert_yaxis()
ax.set_xlim(0, 420)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e6edf2")
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=6)
ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0,1.01), frameon=False)
fig.text(.035,.925,"Where time goes in the GPU WF simulation", fontsize=18, weight="bold", color="#143953")
fig.text(.035,.875,"N = 10,000    /    A100 PCIe    /    Mean microseconds per generation", fontsize=11)
fig.text(.035,.035,"Selected intervals from instrumented runs. Transfer overhead includes launches, synchronization and timing.", fontsize=9)
fig.savefig(folder/"pipeline.png", dpi=150)
