"""Draw the spatial results using only the saved timing CSVs."""
import csv
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "gpu"))
from spatial_summary import summaries

INK = "#142844"
MUTED = "#50617A"
OFF = "#154ED1"
ON = "#C73B1D"


def data():
    values = {}
    for name in ("timings", "batch", "long"):
        with (HERE / f"{name}.csv").open() as source:
            for n, ticks, record, control, mode, jobs, _, _, _, ratio, low, high in summaries(csv.DictReader(source)):
                if control == "zero-alloc":
                    continue  # The other long-run control supplies the plotted comparison.
                key = (n, ticks, jobs, record)
                if key in values or (mode == "batch") != (jobs > 1):
                    raise ValueError(f"Ambiguous timings for {key}")
                values[key] = ratio, low, high
    return values


def label(speed):
    digits = 2 if speed < 1 else 1 if speed < 100 else 0
    return f"{speed:.{digits}f}×"


def draw(values):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "svg.fonttype": "none",
                         "svg.hashsalt": "slim-spatial", "axes.linewidth": 0})
    sizes = sorted({n for n, ticks, jobs, _ in values if ticks == 140 and jobs == 1})
    top = 3 + len(sizes)
    height = 7.0 + (len(sizes) - 5) * 0.545
    fig = plt.figure(figsize=(11.6, height), dpi=110)
    ax = fig.add_axes((0.235, 0.777 / height, 0.529, 1.0 - 2.037 / height))
    fig.text(.035, 1 - .476 / height, "GPU speedup in a periodic 2D habitat", fontsize=21, weight="bold")
    fig.text(.035, 1 - .791 / height, "Mean stock SLiM time ÷ mean GPU time, including startup and output · Shading shows the range · Log scale",
             fontsize=12, color=MUTED)
    ax.set_xscale("log")
    ax.set(xlim=(.132, max(475, max(v[2] for v in values.values())*1.12)), ylim=(-.56, top+.57), yticks=[])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([])
    transform = ax.get_yaxis_transform()

    def text(x, y, value, color=INK, size=12, bold=False, align="left"):
        ax.text(x, y, value, transform=transform, va="center", ha=align, color=color,
                fontsize=size, weight="bold" if bold else "normal", clip_on=False)

    for mark in (.2, 1, 10, 100, 200):
        highlight = mark == 200
        color = INK if highlight or mark == 1 else MUTED
        ax.axvline(mark, c=INK if highlight else "#A1B0C4" if mark == 1 else "#DBE1EA",
                   lw=1.1 if highlight or mark == 1 else .7, ls=(0, (3, 3)) if highlight else "-", zorder=0)
        ax.text(mark, top+.97, f"{mark}×", ha="center", va="center", fontsize=10.5,
                color=color, weight="bold" if highlight else "normal")
    text(-.378, top+.97, "140 ticks · single runs", size=11.5, bold=True)
    text(1.168, top+.97, "Trees off", OFF, 11.5, True, "right")
    text(1.365, top+.97, "Trees on", ON, 11.5, True, "right")
    text(-.378, 3, "Starting N = 10,000", size=11.5, bold=True)
    rows = [(top-i, f"N = {n:,}", (n, 140, 1)) for i, n in enumerate(sizes)]
    rows.extend([(2, "1,000 ticks", (10000, 1000, 1)), (1, "2,200 ticks", (10000, 2200, 1)),
                 (0, "64 seeds × 140 ticks", (10000, 140, 64))])
    for y, title, key in rows:
        text(-.353, y, title)
        for record, color, dy, col, marker in ((0, OFF, .125, 1.168, "o"), (1, ON, -.125, 1.365, "D")):
            value, low, high = values[(*key, record)]
            ax.plot([low, high], [y+dy]*2, color=color, alpha=.23, lw=7.4, solid_capstyle="butt")
            ax.plot([1, value], [y+dy]*2, color=color, lw=2.7, solid_capstyle="round")
            ax.plot(value, y+dy, marker=marker, color=color, ms=7 if not record else 6,
                    mec="white", mew=.55)
            text(col, y, label(value), color, 12, value >= 200, "right")
    fig.text(.035, .336 / height, "Long runs with trees set the unused Z coordinate to zero before export. The 64 seeds run in one GPU process.",
             color=MUTED, fontsize=10)
    return fig


if __name__ == "__main__":
    path = HERE / "speedup.svg"
    draw(data()).savefig(path, metadata={"Date": None,
        "Title": "Spatial nonWF speed relative to serial SLiM",
        "Description": "Blue circles show runs without tree recording. Red diamonds include recording. The shaded spans give the range of observed speedups. The dashed guide marks 200 times stock."})
    # Strip the whitespace Matplotlib leaves at the end of path segments.
    path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
