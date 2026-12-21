"""Plot end-to-end speedup over archived serial SLiM for the sparse WF benchmark."""
import argparse
import csv
import math
from io import BytesIO
from pathlib import Path
from statistics import mean
from xml.dom import minidom

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


RESULTS = Path(__file__).resolve().parents[1] / "results" / "gpu_wf_sparse"
TITLE = "GPU speedup over stock SLiM"
DESCRIPTION = (
    "Wright–Fisher simulations with selection and recombination, 5,000 ticks on one A100. "
    "Speedup divides mean archived stock wall time by mean GPU wall time, weighting both "
    "seeds equally. Both axes are logarithmic."
)
INK = "#142844"
SERIES = (
    ("Tree recording off", "o", "#144BD2", "#073FAF"),
    ("Tree recording on", "D", "#D94221", "#B9371A"),
)


def speedup(rows):
    # Each stock measurement is repeated in the CSV for each paired GPU run.
    # Average within seed before giving the two seeds equal weight.
    stock, gpu = [], []
    for seed in ("41", "42"):
        group = [r for r in rows if r["seed"] == seed]
        archived = {float(r["stock_archive_s"]) for r in group}
        if len(archived) != 1:
            raise ValueError(f"Expected one archived time for seed {seed}")
        stock.append(archived.pop())
        gpu.append(mean(float(r["gpu_s"]) for r in group))
    return mean(stock) / mean(gpu)


def save_svg(fig, path, tooltips):
    # Keep exact speedups available on hover without printing all eight labels.
    svg = BytesIO()
    fig.savefig(svg, format="svg", metadata={"Title": TITLE, "Date": None})
    with minidom.parseString(svg.getvalue()) as doc:
        desc = doc.createElement("desc")
        desc.appendChild(doc.createTextNode(DESCRIPTION + " " + ". ".join(tooltips.values())))
        doc.documentElement.insertBefore(desc, doc.getElementsByTagName("metadata")[0])
        for group in doc.getElementsByTagName("g"):
            key = group.getAttribute("id")
            if key in tooltips:
                title = doc.createElement("title")
                title.appendChild(doc.createTextNode(tooltips[key]))
                group.insertBefore(title, group.firstChild)
        path.write_bytes(doc.toxml(encoding="utf-8"))


@plt.rc_context({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "font.size": 12,
    "font.weight": "medium",
    "svg.hashsalt": "slim-gpu-speedup",
})
def plot(out):
    with (RESULTS / "timings.csv").open() as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("No timings found")
    sizes = sorted({int(r["N"]) for r in rows})
    ratios = {
        (n, record): speedup([r for r in rows if int(r["N"]) == n and int(r["record"]) == record])
        for n in sizes for record in (0, 1)
    }

    low, high = min(ratios.values()), max(ratios.values())
    if len(sizes) < 2 or not all(math.isfinite(r) and r > 0 for r in ratios.values()):
        raise ValueError("Expected positive speedups at multiple population sizes")

    fig = plt.figure(figsize=(7, 4.3), facecolor="white")
    fig.text(.036, .912, TITLE, fontsize=18, color=INK, weight="heavy", va="center")
    # Reserve the right margin for the two nearly coincident endpoint values.
    ax = fig.add_axes((.108, .17, .715, .65), xscale="log", yscale="log")
    ax.spines[:].set_visible(False)
    ax.set_xticks(sizes, [f"{n:,}" for n in sizes])
    ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.16)
    ax.set_xlabel("Diploid population size", labelpad=7, weight="medium", color=INK)
    ymin, ymax = min(1, low) * .64, max(1, high) * 1.7
    ticks = [10**k for k in range(math.ceil(math.log10(ymin)), math.floor(math.log10(ymax)) + 1)]
    ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
    ax.set_ylim(ymin, ymax)
    ax.tick_params(length=0, pad=7, colors="#334961")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    for value, label in zip(ticks, ax.get_yticklabels()):
        if value == 1:
            ax.axhline(1, color="#718599", lw=1.15, ls=(0, (4, 3)), zorder=0)
            label.set(color=INK, weight="heavy")
        else:
            ax.axhline(value, color="#DCE3EB", lw=.7, zorder=0)

    tooltips = {}
    for record, (name, marker, color, ink) in enumerate(SERIES):
        values = [ratios[n, record] for n in sizes]
        ax.plot(sizes, values, color=color, lw=3.4, solid_capstyle="round")
        for n, value in zip(sizes, values):
            # Nest the last diamond in the circle at the measured coordinates.
            size = (15.8, 7.8) if n == sizes[-1] else (11, 9.2)
            key = f"speedup-{n}-{record}"
            tooltips[key] = f"{n:,} diploids · {name} · {value:.2f}×"
            ax.plot(n, value, marker=marker, ms=size[record], color=color,
                    mec="white", mew=1.15, zorder=3 + record, gid=key)

        j = -2 if record else 1
        ax.annotate(name, (sizes[j], values[j]), textcoords="offset points",
                    xytext=(-8, 8) if record else (10, -9),
                    ha="right" if record else "left", va="bottom" if record else "top",
                    fontsize=13, weight="bold", color=ink)
        ax.annotate(f"{values[-1]:.2f}×", (sizes[-1], values[-1]),
                    xytext=(12, -9.5 if record else 9.5), textcoords="offset points",
                    va="center", color=ink, weight="heavy", fontsize=14.7)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "slim_gpu_speedup.png", dpi=300,
                metadata={"Title": TITLE, "Description": DESCRIPTION})
    save_svg(fig, out / "slim_gpu_speedup.svg", tooltips)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=RESULTS)
    plot(parser.parse_args().out)
