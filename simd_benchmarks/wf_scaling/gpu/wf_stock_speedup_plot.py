"""Plot end-to-end GPU speedup over stock SLiM for WF and 2D spatial nonWF."""
import argparse
import csv
import math
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import NamedTuple
from xml.dom import minidom

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


RESULTS = Path(__file__).resolve().parents[1] / "results"
WF = RESULTS / "gpu_wf_sparse"
SPATIAL = RESULTS / "gpu_spatial"
TITLE = "GPU speedup over stock SLiM"
INK = "#142844"
SIZES = {100: "100", 1000: "1k", 10000: "10k", 100000: "100k"}
SERIES = (
    ("off", "o", "#144BD2", "#073FAF"),
    ("on", "D", "#D94221", "#B9371A"),
)


class Timing(NamedTuple):
    stock: float
    gpu: float
    pairs: tuple

    @property
    def ratio(self):
        return self.stock / self.gpu


def summarize(rows):
    # WF repeats one archived stock measurement per seed. Spatial nonWF
    # measures fresh stock time for every pair. Give each seed equal weight.
    archive = "stock_archive_s" in rows[0]
    stock_key = "stock_archive_s" if archive else "stock_s"
    if {r["seed"] for r in rows} != {"41", "42"}:
        raise ValueError("Expected both benchmark seeds 41 and 42")
    stock, gpu = [], []
    for seed in ("41", "42"):
        group = [r for r in rows if r["seed"] == seed]
        reference = [float(r[stock_key]) for r in group]
        candidate = [float(r["gpu_s"]) for r in group]
        if not all(math.isfinite(t) and t > 0 for t in reference + candidate):
            raise ValueError("Wall times must be finite and positive")
        if archive and len(set(reference)) != 1:
            raise ValueError(f"Expected one archived time for seed {seed}")
        stock.append(mean(reference))
        gpu.append(mean(candidate))
    # For WF a single archived stock run serves multiple GPU runs, so
    # there is no independent stock/GPU pair for each repetition.
    pairs = () if archive else tuple(float(r["stock_s"]) / float(r["gpu_s"]) for r in rows)
    return Timing(mean(stock), mean(gpu), pairs)


def measurements(*paths, spatial=False):
    groups = defaultdict(list)
    durations = set()
    seen = set()
    for path in paths:
        with path.open() as source:
            reader = csv.DictReader(source)
            fields = set(reader.fieldnames or ())
            if "gpu_edge_sorts" in fields:
                raise ValueError(f"Exclude diagnostic runs from the timing plot: {path}")
            expected = {"ticks", "stock_s"} if spatial else {"generations", "stock_archive_s"}
            if not expected.issubset(fields):
                raise ValueError(f"Expected timing columns {sorted(expected)} in {path}")
            for row in reader:
                n, record = int(row["N"]), int(row["record"])
                key = (n, record, row["seed"], row.get("series"), row["repeat"])
                if key in seen:
                    raise ValueError(f"Duplicate timing in {path}: {key}")
                seen.add(key)
                durations.add(int(row["ticks" if spatial else "generations"]))
                groups[n, record].append(row)
    if len(durations) != 1 or set(groups) != {(n, r) for n in SIZES for r in (0, 1)}:
        raise ValueError(f"Expected one duration and all sizes and recording settings in {paths}")
    return durations.pop(), {key: summarize(group) for key, group in groups.items()}


def save_svg(fig, path, description, tooltips):
    # Keep every measured speedup available on hover without labeling every point.
    svg = BytesIO()
    fig.savefig(svg, format="svg", metadata={"Title": TITLE, "Date": None})
    with minidom.parseString(svg.getvalue()) as doc:
        desc = doc.createElement("desc")
        desc.appendChild(doc.createTextNode(description + " " + ". ".join(tooltips.values())))
        doc.documentElement.insertBefore(desc, doc.getElementsByTagName("metadata")[0])
        for group in doc.getElementsByTagName("g"):
            key = group.getAttribute("id")
            if key in tooltips:
                title = doc.createElement("title")
                title.appendChild(doc.createTextNode(tooltips[key]))
                group.insertBefore(title, group.firstChild)
        path.write_bytes(doc.toxml(encoding="utf-8"))


def panel(ax, model, ticks, timings, tooltips):
    spatial = model == "spatial"
    name = "2D spatial nonWF" if spatial else "Wright–Fisher"
    sizes = list(SIZES)
    ax.set_title(f"{name} · {ticks:,} ticks", loc="left", fontsize=13,
                 weight="bold", color=INK, pad=12)
    ax.spines[:].set_visible(False)
    ax.set_xticks(sizes, SIZES.values())
    # Allow the complete outer circles, including their hover targets,
    # to fit inside the clipping rectangle at the ends of the log axis.
    ax.set_xlim(sizes[0] / 1.5, sizes[-1] * 1.5)
    ax.tick_params(length=0, pad=6.5, colors="#334961", labelsize=11.5)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(NullLocator())
    levels = (.1, 1, 10, 100)
    ax.set_yticks(levels, [f"{v:g}×" for v in levels])
    for value, label in zip(levels, ax.get_yticklabels()):
        if value == 1:
            ax.axhline(1, color="#718599", lw=1.15, ls=(0, (4, 3)), zorder=0)
            label.set(color=INK, weight="heavy")
        else:
            ax.axhline(value, color="#DCE3EB", lw=.7, zorder=0)
    if spatial:
        ax.tick_params(labelleft=False)

    for record, (setting, marker, color, ink) in enumerate(SERIES):
        values = [timings[n, record].ratio for n in sizes]
        # The spatial traces nearly coincide. Keep both visible without
        # moving a measurement off its true position.
        width = (4.4, 2.1)[record] if spatial else 2.9
        ax.plot(sizes, values, color=color, lw=width, solid_capstyle="round")
        for n, value in zip(sizes, values):
            size = (14, 7) if spatial or n == sizes[-1] else (9, 7.6)
            key = f"speedup-{model}-{n}-{record}"
            timing = timings[n, record]
            tooltips[key] = (f"{name} · N = {n:,} · Tree recording {setting} · {value:.2f}×"
                             f"\nStock {timing.stock:.3f} s · GPU {timing.gpu:.3f} s")
            if timing.pairs:
                pairs = timing.pairs
                tooltips[key] += f"\nRange over {len(pairs)} pairs · {min(pairs):.3f}–{max(pairs):.3f}×"
            ax.plot(n, value, marker=marker, ms=size[record], color=color,
                    mec="white", mew=1.15, zorder=3 + record, gid=key)

        other = timings[sizes[-1], 1 - record].ratio
        above = values[-1] > other or (values[-1] == other and not record)
        ax.annotate(f"{values[-1]:.2f}×", (sizes[-1], values[-1]),
                    xytext=(10, 9 if above else -9), textcoords="offset points",
                    va="center", color=ink, weight="heavy", fontsize=12)


@plt.rc_context({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "DejaVu Sans"],
    "font.size": 12,
    "font.weight": "medium",
    "svg.hashsalt": "slim-gpu-speedup",
})
def plot(out, spatial_timings=(SPATIAL / "timings.csv",)):
    wf_ticks, wf = measurements(WF / "timings.csv")
    spatial_ticks, spatial = measurements(*spatial_timings, spatial=True)
    description = (
        f"Wright–Fisher ({wf_ticks:,} ticks) and 2D spatial nonWF ({spatial_ticks:,} ticks). "
        "Mean stock time divided by mean GPU time, with both seeds weighted equally. "
        "WF uses archived stock times. Spatial nonWF uses paired timings. "
        "Both panels share logarithmic axes. The dashed line marks equal time."
    )
    fig = plt.figure(figsize=(7, 4.05), facecolor="white")
    fig.text(.042, .92, TITLE, fontsize=17, weight="heavy", va="center", color=INK)
    handles = [Line2D([], [], color=c, marker=m, lw=2.8, ms=8, mec="white", label=f"Trees {setting}")
               for setting, m, c, _ in SERIES]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.972, .92),
               frameon=False, ncol=2, fontsize=11.5, labelcolor=INK,
               handlelength=1.65, columnspacing=1.1, handletextpad=.4, borderaxespad=0, borderpad=0)
    tooltips = {}
    all_ratios = [t.ratio for t in (*wf.values(), *spatial.values())]
    for left, model, ticks, timings in ((.107, "wf", wf_ticks, wf),
                                        (.562, "spatial", spatial_ticks, spatial)):
        ax = fig.add_axes((left, .177, .313, .53), xscale="log", yscale="log")
        ax.set_ylim(min(all_ratios) * .6, max(all_ratios) * 1.8)
        panel(ax, model, ticks, timings, tooltips)
    fig.text(.5, .053, "Target population size (diploids)", ha="center", va="center",
             fontsize=12, color=INK)

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "slim_gpu_speedup.png", dpi=300,
                metadata={"Title": TITLE, "Description": description})
    save_svg(fig, out / "slim_gpu_speedup.svg", description, tooltips)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=WF)
    parser.add_argument("--spatial", type=Path, nargs="+", default=[SPATIAL / "timings.csv"],
                        help="one or more CSV files from spatial_benchmark.py")
    args = parser.parse_args()
    plot(args.out, args.spatial)
