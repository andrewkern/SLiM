"""Rebuild the WF and three-panel summary from verified process times (standard library only)."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import fmean, median
from typing import NamedTuple
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#112846", "#50617a", "#d6dfeb"
OFF, ON = "#1654d8", "#cf421d"
SCALE = {"wf": ("Nonspatial Wright–Fisher", 5000), "periodic": ("Periodic 2D nonWF", 140)}


class Result(NamedTuple):
    stock: float
    gpu: float
    speed: float
    low: float
    high: float


def load(path):
    groups = defaultdict(lambda: defaultdict(lambda: {"stock": {}, "gpu": {}}))
    checks = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            model, n, ticks, rec = row["model"], int(row["N"]), int(row["ticks"]), int(row["record"])
            key = (model, n, ticks, rec)
            seed, rep = int(row["seed"]), int(row["repeat"])
            seconds = float(row["wall_s"])
            run = groups[key][seed][row["engine"]]
            if not 0 < seconds < math.inf or min(n, ticks, rep) < 1 or rep in run:
                raise ValueError(f"Invalid time, size or repeated process at {key}")
            fingerprint = (int(row["trees"]), row["stdout_sha256"])
            if (rec != int(fingerprint[0] > 0) or len(fingerprint[1]) != 64 or
                    checks.setdefault((key, seed), fingerprint) != fingerprint):
                raise ValueError(f"Conflicting outputs at {key}, seed {seed}")
            run[rep] = seconds

    stats = {}
    for key, seeds in groups.items():
        if set(seeds) != {41, 42}:
            raise ValueError(f"Missing seed at {key}")
        stock, gpu, ratios = [], [], []
        for engines in seeds.values():
            a, b = engines["stock"], engines["gpu"]
            if not a or set(a) != set(range(1, 1+len(a))) or set(b) != {1, 2, 3}:
                raise ValueError(f"Incomplete repeats at {key}")
            stock.append(fmean(a.values()))
            gpu.append(median(b.values()))
            ratios.extend(stock[-1]/t for t in b.values())
        s, g = fmean(stock), fmean(gpu)
        stats[key] = Result(s, g, s/g, min(ratios), max(ratios))

    sizes = sorted({n for model, n, _, _ in stats if model in SCALE})
    expected = {(m, n, SCALE[m][1], r) for m, n, r in product(SCALE, sizes, (0, 1))}
    if not sizes or {key for key in stats if key[0] in SCALE} != expected:
        raise ValueError("Missing or inconsistent scaling comparison")
    return sizes, stats


def label(ratio):
    decimals = 2 if ratio < 1 else 1 if ratio < 100 else 0
    return f"{ratio:.{decimals}f}×"


def element(parent, tag, **attrs):
    attrs = {k.replace("_", "-"): f"{v:.2f}" if isinstance(v, float) else str(v)
             for k, v in attrs.items()}
    return ET.SubElement(parent, tag, attrs)


def text(parent, x, y, message, color=INK, size=16, anchor="start", bold=False):
    element(parent, "text", x=x, y=y, font_size=size, text_anchor=anchor,
            font_weight=700 if bold else 400, fill=color).text = message


def line(parent, x, y, end, bottom, color=GRID, width=1):
    return element(parent, "line", x1=x, y1=y, x2=end, y2=bottom, stroke=color, stroke_width=width)


def symbol(parent, x, y, rec):
    if rec:
        element(parent, "path", d=f"M{x:.2f},{y-6:.1f}l6,6 -6,6 -6,-6Z", fill=ON, stroke="white")
    else:
        element(parent, "circle", cx=x, cy=y, r=5, fill=OFF, stroke="white")


def mark(parent, x, y, width, position, baseline, rec, result, title, height):
    color = ON if rec else OFF
    group = element(parent, "g")
    element(group, "title").text = (
        f"{title} · Trees {('off', 'on')[rec]}\n"
        f"Stock {result.stock:.3f} s · GPU {result.gpu:.3f} s\n"
        f"Speedup {result.speed:.2f}× · Run range {result.low:.2f}–{result.high:.2f}×")
    line(group, position(result.low), y, position(result.high), y, color, 11).set("opacity", ".22")
    line(group, position(baseline), y, position(result.speed), y, color, 4)
    symbol(group, position(result.speed), y, rec)
    element(group, "rect", x=x, y=y-height/2, width=width, height=height, fill="transparent")


def grid(svg, pos, ticks, y, bottom, log=False):
    for v in ticks:
        x = pos(v)
        color = "#74859e" if v == 200 else "#91a0b5" if v == 1 else GRID
        rule = line(svg, x, y+12, x, bottom, color, 1.4 if v in (1, 200) else 1)
        if v == 200:
            rule.set("stroke-dasharray", "4 4")
        offset = {100: -8, 200: 8}.get(v, 0) if log else 0
        text(svg, x+offset, y, f"{v}×", INK if v in (1, 200) else MUTED, 14, "middle", v == 200)


def scaling(svg, model, sizes, stats, left, width, maximum):
    name, ticks = SCALE[model]
    text(svg, left, 106, name, size=21, bold=True)
    text(svg, left+width, 106, f"{ticks:,} ticks", MUTED, 16, "end")

    def pos(value):
        return left + width * math.log(value / .068) / math.log(maximum / .068)

    grid(svg, pos, (.1, 1, 10, 100, 200), 141, 158+42*len(sizes), log=True)
    for rec, color in enumerate((OFF, ON)):
        column = left+width+73+81*rec
        text(svg, column, 141, ("Off", "On")[rec], color, 15, "end", True)
        for i, n in enumerate(sizes):
            result = stats[model, n, ticks, rec]
            y = 179+i*42
            mark(svg, left, y+(6.5 if rec else -6.5), width, pos, 1, rec, result, f"{name} · N = {n:,}", 13)
            text(svg, column, y+5.5, label(result.speed), color, 16, "end", result.speed >= 200)


def bounded(svg, y, rows):
    text(svg, 38, y, "Bounded 2D nonWF", size=22, bold=True)
    text(svg, 1400, y, "kr-colab / spatial_sims_standard", MUTED, 15, "end")
    y += 38
    for x, name in ((38, "Model"), (339, "Founders"), (438, "Ticks"),
                    (1160, "Stock (s)"), (1273, "GPU (s)"), (1400, "Speedup")):
        text(svg, x, y, name, size=15, anchor="start" if x == 38 else "end", bold=True)
    maximum = 50 * math.ceil(max(v.high for _, v in rows)/50)
    def pos(value):
        return 486 + 548 * value / maximum
    grid(svg, pos, range(0, maximum+1, 50), y, y+15+36*len(rows))
    for i, ((name, n, ticks, rec), result) in enumerate(rows):
        center = y + 33 + 36*i
        mark(svg, 486, center, 548, pos, 0, rec, result, f"{name} · {n:,} founders · {ticks:,} ticks", 35)
        text(svg, 38, center+5, name)
        for x, s in ((339, f"{n:,}"), (438, f"{ticks:,}"),
                     (1160, f"{result.stock:.2f}"), (1273, f"{result.gpu:.3f}")):
            text(svg, x, center+5, s, MUTED if x < 486 else INK, 16, "end")
        text(svg, 1400, center+5, f"{result.speed:.1f}×", ON if rec else OFF, 17, "end", True)


def draw(sizes, stats, info, combined=True):
    rows = [(k, v) for k, v in stats.items() if k[0] not in SCALE] if combined else []
    split = 180 + 42 * len(sizes)
    width = 1440 if combined else 1050
    height = split + 51 + (115 + 36*len(rows) if rows else 0)
    title = "GPU speedup over stock SLiM"
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width),
                     height=str(height), viewBox=f"0 0 {width} {height}",
                     attrib={"font-family": "DejaVu Sans, Arial, sans-serif", "role": "img",
                             "style": "max-width:100%; height:auto"})
    element(svg, "title").text = title
    element(svg, "desc").text = ("Blue circles show tree recording off and orange diamonds show recording on. "
                                 "The scaling panels use logarithmic axes with bars starting at 1×. "
                                 "The shaded intervals span six launches. Hover for elapsed seconds.")
    element(svg, "rect", width=width, height=height, fill="white")
    text(svg, 38, 46, title, size=30, bold=True)
    for r in (0, 1):
        x = width - 461 + r*145
        symbol(svg, x, 39, r)
        text(svg, x+15, 45, ("Trees off", "Trees on")[r], ON if r else OFF, 17, bold=True)
    text(svg, width-40, 45, info["hardware"], MUTED, 17, "end")
    line(svg, 38, 69, width-40, 69)
    text(svg, 38, 141, "Starting N", size=15, bold=True)
    for i, n in enumerate(sizes):
        text(svg, 123, 184.5 + 42*i, f"{n:,}", anchor="end")
    maximum = max(475, 1.1*max(v.high for k, v in stats.items() if k[0] in SCALE))
    scaling(svg, "wf", sizes, stats, 152, 438 if combined else 700, maximum)
    if combined:
        scaling(svg, "periodic", sizes, stats, 807, 438, maximum)
    if rows:
        line(svg, 38, split, 1400, split)
        bounded(svg, split+39, rows)
    scales = "Log scale above, linear below" if rows else "Log scale"
    text(svg, 38, height-20, "Stock time ÷ GPU time   ·   Includes startup and output   ·   "
         f"{scales}   ·   Shading spans six runs", MUTED, 14)
    build = info["gpu"]
    caption = build["version"].replace(" version ", " ") + "   /   " + build["commit"][:8]
    text(svg, width-40, height-20, caption, MUTED, 14, "end")
    return svg


def save(svg, out):
    ET.indent(svg)
    temp = out.with_suffix(".svg.tmp")
    temp.write_bytes(ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n")
    temp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE)
    folder = parser.parse_args().directory
    info = json.loads((folder / "builds.json").read_text())
    sizes, stats = load(folder / "timings.csv")
    save(draw(sizes, stats, info, False), folder / "wf_speedup.svg")
    save(draw(sizes, stats, info), folder / "wf_spatial_speedup.svg")
    with (folder / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("model", "N", "ticks", "record", "mean_stock_s", "mean_gpu_s", "speedup", "minimum", "maximum"))
        for key, result in stats.items():
            writer.writerow((*key, *(f"{v:.6f}" for v in result)))


if __name__ == "__main__":
    main()
