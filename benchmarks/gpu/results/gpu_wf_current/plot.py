"""Rebuild the WF and paired WF/spatial charts from checked-in wall times."""
import csv
from collections import defaultdict
from itertools import product
import math
from pathlib import Path
from statistics import fmean
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
INK, MUTED, OFF, ON = "#142844", "#50617A", "#154ED1", "#C73B1D"
WF_COUNTS = {"generations": 5000, "fitness_batches": 5000, "resident_steps": 4999,
             "entries_to_loop": 1, "seed_fitness_batches": 1}


def load(path, *, wf):
    groups = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            n, rec = int(row["N"]), int(row["record"])
            times = (float(row[k]) for k in ("gpu_s", "stock_s"))
            if n < 1 or rec not in (0, 1) or not all(0 < t < math.inf for t in times):
                raise ValueError(f"Invalid time or setting at N={n}")
            if wf:
                if any(int(row[k]) != value for k, value in WF_COUNTS.items()):
                    raise ValueError(f"Interrupted WF loop at N={n}")
                if rec and not (0 < int(row["resident_simplifications"]) <= int(row["gpu_simplifications"])
                                <= int(row["simplifications"]) and row["stock_tree_sha256"]):
                    raise ValueError(f"Missing recorded WF output at N={n}")
            elif row["ticks"] != "140" or row["first_gpu_fitness_tick"] != "1":
                raise ValueError("Use only the original single-process spatial runs")
            groups[n, rec].append(row)

    sizes = sorted({n for n, _ in groups})
    if not sizes or set(groups) != set(product(sizes, (0, 1))):
        raise ValueError("Incomplete recording comparison")
    stats = {}
    for key, runs in groups.items():
        if wf:
            ids = {(int(r["seed"]), int(r["repeat"])) for r in runs}
            if len(runs) != 8 or ids != set(product((41, 42), range(1, 5))):
                raise ValueError(f"Missing or repeated WF process at {key}")
            for seed in ("41", "42"):
                expected = {(r["stock_s"], r["stock_core"], r["stdout_sha256"], r["stock_tree_sha256"])
                            for r in runs if r["seed"] == seed}
                if len(expected) != 1:
                    raise ValueError(f"Conflicting references at {key}")
        stock = fmean(float(r["stock_s"]) for r in runs)
        gpu = fmean(float(r["gpu_s"]) for r in runs)
        ratios = [float(r["stock_s"]) / float(r["gpu_s"]) for r in runs]
        stats[key] = stock, gpu, stock / gpu, min(ratios), max(ratios)
    return stats


def label(ratio):
    decimals = 2 if ratio < 1 else 1 if ratio < 100 else 0
    return f"{ratio:.{decimals}f}×"


def element(parent, tag, **attrs):
    attrs = {k.replace("_", "-"): f"{v:.2f}" if isinstance(v, float) else str(v)
             for k, v in attrs.items()}
    return ET.SubElement(parent, tag, attrs)


def text(parent, x, y, message, color=INK, size=16, anchor="start", bold=False):
    node = element(parent, "text", x=x, y=y, font_size=size, text_anchor=anchor,
                   font_weight=700 if bold else 400, fill=color)
    node.text = message


def panel(svg, x, width, y, sizes, stats, name, maximum):
    """Draw both series from the parity line, with the full observed range."""
    chart = element(svg, "g")
    columns = (x + width + 88, x + width + 194)
    bottom = y + 19 + 52 * len(sizes)

    def pos(value):
        return x + width * math.log(value / .068) / math.log(maximum / .068)

    for v in (.1, 1, 10, 100, 200):
        mark = pos(v)
        color = INK if v == 200 else "#A1B0C4" if v == 1 else "#DBE1EA"
        rule = element(chart, "line", x1=mark, y1=y+15, x2=mark, y2=bottom,
                       stroke=color, stroke_width=1.4 if v in (1, 200) else 1)
        if v == 200:
            rule.set("stroke-dasharray", "4 4")
        offset = {100: -6, 200: 6}.get(v, 0) if width < 550 else 0
        text(chart, mark+offset, y, f"{v}×", INK if v in (1, 200) else MUTED, 14, "middle", v == 200)
    for rec, color in enumerate((OFF, ON)):
        text(chart, columns[rec], y, ("Trees off", "Trees on")[rec], color, 16, "end", True)
    for i, n in enumerate(sizes):
        middle = y + 45 + i * 52
        for rec, color in enumerate((OFF, ON)):
            stock, gpu, ratio, low, high = stats[n, rec]
            cy, cx = middle + (6.5 if rec else -6.5), pos(ratio)
            row = element(chart, "g")
            element(row, "title").text = (
                f"{name} · N = {n:,} · Trees {('off', 'on')[rec]}\n"
                f"Stock {stock:.3f} s · GPU {gpu:.3f} s\n"
                f"Speedup {ratio:.2f}× · Range {low:.2f}–{high:.2f}×")
            element(row, "line", x1=pos(low), x2=pos(high), y1=cy, y2=cy,
                    stroke=color, stroke_width=10, opacity=".23")
            element(row, "line", x1=pos(1), x2=cx, y1=cy, y2=cy,
                    stroke=color, stroke_width=3.6, stroke_linecap="round")
            if rec:
                element(row, "path", d=f"M{cx:.2f},{cy-6:.1f}l6,6 -6,6 -6,-6Z",
                        fill=color, stroke="white", stroke_width=.75)
            else:
                element(row, "circle", cx=cx, cy=cy, r=4.7, fill=color, stroke="white", stroke_width=.75)
            text(row, columns[rec], middle+5.5, label(ratio), color, 16, "end", ratio >= 200)
            # A wider target makes the time tooltip accessible between the marks.
            element(row, "rect", x=x, width=width, y=cy-6.5, height=13, fill="transparent")


def draw(wf, spatial=None):
    sizes = sorted({n for n, _ in wf})
    paired = spatial is not None
    if paired and not wf.keys() <= spatial.keys():
        raise ValueError("Missing a matching spatial size")
    width, top = (1608, 145) if paired else (1120, 105)
    height = top + len(sizes) * 52 + 70
    title = ("GPU speedup over stock SLiM" if paired else
             "GPU speedup in a nonspatial Wright–Fisher model")
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width),
                     height=str(height), viewBox=f"0 0 {width} {height}",
                     attrib={"font-family": "DejaVu Sans, Arial, sans-serif", "role": "img",
                             "style": "max-width:100%; height:auto"})
    element(svg, "title").text = title
    element(svg, "desc").text = ("Blue circles show tree recording off. Red diamonds show recording on. "
                                 "Bars start at parity and the dashed line marks 200× stock speed. "
                                 "Hover over a mark to see wall times and the speedup range.")
    element(svg, "rect", width=width, height=height, fill="white")
    text(svg, 39, 45, title, size=28, bold=True)
    text(svg, 39, 76, "Mean stock SLiM time ÷ mean GPU time, including startup and output · "
                      "Shading shows the range · Log scale", MUTED)
    for i, n in enumerate(sizes):
        text(svg, 39 if paired else 54, top + 50.5 + i*52, f"N = {n:,}")
    if paired:
        text(svg, 39, top, "Population", size=15, bold=True)
        text(svg, 165, top-29, "Nonspatial Wright–Fisher · 5,000 ticks", size=19, bold=True)
        text(svg, 882, top-29, "Periodic 2D nonWF · 140 ticks", size=19, bold=True)
        maximum = max(475, 1.12*max(data[key][4] for data in (wf, spatial) for key in wf))
        panel(svg, 165, 480, top, sizes, wf, "Nonspatial WF", maximum)
        panel(svg, 882, 480, top, sizes, spatial, "Periodic 2D nonWF", maximum)
        note = ("Each speedup uses the corresponding serial model. N is fixed for WF and "
                "gives the initial population in the spatial model.")
    else:
        text(svg, 39, top, "5,000 ticks · single runs", size=15, bold=True)
        panel(svg, 245, 626, top, sizes, wf, "Nonspatial WF", max(475, 1.12*max(v[4] for v in wf.values())))
        note = ("One 1 Mb chromosome · Selection and recombination · Two stock seeds · "
                "Eight fresh GPU launches per setting · NVIDIA A100")
    text(svg, 39, height-18, note, MUTED, 13.5)
    return svg


def save(svg, name):
    ET.indent(svg)
    out = HERE / name
    temp = out.with_suffix(".svg.tmp")
    temp.write_bytes(ET.tostring(svg, encoding="utf-8", xml_declaration=True) + b"\n")
    temp.replace(out)


def main():
    wf = load(HERE / "timings.csv", wf=True)
    spatial = load(HERE.parent / "gpu_spatial_loop" / "timings.csv", wf=False)
    save(draw(wf), "wf_speedup.svg")
    save(draw(wf, spatial), "wf_spatial_speedup.svg")
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("N", "record", "mean_stock_s", "mean_gpu_s", "speedup", "minimum", "maximum"))
        for (n, r), values in sorted(wf.items()):
            writer.writerow((n, r, *(f"{v:.6f}" for v in values)))
            print(f"{n:>6}  {r}  {values[0]:8.3f} s  {values[1]:5.3f} s  {values[2]:7.2f}×")


if __name__ == "__main__":
    main()
