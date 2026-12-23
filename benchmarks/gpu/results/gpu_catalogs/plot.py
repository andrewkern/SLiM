"""Rebuild the runtime chart from the same-core comparisons at seed 41."""
import csv
import math
from pathlib import Path
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
INK, MUTED, RULE, BLUE, RED = "#142844", "#50617A", "#D9E2F0", "#154ED1", "#C73B1D"
WIDTH = 445


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def samples(rows, census=None):
    for row in rows:
        if row["result"] not in ("byte_match", "tables_match"):
            continue
        if census is None and row["species"] == "CanFam":
            # The unscaled dog model was run concurrently on separate cores.
            continue
        if row["stock_cpu"] != row["gpu_cpu"] or row["seed"] != "41":
            raise ValueError("Expected paired runs at seed 41")
        name = row["case_id"]
        if census is None:
            variant = bool(row["dfe"])
            stage = "workflow_"
        else:
            variant = census[name] == "nonWF"
            stage = ""
        stock = float(row[f"stock_{stage}s"])
        gpu = float(row[f"gpu_{stage}s"])
        yield name, stock, gpu, variant


def element(parent, name, **keys):
    attrs = {key.replace("_", "-"): f"{val:.2f}" if isinstance(val, float) else str(val)
             for key, val in keys.items()}
    return ET.SubElement(parent, name, attrs)


def label(group, x, y, content, anchor="start", size=14, color=MUTED, weight=400):
    element(group, "text", x=x, y=y, text_anchor=anchor, font_size=size, fill=color,
            font_weight=weight).text = content


def mark(group, x, y, variant):
    style = dict(fill=RED if variant else BLUE, fill_opacity=0.83, stroke="#fff", stroke_width=0.9)
    if variant:
        return element(group, "path", d=f"M{x:.2f} {y-6:.2f}l6 6-6 6-6-6Z", **style)
    return element(group, "circle", cx=x, cy=y, r=4.6, **style)


def axis(value, low, high, start, end):
    if not low <= value <= high:
        raise ValueError(f"{value} outside plotted range [{low}, {high}]")
    return start + math.log(value / low) / math.log(high / low) * (end - start)


def panel(svg, left, title, categories, points):
    group = element(svg, "g", transform=f"translate({left},0)")
    label(group, 0, 38, title, size=24, color=INK, weight=700)
    label(group, WIDTH, 37, f"{len(points)} matches", "end")
    for i, category in enumerate(categories):
        x = 6 + i * 152
        mark(group, x, 63, bool(i))
        label(group, x + 12, 68, category)
    for ratio in (0.05, 0.1, 0.25, 0.5, 1, 2, 4):
        y = axis(ratio, 0.04, 4, 424, 94)
        element(group, "line", x1=0, y1=y, x2=WIDTH, y2=y, stroke=INK if ratio == 1 else RULE,
                stroke_width=1.5 if ratio == 1 else 0.8)
        label(group, -11, y + 5, f"{ratio:g}×", "end", color=INK if ratio == 1 else MUTED,
              weight=700 if ratio == 1 else 400)
    for seconds in (0.03, 0.1, 0.3, 1, 3, 10, 30):
        x = axis(seconds, 0.018, 75, 0, WIDTH)
        label(group, x, 444, f"{seconds:g}", "middle")
    for name, stock, gpu, variant in sorted(points, key=lambda p: p[3]):
        x = axis(stock, 0.018, 75, 0, WIDTH)
        y = axis(stock / gpu, 0.04, 4, 424, 94)
        point = mark(group, x, y, variant)
        element(point, "title").text = (f"{name}   {stock/gpu:.2f}×   "
                                        f"Stock {stock:.3f} s   GPU {gpu:.3f} s")


def draw(recipes, models, dest):
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "viewBox": "0 0 1100 495",
                             "width": "1100", "height": "495", "role": "img",
                             "font-family": "DejaVu Sans, sans-serif", "aria-labelledby": "title desc"})
    element(svg, "title", id="title").text = "SLiM GPU speedup by stock runtime"
    element(svg, "desc", id="desc").text = (
        "Each point is one matched case. Values above 1× favor the GPU build. "
        "Left, standalone SLiM processes. Right, complete stdpopsim simulations. Both axes are logarithmic.")
    element(svg, "rect", width=1100, height=495, fill="white")
    panel(svg, 92, "Manual recipes", ("WF", "nonWF"), recipes)
    panel(svg, 624, "stdpopsim", ("Neutral", "Selection"), models)
    side = element(svg, "g", transform="translate(20,255) rotate(-90)")
    label(side, 0, 0, "GPU speedup", "middle", size=16, color=INK)
    label(svg, 550, 479, "Stock runtime (seconds)", "middle", size=16, color=INK)
    ET.indent(svg)
    ET.ElementTree(svg).write(dest, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    census = {row["case_id"]: row["model"] for row in read(HERE / "recipes.csv")}
    draw(list(samples(read(HERE / "recipes_standard.csv"), census)),
         list(samples(read(HERE / "stdpopsim.csv"))), HERE / "speedups.svg")
