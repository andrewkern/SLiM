"""Measure tick-one census sizes separately from the manual recipe timings."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/gpu"))
import recipe_suite
from stock_cache import digest

# A total over species and demes. This is not the peak population or the
# size of an individual kernel launch. Stop before the second tick.
CENSUS = """
1 late() {
    catn();
    catn("RECIPE_CENSUS " + community.modelType + " " +
         sum(community.allSubpopulations.individualCount));
    community.simulationFinished();
}
"""


def census(recipe, ref, stock, stock_sha):
    info = json.loads((ref / "run.json").read_text())
    if info["binary_sha256"] != stock_sha or info["source_sha256"] != digest(recipe.path):
        raise ValueError(f"Reference changed for {recipe.name}")
    args = [str(stock), "-s", str(info["seed"])]
    if recipe.name == "14.5":
        args += ["-d", "mu=1e-7"]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        work = directory / "work"
        work.mkdir()
        for name, expected in info["inputs"].items():
            if digest(ref / "work" / name) != expected:
                raise ValueError(f"Input changed for {recipe.name}: {name}")
            shutil.copyfile(ref / "work" / name, work / name)
        script, _ = recipe_suite.prepare_slim(recipe, directory, True, "18.1 at 20000 ticks" in info["edits"],
                                              fixed_runs="fixed mutation runs" in info["edits"])
        result = subprocess.run(args, cwd=work, text=True, input=script.read_text() + CENSUS,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        matches = re.findall(r"^RECIPE_CENSUS (\S+) (\d+)$", result.stdout, re.M)
        # 18.6-II schedules a future callback from a constant defined only
        # upon coalescence. Stopping at tick one leaves that range unresolved.
        early_stop = (recipe.name == "18.6-II" and result.returncode == 1
                      and "FlagUnevaluatedScriptBlockTickRanges" in result.stderr
                      and "COALESCE" in result.stderr)
        if (result.returncode and not early_stop) or len(matches) != 1:
            raise ValueError(f"Could not observe tick 1 in {recipe.name}: {result.stderr}")
        return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("out", type=Path, help="results directory from --suite recipes")
    args = parser.parse_args()
    if not (args.out / "runs").is_dir():
        parser.error("Supply a recipe output directory containing runs/")
    stock_sha = digest(args.stock)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case_id", "model", "tick1_individuals"])
    for recipe in recipe_suite.catalog().values():
        ref = args.out / "runs" / recipe.name / "stock"
        if recipe.kind == "slim" and (ref / "run.json").exists():
            writer.writerow([recipe.name, *census(recipe, ref, args.stock.resolve(), stock_sha)])


if __name__ == "__main__":
    main()
