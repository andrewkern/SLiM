"""Run the manual recipes in separate working directories for each executable."""
from collections import Counter
from dataclasses import dataclass
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
import stock_cache
from tree_compare import equivalent_trees
from catalog_common import diagnostics, environment, launch, validate_options, validate_run

RECIPES = Path(__file__).resolve().parents[2] / "QtSLiM/recipes"
PARTS = ("I", "II", "III", "IV", "V")
# Short runs with a visible result at seed 41. No external data, R, Python
# companions or GUI calls. Keep coverage of file output and both tree paths.
FAST = (
    "4.2.1", "5.1.5", "5.2.4", "8.3.7",  # full output, ratchet, merger, chromosomes
    "9.6.2", "13.9-II", "14.2-III", "15.2",  # restart, quantitative trait, mortality, ages
    "15.7", "15.10", "16.7", "17.3-III",  # migration, pedigree, sex, absorbing boundaries
    "18.3-II", "18.5-I", "19.3", "20.2",  # tree restore, admixture, sequence, multispecies
)
# Independent command-line examples with observable results at seed 41.
# Omit external inputs, known unstable cases and the longest simulations.
STANDARD = (
    "4.2.1", "4.2.2", "4.2.3", "4.2.4", "4.2.5", "4.2.6",
    "5.1.1", "5.1.2-I", "5.1.2-II", "5.1.2-III", "5.1.2-IV", "5.1.2-V", "5.1.4", "5.1.5", "5.2.1", "5.2.2",
    "5.2.3", "5.2.4", "5.3.1", "5.3.2", "5.3.3", "5.5-I", "5.5-II",
    "8.3.7",
    "9.1", "9.2", "9.3", "9.5.1", "9.5.2", "9.5.3", "9.6.1", "9.6.2", "9.7", "9.8", "9.9", "9.10",
    "10.6",
    "11.1", "11.2-I", "11.2-II", "11.3",
    "12.3", "12.4", "12.5",
    "13.1", "13.2", "13.3", "13.4", "13.8", "13.9-I", "13.9-II", "13.9-III", "13.9-IV", "13.11", "13.12",
    "13.13", "13.14", "13.16", "13.17",
    "14.1", "14.2-I", "14.2-II", "14.2-III", "14.3-I", "14.4", "14.5", "14.6", "14.8", "14.9", "14.10",
    "14.11-II",
    "15.1", "15.2", "15.3", "15.4", "15.5", "15.7", "15.9", "15.10", "15.12-I", "15.12-II", "15.13-I",
    "15.13-II",
    "16.1", "16.3", "16.5", "16.6", "16.7",
    "17.1", "17.2", "17.3-I", "17.3-II", "17.3-III", "17.3-IV", "17.3-V", "17.4", "17.5", "17.7", "17.8",
    "17.9", "17.12", "17.13", "17.15", "17.16", "17.17",
    "18.1", "18.3-I", "18.3-II", "18.5-I", "18.6-I", "18.6-II", "18.7-I", "18.10-I",
    "19.1", "19.3", "19.4", "19.6", "19.8", "19.10", "19.13-I",
    "20.1", "20.2", "20.7",
)
DATA = {
    "5.3.5": ("migration.csv",),
    "8.2.2": ("Comeron_100kb_chr2L.txt",),
    "17.10": ("world_map_540x217.png",),
    "19.2": ("FASTA.txt",),
    "19.12": ("chr22_filtered.recode.vcf", "hs37d5_chr22_patched.fa"),
}
# Consume the outputs of the same arm, never the other executable's files.
DEPENDENCIES = {
    "14.3-II": ("14.3-I", "ms.txt"),
    "16.2": ("15.10", "mating.txt", "death.txt"),
    "18.2": ("18.1", "overlay.trees"),
    "18.7-II": ("18.7-I", "selcoeff.trees"),
    "18.8-II": ("18.8-I", "coalasex.trees"),
    "18.8-III": ("18.8-II", "coalasex_II.trees"),
    "18.9-II": ("18.9-I", "coalsex.trees"),
    "18.10-II": ("18.10-I", "decap.trees"),
    "19.13-II": ("19.13-I", "recipe_nucleotides.trees"),
    "19.13-III": ("19.13-I", "recipe_nucleotides.trees"),
}
# These Python scripts run SLiM themselves.
NESTED = {"18.4-II": ("18.4-I", "diversity.slim"), "18.5-II": ("18.5-I", "admix.slim")}
# In these callbacks all code after the first createPlot() is for display.
GUI = {"10.7", "13.5", "13.6", "13.7", "13.15", "14.14", "15.15"}

# A separate, untimed replay for models whose only output is a startup banner.
# Register the observer after the recipe's own events, at its existing end.
STATE = """
1 late() {
    endTick = community.estimatedLastTick();
    community.registerLateEvent(NULL, "{ recipeSnapshot(); }", endTick, endTick);
}
function (void)recipeSnapshot(void) {
    for (sp in community.allSpecies)
        sp.outputFull("final_" + sp.name + ".bin", binary=T, substitutions=T);
    catn("RECIPE_END " + community.tick + " " + paste(rdunif(8, 0, 1000000000)));
}
"""


@dataclass(frozen=True)
class Recipe:
    name: str
    path: Path

    @property
    def kind(self):
        if self.name == "README":
            return "documentation"
        if self.name in NESTED:
            return "python+slim"
        return "python" if self.path.suffix == ".py" else "slim"


def catalog(directory=RECIPES):
    """Keep section numbers stable when more chapters or parts are added."""
    entries = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.name == "_README.txt":
            entries["README"] = Recipe("README", path)
            continue
        match = re.fullmatch(r"Recipe (\d+(?:\.\d+)+) - (.+)\.(txt|py)", path.name)
        if not match:
            raise ValueError(f"Unrecognized recipe file {path.name}")
        section, title, _ = match.groups()
        part = re.search(r" (I{1,3}|IV|V)(?: \([^()]+\))?$", title)
        name = section + ("-" + part[1] if part else "")
        if name in entries:
            raise ValueError(f"Duplicate recipe id {name}")
        entries[name] = Recipe(name, path)

    def order(name):
        if name == "README":
            return (), 0
        section, _, part = name.partition("-")
        return tuple(map(int, section.split("."))), PARTS.index(part) if part else -1

    return dict(sorted(entries.items(), key=lambda pair: order(pair[0])))


def fixed_trait_runs(source):
    """Control the performance-dependent mutation partition in trait examples."""
    option = "doMutationRunExperiments=F"
    if "initializeSLiMOptions(" in source:
        return re.sub(r"(initializeSLiMOptions\([^;]*)\);", rf"\1, {option});", source)
    # Species-specific options must follow the model type and initializeSpecies().
    if "initializeSpecies(" in source:
        pattern = r"initializeSpecies\([^;]*\);"
    elif "initializeSLiMModelType(" in source:
        pattern = r"initializeSLiMModelType\([^;]*\);"
    else:
        pattern = r"initialize\(\)\s*\{"
    changed, count = re.subn(pattern, lambda m: m[0] + f"\n\tinitializeSLiMOptions({option});", source)
    if count == 0:
        raise ValueError("Could not locate trait model initialization")
    return changed


def prepare_slim(recipe, directory, headless, extended, state=False, fixed_runs=False):
    """Localize scratch files for both processes. Leave the checkout untouched."""
    source = recipe.path.read_text()
    edits = []
    if fixed_runs and "initializeTrait(" in source:
        source = fixed_trait_runs(source)
        edits.append("fixed mutation runs")
    if "tempdir()" in source:
        source = source.replace("tempdir()", '"./"')
        edits.append("private checkpoints")
    if recipe.name in ("13.11", "13.12", "14.7"):
        # writeTempFile otherwise leaves anonymous output outside the case.
        def local(match):
            name = match[1] + match[2]
            (directory / "work" / name).touch()
            return f'"{name}"'

        source, count = re.subn(r'writeTempFile\("(pheno|PRS|plot_)", "(\.csv|\.png)", ""\)', local, source)
        if count != 1:
            raise ValueError(f"Check temporary files in {recipe.name}")
        edits.append("private log or plot")
    if recipe.name == "14.7" and not any(Path(p).is_file() for p in ("/usr/bin/Rscript", "/usr/local/bin/Rscript")):
        if not shutil.which("Rscript"):
            raise FileNotFoundError("Recipe 14.7 needs Rscript on PATH")
        (directory / "Rscript").symlink_to(Path(shutil.which("Rscript")).resolve())
        source = source.replace('"/usr/bin/Rscript"', '"../Rscript"')
        edits.append("Rscript from PATH")
    if headless and recipe.name in GUI:
        marker = "plot = slimgui.createPlot("
        if marker not in source:
            raise ValueError(f"Review GUI callback in {recipe.name}")
        source = source.replace(marker, 'if (!exists("slimgui")) return;\n\t' + marker, 1)
        edits.append("skip GUI drawing")
    if extended and recipe.name == "18.1":
        # 18.2 asserts a single root on every interval. Do not quietly
        # substitute this longer input for the original 5,000-tick run.
        if source.count("5000 late()") != 1:
            raise ValueError("Review recipe 18.1's final tick")
        source = source.replace("5000 late()", "20000 late()")
        edits.append("18.1 at 20000 ticks")
    if state:
        # The first stop in each of these late callbacks can preempt the
        # scheduled observer. On the last tick let that observer run once.
        if recipe.name in ("9.4", "14.14", "15.8"):
            source = source.replace(
                "sim.simulationFinished();",
                "{ if (community.tick < community.estimatedLastTick()) recipeSnapshot(); "
                "sim.simulationFinished(); }", 1)
        source += STATE
        if recipe.name == "18.11":
            source += '\n50001 late() { sim.treeSeqOutput("final.trees"); }\n'
        edits.append("terminal state")
    script = directory / "recipe.slim"
    if edits:
        script.write_text(source)
    else:
        shutil.copyfile(recipe.path, script)
    return script, edits


def run_one(recipe, arm, binary, runs, *, data, cpu, seed, timeout, headless=False, extended=False,
            state=False, fixed_runs=False, reuse_stock=None):
    directory = runs / recipe.name / arm
    work = directory / "work"
    work.mkdir(parents=True)
    inputs = {}
    for name in DATA.get(recipe.name, ()):
        inputs[name] = data / name
    if recipe.name in DEPENDENCIES:
        source, *names = DEPENDENCIES[recipe.name]
        for name in names:
            inputs[name] = runs / source / arm / "work" / name
    if recipe.name in NESTED:
        source, name = NESTED[recipe.name]
        inputs[name] = catalog()[source].path
    for name, path in inputs.items():
        shutil.copyfile(path, work / name)

    env = environment(arm == "gpu")
    command = ["taskset", "-c", str(cpu)]
    if recipe.kind == "slim":
        script, edits = prepare_slim(recipe, directory, headless, extended, state, fixed_runs)
        command.extend([str(binary), "-s", str(seed)])
        if recipe.name == "14.5":
            command.extend(["-d", "mu=1e-7"])
        command.append("../recipe.slim")
    else:
        edits = []
        (directory / "slim").symlink_to(binary)
        env["PATH"] = str(directory) + os.pathsep + env["PATH"]
        env["MPLCONFIGDIR"] = str(directory / "matplotlib")
        command.extend([sys.executable, str(Path(__file__).with_name("recipe_python.py")),
                        str(recipe.path), str(seed), recipe.name])
        script = recipe.path
    info = dict(recipe=recipe.name, arm=arm, seed=0 if recipe.name in NESTED else seed, cpu=cpu,
                device=env.get("CUDA_VISIBLE_DEVICES") if arm == "gpu" else None,
                source_sha256=stock_cache.digest(recipe.path), script_sha256=stock_cache.digest(script),
                binary_sha256=stock_cache.digest(binary), edits=edits,
                inputs={k: stock_cache.digest(v) for k, v in inputs.items()})
    info["command"] = command[3:]
    if recipe.kind != "slim":
        info["wrapper_sha256"] = stock_cache.digest(Path(__file__).with_name("recipe_python.py"))
    return launch(directory, info, command, env, timeout, reuse_stock)


KASTORE = b"\x89KAS\r\n\x1a\n"


def outputs(directory, info):
    """Ignore unchanged inputs only. Deletion or modification is observable."""
    files = {str(p.relative_to(directory)): p for p in directory.rglob("*") if p.is_file()}
    for name, digest in info["inputs"].items():
        if name not in files or stock_cache.digest(files.pop(name)) != digest:
            raise ValueError(f"Input changed while running {name}")
    return files


def compare_files(a, b):
    if a.keys() != b.keys():
        return False, [], f"Different output paths: {sorted(a.keys() ^ b.keys())}"
    trees = []
    for name in sorted(a):
        if stock_cache.digest(a[name]) == stock_cache.digest(b[name]):
            continue
        if name.endswith(".trees"):
            # 18.3-I also uses the extension for a plain-text checkpoint.
            with a[name].open("rb") as ref:
                if ref.read(8) == KASTORE and equivalent_trees(a[name], b[name]):
                    trees.append(name)
                    continue
        return False, trees, f"Different file: {name}"
    return not trees, trees, ""


def stdout_tail(directory):
    with (directory / "stdout").open("rb") as stdout:
        stdout.seek(max(0, stdout.seek(0, os.SEEK_END) - 4096))
        return stdout.read()


def observation(tail, files):
    # Some models print without a trailing newline. The observer always
    # finishes the line with the tick and exactly eight random draws.
    end = re.search(rb"RECIPE_END (\d+) (\d+(?: \d+){7})\n\Z", tail)
    snapshots = {name: stock_cache.digest(path) for name, path in files.items()
                 if name.startswith("final_") and name.endswith(".bin") and path.stat().st_size > 0}
    if not end or not snapshots:
        return None
    return int(end[1]), end[2], snapshots


def compare(recipe, runs):
    path = runs / recipe.name
    a, b = path / "stock", path / "gpu"
    stock, gpu = (json.loads((d / "run.json").read_text()) for d in (a, b))
    if (stock["recipe"] != recipe.name or stock["arm"] != "stock" or gpu["arm"] != "gpu"
            or stock["binary_sha256"] == gpu["binary_sha256"]):
        raise ValueError(f"Expected independent stock and GPU runs of {recipe.name}")
    for field in ("recipe", "source_sha256", "script_sha256", "wrapper_sha256", "seed", "edits", "malloc_perturb"):
        if stock.get(field) != gpu.get(field):
            raise ValueError(f"Different {field} for {recipe.name}")
    if not stock.get("command") or not gpu.get("command"):
        raise ValueError(f"Missing command for {recipe.name}")
    if stock["command"][1:] != gpu["command"][1:]:
        raise ValueError(f"Different command arguments for {recipe.name}")
    if stock["inputs"].keys() != gpu["inputs"].keys():
        raise ValueError(f"Different input files for {recipe.name}")
    for name, digest in stock["inputs"].items():
        if digest != gpu["inputs"][name] and not (
                name.endswith(".trees") and equivalent_trees(a / "work" / name, b / "work" / name)):
            raise ValueError(f"Different inputs for {recipe.name}: {name}")
    nested = recipe.kind == "python+slim"
    ref, _ = diagnostics(a / "stderr", gpu=False, nested=nested)
    err, counters = diagnostics(b / "stderr", gpu=True, nested=nested)
    sha, other = (stock_cache.digest(d / "stdout") for d in (a, b))
    files, candidate = (outputs(d / "work", info) for d, info in ((a, stock), (b, gpu)))
    exact, trees, problem = compare_files(files, candidate)
    raw_stderr = stock_cache.digest(a / "stderr") == stock_cache.digest(b / "stderr")
    result = "tables_match" if trees else "byte_match"
    reasons = []
    if stock["timeout"] or gpu["timeout"]:
        reasons.append("timeout")
    elif min(stock["returncode"], gpu["returncode"]) < 0:
        reasons.append("terminated by signal")
    if stock["returncode"] != gpu["returncode"]:
        reasons.append("exit status")
    if sha != other:
        reasons.append("stdout")
    if ref != err:
        reasons.append("stderr")
    if problem:
        reasons.append(problem)
    if reasons:
        result = "mismatch"
    elif stock["returncode"] != 0:
        result = "same_error"
        lines = ref.decode(errors="replace").splitlines()
        reasons.append(next((s for s in lines if s.startswith("ERROR")),
                            lines[-1] if lines else "nonzero exit"))
    # An empty late() block often leaves nothing except the seed, initialization
    # and start banner. Mark these explicitly even if every byte matches.
    tail = stdout_tail(a)
    quiet = not files and (not tail or re.search(rb"// Starting run at tick <start>:\n\d+ *\n\n\Z", tail) is not None)
    state = {}
    if "terminal state" in stock["edits"]:
        left = observation(tail, files)
        right = observation(stdout_tail(b), candidate)
        if left and right:
            state = dict(stock_end_tick=left[0], gpu_end_tick=right[0], draws_exact=left[1] == right[1],
                         snapshots_exact=left[2] == right[2])
        else:
            if result in MATCH:
                result = "incomplete"
            reasons.append("terminal observation missing")
    success = result in MATCH and "terminal state" not in stock["edits"]
    return dict(case_id=recipe.name, kind=recipe.kind, file=recipe.path.name, result=result,
                seed=stock["seed"], stock_exit=stock["returncode"], gpu_exit=gpu["returncode"],
                stdout_exact=sha == other, stderr_exact=raw_stderr, diagnostics_match=ref == err,
                files_exact=exact, quiet=quiet, output_files="|".join(sorted(files)),
                table_matches="|".join(trees), edits="|".join(stock["edits"]),
                stock_s=stock["wall_s"], gpu_s=gpu["wall_s"],
                speedup=stock["wall_s"] / gpu["wall_s"] if success and recipe.kind != "python" else "",
                stock_cpu=stock["cpu"], gpu_cpu=gpu["cpu"], device=gpu["device"], **counters, **state,
                stock_stdout_sha256=sha, gpu_stdout_sha256=other, detail="; ".join(reasons))


FIELDS = ("case_id kind file result seed stock_exit gpu_exit stdout_exact stderr_exact diagnostics_match "
          "files_exact quiet output_files table_matches edits stock_s gpu_s speedup stock_cpu gpu_cpu "
          "device markers gpu_simplifications simplifications wf_sex_weighted wf_sex_uniform "
          "wf_deme_steps wf_resize_steps wf_migration_steps wf_deme_births "
          "stock_end_tick gpu_end_tick draws_exact "
          "snapshots_exact stock_stdout_sha256 gpu_stdout_sha256 detail").split()
MATCH = {"byte_match", "tables_match"}


def select(only=None, fast=False, standard=False):
    all_cases = catalog()
    available = set(FAST) if fast else set(STANDARD) if standard else all_cases.keys()
    wanted = set(only.split(",")) if only is not None else set(available)
    missing = wanted - (available & all_cases.keys())
    if missing:
        raise ValueError(f"Unknown recipe id(s): {sorted(missing)}")
    for name in tuple(wanted):
        while name in DEPENDENCIES:
            name = DEPENDENCIES[name][0]
            wanted.add(name)
    return [r for r in all_cases.values() if r.name in wanted]


def summary(rows):
    matched = [r for r in rows if r["result"] in MATCH]
    complete = all(r["result"] in MATCH or r["result"] == "documentation" for r in rows)
    timings = [r for r in matched if r["kind"] == "slim" and r["speedup"] != ""]
    quiet_cases = [r["case_id"] for r in matched if r["quiet"] and r["kind"] == "slim"]
    stats = dict(success=complete, entries=len(rows), results=dict(Counter(r["result"] for r in rows)),
                 completed_matches=len(matched),
                 raw_matches=sum(r["stderr_exact"] and r["files_exact"] for r in matched),
                 quiet=len(quiet_cases), quiet_cases=quiet_cases)
    if timings:
        stock = sum(r["stock_s"] for r in timings)
        gpu = sum(r["gpu_s"] for r in timings)
        stats["slim"] = dict(n=len(timings), stock_s=stock, gpu_s=gpu, total_speedup=stock / gpu,
                             median_speedup=statistics.median(r["speedup"] for r in timings),
                             faster=sum(r["speedup"] > 1 for r in timings))
    return stats


def entry(recipe):
    return dict(case_id=recipe.name, kind=recipe.kind, file=recipe.path.name)


def run_plan(plan, args):
    runs = args.out / "runs"
    rows = []
    passed = set()
    with (args.out / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, FIELDS, lineterminator="\n")
        writer.writeheader()
        for i, recipe in enumerate(plan):
            row = entry(recipe)
            dep = DEPENDENCIES.get(recipe.name)
            if recipe.kind == "documentation":
                row.update(result="documentation")
            elif dep and dep[0] not in passed:
                row.update(result="blocked", detail=f"Prerequisite {dep[0]} did not pass")
            else:
                print(f"{i+1}/{len(plan)} {recipe.name}", flush=True)
                try:
                    pair = (("stock", args.stock), ("gpu", args.gpu))
                    for arm, binary in pair if i % 2 == 0 else reversed(pair):
                        run_one(recipe, arm, binary, runs, data=args.recipe_data, cpu=args.cpu,
                                seed=args.seed, timeout=args.timeout, headless=args.recipe_headless,
                                extended=args.recipe_extended, state=args.recipe_state,
                                fixed_runs=args.recipe_fixed_runs, reuse_stock=args.reuse_stock)
                    row = compare(recipe, runs)
                except (OSError, ValueError, ImportError) as exc:
                    row.update(result="error", detail=str(exc))
                if row["result"] in MATCH:
                    passed.add(recipe.name)
            print(recipe.name, row["result"], row.get("detail", ""), flush=True)
            rows.append(row)
            writer.writerow(row)
            out.flush()
    return rows


def main(parser, args):
    validate_options(parser, args)
    try:
        plan = select(args.only, fast=args.suite == "recipes-fast", standard=args.suite == "recipes-standard")
    except ValueError as exc:
        parser.error(str(exc))
    if args.list:
        print("Files", len(plan), dict(Counter(r.kind for r in plan)))
        for recipe in plan:
            print(recipe.name, recipe.kind, recipe.path.name, sep="\t")
        return 0
    includes_long_recipe = any(r.name in ("18.4-I", "18.4-II") for r in plan)
    stock_sha, gpu_sha = validate_run(parser, args, 43200 if includes_long_recipe else 14400)
    inputs = [name for recipe in plan for name in DATA.get(recipe.name, ())]
    if any(not args.recipe_data or not (args.recipe_data / name).is_file() for name in inputs):
        parser.error("Run recipe_inputs.py DIR and supply --recipe-data DIR for the external inputs")
    versions = {}
    if any(r.kind.startswith("python") for r in plan):
        for package in ("tskit", "msprime", "pyslim", "tspop", "numpy", "pandas", "matplotlib"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                parser.error(f"Missing {package}. Install requirements-recipes.txt")
        if args.reuse_stock:
            try:
                archived = json.loads((args.reuse_stock / "config.json").read_text())
            except (OSError, ValueError) as exc:
                parser.error(f"Cannot read Python recipe reference configuration: {exc}")
            if not isinstance(archived, dict) or archived.get("packages") != versions:
                parser.error("Different Python packages in the recipe reference")
    args.out.mkdir(parents=True)
    config = dict(vars(args), plan=[entry(r) for r in plan], packages=versions,
                  stock_sha256=stock_sha, gpu_sha256=gpu_sha, device=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  malloc_perturb=os.environ.get("MALLOC_PERTURB_"))
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    stats = summary(run_plan(plan, args))
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print("Final", stats)
    return int(not stats["success"])
