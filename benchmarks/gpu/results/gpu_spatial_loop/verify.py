"""Check the spatial comparison data without rerunning simulations."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[3] / "tests/gpu"))
import spatial_summary
import stock_cache


def read(name):
    with (HERE / f"{name}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archive(root, rows):
    """Reconstruct the keys used by spatial_benchmark.py and check each saved reference once."""
    from spatial_benchmark import FINAL_EXPORT, INITIALIZE_Z, MODEL, trial_for_size
    stock = stock_cache.digest(root / "slim")
    model = MODEL.read_text()
    explicit = model.replace(FINAL_EXPORT, INITIALIZE_Z)
    checked = {}
    for row in rows:
        control = row.get("control", "default")
        script = explicit if control == "explicit-z" else model
        trial = trial_for_size(script, int(row["N"]), int(row["seed"]), int(row["ticks"]))
        recording = bool(int(row["record"]))
        key = dict(binary=stock, arguments=trial.arguments(recording), script=script,
                   rep=int(row["repeat"]), trees=recording)
        group = "spatial-zero" if control == "zero-alloc" else "spatial-scaling"
        directory = root / group / stock_cache.archive_key(key)
        if directory not in checked:
            ref = json.loads((directory / "result.json").read_text())
            digest = hashlib.sha256(ref["stdout"].encode()).hexdigest()
            require(ref["key"] == key and digest == ref["stdout_sha256"], directory)
            if recording:
                require(stock_cache.digest(directory / "final.trees") == ref["tree_sha256"], directory)
            checked[directory] = (ref["cpu"], f"{ref['wall_s']:.6f}", digest)
            del ref
        require((row["core"], row["stock_s"], row["stdout_sha256"]) == checked[directory], directory)
    print(f"Verified {len(checked)} archived stock references")


def build_pairs(standalone, root):
    """Both builds must match each other and the corresponding reference."""
    builds = {"previous": "4dfd2d5f434b5c53d9a3cf889aa063e526b792b0da5bae5ea381717228dab4ef",
              "resident": "ee21e30636aca024529258bf044f12280dfc894dd73eab3957cc279aac8f7a3d"}
    spatial = {(int(r["N"]), int(r["seed"]), int(r["record"])): r
               for r in standalone if r["repeat"] == "3"}
    groups = defaultdict(dict)
    for row in read("builds"):
        model, name = row["model"], row["build"]
        key = model, int(row["N"]), int(row["seed"]), int(row["record"])
        pair = groups[key]
        require(name not in pair and builds[name] == row["binary_sha256"], key)
        require(row["ticks"] == ("140" if model == "spatial" else "5000"), key)
        require(row["core"] == "20" and row["device"] == "0" and float(row["wall_s"]) > 0, key)
        pair[name] = row
    require(set(groups) == set(product(("wf", "spatial"), (10000, 100000), (41, 42), (0, 1))),
            "Missing paired timings")
    if root:
        from wf_suites import suite
        stock = stock_cache.digest(root / "slim")
        benchmarks = {(t.n, t.case.seed): t for t in suite("full") if t.scenario == "benchmark"}
    for key, pair in groups.items():
        model, n, seed, rec = key
        require(set(pair) == set(builds) and {r["position"] for r in pair.values()} == {"1", "2"}, key)
        require(pair["previous"]["position"] == str(1 + ((seed - 41 + rec) % 2)), key)
        outputs = {(r["stdout_sha256"], float(r["reference_s"])) for r in pair.values()}
        require(len(outputs) == 1, key)
        (digest, seconds), = outputs
        if model == "spatial":
            ref = spatial[n, seed, rec]
            require(ref["stdout_sha256"] == digest and ref["stock_s"] == f"{seconds:.6f}", key)
        elif root:
            trial = benchmarks[n, seed]
            spec = dict(binary=stock, arguments=trial.arguments(bool(rec)), script=trial.case.script,
                        rep=None, trees=bool(rec))
            directory = root / "runs" / stock_cache.archive_key(spec)
            ref = json.loads((directory / "result.json").read_text())
            require(ref["key"] == spec and ref["wall_s"] == seconds and
                    hashlib.sha256(ref["stdout"].encode()).hexdigest() == digest, directory)
            if rec:
                require(stock_cache.digest(directory / "final.trees") == ref["tree_sha256"], directory)
    print(f"Verified {len(groups)} pairs of GPU builds")


def validate_suites():
    """Require the tested modes, recording settings, model IDs and stdout fingerprints."""
    reports = read("validation")
    expected = {"spatial": 112, "nonwf": 24, "runtime": 28, "fast": 12, "standard": 88,
                "random": 136, "full": 2946}
    require(len(reports) == len(expected) and {r["suite"] for r in reports} == set(expected),
            "Missing suite summary")
    for report in reports:
        suite = report["suite"]
        require(int(report["passed"]) == int(report["comparisons"]) == expected[suite] and
                2 * int(report["recorded"]) == expected[suite] and
                int(report["padded"]) == (80 if suite == "full" else 0), suite)
        if suite not in ("spatial", "random"):
            continue
        rows = read(suite)
        ids = {r["case_id"] for r in rows}
        cases = {(r["case_id"], r["mode"], int(r["record"])) for r in rows if r["result"] == "ok"}
        require(len(ids) == int(report["models"]) and len(rows) == expected[suite] and
                cases == set(product(ids, ("fast", "audit"), (0, 1))), suite)
        if suite == "random":
            require(all(int(r["spatial_steps"]) == (139 if r["mode"] == "fast" else 0) and
                        r["spatial_restores"] == "0" for r in rows), "Unexpected random model coverage")
        fields = ("case_id", "family", "seed", "N", "record", "mode", "stock_padding", "stdout_sha256")
        items = sorted(tuple(r[k] for k in fields) for r in rows)
        encoded = "".join("\t".join(item) + "\n" for item in items).encode()
        require(hashlib.sha256(encoded).hexdigest() == report["stdout_set_sha256"], suite)
    print("Verified suite summaries and both spatial comparison sets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="also verify the original .stock-cache directory")
    args = parser.parse_args()
    validate_suites()
    coverage = read("coverage")
    traces = {(r["N"], r["record"], r["seed"]): r for r in coverage}
    require(len(traces) == len(coverage) == 26, "Missing coverage trace")
    for key, row in traces.items():
        require((row["gpu_density_grids"], row["gpu_mate_grids"], row["spatial_steps"],
                 row["spatial_restores"], int(row["spatial_simplified"])) ==
                ("140", "139", "139", "0", 9 * int(row["record"])), key)
    standalone = read("timings")
    build_pairs(standalone, args.cache)
    for row in standalone:
        trace = traces[row["N"], row["record"], row["seed"]]
        require(all(trace[k] == row[k] for k in ("nodes", "edges", "stdout_sha256")),
                "Output changed between timed and traced runs")
    keys = ("N", "ticks", "record", "seed", "repeat", "stock_s", "nodes", "edges", "stdout_sha256")

    def reference_keys(rows):
        return Counter(tuple(r[key] for key in keys) for r in rows if int(r["N"]) in (100, 1000, 10000, 100000))

    require(reference_keys(standalone) == reference_keys(read("../gpu_spatial/timings")),
            "The two single-run series use different stock references")
    startup = read("startup")
    require(len(startup) == 10 and sum(r["other_context"] == "1" for r in startup) == 4 and
            all(0 < float(r["first_call_ms"]) < 1000 * float(r["process_s"]) for r in startup),
            "Invalid CUDA startup probe")
    # The last two interactive requests deliberately repeat the first
    # two seeds. All their outputs must match the independent batches.
    outputs = {(r["seed"], r["record"]): r["stdout_sha256"] for r in read("batch")}
    interactive = read("stream")
    for flag in ("0", "1"):
        series = [r for r in interactive if r["record"] == flag]
        require([int(r["seed"]) for r in series] == [*range(41, 57), 41, 42], "Unexpected submission order")
        require(all(r["stdout_sha256"] == outputs[r["seed"], flag] for r in series), "Stream output mismatch")
        total, = {float(r["process_s"]) for r in series}
        require(0 < sum(float(r["response_s"]) for r in series) <= total, "Invalid response time")
    failures = read("z_diagnostics")
    require(len(failures) == 7 and all(
        r["matching_stdout"] == "1" and r["x_differences"] == r["y_differences"] == r["other_differences"] == "0"
        and int(r["strict_tables"]) == (int(r["z_differences"]) == 0)
        for r in failures), "Inconsistent Z diagnostics")
    rows = []
    for name, count in (("timings", 94), ("pairs", 16), ("batch_sizes", 360),
                        ("batch", 384), ("long", 15), ("shared", 151)):
        jobs = read(name)
        require(len(jobs) == count, f"Missing runs in {name}")
        for row in jobs:
            if row.get("jobs"):
                require(int(row["job"]) + 40 == int(row["seed"]), "Unexpected seed order")
        processes = sum(s[6] for s in spatial_summary.summaries(jobs))
        print(f"{name}  {count} jobs in {processes} GPU processes")
        rows.extend(jobs)
    if args.cache:
        archive(args.cache, rows)


if __name__ == "__main__":
    main()
