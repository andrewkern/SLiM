"""Compare whole WF generations from three matched population snapshots."""
import argparse
import csv
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/gpu"))

import stock_cache
import wf_loop

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("optimized", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("raw", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--cpu", type=int, required=True)
parser.add_argument("--late", action="store_true")
parser.add_argument("--resident", action="store_true", help="compare compact, persistent, tally and combined CUDA paths")
parser.add_argument("--previous", type=Path, help="previous CUDA executable for map, parents or --resident")
parser.add_argument("--seed", type=int, choices=(41, 42, 43), help="run one complete seed separately")
parser.add_argument("--paired", action="store_true", help="compare stock CPU and combined GPU in both orders twice")
parser.add_argument("--stages", action="store_true", help="measure one combined replay per seed with the --profile executable")
parser.add_argument("--gametes", action="store_true", help="read gamete counts from a --profile --gametes build")
parser.add_argument("--candidate", choices=["filter", "map", "parents", "tokens"], help="compare filter against both, map and parents against filter, or tokens against parents")
parser.add_argument("--measure", type=int, metavar="REPS", help="run just the candidate, with optional --stages")
parser.add_argument("--pipeline", action="store_true", help="extract detailed parent and registry timings from --profile")
parser.add_argument("--inherit", choices=("flat", "edits", "combined", "resident", "all"), help="defer run installation, batch edits, combine both, or keep edited lists on device")
parser.add_argument("--race", type=int, help="rotate stock, previous resident GPU and current resident GPU for this many repetitions")
parser.add_argument("--fast", action="store_true", help="enable the fast resident pipeline for the candidate only")
parser.add_argument("--resident-loop", action="store_true", help="race the WF loop against stock and the prior fast pipeline")
parser.add_argument("--check-loop", action="store_true", help="verify each resident parent table and registry (untimed)")
stock_cache.add_options(parser)
args = parser.parse_args()
if args.check_loop:
    args.resident_loop = True
if args.resident_loop:
    if args.candidate not in (None, "tokens") or args.inherit not in (None, "resident") or not args.previous:
        parser.error("--resident-loop needs --previous with the previous fast GPU build")
    args.candidate, args.inherit, args.fast = "tokens", "resident", True
    if args.race is None:
        args.race = 3
if args.fast and args.inherit != "resident":
    parser.error("--fast requires --inherit resident")
if args.race is not None and (args.race < 1 or args.inherit != "resident" or not args.previous or args.measure or args.stages):
    parser.error("--race requires --inherit resident and --previous without --measure or --stages")
if args.inherit == "all" and (args.measure or args.stages):
    parser.error("--inherit all selects four rotating modes")
if args.inherit and args.candidate != "tokens":
    parser.error("--inherit requires --candidate tokens")
if args.measure is not None and (not args.candidate or args.measure < 1 or args.previous):
    parser.error("--measure requires a candidate, positive repetition count and no --previous")
if args.pipeline and (not args.stages or args.candidate != "tokens"):
    parser.error("--pipeline requires --stages --candidate tokens")
if args.candidate:
    if (args.previous and args.candidate not in ("map", "parents", "tokens")) or args.paired:
        parser.error("--candidate selects its own comparison")
    args.resident = True
if args.gametes and args.candidate in ("parents", "tokens"):
    parser.error("The HaplosomeCrossed counter excludes batched copies")
if args.gametes and not args.stages:
    parser.error("--gametes requires --stages")
if args.stages:
    if args.paired or args.previous:
        parser.error("--stages runs separately from timing comparisons")
    args.resident = True
if args.paired:
    if args.previous:
        parser.error("--paired and --previous select different comparisons")
    args.resident = True
if args.previous and not args.resident:
    parser.error("--previous requires --resident")
start = 80000 if args.late else 20000
prefix = "late" if args.late else "seed"
binaries = dict(original=args.reference, optimized=args.optimized, gpu=args.gpu, verify=args.gpu)
if args.resident:
    binaries.update(persist=args.gpu, tally=args.gpu, both=args.gpu, filter=args.gpu)
if args.candidate in ("map", "parents", "tokens"):
    binaries[args.candidate] = args.gpu
    control = "baseline" if args.inherit else "parents" if args.candidate == "tokens" else "filter"
    binaries[control] = args.previous or args.gpu
    if args.inherit == "all":
        binaries.update(flat=args.gpu, edits=args.gpu, combined=args.gpu)
elif args.previous:
    binaries["gpu"] = args.previous
setup = (Path(__file__).resolve().parent / "selection.slim").read_text().split("1 early()")[0]
setup = setup.replace('initializeSLiMModelType("WF");',
                      'initializeSLiMModelType("WF"); initializeSLiMOptions(doMutationRunExperiments=F);')
script = setup + f'''
1 late() {{ sim.readFromPopulationFile(FILE); setSeed(SEED); }}
{start+1} first() {{ defineGlobal("t0", clock("mono")); defineGlobal("cpu0", clock()); }}
{start+401} first() {{
    catn("TIME " + format("%.9f", clock("mono")-t0) + " " + format("%.9f", clock()-cpu0));
    catn("END " + size(sim.mutations) + " " + sim.countOfMutationsOfType(m2) + " " + format("%.17g", runif(1)));
}}
'''
pipeline_columns = ["parent_pack_s", "draw_loop_s", "parent_trip_s", "install_s", "usage_s",
                    "reclaim_s", "removal_s", "unique_s", "parent_batches", "mutation_s",
                    "crossover_s", "combined_s", "mutation_count", "crossover_count", "combined_count"]

def stage_metrics(log):
    # Skip the restoration tick, which initializes the CUDA context.
    lines = [line.split() for line in log.splitlines()]
    stages = [r for r in lines if r and r[0] == "STAGES" and start < int(r[1]) <= start+400]
    if [int(r[1]) for r in stages] != list(range(start+1, start+401)):
        raise ValueError("Missing WF stage markers, check --profile build")
    times = [sum(float(r[i]) for r in stages) for i in range(2, 9)]
    # The terminal first() marker stops the timer before the final tick
    # finishes. Attribute events to their closing stage marker.
    kernels = {"fitness": [], "tally": []}
    if args.candidate:
        kernels["filter"] = []
    if args.pipeline:
        kernels["parents"] = []
    if args.pipeline and args.inherit:
        kernels["edits"] = []
    pending = {}
    for r in lines:
        if r and r[0] == "KERNEL":
            pending.setdefault(r[1], []).append(float(r[2]))
        elif r and r[0] == "STAGES":
            if start < int(r[1]) <= start+400:
                for name in kernels:
                    if name in ("parents", "edits") and name not in pending:
                        continue  # stock crossing loop on map invalidation
                    ms, = pending[name]
                    kernels[name].append(ms)
            pending.clear()
    times.extend(sum(samples)/1000 for samples in kernels.values())
    details = [r for r in lines if r and r[0] == "DETAIL" and start < int(r[1]) <= start+400]
    if [int(r[1]) for r in details] != list(range(start+1, start+401)):
        raise ValueError("Missing fitness timers, rebuild with --profile")
    times.extend(sum(float(r[i]) for r in details) for i in range(2, 8))
    if args.pipeline:
        pipe = [r for r in lines if r and r[0] == "PIPE" and start < int(r[1]) <= start+400]
        if [r[1] for r in pipe] != [r[1] for r in stages] or any(len(r) != 2+len(pipeline_columns) for r in pipe):
            raise ValueError("Missing pipeline timers")
        if sum(int(r[10]) for r in pipe) != len(kernels["parents"]):
            raise ValueError("Missing parent kernel timings")
        times.extend(sum(float(r[i]) for r in pipe) for i in range(2, 2+len(pipeline_columns)))
        if args.inherit:
            edits = [r for r in lines if r and r[0] == "EDIT_TIME" and start < int(r[1]) <= start+400]
            if len(edits) != len(kernels["edits"]):
                raise ValueError("Missing edit batch timings")
            times.extend([sum(int(r[2]) for r in edits), sum(float(r[3]) for r in edits)])
    if not args.gametes:
        return times
    gametes = [r for r in lines if r and r[0] == "GAMETES" and start < int(r[1]) <= start+400]
    if [int(r[1]) for r in gametes] != list(range(start+1, start+401)):
        raise ValueError("Missing gamete counts")
    times.extend(sum(int(r[i]) for r in gametes) for i in range(2, 6))
    return times


args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    extras = ["hits", "misses", "tally_pack_s", "tally_device_s", "tally_bytes",
              "tally_hits", "tally_misses"] if args.resident else []
    if args.stages:
        extras.extend(["first_s", "early_s", "offspring_s", "swap_s", "registry_s", "late_s",
                       "fitness_s", "fitness_kernel_s", "tally_kernel_s"])
        if args.candidate:
            extras.append("filter_kernel_s")
        if args.pipeline:
            extras.append("parent_kernel_s")
            if args.inherit:
                extras.append("edit_kernel_s")
        extras.extend(["prepare_s", "demand_s", "convert_s", "buffers_s", "lookup_s", "effect_table_s"])
        if args.pipeline:
            extras.extend(pipeline_columns)
            if args.inherit:
                extras.extend(["edits", "edit_batch_s"])
        if args.gametes:
            extras.extend(["inherited", "mutation_only", "breakpoint_only", "both_events"])
    writer.writerow(["warmup", "seed", "rep", "build", "wall_s", "cpu_s", "packing_s",
                     "device_roundtrip_s", "scatter_s", "bytes", "mutations", "selected", "next_rng", *extras, "stock_source",
                     *(wf_loop.Report._fields if args.resident_loop else [])])
    for seed in ([args.seed] if args.seed else (41, 42, 43)):
        expected = None
        base = ["original", "optimized", "gpu"]
        trials = [(0, "verify")]
        if args.candidate:
            base = ["both" if args.candidate == "filter" else control, args.candidate]
            trials.append((0, "original"))
        elif args.paired:
            base = ["original", "both"]
        elif args.previous:
            base = ["original", "optimized", "gpu", "both"]
        elif args.resident:
            base = ["gpu", "persist", "both", "tally"]
            trials.append((0, "optimized"))
        if args.inherit == "all":
            base = ["baseline", "flat", "combined", "edits"]
        for rep in range(4 if args.paired or args.candidate else len(base)):
            offset = (rep+seed-41)%len(base)
            trials += [(rep+1, which) for which in base[offset:]+base[:offset]]
        if args.race:
            trials = []
            base = ["original", "baseline", "tokens"]
            for rep in range(args.race):
                offset = (rep+seed-41)%len(base)
                trials.extend((rep+1, which) for which in base[offset:]+base[:offset])
        if args.stages:
            trials = [(1, args.candidate or "both")]
        if args.measure:
            trials = [(i+1, args.candidate) for i in range(args.measure)]
        for rep, which in trials:
            env = {k:v for k,v in os.environ.items() if not k.startswith("SLIM_GPU")} if args.resident_loop else os.environ.copy()
            loop = args.resident_loop and which == "tokens"
            if args.fast:
                for flag in ("STRIPED", "DIRECT", "PACKED", "WIDE", "OVERLAP"):
                    key = "SLIM_GPU_" + flag
                    if which in ("tokens", "verify") or (args.resident_loop and which == "baseline"):
                        env[key] = "1"
                    else:
                        env.pop(key, None)
            env.pop("SLIM_GPU_EDITS", None)
            env.pop("SLIM_GPU_FLAT", None)
            mode = args.inherit
            if mode == "all":
                mode = "combined" if which == "verify" else which
            if which in ("original", "baseline"):
                mode = "combined" if which == "baseline" and args.inherit == "resident" else None
            env.pop("SLIM_GPU_RESIDENT_EDITS", None)
            if args.race and which == "baseline":
                mode = "resident"
            if mode == "resident":
                env["SLIM_GPU_RESIDENT_EDITS"] = "1"
            if mode in ("edits", "combined", "resident"):
                env["SLIM_GPU_EDITS"] = "1"
            if mode in ("flat", "combined", "resident"):
                env["SLIM_GPU_FLAT"] = "1"
            env.pop("SLIM_GPU", None)
            env.pop("SLIM_GPU_VERIFY", None)
            env.pop("SLIM_GPU_PERSIST", None)
            env.pop("SLIM_GPU_TALLY", None)
            env.pop("SLIM_GPU_FILTER", None)
            candidate = args.candidate if which == "verify" else which
            if which in ("baseline", "flat", "combined", "edits"):
                candidate = "tokens"
            env.pop("SLIM_GPU_MAP", None)
            env.pop("SLIM_GPU_TOKENS", None)
            if candidate == "tokens":
                env["SLIM_GPU_TOKENS"] = "1"
            env.pop("SLIM_GPU_PARENTS", None)
            if candidate in ("parents", "tokens"):
                env["SLIM_GPU_PARENTS"] = "1"
            if candidate in ("map", "parents", "tokens"):
                env["SLIM_GPU_MAP"] = "1"
            if candidate in ("filter", "map", "parents", "tokens"):
                env["SLIM_GPU_FILTER"] = "1"
            resident_mode = "tokens" if which in ("baseline", "flat", "combined", "edits") else which
            persist = args.resident and resident_mode in ("persist", "both", "verify", "filter", "map", "parents", "tokens")
            tally = args.resident and resident_mode in ("tally", "both", "verify", "filter", "map", "parents", "tokens")
            if persist:
                env["SLIM_GPU_PERSIST"] = "1"
            if tally:
                env["SLIM_GPU_TALLY"] = "1"
            if which not in ("optimized", "original"):
                env["SLIM_GPU"] = "1"
            if which == "verify":
                env["SLIM_GPU_VERIFY"] = "1"
            if loop:
                env = wf_loop.environment(check=args.check_loop)
            snapshot = (args.raw / f"{prefix}{seed}.bin").resolve()
            cmd = ["taskset", "-c", str(args.cpu), binaries[which].resolve(), "-s", str(seed),
                   "-d", f"FILE='{snapshot}'", "-d", f"SEED={seed}"]
            p, _ = stock_cache.run(args, cmd, script, env, stock=which == "original",
                                   snapshot=snapshot, rep=rep)
            if p.returncode:
                raise RuntimeError(p.stderr[-2000:])
            stats = [""]*len(wf_loop.Report._fields) if args.resident_loop else []
            if loop:
                stats = wf_loop.report(p.stderr)
                if stats.resident_steps != 399 or stats.longest_residency != 399 or not stats.graph_launches:
                    raise ValueError(f"Incomplete WF replay: {stats}")
                if args.check_loop and stats.verified_generations != stats.resident_steps:
                    raise ValueError(f"Incomplete WF audit: {stats}")
            elif args.fast and which == "tokens":
                markers = ["DIRECT 300"] if args.stages else ["DIRECT 300", "EARLY_GPU 300"]
                if any(marker not in p.stderr.splitlines() for marker in markers):
                    raise ValueError("Missing direct or overlapping fitness batches")
            times, = [s.split()[1:] for s in p.stdout.splitlines() if s.startswith("TIME ")]
            end, = [s.split()[1:] for s in p.stdout.splitlines() if s.startswith("END ")]
            if expected is None:
                expected = end
            if end != expected:
                raise ValueError(f"Replay mismatch at {seed} {which}")
            if not loop and candidate in ("map", "parents", "tokens"):
                inherited, = [int(r.split()[2]) for r in p.stderr.splitlines() if r.startswith("MAPPED 400 ")]
                if inherited <= 0:
                    raise ValueError("No mapped inheritance in replay")
            if not loop and candidate in ("parents", "tokens") and f"{candidate.upper()} 300 " not in p.stderr:
                raise ValueError("Parent sampling batch missing")
            if mode and not loop:
                _, flat, edits, count = next(map(int, r.split()[1:]) for r in p.stderr.splitlines() if r.startswith("GAMETE_BATCH 300 "))
                if (mode != "flat" and edits < .9*count) or (mode != "edits" and flat < 270):
                    raise ValueError("Insufficient inheritance coverage")
                if mode == "resident":
                    row, = [r for r in p.stderr.splitlines() if r.startswith("RESIDENT_EDITS 300 ")]
                    if int(row.split()[2]) < .9*count:
                        raise ValueError("Insufficient device-resident edits")
            costs = [""]*4
            if not loop and which not in ("optimized", "original"):
                rows = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("COST 400 ")]
                if len(rows) != 1:
                    raise ValueError(p.stderr[-1500:])
                costs = rows[0]
            extra = [""]*len(extras)
            if persist and not loop:
                hits, = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("RESIDENT 400 ")]
                if sum(map(int, hits)) != 400*20000:
                    raise ValueError("Expected one run per haplosome")
                extra[:2] = hits
            if tally and not loop:
                totals, = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("TALLY 401 ")]
                if int(totals[0]) != start+400:
                    raise ValueError("Unexpected final tally tick")
                extra[2:7] = totals[1:]
            if args.stages:
                extra[7:] = stage_metrics(p.stderr)
            label = args.inherit if args.inherit and which == "tokens" else which
            writer.writerow([start, seed, rep, label, *times, *costs, *end, *extra,
                             "archive" if args.reuse_stock else "live", *stats])
            f.flush()
            print(seed, rep, label, times[0], flush=True)
