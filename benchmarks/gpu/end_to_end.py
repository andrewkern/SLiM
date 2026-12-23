"""Time fresh serial WF processes including startup, final output and exit."""
import argparse
import csv
import os
from pathlib import Path
import sys
import re
import tempfile

import _tskit
import tskit

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/gpu"))

import stock_cache
import wf_loop
from wf_fuzz_models import benchmark_script

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stock", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--population", type=int, required=True)
parser.add_argument("--cpu", type=int, required=True)
parser.add_argument("--steps", type=int, default=5000)
parser.add_argument("--sexual", choices=("weighted", "neutral"),
                    help="run the separate-sex WF benchmark with selection or neutral mutations")
parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
parser.add_argument("--trees", action="store_true", help="enable GPU inheritance with tree recording")
arms = parser.add_mutually_exclusive_group()
arms.add_argument("--record-only", action="store_true", help="run only the recording arm")
arms.add_argument("--off-only", action="store_true", help="run only the arm without tree recording")
parser.add_argument("--prune", action="store_true", help="discard edges unreachable from simplification samples")
parser.add_argument("--compact", action="store_true", help="use a dense working node table for simplification")
parser.add_argument("--stress", action="store_true", help="test high crossover counts, stacks, remembered ancestors and script access")
parser.add_argument("--simplify", action="store_true", help="use CUDA ancestry propagation on WF trees")
parser.add_argument("--check-trees", action="store_true", help="check each CUDA simplification against a tskit copy (untimed validation only)")
parser.add_argument("--ancestry-only", action="store_true", help="disable mutation recording and retain unary individuals for an additional tree test")
parser.add_argument("--trace-fallback", action="store_true", help="report mutation index limits and declined GPU batches")
parser.add_argument("--require-full-fitness", action="store_true", help="require one CUDA fitness batch per tick (multiples of 100 ticks)")
parser.add_argument("--window", action="store_true", help="compact GPU parent links before scheduled simplification")
parser.add_argument("--window-stress", action="store_true", help="stress buffered trees with implicit pedigrees and script boundaries")
parser.add_argument("--tree-timing", action="store_true", help="report nested tree stage times in seconds")
parser.add_argument("--scalar-states", action="store_true", help="use the original per-event derived-state recorder for comparison")
parser.add_argument("--require-deep-stack", action="store_true", help="require at least one GPU edit with multiple inherited alleles at its site")
sites = parser.add_mutually_exclusive_group()
sites.add_argument("--stock-sites", action="store_true", help="use tskit site sorting and deduplication as a control")
sites.add_argument("--require-radix-sites", action="store_true", help="verify that at least one simplification used CUDA site sorting")
schedule = parser.add_mutually_exclusive_group()
schedule.add_argument("--host-schedule", action="store_true", help="use CPU pruning and dependency levels as a control")
schedule.add_argument("--require-resident-edges", action="store_true", help="check that CUDA scheduled at least one full simplification")
inputs = parser.add_mutually_exclusive_group()
inputs.add_argument("--host-inputs", action="store_true", help="look up parental mutation ranges on the host as a control")
inputs.add_argument("--require-device-inputs", action="store_true", help="require device lookup for at least one gamete edit (100-batch markers)")
pairs = parser.add_mutually_exclusive_group()
pairs.add_argument("--host-parent-draws", action="store_true", help="generate parent uniforms on the host as a control")
pairs.add_argument("--check-parent-draws", action="store_true", help="compare CUDA parent uniforms with the bundled CPU generator")
run_counts = parser.add_mutually_exclusive_group()
run_counts.add_argument("--host-run-counts", action="store_true", help="force the host run-count loop")
run_counts.add_argument("--check-run-counts", action="store_true", help="compare GPU run counts and allele tallies with the previous path")
run_counts.add_argument("--require-run-counts", action="store_true", help="require GPU run counts in at least one reported batch")
parser.add_argument("--resident-loop", action="store_true", help="keep populations, fitness and parent tables on CUDA between WF ticks")
parser.add_argument("--check-loop", action="store_true", help="compare every resident parent table with bundled GSL (untimed)")
parser.add_argument("--loop-depth", type=int, choices=range(1,11), help="maximum consecutive generations per CUDA graph")
scan = parser.add_mutually_exclusive_group()
scan.add_argument("--host-scan", action="store_true", help="use the scalar count-draw scan inside the resident loop")
scan.add_argument("--legacy-spans", action="store_true", help="use the original GPU scan with a checkpoint per span even at low rates")
parser.add_argument("--eager-mutations", action="store_true", help="construct each mutation object at birth inside the resident loop")
parser.add_argument("--loop-stress", action="store_true", help="compare whole populations and mutation counts across script and fixation boundaries")
parser.add_argument("--loop-transitions", action="store_true", help="change rates, population size, selfing and fixation policy in a 130-tick WF model")
records = parser.add_mutually_exclusive_group()
records.add_argument("--host-records", action="store_true", help="materialize nodes and edges at every scheduled simplification")
records.add_argument("--require-records", action="store_true", help="require device-resident node and edge simplification")
stock_cache.add_options(parser)
args = parser.parse_args()
if args.sexual:
    if args.stress or args.window_stress or args.loop_stress or args.loop_transitions:
        parser.error("--sexual selects the fixed-size WF benchmark and cannot use a stress model")
    args.resident_loop = True
if args.loop_transitions:
    if args.population < 32 or args.stress or args.window_stress or args.loop_stress or args.ancestry_only:
        parser.error("--loop-transitions requires N >= 32 and its own model")
    args.steps = 130
    args.check_loop = True
if args.loop_stress:
    if args.steps < 110 or args.stress or args.window_stress:
        parser.error("--loop-stress needs at least 110 steps and its own model")
    args.check_loop = True
if (args.check_loop or args.loop_depth or args.host_scan or args.legacy_spans
        or args.eager_mutations or args.host_records or args.require_records):
    args.resident_loop = True
if args.resident_loop:
    if (args.host_inputs or args.require_device_inputs or args.check_run_counts or args.host_run_counts
            or args.require_run_counts or args.host_parent_draws or args.check_parent_draws or args.scalar_states):
        parser.error("--resident-loop owns its parent, tally and mutation assembly paths")
    args.window = True
    if args.require_records and (args.off_only or args.stock_sites or args.host_schedule):
        parser.error("--require-records needs recording with device scheduling and site ordering")
    if args.stress and (args.check_loop or args.require_records):
        parser.error("--stress uses explicit pedigrees and tests loop fallback. Use --window-stress for a loop audit.")
if (args.check_run_counts or args.require_run_counts) and args.host_inputs:
    parser.error("GPU run counting needs device parent ranges")
if args.check_parent_draws and args.host_inputs:
    parser.error("--check-parent-draws needs device parent ranges")
if args.require_device_inputs:
    args.tree_timing = True
if args.require_deep_stack and (not args.window_stress or args.scalar_states or args.ancestry_only):
    parser.error("--require-deep-stack needs --window-stress with batched mutation recording")
if args.window_stress:
    args.window = args.stress = True
if args.require_resident_edges:
    if not args.window:
        parser.error("--require-resident-edges needs --window")
    args.tree_timing = True
if args.require_radix_sites:
    if not args.window or args.ancestry_only:
        parser.error("--require-radix-sites needs --window with mutation recording")
    args.tree_timing = True
if args.require_full_fitness and not args.resident_loop and (args.steps < 100 or args.steps % 100):
    parser.error("--require-full-fitness needs a positive multiple of 100 ticks for batch markers")
if args.check_trees or args.window:
    args.simplify = True
if args.simplify:
    args.compact = True
if args.compact:
    args.prune = True
if args.prune:
    args.trees = True
if args.stress and (not args.record_only or args.steps < 200):
    parser.error("--stress requires --record-only and at least 200 ticks")
script = benchmark_script(args.steps, sexual=args.sexual)
if args.stress:
    script = script.replace("doMutationRunExperiments=F", "keepPedigrees=T, doMutationRunExperiments=F")
    script = script.replace("999999", "99").replace("1e-8", "1e-4")
    script = script.replace("initializeRecombinationRate(1e-4)", "initializeRecombinationRate(0.003)")
    script = script.replace("initializeTreeSeq()", "initializeTreeSeq(simplificationInterval=12)")
    script += """
1 late() {
    p1.haplosomes.addNewMutation(m1, 0.0, 50);
    p1.haplosomes[0:9999].addNewMutation(m2, -0.01, 50);
}
19 late() { sim.treeSeqRememberIndividuals(p1.individuals[0:19]); }
21 first() { catn(p1.individuals.pedigreeParentIDs); }
40 early() { catn(p1.individuals.pedigreeID); }
80 late() { sim.treeSeqSimplify(); }
107 late() { p1.haplosomes[0:99].addNewMutation(m1, 0.0, 44); }
"""
if args.window_stress:
    script = script.replace("keepPedigrees=T, ", "")
    script = script.replace("p1.individuals.pedigreeParentIDs", "p1.cachedFitness(NULL)")
    script = script.replace("p1.individuals.pedigreeID", "size(sim.mutations)")
if args.loop_stress:
    # Force selected and neutral fixation, stack at a common coordinate,
    # inspect all three script stages, then change the next PCG checkpoint.
    script = script.replace("999999", "99").replace("1e-8", "1e-4")
    script = script.replace("initializeRecombinationRate(1e-4)", "initializeRecombinationRate(0.002)")
    script = script.replace("initializeTreeSeq();", "initializeTreeSeq(simplificationInterval=12);")
    script += """
1 late() {
    p1.haplosomes.addNewMutation(m2, -0.005, 50);
    p1.haplosomes[0:(N-1)].addNewMutation(m1, 0.0, 50);
}
14 late() { sim.outputFull(); catn(sim.mutationCounts(NULL)); }
31 early() { sim.outputFull(); catn(sim.mutations.id); setSeed(298); }
53 first() { sim.outputFull(); catn(format("%.17g", p1.cachedFitness(NULL))); }
81 late() { p1.haplosomes.addNewMutation(m1, 0.0, 60); }
109 first() {
    catn(sim.substitutions.id);
    catn(sim.substitutions.fixationTick);
    catn(sim.mutations.id);
    catn(sim.mutationCounts(NULL));
    sim.outputFull();
}
"""
if args.loop_transitions:
    script = (Path(__file__).resolve().parents[2] / "tests/gpu/wf_transitions.slim").read_text()
if args.ancestry_only:
    script = script.replace("initializeTreeSeq();", "initializeTreeSeq(recordMutations=F, retainCoalescentOnly=F);")
    script = script.replace("initializeTreeSeq(simplificationInterval=12)",
                            "initializeTreeSeq(recordMutations=F, simplificationInterval=12, retainCoalescentOnly=F)")
    script = script.replace("treeSeqRememberIndividuals(p1.individuals[0:19])",
                            "treeSeqRememberIndividuals(p1.individuals[0:19], permanent=F)")
loop_fields = [*wf_loop.Report._fields, "resident_simplifications",
               "device_mutation_positions", "device_crossovers"] if args.resident_loop else []
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w") as out, tempfile.TemporaryDirectory() as tmp:
    writer = csv.writer(out, lineterminator="\n")
    second_type = "m2_count" if args.sexual == "neutral" else "selected"
    writer.writerow(["N","generations","record","seed","order","build","wall_s","mutations",second_type,
                     "fitness_batches","tally_batches","parent_batches","early_batches","nodes","edges","trees","gpu_simplifications","simplifications",
                     "stock_source", *loop_fields, *(["sexual"] if args.sexual else [])])
    for rep, seed in enumerate(args.seeds):
        for record in ((True,) if args.record_only else (False,) if args.off_only else (False, True)):
            rows, outputs, tables = [], [], []
            order = ["stock", "gpu"]
            if (rep + record) % 2:
                order.reverse()
            for idx, name in enumerate(order):
                env = {k:v for k,v in os.environ.items() if not k.startswith("SLIM_GPU")}
                if name == "gpu":
                    env.update({"SLIM_GPU"+flag:"1" for flag in wf_loop.BASE_FLAGS})
                    if args.tree_timing or args.window_stress:
                        env["SLIM_GPU_TREE_TIMING"] = "1"
                    if args.host_run_counts:
                        env["SLIM_GPU_HOST_COUNTS"] = "1"
                    if args.check_run_counts:
                        env["SLIM_GPU_CHECK_COUNTS"] = "1"
                    if args.host_parent_draws:
                        env["SLIM_GPU_HOST_PAIRS"] = "1"
                    if args.check_parent_draws:
                        env["SLIM_GPU_CHECK_PAIRS"] = "1"
                    if args.host_inputs:
                        env["SLIM_GPU_HOST_INPUTS"] = "1"
                    if args.host_schedule:
                        env["SLIM_GPU_HOST_SCHEDULE"] = "1"
                    if args.stock_sites:
                        env["SLIM_GPU_STOCK_SITES"] = "1"
                    if args.scalar_states:
                        env["SLIM_GPU_SCALAR_STATES"] = "1"
                    if args.resident_loop:
                        env["SLIM_GPU_LOOP"] = "1"
                    if args.host_records:
                        env["SLIM_GPU_HOST_RECORDS"] = "1"
                    if args.host_scan:
                        env["SLIM_GPU_HOST_SCAN"] = "1"
                    if args.legacy_spans:
                        env["SLIM_GPU_LEGACY_SPANS"] = "1"
                    if args.eager_mutations:
                        env["SLIM_GPU_EAGER_MUTATIONS"] = "1"
                    if args.loop_depth:
                        env["SLIM_GPU_LOOP_DEPTH"] = str(args.loop_depth)
                    if args.check_loop:
                        env["SLIM_GPU_CHECK_LOOP"] = "1"
                    if args.window:
                        env["SLIM_GPU_WINDOW"] = "1"
                    if args.trace_fallback:
                        env["SLIM_GPU_TRACE_FALLBACK"] = "1"
                    if args.trees:
                        env["SLIM_GPU_TREES"] = "1"
                        if args.prune:
                            env["SLIM_GPU_PRUNE"] = "1"
                            if args.compact:
                                env["SLIM_GPU_COMPACT"] = "1"
                    if args.simplify:
                        env["SLIM_GPU_SIMPLIFY"] = "1"
                        if args.check_trees:
                            env["SLIM_GPU_CHECK_TREES"] = "1"
                binary = args.gpu if name == "gpu" else args.stock
                cmd = ["taskset", "-c", str(args.cpu), binary.resolve(), "-s", str(seed),
                       "-d", f"N={args.population}", "-d", "RECORD="+("T" if record else "F")]
                result, wall = stock_cache.run(args, cmd, script, env, stock=name == "stock",
                                               cwd=tmp, trees=record)
                if result.returncode:
                    raise RuntimeError(result.stderr[-1500:])
                outputs.append(result.stdout)
                def marker(tag):
                    return max(map(int, re.findall(rf"^{tag} (\d+)", result.stderr, re.M)), default=0)
                counts = [marker(k) for k in ("GPU","TALLY","TOKENS","EARLY_GPU")]
                wf_stats = [""]*len(loop_fields)
                if name == "gpu" and args.resident_loop:
                    wf_stats = list(wf_loop.report(result.stderr))
                    (steps, starts, longest, ordinary, tables_built, serial, checks, fences, depth,
                     fixed, spans, tallies, parents, launches, graph_depth) = wf_stats
                    if args.stress and not args.window_stress:
                        # Explicit pedigrees must use the previous reproduction path.
                        if steps or starts or launches or not parents:
                            raise ValueError(f"Missing explicit pedigree fallback: {wf_stats}")
                    elif not launches or not 0 < graph_depth <= depth <= 10 or not fences <= launches <= steps:
                        raise ValueError(f"Invalid WF queue coverage: {wf_stats}")
                    if args.loop_stress and (starts<5 or fixed<2):
                        raise ValueError(f"Missing WF restart or fixation coverage: {wf_stats}")
                    if args.loop_transitions and (starts<5 or not 30<steps<args.steps-30):
                        raise ValueError(f"Missing loop departures and re-entry: {wf_stats}")
                    expected = args.steps if args.sexual == "neutral" else args.steps-1
                    if not (args.stress or args.loop_stress or args.loop_transitions) and (steps!=expected or starts!=1):
                        raise ValueError(f"Interrupted WF loop: {wf_stats}")
                    if args.sexual:
                        match = re.search(r"^WF_SEX (\d+) (\d+)$", result.stderr, re.M)
                        if not match or int(match[1 if args.sexual == "weighted" else 2]) < steps:
                            raise ValueError("Missing separate-sex parent selection")
                    if args.check_loop and checks != steps:
                        raise ValueError(f"Resident loop did not run or failed audit: {wf_stats}\n{result.stderr[-600:]}")
                    counts = [ordinary + tables_built, tallies + steps, parents + steps, counts[3]]
                    wf_stats.append(marker("WF_RECORDS"))
                    positions = re.findall(r"^WF_POSITIONS (\d+) (\d+)$", result.stderr, re.M)
                    wf_stats.extend(positions[-1] if positions else ["", ""])
                    if positions:
                        print("WF_POSITIONS", seed, int(record), *positions[-1], flush=True)
                    print("WF_LOOP", seed, int(record), wf_stats, flush=True)
                if name == "gpu" and (args.check_run_counts or args.require_run_counts):
                    batches = marker("RUN_COUNTS")
                    if not batches:
                        raise ValueError("No device run counts through last 100-tally marker")
                    print("RUN_COUNTS", seed, int(record), batches, flush=True)
                if name == "gpu" and args.check_parent_draws:
                    checked = sum(map(int, re.findall(r"^CHECK_PAIRS (\d+)$", result.stderr, re.M)))
                    if not checked:
                        raise ValueError("No CUDA parent draws checked")
                    print("CHECK_PAIRS", seed, int(record), checked, flush=True)
                if name == "gpu" and (args.tree_timing or args.window_stress):
                    totals = {}
                    for stage, seconds in re.findall(r"^TREE_TIME (\w+) ([0-9.]+)", result.stderr, re.M):
                        totals[stage] = totals.get(stage, 0) + float(seconds)
                    for stage, seconds in totals.items():
                        print("TREE_TIME", seed, int(record), stage, f"{seconds:.6f}", flush=True)
                    if record and args.require_radix_sites and "site_emit" not in totals:
                        raise ValueError("No CUDA site sorts during simplification")
                    edits = re.findall(r"^DEVICE_INPUTS (\d+) (\d+)$", result.stderr, re.M)
                    if edits:
                        print("DEVICE_INPUTS", seed, int(record), *edits[-1], flush=True)
                    if args.require_device_inputs and (not edits or not int(edits[-1][0])):
                        raise ValueError("No gamete edits used GPU parent ranges")
                    # Total mutation rows, single and deeper inherited stacks, CPU fallback rows.
                    states = re.findall(r"^STATE_ROWS (\d+) (\d+) (\d+) (\d+)$", result.stderr, re.M)
                    if states:
                        print("STATE_ROWS", seed, int(record), *(sum(map(int, col)) for col in zip(*states)), flush=True)
                    if args.require_deep_stack:
                        if not states or not any(int(row[2]) for row in states):
                            raise ValueError("No deep mutation stacks in GPU batches")
                    rows_in = rows_out = 0
                    for before, after in re.findall(r"^WINDOW_ROWS 1 (\d+) (\d+)", result.stderr, re.M):
                        rows_in += int(before)
                        rows_out += int(after)
                    print("WINDOW_ROWS", seed, int(record), rows_in, rows_out, flush=True)
                    if args.window_stress and not 0 < rows_out < rows_in:
                        raise ValueError("No compacted GPU windows")
                if name == "gpu" and args.trace_fallback:
                    for line in result.stderr.splitlines():
                        if line.startswith(("TALLY_LIMITS ", "TALLY_FULL ", "FITNESS_DECLINED ")):
                            print(seed, int(record), line, flush=True)
                if name == "gpu" and args.require_full_fitness and counts[0] != args.steps:
                    raise ValueError(f"Last CUDA fitness marker {counts[0]}, expected {args.steps} at seed {seed}")
                if name == "gpu" and not counts[0]:
                    raise ValueError("No CUDA fitness batches. Check model eligibility and CUDA flags.")
                if name == "gpu" and args.trees and record and args.steps >= 200 and not counts[2]:
                    raise ValueError("Missing tree parent batches: "+result.stderr[-600:])
                simplifies = ["",""]
                if name == "gpu" and record and args.simplify:
                    reports = re.findall(r"^WF_SIMPLIFY (\d+) (\d+)$", result.stderr, re.M)
                    if not reports or not int(reports[-1][0]):
                        raise ValueError("Missing GPU simplification")
                    records = marker("WF_RECORDS")
                    if args.require_records and not records:
                        raise ValueError("No resident node and edge simplifications")
                    if records:
                        print("WF_RECORDS", seed, records, flush=True)
                    if args.require_resident_edges and not records:
                        # A device sort may still lead to a capacity fallback.
                        # Match the sort with the next cumulative result marker.
                        previous = 0
                        resident = False
                        for line in result.stderr.splitlines():
                            if line.startswith("TREE_TIME resident_sort "):
                                resident = True
                            if line.startswith("WF_SIMPLIFY "):
                                accelerated = int(line.split()[1])
                                if resident and accelerated > previous:
                                    break
                                previous, resident = accelerated, False
                        else:
                            raise ValueError("No successful CUDA simplification with resident edges")
                    simplifies = reports[-1]
                    print("CUDA simplifications", *simplifies, flush=True)
                mutations, selected = re.search(r"^END (\d+) (\d+)$",result.stdout,re.M).groups()
                sizes = [""]*3
                if record:
                    path = Path(tmp)/"final.trees"
                    ts = tskit.load(path)
                    # Compare encoded metadata directly. SLiM uses a json+struct
                    # codec that the high-level Python wrappers may not decode.
                    raw = _tskit.TableCollection(ts.sequence_length)
                    ts._ll_tree_sequence.dump_tables(raw)
                    tables.append(raw)
                    sizes = [ts.num_nodes, ts.num_edges, ts.num_trees]
                    path.unlink()
                rows.append([args.population,args.steps,int(record),seed,idx+1,name,f"{wall:.6f}",
                             mutations,selected,*counts,*sizes,*simplifies])
                print(*rows[-1],flush=True)
                rows[-1].extend(["archive" if args.reuse_stock else "live", *wf_stats])
                if args.sexual:
                    rows[-1].append(args.sexual)
            if outputs[0] != outputs[1]:
                mismatch = next((i for i,(a,b) in enumerate(zip(*outputs)) if a!=b), min(map(len, outputs)))
                raise ValueError(f"Output mismatch at seed {seed}, recording {record}, byte {mismatch}")
            if record and not tables[0].equals(tables[1], ignore_provenance=True):
                raise ValueError(f"Tree table mismatch at seed {seed}")
            writer.writerows(rows)
            out.flush()
