"""Exercise arena rollover and compare the snapshot continuation to CPU SLiM."""
import argparse
import os
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gpu"))

import stock_cache
import wf_loop

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("cpu", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("snapshots", type=Path)
parser.add_argument("--candidate", choices=["filter", "map", "parents", "tokens"])
parser.add_argument("--production-path", action="store_true", help="compare complete outputs with per-kernel CPU verification disabled")
parser.add_argument("--seed", type=int, default=41, choices=(41,42,43))
parser.add_argument("--parents", action="store_true", help="also sample all parent IDs at fitness checkpoints")
parser.add_argument("--inherit", choices=("flat", "edits", "combined", "resident"), help="defer run installation, batch edits, combine both, or keep edited lists on device")
parser.add_argument("--fast", action="store_true", help="check striped tally, direct fitness and packed GPU tables against stock and GSL")
parser.add_argument("--resident-loop", action="store_true", help="check the resident loop at every script boundary")
parser.add_argument("--cpu", dest="core", type=int, help="pin the two processes to the same CPU")
stock_cache.add_options(parser)
args = parser.parse_args()
if (args.save_stock or args.reuse_stock) and args.core is None:
    parser.error("Archiving requires --cpu")
if args.resident_loop and (args.candidate or args.inherit or args.fast or args.parents):
    parser.error("--resident-loop selects its own audit configuration")
if args.fast and (args.inherit != "resident" or not args.production_path):
    parser.error("--fast requires --inherit resident --production-path")
if args.inherit and args.candidate != "tokens":
    parser.error("--inherit requires --candidate tokens")
if args.parents and args.candidate in ("parents", "tokens"):
    parser.error("Pedigree tracking disables batched parent draws")
setup = (Path(__file__).resolve().parents[2] / "benchmarks/gpu/selection.slim").read_text().split("1 early()")[0]
setup = setup.replace('initializeSLiMModelType("WF");',
                      'initializeSLiMModelType("WF"); initializeSLiMOptions(doMutationRunExperiments=F);')
parents = ""
if args.parents:
    setup = setup.replace("doMutationRunExperiments=F", "keepPedigrees=T, doMutationRunExperiments=F")
    parents = "catn(p1.individuals.pedigreeParentIDs);"
script = setup + '''
1 late() { sim.readFromPopulationFile(FILE); setSeed(SEED); }
''' + ''.join(
    f'{tick} first() {{ catn(format("%.17g", p1.cachedFitness(NULL))); {parents} }}\n'
    for tick in range(80001, 82602, 100)
) + '''
82601 first() {
    sim.outputFull();
    catn(format("%.17g", runif(16)));
}
'''
snapshot = (args.snapshots / f"late{args.seed}.bin").resolve()
outputs = []
for gpu, binary in enumerate([args.cpu, args.gpu]):
    env = {k:v for k,v in os.environ.items() if not k.startswith("SLIM_GPU")}
    if gpu and args.resident_loop:
        env = wf_loop.environment(check=not args.production_path)
    elif gpu:
        env.update(SLIM_GPU="1", SLIM_GPU_PERSIST="1", SLIM_GPU_TALLY="1", SLIM_GPU_VERIFY="1")
        if args.production_path:
            env.pop("SLIM_GPU_VERIFY")
        if args.candidate:
            env["SLIM_GPU_FILTER"] = "1"
        if args.candidate in ("map", "parents", "tokens"):
            env["SLIM_GPU_MAP"] = "1"
        if args.candidate in ("parents", "tokens"):
            env["SLIM_GPU_PARENTS"] = "1"
        if args.candidate == "tokens":
            env["SLIM_GPU_TOKENS"] = "1"
        if args.inherit in ("edits", "combined", "resident"):
            env["SLIM_GPU_EDITS"] = "1"
        if args.inherit in ("flat", "combined", "resident"):
            env["SLIM_GPU_FLAT"] = "1"
        if args.inherit == "resident":
            env["SLIM_GPU_RESIDENT_EDITS"] = "1"
            if args.fast:
                env.update(SLIM_GPU_STRIPED="1", SLIM_GPU_DIRECT="1", SLIM_GPU_PACKED="1", SLIM_GPU_OVERLAP="1", SLIM_GPU_WIDE="1", SLIM_GPU_CHECK_PACKED="1")
    cmd = [binary.resolve(), "-s", str(args.seed), "-d", f"SEED={args.seed}", "-d", f"FILE='{snapshot}'"]
    if args.core is not None:
        cmd = ["taskset", "-c", str(args.core), *cmd]
    if args.save_stock or args.reuse_stock:
        p, _ = stock_cache.run(args, cmd, script, env, stock=not gpu, snapshot=snapshot)
        p.stdout, p.stderr = p.stdout.encode(), p.stderr.encode()
    else:
        p = subprocess.run(cmd, input=script.encode(), capture_output=True, env=env)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:].decode())
    outputs.append(p.stdout)
    if gpu:
        lines = p.stderr.decode().splitlines()
        if args.resident_loop:
            stats = wf_loop.report(p.stderr.decode())
            if stats.resident_steps != 26*99 or stats.entries_to_loop != 26 or stats.longest_residency != 99:
                raise ValueError(f"Missing WF script boundary: {stats}")
            if not args.production_path and stats.verified_generations != stats.resident_steps:
                raise ValueError(f"Incomplete WF audit: {stats}")
            print(stats)
            continue
        if args.candidate in ("map", "parents", "tokens"):
            mapped = [int(line.split()[2]) for line in lines if line.startswith("MAPPED ")]
            if len(mapped) != 6 or mapped[-1] < 0.9*2400*20000:
                raise ValueError(f"Insufficient mapped inheritance: {mapped}")
            print("Inherited haplosomes through batch 2400", mapped[-1])
        if args.candidate in ("parents", "tokens") and f"{args.candidate.upper()} 2300 " not in p.stderr.decode():
            raise ValueError("Insufficient parent batches")
        if args.inherit:
            samples = [list(map(int, line.split()[1:])) for line in lines if line.startswith("GAMETE_BATCH ")]
            if not samples:
                raise ValueError("No inheritance counters")
            n, flat, edits, total = samples[-1]
            print("Batches, deferred, GPU edits, total events", n, flat, edits, total)
            if args.inherit != "flat" and edits < 0.9*total:
                raise ValueError("Insufficient GPU edits")
            if args.inherit != "edits" and flat < 0.9*n:
                raise ValueError("Insufficient deferred batches")
        if args.inherit == "resident":
            row, = [line for line in lines if line.startswith(f"RESIDENT_EDITS {n} ")]
            kept, reserved, restored = map(int, row.split()[2:])
            if kept < .9*total or (args.production_path and not restored):
                raise ValueError("Insufficient resident edits or missing host restoration")
            print("Resident edits, reserved IDs, restored IDs", kept, reserved, restored)
        if args.fast and "EARLY_GPU 2300" not in lines:
            raise ValueError("Missing overlapping fitness batches")
        if args.fast and "DIRECT 2300" not in lines:
            raise ValueError("Missing direct fitness batches")
        if args.production_path:
            if not any(line.startswith("COST 2400 ") for line in lines):
                raise ValueError("Missing GPU batches")
            continue
        labels = ["TALLY_ARENA 2401 "]
        if not args.candidate:
            labels.append("FIT_ARENA 2400 ")
        for label in labels:
            generation, = [int(line.split()[2]) for line in lines if line.startswith(label)]
            if generation < 2:
                raise ValueError(f"Did not exercise rollover in {label}")
            print(label, "generation", generation)
if outputs[0] != outputs[1]:
    raise ValueError("CPU and GPU continuation differed")
print(len(outputs[0]), "identical bytes")
