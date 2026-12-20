"""Compare whole WF generations from three matched population snapshots."""
import argparse
import csv
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("optimized", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("raw", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--cpu", type=int, required=True)
parser.add_argument("--late", action="store_true")
parser.add_argument("--resident", action="store_true", help="compare compact, persistent, tally and combined CUDA paths")
parser.add_argument("--previous", type=Path, help="with --resident, compare both CPU builds, previous CUDA and combined")
parser.add_argument("--seed", type=int, choices=(41, 42, 43), help="run one complete seed separately")
args = parser.parse_args()
if args.previous and not args.resident:
    parser.error("--previous requires --resident")
start = 80000 if args.late else 20000
prefix = "late" if args.late else "seed"
binaries = dict(original=args.reference, optimized=args.optimized, gpu=args.gpu, verify=args.gpu)
if args.resident:
    binaries.update(persist=args.gpu, tally=args.gpu, both=args.gpu)
if args.previous:
    binaries["gpu"] = args.previous
setup = (Path(__file__).parents[1] / "selection.slim").read_text().split("1 early()")[0]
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
args.out.parent.mkdir(parents=True, exist_ok=True)
with args.out.open("w") as f:
    writer = csv.writer(f, lineterminator="\n")
    extras = ["hits", "misses", "tally_pack_s", "tally_device_s", "tally_bytes",
              "tally_hits", "tally_misses"] if args.resident else []
    writer.writerow(["warmup", "seed", "rep", "build", "wall_s", "cpu_s", "packing_s",
                     "device_roundtrip_s", "scatter_s", "bytes", "mutations", "selected", "next_rng", *extras])
    for seed in ([args.seed] if args.seed else (41, 42, 43)):
        expected = None
        base = ["original", "optimized", "gpu"]
        trials = [(0, "verify")]
        if args.previous:
            base = ["original", "optimized", "gpu", "both"]
        elif args.resident:
            base = ["gpu", "persist", "both", "tally"]
            trials.append((0, "optimized"))
        for rep in range(len(base)):
            offset = (rep+seed-41)%len(base)
            trials += [(rep+1, which) for which in base[offset:]+base[:offset]]
        for rep, which in trials:
            env = os.environ.copy()
            env.pop("SLIM_GPU", None)
            env.pop("SLIM_GPU_VERIFY", None)
            env.pop("SLIM_GPU_PERSIST", None)
            env.pop("SLIM_GPU_TALLY", None)
            persist = args.resident and which in ("persist", "both", "verify")
            tally = args.resident and which in ("tally", "both", "verify")
            if persist:
                env["SLIM_GPU_PERSIST"] = "1"
            if tally:
                env["SLIM_GPU_TALLY"] = "1"
            if which not in ("optimized", "original"):
                env["SLIM_GPU"] = "1"
            if which == "verify":
                env["SLIM_GPU_VERIFY"] = "1"
            snapshot = (args.raw / f"{prefix}{seed}.bin").resolve()
            cmd = ["taskset", "-c", str(args.cpu), binaries[which].resolve(), "-s", str(seed),
                   "-d", f"FILE='{snapshot}'", "-d", f"SEED={seed}"]
            p = subprocess.run(cmd, input=script, text=True, capture_output=True, env=env)
            if p.returncode:
                raise RuntimeError(p.stderr[-2000:])
            times, = [s.split()[1:] for s in p.stdout.splitlines() if s.startswith("TIME ")]
            end, = [s.split()[1:] for s in p.stdout.splitlines() if s.startswith("END ")]
            if expected is None:
                expected = end
            if end != expected:
                raise ValueError(f"Replay mismatch at {seed} {which}")
            costs = [""]*4
            if which not in ("optimized", "original"):
                rows = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("COST 400 ")]
                if len(rows) != 1:
                    raise ValueError(p.stderr[-1500:])
                costs = rows[0]
            extra = [""]*len(extras)
            if persist:
                hits, = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("RESIDENT 400 ")]
                if sum(map(int, hits)) != 400*20000:
                    raise ValueError("Expected one run per haplosome")
                extra[:2] = hits
            if tally:
                totals, = [s.split()[2:] for s in p.stderr.splitlines() if s.startswith("TALLY 401 ")]
                if int(totals[0]) != start+400:
                    raise ValueError("Unexpected final tally tick")
                extra[2:] = totals[1:]
            writer.writerow([start, seed, rep, which, *times, *costs, *end, *extra])
            f.flush()
            print(seed, rep, which, times[0], flush=True)
