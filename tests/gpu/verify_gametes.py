"""Compare uninstrumented inheritance across script, fixation and deduplication boundaries."""
import argparse
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stock", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("--fast", action="store_true", help="check striped tally, direct fitness and packed GPU tables against stock and GSL")
args = parser.parse_args()
setup = (Path(__file__).resolve().parents[2] / "benchmarks/gpu/selection.slim").read_text().split("1 early()")[0]
setup = setup.replace('initializeSLiMModelType("WF");',
                      'initializeSLiMModelType("WF"); initializeSLiMOptions(doMutationRunExperiments=F);')
# Concentrate new mutations and breakpoints on a small region to exercise
# repeated positions and stacks. A fixed mutation triggers removal on tick 2.
setup = setup.replace("999999", "99").replace("1e-8", "1e-4")
script = setup + '''
1 early() { sim.addSubpop("p1", 10000); }
1 late() {
    p1.haplosomes.addNewMutation(m1, 0.0, 50);
    p1.haplosomes[0:9999].addNewMutation(m2, -0.01, 50);
}
14 late() { sim.outputFull(); }
31 early() { sim.outputFull(); }
53 first() { sim.outputFull(); }
81 late() { p1.haplosomes.addNewMutation(m1, 0.0, 60); }
109 first() {
    catn(format("%.17g", p1.cachedFitness(NULL)));
    sim.outputFull();
    catn(format("%.17g", runif(32)));
}
'''
for mode in ("stock", "flat", "edits", "combined", "resident"):
    env = {k:v for k,v in os.environ.items() if not k.startswith("SLIM_GPU")}
    if mode != "stock":
        for flag in ("", "_PERSIST", "_TALLY", "_FILTER", "_MAP", "_PARENTS", "_TOKENS"):
            env["SLIM_GPU"+flag] = "1"
        if mode != "flat":
            env["SLIM_GPU_EDITS"] = "1"
        if mode != "edits":
            env["SLIM_GPU_FLAT"] = "1"
        if mode == "resident":
            env["SLIM_GPU_RESIDENT_EDITS"] = "1"
            if args.fast:
                env.update(SLIM_GPU_STRIPED="1", SLIM_GPU_DIRECT="1", SLIM_GPU_PACKED="1", SLIM_GPU_OVERLAP="1", SLIM_GPU_WIDE="1", SLIM_GPU_CHECK_PACKED="1")
    proc = subprocess.run([(args.stock if mode == "stock" else args.gpu).resolve(), "-s", "41"],
                          input=script.encode(), env=env, capture_output=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:].decode())
    if mode == "stock":
        expected = proc.stdout
    else:
        counts, = [line.split() for line in proc.stderr.splitlines() if line.startswith(b"GAMETE_BATCH 100 ")]
        if (int(counts[2]) > 0) != (mode != "edits") or (int(counts[3]) > 0) != (mode != "flat"):
            raise ValueError(f"Missing coverage for {mode}")
        if proc.stdout != expected:
            raise ValueError(f"Stock output mismatch for {mode}")
        print(mode, len(expected), "identical bytes")
