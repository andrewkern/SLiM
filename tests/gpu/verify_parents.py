"""Check batched draws from a fresh population, including selfing fallback."""
import argparse
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stock", type=Path)
parser.add_argument("gpu", type=Path)
parser.add_argument("--tokens", action="store_true", help="also gather mutation run identities on the GPU")
parser.add_argument("--inherit", action="store_true", help="exercise GPU edits, deferred runs and capacity fallback")
parser.add_argument("--resident-edits", action="store_true", help="test lazy list restoration during CPU fallback")
parser.add_argument("--fast", action="store_true", help="check striped tally, direct fitness and packed GPU tables against stock and GSL")
args = parser.parse_args()
if args.fast:
    args.resident_edits = True
if args.resident_edits:
    args.inherit = True
if args.inherit:
    args.tokens = True
marker = b"TOKENS 100 " if args.tokens else b"PARENTS 100 "
setup = (Path(__file__).resolve().parents[2] / "benchmarks/gpu/selection.slim").read_text().split("1 early()")[0]
setup = setup.replace("initializeRecombinationRate(1e-8)", "initializeRecombinationRate(1e-6)")
setup = setup.replace('initializeSLiMModelType("WF");', '''initializeSLiMModelType("WF");
    initializeSLiMOptions(doMutationRunExperiments=F, preventIncidentalSelfing=REJECT);''')
model = setup + '''
1 early() { sim.addSubpop("p1", 10000); }
1 late() { p1.haplosomes[0:9999].addNewMutation(m2, -0.05, 100); }
60 late() { sim.mutationsOfType(m2).setDominanceForTrait(0, 0.35); }
110 first() {
    catn(format("%.17g", p1.cachedFitness(NULL)));
    sim.outputFull();
    catn(format("%.17g", runif(32)));
}
'''
for reject in ("F", "T"):
    outputs = []
    for gpu, binary in enumerate([args.stock, args.gpu]):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLIM_GPU")}
        if gpu:
            for flag in ("", "_PERSIST", "_TALLY", "_FILTER", "_MAP", "_PARENTS", "_VERIFY"):
                env["SLIM_GPU" + flag] = "1"
            if args.tokens:
                env["SLIM_GPU_TOKENS"] = "1"
            if args.inherit:
                env.update(SLIM_GPU_EDITS="1", SLIM_GPU_FLAT="1")
            if args.resident_edits:
                env.pop("SLIM_GPU_VERIFY")
                env["SLIM_GPU_RESIDENT_EDITS"] = "1"
                if args.fast:
                    env.update(SLIM_GPU_STRIPED="1", SLIM_GPU_DIRECT="1", SLIM_GPU_PACKED="1", SLIM_GPU_OVERLAP="1", SLIM_GPU_WIDE="1", SLIM_GPU_CHECK_PACKED="1")
        proc = subprocess.run([binary.resolve(), "-s", "41", "-d", f"REJECT={reject}"],
                              input=model.encode(), capture_output=True, env=env)
        if proc.returncode:
            raise RuntimeError(proc.stderr[-2000:].decode())
        if gpu and (marker in proc.stderr) != (reject == "F"):
            raise ValueError("Unexpected parent batch coverage")
        if gpu and args.inherit and reject == "F":
            row, = [r.split() for r in proc.stderr.splitlines() if r.startswith(b"GAMETE_BATCH 100 ")]
            if int(row[2]) != 100 or not 0 < int(row[3]) < int(row[4]):
                raise ValueError("Missing deferred batches, GPU edits or CPU fallback")
        outputs.append(proc.stdout)
    if outputs[0] != outputs[1]:
        raise ValueError(f"Stock mismatch with preventIncidentalSelfing={reject}")
    print(f"preventIncidentalSelfing={reject}", len(outputs[0]), "identical bytes")
