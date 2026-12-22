"""Extract stock late-snapshot fitness weights for alias_probe.cu."""
import subprocess
import sys
from pathlib import Path

stock, raw = sys.argv[1:]
setup = (Path(__file__).resolve().parent / "selection.slim").read_text().split("1 early()")[0]
script = setup.replace('initializeSLiMModelType("WF");',
                       'initializeSLiMModelType("WF"); initializeSLiMOptions(doMutationRunExperiments=F);') + '''
1 late() { sim.readFromPopulationFile(FILE); }
80001 first() { catn("WEIGHTS " + paste(format("%.17g", p1.cachedFitness(NULL)))); }
'''
for seed in (41,42,43):
    snapshot = Path(raw).resolve()/f"late{seed}.bin"
    output = subprocess.check_output([stock, "-s", str(seed), "-d", f"FILE='{snapshot}'"], input=script, text=True)
    row, = [line.split()[1:] for line in output.splitlines() if line.startswith("WEIGHTS ")]
    assert len(row) == 10000
    print(seed, *row)
