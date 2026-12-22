"""Generate binary population snapshots used by the CUDA replay benchmark."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("optimized", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
setup = (Path(__file__).resolve().parent / "long.slim").read_text().split("1:102001 first()")[0]
for age, binary, prefix in [(20000, args.reference, "seed"), (80000, args.optimized, "late")]:
    script = setup + f"{age} late() {{ sim.outputFull(filePath=OUT, binary=T); }}\n"
    for seed in (41, 42, 43):
        path = (args.out / f"{prefix}{seed}.bin").resolve()
        subprocess.run([binary.resolve(), "-s", str(seed), "-d", f"OUT='{path}'"],
                       input=script, text=True, check=True)
