"""Build an experimental CUDA replay executable outside the production source tree."""
import argparse
from pathlib import Path
import shlex
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=Path, help="existing serial CMake Release build (Unix Makefiles)")
parser.add_argument("out", type=Path)
parser.add_argument("--nvcc", default="nvcc")
parser.add_argument("--arch", default="sm_80")
args = parser.parse_args()
build, out = args.build.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=True)
flags = (build / "CMakeFiles/slim.dir/flags.make").read_text()
flags = " ".join(line.split("=",1)[1] for line in flags.splitlines() if line.startswith("CXX_"))
link = shlex.split((build / "CMakeFiles/slim.dir/link.txt").read_text())
if "-fopenmp" in flags:
    parser.error("GPU benchmarks require a serial build")
src = (root / "core/individual.cpp").read_text()
start = src.index("void Individual_Class::DemandPhenotype_SUBPOP(")
pos = src.index("\n", src.index("{", src.index("case ChromosomeType::kZ_ZSexChromosome:", start)))
src = '#include "batch.h"\n#include <cstring>\n#include <chrono>\n' + src[:pos] + '\n#include "hook.inc"' + src[pos:]
(out / "individual.cpp").write_text(src)
subprocess.run([args.nvcc, "-O3", "-arch="+args.arch, "-std=c++14", "-lib", here / "batch.cu",
                "-o", out / "libbatch.a"], check=True)


def replace_object(name):
    subprocess.run([link[0], *shlex.split(flags), "-I", here, "-c", out / (name+".cpp"),
                    "-o", out / (name+".o")], check=True, cwd=build)
    link[link.index(f'CMakeFiles/slim.dir/core/{name}.cpp.o')] = out / (name+".o")


if "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/population.cpp").read_text()
    start = src.index("void Population::_TallyMutationReferences_FAST_FromMutationRunUsage(")
    pos = src.index("// each thread does its own tallying", start)
    src = '#include "batch.h"\n#include <chrono>\n#include <cstring>\n' + src[:pos] + '#include "tally.inc"\n' + src[pos:]
    (out / "population.cpp").write_text(src)
    replace_object("population")
replace_object("individual")
link[link.index("-o")+1] = out / "slim_gpu"
subprocess.run([args.nvcc, *(arg for arg in link[1:] if not str(arg).startswith('-') or arg=='-o'),
                out / "libbatch.a", "-lpthread", "-ldl"], check=True, cwd=build)
