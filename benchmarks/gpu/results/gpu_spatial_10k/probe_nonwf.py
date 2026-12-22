"""Relink nonWF timing probes against a normal serial SLiM GPU benchmark build."""
import argparse
from pathlib import Path
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", type=Path, help="CMake release build used for gpu/build.py")
parser.add_argument("gpu", type=Path, help="directory containing build.py")
parser.add_argument("runtime", type=Path, help="generated sources and objects from build.py")
parser.add_argument("out", type=Path, help="new output directory")
parser.add_argument("--nvcc", default="nvcc")
parser.add_argument("--statements", action="store_true", help="also sample the six statements of nonwf_spatial.slim reproduction()")
args = parser.parse_args()
base, gpu, runtime, out = (p.resolve() for p in (args.base, args.gpu, args.runtime, args.out))
out.mkdir(parents=True)
cmake = base / "CMakeFiles/slim.dir"
flags = (cmake / "flags.make").read_text()
flags = shlex.split(" ".join(s.split("=", 1)[1] for s in flags.splitlines() if s.startswith("CXX_")))
link = shlex.split((cmake / "link.txt").read_text())
if "-fopenmp" in flags or "-DSLIM_GPU_RUN_CACHE" not in flags:
    parser.error("Expected a serial GPU benchmark build")

def insert(src, anchor, code, start=0):
    i = src.index(anchor, start)
    return src[:i] + code + "\n" + src[i:]

def compile_source(name, source):
    path = out / (name + ".cpp")
    path.write_text(source)
    return subprocess.Popen([link[0], *flags, "-I", gpu, "-c", path,
                             "-o", out / (name + ".o")], cwd=base)

# Time adjacent boundaries. Include the between-stage housekeeping with the
# preceding stage. The first boundary comes before the first() event.
src = (runtime / "community.cpp").read_text()
start = src.index("bool Community::_RunOneTickNonWF(void)")
pos = src.index("{", start) + 1
src = src[:pos] + """
    using StageClock = std::chrono::steady_clock;
    StageClock::time_point stamps[11];
    const int stageTick = tick_;
""" + src[pos:]
for stage in range(8):
    idx = stage if stage < 2 else stage + 1
    src = insert(src, f"cycle_stage_ = SLiMCycleStage::kNonWFStage{stage}",
                 f"stamps[{idx}] = StageClock::now();", start)
src = insert(src, "species->nonWF_MergeOffspring();", "stamps[2] = StageClock::now();", start)
# A single active species is assumed, including at tick 1.
src = insert(src, "for (LogFile *log_file", "stamps[9] = StageClock::now();", src.index("species->MaintainTreeSequence();", start))
src = insert(src, "return result;", r"""
        stamps[10] = StageClock::now();
        std::fprintf(stderr, "NONWF_NS %d", stageTick);
        for (int j=0; j<10; ++j)
            std::fprintf(stderr, " %lld", (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
                         stamps[j+1]-stamps[j]).count());
        std::fprintf(stderr, "\n");
""", src.index("cycle_stage_ = SLiMCycleStage::kStagePostCycle;", start))
jobs = [compile_source("community", src)]

# Time a full grid cache miss through the blocking copy of the answers.
header = (gpu / "spatial.h").read_text()
header = insert(header, "auto &neighbors = snapshots", "auto gridStart = std::chrono::steady_clock::now();")
header = insert(header, 'if (std::getenv("SLIM_GPU_TRACE_BATCHES"))', r"""
    auto gridNS = std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - gridStart).count();
    std::fprintf(stderr, "GRID_NS %s %d %lld\n", kind, int(data.individual_count_), (long long)gridNS);
""")
(out / "spatial.h").write_text(header)
src = (runtime / "interaction_type.cpp").read_text()
jobs.append(compile_source("interaction_type", '#include <chrono>\n' + src))

if args.statements:
    inc = '#include "sample_callback.h"\n'
    (out / "sample_callback.h").write_text(Path(__file__).with_name("sample_callback.h").read_text())
    sub = (runtime / "subpopulation.cpp").read_text()
    pos = sub.index("void Subpopulation::ApplyReproductionCallbacks(")
    sub = insert(sub, "Individual *individual = parent_individuals_[p_individual_index];",
                 "const bool sample = nonwfSample.start();", pos)
    sub = insert(sub, "EidosValue_SP result_SP = interpreter.EvaluateInternalBlock(reproduction_callback->script_);",
                 "if (sample) nonwfSample.root = reproduction_callback->compound_statement_node_;", pos)
    sub = insert(sub, "ClearErrorContext();",
                 "if (sample) { nonwfSample.root = nullptr; nonwfSample.lap(7); }", pos)
    pos = sub.index("void Subpopulation::ReproduceSubpopulation(")
    sub = insert(sub, "if (registered_reproduction_callbacks_.size() == 0)",
                 "nonwfSample.first = true;", pos)
    jobs.append(compile_source("subpopulation", inc + "SpatialCallbackSample nonwfSample;\n" + sub))

    src = (gpu.parents[2] / "eidos/eidos_interpreter.cpp").read_text()
    pos = src.index("EidosValue_SP EidosInterpreter::Evaluate_CompoundStatement(")
    src = insert(src, "for (const EidosASTNode *child_node : p_node->children_)", """
    const bool timeNode = nonwfSample.root == p_node;
    int statement = 0;
    if (timeNode) nonwfSample.lap(0);
    """, pos)
    stmt = "EidosValue_SP statement_result_SP = FastEvaluateNode(child_node);"
    end = src.index(stmt, pos) + len(stmt)
    src = src[:end] + "\n        if (timeNode) nonwfSample.lap(++statement);" + src[end:]
    jobs.append(compile_source("eidos_interpreter", inc + src))
    link[link.index("CMakeFiles/slim.dir/eidos/eidos_interpreter.cpp.o")] = out / "eidos_interpreter.o"

if any([job.wait() for job in jobs]):
    raise SystemExit("Compilation failed")
for name in ("individual", "community", "population", "species", "interaction_type", "subpopulation"):
    obj = name + ".o"
    folder = out if (out / obj).exists() else runtime
    link[link.index(f"CMakeFiles/slim.dir/core/{name}.cpp.o")] = folder / obj
link[link.index("-o")+1] = out / "slim_gpu"
subprocess.run([args.nvcc, *(a for a in link[1:] if not str(a).startswith("-") or a=="-o"),
                runtime / "libbatch.a", "-lpthread", "-ldl"], check=True, cwd=base)
