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
parser.add_argument("--profile", action="store_true", help="record WF stage times and CUDA kernel events")
parser.add_argument("--gametes", action="store_true", help="also count mutation and breakpoint draws during profiling")
args = parser.parse_args()
if args.gametes and not args.profile:
    parser.error("--gametes requires --profile")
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
defines = ["-DSLIM_GPU_TIMING"] if args.profile else []
subprocess.run([args.nvcc, *defines, "-O3", "-arch="+args.arch, "-std=c++14", "-lib", here / "batch.cu",
                "-o", out / "libbatch.a"], check=True)


def replace_object(name):
    if args.profile:
        path = out / (name+".cpp")
        source = path.read_text()
        for signature, field in (
            ("void Species::PrepareForTraitCalculations(", "prepare"),
            ("void Individual_Class::DemandPhenotype_SUBPOP(", "demand"),
            ("void Subpopulation::_CalculateFitnessAfterDemand(", "convert"),
            ("void Subpopulation::UpdateWFFitnessBuffers(", "buffers"),
        ):
            if signature in source:
                pos = source.index("{", source.index(signature))+1
                source = source[:pos] + f"\n    FitnessScope timer_{field}(fitnessTimers().{field});" + source[pos:]
        if name == "subpopulation":
            pos = source.index("lookup_parent_ = gsl_ran_discrete_preproc(")
            source = source[:pos] + "FitnessScope timer_lookup(fitnessTimers().lookup);\n" + source[pos:]
        path.write_text('#include "fitness_timers.h"\n' + source)
    subprocess.run([link[0], *defines, *shlex.split(flags), "-I", here, "-c", out / (name+".cpp"),
                    "-o", out / (name+".o")], check=True, cwd=build)
    link[link.index(f'CMakeFiles/slim.dir/core/{name}.cpp.o')] = out / (name+".o")


if args.profile:
    (out / "subpopulation.cpp").write_text((root / "core/subpopulation.cpp").read_text())
    replace_object("subpopulation")
    src = (root / "core/community.cpp").read_text()
    start = src.index("bool Community::_RunOneTickWF(void)")
    pos = src.index("{", start) + 1
    src = src[:pos] + """
    using Timer = std::chrono::steady_clock;
    Timer::time_point stageStart;
    double elapsed[7] = {};
""" + src[pos:]
    for stage in range(7):
        pos = src.index(f"cycle_stage_ = SLiMCycleStage::kWFStage{stage}", start)
        src = src[:pos] + "stageStart = Timer::now();\n        " + src[pos:]
        end = src.index(f"SLIM_PROFILE_BLOCK_END(profile_stage_totals_[{stage+1}]);", pos)
        pos = src.rindex("#if (SLIMPROFILING == 1)", pos, end)
        code = f"elapsed[{stage}] = std::chrono::duration<double>(Timer::now()-stageStart).count();\n"
        if stage == 6:
            code += """
        auto &f = fitnessTimers();
        std::cerr << "DETAIL " << tick_ << " " << f.prepare << " " << f.demand << " "
                  << f.convert << " " << f.buffers << " " << f.lookup << " " << f.registry << std::endl;
        f = FitnessTimers{};
        std::cerr << "STAGES " << tick_;
        for (double t : elapsed) std::cerr << " " << t;
        std::cerr << std::endl;
"""
        src = src[:pos] + code + src[pos:]
    (out / "community.cpp").write_text('#include "batch.h"\n#include <chrono>\n' + src)
    replace_object("community")

if "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/species.cpp").read_text()
    pos = src.index("if (species_is_all_nonneutral)", src.index("bool species_is_all_nonneutral ="))
    src = '#include "batch.h"\n' + src[:pos] + """
        // Use SLiM's main-buffer regime so CPU fallback still has valid lists.
        if (filterEnabled() && new_trait_calculation_regime_DIPLOID == TraitCalculationRegime::kNoActiveCallbacks &&
            Chromosomes().size() == 1 && Chromosomes()[0]->Type() == ChromosomeType::kA_DiploidAutosome &&
            traits_.size() == 1 && pure_independent_dominance_traits.empty())
            species_is_all_nonneutral = true;
        """ + src[pos:]
    (out / "species.cpp").write_text(src)
    replace_object("species")
    src = (root / "core/population.cpp").read_text()
    if args.gametes:
        start = src.index("void Population::HaplosomeCrossed(")
        pos = src.index("slim_position_t *breakpoints_ptr = nullptr;", start)
        src = src[:pos] + """
        // The single-autosome WF replay calls this specialization twice per child.
        static unsigned long long kinds[4] = {};
        ++kinds[(num_mutations > 0) + 2*(num_breakpoints > 0)];
        if (kinds[0]+kinds[1]+kinds[2]+kinds[3] == 2*Batch::maxN) {
            std::cerr << "GAMETES " << community_.Tick();
            for (auto &n : kinds) { std::cerr << " " << n; n = 0; }
            std::cerr << std::endl;
        }
        """ + src[pos:]
    start = src.index("void Population::_TallyMutationReferences_FAST_FromMutationRunUsage(")
    pos = src.index("// each thread does its own tallying", start)
    src = '#include "batch.h"\n#include <chrono>\n#include <cstring>\n' + src[:pos] + '#include "tally.inc"\n' + src[pos:]
    (out / "population.cpp").write_text(src)
    replace_object("population")
replace_object("individual")
link[link.index("-o")+1] = out / "slim_gpu"
subprocess.run([args.nvcc, *(arg for arg in link[1:] if not str(arg).startswith('-') or arg=='-o'),
                out / "libbatch.a", "-lpthread", "-ldl"], check=True, cwd=build)
