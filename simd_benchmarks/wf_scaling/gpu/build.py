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
# Legacy benchmark commands may still pass this option. It does not
# specialize the executable or select a capacity.
parser.add_argument("--population", type=int, help=argparse.SUPPRESS)
args = parser.parse_args()
if args.population is not None:
    print("Population size is determined at runtime. Ignoring --population.")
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
# Tree recording writes all three coordinates even for nonspatial WF.
# Stock only initializes them under leak checking. Growing a population
# can reuse pages from the CUDA audit, leaving old data in unused axes.
# Initialize once at construction, preserving later scripted assignments.
pos = src.index("\n{", src.index("Individual::Individual("))
src = src[:pos] + ", spatial_x_(0.0), spatial_y_(0.0), spatial_z_(0.0)" + src[pos:]
start = src.index("void Individual_Class::DemandPhenotype_SUBPOP(")
pos = src.index("\n", src.index("{", src.index("case ChromosomeType::kZ_ZSexChromosome:", start)))
src = '#include "batch.h"\n#include <cstring>\n#include <chrono>\n' + src[:pos] + '\n#include "hook.inc"' + src[pos:]
# Direct batches start at a unit phenotype in the device kernel.
pos = src.index("for (int trait_indices_index", src.index("recalc_decisions.resize(", start))
src = src[:pos] + "const bool directBatch = flatGeneration().direct;\n    if (!directBatch) " + src[pos:]
(out / "individual.cpp").write_text(src)
defines = []
if args.profile:
    defines.append("-DSLIM_GPU_TIMING")
# Use the same acceptance thresholds and step widths as SLiM's bundled
# GSL sampler. Its tail and close comparisons still use GSL itself.
ziggurat = (root / "gsl/randist/gausszig.c").read_text()
with (out / "spatial_ziggurat.h").open("w") as header:
    for name, dtype in (("ktab", "unsigned"), ("wtab", "double"), ("ytab", "double")):
        start = ziggurat.index(name + "[128] = {")
        table = ziggurat[start:ziggurat.index("};", start)+2]
        header.write(f"__device__ const {dtype} {table}\n")
subprocess.run([args.nvcc, *defines, "-O3", "-arch="+args.arch, "-std=c++14", "-I", out, "-lib", here / "batch.cu",
                "-o", out / "libbatch.a"], check=True)


def replace_object(name):
    if args.profile:
        path = out / (name+".cpp")
        source = path.read_text()
        for signature, field in (
            ("void Population::TallyMutationRunReferencesForPopulation(", "usage"),
            ("void Population::FreeUnusedMutationRuns(", "reclaim"),
            ("void Population::RemoveAllFixedMutations(", "removal"),
            ("void Population::UniqueMutationRuns(", "unique"),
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


if "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/interaction_type.cpp").read_text()
    pos = src.index("void InteractionType::EvaluateSubpopulation(")
    src = src[:pos] + '#include "spatial.h"\n' + src[pos:]
    # Tie each result to the lifetime of the evaluated position buffer,
    # including re-evaluation, invalidation, move assignment and destruction.
    for name, count in (("subpop_data->positions_", 1), ("data.positions_", 1), ("positions_", 2)):
        release = f"free({name});"
        if src.count(release) != count:
            raise ValueError(f"Review spatial snapshot lifetime in interaction_type.cpp, expected {count} {release}")
        src = src.replace(release, f"spatial::release({name});")
    pos = src.index("// Note that we do not create the k-d tree here.")
    src = src[:pos] + """
    if (spatiality_string_=="xy" && !receiver_constraints_.has_constraints_ &&
        !exerter_constraints_.has_constraints_ && subpop_data->positions_) {
        spatial::last = {this, p_subpop, subpop_data, subpop_data->positions_, max_distance_,
                         max_distance_sq_, if_type_==SpatialKernelType::kFixed && if_param1_==1.};
    }
    """ + src[pos:]
    start = src.index("EidosValue_SP InteractionType::ExecuteMethod_nearestNeighbors(")
    pos = src.index("SLiM_kdNode *kd_root_ALL =", start)
    src = src[:pos] + '\n#include "nearest.inc"\n        ' + src[pos:]
    pos = src.index("return EidosValue_SP(result_vec);", pos)
    src = src[:pos] + """
        if (gpuNearest && (result_vec->Count()!=int(gpuNearest->nearest>=0) ||
            (gpuNearest->nearest>=0 && result_vec->ObjectData()[0]!=exerter_subpop->parent_individuals_[gpuNearest->nearest])))
            EIDOS_TERMINATION << "GPU nearest neighbor mismatch at index " << receiver_index_in_subpop << EidosTerminate();
        """ + src[pos:]
    start = src.index("EidosValue_SP InteractionType::ExecuteMethod_totalOfNeighborStrengths(")
    pos = src.index("SLiM_kdNode *kd_root_EXERTERS =", start)
    src = src[:pos] + '\n#include "spatial.inc"\n    ' + src[pos:]
    pos = src.index("return result_SP;", start)
    src = src[:pos] + """
        if (gpuCounts) for (int i=0;i<receivers_count;++i)
            if (gpuCounts[i].count!=result_vec->data()[i])
                EIDOS_TERMINATION << "GPU neighbor count mismatch at index " << i << EidosTerminate();
        """ + src[pos:]
    (out / "interaction_type.cpp").write_text(src)
    replace_object("interaction_type")

if args.profile or "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/subpopulation.cpp").read_text()
    if "-DSLIM_GPU_RUN_CACHE" in flags:
        start = src.index("void Subpopulation::ReproduceSubpopulation(")
        src = src[:start] + '#include "spatial_plan.h"\n' + src[start:]
        pos = src.index("if (species_.RandomizingCallbackOrder())", start)
        src = src[:pos] + '#include "spatial_reproduce.inc"\n    ' + src[pos:]
    start = src.index("void Subpopulation::UpdateFitness(")
    pos = src.index("if (has_constant_fitness)\n", src.index("has_constant_fitness = false;", start))
    src = src[:pos] + '#include "direct.inc"\n    ' + src[pos:]
    pos = src.index("(this->*(_CalculateFitnessAfterDemand_TEMPLATED))", start)
    src = src[:pos] + "if (!flatGeneration().fitness) " + src[pos:]
    pos = src.index("double fitness = (double)parent_individuals_[i]->cached_fitness_UNSAFE_;", src.index("void Subpopulation::UpdateWFFitnessBuffers("))
    src = src[:pos] + """if (auto *gpu = flatGeneration().fitness) {
                    double w = gpu[i] > 0 ? gpu[i] : 0;
                    cached_parental_fitness_[i] = w;
                    totalFitness += w;
                    continue;
                }
                """ + src[pos:]
    # GPU distributions can reuse the existing GSL allocation while
    # packing the upload. Keep the conventional table valid for scripts.
    start = src.index("void Subpopulation::UpdateWFFitnessBuffers(")
    pos = src.index("{", start)+1
    src = src[:pos] + """
    double gpuTotal = 0;
    parentState().packed = false;
    """ + src[pos:]
    pos = src.index("if (totalFitness <= 0.0)", src.index("if (auto *gpu", start))
    src = src[:pos] + "gpuTotal = totalFitness;\n            " + src[pos:]
    pos = src.index("if (lookup_parent_)", start)
    src = src[:pos] + """
        if (flatGeneration().fitness && lookup_parent_ && lookup_parent_->K == size_t(wfN()) &&
            parentState().table == lookup_parent_ && std::getenv("SLIM_GPU_PACKED")) {
#ifdef SLIM_GPU_TIMING
            FitnessScope timer_packed(fitnessTimers().lookup);
#endif
#include "packed.inc"
            return;
        }
        """ + src[pos:]
    # Borrow the current GSL table only until its owner frees it.
    src = src.replace("gsl_ran_discrete_free(lookup_parent_);",
                      "{ parentState().table = nullptr; gsl_ran_discrete_free(lookup_parent_); }")
    pos = src.index(";", src.index("lookup_parent_ = gsl_ran_discrete_preproc("))+1
    src = src[:pos] + "\n            parentState().table = lookup_parent_;" + src[pos:]
    # The window path is disabled for user-visible pedigrees. Avoid
    # visiting the scattered objects solely for hidden lifetime counts.
    pos = src.index("{", src.index("void Subpopulation::TallyLifetimeReproductiveOutput("))+1
    src = src[:pos] + "\n    if (!treeWindow().rows.empty()) return;\n" + src[pos:]
    pos = src.index("if (species_.PedigreesEnabled())",src.index("void Subpopulation::SwapChildAndParentHaplosomes("))
    src = src[:pos] + "if (treeWindow().rows.empty() && species_.PedigreesEnabled())" + src[pos+len("if (species_.PedigreesEnabled())"):]
    (out / "subpopulation.cpp").write_text('#include "batch.h"\n' + src)
    replace_object("subpopulation")

if args.profile:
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
        std::cerr << "PIPE " << tick_ << " " << f.parentPack << " " << f.drawLoop
                  << " " << f.parentTrip << " " << f.install << " " << f.usage << " "
                  << f.reclaim << " " << f.removal << " " << f.unique << " " << f.batches;
        for (double t : f.event) std::cerr << " " << t;
        for (int n : f.count) std::cerr << " " << n;
        std::cerr << std::endl;
        f = FitnessTimers{};
        std::cerr << "STAGES " << tick_;
        for (double t : elapsed) std::cerr << " " << t;
        std::cerr << std::endl;
"""
        src = src[:pos] + code + src[pos:]
elif "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/community.cpp").read_text()

if args.profile or "-DSLIM_GPU_RUN_CACHE" in flags:
    start = src.index("bool Community::_RunOneTickWF(void)")
    for stage in ("first", "early", "late"):
        pos = src.index(f"for (SLiMEidosBlock *script_block : {stage}_blocks)", start)
        src = src[:pos] + f"if (!{stage}_blocks.empty()) {{ generationLoop().flush(); treeWindow().flush(); inheritance().invalidate(); }}\n        " + src[pos:]
    pos = src.index("for (SLiMEidosBlock *script_block : first_blocks)",start)
    src = src[:pos] + "if (loopRequested() && !first_blocks.empty()) generationLoop().report();\n        " + src[pos:]
    # Restore before falling back to a normal tick if fitness skipped a batch.
    pos = src.index("cycle_stage_ = SLiMCycleStage::kWFStage2", start)
    src = src[:pos] + """
        generationLoop().allowed = log_file_registry_.empty();
        if (!generationLoop().allowed || inheritance().tick != tick_-1 || !parentState().table) {
            generationLoop().flush();
            flatGeneration().flush();
        }
        """ + src[pos:]
    if not args.profile and "-DSLIM_GPU_RUN_CACHE" in flags:
        start = src.index("bool Community::_RunOneTickNonWF(void)")
        src = src[:start] + '#include "spatial_host.h"\n#include "spatial_observe.h"\n' + src[start:]
        pos = src.index("{", start)+1
        src = src[:pos] + """
    TreeClock tickTimer(tick_==1 ? "spatial_initial_tick" : "spatial_other_ticks");
    spatial::Schedule plan;
    auto &spatialState = spatial::residents();
    bool spatialReady = false;
    """ + src[pos:]
        pos = src.index("for (SLiMEidosBlock *script_block : first_blocks)", start)
        src = src[:pos] + """
        spatialReady = log_file_registry_.empty() && all_tick_ranges_evaluated_ &&
            plan.prepare(*this,first_blocks) && spatialState.resume(plan);
        if (!spatialReady) spatialState.restore(tick_);
        if (!spatialState.active())
        """ + src[pos:]
        # Stage 1 increments the tree clock before drawing a single birth.
        # The device step replaces stages 1-5, leaving late events and
        # all of SLiM's ordinary tick-end scheduling in place.
        pos = src.index("tree_seq_tick_offset_ = 0;", start)+len("tree_seq_tick_offset_ = 0;")
        src = src[:pos] + """
        cycle_stage_ = SLiMCycleStage::kNonWFStage1GenerateOffspring;
    }
    if (!spatialReady || !spatialState.advance(plan,tick_)) {
    {
    """ + src[pos:]
        pos = src.index("// Stage 6: Execute late()", pos)
        src = src[:pos] + "}\n    " + src[pos:]
        pos = src.index("for (SLiMEidosBlock *script_block : late_blocks)", pos)
        end = src.index("ExecuteEidosEvent(script_block);", pos) + len("ExecuteEidosEvent(script_block);")
        src = src[:pos] + """for (SLiMEidosBlock *script_block : late_blocks) {
            spatial::LateEvent event(script_block,spatialState,tick_);
            if (event.pending) ExecuteEidosEvent(script_block);
        }""" + src[end:]
        pos = src.index("subpop_pair.second->IncrementIndividualAges();", pos)
        src = src[:pos] + "if (!spatialState.active()) " + src[pos:]
        pos = src.index("SimulationHasFinished();", pos)
        src = src[:pos] + "{ spatialState.finish(tick_); " + src[pos:pos+len("SimulationHasFinished();")] + " }" + src[pos+len("SimulationHasFinished();"):]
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
    for method, tag in [("SimplifyAllTreeSequences", "simplify"), ("_SimplifyTreeSequence", "tables")]:
        pos = src.index("{", src.index("void Species::"+method+"("))+1
        src = src[:pos] + f'\n    TreeClock treeClock("{tag}");\n' + src[pos:]
    pos = src.index("{", src.index("void Species::SimplifyAllTreeSequences("))+1
    # Dispatch the active recorder before the WF fallback can
    # materialize its deferred mutation objects.
    src = src[:pos] + '\n    generationLoop().drain();\n#include "wf_record.inc"\n    treeWindow().flush(true);\n' + src[pos:]
    if not args.profile:
        src = src[:pos] + """
    if (spatial::trySimplify(*this)) {
        auto &mutations = treeseq_[0].tables_.mutations;
        auto &pool = wfPool();
        bool check = std::getenv("SLIM_GPU_CHECK_TREES")!=nullptr;
#include "wf_sweep.inc"
        simplify_elapsed_ = 0;
        reportSimplify(true);
        return;
    }
    """ + src[pos:]
        src = 'class Species;\nnamespace spatial { bool trySimplify(Species &); }\n' + src
        start = src.index("void Species::WriteTreeSequence(")
        src = src[:start] + 'namespace spatial { bool exportTree(Species &,tsk_table_collection_t &); }\n' + src[start:]
        pos = src.index("{", src.index("void Species::WriteTreeSequence("))+1
        src = src[:pos] + '\n    TreeClock outputClock("tree_output");\n' + src[pos:]
        pos = src.index("ret = tsk_table_collection_build_index(&output_tables, 0);", pos)
        src = src[:pos] + """const bool deviceOutput = p_simplify && spatial::exportTree(*this,output_tables);
        if (!deviceOutput) """ + src[pos:]
        # The resident export has already written the individual table
        # in live order, including node and parent references.
        pos = src.index("INDIVIDUALS_HASH local_individuals_lookup;", pos)
        pos = src.rindex("{", 0, pos)
        end = src.index("AddParentsColumnForOutput(&output_tables", pos)
        end = src.index("}", end)+1
        src = src[:pos] + "if (!deviceOutput) {\n        " + src[pos:end] + "\n        }" + src[end:]
    pos = src.index("population_.UniqueMutationRuns();", src.index("void Species::MaintainMutationRegistry("))
    src = src[:pos] + "if (!generationLoop().active) " + src[pos:]
    pos = src.index("RecalculateOptimizationFlags(/* p_sweep_registry */ true);",src.index("void Species::PrepareForCycle("))
    src = src[:pos] + "if (!wfPool().active()) { generationLoop().drain();\n        " + src[pos:]
    pos = src.index(";",src.index("RecalculateOptimizationFlags(/* p_sweep_registry */ true);",pos))+1
    src = src[:pos] + " }" + src[pos:]
    # Include deferred rows in the adaptive simplification schedule.
    pos = src.index("uint64_t old_table_size = 0;", src.index("void Species::CheckAutoSimplification("))
    src = src[:pos] + """generationLoop().drain();
            // Each deferred event accounts for one site and one mutation.
            uint64_t old_table_size = treeWindow().rows.size()*wfHaplosomes() + treeWindow().edgeCount
                + 2*wfPool().pending.size();""" + src[src.index(";",pos)+1:]
    for phase in ("old", "new"):
        for table in ("nodes", "edges"):
            term = f"{phase}_table_size += (uint64_t)tsinfo.tables_.{table}.num_rows;"
            src = src.replace(term, f"{phase}_table_size += wfRecords().active() ? wfRecords().{table} : (uint64_t)tsinfo.tables_.{table}.num_rows;")
    # Pending mutation rows use virtual node IDs until the next flush.
    pos = src.index("if (time < tsinfo0.tables_.nodes.time[haplosomeTSKID])", src.index("void Species::RecordNewDerivedState("))
    src = src[:pos] + """
    auto &window = treeWindow();
    double nodeTime = window.rows.empty() ? tsinfo0.tables_.nodes.time[haplosomeTSKID]
        : window.rows.at((haplosomeTSKID-window.first)/wfHaplosomes()).time;
    if (time < nodeTime)""" + src[src.index(")",pos)+1:]
    pos = src.index("metadata1->haplosome_id_ =", src.index("void Species::SetCurrentNewIndividual("))
    src = src[:pos] + '#include "tree_nodes.inc"\n    ' + src[pos:]
    pos = src.index("edge_plus_time *temp_edge_data", src.index("slim_sort_edges(tsk_table_sorter_t"))
    src = src[:pos] + """
    auto &nodes = sorter->tables->nodes;
    if (std::getenv("SLIM_GPU_TREES") && num_rows >= 4096 &&
        num_rows <= (1u << 24) && nodes.num_rows <= (1u << 24)) {
        auto &e = sorter->tables->edges;
        TreeClock sortClock("sort");
        sortTreeEdges(int(num_rows), int(nodes.num_rows), e.parent, e.child, e.left, e.right, nodes.time);
        return 0;
    }
    """ + src[pos:]
    # Defer site ordering until CUDA has mapped mutations to descendants.
    start = src.index("void Species::_SimplifyTreeSequence(")
    pos = src.index("// sort the table collection", start)
    src = src[:pos] + '#include "wf_sites.inc"\n    ' + src[pos:]
    pos = src.index("ret = tsk_table_sorter_run(&sorter, NULL);", start)
    src = src[:pos] + """
            if (residentEdges) sorter.sort_edges = nullptr;
            tsk_bookmark_t skip{};
            skip.sites = tsinfo.tables_.sites.num_rows;
            skip.mutations = tsinfo.tables_.mutations.num_rows;
            ret = tsk_table_sorter_run(&sorter, deferSites ? &skip : nullptr);""" + src[src.index(";",pos)+1:]
    pos = src.index("{", src.index("// remove redundant sites we added", start))
    src = src[:pos] + "if (!deferSites) " + src[pos:]
    pos = src.index("// remove redundant sites we added", src.index("void Species::_SimplifyTreeSequence("))
    src = src[:pos] + '#include "tree_prune.inc"\n    ' + src[pos:]
    pos = src.index("int ret = tsk_table_collection_simplify(", src.index("void Species::_SimplifyTreeSequence("))
    src = src[:pos] + '#include "tree_simplify.inc"\n' + src[src.index(";", pos)+1:]
    pos = src.index("{", src.index("void Species::CrosscheckTreeSeqIntegrity("))+1
    src = src[:pos] + "\n    generationLoop().flush(); treeWindow().flush(); inheritance().invalidate();\n" + src[pos:]
    (out / "species.cpp").write_text(src)
    replace_object("species")
    src = (root / "core/population.cpp").read_text()
    pos = src.index("Population::Population(Species &")
    src = src[:pos] + '#include "resident_pool.h"\n' + src[pos:]
    # Capture instructions only in the simple hermaphrodite loop. SLiM
    # still consumes all random draws in stock order.
    draw = src.index("slim_popsize_t parent1 = source_subpop.DrawParentUsingFitness(parallel_rng_state);")
    pos = src.rindex("#pragma omp parallel", 0, draw)
    end = src.index("EIDOS_BENCHMARK_END", draw)
    src = src[:pos] + """
        auto &plan = inheritance();
        plan.recorded = plan.patches = 0;
        plan.active = mapEnabled() && plan.tick == community_.Tick()-1 &&
            &source_subpop == &p_subpop && base_child_count == 0 &&
            migrants_to_generate == wfN() && source_subpop.parent_subpop_size_ == wfN() &&
            subpops_.size() == 1;
#include "parents.inc"
""" + "{ generationLoop().flush(); treeWindow().flush(); flatGeneration().flush();\n" + src[pos:end] + "} plan.active = false;\n" + src[end:]
    start = src.index("void Population::HaplosomeCrossed(")
    # The host still crosses haplosomes before the first resident tick and
    # during fallbacks. For runs shorter than ten bases the stock sentinel
    # can skip past the first nonexistent run and copy mutruns_[count].
    # Put it exactly one past the last run in the generated WF build.
    sentinel = "all_breakpoints.emplace_back(p_chromosome.last_position_mutrun_ + 10);"
    pos = src.index(sentinel, start)
    src = src[:pos] + sentinel.replace("+ 10", "+ 1") + src[pos + len(sentinel):]
    # The event path supplies an already oriented pair and the joint counts.
    pos = src.index("if (Eidos_RandomBool(", start)
    src = src[:pos] + "if (!parentState().supplied && " + src[pos+4:]
    pos = src.index("p_chromosome.DrawMutationAndBreakpointCounts(parent_sex,", start)
    src = src[:pos] + """
        if (parentState().supplied) {
            num_mutations = parentState().mutations;
            num_breakpoints = parentState().breaks;
        } else """ + src[pos:]
    pos = src.index("slim_position_t *breakpoints_ptr = nullptr;", start)
    src = src[:pos] + """
        if (inheritance().active) {
            int source = -1;
            if (!num_mutations && !num_breakpoints)
                source = parent_individual->index_*2 + (parent_individual->haplosomes_[1] == parent_haplosome_1);
            inheritance().record(source);
        }
        """ + src[pos:]
    pos = src.index("{", src.index("void Population::UniqueMutationRuns(void)"))+1
    src = src[:pos] + "\n    generationLoop().flush(); inheritance().invalidate();\n" + src[pos:]
    # Retire complete groups with SLiM's original swap/pop ordering and
    # retained-mutation bookkeeping. Fixed IDs are purged by device GC.
    start = src.index("void Population::RemoveAllFixedMutations(")
    pos = src.index("for (int registry_index",start)
    src = src[:pos] + "WFRemoved removed{generationLoop().removed};\n        " + src[pos:]
    pos = src.index("MutationIndex mutation_index = registry[registry_index];",start)
    src = src[:pos] + """
            if (removed.mask) {
                registry_index = removed.next(registry_size);
                if (registry_index>=registry_size) break;
            }
            """ + src[pos:]
    pos = src.index("*(refcount_block_ptr + mutation_index);",start)
    src = src[:pos] + "generationLoop().retiring ? generationLoop().reference(mutation_index) : " + src[pos:]
    pos = src.index("// We remove fixed mutations from each MutationRun just once",start)
    end = src.index("slim_tick_t tick = community_.Tick();",pos)
    src = src[:pos] + "if (!generationLoop().retiring) {\n    inheritance().invalidate();\n" + src[pos:end] + """
        }
        slim_tick_t tick = generationLoop().retiring ? generationLoop().tick : community_.Tick();
        """ + src[src.index(";",end)+1:]
    pos = src.index("{",src.index("void Population::MaintainMutationRegistry("))+1
    src = src[:pos] + """
    if (generationLoop().active) {
        auto *chr = species_.Chromosomes()[0];
        chr->total_haplosome_count_ = chr->tallied_haplosome_count_ = wfHaplosomes();
        InvalidateMutationReferencesCache();
        if (generationLoop().pending==wfDepth) generationLoop().drain();
        return;
    }
    """ + src[pos:]
    pos = src.index("{",src.index("void Population::RecalculateFitness("))+1
    src = src[:pos] + """
    if (generationLoop().active) {
        species_.all_trait_values_NAN_ = false;
        generationLoop().fitnessReady = true;
        ++generationLoop().tables;
        return;
    }
    """ + src[pos:]
    if args.gametes:
        start = src.index("void Population::HaplosomeCrossed(")
        pos = src.index("slim_position_t *breakpoints_ptr = nullptr;", start)
        src = src[:pos] + """
        // The single-autosome WF replay calls this specialization twice per child.
        static unsigned long long kinds[4] = {};
        ++kinds[(num_mutations > 0) + 2*(num_breakpoints > 0)];
        if (subpops_.size() == 1 &&
            kinds[0]+kinds[1]+kinds[2]+kinds[3] == 2ULL*subpops_.begin()->second->child_subpop_size_) {
            std::cerr << "GAMETES " << community_.Tick();
            for (auto &n : kinds) { std::cerr << " " << n; n = 0; }
            std::cerr << std::endl;
        }
        """ + src[pos:]
    # Count references from the contiguous result before freeing dead runs.
    start = src.index("void Population::TallyMutationRunReferencesForPopulationForChromosome(")
    pos = src.index("slim_refcount_t tallied_haplosome_count = 0;", start)
    src = src[:pos] + """
        if (auto *runs = flatGeneration().runs) {
            auto &pool = p_chromosome->ChromosomeMutationRunContextForThread(0).in_use_pool_;
#include "run_counts.inc"
            p_chromosome->tallied_haplosome_count_ = wfHaplosomes();
            return;
        }
        """ + src[pos:]
    start = src.index("void Population::_TallyMutationReferences_FAST_FromMutationRunUsage(")
    pos = src.index("// each thread does its own tallying", start)
    src = '#include "batch.h"\n#include <chrono>\n#include <cstring>\n#include <unordered_map>\n' + src[:pos] + '#include "tally.inc"\n' + src[pos:]
    (out / "population.cpp").write_text(src)
    replace_object("population")
replace_object("individual")
if not args.profile and "-DSLIM_GPU_RUN_CACHE" in flags:
    src = (root / "core/main.cpp").read_text()
    pos = src.index("int main(")
    src = src[:pos] + '#include "spatial_replicates.h"\n' + src[pos:]
    pos = src.index("SLiM_WarmUp();", src.index("SLiM_ConfigureContext();", src.index("std::clock_t begin_cpu")))
    pos += len("SLiM_WarmUp();")
    src = src[:pos] + """
    if (auto *jobs = std::getenv("SLIM_GPU_REPLICATES")) {
        if (input_file || override_seed_ptr || keep_time || keep_mem || tree_seq_checks || tree_seq_force ||
            show_progress || check_script) {
            std::cerr << "Spatial replicates require a model on stdin and get their seeds from the job list.\\n";
            return EXIT_FAILURE;
        }
        return spatial::replicateBatch(jobs,argc,argv,defined_constants);
    }
    """ + src[pos:]
    (out / "main.cpp").write_text(src)
    replace_object("main")
link[link.index("-o")+1] = out / "slim_gpu"
subprocess.run([args.nvcc, *(arg for arg in link[1:] if not str(arg).startswith('-') or arg=='-o'),
                out / "libbatch.a", "-lpthread", "-ldl"], check=True, cwd=build)
