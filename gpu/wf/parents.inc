// Inside the serial, simple hermaphrodite reproduction loop. The exact
// specialization excludes spatial models, callbacks and variable offsets.
auto &plan = inheritance();
plan.recorded = plan.patches = 0;
plan.active = mapEnabled() && plan.tick == community_.Tick()-1 &&
    &source_subpop == &p_subpop && base_child_count == 0 &&
    migrants_to_generate == wfN() && source_subpop.parent_subpop_size_ == wfN() &&
    subpops_.size() == 1;
auto &state = parentState();
const auto *table = static_cast<const gsl_ran_discrete_t *>(state.table);
bool fixed0 = MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<0,false,false,false>;
bool fixed1 = MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<1,false,false,false>;
bool recordTrees = std::getenv("SLIM_GPU_TREES") && tokensEnabled() &&
    MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<1,true,true,false>;
fixed1 |= recordTrees;
TreeClock parentClock("parents");
const bool gpuHandled = plan.active && parentsEnabled() && !prevent_incidental_selfing &&
    (fixed0 || fixed1) && table && table->K == size_t(wfN()) &&
    !species_.IsNucleotideBased() && !species_.Chromosomes()[0]->using_DSB_model_ &&
    !species_.Chromosomes()[0]->all_recombination_rates_05_;
if (gpuHandled) {
    plan.active = false;  // the rare event path must not record a second instruction
    auto &chr = *species_.Chromosomes()[0];
#ifdef SLIM_GPU_TIMING
    auto &timing = fitnessTimers();
    ++timing.batches;
    using Clock = FitnessScope::Clock;
    auto begin = Clock::now();
#endif
#include "gpu/wf/gametes.inc"
    bool useLoop = false;
#if !DEBUG && !defined(SLIM_GPU_TIMING)
    if (loopRequested() && generationLoop().allowed && residentEdits && tokensEnabled() &&
        fixed1 && !view.runs && !view.pending && !std::getenv("SLIM_GPU_VERIFY") &&
        p_subpop.cached_parental_fitness_ && p_subpop.cached_fitness_size_==wfN() &&
        !species_.PedigreesEnabledByUser() && !species_.SexEnabled() &&
        (!recordTrees || (std::getenv("SLIM_GPU_WINDOW") && std::getenv("SLIM_GPU_SIMPLIFY"))) &&
        chr.UsingSingleRecombinationMap() && chr.UsingSingleMutationMap() &&
        !p_subpop.individual_cached_fitness_OVERRIDE_ && p_subpop.subpop_fitness_scaling_==1. &&
        !Individual::s_any_individual_fitness_scaling_set_ && species_.Traits().size()==1 &&
        plan.generation==tallyArena().generation) {
        auto *trait = species_.Traits()[0];
        useLoop = species_.HasImplicitTrait() && !trait->SubstitutionAccumulationEnabled() &&
            trait->Type()==TraitType::kMultiplicative && trait->HasDirectFitnessEffect() &&
            trait->CompositeOffset_H()==1. && !trait->HasLogisticPostTransform() &&
            !trait->is_pure_neutral_now_ && !trait->is_pure_independent_dominance_now_ &&
            species_.current_trait_calculation_regime_DIPLOID_==TraitCalculationRegime::kAllNonNeutralNoIndDomCaches;
        for (auto *type : species_.MutationTypes())
            if (!type->convert_to_substitution_ || type->LoggingOn() ||
                !std::isfinite(type->DefaultDominanceForTrait(0))) useLoop = false;
    }
#endif
    if (useLoop) {
#include "gpu/wf/wf_step.inc"
    } else {
    if (generationLoop().active) {
        generationLoop().flush();
        table = static_cast<const gsl_ran_discrete_t *>(state.table);
    }
#include "gpu/trees/tree_edits.inc"
    static const bool directRequested = std::getenv("SLIM_GPU_DIRECT") && !std::getenv("SLIM_GPU_VERIFY");
    bool unitChildren = residentEdits && fixed1 && directRequested;
    // In a deferred generation the flat buffer owns the current run pointers.
    // Keep patches separate until resolveParents has consumed the old buffer.
#if DEBUG
    const bool directEdits = false;
#else
    const bool directEdits = unitChildren && (!recordTrees || batchStates);
#endif
    static std::vector<uintptr_t> patchRuns;
    if (directEdits) patchRuns.resize(wfHaplosomes());
#ifndef SLIM_GPU_TIMING
    // Bound all possible crossover outputs before consuming any draws.
    // Longer runs or an arena near rollover use the host range lookup.
    static const bool hostInputs = std::getenv("SLIM_GPU_HOST_INPUTS") != nullptr;
    deviceInputs = directEdits && !hostInputs && plan.generation == tallyArena().generation &&
        (2LL*plan.longest+1)*EditBatch::capacity <= arenaCapacity()-tallyArena().offset;
#endif
    if (unitChildren) view.previousCount = chr.MutationRegistryRun().size();
    ParentDraws *draws = parentDraws(wfN());
    if (!state.packed) {
        std::memcpy(draws->threshold, table->F, wfN()*sizeof(double));
        for (int i=0; i<wfN(); ++i) draws->alias[i] = HaploIndex(table->A[i]);
    }
#include "gpu/wf/parent_rng.inc"
    auto lookup = [&](int j) {
        double u = replay ? replayUniform(j) : draws->uniform[j];
        size_t c = size_t(u*table->K);
        return u < table->F[c] ? c : table->A[c];
    };
#ifdef SLIM_GPU_TIMING
    auto packed = Clock::now();
#endif
    auto event = [&](int j, int strand) __attribute__((noinline)) {
#ifdef SLIM_GPU_TIMING
        int kind = (state.mutations != 0) + 2*(state.breaks != 0) - 1;
        ++timing.count[kind];
        FitnessScope eventTimer(timing.event[kind]);
#endif
        draws->flags[j] |= 2;
        plan.changed[plan.patches++] = j;

        auto *child = directEdits ? nullptr : p_subpop.child_individuals_[j/2];
        if (bufferedTrees && !batchStates) child->SetTskitNodeIdBase(window.base()+2*(j/2));
        auto *dest = child ? child->haplosomes_[j%2] : nullptr;
        auto queued = [&](const MutationRun *left, const MutationRun *right) {
            if (!queueEdit(j, dest, left, right)) return false;
            if (directEdits) patchRuns[plan.patches-1] = reinterpret_cast<uintptr_t>(pending[editCount-1].result);
            if (recordTrees) recordEdit(dest, j);
            return true;
        };
        if (deviceInputs && queued(nullptr,nullptr)) return;
        int index = int(lookup(j));
        // Read the two GPU tokens directly. Only a fallback needs
        // the scattered haplosome pointers on the parent objects.
        if (!deviceInputs && view.runs) {
            auto *left = reinterpret_cast<const MutationRun *>(view.runs[2*index+strand]);
            auto *right = reinterpret_cast<const MutationRun *>(view.runs[2*index+1-strand]);
            if (queued(left, right)) return;
        }
        auto *parent = source_subpop.parent_individuals_[index];
        if (bufferedTrees) parent->SetTskitNodeIdBase(window.parent(index));
        if (view.runs) {
            for (int h=0; h<2; ++h)
                parent->haplosomes_[h]->mutruns_[0] = reinterpret_cast<const MutationRun *>(view.runs[2*index+h]);
        } else if (!deviceInputs && queued(parent->haplosomes_[strand]->mutruns_[0],
                          parent->haplosomes_[1-strand]->mutruns_[0])) return;
        if (directEdits) {
            child = p_subpop.child_individuals_[j/2];
            dest = child->haplosomes_[j%2];
        }
        // Stock code consumes all remaining draws before the next
        // gamete, including breakpoint positions and mutation effects.
        if (residentEdits) {
            uintptr_t inputs[] = {reinterpret_cast<uintptr_t>(parent->haplosomes_[0]->mutruns_[0]),
                                  reinterpret_cast<uintptr_t>(parent->haplosomes_[1]->mutruns_[0])};
            restoreGametes<MutationRun>(inputs, 2);
        }
        // Only CPU fallback edges need the selected source before a flush.
        if (bufferedTrees) plan.sources[j] = 2*index+strand;
        if (batchStates) child->SetTskitNodeIdBase(window.base()+2*(j/2));
        state.supplied = true;
        if (recordTrees)
            HaplosomeCrossed<true,false>(chr, *dest, parent->haplosomes_[strand],
                parent->haplosomes_[1-strand], nullptr, nullptr);
        else HaplosomeCrossed<false,false>(chr, *dest,
            parent->haplosomes_[strand], parent->haplosomes_[1-strand], nullptr, nullptr);
        state.supplied = false;
        if (directEdits) patchRuns[plan.patches-1] = reinterpret_cast<uintptr_t>(dest->mutruns_[0]);
    };
    auto gametes = [&](int i) {
        for (int side=0; side<2; ++side) {
            int j = 2*i+side, mutations, breaks;
            int strand = Eidos_RandomBool(rng_state);
            draws->flags[j] = strand;
            chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite, &mutations, &breaks);
            if (mutations || breaks) {
                state.mutations = mutations;
                state.breaks = breaks;
                event(j, strand);
            }
        }
    };
    {
        TreeClock clock("draws");
        if (replay) {
#include "gpu/wf/parent_pairs.inc"
        } else {
            // Both parent uniforms precede either gamete. Rare events consume
            // their additional draws before advancing to the next gamete.
            for (int i=0; i<wfN(); ++i) {
                draws->uniform[2*i] = Eidos_rng_uniform_doubleCO(rng_state->pcg64_rng_);
                draws->uniform[2*i+1] = Eidos_rng_uniform_doubleCO(rng_state->pcg64_rng_);
                if (!unitChildren) {
                    auto *child = p_subpop.child_individuals_[i];
                    child->migrant_ = false;
                    if (fixed0) child->_InitializePerTraitInformation<0>();
                    else child->_InitializePerTraitInformation<1>();
                }
                gametes(i);
            }
        }
    }
    if (replay && checkPairs) {
        std::vector<double> values(wfHaplosomes());
        checkParentDraws(values.data());
        for (int j=0; j<2*wfN(); ++j)
            if (values[j] != replayUniform(j)) std::abort();
        std::cerr << "CHECK_PAIRS " << wfN() << std::endl;
    }
#ifdef SLIM_GPU_TIMING
    auto drawn = Clock::now();
#endif
    const bool audit = std::getenv("SLIM_GPU_VERIFY") != nullptr;
#include "gpu/wf/finish_gametes.inc"
#include "gpu/wf/mutation_states.inc"
#ifdef SLIM_GPU_TIMING
    auto assembled = Clock::now();
    if (editCount)
        std::cerr << "EDIT_TIME " << community_.Tick() << " " << editCount << " "
                  << std::chrono::duration<double>(assembled-drawn).count() << std::endl;
#endif
    // The pinned result buffer is reused below. All reads of the old
    // generation must have finished before resolveParents overwrites it.
    if (audit) view.flush();
    view.runs = nullptr;
    view.unitChildren = unitChildren;
    view.direct = false;
    view.fitness = nullptr;
    plan.deviceSources = tokensEnabled();
    auto *sources = (!plan.deviceSources || audit || (recordTrees && !bufferedTrees)) ? plan.sources.data() : nullptr;
    uintptr_t *runs = resolveParents(sources, plan.deviceSources ? (plan.tick & 1) : -1);
#ifdef SLIM_GPU_TIMING
    auto resolved = Clock::now();
#endif
#include "gpu/trees/tree_edges.inc"
    if (defer) {
        for (int k=0; k<plan.patches; ++k) {
            int j = plan.changed[k];
            runs[j] = directEdits ? patchRuns[k] : reinterpret_cast<uintptr_t>(p_subpop.child_individuals_[j/2]->haplosomes_[j%2]->mutruns_[0]);
        }
        view.runs = runs;
        view.individuals = p_subpop.child_individuals_.data();
        view.restore = [](void *buffer, const uintptr_t *ids) {
            if (residentRequested) restoreGametes<MutationRun>(ids, wfHaplosomes());
            auto **inds = static_cast<Individual **>(buffer);
            auto &current = flatGeneration();
            if (current.unitChildren) {
                for (int i=0; i<wfN(); ++i) {
                    auto *ind = inds[i];
                    ind->migrant_ = false;
                    ind->_InitializePerTraitInformation<1>();
                    if (current.fitness) {
                        double w = current.fitness[i];
                        ind->trait_info_[0].phenotype_ = w;
                        ind->cached_fitness_UNSAFE_ = w > 0 ? w : 0;
                    }
                }
            }
            for (int j=0; j<wfHaplosomes(); ++j)
                inds[j/2]->haplosomes_[j%2]->mutruns_[0] = reinterpret_cast<const MutationRun *>(ids[j]);
        };
    }
    if (!defer || audit) for (int j=0; j<wfHaplosomes(); ++j) {
        int source = sources ? sources[j] : 0;
        if (audit && source != int(2*lookup(j)+(draws->flags[j]&1))) std::abort();
        if (draws->flags[j]&2) continue;
        auto *child = p_subpop.child_individuals_[j/2]->haplosomes_[j%2];
        if (runs) {
            auto *run = reinterpret_cast<const MutationRun *>(runs[j]);
            if (audit && run != source_subpop.parent_individuals_[source/2]->haplosomes_[source%2]->mutruns_[0])
                std::abort();
            if (!defer) child->mutruns_[0] = run;
        } else {
            auto *parent = source_subpop.parent_individuals_[source/2];
            child->copy_from_haplosome(*parent->haplosomes_[source%2]);
        }
    }
#ifdef SLIM_GPU_TIMING
    timing.install += std::chrono::duration<double>(Clock::now()-resolved).count();
    timing.parentPack += std::chrono::duration<double>(packed-begin).count();
    timing.drawLoop += std::chrono::duration<double>(drawn-packed).count();
    timing.parentTrip += std::chrono::duration<double>(resolved-assembled).count();
#endif
    plan.recorded = wfHaplosomes();
    static uint64_t parentBatches = 0, deferredBatches = 0, constructed = 0, eventCount = 0;
    deferredBatches += defer;
    constructed += editCount;
    static uint64_t deviceEdits = 0;
    if (deviceInputs) deviceEdits += editCount;
    eventCount += plan.patches;
    if ((parentBatches+1)%100 == 0 && (flatEnabled() || editsEnabled()))
        std::cerr << "GAMETE_BATCH " << parentBatches+1 << " " << deferredBatches << " "
                  << constructed << " " << eventCount << std::endl;
    if (residentRequested && (parentBatches+1)%100 == 0) {
        if (std::getenv("SLIM_GPU_TREE_TIMING"))
            std::cerr << "DEVICE_INPUTS " << deviceEdits << " " << constructed << std::endl;
        auto &traffic = editTraffic();
        std::cerr << "RESIDENT_EDITS " << parentBatches+1 << " " << traffic.edits << " "
                  << traffic.reserved << " " << traffic.restored << std::endl;
    }
    ++generationLoop().parents;
    if (++parentBatches % 100 == 0)
        std::cerr << (runs ? "TOKENS " : "PARENTS ") << parentBatches << " " << community_.Tick() << std::endl;
    }
} else {
    // Keep plan.active set on the fallback path. HaplosomeCrossed()
    // can still record the source of each unedited haplosome.
    generationLoop().flush();
    treeWindow().flush();
    flatGeneration().flush();
}
