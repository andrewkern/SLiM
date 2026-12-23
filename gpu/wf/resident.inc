// The simple WF branch visits daughters, then sons, in child order.
// With multiple demes, the first destination submits the entire cohort.
// The remaining calls still run SLiM's normal per-deme validation.
auto canDeferGametes = [&](Subpopulation &source,Chromosome &chromosome,bool migration=false) {
    if (chromosome.last_position_>=INT32_MAX || source.selfing_fraction_ ||
        source.female_clone_fraction_ || source.male_clone_fraction_ ||
        (!migration && !source.migrant_fractions_.empty()) || source.CouldContainNullHaplosomes()) return false;
    for (auto *block : community_.AllScriptBlocks())
        if (block->type_ > SLiMEidosBlockType::SLiMEidosInitializeCallback &&
            block->type_ != SLiMEidosBlockType::SLiMEidosUserDefinedFunction)
            return false;
    for (auto *type : species_.MutationTypes()) {
        if (type->stack_policy_ != MutationStackPolicy::kStack) return false;
        for (const auto &dist : type->effect_size_distributions_)
            if (dist.DES_type_ == DESType::kScript) return false;
    }
    return true;
};
#if !DEBUG && !defined(SLIM_GPU_TIMING)
auto tryResidentWF = [&]() {
    auto &plan = inheritance();
    auto &view = flatGeneration();
    auto &state = generationLoop();
    // A split or join of SLiM's mutation runs leaves the chromosome
    // ordered. Import those ranges as one device list per haplosome.
    const bool structured = state.structured || subpops_.size()>1 ||
        (sex_enabled && species_.Chromosomes().size()==1 && species_.Chromosomes()[0]->mutrun_count_>1);
    if (structured && &p_subpop!=subpops_.begin()->second)
        return state.structured && plan.tick==community_.Tick();
    if (!loopRequested() || !generationLoop().allowed || !flatEnabled() || !editsEnabled() ||
        !slim_gpu::runtime.use("SLIM_GPU_RESIDENT_EDITS") || std::getenv("SLIM_GPU_VERIFY") ||
        community_.AllSpecies().size()!=1 ||
        (structured && (std::getenv("SLIM_GPU_NO_DEMES") || !removed_subpops_.empty())) ||
        (!sex_enabled && prevent_incidental_selfing) ||
        (!structured && p_subpop.parent_subpop_size_!=total_children) || view.runs || view.pending ||
        species_.IsNucleotideBased() || species_.PedigreesEnabledByUser() ||
        p_subpop.subpop_fitness_scaling_!=1. || Individual::s_any_individual_fitness_scaling_set_ ||
        species_.Traits().size()!=1 || !species_.HasImplicitTrait()) return false;
    const bool recordTrees = recording_tree_sequence && slim_gpu::runtime.use("SLIM_GPU_TREES") &&
        slim_gpu::runtime.use("SLIM_GPU_WINDOW") && slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY") &&
        MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<1,true,true,false>;
    if (!recordTrees &&
        MungeIndividualCrossed_TEMPLATED != &Subpopulation::MungeIndividualCrossed_1CH_A<1,false,false,false>)
        return false;
    int females = sex_enabled ? p_subpop.parent_first_male_index_ : 0;
    if (!structured && sex_enabled && (females!=total_female_children || !females || females>=total_children)) return false;
    auto &chr = *species_.Chromosomes()[0];
    if ((!structured && chr.mutrun_count_!=1) || !chr.UsingSingleRecombinationMap() || !chr.UsingSingleMutationMap() ||
        chr.using_DSB_model_ || chr.all_recombination_rates_05_ ||
        !canDeferGametes(p_subpop,chr,structured)) return false;
    auto *trait = species_.Traits()[0];
    if (trait->SubstitutionAccumulationEnabled() || trait->Type()!=TraitType::kMultiplicative ||
        !trait->HasDirectFitnessEffect() || trait->HasLogisticPostTransform() ||
        (sex_enabled ? (trait->CompositeOffset_F()!=1. || trait->CompositeOffset_M()!=1.) :
                       trait->CompositeOffset_H()!=1.)) return false;
    const bool uniform = p_subpop.individual_cached_fitness_OVERRIDE_;
    for (auto *type : species_.MutationTypes()) {
        if (!type->convert_to_substitution_ || type->LoggingOn() ||
            !std::isfinite(type->DefaultDominanceForTrait(0))) return false;
        if (uniform && (!type->all_neutral_DES_ || !type->muttype_all_neutral_mutations_)) return false;
    }
    auto &layout = slim_gpu::geneticDemes();
    if (structured) {
        if (state.active && (!state.structured || state.uniform!=uniform)) return false;
        if (uniform ? !trait->is_pure_neutral_now_ :
            (trait->is_pure_neutral_now_ || trait->is_pure_independent_dominance_now_ ||
             species_.current_trait_calculation_regime_DIPLOID_!=TraitCalculationRegime::kAllNonNeutralNoIndDomCaches))
            return false;
        if (!layout.prepare(*this,sex_enabled,uniform,state.active)) return false;
        females=layout.females;
    } else if (uniform) {
        if (!sex_enabled || !trait->is_pure_neutral_now_ ||
            p_subpop.individual_cached_fitness_OVERRIDE_value_!=1. ||
            total_children>INT32_MAX/(4*windowGenerations)) return false;
        if (!generationLoop().active && wfN()!=total_children) {
            treeWindow().flush();
            plan.invalidate();
            plan.size = 2*total_children;
            plan.sources.resize(plan.size);
            plan.changed.resize(plan.size);
        }
    } else if (plan.tick!=community_.Tick()-1 || plan.generation!=tallyArena().generation ||
        wfN()!=total_children || !p_subpop.cached_parental_fitness_ ||
        p_subpop.cached_fitness_size_!=wfN() ||
        trait->is_pure_neutral_now_ || trait->is_pure_independent_dominance_now_ ||
        species_.current_trait_calculation_regime_DIPLOID_!=TraitCalculationRegime::kAllNonNeutralNoIndDomCaches)
        return false;
    if (!sex_enabled && !structured) {
        const auto *table = static_cast<const gsl_ran_discrete_t *>(parentState().table);
        if (!table || table->K!=size_t(wfN())) return false;
    }
    TreeClock parentClock("parents");
    const bool residentEdits = true;
    auto &source_subpop = p_subpop;
    static std::vector<slim_position_t> cuts;
    static std::vector<std::pair<slim_position_t, GenomicElement *>> positions;
    plan.recorded = plan.patches = 0;
    plan.active = false;
#include "gpu/wf/wf_step.inc"
    return true;
};
if (tryResidentWF()) number_of_sexes = 0;
else if (generationLoop().active) slim_gpu::restoreWF();
#endif
