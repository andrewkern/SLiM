// Only the fixed unit offset and unscaled single trait make the CUDA
// phenotype vector identical to the next parent distribution.
auto &view = flatGeneration();
if (view.unitChildren) {
    auto *trait = species_.Traits()[0];
    view.direct = trait_indices_count == 1 && trait->Type() == TraitType::kMultiplicative &&
        trait->CompositeOffset_H() == 1.0 && !trait->HasLogisticPostTransform() &&
        !trait->is_pure_independent_dominance_now_ &&
        species_.current_trait_calculation_regime_DIPLOID_ == TraitCalculationRegime::kAllNonNeutralNoIndDomCaches &&
        !sex_enabled_ && !Individual::s_any_individual_fitness_scaling_set_ &&
        constant_fitness_effects == 1.0 && p_subpop_mutationEffect_callbacks.empty() &&
        p_subpop_fitnessEffect_callbacks.empty() && view.individuals == parent_individuals_.data() &&
        community_.CycleStage() == SLiMCycleStage::kWFStage6CalculateFitness;
    if (view.direct) p_force_trait_recalculation = true;
    else view.flush();
}
