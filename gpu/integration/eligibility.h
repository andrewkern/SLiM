// Shared predicates for entering a resident generation. Each caller
// still validates its cohort, callback schedule and recording policy.
#pragma once
#include "trait.h"

namespace slim_gpu {
inline bool supportedCallbacks(Community &community,bool reproduction=false) {
    using Type=SLiMEidosBlockType;
    for (auto *block:community.AllScriptBlocks()) {
        auto type=block->type_;
        if (type>Type::SLiMEidosInitializeCallback && type!=Type::SLiMEidosUserDefinedFunction &&
            !(reproduction && type==Type::SLiMEidosReproductionCallback)) return false;
    }
    return true;
}

inline bool singleMaps(const Chromosome &chr) {
    return chr.UsingSingleRecombinationMap() && chr.UsingSingleMutationMap() &&
           !chr.using_DSB_model_ && !chr.all_recombination_rates_05_ && chr.last_position_<INT32_MAX;
}

inline bool stackableEffects(Species &species) {
    for (auto *type:species.MutationTypes()) {
        if (type->stack_policy_!=MutationStackPolicy::kStack) return false;
        for (const auto &dist:type->effect_size_distributions_)
            if (dist.DES_type_==DESType::kScript) return false;
    }
    return true;
}

inline bool multiplicativeFitness(Trait &trait,bool sexual) {
    return trait.Type()==TraitType::kMultiplicative && trait.HasDirectFitnessEffect() &&
        !trait.SubstitutionAccumulationEnabled() && !trait.HasLogisticPostTransform() &&
        (sexual ? trait.CompositeOffset_F()==1. && trait.CompositeOffset_M()==1. :
                  trait.CompositeOffset_H()==1.);
}

// These callers exclude mutationEffect() and fitnessEffect() callbacks.
// The per-tick flags are undefined before PrepareForTraitCalculations().
// Even with uniform founders and a zero mutation rate, a non-neutral
// distribution can switch the following generation to weighted sampling.
inline bool neutralFitness(Species &species) {
    if (!species.Traits()[0]->trait_all_neutral_mutations_) return false;
    for (auto *type:species.MutationTypes())
        if (!type->all_neutral_DES_ || !type->muttype_all_neutral_mutations_) return false;
    return true;
}

inline bool preparedFitness(Species &species) {
    auto *trait=species.Traits()[0];
    return species.current_trait_calculation_regime_DIPLOID_==TraitCalculationRegime::kAllNonNeutralNoIndDomCaches &&
        !trait->is_pure_neutral_now_ && !trait->is_pure_independent_dominance_now_;
}
}
