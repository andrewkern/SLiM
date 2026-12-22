#pragma once
#include "gpu/spatial/spatial_plan.h"
#include "gpu/spatial/spatial_loop.h"

namespace spatial {
// One active deme. A tick is accepted only if every intervening script
// and callback can be executed exactly by the spatial operations below.
// Unrecognized events re-enter SLiM with a fully materialized population.
struct Schedule {
    Subpopulation *deme = nullptr;
    Mating mating;
    const GPUNeighbors *neighbors = nullptr;
    Node label = nullptr;
    double area, capacity;

    bool events(Community &community, Node first, Node early) {
        static const Pattern evaluate("bindInteraction.evaluate(bindDeme);");
        static const Pattern density(R"(
            if (bindDeme.individualCount == 0) stop(bindMessage);
            catn(bindLabel + community.tick + " " + bindDeme.individualCount);
            bindInteraction.evaluate(bindDeme);
            bindAnimals = bindDeme.individuals;
            bindDensity = (1.0 + bindInteraction.totalOfNeighborStrengths(bindAnimals)) / (PI * bindRadius^2);
            bindAnimals.fitnessScaling = bindCapacity / bindDensity;
        )");
        Bindings bindings;
        const auto &body = early->children_;
        if (first->children_.size()!=1 || !bindings.match(evaluate[0],first->children_[0]) ||
            body.size()<4 || body.size()>6) return false;
        // An optional extinction check is a no-op for a nonempty deme.
        size_t i = 0;
        if (body.size()>4 && body[0]->token_->token_type_==Token::kTokenIf) {
            if (!bindings.match(density[0],body[0])) return false;
            ++i;
        }
        if (i+5==body.size()) {
            if (!bindings.match(density[1],body[i++])) return false;
            label = bindings.names.at("bindLabel");
        }
        if (i+4!=body.size()) return false;
        for (int k=0;k<4;++k)
            if (!bindings.match(density[2+k],body[i+k])) return false;
        auto &sym = community.SymbolTable();
        if (!bindings.locals(sym,{"bindAnimals","bindDensity"}) ||
            bindings.names.at("bindInteraction")->cached_stringID_!=mating.interaction->SymbolTableEntry().first ||
            bindings.names.at("bindDeme")->cached_stringID_!=deme->SymbolTableEntry().first) return false;
        auto radius = constant(bindings.names.at("bindRadius"),sym);
        capacity = constant(bindings.names.at("bindCapacity"),sym);
        area = M_PI*std::pow(radius,2.);
        return capacity>0. && std::isfinite(capacity) && std::isnormal(area);
    }

    bool prepare(Community &community, const std::vector<SLiMEidosBlock *> &first) {
        using Type = SLiMEidosBlockType;
        if (!loopRequested() || !filterEnabled() || !std::getenv("SLIM_GPU_SPATIAL") ||
            std::getenv("SLIM_GPU_VERIFY") || std::getenv("SLIM_GPU_NO_MATING") ||
            std::getenv("SLIM_GPU_NO_SPATIAL_LOOP") || community.Tick()<=1 ||
            community.AllSpecies().size()!=1 || first.size()!=1 || !first[0]->block_active_)
            return false;
        auto &species = *community.AllSpecies().front();
        auto &pop = species.population_;
        if (!species.Active() || species.SpatialDimensionality()!=2 || pop.subpops_.size()!=1 ||
            species.PedigreesEnabledByUser() || species.SexEnabled() ||
            (species.PedigreesEnabled()!=species.RecordingTreeSequence()) ||
            (species.RecordingTreeSequence() && (!std::getenv("SLIM_GPU_TREES") ||
                !std::getenv("SLIM_GPU_SIMPLIFY") || std::getenv("SLIM_GPU_HOST_RECORDS") ||
                std::getenv("SLIM_GPU_HOST_SCHEDULE") || std::getenv("SLIM_GPU_STOCK_SITES"))) ||
            species.IsNucleotideBased() || species.DoingAnyMutationRunExperiments() ||
            species.Chromosomes().size()!=1 || !species.HasImplicitTrait() || species.Traits().size()!=1 ||
            species.all_trait_values_NAN_ ||
            species.current_trait_calculation_regime_DIPLOID_!=TraitCalculationRegime::kAllNonNeutralNoIndDomCaches)
            return false;
        auto &chr = *species.Chromosomes()[0];
        auto *trait = species.Traits()[0];
        deme = pop.subpops_.begin()->second;
        if (deme->CouldContainNullHaplosomes() || deme->subpop_fitness_scaling_!=1. ||
            chr.Type()!=ChromosomeType::kA_DiploidAutosome || chr.mutrun_count_!=1 ||
            chr.last_position_>=INT32_MAX || chr.using_DSB_model_ || chr.all_recombination_rates_05_ ||
            !chr.UsingSingleRecombinationMap() || !chr.UsingSingleMutationMap() ||
            trait->Type()!=TraitType::kMultiplicative || !trait->HasDirectFitnessEffect() ||
            trait->SubstitutionAccumulationEnabled() || trait->HasLogisticPostTransform() ||
            trait->is_pure_neutral_now_ || trait->is_pure_independent_dominance_now_ ||
            !trait->_IndividualOffsetDistributionIsFixed1() || trait->CompositeOffset_H()!=1.) return false;
        for (auto *type : species.MutationTypes()) {
            if (type->stack_policy_!=MutationStackPolicy::kStack ||
                type->LoggingOn() || !std::isfinite(type->DefaultDominanceForTrait(0))) return false;
            for (const auto &dist : type->effect_size_distributions_)
                if (dist.DES_type_==DESType::kScript) return false;
        }
        for (auto *block : community.AllScriptBlocks())
            if (block->type_>Type::SLiMEidosInitializeCallback &&
                block->type_!=Type::SLiMEidosReproductionCallback &&
                block->type_!=Type::SLiMEidosUserDefinedFunction) return false;
        auto early = community.ScriptBlocksMatching(community.Tick(),Type::SLiMEidosEventEarly,
                                                   -1,-1,-1,-1,-1,nullptr,false);
        auto callbacks = species.CallbackBlocksMatching(community.Tick(),Type::SLiMEidosReproductionCallback,
                                                       -1,-1,-1,-1,-1,false);
        if (early.size()!=1 || !early[0]->block_active_ || callbacks.size()!=1) return false;
        auto *block = callbacks.front();
        return block->block_active_ && block->sex_specificity_==IndividualSex::kUnspecified &&
            (block->subpopulation_id_==-1 || block->subpopulation_id_==deme->subpopulation_id_) &&
            mating.prepare(community,block->compound_statement_node_) &&
            events(community,first[0]->compound_statement_node_,early[0]->compound_statement_node_);
    }
};
}
