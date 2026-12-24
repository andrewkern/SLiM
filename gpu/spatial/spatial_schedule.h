#pragma once
#include "gpu/integration/eligibility.h"
#include "gpu/spatial/weighted_plan.h"
#include "gpu/spatial/ordered/cache.h"
#include "gpu/spatial/spatial_loop.h"
#include "gpu/spatial/landscape.h"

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
    bool sexual = false;
    SpatialGridInfo matingGrid{}, densityGrid{};

    bool matchesMatingSex(const InteractionType &it) const {
        auto rc = it.receiver_constraints_.sex_, ec = it.exerter_constraints_.sex_;
        if (!sexual) return rc==IndividualSex::kUnspecified && ec==IndividualSex::kUnspecified;
        return (rc==IndividualSex::kFemale || rc==IndividualSex::kUnspecified) && ec==IndividualSex::kMale;
    }

    // Mating may use a different search radius from competition. Reject
    // age, tag and other constraints that a sex partition cannot encode.
    bool grids(Community &community,EidosGlobalStringID densityID) {
        auto &mates = *mating.interaction;
        if (!sexual) return densityID==mates.SymbolTableEntry().first;
        auto *competition = interactionFor(community,densityID);
        if (!competition || competition->receiver_constraints_.has_constraints_ ||
            competition->exerter_constraints_.has_constraints_ ||
            competition->if_type_!=SpatialKernelType::kFixed || competition->if_param1_!=1. ||
            mates.receiver_constraints_.has_nonsex_constraints_ ||
            mates.exerter_constraints_.has_nonsex_constraints_ ||
            !matchesMatingSex(mates)) return false;
        auto grid = [&](InteractionType &type,SpatialGridInfo &g) {
            g = {type.max_distance_,type.max_distance_sq_,deme->bounds_x1_,deme->bounds_y1_,true,-1};
            return type.spatiality_string_=="xy" && g.radius>0. && std::isnormal(g.squared) &&
                std::isfinite(g.width) && std::isfinite(g.height) &&
                g.width>2*g.radius && g.height>2*g.radius;
        };
        return grid(mates,matingGrid) && grid(*competition,densityGrid);
    }

    // Sons with no dispersal often coincide. A distance tie depends on
    // the host library's nth_element and SLiM's k-d traversal order.
    // Recreate that tree from XY alone, leaving all other state resident.
    bool resolveTies(int n,const SpatialGridInfo &grid) {
        if (!sexual || grid.females<=0 || grid.females>=n) return false;
        std::vector<Point> points(n);
        auto *result = tieSnapshot(n,points.data());
        InteractionsData snapshot(n,grid.females);
        snapshot.periodic_x_ = snapshot.periodic_y_ = true;
        snapshot.bounds_x1_ = grid.width;
        snapshot.bounds_y1_ = grid.height;
        auto &nodes = snapshot.kd_nodes_EXERTERS_;
        auto &root = snapshot.kd_root_EXERTERS_;
        auto &count = snapshot.kd_node_count_EXERTERS_;
        count = n-grid.females;
        // BuildKDTree reallocates this array for the periodic images.
        // InteractionsData owns the resulting allocation.
        nodes = static_cast<SLiM_kdNode *>(std::calloc(count,sizeof(SLiM_kdNode)));
        if (!nodes) return false;
        for (int j=0;j<count;++j) {
            int i = grid.females+j;
            nodes[j].x[0] = points[i].x;
            nodes[j].x[1] = points[i].y;
            nodes[j].individual_index_ = i;
        }
        mating.interaction->BuildKDTree(snapshot,&nodes,&root,&count);
        int ties = 0;
        for (int i=0;i<grid.females;++i) {
            if (result[i].nearest!=GPUNeighbors::Tie) continue;
            double xy[2] = {points[i].x,points[i].y}, distance = 0.;
            SLiM_kdNode *best = nullptr;
            mating.interaction->FindNeighbors1_2(root,xy,i,&best,&distance,0);
            if (!best || distance>grid.squared) return false;
            result[i].nearest = best->individual_index_;
            ++ties;
        }
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_TIES %d %d\n",deme->species_.community_.Tick(),ties);
        neighbors = result;
        return true;
    }

    bool events(Community &community, Node first, Node early) {
        static const Pattern evaluate("bindMates.evaluate(bindDeme);");
        static const Pattern extinct("if (bindDeme.individualCount == 0) stop(bindStringMessage);");
        static const Pattern census(R"(catn(bindStringLabel + community.tick + " " + bindDeme.individualCount);)");
        static const Pattern density(R"(
            bindInteraction.evaluate(bindDeme);
            bindVarAnimals = bindDeme.individuals;
            bindVarDensity = (1.0 + bindInteraction.totalOfNeighborStrengths(bindVarAnimals)) / (PI * bindRadius^2);
            bindVarAnimals.fitnessScaling = bindCapacity / bindVarDensity;
        )");
        auto &sym=community.SymbolTable();
        Bindings bindings(&sym);
        Statements before(first,bindings), after(early,bindings);
        if (!before.take(evaluate) || !before.done()) return false;
        after.take(extinct);
        if (after.take(census)) label=bindings.at("bindStringLabel");
        if (!after.take(density) || !after.done() ||
            bindings.id("bindMates")!=mating.interaction->SymbolTableEntry().first ||
            !grids(community,bindings.id("bindInteraction")) ||
            bindings.id("bindDeme")!=deme->SymbolTableEntry().first) return false;
        auto radius = constant(bindings.at("bindRadius"),sym);
        capacity = constant(bindings.at("bindCapacity"),sym);
        area = M_PI*std::pow(radius,2.);
        return capacity>0. && std::isfinite(capacity) && std::isnormal(area);
    }

#include "gpu/spatial/weighted_schedule.inc"

    // Both kinds of spatial tick own the same SLiM objects. Keep the
    // checks for those objects and the callback schedule in one place.
    bool prepare(Community &community, const std::vector<SLiMEidosBlock *> &first, bool setup=false) {
        using Type = SLiMEidosBlockType;
        if (!loopRequested() || !filterEnabled() || !slim_gpu::runtime.use("SLIM_GPU_SPATIAL") ||
            std::getenv("SLIM_GPU_VERIFY") || std::getenv("SLIM_GPU_NO_MATING") ||
            std::getenv("SLIM_GPU_NO_SPATIAL_LOOP") || (!setup && community.Tick()<=1) ||
            community.AllSpecies().size()!=1 || first.empty() || first.size()>2 || !first[0]->block_active_)
            return false;
        auto &species = *community.AllSpecies().front();
        auto &pop = species.population_;
        sexual = species.SexEnabled();
        if (!species.Active() || species.SpatialDimensionality()!=2 || pop.subpops_.size()!=1 ||
            (species.PedigreesEnabled()!=species.RecordingTreeSequence()) ||
            (species.RecordingTreeSequence() && (!slim_gpu::runtime.use("SLIM_GPU_TREES") ||
                !slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY") || std::getenv("SLIM_GPU_HOST_RECORDS") ||
                std::getenv("SLIM_GPU_HOST_SCHEDULE") || std::getenv("SLIM_GPU_STOCK_SITES"))) ||
            species.IsNucleotideBased() ||
            species.Chromosomes().size()!=1 || !species.HasImplicitTrait() || species.Traits().size()!=1)
            return false;
        auto &chr = *species.Chromosomes()[0];
        auto *trait = species.Traits()[0];
        deme = pop.subpops_.begin()->second;
        if (deme->CouldContainNullHaplosomes() || deme->subpop_fitness_scaling_!=1. ||
            chr.Type()!=ChromosomeType::kA_DiploidAutosome || chr.mutrun_count_!=1 ||
            !slim_gpu::singleMaps(chr) || !slim_gpu::multiplicativeFitness(*trait,sexual) ||
            !trait->_IndividualOffsetDistributionIsFixed1() || !slim_gpu::supportedCallbacks(community,true)) return false;
        for (auto *type : species.MutationTypes())
            if (type->LoggingOn() || !std::isfinite(type->DefaultDominanceForTrait(0))) return false;
        auto early = community.ScriptBlocksMatching(community.Tick(),Type::SLiMEidosEventEarly,
                                                   -1,-1,-1,-1,-1,nullptr,false);
        auto callbacks = species.CallbackBlocksMatching(community.Tick(),Type::SLiMEidosReproductionCallback,
                                                       -1,-1,-1,-1,-1,false);
        if (early.size()!=1 || !early[0]->block_active_ || callbacks.size()!=1) return false;
        auto *block = callbacks.front();
        if (!block->block_active_ ||
            block->sex_specificity_!=(sexual ? IndividualSex::kFemale : IndividualSex::kUnspecified) ||
            (block->subpopulation_id_!=-1 && block->subpopulation_id_!=deme->subpopulation_id_)) return false;

        bool x, y;
        species.SpatialPeriodicity(&x,&y,nullptr);
        if (x != y) return false;
        bounded = !x;
        Node start = first.back()->compound_statement_node_;
        Node viability = early.front()->compound_statement_node_;
        Node reproduction = block->compound_statement_node_;
        if (bounded) {
            if (!ordered::enabled() || !weightedMath() || std::getenv("SLIM_GPU_NO_WEIGHTED_LOOP") ||
                deme->parent_subpop_size_<4096 || chr.any_recombination_rates_05_ ||
                chr.overall_mutation_rate_H_!=0.) return false;
            if (first.size()==2 && (!first[1]->block_active_ ||
                !segregating(community,first[0]->compound_statement_node_))) return false;
            return weighted.prepare(community,reproduction,mating) && weightedEvents(community,start,viability);
        }

        if (setup || first.size()!=1 || species.PedigreesEnabledByUser() ||
            species.DoingAnyMutationRunExperiments() || species.all_trait_values_NAN_ ||
            !slim_gpu::preparedFitness(species) || !slim_gpu::stackableEffects(species)) return false;
        return mating.prepare(community,reproduction,sexual) && events(community,start,viability);
    }
};
}
