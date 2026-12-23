#pragma once
#include "gpu/integration/resize.h"
#include "gpu/wf/deme_draws.h"
#include "gpu/wf/deme_layout.h"

// A neutral, separate-sex WF population with no forward mutations has
// no per-individual fitness or mutation state to move across the bus.
// Batch the child groups for all demes and generations up to the next
// observation or simplification. Keep the live ancestry on the device.
namespace slim_gpu {
struct DemeLoop : DemeLayout {
    std::vector<HaploIndex> proof;
    deme_draws::Stream draws;
    int pending=0, total=0;
    bool recording=false, audit=false;

    void submit() {
        if (!pending) return;
        TreeClock timing("deme_parents");
        struct Parent32 : EidosRNG_32_bit {
            explicit Parent32(const EidosRNG_32_bit &rng) : EidosRNG_32_bit(rng) {}
            uint64_t seed() const { return state_; }
        };
        static_assert(std::is_same<EidosRNG_32_bit,pcg32_fast>::value,"Expected PCG32 fast");
        auto &rng = EIDOS_32BIT_RNG(0);
        auto check = rng;
        if (audit) proof.resize(total);
        uint64_t consumed = wfDemeParents(Parent32(rng).seed(),total,wfHaplosomes(),
            groups.data(),int(groups.size()),draws.words.data(),int(draws.words.size()),draws.remaining,
            draws.cuts.data(),draws.dense.active ? 0 : int(draws.cuts.size()),recording,audit ? proof.data() : nullptr);
        if (recording && draws.dense.active) draws.dense.submit(total,draws.cuts,audit);
        rng.advance(consumed);
        auto &loop = generationLoop();
        if (audit) {
            int j=0;
            for (const auto &group : groups) {
                for (;j<group.end;++j) {
                    int side=j&1;
                    int n=group.limit[side]/group.scale[side];
                    int parent=group.base[side]+Eidos_rng_interval_uint32(check,n);
                    int k=j-draws.remaining;
                    uint64_t word=k<0 ? draws.words[0]>>j : draws.words[1+k/63]>>(k%63);
                    if (proof[j]!=2*parent+(word&1))
                        EIDOS_TERMINATION << "GPU WF demographic parent mismatch at draw " << j << EidosTerminate();
                }
            }
            if (j!=total || check!=rng)
                EIDOS_TERMINATION << "GPU WF demographic parent stream mismatch." << EidosTerminate();
            loop.checks+=pending;
        }
        loop.maxDepth=std::max(loop.maxDepth,pending);
        ++loop.fences;
        groups.clear();
        total=pending=0;
    }

    void restore(Species &sp) {
        TreeClock timing("deme_restore");
        submit();
        auto &pop=sp.population_;
        auto &chr=*sp.Chromosomes()[0];
        if (!wfLate().requested || !recording || !exposeCohort(sp,true)) treeWindow().flush();
        shareEmptyMutationRuns(pop,&chr);
        int i=0;
        size_t m=0;
        for (auto &entry:pop.subpops_) {
            auto *p=entry.second;
            for (Individual *ind:p->parent_individuals_) {
                while (m<migrants.size() && migrants[m].stop<=i) ++m;
                ind->migrant_=m<migrants.size() && migrants[m].first<=i;
                ind->_InitializePerTraitInformation<1>();
                ++i;
            }
            if (generationLoop().fitnessReady) p->UpdateWFFitnessBuffers();
        }
        pop.TallyMutationRunReferencesForPopulationForChromosome(&chr);
        pop.FreeUnusedMutationRuns();
        pop.InvalidateMutationReferencesCache();
        if (!wfLate().active()) inheritance().size=0;
        clearParents();
        auto &loop=generationLoop();
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::cerr << "WF_RESTORE " << sp.community_.Tick() << " " << loop.consecutive
                      << " " << loop.females << " 1" << std::endl;
    }

    bool advance(Species &sp) {
        auto &pop=sp.population_;
        auto &loop=generationLoop();
        if (!loop.demographic && pop.subpops_.size()==1) {
            // Leave the existing single-run, fixed-width loop in charge
            // unless the cohort changes or SLiM is testing a subdivision.
            auto &p=*pop.subpops_.begin()->second;
            if (p.parent_subpop_size_==p.child_subpop_size_ &&
                p.parent_first_male_index_==p.child_first_male_index_ &&
                !sp.DoingAnyMutationRunExperiments() &&
                (sp.Chromosomes().size()!=1 || sp.Chromosomes()[0]->mutrun_count_==1))
                return false;
        }
        if (!loop.allowed || !flatEnabled() || !editsEnabled() ||
            !slim_gpu::runtime.use("SLIM_GPU_RESIDENT_EDITS") || std::getenv("SLIM_GPU_VERIFY") ||
            std::getenv("SLIM_GPU_NO_DEMES") || sp.community_.AllSpecies().size()!=1 ||
            sp.IsNucleotideBased() || sp.SpatialDimensionality() || sp.PedigreesEnabledByUser() ||
            Individual::s_any_individual_fitness_scaling_set_ || sp.Chromosomes().size()!=1 ||
            !sp.HasImplicitTrait() || sp.Traits().size()!=1 || pop.subpops_.empty() ||
            !pop.removed_subpops_.empty() || flatGeneration().runs || flatGeneration().pending) return false;
        auto &chr=*sp.Chromosomes()[0];
        int registered;
        chr.MutationRegistry(&registered);
        if (registered || chr.Type()!=ChromosomeType::kA_DiploidAutosome ||
            !chr.UsingSingleRecombinationMap() || !chr.UsingSingleMutationMap() ||
            chr.overall_mutation_rate_H_!=0. || chr.last_position_>=INT32_MAX ||
            chr.using_DSB_model_ || chr.all_recombination_rates_05_) return false;
        auto *trait=sp.Traits()[0];
        // At startup cached fitness can still be uniform even when the
        // first fitness update will install weighted parent tables. The
        // type's distribution triggers that transition even at rate zero.
        for (auto *type:sp.MutationTypes())
            if (!type->all_neutral_DES_ || !type->muttype_all_neutral_mutations_) return false;
        if (!trait->is_pure_neutral_now_ || !trait->_IndividualOffsetDistributionIsFixed1() ||
            trait->SubstitutionAccumulationEnabled() || trait->Type()!=TraitType::kMultiplicative ||
            !trait->HasDirectFitnessEffect() || trait->HasLogisticPostTransform() ||
            trait->CompositeOffset_F()!=1. || trait->CompositeOffset_M()!=1.) return false;
        if (sp.RecordingTreeSequence() && (!slim_gpu::runtime.use("SLIM_GPU_TREES") ||
            !slim_gpu::runtime.use("SLIM_GPU_WINDOW") || !slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY"))) return false;
        for (auto *block:sp.community_.AllScriptBlocks())
            if (block->type_>SLiMEidosBlockType::SLiMEidosInitializeCallback &&
                block->type_!=SLiMEidosBlockType::SLiMEidosUserDefinedFunction) return false;

        clearParents();
        bool resizing=false, migration=false;
        int previous=0,children=0,females=0;
        constexpr int maxN=INT32_MAX/(8*windowGenerations);
        for (auto &entry:pop.subpops_) {
            auto &p=*entry.second;
            if (!p.individual_cached_fitness_OVERRIDE_ || p.individual_cached_fitness_OVERRIDE_value_!=1. ||
                p.subpop_fitness_scaling_!=1. || p.female_clone_fraction_ || p.male_clone_fraction_ ||
                p.selfing_fraction_ || p.CouldContainNullHaplosomes() ||
                p.parent_first_male_index_<=0 || p.parent_first_male_index_>=p.parent_subpop_size_ ||
                p.child_first_male_index_<=0 || p.child_first_male_index_>=p.child_subpop_size_ ||
                p.parent_subpop_size_>maxN-previous || p.child_subpop_size_>maxN-children) return false;
            double sum=0.;
            for (auto &m:p.migrant_fractions_) {
                if (!pop.subpops_.count(m.first)) return false;
                sum+=m.second;
            }
            if (!(sum<=1.)) return false;
            addParent(entry.first,previous,p.parent_subpop_size_,p.parent_first_male_index_);
            previous+=p.parent_subpop_size_;
            children+=p.child_subpop_size_;
            females+=p.child_first_male_index_;
            resizing|=p.parent_subpop_size_!=p.child_subpop_size_;
            migration|=!p.migrant_fractions_.empty();
        }
        if (!loop.demographic) {
            if (!wfRecords().unsorted) slim_gpu::restoreWF();
            recording=sp.RecordingTreeSequence();
            audit=std::getenv("SLIM_GPU_CHECK_LOOP")!=nullptr;
            draws.begin(chr,children);
            loop.active=loop.demographic=loop.uniform=true;
            loop.consecutive=0;
            ++loop.starts;
            loop.restore=[this,&sp](bool) { restore(sp); };
            if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
                std::cerr << "WF_COHORT " << sp.community_.Tick() << " " << children << std::endl;
        }
        if (recording ? treeWindow().full(2*children) : pending==windowGenerations) {
            submit();
            if (recording) treeWindow().flush();
        }
        if (sp.DoingAnyMutationRunExperiments()) chr.StartMutationRunExperimentClock();
        loop.females=females;
        loop.fitnessReady=false;
        auto &plan=inheritance();
        plan.size=2*children;
        plan.tick=sp.community_.Tick();
        plan.active=false;
        if (recording) {
            beginTrees(sp,chr,previous,children,total);
            treeWindow().edgeCount+=2*children;
        }
        {
            TreeClock timing("deme_draws");
            schedule(sp,total,[&](int first,int last,const EidosRNG_64_bit &before) {
                draws.account(deme_draws::PairEngine(before),EIDOS_STATE_RNG(0)->pcg64_rng_);
                draws.gametes(chr,total+2*first,total+2*last,recording,audit);
            });
            total+=2*children;
        }
        ++pending;
        ++loop.steps;
        ++loop.uniformSexSteps;
        ++loop.demeSteps;
        loop.resizeSteps+=resizing;
        loop.migrantSteps+=migration;
        loop.demeBirths+=children;
        loop.longest=std::max(loop.longest,++loop.consecutive);
        if (sp.DoingAnyMutationRunExperiments()) chr.StopMutationRunExperimentClock("EvolveSubpopulation()");
        return true;
    }
};
inline DemeLoop &demes() { static DemeLoop d; return d; }
}
