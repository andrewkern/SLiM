#pragma once
#include "gpu/integration/state.h"

// Both demographic and genetic WF reproduction visit destinations in
// subpopulation-map order. Keep the packed parent offsets independent
// of child order, including at a split and across different sex ratios.
namespace slim_gpu {
struct DemeLayout {
    struct Migrants { int first, stop; };
    std::map<slim_objectid_t,int> index;
    std::vector<WFDeme> parents;
    std::vector<double> fractions;
    std::vector<int> sources;
    std::vector<unsigned> counts;
    std::vector<WFParentGroup> groups;
    std::vector<Migrants> migrants;

    // An observation needs the live cohort's IDs and immediate parents,
    // even if the only use of the ancestry is a subsequent simplification.
    // A split, mutation, unsimplified export or end of late() publishes
    // the full window before ordinary tree recording resumes.
    std::vector<HaploIndex> lastSources;
    std::vector<Individual *> observed;
    bool exposeCohort(Species &sp,bool neutral) {
        auto &win=treeWindow();
        auto &late=wfLate();
        if (win.rows.empty() || std::getenv("SLIM_GPU_CHECK_LOOP") ||
            std::getenv("SLIM_GPU_CHECK_TREES") || std::getenv("SLIM_GPU_HOST_RECORDS") ||
            std::getenv("SLIM_GPU_HOST_SCHEDULE")) return false;
        auto &t=*static_cast<tsk_table_collection_t *>(treeRequest().tables);
        if (t.individuals.num_rows || (neutral && (t.mutations.num_rows || t.sites.num_rows))) return false;
        late.base=win.base();
        lastSources.resize(wfHaplosomes());
        wfReadRecords(0,nullptr,win.nodeCount()-wfHaplosomes(),lastSources.data());
        auto pid=[&](int j) {
            int p=lastSources[j]>>1;
            return win.rows.size()==1 ? win.basePids[p] : win.rows[win.rows.size()-2].pid+p;
        };
        observed.clear();
        size_t m=0;
        for (auto &entry:sp.population_.subpops_) {
            for (Individual *ind:entry.second->parent_individuals_) {
                int i=int(observed.size());
                observed.push_back(ind);
                if (!neutral) {
                    while (m<migrants.size() && migrants[m].stop<=i) ++m;
                    ind->migrant_=m<migrants.size() && migrants[m].first<=i;
                    ind->_InitializePerTraitInformation<1>();
                }
                auto id=win.rows.back().pid+i;
                ind->SetTskitNodeIdBase(late.base+2*i);
                ind->SetPedigreeID(id);
                ind->SetParentPedigreeID(pid(2*i),pid(2*i+1));
                for (int h=0;h<2;++h) ind->haplosomes_[h]->SetHaplosomeID(2*id+h);
            }
        }
        late.remap=[this](int first) {
            for (int i=0;i<int(observed.size());++i) observed[i]->SetTskitNodeIdBase(first+2*i);
        };
        return true;
    }

    void clearParents() {
        index.clear();
        parents.clear();
    }
    void addParent(int id,int start,int size,int females) {
        index[id]=int(parents.size());
        parents.push_back({id,start,size,females});
    }

    // The first cohort can include a recent split. Its node and pedigree
    // IDs need not be consecutive or ordered by destination population.
    void beginTrees(Species &sp,Chromosome &chr,int previous,int children,int start) {
        auto &win=treeWindow();
        if (win.rows.empty()) {
            win.layout.initial=2*previous;
            win.layout.starts[0]=0;
            win.end=int(chr.last_position_)+1;
            win.bases.clear();
            if (wfRecords().active() && !wfRecords().unsorted) {
                win.basePids.consecutive(wfRecords().pid);
            } else {
                win.basePids.ids.clear();
                for (auto &entry:sp.population_.subpops_) {
                    for (auto *ind:entry.second->parent_individuals_) {
                        win.bases.push_back(ind->TskitNodeIdBase());
                        win.basePids.ids.push_back(ind->PedigreeID());
                    }
                }
            }
        }
        auto &dest=sp.population_.subpops_.begin()->second->child_individuals_;
        treeRequest().window=true;
        treeRequest().children=dest.data();
        sp.SetCurrentNewIndividual(dest[0]);
        // The host pointers span several vectors. Reassemble their order
        // only when the recorder is asked to materialize this cohort.
        win.current=nullptr;
        win.layout.starts[win.rows.size()]=start+2*children;
        for (auto &entry:sp.population_.subpops_) {
            win.regions.push_back({start,entry.first});
            start+=2*entry.second->child_subpop_size_;
        }
    }

    void group(int source,int count,bool migrant,int child,int offset) {
        if (!count) return;
        if (migrant) migrants.push_back({child,child+count});
        const auto &p=parents[source];
        WFParentGroup row{};
        row.source=source;
        row.end=offset+2*(child+count);
        for (int h=0;h<2;++h) {
            uint32_t n=p.females ? (h ? p.n-p.females : p.females) : p.n;
            row.base[h]=p.start+(h ? p.females : 0);
            row.scale[h]=UINT32_MAX/n;
            row.limit[h]=row.scale[h]*n;
        }
        groups.push_back(row);
    }

    // The multinomial for the next destination or sex shares its
    // generator with the current group's gametes and weighted parents.
    // Let the caller consume those draws before advancing to that group.
    template<class Draw>
    int schedule(Species &sp,int offset,Draw draw) {
        auto *state=EIDOS_STATE_RNG(0);
        int child=0;
        migrants.clear();
        if (!offset) groups.clear();
        for (auto &entry:sp.population_.subpops_) {
            const auto &p=*entry.second;
            fractions.clear();
            sources.clear();
            double sum=0.;
            for (const auto &m:p.migrant_fractions_) {
                fractions.push_back(m.second);
                sources.push_back(index.at(m.first));
                sum+=m.second;
            }
            fractions.push_back(1.-sum);
            sources.push_back(index.at(entry.first));
            counts.resize(sources.size());
            for (int h=0;h<(p.sex_enabled_ ? 2 : 1);++h) {
                int n=p.sex_enabled_ ? (h ? p.child_subpop_size_-p.child_first_male_index_ :
                                             p.child_first_male_index_) : p.child_subpop_size_;
                auto before=state->pcg64_rng_;
                if (counts.size()==1) counts[0]=n;
                else gsl_ran_multinomial(&state->gsl_rng_,counts.size(),n,fractions.data(),counts.data());
                int first=child;
                for (size_t j=0;j<counts.size();++j) {
                    group(sources[j],counts[j],j+1<counts.size(),child,offset);
                    child+=counts[j];
                }
                if (child-first!=n) std::abort();
                draw(first,child,before);
            }
        }
        return child;
    }

    template<class Draw>
    void intervals(Species &sp,bool structured,Draw draw) {
        if (structured) schedule(sp,0,draw);
        else draw(0,wfN(),EIDOS_STATE_RNG(0)->pcg64_rng_);
    }

    int origin(int j) const {
        auto it=std::upper_bound(groups.begin(),groups.end(),j,
            [](int child,const WFParentGroup &g) { return child<g.end; });
        return parents[it->source].id;
    }
};

// Genetic cohorts retire registry changes at width boundaries. The last
// parental partition is also needed by a split before the fitness update.
struct GeneticLayout : DemeLayout {
    std::vector<WFDeme> next, prior;
    int children=0, females=0, nextFemales=0;
    bool resized=false, migration=false;

    bool prepare(Population &pop,bool sex,bool uniform,bool active) {
        constexpr int maxN=INT32_MAX/(8*windowGenerations);
        if (!active) clearParents();
        next.clear();
        int previous=0;
        children=females=nextFemales=0;
        migration=resized=false;
        for (auto &entry:pop.subpops_) {
            auto &p=*entry.second;
            int size=p.parent_subpop_size_, count=p.child_subpop_size_;
            int f=sex ? p.parent_first_male_index_ : 0;
            int daughters=sex ? p.child_first_male_index_ : 0;
            if (size<=0 || count<=0 || size>maxN-previous || count>maxN-children ||
                (sex && (f<=0 || f>=size || daughters<=0 || daughters>=count))) return false;
            if (!active) {
                if (p.selfing_fraction_ || p.female_clone_fraction_ || p.male_clone_fraction_ ||
                    p.CouldContainNullHaplosomes() || p.subpop_fitness_scaling_!=1. ||
                    p.individual_cached_fitness_OVERRIDE_!=uniform) return false;
                if (uniform ? p.individual_cached_fitness_OVERRIDE_value_!=1. :
                    (!p.cached_parental_fitness_ || p.cached_fitness_size_!=size)) return false;
                addParent(entry.first,previous,size,f);
            }
            // Rates can change while the genotype lists stay resident.
            // Let stock handle an invalid total before consuming any RNG.
            double sum=0.;
            for (const auto &m:p.migrant_fractions_) {
                if (!pop.subpops_.count(m.first)) return false;
                sum+=m.second;
            }
            if (!(sum<=1.)) return false;
            next.push_back({entry.first,children,count,daughters});
            previous+=size;
            children+=count;
            females+=f;
            nextFemales+=daughters;
            resized|=size!=count || f!=daughters;
            migration|=!p.migrant_fractions_.empty();
        }
        if (!active) {
            treeWindow().flush();
            inheritance().invalidate();
            inheritance().size=2*previous;
        }
        return true;
    }

    void advance() {
        prior.swap(parents);
        parents.swap(next);
    }
};
inline GeneticLayout &geneticDemes() { static GeneticLayout layout; return layout; }
}
