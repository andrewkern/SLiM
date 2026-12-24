#pragma once
#include "gpu/spatial/spatial_schedule.h"
#include "gpu/integration/tree_columns.h"
#include "gpu/spatial/ordered/broods.h"
#include "trait.h"
#include "mutation_run.h"
#include "gpu/common/resident_pool.h"
#include <unordered_map>

namespace spatial {
#include "gpu/common/pair_engine.inc"

inline Entry effect(MutationBlock &block,int id) {
    const auto &m = block.mutation_buffer_[id];
    const auto &t = block.TraitInfoForIndex(id)[0];
    return {int(m.position_),m.is_neutral_for_all_traits_ ? -1 : id,
            t.heterozygous_effect_,t.homozygous_effect_};
}

struct Residents {
    Subpopulation *sub = nullptr;
    SpatialGridInfo grid;
    InteractionType *interaction = nullptr;
#include "gpu/spatial/spatial_records.inc"
    int size = 0, steps = 0, compactAt = 0;
    bool latent = false;
    int selectedSite = -1, selectedSlot = -1;
    int deceased = 0, deceasedFemales = 0;
    Summary stats{};
    Landscape landscape;
    Levels levels;
    EidosGlobalStringID densityID{};
    struct PendingMean {
        LogFile *file=nullptr;
        std::string key;
        int n=0,females=0;
        Ages ages{};
    } pendingMean;
    void resolveMean();
    bool acceptsAllele(const Schedule &plan) const {
        auto *m=plan.weighted.allele;
        return !m || (selectedSlot>=0 &&
            m==plan.deme->population_.mutation_block_->mutation_buffer_+selectedSlot);
    }
    IndividualSex sexAt(int i) const {
        return grid.females<0 ? IndividualSex::kHermaphrodite :
            (i<grid.females ? IndividualSex::kFemale : IndividualSex::kMale);
    }
    bool allowSubstitutions = false;
    bool trace = std::getenv("SLIM_GPU_TRACE_BATCHES")!=nullptr;
    std::vector<Allele> alleleCache;
    std::string staged;
    std::vector<WFEdit> edits;
    std::vector<Shift> shifts;
    ScheduleDraws drawPlan{};
    int shuffled = 0, scheduled = -1, pagesReady = 0;
    bool deviceOrder = false;
    const CandidatePage *scanned = nullptr;
    WFSingle spec{};
    MutationType **choices = nullptr;
    bool sparse = false;
    void rates(Chromosome &chr) {
        WFSingle &target = spec;
        {
#include "gpu/common/gamete_model.inc"
            choices = resolveTypes(steps ? &spec : nullptr);
            target = model;
            sparse = size<(1<<22) && mutationRate+crossoverRate<=0.04 &&
                     !std::getenv("SLIM_GPU_HOST_SPATIAL_DRAWS");
        }
        scheduled = -1;
        scanned = nullptr;
    }
    bool parallelOrder() const {
        return sparse && sub->species_.RandomizingCallbackOrder() && !std::getenv("SLIM_GPU_HOST_SHUFFLE");
    }
    std::vector<WFNew> added;
    std::vector<int> cuts;
    std::vector<slim_position_t> coordinates;
    std::vector<std::pair<slim_position_t,GenomicElement *>> positions;

    bool active() const { return sub!=nullptr; }
    const int *registryFor(Chromosome &chr,int &length) {
        auto &cache = wfPool();
        if (!cache.active()) return chr.MutationRegistry(&length);
        length = int(cache.live.size());
        return cache.live.data();
    }
    static bool safe(const Schedule &plan, const SpatialGridInfo &bounds,int n) {
        auto &p = *plan.deme;
        return n>=2 && n<=INT_MAX/18 && bounds.density && bounds.width==p.bounds_x1_-p.bounds_x0_ &&
            bounds.height==p.bounds_y1_-p.bounds_y0_ &&
            std::max(plan.mating.sd,plan.mating.sonSD)<=std::min(bounds.width,bounds.height) &&
            (!plan.mating.countWraps || (p.tag_value_!=SLIM_TAG_UNSET_VALUE && p.tag_value_<=INT64_MAX-n));
    }
    static bool unique(const GPUNeighbors *answers,int n) {
        if (!answers) return false;
        for (int i=0;i<n;++i)
            if (answers[i].nearest==GPUNeighbors::Tie) return false;
        return true;
    }
#include "gpu/spatial/weighted_draws.inc"
    uint64_t rows(const tsk_table_collection_t &t) const {
        return active() && history.length && &sub->species_.treeseq_[0].tables_==&t ?
            uint64_t(history.nodes)+history.edges : 0;
    }
    bool resume(Schedule &plan) {
        if (!active()) return true;
        if (plan.deme!=sub || interaction!=plan.mating.interaction || !safe(plan,grid,size)) return false;
        if (plan.bounded!=bounded) return false;
        if (bounded) return acceptsAllele(plan) && landscape.map==plan.landscape.map &&
            plan.model.maturation==landscape.surface.maturation;
        TreeClock timer("spatial_mates");
        rates(*sub->species_.Chromosomes()[0]);
        if (parallelOrder()) {
            if (!deviceShuffle(plan,scheduled)) return false;
        } else {
            plan.neighbors = mates(size,grid);
            if (!unique(plan.neighbors,size) && !plan.resolveTies(size,grid)) return false;
        }
        if (trace) std::fprintf(stderr,"SPATIAL_GRID nearest %d\n",size);
        return true;
    }
    bool start(Schedule &plan,int tick) {
        TreeClock timer("spatial_start");
        auto &p = *plan.deme;
        int n = p.parent_subpop_size_;
        if (n<2) return false;
        bounded = plan.bounded;
        founders = bounded && p.parent_individuals_[0]->age_==0;
        if (plan.sexual || bounded) {
            grid = plan.matingGrid;
            if (plan.sexual) {
                grid.females = p.parent_first_male_index_;
                if (grid.females<0 || grid.females>n) return false;
            }
        } else {
            plan.neighbors = spatialMates(plan.mating.interaction,&p,n,grid);
            if (!unique(plan.neighbors,n)) return false;
        }
        if (!safe(plan,grid,n)) return false;
        auto &block = *p.population_.mutation_block_;
        auto &chr = *p.species_.Chromosomes()[0];
        int count, slots = block.last_used_index_+1;
        auto *registry = chr.MutationRegistry(&count);
        if (bounded && count>1) return false;
        selectedSite=selectedSlot=-1;
        if (bounded && count) {
            selectedSlot=registry[0];
            const auto &m=block.mutation_buffer_[selectedSlot];
            auto &info=block.TraitInfoForIndex(selectedSlot)[0];
            if (!std::isfinite(info.homozygous_effect_) || !std::isfinite(info.heterozygous_effect_)) return false;
            selectedSite=int(m.position_);
        }
        if (!acceptsAllele(plan)) return false;
        latent=bounded && p.species_.Traits()[0]->trait_all_neutral_mutations_;
        stats={};
        int maturation=plan.model.maturation;
        if (maturation && !levels.load(*plan.landscape.map)) return false;
        std::vector<Entry> entries(slots);
        for (int i=0;i<count;++i) entries[registry[i]] = effect(block,registry[i]);
        Arrival *cohort = arrivalBuffer(n);
        std::vector<int> raw, selected;
        raw.reserve(n);
        selected.reserve(n);
        std::unordered_map<const MutationRun *,WFRun> shared;
        int longest = 0;
        for (int i=0;i<n;++i) {
            auto &ind = *p.parent_individuals_[i];
            auto &a = cohort[i];
            if (bounded && (ind.age_==0)!=founders) return false;
            if (maturation) {
                if (i && i!=grid.females && ind.age_>p.parent_individuals_[i-1]->age_) return false;
                if (ind.age_>maturation)
                    ++(i<grid.females ? stats.ages.mature.females : stats.ages.mature.males);
            }
            if (ind.trait_info_[0].offset_!=1. || (!bounded && std::isnan(ind.trait_info_[0].phenotype_)) ||
                ind.age_<0 || ind.age_>INT_MAX/2) return false;
            a.point = {ind.spatial_x_,ind.spatial_y_};
            if ((plan.sexual || bounded) && (ind.sex_!=sexAt(i) ||
                !(a.point.x>=p.bounds_x0_ && a.point.x<=p.bounds_x1_ &&
                  a.point.y>=p.bounds_y0_ && a.point.y<=p.bounds_y1_))) return false;
            a.member = {bounded ? 1. : ind.trait_info_[0].phenotype_,ind.cached_fitness_UNSAFE_,
                        tick-ind.age_,i,ind.mean_parent_age_,p.species_.RecordingTreeSequence() ? ind.TskitNodeIdBase() : 0};
            for (int j=0;j<2;++j) {
                auto *run = ind.haplosomes_[j]->mutruns_[0];
                if (!run->size()) {
                    a.copies[j] = {};
                    continue;
                }
                auto found = shared.find(run);
                if (found!=shared.end()) {
                    a.copies[j] = found->second;
                    continue;
                }
                if (raw.size()+run->size()>INT_MAX/4) return false;
                WFRun r{int(raw.size()),run->size(),0};
                auto *ids = run->begin_pointer_const();
                raw.insert(raw.end(),ids,ids+r.full);
                selected.resize(raw.size());
                for (int k=0;k<r.full;++k)
                    if (entries[ids[k]].id>=0) selected[r.start+r.selected++] = ids[k];
                longest = std::max(longest,r.full);
                shared.emplace(run,r);
                a.copies[j] = r;
            }
        }
        upload(n,int(raw.size()),longest,raw.data(),selected.data(),slots,entries.data());
        if (plan.sexual && !bounded) {
            // The ordinary snapshot includes all neighbors. Build the
            // male-only grid before consuming the callback shuffle.
            plan.neighbors = mates(n,grid);
            if (!unique(plan.neighbors,n) && !plan.resolveTies(n,grid)) return false;
            if (trace) std::fprintf(stderr,"SPATIAL_GRID nearest %d\n",n);
        }
        if (!loadRecords(p,n)) return false;
        landscape=plan.landscape;
        if (maturation) uploadLevels(levels.values.data(),int(levels.values.size()),levels.cells.data(),int(levels.cells.size()));
        else if (landscape.map) uploadSurface(landscape.map->values_,landscape.surface.count());
        sub = &p;
        interaction = plan.mating.interaction;
        size = n;
        steps = 0;
        compactAt = 1<<25;
        allowSubstitutions = false;
        for (auto *type : p.species_.MutationTypes()) allowSubstitutions |= type->convert_to_substitution_;
        rates(chr);
        if (!bounded) resident_pool::begin(p.population_,sub,chr,count,registry);
        if (wfPool().active()) {
            const int offset = tick-p.species_.community_.tree_seq_tick_;
            wfPool().write = [this,offset](bool liveOnly) {
                auto &tables = sub->species_.treeseq_[0].tables_;
                resident_pool::writeSites(tables,sub->population_.mutation_block_,liveOnly,
                    [offset](const WFPool::Row &row) { return double(offset-wfPool().entries[row.id].tick); });
            };
        }
        return true;
    }
    void syncShuffle() {
        if (!shuffled) return;
        // SLiM reuses a previous permutation when the size is unchanged.
        // Let it allocate the right buffer (including any debug guards)
        // without consuming another shuffle from the PCG32 stream.
        auto &sp = sub->species_;
        auto &engine = EIDOS_32BIT_RNG(0);
        auto saved = engine;
        readOrder(shuffled,sp.BorrowShuffleBuffer(shuffled));
        sp.ReturnShuffleBuffer();
        engine = saved;
        shuffled = 0;
    }
    struct ShuffleEngine : EidosRNG_32_bit {
        explicit ShuffleEngine(const EidosRNG_32_bit &r) : EidosRNG_32_bit(r) {}
        uint64_t state() const { return state_; }
    };
    static_assert(std::is_same<EidosRNG_32_bit,pcg32_fast>::value,"Expected PCG32 fast");
    bool pendingShuffle = false;
    uint64_t seed32 = 0;
    ParentSeed seed64{};
    // SLiM retains a same-sized permutation across shuffles. After
    // entry the device owns it until syncShuffle() returns it to SLiM.
    const int *initialOrder() const {
        auto &sp=sub->species_;
        if (shuffled || sp.shuffle_buf_size_!=size) return nullptr;
        auto *order=sp.shuffle_buffer_;
#if DEBUG_SHUFFLE_BUFFER()
        ++order;
#endif
        return order;
    }
    void enqueue(const GPUNeighbors *initial) {
        pagesReady = (size*5)/wfPageSize+1;
        seed32 = ShuffleEngine(EIDOS_32BIT_RNG(0)).state();
        seed64 = PairEngine(EIDOS_64BIT_RNG(0)).checkpoint();
        queueShuffle(size,seed32,initialOrder(),shuffled==size,initial,grid,pagesReady,seed64,spec);
        pendingShuffle = true;
    }
    bool deviceShuffle(Schedule &plan,int &births) {
        auto &engine = EIDOS_32BIT_RNG(0);
        if (!pendingShuffle || seed32!=ShuffleEngine(engine).state() || !(PairEngine(seed64)==EIDOS_64BIT_RNG(0)))
            enqueue(steps==0 ? plan.neighbors : nullptr);
        auto result = finishShuffle(scanned);
        if (result.ties && plan.resolveTies(size,grid)) {
            // A rejected permutation has not advanced either stream.
            // Replay it with just the ambiguous mate indices corrected.
            enqueue(plan.neighbors);
            result = finishShuffle(scanned);
        }
        pendingShuffle = false;
        if (result.draws<0 || result.ties) { scanned = nullptr; return false; }
        engine.advance(result.draws);
        shuffled = size;
        births = result.births;
        return true;
    }
    void finish(int tick) {
        // The batch executable exits after SimulationHasFinished(). No
        // callbacks or data reads remain. Host consumers request a flush.
        if (std::getenv("SLIM_GPU_FLUSH_ON_EXIT")) restore(tick);
        else if (active()) wfPool().finish();
        pendingMean.file=nullptr;
        sub = nullptr;
        pendingShuffle = false;
        shuffled = 0;
    }
    void restore(int tick) {
        if (!active()) return;
        TreeClock timer("spatial_restore");
        resolveMean();
        pendingShuffle = false;
        syncShuffle();
        wfPool().finish();
        auto &p = *sub;
        auto &chr = *p.species_.Chromosomes()[0];
        auto &context = chr.ChromosomeMutationRunContextForMutationRunIndex(0);
        std::vector<int> raw;
        const Arrival *cohort = download(size,&raw);
        if (landscape.surface.maturation) {
            for (size_t j=0;j<levels.cells.size();++j)
                landscape.map->values_[j]=levels.values[levels.cells[j]];
        } else if (landscape.map) downloadSurface(landscape.map->values_,landscape.surface.count());
        if (history.length) {
            writeRecords();
            families.resize(size);
            readFamilies(size,families.data());
            if (p.species_.PedigreesEnabledByUser()) {
                std::vector<int> output(deceased);
                readDeceased(deceased,output.data());
                p.lifetime_reproductive_output_F_.assign(output.begin(),output.begin()+deceasedFemales);
                p.lifetime_reproductive_output_MH_.assign(output.begin()+deceasedFemales,output.end());
            }
        }
        auto &parents = p.parent_individuals_;
        std::unordered_map<int,MutationRun *> runs;
        // Daughters can precede surviving adult males. Keep all original
        // objects and their attached metadata at their new indices.
        std::vector<Individual *> survivors(size,nullptr);
        for (int i=0;i<size;++i) {
            int k = cohort[i].member.original;
            if (k>=0) {
                survivors[i] = parents[k];
                parents[k] = nullptr;
            }
        }
        for (auto *ind : parents) if (ind) p.FreeSubpopIndividual(ind);
        parents.swap(survivors);
        for (int i=0;i<size;++i) {
            const auto &a = cohort[i];
            int age = tick-a.member.birth;
            if (!parents[i]) {
                auto *child = p.NewSubpopIndividual(i,sexAt(i),age,
                                                   a.member.fitness,a.member.meanParentAge);
                for (int j=0;j<2;++j) child->AddHaplosomeAtIndex(chr.NewHaplosome_NONNULL(child,j),j);
                parents[i] = child;
            }
            auto *ind = parents[i];
            if (history.length) restoreFamily(*ind,i,a.member.node);
            ind->index_ = i;
            ind->age_ = age;
            ind->migrant_ = false;
            ind->fitness_scaling_ = 1.;
            ind->spatial_x_ = a.point.x;
            ind->spatial_y_ = a.point.y;
            // Pure neutral fitness does not demand a phenotype. Preserve
            // the original cache (or a newborn's unevaluated NaN).
            if (!latent) ind->trait_info_[0].phenotype_ = a.member.phenotype;
            ind->cached_fitness_UNSAFE_ = a.member.fitness;
            for (int j=0;j<2;++j) {
                auto r = a.copies[j];
                auto &run = runs[r.full ? r.start : -1];
                if (!run) {
                    run = MutationRun::NewMutationRun_LOCKED(context);
                    if (r.full) run->emplace_back_bulk(raw.data()+r.start,r.full);
                }
                ind->haplosomes_[j]->mutruns_[0] = run;
            }
        }
        p.cached_parent_individuals_value_.reset();
        p.parent_subpop_size_ = size;
        if (grid.females>=0) p.parent_first_male_index_ = grid.females;
        auto &pop = p.population_;
        tallyArena().reset();
        pop.TallyMutationRunReferencesForPopulationForChromosome(&chr);
        pop.FreeUnusedMutationRuns();
        pop.InvalidateMutationReferencesCache();
        if (trace) std::fprintf(stderr,"SPATIAL_RESTORE %d %d %d\n",tick,steps,size);
        sub = nullptr;
    }

    // PCG64 supplies sex and strand bit refills, gamete edits and
    // the displacement pair. Preserve this order,
    // including all rejection draws and empty neighborhoods.
    int draws(Schedule &plan,int tick) {
        TreeClock timer("spatial_draws");
        auto &p = *sub;
        auto &chr = *p.species_.Chromosomes()[0];
        auto &block = *p.population_.mutation_block_;
        auto *rng = EIDOS_STATE_RNG(0);
        auto *gsl = EIDOS_GSL_RNG(0);
        auto *births = birthBuffer(size);
        const auto sex = IndividualSex::kHermaphrodite;
        added.clear();
        cuts.clear();
        edits.clear();
        auto mutation = [&](int j,std::pair<slim_position_t,GenomicElement *> position,MutationType *type=nullptr) {
            if (wfPool().active()) {
                if (!type) type = position.second->genomic_element_type_ptr_->DrawMutationType();
                added.push_back(resident_pool::reserve(&block,tick,j,int(position.first),type));
                return;
            }
            int id;
            if (type) {
                // CUDA already consumed the GSL alias draw. Keep SLiM's
                // allocation, effect-size distribution and ID sequence.
                id = block.NewMutationFromBlock();
                new (block.mutation_buffer_+id) Mutation(type,chr.Index(),position.first,p.subpopulation_id_,tick,-1);
            } else id = chr.DrawNewMutation(position,p.subpopulation_id_,tick);
            added.push_back({j,id,effect(block,id)});
            chr.MutationRegistryAdd_PARALLEL(block.mutation_buffer_+id,true);
        };
        auto change = [&](int j,int muts,int cross) {
            WFEdit op{j,int(cuts.size()),0,int(added.size()),0,0};
            if (cross) {
                coordinates.clear();
                chr._DrawCrossoverBreakpoints(sex,cross,coordinates);
                op.cuts = int(coordinates.size());
                for (auto cut : coordinates) cuts.push_back(int(cut));
            }
            if (muts) {
                positions.clear();
                op.mutations = chr.DrawSortedUniquedMutationPositions(muts,sex,positions);
                for (int i=0;i<op.mutations;++i) mutation(j,positions[i]);
            }
            edits.push_back(op);
        };
        auto gamete = [&](int j,int parent) {
            int strand = Eidos_RandomBool(rng);
            int muts, cross;
            chr.DrawMutationAndBreakpointCounts(sex,&muts,&cross);
            if (muts || cross) change(j,muts,cross);
            return 2*parent+strand;
        };
        int count = std::max(0,scheduled);
        deviceOrder = scheduled>=0;
        drawPlan = {};
        drawPlan.remaining = -1;
        drawPlan.sigma = plan.mating.sd;
        drawPlan.sonSigma = plan.mating.sonSD;
        const int *order = nullptr;
        if (!deviceOrder && p.species_.RandomizingCallbackOrder()) {
            TreeClock timerOrder("spatial_shuffle");
            deviceOrder = parallelOrder() && deviceShuffle(plan,count);
            if (!deviceOrder) {
                syncShuffle();
                order = p.species_.BorrowShuffleBuffer(size);
            }
        }
        if (!deviceOrder) for (int k=0;k<size;++k) {
            int i = order ? order[k] : k;
            int j = plan.neighbors[i].nearest;
            if (j<0) continue;
            if (sparse) {
                births[count++] = {0.,0.,2*i,2*j,false};
                continue;
            }
            bool male = plan.sexual && Eidos_RandomBool(rng);
            int a = gamete(2*count,i);
            int b = gamete(2*count+1,j);
            // GSL applies the scale after acceptance. Even on the dense
            // draw path the GPU chooses the child's scale and position.
            double x = gsl_ran_gaussian_ziggurat(gsl,1.);
            double y = gsl_ran_gaussian_ziggurat(gsl,1.);
            births[count++] = {x,y,a,b,male};
        }
        if (order) p.species_.ReturnShuffleBuffer();
        if (sparse && count) {
            TreeClock scan("spatial_scan");
#include "gpu/spatial/spatial_draws.inc"
        }
        return count;
    }
    // In nonWF a fixed allele normally remains in the haplosomes.
    // Only conversions to substitutions require SLiM's registry code.
    bool willSubstitute(const Result &result,const int *registry,int length) const {
        if (!result.summary.fixed) return false;
        auto &cache = wfPool();
        auto *block = sub->population_.mutation_block_->mutation_buffer_;
        for (int i=0;i<length;i+=32) {
            for (unsigned mask=result.fixed[i/32];mask;mask&=mask-1) {
                int id = registry[i+__builtin_ctz(mask)];
                auto *type = cache.reserved(id) ? cache.entries[id].type : block[id].mutation_type_ptr_;
                if (type->convert_to_substitution_) return true;
            }
        }
        return false;
    }
    bool advance(Schedule &plan,int tick) {
        if (!active() && !start(plan,tick)) return false;
        auto &p = *sub;
        auto &species = p.species_;
        auto &chr = *species.Chromosomes()[0];
        auto &pop = p.population_;
        auto &rng = EIDOS_64BIT_RNG(0);
        prepared=false;
        int births = bounded ? weightedDraws(plan) : draws(plan,tick);
        int breaks = prepared ? packedCuts : int(cuts.size());
        int candidates = size+births;
        if (plan.label)
            SLIM_OUTSTREAM << plan.label->token_->token_string_ << tick << " " << candidates << std::endl;
        int length;
        if (wfPool().active()) resident_pool::registerBirths(added);
        auto *registry = registryFor(chr,length);
        int slots = pop.mutation_block_->last_used_index_+1;
        if (history.length) birthNodes(births);
        auto competition = (plan.sexual || bounded) ? plan.densityGrid : grid;
        competition.females = grid.females;
        Demography d{tick,size,births,plan.capacity,plan.area,competition,PairEngine(rng).checkpoint(),history,drawPlan,deviceOrder,allowSubstitutions,bounded,prepared,species.PedigreesEnabledByUser(),selectedSite,plan.landscape.surface};
        Result result;
        {
            TreeClock timer("spatial_device");
            result=evolve(d,slots,registry,length,edits.data(),int(edits.size()),cuts.data(),breaks,
                              added.data(),int(added.size()),shifts.data());
        }
        if (trace) {
            if (bounded) std::fprintf(stderr,"SPATIAL_BOUNDED %d %d %d\n",tick,size,births);
            std::fprintf(stderr,"SPATIAL_MATING %d %d %d\n",tick,size,births);
            std::fprintf(stderr,"SPATIAL_GRID counts %d\n",candidates);
            std::fprintf(stderr,"FITNESS_BATCH %d %d %d\n",tick,candidates,births);
            std::fprintf(stderr,"SPATIAL_STEP %d %d %d %d %d %d %d\n",tick,size,births,
                         result.summary.survivors,result.summary.draws,int(added.size()),breaks);
            if (plan.sexual)
                std::fprintf(stderr,"SPATIAL_SEX %d %d %d %d %d %d\n",tick,grid.females,
                             result.summary.candidateFemales-grid.females,result.summary.females,
                             int(sparse),int(deviceOrder));
        }
        stats=result.summary;
        if (landscape.map) plan.landscape.report(species.Cycle(),candidates,stats.habitat);
        if (plan.model.maturation) {
            levels.advance(plan.landscape.surface);
            densityID=plan.model.neighbors->SymbolTableEntry().first;
        }
        deceased=candidates-stats.survivors;
        deceasedFemales=plan.sexual ? stats.candidateFemales-stats.females : 0;
        bool convert = willSubstitute(result,registry,length);
        rng.advance(result.summary.draws);
        if (plan.mating.countWraps) p.tag_value_ += result.summary.wrapped;
        size = result.summary.survivors;
        if (plan.sexual) grid.females = result.summary.females;
        ++steps;
        if (bounded && prepared && plan.model.maturation && plan.model.deferParents && size>=2) {
            TreeClock timer("spatial_prefetch_broods");
            deviceBroods(plan,true);
        }
        // While the CPU records mutations and retires extinct alleles,
        // the GPU can search the new cohort without touching either RNG.
        if (deviceOrder && !convert && size>=2 && size<(1<<22) &&
            !std::getenv("SLIM_GPU_NO_SPATIAL_PREFETCH")) {
            TreeClock timer("spatial_prefetch");
            enqueue(nullptr);
        }
        if (history.length) {
            if (history.mutations && !added.empty()) birthStates(result.stacks);
            history.nodes += 2*births;
            history.edges += 2*births+breaks;
        }
        species.has_recalculated_fitness_ = false;
        species.all_trait_values_NAN_ = false;
        species.community_.InvalidateInteractionsForSpecies(&species);
        pop.InvalidateMutationReferencesCache();
        chr.total_haplosome_count_ = chr.tallied_haplosome_count_ = 2*size;
        {
            TreeClock timer("spatial_registry");
            if (convert || !size || (selectedSite>=0 && !stats.copies)) {
                // Substitutions also edit the surviving runs. Return those
                // to SLiM before it processes the fixation.
                restore(tick);
                pop.MaintainMutationRegistry();
            } else if (wfPool().active()) {
                resident_pool::retire(chr,pop.mutation_block_,result.removed,history.mutations);
            } else {
                // Reuse the stock swap/pop traversal and object release
                // code. Only zero-copy alleles are present in this mask.
                auto &scan = generationLoop();
                scan.removed = result.removed;
                scan.retiring = 1;
                pop.RemoveAllFixedMutations();
                scan.retiring = 0;
                scan.removed = nullptr;
            }
        }
        if (active() && !treeSimplifyFits(history.nodes,history.edges,0,true)) restore(tick);
        if (active() && result.summary.arena.used>compactAt) {
            TreeClock timer("spatial_compact");
            int used;
            if (!compactRuns(size,used)) restore(tick);
            else {
                compactAt = std::max(1<<25,2*used);
                if (trace) std::fprintf(stderr,"SPATIAL_COMPACT %d %d %d\n",tick,result.summary.arena.used,used);
            }
        }
        return true;
    }
};
inline Residents &residents() { static Residents s; return s; }
bool cohortActive() { return residents().active(); }
uint64_t recordedRows(const tsk_table_collection_t &t) { return residents().rows(t); }
bool exportTree(Species &sp,tsk_table_collection_t &t,bool simplify,slim_gpu::TreeTransfer *transfer) {
    auto &state = residents();
    if (!state.active() || &state.sub->species_!=&sp || !state.history.length) return false;
    if (!simplify && !state.rawExportable()) return false;
    if (simplify || state.history.edges<(1<<20) || std::getenv("SLIM_GPU_CHECK_TREES"))
        transfer=nullptr;
    state.output(t,!simplify,transfer);
    return true;
}
bool trySimplify(Species &sp) {
    auto &state = residents();
    if (!state.active() || &state.sub->species_!=&sp || !state.history.length) return false;
    if (state.simplify(sp)) return true;
    state.restore(sp.community_.Tick());
    return false;
}
}
