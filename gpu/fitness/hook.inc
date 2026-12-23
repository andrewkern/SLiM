// Included inside the diploid chromosome case of DemandPhenotype_SUBPOP.
// A fitness batch is sized by this call, including nonWF newborns.
if (slim_gpu::runtime.enabled && individuals_count > 0 && individuals_count <= (INT32_MAX-255)/2 &&
    chromosome->Type() == ChromosomeType::kA_DiploidAutosome &&
    species->Chromosomes().size() == 1 && traits.size() == 1 &&
    traitType == TraitType::kMultiplicative && !trait->is_pure_independent_dominance_now_ &&
    ((!filterEnabled() && species->current_trait_calculation_regime_DIPLOID_ == TraitCalculationRegime::kNoActiveCallbacks) ||
     (filterEnabled() && species->current_trait_calculation_regime_DIPLOID_ == TraitCalculationRegime::kAllNonNeutralNoIndDomCaches)) &&
    subpop_per_trait_mutationEffect_callbacks.empty()) {
    auto tryBatch = [&]() -> bool {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        static_assert(sizeof(slim_phenotype_t) == sizeof(double), "Requires double phenotypes");
        // The nonWF population includes survivors with cached phenotypes.
        // Leave those individuals untouched. Newborns usually form a dense
        // suffix, but a script may have invalidated any subset of adults.
        Individual **active = individuals_buffer;
        int activeCount = individuals_count;
        if (!f_force_recalc) {
            if (trait_indices_count != 1) return false;
            auto first = std::find(recalc_decisions.begin(),recalc_decisions.end(),true);
            if (first==recalc_decisions.end()) return true;
            int offset = int(first-recalc_decisions.begin());
            if (std::find(first,recalc_decisions.end(),false)==recalc_decisions.end()) {
                active += offset;
                activeCount -= offset;
            } else {
                static std::vector<Individual *> selected;
                selected.clear();
                for (int i=offset;i<individuals_count;++i)
                    if (recalc_decisions[i]) selected.push_back(individuals_buffer[i]);
                active = selected.data();
                activeCount = int(selected.size());
            }
        }
        const int runs = active[0]->haplosomes_[0]->mutrun_count_;
        const bool filter = filterEnabled();
        auto *block = species->SpeciesMutationBlock();
        if (filter && !directBatch && !flatGeneration().runs && loopRequested() &&
            (runs>1 || block->last_used_index_>=Batch::maxIDs) &&
            species->community_.CycleStage()==SLiMCycleStage::kWFStage6CalculateFitness) {
#include "gpu/fitness/snapshot.inc"
        }
        if (filter && runs != 1) return false;
        if (runs < 1 || runs > Batch::maxRuns) return false;
        static constexpr unsigned slots = 1u << 15;
        struct Slot { const MutationRun *key; int start, end; };
        static Slot cache[slots];
        static RunArena arena;
#ifdef SLIM_GPU_RUN_CACHE
        const bool persist = slim_gpu::runtime.use("SLIM_GPU_PERSIST");
#else
        const bool persist = false;
#endif
        if (!persist) std::fill_n(cache, slots, Slot{});
        if (!filter && activeCount > INT32_MAX/runs) return false;
#ifdef SLIM_GPU_RUN_CACHE
        // Only a complete, ordered WF cohort can seed a parent map.
        // Drain old owners before publishing the new width or growing
        // buffers. A partial demand is always a standalone batch.
        // Virtual tree nodes and edge offsets use signed 32-bit indices.
        // Leave room for a full window and both strands at a crossover.
        const bool seedWF = filter && activeCount == individuals_count &&
            activeCount <= INT32_MAX/(4*windowGenerations) &&
            mapEnabled() && (!species->UserWantsMutrunExperiments() ||
                             (species->SexEnabled() && loopRequested())) &&
            species->community_.AllSpecies().size() == 1 &&
            species->community_.CycleStage() == SLiMCycleStage::kWFStage6CalculateFitness &&
            species->population_.subpops_.size() == 1;
        if (seedWF && wfN()!=activeCount) {
            generationLoop().flush();
            treeWindow().flush();
            auto &old = inheritance();
            old.invalidate();
            old.size = 2*activeCount;
            old.sources.resize(old.size);
            old.changed.resize(old.size);
            parentState().packed = false;
        }
#endif
        Batch *batch = getBatch(activeCount, filter ? 0 : activeCount*runs);
        auto count = species->IndependentDominanceCacheCount();
        // The registry is complete at the WF fitness stage in this benchmark.
        // Refresh it once per generation, including changed effects and reused IDs.
        if (block->last_used_index_ >= Batch::maxIDs) return false;
        const int tableSize = block->last_used_index_ + 1;
        const bool early = directBatch && flatGeneration().pending;
        const double *ready = nullptr;
        if (early) {
            ready = finishFitness();
            flatGeneration().pending = false;
            static int earlyCount = 0;
            if (slim_gpu::runtime.reports && ++earlyCount % 100 == 0)
                std::cerr << "EARLY_GPU " << earlyCount << std::endl;
        }
        int mutations;
        const auto *registry = chromosome->MutationRegistry(&mutations);
        if (!early) for (int m=0; m<mutations; ++m) {
            const auto id = registry[m];
            const auto pos = block->mutation_buffer_[id].position_;
            if (pos > INT32_MAX) return false;
            const auto &t = block->TraitInfoForIndex(id)[trait_index];
            batch->entries[id] = {int(pos), filter && block->mutation_buffer_[id].is_neutral_for_all_traits_ ? -1 : id, t.heterozygous_effect_, t.homozygous_effect_};
        }
#ifdef SLIM_GPU_TIMING
        fitnessTimers().registry += std::chrono::duration<double>(Clock::now()-start).count();
#endif
        arena.begin(Batch::maxEntries);
        int used = 0, filteredRuns = -1, map = -1, patchCount = -1;
#ifdef SLIM_GPU_RUN_CACHE
        if (filter) {
#include "gpu/fitness/filter.inc"
        } else
#endif
        {
            for (int i=0; i<activeCount; ++i) {
                auto *ind = active[i];
                batch->initial[i] = ind->trait_info_[trait_index].phenotype_;
                for (int side=0; side<2; ++side) {
                    auto *h = ind->haplosomes_[side];
                    if (h->mutrun_count_ != runs) { arena.reset(); return false; }
                    for (int r=0; r<runs; ++r) {
                        auto *run = h->mutruns_[r];
                        auto &pair = batch->pairs[r*activeCount+i];
#ifdef SLIM_GPU_RUN_CACHE
                        if (persist) {
                            const MutationIndex *p, *end;
                            run->beginend_nonneutral_pointers(&p, &end, count);
                            int first = arena.append(run->gpu_selected_, p, end-p, batch->ids, Batch::maxEntries);
                            if (first < 0) { arena.reset(); return false; }
                            pair.start[side] = first;
                            pair.end[side] = first + int(end-p);
                            continue;
                        }
#endif
                        // Direct-mapped cache. A collision only costs an extra copy.
                        unsigned hash = (reinterpret_cast<uintptr_t>(run) >> 4) * 2654435761u;
                        Slot &slot = cache[hash >> 17];
                        if (slot.key != run) {
                            const MutationIndex *p, *end;
                            run->beginend_nonneutral_pointers(&p, &end, count);
                            if (end-p > Batch::maxEntries-used) return false;
                            slot = {run, used, used+int(end-p)};
                            std::memcpy(batch->ids+used, p, (end-p)*sizeof(MutationIndex));
                            used += end-p;
                        }
                        pair.start[side] = slot.start;
                        pair.end[side] = slot.end;
                    }
                }
            }
            if (persist) used = arena.used;
        }
        const auto packed = Clock::now();
        const double *out = early ? ready : runBatch(activeCount, runs, tableSize, used, filter ? tallyArena().offset : arena.offset, filteredRuns, map, tokensEnabled(), patchCount, directBatch);
        if (filter) tallyArena().commit();
        if (persist) arena.commit();
        const auto copied = Clock::now();
        const bool verify = std::getenv("SLIM_GPU_VERIFY") != nullptr;
#ifdef SLIM_GPU_RUN_CACHE
        if (verify) flatGeneration().flush();
        if (verify && map >= 0) {
            for (int j=0; j<2*activeCount; ++j) {
                auto *run = active[j/2]->haplosomes_[j%2]->mutruns_[0];
                if (run->size() && uint32_t(run->gpu_all_ >> 32) != tallyArena().generation)
                    std::abort();
                batch->ranges[j] = {int(uint32_t(run->gpu_all_)), run->size()};
            }
            verifyMap(activeCount, map, batch->ranges);
        }
#endif
        if (directBatch) {
            flatGeneration().fitness = out;
            static uint64_t directCount = 0;
            if (slim_gpu::runtime.reports && ++directCount % 100 == 0)
                std::cerr << "DIRECT " << directCount << std::endl;
        } else for (int i=0; i<activeCount; ++i) {
            auto *ind = active[i];
            if (verify) {
                (ind->*IncorporateEffects_Diploid_TEMPLATED)(species, ind->haplosomes_[0],
                    ind->haplosomes_[1], trait, subpop_per_trait_mutationEffect_callbacks);
                if (std::memcmp(&out[i], &ind->trait_info_[trait_index].phenotype_, sizeof(double))) {
                    std::cerr << "GPU mismatch at " << species->community_.Tick() << " index " << i << std::endl;
                    std::abort();
                }
            }
            ind->trait_info_[trait_index].phenotype_ = out[i];
        }
        ++generationLoop().ordinary;
        if (!slim_gpu::runtime.reports) return true;
        static uint64_t batches = 0;
        static double packing = 0, transfer = 0, scatter = 0;
        static uint64_t bytes = 0, hits = 0, misses = 0;
        static unsigned epoch = 0;
        if (epoch!=replicateEpoch()) {
            epoch = replicateEpoch();
            batches = bytes = hits = misses = 0;
            packing = transfer = scatter = 0;
        }
        // Exclude the initial CUDA context setup from steady-state measurements.
        if (batches) {
            hits += arena.hits; misses += arena.misses;
            packing += std::chrono::duration<double>(packed-start).count();
            transfer += std::chrono::duration<double>(copied-packed).count();
            scatter += std::chrono::duration<double>(Clock::now()-copied).count();
            bytes += used*sizeof(int)+tableSize*sizeof(Entry)+activeCount*(directBatch ? 1 : 2)*sizeof(double) +
                     (filter ? filteredRuns*(sizeof(Range)+(tokensEnabled() && map >= 0 ? sizeof(uintptr_t) : 0))+
                               (patchCount >= 0 ? patchCount*sizeof(Patch) : 2*activeCount*sizeof(HaploIndex)) : runs*activeCount*sizeof(Pair));
        }
        if (persist && verify && batches && batches % 400 == 0)
            std::cerr << "FIT_ARENA " << batches << " " << arena.generation << std::endl;
        if (persist && batches && batches % 400 == 0)
            std::cerr << "RESIDENT " << batches << " " << hits << " " << misses << std::endl;
        if (batches && batches % 400 == 0)
            std::cerr << "COST " << batches << " " << packing << " " << transfer << " "
                      << scatter << " " << bytes << std::endl;
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::cerr << "FITNESS_BATCH " << species->community_.Tick() << " " << individuals_count << " " << activeCount << std::endl;
        if (++batches == 1 || batches % 100 == 0)
            std::cerr << "GPU " << batches << " tick " << species->community_.Tick()
                      << " entries " << used << " runs " << runs << std::endl;
        return true;
    };
    if (tryBatch()) break;
    if (std::getenv("SLIM_GPU_TRACE_FALLBACK")) {
        static unsigned reported = ~0u;
        if (reported!=replicateEpoch()) {
            auto *block = species->SpeciesMutationBlock();
            std::cerr << "FITNESS_DECLINED " << species->community_.Tick() << " high_water "
                      << block->last_used_index_ << " runs " << individuals_buffer[0]->haplosomes_[0]->mutrun_count_
                      << " direct " << directBatch << std::endl;
            reported = replicateEpoch();
        }
    }
}
// A declined GPU batch must restore the conventional representation
// before the stock diploid loop inspects haplosomes.
flatGeneration().flush();
if (directBatch)
    for (int i=0; i<individuals_count; ++i)
        individuals_buffer[i]->trait_info_[trait_index].phenotype_ = 1.0;
