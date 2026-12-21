// Included inside the diploid chromosome case of DemandPhenotype_SUBPOP.
// This is a benchmark for the WF model in this folder, not a general backend.
if (std::getenv("SLIM_GPU") && individuals_count == Batch::maxN &&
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
        const int runs = individuals_buffer[0]->haplosomes_[0]->mutrun_count_;
        const bool filter = filterEnabled();
        if (filter && runs != 1) return false;
        if (runs < 1 || runs > Batch::maxRuns) return false;
        static constexpr unsigned slots = 1u << 15;
        struct Slot { const MutationRun *key; int start, end; };
        static Slot cache[slots];
        static RunArena arena;
#ifdef SLIM_GPU_RUN_CACHE
        const bool persist = std::getenv("SLIM_GPU_PERSIST") != nullptr;
#else
        const bool persist = false;
#endif
        if (!persist) std::fill_n(cache, slots, Slot{});
        Batch *batch = getBatch();
        auto *block = species->SpeciesMutationBlock();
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
            if (++earlyCount % 100 == 0) std::cerr << "EARLY_GPU " << earlyCount << std::endl;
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
#include "filter.inc"
        } else
#endif
        {
            for (int i=0; i<individuals_count; ++i) {
                if (!f_force_recalc && !recalc_decisions[i]) { arena.reset(); return false; }
                auto *ind = individuals_buffer[i];
                batch->initial[i] = ind->trait_info_[trait_index].phenotype_;
                for (int side=0; side<2; ++side) {
                    auto *h = ind->haplosomes_[side];
                    if (h->mutrun_count_ != runs) { arena.reset(); return false; }
                    for (int r=0; r<runs; ++r) {
                        auto *run = h->mutruns_[r];
                        auto &pair = batch->pairs[r*individuals_count+i];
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
        const double *out = early ? ready : runBatch(individuals_count, runs, tableSize, used, filter ? tallyArena().offset : arena.offset, filteredRuns, map, tokensEnabled(), patchCount, directBatch);
        if (filter) tallyArena().commit();
        if (persist) arena.commit();
        const auto copied = Clock::now();
        const bool verify = std::getenv("SLIM_GPU_VERIFY") != nullptr;
#ifdef SLIM_GPU_RUN_CACHE
        if (verify) flatGeneration().flush();
        if (verify && map >= 0) {
            for (int j=0; j<2*individuals_count; ++j) {
                auto *run = individuals_buffer[j/2]->haplosomes_[j%2]->mutruns_[0];
                if (run->size() && uint32_t(run->gpu_all_ >> 32) != tallyArena().generation)
                    std::abort();
                batch->ranges[j] = {int(uint32_t(run->gpu_all_)), run->size()};
            }
            verifyMap(map, batch->ranges);
        }
#endif
        if (directBatch) {
            flatGeneration().fitness = out;
            static uint64_t directCount = 0;
            if (++directCount % 100 == 0) std::cerr << "DIRECT " << directCount << std::endl;
        } else for (int i=0; i<individuals_count; ++i) {
            auto *ind = individuals_buffer[i];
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
        static uint64_t batches = 0;
        static double packing = 0, transfer = 0, scatter = 0;
        static uint64_t bytes = 0, hits = 0, misses = 0;
        // Exclude the initial CUDA context setup from steady-state measurements.
        if (batches) {
            hits += arena.hits; misses += arena.misses;
            packing += std::chrono::duration<double>(packed-start).count();
            transfer += std::chrono::duration<double>(copied-packed).count();
            scatter += std::chrono::duration<double>(Clock::now()-copied).count();
            bytes += used*sizeof(int)+tableSize*sizeof(Entry)+individuals_count*(directBatch ? 1 : 2)*sizeof(double) +
                     (filter ? filteredRuns*(sizeof(Range)+(tokensEnabled() && map >= 0 ? sizeof(uintptr_t) : 0))+
                               (patchCount >= 0 ? patchCount*sizeof(Patch) : 2*individuals_count*sizeof(HaploIndex)) : runs*individuals_count*sizeof(Pair));
        }
        if (persist && verify && batches && batches % 400 == 0)
            std::cerr << "FIT_ARENA " << batches << " " << arena.generation << std::endl;
        if (persist && batches && batches % 400 == 0)
            std::cerr << "RESIDENT " << batches << " " << hits << " " << misses << std::endl;
        if (batches && batches % 400 == 0)
            std::cerr << "COST " << batches << " " << packing << " " << transfer << " "
                      << scatter << " " << bytes << std::endl;
        ++generationLoop().ordinary;
        if (++batches == 1 || batches % 100 == 0)
            std::cerr << "GPU " << batches << " tick " << species->community_.Tick()
                      << " entries " << used << " runs " << runs << std::endl;
        return true;
    };
    if (tryBatch()) break;
    if (std::getenv("SLIM_GPU_TRACE_FALLBACK")) {
        static bool reported = false;
        if (!reported) {
            auto *block = species->SpeciesMutationBlock();
            std::cerr << "FITNESS_DECLINED " << species->community_.Tick() << " high_water "
                      << block->last_used_index_ << " runs " << individuals_buffer[0]->haplosomes_[0]->mutrun_count_
                      << " direct " << directBatch << std::endl;
            reported = true;
        }
    }
}
// A declined GPU batch must restore the conventional representation
// before the stock diploid loop inspects haplosomes.
flatGeneration().flush();
if (directBatch)
    for (int i=0; i<individuals_count; ++i)
        individuals_buffer[i]->trait_info_[trait_index].phenotype_ = 1.0;
