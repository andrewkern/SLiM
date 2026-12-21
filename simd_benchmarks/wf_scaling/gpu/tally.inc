// Inside the serial full-population tally, after ZeroRefcountBlock().
static const bool traceTally = std::getenv("SLIM_GPU_TRACE_FALLBACK") != nullptr;
if (traceTally) {
    static bool over = false;
    bool exceeded = mutation_block->last_used_index_ >= Batch::maxIDs;
    if (exceeded != over || community_.Tick() % 100 == 0)
        std::cerr << "TALLY_LIMITS " << community_.Tick() << " high_water "
                  << mutation_block->last_used_index_ << " capacity " << Batch::maxIDs
                  << " registry " << chromosome->MutationRegistryRun().size()
                  << " haplosomes " << chromosome->tallied_haplosome_count_ << std::endl;
    over = exceeded;
}
if (std::getenv("SLIM_GPU_TALLY") && species_.Chromosomes().size() == 1 &&
    chromosome->Type() == ChromosomeType::kA_DiploidAutosome &&
    chromosome->tallied_haplosome_count_ == 2*Batch::maxN &&
    mutation_block->last_used_index_ >= 0 && mutation_block->last_used_index_ < Batch::maxIDs) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const int entries = mutation_block->last_used_index_+1;
    auto &pool = chromosome->ChromosomeMutationRunContextForThread(0).in_use_pool_;
    RunArena &arena = tallyArena();
    if (arenaCapacity()-arena.offset < Tally::maxEntries) flatGeneration().flush();
    arena.begin(Tally::maxEntries);
    Tally *data = getTally();
    int n = 0;
    bool valid = true;
    for (const MutationRun *run : pool) {
        if (!run->use_count() || !runLength(run)) continue;
        if (run->gpu_all_ & deviceOnly) {
            if (n == Tally::maxRuns) { valid = false; break; }
            data->runs[n++] = {int(uint32_t(run->gpu_all_)), runLength(run), int(run->use_count())};
            ++arena.hits;
            continue;
        }
        int index = arena.append(run->gpu_all_, run->begin_pointer_const(), run->size(),
                                 data->ids, Tally::maxEntries);
        if (index < 0 || n == Tally::maxRuns) { valid = false; break; }
        data->runs[n++] = {index, run->size(), int(run->use_count())};
    }
    if (!valid) {
        if (traceTally) std::cerr << "TALLY_FULL " << community_.Tick() << " " << n << " " << arena.used << std::endl;
        flatGeneration().flush();
        arena.reset();
    } else {
        const auto packed = Clock::now();
        runTally(n, entries, arena.offset, arena.used);
        arena.commit();
#include "early.inc"
        finishTally();
        const auto returned = Clock::now();
        if (std::getenv("SLIM_GPU_VERIFY")) {
            // Independent full scan of the original CPU lists, including neutral mutations.
            std::vector<int> expected(entries);
            for (const MutationRun *run : pool)
                for (int j=0; j<run->size(); ++j)
                    expected[(*run)[j]] += run->use_count();
            for (int i=0; i<entries; ++i)
                if (expected[i] != data->counts[i]) {
                    std::cerr << "Tally mismatch at tick " << community_.Tick() << " index " << i
                              << " expected " << expected[i] << " got " << data->counts[i] << std::endl;
                    std::abort();
                }
        }
        std::memcpy(refcount_block_ptr, data->counts, entries*sizeof(int));
        static uint64_t calls = 0, bytes = 0, hits = 0, misses = 0;
        static double packing = 0, device = 0;
        if (calls++) {
            packing += std::chrono::duration<double>(packed-start).count();
            device += std::chrono::duration<double>(returned-packed).count();
            bytes += n*sizeof(WeightedRun)+(entries+arena.used)*sizeof(int);
            hits += arena.hits; misses += arena.misses;
        }
        if (calls % 400 == 1 && std::getenv("SLIM_GPU_VERIFY"))
            std::cerr << "TALLY_ARENA " << calls << " " << arena.generation << std::endl;
        if (calls % 400 == 0 || calls % 400 == 1)
            std::cerr << "TALLY " << calls << " " << community_.Tick() << " " << packing << " "
                      << device << " " << bytes << " " << hits << " " << misses << std::endl;
        if (p_clock_for_mutrun_experiments)
            chromosome->StopMutationRunExperimentClock("_TallyMutationReferences_FAST_FromMutationRunUsage()");
        continue;
    }
}
flatGeneration().flush();
