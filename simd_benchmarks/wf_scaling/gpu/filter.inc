// One run per haplosome. Reuse full lists from the tally arena.
auto &all = tallyArena();
if (arenaCapacity()-all.offset < Batch::maxEntries) flatGeneration().flush();
all.begin(Batch::maxEntries);
arena.reset();
filteredRuns = 0;
auto &plan = inheritance();
const int tick = species->community_.Tick();
if (mapEnabled() && !species->UserWantsMutrunExperiments() &&
    species->community_.AllSpecies().size() == 1 &&
    species->community_.CycleStage() == SLiMCycleStage::kWFStage6CalculateFitness &&
    species->population_.subpops_.size() == 1)
    map = tick & 1;
const int size = 2*individuals_count;
const bool reuse = map >= 0 && plan.tick == tick-1 && plan.generation == all.generation &&
                   plan.recorded == size;
// Parent indices remain in device slots until fitness. On invalidation
// rebuild every slot instead of consuming a stale partial patch list.
if (reuse && plan.deviceSources) patchCount = plan.patches;
if (!reuse) {
    flatGeneration().flush();
    plan.longest = 0;
}
if (directBatch && !flatGeneration().direct) return false;
plan.tick = -1;
plan.active = plan.deviceSources = false;
plan.recorded = 0;
if (!directBatch) for (int i=0; i<individuals_count; ++i) {
    if (!f_force_recalc && !recalc_decisions[i]) { flatGeneration().flush(); all.reset(); return false; }
    batch->initial[i] = individuals_buffer[i]->trait_info_[trait_index].phenotype_;
}
// Direct inheritance uses a parent haplosome index. The high bit tags a
// fresh range for a changed gamete or a full rebuild after invalidation.
if (reuse) {
    if (patchCount < 0) std::memcpy(batch->slots, plan.sources, size*sizeof(HaploIndex));
    arena.hits += size-plan.patches;
}
if (early) {
    if (!reuse || patchCount < 0) std::abort();
    filteredRuns = patchCount;
    arena.misses += patchCount;
} else for (int k=0; k<(reuse ? plan.patches : size); ++k) {
    int j = reuse ? plan.changed[k] : k;
    auto *h = individuals_buffer[j/2]->haplosomes_[j%2];
    if (h->mutrun_count_ != 1) { flatGeneration().flush(); all.reset(); return false; }
    auto *flat = flatGeneration().runs;
    const MutationRun *run = flat ? reinterpret_cast<const MutationRun *>(flat[j]) : h->mutruns_[0];
    if (uint32_t(run->gpu_selected_ >> 32) != arena.generation) {
        int startIndex = run->gpu_all_ & deviceOnly ? int(uint32_t(run->gpu_all_)) :
            all.append(run->gpu_all_, run->begin_pointer_const(), run->size(),
                       batch->ids, Batch::maxEntries);
        if (startIndex < 0) { flatGeneration().flush(); all.reset(); return false; }
        run->gpu_selected_ = (uint64_t(arena.generation) << 32) | uint32_t(filteredRuns);
        if (tokensEnabled()) batch->fresh[filteredRuns] = reinterpret_cast<uintptr_t>(run);
        int length = runLength(run);
        plan.longest = std::max(plan.longest,length);
        batch->ranges[filteredRuns++] = {startIndex, length};
        ++arena.misses;
    } else ++arena.hits;
    HaploIndex slot = HaploIndex(run->gpu_selected_) | (map >= 0 ? freshBit : 0u);
    if (patchCount >= 0) batch->patches[k] = {HaploIndex(j), slot};
    else batch->slots[j] = slot;
}
used = all.used;
if (map >= 0) {
    plan.tick = tick;
    plan.generation = all.generation;
    static uint64_t batchesMapped = 0, inherited = 0;
    if (reuse) inherited += size-plan.patches;
    if (++batchesMapped % 400 == 0)
        std::cerr << "MAPPED " << batchesMapped << " " << inherited << std::endl;
}
