// All live full ranges have just been committed by tally. Submit fitness
// while the host processes counts. Scripts, fixation and rollover drain
// this work and discard the result via FlatGeneration::flush().
#ifndef SLIM_GPU_TIMING
auto &view = flatGeneration();
auto &plan = inheritance();
static const bool overlap = std::getenv("SLIM_GPU_OVERLAP") != nullptr;
if (overlap && view.unitChildren && !view.pending && plan.deviceSources &&
    plan.tick == community_.Tick()-1 && plan.generation == arena.generation &&
    plan.recorded == Inheritance::size && arenaCapacity()-arena.offset >= Batch::maxEntries) {
    auto *batch = getBatch();
    int count;
    const auto *registry = chromosome->MutationRegistry(&count);
    // The last fitness table is still current for all inherited IDs.
    // Mutation creation appends to the registry before removal starts.
    for (int k=view.previousCount; k<count; ++k) {
        int id = registry[k];
        auto *m = mutation_block->mutation_buffer_+id;
        const auto &t = mutation_block->TraitInfoForIndex(id)[0];
        batch->entries[id] = {int(m->position_), m->is_neutral_for_all_traits_ ? -1 : id,
                              t.heterozygous_effect_, t.homozygous_effect_};
    }
    for (int k=0; k<plan.patches; ++k) {
        int j = plan.changed[k];
        auto *run = reinterpret_cast<const MutationRun *>(view.runs[j]);
        int length = runLength(run);
        plan.longest = std::max(plan.longest,length);
        batch->ranges[k] = {length ? int(uint32_t(run->gpu_all_)) : 0, length};
        batch->fresh[k] = view.runs[j];
        batch->patches[k] = {HaploIndex(j), HaploIndex(freshBit | k)};
    }
    runBatch(Batch::maxN, 1, entries, 0, arena.offset, plan.patches,
             community_.Tick() & 1, true, plan.patches, true, true);
    view.pending = true;
}
#endif
