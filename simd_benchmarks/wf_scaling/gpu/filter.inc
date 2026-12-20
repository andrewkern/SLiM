// One run per haplosome. Reuse full ID lists from the tally arena and append
// any replacements created by fixation removal since the tally.
auto &all = tallyArena();
all.begin(Batch::maxEntries);
arena.reset();  // selected handles here are dense, batch-local run ordinals
filteredRuns = 0;
for (int i=0; i<individuals_count; ++i) {
    if (!f_force_recalc && !recalc_decisions[i]) { all.reset(); return false; }
    auto *ind = individuals_buffer[i];
    batch->initial[i] = ind->trait_info_[trait_index].phenotype_;
    for (int side=0; side<2; ++side) {
        auto *h = ind->haplosomes_[side];
        if (h->mutrun_count_ != 1) { all.reset(); return false; }
        const MutationRun *run = h->mutruns_[0];
        if (uint32_t(run->gpu_selected_ >> 32) != arena.generation) {
            int startIndex = all.append(run->gpu_all_, run->begin_pointer_const(), run->size(),
                                        batch->ids, Batch::maxEntries);
            if (startIndex < 0) { all.reset(); return false; }
            run->gpu_selected_ = (uint64_t(arena.generation) << 32) | uint32_t(filteredRuns);
            batch->ranges[filteredRuns++] = {startIndex, run->size()};
            ++arena.misses;
        } else {
            ++arena.hits;
        }
        batch->slots[2*i+side] = uint16_t(run->gpu_selected_);
    }
}
used = all.used;
