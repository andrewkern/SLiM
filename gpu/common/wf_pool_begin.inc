// A registry sweep must not reclassify the species, its mutation types
// or its sole multiplicative trait during this stretch.
auto canDefer = [&]() {
    if (std::getenv("SLIM_GPU_EAGER_MUTATIONS") || chr.GenomicElements().size()!=1) return false;
#ifdef SLIM_KEEP_MUTTYPE_REGISTRIES
    if (owner.keeping_muttype_registries_) return false;
#endif
    bool neutral = false, selected = false;
    for (auto *type : owner.species_.MutationTypes())
        if (type->all_neutral_DES_!=type->muttype_all_neutral_mutations_) return false;
    // Mirror Species::RecalculateOptimizationFlags(). A declared
    // element type counts even outside the active interval. A mutation
    // type assigned zero weight in an element does not count there.
    for (auto *element : owner.species_.GenomicElementTypes()) {
        for (size_t i=0;i<element->mutation_type_ptrs_.size();++i) {
            if (element->mutation_fractions_[i]==0.) continue;
            if (element->mutation_type_ptrs_[i]->all_neutral_DES_) neutral = true;
            else selected = true;
        }
    }
    return neutral && (selected || (generationLoop().structured && chr.overall_mutation_rate_H_>0.));
};
if (canDefer()) {
    auto *mutation_block_ = owner.mutation_block_;
    auto &pool = wfPool();
    pool.resize(mutation_block_->last_used_index_+1);
    if (registered) pool.live.assign(registry,registry+registered);
    chr.MutationRegistryClear();
    pool.restore = [&owner,mutation_block_,subpop]() {
        auto &cache = wfPool();
        auto &chrom = *owner.species_.Chromosomes()[0];
        for (int id : cache.unused) mutation_block_->DisposeMutationToBlock(id);
        for (int id=0;id<int(cache.entries.size());++id) {
            auto &slot = cache.entries[id];
            if (cache.slots[id]==WFPool::Empty) continue;
            materialize(slot,mutation_block_,chrom,id,slot.origin<0 ? subpop->subpopulation_id_ : slot.origin);
        }
        if (!cache.live.empty()) chrom.MutationRegistryRun().emplace_back_bulk(cache.live.data(),int(cache.live.size()));
    };
}
