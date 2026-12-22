// Restrict deferred objects to a mixture whose optimization flags are
// fixed by the DESs alone. A registry sweep cannot reclassify the species,
// any mutation type, or its sole multiplicative trait during this stretch.
auto canDefer = [&]() {
    if (std::getenv("SLIM_GPU_EAGER_MUTATIONS") || chr.GenomicElements().size()!=1) return false;
#ifdef SLIM_KEEP_MUTTYPE_REGISTRIES
    if (owner.keeping_muttype_registries_) return false;
#endif
    auto &element = *chr.GenomicElements()[0]->genomic_element_type_ptr_;
    bool neutral = false, selected = false;
    for (auto *type : owner.species_.MutationTypes()) {
        bool used = false;
        for (size_t i=0;i<element.mutation_type_ptrs_.size();++i)
            if (element.mutation_type_ptrs_[i]==type && element.mutation_fractions_[i]>0.) used = true;
        if (!used || type->all_neutral_DES_!=type->muttype_all_neutral_mutations_) return false;
        if (type->all_neutral_DES_) neutral = true;
        else selected = true;
    }
    return neutral && selected;
};
if (canDefer()) {
    auto *mutation_block_ = owner.mutation_block_;
    auto &pool = wfPool();
    pool.entries.resize(mutation_block_->last_used_index_+1);
    if (registered) pool.live.assign(registry,registry+registered);
    chr.MutationRegistryClear();
    pool.restore = [&owner,mutation_block_,subpop]() {
        auto &cache = wfPool();
        auto &chrom = *owner.species_.Chromosomes()[0];
        for (int id : cache.unused) mutation_block_->DisposeMutationToBlock(id);
        for (int id=0;id<int(cache.entries.size());++id) {
            auto &slot = cache.entries[id];
            if (!slot.type) continue;
            auto *mutation = mutation_block_->mutation_buffer_+id;
            auto dom = slot.type->DefaultDominanceForTrait(0);
            auto hemi = slot.type->DefaultHemizygousDominanceForTrait(0);
            new (mutation) Mutation(slot.key,slot.type,chrom.Index(),slot.position,&slot.effect,&dom,&hemi,
                                    subpop->subpopulation_id_,slot.tick,-1);
            if (slot.state==WFPool::Live) mutation->state_ = MutationState::kInRegistry;
            if (slot.state==WFPool::Tracked) {
                mutation->state_ = MutationState::kLostAndRemoved;
                mutation->retained_by_treeseq_ = true;
            }
        }
        if (!cache.live.empty()) chrom.MutationRegistryRun().emplace_back_bulk(cache.live.data(),int(cache.live.size()));
    };
}
