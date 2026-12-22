// The two GPU loops use SLiM's own mutation slots and permanent IDs.
// Defer constructing Eidos objects until an operation can observe them.
#pragma once
namespace resident_pool {
inline void begin(Population &owner,Subpopulation *subpop,Chromosome &chr,int registered,const int *registry) {
#include "gpu/common/wf_pool_begin.inc"
}

inline WFNew reserve(MutationBlock *mutation_block_,int tick,int j,int pos,MutationType *type) {
    auto &pool = wfPool();
    int id;
    if (!pool.unused.empty()) {
        id = pool.unused.back();
        pool.unused.pop_back();
    } else {
        id = mutation_block_->NewMutationFromBlock();
        if (id>=int(pool.entries.size())) pool.entries.resize(id+1);
    }
    auto effect = type->all_neutral_DES_ ? slim_effect_t(0) : type->DrawEffectSizeForTrait(0);
    pool.entries[id] = {type,gSLiM_next_mutation_id++,pos,tick,effect,WFPool::Fresh};
    float het = std::max(0.f,1.f+type->DefaultDominanceForTrait(0)*effect);
    float hom = std::max(0.f,1.f+effect);
    return {j,id,{pos,effect==0.f ? -1 : id,het,hom}};
}

inline void registerBirths(const std::vector<WFNew> &added) {
    auto &cache = wfPool();
    for (auto &event : added) {
        cache.live.push_back(event.id);
        cache.entries[event.id].state = WFPool::Live;
    }
}
inline void retire(Chromosome &chrom,MutationBlock *mutation_block_,const uint32_t *mask,bool states) {
#include "gpu/common/wf_pool_retire.inc"
}
template<class Time>
void writeSites(tsk_table_collection_t &dest,MutationBlock *mutation_block_,bool liveOnly,Time when) {
#include "gpu/common/wf_pool_sites.inc"
}
}
