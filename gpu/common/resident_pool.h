// The two GPU loops use SLiM's own mutation slots and permanent IDs.
// Defer constructing Eidos objects until an operation can observe them.
#pragma once
namespace resident_pool {
inline void materialize(WFPool::Event &slot,MutationBlock *mutation_block_,Chromosome &chrom,int id,int origin) {
    auto *mutation = mutation_block_->mutation_buffer_+id;
    auto dom = slot.type->DefaultDominanceForTrait(0);
    auto hemi = slot.type->DefaultHemizygousDominanceForTrait(0);
    new (mutation) Mutation(slot.key,slot.type,chrom.Index(),slot.position,&slot.effect,&dom,&hemi,
                            origin,slot.tick,-1);
    if (wfPool().slots[id]==WFPool::Live) mutation->state_ = MutationState::kInRegistry;
    if (wfPool().slots[id]==WFPool::Tracked) {
        mutation->state_ = MutationState::kLostAndRemoved;
        mutation->retained_by_treeseq_ = true;
    }
}

inline void begin(Population &owner,Subpopulation *subpop,Chromosome &chr,int registered,const int *registry) {
#include "gpu/common/wf_pool_begin.inc"
}

inline void reserveInto(WFNew &dest,MutationBlock *mutation_block_,int tick,int j,int pos,MutationType *type,
                        int origin,const slim_effect_t *preset) {
    auto &pool = wfPool();
    int id;
    if (!pool.unused.empty()) {
#if defined(__GNUC__) || defined(__clang__)
        if (preset && pool.unused.size()>8) {
            int next = pool.unused[pool.unused.size()-9];
            __builtin_prefetch(&pool.entries[next],1);
            __builtin_prefetch(&pool.slots[next],1);
        }
#endif
        id = pool.unused.back();
        pool.unused.pop_back();
    } else {
        id = mutation_block_->NewMutationFromBlock();
        if (id>=int(pool.entries.size())) pool.resize(id+1);
    }
    auto effect = preset ? *preset : type->all_neutral_DES_ ? slim_effect_t(0) : type->DrawEffectSizeForTrait(0);
    pool.entries[id] = {type,gSLiM_next_mutation_id++,pos,tick,origin,effect};
    pool.slots[id] = WFPool::Fresh;
    float het = std::max(0.f,1.f+type->DefaultDominanceForTrait(0)*effect);
    float hom = std::max(0.f,1.f+effect);
    dest = {j,id,{pos,effect==0.f ? -1 : id,het,hom}};
}

inline WFNew reserve(MutationBlock *block,int tick,int j,int pos,MutationType *type,int origin=-1) {
    WFNew dest;
    reserveInto(dest,block,tick,j,pos,type,origin,nullptr);
    return dest;
}

inline void registerBirths(const std::vector<WFNew> &added) {
    auto &cache = wfPool();
    for (auto &event : added) {
        cache.live.push_back(event.id);
        cache.slots[event.id] = WFPool::Live;
    }
}
inline void retire(Chromosome &chrom,MutationBlock *mutation_block_,const uint32_t *mask,bool states,std::vector<int> *fixed=nullptr) {
#include "gpu/common/wf_pool_retire.inc"
}
template<class Time>
void writeSites(tsk_table_collection_t &dest,MutationBlock *mutation_block_,bool liveOnly,Time when,const Chromosome *source=nullptr) {
#include "gpu/common/wf_pool_sites.inc"
}
}
