// Preserve shared parental ranges at entry. In the no-mutation
// case, all runs are empty and no haplosome data needs to cross.
TreeClock seedTimer("wf_import");
struct Parent32 : EidosRNG_32_bit {
    explicit Parent32(const EidosRNG_32_bit &rng) : EidosRNG_32_bit(rng) {}
    uint64_t seed() const { return state_; }
};
static_assert(std::is_same<EidosRNG_32_bit,pcg32_fast>::value,"Expected PCG32 fast");
std::vector<WFRun> runs;
std::vector<int> raw;
std::vector<double> fitness;
std::vector<Entry> effects;
int longest = 0;
if (registered) {
    effects.resize(entries);
    for (int i=0;i<registered;++i) {
        int id = registry[i];
        auto &m = mutation_block_->mutation_buffer_[id];
        if (uniform && !m.is_neutral_for_all_traits_) return false;
        const auto &t = mutation_block_->TraitInfoForIndex(id)[0];
        effects[id] = {int(m.position_),m.is_neutral_for_all_traits_ ? -1 : id,
                       t.heterozygous_effect_,t.homozygous_effect_};
    }
    // Map the ordered tuple of run pointers, preserving shared
    // haplosomes without allocating an extra key for every copy.
    const int parts=chr.mutrun_count_;
    using Key=const MutationRun *const *;
    auto hash=[parts](Key key) {
        size_t value=0;
        for (int k=0;k<parts;++k) value=value*1000003+std::hash<const MutationRun *>()(key[k]);
        return value;
    };
    auto equal=[parts](Key a,Key b) { return std::equal(a,a+parts,b); };
    std::unordered_map<Key,WFRun,decltype(hash),decltype(equal)> offsets(0,hash,equal);
    runs.reserve(wfHaplosomes());
    for (auto &entry : subpops_) for (auto *ind : entry.second->parent_individuals_) {
        for (int h=0;h<2;++h) {
            Key key=ind->haplosomes_[h]->mutruns_;
            auto slot=offsets.emplace(key,WFRun{int(raw.size()),0,0});
            WFRun &range=slot.first->second;
            if (slot.second) {
                for (int k=0;k<parts;++k) {
                    int length=key[k]->size();
                    if (!length) continue;
                    if (raw.size()+length>INT32_MAX) return false;
                    auto *src=key[k]->begin_pointer_const();
                    raw.insert(raw.end(),src,src+length);
                    range.full+=length;
                }
                longest=std::max(longest,range.full);
            }
            runs.push_back(range);
            // Only the first instance filters the range. Subsequent
            // copies point at that owner until its selected count is known.
            if (!uniform && slot.second) range.selected=-int(runs.size());
        }
    }
}

if (!uniform) {
    fitness.reserve(wfN());
    for (auto &entry : subpops_) {
        const auto &p = *entry.second;
        fitness.insert(fitness.end(),p.cached_parental_fitness_,p.cached_parental_fitness_+p.parent_subpop_size_);
    }
}
WFHostSeed initial{Parent32(rng_32).seed(),runs.data(),raw.data(),effects.data(),
                   uniform && !registered && chr.overall_mutation_rate_H_==0.};
wfStart(wfN(),females,0,int(raw.size()),longest,entries,powers,registry,registered,
        uniform ? nullptr : fitness.data(),&initial,structured ? layout.parents.data() : nullptr,
        structured ? int(layout.parents.size()) : 0);
