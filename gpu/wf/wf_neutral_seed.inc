// Preserve the shared neutral ranges at entry. In the no-mutation
// case, all runs are empty and no haplosome data needs to cross.
struct Parent32 : EidosRNG_32_bit {
    explicit Parent32(const EidosRNG_32_bit &rng) : EidosRNG_32_bit(rng) {}
    uint64_t seed() const { return state_; }
};
static_assert(std::is_same<EidosRNG_32_bit,pcg32_fast>::value,"Expected PCG32 fast");
std::vector<WFRun> runs;
std::vector<int> raw;
std::vector<Entry> effects;
int longest = 0;
if (registered) {
    effects.resize(entries);
    for (int i=0;i<registered;++i) {
        int id = registry[i];
        auto &m = mutation_block_->mutation_buffer_[id];
        if (!m.is_neutral_for_all_traits_) return false;
        effects[id] = {int(m.position_),-1,1.f,1.f};
    }
    std::unordered_map<const MutationRun *,int> offsets;
    runs.reserve(wfHaplosomes());
    for (auto *ind : p_subpop.parent_individuals_) {
        for (int h=0;h<2;++h) {
            auto *run = ind->haplosomes_[h]->mutruns_[0];
            int length = run->size();
            auto slot = offsets.emplace(run,int(raw.size()));
            if (slot.second && length) {
                if (raw.size()+length>INT32_MAX) return false;
                auto *src = run->begin_pointer_const();
                raw.insert(raw.end(),src,src+length);
                longest = std::max(longest,length);
            }
            runs.push_back({slot.first->second,length,0});
        }
    }
}
WFNeutralSeed initial{Parent32(rng_32).seed(),runs.data(),raw.data(),effects.data(),
                      !registered && chr.overall_mutation_rate_H_==0.};
wfStart(wfN(),females,0,int(raw.size()),longest,entries,powers,registry,registered,nullptr,&initial);
