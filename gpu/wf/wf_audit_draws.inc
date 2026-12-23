// Independently walk the original stream and build parent checkpoints
// for the post-graph proof. Never allocate a mutation during replay.
PairEngine finish(rng);
uint64_t finalBits = bits;
rng = origin;
bits = timeline.bits;
size_t editsSeen = 0, cutsSeen = 0, mutationsSeen = 0;
auto require = [&](bool ok) {
    if (!ok) EIDOS_TERMINATION << "GPU WF draw mismatch at tick " <<
        community_.Tick() << " after " << editsSeen << " edits." << EidosTerminate();
};
layout.intervals(species_,structured,[&](int begin,int stop,const EidosRNG_64_bit &before) {
    if (timeline.powers && structured && !(before==rng)) {
        require(editsSeen<changes.size() && changes[editsSeen].cut==-1 &&
                changes[editsSeen].child==2*begin-1);
        ++editsSeen;
    }
    for (int i=begin;i<stop;++i) {
        WFSpan span{PairEngine(rng).checkpoint(),0,i,1};
        if (!loop.uniform) { rng(); rng(); }
        for (int side=0;side<2;++side) {
            span.bits |= uint64_t(Eidos_RandomBool(rng_state))<<side;
            int mutations, breaks;
            chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite,&mutations,&breaks);
            if (!mutations && !breaks) continue;
            require(editsSeen<changes.size());
            auto &e = changes[editsSeen++];
            require(e.child==2*i+side && e.cut==int(cutsSeen) && e.mutation==int(mutationsSeen));
            cuts.clear();
            if (breaks) chr._DrawCrossoverBreakpoints(IndividualSex::kHermaphrodite,breaks,cuts);
            require(e.cuts==int(cuts.size()));
            for (auto pos : cuts) require(cutsSeen<breakpoints.size() && breakpoints[cutsSeen++]==pos);
            positions.clear();
            int n = mutations ? chr.DrawSortedUniquedMutationPositions(mutations,IndividualSex::kHermaphrodite,positions) : 0;
            require(e.mutations==n);
            for (int k=0;k<n;++k) {
                require(mutationsSeen<added.size());
                auto &info = added[mutationsSeen++];
                auto *type = positions[k].second->genomic_element_type_ptr_->DrawMutationType();
                auto effect = type->all_neutral_DES_ ? slim_effect_t(0) : type->DrawEffectSizeForTrait(0);
                require(info.child==e.child);
                if (wfPool().reserved(info.id)) {
                    auto &slot = wfPool().entries[info.id];
                    require(positions[k].first==slot.position && type==slot.type && slot.origin==originID(e.child));
                    require(!std::memcmp(&effect,&slot.effect,sizeof(effect)));
                } else {
                    auto &mrec = mutation_block_->mutation_buffer_[info.id];
                    require(positions[k].first==mrec.position_ && type==mrec.mutation_type_ptr_ &&
                            mrec.subpop_index_==originID(e.child));
                    require(!std::memcmp(&effect,&mutation_block_->TraitInfoForIndex(info.id)->effect_size_,sizeof(effect)));
                }
            }
        }
        spans.push_back(span);
    }
});
require(editsSeen==changes.size() && cutsSeen==breakpoints.size() && mutationsSeen==added.size());
require(PairEngine(rng)==finish && bits==finalBits);
