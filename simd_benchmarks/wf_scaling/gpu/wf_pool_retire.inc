// Use CUDA's removal mask in SLiM swap/pop order. Mutations that already
// existed at entry can have Eidos owners, so retain normal Release semantics.
auto &cache = wfPool();
auto &live = cache.live;
for (auto &event : added) {
    live.push_back(event.id);
    cache.entries[event.id].state = WFPool::Live;
}
WFRemoved removed(group.removed);
int size = int(live.size());
while (true) {
    int index = removed.next(size);
    if (index>=size) break;
    int id = live[index];
    live[index] = live[--size];
    if (item.states) chrom.muts_tracked_by_treeseq_.push_back(id);
    if (cache.entries[id].type) {
        if (item.states) cache.entries[id].state = WFPool::Tracked;
        else cache.recycle(id);
    } else {
        auto *mutation = mutation_block_->mutation_buffer_+id;
        mutation->state_ = MutationState::kLostAndRemoved;
        if (item.states) mutation->retained_by_treeseq_ = true;
        else mutation->Release();
    }
}
live.resize(size);
