// SLiM owns the mutation objects, substitutions and tree retention.
// Mirror only the registry slots marked by CUDA at each original tick.
// Object slots cannot be recycled until every device step has finished.
TreeClock timer("wf_retire");
auto &group = generationLoop();
auto &chrom = *species_.Chromosomes()[0];
auto &window = treeWindow();
WFTotals status;
group.fates = wfFinish(group.pending,status);
if (status.invalid) EIDOS_TERMINATION << "Invalid total fitness in GPU WF population." << EidosTerminate();
group.serial += status.serial;
group.launches += status.launches;
group.longestGraph = std::max(group.longestGraph,status.longestGraph);
group.fixed += status.fixed;
// Substitution handling needs a complete Mutation, including the original
// origin tick. Restore the group before replaying any step with a fixation.
if (status.fixed) wfPool().finish();
for (int i=0;i<group.pending;++i) {
    const auto &item = group.queue[i];
    if (!item.verify.empty()) {
#include "gpu/wf/wf_verify.inc"
    }
    group.tick = item.tick;
    group.retiring = i+1;
    const auto &added = item.added;
    if (item.states && !added.empty()) {
        TreeClock stateTimer("mutation_states");
        const auto *stacks = wfStacks(i);
        auto deferSites = [&]() {
            auto &cache = wfPool();
            if (!cache.active() || !chrom.treeseq_substitutions_map_.empty()) return false;
            auto &rows = cache.pending;
            auto start = rows.size();
            int base = window.first+item.generation*wfHaplosomes();
            int singles = 0;
            for (size_t k=0;k<added.size();++k) {
                if (stacks[k].depth>1) {
                    rows.resize(start);
                    return false;
                }
                singles += stacks[k].depth;
                rows.push_back({added[k].id,base+added[k].child,stacks[k].previous});
            }
            if (std::getenv("SLIM_GPU_TREE_TIMING"))
                std::cerr << "STATE_ROWS " << added.size() << " " << singles << " 0 0" << std::endl;
            return true;
        };
        if (!deferSites()) {
            wfPool().publish();
#include "gpu/wf/wf_states.inc"
        }
    }
    group.removed = wfRemoved(i);
    if (wfPool().active()) {
        resident_pool::registerBirths(added);
        resident_pool::retire(chrom,mutation_block_,group.removed,item.states);
    } else {
        for (const auto &m : added)
            chrom.MutationRegistryAdd_PARALLEL(mutation_block_->mutation_buffer_+m.id,true);
        RemoveAllFixedMutations();
    }
}
if (group.queue[0].verify.size()) {
    int size;
    const auto *liveIDs = chrom.MutationRegistry(&size);
    if (wfPool().active()) {
        liveIDs = wfPool().live.data();
        size = int(wfPool().live.size());
    }
    if (!wfCheckRegistry(liveIDs,size))
        EIDOS_TERMINATION << "GPU WF registry mismatch at tick " << group.tick << EidosTerminate();
}
group.removed = nullptr;
group.retiring = 0;
group.fates = nullptr;
if (status.fixed) wfCompact();
InvalidateMutationReferencesCache();
