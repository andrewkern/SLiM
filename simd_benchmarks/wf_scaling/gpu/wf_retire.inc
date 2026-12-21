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
for (int i=0;i<group.pending;++i) {
    const auto &item = group.queue[i];
    if (!item.verify.empty()) {
#include "wf_verify.inc"
    }
    group.tick = item.tick;
    group.retiring = i+1;
    const auto &added = item.added;
    for (const auto &m : added)
        chrom.MutationRegistryAdd_PARALLEL(mutation_block_->mutation_buffer_+m.id,true);
    if (item.states && !added.empty()) {
        const auto *stacks = wfStacks(i);
#include "wf_states.inc"
    }
    group.removed = wfRemoved(i);
    RemoveAllFixedMutations();
}
if (group.queue[0].verify.size()) {
    int size;
    const auto *liveIDs = chrom.MutationRegistry(&size);
    if (!wfCheckRegistry(liveIDs,size))
        EIDOS_TERMINATION << "GPU WF registry mismatch at tick " << group.tick << EidosTerminate();
}
group.removed = nullptr;
group.retiring = 0;
group.fates = nullptr;
if (status.fixed) wfCompact();
InvalidateMutationReferencesCache();
