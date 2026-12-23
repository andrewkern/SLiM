// SLiM owns the mutation objects, substitutions and tree retention.
// Mirror only the registry slots marked by CUDA at each original tick.
// Object slots cannot be recycled until every device step has finished.
TreeClock timer("wf_retire");
auto &group = generationLoop();
auto &chrom = *species_.Chromosomes()[0];
auto &window = treeWindow();
WFTotals status;
group.fates = wfFinish(group.pending,status);
if (status.invalid==1)
    EIDOS_TERMINATION << "ERROR (Subpopulation::UpdateFitness): total fitness of all individuals is <= 0.0." << EidosTerminate(nullptr);
if (status.invalid==2)
    EIDOS_TERMINATION << "ERROR (Subpopulation::UpdateFitness): total fitness of males is <= 0.0." << EidosTerminate(nullptr);
if (status.invalid==3)
    EIDOS_TERMINATION << "ERROR (Subpopulation::UpdateFitness): total fitness of females is <= 0.0." << EidosTerminate(nullptr);
if (status.invalid==4)
    EIDOS_TERMINATION << "ERROR (Subpopulation::UpdateFitness): total fitness of subpopulation is not finite; numerical error will prevent accurate simulation." << EidosTerminate(nullptr);
if (status.invalid) EIDOS_TERMINATION << "Invalid total fitness in GPU WF population." << EidosTerminate();
// PCG32 is independent of gamete draws and unused by the host inside
// this interval. Advance it once, including all rejected parent draws.
auto &parents32 = EIDOS_32BIT_RNG(0);
auto audit32 = parents32;
if (group.uniform) parents32.advance(status.parentDraws);
group.serial += status.serial;
group.launches += status.launches;
group.longestGraph = std::max(group.longestGraph,status.longestGraph);
group.fixed += status.fixed;
// Stock substitution handling needs complete Mutation objects. For an
// isolated, recorded generation, all other removals are tracked losses
// and cannot free a mutation slot. Only materialize the fixed alleles.
bool pooledFix=status.fixed && wfPool().active() && group.pending==1 &&
               group.queue[0].states && group.structured && !std::getenv("SLIM_GPU_RESTORE_FIXATIONS");
if (pooledFix) {
    auto &cache=wfPool();
    cache.publish();
    for (int id:cache.unused) mutation_block_->DisposeMutationToBlock(id);
    cache.unused.clear();
} else if (status.fixed && wfPool().active()) {
    wfPool().finish();
    group.renewPool=true;
}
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
            if (!cache.active() || status.fixed) return false;
            auto &rows = cache.pending;
            static std::vector<int> previous;
            int base = window.first+window.start(item.generation);
            int singles = 0, deep = 0;
            for (size_t k=0;k<added.size();++k) {
                const auto &stack=stacks[k];
                int prior=stack.previous;
                if (stack.depth==1) ++singles;
                if (stack.depth>1) {
                    // The source arena is immutable only until this
                    // cohort retires. Keep the original reverse order.
                    ++deep;
                    prior=WFPool::stacked;
                    previous.resize(stack.depth);
                    wfReadIDs(stack.offset,stack.depth,previous.data());
                    cache.inherited.push_back(stack.depth);
                    for (auto it=previous.rbegin();it!=previous.rend();++it)
                        cache.inherited.push_back(cache.reserved(*it) ? cache.entries[*it].key :
                            mutation_block_->mutation_buffer_[*it].mutation_id_);
                }
                rows.push_back({added[k].id,base+added[k].child,prior});
            }
            if (std::getenv("SLIM_GPU_TREE_TIMING"))
                std::cerr << "STATE_ROWS " << added.size() << " " << singles << " " << deep << " 0" << std::endl;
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
        std::vector<int> fixed;
        resident_pool::retire(chrom,mutation_block_,group.removed,item.states,pooledFix ? &fixed : nullptr);
        if (pooledFix) {
            if (int(fixed.size())!=status.fixed)
                EIDOS_TERMINATION << "GPU WF fixation count mismatch." << EidosTerminate();
            // With every entry removed, stock swap/pop visits slot zero
            // followed by the tail in reverse order. Preserve the order
            // in which the full registry would produce substitutions.
            std::reverse(fixed.begin()+1,fixed.end());
            auto &toFix=chrom.MutationRegistryRun();
            toFix.emplace_back_bulk(fixed.data(),int(fixed.size()));
            group.removed=nullptr;
            RemoveAllFixedMutations();
            if (toFix.size()) EIDOS_TERMINATION << "GPU WF fixation replay failed." << EidosTerminate();
        }
    } else {
        for (const auto &m : added)
            chrom.MutationRegistryAdd_PARALLEL(mutation_block_->mutation_buffer_+m.id,true);
        RemoveAllFixedMutations();
    }
}
if (group.queue[0].verify.size()) {
    if (group.uniform && audit32!=parents32)
        EIDOS_TERMINATION << "GPU WF uniform parent stream mismatch at tick " << group.tick << EidosTerminate();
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
