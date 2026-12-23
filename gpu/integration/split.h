#pragma once
#include "gpu/integration/state.h"

namespace slim_gpu {

// In a late split the source draws still use the previous cohort's
// weights. Reconstruct just those samplers and let SLiM draw parents
// and record pedigree edges as usual. The selected runs stay resident.
struct CohortSplit {
    std::vector<int> samples;
    int base=-1;

    CohortSplit(Population &pop,Subpopulation &source,int id,int size) {
        auto &loop=generationLoop();
        if (!loop.active || !loop.structured || loop.uniform) return;
        auto &layout=geneticDemes();
        // An insertion in the middle of the packed order would also
        // require remapping migrants and parent ranges.
        if (loop.appended || loop.fitnessReady || id<=pop.subpops_.rbegin()->first ||
            size>INT32_MAX/(8*windowGenerations)-wfN()) {
            restoreWF();
            return;
        }
        loop.drain();
        treeWindow().flush();
        const auto &prior=layout.prior;
        std::vector<double> weights(prior.back().start+prior.back().n);
        wfReadWeights(weights.data(),int(weights.size()),true);
        for (const auto &d:prior)
            pop.subpops_.at(d.id)->RestoreWFParentDraws(weights.data()+d.start,d.n,d.females);
        shareEmptyMutationRuns(pop,pop.species_.Chromosomes()[0]);
        base=layout.parents[layout.index.at(source.subpopulation_id_)].start;
        samples.reserve(size);
    }
    void sample(int parent) {
        if (base>=0) samples.push_back(base+parent);
    }
    void finish(Subpopulation &added) {
        if (base<0) return;
        auto &layout=geneticDemes();
        auto &loop=generationLoop();
        int females=added.sex_enabled_ ? added.parent_first_male_index_ : 0;
        layout.addParent(added.subpopulation_id_,wfN(),int(samples.size()),females);
        wfAppendDeme(samples.data(),layout.parents.data(),int(layout.parents.size()));
        inheritance().size+=2*int(samples.size());
        loop.females+=females;
        loop.appended=true;
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::cerr << "WF_SPLIT " << added.subpopulation_id_ << " " << samples.size() << std::endl;
    }
};

// A late, neutral WF split copies complete haplosomes. Its new cohort
// has its own time offset and the populations may be reordered by ID.
// Preserve every edge in insertion order until a real simplification.
inline bool beginSplit(int individuals) {
    auto &late=wfLate();
    auto &win=treeWindow();
    auto &prior=wfRecords();
    if (!late.active() || !late.links.empty() || !prior.active() || prior.unsorted ||
        !win.bases.empty() || !win.layout.initial || win.regions.empty()) return false;
    int64_t added=2*int64_t(individuals);
    if (!treeSimplifyFits(prior.nodes+int64_t(win.nodeCount())+added,
                          prior.edges+win.edgeCount+added,0,true)) return false;
    late.nodes.clear();
    late.edges.clear();
    late.nodes.reserve(added);
    late.edges.reserve(added);
    late.splitting=true;
    return true;
}

inline void endSplit() {
    TreeClock timer("split_records");
    auto &late=wfLate();
    auto &win=treeWindow();
    auto &prior=wfRecords();
    int count=int(late.nodes.size());
    if (late.nodes.size()!=late.edges.size()) std::abort();
    WFRecordInput input{win.first,prior.edges,win.end,int(win.rows.size()),win.rows.data(),nullptr,
        win.deviceExtras ? win.deviceExtras : int(win.extra.size()),win.deviceExtras ? nullptr : win.extra.data(),
        nullptr,nullptr,&win.layout,win.regions.data(),int(win.regions.size()),false};
    wfAppendSplit(input,win.nodeCount(),int(win.edgeCount),count,late.nodes.data(),late.edges.data());
    prior.nodes+=win.nodeCount()+count;
    prior.edges+=int(win.edgeCount)+count;
    // All nodes appended since the last simplification still have
    // TSK_NODE_IS_SAMPLE, including intermediate generations.
    prior.width+=win.nodeCount()+count;
    prior.unsorted=true;
    late.splitting=false;
    late.remap=nullptr;
    win.clear();
    inheritance().size=0;
}

} // namespace slim_gpu
