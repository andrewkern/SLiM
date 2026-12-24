#pragma once
#include "gpu/integration/state.h"
#include "gpu/integration/eligibility.h"
#include "gpu/integration/resize.h"
#include "gpu/common/resident_pool.h"
#include "gpu/wf/deme_layout.h"
#include <unordered_map>

namespace slim_gpu {

inline bool suppliedCounts(int &mutations, int &breakpoints) {
    const auto &state = parentState();
    if (!state.supplied) return false;
    mutations = state.mutations;
    breakpoints = state.breaks;
    return true;
}

inline void recordSource(const Individual *parent, const Haplosome *first,
                         int mutations, int breakpoints) {
    auto &plan = inheritance();
    if (!plan.active) return;
    int source = -1;
    if (!mutations && !breakpoints)
        source = parent->index_*2 + (parent->haplosomes_[1] == first);
    plan.record(source);
}

#ifdef SLIM_GPU_GAMETES
inline void countGamete(int tick, int children, int mutations, int breakpoints) {
    // Single-autosome replay visits this specialization twice per child.
    static uint64_t kinds[4] = {};
    ++kinds[(mutations > 0) + 2*(breakpoints > 0)];
    if (children && kinds[0]+kinds[1]+kinds[2]+kinds[3] == 2ULL*children) {
        std::cerr << "GAMETES " << tick;
        for (auto &n : kinds) { std::cerr << " " << n; n = 0; }
        std::cerr << std::endl;
    }
}
#endif

inline bool tallyRuns(Community &community_, Chromosome *chromosome) {
    auto *runs = flatGeneration().runs;
    if (!runs) return false;
    auto &pool = chromosome->ChromosomeMutationRunContextForThread(0).in_use_pool_;
#include "gpu/fitness/run_counts.inc"
    chromosome->tallied_haplosome_count_ = wfHaplosomes();
    return true;
}

inline bool tallyMutations(Community &community_, Species &species_, Chromosome *chromosome,
                           MutationBlock *mutation_block, bool p_clock_for_mutrun_experiments) {
    auto *refcount_block_ptr = mutation_block->refcount_buffer_;
#include "gpu/fitness/tally.inc"
    return false;
}

} // namespace slim_gpu
