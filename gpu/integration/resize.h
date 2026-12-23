#pragma once
#include "gpu/integration/state.h"

namespace slim_gpu {
// Both resident loops own the current haplosomes. The old cohort is
// already ordered by sex and both sexes have two non-null autosomes.
// The recorder owns the ancestry and restore() rebuilds the runs.
// Keep the same SLiM objects and allocation order, touching just the
// individuals that moved across the sex boundary and the new suffix.
inline void resizeDeme(std::vector<Individual *> &children, int oldCount, int females, Chromosome *chr) {
    const int size = int(children.size());
    const int boundary = std::min(std::min(oldCount, size), females);
    for (int i = boundary - 1; i >= 0 && children[i]->sex_ == IndividualSex::kMale; --i)
        children[i]->sex_ = IndividualSex::kFemale;
    for (int i = boundary; i < std::min(oldCount, size) && children[i]->sex_ == IndividualSex::kFemale; ++i)
        children[i]->sex_ = IndividualSex::kMale;
    for (int i = oldCount; i < size; ++i) {
        auto *child = children[i];
        child->sex_ = i < females ? IndividualSex::kFemale : IndividualSex::kMale;
        for (int h = 0; h < 2; ++h)
            child->haplosomes_[h]->ReinitializeHaplosomeToNonNull(child, chr);
    }
}

// SLiM's split/join code needs valid run pointers and updates both
// haplosome buffers. A resident cohort owns the actual mutation lists
// on the device, independent of these host partition boundaries.
inline void shareEmptyMutationRuns(Population &population, Chromosome *chr) {
    auto *empty = population.subpops_.begin()->second->parent_individuals_[0]->haplosomes_[0];
    for (int k = 0; k < chr->mutrun_count_; ++k) {
        auto &context = chr->ChromosomeMutationRunContextForMutationRunIndex(k);
        empty->WillCreateRun_LOCKED(k, context);
    }
    for (auto &entry : population.subpops_)
        for (Individual *ind : entry.second->parent_individuals_)
            for (int h = 0; h < 2; ++h)
                if (ind->haplosomes_[h] != empty)
                    ind->haplosomes_[h]->copy_from_haplosome(*empty);
}

inline void beforeMutationRunResize(Population &population, Chromosome *chr) {
    if (generationLoop().canResize())
        shareEmptyMutationRuns(population, chr);
    else
        restoreWF();
}
}
