#pragma once
#include "gpu/integration/state.h"
#include "gsl_randist.h"

namespace slim_gpu {

// The direct path already computed every phenotype. Preserve SLiM's sum
// order and the same zero floor used when caching individual fitness.
inline double copyParentFitness(double *dest, const double *values, int n) {
    double total = 0;
    for (int i = 0; i < n; ++i) {
        dest[i] = values[i] > 0 ? values[i] : 0;
        total += dest[i];
    }
    return total;
}

// The GSL allocation belongs to the subpopulation. Reuse it only while the
// same allocation is live and the cohort size is unchanged.
inline bool packParentTable(gsl_ran_discrete_t *lookup_parent_,
                            const double *cached_parental_fitness_, double gpuTotal) {
    if (!flatGeneration().fitness || !lookup_parent_ || lookup_parent_->K != size_t(wfN()) ||
        parentState().table != lookup_parent_ || !slim_gpu::runtime.use("SLIM_GPU_PACKED"))
        return false;
#ifdef SLIM_GPU_TIMING
    FitnessScope timer(fitnessTimers().lookup);
#endif
#include "gpu/fitness/packed.inc"
    return true;
}

} // namespace slim_gpu

// A WF split in late() samples the new individuals with the lookup
// tables used for reproduction, before the next fitness update. Rebuild
// those samplers without publishing any fitness on the new individuals.
void Subpopulation::RestoreWFParentDraws(const double *weights,int n,int females) {
    auto replace = [](gsl_ran_discrete_t *&table,const double *w,int size) {
        if (table) gsl_ran_discrete_free(table);
        table = gsl_ran_discrete_preproc(size,w);
    };
    if (females) {
        replace(lookup_female_parent_,weights,females);
        replace(lookup_male_parent_,weights+females,n-females);
    } else {
        replace(lookup_parent_,weights,n);
        parentState().table = lookup_parent_;
        parentState().packed = false;
    }
}
