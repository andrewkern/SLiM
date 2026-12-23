// Species::SimplifyAllTreeSequences(). Dispatch the active recorder before
// falling back to SLiM's tables, which requires materializing pending rows.
#ifdef SLIM_GPU_RESIDENT
if (generationLoop().demographic) slim_gpu::demes().submit();
if (spatial::trySimplify(*this)) {
    auto &mutations = treeseq_[0].tables_.mutations;
    auto &pool = wfPool();
    bool check = std::getenv("SLIM_GPU_CHECK_TREES") != nullptr;
#include "gpu/trees/wf_sweep.inc"
    simplify_elapsed_ = 0;
    reportSimplify(true);
    return;
}
#endif
generationLoop().drain();
#include "gpu/trees/wf_record.inc"
// On fallback retain the exact virtual node IDs handed to late().
treeWindow().flush(!wfLate().active());
TreeClock treeClock("simplify");
