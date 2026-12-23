auto &window = treeWindow();
const bool bufferedTrees = recordTrees && residentEdits && !species_.PedigreesEnabledByUser() &&
    slim_gpu::runtime.use("SLIM_GPU_WINDOW") && slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY");
if (!bufferedTrees || window.rows.size()==windowGenerations) window.flush();
treeRequest().window = bufferedTrees;
if (bufferedTrees && window.rows.empty()) {
    window.end = int(chr.last_position_)+1;
    if (wfRecords().active()) {
        // The first node is window.first minus one cohort. Keep both
        // runs of consecutive IDs implicit until SLiM needs a parent.
        window.bases.clear();
        window.basePids.consecutive(wfRecords().pid);
    } else {
        const int count = wfN();
        window.bases.resize(count);
        window.basePids.ids.resize(count);
        for (int i=0;i<count;++i) {
            auto *p = source_subpop.parent_individuals_[i];
            window.bases[i] = p->TskitNodeIdBase();
            window.basePids.ids[i] = p->PedigreeID();
        }
    }
}
if (recordTrees) {
    treeRequest().children = p_subpop.child_individuals_.data();
    species_.SetCurrentNewIndividual(p_subpop.child_individuals_[0]);
}
