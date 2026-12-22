auto &window = treeWindow();
const bool bufferedTrees = recordTrees && residentEdits && !species_.PedigreesEnabledByUser() &&
    std::getenv("SLIM_GPU_WINDOW") && std::getenv("SLIM_GPU_SIMPLIFY");
if (!bufferedTrees || window.rows.size()==windowGenerations) window.flush();
treeRequest().window = bufferedTrees;
if (bufferedTrees && window.rows.empty()) {
    window.end = int(chr.last_position_)+1;
    window.bases.resize(wfN());
    window.basePids.resize(wfN());
    if (wfRecords().active()) {
        auto &recorded = wfRecords();
        for (int i=0;i<wfN();++i) {
            window.bases[i] = recorded.nodes-wfHaplosomes()+2*i;
            window.basePids[i] = recorded.pid+i;
        }
    } else for (int i=0;i<wfN();++i) {
        auto *p = source_subpop.parent_individuals_[i];
        window.bases[i] = p->TskitNodeIdBase();
        window.basePids[i] = p->PedigreeID();
    }
}
if (recordTrees) {
    treeRequest().children = p_subpop.child_individuals_.data();
    species_.SetCurrentNewIndividual(p_subpop.child_individuals_[0]);
}
