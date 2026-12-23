if (request.window) {
    auto &w = treeWindow();
    auto &tables = treeseq_[0].tables_;
    if (w.rows.empty()) {
        w.first = wfRecords().active() ? wfRecords().nodes : shared_node_table.num_rows;
        w.firstMutation = tables.mutations.num_rows;
        w.write = [this](bool simplify) {
#include "gpu/trees/window_write.inc"
        };
    }
    w.current = children;
    request.firstPid = SLiM_GetNextPedigreeID();
    if (n>2) SLiM_UsedPedigreeID(request.firstPid+n/2-1);
    w.rows.push_back({time,request.firstPid,children[0]->subpopulation_->subpopulation_id_,
                      {metadata1->is_vacant_[0],metadata2->is_vacant_[0]}});
    request.children = nullptr;
    request.edges = &tables.edges;
    request.tables = &tables;
    return;
}
