// The fixed-size serial WF path has no rejection or pedigree-producing
// callbacks. Allocate both node rows for every child in stock order.
auto &request = treeRequest();
if (request.children) {
    TreeClock nodeClock("nodes");
    auto **children = static_cast<Individual **>(request.children);
    const int n = wfHaplosomes();
    if (haplosome_metadata_size_ != sizeof(HaplosomeMetadataRec)) std::abort();
#include "gpu/trees/window_nodes.inc"
    static std::vector<tsk_flags_t> nodeFlags;
    nodeFlags.resize(n);
    static std::vector<double> times;
    times.resize(n);
    static std::vector<tsk_id_t> populations;
    populations.resize(n);
    static std::vector<HaplosomeMetadataRec> records;
    records.resize(n);
    static std::vector<tsk_size_t> offsets;
    offsets.resize(n+1);
    for (int i=0; i<n/2; ++i) {
        auto pid = SLiM_GetNextPedigreeID();
        if (!i) request.firstPid = pid;
        auto *child = children[i];
        child->SetTskitNodeIdBase(shared_node_table.num_rows+2*i);
        child->migrant_ = false;
        for (int h=0; h<2; ++h) {
            int j = 2*i+h;
            nodeFlags[j] = flags;
            times[j] = time;
            populations[j] = child->subpopulation_->subpopulation_id_;
            records[j] = h ? *metadata2 : *metadata1;
            records[j].haplosome_id_ = 2*pid+h;
            child->haplosomes_[h]->haplosome_id_ = 2*pid+h;
            offsets[j+1] = (j+1)*sizeof(records[0]);
        }
    }
    int err = tsk_node_table_append_columns(&shared_node_table, n, nodeFlags.data(), times.data(),
        populations.data(), nullptr, reinterpret_cast<const char *>(records.data()), offsets.data());
    if (err < 0) handle_error("tsk_node_table_append_columns", err);
    request.children = nullptr;
    request.edges = &treeseq_[0].tables_.edges;
    return;
}
#ifdef SLIM_GPU_RESIDENT
if (wfLate().splitting) {
    auto &nodes=wfLate().nodes;
    auto &win=treeWindow();
    p_individual->SetTskitNodeIdBase(win.first+win.nodeCount()+int(nodes.size()));
    int pop=p_individual->subpopulation_->subpopulation_id_;
    auto id=2*p_individual->PedigreeID();
    nodes.push_back({time,id,pop,metadata1->is_vacant_[0]});
    nodes.push_back({time,id+1,pop,metadata2->is_vacant_[0]});
    return;
}
#endif
