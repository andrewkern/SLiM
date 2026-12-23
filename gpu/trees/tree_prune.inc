// Sorted edges visit younger parents first. Every edge into a retained
// child must be kept, even if only part of its span reaches a sample.
// The ordinary simplifier still resolves segment ancestry and mutations.
if (!residentEdges && slim_gpu::runtime.use("SLIM_GPU_TREES") && slim_gpu::runtime.use("SLIM_GPU_PRUNE") &&
    tsinfo.tables_.edges.metadata_length == 0) {
    TreeClock pruneClock("prune");
    auto &edges = tsinfo.tables_.edges;
    std::vector<uint8_t> live(tsinfo.tables_.nodes.num_rows);
    for (auto node : samples) live[node] = 1;
    tsk_size_t write = 0;
    for (tsk_size_t i=0; i<edges.num_rows; ++i) {
        if (!live[edges.child[i]]) continue;
        live[edges.parent[i]] = 1;
        edges.parent[write] = edges.parent[i];
        edges.child[write] = edges.child[i];
        edges.left[write] = edges.left[i];
        edges.right[write] = edges.right[i];
        ++write;
    }
    int err = tsk_edge_table_truncate(&edges, write);
    if (err < 0) handle_error("tsk_edge_table_truncate", err);
}
