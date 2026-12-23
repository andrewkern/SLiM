// Leave host edges untouched until the CUDA result fits. In this mode
// the ancestry sweep ignores branches without any sample contribution.
// A sample in a spatial model may have descendants. The ancestry
// traversal tests the sample flag on every node, including parents.
const bool gpuAncestry = model_type_==SLiMModelType::kModelTypeWF ||
    (SpatialDimensionality()==2 && slim_gpu::runtime.use("SLIM_GPU_SPATIAL"));
const bool residentEdges = slim_gpu::runtime.use("SLIM_GPU_WINDOW") && slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY") &&
    slim_gpu::runtime.use("SLIM_GPU_TREES") && !std::getenv("SLIM_GPU_HOST_SCHEDULE") &&
    gpuAncestry && chromosomes_.size() == 1 &&
    !tsinfo.tables_.edges.metadata_length && tsinfo.tables_.edges.num_rows >= 4096;
auto restoreEdgeOrder = [&](tsk_table_collection_t &t) {
    tsk_table_sorter_t sorter{};
    sorter.tables = &t;
    int err = slim_sort_edges(&sorter,0);
    if (err < 0) handle_error("edge sort",err);
};
// SLiM appends one new site per recorded state. Older, simplified sites
// can have several mutations. Keep tskit's general path for imported
// metadata, parent chains, unknown times and non-grouped mutations.
const bool deferSites = [&]() {
    auto &t = tsinfo.tables_;
    auto &m = t.mutations;
    if (!slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY") || !slim_gpu::runtime.use("SLIM_GPU_WINDOW") ||
        std::getenv("SLIM_GPU_STOCK_SITES") || !gpuAncestry ||
        chromosomes_.size() != 1 || !m.num_rows || t.sites.metadata_length ||
        t.sites.ancestral_state_length || m.metadata_length) return false;
    for (tsk_size_t i=0; i<m.num_rows; ++i)
        if (m.parent[i] != TSK_NULL || !std::isfinite(m.time[i]) ||
            (i && m.site[i] < m.site[i-1])) return false;
    return true;
}();
// On fallback or audit, normalize
// the original site and mutation columns before handing them to tskit.
auto normalizeSites = [&](tsk_table_collection_t &t) {
    tsk_table_sorter_t sorter{};
    int err = tsk_table_sorter_init(&sorter, &t, TSK_NO_CHECK_INTEGRITY);
    if (err < 0) handle_error("site sorter init",err);
    sorter.sort_edges = nullptr;
    err = tsk_table_sorter_run(&sorter,nullptr);
    tsk_table_sorter_free(&sorter);
    if (err < 0) handle_error("site sort",err);
    err = tsk_table_collection_deduplicate_sites(&t,0);
    if (err < 0) handle_error("site deduplication",err);
};
