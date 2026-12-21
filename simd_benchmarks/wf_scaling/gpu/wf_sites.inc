// SLiM appends one new site per recorded state. Older, simplified sites
// can have several mutations. Keep tskit's general path for imported
// metadata, parent chains, unknown times and non-grouped mutations.
const bool deferSites = [&]() {
    auto &t = tsinfo.tables_;
    auto &m = t.mutations;
    if (!std::getenv("SLIM_GPU_SIMPLIFY") || !std::getenv("SLIM_GPU_WINDOW") ||
        std::getenv("SLIM_GPU_STOCK_SITES") || model_type_ != SLiMModelType::kModelTypeWF ||
        chromosomes_.size() != 1 || !m.num_rows || t.sites.metadata_length ||
        t.sites.ancestral_state_length || m.metadata_length) return false;
    for (tsk_size_t i=0; i<m.num_rows; ++i)
        if (m.parent[i] != TSK_NULL || !std::isfinite(m.time[i]) ||
            (i && m.site[i] < m.site[i-1])) return false;
    return true;
}();
// Edges are already sorted and pruned. On fallback or audit, normalize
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
