// This path handles the precise flags used by SLiM's single-chromosome
// simplifier. Leave all columns untouched until the device result fits.
auto tryWF = [&]() -> bool {
    if (std::getenv("SLIM_GPU_TREE_TIMING"))
        std::fprintf(stderr,"TREE_ROWS tables %llu %llu %llu\n",(unsigned long long)nodes.num_rows,
                     (unsigned long long)edges.num_rows,(unsigned long long)mutations.num_rows);
    if (!slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY") || !gpuAncestry ||
        chromosomes_.size() != 1 || edges.metadata_length || edges.num_rows < 1 ||
        !treeSimplifyFits(nodes.num_rows,edges.num_rows,mutations.num_rows) || tables.sequence_length > INT32_MAX ||
        tables.sequence_length != int(tables.sequence_length)) return false;
    const tsk_flags_t required = TSK_SIMPLIFY_FILTER_SITES | TSK_SIMPLIFY_KEEP_INPUT_ROOTS |
        TSK_SIMPLIFY_NO_FILTER_NODES | TSK_SIMPLIFY_NO_UPDATE_SAMPLE_FLAGS;
    if ((flags & ~TSK_SIMPLIFY_KEEP_UNARY_IN_INDIVIDUALS) != required) return false;
    auto &sites = tables.sites;
    std::vector<uint8_t> mode(nodes.num_rows);
    for (auto s : samples) mode[s] = 1;
    if (flags & TSK_SIMPLIFY_KEEP_UNARY_IN_INDIVIDUALS)
        for (size_t i=0; i<nodes.num_rows; ++i)
            if (nodes.individual[i] != TSK_NULL) mode[i] |= 2;
    static std::vector<WFEdge> rows;
    rows.resize(edges.num_rows);
    if (residentEdges) {
        TreeClock timer("resident_sort");
        sortTreeEdges(int(edges.num_rows),int(nodes.num_rows),edges.parent,edges.child,
                      edges.left,edges.right,nodes.time,true);
    } else for (size_t i=0; i<rows.size(); ++i) {
        if (int(edges.left[i]) != edges.left[i] || int(edges.right[i]) != edges.right[i]) return false;
        rows[i] = {int(edges.left[i]),int(edges.right[i]),edges.parent[i],edges.child[i]};
    }
    std::vector<WFMutation> mapped(mutations.num_rows);
    for (size_t i=0; i<mapped.size(); ++i) {
        double pos = sites.position[mutations.site[i]];
        if (int(pos) != pos) return false;
        mapped[i] = {mutations.node[i],int(pos)};
    }
    std::vector<int> siteOrder(deferSites ? mapped.size() : 0);
    int size = 0;
    if (!simplifyWF(nodes.num_rows, int(tables.sequence_length), mode.data(), rows.size(),
                    rows.data(), size, mapped.size(), mapped.data(), deferSites ? siteOrder.data() : nullptr, residentEdges)) return false;

    for (int i=0; i<size; ++i) {
        auto e = rows[i];
        edges.left[i] = e.left;
        edges.right[i] = e.right;
        edges.parent[i] = e.parent;
        edges.child[i] = e.child;
    }
    int err = tsk_edge_table_truncate(&edges, size);
    if (err < 0) handle_error("tsk_edge_table_truncate", err);
    if (deferSites) {
        const double *nodeTimes = nodes.time;
#include "gpu/trees/wf_emit_sites.inc"
    } else if (sites.num_rows) {
        std::vector<tsk_bool_t> keepSite(sites.num_rows), keepMut(mutations.num_rows);
        std::vector<tsk_id_t> siteMap(sites.num_rows);
        for (size_t i=0; i<mapped.size(); ++i) {
            if (mapped[i].node < 0) continue;
            keepSite[mutations.site[i]] = keepMut[i] = 1;
            mutations.node[i] = mapped[i].node;
            auto parent = mutations.parent[i];
            if (parent != TSK_NULL && !keepMut[parent]) mutations.parent[i] = TSK_NULL;
        }
        err = tsk_site_table_keep_rows(&sites,keepSite.data(),0,siteMap.data());
        if (err < 0) handle_error("tsk_site_table_keep_rows",err);
        if (mutations.num_rows) {
            err = tsk_mutation_table_keep_rows(&mutations,keepMut.data(),0,nullptr);
            if (err < 0) handle_error("tsk_mutation_table_keep_rows",err);
            for (size_t i=0; i<mutations.num_rows; ++i)
                mutations.site[i] = siteMap[mutations.site[i]];
        }
    }

    return true;
};
if (slim_gpu::runtime.use("SLIM_GPU_SIMPLIFY")) {
    const bool audit = std::getenv("SLIM_GPU_CHECK_TREES") != nullptr;
    tsk_table_collection_t reference{};
    if (audit) {
        int err = tsk_table_collection_copy(&tables, &reference, 0);
        if (err < 0) handle_error("tsk_table_collection_copy",err);
        if (residentEdges) restoreEdgeOrder(reference);
        if (deferSites) normalizeSites(reference);
        err = tsk_table_collection_simplify(&reference, samples.data(), samples.size(), flags, nullptr);
        if (err < 0) handle_error("reference simplification",err);
    }
    TreeClock ancestryClock("ancestry");
    bool done = tryWF();
    if (audit) {
        if (done && !tsk_table_collection_equals(&reference, &tables, 0))
            EIDOS_TERMINATION << "WF GPU simplification differs at tick " << community_.Tick() << EidosTerminate();
        tsk_table_collection_free(&reference);
    }
    reportSimplify(done);
    if (done) return 0;
    if (residentEdges) restoreEdgeOrder(tables);
    if (deferSites) normalizeSites(tables);
}
