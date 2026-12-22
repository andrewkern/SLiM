// Apply SLiM's standard flags and stable node filtering to the tskit
// reference for a single chromosome with no remembered individuals.
tsk_flags_t flags = TSK_SIMPLIFY_FILTER_SITES | TSK_SIMPLIFY_KEEP_INPUT_ROOTS |
                    TSK_SIMPLIFY_NO_FILTER_NODES | TSK_SIMPLIFY_NO_UPDATE_SAMPLE_FLAGS;
if (!coalescentOnly) flags |= TSK_SIMPLIFY_KEEP_UNARY_IN_INDIVIDUALS;
rc = tsk_table_collection_simplify(&reference,samples.data(),samples.size(),flags,nullptr);
if (rc<0) handle_error("simplify resident reference",rc);
std::vector<tsk_bool_t> keep(n,0);
for (int i=0;i<n;++i) reference.nodes.flags[i] = 0;
for (int i : samples) {
    keep[i] = 1;
    reference.nodes.flags[i] = TSK_NODE_IS_SAMPLE;
}
auto &edges = reference.edges;
for (tsk_size_t i=0;i<edges.num_rows;++i) keep[edges.parent[i]] = keep[edges.child[i]] = 1;
rc = tsk_node_table_keep_rows(&reference.nodes,keep.data(),0,index.data());
if (rc<0) handle_error("filter resident reference",rc);
for (tsk_size_t i=0;i<edges.num_rows;++i) {
    edges.parent[i] = index[edges.parent[i]];
    edges.child[i] = index[edges.child[i]];
}
for (tsk_size_t i=0;i<reference.mutations.num_rows;++i)
    reference.mutations.node[i] = index[reference.mutations.node[i]];
