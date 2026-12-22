// CPU reference for one resident window. Use SLiM's original tskit flags,
// then apply its stable node filtering and map every surviving reference.
if (recorded.active()) recorded.restore();
int rc = tsk_table_collection_copy(&tables,&reference,0);
if (rc<0) handle_error("copy resident WF reference",rc);
std::swap(reference,tables);
// Include even lost mutations in the independent tskit calculation.
if (!wfPool().pending.empty()) wfPool().write(false);
win.write(true);
std::swap(reference,tables);
rc = tsk_table_collection_sort(&reference,nullptr,0);
if (rc<0) handle_error("sort resident WF reference",rc);
rc = tsk_table_collection_deduplicate_sites(&reference,0);
if (rc<0) handle_error("deduplicate resident WF sites",rc);
int n = int(reference.nodes.num_rows);
std::vector<tsk_id_t> samples(wfHaplosomes()), index(n);
for (int i=0;i<wfHaplosomes();++i) samples[i] = n-wfHaplosomes()+i;
tsk_flags_t flags = TSK_SIMPLIFY_FILTER_SITES | TSK_SIMPLIFY_KEEP_INPUT_ROOTS |
                    TSK_SIMPLIFY_NO_FILTER_NODES | TSK_SIMPLIFY_NO_UPDATE_SAMPLE_FLAGS;
if (!retain_coalescent_only_) flags |= TSK_SIMPLIFY_KEEP_UNARY_IN_INDIVIDUALS;
rc = tsk_table_collection_simplify(&reference,samples.data(),samples.size(),flags,nullptr);
if (rc<0) handle_error("simplify resident WF reference",rc);
std::vector<tsk_bool_t> keep(n,0);
for (int i=0;i<n;++i) reference.nodes.flags[i] = 0;
for (int i : samples) {
    keep[i] = 1;
    reference.nodes.flags[i] = TSK_NODE_IS_SAMPLE;
}
auto &edges = reference.edges;
for (tsk_size_t i=0;i<edges.num_rows;++i) keep[edges.parent[i]] = keep[edges.child[i]] = 1;
rc = tsk_node_table_keep_rows(&reference.nodes,keep.data(),0,index.data());
if (rc<0) handle_error("filter resident WF reference",rc);
for (tsk_size_t i=0;i<edges.num_rows;++i) {
    edges.parent[i] = index[edges.parent[i]];
    edges.child[i] = index[edges.child[i]];
}
for (tsk_size_t i=0;i<reference.mutations.num_rows;++i)
    reference.mutations.node[i] = index[reference.mutations.node[i]];
