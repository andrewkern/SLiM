auto &edges = *static_cast<tsk_edge_table_t *>(treeRequest().edges);
auto &w = treeWindow();
int g = int(w.rows.size())-1;
int n = Inheritance::size;
w.parentPid.resize(n);
int more=0;
for (int i=0;i<n;++i) {
    int p = sources[i]>>1;
    w.parentPid[i] = g ? w.rows[g-1].pid+p : source_subpop.parent_individuals_[p]->PedigreeID();
    more += treeCuts[i]>0;
}
// Stock multi-event edges arrive in increasing child order. Encode the
// strand relative to the GPU source so compaction can remap both parents.
for (size_t i=edgeStart;i<edges.num_rows;++i) {
    int id = edges.child[i]-w.first, j = id-g*n;
    if (j<0 || j>=n) std::abort();
    if (treeCuts[j]==-2) ++more;
    treeCuts[j]=-2;
    int base = w.parent(sources[j]>>1);
    int strand = edges.parent[i]-base;
    if (strand<0 || strand>1) std::abort();
    w.extra.push_back({int(edges.left[i]),int(edges.right[i]),strand ^ int(sources[j]&1),id});
}
if (edges.num_rows!=edgeStart && tsk_edge_table_truncate(&edges,edgeStart)<0) std::abort();
w.edgeCount += n+more;
storeWindow(g,sources,treeCuts);
