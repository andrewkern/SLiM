auto &edges = *static_cast<tsk_edge_table_t *>(treeRequest().edges);
auto &w = treeWindow();
int g = int(w.rows.size())-1;
int n = wfHaplosomes();
int more = 0, previous = -1;
for (int i=0; i<cutCount; ++i) more += sparseCuts[i].position > 0;
// Stock multi-event edges arrive in increasing child order. Encode the
// strand relative to the GPU source so compaction can remap both parents.
for (size_t i=edgeStart;i<edges.num_rows;++i) {
    int id = edges.child[i]-w.first, j = id-g*n;
    if (j<0 || j>=n) std::abort();
    if (previous == j) ++more;
    else sparseCuts[cutCount++] = {j,-2};
    previous = j;
    int base = w.parent(plan.sources[j]>>1);
    int strand = edges.parent[i]-base;
    if (strand<0 || strand>1) std::abort();
    w.extra.push_back({int(edges.left[i]),int(edges.right[i]),strand ^ int(plan.sources[j]&1),id});
}
if (edges.num_rows!=edgeStart && tsk_edge_table_truncate(&edges,edgeStart)<0) std::abort();
w.edgeCount += n+more;
storeWindow(n,g,sparseCuts.data(),cutCount);
