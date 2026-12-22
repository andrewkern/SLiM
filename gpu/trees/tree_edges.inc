if (recordTrees && treeRequest().window) {
    TreeClock buffered("window");
#include "gpu/trees/window_edges.inc"
} else
// GPU source slots are the original parent index and starting strand.
// Multi-event stock crossovers have already appended their exact edges.
// Interleave these with GPU edges before replacing the temporary suffix.
if (recordTrees) {
    TreeClock edgeClock("edges");
    auto &edges = *static_cast<tsk_edge_table_t *>(treeRequest().edges);
    size_t extra = edges.num_rows-edgeStart;
    size_t capacity = wfHaplosomes() + editCount + extra;
    static std::vector<double> left, right;
    static std::vector<tsk_id_t> parentIds, childIds;
    left.resize(capacity); right.resize(capacity);
    parentIds.resize(capacity); childIds.resize(capacity);
    size_t written = 0, fallback = edgeStart;
    const double end = double(chr.last_position_)+1;
    for (int i=0; i<wfN(); ++i) {
        auto *child = p_subpop.child_individuals_[i];
        auto *a = source_subpop.parent_individuals_[sources[2*i]>>1];
        auto *b = source_subpop.parent_individuals_[sources[2*i+1]>>1];
        child->TrackParentage_Biparental(treeRequest().firstPid+i, *a, *b);
        for (int h=0; h<2; ++h) {
            int j = 2*i+h;
            tsk_id_t node = child->TskitNodeIdBase()+h;
            auto append = [&](double l, double r, tsk_id_t parent) {
                left[written] = l;
                right[written] = r;
                parentIds[written] = parent;
                childIds[written++] = node;
            };
            if (fallback < edges.num_rows && edges.child[fallback] == node) {
                do {
                    append(edges.left[fallback], edges.right[fallback], edges.parent[fallback]);
                    ++fallback;
                } while (fallback < edges.num_rows && edges.child[fallback] == node);
                continue;
            }
            int cut = treeCuts[j];
            int strand = sources[j]&1;
            tsk_id_t base = (h ? b : a)->TskitNodeIdBase();
            if (cut < 0) append(0, end, base+strand);
            else {
                if (cut) append(0, cut, base+strand);
                append(cut, end, base+1-strand);
            }
        }
    }
    if (fallback != edges.num_rows) std::abort();
    if (extra && tsk_edge_table_truncate(&edges, edgeStart) < 0) std::abort();
    int err = tsk_edge_table_append_columns(&edges, written, left.data(), right.data(),
                                            parentIds.data(), childIds.data(), nullptr, nullptr);
    if (err < 0) EIDOS_TERMINATION << "GPU tree edge append failed " << err << EidosTerminate();
}
