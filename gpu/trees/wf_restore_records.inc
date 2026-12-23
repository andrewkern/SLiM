// Reconstruct tskit columns only on a host boundary. A later unsimplified
// window, if present, will assign the current cohort's node/pedigree IDs.
TreeClock timer("restore_records");
auto &saved = wfRecords();
auto &dest = treeseq_[0].tables_;
const int width = saved.width;
int n = saved.nodes, e = saved.edges;
std::vector<WFRecordedNode> nodes(n);
static std::vector<HaploIndex> sources;
sources.resize(width);
bool latest = treeWindow().rows.empty() && !wfLate().active() && !saved.unsorted;
wfReadRecords(n,nodes.data(),saved.lastOffset,latest ? sources.data() : nullptr);
// As with the edge table below, build each fixed-width column once.
auto *flags = slim_gpu::treeColumn<tsk_flags_t>(n);
auto *times = slim_gpu::treeColumn<double>(n);
auto *pop = slim_gpu::treeColumn<tsk_id_t>(n);
auto *metadata = slim_gpu::treeColumn<HaplosomeMetadataRec>(n);
auto *offsets = slim_gpu::treeColumn<tsk_size_t>(n+1);
if (!flags || !times || !pop || !metadata || !offsets) {
    std::free(flags);
    std::free(times);
    std::free(pop);
    std::free(metadata);
    std::free(offsets);
    handle_error("allocate WF nodes",TSK_ERR_NO_MEMORY);
}
offsets[0] = 0;
for (int j=0;j<n;++j) {
    flags[j] = j>=n-width ? TSK_NODE_IS_SAMPLE : 0;
    times[j] = nodes[j].time;
    pop[j] = nodes[j].pop;
    metadata[j].haplosome_id_ = nodes[j].haplosome;
    metadata[j].is_vacant_[0] = nodes[j].vacant;
    offsets[j+1] = size_t(j+1)*sizeof(metadata[0]);
}
int rc = tsk_node_table_takeset_columns(&dest.nodes,n,flags,times,pop,nullptr,
                                        reinterpret_cast<char *>(metadata),offsets);
if (rc<0) handle_error("restore WF nodes",rc);
// This bundled tskit leaves the previous allocation limit in place.
dest.nodes.max_metadata_length=dest.nodes.metadata_length;
// Give the table ownership of the download buffers. This avoids
// materializing a second complete copy of the edge table on the host.
auto *left = slim_gpu::treeColumn<double>(e);
auto *right = slim_gpu::treeColumn<double>(e);
auto *parents = slim_gpu::treeColumn<tsk_id_t>(e);
auto *children = slim_gpu::treeColumn<tsk_id_t>(e);
if (!left || !right || !parents || !children) {
    std::free(left);
    std::free(right);
    std::free(parents);
    std::free(children);
    handle_error("allocate WF edges",TSK_ERR_NO_MEMORY);
}
wfReadEdges(e,left,right,parents,children);
rc = tsk_edge_table_takeset_columns(&dest.edges,e,left,right,parents,children,nullptr,nullptr);
if (rc<0) handle_error("restore WF edges",rc);
dest.edges.max_metadata_length=0;
// takeset_columns() constructs empty metadata even with NO_METADATA.
// SLiM does not extend those offsets when appending subsequent edges.
// Restore the null columns used by tsk_edge_table_init() in this mode.
if (dest.edges.options & TSK_TABLE_NO_METADATA) {
    tsk_safe_free(dest.edges.metadata);
    tsk_safe_free(dest.edges.metadata_offset);
}
if (latest) {
    auto **live = slim_gpu::liveIndividuals(population_,saved.current);
    auto pid = [&](int j) {
        return saved.parents[sources[j]>>1];
    };
    for (int j=0;j<width/2;++j) {
        auto *ind = live[j];
        ind->SetTskitNodeIdBase(n-width+2*j);
        ind->SetPedigreeID(saved.pid+j);
        ind->SetParentPedigreeID(pid(2*j),pid(2*j+1));
        ind->migrant_ = false;
        for (int h=0;h<2;++h) ind->haplosomes_[h]->haplosome_id_ = 2*(saved.pid+j)+h;
    }
}
RecordTablePosition();
