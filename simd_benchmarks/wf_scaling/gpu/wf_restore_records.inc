// Reconstruct tskit columns only on a host boundary. A later unsimplified
// window, if present, will assign the current cohort's node/pedigree IDs.
TreeClock timer("restore_records");
auto &saved = wfRecords();
auto &dest = treeseq_[0].tables_;
const int width = wfHaplosomes();
int n = saved.nodes, e = saved.edges;
std::vector<WFRecordedNode> nodes(n);
std::vector<WFEdge> edges(e);
static std::vector<HaploIndex> sources;
sources.resize(width);
bool latest = treeWindow().rows.empty();
wfReadRecords(n,e,nodes.data(),edges.data(),saved.generations,latest ? sources.data() : nullptr);
std::vector<tsk_flags_t> flags(n);
std::vector<double> times(n), left(e), right(e);
std::vector<tsk_id_t> pop(n), parents(e), children(e);
std::vector<HaplosomeMetadataRec> metadata(n);
std::vector<tsk_size_t> offsets(n+1);
for (int j=0;j<n;++j) {
    flags[j] = j>=n-width ? TSK_NODE_IS_SAMPLE : 0;
    times[j] = nodes[j].time;
    pop[j] = nodes[j].pop;
    metadata[j].haplosome_id_ = nodes[j].haplosome;
    metadata[j].is_vacant_[0] = nodes[j].vacant;
    offsets[j+1] = size_t(j+1)*sizeof(metadata[0]);
}
for (int j=0;j<e;++j) {
    auto row = edges[j];
    parents[j] = row.parent;
    children[j] = row.child;
    left[j] = row.left;
    right[j] = row.right;
}
int rc = tsk_node_table_set_columns(&dest.nodes,n,flags.data(),times.data(),pop.data(),nullptr,
                                    reinterpret_cast<const char *>(metadata.data()),offsets.data());
if (rc<0) handle_error("restore WF nodes",rc);
rc = tsk_edge_table_set_columns(&dest.edges,e,left.data(),right.data(),parents.data(),children.data(),nullptr,nullptr);
if (rc<0) handle_error("restore WF edges",rc);
if (latest) {
    auto **live = static_cast<Individual **>(saved.current);
    auto pid = [&](int j) {
        int parent = sources[j]>>1;
        return saved.generations==1 ? saved.basePids[parent] : saved.previous+parent;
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
