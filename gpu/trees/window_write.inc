TreeClock writeTime("write");
auto &win = treeWindow();
win.fetchExtras();
auto &t = treeseq_[0].tables_;
auto &mut = t.mutations;
const int width = wfHaplosomes();
int count = 0;
int mutations = int(mut.num_rows)-win.firstMutation;
// Pending mutations are the only tskit rows that refer to virtual nodes.
int stop = win.base()+width;
for (int i=win.firstMutation; i<int(mut.num_rows); ++i)
    if (mut.node[i]<win.first || mut.node[i]>=stop) std::abort();
// Only the last cohort needs its immediate parent pedigree IDs.
static std::vector<HaploIndex> lastSources;
lastSources.resize(width);
auto *links = compactWindow(win.rows.size(), simplify, win.first,
    mutations ? mut.node+win.firstMutation : nullptr, mutations, count, lastSources.data(),
    win.layout.initial ? &win.layout : nullptr);
static std::vector<tsk_flags_t> flagsOut;
static std::vector<double> timesOut, l, r;
static std::vector<tsk_id_t> pop, parents, childIds;
static std::vector<HaplosomeMetadataRec> meta;
static std::vector<tsk_size_t> offsetsOut;
flagsOut.resize(count,TSK_NODE_IS_SAMPLE);
timesOut.resize(count); pop.resize(count); meta.resize(count); offsetsOut.resize(count+1);
size_t capacity = 2*size_t(count)+win.extra.size();
if (l.size()<capacity) {
    l.resize(capacity); r.resize(capacity); parents.resize(capacity); childIds.resize(capacity);
}
int k=0;
size_t extra=0, generation=0, region=0;
for (int i=0;i<count;++i) {
    auto link = links[i];
    if (win.layout.initial) {
        while (win.layout.starts[generation+1]<=link.id) ++generation;
        while (region+1<win.regions.size() && win.regions[region+1].first<=link.id) ++region;
    } else generation = link.id/width;
    const auto &row = win.rows[generation];
    timesOut[i] = row.time;
    pop[i] = win.layout.initial ? win.regions[region].population : row.pop;
    meta[i].haplosome_id_ = 2*row.pid + (win.layout.initial ? link.id-win.layout.starts[generation] : link.id%width);
    meta[i].is_vacant_[0] = row.vacant[link.id&1];
    offsetsOut[i+1] = size_t(i+1)*sizeof(meta[0]);
    auto append = [&](int left, int right, int parent) {
        if (parent<0) parent = win.bases.empty() ? win.first+parent : win.bases[(parent+win.initialWidth())/2]+(parent&1);
        l[k]=left; r[k]=right; parents[k]=parent; childIds[k++]=win.first+i;
    };
    if (link.cut==-1) append(0,win.end,link.parent);
    else if (link.cut>=0) {
        if (link.cut) append(0,link.cut,link.parent);
        append(link.cut,win.end,link.other);
    } else {
        while (extra<win.extra.size() && win.extra[extra].child==link.id) {
            auto e=win.extra[extra++];
            append(e.left,e.right,e.parent ? link.other : link.parent);
        }
    }
}
if (extra!=win.extra.size()) std::abort();
int err = tsk_node_table_append_columns(&t.nodes,count,flagsOut.data(),timesOut.data(),
    pop.data(),nullptr,reinterpret_cast<const char *>(meta.data()),offsetsOut.data());
if (err<0) handle_error("window nodes",err);
err = tsk_edge_table_append_columns(&t.edges,k,l.data(),r.data(),parents.data(),childIds.data(),nullptr,nullptr);
if (err<0) handle_error("window edges",err);
if (std::getenv("SLIM_GPU_TREE_TIMING"))
    std::cerr << "WINDOW_ROWS " << simplify << " " << win.nodeCount() << " " << count << std::endl;
if (wfLate().active()) {
    wfLate().publish(t.nodes.individual,win.first+count-width);
    if (!generationLoop().active) inheritance().size=0;
    return;
}
// Retained IDs follow input order. All current diploids are samples
// and occupy the final contiguous block, including when scripts flush.
auto **live = slim_gpu::liveIndividuals(population_,win.current);
auto &last = win.rows.back();
auto parentPid = [&](int j) {
    int p = lastSources[j] >> 1;
    return win.rows.size()==1 ? win.basePids[p] : win.rows[win.rows.size()-2].pid+p;
};
for (int i=0;i<width/2;++i) {
    auto *ind=live[i];
    ind->SetTskitNodeIdBase(win.first+count-width+2*i);
    ind->SetPedigreeID(last.pid+i);
    ind->SetParentPedigreeID(parentPid(2*i),parentPid(2*i+1));
    ind->migrant_=false;
    for (int h=0;h<2;++h) ind->haplosomes_[h]->haplosome_id_=2*(last.pid+i)+h;
}
