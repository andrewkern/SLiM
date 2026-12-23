// Run before the usual tree-window flush, only at scheduled WF
// simplifications. Host-only operations still see complete tskit tables.
auto tryRecords = [&]() -> bool {
    auto &win = treeWindow();
    auto &recorded = wfRecords();
    auto &late=wfLate();
    if ((!generationLoop().active && !late.active()) || win.rows.empty() ||
        (!remembered_nodes_.empty() && !late.active()) ||
        running_coalescence_checks_ || chromosomes_.size()!=1 ||
        std::getenv("SLIM_GPU_HOST_RECORDS") || std::getenv("SLIM_GPU_HOST_SCHEDULE") ||
        std::getenv("SLIM_GPU_STOCK_SITES")) return false;
    TreeClock recording("resident_records");
    auto &tables = treeseq_[0].tables_;
    auto &mutations = tables.mutations;
    auto &sites = tables.sites;
    if ((tables.individuals.num_rows && !late.active()) || tables.edges.metadata_length || sites.metadata_length ||
        sites.ancestral_state_length || mutations.metadata_length || mutations.num_rows>wfTreeLimit ||
        haplosome_metadata_size_!=sizeof(HaplosomeMetadataRec)) return false;

    // Monotone birth times let us order tied mutations by input node ID.
    // Imported metadata, remembered samples and custom ordering stay on
    // the general path. The seed tables are copied just once per stretch.
    for (size_t j=1;j<win.rows.size();++j)
        if (win.rows[j].time>=win.rows[j-1].time) return false;
    std::vector<WFRecordedNode> seedNodes;
    std::vector<WFEdge> seedEdges;
    if (!recorded.active()) {
        auto &node = tables.nodes;
        auto &edge = tables.edges;
        if (node.num_rows!=(tsk_size_t)win.first || node.num_rows>wfTreeLimit ||
            edge.num_rows>wfTreeLimit || !node.num_rows) return false;
        seedNodes.resize(node.num_rows);
        seedEdges.resize(edge.num_rows);
        for (int j=0;j<win.first;++j) {
            if (node.metadata_offset[j+1]-node.metadata_offset[j]!=sizeof(HaplosomeMetadataRec) ||
                node.individual[j]!=TSK_NULL || (node.flags[j]&~TSK_NODE_IS_SAMPLE) ||
                !std::isfinite(node.time[j]) || (j && node.time[j]>node.time[j-1])) return false;
            HaplosomeMetadataRec meta;
            std::memcpy(&meta,node.metadata+node.metadata_offset[j],sizeof(meta));
            seedNodes[j] = {node.time[j],meta.haplosome_id_,node.population[j],meta.is_vacant_[0]};
        }
        if (win.rows.front().time>=node.time[win.first-1]) return false;
        for (size_t j=0;j<seedEdges.size();++j) {
            if (edge.left[j]!=int(edge.left[j]) || edge.right[j]!=int(edge.right[j])) return false;
            seedEdges[j] = {int(edge.left[j]),int(edge.right[j]),edge.parent[j],edge.child[j]};
        }
    }
    static std::vector<WFMutation> mapped;
    static std::vector<int> siteOrder, fresh;
    auto &pool = wfPool();
    if (mutations.num_rows+pool.pending.size()>wfTreeLimit) return false;
    int count = int(mutations.num_rows);
    if (win.firstMutation<0 || win.firstMutation>count) return false;
    int nodeLimit = win.base()+wfHaplosomes();
    mapped.resize(count);
    for (int j=0;j<count;++j) {
        int node = mutations.node[j];
        if (j<win.firstMutation ? (node<0 || node>=win.first) : (node<win.first || node>=nodeLimit)) return false;
        double position = sites.position[mutations.site[j]];
        if (mutations.parent[j]!=TSK_NULL || !std::isfinite(mutations.time[j]) ||
            (j && mutations.site[j]<mutations.site[j-1]) || position!=int(position)) return false;
        mapped[j] = {mutations.node[j],int(position)};
    }
    WritePopulationTable(&tables);
    bool check = std::getenv("SLIM_GPU_CHECK_TREES")!=nullptr;
    tsk_table_collection_t reference{};
    if (check) {
#include "gpu/trees/wf_check_records.inc"
    }
    // Leave the host mutation node IDs untouched until the device accepts
    // the batch. A fallback can still emit the original pending window.
    fresh.clear();
    if (count>win.firstMutation) fresh.assign(mutations.node+win.firstMutation,mutations.node+count);
    // No remembered individuals, callbacks, removals or stacking
    // replacement in this interval. A new allele lost before this
    // simplification has no sampled descendant at its coordinate.
    for (const auto &row : pool.pending) {
        auto &event = pool.entries[row.id];
        if (pool.slots[row.id]!=WFPool::Live) continue;
        fresh.push_back(row.node);
        mapped.push_back({row.node,event.position});
    }
    count = int(mapped.size());
    siteOrder.resize(count);
    int retained, newNodes, newEdges;
    int generations = int(win.rows.size());
    const auto *layout = win.layout.initial ? &win.layout : nullptr;
    if (win.deviceExtras && layout && !count && !std::getenv("SLIM_GPU_NO_REACH"))
        retained=wfCompactCrossovers(generations,win.first,win.end,*layout,win.deviceExtras);
    else
        compactWindow(generations,true,win.first,fresh.data(),int(fresh.size()),retained,nullptr,layout);
    for (int j=win.firstMutation;j<count;++j) mapped[j].node = fresh[j-win.firstMutation];
    WFRecordInput input{win.first,recorded.active() ? recorded.edges : int(seedEdges.size()),win.end,
        generations,win.rows.data(),win.bases.empty() ? nullptr : win.bases.data(),
        win.deviceExtras ? win.deviceExtras : int(win.extra.size()),win.deviceExtras ? nullptr : win.extra.data(),
        recorded.active() ? nullptr : seedNodes.data(),seedEdges.data(),layout,win.regions.data(),int(win.regions.size()),recorded.unsorted};
    if (!wfRecordSimplify(input,retained,count,mapped.data(),count ? siteOrder.data() : nullptr,
                          newNodes,newEdges)) {
        if (check) tsk_table_collection_free(&reference);
        return false;
    }
    pool.publish(true);
    if (count) {
        int err;
        const double *nodeTimes = nullptr;
#include "gpu/trees/wf_emit_sites.inc"
    }
    recorded.unsorted = false;
    recorded.nodes = newNodes;
    recorded.edges = newEdges;
    recorded.width = wfHaplosomes();
    recorded.lastOffset = win.nodeCount()-recorded.width;
    recorded.pid = win.rows.back().pid;
    if (generations==1) recorded.parents = win.basePids;
    else recorded.parents.consecutive(win.rows[generations-2].pid);
    recorded.current = win.current;
    recorded.restore = [this]() {
#include "gpu/trees/wf_restore_records.inc"
    };
    int windowNodes = win.nodeCount();
    win.clear();
    if (late.active()) {
        // All remembered individuals were added during this late()
        // phase and are already part of the sampled final cohort.
        int first=newNodes-recorded.width;
        for (auto &id:remembered_nodes_) id=first+(id-late.base);
        recorded.flush();
        late.publish(tables.nodes.individual,first);
        ++recorded.exports;
        if (!generationLoop().active) inheritance().size=0;
    }
    if (check) {
        recorded.restore();
        if (!tsk_table_collection_equals(&reference,&tables,0))
            EIDOS_TERMINATION << "GPU resident tree mismatch at tick " << community_.Tick() << EidosTerminate();
        tsk_table_collection_free(&reference);
    }
    simplify_elapsed_ = 0;
#include "gpu/trees/wf_sweep.inc"
    if (std::getenv("SLIM_GPU_TREE_TIMING"))
        std::cerr << "WINDOW_ROWS 1 " << windowNodes << " " << retained << std::endl;
    static int calls = 0;
    if (slim_gpu::runtime.reports)
        std::cerr << "WF_RECORDS " << ++calls << " " << newNodes << " " << newEdges << std::endl;
    reportSimplify(true);
    return true;
};
if (tryRecords()) return;
wfPool().finish();
