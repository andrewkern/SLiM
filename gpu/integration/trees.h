#pragma once
#include "gpu/integration/state.h"
#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifdef SLIM_GPU_RESIDENT
// The resident spatial population lives with the nonWF tick in community.cpp.
namespace spatial {
bool trySimplify(Species &species);
bool exportTree(Species &species, tsk_table_collection_t &output);
}
#endif

namespace slim_gpu {

// Large DMA targets stay owned by tskit after the transfer. Request
// huge pages for the aligned interior without changing how they are freed.
template<class T> T *treeColumn(size_t n) {
    size_t bytes=n*sizeof(T);
    auto *p=static_cast<T *>(tsk_malloc(bytes));
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr uintptr_t boundary=2u<<20;
    if (p && bytes>=2*boundary && !std::getenv("SLIM_GPU_SMALL_PAGES")) {
        uintptr_t first=(uintptr_t(p)+boundary-1)&~(boundary-1);
        uintptr_t end=(uintptr_t(p)+bytes)&~(boundary-1);
        madvise(reinterpret_cast<void *>(first),end-first,MADV_HUGEPAGE);
    }
#endif
    return p;
}

inline bool sortEdges(tsk_table_sorter_t &sorter) {
    auto &edges = sorter.tables->edges;
    auto &nodes = sorter.tables->nodes;
    if (!slim_gpu::runtime.use("SLIM_GPU_TREES") || edges.num_rows < 4096 ||
        !treeSortFits(nodes.num_rows,edges.num_rows)) return false;
    TreeClock sortClock("sort");
    sortTreeEdges(int(edges.num_rows), int(nodes.num_rows), edges.parent, edges.child,
                  edges.left, edges.right, nodes.time);
    return true;
}

// A simplified WF export modifies node, individual and mutation data
// and metadata schemas. Its sorted edge coordinates and endpoints are
// read-only. Share just those four columns for the duration of the dump.
struct WFOutputEdges {
    bool shared=false;
    double *left=nullptr,*right=nullptr;
    tsk_id_t *parent=nullptr,*child=nullptr;
    int copy(const tsk_table_collection_t &src,tsk_table_collection_t &output,bool simplifiedWF) {
        const auto &edges=src.edges;
        if (!simplifiedWF || !slim_gpu::runtime.use("SLIM_GPU_TREES") || edges.num_rows<4096 ||
            edges.metadata_length || std::getenv("SLIM_GPU_COPY_EDGES"))
            return tsk_table_collection_copy(&src,&output,0);
        tsk_table_collection_t view=src;
        view.edges.num_rows=0;
        view.indexes={};
        int rc=tsk_table_collection_copy(&view,&output,0);
        if (rc<0) return rc;
        auto &out=output.edges;
        // tskit enables edge metadata on output even if the live
        // recording disabled it. Keep its normal empty offset column.
        auto *offset=static_cast<tsk_size_t *>(tsk_calloc(edges.num_rows+1,sizeof(tsk_size_t)));
        if (!offset) return TSK_ERR_NO_MEMORY;
        std::free(out.metadata_offset);
        out.metadata_offset=offset;
        shared=true;
        left=out.left;
        right=out.right;
        parent=out.parent;
        child=out.child;
        out.left=edges.left;
        out.right=edges.right;
        out.parent=edges.parent;
        out.child=edges.child;
        out.num_rows=out.max_rows=edges.num_rows;
        return 0;
    }
    void detach(tsk_table_collection_t &output) {
        if (!shared) return;
        auto &out=output.edges;
        out.left=left;
        out.right=right;
        out.parent=parent;
        out.child=child;
        out.num_rows=out.max_rows=0;
    }
};

inline int buildTreeIndex(tsk_table_collection_t &t,bool fresh=false) {
    auto &e = t.edges;
    if (!slim_gpu::runtime.use("SLIM_GPU_TREES") || e.num_rows<4096 ||
        !treeSortFits(t.nodes.num_rows,e.num_rows))
        return tsk_table_collection_build_index(&t,0);
    TreeClock clock("output_index");
    // Only the very call that publishes a simplified resident window
    // can reuse the GPU edge array. No intervening script can edit it.
    auto view=t;
    if (fresh) {
        view.edges.num_rows=0;
        view.indexes={};
    }
    int rc = int(tsk_table_collection_check_integrity(&view,TSK_CHECK_EDGE_ORDERING));
    if (rc) return rc;
    // tskit permits arbitrary parent IDs within a time tie. The single
    // stable pass per endpoint needs the stricter order produced by SLiM.
    if (!fresh) {
        for (tsk_size_t i=1;i<e.num_rows;++i)
            if (e.parent[i-1]>e.parent[i] && t.nodes.time[e.parent[i-1]]==t.nodes.time[e.parent[i]])
                return tsk_table_collection_build_index(&t,0);
    }
    auto *insert=slim_gpu::treeColumn<tsk_id_t>(e.num_rows);
    auto *remove=slim_gpu::treeColumn<tsk_id_t>(e.num_rows);
    if (!insert || !remove) {
        std::free(insert);
        std::free(remove);
        return TSK_ERR_NO_MEMORY;
    }
    if (fresh) {
        if (!wfIndexRecords(int(t.nodes.num_rows),int(t.sequence_length),int(e.num_rows),insert,remove)) {
            std::free(insert);
            std::free(remove);
            return tsk_table_collection_build_index(&t,0);
        }
    } else indexSortedEdges(int(e.num_rows),e.left,e.right,insert,remove);
    return tsk_table_collection_takeset_indexes(&t,insert,remove);
}

inline int sortTables(tsk_table_sorter_t &sorter, bool residentEdges, bool deferSites) {
    if (residentEdges) sorter.sort_edges = nullptr;
    tsk_bookmark_t skip{};
    skip.sites = sorter.tables->sites.num_rows;
    skip.mutations = sorter.tables->mutations.num_rows;
    return tsk_table_sorter_run(&sorter, deferSites ? &skip : nullptr);
}

// Include the deferred rows in SLiM's adaptive simplification schedule.
// Each pending event creates one site and one mutation.
inline uint64_t pendingRows() {
    generationLoop().drain();
    auto &window = treeWindow();
    return uint64_t(window.nodeCount()) + window.edgeCount + 2*wfPool().pending.size();
}

// A multi-deme cohort uses population-map order on the device. Flatten
// its current SLiM pointers only when the host actually needs the rows.
inline Individual **liveIndividuals(Population &population,void *current) {
    if (current) return static_cast<Individual **>(current);
    static std::vector<Individual *> live;
    live.clear();
    for (auto &entry : population.subpops_) {
        const auto &individuals = entry.second->parent_individuals_;
        live.insert(live.end(),individuals.begin(),individuals.end());
    }
    if (live.size()!=size_t(wfN())) std::abort();
    return live.data();
}

inline uint64_t nodeAndEdgeRows(const tsk_table_collection_t &tables) {
    auto &records = wfRecords();
    if (records.active()) return uint64_t(records.nodes) + records.edges;
    return uint64_t(tables.nodes.num_rows) + tables.edges.num_rows;
}

// Pending mutations use virtual node IDs until the next window flush.
inline double nodeTime(const tsk_node_table_t &nodes, tsk_id_t id) {
    auto &window = treeWindow();
    if (window.rows.empty()) return nodes.time[id];
    return window.timeForNode(id);
}

} // namespace slim_gpu
