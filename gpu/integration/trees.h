#pragma once
#include "gpu/integration/state.h"

#ifdef SLIM_GPU_RESIDENT
// The resident spatial population lives with the nonWF tick in community.cpp.
namespace spatial {
bool trySimplify(Species &species);
bool exportTree(Species &species, tsk_table_collection_t &output);
}
#endif

namespace slim_gpu {

inline bool sortEdges(tsk_table_sorter_t &sorter) {
    auto &edges = sorter.tables->edges;
    auto &nodes = sorter.tables->nodes;
    if (!std::getenv("SLIM_GPU_TREES") || edges.num_rows < 4096 ||
        edges.num_rows > (1u << 24) || nodes.num_rows > (1u << 24)) return false;
    TreeClock sortClock("sort");
    sortTreeEdges(int(edges.num_rows), int(nodes.num_rows), edges.parent, edges.child,
                  edges.left, edges.right, nodes.time);
    return true;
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
    if (window.layout.initial) {
        auto *starts = window.layout.starts;
        int generation = int(std::upper_bound(starts,starts+window.rows.size()+1,id-window.first)-starts)-1;
        return window.rows.at(generation).time;
    }
    return window.rows.at((id-window.first)/wfHaplosomes()).time;
}

} // namespace slim_gpu
