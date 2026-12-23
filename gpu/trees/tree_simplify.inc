// SLiM requests NO_FILTER_NODES and NO_UPDATE_SAMPLE_FLAGS. The simplifier
// copies the node table and allocates ancestry maps indexed by node ID.
// Present just the referenced nodes, retaining their relative order, then
// restore the original ID space for SLiM's shared node-table filtering.
auto simplify = [&]() -> int {
    auto &tables = tsinfo.tables_;
    auto &nodes = tables.nodes;
    auto &edges = tables.edges;
    auto &mutations = tables.mutations;
#include "gpu/trees/wf_tables.inc"
    if (!slim_gpu::runtime.use("SLIM_GPU_TREES") || !slim_gpu::runtime.use("SLIM_GPU_PRUNE") ||
        !slim_gpu::runtime.use("SLIM_GPU_COMPACT") || nodes.num_rows < 4096 ||
        nodes.num_rows > (1u << 24) || chromosomes_.size() != 1 ||
        !(flags & TSK_SIMPLIFY_NO_FILTER_NODES) || !(flags & TSK_SIMPLIFY_NO_UPDATE_SAMPLE_FLAGS))
        return tsk_table_collection_simplify(&tables, samples.data(), samples.size(), flags, nullptr);

    std::vector<tsk_id_t> id(nodes.num_rows, TSK_NULL);
    for (auto sample : samples) id[sample] = 0;
    for (tsk_size_t i=0; i<edges.num_rows; ++i) {
        id[edges.parent[i]] = 0;
        id[edges.child[i]] = 0;
    }
    // Leave mutation filtering and reassignment entirely to tskit.
    for (tsk_size_t i=0; i<mutations.num_rows; ++i) id[mutations.node[i]] = 0;
    std::vector<tsk_id_t> original;
    original.reserve(nodes.num_rows);
    for (tsk_size_t i=0; i<nodes.num_rows; ++i) {
        if (id[i] == TSK_NULL) continue;
        id[i] = original.size();
        original.push_back(i);
    }
    if (original.size()*2 >= nodes.num_rows)
        return tsk_table_collection_simplify(&tables, samples.data(), samples.size(), flags, nullptr);

    // With node filtering disabled, node metadata is never interpreted.
    std::vector<tsk_flags_t> nodeFlags(original.size());
    std::vector<double> times(original.size());
    std::vector<tsk_id_t> population(original.size()), individuals(original.size());
    for (size_t j=0; j<original.size(); ++j) {
        int i = original[j];
        nodeFlags[j] = nodes.flags[i];
        times[j] = nodes.time[i];
        population[j] = nodes.population[i];
        individuals[j] = nodes.individual[i];
    }
    auto local = samples;
    for (auto &sample : local) sample = id[sample];
    tsk_node_table_t temp{};
    int err = tsk_node_table_init(&temp, 0);
    if (err < 0) return err;
    err = tsk_node_table_append_columns(&temp, original.size(), nodeFlags.data(),
        times.data(), population.data(), individuals.data(), nullptr, nullptr);
    if (err >= 0) {
        auto remap = [&](const std::vector<tsk_id_t> &map) {
            for (tsk_size_t i=0; i<edges.num_rows; ++i) {
                edges.parent[i] = map[edges.parent[i]];
                edges.child[i] = map[edges.child[i]];
            }
            for (tsk_size_t i=0; i<mutations.num_rows; ++i)
                mutations.node[i] = map[mutations.node[i]];
        };
        remap(id);
        std::swap(nodes, temp);
        err = tsk_table_collection_simplify(&tables, local.data(), local.size(), flags, nullptr);
        std::swap(nodes, temp);
        if (err == 0) remap(original);
    }
    tsk_node_table_free(&temp);
    return err;
};
int ret = simplify();
