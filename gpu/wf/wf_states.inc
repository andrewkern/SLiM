// A complete event stream is in stock child/site order. Read only deeper
// inherited stacks from the arena. A single previous ID is in the reply.
auto &tables = *static_cast<tsk_table_collection_t *>(treeRequest().tables);
auto *block = mutation_block_->mutation_buffer_;
auto &pool = wfPool();
auto key = [&](int id) -> slim_mutationid_t {
    return pool.reserved(id) ? pool.entries[id].key : block[id].mutation_id_;
};
const int baseNode = window.first+item.generation*wfHaplosomes();
const double eventTime = window.rows[item.generation].time;
auto include = [&](int id) {
    // A substitution from an earlier tick is already in the map.
    int last = group.fates ? group.fates[id] : 0;
    return last>=0 || -last>=group.retiring;
};
auto readIDs = wfReadIDs;
#include "gpu/trees/derived_states.inc"
