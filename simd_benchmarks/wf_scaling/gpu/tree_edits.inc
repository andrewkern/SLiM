// Stock emits a derived state at mutation creation, in reverse stack order.
// The GPU run need not be read back unless an older mutation can occupy
// this site. Hash collisions only trigger an extra host lookup.
static uint32_t seenPosition[65536] = {};
static uint32_t stamp = 0;
int scanned = 0;
if (recordTrees && ++stamp == 0) {
    std::memset(seenPosition, 0, sizeof(seenPosition));
    ++stamp;
}
static int treeCuts[Inheritance::size];
tsk_size_t edgeStart = 0;
if (recordTrees) {
    std::fill_n(treeCuts, Inheritance::size, -1);
    treeRequest().children = p_subpop.child_individuals_.data();
    species_.SetCurrentNewIndividual(p_subpop.child_individuals_[0]);
    edgeStart = static_cast<tsk_edge_table_t *>(treeRequest().edges)->num_rows;
}
auto recordEdit = [&](Haplosome *dest, int j) {
    const auto &edit = edits->edits[editCount-1];
    int cut = treeCuts[j] = edit.breakpoint;
    if (edit.mutation < 0 || !species_.RecordingTreeSequenceMutations()) return;
    auto *block = mutation_block_->mutation_buffer_;
    int count;
    auto *registry = chr.MutationRegistry(&count);
    if (!count || registry[count-1] != edit.mutation) std::abort();
    for (; scanned<count-1; ++scanned)
        seenPosition[uint16_t(block[registry[scanned]].position_)] = stamp;
    static std::vector<Mutation *> derived;
    derived.clear();
    derived.push_back(block+edit.mutation);
    if (seenPosition[uint16_t(edit.position)] == stamp) {
        auto &job = pending[editCount-1];
        auto *source = cut >= 0 && edit.position >= cut ? job.right : job.left;
        uintptr_t input = reinterpret_cast<uintptr_t>(source);
        if (source->gpu_all_ & deviceOnly) restoreGametes<MutationRun>(&input, 1);
        for (int m=source->size()-1; m>=0; --m) {
            auto *old = block+(*source)[m];
            if (old->position_ < edit.position) break;
            if (old->position_ == edit.position) derived.push_back(old);
        }
    }
    species_.RecordNewDerivedState(dest, edit.position, derived);
};
