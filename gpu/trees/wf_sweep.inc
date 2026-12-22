// Trackers are block indices but the tree stores permanent 64-bit IDs.
// Reproduce the release order, including the replacement from the tail.
auto sweep = [&]() -> bool {
    TreeClock sweepClock("resident_sweep");
    auto &tracked = chromosomes_[0]->muts_tracked_by_treeseq_;
    if (tracked.empty()) return true;
    size_t derived = mutations.derived_state_length/sizeof(slim_mutationid_t);
    if (tracked.size()>(1u<<24) || derived>(1u<<24) ||
        mutations.derived_state_length%sizeof(slim_mutationid_t) ||
        std::getenv("SLIM_GPU_HOST_TRACKED")) return false;
    auto *block = mutation_block_->mutation_buffer_;
    static std::vector<slim_mutationid_t> ids;
    static std::vector<int> keep;
    size_t n = tracked.size();
    // Pool alleles were born under stack-only inheritance, with no
    // script edits, retained samples or fixations since entry. If one
    // were still in a surviving state, a live sample would carry it.
    // The swap/pop pass with no survivors visits slot 0, then the tail
    // in reverse order. Imported mutations still need the full lookup.
    bool allLost = pool.active() && std::all_of(tracked.begin(),tracked.end(),
                                               [&](int id) { return pool.reserved(id); });
    if (allLost && !check) {
        pool.recycle(tracked[0]);
        while (--n) pool.recycle(tracked[n]);
        tracked.clear();
        return true;
    }
    ids.resize(n);
    keep.resize(n+1);
    for (size_t i=0;i<n;++i) {
        if (pool.reserved(tracked[i])) {
            ids[i] = pool.entries[tracked[i]].key;
            continue;
        }
        const auto &mutation = block[tracked[i]];
        if (!mutation.retained_by_treeseq_ || mutation.mutation_id_<0) return false;
        ids[i] = mutation.mutation_id_;
    }
    if (!wfMarkTracked(int(n),ids.data(),int(derived),mutations.derived_state,keep.data())) return false;
    if (check) {
        std::vector<slim_mutationid_t> referenceIDs(derived);
        if (derived) std::memcpy(referenceIDs.data(),mutations.derived_state,mutations.derived_state_length);
        std::sort(referenceIDs.begin(),referenceIDs.end());
        for (size_t i=0;i<n;++i)
            if ((allLost && keep[i]) ||
                std::binary_search(referenceIDs.begin(),referenceIDs.end(),ids[i])!=bool(keep[i]))
                EIDOS_TERMINATION << "GPU WF tracked mutation mismatch at tick " << community_.Tick() << EidosTerminate();
    }
    for (size_t i=0;i<n;) {
        int id = tracked[i];
        auto *m = pool.reserved(id) ? nullptr : block+id;
        if (m) m->scratch_ = keep[i];
        if (keep[i]) ++i;
        else {
            --n;
            tracked[i] = tracked[n];
            keep[i] = keep[n];
            if (m) {
                m->retained_by_treeseq_ = false;
                m->Release();
            } else pool.recycle(id);
        }
    }
    tracked.resize(n);
    return true;
};
if (!sweep()) {
    wfPool().finish();
    _MarkAndSweepTrackedMutations();
}
