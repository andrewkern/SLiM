// The assembly warp has already found the insertion point. Emit the new
// allele followed by older alleles in reverse order, then substitutions.
// Multi-event CPU gametes have already appended their own complete rows.
if (batchStates && editCount) {
    TreeClock stateTimer("mutation_states");
    auto &sites = stateTables->sites;
    auto &mut = stateTables->mutations;
    if (sites.num_rows-firstSite != mut.num_rows-firstState) std::abort();
    auto *block = mutation_block_->mutation_buffer_;
    static std::vector<double> positionsOut, timesOut;
    static std::vector<tsk_id_t> siteIds, nodeIds;
    static std::vector<tsk_size_t> zeros, offsets;
    static std::vector<slim_mutationid_t> alleles;
    positionsOut.clear();
    nodeIds.clear();
    alleles.clear();
    offsets.clear();
    offsets.push_back(0);

    // Only runs with more than one inherited allele at this exact site
    // need a host copy. Gather them in one batch before walking stacks.
    auto inherited = [&](int k) -> const MutationRun * {
        // With device lookup the new run is the only host token we need.
        if (deviceInputs) return pending[k].result;
        const auto &e = edits->edits[k];
        return e.breakpoint >= 0 && e.position >= e.breakpoint ? pending[k].right : pending[k].left;
    };
    static uintptr_t stacks[EditBatch::capacity];
    int deep = 0;
    for (int k=0; k<editCount; ++k)
        if (edits->results[k].previous == EditResult::stacked)
            stacks[deep++] = reinterpret_cast<uintptr_t>(inherited(k));
    if (deep) restoreGametes<MutationRun>(stacks, deep);

    tsk_size_t next = firstState;
    auto copyFallback = [&]() {
        if (mut.site[next] != tsk_id_t(firstSite+(next-firstState))) std::abort();
        positionsOut.push_back(sites.position[mut.site[next]]);
        nodeIds.push_back(mut.node[next]);
        auto start = mut.derived_state_offset[next], len = mut.derived_state_offset[next+1]-start;
        if (len % sizeof(slim_mutationid_t)) std::abort();
        size_t old = alleles.size();
        alleles.resize(old+len/sizeof(slim_mutationid_t));
        if (len) std::memcpy(alleles.data()+old, mut.derived_state+start, len);
        offsets.push_back(alleles.size()*sizeof(slim_mutationid_t));
        ++next;
    };
    int singles = 0;
    for (int k=0; k<editCount; ++k) {
        const auto &e = edits->edits[k];
        if (e.mutation < 0) continue;
        int node = window.base()+mutationChild[k];
        while (next<mut.num_rows && mut.node[next]<node) copyFallback();
        positionsOut.push_back(e.position);
        nodeIds.push_back(node);
        alleles.push_back(block[e.mutation].mutation_id_);
        int prev = edits->results[k].previous;
        if (prev >= 0) {
            ++singles;
            alleles.push_back(block[prev].mutation_id_);
        } else if (prev == EditResult::stacked) {
            auto *run = inherited(k);
            for (int m=run->size()-1; m>=0; --m) {
                if ((*run)[m] == e.mutation) continue;
                auto &old = block[(*run)[m]];
                if (old.position_ < e.position) break;
                if (old.position_ == e.position) alleles.push_back(old.mutation_id_);
            }
        }
        if (!chr.treeseq_substitutions_map_.empty()) {
            auto range = chr.treeseq_substitutions_map_.equal_range(e.position);
            for (auto it=range.first; it!=range.second; ++it)
                alleles.push_back(it->second->mutation_id_);
        }
        offsets.push_back(alleles.size()*sizeof(slim_mutationid_t));
    }
    while (next<mut.num_rows) copyFallback();
    size_t rows = nodeIds.size();
    if (rows) {
        if (std::getenv("SLIM_GPU_TREE_TIMING"))
            std::cerr << "STATE_ROWS " << rows << " " << singles << " " << deep << " "
                      << mut.num_rows-firstState << std::endl;
        if (next!=firstState && (tsk_mutation_table_truncate(&mut,firstState)<0 ||
                                 tsk_site_table_truncate(&sites,firstSite)<0)) std::abort();
        zeros.resize(rows+1,0);
        timesOut.assign(rows,window.rows.back().time);
        siteIds.resize(rows);
        for (size_t i=0; i<rows; ++i) siteIds[i] = firstSite+i;
        int err = tsk_site_table_append_columns(&sites,rows,positionsOut.data(),"",zeros.data(),
                                                nullptr,nullptr);
        if (err>=0) err = tsk_mutation_table_append_columns(&mut,rows,siteIds.data(),nodeIds.data(),
            nullptr,timesOut.data(),reinterpret_cast<const char *>(alleles.data()),offsets.data(),nullptr,nullptr);
        if (err<0) EIDOS_TERMINATION << "GPU mutation row append failed " << err << EidosTerminate();
    }
}
