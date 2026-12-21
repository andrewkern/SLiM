view.countedPool = view.weightedPool = 0;
if (editCount) {
    auto &raw = tallyArena();
    int base = residentEdits && outputSize <= arenaCapacity()-raw.offset ? raw.offset : -1;
    buildGametes(editCount, outputSize, base, audit, plan.tick & 1, batchStates, deviceInputs);
    static const bool hostCounts = std::getenv("SLIM_GPU_HOST_COUNTS") != nullptr;
    if (deviceInputs && !hostCounts) {
        const auto &pool = chr.ChromosomeMutationRunContextForThread(0).in_use_pool_;
        if (queueRunCounts(pool.data(),pool.size(),plan.tick & 1)) view.countedPool = int(pool.size());
    }
    if (base >= 0) {
        int used = deviceInputs ? edits->used : outputSize;
        raw.offset += used;
        editTraffic().edits += editCount;
        editTraffic().reserved += used;
    }
    for (int k=0; k<editCount; ++k) {
        const auto &edit = edits->edits[k];
        auto &job = pending[k];
        int n = edits->results[k].length;
        auto *ids = edits->ids+edit.offset;
        if (audit) {
            // Independent ordered scan, with no binary searches.
            int seen = 0;
            auto expect = [&](int id) {
                if (seen >= n || ids[seen++] != id) {
                    std::cerr << "GPU gamete mismatch at tick " << community_.Tick()
                              << " edit " << k << std::endl;
                    std::abort();
                }
            };
            bool insert = edit.mutation >= 0;
            for (int side=0; side<2; ++side) {
                auto *run = side ? job.right : job.left;
                for (int i=0; i<run->size(); ++i) {
                    int id = (*run)[i];
                    auto pos = mutation_block_->mutation_buffer_[id].position_;
                    if ((edit.breakpoint >= 0 && pos >= edit.breakpoint) != bool(side)) continue;
                    if (insert && pos>edit.position) { expect(edit.mutation); insert = false; }
                    expect(id);
                }
            }
            if (insert) expect(edit.mutation);
            if (seen != n) std::abort();
        }
        if (base < 0 || audit) job.result->emplace_back_bulk(ids, n);
        if (base >= 0 && n) {
            uint64_t tag = audit ? uint64_t(raw.generation)<<32 : deviceOnly | (uint64_t(n)<<32);
            job.result->gpu_all_ = tag | uint32_t(base+edits->results[k].offset);
        }
    }
}
