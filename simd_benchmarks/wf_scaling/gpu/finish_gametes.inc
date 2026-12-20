if (editCount) {
    buildGametes(editCount, outputSize);
    for (int k=0; k<editCount; ++k) {
        const auto &edit = edits->edits[k];
        auto &job = pending[k];
        int n = edits->lengths[k];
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
        job.result->emplace_back_bulk(ids, n);
    }
}
