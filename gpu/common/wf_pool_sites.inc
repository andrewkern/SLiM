// Every proposed allele has its permanent ID, but no tskit site row
// is required until a host boundary or scheduled simplification. The
// enclosing window keeps the exact node and time of each new state.
auto &cache = wfPool();
static std::vector<double> pos, times;
static std::vector<tsk_id_t> sites, nodes;
static std::vector<tsk_size_t> zeros, offsets;
static std::vector<slim_mutationid_t> alleles;
size_t n = cache.pending.size();
pos.resize(n);
times.resize(n);
sites.resize(n);
nodes.resize(n);
zeros.resize(n+1,0);
offsets.resize(n+1);
alleles.clear();
alleles.reserve(2*n);
size_t rows = 0, inherited = 0;
for (const auto &row : cache.pending) {
    size_t first=inherited;
    if (row.previous==WFPool::stacked)
        inherited+=1+cache.inherited[first];
    if (liveOnly && cache.slots[row.id]!=WFPool::Live) continue;
    const auto &event = cache.entries[row.id];
    pos[rows] = event.position;
    times[rows] = when(row);
    sites[rows] = dest.sites.num_rows+rows;
    nodes[rows] = row.node;
    alleles.push_back(event.key);
    int id = row.previous;
    if (id>=0) alleles.push_back(cache.reserved(id) ? cache.entries[id].key :
                                  mutation_block_->mutation_buffer_[id].mutation_id_);
    if (id==WFPool::stacked)
        alleles.insert(alleles.end(),cache.inherited.begin()+first+1,cache.inherited.begin()+inherited);
    // WF publishes pending rows before changing the substitution map.
    // Look up fixed alleles only for states surviving this simplification.
    if (source && !source->treeseq_substitutions_map_.empty()) {
        auto range=source->treeseq_substitutions_map_.equal_range(event.position);
        for (auto it=range.first;it!=range.second;++it) alleles.push_back(it->second->mutation_id_);
    }
    offsets[++rows] = alleles.size()*sizeof(slim_mutationid_t);
}
if (rows) {
    int err = tsk_site_table_append_columns(&dest.sites,rows,pos.data(),"",zeros.data(),nullptr,nullptr);
    if (err>=0) err = tsk_mutation_table_append_columns(&dest.mutations,rows,sites.data(),nodes.data(),
        nullptr,times.data(),reinterpret_cast<const char *>(alleles.data()),offsets.data(),nullptr,nullptr);
    if (err<0) EIDOS_TERMINATION << "GPU pooled site append failed " << err << EidosTerminate();
}
