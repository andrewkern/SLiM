// Every proposed allele has its permanent ID, but no tskit site row
// is required until a host boundary or scheduled simplification. The
// enclosing window keeps the exact node and time of each new state.
auto &cache = wfPool();
auto &win = treeWindow();
auto &dest = *static_cast<tsk_table_collection_t *>(treeRequest().tables);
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
alleles.resize(2*n);
size_t rows = 0, used = 0;
const int cohort = wfHaplosomes();
for (const auto &row : cache.pending) {
    auto &event = cache.entries[row.id];
    if (liveOnly && event.state!=WFPool::Live) continue;
    pos[rows] = event.position;
    times[rows] = win.rows[(row.node-win.first)/cohort].time;
    sites[rows] = dest.sites.num_rows+rows;
    nodes[rows] = row.node;
    alleles[used++] = event.key;
    int id = row.previous;
    if (id>=0) alleles[used++] = cache.reserved(id) ? cache.entries[id].key :
                                                   mutation_block_->mutation_buffer_[id].mutation_id_;
    offsets[++rows] = used*sizeof(slim_mutationid_t);
}
if (rows) {
    int err = tsk_site_table_append_columns(&dest.sites,rows,pos.data(),"",zeros.data(),nullptr,nullptr);
    if (err>=0) err = tsk_mutation_table_append_columns(&dest.mutations,rows,sites.data(),nodes.data(),
        nullptr,times.data(),reinterpret_cast<const char *>(alleles.data()),offsets.data(),nullptr,nullptr);
    if (err<0) EIDOS_TERMINATION << "GPU WF pooled site append failed " << err << EidosTerminate();
}
