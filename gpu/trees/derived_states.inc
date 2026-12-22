// Append each event at its child node, with the inherited stack in
// reverse order and any older substitutions at this coordinate.
static std::vector<double> positionsOut, timesOut;
static std::vector<tsk_id_t> siteIds, nodeIds;
static std::vector<tsk_size_t> zeros, offsets;
static std::vector<slim_mutationid_t> alleles;
static std::vector<int> previous;
size_t rows = added.size();
positionsOut.resize(rows);
timesOut.assign(rows,eventTime);
siteIds.resize(rows);
nodeIds.resize(rows);
zeros.resize(rows+1,0);
offsets.resize(rows+1);
alleles.clear();
int singles = 0, deep = 0;
for (size_t k=0;k<rows;++k) {
    const auto &m = added[k];
    int pos = m.effect.position;
    positionsOut[k] = pos;
    siteIds[k] = tables.sites.num_rows+k;
    nodeIds[k] = baseNode+m.child;
    alleles.push_back(key(m.id));
    auto inherited = [&](int id) {
        if (include(id)) alleles.push_back(key(id));
    };
    if (stacks[k].depth==1) {
        ++singles;
        inherited(stacks[k].previous);
    } else if (stacks[k].depth>1) {
        ++deep;
        previous.resize(stacks[k].depth);
        readIDs(stacks[k].offset,stacks[k].depth,previous.data());
        for (int j=stacks[k].depth-1;j>=0;--j) inherited(previous[j]);
    }
    if (!chrom.treeseq_substitutions_map_.empty()) {
        auto range = chrom.treeseq_substitutions_map_.equal_range(pos);
        for (auto it=range.first;it!=range.second;++it) alleles.push_back(it->second->mutation_id_);
    }
    offsets[k+1] = alleles.size()*sizeof(slim_mutationid_t);
}
if (std::getenv("SLIM_GPU_TREE_TIMING"))
    std::cerr << "STATE_ROWS " << rows << " " << singles << " " << deep << " 0" << std::endl;
int err = tsk_site_table_append_columns(&tables.sites,rows,positionsOut.data(),"",zeros.data(),nullptr,nullptr);
if (err>=0) err = tsk_mutation_table_append_columns(&tables.mutations,rows,siteIds.data(),nodeIds.data(),
    nullptr,timesOut.data(),reinterpret_cast<const char *>(alleles.data()),offsets.data(),nullptr,nullptr);
if (err<0) EIDOS_TERMINATION << "GPU mutation row append failed " << err << EidosTerminate();
