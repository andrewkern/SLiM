// Methods of Residents. Acknowledged simplifications update live node
// IDs on the device. The mutation columns stay host-side so that normal
// SLiM lifetime and substitution bookkeeping still apply.
History history{};
std::vector<Family> families;
bool sortedFamilies = false;
static void handle_error(const std::string &message,int code) { Species::handle_error(message,code); }

bool loadRecords(Subpopulation &p,int n) {
    history = {};
    auto &sp = p.species_;
    if (!sp.RecordingTreeSequence()) return true;
    if (sp.running_treeseq_crosschecks_ || sp.running_coalescence_checks_ ||
        !sp.remembered_nodes_.empty() ||
        sp.haplosome_metadata_size_!=sizeof(HaplosomeMetadataRec)) return false;
    auto &t = sp.treeseq_[0].tables_;
    auto &a = t.nodes;
    auto &b = t.edges;
    if (t.individuals.num_rows || b.metadata_length || t.sites.metadata_length ||
        t.sites.ancestral_state_length || t.mutations.metadata_length ||
        !a.num_rows || !treeSimplifyFits(a.num_rows,b.num_rows,t.mutations.num_rows,true)) return false;
    history.nodes = int(a.num_rows);
    history.edges = int(b.num_rows);
    history.length = int(sp.Chromosomes()[0]->last_position_+1);
    history.mutations = sp.RecordingTreeSequenceMutations();
    std::vector<WFRecordedNode> nodes(history.nodes);
    std::vector<WFEdge> edges(history.edges);
    for (int i=0;i<history.nodes;++i) {
        if (a.metadata_offset[i+1]-a.metadata_offset[i]!=sizeof(HaplosomeMetadataRec) ||
            a.individual[i]!=TSK_NULL || (a.flags[i]&~TSK_NODE_IS_SAMPLE) ||
            !(a.time[i]>=-INT_MAX && a.time[i]<=0.) || a.time[i]!=int(a.time[i]) ||
            (i && a.time[i]>a.time[i-1])) return false;
        HaplosomeMetadataRec m;
        std::memcpy(&m,a.metadata+a.metadata_offset[i],sizeof(m));
        nodes[i] = {a.time[i],m.haplosome_id_,a.population[i],m.is_vacant_[0] | (a.flags[i] ? 256u : 0u)};
    }
    if (-sp.community_.tree_seq_tick_>=a.time[history.nodes-1]) return false;
    // With KEEP_INPUT_ROOTS every contributing interval below a
    // nonfounder remains covered, even after simplification. Imported
    // histories with partial roots still need interval-level checks.
    history.complete=true;
    std::vector<int64_t> spans(history.edges ? history.nodes : 0);
    for (int i=0;i<history.edges;++i) {
        if (b.left[i]!=int(b.left[i]) || b.right[i]!=int(b.right[i])) return false;
        edges[i] = {int(b.left[i]),int(b.right[i]),b.parent[i],b.child[i]};
        spans[b.child[i]]+=edges[i].right-edges[i].left;
    }
    for (auto span:spans) if (span && span!=history.length) { history.complete=false; break; }
    families.resize(n);
    for (int i=0;i<n;++i) {
        auto &ind = *p.parent_individuals_[i];
        if (ind.TskitNodeIdBase()<0 || ind.TskitNodeIdBase()>=history.nodes-1) return false;
        families[i] = {ind.pedigree_id_,ind.pedigree_p1_,ind.pedigree_p2_,
                       {ind.pedigree_g1_,ind.pedigree_g2_,ind.pedigree_g3_,ind.pedigree_g4_},
                       ind.reproductive_output_};
    }
    // Separate sexes keep birth IDs sorted within each sex only.
    sortedFamilies = !sp.SexEnabled() && std::is_sorted(families.begin(),families.end(),
                                    [](const Family &x,const Family &y) { return x.id<y.id; });
    importTrees(history,nodes.data(),edges.data(),n,families.data());
    return true;
}

void birthNodes(int births) {
    auto &sp = sub->species_;
    int64_t pid = births ? SLiM_GetNextPedigreeID() : 0;
    if (births>1) SLiM_UsedPedigreeID(pid+births-1);
    history.generation = {-double(sp.community_.tree_seq_tick_),pid,sub->subpopulation_id_,
        {sp.hap_metadata_1F_->is_vacant_[0],sp.hap_metadata_2F_->is_vacant_[0]}};
}

void birthStates(const WFStack *stacks) {
    TreeClock timer("spatial_states");
    auto &sp = sub->species_;
    auto &tables = sp.treeseq_[0].tables_;
    auto &chrom = *sp.Chromosomes()[0];
    auto *block = sub->population_.mutation_block_->mutation_buffer_;
    auto &cache = wfPool();
    if (cache.active() && chrom.treeseq_substitutions_map_.empty()) {
        auto start = cache.pending.size();
        for (size_t k=0;k<added.size();++k) {
            if (stacks[k].depth>1) break;
            cache.pending.push_back({added[k].id,history.nodes+added[k].child,stacks[k].previous});
        }
        if (cache.pending.size()==start+added.size()) return;
        cache.pending.resize(start);
    }
    cache.publish();
    auto key = [&](int id) -> slim_mutationid_t {
        return cache.reserved(id) ? cache.entries[id].key : block[id].mutation_id_;
    };
    auto include = [](int) { return true; };
    auto readIDs = readStack;
    const int baseNode = history.nodes;
    const double eventTime = history.generation.time;
#include "gpu/trees/derived_states.inc"
}

// An export without simplify() normally sorts sites and deduplicates
// them too. Only take the edge-only path when there are no such rows.
bool rawExportable() const {
    if (!bounded || !history.length || history.generation.time>=0. || wfPool().active()) return false;
    const auto &t=sub->species_.treeseq_[0].tables_;
    return !t.sites.num_rows && !t.mutations.num_rows && !t.migrations.num_rows;
}
TableColumns writeRecords(tsk_table_collection_t *out=nullptr,bool raw=false,
                          slim_gpu::TreeTransfer *transfer=nullptr) {
    auto &sp = sub->species_;
    auto &dest = out ? *out : sp.treeseq_[0].tables_;
    int n = history.nodes, e = history.edges;
    static_assert(sizeof(HaplosomeMetadataRec)==9 && TSK_NODE_IS_SAMPLE==1,
                  "Unexpected spatial node layout");
    TableColumns target{};
    if (out && e) {
        target.parent=slim_gpu::treeColumn<int>(e,transfer!=nullptr);
        target.child=slim_gpu::treeColumn<int>(e,transfer!=nullptr);
        target.left=slim_gpu::treeColumn<double>(e,transfer!=nullptr);
        target.right=slim_gpu::treeColumn<double>(e,transfer!=nullptr);
        target.insertion=slim_gpu::treeColumn<int>(e,transfer!=nullptr);
        target.removal=slim_gpu::treeColumn<int>(e,transfer!=nullptr);
        if (!target.parent || !target.child || !target.left || !target.right || !target.insertion || !target.removal)
            handle_error("allocate spatial tree columns",TSK_ERR_NO_MEMORY);
    }
    auto t = readTables(history,out ? size : 0,sortedFamilies,raw,target,transfer);
    int rc = tsk_node_table_set_columns(&dest.nodes,n,t.flags,t.time,t.population,nullptr,t.metadata,t.offset);
    if (rc<0) handle_error("restore spatial nodes",rc);
    if (out && e) rc = tsk_edge_table_takeset_columns(&dest.edges,e,target.left,target.right,
                                                      target.parent,target.child,nullptr,nullptr);
    else if (e) rc = tsk_edge_table_set_columns(&dest.edges,e,t.left,t.right,t.parent,t.child,nullptr,nullptr);
    else rc = tsk_edge_table_clear(&dest.edges);
    if (rc<0) handle_error("restore spatial edges",rc);
    if (!out) sp.RecordTablePosition();
    return t;
}

// A read-only tree export needs the living individuals, not their
// host-side haplosomes, fitness caches or mutation-run objects.
void output(tsk_table_collection_t &t,bool raw,slim_gpu::TreeTransfer *transfer) {
    TreeClock timer("spatial_export");
    // DerivedStatesToMetadata inspects the complete SLiM mutation block.
    wfPool().finish();
    auto &sp = sub->species_;
    auto rows = writeRecords(&t,raw,transfer);
    if (std::getenv("SLIM_GPU_CHECK_TREES")) {
        int rc = tsk_table_collection_build_index(&t,0);
        if (rc<0) handle_error("check spatial tree index",rc);
        if (!std::equal(rows.insertion,rows.insertion+history.edges,t.indexes.edge_insertion_order) ||
            !std::equal(rows.removal,rows.removal+history.edges,t.indexes.edge_removal_order))
            EIDOS_TERMINATION << "GPU spatial tree index mismatch" << EidosTerminate();
    }
    int rc = history.edges ? tsk_table_collection_takeset_indexes(&t,rows.insertion,rows.removal) :
        tsk_table_collection_build_index(&t,0);
    if (rc<0) handle_error("spatial tree indexes",rc);
    std::unordered_map<int64_t,int> ids;
    if (!sortedFamilies) for (int i=0;i<size;++i) ids[rows.live[i].id] = i;
    auto parent = [&](int64_t id,int index) -> tsk_id_t {
        if (sortedFamilies) return index;
        auto k = ids.find(id);
        return k==ids.end() ? TSK_NULL : k->second;
    };
    constexpr size_t width = sizeof(IndividualMetadataRec)+sizeof(_IndividualPerTraitMetadata);
    std::vector<char> metadata(size*width,0);
    std::vector<tsk_flags_t> flags(size,SLIM_TSK_INDIVIDUAL_ALIVE);
    std::vector<tsk_size_t> metaStart(size+1), locStart(size+1), parentStart(size+1);
    std::vector<tsk_id_t> parents;
    parents.reserve(2*size);
    std::vector<double> xyz(3*size);
    for (int i=0;i<size;++i) {
        auto &a = rows.live[i];
        auto &m = *reinterpret_cast<IndividualMetadataRec *>(metadata.data()+width*i);
        int original = a.original;
        if (original>=0) {
            auto *ind = sub->parent_individuals_[original];
            sp.MetadataForIndividual(ind,&m);
            xyz[3*i+2] = ind->spatial_z_;
        } else {
            m.tag_ = SLIM_TAG_UNSET_VALUE;
            m.tagF_ = SLIM_TAGF_UNSET_VALUE;
            m.sex_ = int16_t(sexAt(i));
            m.subpopulation_id_ = sub->subpopulation_id_;
        }
        m.pedigree_id_ = a.id;
        m.pedigree_p1_ = a.mother;
        m.pedigree_p2_ = a.father;
        m.age_ = sp.community_.Tick()-a.birth;
        if (!latent) m.per_trait_[0].phenotype_ = a.phenotype;
        else if (original<0) m.per_trait_[0].phenotype_ = std::numeric_limits<double>::quiet_NaN();
        m.per_trait_[0].offset_ = 1.;
        if (a.mother!=-1) parents.push_back(parent(a.mother,a.motherRow));
        if (a.father!=-1) parents.push_back(parent(a.father,a.fatherRow));
        xyz[3*i] = a.point.x;
        xyz[3*i+1] = a.point.y;
        metaStart[i+1] = width*(i+1);
        locStart[i+1] = 3*(i+1);
        parentStart[i+1] = parents.size();
        t.nodes.individual[a.node] = t.nodes.individual[a.node+1] = i;
    }
    rc = tsk_individual_table_set_columns(&t.individuals,size,flags.data(),xyz.data(),locStart.data(),
            parents.empty() ? nullptr : parents.data(),parents.empty() ? nullptr : parentStart.data(),
            metadata.data(),metaStart.data());
    if (rc<0) handle_error("spatial individuals",rc);
}

void restoreFamily(Individual &ind,int i,int node) {
    auto &f = families[i];
    ind.SetTskitNodeIdBase(node);
    ind.pedigree_id_ = f.id;
    ind.pedigree_p1_ = f.mother;
    ind.pedigree_p2_ = f.father;
    ind.pedigree_g1_ = f.grandparents[0];
    ind.pedigree_g2_ = f.grandparents[1];
    ind.pedigree_g3_ = f.grandparents[2];
    ind.pedigree_g4_ = f.grandparents[3];
    ind.reproductive_output_ = f.offspring;
    for (int j=0;j<2;++j) ind.haplosomes_[j]->haplosome_id_ = 2*f.id+j;
}

void referenceSimplify(tsk_table_collection_t &reference) {
    auto &sp = sub->species_;
    writeRecords();
    int rc = tsk_table_collection_copy(&sp.treeseq_[0].tables_,&reference,0);
    if (rc<0) handle_error("copy spatial reference",rc);
    rc = tsk_table_collection_sort(&reference,nullptr,0);
    if (rc<0) handle_error("sort spatial reference",rc);
    rc = tsk_table_collection_deduplicate_sites(&reference,0);
    if (rc<0) handle_error("deduplicate spatial reference",rc);
    const int n = history.nodes;
    std::vector<tsk_id_t> samples(size*2), index(n);
    auto *live = download(size);
    for (int i=0;i<size*2;++i) samples[i] = live[i/2].member.node+(i&1);
    bool coalescentOnly = sp.retain_coalescent_only_;
#include "gpu/trees/check_samples.inc"
}

bool simplify(Species &sp) {
    TreeClock timer("spatial_simplify");
    auto &tables = sp.treeseq_[0].tables_;
    auto &sites = tables.sites;
    auto &mutations = tables.mutations;
    const bool check = std::getenv("SLIM_GPU_CHECK_TREES")!=nullptr;
    auto &cache = wfPool();
    if (mutations.num_rows+cache.pending.size()>(1u<<24)) return false;
    // The reference must see even the mutations that have been lost.
    if (check) cache.publish();
    int count = int(mutations.num_rows);
    std::vector<WFMutation> mapped(count);
    std::vector<int> siteOrder(count);
    for (int j=0;j<count;++j) {
        auto pos = sites.position[mutations.site[j]];
        if (mutations.node[j]<0 || mutations.node[j]>=history.nodes || mutations.parent[j]!=TSK_NULL ||
            !std::isfinite(mutations.time[j]) || (j && mutations.site[j]<mutations.site[j-1]) ||
            pos!=int(pos)) return false;
        mapped[j] = {mutations.node[j],int(pos)};
    }
    sp.WritePopulationTable(&tables);
    // A newly lost allele cannot survive simplification in this
    // stack-only interval without remembered individuals or fixations.
    for (const auto &row : cache.pending) {
        auto &event = cache.entries[row.id];
        if (cache.slots[row.id]==WFPool::Live) mapped.push_back({row.node,event.position});
    }
    count = int(mapped.size());
    siteOrder.resize(count);
    tsk_table_collection_t reference{};
    if (check) referenceSimplify(reference);
    if (!reduceTrees(history,size,count,mapped.data(),count ? siteOrder.data() : nullptr)) {
        if (check) tsk_table_collection_free(&reference);
        return false;
    }
    cache.publish(true);
    if (count) {
        int err;
        const double *nodeTimes = nullptr;
#include "gpu/trees/wf_emit_sites.inc"
    }
    if (check) {
        writeRecords();
        if (!tsk_table_collection_equals(&reference,&tables,0))
            EIDOS_TERMINATION << "GPU spatial tree mismatch at tick " << sp.community_.Tick() << EidosTerminate();
        tsk_table_collection_free(&reference);
    }
    if (trace || check)
        std::fprintf(stderr,"SPATIAL_RECORDS %d %d %d\n",sp.community_.Tick(),history.nodes,history.edges);
    return true;
}
