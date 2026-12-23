// Called after the WF population swap, before scripted access
// or a return to stock reproduction. Preserve sharing of inherited runs.
TreeClock timer("wf_restore");
{
    TreeClock poolTimer("wf_materialize");
    wfPool().finish();
}
// A window write also initializes the last cohort's pedigree fields.
// Apply the final migrant flags after those writes.
treeWindow().flush();
auto &residentState = generationLoop();
if (weightsOnly) {
    // exposeCohort() already published the final individuals and their
    // pedigree fields. Preserve SLiM's checks of each sex in each deme,
    // including populations that contributed no parents this tick.
    if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
        std::cerr << "WF_FINAL_WEIGHTS " << wfN() << std::endl;
    std::vector<double> values(wfN());
    wfReadWeights(values.data(),wfN(),false);
    int i=0;
    for (auto &entry:subpops_) {
        for (auto *ind:entry.second->parent_individuals_) {
            ind->trait_info_[0].phenotype_=values[i];
            ind->cached_fitness_UNSAFE_=values[i++];
        }
        entry.second->UpdateWFFitnessBuffers();
    }
    inheritance().size=0;
    return;
}
if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
    std::cerr << "WF_RESTORE " << community_.Tick() << " " << residentState.consecutive
              << " " << residentState.females << " " << residentState.uniform << std::endl;
auto *chromosome = species_.Chromosomes()[0];
const int parts = chromosome->mutrun_count_;
if (std::getenv("SLIM_GPU_TREE_TIMING"))
    std::cerr << "WF_RUNS " << community_.Tick() << " " << parts << std::endl;
static std::vector<WFRun> runs;
const int diploids = wfN();
runs.resize(2*diploids);
static std::vector<int> raw;
static std::vector<double> fitness;
bool prior = !residentState.fitnessReady && !residentState.uniform && !residentState.appended;
const auto &previous=slim_gpu::geneticDemes().prior;
int previousCount=prior && residentState.structured ? previous.back().start+previous.back().n : diploids;
fitness.resize(prior ? previousCount : diploids);
static std::vector<int> boundaries;
boundaries.clear();
{
    TreeClock copyTimer("wf_download");
    raw.resize(wfCompact());
    wfDownload(runs.data(),raw.data(),residentState.uniform ? nullptr : fitness.data(),prior ? previousCount : 0);
    // On long haplosomes, looking up each mutation's position on the
    // host is much more expensive than copying the partition offsets.
    if (parts>1 && raw.size()/runs.size()>=size_t(parts)) {
        boundaries.resize((parts-1)*runs.size());
        for (int k=0;k<parts-1;++k)
            wfBoundaries(int((k+1)*chromosome->mutrun_length_),boundaries.data()+k*runs.size());
    }
}
TreeClock runsTimer("wf_rebuild");
std::unordered_map<int,const MutationRun **> byStart;
std::vector<const MutationRun *> empty(parts,nullptr);
int i = 0;
size_t m = 0, source = 0;
const auto &migrants = slim_gpu::geneticDemes().migrants;
for (auto &entry : subpops_) {
    if (prior) {
        auto &p = *entry.second;
        if (residentState.structured) {
            const auto &d=previous[source++];
            p.RestoreWFParentDraws(fitness.data()+d.start,d.n,d.females);
        } else p.RestoreWFParentDraws(fitness.data(),diploids,residentState.females);
    }
    for (auto *ind : entry.second->parent_individuals_) {
        while (m<migrants.size() && migrants[m].stop<=i) ++m;
        ind->migrant_ = residentState.structured && m<migrants.size() && migrants[m].first<=i;
        ind->_InitializePerTraitInformation<1>();
        // A constant-fitness override lives on the subpopulation. Stock
        // leaves the individual's unrequested phenotype at its initial NaN.
        if (residentState.fitnessReady && !residentState.uniform) {
            ind->trait_info_[0].phenotype_ = fitness[i];
            ind->cached_fitness_UNSAFE_ = fitness[i];
        }
        for (int h=0;h<2;++h) {
            auto r = runs[2*i+h];
            const MutationRun **dest=ind->haplosomes_[h]->mutruns_;
            auto &known=byStart[r.full ? r.start : -1];
            if (known) {
                std::copy_n(known,parts,dest);
                continue;
            }
            known=dest;
            int index=r.start;
            for (int k=0;k<parts;++k) {
                int begin=index;
                if (k+1==parts) index=r.start+r.full;
                else if (!boundaries.empty()) index=boundaries[k*runs.size()+2*i+h];
                else {
                    slim_position_t end=(k+1)*chromosome->mutrun_length_;
                    while (index<r.start+r.full && mutation_block_->mutation_buffer_[raw[index]].position_<end)
                        ++index;
                }
                if (begin==index && empty[k]) {
                    dest[k]=empty[k];
                    continue;
                }
                auto &ctx=chromosome->ChromosomeMutationRunContextForMutationRunIndex(k);
                auto *run=MutationRun::NewMutationRun_LOCKED(ctx);
                if (begin<index) run->emplace_back_bulk(raw.data()+begin,index-begin);
                else empty[k]=run;
                dest[k]=run;
            }
        }
        ++i;
    }
    if (residentState.fitnessReady) entry.second->UpdateWFFitnessBuffers();
}
TallyMutationRunReferencesForPopulationForChromosome(chromosome);
FreeUnusedMutationRuns();
InvalidateMutationReferencesCache();
if (residentState.structured) inheritance().size=0;
