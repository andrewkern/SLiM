// Called after the WF population swap, before scripted access
// or a return to stock reproduction. Preserve sharing of inherited runs.
TreeClock timer("wf_restore");
wfPool().finish();
wfRecords().flush();
auto &residentState = generationLoop();
if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
    std::cerr << "WF_RESTORE " << community_.Tick() << " " << residentState.consecutive
              << " " << residentState.females << " " << residentState.uniform << std::endl;
auto *chromosome = species_.Chromosomes()[0];
auto &context = chromosome->ChromosomeMutationRunContextForMutationRunIndex(0);
static std::vector<WFRun> runs;
const int diploids = wfN();
runs.resize(2*diploids);
static std::vector<int> raw;
static std::vector<double> fitness;
fitness.resize(diploids);
raw.resize(wfCompact());
wfDownload(runs.data(),raw.data(),residentState.fitnessReady && !residentState.uniform ? fitness.data() : nullptr);
std::unordered_map<int,MutationRun *> byStart;
for (int i=0;i<diploids;++i) {
    auto *ind = subpop->parent_individuals_[i];
    ind->migrant_ = false;
    ind->_InitializePerTraitInformation<1>();
    // A constant-fitness override lives on the subpopulation. Stock
    // leaves the individual's unrequested phenotype at its initial NaN.
    if (residentState.fitnessReady && !residentState.uniform) {
        ind->trait_info_[0].phenotype_ = fitness[i];
        ind->cached_fitness_UNSAFE_ = fitness[i];
    }
    for (int h=0;h<2;++h) {
        auto r = runs[2*i+h];
        auto &run = byStart[r.full ? r.start : -1];
        if (!run) {
            run = MutationRun::NewMutationRun_LOCKED(context);
            if (r.full) run->emplace_back_bulk(raw.data()+r.start,r.full);
        }
        ind->haplosomes_[h]->mutruns_[0] = run;
    }
}
TallyMutationRunReferencesForPopulationForChromosome(chromosome);
FreeUnusedMutationRuns();
InvalidateMutationReferencesCache();
if (residentState.fitnessReady) subpop->UpdateWFFitnessBuffers();
