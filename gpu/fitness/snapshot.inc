// Large demes and chromosomes with multiple mutation runs can exceed
// the bounded per-tick staging arena. At a WF script boundary, make a
// separate batch from the current runs and effects. A script may have
// changed either since the last generation on the device.
TreeClock timer("wf_phenotypes");
int count;
const auto *registry=chromosome->MutationRegistry(&count);
if (block->last_used_index_>=INT32_MAX) return false;
const int entries=block->last_used_index_+1;
static std::vector<Entry> table;
table.resize(entries);
for (int m=0;m<count;++m) {
    int id=registry[m];
    const auto &mutation=block->mutation_buffer_[id];
    if (mutation.position_>INT32_MAX) return false;
    const auto &t=block->TraitInfoForIndex(id)[trait_index];
    table[id]={int(mutation.position_),mutation.is_neutral_for_all_traits_ ? -1 : id,
               t.heterozygous_effect_,t.homozygous_effect_};
}
std::vector<Range> ranges(2*activeCount);
std::vector<double> values(activeCount);
size_t used=0;
for (int i=0;i<activeCount;++i) {
    values[i]=active[i]->trait_info_[trait_index].phenotype_;
    for (int h=0;h<2;++h) {
        const auto *hap=active[i]->haplosomes_[h];
        int begin=int(used);
        for (int k=0;k<hap->mutrun_count_;++k) used+=hap->mutruns_[k]->size();
        if (used>INT32_MAX) return false;
        ranges[2*i+h]={begin,int(used)-begin};
    }
}
if (!used) return true;
std::unique_ptr<int[]> ids(new int[used]);
int *dest=ids.get();
for (int i=0;i<activeCount;++i) {
    for (int h=0;h<2;++h) {
        const auto *hap=active[i]->haplosomes_[h];
        for (int k=0;k<hap->mutrun_count_;++k) {
            auto *run=hap->mutruns_[k];
            if (run->size()) dest=std::copy_n(run->begin_pointer_const(),run->size(),dest);
        }
    }
}
if (!snapshotFitness(activeCount,values.data(),entries,table.data(),ranges.data(),int(used),ids.get()))
    return false;
const bool verify=std::getenv("SLIM_GPU_VERIFY")!=nullptr;
for (int i=0;i<activeCount;++i) {
    auto *ind=active[i];
    if (verify) {
        (ind->*IncorporateEffects_Diploid_TEMPLATED)(species,ind->haplosomes_[0],
            ind->haplosomes_[1],trait,subpop_per_trait_mutationEffect_callbacks);
        if (std::memcmp(&values[i],&ind->trait_info_[trait_index].phenotype_,sizeof(double))) {
            std::cerr << "GPU snapshot mismatch at " << species->community_.Tick() << " index " << i << std::endl;
            std::abort();
        }
    }
    ind->trait_info_[trait_index].phenotype_=values[i];
}
++generationLoop().ordinary;
if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
    std::cerr << "FITNESS_BATCH " << species->community_.Tick() << " " << individuals_count << " " << activeCount << std::endl;
return true;
