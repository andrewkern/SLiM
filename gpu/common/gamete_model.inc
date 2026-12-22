WFSingle model{};
const double mutationRate = chr.overall_mutation_rate_H_, crossoverRate = chr.overall_recombination_rate_H_;
model.zero[0] = Eidos_FastRandomPoisson_PRECALCULATE(crossoverRate);
model.zero[1] = Eidos_FastRandomPoisson_PRECALCULATE(mutationRate);
double p0, pBreak, pMut;
chr._InitializeJointProbabilities(mutationRate,model.zero[1],crossoverRate,model.zero[0],p0,pBreak,pMut);
model.limit = uint64_t(p0*9007199254740992.);
model.breakpoint = uint64_t(pBreak*9007199254740992.);
model.mutation = uint64_t(pMut*9007199254740992.);
// Reserve the two high bits for gamete side and event type.
if (chr.last_position_<(1<<30)-1 && !std::getenv("SLIM_GPU_HOST_POSITIONS")) {
    if (chr.recombination_end_positions_H_.size()==1 && crossoverRate>0 && crossoverRate<=250) {
        model.start[0] = 1;
        model.length[0] = int(chr.recombination_end_positions_H_[0]);
    }
    if (chr.mutation_end_positions_H_.size()==1 && chr.GenomicElements().size()==1 &&
        mutationRate>0 && mutationRate<=250) {
        auto *element = chr.GenomicElements()[0];
        model.start[1] = int(element->start_position_);
        model.length[1] = int(element->end_position_-element->start_position_+1);
    }
    for (int k=0;k<2;++k) {
        if (model.length[k]) model.scale[k] = UINT64_MAX/model.length[k];
        model.one[k] = model.zero[k]+model.zero[k]*(k ? mutationRate : crossoverRate);
    }
}
// When all mutations share one genomic element, CUDA can also resolve
// the type. Its alias table is invariant until the next script boundary.
auto resolveTypes = [&](const WFSingle *cached) -> MutationType ** {
    if (!model.length[1]) return nullptr;
    auto &element = *chr.GenomicElements()[0]->genomic_element_type_ptr_;
    int typeCount = int(element.mutation_type_ptrs_.size());
    if (typeCount && typeCount<=WFSingle::maxTypes) {
        if (cached && cached->types==typeCount) {
            model = *cached;
        } else {
            auto *aliases = gsl_ran_discrete_preproc(typeCount,element.mutation_fractions_.data());
            model.types = typeCount;
            for (int i=0;i<typeCount;++i) {
                model.threshold[i] = aliases->F[i];
                model.alias[i] = int(aliases->A[i]);
            }
            gsl_ran_discrete_free(aliases);
        }
        return element.mutation_type_ptrs_.data();
    }
    return nullptr;
};
