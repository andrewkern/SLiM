// Inside the serial, simple hermaphrodite reproduction loop. The exact
// specialization excludes pedigree, spatial, variable offsets and tree data.
auto &state = parentState();
const auto *table = static_cast<const gsl_ran_discrete_t *>(state.table);
bool fixed0 = MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<0,false,false,false>;
bool fixed1 = MungeIndividualCrossed_TEMPLATED == &Subpopulation::MungeIndividualCrossed_1CH_A<1,false,false,false>;
if (plan.active && parentsEnabled() && !prevent_incidental_selfing &&
    (fixed0 || fixed1) && table && table->K == Batch::maxN &&
    !species_.IsNucleotideBased() && !species_.Chromosomes()[0]->using_DSB_model_ &&
    !species_.Chromosomes()[0]->all_recombination_rates_05_) {
    plan.active = false;  // the rare event path must not record a second instruction
    auto &chr = *species_.Chromosomes()[0];
    ParentDraws *draws = parentDraws();
    std::memcpy(draws->threshold, table->F, sizeof(draws->threshold));
    for (int i=0; i<Batch::maxN; ++i) draws->alias[i] = uint16_t(table->A[i]);
    auto lookup = [&](int j) {
        double u = draws->uniform[j];
        size_t c = size_t(u*table->K);
        return u < table->F[c] ? c : table->A[c];
    };
    for (int i=0; i<Batch::maxN; ++i) {
        // Both GSL uniforms precede either gamete's draws. No rejection
        // sampling for selfing is allowed in this path.
        draws->uniform[2*i] = gsl_rng_uniform(&rng_state->gsl_rng_);
        draws->uniform[2*i+1] = gsl_rng_uniform(&rng_state->gsl_rng_);
        auto *child = p_subpop.child_individuals_[i];
        child->migrant_ = false;
        if (fixed0) child->_InitializePerTraitInformation<0>();
        else child->_InitializePerTraitInformation<1>();
        for (int side=0; side<2; ++side) {
            int j = 2*i+side;
            int strand = Eidos_RandomBool(rng_state);
            draws->flags[j] = strand;
            chr.DrawMutationAndBreakpointCounts(IndividualSex::kHermaphrodite, &state.mutations, &state.breaks);
            if (state.mutations || state.breaks) {
                draws->flags[j] |= 2;
                plan.changed[plan.patches++] = j;
                auto *parent = source_subpop.parent_individuals_[lookup(j)];
                // Stock code consumes all remaining draws before the next
                // gamete, including breakpoint positions and mutation effects.
                state.supplied = true;
                HaplosomeCrossed<false,false>(chr, *child->haplosomes_[side],
                    parent->haplosomes_[strand], parent->haplosomes_[1-strand], nullptr, nullptr);
                state.supplied = false;
            }
        }
    }
    const bool audit = std::getenv("SLIM_GPU_VERIFY") != nullptr;
    plan.deviceSources = tokensEnabled();
    auto *sources = (!plan.deviceSources || audit) ? plan.sources : nullptr;
    const uintptr_t *runs = resolveParents(sources, plan.deviceSources ? (plan.tick & 1) : -1);
    for (int j=0; j<Inheritance::size; ++j) {
        int source = sources ? sources[j] : 0;
        if (audit && source != int(2*lookup(j)+(draws->flags[j]&1))) std::abort();
        if (draws->flags[j]&2) continue;
        auto *child = p_subpop.child_individuals_[j/2]->haplosomes_[j%2];
        if (runs) {
            auto *run = reinterpret_cast<const MutationRun *>(runs[j]);
            if (audit && run != source_subpop.parent_individuals_[source/2]->haplosomes_[source%2]->mutruns_[0])
                std::abort();
            child->mutruns_[0] = run;
        } else {
            auto *parent = source_subpop.parent_individuals_[source/2];
            child->copy_from_haplosome(*parent->haplosomes_[source%2]);
        }
    }
    plan.recorded = Inheritance::size;
    static uint64_t parentBatches = 0;
    if (++parentBatches % 100 == 0)
        std::cerr << (runs ? "TOKENS " : "PARENTS ") << parentBatches << " " << community_.Tick() << std::endl;
} else
