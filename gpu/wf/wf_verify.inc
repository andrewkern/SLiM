// All reads happen at the end of a group, so diagnostics run on the same
// graph as the timed path. Compare both the table and every selected slot.
const auto *proof = wfProof(i);
if (proof->n!=wfN())
    EIDOS_TERMINATION << "GPU WF cohort size mismatch at tick " << item.tick << EidosTerminate();
std::vector<double> weights;
if (!group.uniform) {
    weights.resize(wfN());
    for (int k=0;k<wfN();++k) weights[k] = proof[k].weight;
    if (!i && group.consecutive==group.pending &&
        std::memcmp(weights.data(),subpop->cached_parental_fitness_,weights.size()*sizeof(double)))
        EIDOS_TERMINATION << "GPU WF seed fitness mismatch at tick " << item.tick << EidosTerminate();
}
auto checkTable = [&](int first,int end) {
    double sum = 0.;
    for (int k=first;k<end;++k) sum += weights[k];
    if (sum!=proof[first].total)
        EIDOS_TERMINATION << "GPU WF total mismatch at tick " << item.tick << EidosTerminate();
    auto *ref = gsl_ran_discrete_preproc(end-first,weights.data()+first);
    for (int k=first;k<end;++k) {
        if (proof[k].alias!=int(ref->A[k-first]) ||
            std::memcmp(&proof[k].threshold,ref->F+(k-first),sizeof(double)))
            EIDOS_TERMINATION << "GPU WF alias mismatch at tick " << item.tick << " column " << k << EidosTerminate();
    }
    return ref;
};
auto *firstTable = group.uniform ? nullptr : checkTable(0,group.females ? group.females : wfN());
auto *secondTable = group.females && !group.uniform ? checkTable(group.females,wfN()) : firstTable;
int checked = 0;
for (auto s : item.verify) {
    PairEngine copy(s.seed);
    if (s.first!=checked || s.pairs<1 || s.pairs>32) std::abort();
    for (int k=0;k<s.pairs;++k) {
        for (int h=0;h<2;++h) {
            int parent = h ? group.females : 0;
            if (group.uniform) {
                parent += Eidos_rng_interval_uint32(audit32,h ? wfN()-group.females : group.females);
            } else {
                double u = Eidos_rng_uniform_doubleCO(copy);
                auto *ref = h ? secondTable : firstTable;
                int c = int(u*ref->K);
                parent += u<ref->F[c] ? c : int(ref->A[c]);
            }
            int src = 2*parent+int((s.bits>>(2*k+h))&1);
            if (int(proof[s.first+k].sources[h])!=src)
                EIDOS_TERMINATION << "GPU WF parent mismatch at tick " << item.tick << EidosTerminate();
        }
        copy(); copy();
    }
    checked += s.pairs;
}
if (checked!=wfN()) std::abort();
if (secondTable && group.females) gsl_ran_discrete_free(secondTable);
if (firstTable) gsl_ran_discrete_free(firstTable);
++group.checks;
