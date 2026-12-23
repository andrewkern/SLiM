// All reads happen at the end of a group, so diagnostics run on the same
// graph as the timed path. Compare both the table and every selected slot.
const auto *proof = wfProof(i);
int parentCount=group.structured ? item.demes.back().start+item.demes.back().n : wfN();
if (proof->n!=parentCount)
    EIDOS_TERMINATION << "GPU WF cohort size mismatch at tick " << item.tick << EidosTerminate();
std::vector<double> weights;
if (!group.uniform) {
    weights.resize(parentCount);
    for (int k=0;k<parentCount;++k) weights[k] = proof[k].weight;
    if (!i && group.consecutive==group.pending) {
        int start=0;
        for (auto &entry:subpops_) {
            auto &p=*entry.second;
            if (std::memcmp(weights.data()+start,p.cached_parental_fitness_,p.cached_fitness_size_*sizeof(double)))
                EIDOS_TERMINATION << "GPU WF seed fitness mismatch at tick " << item.tick << EidosTerminate();
            start+=p.cached_fitness_size_;
        }
        if (start!=parentCount) std::abort();
    }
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
const WFDeme single{0,0,wfN(),group.females};
const auto *demes=group.structured ? item.demes.data() : &single;
int count=group.structured ? int(item.demes.size()) : 1;
std::vector<gsl_ran_discrete_t *> tables;
if (!group.uniform) {
    for (int k=0;k<count;++k) {
        const auto &d=demes[k];
        tables.push_back(checkTable(d.start,d.start+(d.females ? d.females : d.n)));
        if (d.females) tables.push_back(checkTable(d.start+d.females,d.start+d.n));
    }
}
size_t sourceGroup=0;
int checked = 0;
for (auto s : item.verify) {
    PairEngine copy(s.seed);
    if (s.first!=checked || s.pairs<1 || s.pairs>32) std::abort();
    for (int k=0;k<s.pairs;++k) {
        int source=0;
        if (group.structured) {
            while (item.groups.at(sourceGroup).end<=2*(s.first+k)) ++sourceGroup;
            source=item.groups[sourceGroup].source;
        }
        const auto &d=demes[source];
        for (int h=0;h<2;++h) {
            int parent = d.start+(h ? d.females : 0);
            if (group.uniform) {
                int size = d.females ? (h ? d.n-d.females : d.females) : d.n;
                parent += Eidos_rng_interval_uint32(audit32,size);
            } else {
                double u = Eidos_rng_uniform_doubleCO(copy);
                auto *ref = tables[d.females ? 2*source+h : source];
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
for (auto *table:tables) gsl_ran_discrete_free(table);
++group.checks;
