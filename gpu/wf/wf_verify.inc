// All reads happen at the end of a group, so diagnostics run on the same
// graph as the timed path. Compare both the table and every selected slot.
const auto *proof = wfProof(i);
if (proof->n!=wfN())
    EIDOS_TERMINATION << "GPU WF cohort size mismatch at tick " << item.tick << EidosTerminate();
std::vector<double> weights(wfN());
for (int k=0;k<wfN();++k) weights[k] = proof[k].weight;
if (!i && group.consecutive==group.pending &&
    std::memcmp(weights.data(),subpop->cached_parental_fitness_,weights.size()*sizeof(double)))
    EIDOS_TERMINATION << "GPU WF seed fitness mismatch at tick " << item.tick << EidosTerminate();
double sum = 0.;
for (double value : weights) sum += value;
if (sum!=proof->total) EIDOS_TERMINATION << "GPU WF total mismatch at tick " << item.tick << EidosTerminate();
auto *ref = gsl_ran_discrete_preproc(wfN(),weights.data());
for (int k=0;k<wfN();++k) {
    if (proof[k].alias!=int(ref->A[k]) || std::memcmp(&proof[k].threshold,ref->F+k,sizeof(double)))
        EIDOS_TERMINATION << "GPU WF alias mismatch at tick " << item.tick << " column " << k << EidosTerminate();
}
int checked = 0;
for (auto s : item.verify) {
    PairEngine copy(s.seed);
    if (s.first!=checked || s.pairs<1 || s.pairs>32) std::abort();
    for (int k=0;k<s.pairs;++k) {
        for (int h=0;h<2;++h) {
            double u = Eidos_rng_uniform_doubleCO(copy);
            int c = int(u*wfN());
            int src = 2*(u<ref->F[c] ? c : int(ref->A[c]))+int((s.bits>>(2*k+h))&1);
            if (int(proof[s.first+k].sources[h])!=src)
                EIDOS_TERMINATION << "GPU WF parent mismatch at tick " << item.tick << EidosTerminate();
        }
        copy(); copy();
    }
    checked += s.pairs;
}
if (checked!=wfN()) std::abort();
gsl_ran_discrete_free(ref);
++group.checks;
