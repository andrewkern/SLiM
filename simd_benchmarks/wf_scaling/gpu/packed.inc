// Keep GSL's exact serial pop order. Emit the GPU table into the next
// pinned upload and retain an identical GSL table for stock fallback.
auto *gpuTable = parentDraws(wfN());
const int n = wfN();
const double mean = 1.0/n;
double *weight = lookup_parent_->F;
auto *alias = lookup_parent_->A;
static std::vector<HaploIndex> small, large;
small.resize(n);
large.resize(n);
int ns = 0, nl = 0;
for (int i=0; i<n; ++i) weight[i] = cached_parental_fitness_[i]/gpuTotal;
for (int i=0; i<n; ++i) {
    small[ns] = large[nl] = i;
    bool low = weight[i] < mean;
    ns += low;
    nl += !low;
}
while (ns && nl) {
    int s = small[--ns], b = large[nl-1];
    alias[s] = b;
    double deficit = mean-weight[s];
    weight[s] *= n;
    weight[b] -= deficit;
    // Replace the consumed top slot if the donor switches sides.
    small[ns] = b;
    ns += weight[b] < mean;
    nl -= weight[b] <= mean;
    if (weight[b] == mean) { alias[b] = b; weight[b] = 1; }
}
while (ns || nl) {
    int i = ns ? small[--ns] : large[--nl];
    alias[i] = i;
    weight[i] = 1;
}
for (int i=0; i<n; ++i) {
    weight[i] = (i+weight[i])/n;
    gpuTable->threshold[i] = weight[i];
    gpuTable->alias[i] = HaploIndex(alias[i]);
}
if (std::getenv("SLIM_GPU_CHECK_PACKED")) {
    auto *ref = gsl_ran_discrete_preproc(n, cached_parental_fitness_);
    for (int i=0; i<n; ++i)
        if (ref->F[i] != weight[i] || ref->A[i] != alias[i]) std::abort();
    gsl_ran_discrete_free(ref);
}
parentState().packed = true;
