// A separate GSL table for each source and parental sex. The directory
// lives across generations. Only the assignment of children to sources
// changes at each multinomial draw.
using Sampler = wf_alias::Setup;

struct DemeSamplers {
    std::deque<wf_alias::Tables> storage;
    std::vector<Sampler> rows;
    GPUArray<Sampler> device;
    int largest = 0;
    uint32_t minimum = UINT32_MAX;
    void reset(const WFDeme *demes,int count,bool equal) {
        rows.clear();
        largest = 0;
        minimum = UINT32_MAX;
        for (int i=0;i<count;++i) {
            const auto &d = demes[i];
            for (int h=0;h<(d.females ? 2 : 1);++h) {
                int start = d.start+(h ? d.females : 0);
                int n = d.females ? (h ? d.n-d.females : d.females) : d.n;
                if (equal) {
                    minimum = std::min(minimum,UINT32_MAX/n*n);
                } else {
                    if (storage.size()==rows.size()) storage.emplace_back();
                    auto &slot = storage[rows.size()];
                    slot.reserve(n);
                    rows.push_back({slot.table,slot.work,start,wf_alias::Dimensions(n)});
                    largest = std::max(largest,n);
                }
            }
        }
        if (!rows.empty()) device.upload(rows.data(),int(rows.size()));
    }
    void prepare(const double *weights,cudaStream_t stream) {
        // Grid y is limited to 65535.
        for (size_t i=0;i<rows.size();i+=65535)
            wf_alias::prepareRows(weights,device.data+i,largest,
                                  int(std::min<size_t>(65535,rows.size()-i)),stream);
    }
};

// Also validate sources that happened to have no offspring this tick.
// Preserve stock's population order and its check of males before females.
__device__ void checkSamplers(const Sampler *rows,int count,bool separate,WFTotals *totals) {
    for (int i=0;i<count;i+=separate ? 2 : 1) {
        auto *a = rows[i].work;
        auto *b = separate ? rows[i+1].work : nullptr;
        totals->serial += a->serial+(b ? b->serial : 0);
        if (totals->invalid) continue;
        if (b && b->total<=0.) totals->invalid = 2;
        else if (a->total<=0.) totals->invalid = b ? 3 : 1;
        else if (!isfinite(a->total+(b ? b->total : 0.))) totals->invalid = 4;
    }
}

__device__ void proveSampler(const Sampler *rows,int count,WFProof &p,int i,double weight) {
    int k = 0;
    while (k+1<count && rows[k+1].start<=i) ++k;
    const auto &s = rows[k];
    int column = i-s.start;
    p.weight = weight;
    p.total = s.work->total;
    p.threshold = s.table->threshold[column];
    p.alias = s.table->alias[column];
}
