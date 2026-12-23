// Keep the registry in SLiM's swap/pop order on the GPU. The host needs
// one bit per input slot, plus the step of fixation in groups that fix.
template<bool sampled=false>
__global__ void recordFates(const Step *op,WFTotals *totals,int haplosomes) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int size = *op->registry.size+op->newCount;
    bool remove = false;
    if (i<size) {
        int id = op->registry.ids[i];
        int count = op->counts[id];
        op->counts[id] = 0;
        if (sampled) {
            unsigned observed=op->registry.holes[id];
            if (observed && observed<sampleSize) count=1;
        } else if (op->striped) {
#pragma unroll
            for (int k=1;k<stripes;++k) {
                count += op->counts[id-k*stripeLimit];
                op->counts[id-k*stripeLimit] = 0;
            }
        }
        remove = !count || count==haplosomes;
        if (count==haplosomes) {
            // A fixed allele occurs in every run. Make its contribution
            // the identity until the next collection physically drops it.
            op->fates[id] = -op->step;
            atomicAdd(&totals->fixed,1);
            if (op->entries[id].id>=0) atomicAdd(&totals->selectedFixed,1);
            op->entries[id].het = op->entries[id].hom = 1.f;
        } else if (count) op->fates[id] = op->step;
    }
    unsigned mask = __ballot_sync(0xffffffffu,remove);
    if (threadIdx.x%32==0 && i<op->high) op->removed[i/32] = mask;
}

// Let L be the final number of survivors. A swap/pop walk preserves every
// live slot below L. Each hole below L takes the next survivor at or above
// L, in descending order. Prefix counts give these two ranks independently.
constexpr int registryThreads = 512;
__global__ void compactRegistry(const Step *op) {
    using Scan = cub::BlockScan<int,registryThreads>;
    __shared__ typename Scan::TempStorage temp;
    __shared__ int holes;
    auto r = op->registry;
    int size = *r.size+op->newCount;
    int words = (size+31)/32;
    int chunk = (words+registryThreads-1)/registryThreads;
    int first = threadIdx.x*chunk, end = min(words,first+chunk);
    int deleted = 0;
    for (int i=first;i<end;++i) deleted += __popc(op->removed[i]);
    int rank, total;
    Scan(temp).ExclusiveSum(deleted,rank,total);
    int live = size-total;
    if (!threadIdx.x) *r.size = live;
    if (!total || !live) return;
    for (int i=first;i<end;++i) {
        int base = 32*i;
        unsigned mask = op->removed[i];
        if (base<live) {
            int stop = min(live-base,32);
            unsigned gaps = mask & (0xffffffffu>>(32-stop));
            for (unsigned b=gaps;b;b&=b-1) r.holes[rank++] = base+__ffs(b)-1;
            if (base+stop==live) holes = rank;
            if (stop==32) continue;
        }
        int start = max(base,live);
        int donor = live-1-(start-rank);
        unsigned supply = ~mask & (0xffffffffu<<(start-base));
        if (size-base<32) supply &= 0xffffffffu>>(32-(size-base));
        for (unsigned b=supply;b;b&=b-1) r.donors[donor--] = r.ids[base+__ffs(b)-1];
        rank += __popc(mask & (0xffffffffu<<(start-base)));
    }
    __syncthreads();
    for (int i=threadIdx.x;i<holes;i+=registryThreads) r.ids[r.holes[i]] = r.donors[i];
}
