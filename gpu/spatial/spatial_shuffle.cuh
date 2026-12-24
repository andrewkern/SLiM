// Parallel realization of the descending Fisher-Yates swaps used by
// Eidos_ran_shuffle_uint32. PCG32 has its own stream, independent of
// the dispersal and segregation draws.
namespace permutation {
struct Workspace {
    GPUArray<uint64_t> local, base;
    GPUArray<uint32_t> raw;
    GPUArray<int> heads, target, next, previous, order, rare, rejected;
    Workspace() {
        uint64_t a[4096];
        uint64_t factor = 6364136223846793005ull;
        a[0] = 1;
        for (int i=1;i<4096;++i) a[i] = a[i-1]*factor;
        local.upload(a,4096);
        factor *= a[4095];
        for (int i=1;i<4096;++i) a[i] = a[i-1]*factor;
        base.upload(a,4096);
    }
};
static Workspace &workspace() { static Workspace w; return w; }

__global__ void stream(int n,int spare,uint64_t seed,const uint64_t *local,const uint64_t *base,
                       uint32_t *random,int *rare,int *heads) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n-1+spare) return;
    if (i<n) heads[i] = heads[i+n] = -1;
    uint64_t state = seed*local[i%4096]*base[i/4096];
    // pcg32_fast is XSH-RS 64/32, output before the state transition.
    uint32_t value = (state^(state>>22))>>(22+(state>>61));
    random[i] = value;
    // For any divisor d<=n, floor(UINT32_MAX/d)*d >= 2^32-n.
    if (value>=0u-unsigned(n)) {
        int slot = atomicAdd(rare,1);
        if (slot<spare) rare[slot+1] = i;
    }
}
__global__ void reject(int n,int spare,const uint32_t *raw,int *rare,int *out,ShuffleResult *r) {
    r->ties = 0;
    int count = rare[0];
    rare[0] = 0; // Reset for the next shuffle, even if this one is discarded.
    if (count>spare) { r->draws = -1; return; }
    int used = 0;
    for (int i=1;i<=count;++i) {
        int k = rare[i], j = i;
        while (j>1 && k<rare[j-1]) { rare[j] = rare[j-1]; --j; }
        rare[j] = k;
    }
    for (int i=1;i<=count;++i) {
        int k = rare[i];
        unsigned d = n-(k-used);
        if (k-used>=n-1) break;
        if (raw[k]>=(UINT32_MAX/d)*d) { out[used] = k-used; ++used; }
    }
    r->draws = n-1+used;
}
__global__ void swaps(int n,const uint32_t *raw,const int *rejected,int *heads,int *targets,
                      int *next,const ShuffleResult *result) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || result->draws<0) return;
    int index = n-1-i;
    int low = 0, high = result->draws-(n-1);
    while (low<high) {
        int k = (low+high)/2;
        if (rejected[k]<=index) low = k+1;
        else high = k;
    }
    int j = i ? int(raw[index+low]/(UINT32_MAX/unsigned(i+1))) : 0;
    targets[i] = j;
    if (i!=j) {
        next[i] = atomicExch(heads+j,i);
        atomicMin(reinterpret_cast<unsigned *>(heads+n+j),unsigned(i));
    }
}

__global__ void permute(int n,const int *targets,const int *heads,const int *next,
                        const int *previous,int *order,const GPUNeighbors *mates,
                        Ranks *ranks,Birth *pairs,ShuffleResult *result,
                        const unsigned char *eligible,int receivers) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    bool birth = false;
    if (i<n && result->draws>=0) {
        // At swap i the value in slot j came from the smallest earlier
        // swap k>i which targeted j. Follow these strictly increasing
        // source indices back to an untouched input slot.
        int j = targets[i];
        const int *first = heads+n;
        int k = first[j];
        if (k>=0 && k<=i) {
            k = n;
            for (int r=heads[j];r>=0;r=next[r]) if (r>i) k = min(k,r);
            if (k==n) k = -1;
        }
        // Each subsequent source is at its own swap. Every target
        // of that slot preceded it, so only the smallest one matters.
        while (k>=0) { j = k; k = first[j]; }
        int parent = previous ? previous[j] : j;
        order[i] = parent;
        if (eligible) birth=parent<receivers && eligible[parent];
        else {
            birth = mates[parent].nearest>=0;
            if (birth) {
                pairs[i].first = 2*parent;
                pairs[i].second = 2*mates[parent].nearest;
            }
            if (mates[parent].nearest==GPUNeighbors::Tie) atomicExch(&result->ties,1);
        }
    }
    unsigned mask = __ballot_sync(0xffffffffu,birth);
    if (i%32==0 && i<n) ranks[i/32].flags = mask;
}
}

static void queueOrder(int n,uint64_t seed,const int *original,bool reuse,ShuffleResult *result,
                       const unsigned char *eligible=nullptr,int receivers=0,Ranks *ranks=nullptr) {
    using namespace permutation;
    auto &w = workspace();
    auto &s = storage();
    const int spare = std::max(64,n/128);
    int words = (n+31)/32;
    if (original) w.previous.upload(original,n);
    w.heads.reserve(2*n);
    w.target.reserve(n);
    w.next.reserve(n);
    w.order.reserve(n);
    if (w.rare.capacity<spare+1) {
        w.rare.reserve(spare+1);
        check(cudaMemsetAsync(w.rare.data,0,sizeof(int)));
    }
    w.rejected.reserve(spare);
    w.raw.reserve(n-1+spare);
    // Keep these ranks until inherit() compacts the successful matings.
    if (!ranks) {
        s.order.reserve((2*n+31)/32);
        ranks=s.order.data;
    }
    stream<<<blocks(n-1+spare),threads>>>(n,spare,seed,w.local.data,w.base.data,w.raw.data,w.rare.data,w.heads.data);
    reject<<<1,1>>>(n,spare,w.raw.data,w.rare.data,w.rejected.data,result);
    swaps<<<blocks(n),threads>>>(n,w.raw.data,w.rejected.data,w.heads.data,w.target.data,w.next.data,result);
    permute<<<blocks(n),threads>>>(n,w.target.data,w.heads.data,w.next.data,
                                   reuse || original ? w.previous.data : nullptr,w.order.data,
                                   s.answers.device,ranks,s.births.device,result,eligible,receivers);
    prefix<<<1,512>>>(ranks,words,&result->births);
    check(cudaGetLastError());
}

void queueShuffle(int n,uint64_t seed,const int *original,bool reuse,const GPUNeighbors *initial,
                  const SpatialGridInfo &grid,int pages,ParentSeed start,const WFSingle &model) {
    auto &s = storage();
    s.births.reserve(n);
    if (initial) {
        s.answers.reserve(n);
        check(cudaMemcpy(s.answers.device,initial,n*sizeof(GPUNeighbors),cudaMemcpyHostToDevice));
    } else s.query(grid,s.bank[s.current].xy.data,n,true);
    queueOrder(n,seed,original,reuse,s.draws.get(pages).shuffle);
    scanPages(pages,start,model);
}
// A queued permutation is speculative until the host confirms that
// the next tick can run on the device and both RNG streams still match.
ShuffleResult finishShuffle(const CandidatePage *&events) {
    auto &w = permutation::workspace();
    check(cudaStreamSynchronize(nullptr));
    auto view = storage().draws.received();
    events = view.pages;
    auto result = *view.shuffle;
    if (result.draws>=0 && !result.ties) {
        w.order.swap(w.previous);
    }
    return result;
}
void readOrder(int n,int *destination) {
    check(cudaMemcpy(destination,permutation::workspace().previous.data,n*sizeof(int),cudaMemcpyDeviceToHost));
}
