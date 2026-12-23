// Stock uses its independent PCG32 stream for equal-probability parents.
// A rejection changes which sex the next raw draw belongs to. Find the
// few possible rejections in parallel, then resolve them in draw order.
struct UniformState {
    uint64_t seed;
    int candidates, skipped;
    static constexpr int capacity = 64;
    int rare[capacity];
};
struct UniformDraws {
    UniformState *state;
    uint32_t *raw;
    int *rejected;
    uint32_t scale[2], limit[2];

    __device__ uint32_t accepted(int j) const {
        int lo = 0, hi = state->skipped;
        while (lo<hi) {
            int mid = (lo+hi)/2;
            if (rejected[mid]<=j) lo = mid+1;
            else hi = mid;
        }
        return raw[j+lo];
    }
    __device__ int draw(int j) const { return int(accepted(j)/scale[j&1]); }
};
__device__ const WFParentGroup &sourceAt(const WFParentGroup *groups,int n,int j) {
    int lo=0,hi=n-1;
    while (lo<hi) {
        int mid = (lo+hi)/2;
        if (j<groups[mid].end) hi=mid;
        else lo=mid+1;
    }
    return groups[lo];
}
constexpr uint64_t multiplier32 = 6364136223846793005ull;
__device__ uint32_t output32(uint64_t state) {
    // pcg32_fast uses XSH-RS on the state *before* the transition.
    return uint32_t((state^(state>>22))>>(22+(state>>61)));
}
__global__ void uniformPowers(uint64_t *jump,int count) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>count) return;
    uint64_t factor = multiplier32, result = 1;
    for (int k=j;k;k>>=1) {
        if (k&1) result *= factor;
        factor *= factor;
    }
    jump[j] = result;
}
template<bool collect>
__global__ void uniformCandidates(UniformDraws u,const uint64_t *jump,int count) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=count) return;
    uint32_t value = output32(u.state->seed*jump[j]);
    u.raw[j] = value;
    if (collect && value>=min(u.limit[0],u.limit[1])) {
        int slot = atomicAdd(&u.state->candidates,1);
        if (slot<UniformState::capacity) u.state->rare[slot] = j;
    }
}
template<bool segmented,bool grouped=false>
__global__ void uniformResolve(UniformDraws u,const uint64_t *jump,int count,WFTotals *totals,
                               const WFParentGroup *groups,int groupCount,const WFGroups *assignment=nullptr) {
    if (grouped) {
        groups = assignment->rows;
        groupCount = assignment->count;
    }
    auto &s = *u.state;
    int candidates = s.candidates;
    s.candidates = 0;
    const bool scan = !segmented && candidates>UniformState::capacity;
    if (!segmented && !scan) {
        for (int i=1;i<candidates;++i) {
            int k = s.rare[i], j = i;
            while (j && s.rare[j-1]>k) { s.rare[j] = s.rare[j-1]; --j; }
            s.rare[j] = k;
        }
    }
    int skipped = 0;
    // Segmented windows use a stable device selection. Overwriting the
    // prefix is safe because at most one rejection is emitted per input.
    // Only the fixed-size sampler can overflow its short candidate list.
    for (int i=0;i<(scan ? count : candidates);++i) {
        int j = segmented ? u.rejected[i] : (scan ? i : s.rare[i]);
        int slot = j-skipped;
        auto limit = (segmented || grouped) ? sourceAt(groups,groupCount,slot).limit[slot&1] : u.limit[slot&1];
        if (u.raw[j]>=limit) u.rejected[skipped++] = slot;
    }
    s.skipped = skipped;
    uint64_t seed = s.seed*jump[count];
    uint64_t draws = count;
    // Store only the accepted tail. Its length is at most count, even
    // when the tail itself contains arbitrarily many rejected draws.
    for (int i=0;i<skipped;) {
        uint32_t value = output32(seed);
        seed *= multiplier32;
        ++draws;
        int slot = count-skipped+i;
        auto limit = (segmented || grouped) ? sourceAt(groups,groupCount,slot).limit[slot&1] : u.limit[slot&1];
        if (value<limit) u.raw[count+i++] = value;
    }
    s.seed = seed;
    totals->parentDraws += draws;
}

template<class Allocator=DeviceMemory> struct UniformStorage {
    GPUArray<UniformState,Allocator> state;
    GPUArray<uint32_t,Allocator> raw;
    GPUArray<int,Allocator> rejected;
    GPUArray<uint64_t,Allocator> jump;
    GPUArray<HaploIndex,Allocator> sources;
    UniformDraws view{};
    void reset(int n,uint64_t seed) {
        UniformState initial{seed,0,0,{}};
        state.upload(&initial,1);
        reserve(n);
    }
    void reserve(int n) {
        raw.reserve(4*n);
        rejected.reserve(2*n);
        if (jump.capacity<=2*n) {
            jump.reserve(2*n+1);
            uniformPowers<<<(jump.capacity+threads-1)/threads,threads>>>(jump.data,jump.capacity-1);
        }
        view.state=state.data;
        view.raw=raw.data;
        view.rejected=rejected.data;
    }
    void start(int n,int females,uint64_t seed) {
        reset(n,seed);
        sources.reserve(2*n);
        for (int h=0;h<2;++h) {
            uint32_t size = h ? n-females : females;
            view.scale[h] = UINT32_MAX/size;
            view.limit[h] = view.scale[h]*size;
        }
    }
    void prepare(int n,WFTotals *totals,cudaStream_t stream,const WFGroups *assignment=nullptr) {
        uniformCandidates<true><<<(2*n+threads-1)/threads,threads,0,stream>>>(view,jump.data,2*n);
        if (assignment)
            uniformResolve<false,true><<<1,1,0,stream>>>(view,jump.data,2*n,totals,nullptr,0,assignment);
        else uniformResolve<false><<<1,1,0,stream>>>(view,jump.data,2*n,totals,nullptr,0);
    }
};
