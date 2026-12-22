// Pool positions change during reclamation. Rebuild the index from the
// current pool and compare opaque tokens exactly, including empty runs.
namespace {
// Leave space in the tally scratch array for edited gametes.
constexpr int maxPool = Tally::maxRuns/2;
struct RunIndex {
    int hashSlots;
    uintptr_t *keys;
    int *slots, *counts;
};
struct RunStorage {
    RunIndex d{};
    uintptr_t *keys = nullptr;
    int *counts = nullptr;
    void reserve(int size) {
        if (2*size<=d.hashSlots) return;
        release();
        int capacity = int(gpuGrowth(d.hashSlots/2,size));
        d.hashSlots = 2*capacity;
        check(cudaMallocHost(&keys,capacity*sizeof(uintptr_t)));
        check(cudaMallocHost(&counts,(capacity+1)*sizeof(int)));
        check(cudaMalloc(&d.keys,capacity*sizeof(uintptr_t)));
        check(cudaMalloc(&d.slots,d.hashSlots*sizeof(int)));
        check(cudaMalloc(&d.counts,(capacity+1)*sizeof(int)));
    }
    void release() {
        cudaFree(d.keys); cudaFree(d.slots); cudaFree(d.counts);
        cudaFreeHost(keys); cudaFreeHost(counts);
    }
    ~RunStorage() { release(); }
};
RunStorage &runStorage() { static RunStorage storage; return storage; }

__device__ int runHash(uintptr_t key, int hashSlots) {
    return __umulhi(unsigned(key >> 3)*2654435761u, unsigned(hashSlots));
}
__global__ void indexPool(RunIndex d, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int slot = runHash(d.keys[i],d.hashSlots);
    while (atomicCAS(d.slots+slot,-1,i)!=-1)
        if (++slot==d.hashSlots) slot = 0;
}

// Exclude every changed gamete, including those handled by stock. One
// thread per distinct inherited token supplies its complete list range.
__global__ void countInherited(RunIndex d, int n, ParentDraws p,
                               Batch b, int map, WeightedRun *runs) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=2*p.n || (p.flags[j]&2)) return;
    int source = b.slots[j];
    uintptr_t key = b.tokens[map][source];
    int slot = runHash(key,d.hashSlots);
    int i;
    while ((i=d.slots[slot])>=0 && d.keys[i]!=key)
        if (++slot==d.hashSlots) slot = 0;
    if (i<0) {
        atomicExch(d.counts+n,1);
        return;
    }
    if (!atomicAdd(d.counts+i,1)) {
        runs[i].start = b.maps[map][source].start;
        runs[i].length = b.fullLength[map][source];
    }
}
__global__ void weightInherited(const int *counts, int n, WeightedRun *runs) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        runs[i].copies = counts[i];
        if (!counts[i]) runs[i].start = runs[i].length = 0;
    }
}
}

// Enqueued after parent selection. resolveParents synchronizes this stream
// before the host consumes the snapshot or recycles any run.
bool queueRunCounts(const void *pool, size_t size, int map) {
    if (!size || size>maxPool || size+size_t(2*parentBuffers().host.n)>Tally::maxRuns) return false;
    auto &s = runStorage();
    auto *runs = tallyBuffers().runs;
    int n = int(size);
    s.reserve(n);
    std::memcpy(s.keys,pool,n*sizeof(uintptr_t));
    check(cudaMemcpyAsync(s.d.keys,s.keys,n*sizeof(uintptr_t),cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(s.d.slots,0xff,s.d.hashSlots*sizeof(int)));
    check(cudaMemsetAsync(s.d.counts,0,(n+1)*sizeof(int)));
    indexPool<<<(n+255)/256,256>>>(s.d,n);
    countInherited<<<(2*parentBuffers().host.n+255)/256,256>>>(s.d,n,parentBuffers().device,buffers().device,map,runs);
    weightInherited<<<(n+255)/256,256>>>(s.d.counts,n,runs);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(s.counts,s.d.counts,(n+1)*sizeof(int),cudaMemcpyDeviceToHost));
    return true;
}

const int *inheritedCounts(const void *pool, int n) {
    auto &s = runStorage();
    return s.counts[n] || std::memcmp(pool,s.keys,n*sizeof(uintptr_t)) ? nullptr : s.counts;
}
