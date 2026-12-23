// Stable radix passes from least to most significant field reproduce
// SLiM's (parent time, parent, child, left) edge order.
#include <cub/device/device_radix_sort.cuh>
namespace {
// The sorting and simplification scratch buffers are used exclusively
// on stream 0. Reuse their backing pages when a larger cohort arrives.
#if CUDART_VERSION >= 11020
static bool treeAsync() {
    static const bool available=[] {
        int device=0, support=0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&support,cudaDevAttrMemoryPoolsSupported,device));
        return support && !std::getenv("SLIM_GPU_SYNC_SCRATCH");
    }();
    return available;
}
#endif
template<class T> static cudaError_t treeAllocate(T **p,size_t bytes) {
#if CUDART_VERSION >= 11020
    if (treeAsync()) return cudaMallocAsync(p,bytes,0);
#endif
    return cudaMalloc(p,bytes);
}
static void treeRelease(void *p) {
    if (!p) return;
#if CUDART_VERSION >= 11020
    if (treeAsync()) {
        cudaFreeAsync(p,0);
        return;
    }
#endif
    cudaFree(p);
}
// Restrict stream ordering to arrays used on the default stream.
struct TreeMemory {
    template<class T> static cudaError_t allocate(T **p,size_t n) { return treeAllocate(p,n); }
    static void release(void *p) { treeRelease(p); }
};
template<class T> using TreeArray=GPUArray<T,TreeMemory>;

struct EdgeColumns {
    int *parent, *child;
    double *left, *right;
    void allocate(int n) {
        check(treeAllocate(&parent, n*sizeof(int)));
        check(treeAllocate(&child, n*sizeof(int)));
        check(treeAllocate(&left, n*sizeof(double)));
        check(treeAllocate(&right, n*sizeof(double)));
    }
    void release() {
        treeRelease(parent); treeRelease(child); treeRelease(left); treeRelease(right);
    }
    void copy(const EdgeColumns &src, int n, cudaMemcpyKind kind) {
        check(cudaMemcpy(parent, src.parent, n*sizeof(int), kind));
        check(cudaMemcpy(child, src.child, n*sizeof(int), kind));
        check(cudaMemcpy(left, src.left, n*sizeof(double), kind));
        check(cudaMemcpy(right, src.right, n*sizeof(double), kind));
    }
};
struct EdgeWorkspace {
    EdgeColumns in{}, out{};
    double *times = nullptr;
    uint64_t *keys = nullptr, *sorted = nullptr;
    int *a = nullptr, *b = nullptr;
    void *scratch = nullptr;
    size_t bytes = 0;
    int capacity = 0;
    void release() {
        in.release(); out.release();
        treeRelease(times); treeRelease(keys); treeRelease(sorted); treeRelease(a); treeRelease(b); treeRelease(scratch);
    }
    ~EdgeWorkspace() { release(); }
    void reserve(int n) {
        if (n <= capacity) return;
        if (capacity) release();
        capacity = n+n/4;
        in.allocate(capacity); out.allocate(capacity);
        check(treeAllocate(&times, capacity*sizeof(double)));
        check(treeAllocate(&keys, capacity*sizeof(uint64_t)));
        check(treeAllocate(&sorted, capacity*sizeof(uint64_t)));
        check(treeAllocate(&a, capacity*sizeof(int)));
        check(treeAllocate(&b, capacity*sizeof(int)));
        scratch = nullptr;
        check(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sorted, a, b, capacity));
        check(treeAllocate(&scratch, bytes));
    }
};
__global__ void edgeKeys(EdgeColumns in, const double *times, int *order, uint64_t *keys, int n, int pass) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (pass == 0) {
        order[i] = i;
        keys[i] = __double_as_longlong(in.left[i]+0.0);
    } else {
        int j = order[i];
        if (pass == 1) keys[i] = (uint64_t(in.parent[j])<<32) | uint32_t(in.child[j]);
        else {
            uint64_t bits = __double_as_longlong(times[in.parent[j]]+0.0);
            keys[i] = (bits>>63) ? ~bits : bits ^ (uint64_t(1)<<63);
        }
    }
}
__global__ void gatherEdges(EdgeColumns in, EdgeColumns out, const int *order, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = order[i];
    out.parent[i] = in.parent[j]; out.child[i] = in.child[j];
    out.left[i] = in.left[j]; out.right[i] = in.right[j];
}
}
static EdgeWorkspace &edgeWorkspace() { static EdgeWorkspace storage; return storage; }

// The input is already ordered by (parent time, parent, child, left).
// A stable sort on left preserves the three insertion tie breakers.
// Reading in reverse order gives all three removal tie breakers.
__global__ void indexKeys(const double *position,int n,bool reverse,uint64_t *keys,int *rows) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j = reverse ? n-1-i : i;
    keys[i] = __double_as_longlong(position[j]+0.0);
    rows[i] = j;
}

void indexSortedEdges(int n,const double *left,const double *right,int *insert,int *remove) {
    auto &w = edgeWorkspace();
    w.reserve(n);
    for (int side=0;side<2;++side) {
        check(cudaMemcpy(w.in.left,side ? right : left,n*sizeof(double),cudaMemcpyHostToDevice));
        indexKeys<<<(n+255)/256,256>>>(w.in.left,n,side,w.keys,w.a);
        check(cudaGetLastError());
        size_t bytes = w.bytes;
        check(cub::DeviceRadixSort::SortPairs(w.scratch,bytes,w.keys,w.sorted,w.a,w.b,n));
        check(cudaMemcpy(side ? remove : insert,w.b,n*sizeof(int),cudaMemcpyDeviceToHost));
    }
}
// The original path handled up to 2^24 rows. Check large growth before
// touching the host tables. The two edge column sets, times, two key
// and index pairs and CUB temporary storage share one high-water mark.
static uint64_t sortGrowth(uint64_t rows) {
    return rows>uint64_t(edgeWorkspace().capacity) ? 128*rows : 0;
}
static bool treeMemoryFits(uint64_t bytes) {
    if (!bytes) return true;
    size_t available, total;
    check(cudaMemGetInfo(&available,&total));
    // Leave room for new generation data and CUDA allocations.
    return available>=bytes+(512ull<<20);
}
bool treeSortFits(uint64_t nodes,uint64_t edges) {
    uint64_t rows = std::max(nodes,edges);
    return rows<=(1u<<24) || (rows<=wfTreeLimit && treeMemoryFits(sortGrowth(rows)));
}
static void sortDeviceEdges(EdgeWorkspace &w,int n) {
    int *order = w.a, *next = w.b;
    for (int pass=0; pass<3; ++pass) {
        edgeKeys<<<(n+255)/256,256>>>(w.in,w.times,order,w.keys,n,pass);
        check(cudaGetLastError());
        size_t bytes = w.bytes;
        check(cub::DeviceRadixSort::SortPairs(w.scratch,bytes,w.keys,w.sorted,order,next,n));
        int *tmp = order; order = next; next = tmp;
    }
    gatherEdges<<<(n+255)/256,256>>>(w.in,w.out,order,n);
    check(cudaGetLastError());
}
void sortTreeEdges(int n, int nodes, int *parent, int *child, double *left, double *right, const double *time, bool resident) {
    auto &w = edgeWorkspace();
    w.reserve(n > nodes ? n : nodes);
    EdgeColumns host{parent,child,left,right};
    w.in.copy(host,n,cudaMemcpyHostToDevice);
    check(cudaMemcpy(w.times,time,nodes*sizeof(double),cudaMemcpyHostToDevice));
    sortDeviceEdges(w,n);
    if (!resident) host.copy(w.out,n,cudaMemcpyDeviceToHost);
}
