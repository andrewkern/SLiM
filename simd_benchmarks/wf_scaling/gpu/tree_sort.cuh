// Stable radix passes from least to most significant field reproduce
// SLiM's (parent time, parent, child, left) edge order.
#include <cub/device/device_radix_sort.cuh>
namespace {
struct EdgeColumns {
    int *parent, *child;
    double *left, *right;
    void allocate(int n) {
        check(cudaMalloc(&parent, n*sizeof(int)));
        check(cudaMalloc(&child, n*sizeof(int)));
        check(cudaMalloc(&left, n*sizeof(double)));
        check(cudaMalloc(&right, n*sizeof(double)));
    }
    void release() {
        cudaFree(parent); cudaFree(child); cudaFree(left); cudaFree(right);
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
        cudaFree(times); cudaFree(keys); cudaFree(sorted); cudaFree(a); cudaFree(b); cudaFree(scratch);
    }
    ~EdgeWorkspace() { release(); }
    void reserve(int n) {
        if (n <= capacity) return;
        if (capacity) release();
        capacity = n+n/4;
        in.allocate(capacity); out.allocate(capacity);
        check(cudaMalloc(&times, capacity*sizeof(double)));
        check(cudaMalloc(&keys, capacity*sizeof(uint64_t)));
        check(cudaMalloc(&sorted, capacity*sizeof(uint64_t)));
        check(cudaMalloc(&a, capacity*sizeof(int)));
        check(cudaMalloc(&b, capacity*sizeof(int)));
        scratch = nullptr;
        check(cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sorted, a, b, capacity));
        check(cudaMalloc(&scratch, bytes));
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
