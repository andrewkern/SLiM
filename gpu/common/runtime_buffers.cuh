#pragma once
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cuda_runtime.h>

// Once a resident loop owns the state it cannot silently discard
// failed work. Optional batches use tryReserve() before that point.
static inline void check(cudaError_t status) {
    if (status!=cudaSuccess) {
        std::fprintf(stderr,"CUDA error: %s\n",cudaGetErrorString(status));
        std::exit(1);
    }
}

// Build a view over one contiguous allocation. The first pass computes
// the size without doing pointer arithmetic on a null base. CUDA kernels
// receive the finished view by value, so there is no pointer upload.
struct GPUBufferLayout {
    unsigned char *base;
    size_t bytes = 0;
    explicit GPUBufferLayout(void *memory) : base(static_cast<unsigned char *>(memory)) {}

    template<class T> void take(T *&ptr, size_t count) {
        bytes = (bytes+alignof(T)-1) & ~(alignof(T)-1);
        ptr = base && count ? reinterpret_cast<T *>(base+bytes) : nullptr;
        bytes += count*sizeof(T);
    }
};

// Reuse capacity across size changes. Variable-size nonWF cohorts in
// particular should not cause a new allocation on every tick.
inline size_t gpuGrowth(size_t previous, size_t required) {
    return required <= previous ? previous : std::max(required, previous+previous/2);
}

// Page locking pays off for per-tick asynchronous traffic. For large
// snapshots that are used synchronously once or twice per simulation,
// its allocation cost can exceed the cost of the transfer itself.
template<class T, bool pinned=true> struct GPUTransfer {
    T *host = nullptr, *device = nullptr;
    size_t capacity = 0;
    void release() {
        cudaFree(device);
        if (pinned) cudaFreeHost(host);
        else delete[] host;
        host = device = nullptr;
    }
    GPUTransfer() = default;
    GPUTransfer(const GPUTransfer &) = delete;
    GPUTransfer &operator=(const GPUTransfer &) = delete;
    ~GPUTransfer() { release(); }
    void reserve(size_t size) {
        if (size<=capacity) return;
        release();
        capacity = std::max(size,capacity ? 2*capacity : (sizeof(T)>128 ? 1 : 1024));
        check(cudaMalloc(&device,capacity*sizeof(T)));
        if (pinned) check(cudaMallocHost(&host,capacity*sizeof(T)));
        else host = new T[capacity];
    }
    // Bulk copies of packed columns can include gaps between aligned
    // fields. Initialize the padding once when allocating the buffer.
    void reserveInitialized(size_t size) {
        if (size<=capacity) return;
        reserve(size);
        check(cudaMemsetAsync(device,0,capacity*sizeof(T)));
    }
    void receive(size_t size) {
        if (size) check(cudaMemcpyAsync(host,device,size*sizeof(T),cudaMemcpyDeviceToHost));
    }
};

struct DeviceMemory {
    template<class T> static cudaError_t allocate(T **p,size_t n) { return cudaMalloc(p,n); }
    static void release(void *p) { cudaFree(p); }
};
struct PinnedMemory {
    template<class T> static cudaError_t allocate(T **p,size_t n) { return cudaMallocHost(p,n); }
    static void release(void *p) { if (p) cudaFreeHost(p); }
};
template<class T,class Allocator=DeviceMemory> struct GPUArray {
    T *data = nullptr;
    int capacity = 0;
    GPUArray() = default;
    GPUArray(const GPUArray &) = delete;
    GPUArray &operator=(const GPUArray &) = delete;
    ~GPUArray() { Allocator::release(data); }
    void swap(GPUArray &other) noexcept {
        std::swap(data,other.data);
        std::swap(capacity,other.capacity);
    }
    cudaError_t tryReserve(int n,int limit,int keep=0) {
        if (n>limit) return cudaErrorMemoryAllocation;
        if (n<=capacity) return cudaSuccess;
        int size=n+std::min(n/4,limit-n);
        T *next;
        auto status=Allocator::allocate(&next,size*sizeof(T));
        if (status!=cudaSuccess) return status;
        if (keep) check(cudaMemcpyAsync(next,data,keep*sizeof(T),cudaMemcpyDeviceToDevice));
        Allocator::release(data);
        data = next;
        capacity = size;
        return cudaSuccess;
    }
    void reserve(int n,int keep=0) {
        check(tryReserve(n,INT_MAX,keep));
    }
    // For sparse arrays whose entire reserved prefix is copied on
    // growth. Leave the retained values alone and zero the new tail.
    void reserveInitialized(int n,int keep=0) {
        if (n<=capacity) return;
        reserve(n,keep);
        check(cudaMemsetAsync(data+keep,0,(capacity-keep)*sizeof(T)));
    }
    void upload(const T *host,int n) {
        if (!n) return;
        reserve(n);
        check(cudaMemcpy(data,host,n*sizeof(T),cudaMemcpyHostToDevice));
    }
};
