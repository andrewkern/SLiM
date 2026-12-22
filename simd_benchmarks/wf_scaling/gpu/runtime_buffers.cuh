// Build a view over one contiguous allocation. The first pass computes
// the size without doing pointer arithmetic on a null base. CUDA kernels
// receive the finished view by value, so there is no pointer upload.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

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

template<class T> struct GPUTransfer {
    T *host = nullptr, *device = nullptr;
    size_t capacity = 0;
    ~GPUTransfer() { cudaFree(device); cudaFreeHost(host); }
    void reserve(size_t size) {
        if (size<=capacity) return;
        cudaFree(device);
        cudaFreeHost(host);
        capacity = std::max(size,capacity ? 2*capacity : (sizeof(T)>128 ? 1 : 1024));
        check(cudaMalloc(&device,capacity*sizeof(T)));
        check(cudaMallocHost(&host,capacity*sizeof(T)));
    }
    void receive(size_t size) {
        if (size) check(cudaMemcpyAsync(host,device,size*sizeof(T),cudaMemcpyDeviceToHost));
    }
};

template<class T> struct GPUArray {
    T *data = nullptr;
    int capacity = 0;
    ~GPUArray() { cudaFree(data); }
    void reserve(int n,int keep=0) {
        if (n<=capacity) return;
        T *next;
        capacity = n+n/4;
        check(cudaMalloc(&next,capacity*sizeof(T)));
        if (keep) check(cudaMemcpyAsync(next,data,keep*sizeof(T),cudaMemcpyDeviceToDevice));
        cudaFree(data);
        data = next;
    }
    void upload(const T *host,int n) {
        if (!n) return;
        reserve(n);
        check(cudaMemcpy(data,host,n*sizeof(T),cudaMemcpyHostToDevice));
    }
};
