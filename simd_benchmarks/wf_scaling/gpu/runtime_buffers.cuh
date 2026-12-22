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
