#pragma once
#include "gpu/common/runtime.h"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace slim_gpu {
// Hint only on the aligned interior of a large host allocation. Ownership
// and the allocator's normal lifetime rules stay with Eidos or tskit.
inline void largePages(void *p,size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    constexpr uintptr_t boundary=2u<<20;
    if (p && bytes>=2*boundary && runtime.enabled && !std::getenv("SLIM_GPU_SMALL_PAGES")) {
        uintptr_t first=(uintptr_t(p)+boundary-1)&~(boundary-1);
        uintptr_t end=(uintptr_t(p)+bytes)&~(boundary-1);
        madvise(reinterpret_cast<void *>(first),end-first,MADV_HUGEPAGE);
    }
#endif
}
}
