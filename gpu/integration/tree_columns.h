#pragma once
#include "gpu/common/large_pages.h"

namespace slim_gpu {
template<class T> T *treeColumn(size_t n,bool deferred=false) {
    size_t bytes=n*sizeof(T);
    auto *p=static_cast<T *>(deferred ? tsk_calloc(n,sizeof(T)) : tsk_malloc(bytes));
    largePages(p,bytes);
    return p;
}
}
