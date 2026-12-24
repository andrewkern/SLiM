#pragma once
#include <cstddef>

namespace slim_gpu {
// A single output operation owns the six bindings. Only a raw, mutation-
// free export can defer the transfer: tskit and SLiM have no remaining
// edge processing, and kastore borrows the six arrays for serialization.
struct TreeTransfer {
    struct Column {
        void *host;
        const void *device;
        size_t bytes;
    };
    Column columns[6]{};
    int count=0;

    template<class T> void bind(T *host,const T *device,int rows) {
        columns[count++]={host,device,size_t(rows)*sizeof(T)};
    }
    static void download(void *out,const void *device,size_t bytes);
    static bool pin(void *data,size_t bytes);
    static void unpin(void *data);
    void materialize() const {
        for (int i=0;i<count;++i) {
            const auto &c=columns[i];
            download(c.host,c.device,c.bytes);
        }
    }
};
}
