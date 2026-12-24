// Use the bundled tskit writer for the complete format, including the
// UUID, ragged columns and indexes. Large exports on local filesystems
// can avoid allocating and populating a second copy in the page cache.
#pragma once
#include "gpu/common/tree_transfer.h"
#if defined(__linux__) && defined(__GLIBC__) && defined(_GNU_SOURCE)
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace slim_gpu {
#if defined(__linux__) && defined(__GLIBC__) && defined(O_DIRECT) && defined(_GNU_SOURCE)
namespace tree_io {
struct Output {
    static constexpr size_t block=8u<<20;
    const TreeTransfer &transfer;
    unsigned sent=0;
    explicit Output(const TreeTransfer &t) : transfer(t) {}
    int fd,flags;
    char *data;
    size_t used=0;
    bool direct=false;
    int error=0;

    bool buffered() {
        if (direct && fcntl(fd,F_SETFL,flags)<0) { error=errno; return false; }
        direct=false;
        return true;
    }
    bool flush() {
        size_t at=0;
        while (at<used) {
            ssize_t done=::write(fd,data+at,used-at);
            if (done>0) {
                at+=size_t(done);
                if (at<used && !buffered()) return false;
            } else if (done<0 && errno==EINTR) continue;
            else if (done<0 && direct && (errno==EINVAL || errno==EOPNOTSUPP)) {
                if (!buffered()) return false;
            } else {
                error=done<0 ? errno : EIO;
                return false;
            }
        }
        used=0;
        return true;
    }
    static ssize_t append(void *cookie,const char *src,size_t bytes) {
        auto &out=*static_cast<Output *>(cookie);
        if (out.error) return 0;
        // The writer borrows the complete column for one fwrite. Check
        // both address and length. If the writer's behavior changes the
        // missing bit below forces a full native rewrite.
        const char *device=nullptr;
        for (int i=0;i<out.transfer.count;++i) {
            const auto &c=out.transfer.columns[i];
            if (c.host==src && c.bytes==bytes) {
                device=static_cast<const char *>(c.device);
                out.sent|=1u<<i;
                break;
            }
        }
        size_t copied=0;
        while (copied<bytes) {
            size_t n=std::min(bytes-copied,block-out.used);
            if (device) TreeTransfer::download(out.data+out.used,device+copied,n);
            else std::memcpy(out.data+out.used,src+copied,n);
            copied+=n;
            out.used+=n;
            if (out.used==block && !out.flush()) return 0;
        }
        return ssize_t(bytes);
    }
    int dump(const tsk_table_collection_t &t,FILE *original) {
        auto native=[&]() {
            transfer.materialize();
            return tsk_table_collection_dumpf(&t,original,0);
        };
        fd=fileno(original);
        struct stat info;
        void *memory=nullptr;
        if (fstat(fd,&info) || !S_ISREG(info.st_mode) || (flags=fcntl(fd,F_GETFL))<0 ||
            posix_memalign(&memory,4096,block)) return native();
        data=static_cast<char *>(memory);
        cookie_io_functions_t ops{};
        ops.write=append;
        FILE *stream=fopencookie(this,"w",ops);
        if (!stream || fcntl(fd,F_SETFL,flags|O_DIRECT)<0) {
            if (stream) std::fclose(stream);
            std::free(data);
            return native();
        }
        direct=true;
        bool pinned=transfer.count && TreeTransfer::pin(data,block);
        std::setvbuf(stream,nullptr,_IONBF,0);
        int rc=tsk_table_collection_dumpf(&t,stream,0);
        if (std::fclose(stream) || error || (!rc && (!buffered() || !flush()))) rc=TSK_ERR_IO;
        if (pinned) TreeTransfer::unpin(data);
        std::free(data);
        if (!rc && sent!=(1u<<transfer.count)-1) {
            if (ftruncate(fd,0) || std::fseek(original,0,SEEK_SET)) return TSK_ERR_IO;
            return native();
        }
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_TREE_STREAM %u\n",sent);
        if (error) errno=error;
        return rc;
    }
};
}
#endif

inline TreeTransfer *streamingTarget(TreeTransfer &transfer) {
#if defined(__linux__) && defined(__GLIBC__) && defined(O_DIRECT) && defined(_GNU_SOURCE)
    if (!std::getenv("SLIM_GPU_BUFFERED_OUTPUT") && !std::getenv("SLIM_GPU_HOST_COLUMNS")) return &transfer;
#endif
    return nullptr;
}

inline int dumpSpatialTree(const tsk_table_collection_t &t,const char *path,bool resident,
                           const TreeTransfer &transfer) {
    TreeClock dumpClock("tree_dump");
#if defined(__linux__) && defined(__GLIBC__) && defined(O_DIRECT) && defined(_GNU_SOURCE)
    if (resident && t.edges.num_rows>=(1u<<20) && !std::getenv("SLIM_GPU_BUFFERED_OUTPUT")) {
        FILE *file=std::fopen(path,"wb");
        if (!file) return TSK_ERR_IO;
        tree_io::Output writer(transfer);
        int rc=writer.dump(t,file);
        if (std::fclose(file) && !rc) rc=TSK_ERR_IO;
        if (rc) {
            int saved=errno;
            std::remove(path);
            errno=saved;
        }
        return rc;
    }
#endif
    transfer.materialize();
    return tsk_table_collection_dump(&t,path,0);
}
}
