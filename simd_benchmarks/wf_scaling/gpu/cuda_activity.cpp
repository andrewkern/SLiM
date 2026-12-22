// Optional CUPTI collector for the normal GPU binary. See WF_LOOP.md.
// Sum device activity separately from wall time, including graph kernels.
#include <cupti.h>
#include <cxxabi.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace {
struct Totals {
    unsigned long long ns = 0, calls = 0, bytes = 0;
};
std::mutex mutex;
std::map<std::string,Totals> totals;
FILE *output;

void check(CUptiResult status) {
    if (status == CUPTI_SUCCESS) return;
    const char *message = "unknown error";
    cuptiGetResultString(status,&message);
    std::fprintf(stderr,"CUPTI error %s\n",message);
    std::_Exit(1);
}

void CUPTIAPI request(uint8_t **buffer,size_t *size,size_t *limit) {
    *size = 16 * 1024 * 1024;
    *limit = 0;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    if (!*buffer) {
        std::perror("CUPTI activity buffer");
        std::_Exit(1);
    }
}

void CUPTIAPI collect(CUcontext context,uint32_t stream,uint8_t *buffer,size_t,size_t used) {
    std::lock_guard<std::mutex> guard(mutex);
    CUpti_Activity *entry = nullptr;
    while (used) {
        auto status = cuptiActivityGetNextRecord(buffer,used,&entry);
        if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        check(status);
        if (entry->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto *k = reinterpret_cast<CUpti_ActivityKernel9 *>(entry);
            auto &row = totals[k->name ? k->name : "unknown"];
            ++row.calls;
            row.ns += k->end-k->start;
        } else if (entry->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto *copy = reinterpret_cast<CUpti_ActivityMemcpy5 *>(entry);
            auto &row = totals["Copy"+std::to_string(copy->copyKind)];
            ++row.calls;
            row.ns += copy->end-copy->start;
            row.bytes += copy->bytes;
        }
    }
    std::free(buffer);
    size_t lost;
    check(cuptiActivityGetNumDroppedRecords(context,stream,&lost));
    if (lost) {
        std::fprintf(stderr,"Dropped %zu CUPTI records\n",lost);
        std::_Exit(1);
    }
}

void finish() {
    check(cuptiActivityFlushAll(0));
    std::lock_guard<std::mutex> guard(mutex);
    std::fprintf(output,"duration_ns\tcalls\tbytes\tname\n");
    for (const auto &entry : totals) {
        int status;
        char *symbol = abi::__cxa_demangle(entry.first.c_str(),nullptr,nullptr,&status);
        std::string name = status ? entry.first : symbol;
        std::free(symbol);
        const auto &row = entry.second;
        std::fprintf(output,"%llu\t%llu\t%llu\t%s\n",row.ns,row.calls,row.bytes,name.c_str());
    }
    if (std::fclose(output)) {
        std::perror("CUPTI output");
        std::_Exit(1);
    }
}
}

extern "C" int InitializeInjection() {
    const char *path = std::getenv("SLIM_CUDA_ACTIVITY");
    if (!path || !*path) {
        std::fprintf(stderr,"Set SLIM_CUDA_ACTIVITY to a new TSV path\n");
        std::_Exit(1);
    }
    output = std::fopen(path,"wx");
    if (!output) {
        std::perror(path);
        std::_Exit(1);
    }
    check(cuptiActivityRegisterCallbacks(request,collect));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
    check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
    std::atexit(finish);
    return 1;
}
