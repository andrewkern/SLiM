#include "gpu/common/batch.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

#include "gpu/common/runtime_buffers.cuh"

#ifdef SLIM_GPU_TIMING
// The existing synchronous result copy completes both events before report().
struct KernelTimer {
    cudaEvent_t start, end;
    KernelTimer() { check(cudaEventCreate(&start)); check(cudaEventCreate(&end)); }
    ~KernelTimer() { cudaEventDestroy(start); cudaEventDestroy(end); }
    void report(const char *name) {
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        fprintf(stderr, "KERNEL %s %.9g\n", name, ms);
    }
};
#endif

// Both the spatial and WF samplers use the bundled GSL's exact tables.
namespace wf_gaussian {
#include "spatial_ziggurat.h"
}

// These kernels share device buffers and inline helpers in one CUDA translation unit.
#include "gpu/fitness/fitness.cuh"
#include "gpu/wf/parents.cuh"
#include "gpu/wf/gametes.cuh"
#include "gpu/trees/tree_sort.cuh"
#include "gpu/trees/wf_simplify.cuh"
#include "gpu/trees/window.cuh"
#include "gpu/wf/wf_alias.cuh"
#include "gpu/wf/wf_events.cuh"
#include "gpu/wf/wf_dense.cuh"
#include "gpu/wf/wf_loop.cuh"
#include "gpu/wf/dense_crossovers.cuh"
#include "gpu/wf/deme_parents.cuh"
#include "gpu/trees/wf_reach.cuh"
#include "gpu/trees/wf_records.cuh"
#include "gpu/trees/wf_tracked.cuh"
#include "gpu/spatial/spatial.cuh"
#include "gpu/spatial/spatial_loop.cuh"

namespace slim_gpu {

Runtime runtime;

void initializeRuntime() {
    const char *mode = std::getenv("SLIM_GPU");
#ifdef SLIM_GPU_TIMING
    // Instrumented builds keep the historical opt-in stage selection.
    if (!mode) return;
#endif
    if (mode && std::strcmp(mode, "0") == 0) return;
    runtime.automatic = !mode;
    runtime.reports = mode || std::getenv("SLIM_GPU_TRACE_BATCHES") ||
                      std::getenv("SLIM_GPU_TREE_TIMING") || std::getenv("SLIM_GPU_TRACE_FALLBACK");

    // Probe the selected device and the compiled image before taking
    // ownership of any state. A driver alone does not guarantee that
    // this build can launch kernels on the visible GPU.
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaSuccess && !devices) status = cudaErrorNoDevice;
    cudaFuncAttributes attributes;
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&attributes, selectIDs);
    if (status != cudaSuccess) {
        if (runtime.reports)
            std::fprintf(stderr, "CUDA unavailable, using SLiM CPU paths (%s)\n", cudaGetErrorString(status));
        return;
    }
    runtime.enabled = true;
}

} // namespace slim_gpu
