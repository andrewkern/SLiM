#include "gpu/wf/kernels.cuh"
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
    // Only the default queue and the spatial/fitness worker overlap.
    // Reserving additional hardware connections at driver startup costs
    // memory and time even if no kernels are queued on them. Honor an
    // explicit caller setting and leave the environment Eidos sees intact.
#if !defined(_WIN32)
    bool limited=!std::getenv("CUDA_DEVICE_MAX_CONNECTIONS") &&
        ::setenv("CUDA_DEVICE_MAX_CONNECTIONS","2",0)==0;
#endif
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status == cudaSuccess && !devices) status = cudaErrorNoDevice;
    cudaFuncAttributes attributes;
    if (status == cudaSuccess) status = cudaFuncGetAttributes(&attributes, selectIDs);
#if !defined(_WIN32)
    if (limited) ::unsetenv("CUDA_DEVICE_MAX_CONNECTIONS");
#endif
    if (status != cudaSuccess) {
        if (runtime.reports)
            std::fprintf(stderr, "CUDA unavailable, using SLiM CPU paths (%s)\n", cudaGetErrorString(status));
        return;
    }
    runtime.enabled = true;
}

} // namespace slim_gpu
