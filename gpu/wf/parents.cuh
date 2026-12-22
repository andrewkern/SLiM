namespace {
struct ParentBuffers {
    bool resolving = false;
    ParentDraws host{}, device{};
    uintptr_t *result = nullptr, *out = nullptr;
    void *input = nullptr, *storage = nullptr;
    size_t capacity = 0, bytes = 0;
    void release() {
        cudaFreeHost(result); cudaFree(out);
        cudaFreeHost(input); cudaFree(storage);
    }
    ~ParentBuffers() { release(); }
    static size_t layout(ParentDraws &p,void *memory,size_t n) {
        GPUBufferLayout l(memory);
        l.take(p.uniform,2*n);
        l.take(p.threshold,n);
        l.take(p.alias,n);
        l.take(p.flags,2*n);
        return l.bytes;
    }
    void resize(int n) {
        if (n==host.n) return;
        if (resolving) std::abort();
        if (size_t(n)>capacity) {
            release();
            capacity = gpuGrowth(capacity,n);
            size_t size = layout(host,nullptr,capacity);
            check(cudaMallocHost(&result,2*capacity*sizeof(uintptr_t)));
            check(cudaMalloc(&out,2*capacity*sizeof(uintptr_t)));
            check(cudaMallocHost(&input,size));
            check(cudaMalloc(&storage,size));
        }
        host.n = device.n = n;
        // Repack the live prefix even when reusing a larger allocation.
        bytes = layout(host,input,n);
        layout(device,storage,n);
    }
    void upload() {
        device.replay = host.replay;
        check(cudaMemcpyAsync(storage,input,bytes,cudaMemcpyHostToDevice));
    }
};
ParentBuffers &parentBuffers() { static ParentBuffers b; return b; }

// pcg64_fast uses the post-step state and XSL-RR output. Each pair
// starts at its own checkpoint so a variable number of event draws
// between children cannot shift the stream.
__device__ double replayUniform(ParentSeed state, int j) {
    constexpr uint64_t lo = 4865540595714422341ULL, hi = 2549297995355413924ULL;
    for (int k=0; k<=(j&1); ++k) {
        state.high = __umul64hi(state.low,lo) + state.low*hi + state.high*lo;
        state.low *= lo;
    }
    uint64_t word = state.high ^ state.low;
    unsigned rot = state.high >> 58;
    word = (word >> rot) | (word << ((64-rot)&63));
    return double(word >> 11) * (1.0/9007199254740992.0);
}

__device__ double parentUniform(const ParentDraws *p, int j) {
    return p->replay ? replayUniform(p->seeds()[j/2],j) : p->uniform[j];
}

__global__ void replayUniforms(ParentDraws p, double *values) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j < 2*p.n) values[j] = parentUniform(&p,j);
}

// GSL's KNUTH_CONVENTION. Each row of the inheritance matrix selects
// one of two parental indices and one strand.
__global__ void chooseParents(ParentDraws p, HaploIndex *slots, uintptr_t *out, const uintptr_t *runs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*p.n) return;
    double u = parentUniform(&p,j);
    int c = int(u*p.n);
    int parent = u < p.threshold[c] ? c : int(p.alias[c]);
    int source = 2*parent + (p.flags[j] & 1);
    slots[j] = source;
    if (runs) out[j] = runs[source];
}
}

#include "gpu/fitness/run_counts.cuh"

ParentDraws *parentDraws(int n) {
    auto &p = parentBuffers();
    p.resize(n);
    return &p.host;
}
void checkParentDraws(double *values) {
    auto &p = parentBuffers();
    double *tmp;
    check(cudaMalloc(&tmp,2*p.host.n*sizeof(double)));
    p.upload();
    replayUniforms<<<(2*p.host.n+127)/128,128>>>(p.device,tmp);
    check(cudaGetLastError());
    check(cudaMemcpy(values,tmp,2*p.host.n*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaFree(tmp));
}

uintptr_t *resolveParents(HaploIndex *sources, int map) {
    auto &p = parentBuffers();
    auto &b = buffers();
    if (p.resolving) {
        if (map < 0) std::abort();
        if (sources) check(cudaMemcpy(sources, b.device.slots, 2*p.host.n*sizeof(HaploIndex), cudaMemcpyDeviceToHost));
        check(cudaStreamSynchronize(0));
        p.resolving = false;
        return p.result;
    }
    p.upload();
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
    check(cudaEventRecord(timer.start));
#endif
    chooseParents<<<(2*p.host.n+127)/128,128>>>(p.device, b.device.slots, p.out, map >= 0 ? b.device.tokens[map] : nullptr);
    check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
    check(cudaEventRecord(timer.end));
#endif
    if (sources)
        check(cudaMemcpy(sources, b.device.slots, 2*p.host.n*sizeof(HaploIndex), cudaMemcpyDeviceToHost));
    if (map >= 0)
        check(cudaMemcpy(p.result, p.out, 2*p.host.n*sizeof(uintptr_t), cudaMemcpyDeviceToHost));
#ifdef SLIM_GPU_TIMING
    timer.report("parents");
#endif
    return map >= 0 ? p.result : nullptr;
}
