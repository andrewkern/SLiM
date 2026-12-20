// Standalone lower-transfer-cost test of exact GSL alias preprocessing.
// Input is one row per snapshot, seed followed by 10,000 fitness weights.
#include <cuda_runtime.h>
#include "gsl_randist.h"
#include <chrono>
#include <iostream>
#include <cstring>
#include <cstdlib>

constexpr int N = 10000;
struct Table { double f[N]; uint16_t alias[N]; };

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::cerr << cudaGetErrorString(status) << '\n';
        std::exit(1);
    }
}

// One warp. The two LIFO stacks grow from opposite ends of a shared
// array. GSL's ordered total and successive deficit updates are serial.
__global__ void prepare(const double *weights, Table *out) {
    extern __shared__ double e[];
    auto *stack = reinterpret_cast<uint16_t *>(e+N);
    int lane = threadIdx.x;
    for (int i=lane; i<N; i+=32) e[i] = weights[i];
    __syncwarp();
    double total = 0;
    if (!lane) for (int i=0; i<N; ++i) total += e[i];
    total = __shfl_sync(0xffffffffu, total, 0);
    constexpr double mean = 1.0/N;
    int small = 0, big = N;
    for (int k=0; k<N; k+=32) {
        int i = k+lane;
        double p = i<N ? e[i]/total : 0;
        unsigned lo = __ballot_sync(0xffffffffu, i<N && p<mean);
        unsigned hi = __ballot_sync(0xffffffffu, i<N && p>=mean);
        unsigned prev = (1u<<lane)-1;
        if (i<N) {
            e[i] = p;
            stack[p<mean ? small+__popc(lo&prev) : big-1-__popc(hi&prev)] = i;
            out->alias[i] = i;
            out->f[i] = 1;
        }
        small += __popc(lo);
        big -= __popc(hi);
    }
    __syncwarp();
    if (!lane) {
        while (small && big<N) {
            int s = stack[--small], b = stack[big++];
            out->alias[s] = b;
            out->f[s] = N*e[s];
            e[b] -= mean-e[s];
            if (e[b]<mean) stack[small++] = b;
            else if (e[b]>mean) stack[--big] = b;
        }
    }
    __syncwarp();
    for (int i=lane; i<N; i+=32) out->f[i] = (out->f[i]+i)/N;
}

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr int bytes = N*(sizeof(double)+sizeof(uint16_t)), reps = 200;
    double weights[N], *device;
    Table host, *out;
    check(cudaMalloc(&device, sizeof(weights)));
    check(cudaMalloc(&out, sizeof(host)));
    check(cudaFuncSetAttribute(prepare, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    std::cout << "seed,gsl_us,cuda_us\n";
    int seed;
    while (std::cin >> seed) {
        for (double &v : weights) if (!(std::cin >> v)) return 2;
        check(cudaMemcpy(device, weights, sizeof(weights), cudaMemcpyHostToDevice));
        prepare<<<1,32,bytes>>>(device, out);
        check(cudaMemcpy(&host, out, sizeof(host), cudaMemcpyDeviceToHost));
        auto *ref = gsl_ran_discrete_preproc(N, weights);
        for (int i=0; i<N; ++i)
            if (host.alias[i] != ref->A[i] || std::memcmp(host.f+i,ref->F+i,sizeof(double))) {
                std::cerr << "Mismatch at " << i << '\n';
                return 3;
            }
        gsl_ran_discrete_free(ref);
        auto t = Clock::now();
        for (int j=0; j<reps; ++j)
            gsl_ran_discrete_free(gsl_ran_discrete_preproc(N, weights));
        double us = std::chrono::duration<double,std::micro>(Clock::now()-t).count()/reps;
        check(cudaEventRecord(start));
        for (int j=0; j<reps; ++j) prepare<<<1,32,bytes>>>(device, out);
        check(cudaEventRecord(end));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        std::cout << seed << ',' << us << ',' << ms*1000/reps << '\n';
    }
    cudaFree(device); cudaFree(out);
    cudaEventDestroy(start); cudaEventDestroy(end);
}
