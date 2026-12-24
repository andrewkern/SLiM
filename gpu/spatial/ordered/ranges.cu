#include <algorithm>
#include <cuda_runtime.h>
#include <cstdio>
#include "ranges.h"
#include "gpu/common/runtime_buffers.cuh"
#include "visit.cuh"
#include "gpu/common/runtime.h"
namespace ordered {
// The row limit bounds traversal depth. The count pass accumulates in
// 64 bits, and only batches fitting the output budget can reach emit.
constexpr int maxRows = 1000000, maxWidth = 8192, maxHits = 16*1024*1024;
// Count and emit in the same k-d traversal order. The atomic only reserves
// disjoint row storage, and has no effect on the order within a row.
template<bool emit>
__global__ void traverse(const double *xyz, int n, const int *order, int m, double squared,
                         Row *rows, Hit *hits, unsigned long long *total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || (emit && rows[i].count<=0)) return;
    int size=0;
    auto record=[&](int j, double distance2) {
        if (emit) hits[rows[i].offset+size]={j,__double2float_rn(__dsqrt_rn(distance2))};
        return ++size > maxWidth;
    };
    visit(xyz,order,0,m,squared,i,record);
    if (!emit) {
        if (size>maxWidth) rows[i]={0,-1};
        else rows[i]={int(atomicAdd(total,static_cast<unsigned long long>(size))),size};
    }
}
Batch launch(const double *xyz, int n, const int *order, int m, double squared) {
    static GPUArray<double> coords;
    static GPUArray<int> indices;
    static GPUArray<unsigned long long> total;
    static GPUArray<Row> deviceRows;
    static GPUArray<Row,PinnedMemory> rows;
    static GPUArray<Hit> deviceHits;
    static GPUArray<Hit,PinnedMemory> hits;
    auto ok=[](cudaError_t err) {
        if (err==cudaSuccess) return true;
        if (slim_gpu::runtime.reports) std::fprintf(stderr,"ordered search: %s\n",cudaGetErrorString(err));
        cudaGetLastError(); return false;
    };
    if (m<=0 || n>maxRows || m>n || !ok(total.tryReserve(1,1)) ||
        !ok(coords.tryReserve(n*3,maxRows*3)) || !ok(indices.tryReserve(m,maxRows)) ||
        !ok(deviceRows.tryReserve(n,maxRows)) || !ok(rows.tryReserve(n,maxRows))) return {};
    if (!ok(cudaMemcpy(coords.data,xyz,3*n*sizeof(double),cudaMemcpyHostToDevice)) ||
        !ok(cudaMemcpy(indices.data,order,m*sizeof(int),cudaMemcpyHostToDevice)) ||
        !ok(cudaMemset(total.data,0,sizeof(*total.data)))) return {};
    traverse<false><<<(n+127)/128,128>>>(coords.data,n,indices.data,m,squared,deviceRows.data,nullptr,total.data);
    unsigned long long used = 0;
    if (!ok(cudaGetLastError()) || !ok(cudaMemcpy(&used,total.data,sizeof(used),cudaMemcpyDeviceToHost)) ||
        used > maxHits || !ok(hits.tryReserve(used,maxHits)) || !ok(deviceHits.tryReserve(used,maxHits))) return {};
    if (used) {
        traverse<true><<<(n+127)/128,128>>>(coords.data,n,indices.data,m,squared,deviceRows.data,deviceHits.data,nullptr);
        if (!ok(cudaGetLastError()) ||
            !ok(cudaMemcpy(hits.data,deviceHits.data,used*sizeof(Hit),cudaMemcpyDeviceToHost))) return {};
    }
    if (!ok(cudaMemcpy(rows.data,deviceRows.data,n*sizeof(Row),cudaMemcpyDeviceToHost))) return {};
    return {rows.data,hits.data};
}
}
