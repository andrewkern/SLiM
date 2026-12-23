// Counts and unique minima are independent of bin order. Ordinary
// queries use the same periodic grid as the resident generation loop.
#include "gpu/spatial/spatial.h"
#include <cmath>

namespace spatial {
struct Grid {
    int nx, ny, stride;
    double width, height, limit;
    double2 *points;
    int *heads, *next;
    __device__ int2 cell(double2 p) const {
        // A position exactly on the upper bound belongs to the last cell.
        return {min(nx-1,int((p.x/width)*nx)),min(ny-1,int((p.y/height)*ny))};
    }
};

constexpr int threads = 128;
inline int blocks(int n) { return (n+threads-1)/threads; }
#include "gpu/spatial/spatial_neighbors.cuh"
}

bool gpuFindNeighbors(const double *positions,int n,double width,double height,
                      double radius,double radiusSquared,GPUNeighbors *output) {
    if (n>INT_MAX/9 || !(radius>0.) || !std::isnormal(radiusSquared) ||
        !(width>2*radius && height>2*radius) || !std::isfinite(width) || !std::isfinite(height))
        return false;
    // A margin beyond the radius keeps roundoff near bin boundaries
    // harmless. Bound the cell count by N, including for very small radii.
    static GPUTransfer<double2,false> points;
    static GPUTransfer<GPUNeighbors,false> neighbors;
    static GPUArray<int> lists;
    points.reserve(n);
    for (int i=0;i<n;++i) {
        double x = positions[3*i], y = positions[3*i+1];
        if (!(x>=0. && x<=width && y>=0. && y<=height)) return false;
        points.host[i] = {x,y};
    }
    check(cudaMemcpyAsync(points.device,points.host,n*sizeof(double2),cudaMemcpyHostToDevice));
    SpatialGridInfo info{radius,radiusSquared,width,height,true,-1};
    spatial::search<true>(info,points.device,n,true,lists,neighbors);
    check(cudaGetLastError());
    check(cudaMemcpy(output,neighbors.device,n*sizeof(GPUNeighbors),cudaMemcpyDeviceToHost));
    return true;
}
