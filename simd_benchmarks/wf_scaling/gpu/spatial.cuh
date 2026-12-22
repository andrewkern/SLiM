// Find neighbors on a periodic 2D grid. Each cell holds a linked list
// of indices. Counts and unique minima are independent of list order.
#include "spatial.h"
#include <cmath>

namespace spatial {
struct Grid {
    int nx, ny;
    double width, height, limit;
    double2 *points;
    int *heads, *next;
    __device__ int2 cell(double2 p) const {
        // A position exactly on the upper bound belongs to the last cell.
        return {min(nx-1,int((p.x/width)*nx)),min(ny-1,int((p.y/height)*ny))};
    }
};

__global__ void indexPoints(Grid g,int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int2 c = g.cell(g.points[i]);
    g.next[i] = atomicExch(g.heads+c.y*g.nx+c.x,i);
}

__global__ void findNeighbors(Grid g,int n,GPUNeighbors *neighbors) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double2 p = g.points[i];
    int2 c = g.cell(p);
    int count = 0, nearest = GPUNeighbors::None;
    double best = g.limit;
    for (int y=c.y-1;y<=c.y+1;++y) {
        int sy = y<0 ? -1 : int(y>=g.ny);
        for (int x=c.x-1;x<=c.x+1;++x) {
            int sx = x<0 ? -1 : int(x>=g.nx);
            int bin = (y-sy*g.ny)*g.nx+(x-sx*g.nx);
            for (int j=g.heads[bin];j>=0;j=g.next[j]) {
                // Match SLiM's periodic copies, then dist_sq2(). Folding
                // a displacement or using FMA can change a boundary tie.
                double2 q = g.points[j];
                double dx = __dadd_rn(q.x,sx*g.width)-p.x;
                double dy = __dadd_rn(q.y,sy*g.height)-p.y;
                double d = __dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy));
                if (j==i || d>g.limit) continue;
                ++count;
                if (nearest==GPUNeighbors::None || d<best) {
                    nearest = j;
                    best = d;
                } else if (d==best) nearest = GPUNeighbors::Tie;
            }
        }
    }
    neighbors[i] = {count,nearest};
}
}

bool gpuFindNeighbors(const double *positions,int n,double width,double height,
                      double radius,double radiusSquared,GPUNeighbors *output) {
    if (n>INT_MAX/9 || !(radius>0.) || !std::isnormal(radiusSquared) ||
        !(width>2*radius && height>2*radius) || !std::isfinite(width) || !std::isfinite(height))
        return false;
    // A margin beyond the radius keeps roundoff near bin boundaries
    // harmless. Bound the cell count by N, including for very small radii.
    int cap = int(std::sqrt(double(n)));
    auto cells = [&](double extent) { return std::max(1,int(std::min(double(cap),0.75*extent/radius))); };
    int nx = cells(width), ny = cells(height);
    static GPUTransfer<double2> points;
    static GPUArray<GPUNeighbors> neighbors;
    static GPUArray<int> lists;
    points.reserve(n);
    for (int i=0;i<n;++i) {
        double x = positions[3*i], y = positions[3*i+1];
        if (!(x>=0. && x<=width && y>=0. && y<=height)) return false;
        points.host[i] = {x,y};
    }
    lists.reserve(nx*ny+n);
    neighbors.reserve(n);
    spatial::Grid grid{nx,ny,width,height,radiusSquared,points.device,lists.data,lists.data+nx*ny};
    check(cudaMemcpyAsync(points.device,points.host,n*sizeof(double2),cudaMemcpyHostToDevice));
    check(cudaMemsetAsync(grid.heads,0xff,nx*ny*sizeof(int)));
    spatial::indexPoints<<<(n+127)/128,128>>>(grid,n);
    spatial::findNeighbors<<<(n+127)/128,128>>>(grid,n,neighbors.data);
    check(cudaGetLastError());
    check(cudaMemcpy(output,neighbors.data,n*sizeof(GPUNeighbors),cudaMemcpyDeviceToHost));
    return true;
}
