// Three lanes share a bin. Keep the first few residents at fixed
// offsets to eliminate most dependent loads. A separate linked list
// per lane handles arbitrarily crowded bins without dropping neighbors.
constexpr int listsPerBin = 3, rowsPerBin = 6;
__global__ void stripePoints(Grid g,int n,int females) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || i<females) return;
    int2 c = g.cell(g.points[i]);
    int bin = c.y*g.nx+c.x;
    int pos = atomicAdd(g.heads+bin,1);
    if (pos<g.stride) g.next[bin*g.stride+pos] = i;
    else {
        int *tails = g.heads+g.nx*g.ny;
        int *rest = g.next+g.nx*g.ny*g.stride;
        rest[i] = atomicExch(tails+bin*listsPerBin+i%listsPerBin,i+1);
    }
}
template<bool nearest,bool both>
__global__ void warpSearch(Grid g,int n,int females,GPUNeighbors *output) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=n) return;
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x%32;
    if (nearest && females>=0 && i>=females) {
        if (!lane) output[i] = {0,GPUNeighbors::None};
        return;
    }
    int answer = GPUNeighbors::None, count = 0;
    double best = INFINITY;
    if (lane<9*listsPerBin) {
        double2 p = g.points[i];
        int2 c = g.cell(p);
        int x = c.x-1+int((lane/listsPerBin)%3);
        int y = c.y-1+int(lane/(listsPerBin*3));
        int sx = x<0 ? -1 : int(x>=g.nx);
        int sy = y<0 ? -1 : int(y>=g.ny);
        int bin = (y-sy*g.ny)*g.nx+x-sx*g.nx;
        double shiftX = sx*g.width, shiftY = sy*g.height;
        auto visit = [&](int j) {
            double2 q = g.points[j];
            double dx = __dsub_rn(__dadd_rn(q.x,shiftX),p.x);
            double dy = __dsub_rn(__dadd_rn(q.y,shiftY),p.y);
            double d = __dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy));
            if (i==j || d>g.limit) return;
            if (nearest) {
                if (d<best) { best = d; answer = j; }
                else if (d==best) answer = GPUNeighbors::Tie;
            }
            if (!nearest || both) ++count;
        };
        int size = g.heads[bin], part = lane%listsPerBin;
#pragma unroll
        for (int k=0;k<rowsPerBin;++k) {
            int offset = k*listsPerBin+part;
            if (offset<size) visit(g.next[bin*g.stride+offset]);
        }
        // Growth raises occupancy even when the interaction radius
        // stays fixed. Keep contiguous slots for the new mean density.
        for (int k=listsPerBin*rowsPerBin+part;k<min(size,g.stride);k+=listsPerBin)
            visit(g.next[bin*g.stride+k]);
        if (size>g.stride) {
            const int *tails = g.heads+g.nx*g.ny;
            const int *rest = g.next+g.nx*g.ny*g.stride;
            for (int j=tails[bin*listsPerBin+part];j;j=rest[j-1]) visit(j-1);
        }
    }
    if (nearest) {
        double minimum = best;
        for (int j=16;j;j/=2) minimum = fmin(minimum,__shfl_down_sync(all,minimum,j));
        minimum = __shfl_sync(all,minimum,0);
        unsigned winners = __ballot_sync(all,answer!=GPUNeighbors::None && best==minimum);
        int winner = __shfl_sync(all,answer,max(0,__ffs(winners)-1));
        answer = !winners ? GPUNeighbors::None : (winners&(winners-1)) ? GPUNeighbors::Tie : winner;
    }
    if (!nearest || both) {
#if __CUDA_ARCH__ >= 800
        count = __reduce_add_sync(all,count);
#else
        for (int j=16;j;j/=2) count += __shfl_down_sync(all,count,j);
#endif
    }
    if (!lane) output[i] = {count,answer};
}
template<bool both=false>
void search(const SpatialGridInfo &info,double2 *xy,int n,bool nearest,
            GPUArray<int> &cells,GPUTransfer<GPUNeighbors,false> &answers) {
    // Ensure a strictly positive margin between the cell width and
    // the maximum distance even when extent/radius is a whole number.
    auto bins = [&](double extent) {
        return std::max(1,int(std::min(std::sqrt(double(std::min(n,1<<26))),0.999*extent/info.radius)));
    };
    int nx = bins(info.width), ny = bins(info.height);
    int heads = nx*ny*(1+listsPerBin);
    int stride = std::max(listsPerBin*rowsPerBin,2*(n/(nx*ny))+8);
    cells.reserve(heads+nx*ny*stride+n);
    answers.reserve(n);
    Grid g{nx,ny,stride,info.width,info.height,info.squared,xy,cells.data,cells.data+heads};
    check(cudaMemsetAsync(g.heads,0,heads*sizeof(int)));
    int females = nearest ? info.females : -1;
    stripePoints<<<blocks(n),threads>>>(g,n,females);
    int warps = (n+threads/32-1)/(threads/32);
    if (nearest) warpSearch<true,both><<<warps,threads>>>(g,n,females,answers.device);
    else warpSearch<false,both><<<warps,threads>>>(g,n,-1,answers.device);
}
