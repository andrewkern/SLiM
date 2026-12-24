// localPopulationDensity() sums binary32 strengths in binary64. The
// last (count % 8) depend on the order in the k-d tree, because Eidos
// uses a different normal kernel for the scalar tail. Enclose *both*
// values for each pair. For exponents bounded by 6 the smaller weight
// exceeds 2^-9, so every addend is an integer multiple of 2^-32.
// At most 2^20 addends in [0,1] sum exactly, regardless of bin order.
//
// A survival decision must agree at both ends of the interval. If any
// one does not, replay the complete survival stage with exact strengths
// and the same PCG checkpoint. A subsequent read of the fitness cache
// likewise resolves the exact values against the pre-survival snapshot.
struct Bins {
    int nx,ny,capacity;
    double sx,sy;
    int *counts,*ids;
    double x0,y0;
    int firstMale;
    spatial::Partition excluded;
    bool allocate(Index &s,int n,double radius) {
        // Leave room for rounding at endpoints. Storage is bounded by
        // the number of candidates independently of the area.
        const auto &box=s.model.bounds;
        auto dim=[&](double extent) {
            return std::max(1,int(std::min(std::sqrt(double(n)),.999*extent/radius)));
        };
        nx=dim(box.width);
        ny=dim(box.height);
        int cells=nx*ny;
        sx=nx/box.width;
        sy=ny/box.height;
        x0=box.x0;
        y0=box.y0;
        if (!std::isnormal(sx) || !std::isnormal(sy) || n/cells>128) return false;
        capacity=32+4*(n/cells);
        s.bins.reserve(cells*(capacity+1));
        counts=s.bins.data;
        ids=counts+cells;
        check(cudaMemsetAsync(counts,0,cells*sizeof(int)));
        return true;
    }
    // Both adult partitions are sorted from oldest to youngest. Newborns
    // still follow all adults here, before SLiM's logical sex permutation.
    __device__ int index(int k) const {
        int j=k+excluded.females;
        return j+(j>=firstMale ? excluded.males : 0);
    }
    __device__ int2 cell(double2 p) const {
        return {min(nx-1,max(0,int((p.x-x0)*sx))),min(ny-1,max(0,int((p.y-y0)*sy)))};
    }
};
__global__ void fill(int n,const double2 *xy,Bins b,int *ambiguous) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    i=b.index(i);
    auto cell=b.cell(xy[i]);
    int index=cell.x+b.nx*cell.y;
    int at=atomicAdd(b.counts+index,1);
    if (at<b.capacity) b.ids[index*b.capacity+at]=i;
    else if (ambiguous) atomicExch(ambiguous,1);
}
// Only the presence of a mate controls the RNG schedule. Search these
// cells while the exact tree is being built on a separate stream. If a
// cell overflowed and no witness was found, inspect all candidates.
__global__ void presence(int n,const double2 *xy,int first,int males,Bins b,double squared,
                         unsigned char *eligible) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double2 p=xy[i];
    auto hit=[&](int j) {
        double dx=__dsub_rn(xy[j].x,p.x),dy=__dsub_rn(xy[j].y,p.y);
        return i!=j && __dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy))<=squared;
    };
    auto c=b.cell(p);
    bool overflow=false;
    for (int k=0;k<9;++k) {
        int j=(k+4)%9; // center cell first
        int x=c.x+j%3-1,y=c.y+j/3-1;
        if (unsigned(x)>=unsigned(b.nx) || unsigned(y)>=unsigned(b.ny)) continue;
        int at=x+b.nx*y;
        int count=b.counts[at];
        if (count>b.capacity) overflow=true;
        for (int z=0;z<min(count,b.capacity);++z)
            if (hit(first+b.ids[at*b.capacity+z])) { eligible[i]=1; return; }
    }
    if (overflow) for (int j=first;j<first+males;++j)
        if (hit(j)) { eligible[i]=1; return; }
    eligible[i]=0;
}
static bool overlap(Index &s,double2 *xy,int n,int receivers) {
    auto &w=s.model;
    if (w.maturation || !s.males || !receivers || n>(1<<20)) return false;
    Bins b{};
    if (!b.allocate(s,n,w.mating.radius)) return false;
    fill<<<groups(s.males),tile>>>(s.males,xy+s.first,b,nullptr);
    presence<<<groups(receivers),tile>>>(receivers,xy,s.first,s.males,b,w.mating.squared,s.eligible.device);
    check(cudaGetLastError());
    s.eligible.receive(receivers);
    if (!s.worker) {
        check(cudaStreamCreateWithFlags(&s.worker,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&s.snapshot,cudaEventDisableTiming));
    }
    check(cudaEventRecord(s.snapshot));
    check(cudaStreamWaitEvent(s.worker,s.snapshot));
    s.mates=s.tree.build(xy+s.first,nullptr,s.males,s.worker);
    s.pending=true;
    check(cudaEventSynchronize(s.snapshot));
    return true;
}
template<int lanes> __global__ void enclose(int n,const double2 *xy,Bins b,Kernel kernel,Domain d,
                        double *low,double *high) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/lanes;
    int lane=threadIdx.x%lanes;
    if (i>=n) return;
    i=b.index(i);
    double2 p=xy[i];
    auto cell=b.cell(p);
    double a=0.,z=0.;
    for (int y=max(0,cell.y-1);y<=min(b.ny-1,cell.y+1);++y) {
        for (int x=max(0,cell.x-1);x<=min(b.nx-1,cell.x+1);++x) {
            int bin=x+b.nx*y;
            int count=min(b.capacity,b.counts[bin]);
            for (int k=lane;k<count;k+=lanes) {
                int j=b.ids[bin*b.capacity+k];
                double2 q=xy[j];
                double dx=__dsub_rn(q.x,p.x),dy=__dsub_rn(q.y,p.y);
                double dist=__dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy));
                if (i!=j && dist<=kernel.squared) {
                    float r=__double2float_rn(__dsqrt_rn(dist));
                    float v=strength(r,kernel.twiceVariance,true);
                    float w=strength(r,kernel.twiceVariance,false);
                    a+=double(fminf(v,w));
                    z+=double(fmaxf(v,w));
                }
            }
        }
    }
    // Binary64 represents every partial sum exactly in this range.
#pragma unroll
    for (int offset=lanes/2;offset;offset/=2) {
        a+=__shfl_down_sync(0xffffffffu,a,offset,lanes);
        z+=__shfl_down_sync(0xffffffffu,z,offset,lanes);
    }
    if (lane) return;
    double area=d.area(p,kernel.radius);
    low[i]=__ddiv_rn(1.+a,area);
    high[i]=__ddiv_rn(1.+z,area);
}

static const double *intervals(double2 *xy,int n,int *ambiguous,double *&high,
                               int firstMale,spatial::Partition excluded) {
    static const bool disabled=std::getenv("SLIM_GPU_ORDERED_DENSITY")!=nullptr;
    auto &s=indexer();
    auto &w=s.model;
    if (disabled || n>(1<<20) || w.competition.squared/double(w.competition.twiceVariance)>6.)
        return nullptr;
    int count=n-excluded.size();
    Bins b{};
    if (count<=0 || !b.allocate(s,n,w.competition.radius)) return nullptr;
    b.firstMale=firstMale;
    b.excluded=excluded;
    s.totals.reserve(2*n);
    high=s.totals.data+n;
    Domain d{w.bounds,s.integral.data,w.side};
    fill<<<groups(count),tile>>>(count,xy,b,ambiguous);
    auto run=[&](auto width) {
        constexpr int k=decltype(width)::value;
        enclose<k><<<groups(count*k),tile>>>(count,xy,b,w.competition,d,s.totals.data,high);
    };
    if (w.maturation || count<=32768) run(std::integral_constant<int,8>{});
    else run(std::integral_constant<int,4>{});
    check(cudaGetLastError());
    return s.totals.data;
}
const double *bounds(double2 *xy,int n,int *ambiguous,double *&high) {
    auto &s=indexer();
    flushPositions(s,xy);
    return intervals(xy,n,ambiguous,high,s.first,
        s.model.maturation ? s.model.reproducing : spatial::Partition{});
}
