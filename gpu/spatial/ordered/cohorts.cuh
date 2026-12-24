// In a nonWF cohort with no migration the two sex partitions remain
// ordered by birth time. Gather exactly the age-constrained exerting
// population, preserving the host order for equal split coordinates.
struct Young {
    int n,females;
    spatial::Partition older;
    const int *candidateFemales;
    const HaploIndex *order;
    __device__ int index(int j) const {
        int i=j+older.females;
        if (i>=(candidateFemales ? *candidateFemales : females)) i+=older.males;
        return order ? order[i] : i;
    }
};
__global__ void gatherYoung(Young subset,const double2 *xy,double2 *out) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<subset.n) out[j]=xy[subset.index(j)];
}
__global__ void scatterYoung(Young subset,const double *local,double *out) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<subset.n) out[subset.index(j)]=local[j];
}
static void constrained(double2 *xy,Young subset) {
    if (!subset.n) return;
    auto &s=indexer();
    const auto &w=s.model;
    int n=subset.n;
    s.young.reserve(n);
    gatherYoung<<<groups(n),tile>>>(subset,xy,s.young.data);
    auto *data=s.young.data;
    View v{data,s.build(data,n,w.neighbors),0,n,w.competition};
    Domain domain{w.bounds,s.integral.data,w.side};
    s.localTotals.reserve(n);
    local<<<groups(n),tile>>>(v,domain,s.localTotals.data);
    check(cudaGetLastError());
}
const double *juvenileDensity(double2 *xy,int n,const HaploIndex *order,const int *females) {
    auto &s=indexer();
    flushPositions(s,xy);
    auto older=s.model.reproducing;
    Young subset{n-older.size(),0,older,females,order};
    s.totals.reserve(n);
    constrained(xy,subset);
    if (subset.n) scatterYoung<<<groups(subset.n),tile>>>(subset,s.localTotals.data,s.totals.data);
    return s.totals.data;
}
// The interaction includes age == maturity, the mean does not. Only
// transfer partial sums of the two endpoints. Dictionary reads and
// ambiguous formatting still follow the original ordered reduction.
constexpr int span=128;
__global__ void collect(Young receivers,const double *lo,const double *hi,
                        const int *overflow,double *result) {
    int lane=threadIdx.x%32, warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int start=warp*span;
    if (start>=receivers.n) return;
    double a=0.,b=0.;
#pragma unroll
    for (int j=lane;j<span;j+=32) {
        if (start+j<receivers.n) {
            int i=receivers.index(start+j);
            a+=lo[i];
            b+=hi[i];
        }
    }
#pragma unroll
    for (int delta=16;delta;delta>>=1) {
        a+=__shfl_down_sync(0xffffffffu,a,delta);
        b+=__shfl_down_sync(0xffffffffu,b,delta);
    }
    if (!lane) {
        result[2*warp]=*overflow ? -1. : a;
        result[2*warp+1]=b;
    }
}
const double *logDensity(double2 *xy,int n,int females,spatial::Ages ages,spatial::DensityRead read) {
    auto &s=indexer();
    if (read==spatial::DensityRead::Previous) xy=s.observation.data;
    if (read==spatial::DensityRead::Bounds) {
        Young receivers{n-ages.mature.size(),females,ages.mature,nullptr,nullptr};
        int count=receivers.n;
        if (!count) return nullptr;
        double *high=nullptr;
        s.overflow.reserve(1);
        check(cudaMemsetAsync(s.overflow.data,0,sizeof(int)));
        auto *low=intervals(xy,n,s.overflow.data,high,females,ages.older);
        if (!low) return nullptr;
        int partials=(count+span-1)/span;
        s.log.reserve(2*partials);
        collect<<<groups(partials*32),tile>>>(receivers,low,high,s.overflow.data,s.log.device);
        check(cudaGetLastError());
        s.log.receive(2*partials);
        check(cudaStreamSynchronize(nullptr));
        if (s.log.host[0]<0.) return nullptr;
        double lo=0.,hi=0.;
        for (int j=0;j<(count+span-1)/span;++j) {
            lo+=s.log.host[2*j];
            hi+=s.log.host[2*j+1];
        }
        // All densities are positive normal numbers. Either reduction
        // incurs at most n rounding errors along any path, plus division.
        // With n <= 2^20, 4*n*epsilon covers both orders and rounding
        // when widening the two endpoints. Never expose these as exact.
        double margin=4.*count*std::numeric_limits<double>::epsilon();
        s.log.host[0]=(lo/count)*(1.-margin);
        s.log.host[1]=(hi/count)*(1.+margin);
        // Only a request for the current row can replace a previous
        // snapshot. A subsequent read waits in this same stream.
        s.observation.reserve(n);
        check(cudaMemcpyAsync(s.observation.data,xy,n*sizeof(double2),cudaMemcpyDeviceToDevice));
        return s.log.host;
    }
    Young subset{n-ages.older.size(),females,ages.older,nullptr,nullptr};
    constrained(xy,subset);
    int f=females-ages.mature.females,m=n-females-ages.mature.males;
    s.log.reserve(f+m);
    if (f) check(cudaMemcpy(s.log.host,s.localTotals.data+(ages.mature.females-ages.older.females),
                            f*sizeof(double),cudaMemcpyDeviceToHost));
    if (m) check(cudaMemcpy(s.log.host+f,s.localTotals.data+subset.n-m,m*sizeof(double),cudaMemcpyDeviceToHost));
    return s.log.host;
}
