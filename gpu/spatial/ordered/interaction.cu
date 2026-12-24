// Bounded Gaussian interactions for the resident nonWF loop.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <map>
#include <limits>
#include "interaction.cuh"
#include "tree.cuh"
#include "visit.cuh"
#include "normal.cuh"

namespace ordered {
using spatial::Weighted;
using spatial::Point;
using spatial::Birth;
using Kernel = Weighted::Kernel;
struct Domain {
    spatial::Bounds box;
    const double *integral;
    int side;

    __device__ int coordinate(double x,double lo,double hi,double width,double radius) const {
        double dist=fmin(__dsub_rn(x,lo),__dsub_rn(hi,x));
        double f=__ddiv_rn(fmin(fmin(dist,__dsub_rn(width,dist)),radius),radius);
        return int(round(__dmul_rn(f,double(side-1))));
    }
    __device__ double area(double2 p,double radius) const {
        int x=coordinate(p.x,box.x0,box.x1,box.width,radius);
        int y=coordinate(p.y,box.y0,box.y1,box.height,radius);
        return integral[y*side+x];
    }
};
struct View {
    const double2 *xy;
    const int *tree;
    int start,count;
    Kernel kernel;
};
struct Index {
    Tree tree;
    GPUArray<int> native,bins,fathers;
    GPUTransfer<Point> points;
    GPUTransfer<unsigned char> eligible;
    GPUTransfer<double> draws;
    GPUArray<double> totals,integral,localTotals;
    GPUArray<double2> young,observation;
    GPUArray<int> overflow;
    GPUTransfer<double> log;
    Weighted model{};
    int males=0,first=0,displaced=0;
    cudaStream_t worker=nullptr;
    cudaEvent_t snapshot=nullptr;
    bool pending=false,prefetched=false;
    ~Index() {
        if (worker) cudaStreamDestroy(worker);
        if (snapshot) cudaEventDestroy(snapshot);
    }
    void awaitMates(double2 *xy) {
        if (!pending) return;
        check(cudaStreamSynchronize(worker));
        if (*tree.duplicate.host) mates=nativeOrder(xy+first,males,model.exerters,nullptr);
        pending=false;
    }
    const int *build(const double2 *xy,int n,InteractionType *type,const HaploIndex *order=nullptr) {
        const int *nodes=tree.build(xy,nullptr,n);
        if (!n) return nullptr;
        check(cudaStreamSynchronize(nullptr));
        if (!*tree.duplicate.host) return nodes;
        return nativeOrder(xy,n,type,order);
    }
    const int *nativeOrder(const double2 *xy,int n,InteractionType *type,const HaploIndex *order) {
        // Use the host's actual std::nth_element for equal split keys.
        // In sexual models SLiM inserts daughters before the adult males.
        std::vector<Point> raw(n);
        std::vector<int> ids(n);
        check(cudaMemcpy(raw.data(),xy,n*sizeof(double2),cudaMemcpyDeviceToHost));
        if (order) {
            std::vector<HaploIndex> map(n);
            std::vector<Point> sorted(n);
            check(cudaMemcpy(map.data(),order,n*sizeof(HaploIndex),cudaMemcpyDeviceToHost));
            for (int i=0;i<n;++i) sorted[i]=raw[map[i]];
            model.build(type,sorted.data(),n,ids.data());
            for (int &i:ids) i=map[i];
        } else model.build(type,raw.data(),n,ids.data());
        native.upload(ids.data(),n);
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_ORDER_TIES %d\n",n);
        return native.data;
    }
    const int *mates=nullptr;
};
static Index &indexer() { static Index data; return data; }

template<class Visitor> __device__ void visit(View v,int i,Visitor &visitor) {
    visit(v.xy,v.tree,v.start,v.count,v.kernel.squared,i,visitor);
}

__global__ void present(View v,int n,int receiving,unsigned char *eligible) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (i>=receiving) { eligible[i]=0; return; }
    bool any=false;
    auto test=[&](int,double) {return any=true;};
    visit(v,i,test);
    eligible[i]=any;
}

// Only the last partial SIMD group uses scalar expf. Buffer one group
// so high-density neighborhoods do not require an unbounded hit array.
struct Sum {
    double total=0.;
    int count=0;
    float sigma;
    float tail[8];
    __device__ bool operator()(int,double d) {
        tail[count++&7]=__double2float_rn(__dsqrt_rn(d));
        if (!(count&7)) {
#pragma unroll
            for (int i=0;i<8;++i) total+=double(strength(tail[i],sigma,true));
        }
        return false;
    }
    __device__ double finish() {
        for (int i=0;i<(count&7);++i) total+=double(strength(tail[i],sigma,false));
        return total;
    }
};
__global__ void pick(View v,Birth *births,int n,const double *uniform,int *fathers=nullptr) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int mother=births[i].first/2;
    Sum weights;
    weights.sigma=v.kernel.twiceVariance;
    visit(v,mother,weights);
    double target=__dmul_rn(uniform[i],weights.finish());
    int index=0,chosen=-1;
    double sum=0.;
    auto select=[&](int j,double d) {
        if (index==0) chosen=j;
        float distance=__double2float_rn(__dsqrt_rn(d));
        sum+=double(strength(distance,weights.sigma,index++<(weights.count&~7)));
        if (target<=sum) {chosen=j; return true;}
        return false;
    };
    visit(v,mother,select);
    if (fathers) fathers[i]=2*chosen;
    else births[i].second+=2*chosen;
}
__global__ void applyFathers(Birth *births,int n,const int *fathers) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) births[i].second+=fathers[i];
}

#include "parent_ages.cuh"
#include "integral.cuh"

__global__ void local(View v,Domain d,double *totals) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=v.count) return;
    Sum weights;
    weights.sigma=v.kernel.twiceVariance;
    visit(v,i,weights);
    totals[i]=__ddiv_rn(1.+weights.finish(),d.area(v.xy[i],v.kernel.radius));
}

static void flushPositions(Index &s,double2 *xy);
#include "bounds.cuh"

Point *adultPoints(double2 *xy,int n) {
    auto &buffer=indexer().points;
    buffer.reserve(n);
    static_assert(sizeof(double2)==sizeof(Point),"Unexpected point layout");
    check(cudaMemcpy(buffer.host,xy,sizeof(Point)*n,cudaMemcpyDeviceToHost));
    return buffer.host;
}
const unsigned char *available(const Weighted &model,double2 *xy,int n,int females,bool moved,bool predicted) {
    auto &s=indexer();
    if (!s.model.integral || model.integral!=s.model.integral ||
        model.competition.radius!=s.model.competition.radius ||
        model.competition.twiceVariance!=s.model.competition.twiceVariance)
        s.integral.upload(model.integral,model.side*model.side);
    s.model=model;
    if (moved) check(cudaMemcpyAsync(xy,s.points.host,sizeof(double2)*n,cudaMemcpyHostToDevice));
    s.first=females<0 ? 0 : females;
    s.males=model.maturation ? model.reproducing.males : n-s.first;
    int receivers=females<0 ? n : females;
    s.eligible.reserve(n);
    auto &history=parents();
    history.defer=model.deferParents && n<=(1<<20) && history.used<ParentHistory::limit;
    if (!history.defer && overlap(s,xy,n,receivers)) return s.eligible.host;
    if (history.defer) {
        if (!predicted && receivers) anyMale<<<groups(receivers),tile>>>(xy,receivers,model.reproducing.females,
            s.first,s.males,model.mating.squared,s.eligible.device);
    } else {
        s.mates=s.build(xy+s.first,s.males,model.exerters);
        View v{xy,s.mates,s.first,s.males,model.mating};
        if (receivers) present<<<groups(receivers),tile>>>(v,receivers,
            model.maturation ? model.reproducing.females : receivers,s.eligible.device);
    }
    check(cudaGetLastError());
    // The brood scheduler consumes these flags on the same stream.
    // A host copy is needed only when the schedule cannot be used.
    if (history.defer) return nullptr;
    return readEligible(receivers);
}
void forecastEligible(const double2 *xy,int n,int females,int receivers,int males,double squared) {
    auto &s=indexer();
    s.eligible.reserve(n);
    anyMale<<<groups(females),tile>>>(xy,females,receivers,females,males,squared,s.eligible.device);
    check(cudaGetLastError());
}
const unsigned char *readEligible(int n) {
    auto &s=indexer();
    s.eligible.receive(n);
    check(cudaStreamSynchronize(nullptr));
    return s.eligible.host;
}
double *targets(int n) {
    auto &s=indexer();
    s.draws.reserve(n);
    return s.draws.host;
}
double *deviceTargets(int n) {
    auto &s=indexer();
    s.draws.reserve(n);
    return s.draws.device;
}
const unsigned char *eligible() { return indexer().eligible.device; }
// A mother's index and uniform are immutable after brood expansion.
// Keep the result separate while the default stream updates positions.
// Ties require a replay on the same uniforms with the native tree.
void preselect(double2 *xy,Birth *births,int n) {
    auto &s=indexer();
    if (!s.pending || !n) return;
    s.fathers.reserve(n);
    check(cudaEventRecord(s.snapshot));
    check(cudaStreamWaitEvent(s.worker,s.snapshot));
    View v{xy,s.mates,s.first,s.males,s.model.mating};
    pick<<<groups(n),tile,0,s.worker>>>(v,births,n,s.draws.device,s.fathers.data);
    check(cudaGetLastError());
    s.prefetched=true;
}
// Complete any reads of the mother column before the upload of displaced
// children and before the adult array can grow.
void finishSelection(double2 *xy) { indexer().awaitMates(xy); }
bool choose(double2 *xy,const spatial::Member *members,Birth *births,int n,int tick,bool prepared) {
    auto &s=indexer();
    if (!prepared) check(cudaMemcpyAsync(s.draws.device,s.draws.host,n*sizeof(double),cudaMemcpyHostToDevice));
    s.awaitMates(xy);
    if (s.prefetched) {
        s.prefetched=false;
        if (!*s.tree.duplicate.host) {
            applyFathers<<<groups(n),tile>>>(births,n,s.fathers.data);
            check(cudaGetLastError());
            return false;
        }
    }
    if (parents().defer) {
        saveParents(xy,members,births,n,tick);
        return true;
    }
    View v{xy,s.mates,s.first,s.males,s.model.mating};
    pick<<<groups(n),tile>>>(v,births,n,s.draws.device);
    check(cudaGetLastError());
    return false;
}
void displaced(int n) { indexer().displaced=n; }
static void flushPositions(Index &s,double2 *xy) {
    s.awaitMates(xy);
    if (s.displaced) {
        // Age-zero founders disperse *after* mating. Keep evaluate()'s
        // snapshot intact until all targets have been resolved.
        check(cudaMemcpyAsync(xy,s.points.host,s.displaced*sizeof(Point),cudaMemcpyHostToDevice));
        s.displaced=0;
    }
}

#include "cohorts.cuh"

const double *density(double2 *xy,int n,const HaploIndex *order) {
    auto &s=indexer();
    flushPositions(s,xy);
    const auto &w=s.model;
    View v{xy,s.build(xy,n,w.neighbors,order),0,n,w.competition};
    Domain domain{w.bounds,s.integral.data,w.side};
    s.totals.reserve(n);
    local<<<groups(n),tile>>>(v,domain,s.totals.data);
    check(cudaGetLastError());
    return s.totals.data;
}
}
