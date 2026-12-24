// Gaussian displacement in Eidos PCG64 order. Each GSL ziggurat trial
// occupies 1, 2, or 3 raw words. Evaluate tentative trials in parallel,
// then mark valid starts and compact the accepted values. The only libm
// results that affect coordinates directly are tail logarithms.
namespace motion {
struct Trial { double x; int words; };
struct Workspace {
    GPUArray<Trial> trials;
    GPUArray<Ranks> ranks;
    GPUTransfer<Displacement> values;
    GPUTransfer<Proposal> nearby;
};
static Workspace &workspace() {static Workspace w; return w;}

__global__ void trials(WFTimeline timeline,int n,Trial *out,Totals *status,
                       Correction *patches,int capacity) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=n) return;
    auto rng=wf_loop::advance(timeline,k);
    unsigned v=wf_events::next(rng);
    unsigned i=v&127,j=v>>8;
    int sign=(v&128) ? 1 : -1;
    double x=__dmul_rn(double(j),wtab[i]);
    int words=1;
    if (j>=ktab[i]) {
        double u=broods::uniform(wf_events::next(rng));
        double y=i==127 ? broods::uniform(wf_events::next(rng)) :
            __dadd_rn(ytab[i+1],__dmul_rn(__dsub_rn(ytab[i],ytab[i+1]),u));
        // The host evaluates every logarithmic tail trial and any
        // comparison close enough for an exp() rounding difference.
        double gap=exp(-0.5*x*x)-y;
        if (i==127 || fabs(gap)<1.e-10) {
            int at=atomicAdd(&status->corrections,1);
            if (at<capacity) patches[at]={i==127 ? k : ~k,sign,i==127 ? 1.-u : x,y};
        }
        words=gap>0. ? 2 : -2;
    }
    out[k]={sign*x,words};
}
__global__ void correct(Trial *out,const Correction *patches,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) {
        auto p=patches[i];
        out[p.index]={p.u,p.sign};
    }
}
// If neither of the preceding two trials could span the current
// position, it is a known start. Walk back to the nearest such start.
__global__ void accepted(int n,const Trial *trials,Ranks *ranks) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool keep=false;
    if (i<n) {
        int j=i;
        while ((j && trials[j-1].words!=1) || (j>1 && abs(trials[j-2].words)==3)) --j;
        while (j<i) j+=abs(trials[j].words);
        keep=j==i && trials[i].words>0;
    }
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if (!(i&31) && i<n) ranks[i/32].flags=mask;
}
__global__ void place(int n,int needed,double sigma,const Trial *trials,const Ranks *ranks,
                      Displacement *values,double2 *xy,Bounds box,Totals *status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || status->count<needed) return;
    auto r=ranks[i/32];
    if (!(r.flags&(1u<<(i&31)))) return;
    int k=rank(r,i);
    if (k>=needed) return;
    double x=__dmul_rn(sigma,trials[i].x);
    int last=i+trials[i].words;
    if (values) values[k]={x,last};
    else {
        double &axis=(k&1) ? xy[k/2].y : xy[k/2].x;
        x=__dadd_rn(axis,x);
        axis=(k&1) ? Bounds::reflect(x,box.y0,box.y1) : Bounds::reflect(x,box.x0,box.x1);
    }
    if (k+1==needed) status->end=last;
}

static void enqueue(ParentSeed seed,int n) {
    auto &w=workspace();
    int capacity=n/256+32;
    w.trials.reserve(n);
    auto &reply=broods::workspace().response.device;
    auto *status=&reply.header->motion;
    WFTimeline timeline{seed,0,0,storage().powers.data};
    trials<<<blocks(n),threads>>>(timeline,n,w.trials.data,status,reply.patches,capacity);
}
static bool prepare(ParentSeed seed,int n,bool queued=false) {
    auto &w=workspace();
    auto &response=broods::workspace().response;
    if (!queued) {
        response.reserve(0,n);
        enqueue(seed,n);
        response.receive();
        check(cudaStreamSynchronize(nullptr));
    }
    auto *host=&response.host.header->motion;
    if (host->corrections>n/256+32) return false;
    if (host->corrections) {
        for (int i=0;i<host->corrections;++i) {
            auto &p=response.host.patches[i];
            bool tail=p.index>=0;
            double x=tail ? wf_gaussian::tailStart-std::log(p.u)/wf_gaussian::tailStart : p.u;
            double y=tail ? std::exp(-wf_gaussian::tailStart*(x-0.5*wf_gaussian::tailStart))*p.v : p.v;
            bool keep=y<std::exp(-0.5*x*x);
            p.u=p.sign<0 ? -x : x;
            p.sign=(keep ? 1 : -1)*(tail ? 3 : 2);
            if (!tail) p.index=~p.index;
        }
        check(cudaMemcpyAsync(response.device.patches,response.host.patches,host->corrections*sizeof(Correction),
                              cudaMemcpyHostToDevice));
        correct<<<blocks(host->corrections),threads>>>(w.trials.data,response.device.patches,host->corrections);
    }
    return true;
}
// Rejection by a map consumes a uniform *only* after an in-bounds
// proposal. Precompute the next normal pair from every possible word,
// including positions that could be used as that uniform instead.
__device__ __forceinline__ Proposal proposal(WFTimeline timeline,int n,const Trial *raw,double sigma,double maximum,int i) {
    int pos=i;
    double x[2];
#pragma unroll
    for (int k=0;k<2;++k) {
        while (pos<n && raw[pos].words<0) pos-=raw[pos].words;
        if (pos>=n) return {};
        x[k]=raw[pos].x;
        pos+=raw[pos].words;
    }
    auto state=wf_loop::advance(timeline,pos);
    double u=broods::uniform(wf_events::next(state));
    double dx=__dmul_rn(sigma,x[0]),dy=__dmul_rn(sigma,x[1]);
    bool far=__dsqrt_rn(__dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy)))>3.*sigma;
    return {x[0],x[1],far ? -pos : pos,__dmul_rn(maximum,u)};
}
__global__ void proposals(WFTimeline timeline,int n,const Trial *raw,double sigma,
                          double maximum,Proposal *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=proposal(timeline,n,raw,sigma,maximum,i);
}
}
const Proposal *nearbyProposals(ParentSeed seed,int n,double sigma,double maximum) {
    auto &w=motion::workspace();
    if (!motion::prepare(seed,n)) return nullptr;
    w.nearby.reserve(n);
    WFTimeline timeline{seed,0,0,storage().powers.data};
    motion::proposals<<<blocks(n),threads>>>(timeline,n,w.trials.data,sigma,maximum,w.nearby.device);
    check(cudaGetLastError());
    w.nearby.receive(n);
    check(cudaStreamSynchronize(nullptr));
    return w.nearby.host;
}
// Return zero before changing either positions or RNG on capacity
// failure. For reprising boundaries callers may consume a short prefix
// and continue with the next GSL draw on the host.
int deviations(ParentSeed seed,int needed,double sigma,Bounds box,
               const Displacement **values) {
    auto &s=storage();
    auto &w=motion::workspace();
    int n=needed+needed/12+128;
    int words=(n+31)/32;
    w.ranks.reserve(words);
    if (values) {
        *values=nullptr;
        w.values.reserve(needed);
    }
    if (!motion::prepare(seed,n)) return 0;
    auto &response=broods::workspace().response;
    auto *status=&response.device.header->motion;
    auto *host=&response.host.header->motion;
    motion::accepted<<<blocks(n),threads>>>(n,w.trials.data,w.ranks.data);
    prefix<<<1,512>>>(w.ranks.data,words,&status->count);
    motion::place<<<blocks(n),threads>>>(n,needed,sigma,w.trials.data,w.ranks.data,
        values ? w.values.device : nullptr,s.bank[s.current].xy.data,box,status);
    check(cudaGetLastError());
    response.receiveHeader();
    if (values) w.values.receive(needed);
    check(cudaStreamSynchronize(nullptr));
    if (host->end && values) *values=w.values.host;
    return host->end;
}
