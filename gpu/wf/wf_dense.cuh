// A dense map has too many potential edits to encode sparsely. Compute
// the joint counts and both candidate position lookups at every offset
// in the PCG64 stream. Only the host advances the actual SLiM generator.
namespace wf_events {
__device__ uint8_t positiveCount(ParentSeed &seed,const WFDenseMap &map,int which) {
    double u=(double(next(seed)>>12)+0.5)*(1./4503599627370496.);
    double zero=map.model.zero[which];
    double v=__dadd_rn(__dmul_rn(u,1.-zero),zero);
    for (int i=0;i<WFDenseMap::maxCount;++i) {
        double threshold=map.cdf[which][i];
        if (v<threshold-1.e-15) return i+1;
        if (v<=threshold+1.e-15) break;
    }
    return 255;  // boundary or large draw, replay with stock
}

// GSL's Marsaglia-Tsang quick acceptance. Only use the inner
// rectangle of the bundled ziggurat. Replay every other case with
// the original GSL sampler, including tests involving log or exp.
__device__ void gammaCandidate(WFDenseDraw &draw,ParentSeed seed,const WFDenseMap::Gamma &g) {
    if (!g.d) return;
    if (g.power && !(next(seed)>>11)) return;
    unsigned word=unsigned(next(seed));
    unsigned region=word&127, j=word>>8;
    if (j>=wf_gaussian::ktab[region]) return;
    double x=__dmul_rn(double(j),wf_gaussian::wtab[region]);
    if (!(word&128)) x=-x;
    double v=__dadd_rn(1.,__dmul_rn(g.c,x));
    if (v<=0.) return;
    double u=double(next(seed)>>11)*(1./9007199254740992.);
    double p=0.0331;
    for (int k=0;k<4;++k) p=__dmul_rn(p,x);
    if (!u || u>=__dadd_rn(1.,-p)) return;
    draw.consumed=g.power ? 3 : 2;
    double cube=__dmul_rn(__dmul_rn(v,v),v);
    draw.factor=__dmul_rn(g.scale,cube);
}

__global__ void densePage(ParentSeed first,const WFJumps *powers,WFDenseMap map,WFDenseDraw *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto state=multiply(first,multiply(powers->local[i%4096],powers->base[i/4096]));
    auto &m=map.model;
    uint64_t value=next(state), u=value>>11;
    auto afterType=state;
    WFDenseDraw r{};
    if (u>m.breakpoint) r.mutations=positiveCount(state,map,1);
    if ((u>m.limit && u<=m.breakpoint) || u>m.mutation) r.breaks=positiveCount(state,map,0);
    for (int k=0;k<2;++k) {
        uint64_t pos=value/m.scale[k];
        r.position[k]=pos<m.length[k] ? int(pos)+m.start[k] : -1;
    }
    double uniform=double(u)*(1./9007199254740992.);
    int column=int(uniform*m.types);
    r.type=uniform<m.threshold[column] ? column : m.alias[column];
    gammaCandidate(r,afterType,map.gamma[r.type]);
    out[i]=r;
}

struct DensePages {
    GPUArray<WFJumps> powers;
    WFDenseDraw *host[2]{}, *device=nullptr;
    cudaStream_t stream=nullptr;
    ParentSeed pending{};
    WFDenseMap spec{};
    int slot=0;
    explicit DensePages(const WFJumps &jumps) {
        powers.upload(&jumps,1);
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        size_t bytes=WFDenseMap::width*sizeof(WFDenseDraw);
        check(cudaMalloc(&device,bytes));
        for (auto &buf:host) check(cudaMallocHost(&buf,bytes));
    }
    void submit(ParentSeed first,const WFDenseMap &map) {
        densePage<<<WFDenseMap::width/256,256,0,stream>>>(first,powers.data,map,device);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host[slot],device,WFDenseMap::width*sizeof(WFDenseDraw),cudaMemcpyDeviceToHost,stream));
    }
    ~DensePages() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        cudaFree(device);
        for (auto buf:host) cudaFreeHost(buf);
    }
};
}

const WFDenseDraw *wfDensePage(ParentSeed first,ParentSeed next,const WFDenseMap &map,const WFJumps &jumps) {
    static wf_events::DensePages pages(jumps);
    if (first.low!=pages.pending.low || first.high!=pages.pending.high ||
        std::memcmp(&map,&pages.spec,sizeof(map))) pages.submit(first,map);
    check(cudaStreamSynchronize(pages.stream));
    const auto *out=pages.host[pages.slot];
    pages.slot^=1;
    pages.pending=next;
    pages.spec=map;
    pages.submit(next,map);
    return out;
}
