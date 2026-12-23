// Recombination-only PCG64 stream. A possible count slot has a local,
// deterministic successor. Compose seven such successors, then nine
// groups of seven, so the host can skip a whole strand word at a time.
// A rejection, a CDF boundary or an unusually large count is replayed
// on the original sampler. Speculative slots never advance SLiM's RNG.
namespace wf_crossovers {
using wf_events::multiply;
using wf_events::next;
struct Storage {
    GPUArray<WFJumps> powers;
    GPUArray<uint8_t> step, groups;
    GPUArray<uint16_t> strides;
    TreeArray<WFCrossoverSpan> spans;
    TreeArray<ParentSeed> seeds;
    TreeArray<WFEdge> extra;
    TreeArray<int> total;
    uint16_t *host[2]{};
    cudaStream_t stream = nullptr;
    ParentSeed pending{};
    WFCrossoverModel spec{};
    int slot = 0, count = 0, capacity = 0;
    ~Storage() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        for (auto buffer:host) cudaFreeHost(buffer);
    }
};
Storage &storage() { static Storage s; return s; }

__device__ int multiplicity(ParentSeed &seed,const WFCrossoverModel &m) {
    if ((next(seed)>>11)<=m.limit) return 0;
    double u = (double(next(seed)>>12)+0.5)*(1./4503599627370496.);
    double v = __dadd_rn(__dmul_rn(u,1.-m.cdf[0]),m.cdf[0]);
    for (int k=1;k<=WFCrossoverModel::maxCuts;++k) {
        if (v<=m.cdf[k]) return v<m.cdf[k] ? k : -1;
    }
    return -1;
}

__global__ void classify(ParentSeed initial,const WFJumps *powers,WFCrossoverModel m,uint8_t *steps) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    auto seed = multiply(initial,multiply(powers->base[i/4096],powers->local[i%4096]));
    int n = multiplicity(seed,m);
    for (int k=0;k<n;++k) {
        next(seed);
        if (next(seed)>=m.scale*m.length) n = -1;
    }
    steps[i] = n ? 2*n+2 : 1;
}
__global__ void compose7(const uint8_t *step,int size,uint8_t *groups) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int j=i;
    if (i+7*34<size) {
#pragma unroll
        for (int k=0;k<7;++k) {
            int s=step[j];
            if (!s) { j=i; break; }
            j+=s;
        }
    }
    groups[i]=uint8_t(j-i);
}
__global__ void compose63(const uint8_t *step,const uint8_t *groups,int size,uint16_t *out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int j=i;
    if (i+63*34<size) {
#pragma unroll
        for (int k=0;k<9;++k) {
            int s=groups[j];
            if (!s) { j=i; break; }
            j+=s;
        }
    }
    // Every valid single step is either 1 or an even number <=34.
    // Reserve zero for replay and eleven bits for a whole word.
    int delta=j-i;
    int single=step[i];
    out[i]=(single==1 ? 1 : single/2) | (delta<2048 ? delta<<5 : 0);
}

// The schedule has already ruled out rejected positions. Reconstruct
// only the accepted spans and put single cuts straight into the window.
__device__ int position(ParentSeed &state,const WFCrossoverModel &m) {
    next(state);
    auto v=next(state);
    // floor(v / floor(UINT64_MAX / L)) differs from the multiply-high
    // estimate by at most one for L < 2^31.
    uint64_t q=__umul64hi(v,uint64_t(m.length));
    return int(q+(v-q*m.scale>=m.scale))+1;
}
__global__ void distribute(const WFCrossoverSpan *spans,int count,WFCrossoverModel m,
                           const WFJumps *powers,ParentSeed *seeds,WindowDevice d) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    auto span=spans[i];
    auto state=span.seed;
    for (int k=0;k<span.count;++k) {
        int j=span.first+k, n=multiplicity(state,m);
        d.target[j]=n;
        if (n>1) {
            seeds[j]=state;
            state=multiply(state,powers->local[2*n]);
        } else d.cut[j]=n ? position(state,m) : -1;
    }
}
// Duplicate breakpoints consume all their draws but add only one cut.
// A prefix sum over multi-cut rows gives deterministic child order for
// both the GPU recorder and a later host flush.
__device__ int distinct(ParentSeed state,int n,const WFCrossoverModel &m,int *points) {
    int size=0;
    for (int k=0;k<n;++k) {
        int pos=position(state,m);
        int at=0;
        while (at<size && points[at]<pos) ++at;
        if (at<size && points[at]==pos) continue;
        for (int p=size;p>at;--p) points[p]=points[p-1];
        points[at]=pos;
        ++size;
    }
    return size;
}
__global__ void lengths(WindowDevice d,const ParentSeed *seeds,WFCrossoverModel m,int size,int *total) {
    int j=blockIdx.x*blockDim.x+threadIdx.x, n=0;
    if (j<size) {
        n=d.target[j];
        if (n>1) {
            int points[WFCrossoverModel::maxCuts];
            n=distinct(seeds[j],n,m,points);
            d.cut[j]=n>1 ? -2 : points[0];
        }
        d.index[j]=n>1 ? n+1 : 0;
    }
    using Sum=cub::BlockReduce<int,256>;
    __shared__ typename Sum::TempStorage scratch;
    int count=Sum(scratch).Sum(n);
    if (!threadIdx.x) atomicAdd(total,count);
}
__global__ void emit(WindowDevice d,const ParentSeed *seeds,WFCrossoverModel m,int size,WFEdge *out) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=size || d.cut[j]!=-2) return;
    int points[WFCrossoverModel::maxCuts];
    int n=distinct(seeds[j],d.target[j],m,points);
    int offset=d.index[j]-n-1;
    for (int k=0;k<=n;++k)
        out[offset+k]={k ? points[k-1] : 0,k<n ? points[k] : m.length+1,k&1,j};
}
}

const uint16_t *wfCrossoverSteps(int draws,ParentSeed seed,ParentSeed next,const WFCrossoverModel &model,
                                 const WFJumps &jumps) {
    auto &s=wf_crossovers::storage();
    if (!s.stream) {
        s.powers.upload(&jumps,1);
        check(cudaStreamCreateWithFlags(&s.stream,cudaStreamNonBlocking));
    }
    if (draws>s.capacity) {
        check(cudaStreamSynchronize(s.stream));
        for (auto &p:s.host) {
            cudaFreeHost(p);
            check(cudaMallocHost(&p,draws*sizeof(*p)));
        }
        s.capacity=draws;
        s.step.reserve(draws);
        s.groups.reserve(draws);
        s.strides.reserve(draws);
    }
    auto submit=[&](ParentSeed start) {
        wf_crossovers::classify<<<draws/256,256,0,s.stream>>>(start,s.powers.data,model,s.step.data);
        wf_crossovers::compose7<<<draws/256,256,0,s.stream>>>(s.step.data,draws,s.groups.data);
        wf_crossovers::compose63<<<draws/256,256,0,s.stream>>>(s.step.data,s.groups.data,draws,s.strides.data);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(s.host[s.slot],s.strides.data,draws*sizeof(uint16_t),cudaMemcpyDeviceToHost,s.stream));
    };
    // A new population, map, script or long rejection may invalidate
    // the pending page. Refill from the exact PCG state in that case.
    if (draws!=s.count || s.pending.low!=seed.low || s.pending.high!=seed.high ||
        s.spec.limit!=model.limit || s.spec.length!=model.length ||
        std::memcmp(s.spec.cdf,model.cdf,sizeof(model.cdf))) submit(seed);
    check(cudaStreamSynchronize(s.stream));
    auto *result=s.host[s.slot];
    s.slot^=1;
    s.count=draws;
    s.spec=model;
    s.pending=next;
    submit(s.pending);
    return result;
}

int wfCrossoverCuts(const WFCrossoverModel &model,const WFCrossoverSpan *spans,int count,
                    int children,int &extra,const WindowCut *expected,int checks,bool audit) {
    auto &s=wf_crossovers::storage();
    auto &w=windowStorage();
    s.spans.upload(spans,count);
    s.seeds.reserve(children);
    s.total.reserve(1);
    check(cudaMemsetAsync(s.total.data,0,sizeof(int)));
    wf_crossovers::distribute<<<(count+127)/128,128>>>(s.spans.data,count,model,s.powers.data,s.seeds.data,w.d);
    wf_crossovers::lengths<<<(children+255)/256,256>>>(w.d,s.seeds.data,model,children,s.total.data);
    size_t bytes=w.bytes;
    check(cub::DeviceScan::InclusiveSum(w.scratch,bytes,w.d.index,w.d.index,children));
    check(cudaMemcpy(&extra,w.d.index+children-1,sizeof(int),cudaMemcpyDeviceToHost));
    int total=0;
    check(cudaMemcpy(&total,s.total.data,sizeof(int),cudaMemcpyDeviceToHost));
    if (extra) {
        s.extra.reserve(extra);
        wf_crossovers::emit<<<(children+255)/256,256>>>(w.d,s.seeds.data,model,children,s.extra.data);
        check(cudaGetLastError());
    }
    if (audit) {
        std::vector<int> actual(children);
        check(cudaMemcpy(actual.data(),w.d.cut,children*sizeof(int),cudaMemcpyDeviceToHost));
        int k=0;
        for (int j=0;j<children;++j) {
            int pos=k<checks && expected[k].child==j ? expected[k++].position : -1;
            if (actual[j]!=pos) return -1;
        }
        if (k!=checks) return -1;
    }
    return total;
}
void wfReadExtraEdges(WFEdge *out,int n) {
    check(cudaMemcpy(out,wf_crossovers::storage().extra.data,n*sizeof(WFEdge),cudaMemcpyDeviceToHost));
}
