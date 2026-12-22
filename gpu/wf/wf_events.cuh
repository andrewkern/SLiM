// A lookahead covers about 64 generations. Test all possible alignments
// of the two count draws. For the first two candidate pairs in each word,
// also resolve the first nonempty gamete if it has one simple event.
namespace wf_events {
__device__ ParentSeed multiply(ParentSeed a,ParentSeed b) {
    return {a.low*b.low,__umul64hi(a.low,b.low)+a.high*b.low+a.low*b.high};
}
__device__ uint64_t next(ParentSeed &state) {
    state = multiply(state,{4865540595714422341ULL,2549297995355413924ULL});
    uint64_t x = state.high^state.low;
    unsigned rot = state.high>>58;
    return (x>>rot)|(x<<((64-rot)&63));
}

// Match Eidos_FastRandomPoisson_NONZERO's first iteration, then GSL's
// single-interval lookup and Eidos_rng_interval_uint64. A rejection or a
// higher multiplicity takes the unchanged SLiM path on the original RNG.
__device__ uint32_t position(const WFSingle &model,ParentSeed state,uint64_t draw,int side,
                             uint16_t *choice=nullptr) {
    if (draw>model.mutation) return 0;
    int type = draw>model.breakpoint;
    if (!model.length[type]) return 0;
    double u = (double(next(state)>>12)+0.5)*(1./4503599627370496.);
    double zero = model.zero[type];
    double p = __dadd_rn(__dmul_rn(u,1.-zero),zero);
    if (p>=model.one[type]) return 0; // include boundary ties in stock replay
    next(state);
    uint64_t offset = next(state)/model.scale[type];
    if (offset>=model.length[type]) return 0;
    if (type && choice && model.types) {
        // The alias thresholds come from the same bundled GSL table as
        // GenomicElementType::DrawMutationType(). Zero requests replay.
        double uniform = double(next(state)>>11)*(1./9007199254740992.);
        int c = int(uniform*model.types);
        *choice = 1+(uniform<model.threshold[c] ? c : model.alias[c]);
    }
    return uint32_t(offset+model.start[type]+1) | (unsigned(side)<<30) | (unsigned(type)<<31);
}

__global__ void mark(ParentSeed seed,const WFJumps *jumps,WFSingle model,WFWord *words) {
    int pair = blockIdx.x*blockDim.x+threadIdx.x, lane = threadIdx.x%32;
    ParentSeed factor = multiply(jumps->local[(pair%1024)*4],jumps->base[pair/1024]);
    ParentSeed state = multiply(seed,factor);
    uint64_t a = next(state)>>11;
#pragma unroll
    for (int phase=0;phase<4;++phase) {
        ParentSeed first = state;
        uint64_t b = next(state)>>11;
        bool event = a>model.limit || b>model.limit;
        unsigned mask = __ballot_sync(0xffffffffu,event);
        auto &word = words[phase*(gridDim.x*8)+pair/32];
        if (!lane) word.events = mask;
        int rank = __popc(mask & ((1u<<lane)-1));
        if (event && rank<2) {
            bool second = a<=model.limit;
            word.position[rank] = position(model,second ? state : first,second ? b : a,second);
        }
        a = b;
    }
}
#include "gpu/wf/wf_pages.cuh"
struct Lookahead {
    WFJumps *jumps;
    WFWord *device = nullptr, *host = nullptr;
    size_t capacity = 0;
    explicit Lookahead(const WFJumps &powers) {
        check(cudaMalloc(&jumps,sizeof(WFJumps)));
        check(cudaMemcpy(jumps,&powers,sizeof(WFJumps),cudaMemcpyHostToDevice));
    }
    void reserve(int tiles) {
        if (size_t(tiles)<=capacity) return;
        cudaFree(device);
        cudaFreeHost(host);
        capacity = std::min(size_t(wfScanTiles),gpuGrowth(capacity,tiles));
        size_t bytes = 4*capacity*32*sizeof(WFWord);
        check(cudaMalloc(&device,bytes));
        check(cudaMemsetAsync(device,0,bytes));
        check(cudaMallocHost(&host,bytes));
    }
    ~Lookahead() { cudaFree(jumps); cudaFree(device); cudaFreeHost(host); }
};
}
const WFWord *wfEventFlags(int tiles,ParentSeed start,const WFSingle &model,const WFJumps &jumps) {
    static wf_events::Lookahead storage(jumps);
    storage.reserve(tiles);
    wf_events::mark<<<tiles*4,256>>>(start,storage.jumps,model,storage.device);
    check(cudaGetLastError());
    check(cudaMemcpy(storage.host,storage.device,4*tiles*32*sizeof(WFWord),cudaMemcpyDeviceToHost));
    return storage.host;
}
const WFPage *wfEventPages(int pageCount,ParentSeed start,ParentSeed next,const WFSingle &model,const WFJumps &jumps,
                           const WFJumps *&devicePowers) {
    static wf_events::Pages storage(jumps);
    devicePowers = storage.jumps;
    // A script may have changed the RNG or rates since the last request.
    // Reject its lookahead before handing any candidates to the caller.
    if (!storage.queued || storage.count!=pageCount || start.low!=storage.pending.low || start.high!=storage.pending.high ||
        std::memcmp(&storage.spec,&model,sizeof(model))) storage.submit(start,model,pageCount);
    check(cudaStreamSynchronize(storage.stream));
    const auto *pages = storage.host[storage.slot];
    storage.slot ^= 1;
    storage.pending = next;
    storage.spec = model;
    storage.queued = true;
    storage.submit(next,model,pageCount);
    return pages;
}
