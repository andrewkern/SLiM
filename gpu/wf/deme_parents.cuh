// Demographic WF epochs with no forward mutations. All random parent
// indices in a window are independent of the previous parents' indices.
// Resolve the whole window in stock order before tracing ancestry.
#include <thrust/iterator/counting_iterator.h>

namespace wf_loop {
struct PossibleRejection {
    const uint32_t *raw;
    uint32_t limit;
    __host__ __device__ bool operator()(int j) const { return raw[j] >= limit; }
};

// With 32 generations, even ordinary cohort sizes can exceed the small
// single-generation rejection buffer. Select every candidate in parallel
// and preserve draw order. The serial pass then visits only candidates.
void demeCandidates(UniformDraws draws,const uint64_t *jump,int count,uint32_t limit) {
    static TreeArray<unsigned char> scratch;
    uniformCandidates<false><<<(count+255)/256,256>>>(draws,jump,count);
    auto indices = thrust::make_counting_iterator(0);
    PossibleRejection predicate{draws.raw,limit};
    size_t bytes = 0;
    check(cub::DeviceSelect::If(nullptr,bytes,indices,draws.rejected,&draws.state->candidates,count,predicate));
    scratch.reserve(int(bytes));
    check(cub::DeviceSelect::If(scratch.data,bytes,indices,draws.rejected,&draws.state->candidates,count,predicate));
}

__global__ void demeSources(UniformDraws draws,int count,const WFParentGroup *groups,int groupCount,
                            const uint64_t *words,int remaining,HaploIndex *sources) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=count) return;
    auto &group = sourceAt(groups,groupCount,j);
    int parent = group.base[j&1]+int(draws.accepted(j)/group.scale[j&1]);
    int next = j-remaining;
    uint64_t strand = next<0 ? words[0]>>j : words[1+next/63]>>(next%63);
    sources[j] = 2*parent+(strand&1);
}
}

uint64_t wfDemeParents(uint64_t seed,int count,int lastWidth,const WFParentGroup *groups,int groupCount,
                       const uint64_t *bits,int words,int remaining,const WindowCut *cuts,int cutCount,
                       bool recording,HaploIndex *audit) {
    using namespace wf_loop;
    // The demographic path uses stream 0 throughout. Grow these
    // buffers from the same stream-ordered pool as its tree window.
    static UniformStorage<TreeMemory> rng;
    static TreeArray<WFParentGroup> sources;
    static TreeArray<uint64_t> strands;
    static TreeArray<WindowCut> patch;
    static TreeArray<WFTotals> totals;
    rng.reset(count/2,seed);
    uint32_t limit = UINT32_MAX;
    for (int i=0;i<groupCount;++i)
        limit = std::min(limit,std::min(groups[i].limit[0],groups[i].limit[1]));
    sources.upload(groups,groupCount);
    totals.reserve(1);
    check(cudaMemsetAsync(totals.data,0,sizeof(WFTotals)));
    demeCandidates(rng.view,rng.jump.data,count,limit);
    uniformResolve<true><<<1,1>>>(rng.view,rng.jump.data,count,totals.data,sources.data,groupCount);
    // Without trees or mutations there is no genetic state to retain.
    // Only the exact count of accepted and rejected draws is observable.
    if (recording || audit) {
        auto &window = windowStorage();
        if (recording) window.reserve(lastWidth,count);
        else rng.sources.reserve(count);
        auto *out = recording ? window.d.src : rng.sources.data;
        strands.upload(bits,words);
        demeSources<<<(count+255)/256,256>>>(rng.view,count,sources.data,groupCount,strands.data,remaining,out);
        if (recording) {
            check(cudaMemsetAsync(window.d.cut,0xff,count*sizeof(int)));
            if (cutCount) {
                patch.upload(cuts,cutCount);
                applyWindowCuts<<<(cutCount+255)/256,256>>>(window.d.cut,patch.data,cutCount);
            }
        }
        if (audit) check(cudaMemcpy(audit,out,count*sizeof(HaploIndex),cudaMemcpyDeviceToHost));
    }
    check(cudaGetLastError());
    uint64_t consumed;
    check(cudaMemcpy(&consumed,&totals.data->parentDraws,sizeof(consumed),cudaMemcpyDeviceToHost));
    return consumed;
}
