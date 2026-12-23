// Resident WF population at the current cohort size. Only sparse event descriptions and
// PCG checkpoints cross into this loop. Between synchronization points
// the next generation consumes only the previous generation's GPU state.
#include <algorithm>
#include <climits>
namespace wf_loop {
constexpr int threads = 128;
// Extra stripes precede the primary counts. If the registry grows through
// stripeLimit in a graph, no new ID can alias a prior fixed allele's count.
constexpr int stripes = 8;
constexpr int extraCounters = (stripes-1)*stripeLimit;
#include "gpu/wf/wf_uniform.cuh"

struct Arena {
    int *raw = nullptr, *selected = nullptr, *copies = nullptr;
    int capacity = 0;
    void reserve(int size) {
        if (size<=capacity) return;
        release();
        capacity = size;
        check(cudaMalloc(&raw,size*sizeof(int)));
        check(cudaMalloc(&selected,size*sizeof(int)));
        check(cudaMalloc(&copies,size*sizeof(int)));
        check(cudaMemsetAsync(copies,0,size*sizeof(int)));
    }
    void release() {
        cudaFree(raw);
        cudaFree(selected);
        cudaFree(copies);
    }
};

struct Registry {
    int *size, *ids, *holes, *donors;
};
// Captured graphs refer to the descriptors at the start of the input
// buffer. Arena compaction and bank swaps change only the descriptors.
struct Step {
    Arena arena;
    Entry *entries;
    const WFSpan *spans;
    const WFNew *added;
    const WFEdit *edits;
    const int *cuts;
    int spanCount, newCount, editCount, high, step;
    WFStack *stacks;
    WFRun *parents;
    WFRun *children;
    HaploIndex *sources;
    int *windowCuts, *counts, *fates;
    WFProof *proof;
    Registry registry;
    uint32_t *removed;
    int distinct;
    bool striped;
    WFTimeline timeline;
    int *shifts;
};
struct Graph {
    cudaGraphExec_t exec = nullptr;
    int spans = 0, added = 0, edits = 0, high = 0;
    ~Graph() { if (exec) cudaGraphExecDestroy(exec); }
};
// One pinned buffer per pending graph. The descriptors come first, then
// all of the variable-length event arrays in generation order. Offsets
// remain valid when either end of the transfer grows during staging.
struct Request {
    unsigned char *host = nullptr;
    size_t bytes = 0, capacity = 0;
    ~Request() { cudaFreeHost(host); }
    void reserve(size_t size) {
        if (size<=capacity) return;
        unsigned char *grown;
        capacity = std::max(size_t(16384),2*size);
        check(cudaMallocHost(&grown,capacity));
        if (bytes) std::memcpy(grown,host,bytes);
        std::memset(grown+bytes,0,capacity-bytes);
        cudaFreeHost(host);
        host = grown;
    }
    void begin(int depth) {
        bytes = 0;
        reserve(depth*sizeof(Step));
        bytes = depth*sizeof(Step);
    }
    template<class T> size_t stage(const T *src,int count) {
        if (!count) return 0;
        size_t offset = (bytes+alignof(T)-1) & ~(alignof(T)-1);
        reserve(offset+count*sizeof(T));
        std::memcpy(host+offset,src,count*sizeof(T));
        bytes = offset+count*sizeof(T);
        return offset;
    }
};
struct Storage {
    Arena arena, spare;
    // Active dimensions are exact. Capacity can cover many cohorts.
    int n = 0, females = 0;
    size_t allocated = 0;
    int blocks() const { return (2*n+threads-1)/threads; }
    WFRun *current = nullptr, *next = nullptr;
    int *shifts = nullptr;
    double *weights = nullptr;
    Entry *entries = nullptr;
    int capacity = 0;
    Registry registry{};
    wf_alias::Tables sampler, males;
    UniformStorage uniform;
    bool equal = false, empty = false;
    void prepare(cudaStream_t stream = nullptr) {
        wf_alias::prepare(weights,sampler.work,sampler.table,females ? females : n,stream);
        if (females)
            wf_alias::prepare(weights+females,males.work,males.table,n-females,stream);
    }
    struct Command {
        Request input;
        GPUTransfer<unsigned char> output;
        GPUTransfer<WFProof> proof;
        size_t stackBytes, replies, spans, edits, added, cuts;
    } queue[wfDepth];
    GPUTransfer<int> counts, fates;
    Step descriptors[wfDepth];
    unsigned char *input = nullptr;
    size_t inputCapacity = 0;
    template<class T> const T *address(size_t offset) const {
        return offset ? reinterpret_cast<T *>(input+offset) : nullptr;
    }
    Graph graphs[wfDepth+1];
    cudaStream_t capture, registryStream;
    cudaEvent_t branch, join;
    int dispatched = 0, launches = 0, longestGraph = 0;
    int high = 0;
    long long reserved = 0, maxLength = 0;
    long long required(int edits,int added) const { return reserved+2LL*edits*maxLength+added; }
    void resetBounds() {
        reserved = totals.host->used;
        maxLength = totals.host->longest;
    }
    GPUTransfer<WFTotals> totals;
    Storage() {
        check(cudaMalloc(&registry.size,sizeof(int)));
        totals.reserve(1);
        check(cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&registryStream,cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&branch,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
    }
    ~Storage() {
        cudaStreamDestroy(capture);
        cudaStreamDestroy(registryStream);
        cudaEventDestroy(branch);
        cudaEventDestroy(join);
        arena.release();
        spare.release();
        cudaFree(current);
        cudaFree(next);
        cudaFree(shifts);
        cudaFree(entries);
        cudaFree(registry.ids);
        cudaFree(registry.size);
        cudaFree(weights);
        cudaFree(input);
    }
    void invalidateGraphs() {
        for (auto &g : graphs) {
            if (g.exec) check(cudaGraphExecDestroy(g.exec));
            g.exec = nullptr;
            g.spans = g.added = g.edits = g.high = 0;
        }
    }
    void resize(int count,int firstMale,const WFNeutralSeed *neutral) {
        if (count==n && firstMale==females && equal==bool(neutral) &&
            empty==bool(neutral && neutral->empty)) return;
        // The captured grid, sampler constants and some pointers belong
        // to the previous shape, even when the allocation need not grow.
        invalidateGraphs();
        n = count;
        females = firstMale;
        equal = neutral!=nullptr;
        empty = neutral && neutral->empty;
        if (!equal) {
            sampler.reserve(females ? females : n);
            if (females) males.reserve(n-females);
        }
        if (size_t(n)<=allocated) return;
        allocated = gpuGrowth(allocated,n);
        cudaFree(current);
        cudaFree(next);
        cudaFree(shifts);
        cudaFree(weights);
        check(cudaMalloc(&current,2*allocated*sizeof(WFRun)));
        check(cudaMalloc(&next,2*allocated*sizeof(WFRun)));
        check(cudaMalloc(&shifts,2*allocated*sizeof(int)));
        check(cudaMalloc(&weights,allocated*sizeof(double)));
    }
    void grow(int count) {
        if (count<=capacity) return;
        int size = std::max(count,capacity ? 2*capacity : std::max(65536,2*n));
        Entry *replacement;
        int *ids;
        check(cudaMalloc(&ids,3*size_t(size)*sizeof(int)));
        check(cudaMalloc(&replacement,size*sizeof(Entry)));
        // Growth preserves the previous high-water allocation including
        // holes left by recycled SLiM mutation indices.
        check(cudaMemsetAsync(ids,0,size*sizeof(int)));
        check(cudaMemsetAsync(replacement,0,size*sizeof(Entry)));
        if (capacity) {
            check(cudaMemcpyAsync(replacement,entries,capacity*sizeof(Entry),cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(ids,registry.ids,capacity*sizeof(int),cudaMemcpyDeviceToDevice));
            check(cudaFree(registry.ids));
            check(cudaFree(entries));
        }
        registry = {registry.size,ids,ids+size,ids+2*size};
        counts.reserve(size+extraCounters);
        check(cudaMemsetAsync(counts.device,0,(size+extraCounters)*sizeof(int)));
        fates.reserve(size);
        entries = replacement;
        capacity = size;
    }
};
Storage &storage() { static Storage s; return s; }

__global__ void importRuns(Batch batch,int haplosomes,int map,WFRun *dest,Arena arena,
                           const int *raw,const int *filtered) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=haplosomes) return;
    Range selected = batch.maps[map][j];
    int full = batch.fullLength[map][j];
    dest[j] = {selected.start,full,selected.length};
    // Only the selected prefix in each raw allocation is initialized.
    // Elect one writer per distinct range, including shared ancestral runs.
    int start = selected.start;
    if (!full || atomicCAS(arena.copies+start,0,1)) return;
    for (int i=0;i<full;++i) arena.raw[start+i] = raw[start+i];
    for (int i=0;i<selected.length;++i) arena.selected[start+i] = filtered[start+i];
}

// The old multiplicities are all zero at a generation boundary. Use them
// for a forwarding address until the next bank is complete. Equal ranges
// are copied once even if thousands of haplosomes share their ancestor.
__global__ void collect(const WFRun *runs,int haplosomes,Arena src,Arena dst,WFTotals *totals,const int *fates,int fixed) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=haplosomes) return;
    WFRun r = runs[j];
    if (!r.full || atomicCAS(src.copies+r.start,0,-1)!=0) return;
    int start = atomicAdd(&totals->used,r.full-fixed);
    atomicMax(&totals->longest,r.full-fixed);
    int out = start;
    for (int i=0;i<r.full;++i) {
        int id = src.raw[r.start+i];
        if (!fixed || fates[id]>=0) dst.raw[out++] = id;
    }
    out = start;
    for (int i=0;i<r.selected;++i) {
        int id = src.selected[r.start+i];
        if (!fixed || fates[id]>=0) dst.selected[out++] = id;
    }
    atomicExch(src.copies+r.start,start+1);
}
__global__ void forward(WFRun *runs,int haplosomes,const int *addresses,int fixed,int selectedFixed) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=haplosomes) return;
    runs[j].start = runs[j].full ? addresses[runs[j].start]-1 : 0;
    runs[j].full -= fixed;
    runs[j].selected -= selectedFixed;
}

__constant__ ParentSeed powers[32];
#include "gpu/wf/wf_timeline.cuh"
template<bool separate,bool equal=false>
__global__ void select(const Step *op,const wf_alias::Table *table,const wf_alias::Work *work,
                       const wf_alias::Table *maleTable,const wf_alias::Work *maleWork,
                       WFTotals *totals,const double *weights,int n,int females,UniformDraws uniform) {
    int index = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane = threadIdx.x%32;
    int pair;
    uint64_t bits;
    ParentSeed seed;
    if (op->timeline.powers) {
        pair = 32*index+lane;
        if (pair>=n) return;
        fromTimeline<equal>(op,2*pair,seed,bits);
    } else {
        if (index>=op->spanCount) return;
        WFSpan span = op->spans[index];
        if (lane>=span.pairs) return;
        pair = span.first+lane;
        bits = span.bits>>(2*lane);
        if (!equal) seed = wf_events::multiply(span.seed,powers[lane]);
    }
    if (!equal && !index && !lane) {
        // A graph can finish several generations before the host sees
        // the error. Preserve the first failing sex in stock check order.
        if (separate && !totals->invalid) {
            if (maleWork->total<=0.) totals->invalid = 2;
            else if (work->total<=0.) totals->invalid = 3;
            else if (!isfinite(work->total+maleWork->total)) totals->invalid = 4;
        } else if (!separate && (!(work->total>0.) || !isfinite(work->total))) totals->invalid = 1;
        totals->serial += work->serial + (separate ? maleWork->serial : 0);
    }
    if (op->proof) {
        auto &p = op->proof[pair];
        bool male = separate && pair>=females;
        int col = male ? pair-females : pair;
        const auto *t = male ? maleTable : table;
        p.total = equal ? 0. : (male ? maleWork->total : work->total);
        p.weight = equal ? 1. : weights[pair];
        p.threshold = equal ? 0. : t->threshold[col];
        p.alias = equal ? 0 : t->alias[col];
        p.n = n;
    }
#pragma unroll
    for (int h=0;h<2;++h) {
        int j = 2*pair+h;
        int base = separate && h ? females : 0;
        int parent;
        if (equal) {
            parent = uniform.draw(j);
        } else {
            // GSL thresholds include the column offset *within* a table.
            // Resolve the local draw before adding the male cohort offset.
            double u = replayUniform(seed,h);
            const auto *t = separate && h ? maleTable : table;
            int count = separate ? (h ? n-females : females) : n;
            int c = int(u*count);
            parent = u<t->threshold[c] ? c : t->alias[c];
        }
        int src = 2*(base+parent)+int((bits>>h)&1);
        op->sources[j] = src;
        op->children[j] = op->parents[src];
        if (op->windowCuts) op->windowCuts[j] = -1;
        if (op->proof) op->proof[pair].sources[h] = src;
    }
}
__global__ void update(const Step *op) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<op->newCount) {
        int id = op->added[i].id;
        op->entries[id] = op->added[i].effect;
        op->registry.ids[*op->registry.size+i] = id;
    }
}

#include "gpu/wf/wf_edit.cuh"

// Selection and edits have finished consuming the parent map. Reuse it
// as a dense list of distinct runs so shared runs are visited only once.
__global__ void histogram(Step *op,int haplosomes) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=haplosomes) return;
    WFRun r = op->children[j];
    if (r.full && !atomicAdd(op->arena.copies+r.start,1))
        op->parents[atomicAdd(&op->distinct,1)] = r;
}
__global__ void tallyAlleles(const Step *op) {
    int lane = threadIdx.x%32;
    for (int j=(blockIdx.x*blockDim.x+threadIdx.x)/32;j<op->distinct;j+=gridDim.x*blockDim.x/32) {
        WFRun r = op->parents[j];
        int copies = 0;
        if (!lane) {
            copies = op->arena.copies[r.start];
            op->arena.copies[r.start] = 0;
        }
        copies = __shfl_sync(0xffffffffu,copies,0);
        int *counts = op->counts-(op->striped ? (j%stripes)*stripeLimit : 0);
        for (int i=lane;i<r.full;i+=32) atomicAdd(counts+op->arena.raw[r.start+i],copies);
    }
}
#include "gpu/wf/wf_registry.cuh"
__global__ void evaluate(const Step *op,double *weights,int n,const WFTotals *retry=nullptr) {
    if (retry && !retry->selectedFixed) return;
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto *runs = op->children;
    WFRun a = runs[2*i], b = runs[2*i+1];
    Pair p{{a.start,b.start},{a.start+a.selected,b.start+b.selected}};
    double w = diploidProduct(op->entries,op->arena.selected,p,1.);
    weights[i] = w>0. ? w : 0.;
}
#include "gpu/wf/wf_graph.cuh"
} // namespace wf_loop

void wfStart(int n,int females,int map,int used,int longest,int entries,const ParentSeed *jumps,
             const int *registry,int registered,const double *initialFitness,const WFNeutralSeed *neutral) {
    using namespace wf_loop;
    auto &s = storage();
    auto &b = buffers();
    s.resize(n,females,neutral);
    check(cudaMemcpyToSymbol(powers,jumps,sizeof(powers)));
    s.grow(std::max(1,entries));
    check(cudaMemcpy(s.registry.size,&registered,sizeof(int),cudaMemcpyHostToDevice));
    if (registered) check(cudaMemcpy(s.registry.ids,registry,registered*sizeof(int),cudaMemcpyHostToDevice));
    // With an empty registry and a zero mutation rate crossovers only
    // need tree edges. Avoid reserving two full arenas for empty runs.
    s.arena.reserve(s.empty ? 1 : std::max(used,std::max(1<<22,512*std::min(n,262144))));
    *s.totals.host = {used,longest,0,0,0,0,0,0,0};
    s.resetBounds();
    check(cudaMemcpyAsync(s.totals.device,s.totals.host,sizeof(WFTotals),cudaMemcpyHostToDevice));
    if (neutral) {
        s.uniform.start(n,females,neutral->seed);
        if (used) {
            check(cudaMemcpy(s.current,neutral->runs,2*n*sizeof(WFRun),cudaMemcpyHostToDevice));
            check(cudaMemcpy(s.arena.raw,neutral->raw,used*sizeof(int),cudaMemcpyHostToDevice));
            check(cudaMemcpy(s.entries,neutral->entries,entries*sizeof(Entry),cudaMemcpyHostToDevice));
        } else {
            check(cudaMemsetAsync(s.current,0,2*n*sizeof(WFRun)));
        }
        return;
    }
    if (entries) check(cudaMemcpyAsync(s.entries,b.device.entries,entries*sizeof(Entry),cudaMemcpyDeviceToDevice));
    importRuns<<<s.blocks(),threads>>>(b.device,2*n,map,s.current,s.arena,tallyBuffers().resident,b.resident);
    if (used) check(cudaMemsetAsync(s.arena.copies,0,used*sizeof(int)));
    // The seed batch computed phenotypes. SLiM may have subsequently
    // scaled them and reset the scaling flags before this reproduction.
    check(cudaMemcpy(s.weights,initialFitness,n*sizeof(double),cudaMemcpyHostToDevice));
    s.prepare();
}

int wfCompact() {
    using namespace wf_loop;
    auto &s = storage();
    s.spare.reserve(s.arena.capacity);
    check(cudaMemsetAsync(s.totals.device,0,sizeof(WFTotals)));
    auto &prior = *s.totals.host;
    collect<<<s.blocks(),threads>>>(s.current,2*s.n,s.arena,s.spare,s.totals.device,s.fates.device,prior.fixed);
    forward<<<s.blocks(),threads>>>(s.current,2*s.n,s.arena.copies,prior.fixed,prior.selectedFixed);
    // Fixed IDs remained in the runs until this collection. Their counts
    // were no longer being consumed by the registry kernel.
    if (prior.fixed) check(cudaMemsetAsync(s.counts.device,0,(s.capacity+extraCounters)*sizeof(int)));
    check(cudaGetLastError());
    check(cudaMemsetAsync(s.arena.copies,0,s.totals.host->used*sizeof(int)));
    std::swap(s.arena,s.spare);
    check(cudaMemcpy(s.totals.host,s.totals.device,sizeof(WFTotals),cudaMemcpyDeviceToHost));
    s.resetBounds();
    return s.totals.host->used;
}

bool wfFits(int editCount,int newCount,int entries) {
    auto &s = wf_loop::storage();
    return s.required(editCount,newCount)<=s.arena.capacity && entries<=s.capacity;
}

// The default stream orders all kernels across generations. Each graph
// owns its host staging memory until the single group synchronization.
void wfEnqueue(int slot,int generation,bool states,bool audit,const WFSpan *spans,int spanCount,
               const WFEdit *edits,int editCount,const int *cuts,int cutCount,
               const WFNew *added,int newCount,int maxNew,int entries,WFTimeline timeline) {
    using namespace wf_loop;
    auto &s = storage();
    auto &q = s.queue[slot];
    if (!slot) {
        s.dispatched = s.launches = s.longestGraph = 0;
        if (s.required(editCount,newCount)>s.arena.capacity) {
            wfCompact();
            auto size = s.required(editCount,newCount);
            if (size>s.arena.capacity) {
                if (size>INT_MAX) {
                    std::fprintf(stderr,"WF arena exceeds 32-bit range\n");
                    std::exit(1);
                }
                s.spare.reserve(std::min<long long>(INT_MAX,2*size));
                wfCompact();
            }
        }
        s.grow(entries);
        if (s.capacity) check(cudaMemsetAsync(s.fates.device,0,s.capacity*sizeof(int)));
        check(cudaMemsetAsync(&s.totals.device->serial,0,sizeof(WFTotals)-offsetof(WFTotals,serial)));
    }
    s.high = entries;
    s.reserved = s.required(editCount,newCount);
    s.maxLength = (cutCount ? 2 : 1)*s.maxLength+maxNew;
    const int depth = graphDepth(s.n);
    auto &request = s.queue[s.dispatched].input;
    if (slot==s.dispatched) request.begin(depth);
    q.spans = request.stage(spans,spanCount);
    q.edits = request.stage(edits,editCount);
    q.added = request.stage(added,newCount);
    q.cuts = request.stage(cuts,cutCount);
    if (timeline.powers) spanCount = (s.n+31)/32;
    q.stackBytes = states ? newCount*sizeof(WFStack) : 0;
    q.replies = q.stackBytes+((entries+31)/32)*sizeof(uint32_t);
    q.output.reserve(std::max(size_t(1),q.replies));
    auto *stacks = q.stackBytes ? reinterpret_cast<WFStack *>(q.output.device) : nullptr;
    auto *removed = reinterpret_cast<uint32_t *>(q.output.device+q.stackBytes);
    HaploIndex *sources = s.equal ? s.uniform.sources.data : buffers().device.slots;
    int *windowCuts = nullptr;
    if (generation>=0) {
        auto &w = windowStorage();
        const int haplosomes = 2*s.n;
        w.reserve(haplosomes);
        sources = w.d.src+generation*haplosomes;
        windowCuts = w.d.cut+generation*haplosomes;
    }
    if (audit) q.proof.reserve(s.n);
    s.descriptors[slot] = {s.arena,s.entries,nullptr,nullptr,nullptr,nullptr,
        spanCount,newCount,editCount,entries,slot+1,stacks,
        s.current,s.next,sources,windowCuts,s.counts.device+extraCounters,s.fates.device,audit ? q.proof.device : nullptr,
        s.registry,removed,0,entries<=stripeLimit && s.totals.host->longest>=64,timeline,s.shifts};
    std::swap(s.current,s.next);
    if (slot+1-s.dispatched==depth) dispatch(s,slot+1);
}

const int *wfFinish(int length,WFTotals &status) {
    auto &s = wf_loop::storage();
    wf_loop::dispatch(s,length);
    for (int i=0;i<length;++i) {
        s.queue[i].output.receive(s.queue[i].replies);
        if (s.descriptors[i].proof) s.queue[i].proof.receive(s.n);
    }
    s.totals.receive(1);
    check(cudaStreamSynchronize(0));
    s.resetBounds();
    status = *s.totals.host;
    status.launches = s.launches;
    status.longestGraph = s.longestGraph;
    if (!status.fixed) return nullptr;
    check(cudaMemcpy(s.fates.host,s.fates.device,s.high*sizeof(int),cudaMemcpyDeviceToHost));
    return s.fates.host;
}

const uint32_t *wfRemoved(int slot) {
    auto &q = wf_loop::storage().queue[slot];
    return reinterpret_cast<uint32_t *>(q.output.host+q.stackBytes);
}
bool wfCheckRegistry(const int *registry,int size) {
    auto &s = wf_loop::storage();
    int actual;
    check(cudaMemcpy(&actual,s.registry.size,sizeof(int),cudaMemcpyDeviceToHost));
    if (size!=actual) return false;
    if (!size) return true;
    check(cudaMemcpy(s.counts.host,s.registry.ids,size*sizeof(int),cudaMemcpyDeviceToHost));
    return !std::memcmp(s.counts.host,registry,size*sizeof(int));
}

const WFStack *wfStacks(int slot) {
    return reinterpret_cast<WFStack *>(wf_loop::storage().queue[slot].output.host);
}

void wfReadIDs(int offset,int count,int *ids) {
    if (count) check(cudaMemcpy(ids,wf_loop::storage().arena.raw+offset,count*sizeof(int),cudaMemcpyDeviceToHost));
}
void wfDownload(WFRun *map,int *raw,double *fitness) {
    using namespace wf_loop;
    auto &s = storage();
    check(cudaMemcpy(map,s.current,2*s.n*sizeof(WFRun),cudaMemcpyDeviceToHost));
    wfReadIDs(0,s.totals.host->used,raw);
    if (fitness) check(cudaMemcpy(fitness,s.weights,s.n*sizeof(double),cudaMemcpyDeviceToHost));
}
const WFProof *wfProof(int slot) { return wf_loop::storage().queue[slot].proof.host; }
