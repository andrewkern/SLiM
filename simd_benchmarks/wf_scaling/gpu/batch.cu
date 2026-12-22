#include "batch.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <cstring>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

#include "runtime_buffers.cuh"

#ifdef SLIM_GPU_TIMING
// The existing synchronous result copy completes both events before report().
struct KernelTimer {
    cudaEvent_t start, end;
    KernelTimer() { check(cudaEventCreate(&start)); check(cudaEventCreate(&end)); }
    ~KernelTimer() { cudaEventDestroy(start); cudaEventDestroy(end); }
    void report(const char *name) {
        float ms;
        check(cudaEventElapsedTime(&ms, start, end));
        fprintf(stderr, "KERNEL %s %.9g\n", name, ms);
    }
};
#endif

// Keep order within each list, including equal-position stacks. Output
// intervals reuse the full list offsets, so different warps never overlap.
__global__ void selectIDs(Batch data, const int *raw, int *selected, int n, int patchCount) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (!lane && i < patchCount) {
        Patch patch = data.patches[i];
        data.slots[patch.child] = patch.slot;
    }
    if (i >= n) return;
    Range r = data.ranges[i];
    int count = 0;
    for (int j=0; j<r.length; j+=32) {
        int id = j+lane < r.length ? raw[r.start+j+lane] : -1;
        bool keep = id >= 0 && data.entries[id].id >= 0;
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (keep) selected[r.start+count+__popc(mask & ((1u << lane)-1))] = id;
        count += __popc(mask);
    }
    if (!lane) {
        data.freshLength[i] = r.length;
        data.ranges[i].length = count;
    }
}

// Preserve SLiM's serial multiplication order within each individual.
// When both lists reach a stack, process the entire left group in order,
// then the unmatched entries on the right. Equal coordinates alone do not
// imply that the mutation is homozygous.
__device__ __forceinline__ double diploidProduct(const Entry *entries, const int *list, Pair p, double w) {
    int a = p.start[0], b = p.start[1];
    while (a < p.end[0] && b < p.end[1]) {
        Entry x = entries[list[a]], y = entries[list[b]];
        // A shared leading mutation consumes one ID on each side.
        // Different IDs at the same position still need the stack scan.
        if (x.position != y.position || x.id == y.id) {
            bool first = x.position < y.position;
            float effect = x.id == y.id ? x.hom : (first ? x.het : y.het);
            w = __dmul_rn(w, effect);
            a += x.position <= y.position;
            b += y.position <= x.position;
            continue;
        }
        int a0 = a, b0 = b;
        do {
            Entry m = entries[list[a]];
            bool match = false;
            for (int j=b0; j<p.end[1] && entries[list[j]].position == x.position; ++j)
                if (entries[list[j]].id == m.id) { match = true; break; }
            w = __dmul_rn(w, match ? m.hom : m.het);
        } while (++a < p.end[0] && entries[list[a]].position == x.position);
        do {
            Entry m = entries[list[b]];
            bool match = false;
            for (int j=a0; j<a; ++j)
                if (entries[list[j]].id == m.id) { match = true; break; }
            if (!match) w = __dmul_rn(w, m.het);
        } while (++b < p.end[1] && entries[list[b]].position == x.position);
    }
    while (a < p.end[0]) w = __dmul_rn(w, entries[list[a++]].het);
    while (b < p.end[1]) w = __dmul_rn(w, entries[list[b++]].het);
    return w;
}

template<bool filtered, bool mapped=false, bool tokens=false>
__global__ void fitness(Batch data, int n, int runs, const int *list, double *out, int map, bool direct=false) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double w = direct ? 1.0 : data.initial[i];
    for (int r = 0; r < runs; ++r) {
        Pair p;
        if (filtered) {
            for (int side=0; side<2; ++side) {
                int j = 2*i+side;
                unsigned slot = data.slots[j];
                Range range;
                if (mapped) {
                    range = slot & freshBit ? data.ranges[slot & (freshBit-1)] : data.maps[1-map][slot];
                    data.maps[map][j] = range;
                    if (tokens) {
                        data.fullLength[map][j] = slot & freshBit ? data.freshLength[slot & (freshBit-1)] : data.fullLength[1-map][slot];
                        data.tokens[map][j] = slot & freshBit ? data.fresh[slot & (freshBit-1)] : data.tokens[1-map][slot];
                    }
                } else range = data.ranges[slot];
                p.start[side] = range.start;
                p.end[side] = range.start+range.length;
            }
        } else p = data.pairs[r*n+i];
        w = diploidProduct(data.entries,list,p,w);
    }
    out[i] = w;
}

namespace {
// A resident run normally needs only a small subset of the host seed
// arrays, once. Avoid pinning more than a hundred MB of unused pages.
// The regular streaming path keeps its asynchronous pinned buffers.
template<class T> struct SeedInput {
    bool pinned = !std::getenv("SLIM_GPU_LOOP");
    T *host;
    SeedInput() {
        if (pinned) check(cudaMallocHost(&host,sizeof(T)));
        else host = new T;
    }
    ~SeedInput() {
        if (pinned) cudaFreeHost(host);
        else delete host;
    }
    void copy(void *dst,const void *src,size_t bytes,cudaMemcpyKind kind) const {
        if (pinned) check(cudaMemcpyAsync(dst,src,bytes,kind));
        else check(cudaMemcpy(dst,src,bytes,kind));
    }
};
struct Buffers {
    Batch host{}, device{};
    bool pinned = !std::getenv("SLIM_GPU_LOOP");
    size_t capacity = 0, pairs = 0;
    void *input = nullptr, *storage = nullptr;
    double *out = nullptr, *result = nullptr;
    int *resident;
    Buffers() { check(cudaMalloc(&resident,arenaCapacity()*sizeof(int))); }
    void release() {
        if (pinned) cudaFreeHost(input);
        else std::free(input);
        cudaFree(storage);
        cudaFree(out);
        cudaFreeHost(result);
    }
    ~Buffers() { release(); cudaFree(resident); }
    size_t layout(Batch &b,void *memory,bool gpu) const {
        GPUBufferLayout l(memory);
        l.take(b.initial,capacity);
        l.take(b.pairs,pairs);
        l.take(b.ids,gpu ? 1 : Batch::maxEntries);
        l.take(b.entries,Batch::maxIDs);
        l.take(b.ranges,2*capacity);
        l.take(b.slots,2*capacity);
        l.take(b.patches,2*capacity);
        l.take(b.fresh,2*capacity);
        // Only the device persists inheritance maps between generations.
        if (gpu) {
            l.take(b.freshLength,2*capacity);
            for (int i=0;i<2;++i) {
                l.take(b.maps[i],2*capacity);
                l.take(b.fullLength[i],2*capacity);
                l.take(b.tokens[i],2*capacity);
            }
        }
        return l.bytes;
    }
    void reserve(size_t n,size_t pairCount) {
        if (n<=capacity && pairCount<=pairs) return;
        release();
        capacity = gpuGrowth(capacity,n);
        pairs = gpuGrowth(pairs,pairCount);
        size_t bytes = layout(host,nullptr,false);
        if (pinned) check(cudaMallocHost(&input,bytes));
        else if (!(input = std::malloc(bytes))) throw std::bad_alloc();
        check(cudaMalloc(&storage,layout(device,nullptr,true)));
        layout(host,input,false);
        layout(device,storage,true);
        check(cudaMalloc(&out,capacity*sizeof(double)));
        check(cudaMallocHost(&result,capacity*sizeof(double)));
    }
    void copy(void *dst,const void *src,size_t bytes,cudaMemcpyKind kind) const {
        if (pinned) check(cudaMemcpyAsync(dst,src,bytes,kind));
        else check(cudaMemcpy(dst,src,bytes,kind));
    }
};
Buffers &buffers() { static Buffers b; return b; }
}

Batch *getBatch(int n,int pairs) {
    auto &b = buffers();
    b.reserve(n,pairs);
    return &b.host;
}

// One warp per distinct run. Each ID contributes the run's multiplicity.
__global__ void tally(const WeightedRun *runs, const int *ids, int n, int *counts, int stride) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    WeightedRun run = runs[i];
    counts += (i%32)*stride;
    for (int j = threadIdx.x % 32; j < run.length; j += 32)
        atomicAdd(counts + ids[run.start+j], run.copies);
}

// Spread frequent alleles across independent counters, then reduce by ID.
__global__ void reduceCounts(int *counts, int entries) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= entries) return;
    int sum = 0;
    for (int k=0; k<32; ++k) sum += counts[k*entries+id];
    counts[id] = sum;
}

namespace {
// Only small registries use 32 stripes. Large tables need one counter per ID.
constexpr int stripeLimit = 8192;
constexpr int counterCapacity = Batch::maxIDs > 32*stripeLimit ? Batch::maxIDs : 32*stripeLimit;
struct TallyBuffers : SeedInput<Tally> {
    WeightedRun *runs;
    int *resident, *counts;
    cudaEvent_t countsReady;
    TallyBuffers() {
        check(cudaEventCreateWithFlags(&countsReady, cudaEventDisableTiming));
        check(cudaMalloc(&runs, sizeof(host->runs)));
        check(cudaMalloc(&resident, arenaCapacity()*sizeof(int)));
        check(cudaMalloc(&counts, counterCapacity*sizeof(int)));
    }
    ~TallyBuffers() {
        cudaEventDestroy(countsReady);
        cudaFree(runs); cudaFree(resident); cudaFree(counts);
    }
};
TallyBuffers &tallyBuffers() { static TallyBuffers b; return b; }
}

Tally *getTally() { return tallyBuffers().host; }

void runTally(int runs, int entries, int offset, int ids, int inherited) {
    auto &b = tallyBuffers();
    static bool striped = std::getenv("SLIM_GPU_STRIPED") != nullptr;
    int stride = striped && entries <= stripeLimit ? entries : 0;
    check(cudaMemset(b.counts, 0, (stride ? 32 : 1)*entries*sizeof(int)));
    b.copy(b.runs+inherited, b.host->runs, runs*sizeof(WeightedRun), cudaMemcpyHostToDevice);
    runs += inherited;
    b.copy(b.resident+offset, b.host->ids, ids*sizeof(int), cudaMemcpyHostToDevice);
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
#endif
    if (runs) {
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(timer.start));
#endif
        tally<<<(runs+7)/8,256>>>(b.runs, b.resident, runs, b.counts, stride);
        if (stride) reduceCounts<<<(entries+127)/128,128>>>(b.counts, entries);
        check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(timer.end));
#endif
    }
    b.copy(b.host->counts, b.counts, entries*sizeof(int), cudaMemcpyDeviceToHost);
    check(cudaEventRecord(b.countsReady));
#ifdef SLIM_GPU_TIMING
    check(cudaEventSynchronize(b.countsReady));
    if (runs) timer.report("tally");
#endif
}

void finishTally() {
    check(cudaEventSynchronize(tallyBuffers().countsReady));
}

const double *runBatch(int n, int runs, int entries, int ids, int offset, int filteredRuns, int map, bool tokens, int patchCount, bool direct, bool async) {
    auto &b = buffers();
    if (!direct) b.copy(b.device.initial, b.host.initial, n*sizeof(double), cudaMemcpyHostToDevice);
    if (filteredRuns >= 0) {
        if (tokens && map >= 0)
            b.copy(b.device.fresh, b.host.fresh, filteredRuns*sizeof(uintptr_t), cudaMemcpyHostToDevice);
        if (patchCount >= 0)
            b.copy(b.device.patches, b.host.patches, patchCount*sizeof(Patch), cudaMemcpyHostToDevice);
        else b.copy(b.device.slots, b.host.slots, 2*n*sizeof(HaploIndex), cudaMemcpyHostToDevice);
        b.copy(b.device.ranges, b.host.ranges, filteredRuns*sizeof(Range), cudaMemcpyHostToDevice);
        if (ids) b.copy(tallyBuffers().resident+offset, b.host.ids, ids*sizeof(int), cudaMemcpyHostToDevice);
    } else {
        b.copy(b.device.pairs, b.host.pairs, n*runs*sizeof(Pair), cudaMemcpyHostToDevice);
        b.copy(b.resident+offset, b.host.ids, ids*sizeof(int), cudaMemcpyHostToDevice);
    }
    b.copy(b.device.entries, b.host.entries, entries*sizeof(Entry), cudaMemcpyHostToDevice);
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
    check(cudaEventRecord(timer.start));
#endif
#ifdef SLIM_GPU_TIMING
    static KernelTimer filtering;
#endif
    if (filteredRuns >= 0) {
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(filtering.start));
#endif
        int warps = filteredRuns > patchCount ? filteredRuns : patchCount;
        if (warps) selectIDs<<<(warps+7)/8,256>>>(b.device, tallyBuffers().resident, b.resident, filteredRuns, patchCount);
        check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(filtering.end));
#endif
        if (tokens && map >= 0)
            fitness<true,true,true><<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out, map, direct);
        else if (map >= 0)
            fitness<true,true><<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out, map);
        else fitness<true><<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out, map);
    } else {
        fitness<false><<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out, map);
    }
    check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
    check(cudaEventRecord(timer.end));
#endif
    check(cudaMemcpyAsync(b.result, b.out, n*sizeof(double), cudaMemcpyDeviceToHost));
    if (!async) finishFitness();
#ifdef SLIM_GPU_TIMING
    timer.report("fitness");
    if (filteredRuns >= 0) filtering.report("filter");
#endif
    return b.result;
}

const double *finishFitness() {
    check(cudaStreamSynchronize(0));
    return buffers().result;
}

// Independently check each inherited range against the CPU's full run in
// the tally arena. Reuse scratch space only after the batch has finished.
__global__ void auditMap(Batch data, int n, int map, const int *raw, const int *selected, int *error) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*n) return;
    Range full = data.ranges[j], got = data.maps[map][j];
    int count = 0;
    for (int i=0; i<full.length; ++i) {
        int id = raw[full.start+i];
        if (data.entries[id].id < 0) continue;
        if (count >= got.length || selected[got.start+count] != id) {
            atomicMin(error, j); return;
        }
        ++count;
    }
    if (got.length != count) atomicMin(error, j);
}

void verifyMap(int n, int map, const Range *ranges) {
    auto &b = buffers();
    int error = 2*n;
    check(cudaMemcpy(b.device.ranges, ranges, 2*n*sizeof(Range), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.device.ids, &error, sizeof(int), cudaMemcpyHostToDevice));
    auditMap<<<(2*n+127)/128,128>>>(b.device, n, map, tallyBuffers().resident, b.resident, b.device.ids);
    check(cudaGetLastError());
    check(cudaMemcpy(&error, b.device.ids, sizeof(int), cudaMemcpyDeviceToHost));
    if (error != 2*n) {
        fprintf(stderr, "Inherited list mismatch at haplosome %d\n", error);
        std::abort();
    }
}

namespace {
struct ParentBuffers {
    bool resolving = false;
    ParentDraws host{}, device{};
    uintptr_t *result = nullptr, *out = nullptr;
    void *input = nullptr, *storage = nullptr;
    size_t capacity = 0, bytes = 0;
    void release() {
        cudaFreeHost(result); cudaFree(out);
        cudaFreeHost(input); cudaFree(storage);
    }
    ~ParentBuffers() { release(); }
    static size_t layout(ParentDraws &p,void *memory,size_t n) {
        GPUBufferLayout l(memory);
        l.take(p.uniform,2*n);
        l.take(p.threshold,n);
        l.take(p.alias,n);
        l.take(p.flags,2*n);
        return l.bytes;
    }
    void resize(int n) {
        if (n==host.n) return;
        if (resolving) std::abort();
        if (size_t(n)>capacity) {
            release();
            capacity = gpuGrowth(capacity,n);
            size_t size = layout(host,nullptr,capacity);
            check(cudaMallocHost(&result,2*capacity*sizeof(uintptr_t)));
            check(cudaMalloc(&out,2*capacity*sizeof(uintptr_t)));
            check(cudaMallocHost(&input,size));
            check(cudaMalloc(&storage,size));
        }
        host.n = device.n = n;
        // Repack the live prefix even when reusing a larger allocation.
        bytes = layout(host,input,n);
        layout(device,storage,n);
    }
    void upload() {
        device.replay = host.replay;
        check(cudaMemcpyAsync(storage,input,bytes,cudaMemcpyHostToDevice));
    }
};
ParentBuffers &parentBuffers() { static ParentBuffers b; return b; }

// pcg64_fast uses the post-step state and XSL-RR output. Each pair
// starts at its own checkpoint so a variable number of event draws
// between children cannot shift the stream.
__device__ double replayUniform(ParentSeed state, int j) {
    constexpr uint64_t lo = 4865540595714422341ULL, hi = 2549297995355413924ULL;
    for (int k=0; k<=(j&1); ++k) {
        state.high = __umul64hi(state.low,lo) + state.low*hi + state.high*lo;
        state.low *= lo;
    }
    uint64_t word = state.high ^ state.low;
    unsigned rot = state.high >> 58;
    word = (word >> rot) | (word << ((64-rot)&63));
    return double(word >> 11) * (1.0/9007199254740992.0);
}

__device__ double parentUniform(const ParentDraws *p, int j) {
    return p->replay ? replayUniform(p->seeds()[j/2],j) : p->uniform[j];
}

__global__ void replayUniforms(ParentDraws p, double *values) {
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j < 2*p.n) values[j] = parentUniform(&p,j);
}

// GSL's KNUTH_CONVENTION. Each row of the inheritance matrix selects
// one of two parental indices and one strand.
__global__ void chooseParents(ParentDraws p, HaploIndex *slots, uintptr_t *out, const uintptr_t *runs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*p.n) return;
    double u = parentUniform(&p,j);
    int c = int(u*p.n);
    int parent = u < p.threshold[c] ? c : int(p.alias[c]);
    int source = 2*parent + (p.flags[j] & 1);
    slots[j] = source;
    if (runs) out[j] = runs[source];
}
}

#include "run_counts.cuh"

ParentDraws *parentDraws(int n) {
    auto &p = parentBuffers();
    p.resize(n);
    return &p.host;
}
void checkParentDraws(double *values) {
    auto &p = parentBuffers();
    double *tmp;
    check(cudaMalloc(&tmp,2*p.host.n*sizeof(double)));
    p.upload();
    replayUniforms<<<(2*p.host.n+127)/128,128>>>(p.device,tmp);
    check(cudaGetLastError());
    check(cudaMemcpy(values,tmp,2*p.host.n*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaFree(tmp));
}

uintptr_t *resolveParents(HaploIndex *sources, int map) {
    auto &p = parentBuffers();
    auto &b = buffers();
    if (p.resolving) {
        if (map < 0) std::abort();
        if (sources) check(cudaMemcpy(sources, b.device.slots, 2*p.host.n*sizeof(HaploIndex), cudaMemcpyDeviceToHost));
        check(cudaStreamSynchronize(0));
        p.resolving = false;
        return p.result;
    }
    p.upload();
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
    check(cudaEventRecord(timer.start));
#endif
    chooseParents<<<(2*p.host.n+127)/128,128>>>(p.device, b.device.slots, p.out, map >= 0 ? b.device.tokens[map] : nullptr);
    check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
    check(cudaEventRecord(timer.end));
#endif
    if (sources)
        check(cudaMemcpy(sources, b.device.slots, 2*p.host.n*sizeof(HaploIndex), cudaMemcpyDeviceToHost));
    if (map >= 0)
        check(cudaMemcpy(p.result, p.out, 2*p.host.n*sizeof(uintptr_t), cudaMemcpyDeviceToHost));
#ifdef SLIM_GPU_TIMING
    timer.report("parents");
#endif
    return map >= 0 ? p.result : nullptr;
}

namespace {
struct EditBuffers {
    EditBatch *host, *device;
    EditBuffers() {
        check(cudaMallocHost(&host, sizeof(EditBatch)));
        check(cudaMalloc(&device, sizeof(EditBatch)));
    }
    ~EditBuffers() { cudaFreeHost(host); cudaFree(device); }
};
EditBuffers &editBuffers() { static EditBuffers b; return b; }

// First mutation with position >= boundary. The caller uses position+1
// for insertion after an existing equal-position stack.
__device__ int cutAt(Range r, int boundary, const Entry *effects, const int *raw) {
    int lo = 0, hi = r.length;
    while (lo < hi) {
        int mid = (lo+hi)/2;
        if (effects[raw[r.start+mid]].position < boundary) lo = mid+1;
        else hi = mid;
    }
    return lo;
}

// One warp copies an ordered prefix and suffix, leaving a gap for a new ID.
__global__ void assemble(EditBatch *batch, const Batch data, const int *raw, int *out, int n, bool record, int map) {
    const Entry *effects = data.entries;
    int k = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (k >= n) return;
    int lane = threadIdx.x%32;
    GameteEdit e = batch->edits[k];
    if (map >= 0) {
        int source = data.slots[e.left.start];
        e.left = {data.maps[map][source].start,data.fullLength[map][source]};
        if (e.breakpoint >= 0)
            e.right = {data.maps[map][source^1].start,data.fullLength[map][source^1]};
    }
    int prefix = e.left.length, skip = 0;
    if (e.breakpoint >= 0) {
        prefix = cutAt(e.left, e.breakpoint, effects, raw);
        skip = cutAt(e.right, e.breakpoint, effects, raw);
    }
    int length = prefix+e.right.length-skip;
    if (map >= 0) {
        // Physical addresses are private. Only the order within a run is
        // observable, so warps can reserve their exact lengths independently.
        int offset = lane ? 0 : atomicAdd(&batch->used,length+(e.mutation >= 0));
        e.offset = __shfl_sync(0xffffffffu,offset,0);
    }
    int gap = length+1;
    if (e.mutation >= 0) {
        gap = e.breakpoint < 0 || e.position < e.breakpoint
            ? cutAt(e.left, e.position+1, effects, raw)
            : prefix+cutAt(e.right, e.position+1, effects, raw)-skip;
        if (!lane) out[e.offset+gap] = e.mutation;
    }
    if (!lane) {
        int previous = EditResult::empty;
        if (record && e.mutation >= 0) {
            // gap is just past the last inherited allele at this site.
            // Resolve on the transmitted strand, including a cut at the site.
            bool right = e.breakpoint >= 0 && e.position >= e.breakpoint;
            int end = right ? gap-prefix+skip : gap;
            const int *source = raw + (right ? e.right.start : e.left.start);
            if (end && effects[source[end-1]].position == e.position) {
                previous = source[end-1];
                if (end > 1 && effects[source[end-2]].position == e.position)
                    previous = EditResult::stacked;
            }
        }
        batch->results[k] = {length+(e.mutation >= 0), previous, e.offset};
    }
    for (int i=lane; i<length; i+=32) {
        int src = i<prefix ? e.left.start+i : e.right.start+skip+i-prefix;
        out[e.offset+i+(i>=gap)] = raw[src];
    }
}
}

EditBatch *editBatch() { return editBuffers().host; }
void buildGametes(int count, int ids, int base, bool audit, int parentMap, bool record, bool deviceInputs) {
    auto &b = editBuffers();
    if (deviceInputs && (base < 0 || audit)) std::abort();
    check(cudaMemcpy(b.device->edits, b.host->edits, count*sizeof(GameteEdit), cudaMemcpyHostToDevice));
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
    check(cudaEventRecord(timer.start));
#endif
#ifndef SLIM_GPU_TIMING
    // Queue the pinned parent upload before waiting for edit lengths.
    if (base >= 0 && !audit) {
        auto &parents = parentBuffers();
        parents.upload();
        if (deviceInputs) {
            const auto &data = buffers().device;
            check(cudaMemsetAsync(&b.device->used,0,sizeof(int)));
            chooseParents<<<(2*parents.host.n+127)/128,128>>>(parents.device,data.slots,parents.out,data.tokens[parentMap]);
            check(cudaGetLastError());
        }
    }
#endif
    int *out = base < 0 ? b.device->ids : tallyBuffers().resident+base;
    assemble<<<(count+7)/8,256>>>(b.device, buffers().device, tallyBuffers().resident, out, count, record, deviceInputs ? parentMap : -1);
    check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
    check(cudaEventRecord(timer.end));
#endif
    if (base < 0)
        check(cudaMemcpy(b.host->results, b.device->results, sizeof(b.host->results)+ids*sizeof(int), cudaMemcpyDeviceToHost));
    else {
        if (deviceInputs) {
            static_assert(offsetof(EditBatch, results) == offsetof(EditBatch, used)+sizeof(int),
                          "Allocation counter must precede edit results");
            check(cudaMemcpy(&b.host->used,&b.device->used,sizeof(int)+count*sizeof(EditResult),cudaMemcpyDeviceToHost));
        } else check(cudaMemcpy(b.host->results, b.device->results, count*sizeof(EditResult), cudaMemcpyDeviceToHost));
        if (audit) check(cudaMemcpy(b.host->ids, out, ids*sizeof(int), cudaMemcpyDeviceToHost));
#ifndef SLIM_GPU_TIMING
        else {
            auto &p = parentBuffers();
            if (!deviceInputs) {
                const auto &data = buffers().device;
                chooseParents<<<(2*p.host.n+127)/128,128>>>(p.device,data.slots,p.out,data.tokens[parentMap]);
                check(cudaGetLastError());
            }
            check(cudaMemcpyAsync(p.result, p.out, 2*p.host.n*sizeof(uintptr_t), cudaMemcpyDeviceToHost));
            p.resolving = true;
        }
#endif
    }
#ifdef SLIM_GPU_TIMING
    timer.report("edits");
#endif
}

namespace {
__global__ void gatherGametes(const WeightedRun *ranges, const int *raw, int *out, int count) {
    int k = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (k >= count) return;
    auto r = ranges[k];
    for (int i=threadIdx.x%32; i<r.length; i+=32)
        out[r.copies+i] = raw[r.start+i];
}
}

// Reuse tally staging between batches. The copies field holds a packed destination offset.
void readGametes(int count, int ids) {
    auto &b = tallyBuffers();
    int *src = b.resident+b.host->runs[0].start;
    if (count > 1) {
        src = editBuffers().device->ids;
        // Deep mutation stacks can gather while the tally prefix is live.
        auto *scratch = b.runs + Tally::maxRuns - count;
        check(cudaMemcpy(scratch, b.host->runs, count*sizeof(WeightedRun), cudaMemcpyHostToDevice));
        gatherGametes<<<(count+7)/8,256>>>(scratch, b.resident, src, count);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(b.host->ids, src, ids*sizeof(int), cudaMemcpyDeviceToHost));
}
#include "tree_sort.cuh"
#include "wf_simplify.cuh"
#include "window.cuh"
#include "wf_alias.cuh"
#include "wf_events.cuh"
#include "wf_loop.cuh"
#include "wf_records.cuh"
#include "wf_tracked.cuh"
#include "spatial.cuh"
#include "spatial_loop.cuh"
