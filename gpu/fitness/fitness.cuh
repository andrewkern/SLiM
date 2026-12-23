// Keep order within each list, including equal-position stacks. Output
// intervals reuse the full list offsets, so different warps never overlap.
__device__ int filterRange(const Entry *entries,const int *raw,int *selected,Range r,int lane) {
    int count = 0;
    for (int j=0; j<r.length; j+=32) {
        int id = j+lane < r.length ? raw[r.start+j+lane] : -1;
        bool keep = id >= 0 && entries[id].id >= 0;
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (keep) selected[r.start+count+__popc(mask & ((1u << lane)-1))] = id;
        count += __popc(mask);
    }
    return count;
}

__global__ void selectIDs(Batch data, const int *raw, int *selected, int n, int patchCount) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (!lane && i < patchCount) {
        Patch patch = data.patches[i];
        data.slots[patch.child] = patch.slot;
    }
    if (i >= n) return;
    Range r = data.ranges[i];
    int count=filterRange(data.entries,raw,selected,r,lane);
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

template<bool filtered, bool mapped=false, bool tokens=false, bool indexed=true>
__global__ void fitness(Batch data, int n, int runs, const int *list, double *out, int map, bool direct=false) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double w = direct ? 1.0 : data.initial[i];
    for (int r = 0; r < runs; ++r) {
        Pair p;
        if (filtered) {
            for (int side=0; side<2; ++side) {
                int j = 2*i+side;
                unsigned slot = indexed ? data.slots[j] : j;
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

// Allocate a separate, transient snapshot. This must never invalidate
// an existing inheritance map, even when the batch declines.
bool snapshotFitness(int n,double *values,int entries,const Entry *table,const Range *ranges,int used,const int *ids) {
    Batch view{};
    int *raw, *selected;
    double *out;
    auto prepare=[&](void *memory) {
        GPUBufferLayout layout(memory);
        layout.take(view.initial,n);
        layout.take(view.entries,entries);
        layout.take(view.ranges,2*n);
        layout.take(view.freshLength,2*n);
        layout.take(raw,used);
        layout.take(selected,used);
        layout.take(out,n);
        return layout.bytes;
    };
    size_t bytes=prepare(nullptr);
    void *memory=nullptr;
    cudaError_t status=cudaMalloc(&memory,bytes);
    if (status==cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    check(status);
    prepare(memory);
    check(cudaMemcpy(view.initial,values,n*sizeof(double),cudaMemcpyHostToDevice));
    if (entries) check(cudaMemcpy(view.entries,table,entries*sizeof(Entry),cudaMemcpyHostToDevice));
    check(cudaMemcpy(view.ranges,ranges,2*n*sizeof(Range),cudaMemcpyHostToDevice));
    check(cudaMemcpy(raw,ids,used*sizeof(int),cudaMemcpyHostToDevice));
    selectIDs<<<(2*n+7)/8,256>>>(view,raw,selected,2*n,0);
    fitness<true,false,false,false><<<(n+127)/128,128>>>(view,n,1,selected,out,-1);
    check(cudaMemcpy(values,out,n*sizeof(double),cudaMemcpyDeviceToHost));
    check(cudaFree(memory));
    return true;
}

namespace {
// A resident run normally needs only a small subset of the host seed
// arrays, once. Avoid pinning more than a hundred MB of unused pages.
// The regular streaming path keeps its asynchronous pinned buffers.
template<class T> struct SeedInput {
    bool pinned = !slim_gpu::runtime.use("SLIM_GPU_LOOP");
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
    bool pinned = !slim_gpu::runtime.use("SLIM_GPU_LOOP");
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
    static bool striped = slim_gpu::runtime.use("SLIM_GPU_STRIPED");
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
