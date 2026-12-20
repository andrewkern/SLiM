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
__global__ void selectIDs(Batch *data, const int *raw, int *selected, int n, int patchCount) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (!lane && i < patchCount) {
        Patch patch = data->patches[i];
        data->slots[patch.child] = patch.slot;
    }
    if (i >= n) return;
    Range r = data->ranges[i];
    int count = 0;
    for (int j=0; j<r.length; j+=32) {
        int id = j+lane < r.length ? raw[r.start+j+lane] : -1;
        bool keep = id >= 0 && data->entries[id].id >= 0;
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (keep) selected[r.start+count+__popc(mask & ((1u << lane)-1))] = id;
        count += __popc(mask);
    }
    if (!lane) data->ranges[i].length = count;
}

// Preserve SLiM's serial multiplication order within each individual.
// When both lists reach a stack, process the entire left group in order,
// then the unmatched entries on the right. Equal coordinates alone do not
// imply that the mutation is homozygous.
template<bool filtered, bool mapped=false, bool tokens=false>
__global__ void fitness(Batch *data, int n, int runs, const int *list, double *out, int map) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double w = data->initial[i];
    for (int r = 0; r < runs; ++r) {
        Pair p;
        if (filtered) {
            for (int side=0; side<2; ++side) {
                int j = 2*i+side;
                unsigned slot = data->slots[j];
                Range range;
                if (mapped) {
                    range = slot & 0x8000u ? data->ranges[slot & 0x7fffu] : data->maps[1-map][slot];
                    data->maps[map][j] = range;
                    if (tokens)
                        data->tokens[map][j] = slot & 0x8000u ? data->fresh[slot & 0x7fffu] : data->tokens[1-map][slot];
                } else range = data->ranges[slot];
                p.start[side] = range.start;
                p.end[side] = range.start+range.length;
            }
        } else p = data->pairs[r*n+i];
        int a = p.start[0], b = p.start[1];
        while (a < p.end[0] && b < p.end[1]) {
            Entry x = data->entries[list[a]], y = data->entries[list[b]];
            if (x.position != y.position) {
                bool first = x.position < y.position;
                w = __dmul_rn(w, first ? x.het : y.het);
                a += first;
                b += !first;
                continue;
            }
            int a0 = a, b0 = b;
            do {
                Entry m = data->entries[list[a]];
                bool match = false;
                for (int j=b0; j<p.end[1] && data->entries[list[j]].position == x.position; ++j)
                    if (data->entries[list[j]].id == m.id) { match = true; break; }
                w = __dmul_rn(w, match ? m.hom : m.het);
            } while (++a < p.end[0] && data->entries[list[a]].position == x.position);
            do {
                Entry m = data->entries[list[b]];
                bool match = false;
                for (int j=a0; j<a; ++j)
                    if (data->entries[list[j]].id == m.id) { match = true; break; }
                if (!match) w = __dmul_rn(w, m.het);
            } while (++b < p.end[1] && data->entries[list[b]].position == x.position);
        }
        while (a < p.end[0]) w = __dmul_rn(w, data->entries[list[a++]].het);
        while (b < p.end[1]) w = __dmul_rn(w, data->entries[list[b++]].het);
    }
    out[i] = w;
}

namespace {
struct Buffers {
    Batch *host, *device;
    double *out, *result;
    int *resident;
    Buffers() {
        check(cudaMalloc(&resident, arenaSize*sizeof(int)));
        check(cudaMallocHost(&host, sizeof(Batch)));
        check(cudaMalloc(&device, sizeof(Batch)));
        check(cudaMalloc(&out, Batch::maxN*sizeof(double)));
        check(cudaMallocHost(&result, Batch::maxN*sizeof(double)));
    }
    ~Buffers() {
        cudaFreeHost(host); cudaFree(device); cudaFree(out); cudaFreeHost(result); cudaFree(resident);
    }
};
Buffers &buffers() { static Buffers b; return b; }
}

Batch *getBatch() { return buffers().host; }

// One warp per distinct run. Each ID contributes the run's multiplicity.
__global__ void tally(const WeightedRun *runs, const int *ids, int n, int *counts) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    WeightedRun run = runs[i];
    for (int j = threadIdx.x % 32; j < run.length; j += 32)
        atomicAdd(counts + ids[run.start+j], run.copies);
}

namespace {
struct TallyBuffers {
    Tally *host;
    WeightedRun *runs;
    int *resident, *counts;
    TallyBuffers() {
        check(cudaMallocHost(&host, sizeof(Tally)));
        check(cudaMalloc(&runs, sizeof(host->runs)));
        check(cudaMalloc(&resident, arenaSize*sizeof(int)));
        check(cudaMalloc(&counts, sizeof(host->counts)));
    }
    ~TallyBuffers() {
        cudaFreeHost(host); cudaFree(runs); cudaFree(resident); cudaFree(counts);
    }
};
TallyBuffers &tallyBuffers() { static TallyBuffers b; return b; }
}

Tally *getTally() { return tallyBuffers().host; }

void runTally(int runs, int entries, int offset, int ids) {
    auto &b = tallyBuffers();
    check(cudaMemset(b.counts, 0, entries*sizeof(int)));
    check(cudaMemcpy(b.runs, b.host->runs, runs*sizeof(WeightedRun), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.resident+offset, b.host->ids, ids*sizeof(int), cudaMemcpyHostToDevice));
#ifdef SLIM_GPU_TIMING
    static KernelTimer timer;
#endif
    if (runs) {
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(timer.start));
#endif
        tally<<<(runs+7)/8,256>>>(b.runs, b.resident, runs, b.counts);
        check(cudaGetLastError());
#ifdef SLIM_GPU_TIMING
        check(cudaEventRecord(timer.end));
#endif
    }
    check(cudaMemcpy(b.host->counts, b.counts, entries*sizeof(int), cudaMemcpyDeviceToHost));
#ifdef SLIM_GPU_TIMING
    if (runs) timer.report("tally");
#endif
}

const double *runBatch(int n, int runs, int entries, int ids, int offset, int filteredRuns, int map, bool tokens, int patchCount) {
    auto &b = buffers();
    check(cudaMemcpy(b.device->initial, b.host->initial, n*sizeof(double), cudaMemcpyHostToDevice));
    if (filteredRuns >= 0) {
        if (tokens && map >= 0)
            check(cudaMemcpy(b.device->fresh, b.host->fresh, filteredRuns*sizeof(uintptr_t), cudaMemcpyHostToDevice));
        if (patchCount >= 0)
            check(cudaMemcpy(b.device->patches, b.host->patches, patchCount*sizeof(Patch), cudaMemcpyHostToDevice));
        else check(cudaMemcpy(b.device->slots, b.host->slots, 2*n*sizeof(uint16_t), cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.device->ranges, b.host->ranges, filteredRuns*sizeof(Range), cudaMemcpyHostToDevice));
        if (ids) check(cudaMemcpy(tallyBuffers().resident+offset, b.host->ids, ids*sizeof(int), cudaMemcpyHostToDevice));
    } else {
        check(cudaMemcpy(b.device->pairs, b.host->pairs, n*runs*sizeof(Pair), cudaMemcpyHostToDevice));
        check(cudaMemcpy(b.resident+offset, b.host->ids, ids*sizeof(int), cudaMemcpyHostToDevice));
    }
    check(cudaMemcpy(b.device->entries, b.host->entries, entries*sizeof(Entry), cudaMemcpyHostToDevice));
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
            fitness<true,true,true><<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out, map);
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
    check(cudaMemcpy(b.result, b.out, n*sizeof(double), cudaMemcpyDeviceToHost));
#ifdef SLIM_GPU_TIMING
    timer.report("fitness");
    if (filteredRuns >= 0) filtering.report("filter");
#endif
    return b.result;
}

// Independently check each inherited range against the CPU's full run in
// the tally arena. Reuse scratch space only after the batch has finished.
__global__ void auditMap(Batch *data, int map, const int *raw, const int *selected, int *error) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*Batch::maxN) return;
    Range full = data->ranges[j], got = data->maps[map][j];
    int count = 0;
    for (int i=0; i<full.length; ++i) {
        int id = raw[full.start+i];
        if (data->entries[id].id < 0) continue;
        if (count >= got.length || selected[got.start+count] != id) {
            atomicMin(error, j); return;
        }
        ++count;
    }
    if (got.length != count) atomicMin(error, j);
}

void verifyMap(int map, const Range *ranges) {
    auto &b = buffers();
    int error = 2*Batch::maxN;
    check(cudaMemcpy(b.device->ranges, ranges, sizeof(Batch::ranges), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.device->ids, &error, sizeof(int), cudaMemcpyHostToDevice));
    auditMap<<<(2*Batch::maxN+127)/128,128>>>(b.device, map, tallyBuffers().resident, b.resident, b.device->ids);
    check(cudaGetLastError());
    check(cudaMemcpy(&error, b.device->ids, sizeof(int), cudaMemcpyDeviceToHost));
    if (error != 2*Batch::maxN) {
        fprintf(stderr, "Inherited list mismatch at haplosome %d\n", error);
        std::abort();
    }
}

namespace {
struct ParentBuffers {
    ParentDraws *host, *device;
    uintptr_t *result, *out;
    ParentBuffers() {
        check(cudaMallocHost(&result, 2*Batch::maxN*sizeof(uintptr_t)));
        check(cudaMalloc(&out, 2*Batch::maxN*sizeof(uintptr_t)));
        check(cudaMallocHost(&host, sizeof(ParentDraws)));
        check(cudaMalloc(&device, sizeof(ParentDraws)));
    }
    ~ParentBuffers() { cudaFreeHost(result); cudaFree(out); cudaFreeHost(host); cudaFree(device); }
};
ParentBuffers &parentBuffers() { static ParentBuffers b; return b; }

// GSL's KNUTH_CONVENTION. Each row of the inheritance matrix selects
// one of two parental indices and one strand.
__global__ void chooseParents(const ParentDraws *p, uint16_t *slots, uintptr_t *out, const uintptr_t *runs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= 2*Batch::maxN) return;
    double u = p->uniform[j];
    int c = int(u*Batch::maxN);
    int parent = u < p->threshold[c] ? c : int(p->alias[c]);
    int source = 2*parent + (p->flags[j] & 1);
    slots[j] = source;
    if (runs) out[j] = runs[source];
}
}

ParentDraws *parentDraws() { return parentBuffers().host; }
const uintptr_t *resolveParents(uint16_t *sources, int map) {
    auto &p = parentBuffers();
    auto &b = buffers();
    check(cudaMemcpy(p.device, p.host, sizeof(ParentDraws), cudaMemcpyHostToDevice));
    chooseParents<<<(2*Batch::maxN+127)/128,128>>>(p.device, b.device->slots, p.out, map >= 0 ? b.device->tokens[map] : nullptr);
    check(cudaGetLastError());
    if (sources)
        check(cudaMemcpy(sources, b.device->slots, sizeof(Batch::slots), cudaMemcpyDeviceToHost));
    if (map < 0) return nullptr;
    check(cudaMemcpy(p.result, p.out, 2*Batch::maxN*sizeof(uintptr_t), cudaMemcpyDeviceToHost));
    return p.result;
}
