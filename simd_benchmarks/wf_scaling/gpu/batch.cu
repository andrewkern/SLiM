#include "batch.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstddef>

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

// Preserve SLiM's serial multiplication order within each individual.
// When both lists reach a stack, process the entire left group in order,
// then the unmatched entries on the right. Equal coordinates alone do not
// imply that the mutation is homozygous.
__global__ void fitness(const Batch *data, int n, int runs, const int *list, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double w = data->initial[i];
    for (int r = 0; r < runs; ++r) {
        Pair p = data->pairs[r*n+i];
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

const double *runBatch(int n, int runs, int entries, int ids, int offset) {
    auto &b = buffers();
    check(cudaMemcpy(b.device->initial, b.host->initial, n*sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.device->pairs, b.host->pairs, n*runs*sizeof(Pair), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.resident+offset, b.host->ids, ids*sizeof(int), cudaMemcpyHostToDevice));
    check(cudaMemcpy(b.device->entries, b.host->entries, entries*sizeof(Entry), cudaMemcpyHostToDevice));
    fitness<<<(n+127)/128,128>>>(b.device, n, runs, b.resident, b.out);
    check(cudaGetLastError());
    check(cudaMemcpy(b.result, b.out, n*sizeof(double), cudaMemcpyDeviceToHost));
    return b.result;
}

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
    if (runs) {
        tally<<<(runs+7)/8,256>>>(b.runs, b.resident, runs, b.counts);
        check(cudaGetLastError());
    }
    check(cudaMemcpy(b.host->counts, b.counts, entries*sizeof(int), cudaMemcpyDeviceToHost));
}
