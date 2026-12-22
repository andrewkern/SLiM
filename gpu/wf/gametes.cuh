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
