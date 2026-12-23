// All lanes need the same boundary in an ordered parent. Narrow long
// ranges with one simultaneous comparison per lane, including ties.
__device__ int warpCut(Range r,int boundary,const Entry *entries,const int *raw) {
    int left=0, right=r.length;
    int lane=threadIdx.x%32;
    while (right-left>32) {
        int stride=1+(right-left-1)/32;
        unsigned offset=unsigned(lane+1)*stride-1;
        unsigned before=__ballot_sync(0xffffffffu,offset<unsigned(right-left) &&
                                      entries[raw[r.start+left+offset]].position<boundary);
        left+=__popc(before)*stride;
        right=left+min(right-left,stride-1);
    }
    return left+__popc(__ballot_sync(0xffffffffu,lane<right-left &&
                                     entries[raw[r.start+left+lane]].position<boundary));
}

// The same warp copies the entire interval and packs its selected IDs in
// increasing order. The ballot rank preserves order within each chunk.
__device__ void copyInterval(const Step *op,int first,int stop,int base,int &size,int &selected,WFRun run) {
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x%32;
    int *raw = op->arena.raw;
    if (run.selected==run.full || !run.selected) {
        // Purely selected and purely neutral ranges need no per-ID
        // lookups in the (potentially very large) mutation table.
        for (int k=first+lane;k<stop;k+=32) {
            int id=op->parentRaw[k];
            raw[base+size+(k-first)]=id;
            if (run.selected && raw!=op->arena.selected)
                op->arena.selected[base+selected+(k-first)]=id;
        }
        if (run.selected) selected+=stop-first;
        size+=stop-first;
        return;
    }
    for (int k=first;k<stop;k+=32) {
        int i = k+lane;
        int id = i<stop ? op->parentRaw[i] : -1;
        if (i<stop) raw[base+size+(i-first)] = id;
        bool keep = i<stop && op->entries[id].id>=0;
        unsigned mask = __ballot_sync(all,keep);
        if (keep) {
            int index = selected+__popc(mask & ((1u<<lane)-1));
            op->arena.selected[base+index] = id;
        }
        selected += __popc(mask);
    }
    size += stop-first;
}

// A negative start is the complement of an unchanged parental start.
// Edited runs in the new arena already have nonnegative addresses.
__global__ void inheritWhole(const Step *op,WFTotals *totals,int n) {
    int j=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (j>=n) return;
    WFRun run=op->children[j];
    // This pass sees every child after edit(), including unmodified
    // runs. Once the last neutral allele disappears, the next rebuild
    // can use one list again. Use the existing retirement fence.
    if (!lane && run.full!=run.selected) atomicExch(&totals->mixed,1);
    if (run.start>=0) return;
    int base=0;
    if (!lane) {
        base=atomicAdd(&totals->used,run.full);
        atomicMax(&totals->longest,run.full);
    }
    base=__shfl_sync(0xffffffffu,base,0);
    int size=0,selected=0;
    int start=~run.start;
    copyInterval(op,start,start+run.full,base,size,selected,run);
    if (!lane) op->children[j]={base,size,selected};
}

// Each changed gamete is an ordered stream of parental intervals and
// new IDs. A mutation at a breakpoint follows the stack from the right.
__global__ void edit(const Step *op,WFTotals *totals) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (i>=op->editCount) return;
    WFEdit e = op->edits[i];
    // A source-count draw can shift the RNG timeline without changing
    // the inherited run (including before the first child).
    if (!e.cuts && !e.mutations) return;
    const auto &arena = op->arena;
    const auto *parents = op->parents;
    const auto *entries = op->entries;
    const auto *cuts = op->cuts;
    const auto *added = op->added;
    int src = op->sources[e.child];
    int base = 0;
    if (!lane) {
        if (op->windowCuts && e.cuts) op->windowCuts[e.child] = e.cuts==1 ? cuts[e.cut] : -2;
        // A gamete visits each parent at most once at a given site.
        int capacity = parents[src].full+(e.cuts ? parents[src^1].full : 0)+e.mutations;
        base = atomicAdd(&totals->used,capacity);
    }
    base = __shfl_sync(0xffffffffu,base,0);
    int size = 0, selected = 0;
    int next = e.mutation, end = next+e.mutations;
    int left = 0;
    for (int k=0;k<=e.cuts;++k) {
        int right = k==e.cuts ? INT_MAX : cuts[e.cut+k];
        WFRun run = parents[src^(k&1)];
        Range r{run.start,run.full};
        int a = r.start+(k ? warpCut(r,left,entries,op->parentRaw) : 0);
        int stop = r.start+(k==e.cuts ? run.full : warpCut(r,right,entries,op->parentRaw));
        while (next<end && added[next].effect.position<right) {
            WFNew m = added[next];
            int pos = m.effect.position;
            int gap = r.start+warpCut(r,pos+1,entries,op->parentRaw);
            copyInterval(op,a,gap,base,size,selected,run);
            bool keep = m.effect.id>=0;
            if (!lane) {
                if (op->stacks) {
                    // Reference the immutable input until registry replay.
                    int begin = gap;
                    while (begin>a && entries[op->parentRaw[begin-1]].position==pos) --begin;
                    op->stacks[next] = {begin==gap ? -1 : op->parentRaw[gap-1],begin,gap-begin};
                }
                arena.raw[base+size] = m.id;
                if (keep && arena.selected!=arena.raw) arena.selected[base+selected] = m.id;
            }
            ++size;
            selected += keep;
            ++next;
            a = gap;
        }
        copyInterval(op,a,stop,base,size,selected,run);
        left = right;
    }
    if (!lane) {
        op->children[e.child] = {base,size,selected};
        atomicMax(&totals->longest,size);
    }
}
