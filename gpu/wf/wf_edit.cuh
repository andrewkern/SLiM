// The same warp copies the entire interval and packs its selected IDs in
// increasing order. The ballot rank preserves order within each chunk.
__device__ void copyInterval(const Step *op,int first,int stop,int base,int &size,int &selected) {
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x%32;
    int *raw = op->arena.raw;
    for (int k=first;k<stop;k+=32) {
        int i = k+lane;
        int id = i<stop ? raw[i] : -1;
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

// Each changed gamete is an ordered stream of parental intervals and
// new IDs. A mutation at a breakpoint follows the stack from the right.
__global__ void edit(const Step *op,WFTotals *totals) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32, lane = threadIdx.x%32;
    if (i>=op->editCount) return;
    WFEdit e = op->edits[i];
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
        int a = r.start+(k ? cutAt(r,left,entries,arena.raw) : 0);
        int stop = r.start+(k==e.cuts ? run.full : cutAt(r,right,entries,arena.raw));
        while (next<end && added[next].effect.position<right) {
            WFNew m = added[next];
            int pos = m.effect.position;
            int gap = r.start+cutAt(r,pos+1,entries,arena.raw);
            copyInterval(op,a,gap,base,size,selected);
            bool keep = m.effect.id>=0;
            if (!lane) {
                if (op->stacks) {
                    // Reference the immutable input until registry replay.
                    int begin = gap;
                    while (begin>a && entries[arena.raw[begin-1]].position==pos) --begin;
                    op->stacks[next] = {begin==gap ? -1 : arena.raw[gap-1],begin,gap-begin};
                }
                arena.raw[base+size] = m.id;
                if (keep) arena.selected[base+selected] = m.id;
            }
            ++size;
            selected += keep;
            ++next;
            a = gap;
        }
        copyInterval(op,a,stop,base,size,selected);
        left = right;
    }
    if (!lane) {
        op->children[e.child] = {base,size,selected};
        atomicMax(&totals->longest,size);
    }
}
