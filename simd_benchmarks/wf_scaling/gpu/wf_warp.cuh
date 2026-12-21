// Deep WF frontiers have few parents but long lists of ancestry segments.
// Let a warp sweep one parent, advancing each child cursor monotonically.
// Wider families use the unrestricted sweep. All lanes agree on x and on
// the output segment for the next ancestor.
__device__ int wfMinimum(int end) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu,end);
#else
    for (int i=16;i;i/=2) end = min(end,__shfl_xor_sync(0xffffffffu,end,i));
    return end;
#endif
}
// Stage a parent's output so the warp allocates a consecutive chunk at
// a time. Successive segment loads by the next ancestor often share L1.
__device__ bool wfStoreSegments(WFWork w,int p,int &tail,int &size,Segment seg) {
    int lane = threadIdx.x%32;
    int k = !lane ? atomicAdd(w.sizes+1,size) : 0;
    k = __shfl_sync(0xffffffffu,k,0);
    if (k>w.capacity-size) {
        if (!lane) atomicExch(w.sizes+2,1);
        return false;
    }
    if (!lane) {
        if (tail<0) w.nodes[p].head = k;
        else w.segments[tail].next = k;
        tail = k+size-1;
    }
    if (lane<size) {
        seg.next = lane+1<size ? k+lane+1 : -1;
        w.segments[k+lane] = seg;
    }
    __syncwarp();
    size = 0;
    return true;
}
__device__ bool wfStoreEdges(WFWork w,WFEdge *buffer,int &size) {
    int lane = threadIdx.x%32;
    int k = !lane ? atomicAdd(w.sizes,size) : 0;
    k = __shfl_sync(0xffffffffu,k,0);
    if (k>w.capacity-size) {
        if (!lane) atomicExch(w.sizes+2,1);
        return false;
    }
    __syncwarp();
    for (int i=lane;i<size;i+=32) w.result[k+i] = buffer[i];
    __syncwarp();
    size = 0;
    return true;
}
__device__ void wfWarpSweep(WFWork w,int p,int length) {
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x%32;
    WFNode node = w.nodes[p];
    if (node.stop-node.first>32) {
        if (!lane) wfSweep(w,p,length);
        return;
    }
    int index = node.first+lane;
    WFEdge edge = index<node.stop ? w.edges[index] : WFEdge{0,0,0,-1};
    bool sample = edge.child>=0 && (w.flags[edge.child]&1);
    int cursor = edge.child>=0 && !sample ? w.nodes[edge.child].head : -1;
    Segment current{};
    if (cursor>=0) current = w.segments[cursor];
    bool root = false;
    int rootEnd = 0, tail = -1, previous = -1;
    int flags = w.flags[p];
    int edgeCount = 0, segCount = 0, start = 0;
    Segment output{};
    __shared__ WFEdge storage[4][64];
    WFEdge *buffer = storage[threadIdx.x/32];
    for (int x=0;x<length;) {
        int end = length, label = -1;
        if (x<edge.left) end = edge.left;
        else if (x<edge.right) {
            end = edge.right;
            if (sample) label = edge.child;
            else {
                while (cursor>=0 && current.right<=x) {
                    cursor = current.next;
                    if (cursor>=0) current = w.segments[cursor];
                }
                if (cursor>=0) {
                    if (x<current.left) end = min(end,current.left);
                    else {
                        end = min(end,current.right);
                        label = current.label;
                    }
                }
            }
        }
        unsigned active = __ballot_sync(all,label>=0);
        int count = __popc(active);
        bool unary = count==1 && !flags;
        if (unary && x>=rootEnd) {
            root = true;
            rootEnd = length;
            if (!lane) {
                for (int j=node.incoming;j>=0;j=w.next[j]) {
                    WFEdge incoming = w.edges[j];
                    if (x<incoming.left) rootEnd = min(rootEnd,incoming.left);
                    else if (x<incoming.right) { root = false; rootEnd = min(rootEnd,incoming.right); }
                }
            }
            root = __shfl_sync(all,int(root),0);
            rootEnd = __shfl_sync(all,rootEnd,0);
        }
        end = wfMinimum(unary ? min(end,rootEnd) : end);
        int ancestor = -1;
        if (count && (!unary || root)) {
            if (label>=0) {
                int rank = __popc(active & ((1u<<lane)-1));
                buffer[edgeCount+rank] = {x,unary ? -end : end,p,label};
            }
            edgeCount += count;
            if (edgeCount>=32 && !wfStoreEdges(w,buffer,edgeCount)) return;
            ancestor = p;
        } else if (unary) ancestor = __shfl_sync(all,label,__ffs(active)-1);
        if (previous!=ancestor && !(flags&1)) {
            if (previous>=0) {
                if (lane==segCount) output = {start,x,previous,-1};
                if (++segCount==32 && !wfStoreSegments(w,p,tail,segCount,output)) return;
            }
            start = x;
        }
        previous = ancestor;
        x = end;
    }
    if (previous>=0 && !(flags&1)) {
        if (lane==segCount) output = {start,length,previous,-1};
        ++segCount;
    }
    if (segCount && !wfStoreSegments(w,p,tail,segCount,output)) return;
    if (edgeCount) wfStoreEdges(w,buffer,edgeCount);
}

__global__ void wfWarpAdvance(WFWork w,int n,int depth,int length) {
    int count = w.counts[depth];
    int *current = w.order+(depth&1)*n;
    int *next = w.order+((depth+1)&1)*n;
    for (int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;i<count;i+=blockDim.x*gridDim.x/32) {
        int p = current[i];
        wfWarpSweep(w,p,length);
        if (threadIdx.x%32==0) {
            for (int j=w.nodes[p].incoming;j>=0;j=w.next[j]) {
                int parent = w.edges[j].parent;
                if (atomicSub(w.pending+parent,1)==1)
                    next[atomicAdd(w.counts+depth+1,1)] = parent;
            }
        }
    }
}
