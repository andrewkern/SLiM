#include <vector>
#include <cub/device/device_select.cuh>
namespace {
struct WFNode { int first, stop, incoming, head; };
struct Segment { int left, right, label, next; };
struct WFWork {
    WFNode *nodes;
    WFEdge *edges, *result;
    int *next, *order, *sizes;
    uint8_t *flags;
    Segment *segments;
    WFMutation *mut;
    int capacity;
};
struct KeepEdge {
    __host__ __device__ bool operator()(const WFEdge &e) const { return e.parent >= 0; }
};
struct WFStorage {
    void *scratch = nullptr;
    size_t bytes = 0;
    WFWork w{};
    int capacity = 0;
    void release() {
        cudaFree(scratch);
        cudaFree(w.nodes); cudaFree(w.edges); cudaFree(w.result);
        cudaFree(w.next); cudaFree(w.order); cudaFree(w.sizes);
        cudaFree(w.flags); cudaFree(w.segments); cudaFree(w.mut);
    }
    ~WFStorage() { release(); }
    void reserve(int n) {
        if (capacity >= n) return;
        if (capacity) release();
        capacity = n+n/4;
        w.capacity = 2*capacity;
        check(cudaMalloc(&w.nodes, capacity*sizeof(WFNode)));
        check(cudaMalloc(&w.flags, capacity));
        check(cudaMalloc(&w.edges, w.capacity*sizeof(WFEdge)));
        check(cudaMalloc(&w.result, w.capacity*sizeof(WFEdge)));
        scratch = nullptr;
        check(cub::DeviceSelect::If(scratch,bytes,w.edges,w.result,w.sizes,w.capacity,KeepEdge{}));
        check(cudaMalloc(&scratch,bytes));
        check(cudaMalloc(&w.next, capacity*sizeof(int)));
        check(cudaMalloc(&w.order, capacity*sizeof(int)));
        check(cudaMalloc(&w.sizes, 3*sizeof(int)));
        check(cudaMalloc(&w.segments, w.capacity*sizeof(Segment)));
        check(cudaMalloc(&w.mut, capacity*sizeof(WFMutation)));
    }
};

__global__ void wfIndex(WFWork w, int count) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    WFEdge e = w.edges[i];
    if (!i || w.edges[i-1].parent != e.parent) w.nodes[e.parent].first = i;
    if (i+1 == count || w.edges[i+1].parent != e.parent) w.nodes[e.parent].stop = i+1;
    w.next[i] = atomicExch(&w.nodes[e.child].incoming, i);
}

// Return the descendant carrying ancestry here and the next change point.
// Samples carry their own label over the entire chromosome, even in gaps.
__device__ int wfLabel(WFWork w, int node, int x, int &end) {
    if (w.flags[node] & 1) return node;
    for (int j=w.nodes[node].head; j>=0; ) {
        Segment seg = w.segments[j];
        if (seg.left > x) { end = min(end,seg.left); break; }
        if (x < seg.right) { end = min(end,seg.right); return seg.label; }
        j = seg.next;
    }
    return -1;
}

__device__ int wfContribution(WFWork w, WFEdge e, int x, int &end) {
    if (x < e.left) { end = min(end,e.left); return -1; }
    if (x >= e.right) return -1;
    end = min(end,e.right);
    return wfLabel(w,e.child,x,end);
}

// One independent sweep per parent. Levels form a topological schedule,
// so all child labels are final before a parent reads them.
__global__ void wfMerge(WFWork w, int start, int count, int length) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    int p = w.order[start+i];
    WFNode node = w.nodes[p];
    int tail = -1;
    for (int x=0; x<length; ) {
        int end = length, contributions = 0, label = -1;
        for (int j=node.first; j<node.stop; ++j) {
            int c = wfContribution(w,w.edges[j],x,end);
            if (c >= 0) { ++contributions; label = c; }
        }
        bool root = true;
        for (int j=node.incoming; j>=0; j=w.next[j]) {
            WFEdge e = w.edges[j];
            if (x < e.left) end = min(end,e.left);
            else if (x < e.right) { root = false; end = min(end,e.right); }
        }
        if (contributions && (contributions > 1 || w.flags[p] || root)) {
            // tskit flushes retained unary input roots separately from
            // ordinary edges. Preserve this boundary during squashing.
            bool rootOnly = root && contributions == 1 && !w.flags[p];
            for (int j=node.first; j<node.stop; ++j) {
                int bound = end;
                int c = wfContribution(w,w.edges[j],x,bound);
                if (c < 0) continue;
                int k = atomicAdd(w.sizes,1);
                if (k >= w.capacity) { atomicExch(w.sizes+2,1); return; }
                w.result[k] = {x, rootOnly ? -end : end, p, c};
            }
            label = p;
        }
        if (label >= 0 && !(w.flags[p]&1)) {
            if (tail >= 0 && w.segments[tail].label == label && w.segments[tail].right == x)
                w.segments[tail].right = end;
            else {
                int k = atomicAdd(w.sizes+1,1);
                if (k >= w.capacity) { atomicExch(w.sizes+2,1); return; }
                w.segments[k] = {x,end,label,-1};
                if (tail < 0) w.nodes[p].head = k;
                else w.segments[tail].next = k;
                tail = k;
            }
        }
        x = end;
    }
}

__global__ void wfMapMutations(WFWork w, int count, int length) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) {
        auto m = w.mut[i];
        w.mut[i].node = wfLabel(w,m.node,m.position,length);
    }
}

// The input follows original site ID order. A stable position sort
// preserves tskit's ordering among distinct sites with equal positions.
__global__ void wfSiteKeys(const WFMutation *mapped, int *order, uint64_t *keys, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    order[i] = i;
    keys[i] = mapped[i].node < 0 ? UINT32_MAX : uint32_t(mapped[i].position);
}

__global__ void wfSortKeys(WFWork w, int *order, uint64_t *keys, int n, int pass) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    if (pass == 0) {
        order[i] = i;
        keys[i] = w.result[i].left;
    } else {
        WFEdge e = w.result[order[i]];
        keys[i] = (uint64_t(w.nodes[e.parent].first)<<32) | uint32_t(e.child);
    }
}
// Squash runs of contiguous intervals without joining input-root edges
// to ordinary coalescences. Only the first thread in each run walks it.
__device__ bool adjacent(WFEdge a, WFEdge b) {
    return a.parent == b.parent && a.child == b.child &&
           (a.right < 0) == (b.right < 0) && abs(a.right) == b.left;
}
__global__ void wfSquash(WFWork w, const int *order, int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    WFEdge e = w.result[order[i]];
    if (i && adjacent(w.result[order[i-1]], e)) {
        w.edges[i].parent = -1;
        return;
    }
    for (int j=i+1; j<n; ++j) {
        WFEdge next = w.result[order[j]];
        if (!adjacent(e,next)) break;
        e.right = next.right;
    }
    e.right = abs(e.right);
    w.edges[i] = e;
}
}

bool simplifyWF(int n, int length, const uint8_t *flags, int count, WFEdge *edges,
                int &output, int mutations, WFMutation *sites, int *siteOrder) {
    // Edges arrive sorted by parent time. Count dependency levels in a
    // single pass, including cross-generation links from prior simplification.
    std::vector<int> level(n), order, offsets(2);
    for (int i=0; i<count; ++i) {
        auto e = edges[i];
        level[e.parent] = std::max(level[e.parent],level[e.child]+1);
        if (i+1 == count || edges[i+1].parent != e.parent) {
            int depth = level[e.parent];
            if (depth > 2048) return false;
            if (int(offsets.size()) <= depth+1) offsets.resize(depth+2);
            ++offsets[depth+1];
        }
    }
    for (size_t i=1; i<offsets.size(); ++i) offsets[i] += offsets[i-1];
    order.resize(offsets.back());
    auto cursor = offsets;
    for (int i=0; i<count; ++i)
        if (!i || edges[i-1].parent != edges[i].parent)
            order[cursor[level[edges[i].parent]]++] = edges[i].parent;
    static WFStorage storage;
    storage.reserve(std::max(n,std::max(count,mutations)));
    WFWork w = storage.w;
    check(cudaMemset(w.nodes,0xff,n*sizeof(WFNode)));
    check(cudaMemset(w.sizes,0,3*sizeof(int)));
    check(cudaMemcpy(w.flags,flags,n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(w.edges,edges,count*sizeof(WFEdge),cudaMemcpyHostToDevice));
    check(cudaMemcpy(w.order,order.data(),order.size()*sizeof(int),cudaMemcpyHostToDevice));
    if (mutations) check(cudaMemcpy(w.mut,sites,mutations*sizeof(WFMutation),cudaMemcpyHostToDevice));
    wfIndex<<<(count+255)/256,256>>>(w,count);
    for (size_t i=1; i+1<offsets.size(); ++i) {
        int amount = offsets[i+1]-offsets[i];
        if (amount) wfMerge<<<(amount+127)/128,128>>>(w,offsets[i],amount,length);
    }
    if (mutations) wfMapMutations<<<(mutations+255)/256,256>>>(w,mutations,length);
    check(cudaGetLastError());
    int sizes[3];
    check(cudaMemcpy(sizes,w.sizes,sizeof(sizes),cudaMemcpyDeviceToHost));
    output = sizes[0];
    if (sizes[2] || !output) return false;
    auto &sort = edgeWorkspace();
    sort.reserve(siteOrder ? std::max(output,mutations) : output);
    int *ids = sort.a, *next = sort.b;
    for (int pass=0; pass<2; ++pass) {
        wfSortKeys<<<(output+255)/256,256>>>(w,ids,sort.keys,output,pass);
        size_t bytes = sort.bytes;
        check(cub::DeviceRadixSort::SortPairs(sort.scratch,bytes,sort.keys,sort.sorted,ids,next,output));
        std::swap(ids,next);
    }
    wfSquash<<<(output+255)/256,256>>>(w,ids,output);
    check(cudaGetLastError());
    size_t bytes = storage.bytes;
    check(cub::DeviceSelect::If(storage.scratch,bytes,w.edges,w.result,w.sizes,output,KeepEdge{}));
    check(cudaMemcpy(&output,w.sizes,sizeof(int),cudaMemcpyDeviceToHost));
    if (output > count) return false;
    if (siteOrder) {
        wfSiteKeys<<<(mutations+255)/256,256>>>(w.mut,sort.a,sort.keys,mutations);
        check(cudaGetLastError());
        size_t temp = sort.bytes;
        check(cub::DeviceRadixSort::SortPairs(sort.scratch,temp,sort.keys,sort.sorted,
                                              sort.a,sort.b,mutations,0,32));
        check(cudaMemcpy(siteOrder,sort.b,mutations*sizeof(int),cudaMemcpyDeviceToHost));
    }
    check(cudaMemcpy(edges,w.result,output*sizeof(WFEdge),cudaMemcpyDeviceToHost));
    if (mutations) check(cudaMemcpy(sites,w.mut,mutations*sizeof(WFMutation),cudaMemcpyDeviceToHost));
    return true;
}
