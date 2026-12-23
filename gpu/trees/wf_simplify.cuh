#include <vector>
#include <cub/device/device_select.cuh>
namespace {
struct WFNode { int first, stop, incoming, head; };
struct Segment { int left, right, label, next; };
constexpr int maxDepth = 2048;
struct WFWork {
    WFNode *nodes;
    WFEdge *edges, *result;
    int *next, *order, *sizes, *pending, *counts, *covered;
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
        cudaFree(w.pending); cudaFree(w.counts); cudaFree(w.covered);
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
        check(cudaMalloc(&w.order, 2*capacity*sizeof(int)));
        check(cudaMalloc(&w.pending, capacity*sizeof(int)));
        check(cudaMalloc(&w.covered, capacity*sizeof(int)));
        check(cudaMalloc(&w.counts, (maxDepth+1)*sizeof(int)));
        check(cudaMalloc(&w.sizes, 3*sizeof(int)));
        check(cudaMalloc(&w.segments, w.capacity*sizeof(Segment)));
        check(cudaMalloc(&w.mut, capacity*sizeof(WFMutation)));
    }
};

// Spatial inputs already have integer coordinates and ordered row IDs.
// Gather and index them directly, avoiding a round trip through double columns.
template<bool gather>
__global__ void wfIndex(WFWork w,int count,const WFEdge *rows,const int *order) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    auto row = [&](int j) { return rows[gather ? order[j] : j]; };
    WFEdge e = row(i);
    if (gather) w.edges[i] = e;
    if (!i || row(i-1).parent!=e.parent) w.nodes[e.parent].first = i;
    if (i+1==count || row(i+1).parent!=e.parent) w.nodes[e.parent].stop = i+1;
    w.next[i] = atomicExch(&w.nodes[e.child].incoming, i);
    // Parent intervals of one child are disjoint. If their lengths sum
    // to the chromosome length, this child can never be an input root.
    atomicAdd(w.covered+e.child,e.right-e.left);
}

// Consume the device columns produced by sortTreeEdges. A failed
// conversion invalidates the batch before any host columns are changed.
__global__ void wfPack(WFWork w, EdgeColumns sorted, int count, int length) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= count) return;
    double l = sorted.left[i], r = sorted.right[i];
    if (!(0 <= l && l < r && r <= length && l == int(l) && r == int(r))) {
        atomicExch(w.sizes+2,1);
        l = 0; r = length;
    }
    w.edges[i] = {int(l),int(r),sorted.parent[i],sorted.child[i]};
}

// Leaves have no outgoing edges and their sample flags are already final.
// Count one dependency per edge, including disjoint spans of a child.
__global__ void wfReady(WFWork w, int n) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= n || w.nodes[p].first < 0) return;
    int waiting = 0;
    for (int j=w.nodes[p].first; j<w.nodes[p].stop; ++j)
        waiting += w.nodes[w.edges[j].child].first >= 0;
    w.pending[p] = waiting;
    if (!waiting) w.order[atomicAdd(w.counts,1)] = p;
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
__device__ void wfSweep(WFWork w, int p, int length) {
    WFNode node = w.nodes[p];
    int tail = -1, rootEnd = w.covered[p]==length ? length : 0;
    bool root = false;
    for (int x=0; x<length; ) {
        int end = length, contributions = 0, label = -1, first = -1;
        for (int j=node.first; j<node.stop; ++j) {
            int c = wfContribution(w,w.edges[j],x,end);
            if (c >= 0) {
                if (!contributions) first = c;
                ++contributions;
                label = c;
            }
        }
        // Incoming intervals affect retention only for an unmarked
        // unary node. Reuse the decision up to the next incoming boundary.
        bool unary = contributions == 1 && !w.flags[p];
        if (unary) {
            if (x >= rootEnd) {
                root = true;
                rootEnd = length;
                for (int j=node.incoming; j>=0; j=w.next[j]) {
                    WFEdge e = w.edges[j];
                    if (x < e.left) rootEnd = min(rootEnd,e.left);
                    else if (x < e.right) { root = false; rootEnd = min(rootEnd,e.right); }
                }
            }
            end = min(end,rootEnd);
        }
        if (contributions && (!unary || root)) {
            // Negative right endpoints keep retained unary roots separate
            // during squashing. Only higher arities need a second scan.
            int k = atomicAdd(w.sizes,contributions);
            if (k > w.capacity-contributions) { atomicExch(w.sizes+2,1); return; }
            if (contributions <= 2) {
                w.result[k] = {x,unary ? -end : end,p,first};
                if (contributions == 2) w.result[k+1] = {x,end,p,label};
            } else {
                for (int j=node.first; j<node.stop; ++j) {
                    int bound = end;
                    int c = wfContribution(w,w.edges[j],x,bound);
                    if (c >= 0) w.result[k++] = {x,end,p,c};
                }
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

__global__ void wfMerge(WFWork w, int start, int count, int length) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i < count) wfSweep(w,w.order[start+i],length);
}

// Alternating queues are separated by kernel boundaries. The last edge
// to finish releases its parent for the next level, never the current one.
__global__ void wfAdvance(WFWork w, int n, int depth, int length) {
    int count = w.counts[depth];
    int *current = w.order + (depth&1)*n;
    int *next = w.order + ((depth+1)&1)*n;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=blockDim.x*gridDim.x) {
        int p = current[i];
        wfSweep(w,p,length);
        for (int j=w.nodes[p].incoming; j>=0; j=w.next[j]) {
            int parent = w.edges[j].parent;
            if (atomicSub(w.pending+parent,1) == 1)
                next[atomicAdd(w.counts+depth+1,1)] = parent;
        }
    }
}

#include "gpu/trees/wf_warp.cuh"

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

__global__ void wfSortKeys(WFWork w,int *order,uint64_t *keys,int n,int pass,int childBits,int leftBits) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    if (pass == 0) {
        order[i] = i;
        keys[i] = w.result[i].left;
    } else {
        if (pass==2) order[i] = i;
        WFEdge e = w.result[order[i]];
        uint64_t key = (uint64_t(w.nodes[e.parent].first)<<childBits) | unsigned(e.child);
        keys[i] = pass==2 ? (key<<leftBits) | unsigned(e.left) : key;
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
        // DeviceSelect loads the whole edge before testing its parent.
        // A dense recombination window can emit more rows than the
        // input, so this slot need not have held an initialized edge.
        w.edges[i] = {0,0,-1,0};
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

static WFStorage &wfStorage() { static WFStorage storage; return storage; }

bool simplifyWF(int n, int length, const uint8_t *flags, int count, WFEdge *edges,
                int &output, int mutations, WFMutation *sites, int *siteOrder, bool resident, int cohort,
                const uint8_t *deviceFlags, const WFEdge *deviceEdges) {
    // Edges arrive sorted by parent time. Count dependency levels in a
    // single pass, including cross-generation links from prior simplification.
    std::vector<int> order, offsets(2);
    if (!resident) {
        std::vector<int> level(n);
        for (int i=0; i<count; ++i) {
            auto e = edges[i];
            level[e.parent] = std::max(level[e.parent],level[e.child]+1);
            if (i+1 == count || edges[i+1].parent != e.parent) {
                int depth = level[e.parent];
                if (depth > maxDepth) return false;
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
    }
    auto &storage = wfStorage();
    storage.reserve(std::max(n,std::max(count,mutations)));
    WFWork w = storage.w;
    check(cudaMemset(w.nodes,0xff,n*sizeof(WFNode)));
    check(cudaMemsetAsync(w.covered,0,n*sizeof(int)));
    check(cudaMemset(w.sizes,0,3*sizeof(int)));
    if (deviceFlags) check(cudaMemcpyAsync(w.flags,deviceFlags,n,cudaMemcpyDeviceToDevice));
    else if (flags) check(cudaMemcpy(w.flags,flags,n,cudaMemcpyHostToDevice));
    else {
        // The resident recorder has no remembered or linked individuals.
        if (cohort<=0 || cohort>n) return false;
        int first = n-cohort;
        check(cudaMemsetAsync(w.flags,0,first));
        check(cudaMemsetAsync(w.flags+first,1,n-first));
    }
    if (resident) {
        check(cudaMemset(w.counts,0,(maxDepth+1)*sizeof(int)));
        if (!deviceEdges) wfPack<<<(count+255)/256,256>>>(w,edgeWorkspace().out,count,length);
    } else {
        check(cudaMemcpy(w.edges,edges,count*sizeof(WFEdge),cudaMemcpyHostToDevice));
        check(cudaMemcpy(w.order,order.data(),order.size()*sizeof(int),cudaMemcpyHostToDevice));
    }
    if (mutations) check(cudaMemcpy(w.mut,sites,mutations*sizeof(WFMutation),cudaMemcpyHostToDevice));
    if (deviceEdges) wfIndex<true><<<(count+255)/256,256>>>(w,count,deviceEdges,edgeWorkspace().b);
    else wfIndex<false><<<(count+255)/256,256>>>(w,count,w.edges,nullptr);
    if (resident) {
        wfReady<<<(n+255)/256,256>>>(w,n);
        // Poll once per group of levels rather than synchronizing every
        // generation. An empty frontier leaves all later counters at zero.
        int active = n;
        for (int depth=0; depth<maxDepth && active; depth+=16) {
            for (int j=0;j<16;++j) {
                if (depth+j<4)
                    wfAdvance<<<std::min(512,(active+127)/128),128>>>(w,n,depth+j,length);
                else
                    wfWarpAdvance<<<std::min(512,(active+3)/4),128>>>(w,n,depth+j,length);
            }
            check(cudaGetLastError());
            check(cudaMemcpy(&active,w.counts+depth+16,sizeof(int),cudaMemcpyDeviceToHost));
        }
        if (active) return false;
    } else for (size_t i=1; i+1<offsets.size(); ++i) {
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
    // Pack (parent rank, child, left) into one key whenever it fits.
    // The rank is an index into the input edges, even after a split.
    auto bits = [](int bound) { return bound>1 ? 32-__builtin_clz(unsigned(bound-1)) : 1; };
    int childBits = bits(n), leftBits = bits(length), pairBits = bits(count)+childBits;
    bool packed = pairBits+leftBits<=64;
    for (int pass=packed ? 2 : 0;pass<(packed ? 3 : 2);++pass) {
        wfSortKeys<<<(output+255)/256,256>>>(w,ids,sort.keys,output,pass,childBits,leftBits);
        size_t bytes = sort.bytes;
        int endBit = packed ? pairBits+leftBits : pass ? pairBits : leftBits;
        check(cub::DeviceRadixSort::SortPairs(sort.scratch,bytes,sort.keys,sort.sorted,ids,next,output,0,endBit));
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
    if (!edges) return true;  // Stable device node filtering follows.
    check(cudaMemcpy(edges,w.result,output*sizeof(WFEdge),cudaMemcpyDeviceToHost));
    if (mutations) check(cudaMemcpy(sites,w.mut,mutations*sizeof(WFMutation),cudaMemcpyDeviceToHost));
    return true;
}
