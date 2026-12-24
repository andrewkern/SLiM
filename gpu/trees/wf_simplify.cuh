#include <vector>
#include <cuda/atomic>
#include <cub/device/device_select.cuh>
#include <cub/device/device_scan.cuh>
namespace {
struct WFNode { int first, stop, incoming, head; };
// Interior segments encode the remaining contiguous length as a
// negative count. The end of each chunk links to the next or -1.
struct Segment {
    int left, right, label, next;
    __device__ int successor(int i) const { return next<-1 ? i+1 : next; }
};
constexpr int maxDepth = 2048, wideFamily = 1<<29, wideThreads=256, scalarLevels=2;
struct WFWork {
    WFNode *nodes;
    WFEdge *edges, *result;
    int *next, *order, *sizes, *pending, *counts, *covered;
    uint8_t *flags;
    Segment *segments;
    WFMutation *mut;
    int capacity, segmentCapacity;
    bool complete;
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
        treeRelease(scratch);
        treeRelease(w.nodes); treeRelease(w.edges); treeRelease(w.result);
        treeRelease(w.pending); treeRelease(w.counts); treeRelease(w.covered);
        treeRelease(w.next); treeRelease(w.order); treeRelease(w.sizes);
        treeRelease(w.flags); treeRelease(w.segments); treeRelease(w.mut);
    }
    ~WFStorage() { release(); }
    void reserve(int n,int multiplier) {
        if (capacity >= n && w.segmentCapacity>=multiplier*n) return;
        if (capacity) release();
        capacity = n+n/4;
        // A short, dense window near the founders can emit several
        // intervals per retained link before adjacent edges are joined.
        w.capacity = (multiplier==4 && n<=(1<<20) ? 4 : 2)*capacity;
        w.segmentCapacity = multiplier*capacity;
        check(treeAllocate(&w.nodes, capacity*sizeof(WFNode)));
        check(treeAllocate(&w.flags, capacity));
        check(treeAllocate(&w.edges, w.capacity*sizeof(WFEdge)));
        check(treeAllocate(&w.result, w.capacity*sizeof(WFEdge)));
        scratch = nullptr;
        check(cub::DeviceSelect::If(scratch,bytes,w.edges,w.result,w.sizes,w.capacity,KeepEdge{}));
        size_t scanBytes=0;
        check(cub::DeviceScan::ExclusiveSum(scratch,scanBytes,(int *)nullptr,(int *)nullptr,capacity));
        bytes=std::max(bytes,scanBytes);
        check(treeAllocate(&scratch,bytes));
        check(treeAllocate(&w.next, capacity*sizeof(int)));
        check(treeAllocate(&w.order, 2*capacity*sizeof(int)));
        check(treeAllocate(&w.pending, capacity*sizeof(int)));
        check(treeAllocate(&w.covered, capacity*sizeof(int)));
        check(treeAllocate(&w.counts, 2*(maxDepth+1)*sizeof(int)));
        check(treeAllocate(&w.sizes, 3*sizeof(int)));
        check(treeAllocate(&w.segments, w.segmentCapacity*sizeof(Segment)));
        check(treeAllocate(&w.mut, capacity*sizeof(WFMutation)));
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
    if (w.complete) atomicAdd(w.covered+e.child,1);
    else {
        w.next[i] = atomicExch(&w.nodes[e.child].incoming, i);
        // Parent intervals of one child are disjoint. Full coverage
        // means the child can never be an input root.
        atomicAdd(w.covered+e.child,e.right-e.left);
    }
}

// With complete ancestry, only the presence of a parent matters in
// the sweep. Pack the dependencies for each child contiguously so the
// warp can release even a deep, highly recombinant ancestor in parallel.
__global__ void wfIncoming(WFWork w,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    auto e=w.edges[i];
    w.next[atomicAdd(w.order+e.child,1)]=e.parent;
}
__device__ void wfRelease(WFWork w,int p,int *next,int depth,int lane,int stride,int n) {
    auto release=[&](int parent) {
        int pending=atomicSub(w.pending+parent,1);
        if ((pending&~wideFamily)==1) {
            // Small and large families grow from opposite ends of the
            // next frontier. The shallow levels use scalar sweeps.
            bool wide=(pending&wideFamily) && depth+1>=scalarLevels;
            int slot=atomicAdd(w.counts+2*(depth+1)+int(wide),1);
            next[wide ? n-1-slot : slot]=parent;
        }
    };
    int start=w.nodes[p].incoming;
    if (w.complete) {
        int n=w.covered[p];
        for (int j=lane;j<n;j+=stride) release(w.next[start+j]);
    } else if (!lane) {
        for (int j=start;j>=0;j=w.next[j]) release(w.edges[j].parent);
    }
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
__global__ void wfReady(WFWork w, int n,bool wideFirst) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= n || w.nodes[p].first < 0) return;
    if (w.complete && w.covered[p]) w.nodes[p].incoming=w.order[n+p];
    int waiting = 0;
    for (int j=w.nodes[p].first; j<w.nodes[p].stop; ++j)
        waiting += w.nodes[w.edges[j].child].first >= 0;
    w.pending[p] = waiting | (w.nodes[p].stop-w.nodes[p].first>32 ? wideFamily : 0);
    if (!waiting) {
        bool wide=wideFirst && (w.pending[p]&wideFamily);
        int i=atomicAdd(w.counts+int(wide),1);
        w.order[wide ? n-1-i : i]=p;
    }
}

// Return the descendant carrying ancestry here and the next change point.
// Samples carry their own label over the entire chromosome, even in gaps.
__device__ int wfLabel(WFWork w, int node, int x, int &end) {
    if (w.flags[node] & 1) return node;
    for (int j=w.nodes[node].head; j>=0; ) {
        Segment seg = w.segments[j];
        if (seg.left > x) { end = min(end,seg.left); break; }
        if (x < seg.right) { end = min(end,seg.right); return seg.label; }
        j = seg.successor(j);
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
    int tail = -1, rootEnd = w.complete || w.covered[p]==length ? length : 0;
    bool root = w.complete && node.incoming<0;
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
                if (k >= w.segmentCapacity) { atomicExch(w.sizes+2,1); return; }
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
    int count = w.counts[2*depth];
    int *current = w.order + (depth&1)*n;
    int *next = w.order + ((depth+1)&1)*n;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<count; i+=blockDim.x*gridDim.x) {
        int p = current[i];
        wfSweep(w,p,length);
        wfRelease(w,p,next,depth,0,1,n);
    }
}

#include "gpu/trees/wf_warp.cuh"
#include "gpu/trees/wf_wide.cuh"
#include "gpu/trees/wf_queue.cuh"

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
bool treeSimplifyFits(uint64_t nodes,uint64_t edges,uint64_t mutations,bool records) {
    uint64_t rows = std::max({nodes,edges,mutations});
    if (rows<=(1u<<24)) return true;
    if (rows>wfTreeLimit) return false;
    // Include the 25% growth margin in WFStorage (two edge arenas,
    // segments, work queues, node and mutation columns). Resident
    // windows also need two node banks, extra edges and remapping.
    uint64_t bytes = sortGrowth(rows);
    if (rows>uint64_t(wfStorage().capacity) || (records && !mutations && 4*rows>uint64_t(wfStorage().w.segmentCapacity)))
        bytes += (records && !mutations ? 232 : 192)*rows;
    if (records) bytes += 80*nodes+48*edges;
    return treeMemoryFits(bytes);
}

bool simplifyWF(int n, int length, const uint8_t *flags, int count, WFEdge *edges,
                int &output, int mutations, WFMutation *sites, int *siteOrder, bool resident, int cohort,
                const uint8_t *deviceFlags, const WFEdge *deviceEdges, bool complete) {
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
    // Dense crossover compaction removes dead edges, while surviving
    // haplosomes can still span many independently inherited segments.
    storage.reserve(std::max(n,std::max(count,mutations)),cohort && !mutations ? 4 : 2);
    WFWork w = storage.w;
    w.complete=complete;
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
        check(cudaMemset(w.counts,0,2*(maxDepth+1)*sizeof(int)));
        if (!deviceEdges) wfPack<<<(count+255)/256,256>>>(w,edgeWorkspace().out,count,length);
    } else {
        check(cudaMemcpy(w.edges,edges,count*sizeof(WFEdge),cudaMemcpyHostToDevice));
        check(cudaMemcpy(w.order,order.data(),order.size()*sizeof(int),cudaMemcpyHostToDevice));
    }
    if (mutations) check(cudaMemcpy(w.mut,sites,mutations*sizeof(WFMutation),cudaMemcpyHostToDevice));
    if (deviceEdges) wfIndex<true><<<(count+255)/256,256>>>(w,count,deviceEdges,edgeWorkspace().b);
    else wfIndex<false><<<(count+255)/256,256>>>(w,count,w.edges,nullptr);
    if (resident) {
        if (complete) {
            size_t bytes=storage.bytes;
            check(cub::DeviceScan::ExclusiveSum(storage.scratch,bytes,w.covered,w.order+n,n));
            check(cudaMemcpyAsync(w.order,w.order+n,n*sizeof(int),cudaMemcpyDeviceToDevice));
            wfIncoming<<<(count+255)/256,256>>>(w,count);
        }
        bool queued=complete && n>=wf_queue::minNodes && count>n && !std::getenv("SLIM_GPU_LEVEL_SWEEP");
        bool wideFirst=queued && deviceEdges && count>8*n;
        wfReady<<<(n+255)/256,256>>>(w,n,wideFirst);
        int active=n;
        if (queued) {
            if (!wf_queue::sweep(w,n,length,wideFirst)) return false;
            active=0;
        }
        // Poll once per group of levels. An empty frontier leaves all
        // later counters at zero.
        for (int depth=0; depth<maxDepth && active; depth+=16) {
            for (int j=0;j<16;++j) {
                if (depth+j<scalarLevels)
                    wfAdvance<<<std::min(512,(active+127)/128),128>>>(w,n,depth+j,length);
                else {
                    int blocks=std::min(1024,(active+3)/4);
                    if (complete) wfCombinedAdvance<true><<<blocks,wideThreads>>>(w,n,depth+j,length);
                    else wfCombinedAdvance<false><<<blocks,wideThreads>>>(w,n,depth+j,length);
                }
            }
            check(cudaGetLastError());
            int counts[2];
            check(cudaMemcpy(counts,w.counts+2*(depth+16),sizeof(counts),cudaMemcpyDeviceToHost));
            active=counts[0]+counts[1];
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
    if (std::getenv("SLIM_GPU_TREE_TIMING"))
        std::fprintf(stderr,"WF_SWEEP %d %d %d %d %d %d\n",complete,count,sizes[0],sizes[1],w.segmentCapacity,sizes[2]);
    if (sizes[2] || !output) return false;
    auto &sort = edgeWorkspace();
    int rows = siteOrder ? std::max(output,mutations) : output;
    if (rows>(1<<24) && !treeMemoryFits(sortGrowth(rows))) return false;
    sort.reserve(rows);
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
    // The host and spatial callers supply fixed arrays sized to the
    // input. The resident WF recorder allocates its result after this
    // pass and can retain more edges than a heavily pruned input.
    if (output > count && (!cohort || edges || output>wfTreeLimit)) return false;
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
