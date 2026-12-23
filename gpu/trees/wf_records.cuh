// The compacted WF window is already on the GPU. Append it to the previous
// simplification there, sort, propagate ancestry and stably retain nodes.
// The previous result remains valid until the complete new result fits.
namespace wf_records {

struct Storage {
    // When the seed consists exclusively of founders, every non-founder
    // inherits from parents over its entire chromosome. Simplifying with
    // KEEP_INPUT_ROOTS preserves this over all surviving spans. Imported
    // ancestry may instead have partial roots, so retain the general sweep.
    bool complete = false;
    TreeArray<WFRecordedNode> nodes, output;
    TreeArray<WFEdge> edges, extra, reduced;
    // The unsimplified table remains authoritative at host boundaries.
    // Its prefix before a late split has a smaller equivalent edge set
    // for the next simplify-only traversal.
    int prefix=0, tail=0, reducedEdges=0;
    TreeArray<WFGeneration> rows;
    TreeArray<WFRegion> regions;
    TreeArray<int> bases, size, index;
    void *scratch = nullptr;
    size_t bytes = 0;
    ~Storage() { treeRelease(scratch); }
    void reserve(int n,int old) {
        nodes.reserve(n,old);
        output.reserve(n);
        size.reserve(1);
        if (n>index.capacity) {
            index.reserve(n);
            treeRelease(scratch);
            scratch = nullptr;
            check(cub::DeviceScan::InclusiveSum(scratch,bytes,index.data,index.data,index.capacity));
            check(treeAllocate(&scratch,bytes));
        }
    }
};
Storage &storage() { static Storage s; return s; }

__device__ int resolve(int link,const int *bases,int first,int cohort) {
    if (link>=0) return link;
    if (!bases) return first+link;
    return bases[(link+cohort)/2]+(link&1);
}
__device__ void put(EdgeColumns out,int i,int left,int right,int parent,int child) {
    out.parent[i] = parent;
    out.child[i] = child;
    out.left[i] = left;
    out.right[i] = right;
}
__global__ void previousEdges(EdgeColumns out,const WFEdge *edges,int count,int offset) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    WFEdge e = edges[i];
    put(out,i+offset,e.left,e.right,e.parent,e.child);
}
// The previous sample cohort has no outgoing edges. Every new edge
// therefore precedes every previously simplified edge in parent-time
// order. Group just the new parents by birth cohort and ID. The sweep
// needs no order within a parent, and sorts the emitted child intervals.
__global__ void parentRanks(WindowDevice d,EdgeColumns in,int *order,uint64_t *keys,
                            int count,int first,int generations,const WFLayout *layout) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int p = in.parent[i];
    int age = p<first ? generations : generations-1-windowGeneration(layout,generations,d.out[p-first].id,d.width);
    order[i] = i;
    keys[i] = (uint64_t(age)<<wfTreeBits) | unsigned(p);
}
// Output order is immaterial before the full stable parent/time/child/left
// sort. Distinct edges of a child have nonoverlapping intervals.
__global__ void append(WindowDevice d,int first,int count,int length,const WFGeneration *rows,
                       const int *bases,WFRecordedNode *nodes,double *times,EdgeColumns out,int *size,
                       const WFLayout *layout,int generations,const WFRegion *regions,int regionCount) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=first+count) return;
    if (i<first) {
        times[i] = nodes[i].time;
        return;
    }
    WindowLink link = d.out[i-first];
    int g = windowGeneration(layout,generations,link.id,d.width);
    WFGeneration row = rows[g];
    int offset = layout ? layout->starts[g] : g*d.width;
    if (layout) {
        int lo=0,hi=regionCount;
        while (lo+1<hi) {
            int m = (lo+hi)/2;
            if (regions[m].first<=link.id) lo=m;
            else hi=m;
        }
        row.pop = regions[lo].population;
    }
    nodes[i] = {row.time,2*row.pid+link.id-offset,row.pop,row.vacant[link.id&1]};
    times[i] = row.time;
    if (link.cut==-2) return;
    int index = atomicAdd(size,1+(link.cut>0));
    if (layout) d.width = layout->initial;
    if (link.cut<0) put(out,index,0,length,resolve(link.parent,bases,first,d.width),i);
    else {
        if (link.cut) put(out,index++,0,link.cut,resolve(link.parent,bases,first,d.width),i);
        put(out,index,link.cut,length,resolve(link.other,bases,first,d.width),i);
    }
}
__global__ void intervals(WindowDevice d,int first,const int *bases,const WFEdge *extras,
                          int n,EdgeColumns out,int *size) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    WFEdge e = extras[i];
    int child = d.index[e.child]-1;
    if (child<0 || (e.child && d.index[e.child-1]==child+1)) return;
    WindowLink link = d.out[child];
    if (link.cut!=-2) return;
    int parent = resolve(e.parent ? link.other : link.parent,bases,first,d.width);
    put(out,atomicAdd(size,1),e.left,e.right,parent,first+child);
}
__global__ void mark(int *keep,int n,int cohort,const WFEdge *edges,int count) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<cohort) atomicExch(keep+n-cohort+i,1);
    if (i<count) {
        atomicExch(keep+edges[i].parent,1);
        atomicExch(keep+edges[i].child,1);
    }
}
__global__ void remap(const int *index,int n,const WFRecordedNode *nodes,WFRecordedNode *output,
                      WFWork w,WFEdge *edges,int count,int mutations) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n && index[i]>(i ? index[i-1] : 0)) output[index[i]-1] = nodes[i];
    if (i<count) {
        WFEdge e = w.result[i];
        edges[i] = {e.left,e.right,index[e.parent]-1,index[e.child]-1};
    }
    if (i<mutations && w.mut[i].node>=0) w.mut[i].node = index[w.mut[i].node]-1;
}
}

bool wfRecordSimplify(const WFRecordInput &in,int retained,int mutations,WFMutation *sites,
                      int *order,int &newNodes,int &newEdges) {
    using namespace wf_records;
    auto d = windowStorage().d;
    const int cohort = d.width;
    const int parents = in.layout ? in.layout->initial : cohort;
    const auto *layout = in.layout ? windowStorage().layout.data : nullptr;
    auto &s = storage();
    auto &sort = edgeWorkspace();
    int n = in.first+retained;
    bool reduced=in.unsorted && s.reducedEdges && !mutations;
    int history=reduced ? s.prefix+s.reducedEdges+(in.edges-s.tail) : in.edges;
    int64_t bound = int64_t(history)+2*int64_t(retained)+in.extras;
    if (std::getenv("SLIM_GPU_TREE_TIMING"))
        std::fprintf(stderr,"TREE_ROWS records %d %lld %d\n",n,(long long)bound,mutations);
    if (!treeSimplifyFits(n,bound,mutations,true)) return false;
    int maxEdges = int(bound);
    s.reserve(n,in.initialNodes ? 0 : in.first);
    if (in.initialNodes) {
        s.complete = true;
        if (in.edges) {
            std::vector<int64_t> coverage(in.first);
            for (int j=0;j<in.edges;++j) {
                auto e=in.initialEdges[j];
                coverage[e.child]+=e.right-e.left;
            }
            for (int64_t span:coverage)
                if (span && span!=in.end) { s.complete=false; break; }
        }
        s.nodes.upload(in.initialNodes,in.first);
        s.edges.upload(in.initialEdges,in.edges);
    }
    if (in.bases) s.bases.upload(in.bases,parents/2);
    if (in.regionCount) s.regions.upload(in.regions,in.regionCount);
    s.rows.upload(in.rows,in.generations);
    if (in.extra) s.extra.upload(in.extra,in.extras);
    sort.reserve(std::max(n,maxEdges));
    auto *bases = in.bases ? s.bases.data : nullptr;
    int seedCount = (in.initialNodes || in.unsorted) ? history : 0;
    s.size.upload(&seedCount,1);
    if (reduced) {
        if (s.prefix) previousEdges<<<(s.prefix+255)/256,256>>>(sort.in,s.edges.data,s.prefix,0);
        previousEdges<<<(s.reducedEdges+255)/256,256>>>(sort.in,s.reduced.data,s.reducedEdges,s.prefix);
        int tail=in.edges-s.tail;
        if (tail) previousEdges<<<(tail+255)/256,256>>>(sort.in,s.edges.data+s.tail,tail,s.prefix+s.reducedEdges);
    } else if (seedCount) previousEdges<<<(seedCount+255)/256,256>>>(sort.in,s.edges.data,seedCount,0);
    append<<<(n+255)/256,256>>>(d,in.first,retained,in.end,s.rows.data,bases,s.nodes.data,
                                sort.times,sort.in,s.size.data,layout,in.generations,s.regions.data,in.regionCount);
    if (in.extras) {
        auto original = d;
        original.width = parents;
        const auto *extra = in.extra ? s.extra.data : wf_crossovers::storage().extra.data;
        intervals<<<(in.extras+255)/256,256>>>(original,in.first,bases,extra,in.extras,sort.in,s.size.data);
    }
    check(cudaGetLastError());
    int count;
    check(cudaMemcpy(&count,s.size.data,sizeof(int),cudaMemcpyDeviceToHost));
    if (in.initialNodes || in.unsorted) {
        sortDeviceEdges(sort,count);
    } else {
        static_assert(packedGenerations<512,"increase the cohort radix range");
        parentRanks<<<(count+255)/256,256>>>(d,sort.in,sort.a,sort.keys,count,in.first,in.generations,layout);
        size_t scratch = sort.bytes;
        check(cub::DeviceRadixSort::SortPairs(sort.scratch,scratch,sort.keys,sort.sorted,
                                              sort.a,sort.b,count,0,wfTreeBits+(in.generations<64 ? 6 : 9)));
        gatherEdges<<<(count+255)/256,256>>>(sort.in,sort.out,sort.b,count);
        if (in.edges) previousEdges<<<(in.edges+255)/256,256>>>(sort.out,s.edges.data,in.edges,count);
        count += in.edges;
    }
    if (!simplifyWF(n,in.end,nullptr,count,nullptr,newEdges,mutations,sites,order,true,cohort,nullptr,nullptr,s.complete)) return false;

    // Stock SLiM keeps every sample and every simplified edge endpoint,
    // preserving original node order. Only now can old edges be recycled.
    WFWork w = wfStorage().w;
    s.edges.reserve(newEdges);
    check(cudaMemsetAsync(s.index.data,0,n*sizeof(int)));
    mark<<<(std::max(cohort,newEdges)+255)/256,256>>>(s.index.data,n,cohort,w.result,newEdges);
    size_t bytes = s.bytes;
    check(cub::DeviceScan::InclusiveSum(s.scratch,bytes,s.index.data,s.index.data,n));
    int work = std::max(n,std::max(newEdges,mutations));
    remap<<<(work+255)/256,256>>>(s.index.data,n,s.nodes.data,s.output.data,w,s.edges.data,newEdges,mutations);
    check(cudaGetLastError());
    std::swap(s.output.data,s.nodes.data);
    std::swap(s.output.capacity,s.nodes.capacity);
    check(cudaMemcpy(&newNodes,s.index.data+n-1,sizeof(int),cudaMemcpyDeviceToHost));
    if (mutations) check(cudaMemcpy(sites,w.mut,mutations*sizeof(WFMutation),cudaMemcpyDeviceToHost));
    return true;
}

#include "gpu/trees/wf_split.cuh"

namespace wf_records {
// The output writer requires tskit's integrity checks and, within a
// parent time tie, increasing parent IDs for stable endpoint sorting.
// Check these on the device while producing the insertion keys.
__global__ void indexKeys(int n,int length,int count,const WFRecordedNode *nodes,const WFEdge *edges,
                          int *order,uint64_t *keys,int *invalid,bool reverse) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int j=reverse ? count-1-i : i;
    WFEdge e=edges[j];
    int p=e.parent;
    order[i]=j;
    keys[i]=reverse ? e.right : e.left;
    if (reverse) return;
    if (unsigned(p)>=unsigned(n) || unsigned(e.child)>=unsigned(n) ||
        e.left<0 || e.right>length || e.left>=e.right || !(nodes[p].time>nodes[e.child].time)) {
        atomicExch(invalid,1);
        return;
    }
    if (!j) return;
    WFEdge prev=edges[j-1];
    int q=prev.parent;
    if (unsigned(q)>=unsigned(n) || nodes[q].time>nodes[p].time ||
        (nodes[q].time==nodes[p].time && q>p) ||
        (q==p && (prev.child>e.child || (prev.child==e.child && prev.left>=e.left))))
        atomicExch(invalid,1);
}
}

bool wfIndexRecords(int nodes,int length,int edges,int *insert,int *remove) {
    auto &s=wf_records::storage();
    auto &w=edgeWorkspace();
    w.reserve(edges);
    int bits=32-__builtin_clz(unsigned(length));
    check(cudaMemsetAsync(s.size.data,0,sizeof(int)));
    for (int side=0;side<2;++side) {
        wf_records::indexKeys<<<(edges+255)/256,256>>>(nodes,length,edges,s.nodes.data,s.edges.data,
            w.a,w.keys,s.size.data,side);
        check(cudaGetLastError());
        size_t bytes=w.bytes;
        check(cub::DeviceRadixSort::SortPairs(w.scratch,bytes,w.keys,w.sorted,w.a,w.b,edges,0,bits));
        check(cudaMemcpy(side ? remove : insert,w.b,edges*sizeof(int),cudaMemcpyDeviceToHost));
    }
    int invalid;
    check(cudaMemcpy(&invalid,s.size.data,sizeof(int),cudaMemcpyDeviceToHost));
    return !invalid;
}

// Convert edges directly into tskit's final columns. The recorder
// may hold an unsimplified prefix larger than the current workspace.
void wfReadEdges(int n,double *left,double *right,int *parent,int *child) {
    auto &w=edgeWorkspace();
    if (!w.capacity) w.reserve(std::min(n,1<<20));
    for (int i=0;i<n;i+=w.capacity) {
        int size=std::min(w.capacity,n-i);
        wf_records::previousEdges<<<(size+255)/256,256>>>(w.in,wf_records::storage().edges.data+i,size,0);
        check(cudaGetLastError());
        EdgeColumns host{parent+i,child+i,left+i,right+i};
        host.copy(w.in,size,cudaMemcpyDeviceToHost);
    }
}

void wfReadRecords(int nodes,WFRecordedNode *nodeRows,int lastOffset,HaploIndex *lastSources) {
    auto &s = wf_records::storage();
    if (nodes) check(cudaMemcpy(nodeRows,s.nodes.data,nodes*sizeof(WFRecordedNode),cudaMemcpyDeviceToHost));
    auto &window = windowStorage().d;
    if (lastSources) check(cudaMemcpy(lastSources,window.src+lastOffset,
                                      window.width*sizeof(HaploIndex),cudaMemcpyDeviceToHost));
}
