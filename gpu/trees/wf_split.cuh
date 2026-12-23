// Keep the unsimplified prefix in exactly the order in which SLiM
// recorded it. The next simplification will sort this seed together
// with the new edges. A host observation can still read every row.
namespace wf_records {
// Keep original node IDs. Unreachable rows will fall out during the
// normal stable node filter. Multi-cut edges read the same strand map.
__global__ void reduceEdges(WindowDevice d,int first,int n,int end,const WFEdge *extra,
                            WFEdge *output,int *size) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    auto source=[&](int p) { return p<0 ? first+p : first+d.out[p-first].id; };
    if (extra) {
        auto e=extra[j];
        int child=e.child;
        if ((d.target[child]&wf_reach::address)!=child) return;
        WindowLink link=d.out[d.index[child]-1];
        if (link.cut!=-2) return;
        output[atomicAdd(size,1)]={e.left,e.right,source(e.parent ? link.other : link.parent),first+child};
    } else {
        auto link=d.out[j];
        if (link.cut==-2) return;
        int at=atomicAdd(size,1+int(link.cut>0));
        int id=first+link.id;
        if (link.cut<0) output[at]={0,end,source(link.parent),id};
        else {
            if (link.cut) output[at++]={0,link.cut,source(link.parent),id};
            output[at]={link.cut,end,source(link.other),id};
        }
    }
}

__global__ void edgeLengths(WindowDevice d,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) d.index[i]=d.cut[i]==-2 ? 0 : 1+(d.cut[i]>0);
}
__global__ void extraLengths(WindowDevice d,const WFEdge *extra,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j=extra[i].child;
    if (!i || extra[i-1].child!=j) d.target[j]=i;
    atomicAdd(d.index+j,1);
}
__global__ void expandWindow(WindowDevice d,const WFLayout *layout,const WFGeneration *rows,
                             const WFRegion *regions,int regionCount,const WFEdge *extra,
                             int first,int count,int end,int generations,WFRecordedNode *nodes,WFEdge *edges) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=count) return;
    int g=windowGeneration(layout,generations,j,d.width);
    int lo=0,hi=regionCount;
    while (lo+1<hi) {
        int mid=(lo+hi)/2;
        if (regions[mid].first<=j) lo=mid;
        else hi=mid;
    }
    WFGeneration row=rows[g];
    int id=first+j;
    nodes[id]={row.time,2*row.pid+j-layout->starts[g],regions[lo].population,row.vacant[j&1]};
    // Simplification can leave an odd number of internal nodes.
    // Switch strands in the cohort's coordinates before adding its base.
    int base=first+(g ? layout->starts[g-1] : -layout->initial);
    int parent=base+d.src[j];
    int at=j ? d.index[j-1] : 0, cut=d.cut[j];
    if (cut==-2) {
        int k=d.target[j];
        while (at<d.index[j]) {
            WFEdge e=extra[k++];
            edges[at++]={e.left,e.right,base+(int(d.src[j])^e.parent),id};
        }
    } else if (cut<0) edges[at]={0,end,parent,id};
    else {
        if (cut) edges[at++]={0,cut,parent,id};
        edges[at]={cut,end,base+(int(d.src[j])^1),id};
    }
}
}

void wfAppendSplit(const WFRecordInput &in,int links,int edges,int count,
                   const WFRecordedNode *nodes,const WFEdge *tail) {
    auto &w=windowStorage();
    auto &s=wf_records::storage();
    s.nodes.reserve(in.first+links+count,in.first);
    s.edges.reserve(in.edges+edges+count,in.edges);
    s.rows.upload(in.rows,in.generations);
    s.regions.upload(in.regions,in.regionCount);
    w.layout.upload(in.layout,1);
    if (in.extra) s.extra.upload(in.extra,in.extras);
    auto *extra=in.extra ? s.extra.data : wf_crossovers::storage().extra.data;
    wf_records::edgeLengths<<<(links+255)/256,256>>>(w.d,links);
    if (in.extras) wf_records::extraLengths<<<(in.extras+255)/256,256>>>(w.d,extra,in.extras);
    size_t bytes=w.bytes;
    check(cub::DeviceScan::InclusiveSum(w.scratch,bytes,w.d.index,w.d.index,links));
    int actual;
    check(cudaMemcpy(&actual,w.d.index+links-1,sizeof(int),cudaMemcpyDeviceToHost));
    if (edges!=actual) std::abort();
    wf_records::expandWindow<<<(links+255)/256,256>>>(w.d,w.layout.data,s.rows.data,s.regions.data,
        in.regionCount,extra,in.first,links,in.end,in.generations,s.nodes.data,s.edges.data+in.edges);
    check(cudaGetLastError());
    check(cudaMemcpy(s.nodes.data+in.first+links,nodes,count*sizeof(WFRecordedNode),cudaMemcpyHostToDevice));
    check(cudaMemcpy(s.edges.data+in.edges+edges,tail,count*sizeof(WFEdge),cudaMemcpyHostToDevice));
    s.reducedEdges=0;
    if (in.extras && !in.extra && links>=(1<<16) && !std::getenv("SLIM_GPU_NO_REACH") &&
        !std::getenv("SLIM_GPU_NO_SPLIT_REDUCTION") && treeMemoryFits(uint64_t(edges)*32)) {
        int kept=wfCompactCrossovers(in.generations,in.first,in.end,*in.layout,in.extras);
        s.prefix=in.edges;
        s.tail=in.edges+edges;
        // Each surviving segment expands to at most its original edges.
        s.reduced.reserve(edges);
        s.size.reserve(1);
        check(cudaMemsetAsync(s.size.data,0,sizeof(int)));
        wf_records::reduceEdges<<<(kept+255)/256,256>>>(w.d,in.first,kept,in.end,nullptr,s.reduced.data,s.size.data);
        wf_records::reduceEdges<<<(in.extras+255)/256,256>>>(w.d,in.first,in.extras,in.end,extra,s.reduced.data,s.size.data);
        check(cudaGetLastError());
        check(cudaMemcpy(&s.reducedEdges,s.size.data,sizeof(int),cudaMemcpyDeviceToHost));
        if (std::getenv("SLIM_GPU_TREE_TIMING"))
            std::fprintf(stderr,"WF_SPLIT_EDGES %d %d\n",edges,s.reducedEdges);
    }
}
