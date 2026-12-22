// Shared node and edge storage with the WF recorder. Here each survivor
// retains its own node pair, and sampled ancestors can have live children.
constexpr unsigned sample = 1u<<8; // low byte holds the vacancy mask
void importTrees(const History &h,const WFRecordedNode *nodes,const WFEdge *edges,
                 int n,const Family *families) {
    auto &t = wf_records::storage();
    t.nodes.upload(nodes,h.nodes);
    t.edges.upload(edges,h.edges);
    auto &s = storage();
    s.bank[s.current].families.upload(families,n);
}
void readStack(int offset,int count,int *ids) {
    check(cudaMemcpy(ids,storage().raw.data+offset,count*sizeof(int),cudaMemcpyDeviceToHost));
}
// Simplified edges already have the tskit secondary order (parent
// time, parent, child). Use that order for insertions and its reverse
// for removals. A stable radix sort on the endpoint completes each index.
__global__ void indexKeys(const WFEdge *edges,int n,bool reverse,uint64_t *keys,int *rows) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j = reverse ? n-i-1 : i;
    keys[i] = reverse ? edges[j].right : edges[j].left;
    rows[i] = j;
}
static void indexes(int n,int length,TableColumns out) {
    auto &w = edgeWorkspace();
    w.reserve(n);
    for (int reverse=0;reverse<=1;++reverse) {
        auto *edges = wf_records::storage().edges.data;
        indexKeys<<<blocks(n),threads>>>(edges,n,reverse,w.keys,w.a);
        size_t bytes = w.bytes;
        int *dest = reverse ? out.removal : out.insertion;
        check(cub::DeviceRadixSort::SortPairs(w.scratch,bytes,w.keys,w.sorted,w.a,dest,n,
                                              0,32-__builtin_clz(unsigned(length))));
    }
}

__device__ int parentRow(int64_t id,const Family *family,int n) {
    if (id<family[0].id) return -1;
    int first = 0, last = n;
    while (first<last) {
        int mid = (first+last)/2;
        if (family[mid].id<id) first = mid+1;
        else last = mid;
    }
    return first<n && family[first].id==id ? first : -1;
}
__global__ void emitTables(int n,int e,int live,const WFRecordedNode *nodes,const WFEdge *edges,
                           const Member *values,const double2 *xy,const Family *family,
                           bool sorted,TableColumns out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (!i) out.offset[0] = 0;
    if (i<n) {
        auto a = nodes[i];
        out.flags[i] = (a.vacant&sample) ? 1 : 0;
        out.time[i] = a.time;
        out.population[i] = a.pop;
        // Packed HaplosomeMetadataRec for the single chromosome.
        memcpy(out.metadata+9*i,&a.haplosome,8);
        out.metadata[9*i+8] = char(a.vacant);
        out.offset[i+1] = 9u*(i+1);
    }
    if (i<e) {
        WFEdge a = edges[i];
        out.parent[i] = a.parent;
        out.child[i] = a.child;
        out.left[i] = a.left;
        out.right[i] = a.right;
    }
    if (i<live) {
        auto a = values[i];
        auto &f = family[i];
        out.live[i] = {{xy[i].x,xy[i].y},a.phenotype,f.id,f.mother,f.father,a.original,a.birth,a.node,
                       sorted ? parentRow(f.mother,family,live) : -1,
                       sorted ? parentRow(f.father,family,live) : -1};
    }
}
TableColumns readTables(int n,int e,int length,int live,bool sorted) {
    static GPUTransfer<unsigned char,false> buffer;
    auto layout = [&](void *memory,TableColumns &out) {
        GPUBufferLayout l(memory);
        l.take(out.flags,n);
        l.take(out.time,n);
        l.take(out.population,n);
        l.take(out.metadata,9ull*n);
        l.take(out.offset,n+1);
        l.take(out.parent,e);
        l.take(out.child,e);
        l.take(out.left,e);
        l.take(out.right,e);
        l.take(out.insertion,live ? e : 0);
        l.take(out.removal,live ? e : 0);
        l.take(out.live,live);
        return l.bytes;
    };
    TableColumns host, device;
    size_t bytes = layout(nullptr,device);
    buffer.reserveInitialized(bytes);
    layout(buffer.device,device);
    layout(buffer.host,host);
    auto &t = wf_records::storage();
    auto &s = storage();
    auto &b = s.bank[s.current];
    emitTables<<<blocks(std::max(n,e)),threads>>>(n,e,live,t.nodes.data,t.edges.data,
        b.values.data,b.xy.data,b.families.data,sorted,device);
    if (live && e) indexes(e,length,device);
    check(cudaGetLastError());
    buffer.receive(bytes);
    check(cudaStreamSynchronize(nullptr));
    return host;
}
void readFamilies(int n,Family *families) {
    auto &s = storage();
    if (n) check(cudaMemcpy(families,s.bank[s.current].families.data,n*sizeof(Family),cudaMemcpyDeviceToHost));
}
struct Records {
    Family *family;
    WFRecordedNode *nodes;
    WFEdge *edges;
};
__device__ void origins(int i,Birth b,const Member *adults,int size,History h,Records r) {
    auto *family = r.family;
    auto *nodes = r.nodes;
    auto *edges = r.edges;
    auto &a = family[b.first/2];
    auto &p = family[b.second/2];
    auto row = h.generation;
    family[size+i] = {row.pid+i,a.id,p.id,{a.mother,a.father,p.mother,p.father},0};
    atomicAdd(&a.offspring,1);
    atomicAdd(&p.offspring,1);
    for (int j=0;j<2;++j) {
        int src = j ? b.second : b.first;
        int k = 2*i+j;
        nodes[h.nodes+k] = {row.time,2*row.pid+k,row.pop,sample | row.vacant[j]};
        edges[h.edges+k] = {0,h.length,adults[src/2].node+(src&1),h.nodes+k};
    }
}
// The primary edge is dense, the remaining edges have one slot per
// breakpoint. Recompute the strand relative to the base of the pair.
__global__ void crossovers(int n,const WFEdit *changes,const int *cuts,int width,
                           History h,WFEdge *edges,const HaploIndex *sources) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto e = changes[i];
    if (!e.cuts) return;
    auto &first = edges[h.edges+e.child];
    first.right = cuts[e.cut];
    // A diploid pair is consecutive; after filtering its base can be odd.
    int parent = first.parent;
    int src = sources[e.child];
    int other = parent + ((src&1) ? -1 : 1);
    for (int j=0;j<e.cuts;++j) {
        int k = e.cut+j;
        edges[h.edges+width+k] = {cuts[k],j+1==e.cuts ? h.length : cuts[k+1],
                                    j&1 ? parent : other,first.child};
    }
}
Records reserveRecords(Storage &s,const Demography &d,int breaks) {
    if (!d.history.length) return {};
    auto h = d.history;
    auto &t = wf_records::storage();
    auto &family = s.bank[s.current].families;
    family.reserve(d.adults+d.births,d.adults);
    t.nodes.reserve(h.nodes+2*d.births,h.nodes);
    t.edges.reserve(h.edges+2*d.births+breaks,h.edges);
    return {family.data,t.nodes.data,t.edges.data};
}

__global__ void samples(const Member *values,int n,uint8_t *flags,int *keep) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int j = values[i].node;
    flags[j] = flags[j+1] = 1;
    keep[j] = keep[j+1] = 1;
}
__global__ void parentKeys(int n,const WFEdge *edges,const WFRecordedNode *nodes,int *order,
                           uint64_t *keys,int tick,int parentBits) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    WFEdge e = edges[i];
    // Node times lie in [-tick,0]. Sort by age and then parent ID.
    order[i] = i;
    keys[i] = (uint64_t(tick+int(nodes[e.parent].time))<<parentBits)|unsigned(e.parent);
}
__global__ void sampleFlags(WFRecordedNode *nodes,const uint8_t *flags,int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) nodes[i].vacant = (nodes[i].vacant&255) | (flags[i] ? sample : 0u);
}
__global__ void mapSamples(int n,Member *values,const int *index) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) values[i].node = index[values[i].node]-1;
}
bool reduceTrees(History &h,int size,int mutations,WFMutation *sites,int *order) {
    auto &s = storage();
    auto &t = wf_records::storage();
    auto &sort = edgeWorkspace();
    int n = h.nodes, count = h.edges;
    if (!count || !size || n>(1<<24) || count>(1<<24) || mutations>(1<<24)) return false;
    t.reserve(n,n);
    s.samples.reserve(n);
    Member *members = s.bank[s.current].values.data;
    check(cudaMemsetAsync(s.samples.data,0,n));
    check(cudaMemsetAsync(t.index.data,0,n*sizeof(int)));
    samples<<<blocks(size),threads>>>(members,size,s.samples.data,t.index.data);
    sort.reserve(std::max(n,count));
    int tick = int(-h.generation.time);
    if (tick<=0) return false;
    int parentBits = 32-__builtin_clz(unsigned(n-1));
    int bits = parentBits+32-__builtin_clz(unsigned(tick));
    parentKeys<<<blocks(count),threads>>>(count,t.edges.data,t.nodes.data,sort.a,sort.keys,tick,parentBits);
    size_t scratch = sort.bytes;
    check(cub::DeviceRadixSort::SortPairs(sort.scratch,scratch,sort.keys,sort.sorted,sort.a,sort.b,count,0,bits));
    int kept = 0;
    if (!simplifyWF(n,h.length,nullptr,count,nullptr,kept,mutations,sites,order,true,0,s.samples.data,t.edges.data))
        return false;
    // The device result has been accepted. Only now replace the input.
    auto w = wfStorage().w;
    sampleFlags<<<blocks(n),threads>>>(t.nodes.data,s.samples.data,n);
    wf_records::mark<<<blocks(kept),threads>>>(t.index.data,n,0,w.result,kept);
    scratch = t.bytes;
    check(cub::DeviceScan::InclusiveSum(t.scratch,scratch,t.index.data,t.index.data,n));
    int work = std::max(n,std::max(kept,mutations));
    wf_records::remap<<<blocks(work),threads>>>(t.index.data,n,t.nodes.data,t.output.data,w,
                                               t.edges.data,kept,mutations);
    mapSamples<<<blocks(size),threads>>>(size,members,t.index.data);
    check(cudaGetLastError());
    std::swap(t.output.data,t.nodes.data);
    std::swap(t.output.capacity,t.nodes.capacity);
    check(cudaMemcpy(&h.nodes,t.index.data+n-1,sizeof(int),cudaMemcpyDeviceToHost));
    h.edges = kept;
    if (mutations) check(cudaMemcpy(sites,w.mut,mutations*sizeof(WFMutation),cudaMemcpyDeviceToHost));
    return true;
}
