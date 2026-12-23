// During a resident simplification, keep a conservative chromosome mask
// for each haplosome. A bit is set if any extant sample may inherit any
// position in that bin. Rounding both ends outwards can retain extra
// edges but can never discard sampled material. The usual exact sweep
// still processes all surviving intervals at their original coordinates.
namespace wf_reach {
constexpr int split=1<<29, flip=1<<30, address=split-1;
__device__ unsigned bins(int left,int right,int length) {
    unsigned a=uint64_t(left)*32/length;
    unsigned b=uint64_t(right-1)*32/length;
    return (~0u<<a) & (~0u>>(31-b));
}
// Until the gather, the four fields of the output buffer are scratch:
// the surviving mask and the two sets inherited from each parent.
__global__ void init(WindowDevice d,int n,int length) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=n) return;
    bool sample=j>=n-d.width;
    int cut=d.cut[j];
    unsigned a=cut==-1 ? ~0u : cut>0 ? bins(0,cut,length) : 0;
    unsigned b=cut>=0 ? bins(cut,length,length) : 0;
    d.out[j]={sample ? -1 : 0,int(a),int(b),0};
    d.target[j]=sample ? j : -1;
}
__global__ void multiple(WindowDevice d,const WFEdge *extra,int n,int length) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto e=extra[i];
    auto &m=d.out[e.child];
    atomicOr((unsigned *)(e.parent ? &m.other : &m.parent),bins(e.left,e.right,length));
}
__device__ void send(WindowDevice d,int p,unsigned mask,int child) {
    atomicOr((unsigned *)&d.out[p].id,mask);
    if (atomicCAS(d.target+p,-1,child)!=-1)
        atomicExch(d.target+p,p);
}
__global__ void trace(WindowDevice d,int first,int width,int previous) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=width) return;
    int i=first+j;
    auto m=d.out[i];
    if (!m.id) return;
    unsigned a=m.id&m.parent, b=m.id&m.other;
    bool branching=a && b;
    int link=branching ? i : d.target[i];
    d.target[i]=link | (branching ? split : a ? 0 : flip);
    if (!first) return;
    int parent=previous+d.src[i];
    if (a) send(d,parent,a,link);
    if (b) send(d,parent^1,b,link);
}
__global__ void flags(WindowDevice d,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) d.index[i]=(d.target[i]&address)==i;
}
__global__ void gather(WindowDevice d,int n,int first,const WFLayout *layout,int generations) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || (d.target[i]&address)!=i) return;
    // Follow the two strands independently. A sole surviving child
    // may bypass an unbranched parent even when the child recombined.
    int g=windowGeneration(layout,generations,i,d.width);
    auto resolve=[&](int side) {
        int j=i;
        for (int k=g;;--k) {
            int base=k ? layout->starts[k-1] : -layout->initial;
            int p=base+(int(d.src[j])^side);
            if (p<0) return p;
            if ((d.target[p]&address)==p) return first+d.index[p]-1;
            j=p;
            side=int(bool(d.target[j]&flip));
        }
    };
    int cut=(d.target[i]&split) ? d.cut[i] : -1;
    int a=resolve(int(bool(d.target[i]&flip)));
    int b=cut==-1 ? -1 : resolve(1);
    d.out[d.index[i]-1]={i,a,b,cut};
}
}
int wfCompactCrossovers(int generations,int first,int end,const WFLayout &layout,int extras) {
    auto &s=windowStorage();
    auto d=s.d;
    s.layout.upload(&layout,1);
    int n=layout.starts[generations],blocks=(n+255)/256;
    wf_reach::init<<<blocks,256>>>(d,n,end);
    wf_reach::multiple<<<(extras+255)/256,256>>>(d,wf_crossovers::storage().extra.data,extras,end);
    for (int g=generations-1;g>=0;--g) {
        int start=layout.starts[g],width=layout.starts[g+1]-start;
        wf_reach::trace<<<(width+255)/256,256>>>(d,start,width,g ? layout.starts[g-1] : 0);
    }
    wf_reach::flags<<<blocks,256>>>(d,n);
    size_t bytes=s.bytes;
    check(cub::DeviceScan::InclusiveSum(s.scratch,bytes,d.index,d.index,n));
    wf_reach::gather<<<blocks,256>>>(d,n,first,s.layout.data,generations);
    check(cudaGetLastError());
    int retained;
    check(cudaMemcpy(&retained,d.index+n-1,sizeof(int),cudaMemcpyDeviceToHost));
    return retained;
}
