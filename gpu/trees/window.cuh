#include <cub/device/device_scan.cuh>
namespace {
struct WindowDevice {
    int width;
    HaploIndex *src;
    int *cut, *target, *index, *mut;
    WindowLink *out;
    WindowCut *patch;
};
struct WindowStorage {
    WindowDevice d{};
    TreeArray<WFLayout> layout;
    int capacity = 0, mutCapacity = 0;
    void *scratch = nullptr;
    size_t bytes = 0;
    std::vector<WindowLink> host;
    void release() {
        treeRelease(d.src); treeRelease(d.cut); treeRelease(d.target); treeRelease(d.index);
        treeRelease(d.patch); treeRelease(d.out); treeRelease(scratch);
    }
    ~WindowStorage() { release(); treeRelease(d.mut); }
    void reserve(int width,int packed=0,int keep=0,int batch=1) {
        d.width = width;
        // A demographic submission knows the complete packed length.
        // Fixed-width storeWindow() appends one generation at a time.
        int need = packed ? std::max(packed,windowGenerations) :
                             std::max(keep+batch*width,windowGenerations*width);
        if (capacity>=need) return;
        // A genetic window grows incrementally. The current cohort's
        // width can increase before the preceding links are materialized.
        auto *src = d.src;
        auto *cuts = d.cut;
        d.src = nullptr;
        d.cut = nullptr;
        release();
        scratch = nullptr;
        bytes = 0;
        capacity = (packed || keep) ? need+need/4 : need;
        check(treeAllocate(&d.src,capacity*sizeof(HaploIndex)));
        check(treeAllocate(&d.cut,capacity*sizeof(int)));
        if (keep) {
            check(cudaMemcpyAsync(d.src,src,keep*sizeof(HaploIndex),cudaMemcpyDeviceToDevice));
            check(cudaMemcpyAsync(d.cut,cuts,keep*sizeof(int),cudaMemcpyDeviceToDevice));
        }
        treeRelease(src);
        treeRelease(cuts);
        check(treeAllocate(&d.index,capacity*sizeof(int)));
        check(treeAllocate(&d.target,capacity*sizeof(int)));
        check(treeAllocate(&d.patch,(capacity/windowGenerations)*sizeof(WindowCut)));
        check(treeAllocate(&d.out,capacity*sizeof(WindowLink)));
        check(cub::DeviceScan::InclusiveSum(scratch,bytes,d.index,d.index,capacity));
        check(treeAllocate(&scratch,bytes));
    }
};
WindowStorage &windowStorage() { static WindowStorage s; return s; }

// A target is absent, a single surviving descendant, or the node itself.
// Retain every mutation and crossover endpoint so that only unambiguous
// whole-chromosome unary links are bypassed.
__global__ void windowInit(WindowDevice d,int n,bool prune) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) d.target[i] = (!prune || i>=n-d.width || d.cut[i]!=-1) ? i : -1;
}
__global__ void windowMut(WindowDevice d,int count,int first,bool map) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=count) return;
    int i = d.mut[j]-first;
    if (map) d.mut[j] = first+d.index[i]-1;
    else atomicExch(d.target+i,i);
}
__global__ void windowBack(WindowDevice d,int start,int previous) {
    int j = blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=d.width) return;
    int i = start+j, child = d.target[i];
    if (child<0) return;
    int p = previous+d.src[i];
    if (d.cut[i]!=-1) {
        atomicExch(d.target+p,p);
        atomicExch(d.target+(p^1),p^1);
    } else if (atomicCAS(d.target+p,-1,child)!=-1) {
        atomicExch(d.target+p,p);
    }
}
__global__ void windowFlags(WindowDevice d,int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) d.index[i] = d.target[i]==i;
}
__device__ int windowGeneration(const WFLayout *layout,int generations,int id,int width) {
    if (!layout) return id/width;
    int lo=0,hi=generations;
    while (lo+1<hi) {
        int m = (lo+hi)/2;
        if (layout->starts[m]<=id) lo=m;
        else hi=m;
    }
    return lo;
}
__global__ void windowGather(WindowDevice d,int n,int first,const WFLayout *layout,int generations) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n || d.target[i]!=i) return;
    int j=i, p, g=windowGeneration(layout,generations,i,d.width);
    while (true) {
        int base = layout ? (g ? layout->starts[g-1] : -layout->initial) : (g-1)*d.width;
        p = base+int(d.src[j]);
        if (p<0 || d.target[p]==p) break;
        j=p;
        --g;
    }
    // Negative references index the original parental generation.
    int a = p<0 ? p : first+d.index[p]-1;
    int b = d.cut[j]==-1 ? -1 : (p<0 ? (p^1) : first+d.index[p^1]-1);
    d.out[d.index[i]-1] = {i,a,b,d.cut[j]};
}
}
// Capture the device source slots before the next fitness pass patches
// them. Only changed breakpoints need to cross the host/device boundary.
__global__ void applyWindowCuts(int *dest, const WindowCut *cuts, int count) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) dest[cuts[i].child] = cuts[i].position;
}
void storeWindow(int width,int generation,const WindowCut *cuts,int count) {
    auto &s=windowStorage();
    s.reserve(width);
    int *dest = s.d.cut+generation*width;
    if (count) check(cudaMemcpy(s.d.patch,cuts,count*sizeof(WindowCut),cudaMemcpyHostToDevice));
    check(cudaMemcpyAsync(s.d.src+generation*width,buffers().device.slots,
                          width*sizeof(HaploIndex),cudaMemcpyDeviceToDevice));
    check(cudaMemsetAsync(dest,0xff,width*sizeof(int)));
    if (count) {
        applyWindowCuts<<<(count+255)/256,256>>>(dest,s.d.patch,count);
        check(cudaGetLastError());
    }
}
const WindowLink *compactWindow(int generations,bool simplify,int first,int *mutations,int count,int &retained,
                                HaploIndex *lastSources,const WFLayout *layout) {
    auto &s=windowStorage();
    if (count>s.mutCapacity) {
        cudaFree(s.d.mut);
        s.mutCapacity=count+count/4;
        check(cudaMalloc(&s.d.mut,s.mutCapacity*sizeof(int)));
    }
    auto d=s.d;
    int width=d.width;
    int n=layout ? layout->starts[generations] : generations*width, blocks=(n+255)/256;
    if (layout) s.layout.upload(layout,1);
    windowInit<<<blocks,256>>>(d,n,simplify);
    if (count) {
        check(cudaMemcpy(d.mut,mutations,count*sizeof(int),cudaMemcpyHostToDevice));
        windowMut<<<(count+255)/256,256>>>(d,count,first,false);
    }
    if (simplify) for (int g=generations-1;g>0;--g) {
        int start = layout ? layout->starts[g] : g*width;
        int previous = layout ? layout->starts[g-1] : start-width;
        if (layout) d.width = layout->starts[g+1]-start;
        windowBack<<<(d.width+255)/256,256>>>(d,start,previous);
    }
    d.width = width;
    windowFlags<<<blocks,256>>>(d,n);
    size_t bytes=s.bytes;
    check(cub::DeviceScan::InclusiveSum(s.scratch,bytes,d.index,d.index,n));
    windowGather<<<blocks,256>>>(d,n,first,layout ? s.layout.data : nullptr,generations);
    if (count) {
        windowMut<<<(count+255)/256,256>>>(d,count,first,true);
        check(cudaMemcpy(mutations,d.mut,count*sizeof(int),cudaMemcpyDeviceToHost));
    }
    check(cudaMemcpy(&retained,d.index+n-1,sizeof(int),cudaMemcpyDeviceToHost));
    if (!lastSources) return nullptr;  // Resident simplification consumes the device links.
    s.host.resize(retained);
    if (retained) check(cudaMemcpy(s.host.data(),d.out,retained*sizeof(WindowLink),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(lastSources,d.src+n-width,width*sizeof(HaploIndex),cudaMemcpyDeviceToHost));
    return s.host.data();
}
