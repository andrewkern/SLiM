// Build SLiM's implicit 2D k-d tree from two sorted lists. Within every
// interval the primary list already has the correct upper median. Stable
// partitioning the other list at that rank produces the two sorted lists
// for each child, with axes exchanged. A coordinate tie may make the
// median depend on std::nth_element. Flag those for native construction.
#pragma once
#include <cub/device/device_radix_sort.cuh>
#include "gpu/common/runtime_buffers.cuh"

namespace ordered {
constexpr int tile = 256;
inline int groups(int n) {return (n+tile-1)/tile;}
// Sort the most significant half of each IEEE double. Equal keys are
// then ranked by the full coordinate. The permutation remains well
// defined even for signed zero, ties and unusually dense key buckets.
__device__ unsigned key(double x) {
    unsigned hi=unsigned(__double_as_longlong(x==0. ? 0. : x)>>32);
    return hi^(hi>>31 ? 0xffffffffu : 0x80000000u);
}
struct Input { const double2 *xy; const int *indices; int n; };
__global__ void axes(Input src,Input *input,int capacity,unsigned *x,unsigned *y,int *ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=capacity) return;
    if (!i) *input=src;
    if (i>=src.n) {
        x[i]=y[i]=0xffffffffu;
        ids[i]=i;
        return;
    }
    double2 p=src.xy[src.indices ? src.indices[i] : i];
    x[i]=key(p.x);
    y[i]=key(p.y);
    ids[i]=i;
}
template<bool y> __device__ int refine(int i,int n,const unsigned *keys,const int *ids,
                                        const double2 *points,const int *indices,int *tie) {
    const unsigned value=keys[i];
    if ((!i || keys[i-1]!=value) && (i+1==n || keys[i+1]!=value)) return i;
    auto coord=[&](int k) {
        int id=ids[k];
        auto p=points[indices ? indices[id] : id];
        return y ? p.y : p.x;
    };
    double a=coord(i);
    int rank=i,seen=0;
    for (int j=i-1;j>=0 && keys[j]==value && seen<32;--j,++seen) {
        double b=coord(j);
        if (a==b) atomicExch(tie,1);
        if (b>a) --rank;
    }
    for (int j=i+1;j<n && keys[j]==value && seen<32;++j,++seen) {
        if (coord(j)<a) ++rank;
    }
    // All members of a bucket over the limit retain their initial
    // positions. The caller will rebuild the exact tree on the host.
    if (seen==32) { atomicExch(tie,1); return i; }
    return rank;
}
__global__ void prepare(const Input *input,const unsigned *x,const unsigned *y,const int *a,const int *b,
                        int *first,int *second,int *rank,int *tie) {
    auto points=input->xy;
    auto indices=input->indices;
    int n=input->n;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int u=refine<false>(i,n,x,a,points,indices,tie);
    int v=refine<true>(i,n,y,b,points,indices,tie);
    first[u]=a[i];
    second[v]=b[i];
    rank[a[i]]=u;
}
// Every segment at a given depth has either floor(n/2^d) elements
// or one fewer. Compute exact boundaries from the path to the root.
__device__ int2 interval(int n,int depth,int group) {
    int lo=0,hi=n;
    for (int d=depth-1;d>=0;--d) {
        int mid=lo+(hi-lo)/2;
        if (group&(1<<d)) lo=mid+1;
        else hi=mid;
    }
    return {lo,hi};
}
__device__ int warpSum(int x) {
#if __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu,x);
#else
    for (int d=16;d>0;d/=2) x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
#endif
}
// One ballot per warp. The first kernel writes a local left prefix
// and one block total. For the normal cohort sizes, a warp can sum the
// preceding block totals directly, avoiding a global scan per level.
template<bool single> __global__ void partition(const Input *input,int depth,const int *other,int *rank,
                                               int *left,int *summary,int *out,int *result) {
    int n=input->n;
    int group=blockIdx.y;
    auto b=interval(n,depth,group);
    int i=b.x+blockIdx.x*blockDim.x+threadIdx.x,mid=(b.x+b.y)/2;
    int id=i<b.y ? other[i] : -1;
    int at=i<b.y ? rank[id] : -1;
    __shared__ int counts[32],pivot;
    unsigned mask=__ballot_sync(0xffffffffu,at>=0 && at<mid);
    int lane=threadIdx.x&31,warp=threadIdx.x/32;
    if (!lane) counts[warp]=__popc(mask);
    if (at==mid) {
        if (single) pivot=i;
        else summary[group]=i;
        result[mid]=id;
    }
    __syncthreads();
    int before=__popc(mask&((1u<<lane)-1));
    for (int j=0;j<warp;++j) before+=counts[j];
    if (!single && threadIdx.x+1==blockDim.x)
        summary[gridDim.y+group*gridDim.x+blockIdx.x]=before+int(at>=0 && at<mid);
    if (i>=b.y) return;
    if (single) {
        int j=at<mid ? b.x+before : at==mid ? mid : i+mid-b.x-before+int(i<pivot);
        rank[id]=j;
        out[j]=id;
    } else left[i]=at<mid ? ~before : before;
}
__global__ void scatter(const Input *input,int depth,const int *other,int *rank,
                        const int *left,const int *summary,int *out) {
    int n=input->n;
    int group=blockIdx.y;
    auto b=interval(n,depth,group);
    int i=b.x+blockIdx.x*blockDim.x+threadIdx.x,mid=(b.x+b.y)/2;
    int prior=0;
    auto *counts=summary+gridDim.y+group*gridDim.x;
    for (unsigned j=threadIdx.x&31;j<blockIdx.x;j+=32) prior+=counts[j];
    int base=warpSum(prior);
    if (i>=b.y) return;
    int p=summary[group],v=left[i];
    int j=v<0 ? b.x+base+(~v) : i==p ? mid : i+mid-b.x-(base+v)+int(i<p);
    int id=other[i];
    out[j]=id;
    rank[id]=j;
}

// Once a subtree fits in one block, convert to local ranks. Each lane
// tracks the current interval of its position. Ballots give the offsets
// for stable partitioning, without a device-wide scan per level.
__global__ void finish(const Input *input,int levels,const int *primary,const int *other,
                       const int *rank,int *out) {
    int start=0,end=input->n;
    for (int depth=levels-1;depth>=0;--depth) {
        int mid=(start+end)/2;
        if (blockIdx.x&(1u<<depth)) start=mid+1;
        else end=mid;
    }
    int k=threadIdx.x, len=end-start;
    __shared__ int ids[tile], location[tile], next[tile];
    __shared__ unsigned bits[2][tile/32];
    bool valid=k<len;
    int a=k, b=valid ? rank[other[start+k]]-start : k;
    if (valid) ids[k]=primary[start+k];
    int lo=valid ? 0 : k, hi=valid ? len : k+1;
    int at=b;
#pragma unroll
    for (int width=tile;width>1;width/=2) {
        int mid=(lo+hi)/2;
        unsigned left=__ballot_sync(0xffffffffu,at<mid);
        unsigned right=__ballot_sync(0xffffffffu,at>mid);
        if (!(k&31)) {
            bits[0][k/32]=left;
            bits[1][k/32]=right;
        }
        __syncthreads();
        int count=0;
        int side=at>mid;
        // A subtree no longer than 32 may still span two warps.
#pragma unroll
        for (int w=0;w<=(width+30)/32 && w<tile/32;++w) {
            int word=k/32-w;
            if (word>=lo/32) {
                unsigned mask=bits[side][word];
                if (!w) mask&=(1u<<(k&31))-1;
                if (word==lo/32) mask&=0xffffffffu<<(lo&31);
                count+=__popc(mask);
            }
        }
        int j=at<mid ? lo+count : at==mid ? mid : mid+1+count;
        next[j]=b;
        location[b]=j;
        __syncthreads();
        b=a;
        a=next[k];
        at=location[b];
        if (k<=mid) hi=mid+1-(k<mid);
        if (k>=mid) lo=mid+(k>mid);
        // Protect reads before the next overwrite, including by lanes
        // in another warp (the barrier after the ballots also suffices).
        __syncthreads();
    }
    if (valid) out[start+k]=ids[a];
}

// Capture the fixed work for a capacity, not for one population size.
// The axes kernel binds the live cohort and places padding beyond all
// finite coordinates. Actual medians and partitions use input->n.
struct Tree {
    GPUArray<unsigned> coords;
    GPUArray<unsigned char> scratch;
    GPUArray<int> lists;
    GPUArray<Input> input;
    GPUTransfer<int> duplicate;
    cudaGraphExec_t graph=nullptr;
    int capacity=0;
    ~Tree() { if (graph) cudaGraphExecDestroy(graph); }

    void record(int n) {
        if (graph) check(cudaGraphExecDestroy(graph));
        capacity=n;
        coords.reserve(4*n);
        lists.reserve(7*n);
        input.reserve(1);
        duplicate.reserve(1);
        unsigned *x=coords.data,*y=x+n,*sx=y+n,*sy=sx+n;
        int *ids=lists.data,*first=ids+n,*second=first+n,*temp=second+n;
        int *rank=temp+n,*left=rank+n,*pivot=left+n;
        size_t bytes=0;
        check(cub::DeviceRadixSort::SortPairs(nullptr,bytes,x,sx,ids,first,n,0,32));
        scratch.reserve(int(bytes));

        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        check(cub::DeviceRadixSort::SortPairs(scratch.data,bytes,x,sx,ids,first,n,0,32,stream));
        check(cub::DeviceRadixSort::SortPairs(scratch.data,bytes,y,sy,ids,second,n,0,32,stream));
        check(cudaMemsetAsync(duplicate.device,0,sizeof(int),stream));
        prepare<<<groups(n),tile,0,stream>>>(input.data,sx,sy,first,second,ids,temp,rank,duplicate.device);
        std::swap(first,ids);
        std::swap(second,temp);
        check(cudaMemcpyAsync(duplicate.host,duplicate.device,sizeof(int),cudaMemcpyDeviceToHost,stream));
        int depth=0;
        while ((n>>depth)>tile) {
            int width=n>>depth;
            if (width<=1024) {
                partition<true><<<dim3(1,1<<depth),((width+31)/32)*32,0,stream>>>(
                    input.data,depth,second,rank,left,pivot,temp,ids);
            } else {
                dim3 grid(groups(width),1<<depth);
                partition<false><<<grid,tile,0,stream>>>(input.data,depth,second,rank,left,pivot,temp,ids);
                scatter<<<grid,tile,0,stream>>>(input.data,depth,second,rank,left,pivot,temp);
            }
            std::swap(first,second);
            std::swap(first,temp);
            ++depth;
        }
        finish<<<1<<depth,tile,0,stream>>>(input.data,depth,first,second,rank,ids);
        check(cudaGetLastError());
        cudaGraph_t capture;
        check(cudaStreamEndCapture(stream,&capture));
        check(cudaGraphInstantiateWithFlags(&graph,capture,0));
        check(cudaGraphDestroy(capture));
        check(cudaStreamDestroy(stream));
    }
    const int *build(const double2 *xy,const int *indices,int n,cudaStream_t stream=nullptr) {
        if (!n) return nullptr;
        if (n>capacity || n<capacity/2) record(n+n/8);
        axes<<<groups(capacity),tile,0,stream>>>({xy,indices,n},input.data,capacity,
            coords.data,coords.data+capacity,lists.data);
        check(cudaGraphLaunch(graph,stream));
        return lists.data+capacity;
    }
};
}
