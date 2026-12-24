// A deep parent can have hundreds of disjoint child intervals. Gather
// all intersections with surviving ancestry, then process their endpoint
// coordinates in parallel. Include incoming endpoints for partial roots.
struct WFInterval { int left, right, label; };
template<int size> __device__ bool wfTileSweep(WFWork w,int p,WFNode node,int length,
                                              int beginAt,int endAt,int &tail) {
    constexpr int capacity=512, items=2*capacity/size;
    using Scan=cub::BlockScan<int,size>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ WFInterval intervals[capacity];
    __shared__ int points[2*capacity], labels[2*capacity], used, base;
    __shared__ unsigned short degrees[2*capacity];
    int tid=threadIdx.x;
    if (!tid) used=0;
    __syncthreads();
    auto add=[&](int left,int right,int label) {
        int slot=atomicAdd(&used,1);
        if (slot<capacity) intervals[slot]={left,right,label};
    };
    for (int j=node.first+tid;j<node.stop;j+=size) {
        WFEdge e=w.edges[j];
        if (e.right<=beginAt || e.left>=endAt) continue;
        e.left=max(e.left,beginAt);
        e.right=min(e.right,endAt);
        if (w.flags[e.child]&1) add(e.left,e.right,e.child);
        else {
            for (int k=wfFirstOverlap(w,e.child,e.left);k>=0;) {
                Segment s=w.segments[k];
                if (s.left>=e.right) break;
                if (s.right>e.left) add(max(s.left,e.left),min(s.right,e.right),s.label);
                k=s.successor(k);
            }
        }
    }
    int coverage=w.complete ? (node.incoming<0 ? 0 : length) : w.covered[p];
    if (!tid && coverage && coverage<length)
        for (int j=node.incoming;j>=0;j=w.next[j]) add(w.edges[j].left,w.edges[j].right,-1);
    __syncthreads();
    int n=used;
    if (n>capacity) return false;
    if (!n) return true;
    // Give equal coordinates distinct ranks in input order. Each
    // thread ranks a pair of endpoints against the same shared rows.
    for (int row=tid;row<n;row+=size) {
        WFInterval q=intervals[row];
        int left=0,right=0;
        for (int j=0;j<n;++j) {
            auto other=intervals[j];
            left+=int(other.left<q.left || (other.left==q.left && j<row));
            left+=int(other.right<q.left || (other.right==q.left && j<row));
            right+=int(other.left<q.right || (other.left==q.right && j<row));
            right+=int(other.right<q.right || (other.right==q.right && j<row));
        }
        points[left]=q.left;
        points[right]=q.right;
    }
    __syncthreads();
    int flags=w.flags[p];
    for (int row=tid;row<n;row+=size) {
        int arity[2]={0,0};
        int a=points[2*row], b=points[2*row+1], child[2]={-1,-1};
        bool parent[2]={coverage==length,coverage==length};
        for (int j=0;j<n;++j) {
            auto other=intervals[j];
#pragma unroll
            for (int k=0;k<2;++k) {
                int x=k ? b : a;
                if (other.left<=x && x<other.right) {
                    if (other.label<0) parent[k]=true;
                    else { ++arity[k]; child[k]=other.label; }
                }
            }
        }
#pragma unroll
        for (int k=0;k<2;++k) {
            bool retain=arity[k] && (flags || arity[k]>1 || !parent[k]);
            degrees[2*row+k]=arity[k];
            labels[2*row+k]=retain ? p : child[k];
        }
    }
    __syncthreads();
    // Adjacent equal labels form a single segment. Its start and end
    // are written by different endpoints to disjoint scalar fields.
    int begin[items]={}, offset[items], count;
    if (!(flags&1)) {
#pragma unroll
        for (int k=0;k<items;++k) {
            int j=items*tid+k;
            begin[k]=j<2*n && labels[j]>=0 && (!j || labels[j]!=labels[j-1]);
        }
    }
    Scan(scan).ExclusiveSum(begin,offset,count);
    if (!tid) {
        base=count ? atomicAdd(w.sizes+1,count) : 0;
        if (base>w.segmentCapacity-count) atomicExch(w.sizes+2,1);
        else if (count) {
            if (tail<0) {
                w.nodes[p].head=base;
                w.nodes[p].stop=-count;
            } else w.segments[tail].next=base;
            tail=base+count-1;
        }
    }
    __syncthreads();
    if (items*tid>=2*n || base>w.segmentCapacity-count) return true;
#pragma unroll
    for (int k=0;k<items;++k) {
        int j=items*tid+k;
        if (j>=2*n) break;
        int x=points[j], label=labels[j];
        int old=j ? labels[j-1] : -1;
        if (!(flags&1) && old!=label) {
            int slot=base+offset[k];
            if (old>=0) w.segments[slot-1].right=x;
            if (label>=0) {
                w.segments[slot].left=x;
                w.segments[slot].label=label;
                w.segments[slot].next=offset[k]-count;
            }
        }
        if (label==p && j+1<2*n && x<points[j+1]) {
            int at=atomicAdd(w.sizes,int(degrees[j]));
            if (at>w.capacity-int(degrees[j])) { atomicExch(w.sizes+2,1); return true; }
            int right=int(degrees[j])==1 && !flags ? -points[j+1] : points[j+1];
            for (int t=0;t<n;++t) {
                auto other=intervals[t];
                if (other.label>=0 && other.left<=x && x<other.right)
                    w.result[at++]={x,right,p,other.label};
            }
        }
    }
    return true;
}

// Highly recombinant spatial pedigrees can exceed shared memory even
// when only two descendants overlap at a given base. Split a long sweep
// at genomic coordinates, preserving a monotone chain of segment chunks.
// The normal squash pass joins adjacent edge fragments at these cuts.
template<int size> __device__ void wfBlockSweep(WFWork w,int p,int length) {
    WFNode node=w.nodes[p];
    int tail=-1,lo=0,hi=length;
    while (lo<length) {
        bool done=wfTileSweep<size>(w,p,node,length,lo,hi,tail);
        __syncthreads();
        if (done) {
            lo=hi;
            hi=length;
        } else if (!w.complete || hi-lo<=1) {
            // All intervals overlap a single coordinate. A partial
            // result must be discarded if any earlier tile was emitted.
            if (!threadIdx.x) {
                if (lo==0) wfSweep(w,p,length);
                else atomicExch(w.sizes+2,1);
            }
            return;
        } else hi=lo+(hi-lo)/2;
    }
}
// Start the wider families first so other blocks can sweep the narrow
// ones concurrently. Every dependency is published at the level barrier.
template<bool complete> __global__ void __launch_bounds__(wideThreads,4) wfCombinedAdvance(WFWork w,int n,int depth,int length) {
    w.complete=complete;
    int count=w.counts[2*depth],wide=w.counts[2*depth+1];
    int *current=w.order+(depth&1)*n;
    int *next=w.order+((depth+1)&1)*n;
    int block=blockIdx.x;
    for (;block<wide;block+=gridDim.x) {
        int p=current[n-1-block];
        wfBlockSweep<wideThreads>(w,p,length);
        __syncthreads();
        wfRelease(w,p,next,depth,threadIdx.x,blockDim.x,n);
        __syncthreads();
    }
    int first=(block-wide)*blockDim.x/32+threadIdx.x/32;
    for (int i=first;i<count;i+=blockDim.x*gridDim.x/32) {
        int p=current[i];
        wfWarpSweep<complete>(w,p,length,w.nodes[p]);
        wfRelease(w,p,next,depth,threadIdx.x%32,32,n);
    }
}
