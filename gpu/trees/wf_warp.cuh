// Deep WF frontiers have few parents but long lists of ancestry segments.
// Let a warp sweep one parent, advancing each child cursor monotonically.
// Wider families use the unrestricted sweep. All lanes agree on x and on
// the output segment for the next ancestor.
__device__ int wfMinimum(int end) {
#if __CUDA_ARCH__ >= 800
    return __reduce_min_sync(0xffffffffu,end);
#else
    for (int i=16;i;i/=2) end = min(end,__shfl_xor_sync(0xffffffffu,end,i));
    return end;
#endif
}
// Stage a parent's output so the warp allocates a consecutive chunk at
// a time. Successive segment loads by the next ancestor often share L1.
__device__ bool wfStoreSegments(WFWork w,int p,int &tail,int &size,Segment seg) {
    int lane = threadIdx.x%32;
    int k = !lane ? atomicAdd(w.sizes+1,size) : 0;
    k = __shfl_sync(0xffffffffu,k,0);
    if (k>w.segmentCapacity-size) {
        if (!lane) atomicExch(w.sizes+2,1);
        return false;
    }
    if (!lane) {
        if (tail<0) {
            w.nodes[p].head = k;
            w.nodes[p].stop = -size;
        }
        else w.segments[tail].next = k;
        tail = k+size-1;
    }
    if (lane<size) {
        seg.next = lane-size;
        w.segments[k+lane] = seg;
    }
    __syncwarp();
    size = 0;
    return true;
}
__device__ bool wfStoreEdges(WFWork w,WFEdge *buffer,int &size) {
    int lane = threadIdx.x%32;
    int k = !lane ? atomicAdd(w.sizes,size) : 0;
    k = __shfl_sync(0xffffffffu,k,0);
    if (k>w.capacity-size) {
        if (!lane) atomicExch(w.sizes+2,1);
        return false;
    }
    __syncwarp();
    for (int i=lane;i<size;i+=32) w.result[k+i] = buffer[i];
    __syncwarp();
    size = 0;
    return true;
}
// The outgoing edge range is dead once the parent sweep is finished.
// A negative stop now records the size of the first contiguous chunk.
// Recombinant descendants often only inherit its rightmost segments.
__device__ int wfFirstOverlap(WFWork w,int p,int x) {
    auto node=w.nodes[p];
    int k=node.head;
    if (k>=0 && x && node.stop<-1) {
        int last=k-node.stop-1;
        Segment end=w.segments[last];
        if (end.right<=x) return end.next;
        while (k<last) {
            int mid=k+(last-k)/2;
            if (w.segments[mid].right<=x) k=mid+1;
            else last=mid;
        }
    }
    return k;
}
struct WFChildCursor {
    Segment current{INT_MAX,INT_MAX,-1,-1};
    int cursor=-1, right=0;
    __device__ void init(WFWork w,int index,int stop) {
        if (index>=stop) return;
        auto e=w.edges[index];
        right=e.right;
        if (w.flags[e.child]&1) {
            current={e.left,e.right,e.child,-1};
            return;
        }
        cursor=wfFirstOverlap(w,e.child,e.left);
        while (cursor>=0) {
            auto s=w.segments[cursor];
            if (s.right>e.left) {
                if (s.left<right) {
                    current=s;
                    current.left=max(s.left,e.left);
                }
                return;
            }
            cursor=s.successor(cursor);
        }
    }
    __device__ int advance(WFWork w,int x,int &end) {
        // Gap boundaries with no surviving label on either side
        // need not interrupt the other children in the warp.
        if (x>=right) return -1;
        if (x>=current.right) {
            cursor=current.successor(cursor);
            if (cursor<0) { right=0; return -1; }
            current=w.segments[cursor];
        }
        if (current.left>=right) return -1;
        bool active=x>=current.left;
        end=min(end,active ? min(current.right,right) : current.left);
        return active ? current.label : -1;
    }
};
// One lane per child edge. In a window with complete coverage the
// root decision is constant for each parent, so no incoming search is
// needed in the interval loop.
template<bool complete> __device__ void wfWarpSweep(WFWork w,int p,int length,WFNode node) {
    constexpr unsigned all = 0xffffffffu;
    int lane = threadIdx.x%32;
    WFChildCursor child;
    child.init(w,node.first+lane,node.stop);
    bool root = complete && node.incoming<0;
    int rootEnd = complete || w.covered[p]==length ? length : 0, tail = -1, previous = -1;
    int flags = w.flags[p];
    int edgeCount = 0, segCount = 0, start = 0;
    Segment output{};
    __shared__ WFEdge storage[wideThreads/32][64];
    WFEdge *buffer = storage[threadIdx.x/32];
    for (int x=0;x<length;) {
        int end=length;
        int label=child.advance(w,x,end);
        unsigned active=__ballot_sync(all,label>=0);
        int count=__popc(active);
        bool unary = count==1 && !flags;
        if (!complete && unary && x>=rootEnd) {
            root = true;
            rootEnd = length;
            if (!lane) {
                for (int j=node.incoming;j>=0;j=w.next[j]) {
                    WFEdge incoming = w.edges[j];
                    if (x<incoming.left) rootEnd = min(rootEnd,incoming.left);
                    else if (x<incoming.right) { root = false; rootEnd = min(rootEnd,incoming.right); }
                }
            }
            root = __shfl_sync(all,int(root),0);
            rootEnd = __shfl_sync(all,rootEnd,0);
        }
        // When one long child is the only contributor, copy the whole
        // contiguous prefix ending before any other child can enter.
        // Keep its last segment open for the usual boundary merge.
        if (complete && unary && !root &&
            __any_sync(all,label>=0 && child.current.next<=-4)) {
            int source=__ffs(active)-1;
            int first=__shfl_sync(all,child.cursor,source);
            int n=__shfl_sync(all,-child.current.next,source);
            int limit=wfMinimum(lane==source ? child.right : end);
            Segment s{};
            if (lane<n) s=w.segments[first+lane];
            int take=__popc(__ballot_sync(all,lane<n && s.right<=limit));
            if (take>=3) {
                int initial=__shfl_sync(all,s.label,0);
                if (previous!=initial) {
                    if (previous>=0) {
                        if (lane==segCount) output={start,x,previous,-1};
                        if (++segCount==32 && !wfStoreSegments(w,p,tail,segCount,output)) return;
                    }
                    start=x;
                }
                if (!lane) s.left=start;
                int idx=(lane-segCount)&31;
                Segment item{__shfl_sync(all,s.left,idx),__shfl_sync(all,s.right,idx),
                             __shfl_sync(all,s.label,idx),-1};
                if (lane>=segCount && idx<take-1) output=item;
                segCount+=take-1;
                if (segCount>=32) {
                    int rest=segCount-32;
                    segCount=32;
                    if (!wfStoreSegments(w,p,tail,segCount,output)) return;
                    segCount=rest;
                    if (lane<rest) output=item;
                }
                int last=take-1;
                start=__shfl_sync(all,s.left,last);
                x=__shfl_sync(all,s.right,last);
                previous=__shfl_sync(all,s.label,last);
                int next=__shfl_sync(all,s.next,last);
                if (lane==source) {
                    child.cursor=first+last;
                    child.current={start,x,previous,next};
                }
                continue;
            }
        }
        end = wfMinimum(!complete && unary ? min(end,rootEnd) : end);
        int ancestor = -1;
        if (count && (!unary || root)) {
            if (label>=0) {
                int rank = __popc(active & ((1u<<lane)-1));
                buffer[edgeCount+rank] = {x,unary ? -end : end,p,label};
            }
            edgeCount += count;
            if (edgeCount>=32 && !wfStoreEdges(w,buffer,edgeCount)) return;
            ancestor = p;
        } else if (unary) {
            ancestor = __shfl_sync(all,label,__ffs(active)-1);
        }
        if (previous!=ancestor && !(flags&1)) {
            if (previous>=0) {
                if (lane==segCount) output = {start,x,previous,-1};
                if (++segCount==32 && !wfStoreSegments(w,p,tail,segCount,output)) return;
            }
            start = x;
        }
        previous = ancestor;
        x = end;
    }
    if (previous>=0 && !(flags&1)) {
        if (lane==segCount) output = {start,length,previous,-1};
        ++segCount;
    }
    if (segCount && !wfStoreSegments(w,p,tail,segCount,output)) return;
    if (edgeCount) wfStoreEdges(w,buffer,edgeCount);
}
