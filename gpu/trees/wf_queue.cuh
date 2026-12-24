// Complete, highly recombinant windows have many levels. Waiting for
// the slowest family at every level leaves most of the GPU idle. Let
// each completed family release its own parents instead. Kernel launch
// order still fences the first two (scalar) levels and the final sort.
namespace wf_queue {
using Atomic = cuda::atomic_ref<int,cuda::thread_scope_device>;
constexpr int warps = wideThreads/32, blocksPerGroup = 4;
constexpr int workersPerGroup = 1+(blocksPerGroup-1)*warps;
constexpr int maxGroups = 128, minNodes = 32768;
static_assert(maxGroups*workersPerGroup<=minNodes,"Worker tickets must fit in the first order array");
static_assert(scalarLevels==2,"The second scalar sweep leaves its output in the first order array");

// The two ends of the queue grow towards each other. Each internal
// node is enqueued once. Adding n to a wide node distinguishes it from
// a narrow one when a worker reads ahead into the opposite end.
struct Queue {
    int n;
    int *tickets, *nodes, *tail, *head, *remaining;
    __host__ __device__ Queue(WFWork w,int count,int depth)
        : n(count),tickets(w.order),nodes(w.order+count),tail(w.counts+2*depth),
          head(tail+2),remaining(w.counts+128) {} // keep idle polling off the hot counter line

    __device__ void release(WFWork w,int p,int lane,int stride) const {
        int first=w.nodes[p].incoming;
        for (int j=lane;j<w.covered[p];j+=stride) {
            int parent=w.next[first+j];
            // The last incoming decrement must see every child's
            // segment writes before publishing this ready parent.
            int before=Atomic(w.pending[parent]).fetch_sub(1,cuda::memory_order_acq_rel);
            if ((before&~wideFamily)!=1) continue;
            bool wide=before&wideFamily;
            int slot=atomicAdd(tail+int(wide),1);
            int index=wide ? n-1-slot : slot;
            Atomic(nodes[index]).store(wide ? parent+n : parent,cuda::memory_order_release);
        }
    }

    __device__ void report(int &finished) const {
        if (finished) {
            Atomic(*remaining).fetch_sub(finished,cuda::memory_order_relaxed);
            finished=0;
        }
    }
    // A worker that yields keeps its outstanding ticket across launches.
    // The bounded wait avoids any assumption of simultaneous residency.
    __device__ int take(bool wide,int &slot,int &finished) const {
        if (slot<0) slot=atomicAdd(head+int(wide),1);
        if (slot>=n) return -1;
        int index=wide ? n-1-slot : slot;
        for (int spin=0;spin<(wide ? 1200 : 600);++spin) {
            int id=Atomic(nodes[index]).load(cuda::memory_order_acquire);
            if (id>=0) {
                if (wide!=(id>=n)) return -1;
                slot=-1;
                return wide ? id-n : id;
            }
            report(finished);
            if (!(spin&7) && !Atomic(*remaining).load(cuda::memory_order_relaxed)) break;
#if __CUDA_ARCH__ >= 700
            __nanosleep(512);
#endif
        }
        return -1;
    }
};

__global__ void start(WFWork w,Queue q,int workers) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned mask=__ballot_sync(0xffffffffu,i<q.n && w.nodes[i].first>=0);
    if (i>=q.n) return;
    // Dense windows can start with wide families, before scalar levels.
    int swept=i || q.tail==w.counts ? 0 : w.counts[0]+w.counts[2];
    if (!(i&31)) atomicAdd(q.remaining,__popc(mask)-swept);
    q.nodes[i]=i<q.tail[0] ? w.order[i] : i>=q.n-q.tail[1] ? w.order[i]+q.n : -1;
    if (i<workers) q.tickets[i]=-1;
}

template<bool wide> __device__ void consume(WFWork w,Queue q,int length,int worker) {
    __shared__ int target;
    int lane=wide ? threadIdx.x : threadIdx.x%32;
    int slot=-1,finished=0;
    if (!lane) slot=q.tickets[worker];
    for (;;) {
        int p=-1;
        if (!lane) p=q.take(wide,slot,finished);
        if (wide) {
            if (!lane) target=p;
            __syncthreads();
            p=target;
            __syncthreads();
        } else {
            __syncwarp();
            p=__shfl_sync(0xffffffffu,p,0);
        }
        if (p<0) break;
        if (wide) {
            wfBlockSweep<wideThreads>(w,p,length);
            __syncthreads();
        } else {
            wfWarpSweep<true>(w,p,length,w.nodes[p]);
            __syncwarp();
        }
        q.release(w,p,lane,wide ? wideThreads : 32);
        if (wide) __syncthreads();
        else __syncwarp();
        ++finished;
    }
    if (!lane) {
        q.tickets[worker]=slot;
        q.report(finished);
    }
}

__global__ void __launch_bounds__(wideThreads,4) advance(WFWork w,Queue q,int length,int wide) {
    int worker=(blockIdx.x/blocksPerGroup)*workersPerGroup;
    int within=blockIdx.x%blocksPerGroup;
    if (within<wide) consume<true>(w,q,length,worker+within);
    else consume<false>(w,q,length,worker+wide+(within-wide)*warps+threadIdx.x/32);
}

static bool sweep(WFWork w,int n,int length,bool wideFirst) {
    static const int groups=[] {
        int device=0,sm=0;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device));
        return std::min(sm,maxGroups);
    }();
    int levels=wideFirst ? 0 : scalarLevels;
    // In a dense spatial window most work belongs to the multi-warp
    // queue. Keep at least one block for the short families it depends on.
    int wide=wideFirst ? 3 : 1;
    if (auto *value=std::getenv("SLIM_GPU_WIDE_BLOCKS"))
        wide=std::max(1,std::min(blocksPerGroup-1,std::atoi(value)));
    for (int depth=0;depth<levels;++depth)
        wfAdvance<<<std::min(512,(n+127)/128),128>>>(w,n,depth,length);
    Queue q(w,n,levels);
    start<<<(n+255)/256,256>>>(w,q,groups*workersPerGroup);
    int remaining=n;
    for (int pass=0;pass<maxDepth;++pass) {
        advance<<<groups*blocksPerGroup,wideThreads>>>(w,q,length,wide);
        int rows;
        check(cudaGetLastError());
        check(cudaMemcpy(&rows,q.remaining,sizeof(int),cudaMemcpyDeviceToHost));
        if (!rows) {
            if (std::getenv("SLIM_GPU_TREE_TIMING"))
                std::fprintf(stderr,"WF_QUEUE %d %d\n",pass+1,n);
            return true;
        }
        if (rows<0 || rows>=remaining) return false;
        remaining=rows;
    }
    return false;
}
}
