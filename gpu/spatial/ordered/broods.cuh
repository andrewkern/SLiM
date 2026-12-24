// Classify the two possible uses of each PCG64 position in parallel.
// A receiver with a nonempty neighborhood consumes the uniform for the
// mate, the uniforms in rpois(), and then that brood's pairs of gametes.
// A boolean-buffer refill occasionally inserts one extra word. Only
// these dependencies need to be resolved before CUDA expands the broods.
namespace motion {
struct Correction { int index,sign; double u,v; };
struct Totals { int corrections,count,end; };
}
namespace broods {
constexpr int receiversPerStep=8;
struct Code {
    unsigned char births,breaks;
    unsigned short span;
    __host__ __device__ int length() const {return breaks ? 2+2*breaks : 1;}
};
struct Checkpoint { int start,birth,refill,remaining; };
struct Status { ShuffleResult shuffle; int cuts,invalid; };
// Brood offsets and the rare normal corrections are needed together.
// Share one header, one pinned buffer and one device-to-host transfer.
// A standalone movement pass reserves no code column.
struct Header { Status order; motion::Totals motion; };
struct Response {
    struct View {
        Header *header;
        Code *codes;
        motion::Correction *patches;
        size_t bytes;
        View(void *base=nullptr,int n=0,int trials=0) {
            GPUBufferLayout p(base);
            p.take(header,1);
            p.take(codes,n);
            p.take(patches,trials ? trials/256+32 : 0);
            bytes=p.bytes;
        }
    };
    GPUTransfer<unsigned char> data;
    View host,device;
    void reserve(int n,int trials) {
        data.reserve(View(nullptr,n,trials).bytes);
        host=View(data.host,n,trials);
        device=View(data.device,n,trials);
        check(cudaMemsetAsync(device.header,0,sizeof(Header)));
    }
    void receiveHeader() { data.receive(sizeof(Header)); }
    void receive() { data.receive(host.bytes); }
};
struct Workspace {
    BroodSeed next{};
    GPUArray<Ranks> orderRanks;
    int preview=0;
    bool reuse=false;
    Response response;
    GPUTransfer<Checkpoint> steps;
    GPUArray<uint64_t> words;
    GPUArray<int> mothers,counts,positions,packed;
    GPUArray<unsigned char> scratch;
    GPUArray<WFEdit> changes;
};
static Workspace &workspace() {static Workspace w; return w;}

__global__ void gather(int n,const Ranks *ranks,const int *order,int *mothers) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto r=ranks[i/32];
    if (r.flags&(1u<<(i&31))) mothers[rank(r,i)]=order[i];
}
__device__ inline double uniform(uint64_t x) { return double(x>>11)*(1./9007199254740992.); }
__global__ void generate(WFTimeline timeline,int n,uint64_t threshold,uint64_t *words,Status *state) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    ParentSeed rng=wf_loop::advance(timeline,i);
    uint64_t value=wf_events::next(rng);
    // A rejection would shift the rest of the sequence. The native
    // scheduler can replay the uncommitted interval from its checkpoint.
    if (value>=threshold) atomicExch(&state->invalid,1);
    words[i]=value;
}
__global__ void classify(int n,BroodSeed p,const uint64_t *words,Code *codes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    double product=uniform(words[i+1]);
    int k=0;
    while (product>p.zeroBirths && k<63) {
        ++k;
        product=__dmul_rn(product,uniform(words[i+1+k]));
    }
    int c=0;
    if (uniform(words[i])>p.cdf[0]) {
        double u=(double(words[i+1]>>12)+.5)*(1./4503599627370496.);
        u=__dadd_rn(__dmul_rn(u,1.-p.cdf[0]),p.cdf[0]);
        c=1;
        while (c<BroodSeed::limit && u>p.cdf[c]) ++c;
    }
    codes[i]={static_cast<unsigned char>(k),static_cast<unsigned char>(c),0};
}
// Most groups of receivers fit entirely within the current 63-bit
// boolean cache. Speculate on that case at every possible starting word.
// A zero span means the host must step through this group explicitly.
constexpr int spanBits=11, spanMask=(1<<spanBits)-1;
template<int chunk> __global__ void measure(int n,Code *codes) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int pos=i,births=0;
    for (int k=0;k<chunk;++k) {
        if (pos>=n) return;
        int count=codes[pos].births;
        births+=count;
        if (births>=32) return;
        pos+=2+count;
        for (int j=0;j<2*count;++j) {
            if (pos>=n) return;
            int c=codes[pos].breaks;
            if (c>=BroodSeed::limit) return;
            pos+=c ? 2+2*c : 1;
        }
    }
    if (pos<=n && pos-i<=spanMask) codes[i].span=(births<<spanBits)|(pos-i);
}
__device__ inline int getBit(const uint64_t *words,int &cursor,uint64_t &bits) {
    if (bits==1) bits=words[cursor++]|(1ull<<63);
    int result=int(bits&1);
    bits>>=1;
    return result;
}
// The base offsets partition even a large cohort into short independent
// sequences. The host reconstructs the final cache from the last refill.
template<int chunk> __global__ void expandBroods(int n,const Checkpoint *steps,const Code *codes,const uint64_t *words,
                              uint64_t initial,bool sexual,const int *mothers,const double2 *points,
                              Birth *children,double *targets,WFEdit *edits,int *counts) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (chunk*k>=n) return;
    Checkpoint a=steps[k];
    int pos=a.start,out=a.birth;
    uint64_t bits=a.refill<0 ? initial : (words[a.refill]|(1ull<<63));
    bits>>=(63-__clzll(bits))-a.remaining;
    int end=min(n,chunk*(k+1));
    for (int j=chunk*k;j<end;++j) {
        int count=codes[pos].births;
        double target=uniform(words[pos]);
        pos+=2+count;
        if (!count) continue;
        int mother=mothers[j];
        auto p=points[mother];
        for (int b=0;b<count;++b) {
            bool male=sexual && getBit(words,pos,bits);
            int hap[2];
#pragma unroll
            for (int h=0;h<2;++h) {
                hap[h]=getBit(words,pos,bits);
                int g=2*out+h;
                auto code=codes[pos];
                if (edits) {
                    edits[g]={g,pos+3,code.breaks,0,0,0};
                    counts[g]=code.breaks;
                }
                pos+=code.length();
            }
            children[out]={p.x,p.y,2*mother+hap[0],hap[1],male};
            targets[out]=target;
            ++out;
        }
    }
}
// Draw all crossovers, including the alias draw preceding each position.
// Keep the sorted set of cuts for each gamete. The exponential-rate
// model can hit the same integer coordinate more than once.
__global__ void breakpoints(int n,const uint64_t *words,WFEdit *edits,uint64_t scale,
                             int *positions,int *counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto e=edits[i];
    int size=0;
    int *out=positions+e.cut;
    for (int j=0;j<e.cuts;++j) {
        int p=int(words[e.cut+2*j]/scale)+1;
        int index=0;
        while (index<size && out[index]<p) ++index;
        if (index<size && out[index]==p) continue;
        for (int h=size;h>index;--h) out[h]=out[h-1];
        out[index]=p;
        ++size;
    }
    counts[i]=size;
    edits[i].cuts=size;
}
__global__ void pack(int n,WFEdit *edits,const int *counts,const int *positions,int *cuts,Status *state) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int start=counts[i];
    auto op=edits[i];
    for (int j=0;j<op.cuts;++j) cuts[start+j]=positions[op.cut+j];
    edits[i].cut=start;
    if (i+1==n) state->cuts=start+op.cuts;
}

// Chasing these short, dependent offsets on the host is much faster
// than a single GPU lane reading a different cache line at every step.
// No positions, random variates or edge records are read here.
template<int chunk> static bool schedule(const Code *codes,int n,int budget,int perChild,int &remaining,int &refill,
                     Checkpoint *steps,int &births,int &pos) {
    TreeClock timer("spatial_brood_offsets");
    for (int i=0;i<n;i+=chunk) {
        if (pos>=budget) return false;
        if (pos+256<budget) __builtin_prefetch(codes+pos+256);
        steps[i/chunk]={pos,births,refill,remaining};
        int summary=codes[pos].span;
        int count=summary>>spanBits;
        int bits=count*perChild;
        if (summary && bits<=remaining && i+chunk<=n) {
            remaining-=bits;
            pos+=summary&spanMask;
            births+=count;
            continue;
        }
        for (int k=i;k<std::min(i+chunk,n);++k) {
            if (pos>=budget) return false;
            int offspring=codes[pos].births;
            if (offspring==63) return false;
            births+=offspring;
            pos+=offspring+2;
            for (int j=0;j<offspring;++j) {
                for (int h=0;h<2;++h) {
                    remaining-=h ? 1 : perChild-1;
                    if (remaining<0) {
                        remaining+=63;
                        refill=pos++;
                    }
                    if (pos>=budget || codes[pos].breaks>=BroodSeed::limit) return false;
                    pos+=codes[pos].length();
                }
            }
        }
    }
    return pos<=budget;
}
}

namespace motion {
static void enqueue(ParentSeed seed,int n);
}
void receiveBirths(int count) {
    storage().births.receive(count);
    check(cudaStreamSynchronize(nullptr));
}

template<int chunk> static int startBroods(const BroodSeed &p,const int *original,bool reuse,int &preview) {
    using namespace broods;
    auto &w=broods::workspace();
    auto &order=permutation::workspace();
    auto &s=storage();
    int receivers=p.females<0 ? p.n : p.females;
    double mean=p.receiving*p.fecundity;
    double expected=2.*p.receiving+(mean+10.*std::sqrt(mean)+32.)*(5.+4.*p.crossovers);
    if (!(expected>0. && expected<16000000.)) return {};
    int n=int(std::ceil(expected))+128;
    w.words.reserve(n+64);
    // Prepare normal trials from the same PCG stream while the exact
    // end of the brood schedule is still unknown. After the scan we can
    // start at the corresponding trial and leave expansion in flight.
    preview=0;
    if (p.perChild>0. && !p.segments && p.receiving && n<=1000000) {
        int cap=MovementPlan::budget(int(mean+5.*std::sqrt(mean)+16),p.movers,p.perChild);
        if (cap<=1000000) preview=n+cap;
    }
    w.response.reserve(n,preview);
    w.steps.reserve((p.n+chunk-1)/chunk);
    w.mothers.reserve(p.n);
    auto *status=&w.response.device.header->order;
    w.orderRanks.reserve((p.n+31)/32);
    queueOrder(p.n,p.shuffle,original,reuse,&status->shuffle,ordered::eligible(),receivers,w.orderRanks.data);
    gather<<<blocks(p.n),threads>>>(p.n,w.orderRanks.data,order.order.data,w.mothers.data);
    WFTimeline timeline{p.seed,0,0,s.powers.data};
    generate<<<blocks(n+64),threads>>>(timeline,n+64,p.scale*p.length,w.words.data,status);
    classify<<<blocks(n),threads>>>(n,p,w.words.data,w.response.device.codes);
    measure<chunk><<<blocks(n),threads>>>(n,w.response.device.codes);
    if (preview) motion::enqueue(p.seed,preview);
    check(cudaGetLastError());
    w.response.receive();
    return n;
}

// Keep the next permutation and raw PCG classifications speculative
// through late() and logging. In particular, do not overwrite the ranks
// for the previous viability pass or the previous shuffle buffer.
void prefetchBroods(const BroodSeed &p,bool reuse) {
    auto &s=storage();
    if (p.segments || p.perChild<=0. || !p.receiving || !p.perFamily() || p.n>1<<20) return;
    ordered::forecastEligible(s.bank[s.current].xy.data,p.n,p.females,p.receiving,p.movers-p.receiving,p.radius2);
    auto &w=broods::workspace();
    w.next=p;
    w.reuse=reuse;
    s.forecast=startBroods<1>(p,nullptr,reuse,w.preview);
}
template<int chunk> static BroodResult buildBroods(const BroodSeed &p,const int *original,bool reuse) {
    using namespace broods;
    auto &w=broods::workspace();
    auto &order=permutation::workspace();
    auto &s=storage();
    int preview=0,n=s.forecast;
    s.forecast=0;
    auto &q=w.next;
    if (n && chunk==1 && !original && reuse==w.reuse && !p.segments &&
        p.seed.low==q.seed.low && p.seed.high==q.seed.high && p.shuffle==q.shuffle &&
        p.n==q.n && p.females==q.females && p.receiving==q.receiving && p.movers==q.movers &&
        p.radius2==q.radius2 && p.length==q.length && p.fecundity==q.fecundity &&
        p.crossovers==q.crossovers && p.perChild==q.perChild)
        preview=w.preview;
    else n=startBroods<chunk>(p,original,reuse,preview);
    if (!n) return {};
    auto *status=&w.response.device.header->order;
    check(cudaStreamSynchronize(nullptr));
    auto *h=&w.response.host.header->order;
    if (h->invalid || h->shuffle.draws<0) return {};
    int active=h->shuffle.births;
    int count=0,draws=0,remaining=63-__builtin_clzll(p.bits),refill=-1,offset=0;
    if (!schedule<chunk>(w.response.host.codes,active,n,p.females<0 ? 2 : 3,remaining,refill,
                  w.steps.host,count,draws)) return {};
    if (active) {
        TreeClock timer("spatial_brood_expansion");
        int checkpoints=(active+chunk-1)/chunk;
        check(cudaMemcpyAsync(w.steps.device,w.steps.host,checkpoints*sizeof(Checkpoint),cudaMemcpyHostToDevice));
        s.births.reserve(std::max(count,1));
        if (p.segments) {
            w.changes.reserve(2*count);
            w.counts.reserve(2*count);
        }
        double *targets=ordered::deviceTargets(count);
        expandBroods<chunk><<<blocks(checkpoints),threads>>>(active,w.steps.device,w.response.device.codes,w.words.data,
            p.bits,p.females>=0,w.mothers.data,s.bank[s.current].xy.data,s.births.device,targets,
            p.segments ? w.changes.data : nullptr,w.counts.data);
        ordered::preselect(s.bank[s.current].xy.data,s.births.device,count);
        if (count && p.segments) {
            w.positions.reserve(n+4);
            w.packed.reserve(n);
            int m=2*count;
            breakpoints<<<blocks(m),threads>>>(m,w.words.data,w.changes.data,p.scale,w.positions.data,w.counts.data);
            size_t bytes=0;
            check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,w.counts.data,w.counts.data,m));
            w.scratch.reserve(int(bytes));
            check(cub::DeviceScan::ExclusiveSum(w.scratch.data,bytes,w.counts.data,w.counts.data,m));
            pack<<<blocks(m),threads>>>(m,w.changes.data,w.counts.data,w.positions.data,w.packed.data,status);
        }
        check(cudaGetLastError());
        if (count && draws+MovementPlan::budget(count,p.movers,p.perChild)<=preview)
            offset=draws;
        else if (count) {
            s.births.receive(count);
            if (p.segments) w.response.receiveHeader();
            check(cudaStreamSynchronize(nullptr));
        }
    }
    order.order.swap(order.previous);
    return {s.births.host,count,h->cuts,draws,h->shuffle.draws,refill,remaining,offset};
}
BroodResult prepareBroods(const BroodSeed &p,const int *original,bool reuse) {
    // A small set of highly fecund receivers can leave an entire cohort
    // in just one thread block. Give each family its own checkpoint.
    if (p.perFamily())
        return buildBroods<1>(p,original,reuse);
    return buildBroods<broods::receiversPerStep>(p,original,reuse);
}
