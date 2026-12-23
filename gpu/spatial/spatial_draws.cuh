// Classify all possible PCG64 positions before the length of each
// rejection chain is known. Only potential events need serial ordering.
using wf_gaussian::ktab;
using wf_gaussian::wtab;
using wf_gaussian::ytab;
// Most draws outside the inner rectangle either accept immediately,
// or reject and land in the next rectangle. For these cases the only
// floating-point result used from exp() is a decision. Leave a wide
// margin around the decision boundary and replay ambiguous cases,
// tails, and extended rejection chains with stock GSL on the host.
__device__ unsigned rejection(unsigned v,ParentSeed state) {
    unsigned i = v&127;
    if (i==127) return 0;
    double x = __dmul_rn(double(v>>8),wtab[i]);
    double u = double(wf_events::next(state)>>11)*(1./9007199254740992.);
    double y = __dadd_rn(ytab[i+1],__dmul_rn(ytab[i]-ytab[i+1],u));
    double gap = exp(-0.5*x*x)-y;
    if (fabs(gap)<=1.e-10) return 0;
    if (gap>0.) return Accepted;
    unsigned retry = wf_events::next(state);
    return (retry>>8)<ktab[retry&127] ? Retried : 0;
}

__global__ void candidates(ParentSeed seed,const WFJumps *powers,WFSingle model,CandidatePage *pages) {
    int first = 4*threadIdx.x;
    WFTimeline timeline{seed,0,0,powers};
    ParentSeed start = wf_loop::advance(timeline,blockIdx.x*wfPageSize+first);
    ParentSeed state = start;
    unsigned flags = 0;
    unsigned kinds = 0;
#pragma unroll
    for (int k=0;k<4;++k) {
        uint64_t v = wf_events::next(state);
        bool change = (v>>11)>model.limit;
        bool slow = (unsigned(v)>>8)>=ktab[v&127];
        flags |= unsigned(change || slow)<<k;
        kinds |= (unsigned(change)+2*unsigned(slow))<<(k*2);
    }
    using Prefix = cub::BlockScan<int,256>;
    __shared__ typename Prefix::TempStorage scratch;
    int index, count;
    Prefix(scratch).ExclusiveSum(__popc(flags),index,count);
    auto &out = pages[blockIdx.x];
    if (!threadIdx.x) out.count = count;
    if (count>CandidatePage::capacity) return;
    while (flags) {
        int k = __ffs(flags)-1;
        unsigned type = (kinds>>(k*2))&3;
        unsigned pos = 0;
        auto here = wf_events::multiply(start,powers->local[k]);
        uint64_t draw = wf_events::next(here);
        if (type&Slow) type |= rejection(unsigned(draw),here);
        if (type&Change) {
            uint16_t choice = 0;
            pos = wf_events::position(model,here,draw>>11,0,&choice);
            type |= unsigned(choice)<<TypeShift;
        }
        out.events[index++] = {uint16_t(first+k),uint16_t(type),pos};
        flags &= flags-1;
    }
}
static void scanPages(int pages,ParentSeed seed,const WFSingle &model) {
    auto &s = storage();
    auto out = s.draws.get(pages);
    candidates<<<pages,256>>>(seed,s.powers.data,model,out.pages);
    check(cudaGetLastError());
    s.draws.data.receive(out.bytes);
}
const CandidatePage *lookahead(int pages,ParentSeed seed,const WFSingle &model) {
    auto &s = storage();
    scanPages(pages,seed,model);
    check(cudaStreamSynchronize(nullptr));
    return s.draws.received().pages;
}

// Expand sparse corrections in the regular schedule (gamete, gamete,
// Gaussian, Gaussian). A strand refill comes before the gamete count.
__global__ void expand(int n,int len,const Shift *shifts,int2 *offsets) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>len) return;
    int prev = i ? shifts[i-1].at : 0;
    int at = i<len ? shifts[i].at : n-1;
    int first = i ? (prev<0 ? ~prev : prev)+1 : 0;
    int stop = (at<0 ? ~at : at)+1;
    int delta = i ? shifts[i-1].extra : 0;
    for (int j=first+int(threadIdx.x%32);j<stop;j+=32) {
        int2 value{delta,-1};
        if (j+1==stop && i<len && (j&2)) {
            if (at<0) value.y = i;
            else if (shifts[i].extra-delta==2) value.x += 2; // retry
        }
        offsets[j] = value;
    }
}
__device__ uint64_t draw(const WFTimeline &t,int at) {
    auto state = wf_loop::advance(t,at);
    return wf_events::next(state);
}
template<int perBirth>
__device__ int bit(const WFTimeline &t,int h,const int2 *offsets) {
    if (h<t.remaining) return (t.bits>>h)&1;
    int prior = (h-t.remaining)/63;
    int refill = t.remaining+prior*63;
    int j = 4*(refill/perBirth)+(refill%perBirth==perBirth-1);
    return (draw(t,j+prior+offsets[j].x)>>(h-refill))&1;
}
__device__ double gaussian(const WFTimeline &t,int at,int2 offset,const Shift *shifts) {
    if (offset.y>=0) return shifts[offset.y].gaussian;
    unsigned v = draw(t,at+offset.x);
    double x = __dmul_rn(double(v>>8),wtab[v&127]);
    return v&128 ? x : -x;
}
template<int perBirth>
__device__ void birthDraws(int i,Birth &b,WFTimeline t,const int2 *offsets,const Shift *shifts) {
    int last = perBirth*i+perBirth-1;
    b.male = perBirth==3 && bit<perBirth>(t,last-2,offsets);
    b.first += bit<perBirth>(t,last-1,offsets);
    b.second += bit<perBirth>(t,last,offsets);
    int x = 4*i+2+(last+63-t.remaining)/63;
    b.dx = gaussian(t,x,offsets[4*i+2],shifts);
    b.dy = gaussian(t,x+1,offsets[4*i+3],shifts);
}
void expandDraws(Storage &s,const Demography &d,const Shift *shifts) {
    auto &a = d.draws;
    s.offsets.reserve(4*d.births);
    expand<<<blocks(32*(a.changes+1)),threads>>>(4*d.births,a.changes,shifts,s.offsets.data);
}
