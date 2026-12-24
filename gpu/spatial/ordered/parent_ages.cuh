// With no pedigrees, mutations or trees, only meanParentAge can expose
// which male was drawn. Store the original coordinates, ages and uniform
// draws. On a read, replay the normal ordered pick for surviving cohorts.
// No random stream is consumed by the replay.
struct ParentHistory {
    struct Frame {
        int tick,start,males,births;
        Kernel kernel;
        InteractionType *interaction;
    };
    GPUArray<double2> xy;
    GPUArray<double> values;
    std::vector<Frame> frames;
    static constexpr int limit=1<<22;
    int used=0;
    bool defer=false;
};
static ParentHistory &parents() { static ParentHistory data; return data; }
bool deferredParents() { return parents().defer && !indexer().prefetched; }
void forgetParents() {
    auto &h=parents();
    h.frames.clear();
    h.used=0;
    h.defer=false;
}
// Only living individuals can expose their meanParentAge. Discard whole
// frames in batches once their youngest birth precedes the oldest survivor.
// Waiting for a half-empty arena makes each D2D copy non-overlapping.
void retireParents(int oldest) {
    auto &h=parents();
    if (h.used<(1<<18)) return;
    auto first=std::lower_bound(h.frames.begin(),h.frames.end(),oldest,
        [](const ParentHistory::Frame &f,int t) { return f.tick<t; });
    if (first==h.frames.end()) { forgetParents(); return; }
    int skip=first->start,keep=h.used-skip;
    if (keep>skip) return;
    check(cudaMemcpyAsync(h.xy.data,h.xy.data+skip,keep*sizeof(double2),cudaMemcpyDeviceToDevice));
    check(cudaMemcpyAsync(h.values.data,h.values.data+skip,keep*sizeof(double),cudaMemcpyDeviceToDevice));
    h.frames.erase(h.frames.begin(),first);
    for (auto &f:h.frames) f.start-=skip;
    h.used=keep;
}
__global__ void anyMale(const double2 *xy,int n,int receivers,int start,int males,
                        double radius2,unsigned char *eligible) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    bool hit=false;
    if (i<receivers) for (int j=start;j<start+males;++j) {
        double dx=__dsub_rn(xy[j].x,xy[i].x),dy=__dsub_rn(xy[j].y,xy[i].y);
        if (__dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy))<=radius2) { hit=true; break; }
    }
    eligible[i]=hit;
}
__global__ void capture(int n,const Birth *births,const double *draws,const double2 *xy,
                        const spatial::Member *values,int first,int males,double2 *out,double *keys) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<males) {
        out[i]=xy[first+i];
        keys[i]=values[first+i].birth;
    }
    if (i<n) {
        out[males+i]=xy[births[i].first/2];
        keys[males+i]=draws[i];
    }
}
static void saveParents(const double2 *xy,const spatial::Member *values,const Birth *births,int n,int tick) {
    auto &s=indexer();
    auto &h=parents();
    int end=h.used+s.males+n;
    h.xy.reserve(end,h.used);
    h.values.reserve(end,h.used);
    capture<<<groups(std::max(n,s.males)),tile>>>(n,births,s.draws.device,xy,values,s.first,s.males,
        h.xy.data+h.used,h.values.data+h.used);
    h.frames.push_back({tick,h.used,s.males,n,s.model.mating,s.model.exerters});
    h.used=end;
    check(cudaGetLastError());
}
__global__ void initializeReplay(int n,int offset,Birth *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]={0.,0.,2*(offset+i),0,false};
}
__global__ void ages(int n,int tick,const Birth *births,const double *keys,int *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=tick-int(keys[births[i].second/2]);
}
void recoverParents(spatial::Arrival *data,int n) {
    auto &h=parents();
    if (h.frames.empty()) return;
    std::map<int,std::vector<int>> live;
    for (int i=0;i<n;++i) {
        auto &m=data[i].member;
        if (m.node<0) live[m.birth].push_back(i);
    }
    auto &s=indexer();
    GPUArray<Birth> replay;
    GPUTransfer<int> age;
    for (const auto &f:h.frames) {
        auto found=live.find(f.tick);
        if (found==live.end()) continue;
        auto *xy=h.xy.data+f.start;
        auto *keys=h.values.data+f.start;
        View v{xy,s.build(xy,f.males,f.interaction),0,f.males,f.kernel};
        replay.reserve(f.births);
        age.reserve(f.births);
        initializeReplay<<<groups(f.births),tile>>>(f.births,f.males,replay.data);
        pick<<<groups(f.births),tile>>>(v,replay.data,f.births,keys+f.males);
        ages<<<groups(f.births),tile>>>(f.births,f.tick,replay.data,keys,age.device);
        check(cudaGetLastError());
        age.receive(f.births);
        check(cudaStreamSynchronize(nullptr));
        for (int index:found->second) {
            auto &m=data[index].member;
            m.meanParentAge=(m.meanParentAge+float(age.host[~m.node]))*.5f;
            m.node=0;
        }
    }
    forgetParents();
}
