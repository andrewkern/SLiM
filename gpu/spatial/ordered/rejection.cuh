// sampleNearbyPoint consumes a uniform only after an in-bounds draw.
// Predict offsets with integer pixel coordinates, then verify each chain
// in binary64 on the device before changing positions or the PCG stream.
namespace region {
// Two 26-bit lanes hold displacements in [0,2*unit), biased by
// one habitat width. Adding the origin leaves a coordinate in bounds
// exactly when the two top bits in that lane are 01. Reserve the
// remaining 12 bits for the map rank, radial cutoff and draw count.
using Key=uint64_t;
constexpr Key unit=1ull<<24;
struct Workspace {
    GPUTransfer<Key> keys;
    GPUTransfer<Key> source;
    GPUTransfer<unsigned short> owner;
    GPUArray<int> ids;
    GPUArray<double2> moved;
    int pending=0;
};
static Workspace &workspace() { static Workspace w; return w; }
__global__ void daughters(int n,const Birth *children,Ranks *ranks) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned mask=__ballot_sync(0xffffffffu,i<n && !children[i].male);
    if (i<n && !(i&31)) ranks[i/32].flags=mask;
}
__global__ void origins(MovementPlan p,int n,const Birth *children,const double2 *xy,
                        const Ranks *ranks,const int *females,int *ids,Key *source) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int dest=i,id;
    double2 pos;
    if (i<p.children) {
        int k=rank(ranks[i/32],i);
        dest=children[i].male ? *females+i-k : k;
        pos=xy[children[i].first/2];
        id=i;
    } else {
        int j=i-p.children;
        if (j>=p.older.females) j+=p.females-p.older.females;
        pos=xy[j];
        id=~j;
    }
    auto &s=p.surface;
    ids[dest]=id;
    source[dest]=Key(__double2uint_rn((pos.x-s.bounds.x0)/s.bounds.width*unit)) |
                 (Key(__double2uint_rn((pos.y-s.bounds.y0)/s.bounds.height*unit))<<26);
}
__global__ void project(MovementPlan plan,WFTimeline timeline,int n,const motion::Trial *trials,
                        const double *levels,int count,Key *keys) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const auto &box=plan.surface.bounds;
    auto p=motion::proposal(timeline,n,trials,plan.sd,plan.maximum,i);
    int words=abs(p.end)-i;
    if (words<2 || words>8) {keys[i]=0;return;}
    auto offset=[](double v) {
        return Key(__double2uint_rn(fmin(2.*unit-1.,fmax(0.,unit+v*unit))));
    };
    int a=0,b=count-1;
    while (a<b) {
        int m=(a+b)/2;
        if (p.level>levels[m]) a=m+1;
        else b=m;
    }
    keys[i]=offset(plan.sd*p.x/box.width) | (offset(plan.sd*p.y/box.height)<<26) |
        (Key(a)<<52) | (Key(p.end<0)<<60) | (Key(words-1)<<61);
}
static int predict(const MovementPlan &p,const unsigned char *map,const Key *keys,int budget,int &childDraws) {
    TreeClock timer("spatial_predict");
    auto &w=workspace();
    constexpr Key outside=(3ull<<24)|(3ull<<50),bias=(1ull<<24)|(1ull<<50);
    constexpr Key far=1ull<<60,rank=255ull<<52;
    auto *owner=w.owner.host;
    std::memset(owner,0,(budget+4)*sizeof(*owner));
    int at=0;
    for (int i=0;i<p.children;++i) {
        // Remove both biases once per child. Borrow out of x also
        // marks x as outside, so it cannot affect a valid map index.
        auto src=w.source.host[i]-bias;
        for (;;) {
            if (at>=budget) return 0;
            auto k=keys[at];
            if (!k) return 0;
            owner[at]=i+1;
            at+=1+int(k>>61);
            auto pos=src+k;
            // Rank zero passes at every cell, including the minimum.
            if (!(pos&(outside|far|rank))) { ++at; break; }
            if (pos&(outside|far)) continue;
            ++at;
            Key x=pos&(unit-1),y=(pos>>26)&(unit-1);
            auto col=(x*(p.surface.cols-1)+unit/2)>>24,row=(y*(p.surface.rows-1)+unit/2)>>24;
            if (((k>>52)&255)<=map[col+row*p.surface.cols]) break;
        }
    }
    childDraws=at;
    // Adult movement only reprises out-of-bounds proposals and never
    // consumes an extra uniform. The next offset is independent of i.
    for (int i=p.children;i<p.size();) {
        if (at>=budget || !keys[at]) return 0;
        auto k=keys[at];
        auto pos=w.source.host[i]+k-bias;
        owner[at]=i+1;
        at+=1+int(k>>61);
        i+=!(pos&outside);
    }
    // A speculative trial near the end of the window can use words
    // outside this tick's reserved prefix. Replay from its checkpoint.
    if (at>budget) return 0;
    owner[at]=p.size()+1;
    return at;
}
// Offsets of consecutive trials are separated by at least two PCG
// words. The two possible successors (with or without a uniform) are
// adjacent. Only the predicted successor can have a nonzero owner. Check
// the transition and its owner together, independently at each start.
__global__ void verify(MovementPlan p,WFTimeline timeline,int budget,int used,const motion::Trial *trials,
                       const unsigned short *owner,
                       const int *ids,const Birth *children,const double2 *xy,const double *cells,
                       double2 *moved,int *failed) {
    int at=blockIdx.x*blockDim.x+threadIdx.x;
    if (at>=used || !owner[at]) return;
    int i=int(owner[at])-1,id=ids[i];
    bool sample=id>=0;
    auto src=xy[sample ? children[id].first/2 : ~id];
    auto t=motion::proposal(timeline,budget,trials,p.sd,p.maximum,at);
    if (!t.end) {atomicExch(failed,1); return;}
    auto &s=p.surface;
    double sd=sample ? p.sd : p.velocity;
    double2 q{__dadd_rn(src.x,__dmul_rn(sd,t.x)),__dadd_rn(src.y,__dmul_rn(sd,t.y))};
    bool ok=(!sample || t.end>0) && s.bounds.contains(q.x,q.y);
    int next=abs(t.end);
    if (ok && sample) {
        ++next;
        ok=t.level<=mapValue(s,cells,q);
    }
    if (next>used || owner[next]!=i+1+int(ok)) atomicExch(failed,1);
    else if (ok) moved[i]=q;
}
__global__ void apply(int n,const int *ids,const double2 *values,Birth *children,double2 *xy) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int id=ids[i];
    if (id<0) xy[~id]=values[i];
    else {children[id].dx=values[i].x;children[id].dy=values[i].y;}
}
// With no active loci or pedigrees the offspring's crossover positions
// never need materializing. Reuse the sex permutation from dispersal.
// Parent positions have already been saved for any later age observation.
__global__ void admit(Cohort c,int tick,int adults,int females,int moving,const Birth *births,
                      const int *ids,const double2 *points,const motion::Totals *status,
                      HaploIndex *order,Summary *out,WFTotals arena,double *levels,int categories,
                      double increment,double correction) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int girls=status->count;
    if (i<categories)
        levels[i]=__dadd_rn(__dadd_rn(levels[i],increment),correction);
    if (!i) {
        *out=Summary{};
        out->oldestBirth=INT_MAX;
        out->arena=arena;
        out->candidateFemales=females+girls;
    }
    if (i<adults) order[i<females ? i : i+girls]=i;
    if (i>=moving) return;
    int id=ids[i];
    if (id<0) {
        c.xy[~id]=points[i];
        return;
    }
    int j=adults+id;
    auto b=births[id];
    order[(b.male ? adults : females)+i]=j;
    c.xy[j]=points[i];
    c.values[j]={1.,1.,tick,b.male ? Member::Son : Member::Newborn,
                 float(tick-c.values[b.first/2].birth),~id};
    c.runs[2*j]=c.runs[2*j+1]={};
}
static void admitAll(Cohort c,const Demography &d,const Birth *children,HaploIndex *order,Summary *out,WFTotals arena) {
    auto &w=workspace();
    auto &s=storage();
    admit<<<blocks(std::max(s.categories,std::max(d.adults,w.pending))),threads>>>(c,d.tick,d.adults,d.grid.females,
        w.pending,children,w.ids.data,w.moved.data,&broods::workspace().response.device.header->motion,order,out,
        arena,s.raster.data,s.categories,d.surface.increment,d.surface.correction);
    check(cudaGetLastError());
    w.pending=0;
}

// With positive survival probabilities below one, every candidate
// consumes a draw. Speculate on this common case and replay the ordered
// survival pass from the original checkpoint for any exception.
__global__ void survive(Cohort c,Demography d,WFTimeline timeline,const HaploIndex *order,
                        const double *local,const double *high,const double *raster,Ranks *ranks,Summary *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    bool keep=false;
    int n=d.adults+d.births;
    if (!k) out->draws=n;
    if (k<n) {
        int i=order[k];
        auto &member=c.values[i];
        double lo=d.surface.adult,hi=lo;
        if (d.tick-member.birth<d.surface.maturation) {
            double rho=__ddiv_rn(d.capacity,mapValue(d.surface,raster,c.xy[i]));
            lo=viability(1.,rho,high[i],d.surface.juvenile);
            hi=viability(1.,rho,local[i],d.surface.juvenile);
        }
        auto s=wf_loop::advance(timeline,k);
        double u=double(wf_events::next(s)>>11)*(1./9007199254740992.);
        keep=u<hi;
        if (!(lo>0. && hi<1.) || (keep && u>=lo)) atomicExch(&out->ambiguous,1);
        member.fitness=hi;
    }
    unsigned mask=__ballot_sync(0xffffffffu,keep);
    if (!(k&31) && k<n) ranks[k/32].flags=mask;
}
static void commit(Birth *children,double2 *xy) {
    auto &w=workspace();
    apply<<<blocks(w.pending),threads>>>(w.pending,w.ids.data,w.moved.data,children,xy);
    check(cudaGetLastError());
    w.pending=0;
}
}

int sampleNearby(const MovementPlan &p,int budget,const unsigned char *map,int &childDraws) {
    auto &s=storage();
    auto &m=motion::workspace();
    auto &w=region::workspace();
    int n=p.size();
    if (p.children<1 || n<128 || n>=65535 || p.sd!=p.velocity || p.surface.cols>2048 || p.surface.rows>2048 ||
        budget>1000000 || !motion::prepare(p.seed,budget+p.trialOffset,p.trialOffset>0)) return 0;
    auto &response=broods::workspace().response;
    auto *status=&response.device.header->motion;
    m.ranks.reserve((p.children+31)/32);
    w.source.reserve(n);
    w.owner.reserve(budget+4);
    w.ids.reserve(n);
    w.moved.reserve(n);
    auto *xy=s.bank[s.current].xy.data;
    WFTimeline timeline{p.seed,0,0,s.powers.data};
    auto *trials=m.trials.data+p.trialOffset;
    w.keys.reserve(budget);
    region::project<<<blocks(budget),threads>>>(p,timeline,budget,trials,s.raster.data,s.categories,w.keys.device);
    w.keys.receive(budget);
    region::daughters<<<blocks(p.children),threads>>>(p.children,s.births.device,m.ranks.data);
    prefix<<<1,512>>>(m.ranks.data,(p.children+31)/32,&status->count);
    region::origins<<<blocks(n),threads>>>(p,n,s.births.device,xy,m.ranks.data,&status->count,
        w.ids.data,w.source.device);
    w.source.receive(n);
    check(cudaStreamSynchronize(nullptr));
    int used=region::predict(p,map,w.keys.host,budget,childDraws);
    if (!used) return 0;
    check(cudaMemcpyAsync(w.owner.device,w.owner.host,(used+1)*sizeof(unsigned short),cudaMemcpyHostToDevice));
    region::verify<<<blocks(used),threads>>>(p,timeline,budget,used,trials,
        w.owner.device,w.ids.data,
        s.births.device,xy,s.raster.data,w.moved.data,&status->end);
    check(cudaGetLastError());
    // Validate the whole batch before advancing either stream, changing
    // positions or recording any family. A miss needs no rollback.
    response.receiveHeader();
    check(cudaStreamSynchronize(nullptr));
    if (response.host.header->motion.end || std::getenv("SLIM_GPU_TEST_MOVEMENT_RETRY")) return -1;
    w.pending=n;
    return used;
}
