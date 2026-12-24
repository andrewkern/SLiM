// Overlapping generations. Store births in callback order for inheritance
// and recording, then apply SLiM's sex partition for viability draws.
#include "gpu/spatial/spatial_loop.h"
#include "gpu/spatial/text_writer.cuh"
#include "gpu/spatial/ordered/interaction.cuh"
#include "gpu/spatial/ordered/broods.h"
void slim_gpu::TreeTransfer::download(void *out,const void *device,size_t bytes) {
    check(cudaMemcpy(out,device,bytes,cudaMemcpyDeviceToHost));
}
bool slim_gpu::TreeTransfer::pin(void *data,size_t bytes) {
    if (cudaHostRegister(data,bytes,cudaHostRegisterDefault)==cudaSuccess) return true;
    cudaGetLastError();
    return false;
}
void slim_gpu::TreeTransfer::unpin(void *data) { check(cudaHostUnregister(data)); }

namespace spatial {
struct Cohort { double2 *xy; Member *values; WFRun *runs; };
struct Bank {
    GPUArray<double2> xy;
    GPUArray<Member> values;
    GPUArray<WFRun> runs;
    GPUArray<Family> families;
    Cohort reserve(int n,int keep=0) {
        xy.reserve(n,keep);
        values.reserve(n,keep);
        runs.reserve(2*n,2*keep);
        return {xy.data,values.data,runs.data};
    }
};
struct Ranks { unsigned flags; int base; };

// The host consumes the shuffle outcome and the sparse draw candidates
// at the same boundary. Return them in one asynchronous transfer.
struct DrawBuffer {
    struct View {
        ShuffleResult *shuffle;
        CandidatePage *pages;
        size_t bytes;
        View(void *ptr,int count) {
            GPUBufferLayout layout(ptr);
            layout.take(shuffle,1);
            layout.take(pages,count);
            bytes = layout.bytes;
        }
    };
    GPUTransfer<unsigned char> data;
    int pages = 0;
    View get(int count) {
        pages = count;
        auto bytes = View(nullptr,count).bytes;
        data.reserveInitialized(bytes);
        return View(data.device,count);
    }
    View received() const { return View(data.host,pages); }
};

struct Storage {
    Bank bank[2];
    int current = 0, used = 0, longest = 0, slots = 0;
    int pendingFitness = 0, forecast = 0;
    bool pendingSexOrder = false;
    double pendingRho = 0.;
    int pendingTick = 0;
    Surface pendingSurface{};
    GPUTransfer<Arrival,false> arrivals;
    GPUTransfer<Birth> births;
    DrawBuffer draws;
    GPUArray<int2> offsets;
    GPUTransfer<GPUNeighbors,false> answers;
    GPUTransfer<unsigned char> packet;
    GPUArray<uint8_t> samples;
    GPUArray<WFJumps> powers;
    GPUArray<Ranks> order;
    GPUArray<Entry> effects;
    GPUArray<int> raw, selected, counts, cells,deceased;
    GPUTransfer<unsigned char> dosages;
    GPUArray<HaploIndex> sources;
    GPUArray<double> raster;
    int categories=0;
    Storage() {
        // Same multiplicative PCG64 stream and jump table as the WF loop.
        WFJumps p;
        using Wide = unsigned __int128;
        Wide step = (Wide(2549297995355413924ULL)<<64) | 4865540595714422341ULL;
        Wide v = 1;
        for (auto &a : p.local) { a = {uint64_t(v),uint64_t(v>>64)}; v *= step; }
        step = v;
        v = 1;
        for (auto &a : p.base) { a = {uint64_t(v),uint64_t(v>>64)}; v *= step; }
        powers.upload(&p,1);
    }
    void query(const SpatialGridInfo &info,double2 *xy,int n,bool nearest) {
        search(info,xy,n,nearest,cells,answers);
    }
};
static Storage &storage() { static Storage s; return s; }
#include "gpu/spatial/surface.cuh"

template<bool read>
__global__ void transfer(Cohort c,Arrival *host,int n) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (read) {
        host[i] = {{c.xy[i].x,c.xy[i].y},c.values[i],{c.runs[2*i],c.runs[2*i+1]}};
    } else {
        c.xy[i] = {host[i].point.x,host[i].point.y};
        c.values[i] = host[i].member;
        c.runs[2*i] = host[i].copies[0];
        c.runs[2*i+1] = host[i].copies[1];
    }
}

Arrival *arrivalBuffer(int n) {
    auto &s = storage();
    s.arrivals.reserve(n);
    return s.arrivals.host;
}
void upload(int n,int used,int longest,const int *raw,const int *selected,
            int slots,const Entry *entries) {
    auto &s = storage();
    s.current = 0;
    ordered::forgetParents();
    s.forecast=0;
    s.pendingFitness = 0;
    s.used = used;
    s.longest = longest;
    s.slots = slots;
    // Crossover reservations can leave holes in both arrays. Neutral
    // alleles also leave unused slots in the selected array.
    s.raw.reserveInitialized(used+8*n);
    s.selected.reserveInitialized(used+8*n);
    s.effects.reserve(slots+n);
    s.raw.upload(raw,used);
    s.selected.upload(selected,used);
    s.effects.upload(entries,slots);
    check(cudaMemcpyAsync(s.arrivals.device,s.arrivals.host,n*sizeof(Arrival),cudaMemcpyHostToDevice));
    transfer<false><<<blocks(n),threads>>>(s.bank[0].reserve(2*n),s.arrivals.device,n);
    check(cudaGetLastError());
}

const GPUNeighbors *mates(int n,const SpatialGridInfo &info) {
    auto &s = storage();
    s.query(info,s.bank[s.current].xy.data,n,true);
    check(cudaGetLastError());
    s.answers.receive(n);
    check(cudaStreamSynchronize(nullptr));
    return s.answers.host;
}
GPUNeighbors *tieSnapshot(int n,Point *points) {
    auto &s = storage();
    static_assert(sizeof(Point)==sizeof(double2),"Unexpected XY layout");
    s.answers.receive(n);
    check(cudaMemcpy(points,s.bank[s.current].xy.data,n*sizeof(Point),cudaMemcpyDeviceToHost));
    return s.answers.host;
}
const double *juvenileDensities(int n,int females,Ages ages,DensityRead read) {
    auto &s=storage();
    return ordered::logDensity(s.bank[s.current].xy.data,n,females,ages,read);
}
Point *adultPoints(int n) {
    auto &s = storage();
    return ordered::adultPoints(s.bank[s.current].xy.data,n);
}
static bool predictedEligibility(const Weighted &model,int n,int females);
const unsigned char *mateAvailability(const Weighted &model,int n,int females,bool moved) {
    auto &s = storage();
    return ordered::available(model,s.bank[s.current].xy.data,n,females,moved,
        s.forecast && !moved && predictedEligibility(model,n,females));
}
double *targetBuffer(int n) { return ordered::targets(n); }

Birth *birthBuffer(int size) {
    auto &b = storage().births;
    b.reserve(size);
    return b.host;
}

#include "gpu/spatial/spatial_trees.cuh"
#include "gpu/spatial/spatial_draws.cuh"

__device__ int rank(Ranks r,int index) {
    return r.base + __popc(r.flags & ((1u<<(index&31))-1));
}
__device__ double fold(double v,double width) {
    while (v<0.) v=__dadd_rn(v,width);
    while (v>width) v=__dsub_rn(v,width);
    return v;
}
__global__ void inherit(Cohort c,Demography d,const Birth *births,const Ranks *order,HaploIndex *sources,
                        Entry *entries,const WFNew *added,int mutations,Summary *summary,
                        WFTimeline timeline,const int2 *offsets,const Shift *shifts,Records records,
                        const WFEdit *segments,const int *cuts,bool deferred) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i<mutations) entries[added[i].id] = added[i].effect;
    if (i>=(d.deviceOrder ? d.adults : d.births)) return;
    Birth b{};
    if (d.deviceOrder) {
        Ranks r = order[i/32];
        if (!(r.flags & (1u<<(i&31)))) return;
        b.first = births[i].first;
        b.second = births[i].second;
        i = rank(r,i);
    } else b = births[i];
    if (timeline.remaining>=0) {
        if (d.grid.females>=0) birthDraws<3>(i,b,timeline,offsets,shifts);
        else birthDraws<2>(i,b,timeline,offsets,shifts);
    }
    if (records.family) origins(i,b,c.values,d.adults,d.history,records,segments,cuts);
    const int child = d.adults+i;
    if (d.weighted) c.xy[child]=make_double2(b.dx,b.dy);
    else {
        double2 p = c.xy[b.first/2];
        // Match GSL's scale, Eidos's zero mean and the mother's coordinates
        // as three separate operations, including for host-sampled variates.
        double sigma = b.male ? d.draws.sonSigma : d.draws.sigma;
        double x = __dadd_rn(p.x,__dadd_rn(0.,__dmul_rn(sigma,b.dx)));
        double y = __dadd_rn(p.y,__dadd_rn(0.,__dmul_rn(sigma,b.dy)));
        if (x<0. || x>d.grid.width || y<0. || y>d.grid.height)
            atomicAdd(&summary->wrapped,1);
        c.xy[child] = make_double2(fold(x,d.grid.width),fold(y,d.grid.height));
    }
    float age1 = d.tick-c.values[b.first/2].birth, age2 = d.tick-c.values[b.second/2].birth;
    c.values[child] = {1.,1.,d.tick,b.male ? Member::Son : Member::Newborn,
                       deferred ? age1 : (age1+age2)*0.5f,deferred ? ~i : d.history.nodes+2*i};
    sources[2*i] = b.first;
    sources[2*i+1] = b.second;
    // With one segregating site, the inherited strand at that site
    // determines the entire run, even with many crossovers.
    for (int j=0;j<2;++j) {
        int src=j ? b.second : b.first;
        if (segments && d.locus>=0) {
            auto op=segments[2*i+j];
            for (int k=0;k<op.cuts && cuts[op.cut+k]<=d.locus;++k) src^=1;
        }
        c.runs[2*child+j] = c.runs[src];
    }
}

// MergeReproductionOffspring() orders adult females, daughters, adult
// males, sons. A permutation avoids copying genotypes and tree records.
__global__ void markFemales(int n,int adults,int females,const Member *values,Ranks *ranks) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    bool female = i<adults ? i<females : (i<n && values[i].original!=Member::Son);
    unsigned mask = __ballot_sync(0xffffffffu,female);
    if (i%32==0 && i<n) ranks[i/32].flags = mask;
}
__global__ void merge(int n,const Ranks *ranks,const Summary *summary,HaploIndex *order) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Ranks r = ranks[i/32];
    int before = rank(r,i);
    int k = r.flags&(1u<<(i&31)) ? before : summary->candidateFemales+i-before;
    order[k] = i;
}

__device__ double viability(double w,double rho,double local,double numerator=1.) {
    return __dmul_rn(w,__ddiv_rn(numerator,__dadd_rn(1.,__dmul_rn(rho,local))));
}
__global__ void fitness(Cohort c,Demography d,const Entry *effects,const int *selected,
                        const GPUNeighbors *neighbors,Ranks *ranks,const HaploIndex *order,const double *local,
                        double *high,int *ambiguous,const double *raster) {
    int k = blockIdx.x*blockDim.x+threadIdx.x;
    bool draw = false;
    if (k<d.adults+d.births) {
        int i = order ? order[k] : k;
        double w;
        // A late() block can introduce the selected allele into an
        // existing adult between two resident intervals.
        if (i<d.adults && d.locus<0) w = c.values[i].phenotype;
        else {
            auto a = c.runs[2*i], b = c.runs[2*i+1];
            Pair pair{{a.start,b.start},{a.start+a.selected,b.start+b.selected}};
            w = diploidProduct(effects,selected,pair,1.);
            c.values[i].phenotype = w;
        }
        if (d.surface.cols && !d.surface.maturation) {
            double value=__dadd_rn(mapValue(d.surface,raster,c.xy[i]),d.surface.fluctuation);
            if (value<d.surface.low || value>d.surface.high) w=0.;
        }
        double scaled,low=0.;
        if (d.surface.maturation) {
            if (d.tick-c.values[i].birth<d.surface.maturation) {
                double rho=__ddiv_rn(d.capacity,mapValue(d.surface,raster,c.xy[i]));
                scaled=viability(w,rho,local[i],d.surface.juvenile);
                if (high) low=viability(w,rho,high[i],d.surface.juvenile);
            } else scaled=low=__dmul_rn(w,d.surface.adult);
        } else {
            scaled = local ? viability(w,d.capacity,local[i]) :
                __dmul_rn(w,__ddiv_rn(d.capacity,__ddiv_rn(1.+neighbors[i].count,d.area)));
            if (high) low=viability(w,d.capacity,high[i]);
        }
        c.values[i].fitness = scaled;
        draw = !(scaled<=0. || scaled>=1.);
        if (high) {
            high[i]=low;
            // Stock does not advance the stream for guaranteed outcomes.
            if ((low<=0.)!=(scaled<=0.) || (low>=1.)!=(scaled>=1.))
                atomicExch(ambiguous,1);
        }
    }
    unsigned flags = __ballot_sync(0xffffffffu,draw);
    if (k%32==0 && k<d.adults+d.births) ranks[k/32].flags = flags;
}

__global__ void prefix(Ranks *ranks,int length,int *size) {
    using Scan = cub::BlockScan<int,512>;
    __shared__ typename Scan::TempStorage temp;
    int items = (length+511)/512, first = items*threadIdx.x;
    int end = min(length,first+items);
    int count = 0, base, total;
    for (int i=first;i<end;++i) count += __popc(ranks[i].flags);
    Scan(temp).ExclusiveSum(count,base,total);
    if (!threadIdx.x) *size = total;
    for (int i=first;i<end;++i) {
        ranks[i].base = base;
        base += __popc(ranks[i].flags);
    }
}
__global__ void selectSurvivors(int n,const Member *values,WFTimeline timeline,Ranks *ranks,
                                int *counts,int slots,const HaploIndex *order,
                                const double *low,int *ambiguous) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    for (int k=i;k<slots;k+=blockDim.x*gridDim.x) counts[k] = 0;
    bool keep = false;
    if (i<n) {
        Ranks r = ranks[i/32];
        double w = values[order ? order[i] : i].fitness;
        if (r.flags & (1u<<(i&31))) {
            auto s = wf_loop::advance(timeline,rank(r,i));
            double u = double(wf_events::next(s)>>11)*(1./9007199254740992.);
            keep = u<w;
            if (low && keep && u>=low[order ? order[i] : i]) atomicExch(ambiguous,1);
        } else keep = w>=1.;
    }
    unsigned flags = __ballot_sync(0xffffffffu,keep);
    if (i%32==0 && i<n) ranks[i/32].flags = flags;
}

// Each sex is sorted by birth tick. Resolve the two age cutoffs at
// their unique boundaries among candidates, using survivor ranks to
// count exactly how many of that sex remain up to each boundary.
__device__ inline void ageRanks(int i,int n,int cutoff,const Member *values,const HaploIndex *order,
                                 const Ranks *ranks,Summary *summary,int kept,bool keep) {
    int females=summary->candidateFemales;
    bool male=i>=females;
    int first=0;
    if (male && females) {
        int last=females-1;
        auto r=ranks[last/32];
        first=rank(r,last)+((r.flags>>(last&31))&1);
    }
    int birth=values[order ? order[i] : i].birth;
    if (keep && kept==first+1) atomicMin(&summary->oldestBirth,birth);
    if (birth>cutoff) return;
    int after=i+1==(male ? n : females) ? INT_MAX : values[order ? order[i+1] : i+1].birth;
    auto &ages=summary->ages;
    if (after>cutoff)
        (male ? ages.mature.males : ages.mature.females)=kept-first;
    if (birth<cutoff && after>=cutoff)
        (male ? ages.older.males : ages.older.females)=kept-first;
}

template<bool track> __global__ void survivors(int n,Cohort from,Cohort to,const Ranks *ranks,int *counts,const int *raw,
                          const Family *oldFamily,Family *newFamily,const HaploIndex *order,Summary *summary,int cutoff) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Ranks r = ranks[i/32];
    bool keep = r.flags & (1u<<(i&31));
    if (i+1==summary->candidateFemales) summary->females = rank(r,i)+keep;
    if (track) ageRanks(i,n,cutoff,from.values,order,ranks,summary,rank(r,i)+keep,keep);
    if (!keep) return;
    int k = rank(r,i);
    if (order) i = order[i];
    to.xy[k] = from.xy[i];
    to.values[k] = from.values[i];
    if (oldFamily) newFamily[k] = oldFamily[i];
    for (int h=0;h<2;++h) {
        auto a = from.runs[2*i+h];
        to.runs[2*k+h] = a;
        // Common mutations may occur in nearly every haplosome.
        // Fold equal slots in the current warp into one atomic.
        for (int j=0;j<a.full;++j) {
            int id = raw[a.start+j];
#if __CUDA_ARCH__ >= 700
            unsigned peers = __match_any_sync(__activemask(),id);
            if ((threadIdx.x&31)==__ffs(peers)-1) atomicAdd(counts+id,__popc(peers));
#else
            atomicAdd(counts+id,1);
#endif
        }
    }
}

__global__ void losses(int size,const int *registry,int *counts,uint32_t *removed,uint32_t *fixed,Summary *summary) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    bool lost = false, universal = false;
    if (i<size) {
        int id = registry[i];
        int copies = counts[id];
        if (size==1) summary->copies=copies;
        lost = copies==0;
        universal = !lost && copies==2*summary->survivors;
    }
    unsigned mask = __ballot_sync(0xffffffffu,lost);
    if (i%32==0 && i<size) removed[i/32] = mask;
    if (fixed) {
        mask = __ballot_sync(0xffffffffu,universal);
        if (i%32==0 && i<size) {
            fixed[i/32] = mask;
            if (mask) atomicExch(&summary->fixed,1);
        }
    }
}

// Lifetime reproductive output is a vector of deaths in population
// order. Keep it for materialization and reduce the two means used by
// automatic LogFile columns without reordering any individuals.
__global__ void lifeHistory(int n,int tick,const Member *members,const Family *families,
                            const Ranks *ranks,const HaploIndex *order,int *deaths,Summary *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned long long age=0,children=0;
    if (k<n) {
        Ranks r=ranks[k/32];
        int i=order ? order[k] : k;
        if (r.flags&(1u<<(k&31))) age=tick-members[i].birth;
        else {
            int count=families[i].offspring;
            deaths[k-rank(r,k)]=count;
            children=count;
        }
    }
    for (int j=16;j;j/=2) {
        age+=__shfl_down_sync(0xffffffffu,age,j);
        children+=__shfl_down_sync(0xffffffffu,children,j);
    }
    if (!(k&31)) {
        atomicAdd(&out->totalAge,age);
        atomicAdd(&out->totalOffspring,children);
    }
}
void readDeceased(int n,int *offspring) {
    if (n) check(cudaMemcpy(offspring,storage().deceased.data,n*sizeof(int),cudaMemcpyDeviceToHost));
}
__global__ void dosage(int n,const WFRun *copies,unsigned char *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) out[i]=copies[2*i].full+copies[2*i+1].full;
}
const unsigned char *alleleDosage(int n) {
    auto &s=storage();
    s.dosages.reserve(n);
    dosage<<<blocks(n),threads>>>(n,s.bank[s.current].runs.data,s.dosages.device);
    s.dosages.receive(n);
    check(cudaStreamSynchronize(nullptr));
    return s.dosages.host;
}

// Stage edits, displacement corrections and the live registry in one
// page-locked upload. The reply occupies only the beginning of that
// allocation. No CPU or GPU pointers cross address spaces implicitly.
struct Packet {
    Summary *summary;
    uint32_t *removed, *fixed;
    WFStack *stacks;
    wf_loop::Step *op;
    WFEdit *changes;
    WFNew *added;
    int *registry, *cuts;
    Shift *shifts;
    size_t reply, total;
    Packet(void *ptr,int registered,int mutations,int changesCount,int breaks,const Demography &d) {
        GPUBufferLayout layout(ptr);
        layout.take(summary,1);
        layout.take(removed,(registered+31)/32);
        layout.take(fixed,d.allowSubstitutions ? (registered+31)/32 : 0);
        layout.take(stacks,d.history.mutations ? mutations : 0);
        reply = layout.bytes;
        layout.take(op,1);
        layout.take(changes,changesCount);
        layout.take(added,mutations);
        layout.take(registry,registered);
        layout.take(cuts,breaks);
        layout.take(shifts,d.draws.changes);
        total = layout.bytes;
    }
};

// Until the next evolution the previous bank still contains every
// competitor, including the nonsurvivors. Reconstruct an observed
// fitness cache here, without consuming a single random variate.
__global__ void exactFitness(int n,const double *local,double rho,const HaploIndex *order,
                             const Ranks *ranks,Member *members,int tick,Surface surface,
                             const double2 *points,const double *raster) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto r=ranks[i/32];
    if (r.flags&(1u<<(i&31))) {
        auto &member=members[rank(r,i)];
        int j=order ? order[i] : i;
        if (!surface.maturation) member.fitness=viability(member.phenotype,rho,local[j]);
        else if (tick-member.birth<surface.maturation)
            member.fitness=viability(member.phenotype,__ddiv_rn(rho,mapValue(surface,raster,points[j])),
                                    local[j],surface.juvenile);
    }
}
static void resolveFitness() {
    auto &s=storage();
    if (!s.pendingFitness) return;
    int n=s.pendingFitness;
    auto *order=s.pendingSexOrder ? s.sources.data : nullptr;
    auto *xy=s.bank[1-s.current].xy.data;
    auto *summary=reinterpret_cast<Summary *>(s.packet.device);
    auto *local=s.pendingSurface.maturation ? ordered::juvenileDensity(xy,n,order,&summary->candidateFemales) :
        ordered::density(xy,n,order);
    exactFitness<<<blocks(n),threads>>>(n,local,s.pendingRho,order,s.order.data,s.bank[s.current].values.data,
        s.pendingTick,s.pendingSurface,xy,s.raster.data);
    check(cudaGetLastError());
    s.pendingFitness=0;
}
#include "gpu/spatial/spatial_format.cuh"
#include "gpu/spatial/spatial_shuffle.cuh"
#include "gpu/spatial/ordered/broods.cuh"
static bool predictedEligibility(const Weighted &model,int n,int females) {
    auto &q=broods::workspace().next;
    return model.maturation && n==q.n && females==q.females && model.mating.squared==q.radius2 &&
        model.reproducing.females==q.receiving && model.reproducing.size()==q.movers;
}
#include "gpu/spatial/ordered/movement.cuh"
#include "gpu/spatial/ordered/rejection.cuh"

Result evolve(const Demography &d,int slots,const int *registry,int registered,
              const WFEdit *edits,int changes,const int *cuts,int breaks,
              const WFNew *added,int mutations,const Shift *shifts) {
    Storage &s = storage();
    s.forecast=0;
    int n = d.adults+d.births;
    int words = (n+31)/32;
    if (d.weighted) ordered::finishSelection(s.bank[s.current].xy.data);
    Cohort c = s.bank[s.current].reserve(n,d.adults);
    Cohort next = s.bank[1-s.current].reserve(n);
    s.order.reserve(words);
    bool partition = d.grid.females>=0 && d.births;
    s.sources.reserve(partition ? std::max(n,2*d.births) : 2*d.births);
    s.effects.reserve(slots,s.slots);
    s.slots = slots;
    s.counts.reserve(std::max(1,slots));
    // Each edit can copy both parental runs at most once. The actual
    // allocator uses the two input lengths and the fresh mutation count.
    long long needed = s.used+2LL*s.longest*changes+mutations;
    if (needed>INT_MAX/2) {
        std::fprintf(stderr,"Spatial edit arena exhausted\n");
        std::exit(1);
    }
    s.raw.reserveInitialized(int(needed),s.used);
    s.selected.reserveInitialized(int(needed),s.used);
    auto layout = [&](void *memory) { return Packet(memory,registered,mutations,changes,d.prepared ? 0 : breaks,d); };
    s.packet.reserve(layout(nullptr).total);
    Packet host = layout(s.packet.host), device = layout(s.packet.device);
    std::memset(s.packet.host,0,host.reply);
    auto &h = *host.summary;
    h.candidateFemales = d.grid.females;
    h.oldestBirth=INT_MAX;
    h.arena.used = s.used;
    h.arena.longest = s.longest;
    auto *out = device.summary;
    if (mutations) std::memcpy(host.added,added,mutations*sizeof(WFNew));
    if (registered) std::memcpy(host.registry,registry,registered*sizeof(int));
    if (breaks && !d.prepared) std::memcpy(host.cuts,cuts,breaks*sizeof(int));
    if (changes) std::memcpy(host.changes,edits,changes*sizeof(WFEdit));
    if (d.draws.changes) std::memcpy(host.shifts,shifts,d.draws.changes*sizeof(Shift));
    auto &step = *new (host.op) wf_loop::Step{};
    step.stacks = device.stacks;
    step.entries = s.effects.data;
    // Parent and child runs share the append-only spatial arena.
    step.arena.raw = s.raw.data;
    step.parentRaw = step.arena.raw;
    step.arena.selected = s.selected.data;
    step.sources = s.sources.data;
    step.parents = c.runs;
    step.children = c.runs+2*d.adults;
    step.edits = device.changes;
    step.editCount = changes;
    step.added = device.added;
    step.cuts = device.cuts;
    bool grouped=region::workspace().pending && d.surface.maturation && partition && d.prepared &&
        !registered && !mutations && !d.history.length && !d.observe && ordered::deferredParents();
    if (!grouped) {
        check(cudaMemcpyAsync(s.packet.device,s.packet.host,host.total,cudaMemcpyHostToDevice));
        if (d.surface.cols) {
            int extent=d.surface.maturation ? s.categories : d.surface.count();
            shiftSurface<<<blocks(extent),threads>>>(s.raster.data,extent,d.surface,out);
        }
    }
    if (d.births && !d.deviceOrder && !region::workspace().pending)
        check(cudaMemcpyAsync(s.births.device,s.births.host,d.births*sizeof(Birth),cudaMemcpyHostToDevice));
    if (d.births && d.draws.remaining>=0) expandDraws(s,d,device.shifts);
    auto records = reserveRecords(s,d,breaks);
    if (d.prepared) {
        device.changes=broods::workspace().changes.data;
        device.cuts=broods::workspace().packed.data;
    }
    bool deferred=d.births && d.weighted &&
        ordered::choose(c.xy,c.values,s.births.device,d.births,d.tick,d.prepared);
    if (grouped) {
        region::admitAll(c,d,s.births.device,s.sources.data,out,h.arena);
    } else if (d.births) {
        if (region::workspace().pending) region::commit(s.births.device,c.xy);
        WFTimeline birthDraws{d.draws.seed,d.draws.bits,d.draws.remaining,s.powers.data};
        inherit<<<blocks(std::max(d.deviceOrder ? d.adults : d.births,mutations)),threads>>>(
            c,d,s.births.device,s.order.data,s.sources.data,
            s.effects.data,device.added,mutations,out,birthDraws,s.offsets.data,device.shifts,records,
            d.weighted ? device.changes : nullptr,device.cuts,deferred);
        if (!d.weighted && breaks && records.edges)
            crossovers<<<blocks(changes),threads>>>(changes,device.changes,device.cuts,
                2*d.births,d.history,records.edges,s.sources.data);
    }
    if (changes && !d.weighted) wf_loop::edit<<<blocks(32*changes),threads>>>(device.op,&out->arena);
    // Once all edits and edges are complete the source indices are dead.
    HaploIndex *order = partition ? s.sources.data : nullptr;
    if (partition && !grouped) {
        markFemales<<<blocks(n),threads>>>(n,d.adults,d.grid.females,c.values,s.order.data);
        prefix<<<1,512>>>(s.order.data,words,&out->candidateFemales);
        merge<<<blocks(n),threads>>>(n,s.order.data,out,order);
    }
    double *high = nullptr;
    const double *local=d.weighted ? ordered::bounds(c.xy,n,&out->ambiguous,high) : nullptr;
    if (!d.weighted) s.query(d.grid,c.xy,n,false);
    auto &families = s.bank[1-s.current].families;
    if (d.history.length) families.reserve(n);
    if (d.observe) s.deceased.reserve(n);
    for (;;) {
        if (d.weighted && !local) local=d.surface.maturation ?
            ordered::juvenileDensity(c.xy,n,order,&out->candidateFemales) : ordered::density(c.xy,n,order);
        WFTimeline timeline{d.seed,0,0,s.powers.data};
        if (grouped && high) {
            region::survive<<<blocks(n),threads>>>(c,d,timeline,order,local,high,s.raster.data,s.order.data,out);
        } else {
            fitness<<<blocks(n),threads>>>(c,d,s.effects.data,s.selected.data,s.answers.device,
                s.order.data,order,local,high,&out->ambiguous,s.raster.data);
            prefix<<<1,512>>>(s.order.data,words,&out->draws);
            selectSurvivors<<<blocks(n),threads>>>(n,c.values,timeline,s.order.data,s.counts.data,slots,
                order,high,&out->ambiguous);
        }
        prefix<<<1,512>>>(s.order.data,words,&out->survivors);
        if (d.surface.maturation)
            survivors<true><<<blocks(n),threads>>>(n,c,next,s.order.data,s.counts.data,s.raw.data,records.family,
                families.data,order,out,d.tick-d.surface.maturation);
        else
            survivors<false><<<blocks(n),threads>>>(n,c,next,s.order.data,s.counts.data,s.raw.data,records.family,
                families.data,order,out,0);
        if (d.observe)
            lifeHistory<<<blocks(n),threads>>>(n,d.tick,c.values,records.family,s.order.data,order,s.deceased.data,out);
        if (registered)
            losses<<<blocks(registered),threads>>>(registered,device.registry,s.counts.data,device.removed,device.fixed,out);
        check(cudaGetLastError());
        s.packet.receive(host.reply);
        check(cudaStreamSynchronize(nullptr));
        if (!high || !h.ambiguous) break;
        // No host state has been committed. Only survivor outputs and
        // the copy counts are overwritten, using the same input bank.
        if (std::getenv("SLIM_GPU_TRACE_BATCHES"))
            std::fprintf(stderr,"SPATIAL_EXACT_DENSITY %d %d\n",d.tick,n);
        if (d.observe) {
            check(cudaMemsetAsync(&out->totalAge,0,sizeof(out->totalAge)));
            check(cudaMemsetAsync(&out->totalOffspring,0,sizeof(out->totalOffspring)));
        }
        check(cudaMemsetAsync(&out->fixed,0,sizeof(int)));
        check(cudaMemsetAsync(&out->females,0,sizeof(int)));
        if (d.surface.maturation) {
            h.oldestBirth=INT_MAX;
            h.ages={};
            check(cudaMemcpyAsync(&out->oldestBirth,&h.oldestBirth,sizeof(int)+sizeof(Ages),cudaMemcpyHostToDevice));
        }
        high=nullptr;
        local=nullptr;
    }
    if (d.surface.maturation) ordered::retireParents(h.oldestBirth);
    s.pendingFitness=high ? n : 0;
    s.pendingRho=d.capacity;
    s.pendingSurface=d.surface;
    s.pendingTick=d.tick;
    s.pendingSexOrder=partition;
    s.used = h.arena.used;
    s.longest = h.arena.longest;
    s.current = 1-s.current;
    return {h,host.removed,host.fixed,host.stacks};
}

// Recycle edits with no surviving owner. Equal start offsets share
// the same immutable run. Use the WF forwarding pass to copy it once
// and update all surviving aliases before the next birth.
bool compactRuns(int size,int &used) {
    auto &s = storage();
    int n = 2*size;
    int upper = int(std::min<long long>(s.used,1LL*n*s.longest));
    size_t freeBytes, totalBytes;
    check(cudaMemGetInfo(&freeBytes,&totalBytes));
    if ((s.used+2ULL*upper)*sizeof(int)*2>freeBytes) return false;
    GPUArray<int> index, raw, selected;
    GPUArray<WFTotals> totals;
    index.reserve(s.used);
    raw.reserve(upper);
    selected.reserveInitialized(upper);
    totals.reserve(1);
    check(cudaMemsetAsync(index.data,0,s.used*sizeof(int)));
    check(cudaMemsetAsync(totals.data,0,sizeof(WFTotals)));
    wf_loop::Arena src, dst;
    src.raw = s.raw.data;
    src.selected = s.selected.data;
    src.copies = index.data;
    dst.raw = raw.data;
    dst.selected = selected.data;
    auto *runs = s.bank[s.current].runs.data;
    wf_loop::collect<false><<<blocks(n),threads>>>(runs,n,src,dst,totals.data,nullptr,0,nullptr);
    wf_loop::forward<<<blocks(n),threads>>>(runs,n,index.data,0,0);
    WFTotals status;
    check(cudaMemcpy(&status,totals.data,sizeof(status),cudaMemcpyDeviceToHost));
    used = s.used = status.used;
    s.longest = status.longest;
    if (used) {
        check(cudaMemcpyAsync(s.raw.data,raw.data,used*sizeof(int),cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(s.selected.data,selected.data,used*sizeof(int),cudaMemcpyDeviceToDevice));
    }
    return true;
}

const Arrival *download(int n,std::vector<int> *raw) {
    if (raw) resolveFitness();
    auto &s = storage();
    s.arrivals.reserve(n);
    if (n) {
        transfer<true><<<blocks(n),threads>>>(s.bank[s.current].reserve(n),s.arrivals.device,n);
        check(cudaGetLastError());
        s.arrivals.receive(n);
    }
    // A simplification audit needs only the live node IDs. Copy the
    // mutation arena only when SLiM will rebuild host haplosomes.
    if (raw) {
        raw->resize(s.used);
        if (s.used) check(cudaMemcpyAsync(raw->data(),s.raw.data,s.used*sizeof(int),cudaMemcpyDeviceToHost));
    }
    check(cudaStreamSynchronize(nullptr));
    if (raw) ordered::recoverParents(s.arrivals.host,n);
    return s.arrivals.host;
}
}
