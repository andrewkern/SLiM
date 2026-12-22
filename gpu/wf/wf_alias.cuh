// Exact Knuth/Walker sampling for the bundled GSL's two LIFO stacks.
// All state here belongs to the device. No fitness vector or parent table
// is downloaded as part of preparation.
#include "gpu/common/runtime_buffers.cuh"
#include <cmath>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>

namespace wf_alias {
constexpr int tile = 128;
struct Dimensions {
    int n, blocks;
    double mean, unit;
    explicit Dimensions(int count) : n(count), blocks((count+tile-1)/tile),
        mean(1.0/count), unit(std::ldexp(1.,std::ilogb(mean)-52)) {}
};
using Mass = unsigned long long;
struct Prefix {
    Mass small, big;
    int lows;
    __device__ Prefix operator+(const Prefix &other) const {
        return {small+other.small,big+other.big,lows+other.lows};
    }
};
struct Column {
    Mass end;
    int index;
};
struct Table {
    double *threshold;
    int *alias;
};
// A tile within a single binade is a function of the incoming low bit.
// Store the two possible displacements in units of the incoming ulp.
struct Increment {
    Mass even, odd;
    __device__ Increment operator+(const Increment &b) const {
        return {even+((even&1) ? b.odd : b.even),
                odd+((odd&1) ? b.even : b.odd)};
    }
};
struct Work {
    double total, *totals, *probability;
    Increment *delta;
    int *exponent;
    Prefix *local, *offsets;
    Column *small, *big;
    int lowCount, serial, fractional, correctedFirst, correctedEnd;
};

// Descriptors and array addresses remain stable between captures.
struct Tables {
    void *memory = nullptr;
    size_t capacity = 0;
    Work *work = nullptr;
    Table *table = nullptr;
    Table columns{};
    ~Tables() { cudaFree(memory); }
    size_t layout(Work &w) {
        GPUBufferLayout l(memory);
        size_t blocks = (capacity+tile-1)/tile;
        l.take(work,1);
        l.take(table,1);
        l.take(columns.threshold,capacity);
        l.take(columns.alias,capacity);
        l.take(w.totals,blocks);
        l.take(w.probability,capacity);
        l.take(w.delta,blocks);
        l.take(w.exponent,blocks);
        l.take(w.local,capacity);
        l.take(w.offsets,blocks);
        l.take(w.small,capacity);
        l.take(w.big,capacity);
        return l.bytes;
    }
    void reserve(size_t n) {
        if (n<=capacity) return;
        cudaFree(memory);
        memory = nullptr;
        capacity = gpuGrowth(capacity,n);
        Work w{};
        size_t bytes = layout(w);
        check(cudaMalloc(&memory,bytes));
        layout(w);
        check(cudaMemcpy(work,&w,sizeof(w),cudaMemcpyHostToDevice));
        check(cudaMemcpy(table,&columns,sizeof(columns),cudaMemcpyHostToDevice));
    }
};

// GSL sums the raw fitness in index order. A parallel estimate is used
// ONLY to guess a floating-point exponent for each tile, never as a sum.
__global__ void estimate(const double *weights, Work *w,int N) {
    using Reduce = cub::BlockReduce<double,tile>;
    __shared__ typename Reduce::TempStorage storage;
    int i = blockIdx.x*tile+threadIdx.x;
    double result = Reduce(storage).Sum(i<N ? weights[i] : 0.);
    if (!threadIdx.x) w->totals[blockIdx.x] = result;
}
__device__ int exponent(double x) { return __double2hiint(x)>>20; }
// Continue in strips if there are more tiles than lanes in a block.
template<int group>
__global__ void predict(Work *w,int blocks) {
    using Scan = cub::BlockScan<double,group>;
    __shared__ typename Scan::TempStorage storage;
    double carry = 0.;
    for (int base=0;base<blocks;base+=group) {
        int i = base+threadIdx.x;
        double start, aggregate;
        Scan(storage).ExclusiveSum(i<blocks ? w->totals[i] : 0.,start,aggregate);
        if (i<blocks) w->exponent[i] = exponent(carry+start);
        carry += aggregate;
        __syncthreads();
    }
    if (!threadIdx.x) {
        w->serial = 0;
        w->fractional = -1;
        w->correctedFirst = w->correctedEnd = 0;
    }
}

// While the running sum stays in one binade, each addition rounds its
// addend to a fixed grid. At a tie the displacement from an odd starting
// significand is the other neighbor. Compose these functions in order.
__global__ void increments(const double *weights, Work *w,int N) {
    int i = blockIdx.x*tile+threadIdx.x;
    int e = w->exponent[blockIdx.x];
    double scale = e>52 && e<2047 ? __hiloint2double((2098-e)<<20,0) : 0.;
    double x = i<N ? weights[i]*scale : 0.;
    // Saturate anything large enough to require replay. Even a tile of
    // saturated values fits in a 64-bit displacement.
    if (!(x>=0.) || x>=4503599627370496.) x = 4503599627370496.;
    double even = rint(x);
    Mass d = Mass(even);
    Mass odd = fabs(x-even)==0.5 ? (x>even ? d+1 : d-1) : d;
    using Scan = cub::BlockScan<Increment,tile>;
    __shared__ typename Scan::TempStorage storage;
    Increment result;
    Scan(storage).InclusiveSum(Increment{d,odd},result);
    if (threadIdx.x==tile-1) w->delta[blockIdx.x] = result;
}

// Combine whole tiles predicted to be in the same binade. Replay the
// boundary tile in stock order. A bad prediction can only cause replay.
struct Segment {
    Increment delta;
    int first;
    __device__ Segment operator+(const Segment &b) const {
        // A displacement of 2^52 always crosses a binade. Saturation
        // keeps a rejected prediction from overflowing the integer scan.
        if (b.first>=0) return b;
        Increment d = delta+b.delta;
        return {{min(d.even,1ULL<<52),min(d.odd,1ULL<<52)},first};
    }
};
template<int group>
__device__ void totalStrip(const double *weights, Work *w, int base, int blocks, int N) {
    using Scan = cub::BlockScan<Segment,group>;
    constexpr int slots = 16;
    __shared__ union {
        typename Scan::TempStorage scan;
        double values[slots][tile];
    } scratch;
    __shared__ Increment delta[group];
    // Compact per-lane metadata keeps the 1024-thread variant under
    // the 48 KiB static shared-memory limit.
    __shared__ uint16_t ends[group], exps[group], ids[group];
    __shared__ int occupied, bases[slots];
    int k = threadIdx.x;
    if (!k) occupied = 0;
    int e = k<blocks ? w->exponent[base+k] : -1;
    bool first = k<blocks && (!k || w->exponent[base+k-1]!=e);
    bool last = k<blocks && (k+1==blocks || w->exponent[base+k+1]!=e);
    Segment in{k<blocks ? w->delta[base+k] : Increment{},first ? k : -1};
    Segment before;
    Scan(scratch.scan).ExclusiveScan(in,before,Segment{{0,0},-1},cub::Sum());
    __syncthreads();
    if (last) {
        int start = first ? k : before.first;
        delta[start] = first ? Increment{} : before.delta;
        ends[start] = k;
        exps[start] = e;
        int id = atomicAdd(&occupied,1);
        ids[start] = id;
        if (id<slots) bases[id] = k*tile;
    }
    __syncthreads();
    // Load the boundary tiles cooperatively. The serial path performs
    // only their rounded adds and the checks on each intervening jump.
    for (int j=k;j<min(occupied,slots)*tile;j+=group) {
        int index = bases[j/tile]+j%tile;
        scratch.values[j/tile][j%tile] = index<N ? weights[index] : 0.;
    }
    __syncthreads();
    if (k) return;
    double sum = base ? w->total : 0.;
    while (k<blocks) {
        int end = ends[k], expected = exps[k];
        if (k!=end) {
            Mass bits = __double_as_longlong(sum);
            Increment step = delta[k];
            Mass next = bits + ((bits&1) ? step.odd : step.even);
            // Monotonicity makes checking these two exponents sufficient.
            if (expected>52 && expected<2047 && expected==int(bits>>52) && expected==int(next>>52))
                sum = __longlong_as_double(next);
            else for (int j=k*tile;j<end*tile;++j) sum = __dadd_rn(sum,weights[j]);
        }
        int src = ids[k];
        if (src<slots) {
#pragma unroll 16
            for (int j=0;j<tile;++j) sum = __dadd_rn(sum,scratch.values[src][j]);
        } else {
            for (int j=end*tile;j<N && j<(end+1)*tile;++j) sum = __dadd_rn(sum,weights[j]);
        }
        k = end+1;
    }
    w->total = sum;
}

template<int group>
__global__ void __launch_bounds__(group) orderedTotal(const double *weights, Work *w,Dimensions pop) {
    for (int base=0;base<pop.blocks;base+=group) {
        totalStrip<group>(weights+base*tile,w,base,min(group,pop.blocks-base),pop.n-base*tile);
        __syncthreads();
    }
}

// Normalize in binary64. Traverse in reverse input order so each array
// below is in stack-pop order. All donor values and all deficits must be
// multiples of ulp(mean), with donor values below twice its binade base.
// Then every residual and subsequent subtraction is exactly representable.
__global__ void classify(const double *weights, Work *w,Dimensions pop) {
    int k = blockIdx.x*tile+threadIdx.x;
    int i = pop.n-1-k;
    double p = i>=0 ? __ddiv_rn(weights[i],w->total) : pop.mean;
    double d = fabs(pop.mean-p)/pop.unit;
    bool bad = !isfinite(p) || p<0 || exponent(p)>exponent(pop.mean);
    if (bad) atomicExch(&w->serial,1);
    Mass amount = bad ? 0 : Mass(d);
    Prefix input = p<pop.mean ? Prefix{amount,0,1} : Prefix{0,amount,0};
    using Scan = cub::BlockScan<Prefix,tile>;
    __shared__ typename Scan::TempStorage storage;
    Prefix sum;
    Scan(storage).InclusiveSum(input,sum);
    if (i>=0) {
        w->probability[i] = p;
        w->local[k] = sum;
    }
    if (threadIdx.x==tile-1) w->offsets[blockIdx.x] = sum;
}
template<int group>
__global__ void offsets(Work *w,int blocks) {
    using Scan = cub::BlockScan<Prefix,group>;
    __shared__ typename Scan::TempStorage storage;
    Prefix carry{};
    for (int base=0;base<blocks;base+=group) {
        int k = base+threadIdx.x;
        Prefix local = k<blocks ? w->offsets[k] : Prefix{};
        Prefix out, aggregate;
        Scan(storage).ExclusiveScan(local,out,Prefix{},cub::Sum(),aggregate);
        if (k<blocks) w->offsets[k] = carry+out;
        carry = carry+aggregate;
        __syncthreads();
    }
    if (!threadIdx.x) w->lowCount = carry.lows;
}
__global__ void scatter(Work *w,Dimensions pop) {
    int k = blockIdx.x*tile+threadIdx.x;
    if (k>=pop.n) return;
    int i = pop.n-1-k;
    double p = w->probability[i];
    Prefix sum = w->offsets[blockIdx.x]+w->local[k];
    Mass end = p<pop.mean ? sum.small : sum.big;
    // If either unsigned scan wrapped, the offending item's cumulative
    // value must be smaller than its own contribution.
    double mass = fabs(pop.mean-p)/pop.unit;
    if (double(end)<floor(mass)) atomicExch(&w->serial,1);
    if (mass!=floor(mass)) {
        if (p>=pop.mean || atomicCAS(&w->fractional,-1,sum.lows-1)!=-1)
            atomicExch(&w->serial,1);
    }
    if (p<pop.mean) w->small[sum.lows-1] = {end,i};
    else w->big[k-sum.lows] = {end,i};
}
__device__ int bound(const Column *columns,int n,Mass target,bool upper) {
    int begin = 0;
    while (begin<n) {
        int mid = (begin+n)/2;
        Mass v = columns[mid].end;
        if (v<target || (upper && v==target)) begin = mid+1;
        else n = mid;
    }
    return begin;
}
__device__ void setColumn(Table *t, int N, int i, int alias, double prob) {
    t->alias[i] = alias;
    t->threshold[i] = __ddiv_rn(__dadd_rn(double(i),prob),double(N));
}

// A small column takes its alias from the first donor after the previous
// demand. An insufficient donor becomes the new small on top of the
// stack. Its deficit is the unmatched part of that same demand.
__global__ void pairs(const Work *w,Table *t,Dimensions pop) {
    int k = blockIdx.x*tile+threadIdx.x;
    if (k>=pop.n || w->serial) return;
    int ns = w->lowCount, nb = pop.n-ns;
    if (k<ns) {
        int s = w->small[k].index;
        int j = 0;
        if (k) {
            Mass start = w->small[k-1].end;
            j = bound(w->big,nb,start,false);
            if (j<nb && w->big[j].end==start) ++j;
        }
        if (j<nb) setColumn(t,pop.n,s,w->big[j].index,__dmul_rn(pop.n,w->probability[s]));
        else setColumn(t,pop.n,s,s,1.);
    } else {
        int j = k-ns;
        if (j>=w->correctedFirst && j<w->correctedEnd) return;
        Column b = w->big[j];
        int i = bound(w->small,ns,b.end,true);
        bool matched = i && w->small[i-1].end==b.end && (!j || w->big[j-1].end<b.end);
        if (i==ns || j+1==nb || matched) setColumn(t,pop.n,b.index,b.index,1.);
        else {
            double remaining = pop.mean-double(w->small[i].end-b.end)*pop.unit;
            setColumn(t,pop.n,b.index,w->big[j+1].index,__dmul_rn(pop.n,remaining));
        }
    }
}

#include "gpu/wf/wf_residual.cuh"

// Unusually dispersed weights and scan overflow need GSL's serial
// subtractions. Stage both stacks and write the completed columns in
// parallel. Only the sequence of decisions runs on a single thread.
__global__ void serialPairs(Work *w,Table *t,Dimensions pop) {
    if (!w->serial && w->fractional>=0) repair(w,t,pop);
    if (!w->serial) return;
    struct Item { int index; double p; };
    struct Action { int index, alias; double p; };
    __shared__ Item small[tile], big[tile];
    __shared__ Action result[tile];
    __shared__ int nextSmall, nextBig, produced;
    int lane = threadIdx.x, ns = w->lowCount, nb = pop.n-ns;
    int i = 0, j = 0;
    Item s{-1,0.}, b{-1,0.};
    for (int done=0;done<pop.n;) {
        if (i+lane<ns) {
            int index = w->small[i+lane].index;
            small[lane] = {index,w->probability[index]};
        }
        if (j+lane<nb) {
            int index = w->big[j+lane].index;
            big[lane] = {index,w->probability[index]};
        }
        __syncthreads();
        if (!lane) {
            int a = 0, d = 0, count = 0;
            // An exact balance emits two columns. Reserve the last slot.
            while (count<tile-1 && done+count<pop.n) {
                if (s.index<0 && i+a<ns) s = small[a++];
                if (b.index<0 && j+d<nb) b = big[d++];
                if (s.index<0) {
                    result[count++] = {b.index,b.index,1.};
                    b.index = -1;
                } else if (b.index<0) {
                    result[count++] = {s.index,s.index,1.};
                    s.index = -1;
                } else {
                    result[count++] = {s.index,b.index,__dmul_rn(pop.n,s.p)};
                    b.p -= pop.mean-s.p;
                    s.index = -1;
                    if (!(b.p>pop.mean)) {
                        if (b.p<pop.mean) s = b;
                        else result[count++] = {b.index,b.index,1.};
                        b.index = -1;
                    }
                }
            }
            nextSmall = i+a;
            nextBig = j+d;
            produced = count;
        }
        __syncthreads();
        i = nextSmall;
        j = nextBig;
        done += produced;
        if (lane<produced) {
            Action x = result[lane];
            setColumn(t,pop.n,x.index,x.alias,x.p);
        }
        // The next iteration overwrites only the input stacks before
        // its first barrier. All result readers finish by that barrier.
    }
}

// Both stacks fit in one block. Fill from opposite ends in pop order.
// Only the ordered sum and the dependent decisions need a single lane.
template<int width>
__global__ void __launch_bounds__(width) smallTable(const double *weights, Work *w, Table *t,Dimensions pop) {
    using Scan = cub::BlockScan<int,width>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ double stack[width];
    __shared__ int index[width];
    __shared__ double mass[width], total;
    __shared__ int alias[width];
    int k = threadIdx.x, i = pop.n-1-k;
    double weight = i>=0 ? weights[i] : 0.;
    if (i>=0) mass[i] = weight;
    __syncthreads();
    if (!k) {
        double sum = 0.;
#pragma unroll 16
        for (int j=0;j<pop.n;++j) sum = __dadd_rn(sum,mass[j]);
        total = w->total = sum;
        w->serial = 1;
    }
    __syncthreads();
    double p = i>=0 ? __ddiv_rn(weight,total) : pop.mean;
    bool low = p<pop.mean;
    int rank, ns;
    Scan(storage).ExclusiveSum(int(low),rank,ns);
    int slot = low ? rank : pop.n-1-(k-rank);
    if (i>=0) {
        stack[slot] = p;
        index[slot] = i;
        alias[slot] = slot;
    }
    __syncthreads();
    if (!k && ns && ns<pop.n) {
        int a = 0, b = pop.n-1, x = a;
        double px = stack[x], py = stack[b];
        // Reduce loop overhead while retaining GSL's serial pop order.
#pragma unroll 4
        while (a<ns && b>=ns) {
            // Each stack has at least one entry. The speculative reads
            // at exhaustion are in bounds and their values go unused.
            double nextSmall = stack[a+1], nextBig = stack[b-1];
            double q = py - (pop.mean-px);
            alias[x] = b;
            mass[x] = px;
            // A donor that is now small takes the top spot. Otherwise
            // consume a fresh small entry. Exact exhaustion pops both.
            bool small = q<pop.mean, big = q>pop.mean;
            a += !small;
            x = small ? b : a;
            b -= !big;
            px = small ? q : nextSmall;
            py = big ? q : nextBig;
        }
    }
    __syncthreads();
    if (i>=0)
        setColumn(t,pop.n,i,index[alias[slot]],alias[slot]==slot ? 1. : __dmul_rn(pop.n,mass[slot]));
}

template<int group>
inline void prepareTiles(const double *weights,Work *w,Table *t,Dimensions pop,cudaStream_t stream) {
    estimate<<<pop.blocks,tile,0,stream>>>(weights,w,pop.n);
    predict<group><<<1,group,0,stream>>>(w,pop.blocks);
    increments<<<pop.blocks,tile,0,stream>>>(weights,w,pop.n);
    orderedTotal<group><<<1,group,0,stream>>>(weights,w,pop);
    classify<<<pop.blocks,tile,0,stream>>>(weights,w,pop);
    offsets<group><<<1,group,0,stream>>>(w,pop.blocks);
    scatter<<<pop.blocks,tile,0,stream>>>(w,pop);
    serialPairs<<<1,tile,0,stream>>>(w,t,pop);
    pairs<<<pop.blocks,tile,0,stream>>>(w,t,pop);
}

// Specialize just the CUDA block width, never the population size.
inline void prepare(const double *weights,Work *w,Table *t,int n,cudaStream_t stream=nullptr) {
    Dimensions pop(n);
    if (n<=128) smallTable<128><<<1,128,0,stream>>>(weights,w,t,pop);
    else if (n<=256) smallTable<256><<<1,256,0,stream>>>(weights,w,t,pop);
    else if (n<=512) smallTable<512><<<1,512,0,stream>>>(weights,w,t,pop);
    else if (n<=1024) smallTable<1024><<<1,1024,0,stream>>>(weights,w,t,pop);
    else if (pop.blocks<=128) prepareTiles<128>(weights,w,t,pop,stream);
    else if (pop.blocks<=256) prepareTiles<256>(weights,w,t,pop,stream);
    else if (pop.blocks<=512) prepareTiles<512>(weights,w,t,pop,stream);
    else prepareTiles<1024>(weights,w,t,pop,stream);
    check(cudaGetLastError());
}
}
