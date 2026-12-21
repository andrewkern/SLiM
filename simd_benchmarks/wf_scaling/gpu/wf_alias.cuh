// Exact Knuth/Walker sampling for the bundled GSL's two LIFO stacks.
// All state here belongs to the device. No fitness vector or parent table
// is downloaded as part of preparation.
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>

namespace wf_alias {
constexpr int N = Batch::maxN;
constexpr int tile = 128;
constexpr int blocks = (N+tile-1)/tile;
constexpr int group = blocks>512 ? 1024 : blocks>256 ? 512 : blocks>128 ? 256 : 128;
static_assert(blocks<=group, "increase the scan tile for larger populations");
constexpr double mean = 1.0/N;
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
    double threshold[N];
    int alias[N];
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
    double total, totals[blocks], probability[N];
    Increment delta[blocks];
    int exponent[blocks];
    Prefix local[N], offsets[blocks];
    Column small[N], big[N];
    int lowCount, serial, fractional, correctedFirst, correctedEnd;
};

// GSL sums the raw fitness in index order. A parallel estimate is used
// ONLY to guess a floating-point exponent for each tile, never as a sum.
__global__ void estimate(const double *weights, Work *w) {
    using Reduce = cub::BlockReduce<double,tile>;
    __shared__ typename Reduce::TempStorage storage;
    int i = blockIdx.x*tile+threadIdx.x;
    double result = Reduce(storage).Sum(i<N ? weights[i] : 0.);
    if (!threadIdx.x) w->totals[blockIdx.x] = result;
}
__device__ int exponent(double x) { return __double2hiint(x)>>20; }
__global__ void predict(Work *w) {
    using Scan = cub::BlockScan<double,group>;
    __shared__ typename Scan::TempStorage storage;
    int i = threadIdx.x;
    double start;
    Scan(storage).ExclusiveSum(i<blocks ? w->totals[i] : 0.,start);
    if (i<blocks) w->exponent[i] = exponent(start);
    if (!i) {
        w->serial = 0;
        w->fractional = -1;
        w->correctedFirst = w->correctedEnd = 0;
    }
}

// While the running sum stays in one binade, each addition rounds its
// addend to a fixed grid. At a tie the displacement from an odd starting
// significand is the other neighbor. Compose these functions in order.
__global__ void increments(const double *weights, Work *w) {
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
__global__ void __launch_bounds__(group) orderedTotal(const double *weights, Work *w) {
    using Scan = cub::BlockScan<Segment,group>;
    constexpr int slots = 16;
    __shared__ union {
        typename Scan::TempStorage scan;
        double values[slots][tile];
    } scratch;
    __shared__ Increment delta[blocks];
    __shared__ int ends[blocks], exps[blocks], ids[blocks], occupied, bases[slots];
    int k = threadIdx.x;
    if (!k) occupied = 0;
    int e = k<blocks ? w->exponent[k] : -1;
    bool first = k<blocks && (!k || w->exponent[k-1]!=e);
    bool last = k<blocks && (k+1==blocks || w->exponent[k+1]!=e);
    Segment in{k<blocks ? w->delta[k] : Increment{},first ? k : -1};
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
    double sum = 0.;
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

// Normalize in binary64. Traverse in reverse input order so each array
// below is in stack-pop order. All donor values and all deficits must be
// multiples of ulp(mean), with donor values below twice its binade base.
// Then every residual and subsequent subtraction is exactly representable.
__device__ double unit() { return __hiloint2double((exponent(mean)-52)<<20,0); }
__global__ void classify(const double *weights, Work *w) {
    int k = blockIdx.x*tile+threadIdx.x;
    int i = N-1-k;
    double p = i>=0 ? __ddiv_rn(weights[i],w->total) : mean;
    double d = fabs(mean-p)/unit();
    bool bad = !isfinite(p) || p<0 || exponent(p)>exponent(mean);
    if (bad) atomicExch(&w->serial,1);
    Mass amount = bad ? 0 : Mass(d);
    Prefix input = p<mean ? Prefix{amount,0,1} : Prefix{0,amount,0};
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
__global__ void offsets(Work *w) {
    int k = threadIdx.x;
    using Scan = cub::BlockScan<Prefix,group>;
    __shared__ typename Scan::TempStorage storage;
    Prefix local = k<blocks ? w->offsets[k] : Prefix{};
    Prefix out;
    Scan(storage).ExclusiveScan(local,out,Prefix{},cub::Sum());
    if (k<blocks) w->offsets[k] = out;
    if (k==blocks-1) w->lowCount = out.lows+local.lows;
}
__global__ void scatter(Work *w) {
    int k = blockIdx.x*tile+threadIdx.x;
    if (k>=N) return;
    int i = N-1-k;
    double p = w->probability[i];
    Prefix sum = w->offsets[blockIdx.x]+w->local[k];
    Mass end = p<mean ? sum.small : sum.big;
    // If either unsigned scan wrapped, the offending item's cumulative
    // value must be smaller than its own contribution.
    double mass = fabs(mean-p)/unit();
    if (double(end)<floor(mass)) atomicExch(&w->serial,1);
    if (mass!=floor(mass)) {
        if (p>=mean || atomicCAS(&w->fractional,-1,sum.lows-1)!=-1)
            atomicExch(&w->serial,1);
    }
    if (p<mean) w->small[sum.lows-1] = {end,i};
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
__device__ void setColumn(Table *t, int i, int alias, double prob) {
    t->alias[i] = alias;
    t->threshold[i] = __ddiv_rn(__dadd_rn(double(i),prob),double(N));
}

// A small column takes its alias from the first donor after the previous
// demand. An insufficient donor becomes the new small on top of the
// stack. Its deficit is the unmatched part of that same demand.
__global__ void pairs(const Work *w,Table *t) {
    int k = blockIdx.x*tile+threadIdx.x;
    if (k>=N || w->serial) return;
    int ns = w->lowCount, nb = N-ns;
    if (k<ns) {
        int s = w->small[k].index;
        int j = 0;
        if (k) {
            Mass start = w->small[k-1].end;
            j = bound(w->big,nb,start,false);
            if (j<nb && w->big[j].end==start) ++j;
        }
        if (j<nb) setColumn(t,s,w->big[j].index,__dmul_rn(N,w->probability[s]));
        else setColumn(t,s,s,1.);
    } else {
        int j = k-ns;
        if (j>=w->correctedFirst && j<w->correctedEnd) return;
        Column b = w->big[j];
        int i = bound(w->small,ns,b.end,true);
        bool matched = i && w->small[i-1].end==b.end && (!j || w->big[j-1].end<b.end);
        if (i==ns || j+1==nb || matched) setColumn(t,b.index,b.index,1.);
        else {
            double remaining = mean-double(w->small[i].end-b.end)*unit();
            setColumn(t,b.index,w->big[j+1].index,__dmul_rn(N,remaining));
        }
    }
}

#include "wf_residual.cuh"

// Unusually dispersed weights and scan overflow need GSL's serial
// subtractions. Stage both stacks and write the completed columns in
// parallel. Only the sequence of decisions runs on a single thread.
__global__ void serialPairs(Work *w,Table *t) {
    if (!w->serial && w->fractional>=0) repair(w,t);
    if (!w->serial) return;
    struct Item { int index; double p; };
    struct Action { int index, alias; double p; };
    __shared__ Item small[tile], big[tile];
    __shared__ Action result[tile];
    __shared__ int nextSmall, nextBig, produced;
    int lane = threadIdx.x, ns = w->lowCount, nb = N-ns;
    int i = 0, j = 0;
    Item s{-1,0.}, b{-1,0.};
    for (int done=0;done<N;) {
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
            while (count<tile-1 && done+count<N) {
                if (s.index<0 && i+a<ns) s = small[a++];
                if (b.index<0 && j+d<nb) b = big[d++];
                if (s.index<0) {
                    result[count++] = {b.index,b.index,1.};
                    b.index = -1;
                } else if (b.index<0) {
                    result[count++] = {s.index,s.index,1.};
                    s.index = -1;
                } else {
                    result[count++] = {s.index,b.index,__dmul_rn(N,s.p)};
                    b.p -= mean-s.p;
                    s.index = -1;
                    if (!(b.p>mean)) {
                        if (b.p<mean) s = b;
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
            setColumn(t,x.index,x.alias,x.p);
        }
        // The next iteration overwrites only the input stacks before
        // its first barrier. All result readers finish by that barrier.
    }
}

#if SLIM_GPU_POPULATION <= 1024
// Both stacks fit in one block. Fill from opposite ends in pop order.
// Only the ordered sum and the dependent decisions need a single lane.
constexpr int width = N>512 ? 1024 : N>256 ? 512 : N>128 ? 256 : 128;
__global__ void __launch_bounds__(width) smallTable(const double *weights, Work *w, Table *t) {
    using Scan = cub::BlockScan<int,width>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ double stack[N];
    __shared__ int index[N];
    __shared__ double mass[N], total;
    __shared__ int alias[N];
    int k = threadIdx.x, i = N-1-k;
    double weight = i>=0 ? weights[i] : 0.;
    if (i>=0) mass[i] = weight;
    __syncthreads();
    if (!k) {
        double sum = 0.;
#pragma unroll 16
        for (int j=0;j<N;++j) sum = __dadd_rn(sum,mass[j]);
        total = w->total = sum;
        w->serial = 1;
    }
    __syncthreads();
    double p = i>=0 ? __ddiv_rn(weight,total) : mean;
    bool low = p<mean;
    int rank, ns;
    Scan(storage).ExclusiveSum(int(low),rank,ns);
    int slot = low ? rank : N-1-(k-rank);
    if (i>=0) {
        stack[slot] = p;
        index[slot] = i;
        alias[slot] = slot;
    }
    __syncthreads();
    if (!k && ns && ns<N) {
        int a = 0, b = N-1, x = a;
        double px = stack[x], py = stack[b];
        while (a<ns && b>=ns) {
            // Each stack has at least one entry. The speculative reads
            // at exhaustion are in bounds and their values go unused.
            double nextSmall = stack[a+1], nextBig = stack[b-1];
            double q = py - (mean-px);
            alias[x] = b;
            mass[x] = px;
            // A donor that is now small takes the top spot. Otherwise
            // consume a fresh small entry. Exact exhaustion pops both.
            bool small = q<mean, big = q>mean;
            a += !small;
            x = small ? b : a;
            b -= !big;
            px = small ? q : nextSmall;
            py = big ? q : nextBig;
        }
    }
    __syncthreads();
    if (i>=0)
        setColumn(t,i,index[alias[slot]],alias[slot]==slot ? 1. : __dmul_rn(N,mass[slot]));
}
#endif

inline void prepare(const double *weights, Work *w, Table *t, cudaStream_t stream = nullptr) {
#if SLIM_GPU_POPULATION <= 1024
    smallTable<<<1,width,0,stream>>>(weights,w,t);
#else
    estimate<<<blocks,tile,0,stream>>>(weights,w);
    predict<<<1,group,0,stream>>>(w);
    increments<<<blocks,tile,0,stream>>>(weights,w);
    orderedTotal<<<1,group,0,stream>>>(weights,w);
    classify<<<blocks,tile,0,stream>>>(weights,w);
    offsets<<<1,group,0,stream>>>(w);
    scatter<<<blocks,tile,0,stream>>>(w);
    serialPairs<<<1,tile,0,stream>>>(w,t);
    pairs<<<blocks,tile,0,stream>>>(w,t);
#endif
    check(cudaGetLastError());
}
}
