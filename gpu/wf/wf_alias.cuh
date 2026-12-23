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

// A single source passes its parameters by value. For multiple
// sources, blockIdx.y selects the table and each row of the grid
// independently performs the same ordered reductions and stack operations.
struct Setup {
    Table *table;
    Work *work;
    int start;
    Dimensions pop;
};
__device__ inline const Setup &source(const Setup &direct) { return direct; }
__device__ inline const Setup &source(const Setup *rows) { return rows[blockIdx.y]; }

// GSL sums the raw fitness in index order. A parallel estimate is used
// ONLY to guess a floating-point exponent for each tile, never as a sum.
template<class Input>
__global__ void estimate(const double *weights, Input batch) {
    const auto &row = source(batch);
    if (int(blockIdx.x)>=row.pop.blocks) return;
    Work *w = row.work;
    int N = row.pop.n;
    weights += row.start;
    using Reduce = cub::BlockReduce<double,tile>;
    __shared__ typename Reduce::TempStorage storage;
    int i = blockIdx.x*tile+threadIdx.x;
    double result = Reduce(storage).Sum(i<N ? weights[i] : 0.);
    if (!threadIdx.x) w->totals[blockIdx.x] = result;
}
__device__ int exponent(double x) { return __double2hiint(x)>>20; }
// Continue in strips if there are more tiles than lanes in a block.
template<int group,class Input>
__global__ void predict(Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    int blocks = row.pop.blocks;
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
template<class Input>
__global__ void increments(const double *weights, Input batch) {
    const auto &row = source(batch);
    if (int(blockIdx.x)>=row.pop.blocks) return;
    Work *w = row.work;
    int N = row.pop.n;
    weights += row.start;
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

template<int group,class Input>
__global__ void __launch_bounds__(group) orderedTotal(const double *weights, Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    const auto &pop = row.pop;
    weights += row.start;
    for (int base=0;base<pop.blocks;base+=group) {
        totalStrip<group>(weights+base*tile,w,base,min(group,pop.blocks-base),pop.n-base*tile);
        __syncthreads();
    }
}

// Normalize in binary64. Traverse in reverse input order so each array
// below is in stack-pop order. All donor values and all deficits must be
// multiples of ulp(mean), with donor values below twice its binade base.
// Then every residual and subsequent subtraction is exactly representable.
template<class Input>
__global__ void classify(const double *weights, Input batch) {
    const auto &row = source(batch);
    if (int(blockIdx.x)>=row.pop.blocks) return;
    Work *w = row.work;
    const auto &pop = row.pop;
    weights += row.start;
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
template<int group,class Input>
__global__ void offsets(Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    int blocks = row.pop.blocks;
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
template<class Input>
__global__ void scatter(Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    const auto &pop = row.pop;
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
template<class Input>
__global__ void pairs(Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    Table *t = row.table;
    const auto &pop = row.pop;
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
template<class Input>
__global__ void serialPairs(Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    Table *t = row.table;
    const auto &pop = row.pop;
    if (!w->serial && w->fractional>=0) repair(w,t,pop);
    if (!w->serial) return;
    // Stage two contiguous pieces of the GSL stacks. A donor whose
    // remainder is small replaces the current small slot. If either
    // tile runs out, at most one such residual crosses to the next tile.
    constexpr int chunk = 512, right = chunk+1;
    __shared__ int index[2*right], alias[2*right];
    __shared__ double p[2*right];
    __shared__ int usedSmall, usedBig;
    int lane = threadIdx.x, ns = w->lowCount, nb = pop.n-ns;
    int i = 0, j = 0;
    int carry = -1, id = -1;
    double value = 0.;
    while (i<ns && j<nb) {
        int lows = min(chunk,ns-i), highs = min(chunk,nb-j);
        for (int k=lane;k<lows;k+=tile) {
            int col = w->small[i+k].index;
            index[k] = col;
            p[k] = w->probability[col];
            alias[k] = -1;
        }
        for (int k=lane;k<highs;k+=tile) {
            int col = w->big[j+k].index;
            index[right+k] = col;
            p[right+k] = w->probability[col];
            alias[right+k] = -1;
        }
        __syncthreads();
        if (!lane) {
            // Pad the speculative reads at either end of the tile.
            p[lows] = p[right+highs] = 0.;
            if (carry>=0) {
                index[carry] = id;
                p[carry] = value;
                carry = -1;
            }
            int a = 0, b = right, x = 0;
            double px = p[0], py = p[right];
#pragma unroll 4
            while (a<lows && b<right+highs) {
                double leftNext = p[a+1], rightNext = p[b+1];
                double q = __dsub_rn(py,__dsub_rn(pop.mean,px));
                alias[x] = b;
                p[x] = px;
                bool low = q<pop.mean, high = q>pop.mean;
                if (!low && !high) alias[b] = b;
                a += !low;
                x = low ? b : a;
                b += !high;
                px = low ? q : leftNext;
                py = high ? q : rightNext;
            }
            if (a<lows) {
                if (j+highs==nb) {
                    // This last small may itself be a former donor.
                    alias[x] = x;
                    ++a;
                } else {
                    carry = 0;
                    id = index[x];
                    value = px;
                }
            } else if (b<right+highs) {
                carry = right;
                id = index[b];
                value = py;
            }
            usedSmall = a;
            usedBig = b-right;
        }
        __syncthreads();
        for (int k=lane;k<lows+highs;k+=tile) {
            int slot = k<lows ? k : right+k-lows;
            int dest = alias[slot];
            if (dest>=0)
                setColumn(t,pop.n,index[slot],index[dest],dest==slot ? 1. : __dmul_rn(pop.n,p[slot]));
        }
        i += usedSmall;
        j += usedBig;
        __syncthreads();
    }
    // GSL leaves columns on an exhausted stack's opposite side certain.
    for (int k=i+lane;k<ns;k+=tile) {
        int col = w->small[k].index;
        setColumn(t,pop.n,col,col,1.);
    }
    for (int k=j+lane;k<nb;k+=tile) {
        int col = w->big[k].index;
        setColumn(t,pop.n,col,col,1.);
    }
}

// Both stacks fit in one block. Fill from opposite ends in pop order.
// Only the ordered sum and the dependent decisions need a single lane.
template<int width,class Input>
__global__ void __launch_bounds__(width) smallTable(const double *weights, Input batch) {
    const auto &row = source(batch);
    Work *w = row.work;
    Table *t = row.table;
    const auto &pop = row.pop;
    weights += row.start;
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

template<int group,class Input>
inline void prepareTiles(const double *weights,Input input,dim3 tiles,dim3 rows,cudaStream_t stream) {
    estimate<<<tiles,tile,0,stream>>>(weights,input);
    predict<group><<<rows,group,0,stream>>>(input);
    increments<<<tiles,tile,0,stream>>>(weights,input);
    orderedTotal<group><<<rows,group,0,stream>>>(weights,input);
    classify<<<tiles,tile,0,stream>>>(weights,input);
    offsets<group><<<rows,group,0,stream>>>(input);
    scatter<<<tiles,tile,0,stream>>>(input);
    serialPairs<<<rows,tile,0,stream>>>(input);
    pairs<<<tiles,tile,0,stream>>>(input);
}

// Specialize just the CUDA block width, never the population size.
template<class Input>
inline void prepareRows(const double *weights,Input input,int largest,int count,cudaStream_t stream) {
    int blocks = (largest+tile-1)/tile;
    dim3 rows(1,count), tiles(blocks,count);
    if (largest<=128) smallTable<128><<<rows,128,0,stream>>>(weights,input);
    else if (largest<=256) smallTable<256><<<rows,256,0,stream>>>(weights,input);
    else if (largest<=512) smallTable<512><<<rows,512,0,stream>>>(weights,input);
    else if (largest<=1024) smallTable<1024><<<rows,1024,0,stream>>>(weights,input);
    else if (blocks<=128) prepareTiles<128>(weights,input,tiles,rows,stream);
    else if (blocks<=256) prepareTiles<256>(weights,input,tiles,rows,stream);
    else if (blocks<=512) prepareTiles<512>(weights,input,tiles,rows,stream);
    else prepareTiles<1024>(weights,input,tiles,rows,stream);
    check(cudaGetLastError());
}

inline void prepare(const double *weights,Work *w,Table *t,int n,cudaStream_t stream=nullptr) {
    prepareRows(weights,Setup{t,w,0,Dimensions(n)},n,1,stream);
}
}
