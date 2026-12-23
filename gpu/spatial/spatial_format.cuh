// Read-only operations on resident individuals. Write each column in
// population order with an exclusive scan over the encoded row lengths.
struct TextWorkspace {
    GPUArray<int> ids, lengths;
    GPUArray<uint64_t> first;
    GPUArray<Allele> rows;
    GPUArray<int> order;
    GPUArray<Census> census;
    // A page-locked buffer this large can cost more to allocate than
    // it saves on the occasional synchronous readout.
    GPUTransfer<char,false> output;
    void *temp = nullptr;
    size_t bytes = 0;
    ~TextWorkspace() { cudaFree(temp); }
    void reserve(int count) {
        if (count<=lengths.capacity) return;
        lengths.reserve(count);
        cudaFree(temp);
        temp = nullptr;
        check(cub::DeviceScan::ExclusiveSum(temp,bytes,lengths.data,lengths.data,lengths.capacity));
        check(cudaMalloc(&temp,bytes));
    }
};
static TextWorkspace &text() { static TextWorkspace w; return w; }

__global__ void censusKernel(int n,int tick,const Member *members,Census *out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    int age = i<n ? tick-members[i].birth : -1;
    unsigned mask = __ballot_sync(0xffffffffu,age==0);
    for (int j=16;j;j/=2) age = max(age,__shfl_down_sync(0xffffffffu,age,j));
    if (!(i%32)) {
        atomicAdd(&out->newborns,__popc(mask));
        atomicMax(&out->oldest,age);
    }
}
Census census(int size,int tick) {
    auto &s = storage();
    auto &w = text();
    w.census.reserve(1);
    Census result;
    check(cudaMemsetAsync(w.census.data,0,sizeof(Census)));
    censusKernel<<<blocks(size),threads>>>(size,tick,s.bank[s.current].values.data,w.census.data);
    check(cudaMemcpy(&result,w.census.data,sizeof(result),cudaMemcpyDeviceToHost));
    return result;
}

__global__ void firstOccurrence(int n,const WFRun *runs,const int *raw,uint64_t *out) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    auto a = runs[i];
    for (int j=0;j<a.full;++j)
        atomicMin(reinterpret_cast<unsigned long long *>(out+raw[a.start+j]),(uint64_t(i)<<32)|unsigned(j));
}
// The polymorphism ID is the rank of the first appearance. The rows of
// the mutation table itself are ordered by permanent mutation ID. Eidos
// property vectors use the registry's own (unsorted) order.
__global__ void alleleKeys(int n,const Allele *rows,const uint64_t *first,int *indices,
                           uint64_t *keys,const int *rank,int *ids) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    indices[i] = i;
    if (rank) {
        ids[rows[rank[i]].slot] = i;
        keys[i] = rows[i].id;
    } else keys[i] = first[rows[i].slot];
}
bool indexAlleles(int size,int slots,int count,const Allele *rows) {
    if (!count) return true;
    auto &w = text();
    auto &s = storage();
    auto &sort = edgeWorkspace();
    sort.reserve(count);
    w.first.reserve(slots);
    w.ids.reserve(slots);
    w.rows.upload(rows,count);
    w.order.reserve(count);
    check(cudaMemsetAsync(w.first.data,0xff,slots*sizeof(uint64_t)));
    check(cudaMemsetAsync(w.ids.data,0xff,slots*sizeof(int)));
    firstOccurrence<<<blocks(2*size),threads>>>(2*size,s.bank[s.current].runs.data,s.raw.data,w.first.data);
    auto arrange = [&](int *ranks,int *out) {
        alleleKeys<<<blocks(count),threads>>>(count,w.rows.data,w.first.data,sort.a,sort.keys,ranks,w.ids.data);
        size_t bytes = sort.bytes;
        check(cub::DeviceRadixSort::SortPairs(sort.scratch,bytes,sort.keys,sort.sorted,sort.a,out,count));
    };
    arrange(nullptr,sort.b);
    uint64_t last;
    check(cudaMemcpy(&last,sort.sorted+count-1,sizeof(last),cudaMemcpyDeviceToHost));
    if (last==UINT64_MAX) return false;
    arrange(sort.b,w.order.data);
    return true;
}

// For a p-digit %g conversion the rounded integer is x*10^(p-1-e).
// Form the exact significand times 5^k as a 128-bit product. The only
// rounding is a binary right shift, nearest with ties to even. Return to
// the standard writer for values outside this bounded exponent range.
__constant__ uint64_t powersOfFive[28] = {
    1ull,5ull,25ull,125ull,
    625ull,3125ull,15625ull,78125ull,
    390625ull,1953125ull,9765625ull,48828125ull,
    244140625ull,1220703125ull,6103515625ull,30517578125ull,
    152587890625ull,762939453125ull,3814697265625ull,19073486328125ull,
    95367431640625ull,476837158203125ull,2384185791015625ull,11920928955078125ull,
    59604644775390625ull,298023223876953125ull,1490116119384765625ull,7450580596923828125ull
};
// Very small trait effects need more than a 64-bit power of five.
// Multiply in chunks, retaining the guard bit and every lower bit.
__device__ __noinline__ uint64_t extended(uint64_t sig,int shift,int k) {
    uint64_t limbs[4] = {sig,0,0,0};
    while (k) {
        int part = min(k,27);
        uint64_t scale = powersOfFive[part], carry = 0;
        for (int i=0;i<4;++i) {
            uint64_t v = limbs[i]*scale+carry;
            carry = __umul64hi(limbs[i],scale)+(v<carry);
            limbs[i] = v;
        }
        k -= part;
    }
    int word = (shift-1)/64, bit = (shift-1)%64;
    uint64_t first = limbs[word], half = uint64_t(1)<<bit;
    uint64_t lower = first&(half-1);
    for (int i=0;i<word;++i) lower |= limbs[i];
    uint64_t v = limbs[word+1]<<(63-bit);
    if (bit<63) v |= first>>(bit+1);
    return v+((first&half) && (lower || (v&1)));
}
__device__ uint64_t rounded(uint64_t significand,int exponent,int k) {
    if (k>27 || 52-exponent-k>=64) return extended(significand,52-exponent-k,k);
    uint64_t scale = powersOfFive[k];
    uint64_t lo = significand*scale, hi = __umul64hi(significand,scale);
    int shift = 52-exponent-k;
    uint64_t v = (hi<<(64-shift)) | (lo>>shift);
    uint64_t half = uint64_t(1)<<(shift-1);
    uint64_t rem = lo&((half<<1)-1);
    return v+(rem>half || (rem==half && (v&1)));
}
struct Writer {
    char *out;
    int used;
    __device__ void put(char x) { if (out) out[used] = x; ++used; }
    __device__ void integer(unsigned v) {
        unsigned q = v;
        int n = 1;
        while (q>=10) { q /= 10; ++n; }
        used += n;
        if (out) for (int j=1;j<=n;++j) {
            out[used-j] = '0'+v%10;
            v /= 10;
        }
    }
    __device__ void permanent(uint64_t v) {
        if (v<=UINT32_MAX) { integer(unsigned(v)); return; }
        uint64_t q = v;
        int n = 1;
        while (q>=10) { q/=10; ++n; }
        used += n;
        if (out) for (int j=1;j<=n;++j) { out[used-j] = '0'+v%10; v/=10; }
    }
    __device__ void name(int deme,int i) {
        put('p'); integer(deme); put(':'); put('i'); integer(i);
    }
    __device__ bool real(double x,int p) {
        uint64_t bits = __double_as_longlong(x);
        if (bits>>63) put('-');
        if (!(bits<<1)) { put('0'); return true; }
        int exp = int((bits>>52)&2047)-1023;
        // Includes every nonzero binary32 subnormal. Keep the exponent
        // below the precision so positive scientific notation falls back.
        if (exp < -149 || exp > (p==9 ? 24 : 40)) return false;
        uint64_t sig = (bits&((1ull<<52)-1)) | (1ull<<52);
        // floor(log10(2^exp)) is either the correct decimal exponent
        // or one below. Recompute after a carry to avoid double rounding.
        int e = (exp*78913)>>18;
        int k = p-1-e;
        uint64_t v = rounded(sig,exp,k);
        if (v>=(p==9 ? 1000000000ull : p==17 ? 100000000000000000ull : 1000000000000000000ull)) {
            ++e;
            v = rounded(sig,exp,k-1);
        }
        bool scientific = e < -4;
        int point = scientific ? 1 : e+1;
        if (point<=0) {
            put('0'); put('.');
            for (int j=point;j<0;++j) put('0');
        }
        int last = p;
        while (last>1 && last>point && v%10==0) { --last; v/=10; }
        bool dot = point>0 && point<last;
        used += last+int(dot);
        if (out) {
            int i = used;
            for (int j=last;j>0;--j) {
                out[--i] = '0'+v%10;
                v /= 10;
                if (dot && j==point+1) out[--i] = '.';
            }
        }
        if (scientific) {
            put('e'); put('-');
            put('0'+(-e)/10); put('0'+(-e)%10);
        }
        return true;
    }
};

__global__ void column(Column what,int n,int tick,int deme,int females,int digits,Cohort c,const int *raw,
                       const int *ids,int *lengths,int *failed,char *dest,
                       const Allele *alleles,const int *order,const int *counts) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    Writer w{dest ? dest+lengths[i] : nullptr,0};
    bool ok = true;
    switch (what) {
        case Column::Positions:
            ok = w.real(c.xy[i].x,digits);
            w.put(' ');
            ok &= w.real(c.xy[i].y,digits);
            break;
        case Column::Fitness:
            ok = w.real(c.values[i].fitness,digits);
            break;
        case Column::Age:
            w.integer(tick-c.values[i].birth);
            break;
        case Column::Individuals:
            w.name(deme,i);
            w.put(' '); w.put(females<0 ? 'H' : (i<females ? 'F' : 'M'));
            w.put(' '); w.put('1'); w.put(' ');
            ok = w.real(c.xy[i].x,digits);
            w.put(' ');
            ok &= w.real(c.xy[i].y,digits);
            w.put(' ');
            w.integer(tick-c.values[i].birth);
            break;
        case Column::MutationIDs: w.permanent(alleles[i].id); break;
        case Column::Effects: ok = w.real(alleles[i].effect,digits); break;
        case Column::Counts: w.integer(counts[alleles[i].slot]); break;
        case Column::Mutations: {
            auto a = alleles[order[i]];
            w.integer(ids[a.slot]); w.put(' '); w.permanent(a.id); w.put(' ');
            w.put('m'); w.integer(a.type); w.put(' '); w.integer(a.position); w.put(' ');
            ok = w.real(a.effect,digits);
            w.put(' '); ok &= w.real(a.dominance,digits);
            w.put(' '); ok &= w.real(a.hemizygous,digits);
            w.put(' '); w.put('p'); w.integer(a.deme);
            w.put(' '); w.integer(a.tick);
            w.put(' '); w.integer(counts[a.slot]);
            break;
        }
        case Column::Haplosomes: {
            w.name(deme,i/2);
            WFRun a = c.runs[i];
            for (int j=0;j<a.full;++j) {
                int id = ids[raw[a.start+j]];
                if (id<0) ok = false;
                w.put(' '); w.integer(id);
            }
            break;
        }
    }
    w.put(what==Column::Individuals || what==Column::Haplosomes || what==Column::Mutations || i+1==n ? '\n' : ' ');
    if (!dest) lengths[i] = w.used;
    if (!ok) atomicExch(failed,1);
}
// One scan over the concatenated row lengths gives the address of
// every row and the column boundaries needed by the host writer.
struct ColumnEnds {
    static constexpr int limit = 32;
    int end[limit];
};
__global__ void boundaries(ColumnEnds rows,int count,const int *lengths,int *status) {
    int i = threadIdx.x;
    if (i<count) status[i] = lengths[rows.end[i]];
}
const char *formatColumns(ReadColumn *columns,int count,int tick,int deme,int females) {
    if (count<=0 || count>ColumnEnds::limit) return nullptr;
    auto &s = storage();
    auto &w = text();
    int total = 0;
    long long capacity = 0;
    ColumnEnds rows{};
    for (int k=0;k<count;++k) {
        auto &x = columns[k];
        if (x.length<=0 || (x.digits!=9 && x.digits!=17 && x.digits!=18)) return nullptr;
        long long bound = x.what==Column::Haplosomes ? 32+11LL*s.longest : 160;
        if (bound>(INT_MAX-capacity)/x.length) return nullptr;
        capacity += bound*x.length;
        total += x.length;
        rows.end[k] = total;
    }
    auto &a = s.bank[s.current];
    Cohort c{a.xy.data,a.values.data,a.runs.data};
    w.reserve(total+2+count);
    auto *status = w.lengths.data+total+1;
    check(cudaMemsetAsync(status-1,0,2*sizeof(int)));
    auto render = [&](char *dest) {
        int begin = 0;
        for (int k=0;k<count;++k) {
            auto &x = columns[k];
            column<<<blocks(x.length),threads>>>(x.what,x.length,tick,deme,females,x.digits,c,s.raw.data,
                    w.ids.data,w.lengths.data+begin,status,dest,w.rows.data,w.order.data,s.counts.data);
            begin += x.length;
        }
        check(cudaGetLastError());
    };
    render(nullptr);
    size_t scratch = w.bytes;
    check(cub::DeviceScan::ExclusiveSum(w.temp,scratch,w.lengths.data,w.lengths.data,total+1));
    boundaries<<<1,ColumnEnds::limit>>>(rows,count,w.lengths.data,status+1);
    int offsets[ColumnEnds::limit+1];
    check(cudaMemcpy(offsets,status,(count+1)*sizeof(int),cudaMemcpyDeviceToHost));
    if (offsets[0]) return nullptr;
    for (int k=0;k<count;++k) {
        columns[k].start = offsets[k];
        columns[k].bytes = offsets[k+1]-offsets[k];
    }
    // Leave room for the next census to grow without reallocating.
    if (size_t(offsets[count])>w.output.capacity)
        w.output.reserve(size_t(offsets[count])+offsets[count]/8);
    render(w.output.device);
    w.output.receive(offsets[count]);
    check(cudaStreamSynchronize(nullptr));
    return w.output.host;
}
