// A half warp collects two tiles of selected mutations, ranks each allele
// against the opposite tile, and places up to 30 effects in stock merge
// order. One lane still performs each double multiply, left to right.
// Keep a stack on either strand together. Only the alleles at that
// coordinate need the unrestricted merge, even on a long chromosome.
constexpr int productWidth=16;
constexpr int productsPerBlock=threads/productWidth;
__device__ int lowerRank(int opposite,int query,unsigned all) {
    int lower=0;
#pragma unroll
    for (int d=productWidth/2;d;d/=2) {
        int p=__shfl_sync(all,opposite,lower+d-1,productWidth);
        if (p<query) lower+=d;
    }
    int last=__shfl_sync(all,opposite,productWidth-1,productWidth);
    return lower+(last<query);
}

__global__ void evaluateTiles(const Step *op,double *weights,int n) {
    int tile=threadIdx.x/productWidth, lane=threadIdx.x%productWidth;
    int i=blockIdx.x*productsPerBlock+tile;
    if (i>=n) return;
    // The two halves of a warp may merge different numbers of tiles.
    constexpr unsigned mask=(1u<<productWidth)-1;
    unsigned shift=tile*productWidth%32, all=mask<<shift;
    auto ballot=[&](bool predicate) { return (__ballot_sync(all,predicate)>>shift)&mask; };
    __shared__ float scratch[productsPerBlock][2*productWidth];
    float *effects=scratch[tile];
    const int *ids=op->arena.selected;
    const Entry *entries=op->entries;
    auto a=op->children[2*i], b=op->children[2*i+1];
    int j=0,k=0;
    auto load=[&](WFRun r,int from) {
        if (lane>=r.selected-from) return Entry{INT_MAX,-1,1.f,1.f};
        // The entry table starts at a cudaMalloc base. Expose its
        // alignment for a single 16-byte load without aliasing Entry.
        static_assert(sizeof(Entry)==16,"Unexpected effect stride");
        const Entry *src=entries+ids[r.start+from+lane];
        return *static_cast<const Entry *>(__builtin_assume_aligned(src,16));
    };
    Entry x=load(a,0), y=load(b,0);
    double product=1.;
    while (j<a.selected || k<b.selected) {
        bool first=lane<a.selected-j, second=lane<b.selected-k;
        int beforeX=__shfl_up_sync(all,x.position,1,productWidth);
        int beforeY=__shfl_up_sync(all,y.position,1,productWidth);
        // Retain one lookahead lane so no duplicate can straddle a tile.
        unsigned stackX=ballot(lane && first && x.position==beforeX);
        unsigned stackY=ballot(lane && second && y.position==beforeY);
        // Each list is complete strictly below its last visible position.
        // Merge that whole prefix, keeping the last lane for lookahead.
        int lastX=__shfl_sync(all,x.position,productWidth-1,productWidth);
        int lastY=__shfl_sync(all,y.position,productWidth-1,productWidth);
        int stop=min(lastX,lastY);
        if (stackX || stackY) {
            int px=__shfl_sync(all,x.position,max(0,__ffs(stackX)-1),productWidth);
            int py=__shfl_sync(all,y.position,max(0,__ffs(stackY)-1),productWidth);
            stop=min(stop,min(stackX ? px : INT_MAX,stackY ? py : INT_MAX));
        }
        int left=__popc(ballot(x.position<stop));
        int right=__popc(ballot(y.position<stop));
        int take=left+right;
        if (!take) {
            if (!lane) {
                Pair pair{{a.start+j,b.start+k},{}};
                while (j<a.selected && entries[ids[a.start+j]].position==stop) ++j;
                while (k<b.selected && entries[ids[b.start+k]].position==stop) ++k;
                pair.end[0]=a.start+j;
                pair.end[1]=b.start+k;
                product=diploidProduct(entries,ids,pair,product);
            }
            j=__shfl_sync(all,j,0,productWidth);
            k=__shfl_sync(all,k,0,productWidth);
            x=load(a,j);
            y=load(b,k);
            continue;
        }
        // Fetch the next pair of tiles while ranking and multiplying
        // this pair. ID equality implies position equality. At a tie
        // the allele on the first strand must precede the second.
        Entry nx=load(a,j+left), ny=load(b,k+right);
        int lessY=lowerRank(y.position,x.position,all);
        int lessX=lowerRank(x.position,y.position,all);
        bool tieY=__shfl_sync(all,x.position,min(productWidth-1,lessX),productWidth)==y.position && lessX<productWidth;
        bool homX=__shfl_sync(all,y.id,min(productWidth-1,lessY),productWidth)==x.id && lessY<productWidth;
        bool homY=__shfl_sync(all,x.id,min(productWidth-1,lessX),productWidth)==y.id && tieY;
        int rankX=lane+lessY, rankY=lane+lessX+int(tieY);
        if (lane<left) effects[rankX]=homX ? x.hom : x.het;
        if (lane<right) effects[rankY]=homY ? 1.f : y.het;
        x=nx; y=ny;
        j+=left;
        k+=right;
        __syncwarp(all);
        if (!lane) {
#pragma unroll 8
            for (int h=0;h<take;++h)
                product=__dmul_rn(product,effects[h]);
        }
        __syncwarp(all);
    }
    if (!lane) weights[i]=product>0. ? product : 0.;
}
