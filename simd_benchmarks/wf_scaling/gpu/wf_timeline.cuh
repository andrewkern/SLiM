// Only real events insert variable numbers of draws into the regular
// parent/count/strand schedule. Expand that small list once on the device.
__global__ void fillShifts(const Step *op,int haplosomes) {
    int i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (!op->timeline.powers || i>op->editCount) return;
    int start = i ? op->edits[i-1].child+1 : 0;
    int stop = i<op->editCount ? op->edits[i].child+1 : haplosomes;
    int shift = i ? op->edits[i-1].draws : 0;
    for (int j=start+int(threadIdx.x%32);j<stop;j+=32) op->shifts[j] = shift;
}
__device__ ParentSeed advance(const WFTimeline &t,int steps) {
    using wf_events::multiply;
    auto *p = t.powers;
    auto factor = multiply(p->local[steps%4096],p->base[(steps/4096)%wfScanTiles]);
    ParentSeed seed = multiply(t.seed,factor);
    // Long rejection chains can extend beyond the entire lookahead.
    if (steps>=4096*wfScanTiles) {
        auto stride = multiply(p->base[wfScanTiles-1],p->local[4095]);
        wf_events::next(stride);
        for (int k=steps/(4096*wfScanTiles);k;k>>=1) {
            if (k&1) seed = multiply(seed,stride);
            stride = multiply(stride,stride);
        }
    }
    return seed;
}
__device__ uint64_t refill(const Step *op,int j,int prior) {
    // A refill immediately precedes a count, after two parent draws for
    // the whole pair. The first gamete's extra draws can shift the second.
    auto state = advance(op->timeline,j+(j&~1)+2+prior+op->shifts[j]);
    return wf_events::next(state);
}
__device__ void fromTimeline(const Step *op,int j,ParentSeed &seed,uint64_t &bits) {
    const auto &t = op->timeline;
    int before = (j+62-t.remaining)/63;
    seed = advance(t,2*j+before+op->shifts[j]);
    int first = t.remaining+(before-1)*63;
    if (j==first+63) bits = refill(op,j,before);
    else {
        bits = before ? refill(op,first,before-1)>>(j-first) : t.bits>>j;
        if (j==first+62) bits = (bits&1) | (refill(op,j+1,before)<<1);
    }
}
