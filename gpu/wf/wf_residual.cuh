// A single small column sometimes has a deficit between two points of
// the binary64 grid used by the prefix scan. Earlier demands are exact.
// Start at its first donor, repeat GSL's two rounded subtractions, and
// stop when the residual is on the grid again. While it isn't, write
// those donors explicitly. Adjust subsequent prefix sums by the exact
// displacement, or let the general stack algorithm redo the whole table.
__device__ void repair(Work *w,Table *t,Dimensions pop) {
    __shared__ int shift;
    int s = w->fractional, ns = w->lowCount, nb = pop.n-ns;
    // All warps must have read the old serial flag before it can change.
    __syncthreads();
    if (!threadIdx.x) {
        shift = 0;
        Mass base = s ? w->small[s-1].end : 0;
        int first = s ? bound(w->big,nb,base,false) : 0;
        if (s && first<nb && w->big[first].end==base) ++first;
        w->correctedFirst = w->correctedEnd = first;
        double small = w->probability[w->small[s].index];
        Mass end = w->small[s].end;
        for (int j=first;j<nb;++j) {
            if (j-first==128) { w->serial = 1; break; }
            Column donor = w->big[j];
            double big = j==first ? pop.mean+double(donor.end-base)*pop.unit : w->probability[donor.index];
            double q = __dsub_rn(big,__dsub_rn(pop.mean,small));
            if (q/pop.unit==floor(q/pop.unit)) {
                double d = fabs(q-pop.mean)/pop.unit;
                Mass corrected = q>=pop.mean ? donor.end-Mass(d) : donor.end+Mass(d);
                if ((q<pop.mean && corrected<donor.end) || corrected<=base ||
                    (corrected>end && (corrected-end>1 || w->small[ns-1].end==~Mass(0))) ||
                    (corrected<end && end-corrected>1)) w->serial = 1;
                else shift = int(corrected>end)-int(corrected<end);
                break;
            }
            if (q>=pop.mean || j+1>=nb) { w->serial = 1; break; }
            setColumn(t,pop.n,donor.index,w->big[j+1].index,__dmul_rn(pop.n,q));
            w->correctedEnd = j+1;
            small = q;
        }
    }
    __syncthreads();
    if (shift) {
        for (int i=s+threadIdx.x;i<ns;i+=blockDim.x) w->small[i].end += shift;
    }
    __syncthreads();
}
