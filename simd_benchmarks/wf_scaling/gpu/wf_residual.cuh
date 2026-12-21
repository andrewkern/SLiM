// A single small column sometimes has a deficit between two points of
// the binary64 grid used by the prefix scan. Earlier demands are exact.
// Start at its first donor, repeat GSL's two rounded subtractions, and
// stop when the residual is on the grid again. While it isn't, write
// those donors explicitly. Adjust subsequent prefix sums by the exact
// displacement, or let the general stack algorithm redo the whole table.
__device__ void repair(Work *w,Table *t) {
    __shared__ int shift;
    int s = w->fractional, ns = w->lowCount, nb = N-ns;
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
            double big = j==first ? mean+double(donor.end-base)*unit() : w->probability[donor.index];
            double q = __dsub_rn(big,__dsub_rn(mean,small));
            if (q/unit()==floor(q/unit())) {
                double d = fabs(q-mean)/unit();
                Mass corrected = q>=mean ? donor.end-Mass(d) : donor.end+Mass(d);
                if ((q<mean && corrected<donor.end) || corrected<=base ||
                    (corrected>end && (corrected-end>1 || w->small[ns-1].end==~Mass(0))) ||
                    (corrected<end && end-corrected>1)) w->serial = 1;
                else shift = int(corrected>end)-int(corrected<end);
                break;
            }
            if (q>=mean || j+1>=nb) { w->serial = 1; break; }
            setColumn(t,donor.index,w->big[j+1].index,__dmul_rn(N,q));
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
