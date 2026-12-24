// One resident SpatialMap. Keep the double precision map itself, including
// rounding after each update. A cumulative offset would give different
// values after a run of additions, even for a constant increment.
void uploadSurface(const double *values,int length) {
    storage().raster.upload(values,length);
}
// A non-interpolating map with <=256 distinct values only needs one
// byte per cell. Preserve the actual binary64 values, including every
// addition in the original order, once per category.
constexpr int paletteSize=256;
void uploadLevels(const double *values,int count,const unsigned char *categories,int length) {
    auto &s=storage();
    s.categories=count;
    s.raster.reserve(paletteSize+length/8+int(length%8!=0));
    check(cudaMemcpy(s.raster.data,values,count*sizeof(double),cudaMemcpyHostToDevice));
    check(cudaMemcpy(s.raster.data+paletteSize,categories,length,cudaMemcpyHostToDevice));
}
void downloadSurface(double *values,int length) {
    check(cudaMemcpy(values,storage().raster.data,size_t(length)*sizeof(double),cudaMemcpyDeviceToHost));
}

__global__ void shiftSurface(double *cells,int n,Surface s,Summary *summary) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    bool valid=false;
    if (i<n) {
        double v=__dadd_rn(cells[i],s.increment);
        if (s.maturation) v=__dadd_rn(v,s.correction);
        cells[i]=v;
        valid=!s.maturation && v>s.low && v<s.high;
    }
    unsigned mask=__ballot_sync(0xffffffffu,valid);
    if (mask && threadIdx.x%32==0) atomicAdd(&summary->habitat,__popc(mask));
}

// SpatialMap::ValueAtPoint_S2 multiplies each corner by both weights
// before summing the four terms. Neither texture interpolation nor
// contracting those operations to FMAs preserves the comparison at a limit.
__device__ double mapValue(const Surface &s,const double *cells,double2 p) {
    double a=__ddiv_rn(__dsub_rn(p.x,s.bounds.x0),s.bounds.width);
    double b=__ddiv_rn(__dsub_rn(p.y,s.bounds.y0),s.bounds.height);
    double x=__dmul_rn(fmin(1.,fmax(0.,a)),s.cols-1.);
    double y=__dmul_rn(fmin(1.,fmax(0.,b)),s.rows-1.);
    if (!s.interpolate) {
        int pixel=int(round(x))+int(round(y))*s.cols;
        if (s.maturation) pixel=reinterpret_cast<const unsigned char *>(cells+paletteSize)[pixel];
        return cells[pixel];
    }
    int l=int(floor(x)),r=int(ceil(x)),d=int(floor(y)),u=int(ceil(y));
    double fx=x-l,fy=y-d;
    double ld=__dmul_rn(__dmul_rn(cells[l+d*s.cols],1.-fx),1.-fy);
    double rd=__dmul_rn(__dmul_rn(cells[r+d*s.cols],fx),1.-fy);
    double lu=__dmul_rn(__dmul_rn(cells[l+u*s.cols],1.-fx),fy);
    double ru=__dmul_rn(__dmul_rn(cells[r+u*s.cols],fx),fy);
    return __dadd_rn(__dadd_rn(__dadd_rn(ld,rd),lu),ru);
}
