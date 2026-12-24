// CacheClippedIntegral_2D fills the diagonal and first off-diagonal
// entries on the host. Those are the only cross-row dependencies. One
// lane can then finish each row in precisely the serial addition order.
__global__ void finishRows(double *table,int side,const double *cells,const double *columns) {
    int y=blockIdx.x+1;
    int stride=side-1;
    extern __shared__ double column[];
    double sum=table[y*side+y+1];
    for (int x=y+2;x<side;++x) {
        // The strength table is symmetric by construction. Read its
        // contiguous row cooperatively, then let one lane reproduce the
        // additions in stock order, including the partial final group.
        for (int j=threadIdx.x;j<y;j+=blockDim.x)
            column[j]=cells[(x-1)*stride+j];
        __syncthreads();
        if (!threadIdx.x) {
            sum=__dadd_rn(sum,columns[x-1]);
            int j=0;
            for (;j+32<=y;j+=32) {
#pragma unroll
                for (int k=0;k<32;++k) sum=__dadd_rn(sum,column[j+k]);
            }
            for (;j<y;++j) sum=__dadd_rn(sum,column[j]);
            table[x+y*side]=sum;
            table[y+x*side]=sum;
        }
        __syncthreads();
    }
}
void integrate(double *table,int side,const double *cells,const double *columns) {
    GPUArray<double> values,quadrant,sums;
    values.upload(table,side*side);
    quadrant.upload(cells,(side-1)*(side-1));
    sums.upload(columns,side-1);
    finishRows<<<side-3,128,side*sizeof(double)>>>(values.data,side,quadrant.data,sums.data);
    check(cudaGetLastError());
    check(cudaMemcpy(table,values.data,sizeof(double)*side*side,cudaMemcpyDeviceToHost));
}
