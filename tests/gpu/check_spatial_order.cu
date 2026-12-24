// Differential check for the resident weighted interaction kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "gpu/spatial/ordered/tree.cuh"
#include "gpu/spatial/ordered/normal.cuh"
#include <cmath>

__global__ void expSamples(int n,float *in) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) in[i]=ordered::scalarExp(in[i]);
}
static bool checkExp() {
    const int chunk=1<<20;
    std::vector<float> args(chunk),values(chunk);
    GPUArray<float> device;
    // All binary32 exponents in [-32,-2^-25], including inputs almost
    // exactly halfway between two adjacent rounded results.
    int batches=std::getenv("SLIM_GPU_EXHAUSTIVE") ? 30*8 : 8;
    for (int j=0;j<batches;++j) {
        for (int i=0;i<chunk;++i) {
            unsigned bits=(132u<<23)-(j*chunk+i)*(30*8/batches);
            std::memcpy(&args[i],&bits,4);
            args[i]=-args[i];
        }
        device.upload(args.data(),chunk);
        expSamples<<<chunk/256,256>>>(chunk,device.data);
        check(cudaMemcpy(values.data(),device.data,chunk*sizeof(float),cudaMemcpyDeviceToHost));
        for (int i=0;i<chunk;++i) if (values[i]!=std::exp(args[i])) {
            std::fprintf(stderr,"expf(%a) mismatch, host=%a gpu=%a\n",args[i],std::exp(args[i]),values[i]);
            return false;
        }
    }
    std::puts("Scalar Gaussian tail matches libm.");
    return true;
}
static void native(const double2 *p,int *begin,int *end,int phase=0) {
    if (end-begin<2) return;
    int *mid=begin+(end-begin)/2;
    std::nth_element(begin,mid,end,[&](int a,int b){
        return phase ? p[a].y<p[b].y : p[a].x<p[b].x;
    });
    native(p,begin,mid,phase^1);
    native(p,mid+1,end,phase^1);
}
int main() {
    if (!checkExp()) return 5;
    std::mt19937_64 rng(47);
    std::uniform_real_distribution<double> sample(-100.,100.);
    std::vector<double2> xy(1000000);
    for (auto &p:xy) p={sample(rng),sample(rng)};
    GPUArray<double2> coords;
    coords.upload(xy.data(),int(xy.size()));
    ordered::Tree tree;
    for (int n:{1,2,3,17,31,32,33,127,128,129,255,256,257,258,511,512,513,514,1025,
                4096,50000,78125,100000,100001,1000000}) {
        std::vector<int> host(n),device(n);
        std::iota(host.begin(),host.end(),0);
        native(xy.data(),host.data(),host.data()+n);
        auto *order=tree.build(coords.data,nullptr,n);
        check(cudaMemcpy(device.data(),order,sizeof(int)*n,cudaMemcpyDeviceToHost));
        if (*tree.duplicate.host) return 3;
        for (int j=0;j<n;++j) if (host[j]!=device[j]) {
            std::fprintf(stderr,"k-d order mismatch at n=%d j=%d host=%d gpu=%d\n",n,j,host[j],device[j]);
            return 1;
        }
    }
    check(cudaMemcpy(coords.data+7,coords.data,sizeof(double2),cudaMemcpyDeviceToDevice));
    tree.build(coords.data,nullptr,256);
    check(cudaDeviceSynchronize());
    if (!*tree.duplicate.host) return 4;
    std::puts("All k-d tree orders match.");
    if (std::getenv("SLIM_GPU_TREE_TIMING")) {
        for (int n:{50000,78125,100000}) {
            cudaEvent_t a,b;
            check(cudaEventCreate(&a));
            check(cudaEventCreate(&b));
            check(cudaEventRecord(a));
            for (int i=0;i<100;++i) tree.build(coords.data,nullptr,n);
            check(cudaEventRecord(b));
            check(cudaEventSynchronize(b));
            float ms;
            check(cudaEventElapsedTime(&ms,a,b));
            std::printf("%d points, %.1f us/build\n",n,10*ms);
            check(cudaEventDestroy(a));
            check(cudaEventDestroy(b));
        }
    }
}
