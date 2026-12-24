// Image channels are row major. Eidos matrices are column major. A
// SpatialMap adds a vertical flip to put the first row at the top.
#include <cuda_runtime.h>
#include "gpu/common/batch.h"
#include "gpu/common/large_pages.h"
#include "raster.h"

namespace spatial {
namespace {
constexpr int side=32;
template<class T,bool flip>
__global__ void transpose(const T *in,int w,int h,int stride,int channel,double *out) {
    __shared__ double values[side][side+1];
    int x=blockIdx.x*side+threadIdx.x,y=blockIdx.y*side+threadIdx.y;
    for (int j=0;j<side;j+=8) {
        if (x<w && y+j<h) {
            double v=in[((y+j)*w+x)*stride+channel];
            values[threadIdx.y+j][threadIdx.x]=flip ? v : __ddiv_rn(v,255.);
        }
    }
    __syncthreads();
    x=blockIdx.x*side+threadIdx.y;
    y=blockIdx.y*side+threadIdx.x;
    for (int j=0;j<side;j+=8) {
        if (x+j<w && y<h)
            out[(flip ? w-1-x-j : x+j)*h+y]=values[threadIdx.x][threadIdx.y+j];
    }
}

template<class T,bool flip> bool convert(const T *in,int64_t w,int64_t h,int stride,int channel,double *out) {
    if (!slim_gpu::runtime.use("SLIM_GPU_SPATIAL") || !in || w<=0 || h<=0 ||
        h>65535*side || w>INT32_MAX/h/stride || w*h<(1<<19) || std::getenv("SLIM_GPU_HOST_RASTER"))
        return false;
    TreeClock timer(flip ? "spatial_map_matrix" : "spatial_image_matrix");
    size_t n=w*h,bytes=n*stride*sizeof(T);
    // This is a one-off conversion. Avoid retaining a large workspace
    // after initialization or displacing the resident population.
    void *device=nullptr;
    size_t offset=(bytes+7)&~size_t(7);
    if (cudaMalloc(&device,offset+n*sizeof(double))!=cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    auto *result=reinterpret_cast<double *>(static_cast<char *>(device)+offset);
    slim_gpu::largePages(out,n*sizeof(double));
    bool ok=cudaMemcpy(device,in,bytes,cudaMemcpyHostToDevice)==cudaSuccess;
    if (ok) {
        dim3 blocks((w+side-1)/side,(h+side-1)/side);
        transpose<T,flip><<<blocks,dim3(side,8)>>>(static_cast<T *>(device),int(w),int(h),stride,channel,result);
        ok=cudaGetLastError()==cudaSuccess &&
            cudaMemcpy(out,result,n*sizeof(double),cudaMemcpyDeviceToHost)==cudaSuccess;
    }
    cudaFree(device);
    return ok;
}
}
bool channelMatrix(const unsigned char *bytes,int64_t width,int64_t height,int stride,int channel,double *out) {
    return convert<unsigned char,false>(bytes,width,height,stride,channel,out);
}
bool mapMatrix(const double *matrix,int64_t width,int64_t height,double *out) {
    return convert<double,true>(matrix,height,width,1,0,out);
}
}
