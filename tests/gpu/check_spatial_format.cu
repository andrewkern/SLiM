// Compare the two CUDA passes used for output with libc on the host.
// Compile this file alone, with the generated spatial_ziggurat.h on the
// include path. Use the same device functions as the simulation.
#include "gpu/batch.cu"
#include <cmath>
#include <limits>
#include <random>
#include <vector>

struct TextResult {
    int length;
    char text[48];
};

__global__ void checkValues(int n,const double *values,int digits,TextResult *rows) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    spatial::Writer count{nullptr,0}, emit{rows[i].text,0};
    if (!count.real(values[i],digits)) {
        rows[i].length = -1;
        return;
    }
    bool ok = count.used<int(sizeof(rows[i].text)) && emit.real(values[i],digits);
    rows[i].length = ok && count.used==emit.used ? count.used : -2;
}

int main() {
    std::mt19937_64 gen(64920);
    for (int digits : {9,17,18}) {
        int hi = digits==9 ? 24 : 40;
        std::vector<double> input{0.,-0.,INFINITY,-INFINITY,NAN,std::numeric_limits<double>::denorm_min()};
        auto neighbors = [&](double x) {
            for (double y : {std::nextafter(x,0.),x,std::nextafter(x,HUGE_VAL)}) {
                input.push_back(y);
                input.push_back(-y);
            }
        };
        // Include changes of decimal exponent, half-way cases, the
        // boundaries of the device path and both signs of zero.
        for (int e=-48;e<=15;++e) neighbors(std::pow(10.,e));
        for (int e=-150;e<=hi+1;++e) {
            neighbors(std::ldexp(1.,e));
            for (int j=0;j<4096;++j) {
                double v = std::ldexp(1.+std::ldexp(double(gen()>>12),-52),e);
                input.push_back(j%2 ? -v : v);
            }
        }
        for (int j=1;j<10000;j+=2)
            neighbors(std::ldexp(double(j),-digits));
        GPUArray<double> device;
        GPUArray<TextResult> output;
        int n = int(input.size());
        device.upload(input.data(),n);
        output.reserveInitialized(n);
        checkValues<<<(n+127)/128,128>>>(n,device.data,digits,output.data);
        check(cudaGetLastError());
        std::vector<TextResult> rows(n);
        check(cudaMemcpy(rows.data(),output.data,n*sizeof(TextResult),cudaMemcpyDeviceToHost));
        int fallback = 0;
        for (int i=0;i<n;++i) {
            double x = input[i];
            bool supported = x==0. || (std::isfinite(x) && std::ilogb(x)>=-149 && std::ilogb(x)<=hi);
            if (!supported && rows[i].length==-1) { ++fallback; continue; }
            char expected[48];
            int length = std::snprintf(expected,sizeof(expected),"%.*g",digits,x);
            if (!supported || rows[i].length!=length || std::memcmp(expected,rows[i].text,length)) {
                std::fprintf(stderr,"%.*g (%a, p=%d) expected %s, got %.*s, length %d\n",
                             17,x,x,digits,expected,std::max(0,rows[i].length),rows[i].text,rows[i].length);
                return 1;
            }
        }
        std::printf("%d digits, %d exact results, %d expected fallbacks\n",digits,n-fallback,fallback);
    }
}
