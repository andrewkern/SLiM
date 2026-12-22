// One executable checks any N. Pass --population N before other options.
// Each input file consists of consecutive vectors of N binary64 weights.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <random>
#include <vector>
#include <cstring>
#include "gsl_randist.h"
#include "gpu/common/batch.h"

static void check(cudaError_t status) {
    if (status!=cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
        std::exit(1);
    }
}
#include "gpu/wf/wf_alias.cuh"

// Exercise both the parallel pairing conditions and their boundaries.
// Each vector has a separate seed so a mismatch can be replayed alone.
static void fuzzWeights(std::vector<double> &v, unsigned long long seed) {
    std::mt19937_64 gen(seed);
    int offset = int(gen()%v.size());
    int scale = int(gen()%2001)-1000;
    int shift = int(gen()%53)+1;
    int width = 1+int(gen()%257);
    for (int i=0;i<int(v.size());++i) {
        auto r = gen();
        double u = double(r>>11)*0x1p-53;
        double a = 0.;
        switch (seed%10) {
            case 0: a = std::ldexp(1.+u, int(gen()%2050)-1074); break;
            case 1: a = i==offset ? 1. : std::ldexp(double(1+2*(r%17)), -53); break;
            case 2: a = std::ldexp(double((r%65535)+1), -1074); break;
            case 3: a = i==offset || r%width==0 ? 1.+u : 0.; break;
            case 4: a = std::ldexp(1.+std::ldexp(u,-shift), scale); break;
            case 5: a = 1.+std::ldexp(double(int(r%3)-1), -shift); break;
            case 6: a = std::ldexp(1.+u, (i/width)%65-32); break;
            case 7: a = i==offset ? 1. : 1.-0.03*u; break;
            case 8: a = i==offset ? 1. : double(r%9)/8.; break;
            case 9: a = std::ldexp(1.+u, int(2000LL*i/v.size())-1000); break;
        }
        v[i] = a;
    }
}

int main(int argc,char **argv) {
    using namespace wf_alias;
    int N = 10000;
    if (argc>1 && !std::strcmp(argv[1],"--population")) {
        if (argc<3) return 2;
        char *end = nullptr;
        long value = std::strtol(argv[2],&end,10);
        if (*end || value<1 || value>INT_MAX/2) return 2;
        N = int(value);
        argv[2] = argv[0];
        argc -= 2;
        argv += 2;
    }
    std::vector<double> weights(N), threshold(N);
    std::vector<int> alias(N);
    Tables storage;
    storage.reserve(N);
    auto *w = storage.work;
    auto *out = storage.table;
    double *fitness;
    check(cudaMalloc(&fitness,N*sizeof(double)));
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    int runs=0, slow=0;
    auto compare = [&](bool time) {
        check(cudaMemcpy(fitness,weights.data(),N*sizeof(double),cudaMemcpyHostToDevice));
        prepare(fitness,w,out,N);
        double total=0.,device;
        for (double v : weights) total+=v;
        check(cudaMemcpy(&device,&w->total,sizeof(double),cudaMemcpyDeviceToHost));
        if (device!=total) {
            std::fprintf(stderr,"case %d, total %.17g vs %.17g\n",runs,total,device);
            std::exit(1);
        }
        check(cudaMemcpy(alias.data(),storage.columns.alias,N*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(threshold.data(),storage.columns.threshold,N*sizeof(double),cudaMemcpyDeviceToHost));
        int serial;
        check(cudaMemcpy(&serial,&w->serial,sizeof(int),cudaMemcpyDeviceToHost));
        slow+=serial;
        auto *ref=gsl_ran_discrete_preproc(N,weights.data());
        for (int i=0;i<N;++i)
            if (alias[i]!=int(ref->A[i]) || std::memcmp(&ref->F[i],&threshold[i],sizeof(double))) {
                std::fprintf(stderr,"case %d serial %d column %d: %zu %.17g vs %d %.17g\n",
                    runs,serial,i,ref->A[i],ref->F[i],alias[i],threshold[i]);
                std::exit(1);
            }
        gsl_ran_discrete_free(ref);
        if (time) {
            int reps=serial ? 1 : 200;
            check(cudaEventRecord(start));
            for (int j=0;j<reps;++j) prepare(fitness,w,out,N);
            check(cudaEventRecord(stop));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms,start,stop));
            std::printf("%d,%d,%d,%.3f\n",N,runs,serial,ms*1000/reps);
        }
        ++runs;
    };
    std::printf("N,case,serial,microseconds\n");
    if (argc>1 && !std::strcmp(argv[1],"--fuzz")) {
        if (argc!=4) {
            std::fprintf(stderr,"Usage: %s --fuzz count first_seed\n",argv[0]);
            return 2;
        }
        char *end;
        long count = std::strtol(argv[2],&end,10);
        if (*end || count<=0 || count>INT_MAX-289) return 2;
        unsigned long long seed = std::strtoull(argv[3],&end,10);
        if (*end || end==argv[3] || *argv[3]=='-') return 2;
        for (int j=0;j<count;++j) {
            fuzzWeights(weights,seed+j);
            compare(false);
        }
    } else for (int i=1;i<argc;++i) {
        auto *f = std::fopen(argv[i],"rb");
        if (!f) return 2;
        size_t n;
        while ((n=std::fread(weights.data(),sizeof(double),N,f))) {
            if (n!=N) return 2;
            compare(true);
        }
        std::fclose(f);
    }
    std::mt19937_64 random(41);
    for (int k=0;k<100;++k) {
        for (int i=0;i<N;++i) {
            double x=std::generate_canonical<double,53>(random);
            if (k<8) weights[i]=i==0 ? 1. : (k%2 ? 0. : x);
            else if (k<24) weights[i]=1.+std::ldexp(double((i+k)%3-1),-k);
            else if (k<36) weights[i]=1.+std::ldexp(double(int(random()%3)-1),-50);
            else if (k<64) weights[i]=1.+std::ldexp(x,-k%15);
            else if (k<86) weights[i]=1.-0.05*x;
            else weights[i]=std::ldexp(1.-x*.01, (k-93)*100);
        }
        compare(false);
    }
    // Exact exhaustion, repeated zero-surplus donors, half-ulp ties,
    // partial final tiles, subnormals and more than 16 exponent groups.
    for (int k=0;k<60;++k) {
        for (int i=0;i<N;++i) {
            if (k<12) {
                int v = int(random()%5);
                weights[i] = 1.+std::ldexp(double(v-2),-3-k);
            } else if (k<24) {
                int phase = (i+k)%6;
                weights[i] = phase==0 ? 1.25 : phase==5 ? 0.75 : 1.;
            } else if (k<36) {
                weights[i] = i==0 ? 1. : std::ldexp(double(1+2*(random()%7)),-53+k%3);
            } else if (k<48) {
                weights[i] = std::ldexp(double(1+random()%32),-1074+k%12);
            } else {
                int e = int(1800LL*i/N)-900;
                weights[i] = std::ldexp(1.+std::ldexp(double(random()%1024),-10),e);
            }
        }
        compare(false);
    }
    // A single unusually low weight can have a fractional deficit on
    // the mean's binary64 grid. Vary its location, the donor spacing
    // and ties to cover both immediate and multi-donor corrections.
    std::mt19937_64 rare(41);
    for (int k=0;k<128;++k) {
        double scale = 0.02 + double(k%13)*.009;
        for (double &v : weights) {
            double u = std::generate_canonical<double,53>(rare);
            v = k%3 ? 1.-scale*u : (u<.5 ? 1. : 1.-scale);
        }
        auto low = rare()%N;
        weights[low] = std::generate_canonical<double,53>(rare)*.75;
        compare(false);
    }
    std::fill(weights.begin(),weights.end(),1.);
    compare(true);
    std::fprintf(stderr,"GSL matches %d/%d, serial %d\n",runs,runs,slow);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    cudaFree(fitness);
}
