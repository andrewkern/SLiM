// Eidos applies the vector kernel to complete groups of eight distances
// and a scalar expf to the remaining elements *of each row*. These are
// different functions, even near the center of the kernel. This path
// is enabled only for the AVX2+FMA tier and bounded normal exponents.
#pragma once
namespace ordered {
// Same range reduction, coefficients and rounding points as
// Sleef_expf8_u10avx2 in eidos/sleef/sleefinline_avx2.h (BSL-1.0).
__device__ inline float vectorExp(float x) {
    int k=__float2int_rn(__fmul_rn(x,1.4426950408889634f));
    float r=__fmaf_rn(float(k),-0.693145751953125f,x);
    r=__fmaf_rn(float(k),-1.428606765330187e-6f,r);
    float u=0.00019852761761285365f;
    u=__fmaf_rn(u,r,0.0013930435525253415f);
    u=__fmaf_rn(u,r,0.0083333607763051987f);
    u=__fmaf_rn(u,r,0.041666485369205475f);
    u=__fmaf_rn(u,r,0.1666666716337204f);
    u=__fmaf_rn(u,r,0.5f);
    u=__fadd_rn(1.f,__fmaf_rn(__fmul_rn(r,r),u,r));
    return __uint_as_float(__float_as_uint(u)+(unsigned(k)<<23));
}

// Reproduce the scalar libm expf in the supported glibc build. Reduce
// in units of ln(2)/32, evaluate the cubic in binary64, round once to
// binary32. Roots are 2^(i/32), rounded to nearest binary64.
__device__ const double binaryRoots[]={
    1.,1.0218971486541166,1.0442737824274138,1.0671404006768237,
    1.0905077326652577,1.1143867425958924,1.1387886347566916,1.1637248587775775,
    1.189207115002721,1.215247359980469,1.241857812073484,1.2690509571917332,
    1.2968395546510096,1.3252366431597413,1.3542555469368927,1.383909881963832,
    1.4142135623730951,1.4451808069770467,1.4768261459394993,1.5091644275934228,
    1.5422108254079407,1.5759808451078865,1.6104903319492543,1.6457554781539649,
    1.681792830507429,1.7186192981224779,1.7562521603732995,1.7947090750031072,
    1.8340080864093424,1.8741676341103,1.9152065613971474,1.9571441241754002
};
__device__ inline float scalarExp(float x) {
    double z=__dmul_rn(double(x),32.*1.4426950408889634);
    int k=__double2int_rn(z);
    double r=__dsub_rn(z,double(k));
    double a=__fma_rn(0.055503615593415351/32768.,r,0.2402284522445722/1024.);
    double b=__fma_rn(0.69314718069162029/32.,r,1.);
    double y=__fma_rn(a,__dmul_rn(r,r),b);
    double scale=__longlong_as_double(__double_as_longlong(binaryRoots[k&31])+
                                    (static_cast<long long>(k>>5)*(1ll<<52)));
    return __double2float_rn(__dmul_rn(y,scale));
}
__device__ inline float strength(float distance,float twoSigmaSquared,bool vector) {
    float square=__fmul_rn(distance,distance);
    return vector ? vectorExp(__fmul_rn(square,__fdiv_rn(-1.f,twoSigmaSquared))) :
                    scalarExp(__fdiv_rn(-square,twoSigmaSquared));
}
}
