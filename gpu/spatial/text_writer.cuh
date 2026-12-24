#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace spatial {
// For a p-digit %g conversion the rounded integer is x*10^(p-1-e).
// Form the exact significand times 5^k as a 128-bit product. The only
// rounding is a binary right shift, nearest with ties to even. Return to
// the standard writer for values outside this bounded exponent range.
__constant__ uint64_t powersOfFive[28] = {
    1ull,5ull,25ull,125ull,
    625ull,3125ull,15625ull,78125ull,
    390625ull,1953125ull,9765625ull,48828125ull,
    244140625ull,1220703125ull,6103515625ull,30517578125ull,
    152587890625ull,762939453125ull,3814697265625ull,19073486328125ull,
    95367431640625ull,476837158203125ull,2384185791015625ull,11920928955078125ull,
    59604644775390625ull,298023223876953125ull,1490116119384765625ull,7450580596923828125ull
};
// Very small trait effects need more than a 64-bit power of five.
// Multiply in chunks, retaining the guard bit and every lower bit.
__device__ __noinline__ uint64_t extended(uint64_t sig,int shift,int k) {
    uint64_t limbs[4] = {sig,0,0,0};
    while (k) {
        int part = min(k,27);
        uint64_t scale = powersOfFive[part], carry = 0;
        for (int i=0;i<4;++i) {
            uint64_t v = limbs[i]*scale+carry;
            carry = __umul64hi(limbs[i],scale)+(v<carry);
            limbs[i] = v;
        }
        k -= part;
    }
    int word = (shift-1)/64, bit = (shift-1)%64;
    uint64_t first = limbs[word], half = uint64_t(1)<<bit;
    uint64_t lower = first&(half-1);
    for (int i=0;i<word;++i) lower |= limbs[i];
    uint64_t v = limbs[word+1]<<(63-bit);
    if (bit<63) v |= first>>(bit+1);
    return v+((first&half) && (lower || (v&1)));
}
__device__ uint64_t rounded(uint64_t significand,int exponent,int k) {
    if (k>27 || 52-exponent-k>=64) return extended(significand,52-exponent-k,k);
    uint64_t scale = powersOfFive[k];
    uint64_t lo = significand*scale, hi = __umul64hi(significand,scale);
    int shift = 52-exponent-k;
    uint64_t v = (hi<<(64-shift)) | (lo>>shift);
    uint64_t half = uint64_t(1)<<(shift-1);
    uint64_t rem = lo&((half<<1)-1);
    return v+(rem>half || (rem==half && (v&1)));
}
struct Writer {
    char *out;
    int used;
    __device__ void put(char x) { if (out) out[used] = x; ++used; }
    template<class T> __device__ void integer(T v) {
        T q = v;
        int n = 1;
        while (q>=10) { q /= 10; ++n; }
        used += n;
        if (out) for (int j=1;j<=n;++j) {
            out[used-j] = '0'+v%10;
            v /= 10;
        }
    }
    __device__ void permanent(uint64_t v) {
        if (v<=UINT32_MAX) { integer(unsigned(v)); return; }
        integer(v);
    }
    __device__ void name(int deme,int i) {
        put('p'); integer(deme); put(':'); put('i'); integer(i);
    }
    __device__ bool real(double x,int p,bool decimal=false) {
        uint64_t bits = __double_as_longlong(x);
        if (bits>>63) put('-');
        if (!(bits<<1)) { put('0'); if (decimal) { put('.'); put('0'); } return true; }
        int exp = int((bits>>52)&2047)-1023;
        // Includes every nonzero binary32 subnormal. Keep the exponent
        // below the precision so positive scientific notation falls back.
        if (exp < -149 || exp > (p==6 ? 18 : p==9 ? 24 : 40)) return false;
        uint64_t sig = (bits&((1ull<<52)-1)) | (1ull<<52);
        // floor(log10(2^exp)) is either the correct decimal exponent
        // or one below. Recompute after a carry to avoid double rounding.
        int e = (exp*78913)>>18;
        int k = p-1-e;
        uint64_t v = rounded(sig,exp,k);
        if (v>=(p==6 ? 1000000ull : p==9 ? 1000000000ull : p==17 ? 100000000000000000ull : 1000000000000000000ull)) {
            ++e;
            v = rounded(sig,exp,k-1);
        }
        bool scientific = e < -4;
        int point = scientific ? 1 : e+1;
        if (point<=0) {
            put('0'); put('.');
            for (int j=point;j<0;++j) put('0');
        }
        int last = p;
        while (last>1 && last>point && v%10==0) { --last; v/=10; }
        bool dot = point>0 && point<last;
        used += last+int(dot);
        if (out) {
            int i = used;
            for (int j=last;j>0;--j) {
                out[--i] = '0'+v%10;
                v /= 10;
                if (dot && j==point+1) out[--i] = '.';
            }
        }
        if (decimal && point>0 && !dot) { put('.'); put('0'); }
        if (scientific) {
            put('e'); put('-');
            put('0'+(-e)/10); put('0'+(-e)%10);
        }
        return true;
    }
};
}
