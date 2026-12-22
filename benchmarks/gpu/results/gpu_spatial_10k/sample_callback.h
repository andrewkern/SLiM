#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>

// The model runs one reproduction block in a serial executable. The first
// call of each tick also creates a grid. Its duration is recorded separately.
// Pick about one in 32 subsequent calls without advancing SLiM's RNG.
struct SpatialCallbackSample {
    using Clock = std::chrono::steady_clock;
    long long ns[8] = {}, calls[8] = {}, total = 0;
    const void *root = nullptr;
    Clock::time_point last;
    bool first = true;
    bool start() {
        ++total;
        if (first) {
            first = false;
            return false;
        }
        if (((static_cast<unsigned>(total)*2654435761u) >> 27) != 0) return false;
        last = Clock::now();
        return true;
    }
    void lap(int pos) {
        if (pos>7) std::abort();
        auto now = Clock::now();
        ns[pos] += std::chrono::duration_cast<std::chrono::nanoseconds>(now-last).count();
        ++calls[pos];
        last = now;
    }
    ~SpatialCallbackSample() {
        std::fprintf(stderr, "CALLBACK_ADULTS %lld\n", total);
        for (int i=0; i<8; ++i)
            std::fprintf(stderr, "CALLBACK_NS %d %lld %lld\n", i, calls[i], ns[i]);
        auto begin = last = Clock::now();
        for (int j=0; j<4096; ++j)
            for (int i=0; i<8; ++i) lap(i);
        auto span = std::chrono::duration_cast<std::chrono::nanoseconds>(last-begin).count();
        std::fprintf(stderr, "CALLBACK_CLOCK %lld %lld\n", 8LL*4096, (long long)span);
    }
};
extern SpatialCallbackSample nonwfSample;
