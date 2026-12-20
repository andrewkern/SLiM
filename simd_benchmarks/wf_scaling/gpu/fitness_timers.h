// Serial WF diagnostic only. Timers are inclusive of nested calls.
#pragma once
#include <chrono>

struct FitnessTimers {
    double parentPack = 0, drawLoop = 0, parentTrip = 0, install = 0;
    double event[3] = {};
    int count[3] = {}, batches = 0;
    double usage = 0, reclaim = 0, removal = 0, unique = 0;
    double prepare = 0, demand = 0, convert = 0, buffers = 0, lookup = 0, registry = 0;
};
inline FitnessTimers &fitnessTimers() {
    static FitnessTimers timers;
    return timers;
}
struct FitnessScope {
    using Clock = std::chrono::steady_clock;
    double &total;
    Clock::time_point start;
    explicit FitnessScope(double &target) : total(target), start(Clock::now()) {}
    ~FitnessScope() { total += std::chrono::duration<double>(Clock::now()-start).count(); }
};
