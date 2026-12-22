// Serial WF diagnostic only. Timers are inclusive of nested calls.
#pragma once
#include <chrono>
#include <iostream>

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

// The serial WF loop enters each of these stages once, in order. Preserve
// the field order used by the benchmark log readers.
struct WFStageClock {
    using Clock = FitnessScope::Clock;
    int tick, stage;
    Clock::time_point start;
    WFStageClock(int current, int index) : tick(current), stage(index), start(Clock::now()) {}

    ~WFStageClock() {
        static double elapsed[7];
        elapsed[stage] = std::chrono::duration<double>(Clock::now()-start).count();
        if (stage != 6) return;

        auto &f = fitnessTimers();
        std::cerr << "DETAIL " << tick << " " << f.prepare << " " << f.demand << " "
                  << f.convert << " " << f.buffers << " " << f.lookup << " " << f.registry << '\n';
        std::cerr << "PIPE " << tick << " " << f.parentPack << " " << f.drawLoop
                  << " " << f.parentTrip << " " << f.install << " " << f.usage << " "
                  << f.reclaim << " " << f.removal << " " << f.unique << " " << f.batches;
        for (double t : f.event) std::cerr << " " << t;
        for (int n : f.count) std::cerr << " " << n;
        f = FitnessTimers{};
        std::cerr << "\nSTAGES " << tick;
        for (double t : elapsed) std::cerr << " " << t;
        std::cerr << std::endl;
    }
};
