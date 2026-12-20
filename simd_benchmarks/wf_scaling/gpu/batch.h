// Experimental single-autosome WF benchmark. One launch per population.
#pragma once
#include <cstdint>
struct Pair { int start[2], end[2]; };
struct Entry { int position, id; float het, hom; };
struct Range { int start, length; };
struct Patch { uint16_t child, slot; };
struct Batch {
    static constexpr int maxN = 10000, maxRuns = 16, maxEntries = 2000000, maxIDs = 65536;
    double initial[maxN];
    Pair pairs[maxN * maxRuns];
    int ids[maxEntries];
    Entry entries[maxIDs];
    Range ranges[2*maxN];
    uint16_t slots[2*maxN];
    Patch patches[2*maxN];
    Range maps[2][2*maxN];
    // Opaque run identities. Only the host may dereference them.
    uintptr_t fresh[2*maxN], tokens[2][2*maxN];
};
Batch *getBatch();
const double *runBatch(int n, int runs, int entries, int ids, int offset, int filteredRuns, int map, bool tokens, int patchCount);
void verifyMap(int map, const Range *ranges);

struct WeightedRun { int start, length, copies; };
struct Tally {
    static constexpr int maxRuns = 2*Batch::maxN*Batch::maxRuns, maxEntries = 8000000;
    WeightedRun runs[maxRuns];
    int ids[maxEntries];
    int counts[Batch::maxIDs];
};
Tally *getTally();
void runTally(int runs, int entries, int offset, int ids);
constexpr int arenaSize = 1 << 24;

#ifndef __CUDACC__
#include <cstdlib>
#include <cstring>
// Serial append-only storage. Reserve enough space for an entire batch before
// exposing offsets. An abandoned batch invalidates even its uncommitted handles.
struct RunArena {
    uint32_t generation = 1;
    int offset = 0, used = 0;
    uint64_t hits = 0, misses = 0;

    void reset() {
        if (++generation >= 0x80000000u) std::abort();
        offset = 0;
    }
    void begin(int capacity) {
        if (arenaSize-offset < capacity) reset();
        hits = misses = used = 0;
    }
    int append(uint64_t &handle, const int *src, int n, int *staging, int capacity) {
        if (uint32_t(handle >> 32) == generation) {
            ++hits;
            return int(uint32_t(handle));
        }
        if (n > capacity-used) return -1;
        ++misses;
        int index = offset+used;
        handle = (uint64_t(generation) << 32) | uint32_t(index);
        if (n) std::memcpy(staging+used, src, n*sizeof(int));
        used += n;
        return index;
    }
    void commit() { offset += used; }
};
inline RunArena &tallyArena() { static RunArena arena; return arena; }
inline bool filterEnabled() {
#ifdef SLIM_GPU_RUN_CACHE
    static const bool enabled = std::getenv("SLIM_GPU_FILTER") && std::getenv("SLIM_GPU") &&
        std::getenv("SLIM_GPU_PERSIST") && std::getenv("SLIM_GPU_TALLY");
    return enabled;
#else
    return false;
#endif
}
#endif

#ifndef __CUDACC__
// Only armed inside the serial, no-callback, single-source WF child loop.
// While the serial GPU path owns the current generation, run identities
// live in the contiguous parent-result buffer. The backing Individual**
// array follows its vector across the WF child/parent swap.
struct FlatGeneration {
    uintptr_t *runs = nullptr;
    void *individuals = nullptr;
    void (*restore)(void *, const uintptr_t *) = nullptr;
    void flush() {
        if (runs) restore(individuals, runs);
        runs = nullptr;
    }
};
inline FlatGeneration &flatGeneration() { static FlatGeneration view; return view; }
struct Inheritance {
    static constexpr int size = 2*Batch::maxN;
    uint16_t sources[size], changed[size];
    int recorded = 0, patches = 0, tick = -1;
    uint32_t generation = 0;
    bool active = false, deviceSources = false;
    void invalidate() { flatGeneration().flush(); tick = -1; active = deviceSources = false; }
    void record(int parent) {
        if (recorded >= size) { invalidate(); return; }
        if (parent < 0 || parent >= size) {
            changed[patches++] = recorded;
        } else sources[recorded] = parent;
        ++recorded;
    }
};
inline Inheritance &inheritance() { static Inheritance state; return state; }
inline bool mapEnabled() {
    static const bool enabled = filterEnabled() && std::getenv("SLIM_GPU_MAP");
    return enabled;
}
#endif

// Keep GSL thresholds and uniforms at double precision. The table has
// at most 10,000 rows, so every alias fits in 16 bits.
#include <cstddef>
struct ParentDraws {
    double uniform[2*Batch::maxN], threshold[Batch::maxN];
    uint16_t alias[Batch::maxN];
    uint8_t flags[2*Batch::maxN]; // low bit is strand, next bit marks a CPU event
};
ParentDraws *parentDraws();
uintptr_t *resolveParents(uint16_t *sources, int map);

#ifndef __CUDACC__
struct ParentState {
    const void *table = nullptr;
    int mutations = 0, breaks = 0;
    bool supplied = false;
};
inline ParentState &parentState() { static ParentState state; return state; }
inline bool parentsEnabled() {
    static const bool enabled = mapEnabled() && std::getenv("SLIM_GPU_PARENTS");
    return enabled;
}
#endif

#ifndef __CUDACC__
inline bool tokensEnabled() {
    static const bool enabled = parentsEnabled() && std::getenv("SLIM_GPU_TOKENS");
    return enabled;
}
#endif

// A bounded batch of single-breakpoint and/or single-insertion gametes.
// All positions and mutation indices refer to stock SLiM's draws.
struct GameteEdit {
    Range left, right;
    int breakpoint, mutation, position, offset;
};
struct EditBatch {
    static constexpr int capacity = 2048, maxIDs = 1<<20;
    GameteEdit edits[capacity];
    int lengths[capacity], ids[maxIDs];
};
EditBatch *editBatch();
void buildGametes(int count, int ids, int base, bool audit);
void readGametes(int count, int ids);

#ifndef __CUDACC__
struct EditTraffic {
    uint64_t edits = 0, reserved = 0, restored = 0;
};
inline EditTraffic &editTraffic() { static EditTraffic traffic; return traffic; }

// High bit distinguishes a device-only length from an arena generation.
// A flat generation owns every live device-only handle until restoration.
constexpr uint64_t deviceOnly = uint64_t(1) << 63;
template<class R> int runLength(const R *run) {
    return run->gpu_all_ & deviceOnly ? int((run->gpu_all_ ^ deviceOnly)>>32) : run->size();
}
template<class R> void restoreGametes(const uintptr_t *runs, int count) {
    static R *pending[Inheritance::size];
    auto *data = getTally();
    int n = 0, total = 0;
    auto finish = [&]() {
        if (!n) return;
        readGametes(n, total);
        editTraffic().restored += total;
        for (int i=0; i<n; ++i) {
            auto range = data->runs[i];
            pending[i]->emplace_back_bulk(data->ids+range.copies, range.length);
        }
        n = total = 0;
    };
    for (int i=0; i<count; ++i) {
        auto *run = reinterpret_cast<R *>(runs[i]);
        if (!(run->gpu_all_ & deviceOnly)) continue;
        int length = runLength(run);
        if (length > EditBatch::maxIDs-total) finish();
        uint32_t start = uint32_t(run->gpu_all_);
        // Mark now to deduplicate shared runs within this serial gather.
        run->gpu_all_ = (uint64_t(tallyArena().generation)<<32) | start;
        pending[n] = run;
        data->runs[n++] = {int(start), length, total};
        total += length;
    }
    finish();
}
#endif

#ifndef __CUDACC__
inline bool editsEnabled() {
    static const bool enabled = tokensEnabled() && std::getenv("SLIM_GPU_EDITS");
    return enabled;
}
inline bool flatEnabled() {
    static const bool enabled = tokensEnabled() && std::getenv("SLIM_GPU_FLAT");
    return enabled;
}
#endif
