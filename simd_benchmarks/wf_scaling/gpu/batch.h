// Experimental single-autosome WF benchmark. One launch per population.
#pragma once
#include <cstdint>
#include <cstddef>
struct Pair { int start[2], end[2]; };
struct Entry { int position, id; float het, hom; };
struct Range { int start, length; };
#ifndef SLIM_GPU_POPULATION
#define SLIM_GPU_POPULATION 10000
#endif
// A mapped slot reserves its high bit for a newly generated range.
#if SLIM_GPU_POPULATION >= 16384
using HaploIndex = uint32_t;
#else
using HaploIndex = uint16_t;
#endif
constexpr unsigned freshBit = 1u << (8*sizeof(HaploIndex)-1);
static_assert(2*SLIM_GPU_POPULATION < freshBit, "haplosome index overflow");
struct Patch { HaploIndex child, slot; };
struct Batch {
    static constexpr int maxN = SLIM_GPU_POPULATION, maxRuns = 16, maxEntries = 2000000;
    // Tree recording retains lost mutations between simplifications. Size
    // both indexed tables for the allocation high-water mark, which can
    // exceed the live registry. Larger indices still trigger CPU fallback.
    static constexpr int maxIDs = 2*maxN > 65536 ? 2*maxN : 65536;
    double initial[maxN];
    Pair pairs[maxN * maxRuns];
    int ids[maxEntries];
    Entry entries[maxIDs];
    Range ranges[2*maxN];
    HaploIndex slots[2*maxN];
    Patch patches[2*maxN];
    Range maps[2][2*maxN];
    // Filtering preserves start offsets but removes neutral IDs.
    int fullLength[2][2*maxN], freshLength[2*maxN];
    // Opaque run identities. Only the host may dereference them.
    uintptr_t fresh[2*maxN], tokens[2][2*maxN];
};
Batch *getBatch();
const double *runBatch(int n, int runs, int entries, int ids, int offset, int filteredRuns, int map, bool tokens, int patchCount, bool direct, bool async=false);
const double *finishFitness();
void verifyMap(int map, const Range *ranges);

struct WeightedRun { int start, length, copies; };
struct Tally {
    static constexpr int maxRuns = 2*Batch::maxN*Batch::maxRuns, maxEntries = 8000000;
    WeightedRun runs[maxRuns];
    int ids[maxEntries];
    int counts[Batch::maxIDs];
};
Tally *getTally();
void finishTally();
void runTally(int runs, int entries, int offset, int ids, int inherited);
bool queueRunCounts(const void *pool, size_t size, int map);
const int *inheritedCounts(const void *pool, int n);
// Leave the original arenas unchanged for the other benchmark modes.
// Reserve enough space for a typical 100-tick interval between deduplication.
#include <cstdlib>
inline int arenaCapacity() {
    static const int amount = std::getenv("SLIM_GPU_WIDE") ? 1<<26 : 1<<24;
    return amount;
}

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
        if (arenaCapacity()-offset < capacity) reset();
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
    bool unitChildren = false, direct = false;
    const double *fitness = nullptr;
    int previousCount = 0;
    bool pending = false;
    int countedPool = 0, weightedPool = 0;
    void flush() {
        countedPool = weightedPool = 0;
        if (pending) { finishFitness(); pending = false; }
        if (runs) restore(individuals, runs);
        runs = nullptr;
        unitChildren = direct = false;
        fitness = nullptr;
    }
};
inline FlatGeneration &flatGeneration() { static FlatGeneration view; return view; }
struct Inheritance {
    static constexpr int size = 2*Batch::maxN;
    HaploIndex sources[size], changed[size];
    int recorded = 0, patches = 0, tick = -1, longest = 0;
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

// Keep GSL thresholds and uniforms at double precision.
struct ParentSeed { uint64_t low, high; };
struct ParentDraws {
    union {
        double uniform[2*Batch::maxN];
        ParentSeed seeds[Batch::maxN];
    };
    bool replay;
    double threshold[Batch::maxN];
    HaploIndex alias[Batch::maxN];
    uint8_t flags[2*Batch::maxN]; // low bit is strand, next bit marks a CPU event
};
ParentDraws *parentDraws();
void checkParentDraws(double *values);
uintptr_t *resolveParents(HaploIndex *sources, int map);

#ifndef __CUDACC__
struct TreeRequest {
    bool window = false;
    void *children = nullptr, *edges = nullptr, *tables = nullptr;
    int64_t firstPid = 0;
};
inline TreeRequest &treeRequest() { static TreeRequest request; return request; }
struct ParentState {
    const void *table = nullptr;
    int mutations = 0, breaks = 0;
    bool supplied = false, packed = false;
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
    Range left, right;  // With device inputs, left.start holds the child slot.
    int breakpoint, mutation, position, offset;
};
// Inherited stack at the insertion point. Nonnegative values index
// the mutation block, including neutral mutations absent from fitness.
struct EditResult {
    static constexpr int empty = -1, stacked = -2;
    int length, previous, offset;
};
struct EditBatch {
    static constexpr int capacity = Batch::maxN > 10000 ? 8192 : 2048, maxIDs = 1<<20;
    GameteEdit edits[capacity];
    int used;  // Device allocation counter, returned with the results.
    EditResult results[capacity];
    int ids[maxIDs];
};
EditBatch *editBatch();
void buildGametes(int count, int ids, int base, bool audit, int parentMap, bool record, bool deviceInputs);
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
void sortTreeEdges(int n, int nodes, int *parent, int *child, double *left, double *right, const double *time, bool resident = false);

// One autosome, integer coordinates. CUDA computes the marginal ancestry
// labels, coalescences and mutation-node assignments in input node IDs.
struct WFEdge { int left, right, parent, child; };
struct WFMutation { int node, position; };
bool simplifyWF(int n, int length, const uint8_t *flags, int count, WFEdge *edges,
                int &output, int mutations, WFMutation *sites, int *siteOrder, bool resident);

#ifndef __CUDACC__
#include <chrono>
#include <cstdio>
struct TreeClock {
    using Clock = std::chrono::steady_clock;
    const char *tag;
    Clock::time_point start;
    explicit TreeClock(const char *label) : tag(label) {
        static const bool active = std::getenv("SLIM_GPU_TREE_TIMING");
        if (active) start = Clock::now();
        else tag = nullptr;
    }
    ~TreeClock() {
        if (tag) std::fprintf(stderr, "TREE_TIME %s %.9f\n",tag,
            std::chrono::duration<double>(Clock::now()-start).count());
    }
};
#endif

// A deferred WF generation has one source per haplosome. Negative cuts
// denote full inheritance (-1) or explicit multi-event edges (-2).
constexpr int windowGenerations = 32;
struct WindowLink { int id, parent, other, cut; };
struct WindowCut { int child, position; };
void storeWindow(int generation, const WindowCut *cuts, int count);
const WindowLink *compactWindow(int generations, bool simplify, int first,
    int *mutations, int count, int &retained, HaploIndex *lastSources);

#ifndef __CUDACC__
#include <vector>
#include <functional>
#endif
#include "wf_records.h"
#ifndef __CUDACC__
#include "wf_pool.h"
// Only the most recent fixed-size cohort is externally observable. Scripts
// and departures from the eligible WF loop flush all pending generations.
// Only a scheduled simplification can request lossy compaction.
struct TreeWindow {
    static constexpr int n = Inheritance::size;
    std::vector<WFGeneration> rows;
    // Extra intervals use a relative strand in parent and a virtual
    // node offset in child. They are ordered by child, then coordinate.
    std::vector<WFEdge> extra;
    std::vector<int> bases;
    std::vector<int64_t> basePids;
    void *current = nullptr;
    int first = 0, firstMutation = 0, edgeCount = 0, end = 0;
    int base() const { return first + (int(rows.size())-1)*n; }
    int parent(int i) const { return rows.size()==1 ? bases[i] : base()-n+2*i; }
    std::function<void(bool)> write;
    void flush(bool simplify=false) {
        wfPool().publish();
        wfRecords().flush();
        if (rows.empty()) return;
        write(simplify);
        clear();
    }
    void clear() {
        rows.clear();
        extra.clear();
        edgeCount = 0;
        current = nullptr;
        write = nullptr;
    }
};
inline TreeWindow &treeWindow() { static TreeWindow window; return window; }
#endif

#include "wf_loop.h"
