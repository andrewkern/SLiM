// Shared CUDA buffer views and host interfaces for the WF and spatial loops.
#pragma once
#include "gpu/common/runtime.h"
#include <cstdint>
#include <cstddef>
struct Pair { int start[2], end[2]; };
struct Entry { int position, id; float het, hom; };
struct Range { int start, length; };
// The upper bit tags a fresh range. Slot width is independent of N, so
// the same map remains valid across the former 16-bit boundary.
using HaploIndex = uint32_t;
constexpr unsigned freshBit = 1u << 31;
struct Patch { HaploIndex child, slot; };

// Views into grow-only host/device allocations. No capacity acts as a
// loop bound. These limits bound mutation staging, not population size.
struct Batch {
    static constexpr int maxRuns = 16, maxEntries = 2000000, maxIDs = 1<<20;
    double *initial;
    Pair *pairs;
    int *ids;
    Entry *entries;
    Range *ranges;
    HaploIndex *slots;
    Patch *patches;
    Range *maps[2];
    int *fullLength[2], *freshLength;
    uintptr_t *fresh, *tokens[2];
};
Batch *getBatch(int n=0, int pairs=0);
const double *runBatch(int n, int runs, int entries, int ids, int offset, int filteredRuns, int map, bool tokens, int patchCount, bool direct, bool async=false);
const double *finishFitness();
bool snapshotFitness(int n,double *values,int entries,const Entry *table,const Range *ranges,int used,const int *ids);
void verifyMap(int n, int map, const Range *ranges);

struct WeightedRun { int start, length, copies; };
struct Tally {
    static constexpr int maxRuns = 1<<22, maxEntries = 8000000;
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
    static const int amount = slim_gpu::runtime.use("SLIM_GPU_WIDE") ? 1<<26 : 1<<24;
    return amount;
}

#ifndef __CUDACC__
#include <cstdlib>
#include <cstring>
#include <vector>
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
    static const bool enabled = slim_gpu::runtime.use("SLIM_GPU_FILTER") &&
        slim_gpu::runtime.use("SLIM_GPU_PERSIST") && slim_gpu::runtime.use("SLIM_GPU_TALLY");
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
    // Width of the entire eligible WF cohort in haplosomes. Ordinary
    // per-deme fitness batches and nonWF never set this width.
    int size = 0;
    std::vector<HaploIndex> sources, changed;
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
inline int wfHaplosomes() { return inheritance().size; }
inline int wfN() { return wfHaplosomes()/2; }
inline bool mapEnabled() {
    static const bool enabled = filterEnabled() && slim_gpu::runtime.use("SLIM_GPU_MAP");
    return enabled;
}
#endif

// Keep GSL thresholds and uniforms at double precision.
struct ParentSeed { uint64_t low, high; };
struct ParentDraws {
    int n;
    bool replay;
    double *uniform;
    // A launch transfers either two uniforms or one checkpoint per child.
#ifdef __CUDACC__
    __host__ __device__
#endif
    ParentSeed *seeds() const {
        static_assert(sizeof(ParentSeed)==2*sizeof(double), "Wrong parent checkpoint size");
        return reinterpret_cast<ParentSeed *>(uniform);
    }
    double *threshold;
    HaploIndex *alias;
    uint8_t *flags; // low bit is strand, next bit marks a CPU event
};
ParentDraws *parentDraws(int n);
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
    static const bool enabled = mapEnabled() && slim_gpu::runtime.use("SLIM_GPU_PARENTS");
    return enabled;
}
#endif

#ifndef __CUDACC__
inline bool tokensEnabled() {
    static const bool enabled = parentsEnabled() && slim_gpu::runtime.use("SLIM_GPU_TOKENS");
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
    static constexpr int capacity = 8192, maxIDs = 1<<20;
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
    static std::vector<R *> pending;
    pending.resize(count < Tally::maxRuns ? count : Tally::maxRuns);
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
        if (n == Tally::maxRuns || length > EditBatch::maxIDs-total) finish();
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
    static const bool enabled = tokensEnabled() && slim_gpu::runtime.use("SLIM_GPU_EDITS");
    return enabled;
}
inline bool flatEnabled() {
    static const bool enabled = tokensEnabled() && slim_gpu::runtime.use("SLIM_GPU_FLAT");
    return enabled;
}
#endif
// Six bits distinguish birth cohorts in the radix key for a WF window.
// Large tables also need a device memory check before allocating scratch.
constexpr int wfTreeBits = 26;
constexpr int wfTreeLimit = 1 << wfTreeBits;
bool treeSortFits(uint64_t nodes,uint64_t edges);
void indexSortedEdges(int n, const double *left, const double *right, int *insert, int *remove);
bool treeSimplifyFits(uint64_t nodes,uint64_t edges,uint64_t mutations,bool records=false);
void sortTreeEdges(int n, int nodes, int *parent, int *child, double *left, double *right, const double *time, bool resident = false);

// One autosome, integer coordinates. CUDA computes the marginal ancestry
// labels, coalescences and mutation-node assignments in input node IDs.
struct WFEdge { int left, right, parent, child; };
struct WFMutation { int node, position; };
void wfReadExtraEdges(WFEdge *out,int n);
bool simplifyWF(int n, int length, const uint8_t *flags, int count, WFEdge *edges,
                int &output, int mutations, WFMutation *sites, int *siteOrder, bool resident, int cohort=0,
                const uint8_t *deviceFlags=nullptr, const WFEdge *deviceEdges=nullptr, bool complete=false);

#include <chrono>
#include <cstdio>
#ifndef __CUDACC__
// Regular invocations use epoch zero. Independent replicates in a
// single process get their own counters and first-batch diagnostics.
inline unsigned &replicateEpoch() { static unsigned epoch = 0; return epoch; }
#endif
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

// A deferred WF generation has one source per haplosome. Negative cuts
// denote full inheritance (-1) or explicit multi-event edges (-2).
constexpr int windowGenerations = 32;
// Variable-width cohorts need storage only for the links actually
// submitted. Keep a full adaptive simplification interval resident
// where possible, with a separate bound on the packed link count.
constexpr int packedGenerations = 256;
constexpr int packedLinkLimit = 24 << 20;
struct WindowLink { int id, parent, other, cut; };
struct WindowCut { int child, position; };
// Dynamic windows pack cohorts back to back. starts[g] is the first
// haplosome of generation g, with a sentinel after the last generation.
// A zero initial width selects the existing fixed-width representation.
struct WFLayout {
    int initial, starts[packedGenerations+1];
};
struct WFRegion { int first, population; };
void storeWindow(int width, int generation, const WindowCut *cuts, int count);
const WindowLink *compactWindow(int generations, bool simplify, int first,
    int *mutations, int count, int &retained, HaploIndex *lastSources, const WFLayout *layout=nullptr);

#ifndef __CUDACC__
#include <functional>
#include <algorithm>
#endif
#include "gpu/trees/wf_records.h"
#ifndef __CUDACC__
#include "gpu/common/wf_pool.h"
// Only the most recent cohort is externally observable. Scripts
// and departures from the eligible WF loop flush all pending generations.
// Only a scheduled simplification can request lossy compaction.
struct TreeWindow {
    std::vector<WFGeneration> rows;
    WFLayout layout{};
    std::vector<WFRegion> regions;
    // Extra intervals use a relative strand in parent and a virtual
    // node offset in child. They are ordered by child, then coordinate.
    std::vector<WFEdge> extra;
    int deviceExtras = 0;
    void fetchExtras() {
        if (!deviceExtras) return;
        extra.resize(deviceExtras);
        wfReadExtraEdges(extra.data(),deviceExtras);
        deviceExtras = 0;
    }
    // A resident simplification leaves the last cohort in order. Empty
    // bases mean that its nodes are the block just before the window.
    std::vector<int> bases;
    WFPedigrees basePids;
    void *current = nullptr;
    int first = 0, firstMutation = 0, end = 0;
    int64_t edgeCount = 0;
    int start(int generation) const {
        return layout.initial ? layout.starts[generation] : generation*wfHaplosomes();
    }
    double timeForNode(int id) const {
        int offset=id-first;
        if (!layout.initial) return rows.at(offset/wfHaplosomes()).time;
        auto *starts=layout.starts;
        int generation=int(std::upper_bound(starts,starts+rows.size()+1,offset)-starts)-1;
        return rows.at(generation).time;
    }
    int nodeCount() const { return start(int(rows.size())); }
    bool full(int width) const {
        if (!layout.initial) return rows.size()>=windowGenerations;
        return rows.size()>=packedGenerations || nodeCount()>packedLinkLimit-width;
    }
    int base() const { return first + nodeCount()-wfHaplosomes(); }
    int initialWidth() const { return layout.initial ? layout.initial : wfHaplosomes(); }
    int parent(int i) const {
        if (rows.size()==1) return bases.empty() ? first-initialWidth()+2*i : bases[i];
        return first+start(int(rows.size())-2)+2*i;
    }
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
        regions.clear();
        layout.initial = 0;
        extra.clear();
        deviceExtras = 0;
        edgeCount = 0;
        current = nullptr;
        write = nullptr;
    }
};
inline TreeWindow &treeWindow() { static TreeWindow window; return window; }
#endif

#include "gpu/wf/wf_loop.h"
