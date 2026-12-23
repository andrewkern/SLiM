// A diploid WF cohort between size changes. Device ranges own the population between
// script boundaries. No SLiM pointers enter the resident representation.
#pragma once
constexpr int wfDepth = 10; // Stock sweeps mutation flags every ten ticks.
struct WFRun {
    int start, full, selected;
};
struct WFSpan {
    ParentSeed seed;
    uint64_t bits;
    int first, pairs;
};
struct WFEdit {
    int child, cut, cuts, mutation, mutations, draws;
};
struct WFJumps;
struct WFTimeline {
    ParentSeed seed;
    uint64_t bits;
    int remaining;
    const WFJumps *powers;
};
struct WFNew {
    int child, id;
    Entry effect;
};
struct WFStack {
    int previous, offset, depth;
};
struct WFProof {
    double total, weight, threshold;
    int alias, n;
    HaploIndex sources[2];
};
static_assert(sizeof(WFProof)==40, "Unexpected WF audit row padding");
struct WFTotals {
    int used, longest, serial, invalid, fixed, selectedFixed, launches, longestGraph;
    uint64_t parentDraws;
    int mixed;
};
// A cohort without a preceding CUDA fitness batch imports the live
// runs directly. A negative selected count denotes -1-owner on import.
struct WFHostSeed {
    uint64_t seed;
    const WFRun *runs;
    const int *raw;
    const Entry *entries;
    bool empty;
};
struct WFDeme {
    int id, start, n, females;
};
// A contiguous group of children sharing a source population. Parent
// offsets are in diploids, relative to the preceding packed generation.
// The exclusive end is a haplosome offset across the entire batch.
struct WFParentGroup {
    int end, base[2];
    uint32_t scale[2], limit[2];
    int source;
};
struct WFResize {
    const WFDeme *rows;
    int count, children;
};
struct WFGroups {
    const WFParentGroup *rows;
    int count;
};
uint64_t wfDemeParents(uint64_t seed,int count,int lastWidth,const WFParentGroup *groups,int groupCount,
                       const uint64_t *bits,int words,int remaining,const WindowCut *cuts,int cutCount,
                       bool recording,HaploIndex *audit);
void wfStart(int n, int females, int map, int used, int longest, int entries, const ParentSeed *powers,
             const int *registry, int registered, const double *initialFitness,const WFHostSeed *host,
             const WFDeme *demes=nullptr,int demeCount=0);
bool wfFits(int editCount, int newCount, int entries);
void wfEnqueue(int slot, int windowOffset, bool states, bool audit, const WFSpan *spans, int spanCount,
               const WFEdit *edits, int editCount, const int *cuts, int cutCount,
               const WFNew *added, int newCount, int maxNew, int entries, WFTimeline timeline,
               WFGroups groups={},WFResize resize={});
const int *wfFinish(int length, WFTotals &status);
const uint32_t *wfRemoved(int slot);
bool wfCheckRegistry(const int *registry,int size);
const WFStack *wfStacks(int slot);
int wfCompact();
void wfDownload(WFRun *map, int *raw, double *fitness,int parentCount=0);
void wfReadIDs(int offset, int count, int *ids);
void wfBoundaries(int end,int *offsets);
void wfReadWeights(double *weights,int n,bool prior);
void wfAppendDeme(const int *sources,const WFDeme *layout,int count);
const WFProof *wfProof(int slot);

#ifndef __CUDACC__
// Device masks refer to the registry *before* the stock swap/pop pass.
// A removed tail element is revisited at the same index. Otherwise
// advance directly to the next set bit in the unvisited prefix.
struct WFRemoved {
    const uint32_t *mask;
    int index = -1;
    explicit WFRemoved(const uint32_t *slots) : mask(slots) {}
    int next(int size) {
        if (index>=0 && index<size && (mask[size/32] & (1u<<(size%32)))) return index;
        if (++index>=size) return size;
        int word = index/32;
        unsigned flags = mask[word] & (~0u<<(index%32));
        while (!flags) {
            if (++word*32>=size) return size;
            flags = mask[word];
        }
        return index = 32*word+__builtin_ctz(flags);
    }
};
struct WFLoop {
    struct Pending {
        int tick, generation;
        bool states;
        std::vector<WFNew> added;
        std::vector<WFSpan> verify;
        std::vector<WFParentGroup> groups;
        std::vector<WFDeme> demes;
    } queue[wfDepth];
    bool active = false, allowed = false, fitnessReady = false, demographic = false;
    bool structured = false, renewPool = false, appended = false, terminalExport = false;
    bool canResize() const { return demographic || structured; }
    int demeSteps = 0, resizeSteps = 0, migrantSteps = 0;
    uint64_t demeBirths = 0;
    int females = 0;  // zero for hermaphrodites, otherwise the first male index
    bool uniform = false;
    int weightedSexSteps = 0, uniformSexSteps = 0;
    int starts = 0, steps = 0, longest = 0, consecutive = 0, ordinary = 0;
    int tables = 0, serial = 0, checks = 0, pending = 0, fences = 0, maxDepth = 0;
    int fixed = 0, tally = 0, parents = 0, launches = 0, longestGraph = 0;
    uint64_t spans = 0;
    uint64_t mutations = 0, crossovers = 0;
    // During registry replay only the tests for loss and fixation matter.
    // A negative value records the first tick of fixation within the group.
    const int *fates = nullptr;
    const uint32_t *removed = nullptr;
    int retiring = 0, tick = 0;
    int reference(int id,int haplosomes) const {
        if (!fates) return 0; // Only losses are visited when there are no fixations.
        int last = fates[id];
        return last<0 ? (-last<=retiring ? haplosomes : 1) : int(last>=retiring);
    }
    std::function<void()> retire;
    std::function<void(bool)> restore;
    void drain() {
        if (!pending) return;
        retire();
        ++fences;
        if (pending>maxDepth) maxDepth = pending;
        pending = 0;
    }
    void flush(bool exiting=false) {
        if (!active) return;
        drain();
        active = false;
        // After a terminal sample the batch executable still needs the
        // stock fitness checks. No later event can read the haplosomes.
        restore(exiting && terminalExport && structured && !uniform && fitnessReady &&
                !std::getenv("SLIM_GPU_FLUSH_ON_EXIT"));
        demographic = structured = appended = terminalExport = false;
        retire = nullptr;
        restore = nullptr;
        inheritance().invalidate();
        tallyArena().reset();
    }
    void report() const {
        if (!slim_gpu::runtime.reports) return;
        std::fprintf(stderr,"WF_POSITIONS %llu %llu\n",(unsigned long long)mutations,
                     (unsigned long long)crossovers);
        std::fprintf(stderr,"WF_LOOP %d %d %d %d %d %d %d %d %d %d %llu %d %d %d %d\n",
                     steps,starts,longest,ordinary,tables,serial,checks,fences,maxDepth,fixed,
                     (unsigned long long)spans,tally,parents,launches,longestGraph);
    }
    void finishWF() {
        if (!weightedSexSteps && !uniformSexSteps && !demeSteps) return;
        // Selection validates the preceding generation. Without another
        // draw, let SLiM check the final two fitness totals at handoff.
        if (active && (demographic || structured || (females && !uniform && fitnessReady))) flush(true);
        else drain();
        if (!slim_gpu::runtime.reports) return;
        // Many generated models have first() only at startup. Report
        // actual completed generations even when output is in late().
        std::fprintf(stderr,"WF_SEX %d %d\n",weightedSexSteps,uniformSexSteps);
        if (demeSteps)
            std::fprintf(stderr,"WF_DEMES %d %d %d %llu\n",demeSteps,resizeSteps,migrantSteps,
                         (unsigned long long)demeBirths);
    }
};
inline WFLoop &generationLoop() { static WFLoop state; return state; }
inline bool loopRequested() {
    static const bool enabled = slim_gpu::runtime.use("SLIM_GPU_LOOP");
    return enabled;
}
#endif

// Bitmaps of possible event draws, indexed by PCG draw number. A pair
// can start at any of four phases after a variable-length stock event.
// A finite lookahead is refilled in PCG order for arbitrarily long
// generations. Its power table is independent of the active cohort.
constexpr int wfScanTiles = 8192;
inline int wfLookahead(int n) { return n/16 < wfScanTiles ? n/16+1 : wfScanTiles; }
struct WFJumps {
    ParentSeed local[4096], base[wfScanTiles];
};
struct WFSingle {
    uint64_t limit, breakpoint, mutation, scale[2];
    double zero[2], one[2];
    int start[2], length[2];
    static constexpr int maxTypes = 16;
    int types, alias[maxTypes];
    double threshold[maxTypes];
};
// Speculative outcomes at each possible draw offset, before the
// parent/strand schedule and variable-length GSL calls are known.
struct WFDenseMap {
    static constexpr int width=1<<19, maxCount=12;
    WFSingle model;
    double cdf[2][maxCount];
    struct Gamma {
        double d, c, scale, power;
    } gamma[WFSingle::maxTypes];
};
struct WFDenseDraw {
    int position[2];
    uint8_t breaks, mutations, type, consumed;
    uint32_t reserved;  // Keep the whole DMA row initialized.
    double factor;
};
const WFDenseDraw *wfDensePage(ParentSeed first,ParentSeed next,const WFDenseMap &map,const WFJumps &jumps);

// In a dense, single-interval recombination map a gamete consumes
// either one count draw or a count, a Poisson draw and two variates per
// crossover. Split at strand refills and every intervening GSL call.
struct WFCrossoverModel {
    static constexpr int maxCuts = 16;
    uint64_t limit, scale;
    int length;
    double cdf[maxCuts+1];
};
struct WFCrossoverSpan {
    ParentSeed seed;
    int first, count;
};
const uint16_t *wfCrossoverSteps(int draws,ParentSeed seed,ParentSeed next,const WFCrossoverModel &model,
                                 const WFJumps &powers);
int wfCrossoverCuts(const WFCrossoverModel &model,const WFCrossoverSpan *spans,int count,
                    int children,int &extra,const WindowCut *expected,int checks,bool audit);
struct WFWord {
    uint32_t events, position[2];
};
const WFWord *wfEventFlags(int tiles,ParentSeed start, const WFSingle &model, const WFJumps &jumps);

// Candidate draws are in PCG order, independent of which ones the stock
// samplers will actually use. An overflowing page is replayed on the host.
constexpr int wfPageSize = 1024;
struct WFCandidate { uint16_t offset, type; unsigned position; };
struct WFPage {
    static constexpr int capacity = 48;
    int count;
    WFCandidate events[capacity];
};
const WFPage *wfEventPages(int pageCount,ParentSeed start, ParentSeed next, const WFSingle &model, const WFJumps &jumps,
                           const WFJumps *&devicePowers);
