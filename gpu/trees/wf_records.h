// Fixed-layout tree rows for a single non-vacant autosome. Sample flags
// are implicit in the contiguous last cohort. The host owns sites and
// mutation metadata throughout.
#pragma once
struct WFRecordedNode {
    double time;
    int64_t haplosome;
    int pop;
    uint32_t vacant;  // A whole word so device row copies include no padding.
};
static_assert(sizeof(WFRecordedNode)==24,"Unexpected WF node representation");
struct WFGeneration {
    double time;
    int64_t pid;
    int pop;
    uint8_t vacant[2];
};
int wfCompactCrossovers(int generations,int first,int end,const WFLayout &layout,int extras);
struct WFRecordInput {
    int first, edges, end, generations;
    const WFGeneration *rows;
    const int *bases;
    int extras;
    const WFEdge *extra;
    const WFRecordedNode *initialNodes;
    const WFEdge *initialEdges;
    const WFLayout *layout;
    const WFRegion *regions;
    int regionCount;
    bool unsorted;
};
void wfAppendSplit(const WFRecordInput &in,int links,int edges,int count,
                   const WFRecordedNode *nodes,const WFEdge *tail);
bool wfRecordSimplify(const WFRecordInput &input,int retained,int mutations,WFMutation *sites,
                      int *order,int &newNodes,int &newEdges);
void wfReadRecords(int nodes,WFRecordedNode *nodeRows,int lastOffset,HaploIndex *lastSources);
void wfReadEdges(int n,double *left,double *right,int *parent,int *child);
bool wfIndexRecords(int nodes,int length,int edges,int *insert,int *remove);

#ifndef __CUDACC__
// Use explicit pedigree IDs for an imported cohort. Every cohort born
// in a recorded window receives consecutive IDs in SLiM order.
struct WFPedigrees {
    std::vector<int64_t> ids;
    int64_t first = 0;
    void consecutive(int64_t pid) {
        ids.clear();
        first = pid;
    }
    int64_t operator[](int i) const { return ids.empty() ? first+i : ids[i]; }
};
// Late events can use the current individuals and their unsimplified
// IDs while the parent links remain packed. Remembering a sample writes
// the individual row immediately. Attach both nodes on materialization.
struct WFLate {
    bool requested = false, splitting = false;
    std::vector<WFRecordedNode> nodes;
    std::vector<WFEdge> edges;
    int base = 0;
    std::vector<std::pair<int,int>> links;
    std::function<void(int)> remap;
    bool active() const { return bool(remap); }
    void link(int node,int individual) {
        links.emplace_back(node-base,individual);
    }
    void publish(int *individuals,int first) {
        if (first!=base) remap(first);
        for (auto &link:links) {
            int node=first+link.first;
            individuals[node]=individuals[node+1]=link.second;
        }
        links.clear();
        remap=nullptr;
    }
};
inline WFLate &wfLate() { static WFLate late; return late; }
struct WFRecords {
    uint64_t exports = 0;  // Freshly simplified tables published during late().
    int nodes = 0, edges = 0, width = 0, lastOffset = 0;
    bool unsorted = false;  // Packed window plus a newly split cohort.
    int64_t pid = 0;
    WFPedigrees parents;
    void *current = nullptr;
    std::function<void()> restore;
    bool active() const { return bool(restore); }
    void flush() {
        if (!restore) return;
        restore();
        restore = nullptr;
        unsorted = false;
    }
};
inline WFRecords &wfRecords() { static WFRecords records; return records; }
struct SimplifyStats { uint64_t calls = 0, accelerated = 0; };
inline SimplifyStats &simplifyStats() { static SimplifyStats stats; return stats; }
inline void reportSimplify(bool done) {
    if (!slim_gpu::runtime.reports) return;
    auto &stats = simplifyStats();
    stats.accelerated += done;
    std::fprintf(stderr,"WF_SIMPLIFY %llu %llu\n",(unsigned long long)stats.accelerated,(unsigned long long)++stats.calls);
}
#endif
bool wfMarkTracked(int size,const int64_t *ids,int count,const char *derived,int *keep);
