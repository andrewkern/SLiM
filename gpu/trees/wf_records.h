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
};
bool wfRecordSimplify(const WFRecordInput &input,int retained,int mutations,WFMutation *sites,
                      int *order,int &newNodes,int &newEdges);
void wfReadRecords(int nodes,int edges,WFRecordedNode *nodeRows,WFEdge *edgeRows,
                   int lastOffset,HaploIndex *lastSources);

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
struct WFRecords {
    int nodes = 0, edges = 0, width = 0, lastOffset = 0;
    int64_t pid = 0;
    WFPedigrees parents;
    void *current = nullptr;
    std::function<void()> restore;
    bool active() const { return bool(restore); }
    void flush() {
        if (!restore) return;
        restore();
        restore = nullptr;
    }
};
inline WFRecords &wfRecords() { static WFRecords records; return records; }
struct SimplifyStats { uint64_t calls = 0, accelerated = 0; };
inline SimplifyStats &simplifyStats() { static SimplifyStats stats; return stats; }
inline void reportSimplify(bool done) {
    auto &stats = simplifyStats();
    stats.accelerated += done;
    std::fprintf(stderr,"WF_SIMPLIFY %llu %llu\n",(unsigned long long)stats.accelerated,(unsigned long long)++stats.calls);
}
#endif
bool wfMarkTracked(int size,const int64_t *ids,int count,const char *derived,int *keep);
