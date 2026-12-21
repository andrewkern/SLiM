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
};
bool wfRecordSimplify(const WFRecordInput &input,int retained,int mutations,WFMutation *sites,
                      int *order,int &newNodes,int &newEdges);
void wfReadRecords(int nodes,int edges,WFRecordedNode *nodeRows,WFEdge *edgeRows,
                   int generations,HaploIndex *lastSources);

#ifndef __CUDACC__
struct WFRecords {
    int nodes = 0, edges = 0, generations = 0;
    int64_t pid = 0, previous = 0;
    std::vector<int64_t> basePids;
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
inline void reportSimplify(bool done) {
    static uint64_t calls = 0, accelerated = 0;
    accelerated += done;
    std::fprintf(stderr,"WF_SIMPLIFY %llu %llu\n",(unsigned long long)accelerated,(unsigned long long)++calls);
}
#endif
bool wfMarkTracked(int size,const int64_t *ids,int count,const char *derived,int *keep);
