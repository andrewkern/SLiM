// Transfer format for an interval with overlapping generations.
#pragma once
#include "gpu/common/batch.h"
#include "gpu/spatial/spatial_mates.h"
#include <vector>
namespace spatial {
struct Point { double x, y; };
struct Member {
    // A negative original denotes a birth since the last upload.
    static constexpr int Newborn = -1, Son = -2;
    double phenotype, fitness;
    int birth, original;
    float meanParentAge;
    int node;
};
struct Family {
    int64_t id, mother, father, grandparents[4];
    int offspring;
};
struct History {
    int nodes, edges, length, deme;
    WFGeneration generation;
    bool mutations;
};
struct Birth {
    double dx, dy; // standard normal deviates before applying the child's scale
    int first, second; // parental haplosome indices, including the strand
    bool male;
};
// Low bits of WFCandidate::type reflect both possible uses of the
// same draw. The upper bits are a one-based mutation-type index.
enum Candidate { Change = 1, Slow = 2, Accepted = 4, Retried = 8, TypeShift = 4 };
struct CandidatePage {
    static constexpr int capacity = 80;
    int count;
    WFCandidate events[capacity];
};
struct Shift {
    // A complemented index marks a displacement replayed by GSL.
    int at, extra;
    double gaussian;
};
struct ScheduleDraws {
    ParentSeed seed;
    uint64_t bits;
    int remaining, changes;
    double sigma, sonSigma;
};
struct Demography {
    int tick, adults, births;
    double capacity, area;
    SpatialGridInfo grid;
    ParentSeed seed;
    History history;
    ScheduleDraws draws;
    bool deviceOrder, allowSubstitutions;
};
struct Summary {
    int survivors, draws, wrapped, fixed;
    int candidateFemales, females;
    WFTotals arena;
};
struct Arrival {
    Point point;
    Member member;
    WFRun copies[2];
};
struct Result {
    Summary summary;
    const uint32_t *removed, *fixed;
    const WFStack *stacks;
};

Arrival *arrivalBuffer(int n);
void upload(int n, int used, int longest, const int *raw, const int *selected,
            int slots, const Entry *entries);
bool compactRuns(int size,int &used);
void importTrees(const History &h, const WFRecordedNode *nodes, const WFEdge *edges, int n, const Family *families);
void readStack(int offset, int count, int *ids);
void readFamilies(int n, Family *families);
// tskit's table setters copy from these columns immediately. The
// staging allocation on each side is reused by the next export.
struct LiveRow {
    Point point;
    double phenotype;
    int64_t id, mother, father;
    int original, birth, node, motherRow, fatherRow;
};
struct TableColumns {
    uint32_t *flags;
    double *time, *left, *right;
    int *population, *parent, *child, *insertion, *removal;
    char *metadata;
    uint64_t *offset;
    LiveRow *live;
};
TableColumns readTables(int nodes,int edges,int length,int live,bool sorted);
bool reduceTrees(History &h, int n, int mutations, WFMutation *sites, int *order);
const GPUNeighbors *mates(int n, const SpatialGridInfo &grid);
GPUNeighbors *tieSnapshot(int n, Point *points);
Birth *birthBuffer(int size);
struct ShuffleResult { int draws, births, ties; };
void queueShuffle(int n,uint64_t seed,const int *original,bool reuse,const GPUNeighbors *initial,
                  const SpatialGridInfo &grid,int pages,ParentSeed start,const WFSingle &model);
ShuffleResult finishShuffle(const CandidatePage *&events);
void readOrder(int n,int *destination);
const CandidatePage *lookahead(int pages,ParentSeed seed,const WFSingle &model);
Result evolve(const Demography &step, int slots, const int *registry, int registered,
              const WFEdit *edits, int changes, const int *cuts, int breaks,
              const WFNew *added, int mutations, const Shift *shifts);
enum class Column { Positions, Age, Fitness, Individuals, Haplosomes,
                    Mutations, MutationIDs, Counts, Effects };
struct Census { int newborns, oldest; };
struct Allele {
    int64_t id;
    int slot, type, position, deme, tick;
    float effect, dominance, hemizygous;
};
Census census(int size,int tick);
bool indexAlleles(int size,int slots,int count,const Allele *rows);
struct ReadColumn {
    Column what;
    int length, digits;
    bool newline;
    size_t position; // offset among the non-column bytes of the statement
    int start, bytes;
};
const char *formatColumns(ReadColumn *columns,int count,int tick,int deme,int females);
const Arrival *download(int n,std::vector<int> *raw=nullptr);
}
